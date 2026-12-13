# Copyright 2026 Individual Contributor
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Response eligibility and pre-action context for the AppWorld joint evaluation."""

from datetime import datetime

RESPONSE_APIS = {
    "file_system__create_file",
    "file_system__move_file",
    "phone__send_text_message",
    "spotify__add_song_to_playlist",
    "spotify__add_to_queue",
    "spotify__create_playlist",
    "spotify__download_song",
    "spotify__follow_artist",
    "spotify__like_song",
    "spotify__remove_album_from_library",
    "spotify__remove_song_from_library",
    "spotify__remove_song_from_playlist",
    "supervisor__complete_task",
}


def response_context(connection, actor, action, before, context):
    """Choose the response inputs and eligibility without reading the API result."""
    name, args = action["name"], action["arguments"]
    if name in RESPONSE_APIS:
        return {}, None
    if name == "file_system__show_file" and isinstance(args.get("file_path"), str):
        path = args["file_path"]
        if "//" in path:
            return {}, None
        if path.startswith("~/"):
            home = context.get("home_directory_path")
            if home is None:
                return {}, "home_directory_unobserved"
            path = path.replace("~/", home)
        path = path.strip()
        if not path.startswith("/"):
            path = "/" + path
        path = path.rstrip("/")
        row = connection.execute(
            "SELECT id, created_at, updated_at FROM files WHERE user_id = ? AND path = ?",
            (actor, path),
        ).fetchone()
        metadata = None
        if row is not None:
            metadata = {
                "id": row[0],
                "created_at": datetime.fromisoformat(row[1]).isoformat(),
                "updated_at": datetime.fromisoformat(row[2]).isoformat(),
            }
        return {"resolved_path": path, "file_metadata": metadata}, None
    if name == "venmo__show_profile" and isinstance(args.get("email"), str):
        exists = connection.execute("SELECT 1 FROM users WHERE email = ?", (args["email"],)).fetchone() is not None
        return {"requested_email_exists": exists}, "public_profile_fields_unobserved" if exists else None
    if name == "spotify__show_song_library":
        index, limit = args.get("page_index", 0), args.get("page_limit", 5)
        if type(index) is int and type(limit) is int and index >= 0 and 1 <= limit <= 20:
            if index * limit >= len(before["user_library_songs"]):
                return {}, None
        return {}, "catalog_fields_unobserved"
    if name == "venmo__create_transaction" and args.get("payment_card_id") is None:
        return {}, None
    if name == "simple_note__update_note" and str(args.get("note_id")) in before["notes"]:
        return {}, None
    return {}, "response_inputs_not_audited"


def call_category(method, status):
    if status is None:
        return "unknown"
    if status >= 400:
        return "api_failure"
    return "read_success" if method.upper() == "GET" else "write_success"
