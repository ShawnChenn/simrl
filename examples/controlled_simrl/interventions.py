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

"""Group-stable training interventions for the AppWorld simulator."""

import hashlib

from realenv_rl.appworld_tools import local_observation

KINDS = ("initial_state", "shortcut", "verification", "recovery", "replan")

# Only use cues already visible to the policy. Never consult solution traces or required APIs.
APP_CUES = {
    "spotify": ("spotify",),
    "phone": ("phone", "text message", "voice message", "alarm"),
    "venmo": ("venmo",),
    "file_system": ("~/", "file system", "directory"),
    "simple_note": ("simple note",),
}

# List fields that can be looked up independently by ID via a detail API.
DETAILS = {
    "spotify__show_playlist_library": ("playlist_id", "song_ids", "spotify__show_playlist"),
    "spotify__search_albums": ("album_id", "song_ids", "spotify__show_album"),
    "spotify__show_album_library": ("album_id", "song_ids", "spotify__show_album"),
    "spotify__search_songs": ("song_id", "play_count", "spotify__show_song"),
    "phone__search_text_messages": ("text_message_id", "message", "phone__show_text_message"),
    "phone__search_voice_messages": ("voice_message_id", "message", "phone__show_voice_message"),
    "simple_note__search_notes": ("note_id", "title", "simple_note__show_note"),
    "phone__show_alarms": ("alarm_id", "time", "phone__show_alarm"),
    "venmo__show_transactions": ("transaction_id", "amount", "venmo__show_transaction"),
}

# These are actor-scoped collections. Removing a filter still permits enumeration.
BROWSE = {
    "phone__search_contacts": ("query", "relationship"),
    "phone__search_text_messages": ("query", "phone_number"),
    "phone__search_voice_messages": ("query", "phone_number"),
    "simple_note__search_notes": ("query", "tags"),
    "spotify__show_playlist_library": ("query", "sort_by"),
    "spotify__show_album_library": ("query", "sort_by"),
    "spotify__show_song_library": ("query", "sort_by"),
    "venmo__show_transactions": ("query", "sort_by"),
    "file_system__show_directory": ("recursive", "substring"),
}


def draw(key, size):
    return int.from_bytes(hashlib.blake2b(key.encode(), digest_size=8).digest(), "big") % size


def select_kind(group_key, mix):
    if (
        not isinstance(mix, dict)
        or mix.keys() - set(KINDS)
        or not all(type(weight) is int and weight >= 0 for weight in mix.values())
        or sum(mix.values()) != 100
    ):
        raise ValueError("intervention mix needs known kinds and nonnegative integer percentages totaling 100")
    ticket = draw(f"kind:{group_key}", 100)
    for kind in KINDS:
        ticket -= mix.get(kind, 0)
        if ticket < 0:
            return kind


def start_session(episode, context, native_call):
    """Seed only the local AppWorld actor's session. Leave scored sim_state rows untouched."""
    instruction = context["instruction"].casefold()
    candidates = [
        app
        for app, cues in APP_CUES.items()
        if app in context["apps"] and f"{app}__login" in episode.tools and any(cue in instruction for cue in cues)
    ]
    if not candidates:
        return
    app = candidates[draw(f"app:{episode.group_key}", len(candidates))]
    owner = context["supervisor"].get("phone_number" if app == "phone" else "email")
    if not owner or episode.account(app) is None:
        return
    tool = f"{app}__login"
    accounts = episode.world.models["supervisor"].AccountPassword.all()
    account = next((row for row in accounts if row.account_name == app), None)
    if account is None:
        return
    # Only native replay needs an AppWorld-issued token. Native login writes last_logged_in.
    if episode.reward_source == "replay":
        result = native_call(tool, {"username": owner, "password": account.password})
        if not isinstance(result, dict) or not isinstance(result.get("access_token"), str):
            return
        token = result["access_token"]
    else:
        token = "sim-" + hashlib.blake2b(f"{episode.group_key}:{app}".encode(), digest_size=8).hexdigest()
    episode.sessions[app, token] = owner
    context["active_session"] = {"app": app, "access_token": token}
    episode.control_history.append({"turn": 0, "tool": tool, "delivery": "active_session"})


def before_read(episode, tool, arguments):
    """Reject only eligible reads, before either simulation or replay sees the call."""
    kind = episode.kind
    if kind not in ("recovery", "replan") or tool.startswith("supervisor__"):
        return {}
    if episode.contracts.get(tool, {}).get("method") != "GET":
        return {}
    if local_observation(episode.tools, tool, arguments) is not None:
        return {}
    if kind == "recovery":
        if not episode.control_history and tool.split("__")[1].startswith(("search_", "show_")):
            return {"error": "Service temporarily unavailable. Retry the request."}
        return {}
    # Keep just one capability unavailable, consistently across retries. The unfiltered
    # request must be legal and the API must support paging or directory traversal.
    params = episode.tools[tool]["parameters"]
    if tool != "file_system__show_directory" and "page_index" not in params.get("properties", {}):
        return {}
    for field in BROWSE.get(tool, ()):
        # AppWorld enables recursive listing by default. Omitting it is not a fallback.
        if field == "recursive":
            if arguments.get(field, True) is not True:
                continue
        elif not arguments.get(field):
            continue
        if field not in params.get("properties", {}) or field in params.get("required", []):
            continue
        if episode.blocked_filter is None:
            episode.blocked_filter = (tool, field)
        if episode.blocked_filter == (tool, field):
            if field == "recursive":
                return {"error": "Recursive listing is unavailable. Set recursive=false and visit subdirectories."}
            return {"error": f"{field} is unavailable. Browse without this option and inspect the results."}
    return {}


def verify_result(tools, tool, raw, group_key):
    """Omit one recoverable fact or withhold one successful read. Never hide a write receipt."""
    if not raw or isinstance(raw, dict) and ("error" in raw or "message" in raw or "detail" in raw):
        return raw
    if tool in DETAILS and isinstance(raw, list):
        key, field, detail = DETAILS[tool]
        if detail in tools:
            offset = draw(group_key + tool, len(raw))
            for position in range(len(raw)):
                index = (position + offset) % len(raw)
                row = raw[index]
                if isinstance(row, dict) and type(row.get(key)) is int and row.get(field) is not None:
                    reduced = {k: v for k, v in row.items() if k != field}
                    reduced.update(missing_field=field, verify_with=detail)
                    return [*raw[:index], reduced, *raw[index + 1 :]]
    return {"status": "result_withheld"}


def rotate(items, key):
    """Change the starting position without losing items or mutating simulation history."""
    if len(items) < 2:
        return items
    offset = 1 + draw(key, len(items) - 1)
    return items[offset:] + items[:offset]
