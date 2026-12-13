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

"""Action-addressed pre-call file-system facts for the v5 contract prompt."""


def _home_key(path, home):
    # Restrict the compact view to unambiguous paths beneath the actor's home.
    # The full projection remains available to the model for other path forms.
    if not isinstance(path, str) or path != path.strip() or "//" in path:
        return None
    if path.startswith(home):
        path = "~/" + path[len(home) :]
    if not path.startswith("~/") or path.count("~/") != 1 or home in path[1:]:
        return None
    return path.rstrip("/")


def refine_file_prompt(payload):
    api = payload["action"]["name"]
    lookups = payload["current_lookups"]
    if api == "file_system__move_file":
        source = lookups.get("file_paths", {}).get("source_file_path", {})
        content = (source.get("row") or {}).get("content")
        if not source.get("present") or not isinstance(content, str) or not content.startswith("binary:"):
            return
        rule = (
            "On a successful move copy the current source_file_path.row.content verbatim into the destination row. "
            "Preserve each character of an opaque binary string and any punctuation already present."
        )
    elif api == "file_system__compress_directory":
        before = payload.get("state_before")
        home = payload["action_context"].get("home_directory_path")
        if not before or not home or not home.startswith("/") or not home.endswith("/") or home == "/":
            return
        args = payload["action"]["arguments"]
        source = _home_key(args.get("directory_path"), home)
        if source in (None, "~") or "." in source.rsplit("/", 1)[-1]:
            return
        archive_path = args.get("compressed_file_path")
        archive = _home_key(archive_path, home) if archive_path else source + ".zip"
        source += "/"
        if not archive or not archive.endswith((".zip", ".tar")) or archive.startswith(source):
            return

        directories = before["directories"]
        files = before["files"]
        absolute_archive = home + archive[2:]
        # Native create_directory(recursive=True) stops at the first existing
        # directory. Keep parent presence even when it is above the user's home.
        parent = absolute_archive.rsplit("/", 1)[0] + "/"
        parents = {}
        while True:
            if "." in parent.rstrip("/").rsplit("/", 1)[-1]:
                return
            key = parent.replace(home, "~/")
            parents[key] = key in directories
            if parents[key] or parent == "/":
                break
            parent = parent.rstrip("/").rsplit("/", 1)[0] + "/"
        paths = dict(lookups.get("file_paths", {}))
        paths["compressed_file_path"] = {
            "absolute_path": absolute_archive,
            "files_key": archive,
            "present": archive in files,
            "ancestor_directory_presence": parents,
        }
        paths["directory_path"] = {
            "directories_key": source,
            "present": source in directories,
            "file_keys_in_source": sorted(key for key in files if key.startswith(source)),
        }
        payload["current_lookups"] = {**lookups, "file_paths": paths}
        del payload["state_before"]
        rule = (
            "file_paths.directory_path.file_keys_in_source lists every pre-call file under the exact "
            "source prefix. An existing archive with overwrite=false gives a conflict and no change. "
            "With overwrite=true the endpoint deletes an existing archive before it checks the source. "
            "An empty source then returns the no-files error and that deletion persists. On success "
            "create any missing destination ancestors. With delete_directory=true set each listed file "
            "key to null and delete the exact source directory row if present. With delete_directory=false "
            "keep them all. The other pre-call files and subdirectory rows stay in place."
        )
    else:
        return

    tool = payload["tool"]
    payload["tool"] = {**tool, "rules": [*tool.get("rules", ()), rule]}
