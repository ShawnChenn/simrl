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

"""Qwen-AgentWorld MCP adapter for an isolated, in-memory filesystem."""

import json
from dataclasses import dataclass
from pathlib import PurePosixPath
from urllib.error import HTTPError
from urllib.request import Request, urlopen


def dump(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True)


def tool(name, description, **parameters):
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": {
                "type": "object",
                "properties": {key: {"type": "string", "description": value} for key, value in parameters.items()},
                "required": list(parameters),
                "additionalProperties": False,
            },
        },
    }


TOOLS = [
    tool("list_directory", "List the files in /workspace.", path="Always /workspace."),
    tool("read_text_file", "Read the full contents of a text file.", path="Absolute file path."),
    tool("write_file", "Create or replace a text file.", path="Absolute file path.", content="Text to write."),
    tool(
        "move_file",
        "Move a file. Fails if the destination exists.",
        source="Absolute source path.",
        destination="Absolute destination path.",
    ),
]
PARAMETERS = {spec["function"]["name"]: set(spec["function"]["parameters"]["required"]) for spec in TOOLS}


@dataclass(frozen=True)
class Task:
    id: str
    instruction: str
    initial: dict[str, str]
    expected: dict[str, str]


def load_tasks(path):
    tasks = []
    seen = set()
    with path.open() as stream:
        for line in stream:
            if not line.strip():
                continue
            task = Task(**json.loads(line))
            if not isinstance(task.id, str) or not task.id or task.id in seen:
                raise ValueError(f"Empty or duplicate task id: {task.id!r}")
            if not isinstance(task.instruction, str) or not task.instruction:
                raise ValueError(f"{task.id}: instruction must be a nonempty string")
            for state in (task.initial, task.expected):
                if not isinstance(state, dict):
                    raise ValueError(f"{task.id}: states must be path-to-text objects")
                for path, value in state.items():
                    file_path(path)
                    if not isinstance(value, str):
                        raise ValueError(f"{task.id}: file content must be text")
            if task.initial == task.expected:
                raise ValueError(f"{task.id}: empty state transition")
            seen.add(task.id)
            tasks.append(task)
    if not tasks:
        raise ValueError("No tasks found")
    return tasks


def file_path(path):
    if not isinstance(path, str):
        raise ValueError("Expected an absolute file path under /workspace")
    parsed = PurePosixPath(path)
    if (
        parsed.parent != PurePosixPath("/workspace")
        or str(parsed) != path
        or parsed.name == ".."
        or "\x00" in path
        or "\n" in path
    ):
        raise ValueError("Expected a direct child of /workspace")
    return path


def execute(files, name, args):
    """Apply a declared tool to the reward state and return its canonical response."""
    try:
        if name not in PARAMETERS or set(args) != PARAMETERS[name]:
            raise ValueError("Invalid tool or arguments")
        if name == "list_directory":
            if args["path"] != "/workspace":
                raise ValueError("Directory does not exist")
            text = "\n".join(f"[FILE] {PurePosixPath(path).name}" for path in sorted(files))
        elif name == "read_text_file":
            text = files[file_path(args["path"])]
        elif name == "write_file":
            files[file_path(args["path"])] = args["content"]
            text = f"Successfully wrote to {args['path']}"
        else:
            source, destination = file_path(args["source"]), file_path(args["destination"])
            if destination in files:
                raise ValueError("Destination already exists")
            files[destination] = files.pop(source)
            text = f"Successfully moved {source} to {destination}"
    except KeyError:
        text, error = "Error: file does not exist", True
    except ValueError as exc:
        text, error = f"Error: {exc}", True
    else:
        error = False
    return {"content": [{"type": "text", "text": text}], "isError": error}


_ABSENT = object()


def diff_state(before, after):
    """Patch that turns ``before`` into ``after``: deleted paths map to null."""
    changes = {path: None for path in before.keys() - after.keys()}
    for path, text in after.items():
        if before.get(path, _ABSENT) != text:
            changes[path] = text
    return changes


def apply_changes(files, changes):
    """Apply a state patch in place: null deletes (a no-op when absent), text replaces."""
    for path, text in changes.items():
        if text is None:
            files.pop(path, None)
        else:
            files[path] = text
    return files


class WorldError(RuntimeError):
    pass


def parse_changes(changes):
    """Validate a predicted state patch: /workspace paths to full text or null."""
    if not isinstance(changes, dict):
        raise WorldError("World model changes is not a JSON object")
    parsed = {}
    for path, text in changes.items():
        try:
            file_path(path)
        except ValueError as exc:
            raise WorldError(f"World model change key is invalid: {exc}") from exc
        if text is not None and not isinstance(text, str):
            raise WorldError(f"World model change for {path} is not text or null")
        parsed[path] = text
    return parsed


def parse_result(text):
    """Parse one joint answer: the tool result and the filesystem patch it implies."""
    opening, closing = "<predicted_result>", "</predicted_result>"
    if isinstance(text, str) and "</think>" in text:
        text = text.split("</think>", 1)[1]
    if not isinstance(text, str) or text.count(opening) != 1 or text.count(closing) != 1:
        raise WorldError("World model returned no unique <predicted_result>")
    payload = text.split(opening, 1)[1]
    payload, _, suffix = payload.partition(closing)
    if suffix.strip() or len(payload) > 65536:
        raise WorldError("World model returned an invalid result boundary")
    try:
        result = json.loads(payload)
    except json.JSONDecodeError as exc:
        raise WorldError("World model result is not valid JSON") from exc
    if not isinstance(result, dict) or not {"observation", "changes"} <= set(result):
        raise WorldError("World model result needs observation and changes")
    return parse_mcp(result["observation"]), parse_changes(result["changes"])


def parse_mcp(result):
    if isinstance(result, dict) and result.get("type") == "text" and isinstance(result.get("text"), str):
        # AgentWorldBench sometimes serializes an MCP result in an outer text block.
        try:
            inner = json.loads(result["text"])
        except json.JSONDecodeError:
            inner = None
        result = (
            inner
            if isinstance(inner, dict) and "content" in inner
            else {
                "content": [result],
                "isError": False,
            }
        )
    if not isinstance(result, dict) or not isinstance(result.get("isError"), bool):
        raise WorldError("World model observation has no boolean isError")
    content = result.get("content")
    if (
        not isinstance(content, list)
        or not content
        or any(
            not isinstance(block, dict) or block.get("type") != "text" or not isinstance(block.get("text"), str)
            for block in content
        )
    ):
        raise WorldError("World model observation has invalid MCP text content")
    return {
        "content": [{"type": "text", "text": block["text"]} for block in content],
        "isError": result["isError"],
    }


def action_prompt(index, call):
    return (
        f"### Turn {index}\n**Action:**\n```json\n{dump(call)}\n```\n\n"
        "Predict the precise tool result given the initial state and the preceding calls, "
        "and the filesystem changes this call makes to the state after the preceding calls. "
        "Put the JSON result strictly inside "
        "<predicted_result></predicted_result> tags."
    )


class AgentWorld:
    def __init__(self, url, model, api_key, template, timeout, max_tokens):
        self.url = url.rstrip("/") + "/chat/completions"
        self.model = model
        self.api_key = api_key
        self.template = template
        self.timeout = timeout
        self.max_tokens = max_tokens

    def observe(self, task, history, call):
        """Return the predicted tool result and the state patch it implies."""
        system = (
            f"{self.template}\n\n# Filesystem for this episode\n"
            f"Initial flat filesystem (absolute path to exact text): {dump(task.initial)}\n"
            f"Tools: {dump(TOOLS)}\n"
            "Only /workspace exists. list_directory returns sorted lines '[FILE] NAME'. "
            "read_text_file returns the full file text verbatim. write_file returns "
            "'Successfully wrote to PATH'. move_file returns 'Successfully moved SOURCE to "
            "DESTINATION'. Access only direct child files, preserve exact contents on moves, "
            "and overwrite existing files only via write_file. "
            "Return one JSON object with fields observation and changes. observation holds "
            "content (list of text blocks with type and text) and isError (boolean) for the "
            "tool result. changes maps every /workspace path whose text differs after the "
            "call to its complete new text, and every deleted file to null; omit unchanged "
            "files. Use an empty changes object when the call changes nothing, including "
            "error results. Put the object strictly inside "
            "<predicted_result></predicted_result> tags."
        )
        messages = [{"role": "system", "content": system}]
        for index, (past_call, observation) in enumerate(history, 1):
            messages.extend(
                [
                    {"role": "user", "content": action_prompt(index, past_call)},
                    {"role": "assistant", "content": "**Environment Observation:**\n" + dump(observation)},
                ]
            )
        messages.append({"role": "user", "content": action_prompt(len(history) + 1, call)})
        request = Request(
            self.url,
            data=dump(
                {
                    "model": self.model,
                    "messages": messages,
                    "temperature": 0,
                    "max_tokens": self.max_tokens,
                }
            ).encode(),
            headers={"Content-Type": "application/json", "Authorization": f"Bearer {self.api_key}"},
        )
        try:
            with urlopen(request, timeout=self.timeout) as response:
                result = json.load(response)
            choice = result["choices"][0]
            if choice.get("finish_reason") == "length":
                raise WorldError("World model exhausted its generation budget")
            return parse_result(choice["message"]["content"])
        except HTTPError as exc:
            raise WorldError(f"World model HTTP {exc.code} at {self.url}") from exc
        except (OSError, ValueError, KeyError, IndexError, TypeError) as exc:
            raise WorldError(f"World model request failed at {self.url}: {exc}") from exc
