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

"""Tool discovery and validation shared by real and simulated AppWorld."""


def local_observation(tools, tool, arguments):
    """Return an observation for local handling, or None for an API action."""
    if tool == "list_apis" and set(arguments) == {"app"}:
        app = arguments["app"]
        if isinstance(app, str):
            names = sorted(name for name in tools if name.startswith(app + "__"))
            return {"apis": names} if names else {"error": "Unknown app"}
    if tool == "describe_api" and set(arguments) == {"name"}:
        name = arguments["name"]
        if isinstance(name, str) and name in tools:
            return tools[name]
    spec = tools.get(tool)
    if spec is None:
        return {"error": "Unknown tool or invalid arguments. Use list_apis and describe_api."}
    schema = spec["parameters"]
    reserved = {"_app_name", "_api_name", "client", "raise_on_failure", "show", "track"}
    if (
        set(arguments) - set(schema.get("properties", {}))
        or set(arguments) & reserved
        or set(schema.get("required", [])) - set(arguments)
    ):
        return {"error": "Invalid arguments. Inspect describe_api for the expected schema."}
    return None
