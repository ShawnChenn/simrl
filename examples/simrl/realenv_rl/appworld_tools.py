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
    if (set(arguments) - set(schema.get("properties", {})) or set(arguments) & reserved
            or set(schema.get("required", [])) - set(arguments)):
        return {"error": "Invalid arguments. Inspect describe_api for the expected schema."}
    return None
