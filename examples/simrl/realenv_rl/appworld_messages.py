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

"""Extract static AppWorld message branches without running the API."""

import ast


def functions(path):
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    return {node.name: node for node in tree.body if isinstance(node, ast.FunctionDef)}


def sites(node, conditions=()):
    if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef | ast.Lambda):
        return
    yield node, conditions
    if isinstance(node, ast.If):
        condition = ast.unparse(node.test)
        for child in node.body:
            yield from sites(child, (*conditions, condition))
        for child in node.orelse:
            yield from sites(child, (*conditions, f"not ({condition})"))
    else:
        for child in ast.iter_child_nodes(node):
            yield from sites(child, conditions)


def call_name(node):
    if isinstance(node.func, ast.Name):
        return node.func.id
    if isinstance(node.func, ast.Attribute):
        return node.func.attr
    return None


def message_value(node):
    if isinstance(node, ast.Return) and isinstance(node.value, ast.Dict):
        for key, value in zip(node.value.keys, node.value.values, strict=False):
            if isinstance(key, ast.Constant) and key.value == "message":
                return "success", value
    if isinstance(node, ast.Call):
        name = call_name(node)
        if name == "raise_http_exception" and node.args:
            return "failure", node.args[0]
        argument = {"raise_http_exception": "message", "HTTPException": "detail"}.get(name)
        for keyword in node.keywords:
            if argument is not None and keyword.arg == argument:
                return "failure", keyword.value
    return None, None


def direct_templates(function):
    templates = {"success": [], "failure": []}
    for statement in function.body:
        for node, conditions in sites(statement):
            outcome, value = message_value(node)
            if isinstance(value, ast.Constant) and isinstance(value.value, str):
                template = {"text": value.value}
            elif isinstance(value, ast.JoinedStr):
                template = {"python_f_string": ast.unparse(value)}
            else:
                continue
            if conditions:
                template["when"] = list(conditions)
            if template not in templates[outcome]:
                templates[outcome].append(template)
    return templates


def shared_errors(source):
    authentication = functions(source / "lib/apis/authentication.py")
    pagination = functions(source / "lib/apis/pagination.py")
    missing_id = direct_templates(authentication["raise_does_not_exist_error_with_id"])["failure"]
    return {
        "by_id_or_raise": [{**template, "when": ["Lookup by ID found no resource"]} for template in missing_id],
        "check_authorization_to_resource": direct_templates(authentication["check_authorization_to_resource"])[
            "failure"
        ],
        "if_sort_by_is_invalid_raise_error": direct_templates(pagination["if_sort_by_is_invalid_raise_error"])[
            "failure"
        ],
    }


def endpoint_templates(path, shared):
    """Include directly expressed messages and errors in immediate helper calls."""
    handlers = functions(path)
    direct = {name: direct_templates(function) for name, function in handlers.items()}
    result = {}
    for name, function in handlers.items():
        templates = {outcome: entries.copy() for outcome, entries in direct[name].items()}
        for statement in function.body:
            for node, conditions in sites(statement):
                if not isinstance(node, ast.Call):
                    continue
                helper = call_name(node)
                if helper == name:
                    continue
                candidates = shared.get(helper, ())
                if isinstance(node.func, ast.Name) and helper in direct:
                    candidates = direct[helper]["failure"]
                for candidate in candidates:
                    entry = {**candidate, "helper": helper}
                    if conditions:
                        entry["when"] = [*conditions, *entry.get("when", ())]
                    if entry not in templates["failure"]:
                        templates["failure"].append(entry)
        result[name] = {outcome: entries for outcome, entries in templates.items() if entries}
    return result
