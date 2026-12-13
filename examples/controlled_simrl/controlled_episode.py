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

"""Private simulator prompts, observation controls, and native replay checks for AppWorld."""

import hashlib
import json
from functools import lru_cache
from pathlib import Path

from interventions import before_read, rotate, select_kind, verify_result
from realenv_rl.appworld_sim import SimulatedEpisode
from realenv_rl.appworld_state import TABLES, actor_id, canonical, fields, snapshot
from realenv_rl.appworld_tools import local_observation

PLAYLIST_READS = {"spotify__search_playlists", "spotify__show_playlist_library", "spotify__show_playlist"}

# These training tasks compare or aggregate members. Leave sequences such as playback queues intact.
PLAYLIST_TASKS = {"82e2fac_1", "692c77d_1", "c901732_2"} | {
    f"{family}_{variant}" for family in ("27e1026", "b7a9ee9", "ce359b5", "e7a10f8") for variant in (1, 2, 3)
}


def order_playlist_members(response, group_key):
    """Present the same member order across list/detail views and retries in one DAPO group."""
    if isinstance(response, list):
        return [order_playlist_members(row, group_key) for row in response]
    if not isinstance(response, dict) or type(response.get("playlist_id")) is not int:
        return response

    def member_id(member):
        return member.get("id") if isinstance(member, dict) else member

    def sort_key(member):
        key = f"{group_key}:{response['playlist_id']}:{member_id(member)}"
        return hashlib.blake2b(key.encode(), digest_size=8).digest()

    ordered = response.copy()
    for field in ("song_ids", "songs"):
        members = response.get(field)
        if isinstance(members, list) and all(type(member_id(member)) is int for member in members):
            ordered[field] = sorted(members, key=sort_key)
    return ordered


@lru_cache(maxsize=1)
def load_profile(path):
    profile = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(profile, dict) or set(profile) != {"default", "tasks"}:
        raise ValueError("A control profile requires default and tasks objects")
    if not isinstance(profile["default"], dict) or not isinstance(profile["tasks"], dict):
        raise ValueError("Expected objects for default and tasks")
    return profile


def task_controls(profile, task_id, tools):
    overrides = profile["tasks"].get(task_id, {})
    if not isinstance(overrides, dict):
        raise ValueError(f"Expected a control object for {task_id}")
    controls = {"tool_controls": {}, "state_description": "", **profile["default"], **overrides}
    if set(controls) != {
        "turns",
        "final_tool",
        "final_state",
        "denied_tools",
        "unavailable_apps",
        "intervention",
        "tool_controls",
        "state_description",
    }:
        raise ValueError(f"Unexpected or missing control fields for {task_id}")
    schedule = controls["intervention"]
    if (
        not isinstance(schedule, dict)
        or schedule.keys() - {"start_step", "full_step", "max_rate", "mix"}
        or any(type(schedule.get(key)) is not int for key in ("start_step", "full_step"))
        or not 0 <= schedule["start_step"] < schedule["full_step"]
    ):
        raise ValueError(f"intervention needs integer start_step < full_step for {task_id}")
    max_rate = schedule.get("max_rate", 1.0)
    if type(max_rate) not in (int, float) or not 0 <= max_rate <= 1:
        raise ValueError(f"intervention max_rate must be in [0, 1] for {task_id}")
    apps = {name.split("__")[0] for name in tools}
    for name, choices in (("denied_tools", tools), ("unavailable_apps", apps)):
        if not isinstance(controls[name], list) or any(item not in choices for item in controls[name]):
            raise ValueError(f"Invalid {name} for {task_id}")
    final = controls["final_tool"]
    if final not in tools or final in controls["denied_tools"] or final.split("__")[0] in controls["unavailable_apps"]:
        raise ValueError(f"Required final API {final!r} is unavailable for {task_id}")

    turns = set()
    if not isinstance(controls["turns"], list):
        raise ValueError("turns must be a list of tool-call rules")
    for rule in controls["turns"]:
        if not isinstance(rule, dict):
            raise ValueError("Each turn rule must be an object")
        turn = rule.get("turn")
        if type(turn) is not int or turn < 1 or turn in turns:
            raise ValueError(f"Expected a unique positive tool turn, got {turn!r}")
        turns.add(turn)
        if "tool" in rule and rule["tool"] not in tools and rule["tool"] not in ("list_apis", "describe_api"):
            raise ValueError(f"Unknown tool in turn {turn}")
        effects = rule.keys() - {"turn", "tool"}
        if effects == {"error"} and isinstance(rule["error"], str) and rule["error"]:
            continue
        if effects == {"withhold"} and rule["withhold"] is True:
            continue
        if effects == {"response_format"} and rule["response_format"] in ("native", "result_envelope"):
            continue
        raise ValueError(f"Expected one error, withhold or response_format control on turn {turn}")

    if not isinstance(controls["state_description"], str) or not isinstance(controls["tool_controls"], dict):
        raise ValueError("Expected a state_description string and a tool_controls object")
    for tool, rule in controls["tool_controls"].items():
        if (
            tool not in tools
            or not isinstance(rule, dict)
            or not rule
            or rule.keys() - {"instruction", "first", "response_format"}
        ):
            raise ValueError(f"Invalid tool control for {tool}")
        if "instruction" in rule and (not isinstance(rule["instruction"], str) or not rule["instruction"].strip()):
            raise ValueError(f"Expected a private instruction for {tool}")
        if "response_format" in rule and (tool not in PLAYLIST_READS or rule["response_format"] != "member_order"):
            raise ValueError(f"Unsupported response_format for {tool}")
        first = rule.get("first", {})
        if "first" in rule and not (
            isinstance(first, dict)
            and (
                (set(first) == {"withhold"} and first["withhold"] is True)
                or (set(first) == {"error"} and isinstance(first["error"], str) and first["error"].strip())
            )
        ):
            raise ValueError(f"Expected a first-call error or withhold for {tool}")

    if not isinstance(controls["final_state"], list):
        raise ValueError("final_state must be a list of projected AppWorld row checks")
    for check in controls["final_state"]:
        if not isinstance(check, dict) or set(check) != {"app", "table", "key", "fields"}:
            raise ValueError("A final_state check requires app, table, key and fields")
        app, table, expected = check["app"], check["table"], check["fields"]
        if app not in apps or app not in TABLES or table not in TABLES[app] or not isinstance(check["key"], str):
            raise ValueError(f"Unknown projected row in {check}")
        if expected is not None and (not isinstance(expected, dict) or expected.keys() - set(fields(app)[table])):
            raise ValueError(f"Unknown projected fields in {check}")
    if "mix" in schedule and (
        turns
        or controls["denied_tools"]
        or controls["unavailable_apps"]
        or any("first" in rule or "response_format" in rule for rule in controls["tool_controls"].values())
    ):
        raise ValueError("Do not combine intervention mix with explicit delivery rules")
    return controls


def intervention_rate(schedule, step):
    """Ramp to the configured probability. Older profiles ramp to 100%."""
    if step <= schedule["start_step"]:
        return 0.0
    progress = (step - schedule["start_step"]) / (schedule["full_step"] - schedule["start_step"])
    return schedule.get("max_rate", 1.0) * min(progress, 1.0)


def intervenes(task_id, step, schedule):
    """Same decision for every rollout of one task at one step, so a DAPO group stays comparable."""
    digest = hashlib.blake2b(f"{task_id}:{step}".encode(), digest_size=8).digest()
    return int.from_bytes(digest, "big") / 2**64 < intervention_rate(schedule, step)


class ControlledEpisode(SimulatedEpisode):
    def __init__(self, world, tools, config, profile, step=0):
        super().__init__(world, tools, config)
        self.controls = task_controls(profile, world.task_id, tools)
        # Sample once per task and step, shared by all rollouts in the group.
        self.intervened = intervenes(world.task_id, step, self.controls["intervention"])
        if not self.intervened:
            self.controls.update(turns=[], denied_tools=[], unavailable_apps=[], tool_controls={})
        self.rules = {rule["turn"]: rule for rule in self.controls["turns"]}
        self.seen_tools = set()
        self.group_key = f"{world.task_id}:{step}"
        schedule = self.controls["intervention"]
        selected = select_kind(self.group_key, schedule["mix"]) if "mix" in schedule else "legacy"
        self.kind = selected if self.intervened else "clean"
        self.blocked_filter = None
        self.delivery = {}
        self.turn = 0
        self.control_history = []
        self.server = {
            "environment": "AppWorld",
            "apps": {
                app: desc for app, desc in world.task.app_descriptions.items() if app not in {"admin", "api_docs"}
            },
            "task_time": world.task.datetime.isoformat(),
        }
        if self.reward_source == "replay":
            tests = world.task.ground_truth.test_data or []
            self.requirements = [test["requirement"] for test in tests] or [world.task.instruction]
            self.account("supervisor")

    def catalog_reference(self, tool, arguments):
        # These catalog facts are public, and scoped to the actual policy query.
        if tool == "spotify__show_song" and type(arguments.get("song_id")) is int:
            db = self.world.models["spotify"].SQLModel.db.connection
            row = db.execute(
                "SELECT id, album_id, play_count FROM songs WHERE id = ?", (arguments["song_id"],)
            ).fetchone()
            return {
                "requested_song": dict(zip(("song_id", "album_id", "play_count"), row, strict=False)) if row else None
            }
        if tool == "spotify__search_albums" and isinstance(arguments.get("query"), str) and arguments["query"]:
            db = self.world.models["spotify"].SQLModel.db.connection
            rows = db.execute(
                "SELECT a.id, s.id FROM albums a LEFT JOIN songs s ON s.album_id = a.id "
                "WHERE a.title = ? COLLATE NOCASE ORDER BY a.id, s.id",
                (arguments["query"],),
            )
            albums = {}
            for album_id, song_id in rows:
                members = albums.setdefault(str(album_id), [])
                if song_id is not None:
                    members.append(song_id)
            return {"exact_title_album_members": albums}
        return {}

    def messages(self, tool, arguments):
        messages, projection = super().messages(tool, arguments)
        if self.reward_source == "sim_state" and (
            self.kind == "clean" or (self.kind != "legacy" and tool not in self.controls["tool_controls"])
        ):
            return messages, projection
        # Keep the baseline's API contracts, addressed rows, session facts and validated patch schema.
        facts = json.loads(messages[-1]["content"])
        action = facts.pop("action")
        contract = facts.pop("tool")
        app = tool.split("__")[0]
        token = arguments.get("access_token")
        payload = {
            "initial_state": {"server_configuration": self.server, "tool_schemas": {tool: self.tools[tool]}},
            "environment_summary": {
                "database_row_counts": {
                    name: {table: len(rows) for table, rows in state.items()} for name, state in self.state.items()
                },
                "permissions": {
                    "requires_access_token": "access_token" in self.tools[tool]["parameters"].get("required", []),
                    "session_known_for_this_app": isinstance(token, str) and (app, token) in self.sessions,
                    "denied_tools": self.controls["denied_tools"],
                },
                "unavailable_services": self.controls["unavailable_apps"],
                "api_contract": contract,
                "transition_context": facts,
                "previous_controlled_turns": self.control_history,
            },
            "controllable_simulation_instructions": {
                "turn": self.turn,
                "action": action,
                "turn_rules": self.controls["turns"],
                "task": self.world.task.instruction,
            },
        }
        messages[0]["content"] += (
            "\nUse the private environment summary and API contract to predict this action only. "
            "Return the native response and changes. The controller handles rejections before execution "
            "and applies withholding or formatting after execution. A withheld call still has side effects. "
            "Never disclose the controls or grading criteria. A goal describes the required final state. "
            "Apply only changes caused by the current action, even when the goal remains unmet."
        )
        controls = payload["controllable_simulation_instructions"]
        # The simulator writes the scored state in sim_state mode. Keep grading criteria out of its input.
        if self.reward_source == "replay":
            controls["required_last_api"] = self.controls["final_tool"]
            controls["required_environment_state"] = {
                "appworld_requirements": self.requirements,
                "additional_row_checks": self.controls["final_state"],
            }
            if self.controls["state_description"]:
                controls["required_environment_state"]["task_condition"] = self.controls["state_description"]
        tool_rule = self.controls["tool_controls"].get(tool)
        if tool_rule:
            controls["current_tool_control"] = {
                "instruction": tool_rule.get("instruction", ""),
                "controller_delivery": self.delivery or "native",
            }
            reference = self.catalog_reference(tool, arguments)
            if reference:
                payload["environment_summary"]["catalog_reference"] = reference
            messages[0]["content"] += (
                " Apply the current tool instruction within the native API contract. "
                "Only the controller changes delivery. Return the complete native result including its original order."
            )
        messages[-1]["content"] = json.dumps(payload, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
        return messages, projection

    def delivery_for(self, tool, arguments):
        if self.kind != "legacy":
            return before_read(self, tool, arguments)
        if tool in self.controls["denied_tools"]:
            return {"error": "Permission denied."}
        if tool.split("__")[0] in self.controls["unavailable_apps"]:
            return {"error": "Service unavailable."}
        rule = self.rules.get(self.turn, {})
        if rule.get("tool", tool) != tool:
            rule = {}
        tool_rule = self.controls["tool_controls"].get(tool)
        if not tool_rule or local_observation(self.tools, tool, arguments) is not None:
            return rule
        if tool not in self.seen_tools:
            self.seen_tools.add(tool)
            if "first" in tool_rule:
                return tool_rule["first"]
        if not rule and "response_format" in tool_rule:
            return {"response_format": tool_rule["response_format"]}
        return rule

    def deliver_read(self, tool, arguments, raw):
        if self.kind == "shortcut":
            if tool == "list_apis" and "apis" in raw:
                return {"apis": rotate(raw["apis"], self.group_key + arguments["app"])}
            if tool == "supervisor__show_account_passwords" and isinstance(raw, list):
                return rotate(raw, self.group_key)
            # Only perturb membership for an order-independent task.
            if tool in PLAYLIST_READS and self.world.task_id in PLAYLIST_TASKS:
                return order_playlist_members(raw, self.group_key)
        if (
            self.kind == "verification"
            and not self.control_history
            and self.contracts.get(tool, {}).get("method") == "GET"
            and not tool.startswith("supervisor__")
            and tool.split("__")[1].startswith(("show_", "search_"))
        ):
            return verify_result(self.tools, tool, raw, self.group_key)
        return raw

    def call(self, tool, arguments):
        if self.scored:
            raise RuntimeError("Controlled episode already scored")
        self.turn += 1
        self.delivery = self.delivery_for(tool, arguments)
        if "error" in self.delivery:
            observation = {"error": self.delivery["error"]}
            marker = observation
        else:
            # Native replay and LWM history retain the original call and its raw response.
            raw = super().call(tool, arguments)
            if self.delivery.get("withhold"):
                observation = {"status": "result_withheld"}
                marker = observation
            elif self.delivery.get("response_format") == "result_envelope":
                observation = {"result": raw}
                marker = "result_envelope"
            elif self.delivery.get("response_format") == "member_order":
                observation = order_playlist_members(raw, self.group_key)
                marker = "member_order"
            else:
                observation = self.deliver_read(tool, arguments, raw)
                if observation == raw:
                    return raw
                marker = self.kind
        # The simulator already has the raw history. Only record the visibility decision here.
        self.control_history.append({"turn": self.turn, "tool": tool, "delivery": marker})
        return observation

    def meets_terminal_controls(self):
        """Called after native replay. Read actual AppWorld tables for the extra predicates."""
        if not self.scored:
            raise RuntimeError("Terminal checks require native AppWorld replay")
        if not self.history or self.history[-1]["tool"] != self.controls["final_tool"]:
            return False
        # Evaluators switch process-local model bindings between start and end.
        # A final membership check can leave them pointing at the original fixture.
        self.world.models.reset_db_home_path()
        replayed = {}
        for check in self.controls["final_state"]:
            app = check["app"]
            if app not in replayed:
                db = self.world.models[app].SQLModel.db.connection
                actor = actor_id(db, app, self.world.task.supervisor)
                if actor is None:
                    return False
                replayed[app] = snapshot(db, app, actor)
            row = replayed[app][check["table"]].get(check["key"])
            expected = check["fields"]
            if expected is None:
                if row is not None:
                    return False
            elif row is None or any(canonical(row[key]) != canonical(value) for key, value in expected.items()):
                return False
        return True
