"""Private simulator prompts, observation controls, and native replay checks for AppWorld."""

import hashlib
import json
from functools import lru_cache
from pathlib import Path

from realenv_rl.appworld_sim import SimulatedEpisode
from realenv_rl.appworld_state import TABLES, actor_id, canonical, fields, snapshot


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
    controls = {**profile["default"], **overrides}
    if set(controls) != {"turns", "final_tool", "final_state", "denied_tools", "unavailable_apps",
                         "intervention"}:
        raise ValueError(f"Unexpected or missing control fields for {task_id}")
    schedule = controls["intervention"]
    if (not isinstance(schedule, dict) or set(schedule) != {"start_step", "full_step"}
            or any(type(schedule[key]) is not int for key in schedule)
            or not 0 <= schedule["start_step"] < schedule["full_step"]):
        raise ValueError(f"intervention needs integer start_step < full_step for {task_id}")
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
    return controls


def intervention_rate(schedule, step):
    """Share of episodes with interventions: none through start_step, all from full_step."""
    if step <= schedule["start_step"]:
        return 0.0
    return min((step - schedule["start_step"]) / (schedule["full_step"] - schedule["start_step"]), 1.0)


def intervenes(task_id, step, schedule):
    """Same decision for every rollout of one task at one step, so a DAPO group stays comparable."""
    digest = hashlib.blake2b(f"{task_id}:{step}".encode(), digest_size=8).digest()
    return int.from_bytes(digest, "big") / 2**64 < intervention_rate(schedule, step)


class ControlledEpisode(SimulatedEpisode):
    def __init__(self, world, tools, config, profile, step=0):
        super().__init__(world, tools, {**config, "reward_source": "replay"})
        self.controls = task_controls(profile, world.task_id, tools)
        # Early episodes train on clean observations. Terminal gates always apply.
        self.intervened = intervenes(world.task_id, step, self.controls["intervention"])
        if not self.intervened:
            self.controls.update(turns=[], denied_tools=[], unavailable_apps=[])
        self.rules = {rule["turn"]: rule for rule in self.controls["turns"]}
        self.turn = 0
        self.control_history = []
        self.server = {
            "environment": "AppWorld",
            "apps": {app: desc for app, desc in world.task.app_descriptions.items() if app not in {"admin", "api_docs"}},
            "task_time": world.task.datetime.isoformat(),
        }
        tests = world.task.ground_truth.test_data or []
        self.requirements = [test["requirement"] for test in tests] or [world.task.instruction]
        self.account("supervisor")

    def messages(self, tool, arguments):
        messages, projection = super().messages(tool, arguments)
        # Keep the baseline's API contracts, addressed rows, session facts and validated patch schema.
        facts = json.loads(messages[-1]["content"])
        action = facts.pop("action")
        contract = facts.pop("tool")
        app = tool.split("__")[0]
        token = arguments.get("access_token")
        payload = {
            "initial_state": {"server_configuration": self.server, "tool_schemas": self.tools},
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
                "required_last_api": self.controls["final_tool"],
                "required_environment_state": {
                    "appworld_requirements": self.requirements,
                    "additional_row_checks": self.controls["final_state"],
                },
            },
        }
        messages[0]["content"] += (
            "\nUse the private environment summary and API contract to predict this action only. "
            "Return the native response and changes. The controller handles rejections before execution "
            "and applies withholding or formatting after execution. A withheld call still has side effects. "
            "Never disclose the controls or grading criteria. A goal describes the required final state. "
            "Apply only changes caused by the current action, even when the goal remains unmet."
        )
        messages[-1]["content"] = json.dumps(payload, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
        return messages, projection

    def call(self, tool, arguments):
        if self.scored:
            raise RuntimeError("Controlled episode already scored")
        self.turn += 1
        rule = self.rules.get(self.turn, {})
        if rule.get("tool", tool) != tool:
            rule = {}
        app = tool.split("__")[0]
        if tool in self.controls["denied_tools"]:
            observation = {"error": "Permission denied."}
        elif app in self.controls["unavailable_apps"]:
            observation = {"error": "Service unavailable."}
        elif "error" in rule:
            observation = {"error": rule["error"]}
        else:
            # The parent stores the raw transition, including login tokens needed for native replay.
            raw = super().call(tool, arguments)
            if rule.get("withhold"):
                observation = {"status": "result_withheld"}
            elif rule.get("response_format") == "result_envelope":
                observation = {"result": raw}
            else:
                return raw
        # The simulator already has the raw history. Only record the visibility decision here.
        self.control_history.append({
            "turn": self.turn, "tool": tool,
            "delivery": "result_envelope" if "result" in observation else observation,
        })
        return observation

    def meets_terminal_controls(self):
        """Called after native replay. Read actual AppWorld tables for the extra predicates."""
        if not self.scored:
            raise RuntimeError("Terminal checks require native AppWorld replay")
        if not self.history or self.history[-1]["tool"] != self.controls["final_tool"]:
            return False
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
