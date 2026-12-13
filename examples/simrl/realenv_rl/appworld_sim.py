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

"""AgentWorld observations and state transitions for AppWorld training."""

import json
import logging
import math
import os
import time
from functools import lru_cache
from pathlib import Path
from random import SystemRandom

from .appworld_prompt import (
    external_like_id,
    funding_card_at_start,
    funding_card_id,
    tool_contracts,
    transaction_visibility_at_start,
)
from .appworld_response import response_context
from .appworld_state import (
    TABLES,
    action_context,
    actor_id,
    apply_patch,
    canonical,
    fields,
    next_ids,
    row_patch,
    snapshot,
)
from .appworld_tools import local_observation
from .eval_state import CONTRACT_PROMPTS, invalid_constant, make_messages, response_format, unique_fields
from .lwm_env import DEFAULT_MODEL, TransientSimulatorError, complete_chat

logger = logging.getLogger(__name__)
LWM_RETRY_DELAY_MAX = 2.0
retry_rng = SystemRandom()


def simulator_config(
    url="http://127.0.0.1:8000/v1",
    model=DEFAULT_MODEL,
    timeout=180,
    max_tokens=8192,
    thinking_budget=1024,
    prompt="appworld-contract",
    history_chars=32000,
    reward_source="sim_state",
    retries=0,
):
    if not 0 <= thinking_budget < max_tokens or not math.isfinite(timeout) or timeout <= 0:
        raise ValueError("SimRL requires 0 <= thinking budget < completion limit and a positive timeout")
    if reward_source not in {"sim_state", "replay"}:
        raise ValueError(f"Unknown AppWorld SimRL reward source: {reward_source}")
    if prompt not in CONTRACT_PROMPTS:
        raise ValueError(f"Unknown AppWorld simulator prompt: {prompt}")
    if history_chars < 0:
        raise ValueError("SimRL requires a non-negative simulator history budget")
    if type(retries) is not int or retries < 0:
        raise ValueError("SimRL requires a non-negative integer number of LWM retries")
    return dict(
        url=url,
        model=model,
        timeout=timeout,
        max_tokens=max_tokens,
        thinking_budget=thinking_budget,
        presence_penalty=0,
        prompt=prompt,
        history_chars=history_chars,
        reward_source=reward_source,
        retries=retries,
    )


@lru_cache(maxsize=1)
def contracts(data):
    # Workers may stage the DBs separately from the installed AppWorld API source.
    import appworld.apps

    source = Path(appworld.apps.__file__).resolve().parent
    return tool_contracts(data, include_messages=True, source=source)


class SimulatedEpisode:
    def __init__(self, world, tools, config):
        self.world = world
        self.tools = tools
        self.config = config
        self.reward_source = config.get("reward_source", "sim_state")
        if self.reward_source not in {"sim_state", "replay"}:
            raise ValueError(f"Unknown AppWorld SimRL reward source: {self.reward_source}")
        self.contracts = contracts((Path(os.environ["APPWORLD_ROOT"]) / "data").resolve())
        self.initial = {}
        self.state = {}
        self.actors = {}
        self.counters = {}
        self.touched_files = set()
        self.history = []
        self.sessions = {}
        self.scored = False
        self.invalid_outputs = 0
        # LWM round trips actually issued for this episode. local_observation() short-circuits
        # some tools without touching the simulator, so this is below the policy's turn count
        # and is the quantity that multiplies against simulator throughput to give step time.
        self.lwm_calls = 0

    def account(self, app):
        if app not in self.actors:
            db = self.world.models[app].SQLModel.db.connection
            actor = actor_id(db, app, self.world.task.supervisor)
            if actor is not None:
                self.initial[app] = self.state[app] = snapshot(db, app, actor)
                self.counters[app] = next_ids(db, app)
            self.actors[app] = actor
        return self.actors[app]

    def context(self, app, api, arguments):
        db = self.world.models[app].SQLModel.db.connection
        actor, state = self.actors[app], self.state[app]
        context = action_context(db, app, actor, arguments)
        if app == "spotify" and "playlist_id_exists" in context:
            key = str(arguments["playlist_id"])
            if key in self.initial[app]["playlists"] or key in state["playlists"]:
                context["playlist_id_exists"] = key in state["playlists"]
                songs = []
                for membership in state["playlist_songs"]:
                    playlist_id, _, song_id = membership.partition("/")
                    if playlist_id == key and song_id.isascii() and song_id.isdigit():
                        songs.append(int(song_id))
                context["playlist_song_ids"] = songs
        action = {"name": api, "arguments": arguments}
        extra, _ = response_context(db, actor, action, state, context)
        if "resolved_path" in extra:
            home = context.get("home_directory_path")
            path = extra["resolved_path"]
            if home and path.startswith(home):
                path = "~/" + path[len(home) :]
            if path in self.touched_files:
                extra.pop("file_metadata", None)
        return context, extra

    def setup_facts(self, app, api):
        supervisor = self.world.models["supervisor"]
        if api == "login" or (app == "supervisor" and api == "show_account_passwords"):
            passwords = [
                p.to_dict(humanize=True)
                for p in supervisor.AccountPassword.all()
                if app == "supervisor" or p.account_name == app
            ]
            return {"account_passwords_at_task_start": passwords, "supervisor_profile": self.world.task.supervisor}
        if app == "supervisor":
            if api == "show_profile":
                return {"profile": supervisor.Supervisor.all()[0].to_dict(humanize=True)}
            if api == "show_active_task":
                return {"instruction": self.world.task.instruction}
            models = {"show_addresses": supervisor.Address, "show_payment_cards": supervisor.PaymentCard}
            if api in models:
                return {"records": [r.to_dict(humanize=True) for r in models[api].all()]}
        return {}

    def messages(self, tool, arguments):
        app, api = tool.split("__", 1)
        token = arguments.get("access_token")
        prompt_args = dict(arguments)
        known_session = isinstance(token, str) and (app, token) in self.sessions
        owner = self.world.task.supervisor.get("phone_number" if app == "phone" else "email")
        owner_session = known_session and owner is not None and self.sessions[app, token] == owner
        if owner_session:
            prompt_args["access_token"] = "<session-token>"
        action = {"name": tool, "arguments": prompt_args}
        clock = self.world.task.datetime.isoformat()
        use_owner_state = "access_token" not in arguments or owner_session
        projected = use_owner_state and app in TABLES and app in self.world.models and self.account(app) is not None
        facts = self.setup_facts(app, api)
        if "access_token" in arguments:
            facts["known_session_for_app"] = known_session
        if projected:
            context, extra = self.context(app, tool, prompt_args)
            row = dict(
                app=app,
                actor_id=self.actors[app],
                action=action,
                state_before=self.state[app],
                next_ids=self.counters[app],
                action_context=context,
                response_context={**extra, **facts},
            )
            target = external_like_id(row)
            visibility = None
            if target is not None:
                initial_row = self.initial[app]["transactions"].get(str(target))
                if initial_row is not None:
                    visibility = "private" if initial_row["private"] else "public"
                else:
                    db = self.world.models[app].SQLModel.db.connection
                    visibility = transaction_visibility_at_start(db, target)
            card_id = funding_card_id(action)
            card = None
            if card_id is not None and "admin" in self.world.models:
                card = funding_card_at_start(
                    self.world.models[app].SQLModel.db.connection,
                    self.world.models["admin"].SQLModel.db.connection,
                    self.actors[app],
                    card_id,
                    clock,
                )
            messages = make_messages(
                {"task_time": clock},
                row,
                self.initial[app],
                paired=True,
                contract=self.contracts[tool],
                task_start_visibility=visibility,
                task_start_card=card,
                contract_variant=self.config.get("prompt", "appworld-contract"),
            )
        else:
            payload = {"task_time": clock, "tool": self.tools[tool], "context": facts, "action": action}
            messages = [
                {
                    "role": "system",
                    "content": "Simulate the AppWorld API response using the tool "
                    "and prior turns. Return JSON with response and an empty changes object.",
                },
                {
                    "role": "user",
                    "content": json.dumps(
                        payload,
                        ensure_ascii=False,
                        separators=(",", ":"),
                        allow_nan=False,
                    ),
                },
            ]
        # Carry information outside the DB projection (e.g. login and catalog reads).
        # Keep the current state and action in the final message even for long episodes.
        # history_chars bounds how much of that replay enters the prompt. It is the largest
        # single lever on simulator latency: measured at 32-way rollout concurrency, cutting
        # the prompt from ~12.6k to ~1.2k tokens raised throughput from 1.04 to 1.86 req/s.
        # The default leaves the prompt unchanged; lowering it trades fidelity for speed.
        budget = self.config.get("history_chars", 32000)
        if self.history and budget > 0:
            recent = []
            size = 0
            for item in reversed(self.history):
                size += len(canonical(item))
                if size > budget:
                    break
                recent.append(item)
            payload = json.loads(messages[-1]["content"])
            # Preserve the payload and history exactly, but append the volatile history instead
            # of prepending it. Prefix caching stops at the first changed token; placing it first
            # prevented reuse of all the stable state/schema content that followed it.
            messages[-1]["content"] = json.dumps(
                {**payload, "recent_simulated_calls": recent[::-1]},
                ensure_ascii=False,
                separators=(",", ":"),
                allow_nan=False,
            )
        return messages, app if projected else None

    def call(self, tool, arguments):
        if self.scored:
            raise RuntimeError("Simulated episode already scored")
        local = local_observation(self.tools, tool, arguments)
        if local is not None:
            return local
        messages, projection = self.messages(tool, arguments)
        cfg = self.config
        attempts = 1 + cfg.get("retries", 0)
        prompt_chars = sum(len(message["content"]) for message in messages)
        for attempt in range(1, attempts + 1):
            self.lwm_calls += 1
            started = time.monotonic()
            try:
                choice = complete_chat(
                    cfg["url"].rstrip("/") + "/chat/completions",
                    cfg["model"],
                    messages,
                    cfg["timeout"],
                    cfg["max_tokens"],
                    os.environ.get("LWM_API_KEY", "EMPTY"),
                    response_format=response_format(projection, True),
                    thinking_token_budget=cfg["thinking_budget"],
                    presence_penalty=cfg["presence_penalty"],
                )
            except TransientSimulatorError as exc:
                if attempt == attempts:
                    raise TransientSimulatorError(
                        f"{tool}: {exc}; exhausted {attempts} LWM attempt(s), prompt_chars={prompt_chars}"
                    ) from exc
                logger.warning("%s: %s. Retrying LWM request (%d/%d).", tool, exc, attempt + 1, attempts)
                # AppWorld seeds the rollout. Use independent jitter for concurrent workers.
                time.sleep(retry_rng.uniform(0.25, LWM_RETRY_DELAY_MAX))
            else:
                elapsed = time.monotonic() - started
                if elapsed >= 30:
                    logger.warning(
                        "Slow LWM reply tool=%s elapsed=%.1fs attempt=%d/%d prompt_chars=%d",
                        tool,
                        elapsed,
                        attempt,
                        attempts,
                        prompt_chars,
                    )
                break
        try:
            if choice.get("finish_reason") != "stop":
                raise ValueError(f"completion ended with {choice.get('finish_reason')}")
            out = json.loads(
                choice["message"]["content"], object_pairs_hook=unique_fields, parse_constant=invalid_constant
            )
            if not isinstance(out, dict) or out.keys() != {"changes", "response"}:
                raise ValueError("expected response and changes")
            response = out["response"]
            if response is not None and not isinstance(response, dict | list):
                raise ValueError("invalid AppWorld response body")
            self.commit(projection, out["changes"])
        except (TypeError, KeyError, ValueError):
            # The policy issued the action even if its simulated observation was lost.
            # Keep it in replay and retain the last valid projected state.
            self.invalid_outputs += 1
            response = {"error": "Simulator could not produce a valid AppWorld transition."}
        app, api = tool.split("__", 1)
        token = arguments.get("access_token")
        if api == "login" and isinstance(response, dict) and isinstance(response.get("access_token"), str):
            self.sessions[app, response["access_token"]] = arguments.get("username")
        if api == "logout" and isinstance(token, str) and response == {"message": "Successfully logged out."}:
            self.sessions.pop((app, token), None)
        self.history.append({"tool": tool, "arguments": arguments, "response": response})
        return response

    def commit(self, app, changes):
        if app is None:
            if changes != {}:
                raise ValueError("unexpected patch outside projected state")
            return
        state = apply_patch(self.state[app], changes, fields(app))
        counters = self.counters[app].copy()
        for table, updates in changes.items():
            if table in counters:
                for key, value in updates.items():
                    if value is not None:
                        if not key.isascii() or not key.isdigit():
                            raise ValueError(f"invalid integer ID in {table}")
                        counters[table] = max(counters[table], int(key) + 1)
        if self.reward_source == "sim_state" and changes:
            from .appworld_sim_db import persist_transition

            delta = row_patch(self.state[app], state)
            if delta:
                persist_transition(self.world, app, self.actors[app], delta, state)
        self.state[app], self.counters[app] = state, counters
        if app == "file_system":
            self.touched_files.update(changes.get("files", {}))

    def seal(self):
        if self.scored:
            raise RuntimeError("Simulated episode already scored")
        self.scored = True

    def replay(self, native_call):
        self.seal()
        native_tokens = {}
        for turn in self.history:
            app, api = turn["tool"].split("__", 1)
            args = turn["arguments"].copy()
            token = args.get("access_token")
            if isinstance(token, str):
                args["access_token"] = native_tokens.get((app, token), token)
            native = native_call(turn["tool"], args)
            simulated = turn["response"]
            if api == "login" and isinstance(simulated, dict) and isinstance(native, dict):
                source, target = simulated.get("access_token"), native.get("access_token")
                if isinstance(source, str):
                    native_tokens.pop((app, source), None)
                    if isinstance(target, str):
                        native_tokens[app, source] = target
