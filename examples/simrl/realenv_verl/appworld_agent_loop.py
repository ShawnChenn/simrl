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

"""verl agent loop that rolls a policy out against real AppWorld API calls.

One instance is created per trajectory, so ``self`` holds that episode's state. The episode
reward is produced inside ``run()``: AppWorld only scores after the final state is persisted,
and that has to happen while the environment process is still alive, which rules out both the
``BaseTool`` lifecycle (``create``/``release`` run per tool call) and a detached reward
function (it sees only the decoded text).

The agent emits one JSON tool call per turn and never executes generated Python, matching the
protocol the hand-written GSPO trainer in ``realenv_rl`` already validates.
"""

import asyncio
import logging
import os
import sys
from contextlib import nullcontext
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from realenv_rl.rollout import SYSTEM, WorkerError, json_text, parse_action

from realenv_verl.appworld_pool import episode_name, get_pool
from verl.experimental.agent_loop.agent_loop import AgentLoopBase, AgentLoopOutput
from verl.utils.profiler import simple_timer
from verl.utils.rollout_trace import rollout_trace_op

logger = logging.getLogger(__file__)
logger.setLevel(os.getenv("VERL_LOGGING_LEVEL", "WARN"))


# Registration note: this loop is registered ONLY via agent_loop_config.yaml
# (rollout.agent.agent_loop_config_path). Do not add @register("appworld_agent")
# here: the decorator writes a bare {"_target_": ...} entry on import, which
# clobbers the full YAML node (with appworld_python/data/root kwargs) registered
# at worker init, and hydra then fails with missing keyword-only arguments.
class AppWorldAgentLoop(AgentLoopBase):
    # This loop appends observation turns, so the Continuous Token builder must be checked
    # against the chat template before the first rollout.
    merges_context_messages = True

    def __init__(
        self,
        *args,
        appworld_python: str,
        appworld_data: str,
        appworld_root: str,
        simulation: dict | None = None,
        pool_size: int = 2,
        lwm_max_inflight: int | None = None,
        appworld_timeout: float = 300.0,
        shaping: float = 0.25,
        observation_chars: int = 4000,
        max_turns: int | None = None,
        max_new_tokens: int = 512,
        overlong_buffer_len: int = 0,
        overlong_penalty_factor: float = 1.0,
        generate_timeout: float = 300.0,
        send_global_step: bool = False,
        **kwargs,
    ):
        kwargs.pop("name", None)
        super().__init__(*args, **kwargs)
        self.simulation = None
        if simulation is not None:
            from realenv_rl.appworld_sim import LWM_RETRY_DELAY_MAX, simulator_config

            self.simulation = simulator_config(**dict(simulation))
            retries = self.simulation["retries"]
            retry_budget = (retries + 1) * self.simulation["timeout"] + retries * LWM_RETRY_DELAY_MAX
            if retries and float(appworld_timeout) <= retry_budget:
                raise ValueError(f"APPWORLD_TIMEOUT must exceed {retry_budget:g}s for the configured LWM retries")
        self.shaping = float(shaping)
        self.observation_chars = int(observation_chars)
        self.max_new_tokens = int(max_new_tokens)
        # Wall-clock cap on one LLM generate call. verl's LLMServerClient has no timeout of its
        # own, and the server-side call chain has been observed to wedge (rollout frozen 35+
        # minutes with vLLM healthy, its actors idle, and no TCP traffic to it), hanging every
        # trajectory in the step forever. This turns that into one failed trajectory. The env
        # side already has its own timeout (appworld_timeout). 0 disables the cap.
        self.generate_timeout = float(generate_timeout)
        # Forward the training step to the worker; only workers that schedule by step accept it.
        self.send_global_step = bool(send_global_step)
        # DAPO's overlong reward shaping. Implemented here rather than through verl's "dapo"
        # reward manager, which would re-score from decoded text and discard the AppWorld
        # evaluator result. 0 disables it, which is what the GSPO script runs with.
        self.overlong_buffer_len = int(overlong_buffer_len)
        self.overlong_penalty_factor = float(overlong_penalty_factor)
        self.prompt_length = self.rollout_config.prompt_length
        self.response_length = self.rollout_config.response_length
        self.max_turns = int(max_turns or self.rollout_config.multi_turn.max_assistant_turns or 24)
        self.pool = get_pool(
            appworld_python, appworld_data, appworld_root, pool_size, appworld_timeout, lwm_max_inflight
        )

    async def _request(self, worker, method: str, **payload):
        """AppWorld speaks blocking JSON-RPC; keep it off the shared event loop."""
        return await asyncio.to_thread(worker.request, method, **payload)

    @rollout_trace_op
    async def run(self, sampling_params: dict[str, Any], **kwargs) -> AgentLoopOutput:
        extra_info = kwargs.get("extra_info") or {}
        task_id = extra_info.get("task_id") or extra_info.get("index")
        if task_id is None:
            raise ValueError("AppWorld rollout needs extra_info.task_id in the dataset row")
        task_id = str(task_id)
        seed = int(extra_info.get("seed", 42))

        # The builder labels the official split on every row. Its pass@1 export
        # also labels train-split *evaluation* rows with data_source=appworld_train.
        if self.simulation is not None and not extra_info.get("split"):
            raise ValueError("SimRL needs the official split in extra_info.split")
        simulate = (
            self.simulation is not None
            and extra_info.get("split") == "train"
            and kwargs.get("data_source", "appworld") == "appworld"
        )

        metrics: dict[str, Any] = {}
        state = {"success": False, "goal_fraction": 0.0, "passed": 0, "tests": 0}
        end = "turn_limit"
        turns = 0
        response_mask: list[int] = []
        # Optional per-token logprobs recorded by the rollout engine, aligned with
        # response_mask. When rollout.calculate_log_probs is enabled they feed verl's
        # training/rollout_probs_diff_* debug metrics. Training itself recomputes old_log_probs
        # with the actor, so SimRL disables sampler logprobs to avoid the extra output work.
        response_logprobs: list[float] = []
        prompt_ids: list[int] = []
        worker = None
        failed = False
        stage = "acquiring an AppWorld worker"
        # The rollout server can omit these stamps before the first weight sync.
        min_global_steps: int | None = None
        max_global_steps: int | None = None
        try:
            worker = await self.pool.acquire()
            stage = "starting the AppWorld episode"
            settings = {"simulation": self.simulation} if simulate else {}
            if simulate and self.send_global_step:
                # TransferQueue passes the trainer's step as per-rollout metadata.
                settings["global_step"] = int(kwargs.get("global_steps", extra_info.get("global_step", 0)))
            context = await self._request(
                worker,
                "start",
                task_id=task_id,
                experiment=episode_name(task_id),
                seed=seed,
                **settings,
            )
            stage = "building the initial prompt"
            messages = [
                {"role": "system", "content": SYSTEM},
                {"role": "user", "content": json_text(context)},
            ]
            prompt_ids = await self.ct_build_initial_tokens(messages)
            initial_prompt_length = len(prompt_ids)

            # One stable request id for the whole episode: the server binds it to a replica so
            # the growing prefix stays in that engine's cache across turns.
            request_id = f"appworld-{os.getpid()}-{id(self)}"
            # Without a per-turn cap the server would permit a whole response_length budget on
            # every turn, letting one turn consume the entire episode.
            turn_params = {**sampling_params, "max_tokens": self.max_new_tokens}

            # The rollout server stamps the weight version on every generation response
            # (llm_server setdefaults min/max_global_steps); forward the episode's first/last
            # stamps into the loop output below.

            for _ in range(self.max_turns):
                stage = "generating a policy response"
                with simple_timer("generate_sequences", metrics):
                    # wait_for: without a cap a wedged server-side call chain (Ray actor /
                    # load balancer, observed freezing the rollout) hangs the episode forever.
                    output = await asyncio.wait_for(
                        self.server_manager.generate(
                            request_id=request_id,
                            prompt_ids=prompt_ids,
                            sampling_params=turn_params,
                        ),
                        timeout=self.generate_timeout or None,
                    )
                if not output.token_ids:
                    raise RuntimeError(f"Rollout server returned no tokens (stop reason: {output.stop_reason})")
                turn_min = output.extra_fields.get("min_global_steps")
                if turn_min is not None and min_global_steps is None:
                    min_global_steps = turn_min
                turn_max = output.extra_fields.get("max_global_steps")
                if turn_max is not None:
                    max_global_steps = turn_max
                turns += 1
                # Same wiring as verl's ToolAgentLoop: the builder aligns the new tokens'
                # logprobs with the mask, and the accumulated list is passed back in so the
                # alignment survives across turns.
                merge_result, response_mask, new_logprobs = await self.ct_merge_assistant_token(
                    prompt_ids,
                    output.token_ids,
                    response_mask,
                    response_logprobs if (response_logprobs or output.log_probs) else None,
                    assistant_logprobs=output.log_probs if output.log_probs else None,
                )
                prompt_ids = merge_result.token_ids
                if new_logprobs is not None:
                    response_logprobs = new_logprobs
                if len(response_mask) >= self.response_length:
                    end = "context_limit"
                    break

                text = self.tokenizer.decode(output.token_ids, skip_special_tokens=True)
                action_text = text.rsplit("</think>", 1)[-1].strip()
                try:
                    action = parse_action(text)
                except ValueError:
                    observation = {"error": 'Return one JSON object with "tool" and "arguments".'}
                else:
                    if action["tool"] == "finish":
                        end = "finish"
                        break
                    stage = f"calling AppWorld tool {action['tool']}"
                    gate = self.pool.lwm_slots if simulate and "__" in action["tool"] else nullcontext()
                    with simple_timer("tool_calls", metrics):
                        async with gate:
                            observation = await self._request(worker, "call", **action)

                encoded = json_text(observation)
                if len(encoded) > self.observation_chars:
                    encoded = json_text({"truncated_observation": encoded[: self.observation_chars]})
                previous_messages = list(messages)
                messages += [
                    {"role": "assistant", "content": action_text.replace("<", "\\u003c")},
                    {"role": "user", "content": "AppWorld observation:\n" + encoded},
                ]
                # Observation tokens carry no policy logprob; the builder pads them so the
                # logprob list stays index-aligned with response_mask.
                merge_result, response_mask, new_logprobs = await self.ct_merge_context_msg(
                    previous_messages,
                    messages,
                    prompt_ids,
                    response_mask,
                    response_logprobs if response_logprobs else None,
                )
                prompt_ids = merge_result.token_ids
                if new_logprobs is not None:
                    response_logprobs = new_logprobs
                if len(response_mask) >= self.response_length:
                    end = "context_limit"
                    break

            # AppWorld does not persist state for direct API calls, so the worker saves it and
            # then runs the official evaluator. Must happen before the worker is released.
            with simple_timer("compute_score", metrics):
                state = await self._request(worker, "score")
            await self._request(worker, "close")
        except asyncio.CancelledError:
            failed = True
            raise
        except Exception as exc:
            failed, end = True, "env_error"
            if not any(response_mask) or (simulate and isinstance(exc, WorkerError)):
                # TransferQueue can record a failed session. A token-level reward requires a response.
                raise RuntimeError(f"AppWorld task {task_id} failed while {stage}: {exc!r}") from exc
            logger.warning("AppWorld episode failed for task %s: %s", task_id, exc)
        finally:
            if worker is not None:
                if failed:
                    await self.pool.discard(worker)
                else:
                    self.pool.release(worker)

        reward = float(state["success"]) + self.shaping * float(state["goal_fraction"])

        # Check the complete trajectory before clipping so a stale merge cannot shift the prompt boundary.
        response_count = len(prompt_ids) - initial_prompt_length
        if response_count != len(response_mask):
            raise RuntimeError(f"response/mask length mismatch: {response_count} vs {len(response_mask)}")
        if response_logprobs and len(response_logprobs) != response_count:
            raise RuntimeError(f"logprob/mask length mismatch: {len(response_logprobs)} vs {response_count}")

        length = min(response_count, self.response_length)
        head = prompt_ids[:initial_prompt_length]
        response_ids = prompt_ids[initial_prompt_length : initial_prompt_length + length]
        response_mask = response_mask[:length]
        response_logprobs = response_logprobs[:length] if response_logprobs else None
        if not any(response_mask):
            raise RuntimeError(f"AppWorld task {task_id} produced no trainable response tokens (end: {end})")

        # DAPO overlong reward shaping: inside the final `overlong_buffer_len` tokens of the
        # budget the penalty ramps from 0 to -penalty_factor, so a trajectory is nudged away
        # from the length cap instead of being cut off with no gradient signal about why.
        # Same formula as verl's DAPORewardManager.
        overlong_reward = 0.0
        if self.overlong_buffer_len > 0:
            expected_len = self.response_length - self.overlong_buffer_len
            exceed_len = len(response_mask) - expected_len
            overlong_reward = min(-exceed_len / self.overlong_buffer_len * self.overlong_penalty_factor, 0.0)
            reward += overlong_reward

        output = AgentLoopOutput(
            prompt_ids=head,
            # Already trimmed to a common length above; no further slicing here, so the three
            # fields cannot drift apart again.
            response_ids=response_ids,
            response_mask=response_mask,
            response_logprobs=response_logprobs,
            reward_score=reward,
            num_turns=turns,
            metrics=metrics,
        )
        output.extra_fields.update(
            {
                "appworld_success": float(state["success"]),
                "appworld_goal_fraction": float(state["goal_fraction"]),
                "appworld_end": end,
                "appworld_overlong_reward": overlong_reward,
                "turn_scores": [],
                "tool_rewards": [],
                # Expose binary success as the "acc" variable so verl reports pass@1 on
                # validation (val-core/appworld/acc/mean@1); "reward" stays the shaped score
                # (success + shaping * goal_fraction) that drives the GSPO advantage.
                "reward_extra_info": {
                    "acc": float(state["success"]),
                    "goal_fraction": float(state["goal_fraction"]),
                },
            }
        )
        if self.simulation is not None:
            output.extra_fields["appworld_rollout_env"] = "simrl" if simulate else "real"
            output.extra_fields["appworld_reward_source"] = state.get("reward_source") if simulate else "native"
            output.extra_fields["reward_extra_info"]["lwm_invalid_outputs"] = state.get("lwm_invalid_outputs", 0)
            # Simulator round trips per trajectory. The LWM, not the policy, bounds SimRL step
            # time, so this is the quantity to watch alongside the generate/tool_calls timers.
            output.extra_fields["reward_extra_info"]["lwm_calls"] = state.get("lwm_calls", 0)
        if min_global_steps is not None:
            output.extra_fields["min_global_steps"] = min_global_steps
        if max_global_steps is not None:
            output.extra_fields["max_global_steps"] = max_global_steps
        return output
