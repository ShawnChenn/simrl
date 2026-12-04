"""Give the AppWorld worker the training step so the control schedule can ramp with progress.

verl's core agent loop does not forward the step to a trajectory. The controlled launcher selects
`ControlledAgentLoopManager` through `actor_rollout_ref.rollout.agent.agent_loop_manager_class`.
"""

from verl.trainer.ppo.v1.agent_loop_tq import AgentLoopManagerTQ, AgentLoopWorkerTQ


class ControlledAgentLoopWorker(AgentLoopWorkerTQ):
    async def _run_agent_loop(self, sampling_params, trajectory, **kwargs):
        extra_info = kwargs.get("extra_info")
        if isinstance(extra_info, dict):
            kwargs["extra_info"] = {**extra_info, "global_step": trajectory["step"]}
        return await super()._run_agent_loop(sampling_params, trajectory, **kwargs)


class ControlledAgentLoopManager(AgentLoopManagerTQ):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.agent_loop_workers_class = ControlledAgentLoopWorker
