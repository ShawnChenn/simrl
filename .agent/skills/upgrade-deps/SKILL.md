---
name: upgrade-deps
description: Upgrade, downgrade or re-pin Python packages managed by verl's universal uv.lock, or test a temporary version in a uv environment.
---

### Locate the effective pin

Read [pyproject.toml](../../../pyproject.toml) and the [environment driver](../../../manage_envs.py) in the target checkout. The [installation guide](../../../docs/start/install.rst) describes the workflow. Resolve any differences in version examples against the active manifest.

- Search for the distribution name in base dependencies, optional extras and nested shared extras. Inspect `[tool.uv]` overrides, environment markers and conflicts before editing. A project-wide override can defeat a change in one extra.
- Update matching constraints across the affected backends. Preserve deliberate differences between mutually exclusive environments, including CPU and GPU sources.
- Check `[tool.uv.sources]` and any `[[tool.uv.dependency-metadata]]` entries. For a Git dependency, keep its revision and declared metadata in sync. For wheelhouse packages such as FlashAttention, verify the selected index has compatible builds for the target Python, CUDA, torch and architectures.
- When an inference backend changes torch requirements, check the shared GPU torch, torchvision and torchaudio pins, the CUDA index and any ABI-specific extra names together.

### Regenerate and verify

Use one generated `uv.lock` across all backends. From the repository root, choose a compatible combination that exercises the change. For example, for a vLLM update run

```bash
python manage_envs.py list
python manage_envs.py lock
python manage_envs.py sync vllm fsdp
python manage_envs.py run vllm fsdp -- python -c "import vllm; print(vllm.__version__)"
```

Review the lock diff for unexpected changes and check the platforms declared in `[tool.uv].environments`. Report which combinations and architectures were actually tested. Keep the manifest and generated lockfile together in the change.

For CUDA runtime changes, compare the resolved NVIDIA wheels with [the CUDA Dockerfile](../../../docker/Dockerfile.uv.cu130). Follow its package-specific alignment comments, including NVSHMEM. System NCCL Debian build suffixes are independent of Python wheel versions. Verify available system packages before changing image arguments.

### Temporary trial

For a one-off experiment in an existing activated disposable environment, use `uv pip install 'vllm==<version>'` with the requested package and version. Explain that a subsequent sync can revert the trial. Leave the manifest and lockfile unchanged.
