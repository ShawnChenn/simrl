#!/usr/bin/env bash
# C++ runtime fix for serving Qwen-AgentWorld with vLLM in the lwm Conda env.
#
# FlashInfer JIT-compiles the Gated DeltaNet (GDN) prefill kernel against the
# Conda libstdc++ (needs GLIBCXX_3.4.32). The host libstdc++.so.6 stops at
# GLIBCXX_3.4.30, and torch's RUNPATH makes the loader pick the host copy before
# the kernel is dlopen'ed, so the first generation request fails with:
#   version `GLIBCXX_3.4.32' not found (required by .../gdn_prefill_sm90.so)
# Preloading the Conda runtime makes vLLM and every worker it spawns use it.
#
# Usage:
#   source vllm_runtime_env.sh                  # before a hand-typed `vllm serve`
#   bash vllm_runtime_env.sh --check            # verify only
#   bash vllm_runtime_env.sh -- <cmd> [args...] # run one command with the fix
# LWM_VLLM_LIBDIR overrides the Conda lib dir (default: the lwm env).

_lwm_vllm_runtime_setup() {
  local code libdir py resolved

  code="$(cd "$(dirname "$(realpath "${BASH_SOURCE[0]}")")/../../.." && pwd)"
  libdir="${LWM_VLLM_LIBDIR:-$code/miniconda3/envs/lwm/lib}"

  if [[ ! -r "$libdir/libstdc++.so.6" || ! -r "$libdir/libgcc_s.so.1" ]]; then
    echo "FATAL: libstdc++.so.6 / libgcc_s.so.1 not found in $libdir" >&2
    return 1
  fi
  if ! grep -aq 'GLIBCXX_3\.4\.32' "$libdir/libstdc++.so.6"; then
    echo "FATAL: $libdir/libstdc++.so.6 lacks GLIBCXX_3.4.32 (FlashInfer GDN kernel needs it)" >&2
    return 1
  fi

  case ":${LD_PRELOAD:-}:" in
    *":$libdir/libstdc++.so.6:"*) ;;
    *) export LD_PRELOAD="$libdir/libgcc_s.so.1:$libdir/libstdc++.so.6${LD_PRELOAD:+:$LD_PRELOAD}" ;;
  esac

  # Confirm a child process really maps the Conda copy; `ldd` on the kernel .so
  # is not enough because it resolves via the kernel's RPATH even when vLLM fails.
  py="$(dirname "$libdir")/bin/python3"
  [[ -x "$py" ]] || py="$(command -v python3)"
  resolved="$("$py" -c '
for line in open("/proc/self/maps"):
    if "libstdc++.so.6" in line:
        print(line.split()[-1])
        break
')" || { echo "FATAL: could not check the C++ runtime in a child process" >&2; return 1; }
  if [[ "$resolved" != "$libdir"/* ]]; then
    echo "FATAL: child process mapped '${resolved:-nothing}', not $libdir/libstdc++.so.6;" \
      "the GLIBCXX_3.4.32 error would recur. Refusing to continue." >&2
    return 1
  fi
  echo "[vllm_runtime_env] preloaded $resolved (GLIBCXX_3.4.32 OK)" >&2
}

if [[ "${BASH_SOURCE[0]}" == "$0" ]]; then
  set -euo pipefail
  case "${1:---check}" in
    --check) _lwm_vllm_runtime_setup ;;
    --) shift; _lwm_vllm_runtime_setup; exec "$@" ;;
    *) echo "usage: $0 [--check | -- <cmd> [args...]]" >&2; exit 2 ;;
  esac
else
  _lwm_vllm_runtime_setup
fi
unset -f _lwm_vllm_runtime_setup
