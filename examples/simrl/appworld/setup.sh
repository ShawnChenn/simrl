#!/usr/bin/env bash
# Install the official worker separately from the GPU trainer.
set -euo pipefail
here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
runtime=${APPWORLD_RUNTIME:-${XDG_DATA_HOME:-$HOME/.local/share}/verl/appworld-42b5bcf}
mkdir -p "$runtime"
runtime=$(cd "$runtime" && pwd)
src="$runtime/upstream"
revision=42b5bcf3cd334fee33f0c37c02070a9f5807add5
upstream_url=https://github.com/StonyBrookNLP/appworld.git

# Serialize checkout replacement and worker installation in this runtime.
exec 9>"$runtime/.setup.lock"
flock 9
stage=$(mktemp -d "$runtime/.setup-XXXXXXXX")
trap 'rm -rf -- "$stage"' EXIT

if [[ ! -d "$src/.git" ]]; then
    clone_from=$upstream_url
elif [[ $(git -C "$src" rev-parse HEAD) != "$revision" ]]; then
    if [[ -n $(git -C "$src" ls-files --cached) ]]; then
        echo "Expected AppWorld $revision in $src. Choose an empty APPWORLD_RUNTIME to install another copy." >&2
        exit 1
    fi
    # An interrupted checkout may contain files from either revision. Keep it as a backup.
    clone_from=$src
else
    clone_from=
fi
if [[ -n "$clone_from" ]]; then
    GIT_LFS_SKIP_SMUDGE=1 git clone --no-checkout "$clone_from" "$stage/upstream"
    git -C "$stage/upstream" remote set-url origin "$upstream_url"
    if ! git -C "$stage/upstream" cat-file -e "$revision^{commit}" 2>/dev/null; then
        git -C "$stage/upstream" fetch --depth=1 origin "$revision"
    fi
    GIT_LFS_SKIP_SMUDGE=1 git -C "$stage/upstream" checkout --detach "$revision"
    if [[ "$clone_from" == "$src" ]]; then
        backup=$(mktemp -d "$runtime/upstream-backup-XXXXXXXX")
        mv -T -- "$src" "$backup/upstream"
        echo "Previous incomplete AppWorld checkout saved in $backup/upstream" >&2
    fi
    mv -T -- "$stage/upstream" "$src"
fi
cd "$src"
# A missing index makes existing sources look untracked. Rebuild only Git metadata.
if [[ ! -f $(git rev-parse --git-path index) ]]; then
    git read-tree HEAD
fi
# Restore missing tracked files while preserving installed bundles and local edits.
git ls-tree -r --name-only -z HEAD | while IFS= read -r -d '' path; do
    if [[ ! -e "$path" && ! -L "$path" ]]; then
        printf '%s\0' "$path"
    fi
done > "$stage/missing"
if [[ -s "$stage/missing" ]]; then
    GIT_LFS_SKIP_SMUDGE=1 git --literal-pathspecs restore --source=HEAD --worktree --ignore-skip-worktree-bits \
        --pathspec-from-file="$stage/missing" --pathspec-file-nul
fi
for bundle in src/appworld/.source/{apps,tests}.bundle generate/.source/{tasks,data}.bundle; do
    digest=$(git show "HEAD:$bundle" | sed -n 's/^oid sha256://p')
    if [[ ! -f "$bundle" ]] || ! printf '%s  %s\n' "$digest" "$bundle" | sha256sum --check --status; then
        curl -fLsS --retry 3 "https://media.githubusercontent.com/media/StonyBrookNLP/appworld/$revision/$bundle" -o "$stage/bundle"
        printf '%s  %s\n' "$digest" "$stage/bundle" | sha256sum --check --status
        mkdir -p -- "${bundle%/*}"
        mv -- "$stage/bundle" "$bundle"
    fi
done

python="$runtime/.venv/bin/python"
if [ "${VERL_USE_UV:-1}" != 0 ] && [ "${DEVICE:-gpu}" = gpu ]; then
    if [[ ! -x "$python" ]]; then
        uv venv --python "${APPWORLD_BASE_PYTHON:-3.12}" "$runtime/.venv"
    fi
    uv pip install --python "$python" -r "$here/requirements.lock.txt"
    uv pip install --python "$python" --no-deps --editable "$src"
else
    if [[ ! -x "$python" ]]; then
        base_python=${APPWORLD_BASE_PYTHON:-3.12}
        [[ "$base_python" =~ ^[0-9]+(\.[0-9]+)?$ ]] && base_python="python$base_python"
        "$base_python" -m venv "$runtime/.venv"
    fi
    # An existing worker environment may have been created without pip.
    "$python" -m pip --version >/dev/null 2>&1 || "$python" -m ensurepip
    "$python" -m pip install -r "$here/requirements.lock.txt"
    "$python" -m pip install --no-deps --editable "$src"
fi
cli="$runtime/.venv/bin/appworld"
"$cli" install --repo
if [[ ! -e "$src/data" ]]; then
    "$cli" download data --version 0.2.0 --root "$stage"
    [[ $(cat "$stage/data/version.txt") == 0.2.0 && -s "$stage/data/datasets/train.txt" ]]
    mv "$stage/data" "$src/data"
fi
if [[ $(cat "$src/data/version.txt") != 0.2.0 || ! -s "$src/data/base_dbs/supervisor.db" ]]; then
    echo "Incomplete AppWorld 0.2.0 data in $src/data" >&2
    exit 1
fi
printf 'APPWORLD_PYTHON=%s\nAPPWORLD_DATA=%s\n' "$python" "$src/data"
