#!/usr/bin/env bash
# Install the official worker separately from the GPU trainer.
set -euo pipefail
here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
runtime=${APPWORLD_RUNTIME:-${XDG_DATA_HOME:-$HOME/.local/share}/verl/appworld-42b5bcf}
mkdir -p "$runtime"
runtime=$(cd "$runtime" && pwd)
src="$runtime/upstream"
revision=42b5bcf3cd334fee33f0c37c02070a9f5807add5

if [[ ! -d "$src/.git" ]]; then
    GIT_LFS_SKIP_SMUDGE=1 git clone --no-checkout https://github.com/StonyBrookNLP/appworld.git "$src"
fi
cd "$src"
# A clone interrupted before its first checkout already has HEAD but no index.
if [[ ! -f $(git rev-parse --git-path index) ]]; then
    GIT_LFS_SKIP_SMUDGE=1 git checkout --detach "$revision"
fi
if [[ $(git rev-parse HEAD) != "$revision" ]]; then
    echo "Expected AppWorld $revision in $src. Choose an empty APPWORLD_RUNTIME to install another copy." >&2
    exit 1
fi
stage=$(mktemp -d "$runtime/.setup-XXXXXXXX")
trap 'rm -rf -- "$stage"' EXIT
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

if [[ ! -x "$runtime/.venv/bin/python" ]]; then
    uv venv --python "${APPWORLD_BASE_PYTHON:-3.12}" "$runtime/.venv"
fi
python="$runtime/.venv/bin/python"
uv pip install --python "$python" -r "$here/requirements.lock.txt"
uv pip install --python "$python" --no-deps --editable "$src"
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
