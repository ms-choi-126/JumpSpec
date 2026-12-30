#!/usr/bin/env bash
# One command from nothing to a checked JumpSpec server: install the patched SGLang, then run check.py.
#
#   bash sglang/check.sh --adapter RUN/adapter [--model Qwen/Qwen3.8-27B] [--gpu 0]
#
# SGLANG_DIR   where SGLang and its environment go (default: ./sglang-jumpspec). Needs git, uv and an NVIDIA GPU.
set -euo pipefail
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
BASE=66c73aedf5a377331a89a5c903868017a74d2094
DIR=${SGLANG_DIR:-$PWD/sglang-jumpspec}
if [[ ! -f "$DIR/.installed" ]]; then
  mkdir -p "$DIR"
  if [[ ! -f "$DIR/.patched" ]]; then
    git init -q "$DIR"
    git -C "$DIR" fetch -q --depth 1 https://github.com/sgl-project/sglang "$BASE"
    git -C "$DIR" checkout -q -f FETCH_HEAD
    git -C "$DIR" clean -qfd python test docs      # an interrupted run may have left part of the patch
    git -C "$DIR" apply "$HERE/jumpspec.patch"
    touch "$DIR/.patched"
  fi
  uv venv -q -p 3.12 --allow-existing "$DIR/.venv"
  SGLANG_BUILD_RUST_EXTS=none uv pip install -p "$DIR/.venv/bin/python" -e "$DIR/python"
  touch "$DIR/.installed"
fi
export PATH="$DIR/.venv/bin:$PATH"      # SGLang compiles kernels with the ninja of its environment
exec python "$HERE/check.py" "$@"
