#!/usr/bin/env bash
# One command from nothing to a checked JumpSpec server: install the patched SGLang, then run check.py.
#
#   bash integrations/sglang/check.sh --adapter RUN/adapter [--model Qwen/Qwen3.8-27B] [--gpu 0]
#
# SGLANG_DIR   where SGLang and its environment go (default: ./sglang-jumpspec-install). It must be a new folder or one
#              this script made: nothing in any other folder is touched. Needs git, uv, a C++ compiler, the CUDA 13
#              toolkit and an NVIDIA GPU.
set -euo pipefail
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
BASE=66c73aedf5a377331a89a5c903868017a74d2094
DIR=${SGLANG_DIR:-$PWD/sglang-jumpspec-install}
OWNER="$DIR/.jumpspec-install"          # first line: base commit and patch; "patched" and "installed" follow
WANT="$BASE $(git hash-object "$HERE/jumpspec.patch")"

die() { echo "check.sh: $*" >&2; exit 1; }
has() { grep -qx "$1" "$OWNER"; }

# SGLang compiles kernels while it serves, with the first CUDA toolkit it finds in this order
NVCC=$(command -v nvcc || echo /usr/local/cuda/bin/nvcc)
[[ -z "${CUDA_HOME:-${CUDA_PATH:-}}" ]] || NVCC="${CUDA_HOME:-$CUDA_PATH}/bin/nvcc"
CUDA=$("$NVCC" --version 2>/dev/null | sed -n 's/.*release \([0-9]*\)\..*/\1/p') || true
[[ "${CUDA:-0}" -ge 13 ]] || die "SGLang needs the CUDA 13 toolkit. $NVCC is ${CUDA:+from CUDA }${CUDA:-missing}. Set CUDA_HOME to a CUDA 13 toolkit."

command -v "${CXX:-c++}" > /dev/null || die "SGLang needs a C++ compiler (c++, or CXX)."

if [[ -e "$DIR" && ! -f "$OWNER" ]]; then
  [[ -d "$DIR" && -z "$(ls -A "$DIR")" ]] || die "$DIR exists and was not made by this script. Set SGLANG_DIR to a new folder."
fi
if [[ -f "$OWNER" && "$(head -n 1 "$OWNER")" != "$WANT" ]]; then
  die "$DIR holds another version of SGLang or of the patch. Set SGLANG_DIR to a new folder."
fi
mkdir -p "$DIR"
DIR=$(cd "$DIR" && pwd)                 # SGLang runs ninja from another folder, so PATH needs the full path
OWNER="$DIR/.jumpspec-install"
[[ -f "$OWNER" ]] || echo "$WANT" > "$OWNER"
if ! has patched; then                  # only ever runs in a folder this script made
  rm -rf "$DIR/src"                     # what an interrupted run left behind
  git init -q "$DIR/src"
  git -C "$DIR/src" fetch -q --depth 1 https://github.com/sgl-project/sglang "$BASE"
  git -C "$DIR/src" checkout -q FETCH_HEAD
  git -C "$DIR/src" apply "$HERE/jumpspec.patch"
  echo patched >> "$OWNER"
fi
git -C "$DIR/src" apply -R --check "$HERE/jumpspec.patch" 2> /dev/null || die "files in $DIR/src have changed since the patch was applied. Set SGLANG_DIR to a new folder."
PYTHON="$DIR/.venv/bin/python"
if ! has installed; then
  uv venv -q -p 3.12 --allow-existing "$DIR/.venv"
  SGLANG_BUILD_RUST_EXTS=none uv pip install -p "$PYTHON" -e "$DIR/src/python"
  echo installed >> "$OWNER"
fi
"$PYTHON" -P - "$DIR/src/python" <<'P' || die "the environment in $DIR does not use its own patched SGLang."
import pathlib, sys
from sglang.srt.speculative import jumpspec_config
sys.exit(not pathlib.Path(jumpspec_config.__file__).resolve().is_relative_to(pathlib.Path(sys.argv[1]).resolve()))
P
export PATH="$DIR/.venv/bin:$PATH"      # SGLang compiles kernels with the ninja of its environment
exec "$PYTHON" "$HERE/check.py" "$@"
