#!/usr/bin/env bash
# Train the Qwen3.8-27B adapter: three epochs, one cosine cycle each.
#
#   SNAP=<target snapshot> DATA=<corpus dir> RUN=<output dir> bash train.sh configs     # once
#   RUN=<output dir> bash train.sh smoke                                                # 20 steps
#   RUN=<output dir> bash train.sh epoch1                                               # then epoch2_3
#   RUN=<output dir> bash train.sh epoch2_3
#   RUN=<output dir> bash train.sh export                                               # RUN/adapter
#   RUN=<output dir> bash train.sh verify             # hash the corpus again (with DATA: a copy of it in DATA)
#
# NPROC          GPUs per node (default: all visible ones). The number of GPUs must divide 32.
# NNODES, NODE_RANK, RDZV_ENDPOINT   more than one node: run the same command on every node, RUN on a shared disk. Rank 0 prints the log.
# JUMPSPEC_SPEED on (default): compiled layers and larger chunks. nocompile or off if torch.compile fails.
#
# Run the same command again after an interruption. It continues from the last checkpoint, or from the start if there
# is none yet.
set -euo pipefail
ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
usage() { sed -n '2,16p' "$ROOT/train.sh" >&2; exit 2; }
[[ -n "${RUN:-}" && -n "${1:-}" ]] || usage
export PYTHONPATH="$ROOT/src${PYTHONPATH:+:$PYTHONPATH}" JUMPSPEC_SPEED="${JUMPSPEC_SPEED:-on}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-8}" TOKENIZERS_PARALLELISM=false
PY=${PY:-python3}

has_checkpoint() {  # the names the trainer gives, not a copy beside them
  compgen -G "$1/ckpt-[0-9][0-9][0-9][0-9][0-9][0-9][0-9][0-9]/trainer.pt" > /dev/null
}

launch() {  # launch CONFIG OUT [trainer arguments]
  local config=$1 out=$2; shift 2
  local nproc=${NPROC:-$("$PY" -c 'import torch; print(torch.cuda.device_count())')} rdzv=(--standalone)
  [[ "$nproc" -gt 0 ]] || { echo "no GPU is visible" >&2; exit 1; }
  if [[ "${NNODES:-1}" != 1 ]]; then
    rdzv=(--nnodes "$NNODES" --node_rank "${NODE_RANK:?}" --rdzv_backend c10d --rdzv_id jumpspec
          --rdzv_endpoint "${RDZV_ENDPOINT:?set RDZV_ENDPOINT to host:port of node 0}")
  fi
  if has_checkpoint "$out"; then set -- --resume; fi
  "$PY" -m torch.distributed.run "${rdzv[@]}" --nproc_per_node "$nproc" \
    -m jumpspec.train.trainer --config "$config" --out "$out" "$@"
}

final() {  # the last checkpoint of a finished step
  local steps dir
  steps=$("$PY" -c 'import json, sys; print(json.load(open(sys.argv[1]))["steps"])' "$RUN/configs/$1.json")
  dir=$(printf '%s/%s/ckpt-%08d' "$RUN" "$1" "$steps")
  [[ -f "$dir/trainer.pt" ]] || { echo "$1 has not finished ($dir is missing). Run: bash train.sh $1" >&2; exit 1; }
  echo "$dir"
}

case "$1" in
  configs)
    "$PY" -m jumpspec.train.make_configs --target-snapshot "${SNAP:?}" --train-data "${DATA:?}/train" \
      --heldout-data "$DATA/heldout" --out-dir "$RUN/configs" ;;
  verify)
    "$PY" -c 'import sys; from jumpspec.train.provenance import verify_run
print(verify_run(sys.argv[1], sys.argv[2]))' "$RUN/configs/epoch1.json" "${DATA:-}" ;;
  smoke) launch "$RUN/configs/smoke.json" "$RUN/smoke" ;;
  epoch1) launch "$RUN/configs/epoch1.json" "$RUN/epoch1" ;;
  epoch2_3)
    from=""
    if ! has_checkpoint "$RUN/epoch2_3"; then from=$(final epoch1); fi
    launch "$RUN/configs/epoch2_3.json" "$RUN/epoch2_3" --continue-from "$from" ;;
  export)
    from=$(final epoch2_3)
    [[ ! -e "$RUN/adapter" ]] || { echo "$RUN/adapter exists. Move it away to export again." >&2; exit 1; }
    "$PY" -m jumpspec.train.export --ckpt "$from" --out "$RUN/adapter" ;;
  *) usage ;;
esac
