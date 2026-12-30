#!/usr/bin/env bash
# Train the Qwen3.8-27B adapter: three epochs, one cosine cycle each.
#
#   SNAP=<target snapshot> DATA=<corpus dir> RUN=<output dir> bash train.sh configs     # once
#   RUN=<output dir> bash train.sh epoch1                                               # then epoch2_3
#   RUN=<output dir> bash train.sh epoch2_3
#   RUN=<output dir> bash train.sh export                                               # RUN/adapter
#
# NPROC          GPUs per node (default: all). The number of GPUs must divide 32.
# NNODES, NODE_RANK, RDZV_ENDPOINT   more than one node: run the same command on every node, RUN on a shared disk.
# JUMPSPEC_SPEED on (default): compiled layers and larger chunks. nocompile or off if torch.compile fails.
#
# A step that was interrupted continues from its last checkpoint when the same command is run again.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}" JUMPSPEC_SPEED="${JUMPSPEC_SPEED:-on}"
RUN=${RUN:?set RUN to the output directory}
PY=${PY:-python3}

launch() {  # launch CONFIG OUT [trainer arguments]
  local config=$1 out=$2; shift 2
  local nproc=${NPROC:-$(nvidia-smi --list-gpus | wc -l)} rdzv=(--standalone)
  if [[ "${NNODES:-1}" != 1 ]]; then
    rdzv=(--nnodes "$NNODES" --node_rank "${NODE_RANK:?}" --rdzv_backend c10d --rdzv_id jumpspec
          --rdzv_endpoint "${RDZV_ENDPOINT:?set RDZV_ENDPOINT to host:port of node 0}")
  fi
  if compgen -G "$out/ckpt-*/trainer.pt" > /dev/null; then set -- --resume; fi
  "$PY" -m torch.distributed.run "${rdzv[@]}" --nproc_per_node "$nproc" \
    -m jumpspec.train.trainer --config "$config" --out "$out" "$@"
}

newest() { ls -d "$1"/ckpt-*[0-9] | tail -1; }

case "${1:-}" in
  configs)
    "$PY" -m jumpspec.train.make_configs --target-snapshot "${SNAP:?}" --train-data "${DATA:?}/train" \
      --heldout-data "$DATA/heldout" --out-dir "$RUN/configs" ;;
  smoke) launch "$RUN/configs/smoke.json" "$RUN/smoke" ;;       # 20 steps
  epoch1) launch "$RUN/configs/epoch1.json" "$RUN/epoch1" ;;
  epoch2_3) launch "$RUN/configs/epoch2_3.json" "$RUN/epoch2_3" --continue-from "$(newest "$RUN/epoch1")" ;;
  export) "$PY" -m jumpspec.train.export --ckpt "$(newest "$RUN/epoch2_3")" --out "$RUN/adapter" ;;
  *) sed -n '2,15p' "${BASH_SOURCE[0]}" >&2; exit 2 ;;
esac
