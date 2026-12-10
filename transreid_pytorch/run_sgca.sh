#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"

mode=${1:?Specify train or test}
dataset=${2:?Specify night600 or nightreid}
variant=${3:-E2}
case "$dataset" in night600|nightreid) ;; *) echo "Unknown dataset: $dataset" >&2; exit 2;; esac
case "$mode" in train|test) ;; *) echo "Unknown mode: $mode" >&2; exit 2;; esac
shift 2
if [[ $# -gt 0 ]]; then shift; fi

case "$variant" in
    E0) flags=(SGCA.ENABLED False) ;;
    E1) flags=(SGCA.KV_SOURCE rgb) ;;
    E2) flags=() ;;
    E3) flags=(SGCA.SHUFFLE_STRUCTURE True) ;;
    E4) flags=(SGCA.ATTENTION_TYPE spatial) ;;
    E5) flags=(SGCA.LAYERS '[1,2,3,4]') ;;
    E6) flags=(SGCA.LAYERS '[5,6,7,8]') ;;
    E7) flags=(SGCA.LAYERS '[9,10,11,12]') ;;
    *) echo "Unknown variant: $variant" >&2; exit 2 ;;
esac
out="/root/data/sgca_reid/$dataset/$variant"
test_flags=()
if [[ "$mode" == test ]]; then test_flags=(TEST.WEIGHT "$out/transformer_120.pth" MODEL.PRETRAIN_CHOICE none); fi
exec "${PYTHON:-/root/miniconda3/envs/QREID/bin/python}" -u "$mode.py" --config_file "configs/sgca/$dataset.yml" \
     "${flags[@]}" OUTPUT_DIR "$out" "${test_flags[@]}" "$@"
