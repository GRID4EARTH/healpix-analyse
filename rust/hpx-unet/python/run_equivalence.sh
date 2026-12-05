#!/usr/bin/env bash
# Equivalence of hpx-unet with the PyTorch layers of healpix-analyse (needs a GPU,
# PyTorch, healpix-analyse and healpy):  bash python/run_equivalence.sh WORKDIR
set -euo pipefail
W=${1:?work directory}
HERE=$(cd "$(dirname "$0")" && pwd)
BIN=${BIN:-$HERE/../target/release/hpx-unet}
python "$HERE/export_geometry.py" --out "$W/geom" --nside 32 --levels 5 --kernel 3 5 --gauges 1 2 4 \
    --gauge-type phi projected_ref --weight-norm l1 l2 --graph --flat
CUDA_VISIBLE_DEVICES= python "$HERE/make_reference.py" --double --out "$W/cases" --geometry "$W/geom"
"$BIN" verify "$W"/cases/*/case.json
