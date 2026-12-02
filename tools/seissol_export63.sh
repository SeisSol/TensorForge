#!/usr/bin/env bash
# SPDX-FileCopyrightText: 2026 SeisSol Group
#
# SPDX-License-Identifier: MIT

# The seissol63 captures (bench/data/seissol63/<backend>/<tag>.json.xz): the first set's configurations and
# orders 7 and 8, recorded from seissol63 (e791276e, yateto d490d625) with each backend's build settings, as its
# CMake passes them to generate.py (cmake/process_users_input.cmake: PREMULTIPLY_FLUX on for NVIDIA and AMD
# devices, DR_QUAD_RULE dunavant, PLASTICITY_METHOD sq, MEMORY_LAYOUT auto; TensorForge appended to the gemm
# tools, so tensorforge.xml).  SEISSOL63 names the checkout (or a copy of its codegen and submodules/yateto).
# --member-order iteration: the set numbers a family's members as they were recorded, in the order yateto hands
# them over (tools/bench/README.md), not as SeisSol does.

SEISSOL63=${SEISSOL63:?set SEISSOL63 to a seissol63 checkout}
OUTDIR=bench/data/seissol63
SOURCE_BASE="SeisSol codegen (seissol63 e791276e) through yateto d490d625, interface 7; recorded by tools/seissol_export.py"

export_one() {   # backend equation solver order precision mechanisms simcount
  local backend=$1 eq=$2 solver=$3 order=$4 precision=$5 mechanisms=$6 simcount=$7 device
  case $backend in
    cuda) device=(--arch nvidia:cuda:sm_90a --host neon --premultiply-flux on) ;;
    oneapi) device=(--arch intel:oneapi:pvc --host skx --premultiply-flux off) ;;
  esac
  mkdir -p $OUTDIR/$backend
  local out=$OUTDIR/$backend/$eq-$order-$precision-s$simcount.json
  SEISSOL_CODEGEN=$SEISSOL63/codegen python seissol_export.py $eq $solver $order $precision $out \
    --mechanisms $mechanisms --simcount $simcount "${device[@]}" --plasticity sq --dr-quad dunavant \
    --mem-layout auto --gemm-tools Eigen,TensorForge --yateto $SEISSOL63/submodules/yateto \
    --source "$SOURCE_BASE with the $backend build's settings" --member-order iteration --pretty &&
    xz -T1 -9 -f $out
}

for backend in cuda oneapi; do
  for order in 3 4 5 6 7 8; do
    for precision in s d; do
      export_one $backend elastic linearck $order $precision 0 1
      export_one $backend viscoelastic linearckanelastic $order $precision 3 1
    done
  done
  for order in 3 4; do
    for precision in s d; do
      export_one $backend elastic linearck $order $precision 0 8
    done
  done
done
