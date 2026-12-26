#!/usr/bin/env bash
# SPDX-FileCopyrightText: 2026 SeisSol Group
#
# SPDX-License-Identifier: MIT

# The first captures (bench/data/<tag>.json.xz): the exporter's defaults, its first settings, with a family's
# members numbered in the order yateto hands them over, as they were recorded (--member-order iteration;
# tools/bench/README.md).

OUTDIR=bench/data

export_one() {   # equation solver order precision mechanisms simcount
  local out=$OUTDIR/$1-$3-$4-s$6.json
  python seissol_export.py $1 $2 $3 $4 $out --mechanisms $5 --simcount $6 --member-order iteration --pretty &&
    xz -T1 -9e -f $out
}

for order in 3 4 5 6; do
  for precision in s d; do
    export_one elastic linearck $order $precision 0 1
    export_one viscoelastic linearckanelastic $order $precision 3 1
  done
done
for order in 3 4; do
  for precision in s d; do
    export_one elastic linearck $order $precision 0 8
  done
done
