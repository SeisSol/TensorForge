# SPDX-FileCopyrightText: 2026 SeisSol Group
#
# SPDX-License-Identifier: MIT
"""The files the mutations are made in, each by the one name the groups have
for it.  A name of a package (`ME_SECTION`) means the one module of it that has
the anchor (`edits.sub`)."""

from pathlib import Path

SRC = Path('src/tensorforge')
INSTR = SRC / 'backend/instructions'
COMPUTE = INSTR / 'compute'
PKG = COMPUTE / 'primitives/amd'
PIR = SRC / 'backend/pir'
LEXICS = SRC / 'common/vm/lexic'
GENERATORS = SRC / 'generators'
HEADERS = SRC / 'include/tensorforge_device'
HARNESS = Path('tests/harness')

BASIC_TYPES = SRC / 'common/basic_types.py'
BOX = SRC / 'common/matrix/boundingbox.py'
PACKING = SRC / 'common/matrix/packing.py'
SELECTION = SRC / 'common/matrix/selection.py'
SPP = SRC / 'common/matrix/spp.py'
TENSOR = SRC / 'common/matrix/tensor.py'
OPTIONS = SRC / 'common/options.py'
TARGET = SRC / 'common/target.py'
THREADS = SRC / 'common/threads.py'
HW_DESCR = SRC / 'common/vm/hw_descr.py'
CUDA_LEXIC = LEXICS / 'cuda_lexic.py'
HIP_LEXIC = LEXICS / 'hip_lexic.py'
LEXIC = LEXICS / 'lexic.py'
SYCL_LEXIC = LEXICS / 'sycl_lexic.py'

ANTIUNIFY = SRC / 'analysis/antiunify.py'
KEYS = SRC / 'common/matrix/keys.py'
COST = SRC / 'analysis/cost.py'
DEPENDENCE = SRC / 'analysis/dependence.py'
BOUND = SRC / 'analysis/pipeline.py'
ROTATION = SRC / 'analysis/rotation.py'

DESCRIPTIONS = SRC / 'plan/descriptions.py'
ME_GROUP = SRC / 'plan/element_group'
STACKING = SRC / 'plan/stacking.py'
TERMS = SRC / 'plan/terms.py'

CEILING = GENERATORS / 'ceiling.py'
GEN = GENERATORS / 'generator.py'
KPARAMS = GENERATORS / 'kernel_params.py'
LANES = GENERATORS / 'lanes.py'
LEGALIZE = GENERATORS / 'legalize.py'
NARROW = GENERATORS / 'narrow.py'
OPERATOR_COPIES = GENERATORS / 'operator_copies.py'
OPTIONAL_OUTPUTS = GENERATORS / 'optional_outputs.py'
PVC_TABLE = GENERATORS / 'pvc_table.py'
REASSOCIATE = GENERATORS / 'reassociate.py'
REPEATED = GENERATORS / 'repeated.py'
ROLLING = GENERATORS / 'rolling.py'
SCRATCH = GENERATORS / 'scratch.py'
TAILS = GENERATORS / 'tails.py'
TUNING = GENERATORS / 'tuning.py'

PASS_MANAGER = SRC / 'backend/passmanager.py'
SCOPES = SRC / 'backend/scopes.py'
PLAN = SRC / 'backend/section_plan.py'
SYM = SRC / 'backend/symbol.py'
WRITER = SRC / 'backend/writer.py'

AHEAD = PIR / 'ahead.py'
ALLOC = PIR / 'allocate.py'
ARMS = PIR / 'arms.py'
ASYNCMEM = PIR / 'asyncmem.py'
ATOMICS = PIR / 'atomics.py'
BANKS = PIR / 'banks.py'
BARRIERS = PIR / 'barriers.py'
BLOCKS = PIR / 'block_reads.py'
BUFFERS = PIR / 'buffers.py'
BUILD = PIR / 'build.py'
CARRY = PIR / 'carry.py'
CORE = PIR / 'core.py'
DEMAND = PIR / 'demand.py'
EMIT = PIR / 'emit.py'
ENGINES = PIR / 'engines.py'
ENTRIES = PIR / 'entries.py'
FLOW = PIR / 'flow.py'
FORWARD = PIR / 'forward.py'
GRIDDEP = PIR / 'griddep.py'
IMMEDIATES = PIR / 'immediates.py'
LANE_BASES = PIR / 'lane_bases.py'
LAYOUT = PIR / 'layout_check.py'
MOVE = PIR / 'move.py'
PASSES = PIR / 'passes.py'
PICKS = PIR / 'picks.py'
PIPE = PIR / 'pipeline.py'
PREFETCH = PIR / 'prefetch.py'
REACH = PIR / 'reach.py'
REGISTER_BLOCKS = PIR / 'blocks.py'
REPEATS = PIR / 'repeats.py'
ROLES = PIR / 'roles.py'
ROWS = PIR / 'rows.py'
SHARDS = PIR / 'shards.py'
SINK = PIR / 'sink.py'
TENSORS = PIR / 'tensors.py'
TERM_CHECKS = PIR / 'term_checks.py'
TRANSFERS = PIR / 'transfers.py'
TRIPS = PIR / 'trips.py'
VALUES = PIR / 'values.py'
WRAP = PIR / 'wrap.py'

ABSTR = INSTR / 'abstract_instruction.py'
BATCHLOOP = INSTR / 'batch_loop.py'
MLB = INSTR / 'builders/multilinear_builder.py'
OPB = INSTR / 'builders/operation_builder.py'
POINTWISE = INSTR / 'builders/pointwise_builders.py'
POINTERS = INSTR / 'builders/ptr_manip_builder.py'
CONDITIONAL = INSTR / 'control/conditional.py'
REPEAT = INSTR / 'control/repeat.py'
EBLOCKS = INSTR / 'memory/element_blocks.py'
LOAD = INSTR / 'memory/load.py'
STORE = INSTR / 'memory/store.py'
PTR = INSTR / 'ptr_manip.py'

BATCH_REDUCTION = COMPUTE / 'batch_reduction.py'
CALL = COMPUTE / 'call.py'
CROSSLANE = COMPUTE / 'crosslane.py'
EPILOGUE = COMPUTE / 'epilogue.py'
ME_SECTION = COMPUTE / 'multi_element'
MULTILINEAR = COMPUTE / 'multilinear.py'
AMD_PATHS = PKG / '__init__.py'
DPP_BLOCK = PKG / 'dpp_block.py'
TILING = PKG / 'tiling.py'
INTEL = COMPUTE / 'primitives/intel.py'
INTEL_SPMD = COMPUTE / 'primitives/intel_spmd.py'
PROMISE = COMPUTE / 'promise.py'
REDUCTION = COMPUTE / 'reduction.py'

ACPP_H = HEADERS / 'acpp.h'
BASE_H = HEADERS / 'base.h'
CUDA_H = HEADERS / 'cuda.h'
CUDA_MMA_H = HEADERS / 'cuda_mma.h'
HIP = HEADERS / 'hip.h'
HIP_WAVE = HEADERS / 'hip_wave.h'
LAUNCH_REDUCTION_H = HEADERS / 'launch_reduction.h'
SPMD_H = HEADERS / 'sycl_spmd.h'

YATETO = SRC / 'frontend/yateto.py'
INTEROP = SRC / 'interop.py'
ORACLE = SRC / 'reference/kernel_eval.py'
TOOLCHAIN = SRC / 'toolchain.py'

CONFTEST = Path('tests/conftest.py')
COMPARE = HARNESS / 'compare.py'
BENCH_DRIVER = HARNESS / 'driver_bench.py'
EVALUATE = HARNESS / 'evaluate.py'
BENCH_EXPECTED = HARNESS / 'expected.py'
GPU_DETECT = HARNESS / 'gpu_detect.py'
LEDGER = HARNESS / 'ledger.py'
MACHINE = HARNESS / 'machine.py'
HOST_RUN = HARNESS / 'oracle.py'
SUBJECT = HARNESS / 'subject.py'
HARNESS_BUILD = HARNESS / 'toolchain.py'
WHOLE_FILES = HARNESS / 'whole_files.py'
NUMBERS = Path('tests/kernels/test_seissol_numbers.py')

EQUIV = Path('tools/access_equiv.py')
BENCH_BUILD = Path('tools/bench/build.py')
SEISSOL_FUSED = Path('tools/bench/suites/seissolfused.py')
BENCH_CAPTURE = Path('tools/bench/capture.py')
BENCH_COMPARE = Path('tools/bench/compare.py')
BENCH_PROFILE = Path('tools/bench/profile.py')
BENCH_RUN = Path('tools/bench/run.py')
BLIND_TESTS = Path('tools/host/blind_tests.py')
CORPUS_CHECK = Path('tools/host/corpus_check.py')
IGC_LISTING = Path('tools/igc_listing.py')
EDITS = Path('tools/mutants/edits.py')
RUNNER = Path('tools/mutation_check.py')
EXPORT = Path('tools/seissol_export.py')
