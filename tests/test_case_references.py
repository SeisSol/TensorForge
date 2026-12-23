# SPDX-FileCopyrightText: 2026 SeisSol Group
#
# SPDX-License-Identifier: MIT
"""The cases' inputs and references, held to the kernels without a GPU.

`test_kernels.py` compares a case's kernel with its reference on a device,
so on a machine without one a reference that raises, or that computes
something other than the case describes, is noticed by nobody.
Here each case's CUDA kernel runs on the host oracle instead
(`harness.runner.run_case_on_host`), over the inputs, against the reference
and within the tolerance of the device run.  What is left to the device is
what only it can say: the compilers, the rounding, the hardware.
"""

from __future__ import annotations

import os
import subprocess
import sys
import types
import warnings
from pathlib import Path

import numpy as np
import pytest

import conftest
from harness import runner
from tensorforge.reference.kernel_eval import Abort

HERE = Path(__file__).resolve().parent

#: The cases the oracle cannot judge, for want of a function: `expm1` and
#: `log1p` it does not have, and its `pow` is of the base's absolute value,
#: so that a random base has one.  The device run judges them.
ORACLE_LACKS = {
    "elementwise_expm1_16x16": (Abort, "the oracle has no `expm1`"),
    "elementwise_log1p_16x16": (Abort, "the oracle has no `log1p`"),
    "elementwise_pow3_16x16": (AssertionError,
                               "the oracle's `pow` drops the base's sign"),
}

CASES = [pytest.param(case, id=case.NAME, marks=[
             pytest.mark.xfail(raises=ORACLE_LACKS[case.NAME][0], strict=True,
                               reason=ORACLE_LACKS[case.NAME][1])]
             if case.NAME in ORACLE_LACKS else [])
         for case in conftest._discover_cases()]


@pytest.mark.parametrize("on_host", CASES)
def test_the_kernel_of_a_case_computes_its_reference(on_host):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = runner.run_case_on_host(on_host)
    assert result.passed, (
        f"{on_host.NAME} on the host oracle: "
        f"max_abs_err={result.max_abs_err:.3g} "
        f"max_rel_err={result.max_rel_err:.3g}\n{result.detail}")


def test_a_kernel_that_computes_something_else_is_noticed():
    """`A^T B` held to `A B`: square, so that the shapes agree and only the
    numbers can tell -- what a reference that transposes twice computes."""
    case = next(c for c in conftest._discover_cases()
                if c.NAME == "gemm_square_16")
    other = types.SimpleNamespace(**{
        name: value for name, value in vars(case).items()
        if name.isupper() or name == "descr_list"},
        reference=lambda inputs, dest_in: np.einsum(
            "bki,bkj->bij", inputs["A"], inputs["B"]))
    assert runner.run_case_on_host(case).passed
    assert not runner.run_case_on_host(other).passed


#: Prints the seed `run_case` draws a case's inputs from, and goes no
#: further: neither a compiler nor a device is asked for.  The case is loaded
#: ahead of the generator's being replaced, since cases draw numbers of their
#: own from it when they are.
_SEED_OF_A_RUN = """
import types
import conftest
from harness import runner

class Drawn(Exception):
    pass

def default_rng(seed):
    raise Drawn(seed)

case = next(c for c in conftest._discover_cases() if c.NAME == "gemm_square_16")
runner.build = lambda *args, **kwargs: None
runner.np.random.default_rng = default_rng
target = types.SimpleNamespace(arch="sm_86", backend="cuda", vendor="nvidia",
                               device_index=0, id="cuda-sm_86")
try:
    runner.run_case(case, target, None, None)
except Drawn as drawn:
    print("seed", drawn.args[0])
"""


def test_a_case_draws_the_same_inputs_in_every_process():
    """Python salts the hash of a string anew in every process; a seed made
    of one gives a run numbers no other run has, and a failure among them
    that cannot be run again."""
    seeds = []
    for salt in ("1", "2"):
        env = {**os.environ, "PYTHONHASHSEED": salt, "TF_TEST_TARGETS_JSON": "[]"}
        env["PYTHONPATH"] = os.pathsep.join(
            [str(HERE), str(HERE.parent / "src"), env.get("PYTHONPATH", "")])
        run = subprocess.run([sys.executable, "-c", _SEED_OF_A_RUN], env=env,
                             cwd=HERE, capture_output=True, text=True,
                             timeout=300)
        assert run.returncode == 0, run.stderr[-2000:]
        seeds += [line for line in run.stdout.splitlines()
                  if line.startswith("seed ")]
    assert len(seeds) == 2 and seeds[0] == seeds[1], seeds


def test_the_inputs_of_two_cases_and_of_two_targets_differ():
    seeds = {runner.input_seed(name, arch)
             for name in ("gemm_square_16", "gemm_trans_a_20x12")
             for arch in ("sm_86", "gfx942")}
    assert len(seeds) == 4
