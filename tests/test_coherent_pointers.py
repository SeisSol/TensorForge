# SPDX-FileCopyrightText: 2026 SeisSol Group
#
# SPDX-License-Identifier: MIT
"""`Options.coherent_pointers`: an output's element pointer read through
`ld.global.cg` on CUDA.

A pointer table a kernel reads its element's pointers from is `const`, and
CUDA reads it through the read-only path, a load ptxas may move anywhere --
sm_100a's moved the pointers of the outputs SeisSol's order-4 `derivative`
writes last down to their stores.  Asked for, the pointer of every operand
the kernel writes is read with `__ldcg`, which ptxas leaves among the body's
memory accesses; read-only operands, and every other target, as before.
Off by default.
"""

from __future__ import annotations

import contextlib
import io
import re
import warnings

import pytest

from tensorforge.common.basic_types import Addressing, Datatype
from tensorforge.common.context import Context, Options
from tensorforge.common.matrix.boundingbox import BoundingBox
from tensorforge.common.matrix.tensor import SubTensor, Tensor
from tensorforge.common.options import registry
from tensorforge.generators.descriptions import MultilinearDescr
from tensorforge.generators.generator import Generator

SYSTEM = 'elastic-linearck'


def _accumulation(add=True):
    """`D += I A` (`D = I A` with `add` false), all three through pointer
    tables: `D` written, `I` and `A` read."""
    def tensor(shape, alias):
        return Tensor(shape, Addressing.PTR_BASED,
                      BoundingBox([0] * len(shape), list(shape)),
                      alias=alias, datatype=Datatype.F32)
    return [MultilinearDescr(dest=SubTensor(tensor([20, 9], 'D')),
                             ops=[SubTensor(tensor([20, 9], 'I')),
                                  SubTensor(tensor([9, 9], 'A'))],
                             target=[[0, -1], [-1, 1]],
                             permute=[[0, 1], [0, 1]], add=add)]


def _kernel(descrs, arch='sm_100a', backend='cuda', dtype=Datatype.F32,
            **opts) -> str:
    with warnings.catch_warnings(), contextlib.redirect_stdout(io.StringIO()):
        warnings.simplefilter('ignore')
        gen = Generator(descrs, Context(arch=arch, backend=backend,
                                        fp_type=dtype,
                                        options=Options(**opts)))
        gen.generate()
    return gen.get_kernel()


def _plain(kernel: str) -> str:
    return re.sub(r'kernel_[0-9a-f]{16}|// options:.*', '', kernel)


def _coherent(kernel: str):
    """The operands whose element pointer the kernel reads with `__ldcg`."""
    return sorted(set(re.findall(
        r'__ldcg\(reinterpret_cast<const unsigned long long \*>\(&(m\d+)\[',
        kernel)))


def test_off_by_default():
    assert registry()['coherent_pointers'].default == 'never'
    asked = _kernel(_accumulation(), coherent_pointers=False)
    default = _kernel(_accumulation())
    assert _plain(asked) == _plain(default)
    assert _coherent(default) == []


def test_a_boolean_reads_as_never_or_always():
    from tensorforge.common.options import parse_coherent_pointers
    assert [parse_coherent_pointers(t) for t in ('0', '1', 'auto', 'Always')] \
        == ['never', 'always', 'auto', 'always']
    with pytest.raises(ValueError):
        parse_coherent_pointers('sometimes')
    assert _plain(_kernel(_accumulation(), coherent_pointers='always')) == \
        _plain(_kernel(_accumulation(), coherent_pointers=True))


@pytest.mark.parametrize('arch', ['sm_100a', 'sm_103a', 'sm_120'])
def test_auto_reads_coherently_from_compute_capability_10(arch):
    assert _coherent(_kernel(_accumulation(add=False), arch=arch,
                             coherent_pointers='auto')) == ['m0']


@pytest.mark.parametrize('arch', ['sm_90a', 'sm_86'])
def test_auto_below_compute_capability_10_is_never(arch):
    """sm_90a's ptxas keeps the read-only loads at the top and takes address
    arithmetic for coherent ones: `auto` leaves them, where `always` does
    not."""
    auto = _kernel(_accumulation(add=False), arch=arch,
                   coherent_pointers='auto')
    assert _plain(auto) == _plain(_kernel(_accumulation(add=False), arch=arch))
    assert _coherent(_kernel(_accumulation(add=False), arch=arch,
                             coherent_pointers='always')) == ['m0']


def test_auto_leaves_an_output_the_kernel_only_accumulates_into():
    """`D += I A` is all the kernel does to `D`: a pointer read for the
    accumulation, which `wrap_outputs` may take ahead -- `auto` leaves it,
    `always` does not."""
    auto = _kernel(_accumulation(), coherent_pointers='auto')
    assert _plain(auto) == _plain(_kernel(_accumulation()))
    assert _coherent(_kernel(_accumulation(), coherent_pointers='always')) \
        == ['m0']


def test_the_written_operand_alone_reads_its_pointer_coherently():
    """`D` is `m0`, written; `I` and `A` read as before."""
    kernel = _kernel(_accumulation(), coherent_pointers=True)
    assert _coherent(kernel) == ['m0']
    assert re.search(r'&m1\[\w+\]\[0 \+ m1_extraOffset\]', kernel)
    assert re.search(r'&m2\[\w+\]\[0 \+ m2_extraOffset\]', kernel)


def test_the_offset_is_added_to_the_pointer_read():
    kernel = _kernel(_accumulation(), coherent_pointers=True)
    assert re.search(
        r'= \(reinterpret_cast<float \*>\(__ldcg\(reinterpret_cast<const '
        r'unsigned long long \*>\(&m0\[\w+\]\)\)\) \+ \(0 \+ m0_extraOffset\)\);',
        kernel)


@pytest.mark.parametrize('arch,backend', [('gfx942', 'hip'),
                                          ('pvc', 'oneapi')])
def test_other_targets_read_as_before(arch, backend):
    on = _kernel(_accumulation(), arch=arch, backend=backend,
                 coherent_pointers=True)
    off = _kernel(_accumulation(), arch=arch, backend=backend)
    assert _plain(on) == _plain(off)


def test_the_derivative_reads_its_outputs_pointers_coherently():
    """SeisSol's order-4 `derivative`: I and the three derivatives it writes,
    and dQ(0) -- five operands written, none of its inputs."""
    import seissol_suite as suite
    from tensorforge.frontend.yateto import DescriptionReader
    descrs = DescriptionReader(None, {}).read(
        suite.description(SYSTEM, f'{SYSTEM}-o4-s', 'gpu_derivative'))[0]
    on = _kernel(descrs, coherent_pointers=True)
    written = {m for m in re.findall(r'//\s+(m\d+)\[[^\]]*\](?:@\S+)?\s*\+?=',
                                     on)}
    assert set(_coherent(on)) == written and len(written) == 5
    assert _coherent(_kernel(descrs)) == []


def test_auto_takes_the_derivatives_outputs_and_leaves_the_fluxs():
    """Under `auto` on sm_100a: the order-4 `derivative` assigns all five
    of its outputs, read coherently; `neighboringFlux[0]` only accumulates
    into Q, read as before."""
    import seissol_suite as suite
    from tensorforge.frontend.yateto import DescriptionReader

    def descrs(kernel):
        return DescriptionReader(None, {}).read(
            suite.description(SYSTEM, f'{SYSTEM}-o4-s', kernel))[0]
    derivative = _kernel(descrs('gpu_derivative'), coherent_pointers='auto')
    assert len(_coherent(derivative)) == 5
    flux = _kernel(descrs('gpu_neighboringFlux[0]'), coherent_pointers='auto')
    assert _coherent(flux) == []
    assert len(_coherent(_kernel(descrs('gpu_neighboringFlux[0]'),
                                 coherent_pointers='always'))) == 1
