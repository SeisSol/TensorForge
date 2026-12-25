# SPDX-FileCopyrightText: 2026 SeisSol Group
#
# SPDX-License-Identifier: MIT
"""`Options.wrap_outputs`: the read of an accumulated output one element
ahead.

`Q` in `Q += ...` is loaded into registers behind the product that adds onto
it, a few statements ahead of the add; in its element nothing of the element
is left to overlap the round trip.  Its register image asks the wrap pass to
take the read a trip ahead whatever `move_distance` (`pir.wrap.WRAP_OUTPUT`),
and the pass decides by the option: `never`, the default, leaves it to the
pass's distance; `always` takes it wherever the pass can move it; `auto`
takes it where it is the element's last transfer, and keeps it where the
finished body pays for the image held across the back edge
(`abstract_instruction.output_price`, NVIDIA only).

Held here: the request at the pass's level (taken, left, priced, refused),
the rule's two prices on numbers, the rebuild where the finished body does
not pay, and on SeisSol's elastic kernels what each value builds -- the
default byte for byte as before.
"""

from __future__ import annotations

import contextlib
import io
import re
import warnings

import pytest

from tensorforge.backend.instructions import abstract_instruction as ai
from tensorforge.backend.pir import verify
from tensorforge.backend.pir.build import IRBuilder
from tensorforge.backend.pir.core import (BOOL, SIZE, MemSpace, Uniformity)
from tensorforge.backend.pir.wrap import WRAP_OUTPUT, wrap_loads
from tensorforge.common.basic_types import Datatype
from tensorforge.common.context import Context, Options
from tensorforge.common.options import registry, wrap_outputs_mode
from tensorforge.generators.generator import Generator
from test_pir_wrap import DST, SRC, _binding

#: Kernels over one element a multiplication, whatever a target's default is.
pytestmark = pytest.mark.usefixtures('per_element')

F32 = Datatype.F32
SYSTEM = 'elastic-linearck'


@pytest.fixture(autouse=True)
def _no_compiler(monkeypatch):
    """The static price alone, as where no compiler for the target is found:
    what these tests hold is the estimate's rule, whatever compiler the host
    has.  The compiler's check of it is held by test_wrap_outputs_check.py."""
    from tensorforge.generators import tuning
    monkeypatch.setattr(tuning.CompiledScore, 'available',
                        lambda self, context: False)


# -- the option ---------------------------------------------------------------- #

def test_never_by_default():
    assert registry()['wrap_outputs'].default == 'never'


@pytest.mark.parametrize('given,mode', [
    ('never', 'never'), ('auto', 'auto'), ('always', 'always'),
    (True, 'always'), (False, 'never'), (' Auto ', 'auto')])
def test_the_modes(given, mode):
    assert wrap_outputs_mode(given) == mode


def test_an_unknown_mode_is_refused():
    with pytest.raises(ValueError, match='wrap_outputs'):
        wrap_outputs_mode('sometimes')


# -- the request at the pass ------------------------------------------------------ #

def _body(asks):
    """A batch loop whose body loads its element's data into a register
    array a request of `asks` each, in order, each read back behind it --
    the body and its builder, unwrapped."""
    b = IRBuilder(fptype=F32, arena='shrMem')
    count = b.extern_value('numElements0', SIZE, hint='count')
    start = b.extern_value('start', SIZE, uniform=Uniformity.MULT,
                           hint='start')
    inside = b.op('lt', BOOL, start, count, hint='inside')
    first = b.op('select', SIZE, inside, start, 0, hint='batchId1',
                 escapes=True)
    bufs = [b.alloc(F32, (64,), MemSpace.REGISTER, hint='s', extern=f's{j}',
                    ahead=ask) for j, ask in enumerate(asks)]
    with b.for_('start', count, 'stride', hint='batchId0', index_type=SIZE,
                peel_index=first, uniform=Uniformity.MULT) as f:
        k = f.induction
        ahead = b.op('add', SIZE, k, 'stride', hint='ahead1')
        fits = b.op('lt', BOOL, ahead, count, hint='inbatch1')
        f._next_index = b.op('select', SIZE, fits, ahead, k,
                             hint='batchId1', escapes=True)
        out = _binding(b, k, base=DST, name='glb_m1', writable=True)
        for j, buf in enumerate(bufs):
            src = _binding(b, k, base=SRC, name=f'glb_m0_{j}' if j
                           else 'glb_m0')
            b.Comment(f's{j} = load{{g>r}}(glb_m0)')
            with b.for_(0, 8, 1, unroll=True) as i:
                b.store(buf, b.load(src, i.induction, hint='g'), i.induction)
            b.store(out, b.load(buf, 3, hint='u'), j)
    body = b.finish()
    verify(body)
    return body, b


def _wrapped(asks, outputs, price=None):
    body, b = _body(asks)
    report = []
    out = wrap_loads(body, b.scratch, report=report, outputs=outputs,
                     price=price)
    verify(out)
    return report


def test_always_takes_an_outputs_read_past_the_distance():
    """At the pass's distance 1 the second register transfer stays; asked
    as an output's under `always`, it goes too."""
    assert _wrapped([None, None], 'always') == ['+ s0 [reg]']
    assert sorted(_wrapped([None, WRAP_OUTPUT], 'always')) == [
        '+ s0 [reg]', '+ s1 [reg]']


def test_never_leaves_the_request_to_the_pass():
    assert _wrapped([None, WRAP_OUTPUT], 'never') == ['+ s0 [reg]']


def test_auto_takes_an_exposed_read_its_price_accepts():
    seen = []

    def price(body, image):
        seen.append(image)
        return None
    report = _wrapped([None, WRAP_OUTPUT], 'auto', price)
    assert sorted(report) == ['+ s0 [reg]', '+ s1 [reg]']
    assert seen == [64 * 4], 'the image in bytes a lane'


def test_auto_leaves_a_read_the_element_reads_more_behind():
    report = _wrapped([None, WRAP_OUTPUT, None], 'auto', lambda b, i: None)
    assert '- s1: the element reads more behind it, which overlaps its ' \
           'round trip' in report
    assert '+ s1 [reg]' not in report


def test_auto_leaves_a_read_its_price_refuses():
    report = _wrapped([None, WRAP_OUTPUT], 'auto', lambda b, i: 'too dear')
    assert '- s1: too dear' in report and '+ s1 [reg]' not in report


def test_auto_without_a_price_leaves_it():
    report = _wrapped([None, WRAP_OUTPUT], 'auto', None)
    assert '- s1: nothing prices its image here' in report


def test_a_read_the_distance_takes_is_the_pass_own():
    """An output's read the pass's distance takes anyway is the pass's: the
    price is not asked, and does not keep it."""
    report = _wrapped([WRAP_OUTPUT, None], 'auto', lambda b, i: 'too dear')
    assert report == ['+ s0 [reg]']


# -- the price ------------------------------------------------------------------- #

def _context(arch='sm_90a', backend='cuda'):
    return Context(arch=arch, backend=backend, fp_type=F32)


def _price_at(monkeypatch, peak, image, block_threads=128):
    monkeypatch.setattr(ai, 'body_pressure', lambda *a, **k: (peak, []))
    price = ai.output_price(_context(), 32, block_threads)
    return price((), image)


def _peak(registers):
    """The bytes a lane the estimate (`PTXAS_NEED`) puts at `registers`."""
    a, b = ai.PTXAS_NEED
    return int((registers - a) / b * 4) + 1


def test_the_price_keeps_a_body_at_the_lowest_step(monkeypatch):
    """198 registers by the estimate: two blocks of 128 threads an SM, as at
    255; 144 B more take it to 228."""
    assert _price_at(monkeypatch, _peak(198), 144) is None


def test_the_price_leaves_a_body_with_a_block_to_lose(monkeypatch):
    """168 registers keep three blocks of 128 threads; 169 two."""
    why = _price_at(monkeypatch, _peak(167), 36)
    assert why and 'blocks an SM' in why
    assert _price_at(monkeypatch, _peak(169), 36) is None


def test_the_price_leaves_a_body_the_image_takes_past_the_file(monkeypatch):
    why = _price_at(monkeypatch, _peak(240), 144)
    assert why and 'past the 255' in why
    assert _price_at(monkeypatch, _peak(240), 40) is None


def test_the_step_is_the_blocks(monkeypatch):
    """At 256 threads a block the lowest step begins past 128 registers."""
    assert _price_at(monkeypatch, _peak(140), 36, block_threads=256) is None
    assert 'blocks an SM' in _price_at(monkeypatch, _peak(120), 36,
                                       block_threads=256)


@pytest.mark.parametrize('arch,backend', [('gfx942', 'hip'),
                                          ('pvc', 'oneapi')])
def test_nothing_prices_it_off_nvidia(arch, backend):
    assert ai.output_price(_context(arch, backend), 32, 128) is None


def test_nothing_prices_it_without_the_block():
    assert ai.output_price(_context(), 32, None) is None


def _priced(monkeypatch, pays):
    """`_paid_outputs` around a stand-in build: the first build probes --
    two reads held back, images of 36 and 144 B -- and a build taking them
    records what it took; the price pays for at most 100 B where `pays`."""
    ctx = _context()
    builds = []

    def attempt():
        builds.append('attempt')
        return None, ('body', len(builds))

    def finish(builder, body):
        take = getattr(ctx, 'outputs_take', False)
        seen = ai._OutputImages(take=take)
        assert seen((), 36) == (None if take else ai._OutputImages.PROBED)
        seen((), 144)
        ctx.output_images = seen
        return ('finished', body, take)

    limit = 1000 if pays else 100
    monkeypatch.setattr(ai, 'output_price', lambda *a, **k: (
        lambda body, image: 'dear' if image > limit else None))
    return ai._paid_outputs(ctx, attempt, finish, 32, 128)(None, 'first'), \
        builds, ctx


def test_a_body_that_pays_is_built_again_taking_the_reads(monkeypatch):
    """The probing build priced with its largest image; where it pays,
    `attempt()` again and the reads taken."""
    out, builds, ctx = _priced(monkeypatch, pays=True)
    assert out == ('finished', ('body', 1), True)
    assert builds == ['attempt']
    assert not getattr(ctx, 'outputs_take', False)


def test_a_body_that_does_not_pay_stands_as_probed(monkeypatch):
    """Where it does not pay, the probing build stands -- the build without
    the option -- and nothing is built again."""
    out, builds, ctx = _priced(monkeypatch, pays=False)
    assert out == ('finished', 'first', False)
    assert builds == []


# -- SeisSol's kernels -------------------------------------------------------------- #

def _seissol(config, kernel, arch='sm_90a', backend='cuda', **opts):
    import seissol_suite as suite
    from tensorforge.frontend.yateto import DescriptionReader
    descrs = DescriptionReader(None, {}).read(
        suite.description(SYSTEM, f'{SYSTEM}-{config}', kernel))[0]
    dtype = Datatype.F64 if config.endswith('-d') else Datatype.F32
    with warnings.catch_warnings(), contextlib.redirect_stdout(io.StringIO()):
        warnings.simplefilter('ignore')
        gen = Generator(descrs, Context(arch=arch, backend=backend,
                                        fp_type=dtype,
                                        options=Options(**opts)))
        gen.generate()
    return gen


def _kernel(gen) -> str:
    # The name hashes the options, and the options line names them.
    return re.sub(r'kernel_[0-9a-f]{16}|// options:.*', '', gen.get_kernel())


def _renumbered(text: str) -> str:
    """`text` with its values unnumbered: a body built again takes its
    numbers on from the build before it."""
    return re.sub(r'\bv\d+_', 'v_', text)


def _output(kernel: str) -> str:
    """The operand the kernel's operations accumulate into."""
    return re.search(r'//\s+(m\d+)\[[^\]]*\](?:@\S+)?\s*\+=', kernel).group(1)


def _ahead(kernel: str, operand: str) -> bool:
    return bool(re.search(rf'\bpeel_glb_{operand}\b', kernel)
                and re.search(rf'\bwrap_glb_{operand}\b', kernel))


FLUX = 'gpu_neighboringFlux[0]'


def test_the_default_is_the_build_without_the_option():
    asked = _seissol('o8-s', FLUX, wrap_outputs='never')
    default = _seissol('o8-s', FLUX)
    assert _kernel(asked) == _kernel(default)
    assert not _ahead(default.get_kernel(), _output(default.get_kernel()))


def test_always_reads_the_output_a_trip_ahead():
    gen = _seissol('o4-s', FLUX, wrap_outputs='always')
    kernel = gen.get_kernel()
    assert _ahead(kernel, _output(kernel))


def test_auto_keeps_the_read_at_the_lowest_step():
    """Order 8 in single precision: two blocks an SM by the estimate."""
    gen = _seissol('o8-s', FLUX, arch='sm_100a', wrap_outputs='auto')
    kernel = gen.get_kernel()
    assert _ahead(kernel, _output(kernel))
    assert not any('outputs' in line for line in gen.metrics.wrap_report)


def test_auto_leaves_the_read_where_a_block_is_left_to_lose(one_function):
    """Order 4: four blocks an SM by the estimate, built again with Q in
    its element and the reason in the report.  The kernel large batches run,
    on fewer lanes, has no block to lose and takes the read ahead."""
    gen = _seissol('o4-s', FLUX, arch='sm_100a', wrap_outputs='auto')
    kernel = gen.get_kernel()
    assert not _ahead(kernel, _output(kernel))
    refused = [line for line in gen.metrics.wrap_report
               if line.startswith('- outputs:')]
    assert refused and 'blocks an SM' in refused[0]
    assert _kernel(gen) == _kernel(_seissol('o4-s', FLUX, arch='sm_100a')), \
        'the probing build is the build without the option'


def test_auto_leaves_a_read_with_transfers_behind_it():
    """The volume reads star and I behind Q's first read."""
    gen = _seissol('o4-s', 'gpu_volume', wrap_outputs='auto')
    assert any('the element reads more behind it' in line
               for line in gen.metrics.wrap_report)
    assert not _ahead(gen.get_kernel(), _output(gen.get_kernel()))


def test_an_image_the_accumulation_writes_in_place_stays():
    gen = _seissol('o5-s', 'gpu_localFluxAll', wrap_outputs='always')
    kernel = gen.get_kernel()
    assert not _ahead(kernel, _output(kernel))
    assert any('written by more than this transfer' in line
               for line in gen.metrics.wrap_report)


def test_auto_off_nvidia_is_never():
    auto = _seissol('o8-s', FLUX, arch='gfx942', backend='hip',
                    wrap_outputs='auto')
    never = _seissol('o8-s', FLUX, arch='gfx942', backend='hip')
    assert _kernel(auto) == _kernel(never)


def _accumulations(sections: int):
    """`C = A B` and then `C += D E`, `C` the kernel's operand, in one batch
    or cut into two (`Options.fission`): in the second the accumulation reads
    what the first wrote."""
    from tensorforge.common.basic_types import Addressing
    from tensorforge.common.matrix.boundingbox import BoundingBox
    from tensorforge.common.matrix.tensor import SubTensor, Tensor
    from tensorforge.generators.descriptions import MultilinearDescr

    def tensor(shape, alias):
        return Tensor(shape, Addressing.PTR_BASED,
                      BoundingBox([0] * len(shape), list(shape)),
                      alias=alias, datatype=F32)
    out = tensor([56, 9], 'C')
    ops = [MultilinearDescr(dest=SubTensor(out),
                            ops=[SubTensor(tensor([56, 9], 'A')),
                                 SubTensor(tensor([9, 9], 'B'))],
                            target=[[0, -1], [-1, 1]],
                            permute=[[0, 1], [0, 1]]),
           MultilinearDescr(dest=SubTensor(out),
                            ops=[SubTensor(tensor([56, 9], 'D')),
                                 SubTensor(tensor([9, 9], 'E'))],
                            target=[[0, -1], [-1, 1]],
                            permute=[[0, 1], [0, 1]], add=True)]
    return ops if sections == 2 else ops[1:]


def _build(descrs, **opts):
    with warnings.catch_warnings(), contextlib.redirect_stdout(io.StringIO()):
        warnings.simplefilter('ignore')
        gen = Generator(descrs, Context(arch='sm_90a', backend='cuda',
                                        fp_type=F32, options=Options(**opts)))
        gen.generate()
    return gen.get_kernel()


def test_an_output_the_kernel_wrote_before_asks_nothing(one_function):
    """Cut into two batches, the second accumulates into what the first
    wrote: no read ahead under `always` -- the kernel's own intermediate, not
    what the caller hands in -- where the accumulation alone takes it."""
    alone = _build(_accumulations(1), wrap_outputs='always')
    assert _ahead(alone, 'm0'), 'the accumulation alone reads C ahead'
    cut = _build(_accumulations(2), fission=2, wrap_outputs='always')
    assert len(re.findall(r'for \(size_t \w*batchId0\b', cut)) == 2
    plain = _build(_accumulations(2), fission=2)
    assert re.sub(r'kernel_[0-9a-f]{16}|// options:.*', '', cut) == \
        re.sub(r'kernel_[0-9a-f]{16}|// options:.*', '', plain)


def test_an_output_an_earlier_operation_wrote_stays():
    """In one batch, the accumulation's read of what the operation before it
    wrote stands behind that write, which keeps it in its element under
    `always` too (`pir.wrap`)."""
    one = _build(_accumulations(2), wrap_outputs='always')
    plain = _build(_accumulations(2))
    assert re.sub(r'kernel_[0-9a-f]{16}|// options:.*', '', one) == \
        re.sub(r'kernel_[0-9a-f]{16}|// options:.*', '', plain)
