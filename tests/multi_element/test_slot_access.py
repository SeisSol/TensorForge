# SPDX-FileCopyrightText: 2026 SeisSol Group
#
# SPDX-License-Identifier: MIT
"""The accesses of 32 bytes a lane of the slot form takes of its columns
(`Options.slot_access`).

NVIDIA reads and writes 32 bytes of global memory in one instruction from
sm_100 on.  A lane of the slot form reads whole columns, so it can, wherever
a column's rows start on 32 bytes: every column does where the columns are a
multiple of 32 bytes apart and the element starts on as much.  The first a
description says by its storage; the second the device layout rule a build
follows (`YatetoFrontend.device_layout_rule`), whose columns are padded to 16
bytes and whose elements start on 64.
"""

from __future__ import annotations

import copy
import functools
import re
import warnings
from pathlib import Path
from types import SimpleNamespace

import pytest

import seissol_suite
import test_nodal_corrector as nodal
from harness import syntax
from harness.element_group import every
from harness.subject import Subject
from tensorforge.backend.instructions.compute.multi_element.lanes import \
    _LaneTrip
from tensorforge.common.basic_types import Datatype
from tensorforge.common.context import Context, Options
from tensorforge.common.options import parse_slot_access
from tensorforge.frontend.yateto import DescriptionReader, YatetoFrontend
from tensorforge.plan import element_group

#: The slot form by itself.
SLOTS = {'multi_element': 'force', 'multi_element_fma': 'slots',
         'form_dispatch': 'off', 'ceiling_dispatch': 'off'}

#: What yateto hands the frontend of a build that follows the layout rule.
RULED = SimpleNamespace(layoutRule=SimpleNamespace(
    **YatetoFrontend.device_layout_rule(None)))

#: The rows of an element of order 4 and 6, and what the recorded
#: descriptions pad them to, by order and precision.
ROWS = {4: 20, 6: 56}
PADDED = {(4, 's'): 32, (4, 'd'): 24, (6, 's'): 64, (6, 'd'): 56}


def _unpadded(order, precision, kernel):
    """The recorded description with its columns as the layout rule has them:
    the element's rows, padded to 16 bytes, which these are."""
    out = copy.deepcopy(seissol_suite.description(
        'seissol63/cuda', f'elastic-{order}-{precision}-s1', kernel))
    for tensor in out['tensors']:
        storage = tensor['storage']
        if (storage['type'] == 'bbox' and storage['sizes']
                and storage['sizes'][0] == PADDED[order, precision]):
            storage['shape'][0] = storage['sizes'][0] = ROWS[order]
        if tensor['alignment']:
            tensor['alignment'] = 16
    return seissol_suite.padded_to(out, 2 if precision == 'd' else 4)


def _by_index(description):
    """`description` with its elements found by the numbers of their cells:
    `Q` and the stars by the cell's place in an array, `I` by the cell's
    pointer in a table."""
    out = copy.deepcopy(description)
    out['version'] = 8
    for tensor in out['tensors']:
        own = tensor['addressing'] in ('n*N+o&', 'n&+o&')
        tensor['binding'] = (dict(stride=None, offset=0, slots=1, slot=0)
                             if own else None)
        if (tensor['addressing'] == 'n&+o&'
                and not tensor['flags']['temporary']):
            tabled = tensor['name'] == 'I'
            tensor['addressing'] = 'i*K+k&+o&' if tabled else 'i*N+o&'
            tensor['binding']['stride'] = None if tabled else 'runtime'
    return out


class _Built(Subject):
    """A subject read for `arch`, what yateto says of the build."""

    def __init__(self, description, datatype, arch):
        self._arch = arch
        super().__init__(description, datatype)

    def descrs(self):
        return DescriptionReader(self._arch, {}).read(
            copy.deepcopy(self._description))[0]


@functools.lru_cache(maxsize=None)
def _subject(order=6, precision='s', kernel='gpu_volume', ruled=True,
             indexed=False):
    described = _unpadded(order, precision, kernel)
    return _Built(_by_index(described) if indexed else described,
                  Datatype.F64 if precision == 'd' else Datatype.F32,
                  RULED if ruled else None)


@functools.lru_cache(maxsize=None)
def _built(order=6, precision='s', kernel='gpu_volume', ruled=True,
           indexed=False, arch='sm_100a', backend='cuda', **options):
    """The kernel in the slot form -- cached: the tests only read it."""
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        return _subject(order, precision, kernel, ruled, indexed).build(
            arch, backend, **{**SLOTS, **options})


def _accesses(gen):
    """How many reads and writes of global memory take how many numbers:
    `{numbers: (reads, writes)}`."""
    text, out = gen.get_kernel(), {}
    wide = r'\*\(tensorforge::VectorT<\w+, (\d+)>\*\)&glb_\w+\[[^\]]+\]'
    for found in re.finditer(rf'^(.*){wide}(.*)$', text, re.M):
        ahead, numbers, behind = found.groups()
        reads, writes = out.get(int(numbers), (0, 0))
        writing = not ahead.strip() and behind.startswith(' = ')
        out[int(numbers)] = (reads + (not writing), writes + writing)
    return out


# -- what a target has, and the option ---------------------------------------- #

@pytest.mark.parametrize('arch,backend,widest', [
    ('sm_86', 'cuda', 16), ('sm_90a', 'cuda', 16), ('sm_100a', 'cuda', 32),
    ('sm_120', 'cuda', 32), ('gfx942', 'hip', 16), ('pvc', 'oneapi', 16)])
def test_the_widest_access_of_a_target(arch, backend, widest):
    context = Context(arch=arch, backend=backend, fp_type=Datatype.F32)
    assert context.target.widest_access == widest


@pytest.mark.parametrize('asked,arch,f32,f64', [
    ('auto', 'sm_100a', (8, 4), (4, 2)), ('auto', 'sm_90a', (4,), (2,)),
    ('16', 'sm_100a', (4,), (2,)), ('32', 'sm_90a', (8, 4), (4, 2))])
def test_the_rows_a_lane_takes_at_once(asked, arch, f32, f64):
    """As the option asks, and by the target where it leaves it open; the
    narrower access stays for the rows the wider one does not fit."""
    context = Context(arch=arch, backend='cuda', fp_type=Datatype.F32,
                      options=Options(slot_access=asked))
    sections = [_built(4, precision).built._element_group.section
                for precision in 'sd']
    assert [element_group.slot_widths(section, context)
            for section in sections] == [f32, f64]


def test_the_option_takes_nothing_else():
    assert [parse_slot_access(text) for text in ('AUTO', 16, ' 32 ')] == [
        'auto', '16', '32']
    with pytest.raises(ValueError, match='slot_access'):
        parse_slot_access('64')


# -- what an element starts on ------------------------------------------------ #

def _starts(storage, alignment=16, arch=RULED, datatype=Datatype.F32):
    return DescriptionReader(arch, {})._starts_on(
        {'storage': storage, 'alignment': alignment}, datatype)


def test_an_aligned_tensor_starts_on_the_rules_base():
    assert _starts({'type': 'bbox', 'sizes': [56, 9]}) == 64
    assert _starts({'type': 'bbox', 'sizes': [16, 9]}) == 64


def test_nothing_is_said_of_the_others():
    """Without a rule; of a tensor that does not align; of a sparse one; and
    of a small matrix, whose columns are a multiple of 16 bytes by accident
    -- 9 by 12 numbers as well as one that aligns."""
    column = {'type': 'bbox', 'sizes': [56, 9]}
    assert _starts(column, arch=None) == 0
    assert _starts(column, arch=SimpleNamespace(layoutRule=None)) == 0
    assert _starts(column, alignment=0) == 0
    assert _starts({'type': 'spp', 'entries': [[0, 0]]}) == 0
    assert _starts({'type': 'bbox', 'sizes': []}) == 0
    assert _starts({'type': 'bbox', 'sizes': [12, 9]}) == 0
    assert _starts({'type': 'bbox', 'sizes': [8, 9]},
                   datatype=Datatype.F64) == 64


def test_the_tensors_read_carry_it():
    tensors = _subject().tensors
    assert {name: t.start_alignment for name, t in tensors.items()
            if name in ('Q', 'I', 'star(0)')} == {
        'Q': 64, 'I': 64, 'star(0)': 0}
    assert _subject(ruled=False).tensors['Q'].start_alignment == 0


# -- the accesses -------------------------------------------------------------- #

@pytest.mark.parametrize('order,precision,wide,narrow', [
    (6, 's', 8, 4), (6, 'd', 4, 2), (4, 'd', 4, 2)])
def test_columns_32_bytes_apart_are_taken_so(order, precision, wide, narrow):
    """224, 448 and 160 bytes a column: every tile written is one access of
    32 bytes, and nearly every one read."""
    found = _accesses(_built(order, precision))
    assert set(found) <= {wide, narrow}
    assert found[wide][1] == ROWS[order] // wide
    assert found.get(narrow, (0, 0))[1] == 0
    assert found[wide][0] > found.get(narrow, (0, 0))[0]


@pytest.mark.parametrize('what', [
    dict(order=4), dict(ruled=False), dict(arch='sm_90a'),
    dict(slot_access='16')], ids=['80-byte-columns', 'no-rule', 'sm_90a',
                                  'asked-for-16'])
def test_16_bytes_everywhere_else(what):
    """Columns of 80 bytes start on 16; without the layout rule nothing says
    that an element starts on 32; and where the target or the option has no
    more."""
    assert set(_accesses(_built(**what))) == {4}


@pytest.mark.parametrize('order,precision,asked,widest', [
    (6, 'd', 'auto', 2), (6, 'd', '32', 4), (6, 's', 'auto', 8),
    (4, 'd', 'auto', 4)])
def test_the_accesses_of_a_flux_over_all_faces(order, precision, asked,
                                               widest):
    """With the face's matrices multiplied ahead."""
    found = _accesses(_built(order, precision, 'gpu_localFluxAll',
                             slot_access=asked))
    assert max(found) == widest


@pytest.mark.parametrize('factors,order,precision,columns,narrow', [
    (1, 5, 'd', 9, False), (1, 6, 'd', 9, True), (1, 8, 'd', 9, True),
    (1, 6, 'd', 4, False), (1, 7, 'd', 4, True),
    (1, 6, 's', 9, False), (1, 7, 's', 9, True), (1, 8, 's', 4, False),
    (2, 6, 'd', 9, False), (2, 7, 'd', 9, True), (2, 7, 'd', 4, True),
    (2, 8, 's', 9, False)])
def test_a_flux_over_all_faces_takes_16_bytes_where_32_lose(
        monkeypatch, factors, order, precision, columns, narrow):
    """It holds the rows it read over four faces, and the compiler spilled
    for the wider reads (`element_group.SLOT_NARROW`): with the face's
    matrices multiplied ahead from order 6 on in F64, in two factors from
    order 7 on, where a lane holds the element's trace and not its rows."""
    dtype = Datatype.F64 if precision == 'd' else Datatype.F32
    rows = order * (order + 1) * (order + 2) // 6
    monkeypatch.setattr(every, 'slot_signature',
                        lambda section: (False, 4, 4 * factors, rows, False))
    monkeypatch.setattr(every, 'lanes_only', lambda section: None)
    monkeypatch.setattr(every, 'output_columns',
                        lambda section: columns)
    context = Context(arch='sm_100a', backend='cuda', fp_type=dtype)
    widest = 16 if narrow else 32
    assert element_group.slot_widths(SimpleNamespace(dtype=dtype), context
                                     )[0] * dtype.size() == widest


def test_the_corrector_over_all_faces_takes_32(monkeypatch):
    """The nodal branch's: it mixes the traces of a face at a time and holds
    none of the element's rows over them -- nor at order 7, where a flux of
    its signature takes 16."""
    context = Context(arch='sm_100a', backend='cuda', fp_type=Datatype.F64)
    section = nodal._section(nodal._description('elastic', 6, 'd'))
    assert element_group.slot_signature(section)[:2] == (False, 4)
    assert element_group.slot_widths(section, context) == (4, 2)
    monkeypatch.setattr(every, 'slot_signature',
                        lambda section: (False, 4, 8, 84, False))
    assert element_group.slot_widths(section, context) == (4, 2)


def test_padded_columns_say_it_themselves():
    """A build without the rule pads its columns to 64 bytes and states as
    much of each."""
    description = seissol_suite.description('seissol63/cuda',
                                            'elastic-4-s-s1', 'gpu_volume')
    gen = Subject(description, Datatype.F32).build('sm_100a', 'cuda', **SLOTS)
    assert _accesses(gen)[8][1] == 2


class _Rows:
    """As much of a lane's columns as `_LaneTrip.tile` asks for: 56 rows from
    `lower` on, accesses of 8 rows up to row `until` and of 4 past it."""

    widths = (8, 4)

    def __init__(self, until=56):
        self.until = until

    def claim(self, tensor, row, width):
        return width * 4 if width == 4 or row + width <= self.until else None


@pytest.mark.parametrize('row,rows,until,tile', [
    (5, None, 56, (0, 8)), (5, {5}, 56, (4, 4)), (5, {3, 5}, 56, (0, 8)),
    (12, {8, 12, 40}, 56, (8, 8)), (12, {12, 16}, 56, (12, 4)),
    (12, None, 8, (12, 4))])
def test_a_wide_access_has_a_row_for_both_its_halves(row, rows, until, tile):
    """Of a tile of 8 rows whose rows taken all lie in one half, that half is
    read: the wide read moves twice the bytes for it.  And where 8 rows are no
    access, 4 are."""
    column = SimpleNamespace(bbox=SimpleNamespace(lower=lambda: [0]))
    first, width, claim = _LaneTrip.tile(_Rows(until), column, row, rows)
    assert (first, width) == tile and claim == width * 4


# -- what the compiler has to be told ----------------------------------------- #

HINT = re.compile(r'__builtin_assume\(__isGlobal\((\w+)\)\);')


def test_a_pointer_read_from_a_table_is_said_to_be_global():
    """Each of them, right behind its declaration: nvcc takes such a pointer
    for one into any space, whose accesses have 16 bytes at most."""
    text = _built().get_kernel()
    read = re.findall(r'(\w+) = &m\d+\[batchId\w+\]\[[^\]]*\];\n\s*'
                      r'__builtin_assume\(__isGlobal\((\w+)\)\);', text)
    assert len(read) == len(HINT.findall(text)) == 5
    assert all(name == hinted for name, hinted in read)


def test_an_address_made_from_an_argument_is_known_to_be():
    """Where the element is found by its cell's number: the one pointer that
    the cell's entry of a table holds is said to be global, and no other."""
    gen = _built(indexed=True)
    hinted = HINT.findall(gen.get_kernel())
    assert len(hinted) == 1
    assert re.search(rf'const float \*const __restrict__ {hinted[0]} = ',
                     gen.get_kernel())
    assert _accesses(gen)[8][1] == 7


def test_the_other_forms_are_left_as_they_are():
    assert not HINT.search(_subject().build(
        'sm_100a', 'cuda', multi_element='off',
        ceiling_dispatch='off').get_kernel())
    assert not HINT.search(_built(arch='gfx942', backend='hip').get_kernel())
    lexic = Context(arch='gfx942', backend='hip',
                    fp_type=Datatype.F32).target.lexic
    assert lexic.kept_value('x', Datatype.F32) is None


def test_a_row_written_back_as_read_is_kept_from_the_compiler():
    """Row 0 of `Q` is none the volume changes.  A compiler that sees the
    number stored where it was read from leaves it out, and stores the rest
    of its tile in three pieces."""
    text = _built(slot_output_read='masked').get_kernel()
    assert text.count('opaque(') == 1
    kept = re.search(r'VectorT<float, 8> \w+ = '
                     r'\{\(tensorforge::opaque\(\((\w+)\[0\]\)\)\), ', text)
    assert re.search(rf'VectorT<float, 8> {kept.group(1)} = \*', text)


def test_the_header_and_the_hint_compile():
    """With accesses of 32 bytes, for a target every nvcc knows: one that has
    no such access takes them in two."""
    if syntax.device_compiler('cuda') is None:
        pytest.skip('no nvcc')
    gen = _built(arch='sm_90a', slot_access='32')
    assert 8 in _accesses(gen)
    context = Context(arch='sm_90a', backend='cuda', fp_type=Datatype.F32)
    result = syntax.check_device_source(
        gen.get_kernel(),
        [*context.target.headers(), *gen.get_helper_headers()], 'cuda',
        arch='sm_90a', path=Path('slot_access.cuda'))
    if result.ok is None:
        pytest.skip(result.reason)
    assert result.ok, '\n'.join(result.errors())


# -- the numbers ---------------------------------------------------------------- #

@pytest.mark.parametrize('order,precision,kernel,indexed', [
    (6, 's', 'gpu_volume', False), (6, 's', 'gpu_volume', True),
    (6, 's', 'gpu_derivative', False), (6, 's', 'gpu_localFluxAll', False),
    (4, 'd', 'gpu_volume', False), (4, 'd', 'gpu_neighboringFlux[0]', False)])
def test_the_numbers_are_numpys(order, precision, kernel, indexed):
    subject = _subject(order, precision, kernel, True, indexed)
    gen = _built(order, precision, kernel, True, indexed)
    assert 32 // (8 if precision == 'd' else 4) in _accesses(gen)
    assert subject.judged(gen, padding_kept=True) == 'right'
