# SPDX-FileCopyrightText: 2026 SeisSol Group
#
# SPDX-License-Identifier: MIT
"""A merged run of in-place recurrences computes what the list written out
does.

yateto (824455b) states a recurrence `x_t = x_{t-1} + term_t * dt(t)` over a
temporary per time point as an in-place update and a copy: `x_{t-1} +=
xterm(t) * dt(t)` onto the previous time point's temporary, then `x_t =
x_{t-1}`.  Merged (`rolling.roll`), the family turns through two shared
slots (`Generator._rotate_members`), and the hole the update writes is the
one it reads: the slot the previous trip left -- or, on the first trip, the
one the prologue wrote.  Its table claimed that slot written alone
(`DeclareOperandTable._accesses`, `GetElementPtr._member_accesses`), so to
the passes nothing in the loop read it:

* with one recurrence over an odd number of trips the prologue's store of
  `x_0` into the first slot went as unread (`pir.forward`) -- nothing after
  the loop reads that slot, the last member being in the second -- and the
  first trip read whatever the slot held;
* with two in one trip, the second slots of both went onto one offset
  (`pir.allocate`), and each read the other's value -- as SeisSol's LSW
  friction kernel put slip1, slip2 and its twelve imposed-state sums on one
  window (`test_rotation_slots.py`).

Every case on the host oracle (`tensorforge.reference.kernel_eval`, through
`tools/host/corpus_check.py`), merged (`merge_variants=1`) against NumPy; and
in the source, the first slot stored ahead of the loop and the second slots
of a trip's recurrences apart.
"""

from __future__ import annotations

import contextlib
import importlib.util
import io
import re
import warnings
from pathlib import Path

import pytest

from harness.compare import relative
from tensorforge.common.basic_types import Datatype
from tensorforge.common.context import Context, Options
from tensorforge.frontend.yateto import DescriptionReader
from tensorforge.generators.generator import Generator

ROOT = Path(__file__).resolve().parent.parent
N = 8

#: name -> (time points, recurrences, chained): `chained`, the second
#: recurrence adds the first's value of the time point, `y_{t-1} += x_t *
#: dt(t)`, so that one trip of the merged run updates both (two that do not
#: depend on each other the run search interleaves, a trip each).
RECURRENCES = {
    'one_t6': (6, 'x', False),     # 5 trips: the last member in the second slot
    'one_t5': (5, 'x', False),     # 4 trips: the last member in the first slot
    'chain_t5': (5, 'xy', True),   # two recurrences a trip
    'chain_t6': (6, 'xy', True),
}


def _host():
    path = ROOT / 'tools' / 'host' / 'corpus_check.py'
    spec = importlib.util.spec_from_file_location('recurrence_corpus_check',
                                                  path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


HOST = _host()


def _tensor(name, temporary=False):
    return {'name': name, 'addressing': 'n*N+o&' if temporary else 'n&+o&',
            'residence': 'memory', 'datatype': 'f32',
            'storage': {'shape': [N], 'type': 'bbox', 'start': [0],
                        'sizes': [N]},
            'values': None, 'alignment': 0,
            'flags': {'temporary': temporary, 'constant': False}}


def _scalar(name, value=None):
    return {'name': name, 'addressing': '', 'residence': 'argument',
            'datatype': 'f32', 'storage': {'shape': [], 'type': 'full'},
            'alignment': 0,
            'values': (None if value is None
                       else {'kind': 'entries', 'data': [[[], value]]}),
            'flags': {'temporary': False, 'constant': True}}


def _ref(name):
    return {'name': name, 'indices': ['a'], 'bbox': [[0], [N]], 'offset': [0],
            'offset_from': None, 'sliced': False}


def _scale(name):
    return {'name': name, 'indices': [], 'bbox': None, 'offset': None,
            'offset_from': None, 'sliced': False}


def _op(result, arg, alpha, add=False):
    return {'type': 'multilinear', 'result': _ref(result), 'args': [_ref(arg)],
            'condition': [], 'permute': [[0]], 'target': [[0]],
            'linear': {'alpha': _scale(alpha), 'add': [0] if add else False}}


def described(steps, names, chained=False):
    """The recurrences as yateto 824455b sends them (its own capture of the
    first of `RECURRENCES` had these operations): `x_0 = xin + xterm(0) * dt(0)`,
    then per time point the update onto the previous temporary and the copy,
    and `xout = x_{steps-1}`."""
    tensors, ops = {}, []
    ones = iter(range(1000))

    def one():
        name = f'_one{next(ones)}'
        tensors[name] = _scalar(name, 1.0)
        return name

    def source(i, t):
        return f'{names[0]}_{t}' if chained and i else f'{names[i]}term({t})'

    for t in range(steps):
        tensors[f'dt({t})'] = _scalar(f'dt({t})')
    for i, n in enumerate(names):
        tensors[f'{n}in'] = _tensor(f'{n}in')
        tensors[f'{n}out'] = _tensor(f'{n}out')
        tensors[f'_tmp{n}'] = _tensor(f'_tmp{n}', temporary=True)
        for t in range(steps):
            tensors[f'{n}_{t}'] = _tensor(f'{n}_{t}', temporary=True)
            if not (chained and i):
                tensors[f'{n}term({t})'] = _tensor(f'{n}term({t})')
    for i, n in enumerate(names):
        ops += [_op(f'_tmp{n}', source(i, 0), 'dt(0)'),
                _op(f'{n}_0', f'{n}in', one()),
                _op(f'{n}_0', f'_tmp{n}', one(), add=True)]
    for t in range(1, steps):
        for i, n in enumerate(names):
            ops += [_op(f'{n}_{t - 1}', source(i, t), f'dt({t})', add=True),
                    _op(f'{n}_{t}', f'{n}_{t - 1}', one())]
    ops += [_op(f'{n}out', f'{n}_{steps - 1}', one()) for n in names]
    return {'version': 7, 'tensors': list(tensors.values()),
            'operations': ops}


def _merged(recurrence):
    descrs = DescriptionReader(None, {}).read(
        described(*RECURRENCES[recurrence]))[0]
    gen = Generator(descrs, Context(arch='sm_90', backend='cuda',
                                    fp_type=Datatype.F32,
                                    options=Options(merge_variants=True)))
    with warnings.catch_warnings(), contextlib.redirect_stdout(io.StringIO()):
        warnings.simplefilter('ignore')
        gen.generate()
    return gen


def _merged_source(recurrence):
    return _merged(recurrence).get_kernel()


_TABLE = re.compile(r'float \*const (v\d+)Table = \((batchIdv\d+) == 0\) \? '
                    r'(s\d+) : ([^;]*);')
_WINDOW = re.compile(r'\b(s\d+)\s*=\s*&localShrMem0\[(\d+)\]')


@pytest.mark.parametrize('recurrence', sorted(RECURRENCES))
def test_a_merged_recurrence_computes_what_numpy_does(recurrence):
    kernel = HOST.Kernel(described(*RECURRENCES[recurrence]), Datatype.F32,
                         'sm_90')
    want = kernel.expected()
    got, runs = kernel.run({'merge_variants': True})
    assert runs == 1
    assert want and set(got) == set(want)
    bad = {k: (got[k], w) for k, w in want.items()
           if relative(got[k], w) > 1e-9}
    assert not bad, f'{len(bad)} of {len(want)} differ, e.g. ' \
                    f'{sorted(bad.items())[:2]}'


def test_the_prologue_writes_the_slot_the_first_trip_reads():
    """One recurrence over five trips: the first trip adds onto the slot the
    prologue left `x_0` in, through the table it writes through -- so the
    prologue stores into that slot, ahead of the loop."""
    source = _merged_source('one_t6')
    head = source.index('for (int32_t batchIdv')
    written = [table for table in _TABLE.findall(source)]
    assert written, 'no table over shared slots that the loop writes'
    first = {slot for _, _, slot, _ in written}
    stored = [s for s in first
              if re.search(rf'\b{s}\[[^\]]*\]\s*=[^=]', source[:head])]
    assert stored, (f'no store into {sorted(first)} ahead of the loop: the '
                    f'first trip reads a slot nothing wrote')


def test_the_second_slots_of_a_trip_s_recurrences_are_apart():
    """Two recurrences in one trip, each through two slots: four buffers,
    every one on bytes of its own -- the slot a trip writes for the next is
    occupied while the other recurrence's is."""
    source = _merged_source('chain_t5')
    windows = {name: int(at) for name, at in _WINDOW.findall(source)}
    slots = set()
    for _, _, first, rest in _TABLE.findall(source):
        slots.add(first)
        slots.update(s for s in re.findall(r'\b(s\d+)\b', rest))
    slots &= set(windows)
    assert len(slots) == 4, sorted(slots)
    by_offset = {}
    for s in slots:
        by_offset.setdefault(windows[s], []).append(s)
    shared = {at: sorted(names) for at, names in by_offset.items()
              if len(names) > 1}
    assert not shared, shared


def test_the_binding_of_the_hole_an_update_reads_claims_its_slots_both_ways():
    """What the passes cannot follow through the pointer a trip selects, its
    binding states (`GetElementPtr._member_accesses`), for the layout check
    and the allocator: the slots of the hole the update adds onto, read and
    written; those of the hole the copy only writes, written."""
    from tensorforge.backend.pir.core import Effect, MemSpace, Op, walk_stmts
    gen = _merged('one_t6')
    claims = []
    for section in gen._sections:
        for s in walk_stmts(section.body):
            if (s.op != Op.RAWEXPR or s.attr('decl') is None
                    or len(s.accesses) < 2):
                continue
            kinds = {}
            for a in s.accesses[1:]:
                if a.space is MemSpace.SHARED:
                    kinds[id(a.base)] = kinds.get(id(a.base), 0) | int(a.kind)
            claims.append(sorted(kinds.values()))
    both = int(Effect.READ | Effect.WRITE)
    assert [both, both] in claims, claims
    assert [int(Effect.WRITE)] * 2 in claims, claims


def test_a_slot_a_binding_claims_is_occupied_around_the_loop():
    """A trip reads the slot the trip before left through a pointer its
    counter selects, which names no slot; the binding claims the slot
    (`IRBuilder.decl_expr`'s `also`), and the allocator counts that claim
    (`pir.allocate`): read at the head of the body, the slot holds what the
    trip before wrote, and `c`, defined and read in between, may not take
    its bytes."""
    from tensorforge.backend.pir.allocate import MULT, allocate
    from tensorforge.backend.pir.build import IRBuilder
    from tensorforge.backend.pir.core import (BufferType, Effect, MemSpace,
                                              Op, walk)
    b = IRBuilder(fptype=Datatype.F32, arena='shrMem')
    lane = b.thread_id('x')
    slot = b.alloc(Datatype.F32, (32,), MemSpace.SHARED, hint='slot')
    c = b.alloc(Datatype.F32, (32,), MemSpace.SHARED, hint='c')
    window = b.alloc(Datatype.F32, (32,), MemSpace.SHARED, hint='window')
    b.mark('defines', slot)
    b.store(slot, b.const(0.0), lane)
    with b.for_(0, 4, 1):
        b.decl_expr('float *const p', 'window',
                    BufferType(Datatype.F32, (32,), MemSpace.SHARED), window,
                    extern='p',
                    also=((Effect.READ, slot), (Effect.WRITE, slot)))
        b.mark('defines', c)
        b.store(c, b.const(1.0), lane)
        b.load(c, lane, hint='d')
    out, _ = allocate(tuple(b.finish()), arenas={'shrMem': MULT})
    offsets = {s.target[0].hint: s.attr('offset') for s, _ in walk(out)
               if s.op == Op.ALLOC and s.target
               and s.attr('arena') is not None}
    assert offsets['slot'] != offsets['c'], offsets
