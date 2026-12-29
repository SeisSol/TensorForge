# SPDX-FileCopyrightText: 2026 SeisSol Group
#
# SPDX-License-Identifier: MIT
"""Two loads one round of the forward of memory takes (`pir.forward`), of
which only one may be taken.

A load whose lanes nothing reads may be taken where only the lanes read
agree: an image of two columns, the second just stored from a register and
the first not, of which only the second is read, becomes a read of that
register in every execution -- the first column's too.  And a load of an
element the lanes loaded before reads the register that load's value went
into (`Flow._fetches`): a later read of the first column, from the image's
cells of it.  Each holds alone; one round taking both reads the second
column where the first stood.

SeisSol's poroelastic space-time predictor is that, once a quantity: each
quantity's update adds onto its own column of the predictor, and the next
one's stage of the predictor spans the column just stored and its own.  Taken
together, every update after the first added onto the first's result
(`_Forward._clashes`).  The predictor is checked here on the host oracle
against NumPy over its description; the two halves of the refusal on bodies
built by hand, each alone.
"""

from __future__ import annotations

import contextlib
import copy
import hashlib
import io
import re
import warnings

import numpy as np
import pytest

from tensorforge.backend.pir import IRBuilder, verify
from tensorforge.backend.pir.core import (BOOL, INDEX, SIZE, BufferType,
                                          Effect, MemSpace, Op, ScalarType,
                                          Uniformity, walk_stmts)
from tensorforge.backend.pir.forward import forward_memory
from tensorforge.common.basic_types import Datatype

F32 = Datatype.F32
LANES = 32
ROWS = 24
#: Two columns, each at two time levels: column `j` at level `t` is column
#: `j + 2 t` of `q`.
COLS = 4
REAL = ScalarType(F32)


class _Body:
    """`q`, an element's `ROWS x COLS` in global memory, and `p`, one a
    lane; `u` the update of column 1, `w` the image of columns 0 and 1, `v`
    the read of column 0, each a level a register."""

    def __init__(self):
        b = self.b = IRBuilder(fptype=F32, arena='shrMem')
        k = b.extern_value('element', SIZE, uniform=Uniformity.MULT,
                           hint='k')
        self.q = b.decl_expr(
            'float *const __restrict__ glb_m0', '&m0[{0} * 96]',
            BufferType(F32, (ROWS * COLS,), MemSpace.GLOBAL), 'm0', args=(k,),
            kind=Effect.READ, space=MemSpace.GLOBAL, hint='glb_m0',
            extern='glb_m0')
        self.p = b.decl_expr(
            'float *const __restrict__ glb_m1', '&m1[{0} * 32]',
            BufferType(F32, (LANES,), MemSpace.GLOBAL), 'm1', args=(k,),
            kind=Effect.READ, space=MemSpace.GLOBAL, hint='glb_m1',
            extern='glb_m1')
        self.lane = b.op('rem', INDEX, b.thread_id('x'), LANES, hint='lead')
        self.valid = b.op('lt', BOOL, self.lane, ROWS, hint='g')
        self.u = self._registers('u', 2)
        self.w = self._registers('w', 4)
        self.v = self._registers('v', 2)

    def _registers(self, name, n):
        return self.b.alloc(F32, (n,), MemSpace.REGISTER, hint=name,
                            extern=name, init='{}')

    def _slot(self, j, t):
        return self.b.op('add', INDEX, j, self.b.op('mul', INDEX, t, 2))

    def _at(self, j, t):
        b = self.b
        return b.op('add', INDEX, self.lane,
                    b.op('mul', INDEX, self._slot(j, t), ROWS), hint='a')

    def update(self):
        """Column 1 from registers: `u(t) = 2 p`, `q(1, t) = u(t)` -- one
        quantity's update, stored."""
        b = self.b
        with b.for_(0, 2, 1, unroll=True) as th:
            b.store(self.u, b.op('mul', REAL, b.load(self.p, self.lane), 2.0),
                    th.induction)
        with b.if_(self.valid):
            with b.for_(0, 2, 1, unroll=True) as th:
                t = th.induction
                b.store(self.q, b.load(self.u, t), self._at(1, t))

    def image(self):
        """Columns 0 and 1 into `w`, of which only column 1 is read."""
        b = self.b
        with b.if_(self.valid):
            with b.for_(0, 2, 1, unroll=True) as jh:
                with b.for_(0, 2, 1, unroll=True) as th:
                    j, t = jh.induction, th.induction
                    b.store(self.w, b.load(self.q, self._at(j, t)),
                            self._slot(j, t))
        b.store(self.p, b.op('add', REAL, b.load(self.w, 1),
                             b.load(self.w, 3)), self.lane)

    def column0(self):
        """Column 0 into `v`, and read: the next accumulation's bias, a
        column nothing stored."""
        b = self.b
        with b.if_(self.valid):
            with b.for_(0, 2, 1, unroll=True) as th:
                t = th.induction
                b.store(self.v, b.load(self.q, self._at(0, t)), t)
        b.store(self.p, b.op('add', REAL, b.load(self.v, 0),
                             b.load(self.v, 1)), self.lane)

    def overwrite_v(self):
        """`v(t) = 3 v(t)`: `v` holds what the read of column 0 found no
        longer."""
        b = self.b
        with b.for_(0, 2, 1, unroll=True) as th:
            t = th.induction
            b.store(self.v, b.op('mul', REAL, b.load(self.v, t), 3.0), t)

    def scatter0(self):
        """Column 0 stored, each lane's row of it by the lane before, of a
        number the lanes do not share: a write no load of the lanes found
        yet, and not their own."""
        b = self.b
        before = b.op('rem', INDEX, b.op('add', INDEX, self.lane, 1), ROWS,
                      hint='n')
        value = b.op('mul', REAL, b.load(self.p, self.lane), 3.0, hint='x')
        with b.if_(self.valid):
            with b.for_(0, 2, 1, unroll=True) as th:
                t = th.induction
                b.store(self.q, value, b.op(
                    'add', INDEX, before,
                    b.op('mul', INDEX, self._slot(0, t), ROWS)))

    def run(self, rounds=4):
        body = self.b.finish()
        verify(body)
        out = forward_memory(body, self.b.scratch, threads=LANES,
                             arena='shrMem', rounds=rounds, fetches=True)
        verify(out)
        return out


def _sources(out, register):
    """What each store into `register` stores, by the statement that
    computes it: `('global', ...)`, a load of `q`; `('register', name)`, a
    load of another register; else the operation."""
    defs = {t.id: s for s in walk_stmts(out) for t in s.target}
    found = []
    for s in walk_stmts(out):
        if (s.op != Op.STORE or not s.accesses
                or s.accesses[0].base is not register and s.args[0] is not register):
            continue
        d = defs.get(s.args[1].id) if hasattr(s.args[1], 'id') else None
        if d is not None and d.op == Op.LOAD and d.accesses:
            found.append((d.accesses[0].space, d.args[0]))
        else:
            found.append((None, d.op if d is not None else s.args[1]))
    return found


def test_a_load_of_a_column_is_not_taken_from_an_image_the_round_rebuilt():
    """Column 1 stored from `u`, then the image of columns 0 and 1 -- only
    column 1 read -- then column 0 read: the round takes the image from `u`
    in every execution, the first column's included, which nothing read;
    the read of column 0 then reads `q` as it stands, and not the image the
    same round rebuilt onto `u`."""
    t = _Body()
    t.update()
    t.image()
    t.column0()
    out = t.run()
    found = _sources(out, t.v)
    assert found and all(space is MemSpace.GLOBAL and base is t.q
                         for space, base in found), found


def test_an_image_a_load_is_taken_from_is_not_rebuilt_onto_unread_lanes():
    """The image ahead of a loop whose trips read column 0, overwrite what
    they read it into, have the lane before store column 0, store column 1
    from `u` and stage the image again: a trip's read of column 0 is taken
    from the image the trip before staged -- the first, from the one ahead
    of the loop -- and the loop's image, which comes later in the walk, is
    not then taken from `u` in the executions of column 0: nothing read
    those when the round began, and the read of column 0 does now.  The
    other order than the predictor's, which a loop alone has."""
    t = _Body()
    t.image()
    with t.b.for_(0, 2, 1, unroll=True):
        t.column0()
        t.overwrite_v()
        t.scatter0()
        t.update()
        t.image()
    out = t.run()
    # The read of column 0 is taken from the images: two loads of `q` are
    # left ...
    loads = [s for s in walk_stmts(out) if s.op == Op.LOAD and s.accesses
             and s.accesses[0].space is MemSpace.GLOBAL and s.args[0] is t.q]
    assert len(loads) == 2, len(loads)
    # ... the images', ahead of the loop and in it, both of which still
    # read what `q` holds.
    found = _sources(out, t.w)
    assert len(found) == 2 and all(space is MemSpace.GLOBAL and base is t.q
                                   for space, base in found), found


# --------------------------------------------------------------------------- #
# The poroelastic space-time predictor, on the oracle
# --------------------------------------------------------------------------- #

SYSTEM = 'poroelastic-stp'
KERNEL = 'gpu_spaceTimePredictor'
#: The oracle's fill of what nothing presets (`kernel_eval.Slot`).
SEED = 11


def _random(name, element, shape):
    digest = hashlib.sha256(f'{SEED}:{name}:{element}'.encode()).digest()
    rng = np.random.default_rng(int.from_bytes(digest[:8], 'little'))
    return rng.uniform(-1.0, 1.0, size=shape) if shape else rng.uniform(0.5, 1.5)


def _box(tensor):
    """`(shape, start, sizes)` of a tensor yateto stores as a dense box."""
    storage = tensor['storage']
    shape = list(storage.get('shape') or [])
    if storage['type'] == 'full':
        return shape, [0] * len(shape), shape
    assert storage['type'] == 'bbox', storage['type']
    return shape, list(storage['start']), list(storage['sizes'])


def _slots(array, tensor):
    """`array`'s storage slots: the box, first index fastest."""
    shape, start, sizes = _box(tensor)
    if not shape:
        return [float(array)]
    box = array[tuple(slice(s, s + n) for s, n in zip(start, sizes))]
    return [float(x) for x in box.reshape(-1, order='F')]


def _logical(tensor):
    """A constant tensor's numbers, dense."""
    shape = tuple(_box(tensor)[0])
    out = np.zeros(shape)
    assert tensor['values']['kind'] == 'entries'
    for index, value in tensor['values']['data']:
        out[tuple(index)] = float(value)
    return out


def _view(v, ranges=None):
    """The slices a view of yateto's names: its box, shifted where sliced."""
    lo, hi = v['bbox'] if v['bbox'] else ([], [])
    offset = v.get('offset') if v.get('sliced') else None
    offset = offset or [0] * len(lo)
    ranges = list(zip(lo, hi)) if ranges is None else ranges
    return tuple(slice(o + a, o + b) for o, (a, b) in zip(offset, ranges))


def _numpy(desc, arrays):
    """The description over `arrays`, by yateto's names, in double: each
    operation over the ranges its views share, an assignment clearing its
    box first, an accumulation adding into it."""
    arrays = {name: np.array(a, dtype=float) for name, a in arrays.items()}
    for op in desc['operations']:
        assert op['type'] == 'multilinear' or op.get('optype') == 'Mul', op['type']
        result, args = op['result'], op['args']
        linear = op.get('linear') or {}
        alpha = 1.0
        if linear.get('alpha') is not None:
            alpha = float(np.asarray(arrays[linear['alpha']['name']]).reshape(-1)[0])
        ranges = {}
        for v in [result] + args:
            for index, (lo, hi) in zip(v['indices'], zip(*v['bbox']) if v['bbox'] else ()):
                was = ranges.get(index, (lo, hi))
                ranges[index] = (max(was[0], lo), min(was[1], hi))
        operands = [arrays[v['name']][_view(v, [ranges[i] for i in v['indices']])]
                    if v['bbox'] else np.asarray(arrays[v['name']]).reshape(())
                    for v in args]
        value = alpha * np.einsum(
            ','.join(''.join(v['indices']) for v in args) + '->'
            + ''.join(result['indices']), *operands)
        dest = arrays[result['name']]
        window = _view(result, [ranges[i] for i in result['indices']])
        if linear.get('add', False) is False:
            dest[_view(result)] = 0.0
            dest[window] = value
        else:
            dest[window] += value
    return arrays


def _predictor(order):
    """The predictor's description at `order` in single precision, and its
    kernel for sm_86, with the defaults."""
    import seissol_suite as suite
    from tensorforge.common.context import Context
    from tensorforge.frontend.yateto import DescriptionReader
    from tensorforge.generators.generator import Generator
    desc = suite.description(SYSTEM, f'{SYSTEM}-o{order}-s', KERNEL)
    descrs = DescriptionReader(None, {}).read(copy.deepcopy(desc))[0]
    gen = Generator(descrs, Context(arch='sm_86', backend='cuda', fp_type=F32))
    with contextlib.redirect_stdout(io.StringIO()), warnings.catch_warnings():
        warnings.simplefilter('ignore')
        gen.generate()
    return desc, gen


@pytest.mark.oracle
@pytest.mark.parametrize('order', [3, pytest.param(6, marks=pytest.mark.slow)])
def test_the_space_time_predictor_is_what_its_description_says(order):
    """The predictor on the oracle, every input preset -- a constant in the
    order the kernel reads it (`Tensor.storage_values`), as the caller writes
    it from the layout offered -- against NumPy over the description: the
    predictor and its time integral, exact.  Before the refusal, 85 % and 97
    % off at order 3."""
    from tensorforge.reference import kernel_eval
    desc, gen = _predictor(order)
    src = gen.get_kernel()
    head = src[:src.find('{', src.find('__global__'))]
    tables = set(re.findall(r'\*\s*(?:const\s*)?\*\s*(?:__restrict__\s*)?(m\d+)\b', head))
    params = set(re.findall(r'\b(m\d+)\b', head))
    tensors = {}
    for outer in gen.descr_list:
        for d in outer.operations():
            for m in d.matrix_list():
                t = getattr(m, 'tensor', m)
                if getattr(t, 'alias', None) and getattr(t, 'name', None):
                    tensors.setdefault(t.alias, t)
    described = {t['name']: t for t in desc['tensors']}
    arrays, preset = {}, {}
    for alias, tensor in described.items():
        mine = tensors.get(alias)
        if tensor.get('values') is not None:
            arrays[alias] = _logical(tensor)
            if mine is not None and mine.name in params:
                stored = mine.storage_values()
                preset[mine.name] = (list(stored) if stored is not None
                                     else _slots(arrays[alias], tensor))
        elif tensor['flags']['temporary']:
            arrays[alias] = np.zeros(_box(tensor)[0])
        elif tensor['residence'] == 'argument':
            arrays[alias] = np.array(0.05)
            preset[mine.name] = 0.05
        else:
            arrays[alias] = _random(alias, 0, tuple(_box(tensor)[0]))
            assert mine.name in tables, alias
            preset[f'{mine.name}@0'] = _slots(arrays[alias], tensor)
    lanes, mults = kernel_eval.launch_geometry(gen.get_launcher())
    races = []
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        mem = kernel_eval.evaluate_wave(src, lanes, seed=SEED, globals_only=True,
                                        mults=mults, block=True, preset=preset,
                                        elements=1, races=races)
    assert not races, races[:3]
    want = _numpy(desc, arrays)
    fill = kernel_eval.Slot(SEED)
    written = {op['result']['name'] for op in desc['operations']}
    outputs = sorted(a for a in written if not described[a]['flags']['temporary'])
    assert outputs == ['I', 'spaceTimePredictor']
    for alias in outputs:
        tensor, name = described[alias], tensors[alias].name
        shape, start, sizes = _box(tensor)
        slots = [mem.get((f'{name}@0', s), fill.read(f'{name}@0', s))
                 for s in range(int(np.prod(sizes)))]
        got = np.zeros(shape)
        got[tuple(slice(s, s + n) for s, n in zip(start, sizes))] = \
            np.reshape(slots, sizes, order='F')
        # The cells the description reaches: its views' union.
        reach = [0] * len(shape)
        for op in desc['operations']:
            for v in [op['result']] + op['args']:
                if v['name'] == alias and v['bbox']:
                    offset = v['offset'] if v.get('sliced') else [0] * len(shape)
                    reach = [max(r, o + h) for r, o, h in zip(reach, offset, v['bbox'][1])]
        cells = tuple(slice(0, n) for n in reach)
        error = np.sqrt(np.sum((got[cells] - want[alias][cells]) ** 2)
                        / np.sum(want[alias][cells] ** 2))
        assert error < 1e-12, (alias, error)
