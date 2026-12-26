# SPDX-FileCopyrightText: 2026 SeisSol Group
#
# SPDX-License-Identifier: MIT
"""What a nest written out asks for again and again (`pir.repeats`): from the
second time on it is a copy of what the first one added, and the body is the
one that building it every time gives -- every statement in its place, every
value under its number.

First on a builder by hand, where each thing a copy could get wrong is one
scenario written twice, with the copies and without; then on the bodies of
whole kernels.
"""

from __future__ import annotations

import contextlib
import dataclasses
import importlib.util
import io
import warnings
from collections import Counter
from pathlib import Path

import numpy as np
import pytest

from tensorforge.backend.instructions.abstract_instruction import (
    AbstractInstruction)
from tensorforge.backend.instructions.compute.multilinear import (
    MultilinearInstruction)
from tensorforge.backend.pir import IRBuilder
from tensorforge.backend.pir.core import (BOOL, INDEX, Access, IRError,
                                          LaneAxis, MemSpace, Region,
                                          RegisterLayout, ScalarType, Stmt,
                                          Uniformity, Value)
from tensorforge.backend.pir.repeats import Repeats
from tensorforge.backend.symbol import (Immediate, LeadIndex, Symbol,
                                        SymbolType, VecIndex, Variable,
                                        index_key)
from tensorforge.common.basic_types import Addressing, Datatype
from tensorforge.common.context import Context, Options
from tensorforge.common.matrix.boundingbox import BoundingBox
from tensorforge.common.matrix.tensor import SubTensor, Tensor
from tensorforge.generators import lanes as lanes_mod
from tensorforge.generators.descriptions import MultilinearDescr
from tensorforge.generators.generator import Generator

CASES = Path(__file__).resolve().parent / 'cases'
F32 = Datatype.F32
REAL = ScalarType(F32)
LANES = 32


def _spelled(x, transfers=None):
    """`x` as nested tuples of all it says: a value by its number, a buffer
    by its name, a transfer by its place among those of the body."""
    transfers = {} if transfers is None else transfers

    def spelled(x):
        if isinstance(x, Value):
            return ('v', x.id, x.hint, x.type, x.uniformity, x.layout, x.quals)
        if isinstance(x, (tuple, list)):
            if len(x) == 2 and x[0] == 'transfer':
                return x[0], transfers.setdefault(x[1], len(transfers))
            return tuple([spelled(y) for y in x])
        if isinstance(x, (Stmt, Region, Access)):
            return tuple([spelled(getattr(x, f.name))
                          for f in dataclasses.fields(x) if f.init])
        if isinstance(x, (int, float, np.number)):
            return type(x).__name__, x
        return getattr(x, 'name', x)
    return spelled(x)


# -- on a builder by hand ---------------------------------------------------- #

class Nest:
    """A body with an image of a lane's own, and `cell`, a read of it at an
    index the builder shares, asked for under one name."""

    def __init__(self, copies=True):
        b = self.b = IRBuilder(fptype=F32, arena='shrMem')
        self.image = b.alloc(F32, (64,), MemSpace.REGISTER, hint='r0',
                             extern='r0', init='{}')
        b.store(self.image, 0.0, 0)
        self.lane = b.op('rem', INDEX, b.thread_id('x'), LANES, hint='lead')
        self.below = b.op('lt', BOOL, self.lane, 8, hint='g')
        #: What the build reads that is another value each time.
        self.latest = None
        self.again = (b.repeats() if copies
                      else lambda key, build, given=None: build())
        self.built = 0

    def cell(self):
        return self.b.load(self.image, self.b.op('add', INDEX, self.lane, 1))

    def asked(self, build, key='cell', **given):
        """`build(self)`, asked for under `key`."""
        def counted():
            self.built += 1
            return build(self)
        return self.again(key, counted, **given)

    def ask(self, build=None, times=1, **given):
        """The same as often as `times` says, and what comes back stored, so
        that the body shows it."""
        for _ in range(times):
            out = self.asked(build or Nest.cell, **given)
            if out is not None:
                self.b.store(self.image, out, 40)


def in_a_row(n):
    n.ask(times=5)


def under_a_guard(n):
    """What was computed ahead of it is found in it."""
    n.ask(times=2)
    with n.b.if_(n.below):
        n.ask(times=2)


def behind_the_scope(n):
    """What was computed in the guard is not found behind it."""
    with n.b.if_(n.below):
        n.ask(times=2)
    n.ask(times=2)


def in_a_loop_opened_since(n):
    n.ask(times=2)
    with n.b.for_(0, 4, 1):
        n.ask(times=2)


def _at(n):
    """A cell at an index written in place."""
    return n.b.load(n.image, n.b.op('add', INDEX, n.at, 1))


def behind_a_write_in_place(n):
    n.at = n.b.declare(INDEX, hint='at')
    n.ask(_at, times=3)
    n.b.assign(n.at, 3)
    n.ask(_at, times=2)


def _from_the_pointer(n):
    """A cell at an index computed from the pointer to another image."""
    return n.b.load(n.image, n.b.op('add', INDEX, n.other, 1))


def _another_image(n):
    n.other = n.b.alloc(F32, (4,), MemSpace.REGISTER, hint='r1',
                        extern='r1', init='{}')


def behind_the_first_write_of_an_image(n):
    _another_image(n)
    n.ask(_from_the_pointer, times=3)
    n.b.store(n.other, 1.0, 0)
    n.ask(_from_the_pointer)


def behind_every_write_of_an_image(n):
    _another_image(n)
    for _ in range(4):
        n.b.store(n.other, 1.0, 0)
        n.ask(_from_the_pointer)


def behind_an_attempt_given_up(n):
    with n.b.speculative() as attempt:
        n.ask(times=2)
        attempt.discard()
    n.ask(times=2)


def _laid_out(n):
    return n.b.load(n.image, 2, layout=n.latest)


def behind_something_noted_outside(n):
    """The operand's layout, say, that a fill notes on its symbol
    (`Symbol._note_layout`)."""
    n.ask(_laid_out, times=2)
    n.latest = RegisterLayout((LaneAxis(LANES, 1),))
    n.b.on_rollback(lambda: None)
    n.ask(_laid_out, times=2)


def _of_memory(n):
    return n.b.load(n.shared, 2)


def behind_another_operation(n):
    """A read of memory says which operation asked for it."""
    n.shared = n.b.alloc(F32, (64,), MemSpace.SHARED, hint='s0')
    n.b.begin_operation()
    n.ask(_of_memory, times=2)
    n.b.begin_operation()
    n.ask(_of_memory, times=2)


def _guarded(n):
    with n.b.if_(n.below):
        n.b.store(n.image, 1.0, 0)


def a_guard(n):
    n.ask(_guarded, times=4)


def _one_transfer(n):
    with n.b.transfer():
        n.b.store(n.image, 1.0, 0)


def a_transfer(n):
    """Two written in a row stay two (`IRBuilder.transfer`)."""
    n.ask(_one_transfer, times=4)


def _with_a_number_lost(n):
    n.b.value(REAL, hint='lost')
    return n.b.load(n.image, 2)


def a_number_nobody_shows(n):
    n.ask(_with_a_number_lost, times=4)


def _under_its_own(n):
    n.b.store(n.image, 1.0, 0, predicate=n.b.load(n.image, 1, type_=BOOL))


def a_predicate_of_its_own(n):
    n.ask(_under_its_own, times=4)


def _through_its_own(n):
    at = n.b.load(n.image, 1, type_=n.image.type)
    return n.b.load(at, 2)


def a_pointer_of_its_own(n):
    """What the load reads through says which memory that is
    (`Stmt.accesses`)."""
    n.ask(_through_its_own, times=4)


def _two(n):
    return n.b.load(n.image, 1), n.b.load(n.image, 2)


def two_results(n):
    for _ in range(4):
        for x in n.asked(_two):
            n.b.store(n.image, x, 40)


def _in_text(n):
    x = n.b.load(n.image, 2)
    return n.b.rawexpr(f'f({x})')


def a_value_named_in_text(n):
    n.ask(_in_text, times=4)


def _in_an_attribute(n):
    x = n.b.load(n.image, 2)
    return n.b.rawexpr('f({0})', x, attrs=(('of', (x, 1)),))


def a_value_named_in_an_attribute(n):
    n.ask(_in_an_attribute, times=4)


def _declares(n):
    return n.b.load(n.image, 2, extern='named')


def a_name_of_its_own(n):
    n.ask(_declares, times=4)


def _chooses(n):
    """A pointer chosen once and kept outside the builder
    (`Symbol.stacked_binding`), and what is read through it."""
    if n.latest is None:
        n.latest = n.b.load(n.image, 5, extern='chosen')
    return n.b.rawexpr('{0}[2]', n.latest)


def something_only_the_first_adds(n):
    n.ask(_chooses, times=4)


def _written(n):
    n.b.store(n.image, n.latest, 3)


def a_value_it_is_given(n):
    for i in range(4):
        n.latest = n.b.load(n.image, i)
        n.ask(_written, given=n.latest)


def _paired(n):
    pair = n.b.pack(ScalarType(F32, 2), n.latest, n.latest)
    return n.b.extract(pair, 1)


def a_value_of_another_kind(n):
    """The lanes' own where the others were one for all of them: what is
    packed from it is as well."""
    for uniform in (Uniformity.GRID, Uniformity.GRID, Uniformity.LANE,
                    Uniformity.GRID):
        n.latest = n.b.load(n.image, 1, uniform=uniform)
        n.ask(_paired, given=n.latest)


def _negated(n):
    n.b.store(n.image, n.b.op('neg', REAL, n.latest), 3)


def arithmetic_over_what_it_is_given(n):
    """Which the asker has computed before every other time."""
    for i in range(4):
        n.latest = n.b.load(n.image, i)
        if i % 2:
            n.b.op('neg', REAL, n.latest)
        n.ask(_negated, given=n.latest)


def _one_more_than_negated(n):
    b = n.b
    b.store(n.image, b.op('add', REAL, b.op('neg', REAL, n.latest), 1.0), 3)


def further_arithmetic_over_it(n):
    """The build finds the first half of it, which is another value each
    time like the one it was computed from."""
    for i in range(4):
        n.latest = n.b.load(n.image, i)
        n.b.op('neg', REAL, n.latest)
        n.ask(_one_more_than_negated, given=n.latest)


def _handed_back(n):
    n.b.store(n.image, n.latest, 3)
    return n.latest


def what_it_is_given_as_its_result(n):
    for i in range(4):
        n.latest = n.b.load(n.image, i)
        n.ask(_handed_back, given=n.latest)


def _and_its_negative(n):
    x = n.b.load(n.image, 2)
    n.b.store(n.image, n.b.op('neg', REAL, x), 3)
    return x


def arithmetic_over_its_result(n):
    """Which the asker computes as well, and finds."""
    for _ in range(4):
        n.b.store(n.image, n.b.op('neg', REAL, n.asked(_and_its_negative)), 4)


def _halved(n):
    b = n.b
    return b.op('mul', REAL, b.op('add', REAL, b.load(n.image, 2), 1.0), 0.5)


def arithmetic_of_its_own(n):
    """Over a value nobody else has."""
    n.ask(_halved, times=4)


def _an_index(n):
    return n.b.op('add', INDEX, n.lane, 7)


def an_index_the_builder_shares(n):
    """Which is one value however often it is asked for."""
    n.ask(_an_index, times=4)


#: Each scenario, and how often it builds what it asks for.
SCENARIOS = [
    (in_a_row, 1), (under_a_guard, 1), (behind_the_scope, 2),
    (in_a_loop_opened_since, 2), (behind_a_write_in_place, 3),
    (behind_the_first_write_of_an_image, 2),
    (behind_every_write_of_an_image, 4), (behind_an_attempt_given_up, 2),
    (behind_something_noted_outside, 2), (behind_another_operation, 2),
    (a_guard, 4), (a_transfer, 4), (a_number_nobody_shows, 4),
    (a_predicate_of_its_own, 4), (a_pointer_of_its_own, 4), (two_results, 4),
    (a_value_named_in_text, 4), (a_value_named_in_an_attribute, 4),
    (a_name_of_its_own, 4),
    (something_only_the_first_adds, 2), (a_value_it_is_given, 1),
    (a_value_of_another_kind, 2), (arithmetic_over_what_it_is_given, 4),
    (further_arithmetic_over_it, 4), (what_it_is_given_as_its_result, 4),
    (arithmetic_over_its_result, 4), (arithmetic_of_its_own, 1),
    (an_index_the_builder_shares, 1)]


@pytest.mark.parametrize('scenario, built', SCENARIOS,
                         ids=[s.__name__ for s, _ in SCENARIOS])
def test_a_copy_is_what_building_it_again_adds(scenario, built):
    """And what a copy would not say is built."""
    copied, plain = Nest(), Nest(copies=False)
    scenario(copied)
    scenario(plain)
    assert _spelled(copied.b.finish()) == _spelled(plain.b.finish())
    assert copied.built == built


def test_a_loop_is_told_what_its_body_reads_from_ahead():
    """An index shared from ahead of a loop whose body writes what it is
    computed from is refused where the loop closes (`IRBuilder.pop`), however
    often it was asked for ahead of the loop."""
    n = Nest()
    n.at = n.b.declare(INDEX, hint='at')
    n.ask(_at, times=3)
    with pytest.raises(IRError, match='shared from ahead of a loop'):
        with n.b.for_(0, 4, 1):
            n.ask(_at)
            n.b.assign(n.at, 3)


def test_what_has_no_name_is_built_every_time():
    n = Nest()
    for _ in range(4):
        n.b.store(n.image, n.asked(Nest.cell, key=None), 40)
    assert n.built == 4


# -- on the bodies of whole kernels ------------------------------------------ #

def _tensor(name, *shape):
    shape = list(shape)
    return SubTensor(Tensor(shape, Addressing.STRIDED,
                            BoundingBox([0] * len(shape), shape), alias=name,
                            datatype=F32))


def _product(rows=35, steps=6, columns=5):
    """``C[m, n] = A[m, k] B[k, n]``."""
    return [MultilinearDescr(
        _tensor('C', rows, columns),
        [_tensor('A', rows, steps), _tensor('B', steps, columns)],
        [[0, -1], [-1, 1]], [[0, 1], [0, 1]])]


def _one_row_more():
    """The same over one row more than two for every lane."""
    return _product(rows=2 * LANES + 1)


def _row_by_row(rows=32, steps=6):
    """``C[m] = A[m, k] B[m, k]``: two operands read at one index."""
    return [MultilinearDescr(
        _tensor('C', rows), [_tensor('A', rows, steps),
                             _tensor('B', rows, steps)],
        [[0, -1], [0, -1]], [[0, 1], [0, 1]])]


def _case(name):
    def descrs():
        spec = importlib.util.spec_from_file_location(
            'tf_repeats__' + name, next(CASES.rglob(f'{name}.py')))
        case = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(case)
        return case.descr_list()
    descrs.__name__ = name
    return descrs


def _built(monkeypatch, descrs, arch, backend, width=1, **options):
    """The per-element kernel of `descrs`, `width` rows a lane, and every
    body built on the way to it, ahead of the passes."""
    context = Context(arch=arch, backend=backend, fp_type=F32,
                      options=Options(multi_element='off',
                                      lead_vectorize=width > 1, **options))
    lanes = None if width == 1 else dataclasses.replace(
        lanes_mod.deduce(descrs(), context), lead_width=width)
    generator = Generator(descrs(), context, lanes=lanes)
    raw = []
    optimize = AbstractInstruction._optimize_shared_body
    with monkeypatch.context() as patch:
        patch.setattr(
            AbstractInstruction, '_optimize_shared_body',
            staticmethod(lambda context, builder, body, *a, **k: (
                raw.append(_spelled(body)),
                optimize(context, builder, body, *a, **k))[1]))
        with contextlib.redirect_stdout(io.StringIO()), \
                warnings.catch_warnings():
            warnings.simplefilter('ignore')
            generator.generate()
    return raw, generator.get_kernel()


KERNELS = [
    (_product, 'sm_90', 'cuda', 1, {}),
    # Two steps a body, of which each reads operands of its own.
    (_product, 'sm_90', 'cuda', 1, {'k_width': 2}),
    # The steps of one output dealt to three images.
    (_product, 'sm_90', 'cuda', 1, {'fma_partial_sums': 3}),
    # Two rows a lane, under a guard, and the last of the 35 read and written
    # by itself.
    (_product, 'sm_100a', 'cuda', 2, {}),
    # No guard between the two: what both take from `B` is a pair of an
    # element for the one and the element for the other.
    (_one_row_more, 'sm_100a', 'cuda', 2, {}),
    # A loop, and two steps behind it.
    (_product, 'sm_90', 'cuda', 1, {'k_unroll_max': 4,
                                    'k_unroll_max_tail': 2}),
    (_row_by_row, 'sm_90', 'cuda', 1, {}),
    (_case('known_zero_rows'), 'sm_90', 'cuda', 1, {}),
    (_case('slice_offset_a'), 'sm_90', 'cuda', 1, {}),
    (_product, 'pvc', 'oneapi', 1, {}),
    (_product, 'pvc', 'esimd', 1, {})]


@pytest.mark.parametrize(
    'descrs, arch, backend, width, options', KERNELS,
    ids=['-'.join([k[0].__name__.strip('_'), k[1], k[2], str(k[3]), *k[4]])
         for k in KERNELS])
def test_a_body_is_the_one_that_builds_every_access(
        monkeypatch, descrs, arch, backend, width, options):
    asked, built = [], []
    call = Repeats.__call__

    def counted(self, key, build, given=None):
        asked.append(key)
        return call(self, key, lambda: (built.append(key), build())[1], given)

    monkeypatch.setattr(Repeats, '__call__', counted)
    copied = _built(monkeypatch, descrs, arch, backend, width, **options)
    assert len(built) < len(asked), 'nothing was copied'
    monkeypatch.setattr(Repeats, '__call__',
                        lambda self, key, build, given=None: build())
    assert _built(monkeypatch, descrs, arch, backend, width,
                  **options) == copied


def test_a_cell_is_asked_for_once(monkeypatch):
    """A product reads every cell of its image once a step and each of its
    operands' once an output.  Once more where the first store into the image
    says how that lies on the lanes, and once more where it writes it."""
    asked, zeros, nests = Counter(), Counter(), []
    for access in ('load', 'store'):
        ask = getattr(Symbol, access)

        def counted(self, writer, context, variable, index, *a, _ask=ask,
                    _access=access, **k):
            asked[(writer.uid, _access, self.name,
                   tuple(map(index_key, index)))] += 1
            return _ask(self, writer, context, variable, index, *a, **k)
        monkeypatch.setattr(Symbol, access, counted)
    known = MultilinearInstruction._known_zero

    def known_zero(self, i, index):
        if not any(self is nest for nest in nests):
            nests.append(self)
        at = next(j for j, nest in enumerate(nests) if nest is self)
        zeros[(at, i, tuple(map(index_key, index)))] += 1
        return known(self, i, index)
    monkeypatch.setattr(MultilinearInstruction, '_known_zero', known_zero)
    raw, _ = _built(monkeypatch, lambda: _product(32, 9, 9), 'sm_90', 'cuda')
    assert len(asked) >= 9 * 9
    assert max(asked.values()) <= 3
    # A nest is built once a body.
    assert max(zeros.values()) <= len(raw)


def test_a_layout_is_noted_once():
    """Each store into an image says how it lies on the lanes, and what is
    noted outside the body lets no copy stand (`IRBuilder._epoch`)."""
    b = IRBuilder(fptype=F32)
    image = Symbol('r0', SymbolType.Register, None)
    layout = LeadIndex(0, LANES, 1).layout()
    image._note_layout(layout, b)
    noted = b._epoch
    image._note_layout(LeadIndex(1, LANES, 1).layout(), b)
    assert image.layout == layout
    assert b._epoch == noted
    image._note_layout(RegisterLayout((LaneAxis(16, 1),)), b)
    assert b._epoch > noted


def test_a_layout_keeps_the_numbers_it_is_given():
    """It is one object for every index spread the same way, and another one
    for numpy's integers, which a comment spells in their own way."""
    layout = LeadIndex(0, LANES, 1).layout()
    assert LeadIndex(1, LANES, 1).layout() is layout
    numpys = LeadIndex(0, np.int64(LANES), 1).layout()
    assert numpys == layout
    assert [type(x.axes[0].block) for x in (layout, numpys)] == [int, np.int64]


def test_a_name_tells_apart_what_an_access_goes_by():
    lead = LeadIndex(0, LANES, 1)
    values = [Immediate(3, Datatype.I32), 3, lead, LeadIndex(1, LANES, 1),
              LeadIndex(0, 16, 1), LeadIndex(0, 16, 2),
              LeadIndex(0, LANES, 1, width=2), lead.with_offset(4),
              LeadIndex(0, LANES, 1, valid=8),
              LeadIndex(0, LANES, 1, valid=8, unstored=True),
              Variable('k0', Datatype.I32), Variable('k1', Datatype.I32)]
    names = [index_key(x) for x in values]
    assert None not in names
    assert len(set(names)) == len(names)
    assert index_key(np.int64(3)) == index_key(3)
    assert index_key(LeadIndex(0, LANES, 1)) == index_key(lead)
    # What none of a nest's loops hands over names nothing.
    assert index_key(VecIndex(3, 4)) is None
