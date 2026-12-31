# SPDX-FileCopyrightText: 2026 SeisSol Group
#
# SPDX-License-Identifier: MIT
"""A kernel's description, the numbers it starts from and what NumPy makes of
them: the measure of every build of it.

A description says what the kernel computes, whatever the generator makes of
it.  So a build is not compared with a recorded text but run, on the host
oracle or on a device, and every cell of every tensor it can reach is held
against the description's own arithmetic (`harness.evaluate`):

* the outputs hold numbers before the kernel.  An accumulation that drops
  what was there, an assignment that forgets its zeros and a store outside
  its box all show;
* a constant holds the description's numbers, an element's tensor numbers of
  its own for every element, so a kernel that reads another element's is
  off;
* a scalar passed at run time has a value of its own, never one, so a factor
  forgotten or taken for another shows;
* a kernel that finds its elements by the numbers of their cells is handed a
  list of cells in no order and with others between them;
* an output that an element may leave out is left out by some, whose pointer
  to it is null;
* a store beside the elements' cells, which no tensor shows, is looked for on
  the oracle (`oracle.Outside`).
"""

from __future__ import annotations

import contextlib
import copy
import hashlib
import io
import warnings
from dataclasses import dataclass, field
from typing import Dict, List, Mapping, Optional, Union

import numpy as np

from tensorforge.common.basic_types import Addressing, Datatype
from tensorforge.common.context import Context
from tensorforge.common.matrix.tensor import SubTensor
from tensorforge.common.options import Options, of_a_kernel
from tensorforge.frontend.yateto import DescriptionReader
from tensorforge.generators.generator import Generator
from tensorforge.generators.legalize import legalize
from tensorforge.generators.optional_outputs import places_asked
from tensorforge.plan.descriptions import (BarrierDescription, PlaceLiteral,
                                           RepeatDescr)
from tensorforge.reference import kernel_eval

from . import driver_emit, evaluate, layout, oracle, runner
from .buffers import device_buffer, host_array

#: How far a cell may be off, relative to itself, on the oracle: it computes
#: in double precision whatever the kernel's type is, as NumPy does here.
HOST_TOLERANCE = 1e-9

#: And what rounding leaves where a sum cancels, relative to the largest
#: number of the tensor.
HOST_ROUNDING = 1e-13

#: How many expressions a lane may evaluate on the oracle.  SeisSol's largest
#: kernel up to order 6, `gpu_damageStep` of the damage systems, takes
#: 1.25 million.
HOST_LIMIT = 2500000

#: An integer that says how often a loop runs at most is below this.
TRIPS = 9

#: What `Subject.judged` says of a kernel the oracle has no words for, ahead
#: of what it stopped at.
NOT_READ = 'the oracle does not read it: '

#: On a device, relative to the largest number of the tensor: a cell where a
#: sum cancels keeps the rounding of its terms.
DEVICE_TOLERANCE = {Datatype.F32: 1e-5, Datatype.F64: 1e-12}


def _rng(*parts) -> np.random.Generator:
    """Numbers that depend on what they are for and on nothing else."""
    digest = hashlib.sha256('\0'.join(map(str, parts)).encode()).digest()
    return np.random.default_rng(int.from_bytes(digest[:8], 'little'))


def _limits(descrs) -> list:
    """The integers that say how often the loops of a list run at most, as
    many of them as the kernel is given."""
    return [view for d in descrs if isinstance(d, RepeatDescr)
            for view in ([d.limit] if hasattr(d.limit, 'tensor') else [])
            + _limits(d.body)]


def _largest(numbers: np.ndarray) -> float:
    """The largest of the cells that hold a number.  A flux of SeisSol's
    damage model takes roots, of a negative number where the numbers it is
    given here come to one."""
    return np.abs(numbers[np.isfinite(numbers)]).max(initial=0)


def generated(gen: Generator) -> Generator:
    """`gen` with its kernel, and nothing said about it."""
    with contextlib.redirect_stdout(io.StringIO()), warnings.catch_warnings():
        warnings.simplefilter('ignore')
        gen.generate()
    return gen


@dataclass
class Verdict:
    """How a build's results compare with the description's."""
    cells: int = 0
    wrong: int = 0
    #: The largest deviation relative to the largest number of its tensor,
    #: and where it is.
    worst: float = 0.0
    where: str = ''
    #: The outputs with a wrong cell, and the inputs that changed.
    tensors: List[str] = field(default_factory=list)
    #: Accesses to shared memory, or to a tensor, by two lanes that nothing
    #: orders (`kernel_eval.Races`).
    races: List[str] = field(default_factory=list)
    #: Accesses to shared memory that the launch does not ask for
    #: (`kernel_eval.Stray`), and stores to cells of a tensor that are no
    #: element's (`oracle.Outside`).
    strays: List[str] = field(default_factory=list)

    @property
    def right(self) -> bool:
        return not (self.wrong or self.tensors or self.races or self.strays)

    def __str__(self) -> str:
        parts = []
        if self.wrong:
            parts.append(f'{self.wrong} of {self.cells} cells differ from '
                         f'NumPy, by up to {self.worst:.2g} of the largest '
                         f'number of the tensor, at {self.where}')
        if self.tensors:
            parts.append(f'wrong: {", ".join(self.tensors)}')
        if self.races:
            parts.append(f'{len(self.races)} accesses that nothing orders, '
                         f'{self.races[0]} first')
        if self.strays:
            parts.append('outside the memory of the launch in '
                         f'{len(self.strays)} places, the first: '
                         f'{self.strays[0]}')
        return '; '.join(parts) or f'{self.cells} cells right'


class Subject:
    """One description over `batch` elements: a frontend's, or the list of
    operations read from one (`small_lists.Operations.descriptions`)."""

    def __init__(self, description: Union[dict, list], datatype: Datatype,
                 batch: int = 3, functions: Mapping = evaluate.TOTAL,
                 files: Optional[Mapping[str, str]] = None):
        self._description = description
        #: The functions that somebody writes: of Python, by their names in
        #: C++, and by the names of the files that a device's compiler finds
        #: them in, what these hold.
        self.called = {name: function for name, function in functions.items()
                       if isinstance(name, str)}
        self.files = files or {}
        self.datatype = datatype
        self.batch = batch
        #: The launch's index list, the cell of every element: read by a kernel
        #: that finds its elements by the numbers of their cells.
        self.cells = _rng('cells', batch).permutation(2 * batch)[:batch]
        descrs = self.descrs()
        #: Alias -> tensor, every one that is not a temporary.
        self.tensors = {}
        self.written = set()
        #: How far the numbers go that choose the member of a family, by
        #: alias.
        self.choices: Dict[str, int] = {}
        #: The numbers whose bits are conditions, by alias.
        self.words = set()
        views = {}
        for d in descrs:
            for op in d.operations():
                if isinstance(op, BarrierDescription):
                    continue
                # What stands for an output that an element may leave out is
                # the description's, and the copy to that of all of it is not.
                copied = [view.tensor.stands_for for view in op.reads()] == [
                    op.writes().tensor]
                for view in (*op.matrix_list(), *op.side_reads()):
                    stands_for = view.tensor.stands_for
                    if stands_for is not None and not copied:
                        views.setdefault(stands_for.alias, []).append(view)
                    selection = view.tensor.selection
                    for choice in () if selection is None else selection.by:
                        number = choice.number.tensor.alias
                        self.choices[number] = min(
                            choice.members - choice.first,
                            self.choices.get(number, choice.members))
                    # A member has no memory of its own but its family's.
                    if not view.tensor.is_tmp and selection is None:
                        self.tensors.setdefault(view.tensor.alias, view.tensor)
                        views.setdefault(view.tensor.alias, []).extend(
                            [] if copied else [view])
                self.words |= {literal.tensor.tensor.alias
                               for literal in op.condition or ()
                               if literal.bit is not None}
                if not op.writes().tensor.is_tmp:
                    self.written.add(op.writes().tensor.alias)
        for limit in _limits(descrs):
            alias = limit.tensor.alias
            self.tensors.setdefault(alias, limit.tensor)
            views.setdefault(alias, []).append(limit)
            self.choices[alias] = TRIPS
        #: A scalar's value, by alias: the description's, or one of its own.
        self.scalars: Dict[str, float] = {}
        #: Alias -> `(batch, *box)`, or `(1, *box)` for what the batch shares.
        self.before: Dict[str, np.ndarray] = {}
        arrays = {}
        for alias, t in self.tensors.items():
            if t.addressing.kind is Addressing.SCALAR:
                self.scalars[alias] = self._scalar(alias, t)
                arrays[alias] = np.full((1, 1), self.scalars[alias])
                continue
            self.before[alias] = box = self._numbers(alias, t)
            arrays[alias] = whole = np.zeros((len(box), *evaluate.extent(t)))
            whole[(slice(None), *self._box(t))] = box
        #: Which elements leave an output out, by alias.
        self.absent: Dict[str, np.ndarray] = {
            alias: _rng('absent', alias, batch).permutation(batch) < batch // 2
            for alias, t in self.tensors.items() if t.optional}
        arrays.update((str(PlaceLiteral(SubTensor(self.tensors[alias]))),
                       ~left_out.reshape(-1, 1))
                      for alias, left_out in self.absent.items())
        #: And which need an input for nothing, by alias, since only such
        #: outputs are made of it, or what no condition of theirs asks for:
        #: their pointer to it leads nowhere.  And which an output that no
        #: operation writes for them.
        self.unneeded = {alias: elements for alias, elements
                         in self._unneeded(descrs).items()
                         if alias not in self.absent}
        evaluate.evaluate(descrs, arrays, functions)
        #: The outputs' boxes as NumPy leaves them.
        self.expected = {}
        #: The cells of an output that no operation names in the box it gives
        #: the tensor and that somebody has no reason to read: the rows a
        #: matrix is padded with.
        self.padding = {}
        for alias in self.written:
            box = self._box(self.tensors[alias])
            self.expected[alias] = arrays[alias][(slice(None), *box)]
            named = np.zeros(arrays[alias].shape[1:], dtype=bool)
            for view in views[alias]:
                named[tuple(slice(int(lo) + int(o), int(hi) + int(o))
                            for lo, hi, o in zip(view.bbox.lower(),
                                                 view.bbox.upper(),
                                                 view.offset))] = True
            self.padding[alias] = ~named[box] & self._behind_columns(
                self.tensors[alias], named[box])

    def _unneeded(self, descrs) -> Dict[str, np.ndarray]:
        needed: Dict[str, np.ndarray] = {}
        for op in (op for d in descrs for op in d.operations()):
            runs = np.ones(self.batch, dtype=bool)
            for output in places_asked(op):
                runs[self.absent[output.alias]] = False
            for literal in op.condition or ():
                flag = literal.tensor.tensor.alias
                if (literal.READ and flag in self.before
                        and flag not in self.written):
                    asked = self.before[flag].reshape(-1)
                    runs &= literal.holds(asked if literal.bit is None
                                          else asked.astype(np.int64))
            # A condition is asked of every element, whatever the others of
            # its guard say: the kernel reads them together.
            asked = {view.tensor.alias for view in op.condition_reads()}
            for view in (*op.reads(), *op.side_reads(), op.writes()):
                tensor, alias = view.tensor, view.tensor.alias
                if (self.tensors.get(alias) is tensor
                        and tensor.addressing.kind.by_pointer()):
                    needed[alias] = (needed.get(alias, False) | runs
                                     | (alias in asked))
        return {alias: np.logical_not(some)
                for alias, some in needed.items() if not some.all()}

    def descrs(self) -> list:
        """A fresh list each time: a build writes into what it is handed."""
        fresh = copy.deepcopy(self._description)
        return (DescriptionReader(None, {}).read(fresh)[0]
                if isinstance(fresh, dict) else legalize(fresh))

    def options(self) -> dict:
        """What the description asks for in its build."""
        if not isinstance(self._description, dict):
            return {}
        return of_a_kernel(self._description.get('options', {})).asked()

    @staticmethod
    def _box(tensor) -> tuple:
        return tuple(slice(int(lo), int(hi)) for lo, hi in
                     zip(tensor.bbox.lower(), tensor.bbox.upper()))

    @staticmethod
    def _behind_columns(tensor, named: np.ndarray) -> np.ndarray:
        """The rows behind the last one that `named` has any cell of, by
        cell, where they are fewer than the columns' alignment has
        (`Tensor.alignment`)."""
        out = np.zeros_like(named)
        if named.ndim and named.any():
            end = 1 + np.flatnonzero(
                named.reshape(len(named), -1).any(axis=1))[-1]
            if ((len(named) - end) * tensor.datatype.size()
                    < tensor.alignment):
                out[end:] = True
        return out

    @staticmethod
    def _scalar(alias, tensor) -> float:
        if tensor.has_values():
            return float(np.asarray(tensor.get_values()).reshape(-1)[0])
        # Exact in single precision, and with enough of them that two
        # factors of a kernel are hardly ever the same.
        return float(_rng(alias).integers(300, 900)) / 1024

    def _numbers(self, alias, tensor) -> np.ndarray:
        """What the tensor's box holds before the kernel."""
        shared = tensor.addressing.kind is Addressing.NONE
        shape = tuple(int(n) for n in tensor.get_actual_shape()) or (1,)
        if shared and tensor.has_values():
            values = np.asarray(tensor.get_values(), dtype=np.float64)
            return values[self._box(tensor)].reshape(1, *shape)
        draw = _rng(alias, shape)
        count = (1 if shared else self.batch, *shape)
        if alias in self.choices:
            return (draw.permutation(int(np.prod(count))).reshape(count)
                    % self.choices[alias]).astype(np.float64)
        if alias in self.words:
            # Conditions that are bits of one number, each of them as likely.
            return draw.integers(-2 ** 31, 2 ** 31, count).astype(np.float64)
        # A condition holds for every other element, in an order of its own.
        out = (draw.permutation(int(np.prod(count))).reshape(count) % 2
               if tensor.datatype is Datatype.BOOL
               else draw.standard_normal(count)).astype(
                   layout.np_dtype(tensor.datatype)).astype(np.float64)
        cells = tensor.storage_map()
        if cells is not None:
            # A cell that is not stored is a zero no memory holds.
            stored = np.zeros(int(np.prod(shape)), dtype=bool)
            stored[[int(c) for c in cells if c is not None and c >= 0]] = True
            out[:, ~stored.reshape(shape, order='F')] = 0
        return out

    # -- builds ---------------------------------------------------------------

    def generator(self, arch: str, backend: str, **options) -> Generator:
        """A build of the description, still to be generated."""
        return Generator(self.descrs(), Context(
            arch=arch, backend=backend, fp_type=self.datatype,
            options=Options(**{**self.options(), **options})))

    def build(self, arch: str, backend: str, **options) -> Generator:
        return generated(self.generator(arch, backend, **options))

    def on_host(self, gen: Generator, mults: Optional[int] = None,
                padding_kept: bool = False) -> Verdict:
        """`gen`'s kernel on the host oracle, on one block of `mults`
        multiplications (the launcher's number, where none is given).

        `padding_kept` lets a cell of an output's padding hold what it held
        before, where the description's `=` would have a zero of it."""
        operands = driver_emit.collect_operands(gen, self.scalars)
        ops = [op for op in operands if not op.is_scalar]
        buffers = {op.kernel_name: device_buffer(
                       op, self.before[op.alias], self._held(op), self.batch,
                       self.cells)
                   for op in ops}
        races: List = []
        strays: List = []
        memory = oracle.run(gen, operands, buffers, self.batch, self.cells,
                            races=races, mults=mults, limit=HOST_LIMIT,
                            strays=strays, absent=self.absent,
                            unneeded=self.unneeded, functions=self.called)
        verdict = Verdict(races=[str(r) for r in races],
                          strays=[str(s) for s in strays])
        for op in ops:
            if op.alias not in self.written and not np.array_equal(
                    memory[op.kernel_name], buffers[op.kernel_name]):
                verdict.tensors.append(f'{op.alias}, an input, changed')
        self._judge(verdict,
                    {op.alias: host_array(op, memory[op.kernel_name],
                                          self.batch, self.cells)
                     for op in ops if op.alias in self.written},
                    lambda want: HOST_TOLERANCE * np.abs(want)
                    + HOST_ROUNDING * _largest(want),
                    padding_kept)
        return verdict

    def judged(self, gen: Generator, mults: Optional[int] = None,
               padding_kept: bool = False) -> str:
        """What the oracle has to say of `gen`'s kernel: `right`, or what is
        not, or that it is `NOT_READ`; and of every other kernel the launcher
        hands some batches to (`Generator._beside`).

        It runs on `mults` multiplications of the block, and where it does
        not come out right there, on all that the launch has: a copy that
        the block shares is made by all of it, and a part of them leaves a
        part out."""
        said = self._judged(gen, mults, padding_kept)
        for other in gen.built._beside() if said == 'right' else ():
            said = self._judged(other, mults, padding_kept)
            if said != 'right':
                return f'{other.get_base_name()}: {said}'
        return said

    def _judged(self, gen: Generator, mults: Optional[int],
                padding_kept: bool) -> str:
        """`judged` of one kernel."""
        whole = kernel_eval.launch_geometry(gen.get_launcher())[1]
        for some in sorted({min(whole, mults or whole), whole}):
            try:
                verdict = self.on_host(gen, some, padding_kept)
            except oracle.Unread as left:
                return f'{NOT_READ}{left}'
            except kernel_eval.Abort as left:
                said = f'the oracle cannot run it: {left}'
                continue
            if verdict.right:
                return 'right'
            said = str(verdict)
        return said

    def _held(self, op):
        """The type an operand's numbers are handed to the oracle in: double,
        as it computes, so that a constant is the same number in the buffer
        and as a literal of the code -- but where the numbers are stored in
        parts of single precision."""
        held = layout.datatype_of(op.ctype, self.datatype)
        return (Datatype.F64 if held is Datatype.F32 and op.storage_parts == 1
                else held)

    def on_device(self, gen: Generator, target, cache_root,
                  tensorforge_include, padding_kept: bool = False,
                  timeout: float = 120.0) -> Verdict:
        """`gen`'s kernel built for `target` and run there."""
        verdict = Verdict()
        self._judge(verdict, runner.execute(
                        gen, target, cache_root, tensorforge_include,
                        self.batch, self.before, indices=self.cells,
                        scalars=self.scalars,
                        absent={**self.absent, **self.unneeded},
                        runtime_timeout=timeout, files=self.files),
                    lambda want: DEVICE_TOLERANCE[self.datatype]
                    * _largest(want),
                    padding_kept)
        return verdict

    def _judge(self, verdict: Verdict, after: Mapping[str, np.ndarray],
               within, padding_kept: bool) -> None:
        """Hold what a kernel left in the outputs, by alias, against the
        description's; `within` gives how far a cell may be off."""
        for alias in sorted(self.written):
            if alias not in after:
                verdict.tensors.append(f'{alias}, which no operand is')
                continue
            want = self.expected[alias]
            got = np.asarray(after[alias], dtype=np.float64).reshape(want.shape)
            if padding_kept:
                kept = self.padding[alias] & (got == self.before[alias])
                want = np.where(kept, self.before[alias], want)
            # What is not a number on both sides agrees, and so does the same
            # infinity; on one side, neither does.
            same = (got == want) | (np.isnan(got) & np.isnan(want))
            with np.errstate(invalid='ignore'):
                off = np.where(same, 0, np.abs(got - want))
            wrong = ~(off <= within(want))
            verdict.cells += want.size
            verdict.wrong += int(wrong.sum())
            if wrong.any():
                verdict.tensors.append(alias)
            scale = _largest(want) or 1.0
            rel = np.where(np.isnan(off), np.inf, off) / scale
            if rel.size and rel.max() > verdict.worst:
                verdict.worst = float(rel.max())
                at = np.unravel_index(int(rel.argmax()), rel.shape)
                verdict.where = f'{alias}{[int(i) for i in at]}'
