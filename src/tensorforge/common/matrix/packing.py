# SPDX-FileCopyrightText: 2026 SeisSol Group
#
# SPDX-License-Identifier: MIT
"""Storing a batch-constant operand without the cells its numbers never fill.

Not `backend.instructions.compute.packing`, which answers a different
question with the same word: how much of an instruction's axis a tile
leaves over.  This one is about a buffer in memory.

A dense operand is stored over its bounding box, and the box is the smallest
*rectangle* around the non-zeros -- which for SeisSol's operators is a good
deal larger than the non-zeros themselves: 20627 cells hold 11545 numbers.
The difference is padding the kernel reads, multiplies by zero and adds.

Three ways to leave it out, in increasing order of what they cost to address:

``rows``
    The rows no column fills at all are dropped.  One pair of numbers for the
    whole operand, the column stride shrinks from the box's rows to the span,
    and a read of a dropped row is a lane the access is held off.  13963
    cells, and the only one of the three that carries no table.
``runs``
    Per column, the span between its own first and last non-zero.  Two
    numbers per column; the slot is still the row plus a constant, so a read
    is as cheap as ``rows``.  12341 cells.
``bits``
    Only the non-zeros.  A bitset per column and the running count before it;
    the slot is a masked population count of the row, which is two
    instructions on every target that has the opcode.  11545 cells, the
    floor.

The three are the same statement at three resolutions -- ``rows`` is ``runs``
with every column sharing one run, and ``runs`` is ``bits`` with the holes
inside a column filled in -- so one class describes all three and the kind
only says which construction produced it.

What a `Packing` does *not* say is where the tables live; that is the
reader's business (`Symbol._packed_index`), and for a column known at build
time there is no table at all, only a literal.
"""

from typing import Sequence, Tuple, Union

import numpy as np

#: The three kinds, in the order they compress.
KINDS = ('rows', 'runs', 'bits')

#: What `Options.pack_operands='fit'` tries at a given tightening level: the
#: level's own form first and then every looser one.
#:
#: A list and not a single form, because a form can be *refused* rather than
#: merely unprofitable -- a rolled reduction takes none whose slot is not
#: affine in the column, and a bitset needs the rows of a lane slot to fit
#: one 32-bit word.  Offered a single form, `fit` would leave such an operand
#: unpacked where a looser one would have served: at order 8, where the
#: reduction rolls, naming `runs` stores *more* than naming `rows` for
#: exactly that reason.
#:
#: Level 0 is `runs`, not `rows`.  `runs` costs no more than `rows` -- on
#: sm_120 it came out -0.71 % against a control of -0.63 % -- and over
#: `elastic-linearck` at order 6 it stores 12027 elements where `rows`
#: stores 17766.  What either costs is the predicate on its reads, which
#: `Options.pack_reads` can do without.  `bits` is a level further out
#: because it costs more: +3.7 % against the same control, and +15 %
#: registers.
def fit_kinds(level: int = 0) -> Tuple[str, ...]:
    top = min(1 + max(int(level), 0), len(KINDS) - 1)
    return tuple(reversed(KINDS[:top + 1]))


#: How far `fit` can be tightened, as `_choose_pack_level` counts.
FIT_LEVELS = len(KINDS) - 1


class Packing:
    """Which slot of the stored buffer holds box cell ``(row, column)``.

    ``column`` is the box's non-lead axes flattened in F-order, so a rank-3
    operand is a matrix here and the lead axis is the one the lanes split.

    Every column holds a contiguous *run* of rows ``[start, start + length)``,
    beginning at slot ``offset``; for ``bits`` the run is where the column's
    non-zeros lie and ``word`` says which of them are actually stored.  A row
    outside its column's run is in no slot, and reading it gives zero -- that
    is what makes the form smaller than the box, and the reason a read of a
    packed operand carries a predicate.
    """

    __slots__ = ('kind', 'rows', 'columns', 'starts', 'lengths', 'offsets',
                 'words', 'elements', 'granule', 'phase', 'groups')

    def __init__(self, kind: str, rows: int, columns: int,
                 starts: Sequence[int], lengths: Sequence[int],
                 offsets: Sequence[int],
                 words: Union[Sequence[int], None] = None,
                 granule: int = 1, phase: int = 0,
                 groups: Union[Sequence[int], None] = None):
        if kind not in KINDS:
            raise ValueError(f'unknown packing {kind!r}; one of {KINDS}')
        self.kind = kind
        #: Rows one lane holds adjacent, which every run and every offset is
        #: a whole number of.
        #:
        #: One where a lane holds a single row.  More where the read is a
        #: vector (`Options.lead_vectorize`, AMD's width-2 DPP): then a
        #: lane's `granule` rows have to be `granule` adjacent slots *and*
        #: lie on the same side of the run's ends, since the predicate that
        #: holds the access off is per lane and cannot mask inside one.
        #: Rounding the runs out to it is what buys that, and it is cheap --
        #: over the SeisSol operators the run form gives up 40.3 % at one,
        #: 38.7 % at two and 34.1 % at four.
        self.granule = int(granule)
        if self.granule < 1:
            raise ValueError('a granule is at least one row')
        if kind == 'bits' and self.granule != 1:
            raise ValueError(
                'a bitset slot is a population count, so a lane\'s adjacent '
                'rows are not adjacent slots; it has no granule but one')
        #: Rows from the start of a granule to the box's first one: a run is a
        #: whole number of granules of the reader's, whose lanes may be on
        #: another row when the box begins.
        self.phase = int(phase)
        self.rows = int(rows)
        self.columns = int(columns)
        self.starts = tuple(int(x) for x in starts)
        self.lengths = tuple(int(x) for x in lengths)
        self.offsets = tuple(int(x) for x in offsets)
        self.words = None if words is None else tuple(int(x) for x in words)
        if (any((x + self.phase) % self.granule for x in self.starts)
                or any(x % self.granule
                       for x in self.lengths + self.offsets)):
            raise ValueError(
                f'a packing at granule {self.granule} has every start, '
                f'length and offset a whole number of it')
        if not (len(self.starts) == len(self.lengths) == len(self.offsets)
                == self.columns):
            raise ValueError('a packing says start, length and offset for '
                             'every column')
        #: How many granules of a column lie side by side, a column each, or
        #: None where they lie one behind the other.  Row `l` of the `g`
        #: granules of a group are `g` adjacent slots then, the first of them
        #: a multiple of `g`, which one vector load gives the lane that holds
        #: these rows.
        self.groups = None if groups is None else tuple(int(x) for x in groups)
        if self.groups is not None and (
                kind != 'runs' or len(self.groups) != self.columns
                or any(g < 1 or self.granule % g or n % (g * self.granule)
                       for g, n in zip(self.groups, self.lengths))):
            raise ValueError('groups are for runs, one a column that divides '
                             'the granule, and a run is a whole number of its '
                             'own')
        if (self.words is None) != (kind != 'bits'):
            raise ValueError('a bitset packing carries one word per column, '
                             'and the other two carry none')
        self.elements = (int(self.offsets[-1] + self.lengths[-1])
                         if self.columns else 0)
        if kind == 'bits':
            self.elements = (int(self.offsets[-1]
                                 + int(self.words[-1]).bit_count())
                             if self.columns else 0)

    # -- what the kernel asks ------------------------------------------------

    @property
    def uniform(self) -> bool:
        """Whether every column holds the same rows at the same spacing.

        Then the address is affine in the column -- ``offset = stride * c`` --
        and a read needs no per-column number at all, which is the one case
        where a column the kernel computes rather than knows is addressable.
        """
        if (self.kind == 'bits' or not self.columns
                or self.groups is not None):
            return False
        if len(set(self.starts)) != 1 or len(set(self.lengths)) != 1:
            return False
        stride = self.lengths[0]
        return all(off == stride * c for c, off in enumerate(self.offsets))

    def slot(self, row: int, column: int) -> int:
        """The slot holding ``(row, column)``, or ``-1`` where it is in none.

        The definition the kernel's addressing and the host's packing both
        follow, so the two agree by construction rather than by two
        derivations of the same arithmetic.
        """
        row, column = int(row), int(column)
        if not 0 <= column < self.columns:
            return -1
        start, length = self.starts[column], self.lengths[column]
        if not start <= row < start + length:
            return -1
        if self.groups is not None:
            step, lane = divmod(row - start, self.granule)
            many = self.groups[column]
            return (self.offsets[column] + step // many * many * self.granule
                    + lane * many + step % many)
        if self.kind != 'bits':
            return self.offsets[column] + row - start
        word = self.words[column]
        if not (word >> row) & 1:
            return -1
        return self.offsets[column] + (word & ((1 << row) - 1)).bit_count()

    @property
    def needs_table(self) -> bool:
        """Whether addressing this form needs its per-column numbers at run
        time rather than folded into the instruction.

        False where the slot is affine in the column -- `uniform` -- because
        then `span * c` is arithmetic and no number has to be looked up.
        True otherwise, and then a column the kernel computes is only
        addressable with the table `columns_table` lays out.
        """
        return not self.uniform

    @property
    def table_stride(self) -> int:
        """How many numbers a column contributes to `columns_table`."""
        return 2 if self.kind == 'bits' else 3

    def columns_table(self) -> Tuple[int, ...]:
        """The per-column numbers a computed column needs, column by column.

        For a run: `(start, offset, stop)` -- the slot is `offset + r -
        start` and the lane is in the run where `start <= r < stop`.  For a
        bitset: `(offset, word)` -- the slot is `offset + popcount(word &
        ((1 << r) - 1))` and the predicate is the bit itself, so the run
        bounds say nothing the word does not.

        Interleaved rather than separate arrays, so that a column's numbers
        are one contiguous run: the reader wants them together, and they are
        the same on every lane, which is one broadcast from the space kernel
        arguments live in.

        `stop` and not `length`, because that is what the predicate compares
        against; the reader would otherwise add the two back together on
        every read.
        """
        out = []
        for c in range(self.columns):
            if self.kind == 'bits':
                # The word is a bit pattern and the table carries `int32_t`,
                # so a column holding row 31 is a number no `int32_t` has.
                # Reinterpreted rather than widened: every operation the
                # read performs on it -- the mask, the population count, the
                # shift of its own bit down -- reads bits and not a value,
                # and the type is what carries them.
                word = self.words[c]
                out.extend((self.offsets[c],
                            word - (1 << 32) if word >= (1 << 31) else word))
            else:
                out.extend((self.starts[c], self.offsets[c],
                            self.starts[c] + self.lengths[c]))
        return tuple(out)

    def order(self) -> Tuple[int, ...]:
        """`Tensor.storage_order` for this packing: the box cell each slot
        holds, in F-order over ``(rows, columns)``, and ``-1`` for a slot of
        none, where a run is rounded out past the box's ends."""
        out, beyond = [-1] * self.elements, 0
        for c in range(self.columns):
            for r in range(self.starts[c], self.starts[c] + self.lengths[c]):
                if not 0 <= r < self.rows:
                    beyond += 1
                    continue
                s = self.slot(r, c)
                if s >= 0:
                    out[s] = r + self.rows * c
        if sum(s < 0 for s in out) != beyond:
            raise ValueError(f'{self.kind} packing left a slot unfilled')
        return tuple(out)

    def __repr__(self):
        grain = '' if self.granule == 1 else f', granule {self.granule}'
        return (f'Packing({self.kind!r}, {self.rows}x{self.columns}, '
                f'{self.elements} slots{grain})')

    def __eq__(self, other):
        return (isinstance(other, Packing) and self.kind == other.kind
                and self.rows == other.rows and self.columns == other.columns
                and self.starts == other.starts
                and self.lengths == other.lengths
                and self.offsets == other.offsets
                and self.words == other.words
                and self.granule == other.granule
                and self.phase == other.phase
                and self.groups == other.groups)

    def __hash__(self):
        return hash((self.kind, self.rows, self.columns, self.starts,
                     self.lengths, self.offsets, self.words, self.granule,
                     self.phase, self.groups))


def _mask(tensor) -> Union[np.ndarray, None]:
    """The bounding box's own non-zeros, as ``rows x columns`` in F-order.

    From `Tensor.nonzero_pattern`, which is the numbers where the operand has
    them and the storage pattern where it does not -- so an operand nothing
    knows the values of packs to its box and this returns no saving rather
    than a wrong one.
    """
    box = [int(x) for x in tensor.get_actual_shape()]
    if len(box) < 1 or box[0] < 1:
        return None
    lower = [int(x) for x in tensor.bbox.lower()]
    pattern = tensor.nonzero_pattern
    rows = box[0]
    columns = int(np.prod(box[1:])) if len(box) > 1 else 1
    whole = getattr(pattern, 'mask', None)
    if whole is not None and tuple(whole.shape) == tuple(tensor.get_real_shape()):
        # The derivation already walked the index space once; slicing the box
        # out of its answer beats walking it a second time cell by cell.
        cut = whole[tuple(slice(lo, lo + n) for lo, n in zip(lower, box))]
        return np.asarray(cut, dtype=bool).reshape(rows, columns, order='F')
    mask = np.zeros((rows, columns), dtype=bool)
    rest = box[1:]
    for c in range(columns):
        tail = np.unravel_index(c, rest, order='F') if rest else ()
        for r in range(rows):
            cell = (r,) + tuple(int(t) for t in tail)
            mask[r, c] = pattern.is_nz(tuple(i + lo for i, lo
                                             in zip(cell, lower)))
    return mask


def pack(tensor, kind: str, granule: int = 1) -> Union[Packing, None]:
    """How ``tensor`` would be stored under ``kind``, or `None`.

    `None` where the form saves nothing -- a packing that stores the whole box
    is the box, and offering it would only put an order and a predicate on
    reads that do not need them.
    """
    return pack_union((tensor,), kind, granule)


def pack_union(tensors: Sequence, kind: str, granule: int = 1,
               grow: bool = False, phase: int = 0,
               widest: int = 1) -> Union[Packing, None]:
    """One packing for several operands at once, holding every cell any of
    them fills.

    What a merged run needs.  Its members are stored one per iteration and
    the one body reads whichever the counter names, so they are stored alike
    or not at all -- and alike means *one* packing, not one per member that
    happens to have the same shape.  Packed each to its own non-zeros, the
    four faces of `fMrT` give four different run tables and the body would
    read the first member's slots out of the fourth member's buffer.

    The union is sound for the same reason a single packing is: a cell no
    member fills is zero in all of them, so leaving it out leaves out a zero.
    It costs whatever the members disagree about, which for `localFluxAll`
    is the difference between 1600 slots and 951.

    `grow` takes a form that stores more than the box as well: runs of whole
    lane blocks are longer than a column of a box whose rows fill none, and
    are read without a predicate for it.

    `widest` lets up to that many granules of a run lie side by side, for a
    load that takes them as one vector (`Packing.groups`): as many as give the
    column the fewest loads, and of those the fewest.
    """
    if kind not in KINDS:
        raise ValueError(f'unknown packing {kind!r}; one of {KINDS}')
    granule = int(granule)
    if granule < 1:
        raise ValueError('a granule is at least one row')
    if kind == 'bits' and granule > 1:
        # Not a missing case: the slot of a row is how many non-zeros lie
        # below it, so two adjacent rows are two adjacent slots only where
        # both are stored.  A vector read has no form here.
        return None
    tensors = tuple(tensors)
    # Asked repeatedly and answered from the operand alone: the generator
    # weighs all three forms against the block's shared memory before it
    # offers one, and does it again on every rebuild of the section.
    cache, key = None, (kind, granule, grow, phase, widest)
    if len(tensors) == 1:
        cache = getattr(tensors[0], '_packings', None)
        if cache is None:
            cache = {}
            try:
                tensors[0]._packings = cache
            except AttributeError:
                cache = None
        elif key in cache:
            return cache[key]
    masks = [_mask(t) for t in tensors]
    def nothing():
        if cache is not None:
            cache[key] = None
        return None
    if not masks or any(m is None for m in masks):
        return nothing()
    if len({m.shape for m in masks}) != 1:
        return nothing()
    mask = masks[0]
    for other in masks[1:]:
        mask = mask | other
    if not mask.any():
        return nothing()
    rows, columns = mask.shape
    def run_of(nz):
        """The rows `nz` spans, rounded out to whole granules."""
        if not len(nz):
            return -phase, 0
        start = ((int(nz[0]) + phase) // granule) * granule
        stop = -(-(int(nz[-1]) + 1 + phase) // granule) * granule
        return start - phase, stop - start

    if kind == 'rows':
        first, span = run_of(np.flatnonzero(mask.any(axis=1)))
        packing = Packing('rows', rows, columns, [first] * columns,
                          [span] * columns,
                          [span * c for c in range(columns)],
                          granule=granule, phase=phase)
    elif kind == 'runs':
        starts, lengths, offsets, groups, at = [], [], [], [], 0
        for c in range(columns):
            start, length = run_of(np.flatnonzero(mask[:, c]))
            blocks = length // granule
            many = min((w for w in (1, 2, 4, 8, 16)
                        if w <= widest and granule % w == 0),
                       key=lambda w: (-(-blocks // w), w))
            length = -(-blocks // many) * many * granule
            starts.append(start)
            lengths.append(length)
            offsets.append(at)
            groups.append(many)
            at += length
        packing = Packing('runs', rows, columns, starts, lengths, offsets,
                          granule=granule, phase=phase,
                          groups=groups if max(groups) > 1 else None)
    else:
        starts, lengths, offsets, words, at = [], [], [], [], 0
        for c in range(columns):
            nz = np.flatnonzero(mask[:, c])
            start = int(nz[0]) if len(nz) else 0
            length = int(nz[-1] - nz[0] + 1) if len(nz) else 0
            word = 0
            for r in nz:
                word |= 1 << int(r)
            starts.append(start)
            lengths.append(length)
            offsets.append(at)
            words.append(word)
            at += len(nz)
        packing = Packing('bits', rows, columns, starts, lengths, offsets,
                          words)
    box = (packing.kind != 'bits' and packing.groups is None
           and not any(packing.starts)
           and all(length == rows for length in packing.lengths))
    found = (packing if packing.elements < rows * columns or grow and not box
             else None)
    if cache is not None:
        cache[key] = found
    return found
