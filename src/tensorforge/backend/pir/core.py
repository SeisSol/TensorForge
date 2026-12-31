# SPDX-FileCopyrightText: 2026 SeisSol Group
#
# SPDX-License-Identifier: MIT
# SPDX-FileContributor: David Schneller

"""Pseudo-IR: core data model.

This is the *micro*-IR living inside a single ``AbstractInstruction`` --- the
layer that today is plain string emission through ``backend.writer.Writer``.
It deliberately knows nothing about C++, CUDA, HIP or SYCL; rendering happens
in ``pir.emit``, construction in ``pir.build``, analysis in ``pir.passes``.

Design decisions (see the region-vs-CFG discussion):

  * Structured, region-based control flow (MLIR ``scf`` style), *not* a flat
    CFG with phi nodes.  Control flow is a ``Stmt`` that *owns* ``Region`` s.
  * SSA across region boundaries via explicit ``yield`` plus region arguments
    (induction variable + iter_args).  No phi nodes, no mutation.
  * ``Value`` has identity semantics (``eq=False``) but a *deterministic* hash
    derived from its integer id --- never hash by ``id()``.
  * Memory effects are *localized*: an :class:`Access` carries (kind, space,
    base).  Two accesses to distinct bases never conflict, which is what makes
    reordering possible at all in a codegen where every buffer is known
    statically.  A pass names a buffer and never assumes where it is: the
    allocator places it last, once nothing moves an access any more
    (``allocate``).
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass, field
from functools import lru_cache
from enum import IntEnum, IntFlag, auto, Enum
from typing import Any, Dict, FrozenSet, Iterator, List, Optional, Tuple, Union

from tensorforge.common.basic_types import Datatype

# NOTE: `from tensorforge.common import Datatype` does not work --
# tensorforge/common/ has no __init__.py and re-exports nothing.


class IRError(Exception):
    """Raised by the verifier and by malformed IR construction."""


class BrokenRule(BaseException):
    """A body breaks a rule of the verifier where that is an error
    (`Options.ir_verify`).

    No `Exception`: a generator tries builds and drops the ones that fail
    -- a run of operations merged, a tuner's candidate -- and the kernel it
    then builds another way would say nothing of the finding."""


# --------------------------------------------------------------------------- #
# Types
# --------------------------------------------------------------------------- #

class MemSpace(IntEnum):
    """Address space of a buffer.  Mirrors ``backend.symbol.SymbolType``."""

    NONE = 0        # not a memory operand at all (pure SSA value)
    REGISTER = 1    # thread-private registers / local array
    SHARED = 2      # __shared__ / LDS / local_accessor
    GLOBAL = 3      # device global memory
    CONSTANT = 4    # __constant__ / read-only
    SCRATCH = 5     # driver-provided scratchpad
    UNKNOWN = 6     # opaque (raw text): conflicts with everything
    # Where a kernel argument lives: one copy for the whole grid, read-only,
    # broadcast.  Not `CONSTANT`, which is a fixed bank the host writes before
    # the launch -- these two are read-only and broadcast for different
    # reasons and are different spaces on the targets that name spaces at all.
    #
    # A space and not an annotation, which is the whole reason it is here:
    # `__grid_constant__` says where the object *resides*, and residency is
    # what this enum is.  As one, it also earns the alias answer for free --
    # nothing reaches param space through a pointer into global.
    PARAM = 7
    # NVIDIA's tensor memory (`Target.tcgen05`): 128 lanes of 512 columns of
    # 32 bits an SM -- 576 on sm_107, to an exclusive allocation
    # (`Target.tmem_columns`) -- which a block allocates columns of
    # (`Op.TMEM_ALLOC`) and the matrix engine keeps D in (tcgen05).  A
    # space of its own: a thread reaches it through the engine's loads and
    # stores alone, and nothing in shared or global memory aliases it.
    TMEM = 8

    @classmethod
    def from_symbol_type(cls, stype: Any) -> 'MemSpace':
        """Map a ``SymbolType`` onto a space.

        Takes the enum by *name* on purpose, so that ``pir`` does not have to
        import ``backend.symbol`` (which imports the ``Writer`` that ``pir``
        is meant to replace).
        """
        name = getattr(stype, 'name', str(stype))
        return {
            'Batch': cls.GLOBAL,
            'Global': cls.GLOBAL,
            'Data': cls.GLOBAL,
            'SharedMem': cls.SHARED,
            'Register': cls.REGISTER,
            'WarpwideSource': cls.REGISTER,
            'WarpwideAccumulator': cls.REGISTER,
            'Scratch': cls.SCRATCH,
            'Scalar': cls.NONE,
        }.get(name, cls.UNKNOWN)


@dataclass(frozen=True, slots=True)
class ScalarType:
    """Type of an SSA value: a scalar, or a fixed-length vector of scalars."""

    base: Datatype
    length: Optional[int] = None    # None: scalar.  n >= 1: vector of n.

    def __post_init__(self):
        if self.length is not None and self.length < 1:
            raise IRError(f'vector length must be >= 1, got {self.length}')

    @property
    def is_vector(self) -> bool:
        # `length is not None`, NOT `if self.length` -- length 0 is invalid,
        # but a hypothetical 1-vector must not silently degrade to a scalar.
        return self.length is not None

    def __repr__(self):
        return f'{self.base}' if self.length is None else f'{self.base}x{self.length}'


@dataclass(frozen=True)
class XorSwizzle:
    """A bank-conflict-free permutation of a tile, as a function of the index.

    Shared memory is 32 banks of four bytes, and a warp's access costs as many
    cycles as the largest number of *distinct* addresses landing in one bank.
    A tile read one way and written another cannot avoid that with padding:
    the NVIDIA MMA's B fragment has 32 lanes reading 32 distinct elements
    spread over 60, which is 240 bytes against 128 of bank width, so some bank
    is hit twice whatever the stride.  Padding moves the collision, and
    transposing moves it to the store.

    Permuting instead costs nothing.  With a row of ``width`` elements
    (a power of two), ``k ^ (n % width)`` gives each row a different column
    order, so a column-wise read lands on ``width`` distinct banks while a
    row-wise write still covers ``width`` distinct banks --- the map is a
    bijection on each row, so no element moves between rows and nothing else
    about the tile changes.

    Expressible on the linear index alone, which is what lets it live here
    rather than at every call site::

        n * width + (k ^ (n % width))  ==  i ^ ((i // width) % width)

    because ``k`` occupies the low ``log2(width)`` bits and ``n % width`` is
    smaller than ``width``, so the XOR cannot carry out of them.

    ``granule`` is the unit that moves.  At 1 the permutation moves single
    elements, which is the strongest form and the one incompatible with a wide
    access: a vector's address names its first element and the hardware reads
    the rest from beside it, where the permutation has not been applied.
    Permuting granules of ``g`` elements instead keeps each granule contiguous
    and ``g``-aligned, so a ``g``-wide access is exactly one granule and stays
    correct -- at the price of proportionally fewer distinct bank keys, since
    ``g`` neighbouring elements now always share a row's worth of ordering.
    Which of the two is worth more is a measurement, not a rule: it trades
    bank cycles against the number of load instructions.
    """

    width: int
    #: Elements that move together.  1 permutes single elements.
    granule: int = 1
    #: Granules a row has as the selector counts rows, where that is not
    #: `width`: None is `width`.  NVIDIA's shared-memory swizzles -- the
    #: layout the tensor memory accelerator writes a box in, and wgmma and
    #: tcgen05 read an operand in -- XOR the 16-byte chunk with the 128-byte
    #: line, one, two or three bits of each for 32, 64 and 128 bytes: rows of
    #: eight granules of 16 bytes, of which the first two, four or eight are
    #: permuted (`engines.swizzle_form`).  At 128 bytes that is `width` 8 and
    #: no `line` of its own, the form TensorForge's own swizzle already had.
    line: Optional[int] = None

    def __post_init__(self):
        if self.width < 1 or self.width & (self.width - 1):
            raise IRError(f'swizzle width must be a power of two, got '
                          f'{self.width}')
        if self.granule < 1 or self.granule & (self.granule - 1):
            raise IRError(f'swizzle granule must be a power of two, got '
                          f'{self.granule}')
        if self.line is not None:
            if (self.line < self.width or self.line & (self.line - 1)):
                raise IRError(f'a swizzle row of {self.line} granules: a '
                              f'power of two of at least the width '
                              f'{self.width}')
            if self.line == self.width:
                # One form for one permutation, so that equal swizzles
                # compare equal however they were spelled.
                object.__setattr__(self, 'line', None)

    @property
    def span(self) -> int:
        """Granules a row has, as the selector counts rows."""
        return self.width if self.line is None else self.line

    def apply(self, index: int) -> int:
        """The permuted index, for tests and for constant folding."""
        g, r = divmod(index, self.granule)
        return (g ^ ((g // self.span) % self.width)) * self.granule + r

    def admits(self, length: int) -> bool:
        """May an access of `length` adjacent elements be permuted as one?

        Only inside a granule.  An access names one index and reads the rest
        of its elements from beside it, so it is permuted as a unit or not at
        all -- and a run that crosses a granule boundary has two units, which
        this map may send to two different places.
        """
        return (length < 2 or self.width < 2
                or (length <= self.granule and self.granule % length == 0))

    def __repr__(self):
        line = '' if self.line is None else f'l{self.line}'
        return (f'xor{self.width}{line}' if self.granule == 1
                else f'xor{self.width}g{self.granule}{line}')


@dataclass(frozen=True)
class BufferType:
    """Type of a memory buffer (the result of an ``alloc``).

    Carries shape and space but deliberately *no* offset: the byte offset is
    handed out by the whole-kernel allocator one layer up.
    """

    elem: Datatype
    shape: Tuple[int, ...]
    space: MemSpace
    #: How the linear index is permuted before it addresses this buffer.
    #: On the buffer rather than at the accesses, because a permutation that
    #: only some of them apply is worse than none: the store and the load
    #: would disagree about where an element is, and the kernel would be
    #: quietly wrong rather than merely slow.
    swizzle: Optional['XorSwizzle'] = None
    #: Whether what this buffer points at may not be written through it.
    #:
    #: On the type and not on the declaration that first spelled it.  A pointer
    #: binding renders its own declarator as text, which is right for the site
    #: that writes it and useless to a pass that moves the value somewhere
    #: else: the copy is declared from its type, and a type that does not know
    #: the pointee is read-only renders `float*` where the source was
    #: `const float*`.  That is not a wrong address, it is code that does not
    #: compile, and it only appears once a pass touches the binding.
    readonly: bool = False

    @property
    def volume(self) -> int:
        v = 1
        for s in self.shape:
            v *= s
        return v

    def __repr__(self):
        dims = 'x'.join(str(s) for s in self.shape)
        swz = f', {self.swizzle!r}' if self.swizzle else ''
        ro = ', readonly' if self.readonly else ''
        return f'buffer<{dims}x{self.elem}, {self.space.name.lower()}{swz}{ro}>'


class Qual(Enum):
    """A promise about a value that its type cannot carry.

    The distinction against `BufferType`'s fields is what a *copy* has to
    reproduce.  `readonly` and `space` describe the object, so a declaration
    rendered from the type without them is a different type and usually does
    not compile.  `restrict` describes the pointer: the standard defines it as
    a promise that objects reached through *this* pointer are reached through
    no other in the same scope, so two values of one type can differ in it and
    a type carrying it would be claiming something about both.

    On the value rather than the declaring statement, because in SSA those are
    the same thing -- a value is a name -- and because a pass that clones an
    address computation has the value and not always the statement that first
    spelled it.
    """

    RESTRICT = 'restrict'


@dataclass(frozen=True)
class TokenType:
    """Completion token of an asynchronous memory operation.

    A token is an ordinary SSA value, so "this wait belongs to that copy" is a
    def-use edge rather than a side channel.  Carrying a token through a
    ``for`` loop's iter_args is exactly how a double-buffered pipeline is
    expressed: the copy issued in iteration k is waited in iteration k+1.

    ``completes`` is how the operation's completion is observed
    (`engines.Completion`): a commit group, an mbarrier phase, a hardware
    counter, or on issue -- the issuing engine's, None where nothing issued
    the token through one.  A fact about the token and not a part of its
    type's identity: the loops that carry tokens declare their iteration
    arguments as `TOKEN`, and a token of any kind goes through them alike
    (what counts it is the issue's engine, `asyncmem`).
    """

    completes: Optional[Any] = field(default=None, compare=False)

    def __repr__(self):
        if self.completes is None:
            return 'token'
        return f'token<{self.completes.value}>'


TOKEN = TokenType()


IRType = Union[ScalarType, BufferType, TokenType, 'SyncObjectType',
               'ResourceType', 'TensorDescType', 'MatrixDescType']

BOOL = ScalarType(Datatype.BOOL)
INDEX = ScalarType(Datatype.I32)
# Anything that crosses the interface: element counts, element indices, the
# extra offsets.  `INDEX` is the IR's own counter and is 32 bits, which is the
# right width for a loop over 36 rows and the wrong one here -- an index
# compared against `numElements` and multiplied into an address would cap what
# a caller can express at 17.2 GB into an f32 buffer, losing the high bits
# silently at the call site.  A `ctype` override on the batch loop's header
# would widen the variable and leave everything computed from it at 32 bits.
SIZE = ScalarType(Datatype.SIZE)


# --------------------------------------------------------------------------- #
# Effects
# --------------------------------------------------------------------------- #

class Effect(IntFlag):
    NONE = 0
    READ = auto()       # reads memory
    WRITE = auto()      # writes memory
    ATOMIC = auto()     # read-modify-write
    BARRIER = auto()    # block-wide / wave-wide synchronization
    ASYNC = auto()      # issued here, completes only at a matching `wait`
    UNKNOWN = auto()    # opaque raw text: assume it does everything

    @property
    def is_opaque(self) -> bool:
        return bool(self & Effect.UNKNOWN)


ANY_EFFECT = (Effect.READ | Effect.WRITE | Effect.ATOMIC | Effect.BARRIER |
              Effect.ASYNC | Effect.UNKNOWN)

# Raw int masks.  `Effect` is an `IntFlag`, and `a | b` / `a & b` on one of
# those goes through `enum.Flag.__or__` -> `_get_value` -> `Flag.__call__` ->
# `Flag.__new__`, which is roughly two orders of magnitude slower than an int
# operation.  The analysis passes evaluate these predicates millions of times
# per kernel, so the masks are folded once here and the tests are done on the
# underlying int.
_M_WRITES = int(Effect.WRITE | Effect.ATOMIC)
_M_SIDE = int(Effect.WRITE | Effect.ATOMIC | Effect.BARRIER | Effect.ASYNC |
              Effect.UNKNOWN)
_M_SYNC = int(Effect.BARRIER | Effect.ASYNC)
_M_CLOBBER = int(Effect.WRITE | Effect.ATOMIC | Effect.UNKNOWN)


@dataclass(frozen=True, slots=True)
class CellAxis:
    """A dimension of a buffer in memory as the lanes share it: lane ``l``
    touches the cells

        first + width * ((l // stride) % block + n * block) + c

    of dimension ``dim``, for every ``n`` and every ``c`` below ``width``,
    counted from the first the buffer holds.  ``first`` is that number modulo
    ``width * block``, which is all of it that says whose a cell is, and
    ``step`` how many elements two neighbors of the dimension are apart.
    """

    dim: int
    step: int
    block: int
    stride: int = 1
    width: int = 1
    first: int = 0


#: Which lane touches which cell of a buffer: an axis for every dimension the
#: lanes share, in order.  None at all where every lane is at the same cell.
CellLanes = Tuple[CellAxis, ...]


@lru_cache(maxsize=None)
def one_lane(a: Optional[CellLanes], b: Optional[CellLanes],
             lanes: int) -> bool:
    """Whether two accesses of one buffer, spread over its cells as `a` and
    as `b`, meet at a cell in one lane alone, of the `lanes` that share it.

    Where both are spread alike and the spread tells the lanes apart: the
    lane is then a function of the cell.  Anything else may hand a cell from
    one lane to another -- rows read 16 further on than they were written, a
    value every lane reads, a spread nobody stated."""
    if lanes <= 1:
        return True
    if a is None or b is None or a != b:
        return False
    shares = {tuple((lane // axis.stride) % axis.block for axis in a)
              for lane in range(lanes)}
    return len(shares) == lanes


def other_lanes(a: Optional[CellLanes], b: Optional[CellLanes]) -> bool:
    """Whether two accesses of one buffer each say whose a cell is, and do
    not say the same: what makes a store wait for a store.

    A lane that makes the first store of a cell and not the second may be
    late with it.  Where both are spread alike there is none: each lane is at
    the same cells in either, also where the spread gives a cell to several,
    and makes its second store behind its first.  Where one of the two does
    not say, or names no axis, nothing is known of it: a nest that stores the
    rows of the lanes and, beside them, one that every lane holds would wait
    for itself."""
    return bool(a) and bool(b) and a != b


@dataclass(frozen=True, slots=True)
class Access:
    """A *localized* memory effect: what kind, in which space, on which base.

    ``base`` is the *identity* of a buffer (a ``Symbol``, an alloc ``Value``,
    or any hashable token).  ``None`` means "somewhere in this space, don't
    know where" and therefore conflicts with everything in that space.

    ``cells`` is which lane touches which cell of the buffer, where the
    emitter could say, and None where nobody did.  No part of what the access
    *is*: a pass that compares two asks whether they are the same effect on
    the same buffer, whichever lanes have it.  It answers whether a cell may
    pass from one lane to another between two accesses (`one_lane`,
    `other_lanes`, `pir.barriers`).
    """

    kind: Effect                # READ | WRITE | ATOMIC (never BARRIER)
    space: MemSpace
    base: Optional[Any] = None
    cells: Optional[CellLanes] = field(default=None, compare=False)

    def __post_init__(self):
        """One fact, one place: a base that knows its space decides it.

        Two things say where an access lands -- the space passed here and the
        space on the base's own type -- and without this nothing would hold
        them together.
        The same shape as ``uniformity`` against ``layout.is_distributed``, and
        the same reason it matters: a disagreement is invisible, since both
        answers are well-formed, and `may_alias` reads the one on the access.
        A write recorded in the wrong space conflicts with nothing and reorders
        past a read of the buffer it actually wrote.

        `UNKNOWN` is tightened rather than rejected: a caller that could not
        name the space is not making a claim, and the base can answer for it.
        A caller that named a *different* space is making one, and it is wrong
        -- so it is refused here rather than carried into the alias model,
        where it would decide something and say nothing.

        A base with no space of its own -- a raw name, a scalar operand, a
        register value -- leaves the caller's answer alone.
        """
        stated = base_space(self.base)
        if stated is None or stated is self.space:
            return
        if self.space is MemSpace.UNKNOWN:
            object.__setattr__(self, 'space', stated)
            return
        raise IRError(
            f'access claims {self.space.name.lower()} for a base that is '
            f'{stated.name.lower()}: {self.base!r}')

    @property
    def writes(self) -> bool:
        return int(self.kind) & _M_WRITES != 0

    def __repr__(self):
        k = '+'.join(f.name.lower() for f in Effect if f and (self.kind & f))
        b = 'ยง' if self.base is None else getattr(self.base, 'name', str(self.base))
        return f'{k} {self.space.name.lower()}:{b}'


class AliasClass:
    """One base for the accesses of several pointers that may reach the same
    memory.

    A merged run reaches each varying operand through a pointer its counter
    selects from a table, and two tables may select from members they share:
    a chain reads level ``k`` through one and writes level ``k + 1`` through
    the other, and level ``k + 1`` is what the first reads on the next trip.
    Recorded against a base each, a write through one pointer and a read
    through the other would conflict with nothing (`may_alias`), and a pass
    would move the read of the next trip's member ahead of the write that
    produces it.  Recorded against one of these, they are one buffer to every
    pass, whether it asks `may_alias` or keys its bookkeeping by base.

    *May* alias, and no more: two reads through it at one index are not one
    location.  Each read names the pointer it goes through as an operand,
    which is what `cse` and `load_cse` key on, so reads through different
    pointers stay apart.

    Identity semantics, like a buffer: two classes are two buffers.  It states
    no space of its own (`base_space`), so the access's space stands.
    """

    __slots__ = ('name', 'members')

    def __init__(self, name: str, members: Tuple[Any, ...] = ()):
        self.name = name
        #: What the pointers may reach, for whoever reads a report.
        self.members = tuple(members)

    def __repr__(self):
        return f'AliasClass({self.name})'


def base_space(base) -> Optional[MemSpace]:
    """The space a base states about itself, or ``None`` where it states none.

    ``None`` and ``MemSpace.UNKNOWN`` are different answers here.  Unknown is a
    base that named a space nobody recognizes, which is a claim and a bad one;
    ``None`` is a base that was never asked to have one -- a string naming a
    queue, a register value, a scalar -- and about which nothing follows.
    """
    if isinstance(base, Value):
        return base.type.space if isinstance(base.type, BufferType) else None
    stype = getattr(base, 'stype', None)
    if stype is None:
        return None
    space = MemSpace.from_symbol_type(stype)
    return None if space is MemSpace.UNKNOWN else space


#: The claim of a wide access that proves no alignment and needs none: it is
#: spelled with a type that declares an element's alone.  Legal at any base;
#: the compiler splits it rather than emitting a transfer the hardware needs
#: aligned.
RELAXED = 'relaxed'


def base_elem(base) -> Optional[Datatype]:
    """The element a base holds, or ``None`` where it states none.

    A buffer value's type says it.  A symbol of the macro layer says it in the
    order `Symbol.get_fptype` asks, its own type ahead of its tensor's --
    without the error that one raises for a symbol that states neither, since
    this only asks.  It is what a wide access through the base has to agree
    with: `*(T2*)&buf[i]` over a buffer of another element moves the bytes of
    the one type into the other (`passes.verify`, `IRBuilder.store`).
    """
    t = getattr(base, 'type', None)
    if isinstance(t, BufferType):
        return getattr(t.elem, 'base', t.elem)
    if isinstance(base, Value):
        return None
    elem = getattr(base, 'datatype', None)
    if elem is None:
        elem = getattr(getattr(base, 'obj', None), 'datatype', None)
    return getattr(elem, 'base', elem)


def may_alias(a: Access, b: Access) -> bool:
    """Three cheap levels; level 1 already covers most of a static codegen."""
    if MemSpace.UNKNOWN in (a.space, b.space):
        return True
    if a.space != b.space:
        return False                    # different address spaces never alias
    if a.base is not None and b.base is not None and a.base is not b.base:
        return False                    # distinct named buffers never alias
    return True                         # same base (or unknown): assume alias


def accesses_conflict(a: Access, b: Access) -> bool:
    if not (a.writes or b.writes):
        return False                    # read-after-read is free
    return may_alias(a, b)


# --------------------------------------------------------------------------- #
# Values
# --------------------------------------------------------------------------- #

class Uniformity(IntEnum):
    """How wide a value is the same across.

    A bool -- uniform, or "thread-dependent (derived from lane id)" -- is not
    enough.  Two levels cannot express the batch id, which is

        batchId0 = threadIdx.y + blockDim.y * blockIdx.x

    -- the same for every thread working on one multiplication, and different
    between the multiplications packed into a block.  Calling that uniform lets
    a pass hoist something out of a per-multiplication scope where it is not
    invariant; calling it lane-dependent forbids every hoist that would be
    legal.  So it is a lattice, ordered by "same across more threads".

    Propagation takes the ``min``: a value is only as uniform as its least
    uniform operand.

    ``MULTGROUP`` is the rung between one multiplication and a block: the
    multiplications that together fill a whole number of waves.  It is a rung
    and not a detail of the lowering because it is a genuine answer to "the
    same across how many threads" -- a batch traversal driven by a group of
    rows is group-uniform and neither mult- nor block-uniform, and a barrier
    inside it is legal at exactly that level.

    The wave is deliberately *not* a rung.  It sits above a 16-thread
    multiplication and below a 64-thread one, so a rung for it would order the
    lattice differently depending on the lane configuration, and silently.
    What a barrier covers in hardware is `Participants`, which is a tag rather
    than a level for that reason.
    """

    LANE = 0        # differs per thread -- derived from the lane id
    MULT = 1        # same within one multiplication, differs between them
    MULTGROUP = 2   # same within the multiplications that share a wave
    BLOCK = 3       # same within a thread block
    GRID = 4        # same everywhere


#: Warps in a warpgroup (`Participants.WARPGROUP`).
WARPGROUP_WAVES = 4


class Participants(Enum):
    """What a barrier covers in hardware, as opposed to who must arrive.

    Not an `IntEnum` and not ordered, because `WAVE` is not comparable with the
    rest: a wave holds several multiplications at one lane configuration and
    part of one at another.  So this says which instruction the lowering should
    reach for, and `Uniformity` says what the region has to guarantee for that
    instruction to be legal.  Conflating the two is how a barrier ends up
    reaching some of the threads it was asked to reach.

    `SyncThreads.participants` derives it from the lane geometry and what the
    target can spell; `Lexic.sync_mult` is asked only for `MULT`.
    """

    WAVE = 'wave'            # the hardware wave, whatever the multiplication is
    # Four consecutive warps of the block, the first of them a multiple of
    # four: what NVIDIA's `wgmma` instructions execute together (PTX ISA,
    # "Asynchronous Warpgroup Level Matrix Multiply-Accumulate Instructions",
    # sm_90a).  A collective of the matrix engine, not a barrier's.
    WARPGROUP = 'warpgroup'
    MULT = 'mult'            # exactly the threads of one multiplication
    MULTGROUP = 'multgroup'  # the multiplications that share a wave
    # The threads of one role of the block (`IRBuilder.roles`): a producer's
    # or its consumers', which meet on a named barrier of their own while
    # the other role runs on.  Every thread of the role arrives.
    ROLE = 'role'
    BLOCK = 'block'
    GRID = 'grid'

    def arrival(self, num_threads: int, wave: int) -> Uniformity:
        """The uniformity a region needs for this barrier to be legal.

        Derived rather than stated, so that the two cannot disagree.  A wave
        barrier is the interesting one: it needs mult-uniformity where a
        multiplication is at least a wave wide, because the wave then holds
        parts of one multiplication only, and group-uniformity where it is
        narrower, because the wave then holds several and all of them have to
        arrive.

        A warpgroup holds parts of one multiplication only where the
        multiplication is a whole number of warpgroups: its threads start a
        warpgroup and end one.  Anywhere else a warpgroup holds lanes of two
        multiplications or of several, and only what the whole block agrees
        on reaches all of them alike.
        """
        if self is Participants.WAVE:
            return (Uniformity.MULT if num_threads >= wave
                    else Uniformity.MULTGROUP)
        if self is Participants.WARPGROUP:
            return (Uniformity.MULT
                    if num_threads % (WARPGROUP_WAVES * wave) == 0
                    else Uniformity.BLOCK)
        # A role's barrier needs its role entered as the block is entered
        # for the block's: every thread of the role (`passes.verify` reads
        # the level within the role, `barriers` places it there).
        return {Participants.MULT: Uniformity.MULT,
                Participants.MULTGROUP: Uniformity.MULTGROUP,
                Participants.ROLE: Uniformity.BLOCK,
                Participants.BLOCK: Uniformity.BLOCK,
                Participants.GRID: Uniformity.GRID}[self]


@dataclass(frozen=True, slots=True)
class LaneAxis:
    """One tensor dimension, spread over the lanes of a wave.

    The map is the one the index machinery generates, read backwards::

        idx = ((tid / stride) % block) + slot * block

    so element ``s`` lives in slot ``s // block``, held by every thread ``t``
    with ``(t // stride) % block == s % block`` --- that is, by a run of
    ``stride`` *consecutive* threads starting at ``(s % block) * stride``, and
    again every ``stride * block`` threads after that.

    So ``block`` is how many distinct elements the dimension is spread over
    before it wraps to the next slot, and ``stride`` is how many neighboring
    threads hold a *copy* of the same element.  ``stride`` is replication, not
    packing: it does not mean a lane holds several elements.  A lane holding
    four consecutive elements is a vector *type* (``ScalarType(base, 4)``)
    over the slot dimension, which is a different thing and does not belong on
    this axis.

    ``block == 1`` is the degenerate case: not distributed, every lane holds
    the whole extent.
    """

    block: int
    stride: int = 1

    def __post_init__(self):
        if self.block < 1:
            raise IRError(f'lane block must be >= 1, got {self.block}')
        if self.stride < 1:
            raise IRError(f'lane stride must be >= 1, got {self.stride}')
        if self.block == 1:
            # Not distributed: every thread holds the whole extent, and no
            # stride changes that.  Normalized because equality is the one
            # thing this type is *for* --- two axes describing the same
            # distribution have to compare equal, or a pass refuses a merge
            # that was legitimate and a relayout search fails to find an
            # instruction that was already there.
            object.__setattr__(self, 'stride', 1)

    @property
    def is_distributed(self) -> bool:
        return self.block > 1

    def holders(self, element: int, threads: int) -> Tuple[int, ...]:
        """Which threads hold `element`.  The definition, executable.

        Exists so that the mapping can be *checked* against the index the
        generator emits rather than restated in prose next to it, where the
        two can drift apart.
        """
        want = element % self.block
        return tuple(t for t in range(threads)
                     if (t // self.stride) % self.block == want)

    def slot(self, element: int) -> int:
        return element // self.block

    def __repr__(self):
        return (f'{self.block}' if self.stride == 1
                else f'{self.block}@{self.stride}')


@lru_cache(maxsize=None)
def _replication(axes: Tuple['LaneAxis', ...], threads: int) -> int:
    """The enumeration behind :meth:`RegisterLayout.replication`, memoized.

    A layout is frozen and the answer depends on nothing else, so the count is
    a function of the axes and the wave size.  The set of distinct layouts a
    kernel builds is small and the same ones are asked about once per access,
    which is often enough for the enumeration to show up on its own.
    """
    classes: Dict[Tuple[int, ...], int] = {}
    for t in range(threads):
        key = tuple((t // a.stride) % a.block for a in axes)
        classes[key] = classes.get(key, 0) + 1
    sizes = set(classes.values())
    return sizes.pop() if len(sizes) == 1 else 0


@dataclass(frozen=True, slots=True)
class RegisterLayout:
    """How a register-resident value is distributed over a wave.

    A tuple of :class:`LaneAxis`, one per tensor dimension, outermost first.
    This is *not* a layout algebra: it cannot be inverted, and composing two
    layouts concatenates their axes rather than solving for a shared lane map.
    That is on purpose.  For the operator shapes this generator targets the
    set of layouts in play is small and enumerable, and the property a pass
    actually needs is only ``==``: may these two register images be treated as
    the same distribution, or does moving between them take a shuffle?

    ``None`` -- the default on :class:`Value` -- means *not tracked*, not
    *scalar*.  Every conservative check therefore has to treat an untracked
    value as distinct from every tracked one.
    """

    axes: Tuple[LaneAxis, ...] = ()

    @property
    def rank(self) -> int:
        return len(self.axes)

    @property
    def is_distributed(self) -> bool:
        return any(a.is_distributed for a in self.axes)

    def holders(self, index: Tuple[int, ...], threads: int) -> Tuple[int, ...]:
        """Which threads hold the element at multi-index `index`.

        The intersection of the per-axis answers.  For a rank-2 layout of a
        fused operator -- four lanes per entry of dimension 0, dimension 1
        alongside, so lane ``l`` holds ``(l % 4, l // 4)`` -- this comes out as
        a single lane, which is what makes the layout a bijection rather than
        a replication.
        """
        if len(index) != self.rank:
            raise IRError(f'index of rank {len(index)} for a rank-{self.rank} '
                          f'layout')
        out = set(range(threads))
        for axis, i in zip(self.axes, index):
            out &= set(axis.holders(i, threads))
        return tuple(sorted(out))

    def tiles(self, threads: int) -> bool:
        """Do the axes partition the lanes exactly, one lane per multi-index?

        This is the question a single axis cannot answer, and the reason
        ``stride`` reads differently at rank 1 and rank 2.  ``LaneAxis(16, 4)``
        on its own puts one element in four neighboring lanes: they hold a
        *copy*, and the value is replicated fourfold.  The same axis beside a
        ``LaneAxis(4, 1)`` puts one element of *dimension 1* in those four
        lanes, and they differ in dimension 0 -- no copy anywhere.

        Same field, same number, opposite meaning, decided by the rest of the
        layout.  Which is why this defers to :meth:`replication` rather than
        carrying a second rule of its own: two rules for one fact drift.
        """
        return self.replication(threads) == 1

    def block_span(self) -> int:
        """Lanes the map runs over before it repeats: the product of the
        blocks.  Equal to the wave for a layout that tiles it, and a divisor
        of it for one that replicates -- each run of `block_span` lanes then
        holds one whole copy."""
        span = 1
        for axis in self.axes:
            span *= axis.block
        return span

    def replication(self, threads: int) -> int:
        """How many lanes hold a copy of the same element.

        Counted, not derived.  A structural formula has to reason about which
        thread-id bits the axes leave uncovered, and gets `LaneAxis(16, 4)`
        alone wrong -- the four lanes below the stride are covered by no axis,
        so they are copies, and a formula keyed on the strides tiling reports
        "does not tile" instead of "replicates by four".  At wave sizes an
        enumeration is exact and costs nothing.

        Returns 0 if the replication is not uniform across lanes.
        """
        return _replication(self.axes, threads)

    def compose(self, other: 'RegisterLayout') -> 'RegisterLayout':
        """Append `other`'s axes.  Used to build a multi-dimensional layout
        out of the per-dimension descriptions the index machinery produces."""
        return RegisterLayout(self.axes + other.axes)

    def axis(self, dim: int) -> LaneAxis:
        return self.axes[dim]

    def __repr__(self):
        return f'layout<{",".join(repr(a) for a in self.axes)}>'


SCALAR_LAYOUT = RegisterLayout()


def join_layout(operands) -> Optional[RegisterLayout]:
    """The layout an elementwise result inherits from its operands.

    A replicated operand does not veto.  ``alpha * A`` where ``alpha`` is a
    scalar broadcast to every lane and ``A`` is spread across them produces a
    value spread exactly like ``A``.  Calling that a disagreement between two
    distinct layouts and returning ``None`` would not be conservative, it
    would be a loss: ``None`` means *unknown*, so every consumer downstream of
    a single scaling would have to fail closed, and a scaling is on almost
    every operator SeisSol generates.

    Genuine disagreement -- two *different distributions* -- still gives
    ``None``.  A vendor intrinsic may legitimately consume two of those, so it
    is not an error here, but nothing may be concluded from it either.

    So does an untracked operand that differs between the lanes: what it
    holds in each lane is unknown, so the result's is too, and calling it
    replicated for the operands that are -- ``lead + 32`` with the constant
    the one tracked operand -- would claim the one thing it is not.  An
    untracked operand the lanes agree on (`uniformity`) is replicated in
    all but name, and vetoes nothing.
    """
    values = [x for x in operands if isinstance(x, Value)]
    if any(x.layout is None and x.uniformity <= Uniformity.LANE
           for x in values):
        return None
    if operands and not values:
        # Every operand is a literal.  A literal is the same in every lane by
        # definition, so anything computed from literals alone is too -- the
        # same argument that gives `const` its layout, one step further along.
        #
        # It matters most for `LeadIndex.build`, which emits
        # `mul(nonlead, block)` for the slot offset with both operands plain
        # integers: without this the result would be *unknown* rather than
        # *replicated* -- and every address derived from it would inherit the
        # unknown.
        #
        # Zero operands is deliberately not covered.  A `rawexpr` with no
        # arguments is text the IR cannot read, and `threadIdx.x` is exactly
        # such a text; calling it replicated would be a guess, and the wrong
        # one.
        return SCALAR_LAYOUT
    seen = {x.layout for x in values if x.layout is not None}
    if not seen:
        return None
    spread = {lay for lay in seen if lay.is_distributed}
    if len(spread) == 1:
        return next(iter(spread))
    if not spread and len(seen) == 1:
        # every operand replicated, and they agree on the rank
        return next(iter(seen))
    if not spread and len(seen - {SCALAR_LAYOUT}) == 1:
        # Every operand replicated, one of them with a rank: a rank-0 one is a
        # scalar every lane holds, and it scales the other where it stands,
        # as a literal does.  The one-row block of a product under the
        # explicit vector is the case -- `kDivMT[k, l]` read for a row of one,
        # replicated with the rank of its tensor, times `tmp[l, p]` out of
        # shared memory -- and `None` here left its product untyped: ESIMD's
        # order-5 and order-6 time derivative did not generate without
        # full-lane tails.
        return next(iter(seen - {SCALAR_LAYOUT}))
    return None


@dataclass(frozen=True, eq=False, slots=True)
class Value:
    """An SSA value.

    ``eq=False`` -> identity comparison.  ``__hash__`` is overridden to hash
    the *id* rather than the object address, so that any accidental ``set``
    iteration stays reproducible across runs.
    """

    id: int
    type: IRType
    # NOTE: `uniform` below is a *derived* property, the block-uniform reading
    # of this field for checks that ask exactly that.  A pass that wants the
    # extra precision reads `uniformity` instead.
    uniformity: Uniformity = Uniformity.GRID
    hint: str = ''          # debug-only name fragment, e.g. 'acc' or 'data0'
    # How the value is spread over the lanes, when that is known.  `None` is
    # *untracked*, and untracked is not a layout: two untracked values say
    # nothing about each other, so every check that compares layouts has to
    # fail closed.  Optional, so that the loaders, the vendor intrinsics and
    # the passes can adopt the vocabulary one at a time instead of all at
    # once.
    layout: Optional[RegisterLayout] = None
    #: Promises about this value that its type does not carry; see `Qual`.
    quals: Tuple['Qual', ...] = ()

    def __post_init__(self):
        """One fact, one place: a distributed value is lane-varying.

        ``uniformity`` and ``layout.is_distributed`` are two statements about
        the same thing, and as the call sites compute them they disagree for
        most values in the corpus that carry a layout -- always in the unsafe
        direction, with ``uniformity`` reading ``GRID`` ("the same everywhere")
        for a value spread across the lanes.

        Not an oversight at those call sites.  ``op()`` and ``load()`` join the
        uniformity of their *operands*, and for a register-resident tile the
        operand is the slot index, which genuinely is the same in every lane --
        the lane is implicit in "each thread has its own array".  The address
        is uniform; the value it names is not.  Joining the operands answers
        the address's question and writes the answer on the value.

        Deriving it here rather than fixing six call sites is deliberate: a
        rule that lives on the type cannot drift from itself, and the next
        helper that forwards a layout gets it right without knowing this
        existed.  Only tightening is applied -- a caller that already said
        ``LANE`` is not overruled.
        """
        if (self.layout is not None and self.layout.is_distributed
                and self.uniformity > Uniformity.LANE):
            object.__setattr__(self, 'uniformity', Uniformity.LANE)

    @property
    def distributed(self) -> bool:
        """Does the wave hold a tensor here, rather than one value per lane?

        The question the ESIMD emitter asks to pick between ``T`` and
        ``simd<T, N>``.  ``False`` for an untracked value is *not* an answer --
        see :meth:`lane_span`, which refuses instead of guessing.
        """
        return self.layout is not None and self.layout.is_distributed

    def lane_span(self) -> int:
        """How many lanes this value is spread over.

        ``1`` means replicated: every lane holds the whole thing.  An
        untracked layout raises rather than returning ``1``, because those two
        are the same number and opposite facts -- and an emitter that cannot
        tell them apart writes a scalar where a vector belongs.
        """
        if self.layout is None:
            raise IRError(f'{self!r} has no tracked distribution; its lane '
                          f'span is unknown, not 1')
        span = 1
        for axis in self.layout.axes:
            span *= axis.block
        return span

    @property
    def uniform(self) -> bool:
        """Whether the value is at least block-uniform.

        Anything narrower -- a lane index, or a per-multiplication value like
        the batch id -- reads False here, which is what the checks reading
        this expect.  New checks should compare ``uniformity`` against the
        level they actually need.
        """
        return self.uniformity >= Uniformity.BLOCK

    def __hash__(self):
        return hash(self.id)

    def __str__(self):
        # Kept identical in spirit to Writer.varalloc(): f-strings of the
        # text-based Writer interface that interpolate a value produce a valid
        # C++ identifier.
        return f'v{self.id}_{self.hint}' if self.hint else f'v{self.id}'

    def __repr__(self):
        marks = {Uniformity.LANE: '~', Uniformity.MULT: '^',
                 Uniformity.MULTGROUP: '^'}
        lay = '' if self.layout is None else f'/{self.layout!r}'
        return f'%{marks.get(self.uniformity, "")}{self}:{self.type!r}{lay}'


# An operand is either an SSA value or an inline literal.  Literals are allowed
# because in a codegen almost all loop bounds are compile-time constants and
# forcing them through `const` ops buys nothing.
Operand = Union[Value, int, float, str]


class StackedAddress:
    """An address into one element of a stacked operand
    (`Options.stack_elements`): the element of the stack, which picks the
    pointer the access goes through, and the address in that element's
    memory.

    What `Symbol.build_address` answers for such an operand in place of a
    plain address, and what `IRBuilder.load` and `store` take apart: the
    element is not an offset -- two elements' memory is two allocations --
    so it cannot be added to the address like the other indices.  Anything
    else that is handed one fails where it stands rather than reading the
    first element for every one: it is not an operand.
    """
    __slots__ = ('address', 'element')

    def __init__(self, address, element):
        self.address = address
        self.element = element

    def __repr__(self) -> str:
        return f'StackedAddress({self.address!r}, element={self.element!r})'


def value_operands(xs) -> Tuple[Value, ...]:
    return tuple(x for x in xs if isinstance(x, Value))


def lanes_agree(x: 'Operand') -> bool:
    """Does every lane of a multiplication hold the same in `x`: a number, or
    a value that says so (`Value.uniformity`)?"""
    return not isinstance(x, Value) or x.uniformity >= Uniformity.MULT


# --------------------------------------------------------------------------- #
# Statements & regions
# --------------------------------------------------------------------------- #

@dataclass(frozen=True, slots=True)
class Region:
    """A single-entry/single-exit block owned by a statement."""

    args: Tuple[Value, ...] = ()
    body: Tuple['Stmt', ...] = ()

    @property
    def terminator(self) -> Optional['Stmt']:
        return self.body[-1] if self.body and self.body[-1].op == Op.YIELD else None

    @property
    def yielded(self) -> Tuple[Operand, ...]:
        t = self.terminator
        return t.args if t is not None else ()

    def __repr__(self):
        return f'Region(args={len(self.args)}, body={len(self.body)})'


class Op:
    """Canonical op names.  Anything not listed here is treated as a generic
    pure op by the passes, which is what makes the set extensible."""

    CONST = 'const'
    YIELD = 'yield'
    IF = 'if'
    FOR = 'for'
    # A loop whose successor is *queried* rather than computed.  `FOR` hands
    # its body an induction value because it derives one from (lo, hi, step);
    # here the next index is the result of a statement inside the body, and
    # the loop ends when an `EXIT` in the same region says so.  The two are
    # separate names because they are separate facts: a counted loop knows
    # its trip count from its head, and this one does not know it at all.
    WHILE = 'while'
    EXIT = 'exit'           # leave the enclosing `while` where the condition holds
    ALLOC = 'alloc'
    LOAD = 'load'
    STORE = 'store'
    PREFETCH = 'prefetch'       # a cache hint: names an address, yields nothing
    COPY_ASYNC = 'copy.async'   # global -> shared, completes at its wait
    LOAD_ASYNC = 'load.async'   # global -> register, ditto
    COMMIT_ASYNC = 'commit.async'   # closes issued copies into one counted group
    WAIT = 'wait'
    # The descriptor AMD's buffer instructions address global memory through:
    # a buffer and its size in bytes (`engines.ResourceType`).  Pure -- it
    # reads no memory, it describes some -- and named by the accesses that go
    # through it (`resource`, `pir.buffers`).
    RESOURCE = 'resource'
    # The descriptor gfx1250's tensor data mover copies a tile through: its
    # LDS and global addresses, the tile's rows and columns and the pitch of
    # its rows in global memory (`engines.TensorDescType`).  Pure, as a
    # resource is, and named by the copy that goes through it (`desc`,
    # `pir.tensors`).
    TENSOR_DESC = 'tensor.desc'
    # The descriptor NVIDIA's asynchronous matrix engines read an operand in
    # shared memory through (`wgmma`, `tcgen05`): the buffer and the element
    # its matrix starts at, and the layout the type states
    # (`engines.MatrixDescType`).  Pure, as a resource is: it reads no
    # memory, and the matrix op that goes through it declares the read.
    MATRIX_DESC = 'matrix.desc'
    # Synchronization and ordering, each an entry of `engines.REGISTRY`,
    # which says what the passes may assume of it and how it is written.
    # `barrier` is the combined form: every participant of its object
    # arrives and waits.
    BARRIER = 'barrier'
    SYNC_INIT = 'sync.init'         # set an object up ahead of its first use
    ARRIVE = 'arrive'               # arrive at an object without waiting
    WAIT_PHASE = 'wait.phase'       # wait for an object's current phase
    FENCE = 'fence'                 # order the schedule, memory, or both
    WAIT_COUNTER = 'wait.counter'   # wait on a hardware completion counter
    SET_PRIORITY = 'set.priority'   # the wave's issue priority from here on
    GRID_WAIT = 'grid.wait'         # wait for the grid launched ahead (PDL)
    REGISTER_BUDGET = 'register.budget'  # a warpgroup's registers from here on
    # Close what an asynchronous engine issued since its last commit into one
    # group, which the engine's own completion counts: `wgmma.commit_group`,
    # and tcgen05's commit onto an mbarrier.
    COMMIT_GROUP = 'commit.group'
    # Tensor memory (`MemSpace.TMEM`, tcgen05): columns allocated for the
    # block and freed again, and a warp's loads and stores of its quarter of
    # the lanes (`engines`).
    TMEM_ALLOC = 'tmem.alloc'
    TMEM_DEALLOC = 'tmem.dealloc'
    TMEM_LD = 'tmem.ld'
    TMEM_ST = 'tmem.st'
    # A warp's matrices between shared memory and the registers of its lanes,
    # as one collective transfer (`engines.TRANSFER_ENGINES`: NVIDIA's
    # `ldmatrix` and `stmatrix`): each lane names the row of one matrix, and
    # holds a word of every matrix in a register of its own, where the
    # instruction's fragment layout puts it (`engines.matrix_transfer_bits`).
    # A load defines the registers; a store reads them,
    # `args = (base, index, *registers)`.
    MATRIX_LOAD = 'matrix.load'
    MATRIX_STORE = 'matrix.store'
    # Registers brought from one distribution over the lanes to another
    # (`engines.RELAYOUT_STRATEGIES`): a broadcast, a shuffle, a transpose
    # of registers and lanes, or a renaming of registers that writes no
    # instruction -- the target's to pick, the op's to state.
    RELAYOUT = 'relayout'
    # D = A * B + C on the fragments of a matrix engine, a collective of the
    # wave (`engines.MATRIX_ENGINES`): the fragments are values, D the
    # result -- or C itself, written in place, where the instruction
    # accumulates into its operand (`mma.sync`'s `"+f"`).
    MATRIX_MAC = 'matrix.mac'
    CALL = 'call'
    DECLARE = 'declare'     # `Ty name{};` -- a definition with no initializer
    ACCUM = 'accum'         # `target += value;` -- in-place, no result
    PACK = 'pack'           # `VecTy v{a, b};`  -- aggregate initialization
    EXTRACT = 'extract'     # `v[i]`            -- element of a packed vector
    # A run of `width` elements of a vector from `offset` on, and a vector
    # with such a run of it replaced: `slice` reads the part a narrower access
    # reads of a register block, `insert` writes the part a narrower one
    # writes (`values`).  Pure -- the vector is a value, and `insert` makes a
    # new one rather than changing the one it is given.
    SLICE = 'slice'         # `v.select<w, 1>(o)`, `{v[o], ...}`
    INSERT = 'insert'       # `u = v; u.select<w, 1>(o) = p;`
    SPLIT = 'split'         # one argument, several results; `callee` names it
    # A function that somebody writes (`plan.descriptions.CallDescr`), pure:
    # `callee` names it, `rows` says how many of the arguments go in as one
    # `tensorforge::Numbers`, 0 for one that goes in alone, and `reads` what
    # each target is of the object it gives back (`.rate`, `.slip[1]`, or
    # nothing: that object).
    FUNCTION = 'function'
    # Emits nothing, and tells a later pass something about the buffers it
    # names: `mark` says what (`'cleared'`: a clearing store wrote them, and a
    # store from other lanes must wait for a barrier -- `barriers`).  Ordered
    # against the buffers' own accesses by declaring a write of them, and by
    # nothing else, so it is no wall for anything that touches other memory.
    MARK = 'mark'
    # `fn(args)` for one of the elementwise operations a description carries
    # (`common.operation.Operation`, the `fn` attribute), spelled by the lexic
    # (`Lexic.get_operation`).  Pure and without memory, like the arithmetic
    # below; a name of its own because its spelling is a function of the
    # target, where theirs is an operator.
    MATH = 'math'
    # escape hatches into raw text
    RAWEXPR = 'rawexpr'     # exactly one target; `text` is an *expression*
    RAWSTMT = 'rawstmt'     # no target;          `text` is a *statement*
    RAWBLOCK = 'rawblock'   # one region;         `text` is the block *head*

    RAW = frozenset({RAWEXPR, RAWSTMT, RAWBLOCK})
    ASYNC = frozenset({COPY_ASYNC, LOAD_ASYNC})
    # The waits: `wait` retires the tokens it names, and the engines' waits
    # on an object or a counter do where they name them (`retires`).
    WAITS = frozenset({WAIT, WAIT_PHASE, WAIT_COUNTER})
    # statements that lower to a C++ declaration and therefore handle a
    # predicate themselves (as a select) rather than through a guard block
    DECLARING = frozenset({RAWEXPR, LOAD, LOAD_ASYNC, CALL, PACK, EXTRACT})

    # Scalar arithmetic: no memory effect, no ordering constraint, and the
    # same operands give the same result.  These are the only names that may
    # carry the permissive defaults without saying so, and the set is closed
    # by what the emitter can spell without a function call -- an entry here
    # with no spelling is a statement that cannot be emitted, and a spelling
    # with no entry is a statement that cannot be built.
    ARITH = frozenset({
        'add', 'sub', 'mul', 'div', 'rem', 'neg', 'fma', 'select',
        'min', 'max',
        'and', 'or', 'bitand', 'bitor', 'bitxor', 'shl', 'shr',
        'popcount',
        'lt', 'le', 'gt', 'ge', 'eq', 'ne',
    })


# Every name the IR gives a meaning to.  Derived rather than written out, so
# that adding a constant to `Op` is the whole of adding an op name.
Op.KNOWN = frozenset(v for k, v in vars(Op).items()
                     if isinstance(v, str) and not k.startswith('_'))


@dataclass(frozen=True, slots=True)
class Stmt:
    op: str
    target: Tuple[Value, ...] = ()
    args: Tuple[Operand, ...] = ()
    regions: Tuple[Region, ...] = ()

    # optional per-statement predicate (SASS-style predication / if-conversion)
    predicate: Optional[Value] = None

    pure: bool = True           # CSE-able: same operands => same result
    movable: bool = True        # may be reordered subject to its accesses
    effect: Effect = Effect.NONE
    accesses: Tuple[Access, ...] = ()

    text: Optional[str] = None                      # raw ops only
    attrs: Tuple[Tuple[str, Any], ...] = ()         # small, hashable side data

    #: What `operands` returns, once asked.  The statement is frozen, and the
    #: passes ask the same statement over and over -- a million and a half
    #: times in one generation of SeisSol's time derivative.  Neither compared
    #: nor hashed, and not carried over by `replace` (no `init`).
    _operands: Optional[Tuple[Value, ...]] = field(
        default=None, init=False, repr=False, compare=False, hash=False)
    #: `(effect, accesses)` of the statement and everything in its regions,
    #: once asked (`collect_effect`, `collect_accesses`): kept for the same
    #: reason, and so that asking it of a loop and then of what is inside
    #: does not walk the inside twice.
    _deep: Optional[Tuple[int, Tuple['Access', ...]]] = field(
        default=None, init=False, repr=False, compare=False, hash=False)
    #: The statement and everything in its regions, in pre-order, once
    #: asked of a statement that has regions (`walk_stmts`).
    _flat: Optional[Tuple['Stmt', ...]] = field(
        default=None, init=False, repr=False, compare=False, hash=False)
    #: The ids of the values the statement and everything in its regions
    #: read, once asked (`deep_uses`).
    _uses: Optional[FrozenSet[int]] = field(
        default=None, init=False, repr=False, compare=False, hash=False)
    #: `_cse_key`'s part that is the statement's own and fixed, once asked.
    _cse: Optional[Tuple] = field(
        default=None, init=False, repr=False, compare=False, hash=False)

    def __post_init__(self):
        """An op name the IR does not know may not claim to be harmless.

        The defaults on the fields above are the permissive answer, which is
        the right one for the arithmetic they were written for and the wrong
        one for anything else.  A statement is harmless when nothing stops a
        pass from deleting it, hash-consing it, or moving it past a store:
        `pure`, or `movable` with no declared accesses and no effect.  For a
        name in `Op.KNOWN` or `Op.ARITH` that claim is checkable against what
        the op means; for any other name it is a claim about a statement the
        passes cannot read, and the passes will act on it.

        Rejecting rather than quietly substituting the conservative answer:
        the conservative answer is correct and invisible, so a body that
        should have been analysable would go on compiling at the speed of one
        that is not, and nothing would say why.  Declaring an effect or
        `movable=False` is one argument, and it is the argument that carries
        the information no default can supply.
        """
        if self.op in Op.KNOWN or self.op in Op.ARITH:
            return
        harmless = self.pure or (self.movable and not self.accesses
                                 and self.effect == Effect.NONE)
        if harmless:
            raise IRError(
                f'op {self.op!r} is not a name pir knows, so it must say what '
                f'it does: give it an `effect`, declare its `accesses`, or set '
                f'`movable=False`. Scalar arithmetic belongs in `Op.ARITH`; a '
                f'function call belongs in `IRBuilder.call`.')

    # -- convenience ------------------------------------------------------- #

    @property
    def is_block(self) -> bool:
        return len(self.regions) > 0

    @property
    def is_terminator(self) -> bool:
        return self.op == Op.YIELD

    def attr(self, key: str, default=None):
        for k, v in self.attrs:
            if k == key:
                return v
        return default

    def with_attr(self, key: str, value) -> 'Stmt':
        rest = tuple((k, v) for k, v in self.attrs if k != key)
        return replace(self, attrs=rest + ((key, value),))

    def operands(self) -> Tuple[Value, ...]:
        got = self._operands
        if got is None:
            got = value_operands(self.args)
            if self.predicate is not None:
                got += (self.predicate,)
            object.__setattr__(self, '_operands', got)
        return got

    @property
    def has_side_effects(self) -> bool:
        return int(self.effect) & _M_SIDE != 0

    def writes(self) -> Tuple[Access, ...]:
        return tuple(a for a in self.accesses if a.writes)

    # -- structured accessors (thin, so the positional convention stays local) #

    @property
    def cond(self) -> Operand:
        assert self.op == Op.IF
        return self.args[0]

    @property
    def loop_bounds(self) -> Tuple[Operand, Operand, Operand]:
        assert self.op == Op.FOR
        return self.args[0], self.args[1], self.args[2]

    @property
    def loop_inits(self) -> Tuple[Operand, ...]:
        assert self.op == Op.FOR
        return self.args[3:]

    @property
    def induction(self) -> Value:
        assert self.op in (Op.FOR, Op.WHILE)
        return self.regions[0].args[0]

    @property
    def iter_args(self) -> Tuple[Value, ...]:
        assert self.op == Op.FOR
        return self.regions[0].args[1:]

    @property
    def loop_init(self) -> Operand:
        """What the queried loop's induction starts at."""
        assert self.op == Op.WHILE
        return self.args[0]

    @property
    def exits(self) -> Tuple['Stmt', ...]:
        """The exits of this `while`, which is where its trip count is decided.

        Read off the region rather than carried on the statement: an exit is a
        statement in its own right, and one that claimed to be somewhere it is
        not would be a claim nothing checks.
        """
        assert self.op == Op.WHILE
        return tuple(s for s in self.regions[0].body if s.op == Op.EXIT)

    def each_lane(self) -> bool:
        """Whether this is a loop that each lane leaves for itself."""
        return self.op == Op.WHILE and any(
            isinstance(s.exit_cond, Value)
            and s.exit_cond.uniformity is Uniformity.LANE for s in self.exits)

    @property
    def exit_cond(self) -> Operand:
        assert self.op == Op.EXIT
        return self.args[0]

    # copy.async: args = (dst, src, *dst_index, *src_index[, valid]); the
    # split is in the `ndst` attribute so that the positional convention
    # stays local, and a copy that fills (`fill`) ends in the condition
    # under which it reads its source (`copy_valid`).

    @property
    def copy_dst(self) -> Operand:
        assert self.op == Op.COPY_ASYNC
        return self.args[0]

    @property
    def copy_src(self) -> Operand:
        assert self.op == Op.COPY_ASYNC
        return self.args[1]

    @property
    def copy_dst_index(self) -> Tuple[Operand, ...]:
        assert self.op == Op.COPY_ASYNC
        return self.args[2:2 + self.attr('ndst', 0)]

    @property
    def copy_src_index(self) -> Tuple[Operand, ...]:
        assert self.op == Op.COPY_ASYNC
        # A copy that fills ends in the condition it reads under
        # (`copy_valid`), a copy into a ring's slot in the slot
        # (`copy_ring_slot`); no copy does both (`IRBuilder.copy_bulk`).
        end = (len(self.args) - (self.attr('fill') is not None)
               - self.attr('nring', 0))
        return self.args[2 + self.attr('ndst', 0):end]

    @property
    def copy_valid(self) -> Optional[Operand]:
        """Where a copy that fills (`fill`) reads its source: the condition
        it ends in, under which it moves its bytes, and everywhere else
        reads nothing and writes its fill (`IRBuilder.copy_async`).  None
        for a copy that does not fill, which reads wherever it is issued."""
        assert self.op == Op.COPY_ASYNC
        return self.args[-1] if self.attr('fill') is not None else None

    @property
    def copy_ring_slot(self) -> Optional[Operand]:
        """The slot of a ring a copy completes on (`IRBuilder.copy_bulk`,
        `copy_tma`), its last operand; None for any other copy."""
        assert self.op == Op.COPY_ASYNC
        return self.args[-1] if self.attr('nring', 0) else None

    @property
    def load_base(self) -> Operand:
        assert self.op == Op.LOAD_ASYNC
        return self.args[0]

    @property
    def load_index(self) -> Tuple[Operand, ...]:
        assert self.op == Op.LOAD_ASYNC
        return self.args[1:]

    # prefetch: args = (base, *index) -- `load.async`'s shape without the
    # token, because a hint names a location and promises no value.

    @property
    def prefetch_base(self) -> Operand:
        assert self.op == Op.PREFETCH
        return self.args[0]

    @property
    def prefetch_index(self) -> Tuple[Operand, ...]:
        assert self.op == Op.PREFETCH
        return self.args[1:]

    @property
    def committed(self) -> Tuple[int, ...]:
        """The tokens this `commit.async` closes into one group.

        Ids rather than values, and an attribute rather than operands: a
        commit is bookkeeping over statements that already exist, so naming
        them as arguments would make it a second consumer of every token and
        put it at odds with `check_tokens`, which requires exactly one.
        """
        assert self.op == Op.COMMIT_ASYNC
        return self.attr('tokens', ())

    @property
    def exact(self) -> bool:
        """Does this group hold exactly ``len(committed)`` operations?

        False when an issue of the group sits under a predicate or inside a
        region, where the count is a bound rather than a figure.  Only a
        per-operation counter cares --- a group counter counts the commit,
        which runs either way.
        """
        assert self.op == Op.COMMIT_ASYNC
        return bool(self.attr('exact', True))

    @property
    def counter(self) -> str:
        """Which completion counter this async statement belongs to.

        AMD tracks global->LDS and global->VGPR in the same `vmcnt`; NVIDIA
        has a group counter for `cp.async` and hardware scoreboarding for
        register loads.  Keeping the classes apart lets the emitter decide.

        Derived from the engine an issue goes through (`engines.
        counter_of`): `copy` for what is counted in commit groups, `load`
        for what is counted one operation at a time, `bulk` for what
        completes on a barrier of its own.  On a wait, the class
        `schedule_async` found it retiring.
        """
        engine = self.attr('engine')
        if engine is not None and self.op in Op.ASYNC:
            from .engines import counter_of
            return counter_of(engine)
        return self.attr('counter', 'copy')

    @property
    def waited(self) -> Optional[Value]:
        """The token this wait consumes; None means "drain everything"."""
        assert self.op in Op.WAITS
        return self.args[0] if self.args else None


def replace(x, **changes):
    """`dataclasses.replace`, a statement's and a region's fields written
    out: every pass builds the statements it changes, and the loops around
    them, by it, and looked up by name the fields take twice as long as the
    statement."""
    kind = type(x)
    if kind is not Stmt and kind is not Region:
        return dataclasses.replace(x, **changes)
    take = changes.pop
    if kind is Stmt:
        out = Stmt(take('op', x.op), take('target', x.target),
                   take('args', x.args), take('regions', x.regions),
                   take('predicate', x.predicate), take('pure', x.pure),
                   take('movable', x.movable), take('effect', x.effect),
                   take('accesses', x.accesses), take('text', x.text),
                   take('attrs', x.attrs))
    else:
        out = Region(take('args', x.args), take('body', x.body))
    if changes:
        raise TypeError(f'{kind.__name__} has no {", ".join(changes)}')
    return out


def retires(s: Stmt) -> bool:
    """Does `s` retire completion tokens: a `wait`, or a wait of the engines
    on an object or a counter that names the tokens it retires?

    One predicate for the passes that pair issues with their waits
    (`asyncmem`, `wrap`, `move`, `barriers`), so that a wait spelled as the
    engine's -- the bulk copy's, on its mbarrier -- is the wait it was to
    every one of them.  A wait of the engines that names no token is a
    rendezvous and not this.
    """
    op = s.op
    if op == Op.WAIT:
        return True
    if op not in Op.WAITS:
        return False
    return any(isinstance(a, Value) and isinstance(a.type, TokenType)
               for a in s.args)


# --------------------------------------------------------------------------- #
# Traversal & def-use
# --------------------------------------------------------------------------- #

def written_in_place(s: Stmt) -> List[Value]:
    """The values that `s` writes to where they stand: declared ones
    (`IRBuilder.declare`), as every other value is what its statement makes."""
    return [a.base for a in s.accesses
            if a.writes and a.space is MemSpace.REGISTER
            and isinstance(a.base, Value)
            and isinstance(a.base.type, ScalarType)]


def walk(body: Tuple[Stmt, ...],
         parents: Tuple[Stmt, ...] = ()) -> Iterator[Tuple[Stmt, Tuple[Stmt, ...]]]:
    """Pre-order traversal.  Yields ``(stmt, enclosing statements)``."""
    for s in body:
        yield s, parents
        for r in s.regions:
            yield from walk(r.body, parents + (s,))


def in_first_arm(branch: Stmt, inner: Stmt) -> bool:
    """Does `inner`, a statement right inside `branch`, stand in the arm its
    condition selects?  In the other one it runs where the condition does not
    hold.  `walk` names the statements around another, not the arm."""
    return (len(branch.regions) == 1
            or any(s is inner for s in branch.regions[0].body))


def walk_stmts(body: Tuple[Stmt, ...]) -> List[Stmt]:
    """Pre-order traversal of the statements alone, as a list.

    `walk` names the enclosing statements of everything it yields, which costs
    a tuple per statement and a generator frame per region.  Most callers read
    only the statement, and on a body of thirty thousand that difference is the
    traversal.  A list rather than an iterator: the callers that walk a body
    twice want to walk it twice, and a second traversal of a list is a loop
    over a list.
    """
    out: List[Stmt] = []
    for s in body:
        if s.regions:
            out.extend(_flat(s))
        else:
            out.append(s)
    return out


def deep_uses(s: Stmt) -> FrozenSet[int]:
    """The ids of the values `s` reads -- operands and predicate -- and
    everything in its regions reads, kept on the statement (`Stmt._uses`): a
    pass replacing a handful of values in a body of thousands asks it to pass
    over every statement none of them is in, loops whole."""
    got = s._uses
    if got is None:
        ids = {v.id for v in s.operands()}
        for r in s.regions:
            for x in r.body:
                ids |= deep_uses(x)
        got = frozenset(ids)
        object.__setattr__(s, '_uses', got)
    return got


def _flat(s: Stmt) -> Tuple[Stmt, ...]:
    """`s` and everything in its regions, in pre-order: kept on the statement
    (`Stmt._flat`), which is frozen, since the passes walk the same loop over
    and over -- one statement at a time (`walk_stmts((s,))`) as often as the
    body around it."""
    got = s._flat
    if got is None:
        out: List[Stmt] = [s]
        for r in s.regions:
            for x in r.body:
                if x.regions:
                    out.extend(_flat(x))
                else:
                    out.append(x)
        got = tuple(out)
        object.__setattr__(s, '_flat', got)
    return got


def defined_here(body: Tuple[Stmt, ...]) -> Dict[int, Value]:
    """Values defined *directly* in this body (not inside nested regions)."""
    out: Dict[int, Value] = {}
    for s in body:
        for t in s.target:
            out[t.id] = t
    return out


def defined_within(body: Tuple[Stmt, ...]) -> Dict[int, Value]:
    """Values defined anywhere in this body, including nested regions."""
    out: Dict[int, Value] = {}
    for s in walk_stmts(body):
        for r in s.regions:
            for a in r.args:
                out[a.id] = a
        for t in s.target:
            out[t.id] = t
    return out


def def_use(body: Tuple[Stmt, ...]):
    """Return ``(defs, uses)``.

    ``defs``: value id -> defining statement (region args map to their owner).
    ``uses``: value id -> list of using statements, in traversal order.

    Both are plain dicts keyed by ``int``, so iteration order is deterministic
    and independent of object addresses.
    """
    defs: Dict[int, Stmt] = {}
    uses: Dict[int, List[Stmt]] = {}

    for s in walk_stmts(body):
        for r in s.regions:
            for a in r.args:
                if a.id in defs:
                    raise IRError(f'{a!r} bound more than once')
                defs[a.id] = s
                uses.setdefault(a.id, [])
        for t in s.target:
            if t.id in defs:
                raise IRError(f'{t!r} defined more than once (not SSA)')
            defs[t.id] = s
            uses.setdefault(t.id, [])
        for v in s.operands():
            uses.setdefault(v.id, []).append(s)

    return defs, uses


def free_values(body: Tuple[Stmt, ...]) -> Dict[int, Value]:
    """Values used inside ``body`` but defined outside of it."""
    inside = defined_within(body)
    out: Dict[int, Value] = {}
    for s in walk_stmts(body):
        for v in s.operands():
            if v.id not in inside:
                out[v.id] = v
    return out


def _deep(s: Stmt) -> Tuple[int, Tuple[Access, ...]]:
    """The effect of `s` and of everything in its regions, and their
    accesses, each once, in the order `walk_stmts` meets them -- kept on the
    statement (`Stmt._deep`)."""
    got = s._deep
    if got is None:
        if not s.regions and len(s.accesses) < 2:
            # Nearly every statement: what it says itself.
            got = (int(s.effect), tuple(s.accesses))
            object.__setattr__(s, '_deep', got)
            return got
        acc = int(s.effect)
        out: List[Access] = []
        seen = set()
        for a in s.accesses:
            if a not in seen:
                seen.add(a)
                out.append(a)
        for r in s.regions:
            for x in r.body:
                e, xs = x._deep or _deep(x)
                acc |= e
                for a in xs:
                    if a not in seen:
                        seen.add(a)
                        out.append(a)
        got = (acc, tuple(out))
        object.__setattr__(s, '_deep', got)
    return got


def collect_effect(body: Tuple[Stmt, ...]) -> Effect:
    acc = 0
    for s in body:
        acc |= _deep(s)[0]
    return Effect(acc)


def collect_accesses(body: Tuple[Stmt, ...]) -> Tuple[Access, ...]:
    if len(body) == 1:
        # What the statement keeps, each once already.
        return _deep(body[0])[1]
    out: List[Access] = []
    seen = set()
    for s in body:
        for a in _deep(s)[1]:
            if a not in seen:
                seen.add(a)
                out.append(a)
    return tuple(out)


# --------------------------------------------------------------------------- #
# Textual form (dump between passes: TF_DUMP_IR=after-licm ...)
# --------------------------------------------------------------------------- #

def _fmt_operand(x: Operand) -> str:
    if isinstance(x, Value):
        return f'%{x}'
    if isinstance(x, float):
        return repr(x)
    return str(x)


def dump(body: Tuple[Stmt, ...], indent: int = 0) -> str:
    lines: List[str] = []
    pad = '  ' * indent
    for s in body:
        head = ''
        if s.target:
            head = ', '.join(f'%{t}:{t.type!r}' for t in s.target) + ' = '
        pred = f'@%{s.predicate} ' if s.predicate is not None else ''
        args = ' '.join(_fmt_operand(a) for a in s.args)

        notes = []
        for k, v in s.attrs:
            notes.append(f'{k}={v}')
        if not s.pure:
            notes.append('impure')
        if not s.movable:
            notes.append('pinned')
        for a in s.accesses:
            notes.append(repr(a))
        if s.effect & Effect.BARRIER:
            notes.append('barrier')
        if s.effect & Effect.UNKNOWN:
            notes.append('opaque')
        note = ('   { ' + ', '.join(notes) + ' }') if notes else ''

        body_txt = ''
        if s.text is not None:
            body_txt = f' "{s.text}"'

        if s.op == Op.FOR:
            lo, hi, st = s.loop_bounds
            it = ''
            if s.iter_args:
                it = ' iter(' + ', '.join(
                    f'%{a} = {_fmt_operand(i)}'
                    for a, i in zip(s.iter_args, s.loop_inits)) + ')'
            lines.append(f'{pad}{head}for %{s.induction} = {_fmt_operand(lo)} '
                         f'to {_fmt_operand(hi)} step {_fmt_operand(st)}{it} {{{note}')
            lines.append(dump(s.regions[0].body, indent + 1))
            lines.append(f'{pad}}}')
        elif s.op == Op.WHILE:
            lines.append(f'{pad}{head}while %{s.induction} = '
                         f'{_fmt_operand(s.loop_init)} {{{note}')
            lines.append(dump(s.regions[0].body, indent + 1))
            lines.append(f'{pad}}}')
        elif s.op == Op.EXIT:
            lines.append(f'{pad}exit if {_fmt_operand(s.exit_cond)}{note}')
        elif s.op == Op.IF:
            lines.append(f'{pad}{head}if {_fmt_operand(s.cond)} {{{note}')
            lines.append(dump(s.regions[0].body, indent + 1))
            if len(s.regions) > 1:
                lines.append(f'{pad}}} else {{')
                lines.append(dump(s.regions[1].body, indent + 1))
            lines.append(f'{pad}}}')
        elif s.regions:
            lines.append(f'{pad}{head}{pred}{s.op}{body_txt} {{{note}')
            for r in s.regions:
                lines.append(dump(r.body, indent + 1))
            lines.append(f'{pad}}}')
        else:
            lines.append(f'{pad}{head}{pred}{s.op} {args}{body_txt}{note}'.rstrip())

    return '\n'.join(l for l in lines if l != '')
