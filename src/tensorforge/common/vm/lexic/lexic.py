# SPDX-FileCopyrightText: 2026 SeisSol Group
#
# SPDX-License-Identifier: MIT
from abc import ABC, abstractmethod
from typing import Dict, List

from tensorforge.common.basic_types import Datatype
from tensorforge.common.operation import Operation

#: The operations every C-like spelling writes with an operator.
INFIX = {
  Operation.ADD: '+', Operation.SUB: '-', Operation.MUL: '*',
  Operation.DIV: '/', Operation.XOR: '^',
  Operation.LT: '<', Operation.LE: '<=', Operation.GT: '>',
  Operation.GE: '>=', Operation.EQ: '==', Operation.NEQ: '!=',
}

#: The C++ standard library's mathematical functions, one name for every
#: floating-point type.  CUDA and HIP declare them for device code as well.
#: `fmin` and `fmax` are the IEEE minimum and maximum, which return the other
#: operand where one is a NaN.
STD_MATH = {
  Operation.ABS: 'std::fabs({0})',
  Operation.MIN: 'std::fmin({0}, {1})',
  Operation.MAX: 'std::fmax({0}, {1})',
  Operation.POW: 'std::pow({0}, {1})',
  Operation.GAMMA: 'std::tgamma({0})',
  **{op: f'std::{name}({{0}})' for op, name in (
    (Operation.ERF, 'erf'), (Operation.EXP, 'exp'), (Operation.LOG, 'log'),
    (Operation.EXPM1, 'expm1'), (Operation.LOG1P, 'log1p'),
    (Operation.SQRT, 'sqrt'), (Operation.CBRT, 'cbrt'),
    (Operation.SIN, 'sin'), (Operation.COS, 'cos'), (Operation.TAN, 'tan'),
    (Operation.ASIN, 'asin'), (Operation.ACOS, 'acos'),
    (Operation.ATAN, 'atan'), (Operation.SINH, 'sinh'),
    (Operation.COSH, 'cosh'), (Operation.TANH, 'tanh'),
    (Operation.ASINH, 'asinh'), (Operation.ACOSH, 'acosh'),
    (Operation.ATANH, 'atanh'))},
}

#: The types `Lexic.INTEGER_MATH` is asked for.
_INTEGERS = frozenset({Datatype.BOOL, Datatype.I8, Datatype.I16, Datatype.I32,
                       Datatype.I64, Datatype.U32, Datatype.SIZE})
_UNSIGNED = frozenset({Datatype.U32, Datatype.SIZE})

class Lexic(ABC):
  """How a statement the generator has decided on is written in one language.

  Spelling only: whether a target has an instruction, how wide it is or how
  far it reaches is `common.target.Target`'s question, and a method here is
  reached only once that was answered.
  """

  def __init__(self, underlying_hardware):
    self._underlying_hardware = underlying_hardware
    self.thread_idx_x = None
    self.thread_idx_y = None
    self.thread_idx_z = None
    self.block_dim_x = None
    self.block_dim_y = None
    self.block_dim_z = None
    self.block_idx_x = None
    self.block_idx_z = None
    self.grid_dim_x = None
    self.stream_type = None
    self.restrict_kw = None

  def storage_class(self, space) -> str:
    """How a declaration says where its object resides, where it has to.

    Empty for almost everything, and for two different reasons that are worth
    keeping apart.  Most spaces need no annotation on a declaration because the
    declaration's *form* already fixes them -- a kernel argument is a kernel
    argument.  `MemSpace.PARAM` is the one that does not: CUDA otherwise copies
    a by-value parameter into per-thread memory as soon as its address is taken
    or a runtime value indexes it, and `__grid_constant__` is how that copy is
    refused.  Backends whose kernel arguments already live in a broadcast space
    -- which is most of them -- need nothing and say so by returning nothing.

    A space and not a keyword the caller looks up, so that the one site asking
    the question asks it about residency rather than about a vendor.
    """
    return ''

  def module_constant(self, elem: str, name: str, values, align=None,
                      space=None) -> str:
    """Numbers the generator puts in the translation unit, at namespace
    scope, for the kernel to index at run time.

    The overflow route of `Options.pack_tables`: the kernel's arguments are
    4 kB on sm_86 and gfx942 and 2 kB on PVC, and a packing's column table
    that does not fit them has to live somewhere that is not the argument
    space.  Here, which costs no argument space, no shared memory and no
    interface -- nobody fills it, because the numbers are in the file.

    `constexpr` is the portable spelling and the one SYCL needs: a device
    kernel may read a namespace-scope object only where it is constant, and
    a lambda does not capture one.  CUDA and HIP say `__device__ const`
    instead, which is unconditional where `constexpr` wants a flag to have
    its address taken.

    `values` are integers, or literals already spelled
    (`Datatype.literal`) where `elem` is not an integer type -- the weights
    of a gathered product (`MultilinearInstruction._ell_plan`).

    `space` `constant` asks for CUDA's constant memory (`Options.
    tile_tables`, which only tcgen05's tile asks): elsewhere none is asked
    for, and the table is where it is as ever.
    """
    numbers = ', '.join(v if isinstance(v, str) else str(int(v))
                        for v in values)
    return f'constexpr {elem} {name}[{len(values)}] = {{{numbers}}};'

  def pointer_type(self, elem: str, space=None, readonly: bool = False,
                   restrict: bool = False, const: bool = False,
                   depth: int = 1, inner_const: bool = False) -> str:
    """How a pointer into `space` is spelled, for a declaration of one.

    Asked of the backend rather than assembled from `restrict_kw` at the call
    site, because on one of them the space and the restrict promise are not
    independently spellable: HIP puts the space in an attribute on the pointee
    and ships `SpacePtrRestrict` as the fused alias, so a caller concatenating
    two strings gets something that does not compile.  Both facts arrive here
    together and the backend decides.

    The default is the generic pointer, which is what every backend without
    address spaces in its type system wants.

    `readonly` is about the pointee and `const` about the pointer: a binding
    the pipelined form advances is `T *` and the ordinary one `T *const`, and
    both may point at something nothing writes.

    `depth` is the indirection.  Above one the space stops applying: an array
    of pointers in global memory holds pointers whose *pointee* is what the
    space describes, and the one being declared here only holds them.

    `space` is a `pir.MemSpace`, taken structurally so this module does not
    have to import the IR.

    `inner_const` is about the levels between: an array of pointers nothing
    writes is `T *const *`, and with `restrict` on top a promise the compiler
    can read the array through its scalar cache on (`restrict_batch_arrays`).
    """
    lhs = 'const ' if readonly else ''
    ptr = 'const' if const else ''
    qual = f' {self.restrict_kw}' if restrict and self.restrict_kw else ''
    stars = ('*const ' * (depth - 1) + '*') if inner_const else '*' * depth
    return f'{lhs}{elem} {stars}{ptr}{qual}'

  def kept_value(self, value: str, datatype) -> 'str | None':
    """`value`, of `datatype`, an entry of a wide access that is written back
    as it was read, where the compiler would otherwise leave it out and split
    the access around it; None where it does not, or does no harm by it."""
    return None

  def covering(self, address: str, datatype, width: int,
               ahead: int) -> 'str | None':
    """The `width` numbers of the access of 16 bytes that holds the one at
    `address`, or of the one `ahead` accesses behind it, read from global
    memory that the kernel does not write; None where the target has no such
    read."""
    return None

  def place_in_access(self, address: str, width: int) -> 'str | None':
    """How many numbers `address` lies behind the start of the access of
    `width` numbers that holds it (`covering`)."""
    return None

  def global_hint(self, name: str) -> 'str | None':
    """A statement that tells the compiler that the pointer `name` is one
    into global memory, where neither the pointer's type says so
    (`pointer_type`) nor the compiler finds out; None where there is none to
    give."""
    return None

  def shared_pointer_type(self, elem: str, restrict: bool = False) -> str:
    """The declarator for a window into the shared arena, without the name.

    Separate from `pointer_type` and not a call into it, because the two
    spell it differently -- `float*` here where `pointer_type` writes
    `float *` -- and a whitespace change here is a change to every snapshot on
    every backend for no reason anybody reading the diff could recover.

    What the hook buys is the question, not the answer: a target where a
    shared address is not a pointer can say so in one place rather than
    having four call sites format `{elem}*` at it.
    """
    tail = f' {self.restrict_kw}' if restrict and self.restrict_kw else ''
    return f'{elem}*{tail}'

  def shared_window_expr(self, arena: str, offset) -> str:
    """How a window `offset` elements into the shared arena is spelled.

    `&arena[offset]` wherever a shared address is a pointer, which is every
    backend but one.  Asked rather than formatted because the exception does
    not have pointers into that space at all: an ESIMD address is an offset,
    and taking the address of a subscript of one is neither meaningful nor
    ill-formed enough to be caught -- `&s0[i]` on a proxy is a diagnostic on
    a good day and a pointer to a temporary otherwise.
    """
    return f'&{arena}[{offset}]'

  def shared_window_retype(self, window: str, elem: str) -> str:
    """`window` as a window of `elem` at the same address.

    For a buffer of another element than the arena's -- the boolean a
    comparison writes.  A pointer cast wherever a window is a pointer.
    """
    return f'reinterpret_cast<{elem}*>({window})'

  def batch_source(self, name: str) -> str:
    """The array a pointer-based operand's elements are read through in the
    kernel body: the operand itself, wherever the body can dereference what
    the caller passed."""
    return name

  def coherent_entry(self, entry: str, elem: str):
    """`entry`, an element's pointer in a pointer table (`table[e]`), read
    through the coherent path instead of the read-only one, as a pointer to
    `elem`; None where the target has no such read (`Options.coherent_pointers`).
    """
    return None

  def sub_group_run(self, elem: str, count: int, address: str):
    """`count` reads of a sub-group's lanes at consecutive offsets of global
    memory from `address` as one block read, as `(type, expression)`: the
    vector each work-item gets, element `j` the one read `j` hands it
    (`pir.block_reads.plan_spmd_runs`).  None where there is no such read.
    """
    return None

  def sub_group_block2d(self, elem: str, rows: int, cols: int,
                        transpose: bool, base: str, width: int, height: int,
                        pitch: int, x: str, y: str):
    """A 2D block of `rows` x `cols` read by a sub-group of 16 from the
    surface at `base` (`width` and `pitch` bytes, `height` rows), at column
    `x` and row `y`, as `(type, expression)`: the column a work-item gets,
    or its row where the read transposes (`pir.block_reads.load_block2d`).
    None where there is no such read."""
    return None

  def sub_group_block2d_store(self, elem: str, rows: int, cols: int,
                              base: str, width: int, height: int, pitch: int,
                              x: str, y: str, value: str):
    """The write of such a block, `rows` x 16, as a statement: work-item
    `l` hands in column `x + l` of it, its elements in `value`
    (`pir.block_reads.store_block2d`).  None where there is no such
    write."""
    return None

  def element_block2d(self, elem: str, rows: int, base: str, pitch: int,
                      columns: int, x: str, y: str):
    """A 2D block of `rows` rows read from one element's own storage --
    its `columns` columns `pitch` bytes apart, a row each, from its pointer
    `base` -- at column `x` and row `y`, as `(type, expression)`
    (`Options.sycl_element_blocks`).  None where there is no such read."""
    return None

  def element_block2d_store(self, elem: str, rows: int, base: str,
                            pitch: int, columns: int, x: str, y: str,
                            value: str):
    """The write of such a block, as a statement.  None where there is no
    such write."""
    return None

  def element_prefetch2d(self, nbytes: int, base: str):
    """The `nbytes` of the element at `base` hinted to the cache by 2D
    block prefetches, as a statement (`tensorforge::elementPrefetch2d`).
    None where there is no such hint."""
    return None

  def sub_group_shift(self, variable, delta: int, down: bool = True):
    """`variable` of the lane `delta` lanes above this one (`down`) or below
    it, as an expression of the sub-group -- the rotation that puts a block
    of an element's last rows where the register image wants them
    (`element_blocks.overlap_shift`).  What the lanes past the edge get is
    unstated.  None where there is no such exchange."""
    return None

  def element_blocks_check(self, pitch: int, base: str):
    """Whether the element at `base`, its columns `pitch` bytes apart, has
    a surface 2D block messages can address, as an expression of the
    sub-group (`tensorforge::elementBlocks`).  None where there is no such
    check."""
    return None

  def block2d_load(self, elem: str, width: int, height: int,
                   transpose: bool, base: str, surface_width: int,
                   surface_height: int, pitch: int, x: str, y: str):
    """The same read under the explicit vector, as an expression: a block
    `width` elements wide and `height` rows high, in the order the message
    returns it.  None where there is no such read."""
    return None

  def get_slm_load(self, elem: str, width: int, address: str) -> str:
    """A vector read of shared memory, where that is its own instruction.

    None where a shared address is a pointer and the ordinary load spelling
    already covers it, so a caller tests rather than always substituting.
    """
    return None

  def get_slm_store(self, elem: str, width: int, address: str,
                    value: str) -> str:
    return None

  def get_spaced_load(self, elem: str, width: int, spacing: int,
                      address: str) -> str:
    """A vector read of elements `spacing` apart, the first at `address`, in
    global or in shared memory.  None where there is no such read."""
    return None

  @abstractmethod
  def get_launch_code(self, func_name, grid, block, stream, func_params):
    pass

  @abstractmethod
  def set_shmem_size(self, func_name, shmem):
    pass

  @abstractmethod
  def declare_shared_memory(self, name, precision, size=None):
    pass

  @abstractmethod
  def kernel_definition(self, file, kernel_bounds, base_name, params, precision=None,
                        total_shared_mem_size=None, global_symbols=None,
                        lanes=None, grf=None):
    """The kernel's head.  `grf` is the register file it asks for where the
    backend can (`Options.sycl_grf`): `'128'`, `'256'`, `'auto'`, or None
    for the backend's default."""

  @abstractmethod
  def sync_block(self):
    pass

  @abstractmethod
  def sync_simd(self):
    pass

  def pin_fence(self):
    """`(statement, converged)`: what keeps the compiler to the body's order
    of its loads (`Options.pin_loads`), and whether it needs every lane of the
    warp to arrive -- or None where the backend has no such statement."""
    return None

  def opaque_zero(self, value: str):
    """A zero the compiler cannot see through, of `value` -- an index every
    lane of the warp holds alike -- or None where the backend has none.

    What anchors an address to the loop iteration that forms it: added in,
    it makes the address the iteration's own, which the compiler cannot
    take out of the loop and hold across it (the multi-element layout's
    lanes form, `element_group.lane_anchors`)."""
    return None

  def chained_zero(self, value: str):
    """A zero the compiler cannot see through, formed after `value` -- a
    lane's value it reads -- or None where the backend needs none: an
    anchor that orders the reads formed of it after the arithmetic that
    makes `value` (the multi-element layout's lanes form,
    `compute.multi_element`)."""
    return None

  def opaque_value(self, value: str):
    """`value` as the compiler cannot see it come from: what keeps the
    arithmetic that makes it where it stands, ahead of a guarded use the
    compiler would otherwise sink all of it behind -- or None where the
    backend needs none (the multi-element layout's lanes form,
    `compute.multi_element`)."""
    return None

  def loop_body_fence(self) -> str:
    """A statement for the head of a loop body that loads cannot be hoisted
    across, or empty where the backend's compiler needs none.

    For the batch loop without a mask.  With one, the body sits under
    `if (allowed)`, and a load there runs only conditionally, so LICM may not
    speculate it into the preheader.  Without one the body runs every
    iteration and LICM is free to -- and it takes loads that are invariant by
    design, the operators staged into shared memory once per block, and holds
    them in registers across the whole loop.
    """
    return ''

  def first_lane(self, value: str, lanes: int, ctype: str = None) -> str:
    """`value`, which every lane of `lanes` consecutive ones holds alike, as
    the first lane's: what tells the compiler so.  Reached only where the
    target can say it (`Target.reads_first_lane`).  `ctype` names the type
    where the spelling of `value` has none of its own."""
    raise NotImplementedError(
        f'{type(self).__name__} has no spelling for a value uniform across '
        f'the wave')

  def pick(self, index: str, values) -> str:
    """The value of multiplication `index` out of `values`, one for each
    multiplication of a wave and each held as the wave's (`first_lane`): what
    a lane of that multiplication takes.  Reached only where the target can
    say the first lane (`Target.reads_first_lane`)."""
    raise NotImplementedError(
        f'{type(self).__name__} has no spelling for a value picked per '
        f'multiplication of the wave')

  def handoff_fence(self):
    """What keeps one lane's store ahead of another lane's load, where the
    rendezvous itself is spelled as nothing -- or None where it is not.

    A barrier that costs nothing because the lanes are in lockstep is still no
    barrier to the compiler, which sees the one program every lane runs.  A
    cell one lane stores and its neighbor loads is, seen so, a store and a
    load of two addresses that differ by a constant: never the same, so the
    load may go ahead of the store, and the neighbor finds what was there
    before.  A value one lane stores for all of them is a store under a
    condition and then a load: it may be forwarded where the store ran and
    loaded ahead of it for the rest.  So every such barrier writes this
    (`engines._meeting`).  Where `sync_simd` already is an instruction
    (`__syncwarp`, a sub-group barrier), it orders memory as well, and nothing
    more is needed.
    """
    return None

  def reread_fence(self, num_threads=None, hw=None):
    """What keeps the compiler from handing on a value the body has read
    before, where it reads it again on purpose (`Emitter._keep_reread`) -- or
    None where the backend writes none.

    `num_threads` is how many lanes a multiplication is spread over, where
    all of them are here together, and None where a condition may keep some
    of them away: a rendezvous is no choice then."""
    return None

  def sync_mult(self, num_threads: int, hw):
    """Rendezvous exactly the ``num_threads`` threads of one multiplication.

    Only reached where the multiplication is *wider* than a wave -- narrower
    than that and `SyncThreads` asks for `sync_simd` directly, because the
    threads are in lockstep anyway.  So the default is the honest one: a whole
    block, which over-synchronizes but never deadlocks, and which is exact
    where the target has no narrower rendezvous (`Target.sync_mult`), because
    the policy then puts one multiplication in a block.

    The opportunity a vendor can take here is a sub-block rendezvous, which
    lets several wide multiplications share a block:

    * NVIDIA, `bar.sync id, count` -- meets exactly `count` threads at named
      barrier `id`.
    * AMD from gfx12.5, `s_barrier_signal` / `s_barrier_wait` on barrier
      objects 1..16, whose expected count is in waves and which a wave has to
      have joined (`named_barrier_prologue`).
    * Intel under ESIMD, `named_barrier_signal` / `named_barrier_wait`, whose
      counts are in sub-groups.

    The catch is the same on all three: every multiplication in the block
    needs an `id` of its own, so it holds only while `mults_per_block` stays
    under the number of barrier resources.  Two multiplications sharing an
    `id` rendezvous with each other, which is a deadlock the moment they run
    the body a different number of times.
    """
    return self.sync_block()

  def named_barrier_prologue(self, num_threads: int, mults: int, hw):
    """What a kernel has to open with before `sync_mult` may meet one of
    its `mults` multiplications of `num_threads` -- statements, or none.

    None by default, and on CUDA too: `bar.sync` names its barrier by
    number and counts its threads at the instruction, so nothing has to be
    set up ahead of the first use.  The AMD objects keep their count and
    their members as state, and a wave can wait on an object only once it
    has joined it (`HipLexic.named_barrier_prologue`).
    """
    return ()

  def exchange_xor(self, variable, mask):
    """`variable` as held by the lane whose index differs from this one's in
    the bits of `mask` -- one step of a butterfly -- or None where the target
    has an all-reduce of its own to call instead (`reduction`)."""
    return None

  def gather(self, variable, lane, block):
    """`variable` as held by lane `lane` of every `block` consecutive lanes,
    `lane` a value of each lane's own -- where `broadcast` hands one lane's
    to all of them.  None where the target has no such read; a gathered
    product (`MultilinearInstruction._ell_plan`) then reads its operand from
    memory or not at all."""
    return None

  @abstractmethod
  def kernel_range_object(self, name, values):
    pass

  @abstractmethod
  def get_stream_via_pointer(self, file, stream_name, pointer_name):
    pass

  @abstractmethod
  def get_headers(self):
    pass

  #: The functions this spelling calls, by the operation they compute: a
  #: template over the operands `{0}` and `{1}`, the suffix `{f}` the C math
  #: library gives a `float` function (`f`, and nothing for any other type),
  #: and the type `{t}`.  What has neither an entry nor an operator is refused
  #: (`get_operation`), and not substituted: a function that exists under one
  #: library's name and not another's is a numerics question, not a spelling.
  MATH: Dict[Operation, str] = {}
  #: Where an integer takes another function than a floating-point number.
  #: `fmin`, `fmax` and `fabs` take an integer converted to `double`, which a
  #: 64-bit one does not survive.
  INTEGER_MATH: Dict[Operation, str] = {}

  def get_operation(self, op: Operation, fptype, value1, value2):
    """`op` over `value1` and `value2` as an expression in `fptype`.

    `value2` is `''` for a unary operation.  The operators are the same in
    every C-like spelling and are written here once; the functions differ by
    library and come from `MATH`, or from `INTEGER_MATH` for an integer.
    """
    if op == Operation.COPY:
      return value1
    if op == Operation.NEG:
      return f'(-{value1})'
    if op == Operation.RCP:
      return f'(1 / {value1})'
    if op == Operation.ABS and fptype in _UNSIGNED:
      # Its own absolute value, where `abs` is ambiguous between the
      # overloads for the signed types.
      return value1
    template = None
    if fptype in _INTEGERS:
      template = self.INTEGER_MATH.get(op)
    if template is None:
      template = self.MATH.get(op)
    if template is not None:
      return template.format(value1, value2,
                             f='f' if fptype == Datatype.F32 else '',
                             t=fptype)
    if op in INFIX:
      return f'({value1} {INFIX[op]} {value2})'
    boolean = fptype == Datatype.BOOL
    if op == Operation.NOT:
      return f'(!{value1})' if boolean else f'(~{value1})'
    if op == Operation.AND:
      return f'({value1} {"&&" if boolean else "&"} {value2})'
    if op == Operation.OR:
      return f'({value1} {"||" if boolean else "|"} {value2})'
    raise NotImplementedError(f'{op}')

  def fused_fma(self, a, b, c):
    """`a * b + c` as the one operation it is, a call the compiler does not
    reassociate, or None where the infix form keeps its place.

    Where the compiler may reassociate floating-point arithmetic -- icpx's
    default model is fast -- a chain of infix FMAs into one accumulator is
    an addition it reorders: on PVC the lanes form's accumulator chains were
    sunk behind every read of the operators' numbers, which IGC then held
    and spilled (13.5 kB on the o6 volume in F32), where the calls keep
    each FMA after its read and spill nothing.  Asked for by the op
    (`fused`), not taken for every FMA: the other kernels' text stays
    theirs."""
    return None

  def vector_fma(self, a, b, c):
    """`a * b + c` over the target's vector type, spelled as a call, or
    None where the infix form already says everything.

    It does for scalars everywhere and for GNU vectors, which contract it.
    A target whose vector type has no fused operation of its own -- CUDA's
    structs, whose paired FMA needs an intrinsic -- names its function here.
    """
    return None

  def reduction(self, variable, optype, fptype, block, subblock=1):
    """An all-reduce of `variable` across `block` lanes, in groups of
    `subblock`.

    Declared here so a backend that has no answer says so.  `CudaLexic`
    implements it and `HipLexic` inherits that; a backend without it would
    meet a cross-lane reduction as an `AttributeError` --- a missing attribute
    reads as a typo, and this is a missing feature.

    Not implemented for SYCL because the signature is the open question, not
    the body.  `sycl::reduce_over_group` takes a whole group and has no
    `subblock`, so it answers only for `subblock == 1` and
    `block == sub_group_size`; anything else is a hand-built exchange over
    `permute_group_by_xor`.  Under ESIMD the model is different again --- the
    vector is explicit and the reduction is an operation on `simd<T, N>`
    rather than a cross-lane construct.  Committing to a spelling before that
    is decided would fix the wrong shape in place.
    """
    raise NotImplementedError(
        f'{type(self).__name__} has no cross-lane reduction; see '
        f'Lexic.reduction')

  # --- global accesses ------------------------------------------------------
  # `datatype` is keyword-only and has no default, so a call site cannot omit
  # it and a positional `nontemporal` cannot land in it.  The hint is spelled
  # by an overload set on at least one target, which makes the type part of
  # the question rather than decoration on it: what an unanswered type buys is
  # not a plainer access but a kernel that does not compile.  So `nontemporal`
  # is passed only where `Target.nontemporal` agreed for the type.

  #: Whether an access with a cache hint is an inline asm to the compiler,
  #: its address an operand: no offset goes into the instruction then that the
  #: text does not put last (`pir.emit.Emitter._plan_addresses`).
  HINTED_ACCESS_IS_ASM = False

  def glb_store(self, lhs, rhs, *, datatype, length=1, nontemporal=False):
    return f'{lhs} = {rhs};'

  def glb_load(self, rhs, *, datatype, length=1, nontemporal=False):
    return f'{rhs}'

  # --- buffer resources -----------------------------------------------------
  # AMD's buffer instructions (`pir.buffers`): a resource's type, the resource
  # over a buffer of `nbytes` bytes, and the accesses through one, `length`
  # elements of `datatype` at an element index.  A predicate is `keep`, which
  # the access takes into its offset rather than into a select or a branch;
  # `nontemporal` asks the caches for what `glb_load` and `glb_store` ask
  # them for under it, and an `atomic` store adds to what memory holds.
  # None where the target has no such instructions, which is where
  # `Target.buffer_resources` keeps the pass from asking.

  def buffer_resource_type(self):
    return None

  def buffer_resource(self, base, nbytes):
    return None

  def buffer_load(self, resource, index, *, datatype, length=1, keep=None,
                  nontemporal=False):
    return None

  def buffer_store(self, resource, index, value, *, datatype, length=1,
                   keep=None, nontemporal=False, atomic=False):
    return None

  def buffer_load_lds(self, resource, index, lds, *, datatype):
    """The LDS-DMA through `resource` (`pir.buffers`, the LDS form): element
    `index` of it, a lane, into the LDS at `lds` -- one base a wave, lane
    t's element t places past it."""
    return None

  # --- tensor copies --------------------------------------------------------
  # gfx1250's tensor data mover (`pir.tensors`): a descriptor's type, the
  # descriptor of a tile of `rows` rows of `cols` elements of `datatype`, its
  # rows `pitch` elements apart in global memory, from `src` there to `dst`
  # in the LDS (both addresses), and the copy through one.  None where the
  # target has no such copy, which is where `Target.tensor_copies` keeps the
  # producer from making one.

  def tensor_descriptor_type(self):
    return None

  def tensor_descriptor(self, dst, src, rows, cols, pitch, *, datatype):
    return None

  def tensor_load(self, descriptor):
    return None

  # --- matrix descriptors ---------------------------------------------------
  # NVIDIA's shared-memory matrix descriptor (`Op.MATRIX_DESC`), what wgmma
  # reads an operand through: its type, and the descriptor of the operand at
  # `address` whose every other field `layout` holds
  # (`engines.matrix_descriptor_bits`).  None where the target has no such
  # operands.

  def matrix_descriptor_type(self):
    return None

  def matrix_descriptor(self, address, layout):
    return None

  def tmem_address_type(self):
    """What a buffer of tensor memory is held as, its address (`MemSpace.
    TMEM`); None where the target has none."""
    return None

  # --- atomic accumulation --------------------------------------------------
  # Declared here so that every backend answers through one interface, the one
  # the single call site uses.  Declared per backend, the interfaces drift
  # apart, and a target whose override takes other arguments, or that has
  # none, reaches this path with a TypeError or an AttributeError.
  #
  # `ctx` is a parameter and not a field because the lexic is constructed with
  # the vendor alone (`Target` passes `hw.vendor`), while the spelling turns
  # on the architecture: which builtin names the instruction.

  def atomic_store(self, ctx, access, variable, op, datatype, length=1):
    """One atomic update, as a statement.

    Only reached when `Target.native_atomic` agreed, so a backend overriding
    this does not have to answer for the cases that one turns away.
    """
    raise NotImplementedError(
        f'{type(self).__name__} has no atomic store; see Lexic.atomic_store')

  # --- one result for all the elements of a launch ------------------------
  # Behind the batch loop, where every lane of the block comes by
  # (`backend.instructions.compute.batch_reduction`).

  def launch_reduction_headers(self) -> List[str]:
    """The headers the three below take beside `get_headers`."""
    return []

  def wave_reduction(self, value, op, datatype):
    """`op` over what the lanes of a wave hold, on each of them.  A lane of a
    wave that is not whole may keep its own (`wave_leader`)."""
    raise NotImplementedError(
        f'{type(self).__name__} has no result for all the elements of a '
        f'launch; see Lexic.wave_reduction')

  def wave_leader(self):
    """Whether this lane is one of those that take what `wave_reduction` gave
    them to memory: one for each number that it made."""
    raise NotImplementedError(
        f'{type(self).__name__} has no result for all the elements of a '
        f'launch; see Lexic.wave_leader')

  def atomic_update(self, ctx, access, variable, op, datatype):
    """`access = op(access, variable)` in global memory as a statement,
    whoever else is at it.  An instruction or a loop: unlike `atomic_store`
    it is no question of speed, but the one way to the number."""
    raise NotImplementedError(
        f'{type(self).__name__} has no result for all the elements of a '
        f'launch; see Lexic.atomic_update')

  # --- asynchronous global -> shared copies --------------------------------
  # A backend without a hardware path returns None; the caller then emits a
  # synchronous fallback, so correctness never depends on these being present.
  # All three are *per thread*: every lane copies `nbytes` bytes, one of
  # `Target.copy_async_sizes`.

  def copy_async(self, dst, src, nbytes, zfill: int = 0, engine=None,
                 valid=None):
    """`zfill` trailing bytes are written as zero instead of copied.

    The hardware reads `nbytes - zfill` from `src` and fills the rest, so a run
    that does not end on a whole access is still moved by one and the source is
    never read past its end.  A backend without such an operand returns None
    for a non-zero `zfill`, and the caller narrows rather than silently copying
    whatever follows the source.

    `valid`, the spelling of a condition, makes it a copy that fills
    (`Stmt.copy_valid`): where the condition fails it reads nothing and
    writes all `nbytes` as zero.  None again where the backend has no such
    operand.

    `engine` is the transfer engine the copy goes through (`pir.engines.
    copy_engine`), where a backend spells more than one: AMD's LDS-DMA and
    gfx1250's copy into the LDS are two instructions.
    """
    return None

  def commit_async(self):
    return None

  def wait_async(self, prior):
    """Wait until at most `prior` issued copies are still in flight."""
    return None

  def wait_async_regs(self, prior):
    """Same, for global -> register loads.

    Separate from `wait_async` because the two are not the same counter
    everywhere: AMD tracks both in `vmcnt`, while NVIDIA scoreboards register
    loads in hardware and needs no instruction at all (hence None).
    """
    return None

  # --- data prefetch --------------------------------------------------------
  # A hint and nothing else: it moves no value, releases no token, and the
  # emitter drops it on a target that has none (`Target.prefetch`).

  def prefetch_runs(self, addresses, byte_counts, level='l2'):
    """Several hints as one statement, or None where each is its own.

    `addresses[i]` is a pointer expression and `byte_counts[i]` how far past
    it the hint reaches.  Only a target whose one instruction can name
    several addresses answers.
    """
    return None

  def prefetch(self, address, *, datatype, elems=1, level='l2'):
    """One prefetch, as a statement.  `address` is a pointer expression.

    `level` is `'l1'` or `'l2'`, and it is a request rather than an
    instruction: a target with one prefetch for both honors neither, and
    says so here instead of pretending the distinction survived.  `elems` is
    likewise honored only where the instruction takes a count.

    Only reached when `Target.prefetch` agreed, so an implementation does not
    have to answer for the targets that one turns away.
    """
    return None
