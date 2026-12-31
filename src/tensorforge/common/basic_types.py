# SPDX-FileCopyrightText: 2026 SeisSol Group
#
# SPDX-License-Identifier: MIT
import dataclasses
import enum
import math


class DataFlowDirection(enum.Enum):
  SOURCE = 0
  SINK = 1
  SOURCESINK = 2

class Residence(enum.Enum):
  """Where an operand's data is while the kernel runs.

  Not the same question as `Addressing`, which says how an address is
  formed from a parameter: `MEMORY` leaves every addressing open, while
  `ARGUMENT` and `CODE` each admit one thing and it is not an address.

  `CODE` is the one that changes what a generator has to do. There is no
  parameter and no address, so the numbers themselves are what the kernel
  reads, and they are only available because the description carries them.

  `MODULE` is a copy the generator made of an operand the description
  carries the numbers of, in the order one reader wants them
  (`Options.mma_operator_copies`): a table the generated file defines, read
  through an address into it, and no parameter -- the caller never sees it.
  """
  MEMORY = 0
  ARGUMENT = 1
  CODE = 2
  MODULE = 3

  def __str__(self):
    return self.name.lower()

  @classmethod
  def str2residence(cls, string):
    known = {str(residence): residence for residence in cls}
    if string not in known:
      raise ValueError(
        f'residence must be one of {", ".join(sorted(known))}; '
        f'given: {string}')
    return known[string]


class Addressing(enum.Enum):
  """How an element of the batch reaches an operand's data.

  A kind, with the parameters of its address at their defaults.  Where they
  are not -- a stride of its own, an offset, a slot -- the operand's
  addressing is an `ElementAddressing` of the kind instead (`strided`,
  `indexed`, `indexed_pointer`, `pointer_based`), which never compares equal
  to a bare member: see there for why.

  `INDEXED` reaches element `n` of the launch at `base + index[n] * stride +
  offset`, and `INDEXED_POINTER` at `vars[index[n] * slots + slot] + offset`:
  both through the launch's one index list (`GeneralLexicon.ELEMENT_INDICES`),
  shared by every operand addressed through it and as long as the launch has
  elements.  An input may name a cell twice and in any order.  An output
  written through two entries that name one cell is undefined -- two elements
  write the same memory at once, and an accumulation adds up neither sum
  completely -- which the generator cannot see and does not check.

  `SELECTED` is `family + which * apart + offset`, `which` a number of the
  element's own: one member of a family of tensors, the matrix for the side of
  its neighbor that an element's face lies on.  The tensor says where the
  family and the number are (`Tensor.selection`).  No caller states the kind:
  he gives the axis along which the members lie the number for an index
  (`SubTensor.selectors`).
  """
  NONE = 0
  STRIDED = 1
  PTR_BASED = 2
  SCALAR = 3
  INDEXED = 4
  INDEXED_POINTER = 5
  SELECTED = 6

  @classmethod
  def addr2ptr_type(cls, addr_type):
    map = {Addressing.NONE: '*',
           Addressing.STRIDED: '*',
           Addressing.PTR_BASED: '**',
           Addressing.SCALAR: '',
           Addressing.INDEXED: '*',
           Addressing.INDEXED_POINTER: '**',
           Addressing.SELECTED: '*'}
    return map[addr_type.kind]

  @classmethod
  def addr2str(cls, addr):
    map = {Addressing.NONE: 'none',
           Addressing.STRIDED: 'strided',
           Addressing.PTR_BASED: 'pointer_based',
           Addressing.SCALAR: 'scalar',
           Addressing.INDEXED: 'indexed',
           Addressing.INDEXED_POINTER: 'indexed_pointer',
           Addressing.SELECTED: 'selected'}
    return map[addr]

  def __str__(self):
    return self.addr2str(self)

  def to_pointer(self):
    return self.addr2ptr_type(self)

  @property
  def kind(self) -> 'Addressing':
    """The member itself: what an `ElementAddressing` is a kind of.  One
    question to ask of either form, where comparing a parameterized one with
    a bare member would answer no."""
    return self

  def per_element(self) -> bool:
    """Whether every element of the batch has data of its own: the kinds
    that take the element index.  `NONE` is the batch's, `SCALAR` a value."""
    return self in (Addressing.STRIDED, Addressing.PTR_BASED,
                    Addressing.INDEXED, Addressing.INDEXED_POINTER,
                    Addressing.SELECTED)

  def indexed(self) -> bool:
    """Whether an element is reached through the launch's index list."""
    return self in (Addressing.INDEXED, Addressing.INDEXED_POINTER)

  def by_pointer(self) -> bool:
    """Whether an element's data lies where a pointer of its own says, which
    may say that there is none."""
    return self in (Addressing.PTR_BASED, Addressing.INDEXED_POINTER)

  def one_pointer(self) -> bool:
    """Whether one pointer reaches the data of every element, each at its
    place behind it.  The launcher adds the operand's extra offset to that
    one (`KernelParam.offset`); an array of pointers holds one for each
    element, and the kernel adds the offset to the one it has read."""
    return self in (Addressing.STRIDED, Addressing.INDEXED)

  def follows_pointer(self) -> bool:
    """Whether computing an element's address reads memory the element
    names: its pointer (`PTR_BASED`), its entry of the index list
    (`INDEXED`), both (`INDEXED_POINTER`), or the number that says which
    member of a family is its own (`SELECTED`)."""
    return self in (Addressing.PTR_BASED, Addressing.INDEXED,
                    Addressing.INDEXED_POINTER, Addressing.SELECTED)


class _Runtime(enum.Enum):
  """The value of an address parameter the kernel is handed when it runs.

  An enum member and not a string or a bare object, so that it stays itself
  through `copy.deepcopy` -- the tuner copies a description and then asks
  `is RUNTIME` of the copy -- and so that a misspelling is an error rather
  than another value.
  """
  RUNTIME = 'runtime'

  def __str__(self):
    return self.value

  def __repr__(self):
    return 'RUNTIME'


#: An address parameter that is a kernel argument rather than a number: the
#: launcher takes it beside the operand (`<operand>_stride`, `<operand>_slot`),
#: as it takes `<operand>_extraOffset`.
RUNTIME = _Runtime.RUNTIME


def _address_number(value, what: str, minimum: int, runtime: bool):
  """`value` as a plain int of at least `minimum`, or `RUNTIME` where that is
  admitted."""
  if value is RUNTIME:
    if not runtime:
      raise ValueError(f'{what} has to be a number; it is not bound at run '
                       f'time')
    return value
  if isinstance(value, bool) or not hasattr(value, '__index__'):
    raise ValueError(f'{what} has to be an integer'
                     f'{" or RUNTIME" if runtime else ""}, got {value!r}')
  value = int(value)
  if value < minimum:
    raise ValueError(f'{what} has to be at least {minimum}, got {value}')
  return value


@dataclasses.dataclass(frozen=True)
class ElementAddressing:
  """An addressing kind with the parameters its address takes.

  * `stride` (`STRIDED`, `INDEXED`): elements from one element's data to the
    next one's.  `None` is the stored size of one element
    (`Tensor.storage_volume`), which is what the bare kind means; a number is
    anything else -- a member of a struct is a struct apart.  `RUNTIME` makes
    it a kernel argument.
  * `offset` (every kind that reaches an element): elements from where the
    address points to the data, known when the kernel is generated -- a
    member's place in its struct.  What is only known at run time is the
    `extraOffset` every such operand already takes, and it adds to this.
  * `slots`, `slot` (`INDEXED_POINTER`): how many pointers an entry of the
    index list holds -- one per face of a cell, say -- and which of them the
    operand is.  `slot` may be `RUNTIME`.

  Equal to another with the same kind and parameters, and never to a bare
  `Addressing` member.  That is deliberate.  A site comparing an operand's
  addressing with `Addressing.STRIDED` does so to assume the default stride,
  and a strided operand with a stride of its own is exactly the one it must
  not match: falling through to what it does with a kind it does not know
  refuses, where matching would address another element's data.  A site that
  understands the parameters asks `kind` and reads them.

  Made by `strided`, `indexed`, `indexed_pointer`, `pointer_based` and, for
  a member of a family (`Tensor.selection`), `selected`, which hand back the
  bare kind where every parameter is its default -- so that a description
  stating the defaults is the one that states nothing, down to the byte.

  The alignment a tensor promises (`Tensor.alignment`) is a promise about
  every element's address; a stride or an offset has to keep it, and where
  they are numbers `Symbol.linear_align_bytes` holds them to it.
  """

  kind: Addressing
  stride: object = None
  offset: int = 0
  slots: int = 1
  slot: object = 0

  def __post_init__(self):
    kind = self.kind
    if not isinstance(kind, Addressing) or not kind.per_element():
      raise ValueError(
          f'{kind} takes no address parameters: only the kinds that reach an '
          f'element of the batch do (strided, pointer_based, indexed, '
          f'indexed_pointer, selected)')
    stride = self.stride
    if stride is not None:
      if kind not in (Addressing.STRIDED, Addressing.INDEXED):
        raise ValueError(
            f'a stride means nothing to {kind}: an element is reached through '
            f'a pointer of its own, not at a distance from the last one')
      stride = _address_number(stride, 'the stride', 1, runtime=True)
    offset = _address_number(self.offset, 'the offset', 0, runtime=False)
    slots = _address_number(self.slots, 'the number of slots', 1,
                            runtime=False)
    slot = _address_number(self.slot, 'the slot', 0, runtime=True)
    if kind is not Addressing.INDEXED_POINTER and (slots != 1 or slot != 0):
      raise ValueError(
          f'slots mean nothing to {kind}: only indexed_pointer reaches an '
          f'element through one of several pointers')
    if slot is not RUNTIME and slot >= slots:
      raise ValueError(f'slot {slot} of {slots}: an entry holds {slots} '
                       f'pointer{"s" if slots != 1 else ""}, numbered from 0')
    for name, value in (('stride', stride), ('offset', offset),
                        ('slots', slots), ('slot', slot)):
      object.__setattr__(self, name, value)

  def __str__(self):
    parts = []
    if self.stride is not None:
      parts.append(f'stride={self.stride}')
    if self.offset:
      parts.append(f'offset={self.offset}')
    if self.slots != 1:
      parts.append(f'slots={self.slots}')
    if self.slot != 0:
      parts.append(f'slot={self.slot}')
    return f'{self.kind}({", ".join(parts)})' if parts else str(self.kind)

  def is_default(self) -> bool:
    """Whether every parameter is what the bare kind means."""
    return (self.stride is None and self.offset == 0 and self.slots == 1
            and self.slot == 0)

  def normalized(self):
    """The bare kind where the parameters are its defaults, else this."""
    return self.kind if self.is_default() else self

  def runtime(self, parameter: str) -> bool:
    """Whether `parameter` (`'stride'` or `'slot'`) is a kernel argument."""
    return getattr(self, parameter) is RUNTIME

  def to_pointer(self):
    return self.kind.to_pointer()

  def per_element(self) -> bool:
    return True

  def indexed(self) -> bool:
    return self.kind.indexed()

  def one_pointer(self) -> bool:
    return self.kind.one_pointer()

  def follows_pointer(self) -> bool:
    return self.kind.follows_pointer()


def strided(stride=None, offset=0):
  """`STRIDED` with a stride and an offset of its own; the bare kind where
  both are the defaults."""
  return ElementAddressing(Addressing.STRIDED, stride=stride,
                           offset=offset).normalized()


def indexed(stride=None, offset=0):
  """`INDEXED` with a stride and an offset of its own; the bare kind where
  both are the defaults."""
  return ElementAddressing(Addressing.INDEXED, stride=stride,
                           offset=offset).normalized()


def indexed_pointer(slots=1, slot=0, offset=0):
  """`INDEXED_POINTER` over `slots` pointers an entry, the `slot`-th of them;
  the bare kind where every parameter is the default."""
  return ElementAddressing(Addressing.INDEXED_POINTER, slots=slots, slot=slot,
                           offset=offset).normalized()


def selected(offset=0):
  """`SELECTED` with the first member at `offset` in the family's storage;
  the bare kind where it is 0."""
  return ElementAddressing(Addressing.SELECTED, offset=offset).normalized()


def pointer_based(offset=0):
  """`PTR_BASED` with an offset into what each pointer points at; the bare
  kind where it is 0."""
  return ElementAddressing(Addressing.PTR_BASED, offset=offset).normalized()


def parse_addressing(text: str):
  """The addressing `str()` spells as `text`: a kind's name (`strided`), or a
  kind with its parameters (`indexed(stride=runtime, offset=4)`) -- what the
  kernel's metadata line and a descriptor dump carry, read back."""
  import re
  found = re.fullmatch(r'\s*(\w+)\s*(?:\((.*)\))?\s*', text)
  kinds = {str(kind): kind for kind in Addressing}
  if found is None or found.group(1) not in kinds:
    raise ValueError(f'no addressing is spelled {text!r}')
  kind = kinds[found.group(1)]
  if not found.group(2):
    return kind
  params = {}
  for part in found.group(2).split(','):
    key, _, value = part.partition('=')
    value = value.strip()
    params[key.strip()] = RUNTIME if value == str(RUNTIME) else int(value)
  return ElementAddressing(kind, **params).normalized()


def element_addressing(addressing) -> 'ElementAddressing':
  """The parameters of `addressing`, defaults filled in, for either form; None
  for a kind that reaches no element of the batch (`NONE`, `SCALAR`)."""
  if isinstance(addressing, ElementAddressing):
    return addressing
  if isinstance(addressing, Addressing) and addressing.per_element():
    return ElementAddressing(addressing)
  return None

def _nonfinite(value: float):
  """C++ spelling for the values Python prints without a numeric literal.

  `INFINITY` and `NAN` are `<cmath>` macros, usable in device code on every
  backend the lexics target, and `INFINITY` converts exactly to double, so one
  spelling serves both float and double.
  """
  if math.isnan(value):
    return 'NAN'
  if math.isinf(value):
    return '-INFINITY' if value < 0 else 'INFINITY'
  return None


class Datatype(enum.Enum):
  F32 = 0
  F64 = 1
  F16 = 2
  BF16 = 3
  F128 = 4
  BOOL = 10
  I8 = 20
  I16 = 21
  I32 = 22
  I64 = 23
  # Unsigned, and only where a vendor signature demands it.  An `I32` does not
  # bind to a `uint32_t &`, so the kernel does not compile -- which is the only
  # reason this member exists.  Nothing in the generator computes with it.
  U32 = 32
  # What the interface counts, offsets and indexes in.  A role and not a
  # width, which is why it is not `U64`: `numElements` and the extra offsets
  # are `size_t` in the signature, and anything compared against the one or
  # added to the other has to be the same type or the comparison is a
  # sign-compare warning in every generated kernel.  Whether that is 64 bits
  # is the platform's answer, and spelling it `size_t` is how it stays the
  # platform's rather than being asserted here.
  SIZE = 34
  # The 19-bit E8M10 the matrix units multiply: 1 sign, 8 exponent, 10
  # mantissa, stored in 32 bits.  A storage type and not an arithmetic one --
  # nothing here computes with it, values are *converted into* it and handed
  # to an instruction.
  #
  # It earns a member because spelling it `F32` is a lie no front end catches.
  # `simd<float, 128>` and `simd<tf32, 128>` are both well-formed and both
  # accepted by `xmx::dpas`; only one is the instruction's operand, and the
  # difference is 13 mantissa bits computed on silently.
  TF32 = 33

  def size(self):
    if self == self.F32:
      return 4
    elif self == self.F64:
      return 8
    elif self == self.F128:
      return 16
    elif self == self.F16:
      return 2
    elif self == self.BF16:
      return 2
    elif self == self.BOOL:
      return 1 # ?
    elif self == self.I32:
      return 4
    elif self == self.U32:
      return 4
    elif self == self.TF32:
      return 4
    elif self == self.I8:
      return 1
    elif self == self.I16:
      return 2
    elif self == self.I64:
      return 8
    elif self == self.SIZE:
      # The only place this has to commit to a width, and it commits to the
      # one every target TF generates for actually has.
      return 8

  def __str__(self):
    return self.as_str(self)

  def literal(self, value):
    if self in (Datatype.F32, Datatype.F64, Datatype.F16, Datatype.BF16,
                Datatype.F128):
      spelling = _nonfinite(float(value))
      if spelling is not None:
        # `f'{float("inf"):.16}f'` is `inff`, which is not C++.  It only ever
        # showed up once an operator's *neutral element* reached here --
        # `MinOperator.neutral()` is `math.inf` -- so nothing caught it while
        # literals came from user data.
        if self == self.F16:
          return f'static_cast<__half>({spelling})'
        if self == self.BF16:
          return f'static_cast<__bfloat16>({spelling})'
        return spelling
    if self == self.F32:
      return f'{float(value):.16}f'
    elif self == self.F64:
      # Seventeen significant digits where sixteen do not read back as the
      # same double, which is a quarter of all doubles -- the numbers of an
      # inlined operator among them.  A float has seven to spare in its
      # sixteen, and its literal is rounded again to its own width.
      text = f'{float(value):.16}'
      return text if float(text) == float(value) else f'{float(value):.17}'
    elif self == self.F16:
      return f'static_cast<__half>({float(value):.16})'
    elif self == self.BF16:
      return f'static_cast<__bfloat16>({float(value):.16})'
    elif self == self.F128:
      return f'{float(value):.32}q'
    elif self == self.BOOL:
      return 'true' if value else 'false'
    elif self == self.I8:
      return f'{int(value)}_i8'
    elif self == self.I16:
      return f'{int(value)}_i16'
    elif self == self.I32:
      return f'{int(value)}_i32'
    elif self == self.U32:
      return f'{int(value)}u'
    elif self == self.TF32:
      # Through a float: the type is a storage format, and every platform's
      # spelling of it converts from one.  There is no TF32 literal syntax to
      # write instead.
      return f'tensorforge::tf32({float(value):.16}f)'
    elif self == self.I64:
      return f'{int(value)}_i64'
    elif self == self.SIZE:
      return f'{int(value)}u'

  @classmethod
  def as_str(cls, fp):
    return _SPELLING[fp]

  def ctype(self):
    return self.as_str(self)

  @classmethod
  def str2enum(cls, as_str: str):
    map = {'float': Datatype.F32,
           'double': Datatype.F64,
           'half': Datatype.F16,
           'bfloat16': Datatype.BF16,
           'quad': Datatype.F128,
           'bool': Datatype.BOOL,
           'int8_t': Datatype.I8,
           'int16_t': Datatype.I16,
           'int32_t': Datatype.I32,
           'int64_t': Datatype.I64,
           'uint32_t': Datatype.U32,
           'size_t': Datatype.SIZE,
           'tensorforge::tf32': Datatype.TF32}
    return map[as_str]

  @classmethod
  def ytt2enum(cls, as_str: str):
    map = {'f32': Datatype.F32,
           'f64': Datatype.F64,
           'f16': Datatype.F16,
           'f128': Datatype.F128,
           'bf16': Datatype.BF16,
           'bool': Datatype.BOOL,
           'i8': Datatype.I8,
           'i16': Datatype.I16,
           'i32': Datatype.I32,
           'i64': Datatype.I64}
    return map[as_str]


#: How generated code spells a type (`Datatype.as_str`).
_SPELLING = {Datatype.F32: 'float',
             Datatype.F64: 'double',
             Datatype.F128: '__float128',
             Datatype.F16: 'half',
             Datatype.BF16: 'bfloat16',
             Datatype.BOOL: 'bool',
             Datatype.I8: 'int8_t',
             Datatype.I16: 'int16_t',
             Datatype.I32: 'int32_t',
             Datatype.I64: 'int64_t',
             Datatype.U32: 'uint32_t',
             Datatype.SIZE: 'size_t',
             Datatype.TF32: 'tensorforge::tf32'}


#: The floating types a computation is carried out in, by how wide they are.
#: A computation over several of them runs in the widest (`work_type`); the
#: two halves rank alike, and the two of them meet in single precision, as
#: NumPy promotes them.  `TF32` is not among them: it is a storage format the
#: matrix units read, and nothing computes in it.
_FLOAT_RANK = {Datatype.F16: 0, Datatype.BF16: 0, Datatype.F32: 1,
               Datatype.F64: 2, Datatype.F128: 3}


def is_floating(datatype) -> bool:
  """Whether `datatype` is a type a computation is carried out in."""
  return datatype in _FLOAT_RANK


def work_type(datatypes, default: Datatype) -> Datatype:
  """The type a computation over values of `datatypes` is carried out in.

  The widest floating type among them -- the operands' and the
  destination's, as NumPy promotes them.  A product written into a double is
  accumulated in double although the kernel reads floats, which SeisSol's
  `toCanonical` in single precision does: its accumulator was a float, and
  so were the double operator's numbers it multiplied.  A narrowing cast is
  computed in the type it narrows from and rounded where it is stored.

  `default`, the kernel's floating-point type, where none of them is
  floating: a boolean or an integer tensor's register image holds 1 and 0 of
  that type, and what is computed into it is computed in it.
  """
  found = [d for d in datatypes if d in _FLOAT_RANK]
  if not found:
    return default
  top = max(_FLOAT_RANK[d] for d in found)
  widest = {d for d in found if _FLOAT_RANK[d] == top}
  if len(widest) > 1:
    # F16 and BF16: neither holds the other.
    return Datatype.F32
  return widest.pop()


class GeneralLexicon:
  BATCH_ID_NAME = 'batchId'
  NUM_ELEMENTS = 'numElements'
  EXTRA_OFFSET = '_extraOffset'
  #: The launch's index list (`Addressing.INDEXED`): one per launch, as long
  #: as `numElements0`, and the same name in yateto's kernel struct.
  ELEMENT_INDICES = 'elementIndices'
  #: An element's entry of it, where the loop reads that once as a value
  #: (`BatchLoop._bind_entries`).
  ELEMENT_INDEX = 'elementIndex'
  #: Suffixes of an operand's address parameters bound at run time
  #: (`ElementAddressing`, `RUNTIME`), beside its `EXTRA_OFFSET`.
  STRIDE = '_stride'
  SLOT = '_slot'
  STREAM_PTR_STR = 'streamPtr'
  FLAGS_NAME = 'flags'
  GLOBAL_MEM_PREFIX = 'glb_'
  TOTAL_SHR_MEM = 'totalShrMem'
  LOCAL_SHR_MEM = 'localShrMem'
  REG_NAME = 'reg'


class FlagMode(enum.Enum):
  """What the per-element flag mask costs a kernel that does not use one.

  The mask is a ``unsigned*`` parameter per section plus a guard around the
  loop body, and a kernel whose caller never skips an element pays for both.
  Which of the three shapes a kernel gets is decided by the frontend that
  builds it, from the attributes the caller passed at kernel creation:

  ``ABSENT``
      No parameter and no guard.  The caller did not ask for a mask, so
      naming one is a compile error rather than a silently ignored write.
  ``REQUIRED``
      Parameter without a default, dereferenced unconditionally.  The caller
      asked for the mask and therefore has to supply it.
  ``OPTIONAL``
      Parameter defaulting to ``nullptr``, guarded by a null check.  This is
      what a frontend that passes no attributes at all gets, so a caller that
      knows nothing of the attribute channel may pass a mask or leave it out.
  """

  ABSENT = 'absent'
  REQUIRED = 'required'
  OPTIONAL = 'optional'

  @classmethod
  def from_attrs(cls, attrs):
    """The mode a kernel attribute dictionary asks for.

    ``None`` is not the empty dictionary here: it means the frontend has no
    attributes to give, which is answered with ``OPTIONAL``.  An empty
    dictionary comes from a frontend that does have them and left the mask
    out, which is ``ABSENT``.
    """
    if attrs is None:
      return cls.OPTIONAL
    return cls.REQUIRED if attrs.get(GeneralLexicon.FLAGS_NAME, False) else cls.ABSENT
