# SPDX-FileCopyrightText: 2026 SeisSol Group
#
# SPDX-License-Identifier: MIT
"""One kernel parameter, and the surfaces it has to appear on.

The signature appears four times: with types for the kernel prototype, without
them for the call into it, with types and defaults for the launcher, and
without them for the call site.  A parameter that renders itself makes those
the same list read four ways, where four passes building four strings from the
same symbols would be kept in step only by reading the same loop.

What that buys beyond the duplication is a place to ask the question.  An
address space has to go *inside* the declaration, and a backend handed the
parameter list as a finished string cannot put it there.  A parameter carrying
its space can be spelled by whoever knows how.
"""

from dataclasses import dataclass
from typing import Optional, Union

from tensorforge.backend.pir.core import MemSpace
from tensorforge.common.basic_types import Addressing, Datatype, DataFlowDirection


@dataclass(frozen=True)
class KernelParam:
    """A single parameter of the generated kernel and of its launcher.

    `depth` is the indirection: 0 passes the thing itself, 1 a pointer to it, 2
    a pointer to an array of pointers -- which is `Addressing.PTR_BASED`, where
    the space belongs to the pointer that is *loaded* rather than to the one
    passed in, and where `ptr_manip` puts it.

    `decl` is an escape for a parameter that already knows how to declare
    itself.  `DeclareOperandTable` is the one: its by-value struct, that
    struct's definition and this declaration are three renderings of a type
    only it has, and pulling them apart is its own step rather than a detour
    in this one.
    """

    name: str
    #: What spells the element type: a `Datatype`, or the spelling itself
    #: where the interface has one of its own.
    datatype: Union[Datatype, str, None] = None
    space: MemSpace = MemSpace.GLOBAL
    readonly: bool = False
    depth: int = 0
    default: str = ''
    decl: Optional[str] = None
    #: In the kernel's own prototype, a promise that nothing writes what the
    #: pointer reaches while the kernel runs -- an array of pointers, or the
    #: flags -- and that nothing else reaches it: `const` down to the last
    #: level and `restrict` (`restrict_batch_arrays`).  The launcher keeps the
    #: interface's spelling and binds a local of the kernel's (`binding`).
    promise: bool = False
    #: The parameter of the launcher that it adds to this pointer for the
    #: kernel (`Addressing.one_pointer`, `AddedParam`).
    offset: Optional[str] = None

    # -- the surfaces ----------------------------------------------------- #

    def declaration(self, lexic, with_default: bool = False,
                    host: bool = False) -> str:
        """With types, for a prototype.

        `host` is the launcher's prototype, which host code calls with the
        pointers it has.  Those are generic, and on HIP a space-qualified
        pointer is a type of its own that a generic one reaches only through a
        cast: `float *` does not initialize a `SpacePtr<float, 1>` parameter.
        So the launcher declares the generic spelling, and casts into a local
        of the kernel's type before it calls the kernel (`binding`).
        """
        tail = self.default if with_default else ''
        if self.decl is not None:
            return f'{self.decl}{tail}'
        if self.depth == 0:
            const = 'const ' if self.readonly else ''
            body = f'{const}{self.datatype}'
        elif host:
            body = lexic.pointer_type(f'{self.datatype}', None,
                                      readonly=self.readonly,
                                      depth=self.depth)
        else:
            body = self._kernel_pointer(lexic)
        storage = '' if host else lexic.storage_class(self.space)
        storage = f'{storage} ' if storage else ''
        return f'{storage}{body} {self.name}{tail}'

    def _kernel_pointer(self, lexic, restrict: bool = True) -> str:
        """The pointer as the kernel's prototype spells it.

        With the promise, `const` all the way down: an array of pointers is
        `T *const *__restrict__`, whatever its elements point at, and the
        flags `const unsigned *__restrict__`.  The space, where the backend
        spells one, stays with the level it describes (`Lexic.pointer_type`).

        `restrict` is for the launcher's local (`binding`), which wants the
        same type without the outermost promise: the promise is top-level on
        a parameter and so no part of the function's type, while a local
        carrying it has a restrict-qualified *pointee* as soon as its address
        is taken -- which `argsPtrs` cannot put in a `void *`.  Every inner
        level stays, those being part of the type.
        """
        if not self.promise:
            return lexic.pointer_type(f'{self.datatype}', self.space,
                                      readonly=self.readonly,
                                      depth=self.depth)
        if self.depth == 1:
            return lexic.pointer_type(f'{self.datatype}', self.space,
                                      readonly=True, restrict=restrict,
                                      depth=1)
        return lexic.pointer_type(f'{self.datatype}', self.space,
                                  readonly=self.readonly, restrict=restrict,
                                  depth=self.depth, inner_const=True)

    def _kernel_type(self, lexic) -> Optional[str]:
        """The kernel's pointer spelling, where the launcher's differs."""
        if lexic is None or self.decl is not None or self.depth == 0:
            return None
        kernel = self._kernel_pointer(lexic)
        host = lexic.pointer_type(f'{self.datatype}', None,
                                  readonly=self.readonly, depth=self.depth)
        return None if kernel == host else kernel

    def binding(self, lexic) -> Optional[str]:
        """The launcher's local of the kernel's type, where the two differ,
        and of what it adds an offset to.

        A named local rather than a cast in the argument list: a cooperative
        launch hands the arguments over by address (`argsPtrs(Args &...)`),
        and a cast has none -- `barrier_two_gemms_16x16` would not compile.

        Without the outermost `__restrict__`, for the same launch and the
        same reason: `&flags0Arg` of a restrict-qualified pointer is a
        pointer to a restrict-qualified type, which CUDA 13 refuses to
        initialize a `void *` from.  The promise is top-level and so no part
        of the kernel's type, which is why dropping it here costs nothing --
        the prototype still carries it, and that is where it is read.
        """
        if self._as_passed(lexic):
            return None
        local = self._kernel_pointer(lexic, restrict=False)
        value = (self.name if self.offset is None
                 else f'({self.name} + {self.offset})')
        return f'{local} {self.name}Arg = ({local}){value};'

    def _as_passed(self, lexic) -> bool:
        """Whether the kernel gets what the caller passes the launcher."""
        return self.offset is None and self._kernel_type(lexic) is None

    def argument(self, lexic=None) -> str:
        """Without types, for a call.

        With `lexic`, for the launcher's call into the kernel, which names
        the local `binding` declares where there is one.
        """
        return (self.name if lexic is None or self._as_passed(lexic)
                else f'{self.name}Arg')

    # -- construction ----------------------------------------------------- #

    @classmethod
    def of_symbol(cls, symbol, datatype) -> 'KernelParam':
        """The parameter a data operand is passed as.

        A batch-constant operand the kernel only reads is declared in the
        constant space.  On AMD that is what lets a read every lane makes at
        the same address be a scalar load into an SGPR -- the operand a
        `v_fma` takes as it is -- rather than a vector load of one value into
        every lane; elsewhere the spelling is the same as global.
        """
        addressing = symbol.obj.addressing
        readonly = symbol.obj.direction == DataFlowDirection.SOURCE
        if addressing == Addressing.SCALAR:
            return cls(symbol.name, datatype, MemSpace.NONE, readonly, depth=0)
        space = (MemSpace.CONSTANT
                 if readonly and addressing == Addressing.NONE
                 else MemSpace.GLOBAL)
        return cls(symbol.name, datatype, space, readonly,
                   depth=len(Addressing.addr2ptr_type(addressing)))

    @classmethod
    def value(cls, symbol, datatype) -> 'ValueParam':
        """The parameter an operand passed by value is (`Residence.ARGUMENT`)."""
        return ValueParam(symbol.name, datatype, MemSpace.PARAM, readonly=True,
                          count=int(symbol.obj.storage_volume()),
                          values=getattr(symbol, 'embedded', None))

    @classmethod
    def numbers(cls, name: str, datatype, values) -> 'ValueParam':
        """Numbers the generator puts in param space itself.

        A packing's column table is the case: the kernel reads it at a column
        it computes, so the numbers cannot be immediates, and they are the
        same for every lane and every launch, so they want the space kernel
        arguments already live in -- `__grid_constant__` on CUDA, the kernarg
        segment on AMD, where a uniform index into one is a scalar load.  Not
        `__constant__`: that is a separate allocation the launcher would have
        to fill, and a bank the kernel then shares with nothing.

        The interface does not learn about it.  The launcher declares the
        array as a local and hands it over, so a caller written against the
        kernel before the table existed calls it unchanged.
        """
        return ValueParam(name, datatype, MemSpace.PARAM, readonly=True,
                          count=len(values), values=tuple(values),
                          interface=False)

    @classmethod
    def host_only(cls, symbol, datatype) -> 'HostOnlyParam':
        """The pointer a caller passes for an operand the kernel has as literals."""
        return HostOnlyParam(symbol.name, datatype, MemSpace.GLOBAL,
                             readonly=True, depth=1)

    @classmethod
    def size(cls, name: str) -> 'KernelParam':
        """An element count or an element offset.

        `Datatype.SIZE`, and the same one for both.  An extra offset is added to
        `batchId0 * stride`, so a narrower type caps what a *caller* can
        express -- 2^32-1 elements is 17.2 GB into an f32 buffer and 34.4 GB
        into an f64 one, both reachable on a current card, and a caller past
        them loses the high bits at the call site, which is a wrong answer
        rather than a diagnostic.  The arithmetic is not the limit: the
        product is 64-bit already and the unsigned offset promotes into it.
        What a narrower type caps is what the signature can carry.
        """
        return cls(name, Datatype.SIZE, MemSpace.NONE, depth=0)

    @classmethod
    def added(cls, name: str) -> 'AddedParam':
        """A `size` that the launcher adds to a pointer of the kernel's
        (`offset`)."""
        return AddedParam(name, Datatype.SIZE, MemSpace.NONE, depth=0)

    @classmethod
    def indices(cls, name: str) -> 'KernelParam':
        """The launch's index list (`Addressing.INDEXED`).

        `unsigned`, spelled as the flags are: a cell index fits 32 bits on
        every target, and the list is one read per element and operand
        kind.  What it is multiplied into is widened first
        (`GetElementPtr._index_entry`).  Read-only: the kernel never writes
        it.
        """
        return cls(name, 'unsigned', MemSpace.GLOBAL, readonly=True, depth=1)

    @classmethod
    def flags(cls, name: str, default: str = '') -> 'KernelParam':
        """The per-element mask.

        Spelled rather than typed, and the spelling is the interface's: callers
        pass `unsigned*`, and `Datatype.U32` would render the same type under a
        different name in a header they already include.  It is still a global
        pointer here, which is the part a backend with address spaces needs and
        a bare string would not have carried.
        """
        return cls(name, 'unsigned', MemSpace.GLOBAL, readonly=False,
                   depth=1, default=default)

    @classmethod
    def table(cls, table) -> 'KernelParam':
        return cls(table.name, space=MemSpace.PARAM, decl=table.parameter())

    @classmethod
    def opaque(cls, decl: str, name: str, default: str = '') -> 'KernelParam':
        """A parameter whose type this module has nothing to say about."""
        return cls(name, decl=f'{decl} {name}', default=default)


@dataclass(frozen=True)
class ValueParam(KernelParam):
    """An operand passed by value: `Residence.ARGUMENT`.

    The caller hands over the numbers rather than an address.  The kernel takes
    them as a `tensorforge::ValueArray` -- a struct, so that the array stays a
    value and does not decay to a pointer -- and that lives wherever kernel
    arguments live: param space on NVIDIA (`__grid_constant__`, the constant
    bank an FFMA takes an operand from), the kernarg segment on AMD (scalar
    loads into SGPRs), the payload on Intel.  It indexes like the pointer a
    `MEMORY` operand would be, so the kernel body reads `m3[i]` and `&m3[0]`
    either way.

    The launcher's side stays a pointer, into host memory: the launcher copies
    `count` elements from it into the struct it passes.
    """

    #: Elements passed: the operand's stored volume.
    count: int = 0
    #: The numbers themselves, where the generator took them from the
    #: description (`argument_constants`): the launcher passes those, and the
    #: caller's pointer -- the interface does not change -- is not read.
    values: Optional[tuple] = None
    #: Whether a caller passes anything for this.  False where the numbers are
    #: TensorForge's own rather than an operand's -- a packing's column table
    #: -- which no interface mentions and no caller could fill.  The kernel
    #: parameter stays, because param space is the point.
    interface: bool = True

    def type_name(self) -> str:
        return f'tensorforge::ValueArray<{self.datatype}, {self.count}>'

    def byte_size(self) -> int:
        return self.count * self.datatype.size()

    def declaration(self, lexic, with_default: bool = False,
                    host: bool = False) -> Optional[str]:
        tail = self.default if with_default else ''
        if host:
            if not self.interface:
                return None
            return f'const {self.datatype} *{self.name}{tail}'
        storage = lexic.storage_class(MemSpace.PARAM)
        storage = f'{storage} ' if storage else ''
        return f'{storage}const {self.type_name()} {self.name}{tail}'

    def binding(self, lexic) -> Optional[str]:
        if self.values is not None:
            numbers = ', '.join(self._spell(v) for v in self.values)
            # `(void)name` only where there is a name to be unused: a caller
            # passes nothing for a table the generator invented.
            unused = f' (void){self.name};' if self.interface else ''
            return (f'static const {self.type_name()} {self.name}Arg'
                    f'{{{{{numbers}}}}};{unused}')
        return (f'const auto {self.name}Arg = '
                f'{self.type_name()}::from({self.name});')

    def _spell(self, value) -> str:
        """One number, as the *launcher* spells it.

        Not `Datatype.literal`, for integers: its suffixes are the
        generator's own (`base.h`), they live in `tensorforge::literals`,
        and the launcher is outside the namespace the kernel body opens
        with a using-directive.  Inside a braced initializer the element
        type is named by the type being initialized, so the suffix says
        nothing the declaration does not -- which is why dropping it here
        is a spelling and not a conversion.

        A floating-point literal keeps its suffix: there `f` is the
        difference between a `float` and a `double` narrowed to one, and a
        narrowing in a braced initializer is an error rather than a
        rounding.
        """
        if self.datatype in (Datatype.I8, Datatype.I16, Datatype.I32,
                             Datatype.I64):
            return str(int(value))
        return self.datatype.literal(value)

    def argument(self, lexic=None) -> Optional[str]:
        if lexic is None:
            return self.name if self.interface else None
        return f'{self.name}Arg'


@dataclass(frozen=True)
class HostOnlyParam(KernelParam):
    """A launcher parameter the kernel does not take.

    What the caller passes for an operand whose numbers the kernel already has
    as literals (`inline_constants`).  The interface keeps it, so a caller
    written against the operand in memory still compiles and still passes its
    buffer -- which nothing reads.
    """

    def declaration(self, lexic, with_default: bool = False,
                    host: bool = False) -> Optional[str]:
        if not host:
            return None
        tail = self.default if with_default else ''
        body = lexic.pointer_type(f'{self.datatype}', None, readonly=True,
                                  depth=1)
        return f'{body} {self.name}{tail}'

    def binding(self, lexic) -> Optional[str]:
        return f'(void){self.name};'

    def argument(self, lexic=None) -> Optional[str]:
        return self.name if lexic is None else None


@dataclass(frozen=True)
class AddedParam(KernelParam):
    """An offset that the launcher takes and the kernel does not: it is in
    the pointer that the kernel gets (`KernelParam.offset`).

    An argument fewer for each such operand, and one addition fewer for the
    address of each element.  A launch of SeisSol's elastic corrector at o6 in
    F32 over one cell took 38 us on a Max 1550 with the additions in the
    kernel and 16 without them."""

    def declaration(self, lexic, with_default: bool = False,
                    host: bool = False) -> Optional[str]:
        return super().declaration(lexic, with_default, host) if host else None

    def argument(self, lexic=None) -> Optional[str]:
        return self.name if lexic is None else None


@dataclass(frozen=True)
class TensorMapParam(KernelParam):
    """A tensor map the kernel takes and the launcher encodes
    (`engines.TensorMap`): what a copy of the tensor memory accelerator
    reads a box of a tensor through.

    In param space, `__grid_constant__`, as the copies take its address --
    without it CUDA would copy the 128 bytes into per-thread memory first.
    No part of the interface: a caller passes the operand's pointer as it
    always did, and the launcher encodes the map from it
    (`tensorforge::tensorMapTiled`, `cuda_tma.h`) into a local it hands the
    kernel.  `base` is the launcher's expression of the tensor's first
    element -- the operand's pointer past its offsets -- and `dims` and
    `strides` the extents and strides of the map as the launcher spells
    them, outermost first: numbers where the generator knows them, an
    expression where the launch does (the batch's elements, a stride bound
    at run time) (`of`).
    """

    tmap: object = None
    base: str = ''
    dims: tuple = ()
    strides: tuple = ()

    @classmethod
    def of(cls, tmap, base: str, dims=None, strides=None) -> 'TensorMapParam':
        """The parameter of `tmap` over the tensor at `base`, `dims` and
        `strides` mapping a dimension the map leaves to the launch (None in
        `TensorMap.dims`, `element_strides`) to its expression."""
        dims, strides = dict(dims or {}), dict(strides or {})
        extents = []
        for k, n in enumerate(tmap.dims):
            if n is None and k not in dims:
                raise ValueError(f'{tmap.name}: dimension {k} is the '
                                 f"launch's, and no expression is given")
            extents.append(str(dims[k]) if n is None else str(n))
        steps = []
        for k, n in enumerate(tmap.element_strides()[:-1]):
            if n is None and k not in strides:
                raise ValueError(f'{tmap.name}: the stride of dimension {k} '
                                 f"is the launch's, and no expression is "
                                 f'given')
            steps.append(str(strides[k]) if n is None else str(n))
        return cls(tmap.name, 'CUtensorMap', MemSpace.PARAM, readonly=True,
                   tmap=tmap, base=base, dims=tuple(extents),
                   strides=tuple(steps))

    def declaration(self, lexic, with_default: bool = False,
                    host: bool = False) -> Optional[str]:
        if host:
            return None
        storage = lexic.storage_class(MemSpace.PARAM)
        storage = f'{storage} ' if storage else ''
        return f'{storage}const CUtensorMap {self.name}'

    @staticmethod
    def _size(text: str) -> str:
        """An extent or a stride as the encoder takes it: a number as a
        literal of its type, an expression cast to it."""
        return (f'{text}ull' if text.isdigit()
                else f'static_cast<unsigned long long>({text})')

    def binding(self, lexic) -> Optional[str]:
        """The map, encoded into a local the kernel is handed.  Not `const`:
        a cooperative launch hands the arguments over by address
        (`argsPtrs`), as a `void *`."""
        tmap = self.tmap
        dims = ', '.join(self._size(d) for d in self.dims)
        strides = ', '.join(self._size(d) for d in self.strides)
        box = ', '.join(f'{n}u' for n in tmap.box)
        nan = ', true' if tmap.fill == 'nan' else ''
        return (f'CUtensorMap {self.name}Arg = '
                f'tensorforge::tensorMapTiled<{tmap.elem.ctype()}, '
                f'{tmap.rank}>({self.base}, {{{dims}}}, {{{strides}}}, '
                f'{{{box}}}, {tmap.swizzle}{nan});')

    def argument(self, lexic=None) -> Optional[str]:
        return None if lexic is None else f'{self.name}Arg'
