# SPDX-FileCopyrightText: 2026 SeisSol Group
#
# SPDX-License-Identifier: MIT
"""SYCL kernels on the host oracle.

`tensorforge.reference.kernel_eval` executes the text of CUDA and HIP kernels.
Without the explicit vector a SYCL kernel is the same program in other words:
a work-item is a lane, a collective of its sub-group a read across the lanes.
`restated` says a kernel in the words the oracle knows, and `evaluate_wave`
then runs it: its numbers, and the accesses to shared memory no barrier
orders, without a SYCL compiler.

Only what is translated here is understood.  The oracle passes over a
statement of a foreign namespace it does not know, which is right for a CUDA
kernel's bookkeeping and would drop a computation here, so a kernel with
anything of SYCL left in it is refused: the explicit vector, block reads, DPAS.
"""
from __future__ import annotations

import re

import numpy as np

from harness.compare import furthest
from tensorforge.common.basic_types import Addressing
from tensorforge.reference import descriptors as reference
from tensorforge.reference.kernel_eval import (
    Abort, Races, Slot, evaluate_wave, launch_geometry)

#: Where a work-item is, and the work-group's barrier.  Dimension 2 is the
#: innermost one, CUDA's `x`.
_WORDS = (
    ('item.get_local_id(2)', 'threadIdx.x'),
    ('item.get_local_id(1)', 'threadIdx.y'),
    ('item.get_local_id(0)', 'threadIdx.z'),
    ('item.get_group().get_group_id(2)', 'blockIdx.x'),
    ('item.get_group().get_local_range(2)', 'blockDim.x'),
    ('item.get_group().get_local_range(1)', 'blockDim.y'),
    ('item.get_group_range(2)', 'gridDim.x'),
    ('item.barrier()', '__syncthreads()'),
)
_GROUP = 'item.get_sub_group()'

#: The math functions the oracle has under their standard names.
_MATH = re.compile(r'\bsycl::(?=(?:fabs|fmin|fmax|sqrt|exp|log|pow|tanh|sin|'
                   r'cos|erf|fma)\s*\()')

#: What holds a value ahead of a lane guard
#: (`pir.values.pin_crosslane_sources`): nothing a program computes.
_PINNED = re.compile(r'tensorforge::pin\((\w+)\);')

#: What a GPU's kernel holds under AdaptiveCpp for the pass over the host
#: (`tensorforge_device/acpp.h`); what runs here is the device's.
_HOST_PASS = re.compile(r' *#else\n(?: *static_cast<void>\(\w+\);\n)*'
                        r' *tensorforge::noHostKernel\("\w+"\);\n *#endif\n')

#: An atomic operation on memory, up to what it is on.
_ATOMIC = re.compile(r'\bsycl::atomic_ref<([\w:]+),[^<>]*>\(')
_FETCH = re.compile(r'\.fetch_(add|min|max)\(')

#: What a collective reduction folds by, in the words of `base.h`.
_FOLD = re.compile(r'sycl::(plus|minimum|maximum)<([\w:]+)>\(\)')
_FOLDS = {'plus': 'Add', 'minimum': 'Min', 'maximum': 'Max'}

#: Lane `L` of the reader's own run of `B` lanes, as `SyclLexic.broadcast`
#: writes it where the sub-group's size is not stated.
_OWN_RUN = re.compile(r'\(' + re.escape(_GROUP)
                      + r'\.get_local_linear_id\(\) / (\d+)\) \* \1 \+ '
                        r'\((.*)\)$')


def _closing(text: str, at: int, pair: str = '()') -> int:
    """Where the bracket at `at` closes."""
    depth = 0
    for i in range(at, len(text)):
        depth += (text[i] == pair[0]) - (text[i] == pair[1])
        if not depth:
            return i
    raise Abort(f'{pair[0]} never closed: {text[at:at + 60]!r}')


def _arguments(text: str) -> list:
    """The arguments of a call, `text` what its parentheses hold."""
    out, depth, start = [], 0, 0
    for i, ch in enumerate(text):
        depth += (ch in '([{') - (ch in ')]}')
        if ch == ',' and not depth:
            out.append(text[start:i].strip())
            start = i + 1
    return out + [text[start:].strip()]


def _each_call(text: str, name: str, say) -> str:
    """`text` with every call of `name` replaced by what `say` makes of its
    template arguments and its arguments, the innermost first."""
    call = re.compile(r'\b' + re.escape(name) + r'(?:<([^<>]*)>)?\(')
    out, at = [], 0
    while True:
        m = call.search(text, at)
        if m is None:
            return ''.join(out) + text[at:]
        end = _closing(text, m.end() - 1)
        inside = _each_call(text[m.end():end], name, say)
        out.append(text[at:m.start()])
        out.append(say([int(t) for t in _arguments(m.group(1))]
                       if m.group(1) else [], _arguments(inside)))
        at = end + 1


def _operation(datatype: str, name: str) -> str:
    return (f'tensorforge::ReductionOperation<{datatype}, '
            f'tensorforge::Operation::{name}>')


def _atomics(text: str) -> str:
    """`text` with every `sycl::atomic_ref<T, ...>(to).fetch_min(value)` as
    `launch_reduction.h` says it."""
    out, at = [], 0
    while (m := _ATOMIC.search(text, at)) is not None:
        end = _closing(text, m.end() - 1)
        fetch = _FETCH.match(text, end + 1)
        if fetch is None:
            raise Abort(f'not translated: {text[m.start():end + 30]!r}')
        stop = _closing(text, fetch.end() - 1)
        operation = _operation(m.group(1), fetch.group(1).capitalize())
        out.append(f'{text[at:m.start()]}tensorforge::atomicUpdate<'
                   f'{operation}>(&{text[m.end():end]}, '
                   f'{text[fetch.end():stop]})')
        at = stop + 1
    return ''.join(out) + text[at:]


def _grouped(text: str) -> str:
    """`text` with parentheses around a select that is all of a subscript,
    `p[g ? i : 0]`: the oracle finds where a select ends by them."""
    out, at = [], 0
    while (opened := text.find('[', at)) >= 0:
        end = _closing(text, opened, '[]')
        inside = _grouped(text[opened + 1:end])
        out.append(text[at:opened + 1]
                   + (f'({inside})' if '?' in inside else inside) + ']')
        at = end + 1
    return ''.join(out) + text[at:]


def _barrier(group: int, lanes: int) -> str:
    """The barrier of a sub-group of `group` lanes: a warp's, over the lanes
    of the warp that are the sub-group's."""
    if group == Races.WARP:
        return '__syncwarp()'
    if Races.WARP % group:
        raise Abort(f'a sub-group of {group}')
    return (f'__syncwarp({(1 << group) - 1} << ((threadIdx.y * {lanes} + '
            f'threadIdx.x) / {group} % {Races.WARP // group} * {group}))')


def restated(src: str, lanes: int) -> str:
    """The SYCL kernel `src`, a multiplication `lanes` lanes wide, as a
    kernel `kernel_eval` runs."""
    head = re.search(r'inline void (kernel_\w+)\(sycl::queue \*stream, '
                     r'sycl::range<3> group_count, sycl::range<3> group_size, ',
                     src)
    if head is None:
        raise Abort('no SYCL kernel')
    params = src[head.end():_closing(src, src.index('(', head.start()))]
    opened = src.index('{', src.index('(sycl::nd_item<3> item)', head.end()))
    body = _HOST_PASS.sub('', _PINNED.sub(
        '', src[opened + 1:_closing(src, opened, '{}')]))
    stated = re.search(r'reqd_sub_group_size\((\d+)\)', src[:opened])
    # An unstated size is the device's to pick; such a kernel names the
    # reader's own run of lanes at every read, whatever the size.
    group = int(stated.group(1)) if stated else lanes

    def own_group(args) -> None:
        if args[0] != _GROUP:
            raise Abort(f'a collective over {args[0]!r}')

    def broadcast(_template, args):
        """One lane of the sub-group."""
        own_group(args)
        _, value, lane = args
        if group > lanes:
            raise Abort(f'a broadcast to several multiplications: {args}')
        return (f'tensorforge::readlane({value}, {lane})' if group == lanes
                else f'tensorforge::gather<{group}>({value}, {lane})')

    def split_broadcast(template, args):
        """`tensorforge::split_broadcast`: a lane of the reader's own block."""
        own_group(args)
        return f'tensorforge::gather<{template[0]}>({args[1]}, {args[2]})'

    def select(_template, args):
        own_group(args)
        m = _OWN_RUN.match(args[2])
        if m is None:
            raise Abort(f'select_from_group at {args[2]!r}')
        return f'tensorforge::gather<{m.group(1)}>({args[1]}, {m.group(2)})'

    def exchange(_template, args):
        own_group(args)
        _, value, mask = args
        span = min(group, lanes)
        if int(mask) >= span:
            raise Abort(f'an exchange past the lanes: {args}')
        return f'tensorforge::gather<{span}>({value}, threadIdx.x ^ {mask})'

    def reduced(_template, args):
        own_group(args)
        fold = _FOLD.fullmatch(args[2])
        if fold is None:
            raise Abort(f'a reduction by {args[2]!r}')
        operation = _operation(fold.group(2), _FOLDS[fold.group(1)])
        return f'tensorforge::reduceWave<{operation}>({args[1]})'

    def run(template, args):
        """`tensorforge::subGroupRun`: every `group`-th element from the
        lane's own one on."""
        own_group(args)
        at = re.fullmatch(r'&(\w+)\[(.*)\]', args[1])
        if at is None or group > lanes:
            raise Abort(f'a block read {args}')
        base, first = at.groups()
        return '{' + ', '.join(
            f'{base}[({first}) + threadIdx.x % {group} + {k * group}]'
            for k in range(template[0])) + '}'

    for name, say in (('sycl::group_broadcast', broadcast),
                      ('tensorforge::split_broadcast', split_broadcast),
                      ('tensorforge::subGroupRun', run),
                      ('sycl::select_from_group', select),
                      ('sycl::reduce_over_group', reduced),
                      ('sycl::permute_group_by_xor', exchange)):
        body = _each_call(body, name, say)
    body = _atomics(body).replace(f'{_GROUP}.leader()',
                                  'tensorforge::leadsWave()')
    body = body.replace(f'sycl::group_barrier({_GROUP})',
                        _barrier(group, lanes))
    for said, words in _WORDS:
        body = body.replace(said, words)
    body = _MATH.sub('std::', body)
    # A cast to a type of numbers, which the oracle computes in double
    # precision whatever it is, and one of an index to a type without a sign,
    # which none of them has.
    body = re.sub(r'\b(?:float|double)\(', '(', body).replace('(size_t)', '')
    body = re.sub(r'\bsycl::vec<', 'tensorforge::VectorT<', body)
    # The word alone, and then its line: a pattern of the whole line would be
    # tried from each of its characters, and the line with a kernel's metadata
    # can have half a million.
    left = re.search(r'\bsycl::|\bitem\.', body)
    if left is not None:
        line = body[body.rfind('\n', 0, left.start()) + 1:].partition('\n')[0]
        raise Abort(f'not translated: {line.strip()!r}')
    arena = re.search(r'accessor<(\w+), 1[^;]*> totalShrMem', src[:opened])
    window = (f'{arena.group(1)}* totalShrMem = totalShrMemPtr;\n'
              if arena else '')
    return (f'{src[:head.start()]}__global__ void {head.group(1)}({params}) '
            f'{{\n{window}{_grouped(body)}\n}}\n')


#: The fill of the oracle's memory (`kernel_eval.Slot`): the inputs' numbers.
SEED = 11


def _cells(tensor) -> dict:
    """Storage slot -> cell, over what `tensor` stores."""
    box = tuple(int(n) for n in tensor.get_actual_shape())
    lower = tuple(int(n) for n in tensor.bbox.lower())
    order = tensor.storage_map()
    cells = range(int(np.prod(box, dtype=int))) if order is None else order
    return {slot: tuple(lo + int(c) for lo, c in zip(
                lower, np.unravel_index(int(cell), box, order='F')))
            for slot, cell in enumerate(cells) if cell is not None
            and cell >= 0}


def _view(view) -> dict:
    """`view` as `reference.descriptors` reads one."""
    def box(b):
        return [[int(n) for n in b.lower()], [int(n) for n in b.upper()]]
    return {'name': view.tensor.alias, 'bbox': box(view.bbox),
            'offset': [int(n) for n in view.offset],
            'tbbox': box(view.tensor.bbox), 'sliced': bool(view.sliced),
            'is_tmp': bool(view.tensor.is_tmp)}


def deviations(descrs, gen, races=None, holds=None) -> dict:
    """The first element of `gen`'s kernel -- CUDA's, HIP's or an SPMD SYCL
    one -- on the host oracle, against NumPy's evaluation of its products,
    `descrs`: for every tensor written but a temporary, by alias, the largest
    difference over the largest number NumPy has there.  `races` as
    `kernel_eval.evaluate_wave` takes it; `holds` says of each condition a
    product stands under, by the alias of its tensor, whether it holds."""
    tensors, slots = {}, {}
    for d in descrs:
        for m in d.matrix_list():
            tensors.setdefault(m.tensor.alias, m.tensor)
    for d in gen.descr_list:
        for op in d.operations():
            for m in [*op.matrix_list(), *op.side_reads()]:
                if m.tensor.selection is None:
                    slots.setdefault(m.tensor.alias, m.tensor)
    pointers = (Addressing.PTR_BASED, Addressing.INDEXED_POINTER)
    memory = {alias: f'{t.name}@0' if t.addressing.kind in pointers else t.name
              for alias, t in slots.items()}
    fill, preset, arrays = Slot(SEED), {}, {}
    for alias, t in tensors.items():
        arrays[alias] = np.zeros(tuple(int(n) for n in t.shape) or (1,))
        if t.is_tmp or alias not in slots:
            continue
        stored = slots[alias].storage_values()
        if stored is not None:
            preset[memory[alias]] = [float(v) for v in stored]
        for slot, cell in _cells(slots[alias]).items():
            arrays[alias][cell] = (fill.read(memory[alias], slot)
                                   if stored is None else stored[slot])
    for alias, value in (holds or {}).items():
        preset[memory[alias]] = [float(value)]
    for d in descrs:
        if any(holds[c.tensor.tensor.alias] == c.negated
               for c in d.condition or ()):
            continue
        reference.apply({
            'dest': _view(d.writes()), 'add': bool(d.add),
            'ops': [None if o is None else _view(o) for o in d.ops],
            'target': [list(t) for t in d.target]}, arrays)
    lanes, mults = launch_geometry(gen.get_launcher())
    src = gen.get_kernel()
    if 'sycl::queue' in src:
        src = restated(src, lanes)
    after = evaluate_wave(src, lanes, seed=SEED, globals_only=True,
                          preset=preset, mults=mults, block=True, races=races)
    worst = {}
    for alias in {d.writes().tensor.alias for d in descrs}:
        if tensors[alias].is_tmp:
            continue
        found = [(float(after.get((memory[alias], slot),
                                  fill.read(memory[alias], slot))),
                  float(np.reshape(arrays[alias][cell], -1)[0]))
                 for slot, cell in _cells(slots[alias]).items()]
        worst[alias] = furthest(found)
    return worst
