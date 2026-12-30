# SPDX-FileCopyrightText: 2026 SeisSol Group
#
# SPDX-License-Identifier: MIT
"""What an explicit-vector kernel computes for one element, read off its text.

The host oracle (`tensorforge.reference.kernel_eval`) knows a lane as a
thread and reads CUDA and HIP.  Under ESIMD one work-item is the whole
multiplication and a lane an entry of a vector, so that a mistake about lanes
is one about the entries of a `simd`.  `run` reads the statements the emitter
writes for a small product and carries them out for a launch of one element.
Anything it does not know raises `Unread`: nothing is passed over in silence.
`deviations` compares the outcome with NumPy, as `sycl_oracle.deviations` does
for the kernels whose lanes are threads.

What it checks on the way:

* a read or a write past an operand's storage raises `OutOfBounds`;
* an entry nothing has written is NaN, and so is what is computed from it.
"""
import re

import numpy as np

from sycl_oracle import _cells, _view, furthest
from tensorforge.reference import descriptors as reference


class Unread(Exception):
    """A piece of the text this reader does not know."""


class OutOfBounds(Exception):
    """An access past what an operand stores."""


class _Memory:
    def __init__(self, name, values):
        self.name = name
        self.values = np.asarray(values, dtype=float).copy()


class _Pointer:
    """An element of a memory: what `p + i` and `&p[i]` are."""

    def __init__(self, memory, at=0):
        self.memory, self.at = memory, int(at)

    def __add__(self, by):
        return _Pointer(self.memory, self.at + int(by))

    __radd__ = __add__

    def run(self, n):
        a, b = self.at, self.at + n
        if a < 0 or b > len(self.memory.values):
            raise OutOfBounds(f'{self.memory.name}[{a}:{b}] of '
                              f'{len(self.memory.values)} elements')
        return slice(a, b)


class _Item:
    """Work-item `number` of the `count` in the one group of the launch, a
    multiplication each."""

    def __init__(self, number, count):
        self.number, self.count = number, count

    def get_local_id(self, axis):
        return self.number if axis == 1 else 0

    def get_group(self):
        return self

    def get_group_id(self, axis):
        return 0

    def get_local_range(self, axis):
        return self.count if axis == 1 else 1

    def get_group_range(self, axis):
        return 1


_TOKEN = re.compile(r'''\s*(?:
    (?P<number>0x[0-9a-fA-F]+|(?:\d+\.\d*|\.\d+|\d+)(?:[eE][-+]?\d+)?)
        (?:_i32|[fFuUlL]*)(?![\w.])
  | (?P<name>[A-Za-z_]\w*(?:::\w+)*)
  | (?P<sign><<|>>|<=|>=|==|!=|&&|\|\||[-+*/%<>!~&|^?:.,()\[\]])
)''', re.X)

#: Functions of a vector, an entry at a time, by their last part.  What nothing
#: has written stays NaN in a maximum as well.
_FUNCTIONS = {
    'abs': np.abs, 'sqrt': np.sqrt, 'inv': np.reciprocal, 'exp': np.exp,
    'expF64': np.exp, 'log': np.log, 'sin': np.sin, 'cos': np.cos,
    'tanhF32': np.tanh, 'tanhF64': np.tanh, 'pow': np.power,
    'max': np.maximum, 'min': np.minimum}

#: What `reduce` and its kind make of the entries of a vector: one number.
_FOLDS = {'plus': np.sum, 'multiplies': np.prod, 'hmax': np.max,
          'hmin': np.min}

#: The names that take template arguments, by their last part.
_TEMPLATES = ('simd', 'simd_mask', 'select', 'slmLoad', 'slmStore',
              'loadSpaced', 'static_cast', 'SlmPtr', 'slmReserve', 'reduce',
              *_FOLDS)

_WORDS = {'true': True, 'false': False, 'nullptr': None, 'INFINITY': np.inf}

#: Binary operators, by how tightly they bind.
_BINARY = [('||',), ('&&',), ('|',), ('^',), ('&',), ('==', '!='),
           ('<', '<=', '>', '>='), ('<<', '>>'), ('+', '-'), ('*', '/', '%')]


def _divided(a, b):
    whole = isinstance(a, (int, np.integer)) and isinstance(b, (int, np.integer))
    return a // b if whole else a / b


_APPLY = {
    '||': np.logical_or, '&&': np.logical_and, '|': np.bitwise_or,
    '^': np.bitwise_xor, '&': np.bitwise_and,
    '==': lambda a, b: a is b if a is None or b is None else np.equal(a, b),
    '!=': np.not_equal, '<': np.less, '<=': np.less_equal, '>': np.greater,
    '>=': np.greater_equal, '<<': lambda a, b: a << b,
    '>>': lambda a, b: a >> b, '+': lambda a, b: a + b,
    '-': lambda a, b: a - b, '*': lambda a, b: a * b, '/': _divided,
    '%': lambda a, b: a % b}


#: What a left side is that settles `&&` and `||` by itself.
_SETTLED = {'&&': False, '||': True}


def _applied(sign, left, right):
    """`left sign right`, of what evaluates the two.  A right side that the
    left one settles is not evaluated: `i < numElements0 && flags0[i]`."""
    def value():
        x = left()
        if sign in _SETTLED and np.size(x) == 1 and bool(x) == _SETTLED[sign]:
            return x
        return _APPLY[sign](x, right())
    return value


def _truth(value, text):
    """What `value` says as a condition: the mask of one lane is one, a wider
    one has no single answer."""
    if np.size(value) != 1:
        raise Unread(f'a vector decides in {text!r}')
    return bool(np.reshape(value, -1)[0])


def _vector(n, *args):
    """`simd<T, n>(args)`: undefined, spread, a progression, or a copy."""
    if not args:
        return np.full(n, np.nan)
    if len(args) == 2:
        return args[0] + args[1] * np.arange(n)
    value = np.asarray(args[0])
    if value.ndim and value.shape != (n,):
        raise Unread(f'a vector of {n} made of one of {value.shape}')
    return np.broadcast_to(value, (n,)).copy()


class _Expression:
    """One expression, as a function of the names it reads.

    Every method takes its part of the tokens and returns what evaluates it,
    so that the arm of a `?:` that is not chosen is read and not evaluated:
    `flags0 == nullptr ? 1 : flags0[i]`."""

    def __init__(self, text, names):
        self.text, self.names, self.tokens, at = text, names, [], 0
        while at < len(text.rstrip()):
            m = _TOKEN.match(text, at)
            if m is None:
                raise Unread(f'{text[at:at + 40]!r} in {text!r}')
            self.tokens.append((m.lastgroup, m.group(m.lastgroup)))
            at = m.end()
        self.at = 0

    def value(self):
        got = self._choice()
        if self.at != len(self.tokens):
            raise Unread(f'{self.tokens[self.at:][:4]} left of {self.text!r}')
        return got()

    def _next(self, *signs):
        """Take the next token if it is one of `signs`."""
        if (self.at < len(self.tokens)
                and self.tokens[self.at][0] == 'sign'
                and self.tokens[self.at][1] in signs):
            self.at += 1
            return self.tokens[self.at - 1][1]
        return None

    def _need(self, sign):
        if self._next(sign) is None:
            raise Unread(f'no {sign!r} at {self.tokens[self.at:][:4]} of '
                         f'{self.text!r}')

    def _choice(self):
        cond = self._binary(0)
        if self._next('?') is None:
            return cond
        one = self._choice()
        self._need(':')
        other = self._choice()

        return lambda: (one if _truth(cond(), self.text) else other)()

    def _binary(self, level):
        if level == len(_BINARY):
            return self._unary()
        left = self._binary(level + 1)
        while True:
            sign = self._next(*_BINARY[level])
            if sign is None:
                return left
            left = _applied(sign, left, self._binary(level + 1))

    def _unary(self):
        sign = self._next('-', '!', '~', '&', '+')
        if sign is None or sign == '&':
            return self._postfix(self._primary(), address=sign == '&')
        x = self._unary()
        return {'-': lambda: -x(), '+': x, '~': lambda: ~x(),
                '!': lambda: np.logical_not(x())}[sign]

    def _arguments(self):
        self._need('(')
        got = []
        while self._next(')') is None:
            if got:
                self._need(',')
            got.append(self._choice())
        return got

    def _template(self, name):
        """The numbers among the arguments between `<` and `>`."""
        if name.split('::')[-1] not in _TEMPLATES:
            return None
        self._need('<')
        words, depth = [], 1
        while depth:
            kind, word = self.tokens[self.at]
            self.at += 1
            depth += (word == '<') - (word == '>')
            words.append((kind, word))
        return [int(w) for k, w in words if k == 'number']

    def _primary(self):
        if self._next('(') is not None:
            x = self._choice()
            self._need(')')
            return x
        kind, word = self.tokens[self.at]
        self.at += 1
        if kind == 'number':
            x = (int(word, 0) if re.fullmatch(r'0x[0-9a-fA-F]+|\d+', word)
                 else float(word))
            return lambda: x
        if kind != 'name':
            raise Unread(f'{word!r} in {self.text!r}')
        numbers, last = self._template(word), word.split('::')[-1]
        if numbers is not None:
            args = self._arguments()
            return lambda: self._call(last, numbers, [a() for a in args])
        if last in _WORDS:
            return lambda: _WORDS[last]
        if last in _FUNCTIONS and self.tokens[self.at:][:1] == [('sign', '(')]:
            args = self._arguments()
            return lambda: _FUNCTIONS[last](*[a() for a in args])

        def read():
            if last not in self.names:
                raise Unread(f'{word!r} in {self.text!r}')
            return self.names[last]
        return read

    def _call(self, name, numbers, args):
        if name == 'simd':
            return _vector(numbers[0], *args)
        if name == 'simd_mask':
            return _vector(numbers[0], *args).astype(bool)
        if name == 'slmLoad':
            return args[0].memory.values[args[0].run(numbers[0])].copy()
        if name == 'loadSpaced':
            each = [args[0] + numbers[1] * i for i in range(numbers[0])]
            return np.array([p.memory.values[p.run(1)][0] for p in each])
        if name == 'static_cast':
            return args[0]
        if name == 'reduce':
            return args[1](args[0])
        if name in _FOLDS:
            return _FOLDS[name](args[0]) if args else _FOLDS[name]
        if name == 'SlmPtr':
            return _Pointer(self.names['shared memory'], args[0])
        raise Unread(f'{name} in {self.text!r}')

    def _postfix(self, x, address=False):
        """`x` with its subscripts and calls; `address` of the last one."""
        while True:
            if self._next('[') is not None:
                x = (lambda x, i: lambda: self._element(x(), i(), address))(
                    x, self._choice())
                self._need(']')
            elif self._next('.') is not None:
                word = self.tokens[self.at][1]
                self.at += 1
                if word == 'template':
                    word = self.tokens[self.at][1]
                    self.at += 1
                numbers, args = self._template(word), self._arguments()
                x = (lambda x, *what: lambda: self._member(x(), *what))(
                    x, word, numbers, args)
            else:
                return x

    def _element(self, x, i, address):
        if isinstance(x, _Pointer):
            x = x + i
            return x if address else x.memory.values[x.run(1)][0]
        if isinstance(x, (list, np.ndarray)):
            if not 0 <= i < len(x):
                raise OutOfBounds(f'entry {i} of {len(x)} in {self.text!r}')
            return x[int(i)]
        raise Unread(f'a subscript in {self.text!r}')

    def _member(self, x, name, numbers, args):
        args = [a() for a in args]
        if name == 'select' and np.ndim(x):
            return x[_run(x, *numbers, *args)].copy()
        if isinstance(x, _Item):
            return getattr(x, name)(*args)
        raise Unread(f'.{name} in {self.text!r}')


def _run(x, n, step, at):
    if at < 0 or at + (n - 1) * step >= len(x):
        raise OutOfBounds(f'entries {at} to {at + (n - 1) * step} of a vector '
                          f'of {len(x)}')
    return slice(int(at), int(at) + n * step, step)


_TYPE = (r'(?:const )?(?:unsigned |long )*[A-Za-z_][\w:]*(?:<[^;=()]*?>)?'
         r'(?: ?\*)*(?: ?const)?(?: __restrict__)?')
_DECLARED = re.compile(rf'({_TYPE}) ?\b(\w+)(?: = (.*)|\((.*)\)|(\{{\}}))?;$')
_SELECTED = re.compile(r'(\w+)\.template select<(\d+), (\d+)>\((.*)\) = (.*);$')
_ARRAY = re.compile(r'(?:double|float) (\w+)\[(\d+)\](\{\})?;$')
_LOOP = re.compile(r'for \([\w ]+? (\w+) = ([^;]*); ([^;]*); ([^;]*)\) \{$')


def _split(arguments):
    """The arguments of a call, at the commas outside of any bracket."""
    out, depth, start = [], 0, 0
    for i, c in enumerate(arguments):
        depth += (c in '([<') - (c in ')]>')
        if c == ',' and not depth:
            out.append(arguments[start:i])
            start = i + 1
    return [a.strip() for a in out + [arguments[start:]] if a.strip()]


class _Body:
    """The statements of the kernel, a list of lines."""

    def __init__(self, lines, names):
        self.lines, self.names = lines, names
        self.closing, open_ = {}, []
        for i, line in enumerate(lines):
            if line.endswith('{'):
                open_.append(i)
            elif line == '}':
                self.closing[open_.pop()] = i

    def value(self, text):
        return _Expression(text, self.names).value()

    def run(self, at, end):
        """Carry the statements out, up to the next barrier at a time."""
        while at < end:
            line = self.lines[at]
            if line.startswith(('//', '#pragma', 'using ')) or not line:
                at += 1
            elif line.endswith('{'):
                at = yield from self._block(at)
            elif re.fullmatch(r'item\.barrier\([^;]*\);', line):
                yield line
                at += 1
            else:
                self._statement(line)
                at += 1

    def _block(self, at):
        line, end = self.lines[at], self.closing[at]
        if line == '{':
            yield from self.run(at + 1, end)
            return end + 1
        loop = _LOOP.match(line)
        if loop:
            name, first, cond, step = loop.groups()
            self.names[name] = self.value(first)
            while self.value(cond):
                yield from self.run(at + 1, end)
                by = re.fullmatch(rf'(?:\+\+{name}|{name} \+= (.*))', step)
                if by is None:
                    raise Unread(line)
                self.names[name] += self.value(by.group(1)) if by.group(1) else 1
            return end + 1
        if not line.startswith('if (') or not line.endswith(') {'):
            raise Unread(line)
        taken = _truth(self.value(line[4:-3]), line)
        if taken:
            yield from self.run(at + 1, end)
        if end + 1 < len(self.lines) and self.lines[end + 1] == 'else {':
            if not taken:
                yield from self.run(end + 2, self.closing[end + 1])
            end = self.closing[end + 1]
        return end + 1

    def _write(self, p, value):
        value = np.asarray(value, dtype=float).reshape(-1)
        p.memory.values[p.run(len(value))] = value

    def _statement(self, line):
        names = self.names
        m = re.match(r'(\w+)\.merge\((.*)\);$', line)
        if m:
            other, mask = map(self.value, _split(m.group(2)))
            if np.shape(mask) != names[m.group(1)].shape:
                raise Unread(f'a mask of another width: {line}')
            names[m.group(1)] = np.where(mask, other, names[m.group(1)])
            return
        m = re.match(r'(\w+)\.copy_from\((.*)\);$', line)
        if m:
            p = self.value(m.group(2))
            names[m.group(1)] = p.memory.values[
                p.run(len(names[m.group(1)]))].copy()
            return
        m = re.match(r'(.*)\.copy_to\((.*)\);$', line)
        if m:
            self._write(self.value(m.group(2)), self.value(m.group(1)))
            return
        m = re.match(r'(?:\w+::)*slmStore<\w+, (\d+)>\((.*)\);$', line)
        if m:
            p, value = map(self.value, _split(m.group(2)))
            self._write(p, np.broadcast_to(value, (int(m.group(1)),)))
            return
        m = _SELECTED.match(line)
        if m:
            x, n, step = names[m.group(1)], int(m.group(2)), int(m.group(3))
            x[_run(x, n, step, self.value(m.group(4)))] = self.value(m.group(5))
            return
        m = re.match(r'(\w+)(?:\[(.*)\])? (\+?)= (.*);$', line)
        if m and m.group(1) in names:
            value = self.value(m.group(4))
            if m.group(3):
                value = self.value(line[:m.start(3) - 1]) + value
            if m.group(2) is None:
                old = names[m.group(1)]
                names[m.group(1)] = (_vector(len(old), value)
                                     if np.ndim(old) else value)
            elif isinstance(names[m.group(1)], _Pointer):
                self._write(names[m.group(1)] + self.value(m.group(2)), value)
            else:
                names[m.group(1)][int(self.value(m.group(2)))] = value
            return
        m = _ARRAY.match(line)
        if m:
            names[m.group(1)] = _Pointer(_Memory(m.group(1), np.full(
                int(m.group(2)), 0.0 if m.group(3) else np.nan)))
            return
        m = _DECLARED.match(line)
        if m is None or m.group(1) in ('return', 'throw'):
            raise Unread(line)
        kind, name, value, arguments, braces = m.groups()
        vector = re.search(r'\bsimd(_mask)?<(?:\w+, )?(\d+)>$', kind)
        # `{}` is zeros: the header's `simd` has a defaulted constructor.
        args = ([0] if braces else
                [self.value(value)] if value is not None else
                [self.value(a) for a in _split(arguments or '')])
        if vector:
            names[name] = _vector(int(vector.group(2)), *args)
        elif 'SlmPtr' in kind and args and not isinstance(args[0], _Pointer):
            names[name] = _Pointer(names['shared memory'], args[0])
        else:
            names[name] = args[0] if args else np.nan


def parameter(name, signature):
    """The kernel's parameter `name`, its stars as the first group.  Numbers
    written into the code have none."""
    return re.search(rf'\b(?:double|float|bool) ?(\**) ?{name}\b(?=[,)])',
                     signature)


def run(src, memory):
    """Carry out the kernel text `src` for one element.

    `memory`: by a parameter's name, the numbers of its element as they are
    stored, a flat array -- of one number for a scalar, which the kernel may
    take by value.  Returns the same after the kernel.

    The first work-item of a group has the element.  Where the text has a
    barrier the others run as well, up to each in turn: they copy an operator
    into shared memory together."""
    lines = [line.strip() for line in src.split('\n')]
    start = next((i for i, line in enumerate(lines) if line.endswith('{')
                  and 'sycl_explicit_simd' in line), None)
    if start is None:
        raise Unread('no explicit-vector kernel')
    held = {name: _Memory(name, values) for name, values in memory.items()}
    names = {'shared memory': _Memory('shared memory', [])}
    signature = ' '.join(lines[:start + 1])
    # an element, and that it is to be computed, for every section
    for name in re.findall(r'\b(?:numElements|flags)\d+\b', signature):
        names[name] = 1 if name.startswith('n') else [1]
    for name, m in held.items():
        found = parameter(name, signature)
        if found is None:
            raise Unread(f'no parameter {name}')
        p = _Pointer(m)
        names[name] = ([p] if found.group(1) == '**' else p if found.group(1)
                       else m.values[p.run(1)][0])
        names[f'{name}_extraOffset'] = 0
    body = lines[start + 1:]
    reserve = re.match(r'(?:\w+::)*slmReserve<(\d+) \* sizeof\(\w+\)>\(\);'
                       r'(?: (\{))?$', body[0])
    if reserve:
        names['shared memory'].values = np.full(int(reserve.group(1)), np.nan)
        body[0] = reserve.group(2) or ''
    depth, end = 1, 0
    while depth:
        depth += body[end].endswith('{') - body[end].startswith('}')
        end += 1
    body = body[:end - 1]
    count = 1
    if any(line.startswith('item.barrier(') for line in body):
        count = int(re.search(r'// launch: .* = block \d+x(\d+)x\d+',
                              src).group(1))
    group = [_Body(body, {**names, 'item': _Item(i, count)}).run(0, len(body))
             for i in range(count)]
    while group:
        group = [item for item in group if next(item, None) is not None]
    return {name: m.values for name, m in held.items()}


def _key(tensor):
    """What tells the tensors of a kernel apart: the alias, and the tensor
    itself where it has none, a temporary's or a number's."""
    return tensor.alias if tensor.alias is not None else id(tensor)


def deviations(descrs, gen, holds=None) -> dict:
    """The kernel of `gen` for one element against NumPy's evaluation of its
    products, `descrs`: for every tensor written but a temporary, by alias,
    the largest difference over the largest number NumPy has there.  `holds`
    says of each condition a product stands under, by the alias of its
    tensor, whether it holds."""
    holds = holds or {}
    tensors, operands = {}, {}
    for d in descrs:
        for m in d.matrix_list():
            tensors.setdefault(_key(m.tensor), m.tensor)
    for d in gen.descr_list:
        for op in d.operations():
            for m in [*op.matrix_list(), *op.side_reads()]:
                if not m.tensor.is_tmp and m.tensor.selection is None:
                    operands.setdefault(_key(m.tensor), m.tensor)
    rng = np.random.default_rng(11)
    arrays = {key: np.zeros(tuple(int(n) for n in t.shape) or (1,))
              for key, t in tensors.items()}
    kernel, memory = gen.get_kernel(), {}
    for key, t in {**tensors, **operands}.items():
        if t.is_tmp:
            continue
        own = [holds[key]] if key in holds else t.storage_values()
        stored = (rng.uniform(0.5, 1.5, t.storage_elements()) if own is None
                  else np.asarray(own, dtype=float))
        if key in arrays:
            for slot, cell in _cells(t).items():
                arrays[key][cell] = stored[slot]
        # numbers written into the code are no parameter
        if parameter(t.name, kernel):
            if key not in arrays and key not in holds:
                raise Unread(f'which tensor the parameter {t.name} is')
            memory[t.name] = stored

    def view(v):
        return None if v is None else {**_view(v), 'name': _key(v.tensor)}
    for d in descrs:
        if any(holds[c.tensor.tensor.alias] == c.negated
               for c in d.condition or ()):
            continue
        reference.apply({
            'dest': view(d.writes()), 'add': bool(d.add),
            'ops': [view(o) for o in d.ops],
            'target': [list(t) for t in d.target]}, arrays)
    after = run(kernel, memory)
    worst = {}
    for alias in dict.fromkeys(_key(d.writes().tensor) for d in descrs):
        if tensors[alias].is_tmp:
            continue
        found = [(after[operands[alias].name][slot],
                  float(np.reshape(arrays[alias][cell], -1)[0]))
                 for slot, cell in _cells(operands[alias]).items()]
        worst[alias] = furthest(found)
    return worst
