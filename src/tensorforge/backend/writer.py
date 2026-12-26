# SPDX-FileCopyrightText: 2015 SeisSol Group
#
# SPDX-License-Identifier: MIT
# SPDX-FileContributor: Carsten Uphoff
# SPDX-FileContributor: David Schneller

import sys

from contextlib import contextmanager
from io import StringIO

class VarAlloc:
    def __init__(self):
        self.counter = -1
        #: The numbers of the objects the bodies create, apart from the
        #: values' (`IRBuilder.next_object_index`).
        self.objects = 0

    def alloc(self, prefix='v'):
        self.counter += 1
        return f'{prefix}{self.counter}'

    def next_index(self):
        """Hand out a raw index, so an IRBuilder can share this counter."""
        self.counter += 1
        return self.counter

    def last_number(self):
        """The last index handed out."""
        return self.counter

    def next_object_index(self):
        """Hand out an object's number: negative, counting down from -1."""
        self.objects -= 1
        return self.objects

    def mark(self):
        """Where the numbering stands, the values' and the objects'."""
        return self.counter, self.objects

    def skip(self, since, until):
        """Number on as if what was handed out between the marks `since` and
        `until` (`mark`) had been handed out once more: a body that is not
        built again, because it would come out the same, leaves the names
        behind it where building it would have put them."""
        self.counter += until[0] - since[0]
        self.objects += until[1] - since[1]

class Block:
  def __init__(self, writer, argument, foot=''):
    self.writer = writer
    self.argument = argument
    self.foot = foot
    #: Whether nothing was written inside, so that the block was left out
    #: whole, its head with it (`Writer.speculate`): what was to follow it
    #: -- an `else` -- follows nothing.
    self.elided = False

  def __enter__(self):
    space = ' ' if self.argument else ''
    self.writer.speculate(self.argument + space + '{')
    self.writer.indent += 1

  def __exit__(self, type, value, traceback):
    self.writer.indent -= 1
    self.elided = self.writer.speculateClear('}' + self.foot)

  def __call__(self, line):
    self.writer(line)


class MultiBlock:
  """Blocks one in the other.  `inside` are lines of the innermost: those it
  begins with, and those it ends with."""

  def __init__(self, writer, arguments, foot=None, inside=((), ())):
    self.writer = writer
    self.arguments = arguments
    self.inside = inside
    if foot is None:
      self.foot = [''] * len(self.arguments)
    else:
      self.foot = foot

  def __enter__(self):
    for arg in self.arguments:
      self.writer(arg + ' {')
      self.writer.indent += 1
    for line in self.inside[0]:
      self.writer(line)

  def __exit__(self, type, value, traceback):
    for line in self.inside[1]:
      self.writer(line)
    # Blocks are closed in reverse order, thus reverse footer
    for arg, foot in zip(self.arguments, reversed(self.foot)):
      self.writer.indent -= 1
      self.writer('}' + foot)


class Writer:
  def __init__(self, stream=sys.stdout, factor=2):
    self.stream = StringIO()
    self.indent = 0
    self.factor = 2
    self.alloc = VarAlloc()
    self.stack = []
    #: Functions of a line's text, applied in order to every line written
    #: while they are on the stack (`rewriting`): how the emitter spells the
    #: lane inside an anchored batch loop (`Options.sycl_lane_anchor`).
    self.rewrites = []

  @contextmanager
  def rewriting(self, rewrite):
    """Every line written inside, block heads included, passed through
    `rewrite` first."""
    self.rewrites.append(rewrite)
    try:
      yield
    finally:
      self.rewrites.pop()

  def _rewritten(self, line):
    for rewrite in self.rewrites:
      line = rewrite(line)
    return line

  def varalloc(self, prefix='v'):
    # TODO: maybe move out?
    return self.alloc.alloc(prefix)

  def get_src(self):
    return self.stream.getvalue()

  def mark(self) -> int:
    """Where the text stands: what is written from here on is `since` it."""
    return self.stream.tell()

  def since(self, mark: int) -> str:
    """What was written from `mark` on, as it stands."""
    return self.stream.getvalue()[mark:]

  def insert(self, mark: int, lines) -> None:
    """Write `lines` at `mark`, ahead of what was written since."""
    since = self.since(mark)
    self.stream.seek(mark)
    self.stream.truncate()
    for line in lines:
      self(line)
    self.raw(since)

  def raw(self, text: str) -> None:
    """`text` as it stands, its indentation in it (`since`)."""
    self.stream.write(text)

  def __enter__(self):
    self.out = open(self.stream, 'w+') if isinstance(self.stream, str) else self.stream
    return self

  def __exit__(self, type, value, traceback):
    if self.out is not sys.stdout:
      self.stream.close()
    self.out = None

  def __call__(self, code):
    white_spaces = (' ' * self.factor) * self.indent
    for substack in self.stack:
      for deferred in substack:
        self.stream.write(deferred)
    self.stack = []
    for line in code.splitlines():
      self.stream.write(white_spaces + self._rewritten(line) + '\n')

  def speculate(self, code):
    white_spaces = (' ' * self.factor) * self.indent
    substack = []
    for line in code.splitlines():
      substack += [white_spaces + self._rewritten(line) + '\n']
    self.stack += [substack]

  def speculateClear(self, code):
    """Close what `speculate` opened: with `code` where anything was written
    since, and by leaving the head out where nothing was -- which it says,
    True."""
    if len(self.stack) > 0:
      self.stack.pop()
      return True
    self(code)
    return False

  def new_line(self):
    self.__call__('')

  def Emptyline(self):
    self.stream.write('\n')

  def Block(self, text):
    return Block(self, text)

  def Scope(self):
    return Block(self, '')

  def If(self, expression, uniform=None, guard=None):
    # `uniform` and `guard` are what the IR builder records for a raw head;
    # text has no use for them.
    return Block(self, 'if ({})'.format(expression))

  def For(self, argument, unroll=False, uniform=None, batch=False):
    # `unroll` is `True` for the bare pragma or a count for `#pragma unroll N`;
    # see `pir.build._unroll_pragma`, which both writers share.
    from tensorforge.backend.pir.build import _unroll_pragma
    return Block(self, '{}for ({})'.format(_unroll_pragma(unroll), argument))

  def While(self, argument):
    return Block(self, 'while ({})'.format(argument))

  def AnonymousScope(self):
    return Block(self, '')

  def Expression(self, expression):
    return self.__call__("{};".format(expression))

  def Function(self, name, arguments='', returnType='void', const=False):
    return Block(self, '{} {}({}){}'.format(returnType, name, arguments, ' const' if const else ''))

  def Comment(self, text):
    return self.__call__("// {}".format(text))

  def Pragma(self, name):
    return self.__call__("#pragma {}".format(name))
