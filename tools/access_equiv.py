# SPDX-FileCopyrightText: 2026 SeisSol Group
#
# SPDX-License-Identifier: MIT
"""Did this refactor change *which* memory gets touched?

A comparison of the text answers "did the source change", which during a
migration is almost always yes and almost never the question.  Removing the
pin from an address, for one, renumbers every SSA value after it and lets the
emitter inline single-use addresses into their loads, so::

    int32_t v199_a = v197_i0 + v198_i1;
    float v200_data = r2[v199_a];

becomes::

    float v201_data = r2[(v197_i0 + v198_i1)];

Two spellings, one access.  Reviewing thousands of those by eye is how a real
change gets waved through in the middle of them.

So: expand every SSA name in every subscript transitively down to leaves ---
loop variables, thread indices, literals --- canonicalize, and compare the
resulting multiset of ``(base, address)`` pairs against another tree's.  If it
matches, the refactor moved names and not memory.

Canonicalized away, because a migration produces all three and none of them is
a change in behavior:

* renumbering --- names are replaced by order of first appearance
* parenthesization --- ``ast.unparse`` gives a minimal-paren form
* ``0 + x`` and ``1 * x`` --- what folding does once the address is foldable

Deliberately *not* canonicalized: associativity and distribution.  ``a*(b+c)``
and ``a*b + c`` stay different, because on an address they usually are.

    python3 tools/render_corpus.py --rev HEAD OLD --backends cuda,hip
    python3 tools/render_corpus.py NEW --backends cuda,hip
    python3 tools/access_equiv.py OLD NEW
    python3 tools/access_equiv.py -v OLD NEW     # show matching targets too

Exit status is 1 when anything differs, so it can gate a commit.
"""
import ast
import re
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from render_corpus import kernel_of  # noqa: E402

#: The backends whose subscripts it reads: an explicit vector has none, its
#: accesses are calls.
BACKENDS = ('hip', 'cuda')

# `T name = expr;` -- the definitions an address is built from.  A loop header
# does not match: it ends in `{`, not `;`.  That is what keeps a loop variable
# a *leaf*, which it has to be --- expanding it to its initial value would
# claim every iteration reads iteration zero, and hide an off-by-one.
DEF = re.compile(r'^\s*(?:const\s+)?'
                 r'(?:int32_t|unsigned|float|double|auto|size_t)\s+'
                 r'(v\d+_\w+)\s*=\s*(.+?);\s*$')
ACC = re.compile(r'(\w+)\[([^\[\]]*)\]')
NAME = re.compile(r'v\d+_(\w+)')

_INTRINSIC = (('threadIdx.x', 'TIDX'), ('threadIdx.y', 'TIDY'),
              ('threadIdx.z', 'TIDZ'), ('blockIdx.x', 'BIDX'),
              ('blockIdx.y', 'BIDY'), ('blockDim.x', 'BDIMX'))

# `32_i32` and `0u` are C++ literals with a type suffix and Python syntax errors.
# The suffix carries no address information, so strip it rather than letting the
# expression fall back to a flat-text comparison -- text is sensitive to
# exactly the parenthesization this tool exists to see past.
_SUFFIX = re.compile(r'\b(\d+)(?:_[iu]\d+|u)\b')


def _ternaries(text):
    """C's `c ? a : b` spelled as Python's `(a if c else b)`.

    A predicated read takes its guard into the address rather than around
    the access -- `s1[g ? (i) : (0)]` -- so the conditional is part of what
    an access is.  Right-associative, as in C, and converted per parenthesized
    level, which is where the generated code puts one: `(g ? x : y) * 256`.
    """
    def split(part):
        # the `?` at this level, and the `:` that closes it past any nested pair
        depth = nested = 0
        q = None
        for i, ch in enumerate(part):
            if ch == '(':
                depth += 1
            elif ch == ')':
                depth -= 1
            elif depth == 0 and ch == '?':
                if q is None:
                    q = i
                else:
                    nested += 1
            elif depth == 0 and ch == ':' and q is not None:
                if nested:
                    nested -= 1
                else:
                    return q, i
        return None

    def groups(part):
        # every parenthesized group converted on its own
        out, i = [], 0
        while i < len(part):
            if part[i] != '(':
                out.append(part[i])
                i += 1
                continue
            depth, j = 0, i
            while True:
                depth += {'(': 1, ')': -1}.get(part[j], 0)
                if depth == 0:
                    break
                j += 1
            out.append('(' + convert(part[i + 1:j]) + ')')
            i = j + 1
        return ''.join(out)

    def convert(part):
        found = split(part)
        if found is None:
            return groups(part)
        q, c = found
        return (f'({convert(part[q + 1:c])} if {convert(part[:q])} '
                f'else {convert(part[c + 1:])})')

    return convert(text) if '?' in text else text


class _Fold(ast.NodeTransformer):
    """The identities an unpinned address folds on its own."""

    def visit_BinOp(self, node):
        self.generic_visit(node)
        lhs, rhs = node.left, node.right

        def is_(n, k):
            return isinstance(n, ast.Constant) and n.value == k

        if isinstance(node.op, ast.Add):
            if is_(lhs, 0):
                return rhs
            if is_(rhs, 0):
                return lhs
        if isinstance(node.op, ast.Mult):
            if is_(lhs, 1):
                return rhs
            if is_(rhs, 1):
                return lhs
        return node


def _expand(expr, defs, depth=0):
    """Substitute definitions until only leaves remain."""
    if depth > 64:              # a cycle would mean the source is not SSA
        return expr
    return re.sub(
        r'v\d+_\w+',
        lambda m: (f'({_expand(defs[m.group(0)], defs, depth + 1)})'
                   if m.group(0) in defs else m.group(0)),
        expr)


def _canon_expr(expr):
    """Minimal-paren form with the identity terms folded.

    One fold pass suffices: `NodeTransformer` rewrites bottom-up, so a nested
    `0 + (0 + x)` collapses on the way out.
    """
    text = _SUFFIX.sub(r'\1', expr)
    for c, py in _INTRINSIC:
        text = text.replace(c, py)
    text = _ternaries(text)
    try:
        tree = _Fold().visit(ast.parse(text, mode='eval'))
    except SyntaxError:
        # Deliberately loud.  The quiet alternatives -- fall back to comparing
        # flat text, or drop the entry -- both end with the tool reporting
        # "identical" for a file whose strangest accesses it silently stopped
        # looking at, and its whole value is that its answer licenses not
        # reading the diff.  A construct it cannot parse is a gap in the tool,
        # and should read as one.
        raise ValueError(
            f'cannot parse the subscript {expr!r} (as {text!r}). Extend '
            f'_SUFFIX or _INTRINSIC rather than letting this pass silently')
    return ast.unparse(ast.fix_missing_locations(tree))


def accesses(src):
    """Multiset of ``(base, expanded address)`` over one generated kernel."""
    defs = {}
    for line in src.splitlines():
        m = DEF.match(line)
        if m:
            defs[m.group(1)] = m.group(2)

    renames = {}

    def canon_names(text):
        def rename(m):
            renames.setdefault(m.group(0), f'N{len(renames)}_{m.group(1)}')
            return renames[m.group(0)]
        return NAME.sub(rename, text)

    out = Counter()
    for line in src.splitlines():
        for base, index in ACC.findall(line):
            if not index.strip():
                continue                  # `float sh[];` is a declaration
            out[(canon_names(base),
                 canon_names(_canon_expr(_expand(index, defs))))] += 1
    return out


def main(argv):
    verbose = '-v' in argv
    rest = [a for a in argv if a != '-v']
    if len(rest) != 2:
        print(__doc__)
        return 2
    old, new = map(Path, rest)

    differ, same, skipped = [], 0, []
    for path in sorted(new.glob('*.cpp')):
        name, backend = path.name.split('.')[:2]
        if backend not in BACKENDS:
            continue
        # The kernel alone: the header and the launcher have a `block[3]` and
        # a `grid[3]`, which read like subscripts and are no accesses of it.
        before, after = (kernel_of(p) if p.exists() else None
                         for p in (old / path.name, path))
        if before is None or after is None:
            skipped.append(f'{name}/{backend} (not generated in both)')
            continue
        before, after = accesses(before), accesses(after)
        if before == after:
            same += 1
            if verbose:
                print(f'  ok    {name}/{backend} '
                      f'({sum(after.values())} accesses)')
        else:
            differ.append((name, backend, before - after, after - before))

    for name, backend, gone, added in differ:
        print(f'{name}/{backend}: '
              f'{sum(gone.values())} only in {old}, '
              f'{sum(added.values())} only in {new}')
        for (b, e), n in list(gone.items())[:6]:
            print(f'    was {n}x {b}[{e}]')
        for (b, e), n in list(added.items())[:6]:
            print(f'    now {n}x {b}[{e}]')

    print(f'\n{old} to {new}: {same} targets identical, {len(differ)} differ'
          + (f', {len(skipped)} skipped' if skipped else ''))
    if skipped and verbose:
        for s in skipped:
            print(f'  skipped {s}')
    return 1 if differ else 0


if __name__ == '__main__':
    sys.exit(main(sys.argv[1:]))
