# SPDX-FileCopyrightText: 2026 SeisSol Group
#
# SPDX-License-Identifier: MIT
"""Does every kernel in a directory parse, and does every call in it resolve?

`hipcc -fsyntax-only` for people without hipcc: the kernels
`tools/render_corpus.py` wrote, on top of the declaration-only shims in
`tests/shim`, through `g++`.  Same machinery as `tests/tooling/test_syntax.py`,
which asks it of the tree it belongs to; this is for the kernels of another
one.

    python3 tools/render_corpus.py --rev HEAD~3 OLD
    python3 tools/syntax_check.py OLD                # all of them
    python3 tools/syntax_check.py OLD '*.hip.*'      # one backend
"""
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / 'tests'), str(HERE.parent / 'src')]
from harness import syntax  # noqa: E402
from render_corpus import kernel_of  # noqa: E402


def main(argv):
    if not argv:
        print(__doc__)
        return 2
    pattern = argv[1] if len(argv) > 1 else '*.cpp'
    cxx = syntax.compiler()
    if cxx is None:
        print('no host C++ compiler found (set TF_HOST_CXX to pick one)')
        return 2
    files = sorted(Path(argv[0]).glob(pattern))
    if not files:
        print(f'nothing matching {pattern!r} in {argv[0]}; '
              f'tools/render_corpus.py writes it')
        return 2

    def check(path):
        kernel = kernel_of(path)
        name = path.name[:-len('.cpp')]
        return name, kernel and syntax.check_kernel(
            kernel, name.split('.')[-1], name, cxx)

    with ThreadPoolExecutor(8) as ex:
        results = list(ex.map(check, files))

    kinds = Counter()
    for name, result in results:
        if result is None:
            kinds['skipped'] += 1
        elif result.ok:
            kinds['ok'] += 1
        elif syntax.known_bad(name):
            kinds['known'] += 1
            print(f'--- {name}: known, {syntax.known_bad(name)}')
        else:
            kinds['bad'] += 1
            print(f'--- {name}')
            for line in result.errors():
                print(f'    {line.strip()}')

    # `known` is reported apart from `ill-formed` for the same reason the
    # suite marks them xfail: standing failures are how a check stops being
    # read, and the day one of them starts compiling is a thing to notice, not
    # to miss in a count that was already red.
    print(f'\n--- {kinds["ok"]} well-formed, {kinds["bad"]} ill-formed, '
          f'{kinds["known"]} known-bad, {kinds["skipped"]} not generated '
          f'({Path(cxx).name}) ---')
    return 1 if kinds['bad'] else 0


if __name__ == '__main__':
    sys.exit(main(sys.argv[1:]))
