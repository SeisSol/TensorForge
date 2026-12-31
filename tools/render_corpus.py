# SPDX-FileCopyrightText: 2026 SeisSol Group
#
# SPDX-License-Identifier: MIT
"""Write what the generator makes of every case into a directory.

The tests keep no copy of the generated code.  Whether a change leaves it as
it was is asked of two trees: write both, and compare them.

    python3 tools/render_corpus.py NEW               # this tree
    python3 tools/render_corpus.py --rev HEAD OLD    # a git revision of it
    diff -r OLD NEW

A file is `<case>.<backend>.cpp` and holds the header, the launcher and the
kernel, each under its heading, or `FAILED: ` and what was raised.  The cases
are those of the tree that is written, with the options they ask for.
`tools/access_equiv.py` compares two such directories by the memory their
kernels touch, and `tools/syntax_check.py` gives one to the host's compiler.

    --tree DIR       another checkout instead of this one
    --backends LIST  of cuda, hip, acpp, oneapi and esimd, separated by
                     commas
    --cases REGEX    the cases whose name it finds
    -j N             processes, 8 by default
"""
import argparse
import importlib.util
import multiprocessing
import re
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent

BACKENDS = {'cuda': 'sm_86', 'hip': 'gfx90a', 'acpp': 'pvc', 'oneapi': 'pvc',
            'esimd': 'pvc'}

SECTIONS = {'base name': 'get_base_name', 'header': 'get_header',
            'launcher': 'get_launcher', 'kernel': 'get_kernel'}


def _load(path):
    spec = importlib.util.spec_from_file_location('case', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def kernel_of(path):
    """The kernel in a file this wrote, None where it says why there is
    none."""
    found = re.search(r'^// === kernel ===\n(.*)\Z', path.read_text(),
                      re.M | re.S)
    return found and found.group(1)


def render(case, backend):
    from tensorforge.common.context import Context
    from tensorforge.common.options import Options
    from tensorforge.generators.generator import Generator
    try:
        gen = Generator(case.descr_list(),
                        Context(arch=BACKENDS[backend], backend=backend,
                                fp_type=getattr(case, 'DTYPE', None),
                                options=Options(**getattr(case, 'OPTIONS', {}))),
                        attrs=getattr(case, 'ATTRS', None))
        gen.generate()
    except BaseException as raised:  # noqa: BLE001
        # `pir.BrokenRule` as well: the pool waits for the answer of a worker
        # that ends on one.
        return f'FAILED: {type(raised).__name__}: {raised}\n'
    return '\n'.join(f'// === {name} ===\n{getattr(gen, get)() or ""}\n'
                     for name, get in SECTIONS.items())


def _write(work):
    path, backends, wanted, out = work
    case = _load(path)
    if hasattr(case, 'descr_list') and re.search(wanted, case.NAME):
        for backend in backends:
            (out / f'{case.NAME}.{backend}.cpp').write_text(
                render(case, backend))


def _start(tree):
    sys.path.insert(0, str(tree / 'src'))


def write(tree, out, backends, wanted='', processes=8):
    """The cases of `tree`, by the generator of `tree`, into `out`."""
    out.mkdir(parents=True, exist_ok=True)
    work = [(path, backends, wanted, out)
            for path in sorted((tree / 'tests' / 'cases').rglob('*.py'))
            if not path.name.startswith('_')]
    # Processes of their own, which import that tree's generator and no other.
    with multiprocessing.get_context('spawn').Pool(
            processes, initializer=_start, initargs=(tree,)) as pool:
        pool.map(_write, work, chunksize=1)


def main(argv):
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('out', type=Path)
    parser.add_argument('--rev')
    parser.add_argument('--tree', type=Path, default=HERE)
    parser.add_argument('--backends', default=','.join(BACKENDS))
    parser.add_argument('--cases', default='')
    parser.add_argument('-j', type=int, default=8)
    args = parser.parse_args(argv)
    if args.out.exists() and any(args.out.iterdir()):
        parser.error(f'{args.out} is not empty')
    what = args.backends.split(','), args.cases, args.j
    if args.rev is None:
        write(args.tree.resolve(), args.out, *what)
    else:
        with tempfile.TemporaryDirectory() as tree:
            packed = subprocess.run(
                ['git', 'archive', args.rev, 'src', 'tests/cases'],
                cwd=args.tree, check=True, stdout=subprocess.PIPE).stdout
            subprocess.run(['tar', '-x', '-C', tree], input=packed, check=True)
            write(Path(tree), args.out, *what)
    files = list(args.out.iterdir())
    failed = [f.name for f in files if f.read_text().startswith('FAILED:')]
    print(f'{len(files)} kernels in {args.out}, {len(failed)} not generated'
          + ''.join(f'\n  {name}' for name in sorted(failed)))


if __name__ == '__main__':
    main(sys.argv[1:])
