# SPDX-FileCopyrightText: 2026 SeisSol Group
#
# SPDX-License-Identifier: MIT
"""What the censuses share: the kernels they look at, and what came of them.

A census wraps something of the generator, has it generate the cases of
`tests/cases`, and counts what passes by.  A case that does not generate must
not end it, and must not go unseen either: where the wrapped thing has changed
its shape, every case raises inside the wrapper, and what is left is a count
of nothing that looks like a count.  So `builds` closes with a line that says
how many kernels there were and how many generated, and names the others.

Each of them goes over all cases, which takes some of them half an hour, or
over what it is asked for:

    --every N              one case in N, beginning with the first
    --target BACKEND/ARCH  a target in place of the census's own, repeatable
"""
import argparse
import contextlib
import importlib.util
import io
import sys
import warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / 'src'))

from tensorforge.common.context import Context            # noqa: E402
from tensorforge.common.options import Options            # noqa: E402
from tensorforge.generators.generator import Generator    # noqa: E402


def arguments(doc, targets):
    """The parser of a census, which may add arguments of its own; `targets`
    are those it looks at unless told otherwise."""
    parser = argparse.ArgumentParser(description=doc.strip().split('\n')[0])
    parser.add_argument('--every', type=int, default=1, metavar='N',
                        help='one case in N, beginning with the first')
    parser.add_argument('--target', dest='asked', action='append', default=[],
                        metavar='BACKEND/ARCH',
                        help=f'repeatable; {", ".join(targets)} by default')
    parser.set_defaults(own=targets)
    return parser


def _cases(every):
    found = []
    for path in sorted((ROOT / 'tests' / 'cases').rglob('*.py')):
        if path.name.startswith('_'):
            continue
        spec = importlib.util.spec_from_file_location('case', path)
        case = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(case)
        if hasattr(case, 'descr_list'):
            found.append(case)
    return found[::every]


def builds(args, **options):
    """Generate what `args` ask for, each case with the options it brings and
    these on top: the case, the target and the generator, None in place of the
    last where the case did not generate."""
    cases, targets = _cases(args.every), args.asked or args.own
    failed = []
    for case in cases:
        for target in targets:
            backend, arch = target.split('/')
            gen = None
            # What a build prints or warns about is not what a census counts.
            with contextlib.redirect_stdout(io.StringIO()), \
                    warnings.catch_warnings():
                warnings.simplefilter('ignore')
                try:
                    context = Context(
                        arch=arch, backend=backend,
                        fp_type=getattr(case, 'DTYPE', None),
                        options=Options(**{**getattr(case, 'OPTIONS', {}),
                                           **options}))
                    gen = Generator(case.descr_list(), context,
                                    attrs=getattr(case, 'ATTRS', None))
                    gen.generate()
                except Exception as raised:
                    gen = None
                    failed.append(f'{case.NAME} {target} '
                                  f'({type(raised).__name__})')
            yield case, target, gen
    asked = len(cases) * len(targets)
    print(f'corpus: {len(cases)} cases x {len(targets)} targets, '
          f'{asked - len(failed)} generated, {len(failed)} failed'
          + ''.join(f'\n  did not generate: {name}' for name in failed))
