# SPDX-FileCopyrightText: 2026 SeisSol Group
#
# SPDX-License-Identifier: MIT
"""What the documentation says about the sources: its programs run, its links
lead somewhere, and the files, options and features that it names are there."""

from __future__ import annotations

import re

import pytest

from harness.places import ROOT
from tensorforge.common.options import registry

PAGES = sorted([ROOT / 'README.md', ROOT / 'tests' / 'README.md',
                ROOT / 'tools' / 'README.md', *(ROOT / 'docs').glob('*.md')])
OURS = [page for page in PAGES if page.parent.name not in ('tests', 'tools')]


def _name(page):
    return str(page.relative_to(ROOT))


@pytest.mark.parametrize('page', PAGES, ids=_name)
def test_every_link_leads_somewhere(page):
    for to in re.findall(r'\]\(([^)#\s]+)[^)]*\)', page.read_text()):
        if '://' not in to:
            assert (page.parent / to).exists(), to


@pytest.mark.parametrize('page', OURS, ids=_name)
def test_every_file_named_is_there(page):
    """A path in quotes, from the root of the repository or from the package."""
    for path in re.findall(r'`([\w./]+/[\w./]+)`', page.read_text()):
        assert any((place / path).exists() for place in
                   (ROOT, ROOT / 'src' / 'tensorforge')), path


def test_every_option_named_has_its_variable():
    page = (ROOT / 'docs' / 'options.md').read_text()
    rows = [[re.findall(r'`(\w+)`', cell) for cell in row.split('|')[1:3]]
            for row in re.findall(r'^\|.*\|$', page, re.M)]
    rows = [(names, variables) for names, variables in rows if names]
    assert rows
    for names, variables in rows:
        assert [registry()[name].env for name in names] == variables


@pytest.mark.parametrize('page', [page for page in OURS
                                  if '```python' in page.read_text()],
                         ids=_name)
def test_every_program_runs(page, capsys):
    for program in re.findall(r'```python\n(.*?)```', page.read_text(), re.S):
        exec(compile(program, str(page), 'exec'), {})
        assert capsys.readouterr().out.strip()
