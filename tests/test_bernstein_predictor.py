# SPDX-FileCopyrightText: 2026 SeisSol Group
#
# SPDX-License-Identifier: MIT
"""The Bernstein basis' predictor, SeisSol's gpu_derivative under
BASIS=bernstein (`fixtures/seissol/bernsteinkernels.json.xz`), in the slot
form: `dQ(0) = Q`, each order's derivative mixed by the stars and raised by
kDivMTDegree, then Horner's two sums over the orders -- the time integral,
`I = power(0) Q; I += elevateDegree x taylorSum_1`, and the volume,
`Q += elevateDegree x volumeSum_1`.  Phased where `_steps` closed its steps,
the volume's sums ran in the time integral's phase and the phase into `Q`
read them from another: refused.

Checked: the phases by data flow (`_feeding`) on the order SeisSol hands over
-- the volume's sums wait for `Q`'s phase; a step left out that would read a
later value keeps its run whole; an assignment ends what the steps before it
fed -- the copy after the raise (`_raised_first`): the time integral's copy
in its phase, the raise assigning and the copy adding, the section the one of
the two terms swapped in the description, the Taylor expansion in its own
order; `auto` where GB200 measured it (`LANES_ONLY_CHOICES`) and the rounds it
dispatches by; the slot form, and the lanes form forced, against the
per-element kernel and NumPy on the host oracle.  CPU only."""

from __future__ import annotations

import copy

import pytest

import test_form_dispatch as fd
import test_multi_element as me
import test_nodal_corrector as corrector
import test_nodal_predictor_oracle as npo
from harness.element_group import every
from tensorforge.generators import element_group as eg

DERIVATIVE = 'gpu_derivative'
SLOTS = {'multi_element': 'force', 'multi_element_fma': 'slots'}
FORMS = {'slots': SLOTS, 'lanes': corrector.LANES}


def _description(system='elastic', order=6, precision='s'):
    return copy.deepcopy(fd._fixture()[f'{DERIVATIVE}/{system}-o{order}-'
                                       f'{precision}'])


def _section(d):
    return fd._section(corrector._read(d))


def _unswapped(monkeypatch):
    """The order SeisSol hands over, the copy ahead of the raise."""
    monkeypatch.setattr(every, '_raised_first',
                        lambda products: list(products))


class _T:
    """A tensor of `_S`."""

    def __init__(self, alias, tmp=True):
        self.alias, self.is_tmp = alias, tmp


class _S:
    """A step as `_feeding` reads it."""

    def __init__(self, dest, reads, assigns=True):
        self.dest, self._reads, self.assigns = dest, reads, assigns

    def reads(self):
        return list(self._reads)


X, Y, A, B, OUT = (_T('x', False), _T('y', False), _T('a'), _T('b'),
                   _T('Q', False))


# -- the phases by data flow --------------------------------------------------- #

def test_an_output_s_phase_takes_the_steps_it_reads_through():
    s1, s2, s3 = _S(A, [X]), _S(B, [X]), _S(OUT, [A], assigns=False)
    assert every._feeding([s1, s2, s3]) == {id(s1), id(s3)}


def test_an_assignment_ends_what_the_steps_before_it_fed():
    s1, s2, s3 = _S(A, [X]), _S(A, [Y]), _S(OUT, [A], assigns=False)
    assert every._feeding([s1, s2, s3]) == {id(s2), id(s3)}


def test_a_step_left_out_that_reads_a_later_value_keeps_the_run_whole():
    """`b = a` before `a` is assigned again: moved behind, it would read
    the later `a`."""
    s1, s2, s3 = _S(A, [X]), _S(B, [A]), _S(A, [Y])
    s4 = _S(OUT, [A], assigns=False)
    assert every._feeding([s1, s2, s3, s4]) == {
        id(s) for s in (s1, s2, s3, s4)}


ORDERS = [('elastic', 4, 's'), ('elastic', 6, 's'), ('elastic', 6, 'd'),
          ('elastic', 8, 's'), ('acoustic', 6, 's')]
ORDER_IDS = [f'{s}-o{o}{p}' for s, o, p in ORDERS]


@pytest.mark.parametrize('system,order,precision', ORDERS, ids=ORDER_IDS)
def test_the_volume_s_sums_wait_for_q_s_phase(monkeypatch, system, order,
                                              precision):
    """In the order SeisSol hands over: the copies, an order a phase, the
    time integral's Horner sums and `I`, the volume's and `Q` -- and the
    slot form plans it."""
    _unswapped(monkeypatch)
    section = _section(_description(system, order, precision))
    phases = section.phases()
    assert [ph.main[-1].dest.alias if ph.main else None for ph in phases] == (
        [None] + [f'dQ({k})' for k in range(1, order)] + ['I', 'Q'])
    assert all(s.dest.alias.startswith('taylorSum_')
               for s in phases[-2].main[:-1])
    assert all(s.dest.alias.startswith('volumeSum_')
               for s in phases[-1].main[:-1])
    plan, why = eg.slots_plan(section, me._context('sm_100a', precision,
                                                   **SLOTS))
    assert plan is not None, why


# -- the copy after the raise --------------------------------------------------- #

@pytest.mark.parametrize('system,order,precision', ORDERS, ids=ORDER_IDS)
def test_the_time_integral_s_copy_runs_in_its_phase(system, order, precision):
    """`I`'s copy of `Q` no longer in the copies' phase ahead of the orders:
    a scale of `I`'s own phase, after the raise."""
    phases = _section(_description(system, order, precision)).phases()
    assert [s.dest.alias for s in phases[0].scales] == ['dQ(0)']
    phase = next(ph for ph in phases
                 if ph.main and ph.main[-1].dest.alias == 'I')
    assert [s.dest.alias for s in phase.scales] == ['I']


def test_the_raise_assigns_and_the_copy_adds():
    section = _section(_description())
    into = [(s.kind, s.assigns) for s in section.steps if s.dest.alias == 'I']
    assert into == [(eg.Kind.OPERATOR, True), (eg.Kind.SCALE, False)]


def _swapped(d):
    """The two terms of `I`'s last sum swapped in the description, the add
    flags with them: what SeisSol's hornerTaylor writes with `raised + first`
    (BP1's `sw`)."""
    d = copy.deepcopy(d)
    ops = d['operations']
    c = next(n for n, op in enumerate(ops)
             if op['result']['name'] == 'I' and len(op['args']) == 1)
    assert ops[c + 1]['result']['name'] == 'I' and len(ops[c + 1]['args']) == 2
    ops[c + 1]['linear']['add'] = False
    ops[c]['linear']['add'] = [0, 1]
    ops[c], ops[c + 1] = ops[c + 1], ops[c]
    return d


@pytest.mark.parametrize('system', ['elastic', 'acoustic'])
def test_the_section_is_the_one_of_the_terms_swapped_in_the_description(
        system):
    """The section the slot form lowers (`GroupSection.shape`, what two
    classifications of one section agree on) is the one of the description
    BP1 measured as `sw` -- the kernels differ in the operands' numbering
    alone, which follows the description's order."""
    d = _description(system)
    ours, theirs = _section(d), _section(_swapped(d))
    assert ours.shape() == theirs.shape()
    assert [ph.main[-1].dest.alias if ph.main else None
            for ph in ours.phases()] == [ph.main[-1].dest.alias if ph.main
                                         else None
                                         for ph in theirs.phases()]
    assert eg.plan_form(eg.plan(corrector._read(d), me._context(
        'sm_100a', 's', **SLOTS))) == 'slots'


def test_the_taylor_expansion_keeps_its_order():
    """Its `I = dQ(0); I += elevateDegree x taylorExpansion_1` is the same
    pair, in a section that reads nothing and then adds into it: the order
    its slot form was measured in."""
    section = corrector._section(corrector._description(
        'bernstein', 6, 's', 'gpu_derivativeTaylorExpansion'))
    into = [(s.kind, s.assigns) for s in section.steps if s.dest.alias == 'I']
    assert into == [(eg.Kind.SCALE, True), (eg.Kind.OPERATOR, False)]


# -- auto, and the dispatch ------------------------------------------------------ #

#: Predictors on a target, and up to how many rounds of the per-element kernel
#: the launcher takes that instead of the slot form; None where `auto` builds
#: the per-element kernel alone.
AUTO = [('elastic', 4, 's', 'sm_100a', 0),
        ('elastic', 6, 's', 'sm_100a', 0),
        ('acoustic', 6, 's', 'sm_100a', 1),
        ('elastic', 8, 's', 'sm_100a', 0),
        ('elastic', 6, 'd', 'sm_100a', 0),
        ('elastic', 4, 's', 'sm_90a', 0),
        ('acoustic', 6, 's', 'sm_90a', 1),
        ('elastic', 6, 's', 'sm_90a', 0),
        ('elastic', 6, 'd', 'sm_90a', 0),
        ('elastic', 8, 's', 'sm_90a', 0),
        ('elastic', 6, 's', 'sm_120', None),
        ('acoustic', 6, 's', 'sm_120', None)]


@pytest.mark.parametrize('system,order,precision,arch,rounds', AUTO,
                         ids=[f'{s}-o{o}{p}-{a}' for s, o, p, a, _ in AUTO])
def test_auto_takes_the_predictor_where_it_was_measured_to_win(
        system, order, precision, arch, rounds):
    """The slot form on GB200 and GH200, of the elastic predictor for every
    batch; per element elsewhere at these orders -- by the predictor's own
    rows, which the reason names (every order's: `test_nodal_corrector`)."""
    context = me._context(arch, precision, multi_element='auto')
    section = _section(_description(system, order, precision))
    group, why = eg.auto_plan(section, context)
    if rounds is None:
        assert group is None and '(`LANES_ONLY_CHOICES`)' in why
        return
    assert eg.plan_form(group) == 'slots', why
    assert '(LANES_ONLY_CHOICES)' in group.form_note
    row = eg.dispatch_choice(section, context, 'slots')
    assert (0 if row is None else row.rounds) == rounds


def test_the_predictor_dispatches_up_to_its_rounds():
    """Up to one round of the per-element kernel the acoustic one at o6,
    past it the slot form (`test_form_dispatch` runs the launcher); the
    elastic one at o4 the slot form alone."""
    gen = fd._built(DERIVATIVE, 'acoustic')
    info = gen.kernel_info()['dispatch']
    assert info['rounds'] == 1 and 'launch' in info
    assert ('(LANES_ONLY_CHOICES: the acoustic predictor at o6 to '
            in gen.get_kernel())
    gen = fd._built(DERIVATIVE, 'elastic', order=4)
    assert eg.plan_form(gen.built._element_group) == 'slots'
    assert 'dispatch' not in gen.kernel_info()


# -- the oracle -------------------------------------------------------------------- #

#: The slot form; the lanes form, which the phases and the copy after the
#: raise let take the predictor too where it is forced (`auto` never does).
ORACLE = [('elastic', 4, 's', 'slots'), ('elastic', 6, 's', 'slots'),
          ('elastic', 6, 'd', 'slots'), ('elastic', 4, 's', 'lanes'),
          ('elastic', 6, 's', 'lanes')]
TOLERANCE = {'s': 1e-6, 'd': 1e-12}


@pytest.mark.oracle
@pytest.mark.parametrize('system,order,precision,form', ORACLE,
                         ids=[f'{s}-o{o}{p}-{f}' for s, o, p, f in ORACLE])
def test_the_form_against_the_per_element_kernel_on_the_oracle(
        system, order, precision, form):
    """Every output -- each order's derivative, the time integral and `Q`,
    read as the oracle filled it and added into -- against NumPy and
    against the per-element kernel, from one memory."""
    import numpy as np
    d = _description(system, order, precision)
    slots = me._generate(corrector._read(d), me._context('sm_90', precision,
                                                         **FORMS[form]))
    group = slots.built._element_group
    assert eg.plan_form(group) == form
    element = me._generate(corrector._read(d), me._context('sm_90', precision))
    count = group.elements + 7
    tensors, inputs, scalars, after = me._on_the_oracle(slots, count)
    d_tensors, d_inputs, d_scalars, d_after = me._on_the_oracle(element, count)
    assert sorted(inputs) == sorted(d_inputs) and scalars == d_scalars
    descrs = corrector._read(d)
    want = me._reference_all(descrs)(inputs, scalars)
    assert sorted(want) == sorted(['I', 'Q'] + [f'dQ({k})'
                                                for k in range(order)])
    masks = npo._written(descrs)
    for alias in want:
        got, theirs = after(tensors[alias]), d_after(d_tensors[alias])
        for e in range(count):
            ref = want[alias][e][masks[alias]]
            scale = np.abs(ref).max() or 1.0
            for name, value in ((form, got[e]), ('element', theirs[e])):
                error = np.abs(value[masks[alias]] - ref).max() / scale
                assert error <= TOLERANCE[precision], (alias, e, name, error)
