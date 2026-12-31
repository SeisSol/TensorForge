# SPDX-FileCopyrightText: 2026 SeisSol Group
#
# SPDX-License-Identifier: MIT
"""An operand that each batch element chooses for itself out of a family
(`selection.Selection`): the member that a number of its own names, along the
family's last axes.
"""

import numpy as np
import pytest

from harness import syntax
from small_lists import N, Operations
from tensorforge.backend.symbol import Symbol, SymbolType
from tensorforge.common.basic_types import Addressing, Datatype, Residence
from tensorforge.common.exceptions import GenerationError
from tensorforge.common.matrix.boundingbox import BoundingBox
from tensorforge.common.matrix.tensor import SubTensor
from tensorforge.generators.generator import Generator
from tensorforge.plan import element_group as eg

SLOTS = {'multi_element': 'force', 'multi_element_fma': 'slots',
         'form_dispatch': 'off', 'ceiling_dispatch': 'off'}
#: The targets a choice is lowered for: kernels per element, and the slot
#: form where a warp holds several.
TARGETS = [('sm_86', {}), ('sm_90a', {'multi_element': 'off'}),
           ('gfx942', {}), ('pvc', {}), ('sm_90a', SLOTS)]
IDS = ['sm_86', 'sm_90a', 'gfx942', 'pvc', 'slots']
targets = pytest.mark.parametrize('arch,options', TARGETS, ids=IDS)

SHAPES = {'F': (N, N, 4), 'G': (N, N, 4, 3), 'k': (5,), 'sides': (4, 2)}
CHOICES = {'side': 4, 'turn': 3, 'kind': 5, 'sides': 3}


def _operations(constants='F G k', **given):
    return Operations(shapes=SHAPES, choices=CHOICES, constants=constants,
                      **given)


def _right(ops, arch, options, **run):
    """The kernel's numbers are NumPy's, and a warp holds several elements
    where that was asked for."""
    built = ops.build(arch, backend='hip' if arch.startswith('gfx')
                      else 'oneapi' if arch == 'pvc' else 'cuda', **options)
    if options is SLOTS:
        assert built.built._element_group is not None
    assert not ops.wrong_in(built, batch=9, **run)
    return built


PRODUCTS = {
    'on the left': lambda ops: ops.chosen('C', ('F', 'side'), 'B'),
    'on the right': lambda ops: ops.chosen('C', 'A', ('F', 'side')),
    'added': lambda ops: ops.chosen('C', ('F', 'side'), 'B', add=True),
    'from the second on': lambda ops: ops.chosen(
        'C', ('F', ('turn', (), 1)), 'B'),
    'by two numbers': lambda ops: ops.chosen('C', ('G', 'side', 'turn'), 'B'),
    'by one of several': lambda ops: ops.chosen(
        'C', ('F', ('sides', (1, 0))), 'B'),
    'copied': lambda ops: ops.chosen('C', ('F', 'side')),
    'scaled': lambda ops: ops.chosen('C', 'A', 'B', ('k', 'kind')),
}

#: Those a warp of several elements is not built for: a copy alone, and a
#: factor that is a number of the element's own without axes.
PER_ELEMENT = ('copied', 'scaled')


@pytest.mark.parametrize('datatype', [Datatype.F32, Datatype.F64])
@targets
@pytest.mark.parametrize('product', PRODUCTS)
def test_every_element_reads_the_member_it_names(product, arch, options,
                                                 datatype):
    ops = _operations(datatype=datatype)
    PRODUCTS[product](ops)
    if options is SLOTS and product in PER_ELEMENT:
        options = {}
    _right(ops, arch, options)


@targets
def test_the_neighbors_of_four_faces(arch, options):
    """What a face takes says a number of the element's for each: the member
    of one family by the neighbor's side, and of another by how it is
    turned."""
    names = [f'I{face}' for face in range(4)]
    ops = Operations(
        shapes={'R': (N, N, 4), 'P': (N, N, 3), 'sides': (4, 2)},
        choices={'sides': 3}, constants='R P', temporaries='S T')
    for face, name in enumerate(names):
        ops.chosen('S', ('R', ('sides', (face, 0))), name)
        if options is SLOTS:
            ops.chosen('Q', 'S', ('P', ('sides', (face, 1))), add=True)
            continue
        ops.chosen('T', ('P', ('sides', (face, 1))), 'S')
        ops.chosen('Q', 'T', f'A{face}', add=True)
    _right(ops, arch, options)


@targets
def test_a_family_of_the_element(arch, options):
    """Each element has members of its own, and chooses one of them."""
    ops = _operations(constants='')
    ops.chosen('C', ('F', 'side'), 'B')
    ops.chosen('D', ('F', 'side'), 'E', add=True)
    _right(ops, arch, options)


@targets
def test_one_number_for_the_whole_batch(arch, options):
    """The entry of the one buffer there is, at no element's place."""
    ops = _operations(constants='F sides')
    for dest, entry in (('C', (3, 1)), ('D', (0, 1)), ('E', (2, 0))):
        ops.chosen(dest, ('F', ('sides', entry)), 'B')
    _right(ops, arch, options)


@pytest.mark.parametrize('how', [
    {'argument_constants': True}, {'inline_constants': 1000}],
    ids=['by-value', 'literals'])
@pytest.mark.parametrize('arch,options', TARGETS[:3], ids=IDS[:3])
def test_a_family_that_a_product_reads_besides_stays_in_memory(arch, options,
                                                               how):
    """One product takes the member there is for all, another the element's:
    the address of that is computed from the parameter's, which numbers in
    the code or in the kernel's arguments have none of."""
    numbers = np.random.default_rng(3).random(SHAPES['F'])
    ops = _operations(numbers={'F': numbers})
    ops.chosen('C', 'A', ('F', 'side'))
    ops.chosen('D', 'A', ('F', 2))
    _right(ops, arch, {**options, **how})


@pytest.mark.parametrize('arch,options', TARGETS[:4], ids=IDS[:4])
def test_a_loop_over_the_faces_reads_a_member_a_trip(arch, options):
    """The runs of the kernel differ in the entry of the number alone."""
    ops = _operations(temporaries='S')
    for face in range(4):
        ops.chosen('S', ('F', ('sides', (face, 0))), 'B')
        ops.chosen('Q', 'S', 'A', add=True)
    built = _right(ops, arch, {**options, 'merge_variants': True})
    [loop] = built.kernel_info()['loops']
    assert loop['iterations'] == 4


@targets
def test_masked_elements_keep_what_they_have(arch, options):
    ops = _operations()
    ops.chosen('C', ('F', 'side'), 'B')
    _right(ops, arch, options, masked=(0, 5))


@pytest.mark.parametrize('arch,options', TARGETS[:4], ids=IDS[:4])
def test_under_a_condition(arch, options):
    ops = Operations('c', shapes=SHAPES, choices=CHOICES, constants='F')
    ops.chosen('C', ('F', 'side'), 'B', when='c')
    ops.chosen('C', ('F', 'side'), 'A', when='!c')
    _right(ops, arch, options)


@targets
def test_members_whose_numbers_are_known(arch, options):
    """The generator knows where one of the members has a number, and that
    alone: which one an element takes it does not."""
    draw = np.random.default_rng(1)
    numbers = np.zeros(SHAPES['F'])
    for member in range(4):
        rows = draw.permutation(N)[:5]
        numbers[rows, draw.integers(0, N - 1, 5), member] = draw.random(5)
    ops = _operations(numbers={'F': numbers})
    ops.chosen('C', ('F', 'side'), 'B')
    built = _right(ops, arch, options)
    member = built._descr_list[0].ops[0].tensor
    assert member.nonzero_pattern.mask.tolist() == (
        numbers != 0).any(axis=2).tolist()


# -- numbers in the code --------------------------------------------------- #


def _members(kind):
    """A family without a zero, one of few numbers, and one whose members
    begin at the fourth row."""
    draw = np.random.default_rng(1)
    numbers = draw.random(SHAPES['F'])
    if kind == 'few':
        for member in range(4):
            numbers[draw.permutation(N)[:5], :, member] = 0
    if kind == 'late':
        numbers[:3] = 0
    return numbers


@pytest.mark.parametrize('datatype', [Datatype.F32, Datatype.F64])
@targets
@pytest.mark.parametrize('kind', ['dense', 'few', 'late'])
@pytest.mark.parametrize('product', ['on the left', 'on the right',
                                     'from the second on', 'copied'])
def test_a_family_in_the_code(product, kind, arch, options, datatype):
    """Nobody passes it, and a member has an address: in a table of the
    generated file, under the name a parameter would have."""
    ops = _operations(numbers={'F': _members(kind)}, datatype=datatype,
                      residence={'F': Residence.CODE})
    PRODUCTS[product](ops)
    if options is SLOTS and product in PER_ELEMENT:
        options = {}
    built = _right(ops, arch, options)
    name, text = ops.tensors['F'].name, built.get_kernel()
    assert f'{name} = tf_op_' in text
    signature = built.get_launcher().split('{')[0]
    assert f' {name}' not in signature.replace('*', ' ')


@pytest.mark.parametrize('arch,options', TARGETS[:4], ids=IDS[:4])
def test_a_lane_ahead_of_the_first_member_s_rows_reads_zeros(arch, options):
    """Of a result and a member that are both stored from their third row on:
    the table begins with zeros for the two lanes ahead of it."""
    numbers = _members('dense')
    numbers[:2] = 0
    ops = _operations(numbers={'F': numbers},
                      stored={'F': ([2, 0, 0], [N, N, 4]),
                              'C': ([2, 0], [N, N])},
                      residence={'F': Residence.CODE})
    ops.chosen('C', ('F', 'side'), 'B')
    built = _right(ops, arch, options)
    head = Generator.COPY_HEAD
    assert f'{ops.tensors["F"].name} = &tf_op_' in built.get_kernel()
    [table] = [t for t in built.module_table_definitions() if ' tf_op_' in t]
    assert table.split('{')[1].split(', ')[:head] == ['0.0'] * head


def test_no_table_of_a_family_that_is_gathered():
    """Its numbers are in the tables of the gather already."""
    ops = Operations(
        shapes={'F': (ROWS, ROWS, 4), 'B': (ROWS, 5), 'C': (ROWS, 5)},
        choices=CHOICES, constants='F', numbers={'F': _few('weights')},
        residence={'F': Residence.CODE})
    ops.chosen('C', ('F', 'side'), 'B')
    built = _right(ops, 'sm_86', {})
    assert 'tf_op_' not in built.get_kernel()


@targets
@pytest.mark.parametrize('residence,known', [
    (Residence.CODE, True), (Residence.ARGUMENT, False),
    (Residence.ARGUMENT, True), (Residence.MEMORY, True)])
def test_one_number_wherever_it_is(residence, known, arch, options):
    """The one that chooses, the same for every element: in the code, passed
    as it is, or read from its address."""
    ops = _operations(constants='F side', residence={'side': residence},
                      numbers={'side': np.array(2)} if known else {})
    ops.chosen('C', ('F', 'side'), 'B')
    built = _right(ops, arch, options)
    read = f'{ops.tensors["side"].name}[' in built.get_kernel()
    assert read == (residence is Residence.MEMORY)


def test_a_family_in_the_code_is_copied_ahead():
    """By a warp that fetches its operands before it needs them."""
    ops = _operations(numbers={'F': _members('dense')},
                      residence={'F': Residence.CODE})
    ops.chosen('C', ('F', 'side'), 'B')
    built = _right(ops, 'sm_90a', {**SLOTS, 'multi_element_fma': 'warp'})
    assert built.built._element_group is not None
    assert '__pipeline_memcpy_async' in built.get_kernel()


@pytest.mark.skipif(syntax.compiler() is None, reason='no C++ compiler')
@pytest.mark.parametrize('kind', ['dense', 'few'])
@pytest.mark.parametrize('arch,backend', [
    ('sm_90a', 'cuda'), ('gfx942', 'hip'), ('pvc', 'oneapi'),
    ('pvc', 'esimd')])
def test_the_text_of_a_family_in_the_code_compiles(arch, backend, kind):
    ops = _operations(numbers={'F': _members(kind)},
                      residence={'F': Residence.CODE})
    for product in PRODUCTS.values():
        product(ops)
    built = ops.build(arch, backend=backend)
    result = syntax.check_kernel(built.get_kernel(), backend, 'chosen')
    assert result.ok, '\n'.join(result.errors())


# -- members with few numbers ---------------------------------------------- #

#: More rows than a slot of lanes has, and no whole number of slots.
ROWS = 40


def _few(kind, members=4, seed=3):
    """`members` matrices, `ROWS` by `ROWS`, of few numbers: `rows` with a one
    in every row, at a column of the row's own, `weights` with any number
    there, `uneven` with none to three numbers a row, and `alike` with 2.5 in
    the first column and a one behind it in every row."""
    draw = np.random.default_rng(seed)
    numbers = np.zeros((ROWS, ROWS, members))
    for member in range(members):
        for row, column in enumerate(draw.permutation(ROWS)):
            if kind == 'uneven':
                some = draw.permutation(ROWS)[:draw.integers(0, 4)]
                numbers[row, some, member] = draw.random(len(some)) + 0.1
            elif kind == 'alike':
                numbers[row, [0, draw.integers(1, ROWS)], member] = 2.5, 1
            else:
                numbers[row, column, member] = (
                    draw.random() + 0.1 if kind == 'weights' else 1)
    return numbers


PER_LANE = pytest.mark.parametrize('arch,options', TARGETS[:3], ids=IDS[:3])


def _read(built, tensor):
    """How often the kernel reads a cell of the operand `tensor`."""
    return built.get_kernel().count(f'glb_{tensor.name}[')


@pytest.mark.parametrize('datatype', [Datatype.F32, Datatype.F64])
@pytest.mark.parametrize('kind,tables', [
    ('rows', ['ellc']), ('weights', ['ellc', 'ellw']),
    ('uneven', ['ellc', 'ellw']), ('alike', ['ellc'])])
@PER_LANE
def test_a_member_of_few_numbers_is_gathered(arch, options, kind, tables,
                                             datatype):
    """Each lane takes the numbers of its own row, of the member its element
    names: the places and the numbers from tables that hold every member, and
    what all of them share from the text.  A wave that takes them out of its
    registers does it by the slot it finds them in, and has zeros to multiply
    by where a row has none there."""
    ops = Operations(
        shapes={'F': (ROWS, ROWS, 4), 'B': (ROWS, 5), 'C': (ROWS, 5)},
        choices=CHOICES, constants='F', numbers={'F': _few(kind)},
        datatype=datatype)
    ops.chosen('C', ('F', 'side'), 'B')
    built = _right(ops, arch, options)
    text = built.get_kernel()
    if arch.startswith('gfx'):
        tables = ['ellc', 'ellw']
    assert [t for t in ('ellc', 'ellw') if t in text] == tables
    assert not _read(built, built._descr_list[0].ops[0].tensor)
    # Nor is the family copied anywhere, which nothing reads.
    assert not _read(built, ops.tensors['F'])


@PER_LANE
def test_a_member_named_by_two_numbers_is_gathered(arch, options):
    """The first of them counted from the third member on."""
    ops = Operations(
        shapes={'G': (ROWS, ROWS, 6, 3), 'B': (ROWS, 5), 'C': (ROWS, 5)},
        choices=CHOICES, constants='G', numbers={
            'G': _few('weights', 18).reshape((ROWS, ROWS, 6, 3), order='F')})
    ops.chosen('C', ('G', ('side', (), 2), 'turn'), 'B')
    built = _right(ops, arch, options)
    assert not _read(built, built._descr_list[0].ops[0].tensor)


@PER_LANE
@pytest.mark.parametrize('masked', [(), (1, 4)], ids=['all', 'masked'])
def test_a_member_is_gathered_out_of_registers(arch, options, masked):
    """The rows of a product that registers hold, picked by one number, and
    the result's by another: SeisSol's neighboring flux takes the neighbor's
    trace so, by the side and by how the face is turned."""
    ops = Operations(
        shapes={'R': (ROWS, ROWS, 4), 'P': (ROWS, ROWS, 3), 'I': (ROWS, 5),
                'S': (ROWS, 5), 'T': (ROWS, 5), 'A': (5, 5), 'Q': (ROWS, 5)},
        choices=CHOICES, constants='R P', temporaries='S T',
        numbers={'R': _few('uneven'), 'P': _few('rows', 3, seed=8)})
    ops.chosen('S', ('R', 'side'), 'I')
    ops.chosen('T', ('P', 'turn'), 'S')
    ops.chosen('Q', 'T', 'A', add=True)
    built = _right(ops, arch, options, masked=masked)
    chosen = [d.ops[0].tensor for d in built._descr_list[:2]]
    assert not _read(built, chosen[0])
    assert [_read(built, chosen[1])] == [0]


@PER_LANE
def test_a_member_with_many_numbers_leaves_out_what_none_has(arch, options):
    """No gather, and no product where every member is zero."""
    numbers = np.random.default_rng(5).random((ROWS, ROWS, 4))
    numbers[:, 11:] = 0
    ops = Operations(
        shapes={'F': (ROWS, ROWS, 4), 'B': (ROWS, 5), 'C': (ROWS, 5)},
        choices=CHOICES, constants='F', numbers={'F': numbers})
    ops.chosen('C', ('F', 'side'), 'B')
    built = _right(ops, arch, options)
    assert 'ell' not in built.get_kernel()
    full = Operations(
        shapes={'F': (ROWS, 11, 4), 'B': (11, 5), 'C': (ROWS, 5)},
        choices=CHOICES, constants='F')
    full.chosen('C', ('F', 'side'), 'B')
    other = full.build(arch, backend='hip' if arch.startswith('gfx')
                       else 'cuda', **options)
    reads = [_read(kernel, kernel._descr_list[0].ops[0].tensor)
             for kernel in (built, other)]
    assert reads[0] == reads[1] > 0


def test_one_member_is_one_operand():
    """Two operations that choose alike read one tensor, under one name; and
    neither it nor its name is a parameter."""
    ops = _operations()
    ops.chosen('C', ('F', 'side'), 'B')
    ops.chosen('D', ('F', 'side'), 'A')
    ops.chosen('E', ('F', 'kind'), 'A')
    ops.chosen('H', ('F', ('side', (), 1)), 'A')
    built = ops.build('sm_90a', multi_element='off')
    first, second, *others = [d.ops[0].tensor for d in built._descr_list]
    assert first is second and first not in others
    assert first.addressing is Addressing.SELECTED
    assert [t.name for t in (first, *others)] == ['c0', 'c1', 'c2']
    assert len({t.alias for t in (first, *others)}) == 3
    passed = [name for name, *_ in built._host_params()]
    assert {tensor.name for tensor in ops.tensors.values()} <= {*passed}
    assert not [name for name in passed if name.startswith('c')]


@pytest.mark.parametrize('shape,held', [
    ((8, 8, 4), 64), ((8, 3, 4), 32), ((4, 3, 4), 16), ((5, 7, 4), 4)])
def test_a_member_starts_where_the_steps_between_them_leave_it(shape, held):
    """The caller's promise is about the family, of which each member begins
    as many numbers on as one has."""
    ops = Operations(shapes={'F': shape, 'B': (shape[1], N), 'C': (shape[0],
                                                                   N)},
                     choices=CHOICES, constants='F', alignment=64,
                     datatype=Datatype.F32)
    ops.chosen('C', ('F', 'side'), 'B')
    built = ops.build('sm_90a', multi_element='off')
    member = built._descr_list[0].ops[0].tensor
    assert Symbol('glb_c0', SymbolType.Global,
                  member).linear_align_bytes() == held
    assert not ops.wrong_in(built, batch=9)


# -- what is refused ------------------------------------------------------- #


def _choose(ops, name, axis, by=None, extent=1):
    """`C = name[..] B`, `name` chosen along `axis` by the number `by`."""
    ops.product('C', 'A', 'B')
    operation = ops.descriptions[0]
    ops._view(name)
    shape = list(ops._shape(name))
    upper, selectors = list(shape), [None] * len(shape)
    upper[axis], selectors[axis] = extent, by or ops._view('side')
    operation.ops[0] = SubTensor(
        ops.tensors[name], BoundingBox([0] * len(shape), upper),
        selectors=selectors)
    place = [0, -1, 0]
    place[axis] = -2
    rest = iter([0, -1])
    operation.target[0] = [-2 if n == axis else next(rest)
                           for n in range(len(shape))]
    operation.permute[0] = list(range(len(shape)))
    return ops


REFUSED = {
    'the first axis': (lambda: _choose(_operations(), 'F', 0),
                       'the members lie along the last axis'),
    'several members': (lambda: _choose(_operations(), 'F', 2, extent=2),
                        'has the extent one'),
    'a temporary': (lambda: _choose(_operations(temporaries='F'), 'F', 2),
                    'chosen from a temporary'),
    'no integer': (lambda: _choose(ops := _operations(), 'F', 2,
                                   ops._entry('x', (0,))), 'no integer'),
    'several numbers': (lambda: _choose(ops := _operations(), 'F', 2,
                                        ops._view('sides')), 'not one number'),
    'members passed by value': (
        lambda: _choose(_operations(residence={
            'F': Residence.ARGUMENT}), 'F', 2), 'passed by value'),
    'members that are not stored': (
        lambda: _choose(_operations(stored={
            'F': ([0, 0, 0], [N, N, 3])}), 'F', 2), 'leaves out members'),
}


@pytest.mark.parametrize('what', REFUSED)
def test_what_no_address_can_be_computed_for(what):
    build, why = REFUSED[what]
    with pytest.raises(GenerationError, match=why):
        build().build('sm_90a')


def test_a_result_is_not_chosen():
    ops = _operations(constants='')
    ops.product('C', 'A', 'B')
    ops._view('F')
    ops.descriptions[0].dest = SubTensor(
        ops.tensors['F'], BoundingBox([0, 0, 0], [N, N, 1]),
        selectors=[None, None, ops._view('side')])
    with pytest.raises(NotImplementedError, match='puts elsewhere'):
        ops.build('sm_90a')


def test_two_elements_are_not_stacked_over_two_members():
    ops = _operations()
    ops.chosen('C', ('F', 'side'), 'B')
    with pytest.raises(GenerationError, match='chosen out of a family'):
        ops.build('gfx942', backend='hip', stack_elements=2)


def test_the_backends_without_an_address_of_the_element():
    ops = _operations()
    ops.chosen('C', ('F', 'side'), 'B')
    with pytest.raises(GenerationError, match='selected addressing on'):
        ops.build('sm_86', backend='omptarget')
