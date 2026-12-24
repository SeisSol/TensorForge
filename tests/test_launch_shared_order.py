# SPDX-FileCopyrightText: 2026 SeisSol Group
#
# SPDX-License-Identifier: MIT
"""A kernel's dynamic shared memory is allowed before the occupancy query that
sizes its grid, and before the launch.

CUDA lets a kernel take more than 48 KB of dynamic shared memory only once
`cudaFuncAttributeMaxDynamicSharedMemorySize` is raised for it, and until then
`cudaOccupancyMaxActiveBlocksPerMultiprocessor` answers 0 blocks at such a size
(an RTX 3080 at 50000 B: 0 before, 2 after).  `launch_config_*` computes the
grid once, into a static, and on 0 falls back to one block per SM -- for good:
SeisSol's viscoelastic time derivatives, 51 to 97 KB, ran at half the
occupancy they had room for (GB200, 152 blocks where 304 fit).

Two halves, each pinned for every kernel of a launch cut at a grid barrier
(`kernel_<name>_launch<k>`, a `launch_config_*` of its own): the query's
function allows the size it asks about before it asks -- so that any caller of
`launch_config_*` is answered for the launch -- and the launcher allows it
before it launches, which is all there is where no query sizes the grid.
"""

import contextlib
import io
import re
import warnings

import pytest

from tensorforge.common.context import Context
from tensorforge.common.options import Options
from tensorforge.generators.generator import Generator

from test_launch_boundary import _barrier, _function, _module

#: Kernels over one element a multiplication, whatever a target's default is.
pytestmark = pytest.mark.usefixtures('per_element')

SET = 'cudaFuncSetAttribute({kernel}, cudaFuncAttributeMaxDynamicSharedMemorySize, '
QUERY = 'cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocksPerSM, {kernel}, '


def _launches(gen):
    """(kernel, launch_config function) of each launch, the first unsuffixed."""
    name = gen.get_base_name()
    count = len(gen.kernel_info().get('launches', [[0]]))
    suffixes = [''] + [f'_launch{k}' for k in range(1, count)]
    return [(f'kernel_{name}{s}', f'launch_config_{name}{s}') for s in suffixes]


def _argument(text, at, head):
    """The last argument of the call written at `at`, which starts `head`."""
    close = text.index(');', at)
    return text[at + len(head):close].rsplit(',', 1)[-1].strip()


def _query_order(gen):
    launcher = gen.get_launcher()
    for kernel, config in _launches(gen):
        body = _function(launcher, f'tensorforge::LaunchConfig {config}(')
        head_set, head_query = SET.format(kernel=kernel), QUERY.format(kernel=kernel)
        assert head_query in body, f'{config}: no occupancy query for {kernel}'
        assert head_set in body, f'{config}: {kernel} not allowed its shared memory'
        at_set, at_query = body.index(head_set), body.index(head_query)
        assert at_set < at_query, f'{config}: {kernel} allowed only after the query'
        allowed = _argument(body, at_set, head_set)
        asked = _argument(body, at_query, head_query)
        assert allowed == asked, f'{config}: allowed {allowed!r}, asked about {asked!r}'


def _one_section(arch='sm_90'):
    mod = _module()
    gen = Generator(mod.descr_list()[:1],
                    Context(arch=arch, backend='cuda', fp_type=mod.DTYPE,
                            options=Options()))
    with warnings.catch_warnings(), contextlib.redirect_stdout(io.StringIO()):
        warnings.simplefilter('ignore')
        gen.generate()
    return gen


class TestTheQuery:
    def test_each_launch_of_a_cut_kernel(self):
        gen = _barrier()
        assert len(_launches(gen)) == 2
        _query_order(gen)

    def test_one_launch(self):
        gen = _one_section()
        assert len(_launches(gen)) == 1
        _query_order(gen)

    def test_a_cooperative_launch(self):
        # Its grid has to be resident, and the query is what says how much is.
        gen = _barrier(cooperative_grid=True)
        assert gen.launch_config().cooperative
        _query_order(gen)

    @pytest.mark.parametrize('arch', ['sm_80', 'sm_100'])
    def test_on_other_generations(self, arch):
        _query_order(_barrier(arch=arch))


class TestTheLaunch:
    def test_each_kernel_is_allowed_its_shared_memory_before_it_launches(self):
        gen = _barrier()
        launcher = _function(gen.get_launcher(), f'void launcher_{gen.get_base_name()}(')
        for kernel, _ in _launches(gen):
            head_set = SET.format(kernel=kernel)
            assert head_set in launcher, f'the launcher does not allow {kernel} its shared memory'
            launch = re.search(rf'\b{re.escape(kernel)}<<<', launcher)
            assert launch is not None, f'{kernel} not launched'
            assert launcher.index(head_set) < launch.start(), \
                f'{kernel} launched before the launcher allows it its shared memory'
