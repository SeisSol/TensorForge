# SPDX-FileCopyrightText: 2026 SeisSol Group
#
# SPDX-License-Identifier: MIT
"""The bank-conflict model, against cases whose answer is known by hand.

A diagnostic that reports a number nobody can check is worse than none, and
this one has three places where a plausible shortcut disagrees with
arithmetic:

* reading the vector width out of `*(float4*)&tile[i]` with a pattern that
  only matches a single identifier measures every wide access as four bytes;
* deciding store-versus-load from whether the line begins with the buffer
  name takes every cast store, which never does, for a load;
* folding the element size and the access span into one number gives a
  `VectorT<float,4>` access a lane stride of 64 bytes rather than 16 --
  turning a conflict-free store into a reported 4-way.

Each of those makes the tool *over*-report, which is the direction that gets a
check ignored.  So the model is pinned here against hand-computed answers, and
the tool reads the same function.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest

TOOLS = Path(__file__).resolve().parent.parent / "tools"


def _tool():
    spec = importlib.util.spec_from_file_location(
        "bank_conflicts", TOOLS / "bank_conflicts.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["bank_conflicts"] = mod
    spec.loader.exec_module(mod)
    return mod


bc = _tool()


@pytest.mark.parametrize("expr,base,width,want,why", [
    ("0", 4, 1, 1,
     "every lane reads one address: a broadcast, and free"),
    ("threadIdx.x", 4, 1, 1,
     "32 consecutive floats are 32 banks"),
    ("threadIdx.x * 32", 4, 1, 32,
     "the classic column read of a 32-wide row-major tile: every lane in "
     "bank 0 with a different address"),
    ("threadIdx.x * 33", 4, 1, 1,
     "padding the row by one is what fixes a stride-32 column read"),
    ("threadIdx.x * 2", 4, 1, 2,
     "an even stride halves the banks reached"),
    ("threadIdx.x * 4", 4, 4, 1,
     "consecutive float4: eight lanes of sixteen bytes cover the bank width, "
     "and the hardware serves them in exactly that phase"),
    ("threadIdx.x", 8, 1, 1,
     "consecutive doubles: two banks each, still a bijection"),
    ("threadIdx.x * 2", 8, 1, 2,
     "stride-2 doubles collide, which is what double2 exists to fix"),
])
def test_the_model_agrees_with_arithmetic(expr, base, width, want, why):
    assert bc.ways(expr, base, width) == want, why


def test_the_mma_fragment_before_and_after_the_swizzle():
    """The measurement the swizzle rests on, kept where it can fail."""
    plain = "(threadIdx.x % 4) + (threadIdx.x / 4) * 8"
    swizzled = f"({plain}) ^ (((({plain}) >> 3)) & 7)"
    assert bc.ways(plain, 4, 1) == 2
    assert bc.ways(swizzled, 4, 1) == 1


def test_a_guard_narrows_the_lanes():
    """Counting inactive lanes into a bank is how a diagnostic cries wolf.

    The staging steps are guarded to a quarter or a half of the wave, so
    without this every one of them reports a conflict it does not have.
    """
    half = bc._lanes_under(["threadIdx.x < 16"])
    assert half == list(range(16))
    band = bc._lanes_under(["threadIdx.x >= 8 && threadIdx.x < 16"])
    assert band == list(range(8, 16))


def test_an_unreadable_guard_leaves_the_lanes_alone():
    """Over-reporting is recoverable; a silently narrowed lane set is not."""
    assert bc._lanes_under(["someRuntimeFlag"]) == list(range(bc.LANES))


def test_bounds_that_exclude_every_lane_leave_the_whole_wave():
    """Bounds the tool can read may still leave no lane, as a guard of a
    branch no lane takes does: the access is counted for the whole wave --
    over-reported, as an unreadable guard is -- rather than for nobody, which
    would leave it out of the census without a word."""
    assert bc._lanes_under(["threadIdx.x < 4", "threadIdx.x >= 8"]) \
        == list(range(bc.LANES))


def test_a_guarded_access_counts_only_the_lanes_under_its_guard():
    """The census reads the guards an access stands under (`accesses`): a
    stride of two over the first half of the wave meets each bank once, the
    same access over the whole wave twice."""
    source = ("float* tile = &arena[0];\n"
              "if (threadIdx.x < 16) {\n"
              "  float x = tile[threadIdx.x * 2];\n"
              "}\n"
              "float y = tile[threadIdx.x * 2];\n")
    got = [(len(lanes), bc.ways(bc._resolve(index, defs), base, width, lanes))
           for _n, index, base, width, _k, defs, lanes in bc.accesses(source)]
    assert got == [(16, 1), (32, 2)], got


def test_a_vector_cast_is_recognized():
    """The spelling the emitter actually produces, not the one a `float4`
    would have."""
    line = "*(tensorforge::VectorT<float, 4>*)&v59_atile[v225_a] = v224_q;"
    m = bc._CAST.search(line)
    assert m and bc._VECTOR_WIDTH.get(m.group(1).strip()) == 4


def test_a_cast_store_is_not_counted_as_a_load():
    line = "*(tensorforge::VectorT<float, 4>*)&tile[0] = q;"
    kinds = [k for _n, _i, _b, _w, k, _d, _l in bc.accesses(
        "float* tile = &arena[0];\n" + line)]
    assert kinds == ["store"], kinds


@pytest.mark.parametrize("expr,want,why", [
    ("(threadIdx.x < 8) ? threadIdx.x + 1 : threadIdx.x * 32", 24,
     "eight lanes walk a row past bank 0, and 24 read 24 addresses of it"),
    ("(threadIdx.x < 8) ? 3 : (threadIdx.x < 16) ? 35 : threadIdx.x", 2,
     "a chain of two: eight lanes read word 3 and the next eight word 35, "
     "one bank, and the rest a bank each"),
    ("(threadIdx.x < 16) ? (threadIdx.x < 8) ? 3 : 35 : threadIdx.x", 2,
     "the same three addresses, the inner choice ahead of the outer's colon"),
    ("((threadIdx.x >= 16) ? (threadIdx.x - 16) * 2 : threadIdx.x) + 1", 1,
     "inside a sum: both halves of the wave stay in one row of 32 words"),
])
def test_a_conditional_address_is_each_lanes_own_branch(expr, want, why):
    """A copy that reads its rows from two places spells the address as a
    conditional on the lane.  Neither side of the `?` is the address of the
    whole wave, and refusing it would leave the access uncounted."""
    assert bc.ways(expr, 4, 1) == want, why


def test_an_address_that_is_not_static_is_reported_not_guessed():
    with pytest.raises(bc.Unresolved):
        bc.ways("someRuntimeValue + threadIdx.x", 4, 1)


# --------------------------------------------------------------------------- #
# What the census has to see through
# --------------------------------------------------------------------------- #

def test_a_loop_variable_is_resolved_at_its_initializer():
    """An unresolved access is one the census does not count, which is a blind
    spot and not a caveat.

    Substituting the initializer is sound because these are bounds over tensor
    dimensions: every lane in the wave is on the same iteration, so the value
    shifts every lane's address by the same amount and the bank pattern is
    unchanged.  Anything lane-dependent reaches the address through
    `threadIdx`, which is substituted separately.
    """
    source = ("float* tile = &arena[0];\n"
              "for (int32_t i = 0; i < 6; i += 1) {\n"
              "  float x = tile[threadIdx.x + i * 16];\n"
              "}\n")
    got = [bc.ways(bc._resolve(index, defs), base, width, lanes)
           for _n, index, base, width, _k, defs, lanes in bc.accesses(source)]
    assert got == [1], got


def test_an_identifier_that_is_not_a_generator_name_is_still_substituted():
    """Matching only `v{n}` names, `_resolve` would leave a definition sitting
    in the table unused because the variable is called `i`."""
    assert bc._resolve('i * 16', {'i': '0'}) == '(0) * 16'


@pytest.mark.parametrize("expr", [
    "threadIdx.x + threadIdx.y * blockDim.x",
    "threadIdx.x + blockIdx.x * 32",
])
def test_the_warp_uniform_builtins_do_not_stop_the_census(expr):
    """They shift every lane's address equally, so they cannot create or
    remove a conflict -- and refusing the access would leave it uncounted."""
    assert bc.ways(expr, 4, 1) == 1


def test_a_genuinely_unknown_symbol_is_still_refused():
    """The point is to resolve what is knowable, not to guess."""
    with pytest.raises(bc.Unresolved):
        bc.ways("someRuntimeValue + threadIdx.x", 4, 1)


def test_a_member_access_is_not_a_substitutable_name():
    """`threadIdx.x` ends in an identifier that a word boundary matches, so a
    resolver that substituted there would rewrite the thread index into
    whatever `x` is -- and where `x` is defined through `threadIdx.x`, into a
    self-referential expression nested as deep as the substitution goes."""
    assert bc._resolve('threadIdx.x + i', {'x': '99', 'i': '0'}) \
        == 'threadIdx.x + (0)'


def test_a_loaded_value_is_not_an_address_expression():
    """`float x = tile[...]` defines `x` from memory, not from the lane.
    Substituting it into an address produces something that is neither."""
    source = ("float* tile = &arena[0];\n"
              "float x = tile[threadIdx.x];\n"
              "float y = tile[threadIdx.x + 1];\n")
    for _n, index, base, width, _k, defs, lanes in bc.accesses(source):
        assert 'x' not in defs and 'y' not in defs
        assert bc.ways(bc._resolve(index, defs), base, width, lanes) == 1


def test_the_arena_a_window_is_cut_from_is_not_itself_a_window():
    """`float* localShrMem0 = &totalShrMem[512];` declares a window and reads
    like an access to `totalShrMem`.

    It is not one: subscripting the arena is how a window is *made*.  Counting
    those would put the arena pointers in the population beside the tiles,
    which is a different denominator from the one the IR analysis uses.
    """
    source = ("float* localShrMem0 = &totalShrMem[512];\n"
              "float* tile = &localShrMem0[352];\n"
              "float x = tile[threadIdx.x];\n")
    names = {name for name, _i, _b, _w, _k, _d, _l in bc.accesses(source)}
    assert names == {'tile'}, names


@pytest.mark.parametrize("config, dtype", [
    ("elastic-linearck-o6-d", "F64"),
    ("elastic-linearck-o6-s", "F32"),
])
def test_the_mma_epilogue_tile_is_conflict_free_in_either_precision(config,
                                                                    dtype):
    """The epilogue tile's swizzle was chosen over four-byte elements, whose
    row of 32 is one pass over the banks.  A row of 32 doubles is two, and
    rows two apart then met in one bank: on sm_90, FP64's epilogue stores and
    reads were all 2-way, and Nsight counted 170 times the shared-memory bank
    conflicts of the vector build in `localFluxAll` o6.  The width is the
    elements of one pass, so the two precisions get the same pattern."""
    import contextlib
    import io

    sys.path.insert(0, str(TOOLS.parent / "tests"))
    import seissol_suite as fx
    from tensorforge.common.basic_types import Datatype
    from tensorforge.common.context import Context, Options
    from tensorforge.frontend.yateto import DescriptionReader
    from tensorforge.generators.generator import Generator

    descrs = DescriptionReader(None, {}).read(
        fx.description("elastic-linearck", config, "gpu_localFluxAll"))[0]
    ctx = Context(arch="sm_90", backend="cuda",
                  fp_type=getattr(Datatype, dtype),
                  options=Options(tensor_cores=True, multi_element='off'))
    gen = Generator(descrs, ctx)
    with contextlib.redirect_stdout(io.StringIO()):
        gen.generate()
    found = [(kind, bc.ways(bc._resolve(index, defs), base, width, lanes))
             for name, index, base, width, kind, defs, lanes
             in bc.accesses(gen.get_kernel()) if name.endswith("ctile")]
    assert {kind for kind, _ in found} == {"store", "load"}
    assert all(w == 1 for _, w in found), found
