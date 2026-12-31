# SPDX-FileCopyrightText: 2026 SeisSol Group
#
# SPDX-License-Identifier: MIT
from tensorforge.version import get_version


def get_cmake_path():
    import os
    mydir = os.path.dirname(os.path.realpath(__file__))
    return os.path.join(mydir, 'share', 'cmake')

def print_cmake_path():
    print(get_cmake_path(), end='')

def get_routine_generator(yateto):
    import tensorforge.frontend.yateto as fe
    return fe.YatetoFrontend

def print_version():
    print(get_version(), end='')

def use_fusedgemm_cost():
    return True

#: What this TensorForge can do that an earlier one could not, by name, and
#: the device backends each has been checked under -- for a caller that
#: generates its kernels one way where a feature is there and another
#: where it is not:
#:   'row_blocks' -- a product whose output stacks its rows in blocks, such
#:     as C['mqf'] <= A['mfk'] * B['kq'], computed as one product over all
#:     the blocks' rows and stored in the caller's blocks.  Checked under
#:     CUDA; the explicit-SIMD backend refuses it; HIP and SYCL are not
#:     checked yet.
#:   'staged_writes' -- a kernel that reads a tensor of the caller's and
#:     writes it later: the write reaches the tensor's own memory also
#:     where the read before it went through a copy in shared memory.
#:     A TensorForge without it leaves such a tensor as it went in, and
#:     says nothing.  Checked under CUDA, and under HIP and oneAPI, which
#:     read such an operand where it is or from the lanes that loaded it;
#:     the explicit-SIMD backend has the change, but no check of its
#:     numbers; AdaptiveCpp reads it where it is as well and is not
#:     checked yet.
#:   'optional_outputs' -- an output with the flag `optional`, from version
#:     9 of the description on: an element whose pointer to it is null has
#:     no place for it, and the kernel stores nothing there.  What the
#:     output alone is made of, that element neither computes nor reads.
#:   'row_lanes' -- a flux stated in the few numbers a face has, its normal
#:     and the impedances of both sides, instead of matrices: the lanes that
#:     run several elements take it by rows (`Options.row_lanes`), and every
#:     number is one that the lane has or reads once.  Under CUDA, and there
#:     on the GPUs whose kernels run several elements by default, sm_90 and
#:     sm_100; elsewhere such a kernel is built an element a block, which
#:     nobody has compared with the one from matrices.
#:   'chosen_operands' -- an operand that each element chooses out of a
#:     family by a number of its own, the member which that names along the
#:     family's last axes (`offset_from` in the description, which a
#:     TensorForge without it refuses).  Checked under CUDA, HIP and oneAPI.
#:   'condition_bits' -- conditions that are the bits of one number of the
#:     element's (`bit` in a term of a condition, from version 11 of the
#:     description on): one read and one register for all of them.
#:   'padded' -- the attribute `padded` of a tensor, the bytes that each of
#:     its elements starts on a multiple of: behind the last number of an
#:     output up to the next one the kernel writes zeros.  A TensorForge
#:     without it leaves the attribute unread, and the room as it was.
#:     Checked under CUDA, HIP and oneAPI; measured under CUDA alone, where a
#:     sector of L2 that is written in part is filled from memory first.
#:   'repeat' -- a loop that each cell leaves for itself, once a condition
#:     that its operations compute holds there or it has run so often: an
#:     operation of type `repeat`, from version 12 of the description on.
#:     Checked under CUDA, HIP, oneAPI and AdaptiveCpp; the explicit-SIMD
#:     backend refuses it.
#:   'batch_reduction' -- one result for all the elements of a launch, the
#:     smallest time step or an energy: an operation of type
#:     `batch_reduction`, from version 13 of the description on, by a sum, a
#:     minimum or a maximum, into a tensor that the elements share.  It goes
#:     on from what is there, so the caller sets it ahead of the first
#:     launch, and it has to be in memory of the device's own: AMD's GPUs
#:     drop what they add to numbers with a point elsewhere.  Checked under
#:     CUDA, HIP, oneAPI and AdaptiveCpp; the explicit-SIMD backend refuses
#:     it.
#:   'call' -- a function of C++ that somebody writes, called for every cell:
#:     an operation of type `call`, from version 14 of the description on.
#:     The header it is in goes among those a kernel's file includes
#:     (`Generator.get_helper_headers`).  Checked under CUDA, HIP, oneAPI and
#:     AdaptiveCpp; the explicit-SIMD backend refuses it.
FEATURES = {'condition_bits': frozenset({'cuda', 'hip', 'oneapi'}),
            'padded': frozenset({'cuda', 'hip', 'oneapi'}),
            'row_blocks': frozenset({'cuda'}),
            'staged_writes': frozenset({'cuda', 'hip', 'oneapi'}),
            'optional_outputs': frozenset({'cuda', 'hip', 'oneapi'}),
            'row_lanes': frozenset({'cuda'}),
            'chosen_operands': frozenset({'cuda', 'hip', 'oneapi'}),
            'repeat': frozenset({'cuda', 'hip', 'oneapi', 'acpp'}),
            'batch_reduction': frozenset({'cuda', 'hip', 'oneapi', 'acpp'}),
            'call': frozenset({'cuda', 'hip', 'oneapi', 'acpp'})}

def supports(feature, backend):
    """Whether this TensorForge does `feature` (a name of FEATURES) for the
    device backend `backend`, named as a kernel is generated for it:
    'cuda', 'hip', 'oneapi', 'acpp', 'esimd' (experimental).

    A caller that may meet a TensorForge from before this question asks
    `getattr(tensorforge, 'supports', lambda *args: False)(name, backend)`.
    """
    return backend in FEATURES.get(feature, ())
