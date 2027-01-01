# SPDX-FileCopyrightText: 2026 SeisSol Group
#
# SPDX-License-Identifier: MIT
from collections import deque
from math import ceil
from typing import Optional

from tensorforge.common.target import Target
from tensorforge.common.basic_types import Datatype
from tensorforge.common.options import Options, ResolvedOptions

__all__ = ['Context', 'Options', 'ResolvedOptions']


class Context:
  def __init__(self,
               arch: str,
               backend: str,
               fp_type: Datatype,
               options: Optional[Options] = None):
    #: The device and the lowering (`common.target`).
    self.target: Target = Target(arch, backend)
    allowed = ('float', 'double', '__float128')
    if Datatype.as_str(fp_type) not in allowed:
      raise RuntimeError(f'unknown fp_type. Allowed {", ".join(allowed)}, '
                         f'given {Datatype.as_str(fp_type)}')
    self.fp_type = fp_type
    #: What the caller asked for, kept apart from what it resolved to: the two
    #: are the same statement about different things, and a report wants to
    #: name the first while generation reads the second.
    self._asked_options: Options = Options() if options is None else options
    self._options: ResolvedOptions = self._asked_options.resolve(self.target)
    # A spelling the options choose, and the lexic is where spellings live:
    # how a narrow multiplication's broadcast reads (`SyclLexic.broadcast`).
    if hasattr(self.target.lexic, 'split_broadcast'):
      self.target.lexic.split_broadcast = self._options.sycl_split_broadcast
    if hasattr(self.target.lexic, 'block_runs'):
      self.target.lexic.block_runs = bool(self._options.spmd_block_runs)
    if hasattr(self.target.lexic, 'pins'):
      from tensorforge.backend.instructions.abstract_instruction import (
          _pin_crosslane)
      self.target.lexic.pins = bool(_pin_crosslane(self))
    if hasattr(self.target.lexic, 'dpas'):
      from tensorforge.backend.instructions.compute.primitives import intel_spmd
      self.target.lexic.dpas = intel_spmd.asked(self._options.sycl_dpas)
    if hasattr(self.target.lexic, 'tensor_cores'):
      from tensorforge.backend.instructions.compute.primitives import nvidia
      self.target.lexic.tensor_cores = nvidia.enabled(self)
    if hasattr(self.target.lexic, 'block2d'):
      # The DPAS path's operator copies read as 2D surfaces
      # (`Options.sycl_dpas_block2d`): their header is the DPAS one.
      self.target.lexic.block2d = bool(
          getattr(self.target.lexic, 'dpas', False)
          and self._options.sycl_dpas_block2d)
    if hasattr(self.target.lexic, 'element_blocks'):
      # An element's operands by 2D blocks (`Options.sycl_element_blocks`):
      # their helpers are in the same header.
      self.target.lexic.element_blocks = (
          getattr(self._options, 'sycl_element_blocks', False) in (True,
                                                                   'auto'))
    if hasattr(self.target.lexic, 'element_cache'):
      # Through IGC's cache-opts forms, L1-uncached
      # (`Options.sycl_element_streaming`): LSC cache option 2.
      self.target.lexic.element_cache = (
          2 if getattr(self._options, 'sycl_element_streaming', False) else 0)
    #: The permutation each staged window is built with, by the window's
    #: symbol, where `pir.banks.propose` chose one from a body built without
    #: (`Options.swizzle` `decide`; `AbstractShrMemWrite._swizzle`).  Kept
    #: here because the decision outlives the build it was read from: the body
    #: is built again with it, and every later build of the same section --
    #: for the fused broadcast, for the multiplication's stride -- has to
    #: reach the same window the same way.
    self.swizzle_decisions: dict = {}
    #: The numbers of the generated file's tables by name, as instructions
    #: build bodies that read them (`MultilinearInstruction.module_tables`):
    #: the swizzle decision reads an address taken from one.  A name is a
    #: hash of the numbers, so one map serves every kernel of a context.
    self.module_tables: dict = {}
    #: The last bodies whose register pressure was counted, with the count
    #: (`abstract_instruction.body_pressure`).
    self.measured: deque = deque(maxlen=4)
    #: The registers a thread may need for the kernel to be taken at all,
    #: None where it is whatever it needs (`Generator._narrow_build`), and
    #: whether a body that comes past them for certain was built no further
    #: than that (`abstract_instruction._past_help`).
    self.refused_past: Optional[float] = None
    self.cut_short: bool = False
    #: Whether a build is made for its size alone, and whether a body that
    #: would have been built again for its registers then was not
    #: (`abstract_instruction._reread_if_over_budget`).
    self.size_alone: bool = False
    self.left_over: bool = False
    #: Whether `Options.lane_bases` `auto` is to leave every loop of the kernel
    #: being built as it is (`Generator._generate_bound`).
    self.no_lane_bases: bool = False

  def set_fp_type(self, fp_type: Datatype):
    self.fp_type = fp_type

  def fp_as_str(self):
    return Datatype.as_str(self.fp_type)

  def get_user_options(self) -> ResolvedOptions:
    """The settled options: one value per declared name, for this hardware."""
    return self._options

  def get_asked_options(self) -> Options:
    """What the caller passed, unresolved."""
    return self._asked_options

  def align(self, num):
    fp_size = self.fp_type.size()
    hw_fp_word_size = self.target.hw.hw_fp_word_size
    vec_unit_length = self.target.hw.vec_unit_length

    align_length = (vec_unit_length * hw_fp_word_size) / fp_size
    return int(ceil(num / align_length) * align_length)
