# SPDX-FileCopyrightText: 2026 SeisSol Group
#
# SPDX-License-Identifier: MIT
"""`gpu_detect` against what `sycl-ls`, `nvidia-smi` and `rocminfo` actually
print, and against what the environment leaves of it."""

import pytest

from harness import gpu_detect

# oneAPI 2025.0 on a node with four Data Center GPU Max 1550, whose DRM cards
# the user may not open: Level Zero lists nothing, OpenCL lists three of them.
OPENCL_ONLY = """\
[opencl:cpu][opencl:0] Intel(R) OpenCL, Intel(R) Xeon(R) CPU Max 9468 OpenCL 3.0 (Build 0) [2024.18.12.0.05_160000]
[opencl:gpu][opencl:1] Intel(R) OpenCL Graphics, Intel(R) Data Center GPU Max 1550 OpenCL 3.0 NEO  [23.22.26516.25]
[opencl:gpu][opencl:2] Intel(R) OpenCL Graphics, Intel(R) Data Center GPU Max 1550 OpenCL 3.0 NEO  [23.22.26516.25]
[opencl:gpu][opencl:3] Intel(R) OpenCL Graphics, Intel(R) Data Center GPU Max 1550 OpenCL 3.0 NEO  [23.22.26516.25]
"""

# The same device seen by both backends.
BOTH = """\
[level_zero:gpu][level_zero:0] Intel(R) oneAPI Unified Runtime over Level-Zero, Intel(R) Data Center GPU Max 1550 12.60.7 [1.3.26516]
[opencl:gpu][opencl:0] Intel(R) OpenCL Graphics, Intel(R) Data Center GPU Max 1550 OpenCL 3.0 NEO  [23.22.26516.25]
"""

# SNG2's sycl-ls under ONEAPI_DEVICE_SELECTOR=level_zero:0, as the PVC jobs
# run their tests (job 562196): the selected device alone, without its id.
FILTERED = """\
INFO: Output filtered by ONEAPI_DEVICE_SELECTOR environment variable, which is set to level_zero:0.
To see device ids, use the --ignore-device-selectors CLI option.

[level_zero:gpu] Intel(R) oneAPI Unified Runtime over Level-Zero, Intel(R) Data Center GPU Max 1550 12.60.7 [1.3.27642]
"""

# nvidia-smi lists every device, whatever CUDA_VISIBLE_DEVICES says.
FOUR_NVIDIA = """\
0, 8.6, NVIDIA GeForce RTX 3080, GPU-00000000-aaaa-0000-0000-000000000000
1, 8.6, NVIDIA GeForce RTX 3080, GPU-11111111-aaaa-0000-0000-000000000000
2, 8.6, NVIDIA GeForce RTX 3080, GPU-22222222-aaaa-0000-0000-000000000000
3, 9.0, NVIDIA GH200 480GB, GPU-33333333-aaaa-0000-0000-000000000000
"""

# The lines `rocminfo` prints of a host's agents that are read here.
TWO_AMD = """\
Agent 1
  Name:                    AMD EPYC 7763 64-Core Processor
  Marketing Name:          AMD EPYC 7763 64-Core Processor
  Device Type:             CPU
Agent 2
  Name:                    gfx90a
  Marketing Name:          AMD Instinct MI210
  Device Type:             GPU
Agent 3
  Name:                    gfx942
  Marketing Name:          AMD Instinct MI300A
  Device Type:             GPU
"""


def _detect(monkeypatch, text, vendor="intel"):
    monkeypatch.setattr(gpu_detect, "_run", lambda cmd, timeout=5.0: text)
    return getattr(gpu_detect, f"detect_{vendor}")()


def test_a_trailing_version_does_not_hide_the_device(monkeypatch):
    gpus = _detect(monkeypatch, OPENCL_ONLY)
    assert [g.arch for g in gpus] == ["pvc"] * 3
    assert [g.index for g in gpus] == [0, 1, 2]
    assert all(g.name.startswith("Intel(R) Data Center GPU Max 1550") for g in gpus)


def test_a_device_seen_by_two_backends_is_one_gpu(monkeypatch):
    gpus = _detect(monkeypatch, BOTH)
    assert len(gpus) == 1 and gpus[0].arch == "pvc"


def test_no_gpu_lines_is_no_gpu(monkeypatch):
    assert _detect(monkeypatch, OPENCL_ONLY.splitlines()[0] + "\n") == []


def test_a_device_selector_leaves_the_selected_device(monkeypatch):
    gpus = _detect(monkeypatch, FILTERED)
    assert [(g.arch, g.index) for g in gpus] == [("pvc", 0)]
    assert gpus[0].name.startswith("Intel(R) Data Center GPU Max 1550")


@pytest.mark.parametrize("vendor,text,variable,archs", [
    ("nvidia", FOUR_NVIDIA, "CUDA_VISIBLE_DEVICES",
     ["sm_86", "sm_86", "sm_86", "sm_90"]),
    ("amd", TWO_AMD, "HIP_VISIBLE_DEVICES", ["gfx90a", "gfx942"]),
])
def test_a_run_keeps_to_the_devices_the_environment_leaves(
        monkeypatch, vendor, text, variable, archs):
    """The suite launches on every device found here: on a machine others work
    on, those are the ones the variable names, by the index a launch sets."""
    monkeypatch.delenv(variable, raising=False)
    assert [g.arch for g in _detect(monkeypatch, text, vendor)] == archs
    monkeypatch.setenv(variable, "1")
    assert [(g.index, g.arch) for g in _detect(monkeypatch, text, vendor)] == [
        (1, archs[1])]
    monkeypatch.setenv(variable, "")
    assert _detect(monkeypatch, text, vendor) == []


def test_a_device_is_left_by_its_uuid_too(monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "GPU-33333333, 0")
    assert [g.index for g in _detect(monkeypatch, FOUR_NVIDIA, "nvidia")] == [
        0, 3]
