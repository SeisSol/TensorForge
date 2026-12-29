# SPDX-FileCopyrightText: 2026 SeisSol Group
#
# SPDX-License-Identifier: MIT
"""The targets the controller discovers reach every xdist worker unchanged
(`conftest.TARGETS_ENV`), so that no worker probes -- and collects -- on its own."""

import pytest

import conftest
from harness import toolchain
from harness.gpu_detect import DetectedGPU
from harness.toolchain import Target


def test_targets_survive_the_handover():
    targets = [Target('cuda', 'sm_120', 'nvidia', 0, 'NVIDIA GeForce RTX 5070'),
               Target('hip', 'gfx1150', 'amd', 0, 'AMD Radeon 890M')]
    assert conftest.targets_from_json(conftest.targets_to_json(targets)) == targets


def test_a_worker_takes_the_handed_targets_and_probes_nothing(monkeypatch):
    class Config:
        pass

    handed = [Target('cuda', 'sm_86', 'nvidia', 3, 'NVIDIA GeForce RTX 3080')]
    monkeypatch.setenv(conftest.TARGETS_ENV, conftest.targets_to_json(handed))

    def probed():
        raise AssertionError('a worker probed for GPUs')

    monkeypatch.setattr(conftest, 'detect_all', probed)
    assert conftest._discover_targets_session(Config()) == handed


@pytest.mark.parametrize('vendor,arch,backends', [
    ('nvidia', 'sm_86', ['cuda', 'acpp']), ('amd', 'gfx942', ['hip']),
    ('intel', 'pvc', ['oneapi', 'esimd', 'acpp'])])
def test_a_device_is_asked_for_what_is_generated_for_it(
        vendor, arch, backends, tmp_path, monkeypatch):
    """Where every compiler is there and builds for the device."""
    monkeypatch.setattr(toolchain, '_probe_compile', lambda *_: True)
    found = toolchain.discover_targets(
        [DetectedGPU(vendor, arch, 0, 'a device')], tmp_path)
    assert [target.backend for target in found] == backends


def test_none_found_is_handed_down_as_none():
    assert conftest.targets_from_json(conftest.targets_to_json([])) == []
