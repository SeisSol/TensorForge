# SPDX-FileCopyrightText: 2026 SeisSol Group
#
# SPDX-License-Identifier: MIT
"""tools/seissol_export.py: what it asks SeisSol's generate.py, and what it records.

Against a stand-in for SeisSol's codegen -- a generate.py that keeps the
arguments it is given, says which memory layout it read and hands the device
exporter one kernel (or a family over a space of two parameters), and the
names of yateto the recorder patches -- so that no SeisSol is needed.  The
defaults have to ask what the first captures (tools/bench/data) were recorded
with; with --member-order iteration, their numbering of a family's members,
they record it as those did, byte for byte: those captures stay reproducible
beside the ones of a build's own settings.  A family's members are named by
yateto's index of them by default, which SeisSol calls them by.  With
SEISSOL_CODEGEN at seissol21's codegen, one of the first captures is
re-exported as well, and has to be the committed file; and a family of two
parameters is recorded under SeisSol's numbering.
"""

from __future__ import annotations

import json
import lzma
import os
import subprocess
import sys
from pathlib import Path

import pytest

from harness import places

ROOT = places.ROOT
EXPORT = ROOT / 'tools' / 'seissol_export.py'
FIRST_CAPTURE = ROOT / 'tools' / 'bench' / 'data' / 'elastic-3-s-s1.json.xz'

#: What the first captures asked generate.py, after the output directory.
FIRST = ['--host_arch', 'hsw', '--device_backend', 'cuda', '--device_arch', 'sm_86', '--device_vendor', 'nvidia',
         '--numMechanisms', '0', '--memLayout', 'auto', '--multipleSimulations', '1', '--PlasticityMethod', 'nb',
         '--gemm_tools', 'none', '--device_codegen', 'tensorforge', '--drQuadRule', 'stroud']

GENERATE = '''
import json, os, sys
import tensorforge
from yateto.codegen import visitor


def main():
    with open(os.environ['STUB_ARGV'], 'w') as f:
        json.dump(sys.argv[1:], f)
    print('Using memory layout stub.xml')
    exporter = tensorforge.get_routine_generator(None)(None)
    exporter.add_kernel({'version': 7, 'name': 'one'})
    visitor.OptimizedKernelGenerator().generate(None, None, 'kernelA', [])
'''

FACTORY = '''
class ExportGenerator:
    def __init__(self, arch, attrs=None):
        self.arch, self.attrs = arch, attrs


class ExportFactory:
    def _handleTensor(self, tensor, *args, **kwargs):
        return tensor
'''

VISITOR = '''
class OptimizedKernelGenerator:
    def generateKernelOutline(self, nonZeroFlops, cfg, gemm_cfg, target, attrs=None):
        cfg()              # the stand-in's kernel: it hands its description over, as a routine generator would
        return object()

    def generate(self, cpp, header, name, kernelOutlines, *args, **kwargs):
        return None
'''

#: A family over simpleParameterSpace(4, 2), as yateto's addFamily builds one: each member numbered
#: linear(stride, p) with stride (1, 4) -- the first parameter fastest -- and its outline generated in the
#: parameter space's order, the last parameter fastest (`Generator.generate`: `family.items()`).
FAMILY = '''
import itertools, json, os, sys
import tensorforge
from yateto.codegen import visitor


def main():
    with open(os.environ['STUB_ARGV'], 'w') as f:
        json.dump(sys.argv[1:], f)
    exporter = tensorforge.get_routine_generator(None)(None)
    gen = visitor.OptimizedKernelGenerator()
    outlines = [None] * 8
    for p in itertools.product(range(4), range(2)):
        outlines[p[0] + 4 * p[1]] = gen.generateKernelOutline(
            0, lambda p=p: exporter.add_kernel({'version': 7, 'p': list(p)}), None, 'gpu')
    gen.generate(None, None, 'family', outlines, (1, 4))
'''


def _yateto(where: Path) -> Path:
    for rel, text in (('yateto/__init__.py', ''), ('yateto/codegen/__init__.py', ''),
                      ('yateto/codegen/factory.py', FACTORY), ('yateto/codegen/visitor.py', VISITOR)):
        (where / rel).parent.mkdir(parents=True, exist_ok=True)
        (where / rel).write_text(text)
    return where


@pytest.fixture
def codegen(tmp_path):
    """A codegen directory with yateto inside it, as seissol21's links its own."""
    root = tmp_path / 'codegen'
    root.mkdir()
    (root / 'generate.py').write_text(GENERATE)
    _yateto(root)
    return root


def _export(codegen, tmp_path, *extra, check=True):
    out = tmp_path / 'out.json'
    argv_file = tmp_path / 'argv.json'
    env = dict(os.environ, SEISSOL_CODEGEN=str(codegen), STUB_ARGV=str(argv_file), PYTHONDONTWRITEBYTECODE='1')
    run = subprocess.run([sys.executable, '-B', str(EXPORT), 'elastic', 'linearck', '4', 's', str(out),
                          *extra], capture_output=True, text=True, env=env, cwd=tmp_path)
    if check:
        assert run.returncode == 0, run.stderr
    if run.returncode:
        return run, None, None
    argv = json.loads(argv_file.read_text())
    return run, argv, out.read_text()


def _after_output(argv):
    """The arguments past `--outputDir DIR`, the one that changes from run to run."""
    return argv[argv.index('--outputDir') + 2:]


def test_the_defaults_ask_what_the_first_captures_asked(codegen, tmp_path):
    run, argv, text = _export(codegen, tmp_path)
    assert argv[:argv.index('--outputDir')] == ['--equations', 'elastic', '--solver', 'linearck', '--order', '4',
                                                '--precision', 's', '--matricesDir', str(codegen / 'matrices')]
    assert _after_output(argv) == FIRST
    assert 'memory layout stub.xml' in run.stdout


def test_the_defaults_record_what_the_first_captures_recorded(codegen, tmp_path):
    """The compact JSON, the first captures' source, and the config's keys
    in their order -- none of the new ones -- under the first captures'
    numbering of a family's members."""
    _, _, text = _export(codegen, tmp_path, '--member-order', 'iteration')
    blob = json.loads(text)
    assert text == json.dumps(blob, separators=(',', ':'))
    assert blob['source'] == ('SeisSol codegen (seissol21, master plus the damage and viscoacoustic systems) '
                              'through seissol/yateto 50200d3, interface 7; recorded by tools/seissol_export.py')
    assert list(blob['config']) == ['equation', 'solver', 'order', 'precision', 'mechanisms', 'device', 'host',
                                    'plasticity', 'dr_quad', 'mem_layout', 'multiple_simulations', 'workarounds']
    assert blob['config'] == dict(equation='elastic', solver='linearck', order=4, precision='s', mechanisms=0,
                                  device='cuda/sm_86', host='hsw', plasticity='nb', dr_quad='stroud',
                                  mem_layout='auto', multiple_simulations=1, workarounds=[])
    assert blob['descriptions'] == {'kernelA': {'version': 7, 'name': 'one'}}


@pytest.mark.parametrize('premultiply, flag', [('on', '--enable_premultiply_flux'),
                                               ('off', '--disable_premultiply_flux')])
def test_a_builds_settings_reach_generate_py(codegen, tmp_path, premultiply, flag):
    """seissol63's PVC build, as its CMake passes it (codegen/CMakeLists.txt, GENERATE_ARGS)."""
    _, argv, text = _export(codegen, tmp_path, '--arch', 'intel:oneapi:pvc', '--host', 'skx', '--plasticity', 'sq',
                            '--dr-quad', 'dunavant', '--mem-layout', 'tensorforge.xml',
                            '--gemm-tools', 'Eigen,TensorForge', '--premultiply-flux', premultiply,
                            '--mechanisms', '3', '--simcount', '2')
    rest = _after_output(argv)
    assert rest[-1] == flag and argv.count(flag) == 1
    asked = dict(zip(rest[:-1:2], rest[1:-1:2]))
    assert asked == {'--host_arch': 'skx', '--device_backend': 'oneapi', '--device_arch': 'pvc',
                     '--device_vendor': 'intel', '--numMechanisms': '3', '--memLayout': 'tensorforge.xml',
                     '--multipleSimulations': '2', '--PlasticityMethod': 'sq', '--gemm_tools': 'Eigen,TensorForge',
                     '--device_codegen': 'tensorforge', '--drQuadRule': 'dunavant'}
    config = json.loads(text)['config']
    assert config == dict(equation='elastic', solver='linearck', order=4, precision='s', mechanisms=3,
                          device='oneapi/pvc', host='skx', plasticity='sq', dr_quad='dunavant',
                          mem_layout='tensorforge.xml', gemm_tools='Eigen,TensorForge',
                          premultiply_flux=premultiply == 'on', member_order='seissol', multiple_simulations=2,
                          workarounds=[])


def test_the_default_member_order_is_recorded(codegen, tmp_path):
    """Named as SeisSol names a family's members, a capture says so; under
    the first captures' numbering it says nothing, as they do not."""
    _, _, text = _export(codegen, tmp_path)
    assert json.loads(text)['config']['member_order'] == 'seissol'
    _, _, text = _export(codegen, tmp_path, '--member-order', 'iteration')
    assert 'member_order' not in json.loads(text)['config']


#: Two kernels, the second asked for with a mask of the elements, as yateto's exporter factory makes an
#: exporter a kernel and tells it the kernel's attributes.
MASKED = '''
import json, os, sys
import tensorforge
from yateto.codegen import visitor


def main():
    with open(os.environ['STUB_ARGV'], 'w') as f:
        json.dump(sys.argv[1:], f)
    generator = tensorforge.get_routine_generator(None)
    for name, attrs in (('plain', {}), ('masked', {'flags': True})):
        generator(None, attrs=attrs).add_kernel({'version': 7, 'name': name})
        visitor.OptimizedKernelGenerator().generate(None, None, name, [])
'''


def test_the_attributes_of_the_kernels_are_recorded(codegen, tmp_path):
    """Those of the kernels that have any; and that none has is recorded too.  Under the first captures'
    numbering of a family's members the export carries nothing the first captures do not."""
    _, _, text = _export(codegen, tmp_path)
    assert json.loads(text)['attrs'] == {}
    (codegen / 'generate.py').write_text(MASKED)
    _, _, text = _export(codegen, tmp_path)
    assert json.loads(text)['attrs'] == {'masked': {'flags': True}}
    assert sorted(json.loads(text)['descriptions']) == ['masked', 'plain']
    _, _, text = _export(codegen, tmp_path, '--member-order', 'iteration')
    assert 'attrs' not in json.loads(text)


@pytest.fixture
def family_codegen(tmp_path):
    root = tmp_path / 'family'
    root.mkdir()
    (root / 'generate.py').write_text(FAMILY)
    _yateto(root)
    return root


def test_a_familys_members_are_named_as_seissol_names_them(family_codegen, tmp_path):
    """yateto's index of a member, k = p0 + 4*p1 over (4, 2): the family's
    member [1] has the parameters (1, 0), though it was handed over third."""
    _, _, text = _export(family_codegen, tmp_path)
    recorded = json.loads(text)['descriptions']
    assert sorted(recorded) == sorted(f'family[{k}]' for k in range(8))
    for k in range(8):
        assert recorded[f'family[{k}]']['p'] == [k % 4, k // 4], k
    assert json.loads(text)['config']['workarounds'] == []


def test_the_iteration_order_numbers_them_as_handed_over(family_codegen, tmp_path):
    """The committed captures' numbering: the member handed over k-th is
    [k], the parameters (k // 2, k % 2) over (4, 2)."""
    _, _, text = _export(family_codegen, tmp_path, '--member-order', 'iteration')
    recorded = json.loads(text)['descriptions']
    for k in range(8):
        assert recorded[f'family[{k}]']['p'] == [k // 2, k % 2], k


def test_without_the_flag_generate_py_decides_the_premultiplication(codegen, tmp_path):
    _, argv, text = _export(codegen, tmp_path, '--gemm-tools', 'Eigen,TensorForge')
    assert not any('premultiply' in a for a in argv)
    config = json.loads(text)['config']
    assert 'premultiply_flux' not in config and config['gemm_tools'] == 'Eigen,TensorForge'


def test_pretty_is_the_format_of_the_captures(codegen, tmp_path):
    _, _, text = _export(codegen, tmp_path, '--pretty', '--source', 'seissol63 e791276e, yateto d490d62')
    blob = json.loads(text)
    assert text == json.dumps(blob, indent=2) + '\n'
    assert blob['source'] == 'seissol63 e791276e, yateto d490d62'


@pytest.mark.parametrize('extra', [('--dr-quad', 'gauss'), ('--premultiply-flux', 'yes')])
def test_a_value_out_of_its_choices_is_refused(codegen, tmp_path, extra):
    run, _, _ = _export(codegen, tmp_path, *extra, check=False)
    assert run.returncode != 0 and extra[0] in run.stderr


def test_a_yateto_beside_the_codegen(tmp_path):
    """seissol63's codegen links no yateto of its own: its build puts
    submodules/yateto on the path, and so does --yateto."""
    root = tmp_path / 'codegen'
    root.mkdir()
    (root / 'generate.py').write_text(GENERATE)
    yateto = _yateto(tmp_path / 'submodules' / 'yateto')
    run, _, _ = _export(root, tmp_path, check=False)
    assert run.returncode != 0 and 'yateto' in run.stderr
    _, argv, text = _export(root, tmp_path, '--yateto', str(yateto))
    assert _after_output(argv) == FIRST
    assert json.loads(text)['descriptions'] == {'kernelA': {'version': 7, 'name': 'one'}}


SEISSOL21 = Path(os.environ.get('SEISSOL_CODEGEN', ROOT.parent / 'seissol21' / 'codegen'))


def _first_capture(tmp_path, *extra):
    out = tmp_path / 'elastic-3-s-s1.json'
    env = dict(os.environ, SEISSOL_CODEGEN=str(SEISSOL21), PYTHONDONTWRITEBYTECODE='1')
    run = subprocess.run([sys.executable, '-B', str(EXPORT), 'elastic', 'linearck', '3', 's', str(out),
                          '--mechanisms', '0', '--simcount', '1', '--pretty', *extra],
                         capture_output=True, text=True, env=env, cwd=tmp_path, timeout=1800)
    assert run.returncode == 0, run.stderr
    return out


@pytest.mark.skipif(not (SEISSOL21 / 'generate.py').exists(), reason='no SeisSol codegen (SEISSOL_CODEGEN)')
def test_a_first_capture_re_exports_byte_for_byte(tmp_path):
    """elastic order 3, single precision: the committed capture is the
    export with --pretty, under its numbering of a family's members, and
    compressed."""
    out = _first_capture(tmp_path, '--member-order', 'iteration')
    assert out.read_bytes() == lzma.decompress(FIRST_CAPTURE.read_bytes())


@pytest.mark.skipif(not (SEISSOL21 / 'generate.py').exists(), reason='no SeisSol codegen (SEISSOL_CODEGEN)')
def test_seissols_neighbor_flux_is_named_as_seissol_names_it(tmp_path):
    """seissol21's neighboringFlux, a family over simpleParameterSpace(4, 4)
    of `lambda j, i: rDivM[i] * fPrT[j]`: SeisSol's member k = j + 4*i reads
    fPrT(k % 4) and rDivM(k // 4).  The committed capture's member k, numbered
    as handed over, reads fPrT(k // 4) and rDivM(k % 4) -- the same
    descriptions, under another name."""
    def reads(blob, k):
        return sorted(t['name'] for t in blob['descriptions'][f'gpu_neighboringFlux[{k}]']['tensors']
                      if t['name'].startswith(('fPrT(', 'rDivM(')))
    ours = json.loads(_first_capture(tmp_path).read_text())
    first = json.loads(lzma.decompress(FIRST_CAPTURE.read_bytes()))
    for k in range(16):
        assert reads(ours, k) == [f'fPrT({k % 4})', f'rDivM({k // 4})'], k
        assert reads(first, k) == [f'fPrT({k // 4})', f'rDivM({k % 4})'], k
        assert (ours['descriptions'][f'gpu_neighboringFlux[{k}]']
                == first['descriptions'][f'gpu_neighboringFlux[{4 * (k % 4) + k // 4}]']), k
    assert ours['config']['member_order'] == 'seissol'
