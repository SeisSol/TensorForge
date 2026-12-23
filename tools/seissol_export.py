# SPDX-FileCopyrightText: 2026 SeisSol Group
#
# SPDX-License-Identifier: MIT
"""Record what SeisSol's code generator hands a GPU exporter (yateto interface 7), for one configuration.
  seissol_export.py EQUATION SOLVER ORDER PRECISION OUT.json [--mechanisms N] [--simcount N]
      [--arch VENDOR:BACKEND:ARCH] [--host ARCH] [--plasticity METHOD] [--dr-quad RULE] [--mem-layout LAYOUT]
      [--gemm-tools LIST] [--premultiply-flux on|off] [--yateto DIR] [--source TEXT] [--pretty] [--rule]
Runs seissol21/codegen/generate.py (its yateto: codegen/yateto -> submodules/yateto) with TensorForge as
the device code generator, and swaps TensorForge's routine generator for one that records every kernel
description and generates nothing.  Kernels are named as yateto names them (`namespace::kernel`,
`family[group]` for a family member, the group yateto's index of it, which SeisSol calls it by: over a parameter
space of shape (n0, n1, ...) the member of parameters p is p0 + n0*p1 + n0*n1*p2 ...).  --member-order iteration
numbers a family's members in the order yateto hands them over instead -- the parameter space's, its last
parameter fastest -- as the committed captures were recorded (tools/bench/data, its seissol63 set, the fixture
store): for a family of more than one parameter that is another numbering.  The CPU half is generated with the gemm tools asked (none unless
--gemm-tools says otherwise).  The recorder states of itself what TensorForge's does (`DEVICE_LAYOUTS`,
`device_layout_rule`), so that a yateto which asks gets the layouts TensorForge's kernels read, not the
host's.  --rule builds under the device layout rule TensorForge states (generate.py's --device_layout_rule;
a SeisSol that has it).

What generate.py is asked defaults to the first captures' (tools/bench/data): device cuda/sm_86, host hsw,
plasticity nb, the stroud rule on the dynamic rupture faces, memory layout auto, gemm tools none, and the
flux premultiplication as generate.py decides it, so that those re-export byte-identically.  A SeisSol
build's own settings go in by the parameters, as its CMake passes them (codegen/CMakeLists.txt,
GENERATE_ARGS): --arch (DEVICE_VENDOR, DEVICE_BACKEND, DEVICE_ARCH), --host (HOST_ARCH), --plasticity
(PLASTICITY_METHOD), --dr-quad (DR_QUAD_RULE), --mem-layout (MEMORY_LAYOUT), --gemm-tools (GEMM_TOOLS_LIST,
the device code generator's tool included: it picks the memory layout auto finds) and --premultiply-flux
(PREMULTIPLY_FLUX: --enable_premultiply_flux or --disable_premultiply_flux).  The config records every one
of them; gemm_tools and premultiply_flux, which the first captures did not carry, only where they are given.
SEISSOL_CODEGEN names the codegen directory; --yateto a yateto to import ahead of it, for a SeisSol whose
codegen does not link its own (seissol63: submodules/yateto).  --source replaces the first captures'
description of where a recording comes from.  --pretty writes the format of tools/bench/data (indent 2 and
a newline); without it, the compact JSON the first captures were recorded as."""
import contextlib, io, json, os, pathlib, re, sys, tempfile, time

CODEGEN = pathlib.Path(os.environ.get("SEISSOL_CODEGEN", pathlib.Path(__file__).resolve().parents[2] / "seissol21" / "codegen"))
TF = pathlib.Path(__file__).resolve().parents[1] / "src"
#: Where the first captures came from, which they say.
SOURCE = ('SeisSol codegen (seissol21, master plus the damage and viscoacoustic systems) through '
          'seissol/yateto 50200d3, interface 7; recorded by tools/seissol_export.py')


def option(name, default=None, choices=None):
    """The value after NAME on the command line, or DEFAULT."""
    if name not in sys.argv:
        return default
    value = sys.argv[sys.argv.index(name) + 1]
    if choices is not None and value not in choices:
        sys.exit(f'{name}: {value!r} is not one of {", ".join(choices)}')
    return value


equation, solver, order, precision, out = sys.argv[1:6]
out = os.path.abspath(out)          # the generator runs from the codegen directory
mechanisms = int(option('--mechanisms', 0))
arch = option('--arch', 'nvidia:cuda:sm_86').split(':')
simcount = int(option('--simcount', 1))
host = option('--host', 'hsw')
plasticity = option('--plasticity', 'nb')
dr_quad = option('--dr-quad', 'stroud', ('stroud', 'dunavant'))
mem_layout = option('--mem-layout', 'auto')
gemm_tools = option('--gemm-tools')                                  # None: 'none', and not recorded
premultiply = option('--premultiply-flux', None, ('on', 'off'))     # None: generate.py's own, not recorded
yateto_dir = option('--yateto')
source = option('--source', SOURCE)
pretty = '--pretty' in sys.argv
rule = '--rule' in sys.argv
member_order = option('--member-order', 'seissol', ('seissol', 'iteration'))

sys.path.insert(0, str(TF))
if yateto_dir is not None:
    sys.path.insert(0, os.path.abspath(yateto_dir))
sys.path.insert(0, str(CODEGEN))
os.chdir(CODEGEN)

import tensorforge                                                   # noqa: E402
from yateto.codegen.factory import ExportGenerator                  # noqa: E402
from yateto.codegen import visitor                                  # noqa: E402

# yateto (50200d3) describes `spaceTimePredictorRhs` twice in one poroelastic kernel, with alignment 64 and
# then 0, and asserts on it.  For the recording, a tensor described twice with nothing but its alignment
# differing keeps the lesser alignment -- the one both occurrences are true of -- and the config says so.
from yateto.codegen import factory as _factory                      # noqa: E402

workarounds = set()
_handle_tensor = _factory.ExportFactory._handleTensor


def _tolerant_handle_tensor(self, tensor, *args, **kwargs):
    stored = self.tensors.get(tensor['name'])
    if stored is not None and stored != tensor:
        rest = lambda d: {k: v for k, v in d.items() if k != 'alignment'}
        if rest(stored) == rest(tensor):
            least = min(stored.get('alignment') or 0, tensor.get('alignment') or 0)
            stored['alignment'] = tensor['alignment'] = least
            workarounds.add(f'{tensor["name"]}: alignment described twice, the lesser kept ({least})')
    return _handle_tensor(self, tensor, *args, **kwargs)


_factory.ExportFactory._handleTensor = _tolerant_handle_tensor

pending, recorded = [], {}
#: The outline each pending description was handed over in (`generateKernelOutline`): a family member is its
#: outline's place in the family's list of outlines, yateto's group index of it.
outline_of = {}
#: The attributes yateto handed over with each description -- `{'flags': True}` where the kernel takes a mask of
#: the elements.
asked_with = {}


class Recorder(ExportGenerator):
    def add_kernel(self, description):
        pending.append(description)
        asked_with[id(description)] = dict(getattr(self, 'attrs', None) or {})

    def generate(self, cpp, cache):
        cpp('// recorded for TensorForge, not generated')


def name_pending(name, outlines=None):
    """Called where yateto names what the outlines just built: a family's members by yateto's group index of
    each, which SeisSol calls them by (`member_order` seissol), or in the order they were handed over."""
    if not pending:
        return
    names = [name] if len(pending) == 1 else [f'{name}[{i}]' for i in range(len(pending))]
    if len(pending) > 1 and member_order == 'seissol' and outlines is not None:
        group = {id(outline): g for g, outline in enumerate(outlines) if outline is not None}
        groups = [group.get(id(outline_of.get(id(d)))) for d in pending]
        if None in groups or len(set(groups)) != len(groups):
            workarounds.add(f'{name}: its members not one an outline, numbered as handed over')
        else:
            names = [f'{name}[{g}]' for g in groups]
    for n, d in zip(names, pending):
        key, k = n, 2
        while key in recorded:
            key = f'{n}#{k}'; k += 1
        recorded[key] = d
    pending.clear()


original_generate = visitor.OptimizedKernelGenerator.generate
original_outline = visitor.OptimizedKernelGenerator.generateKernelOutline


def recording_outline(self, *args, **kwargs):
    before = len(pending)
    outline = original_outline(self, *args, **kwargs)
    for description in pending[before:]:
        outline_of[id(description)] = outline
    return outline


def named_generate(self, cpp, header, name, kernelOutlines, *args, **kwargs):
    name_pending(name, kernelOutlines)
    return original_generate(self, cpp, header, name, kernelOutlines, *args, **kwargs)


visitor.OptimizedKernelGenerator.generateKernelOutline = recording_outline
visitor.OptimizedKernelGenerator.generate = named_generate

# yateto asks what is registered, before it optimizes a kernel, whether the kernels read the device layouts
# (`ExportFactory.readsDeviceLayouts`) and which layout rule it states (`layoutRuleOf`): the recorder answers what
# TensorForge's routine generator does.  A TensorForge or a yateto without device layouts neither states nor asks.
tensorforge_generator = tensorforge.get_routine_generator
stated = {}


def recording_generator(yateto):
    registered = tensorforge_generator(yateto)

    def recorder(arch, attrs=None):
        return Recorder(arch, attrs)

    for attr in ('DEVICE_LAYOUTS', 'device_layout_rule'):
        if hasattr(registered, attr):
            setattr(recorder, attr, getattr(registered, attr))
    if rule:
        if not hasattr(registered, 'device_layout_rule'):
            sys.exit('--rule: this TensorForge states no device layout rule')
        stated['device_layout_rule'] = registered.device_layout_rule(None)
    return recorder


tensorforge.get_routine_generator = recording_generator

import generate                                                     # noqa: E402

start = time.monotonic()
with tempfile.TemporaryDirectory() as tmp:
    sys.argv = ['generate.py', '--equations', equation, '--solver', solver, '--order', order,
                '--precision', precision, '--matricesDir', str(CODEGEN / 'matrices'), '--outputDir', tmp,
                '--host_arch', host, '--device_backend', arch[1], '--device_arch', arch[2],
                '--device_vendor', arch[0], '--numMechanisms', str(mechanisms), '--memLayout', mem_layout,
                '--multipleSimulations', str(simcount), '--PlasticityMethod', plasticity,
                '--gemm_tools', gemm_tools or 'none', '--device_codegen', 'tensorforge',
                '--drQuadRule', dr_quad] + (['--device_layout_rule'] if rule else [])
    if premultiply is not None:
        sys.argv.append('--enable_premultiply_flux' if premultiply == 'on' else '--disable_premultiply_flux')
    log = io.StringIO()
    with contextlib.redirect_stdout(log):
        generate.main()
name_pending('<unnamed>')
# The memory layout generate.py read, where it says ("Using memory layout tensorforge.xml" for auto).
layouts = re.findall(r'Using memory layout (\S+)', log.getvalue())

config = dict(equation=equation, solver=solver, order=int(order), precision=precision,
              mechanisms=mechanisms, device=f'{arch[1]}/{arch[2]}', host=host, plasticity=plasticity,
              dr_quad=dr_quad, mem_layout=mem_layout)
if gemm_tools is not None:
    config['gemm_tools'] = gemm_tools
if premultiply is not None:
    config['premultiply_flux'] = premultiply == 'on'
attrs = {}
if member_order == 'seissol':
    # The committed captures (iteration) do not carry it: a capture that does names members as SeisSol does.
    config['member_order'] = 'seissol'
    # Nor the attributes of the kernels, those that have any: with `{}` it says that none has.
    attrs['attrs'] = {name: asked_with[id(d)] for name, d in recorded.items() if asked_with[id(d)]}
config.update(multiple_simulations=simcount, workarounds=sorted(workarounds), **stated)
blob = {'source': source + ('; the device layout rule on' if rule else ''),
        'config': config,
        **attrs,
        'descriptions': recorded}
pathlib.Path(out).write_text(json.dumps(blob, indent=2) + '\n' if pretty
                             else json.dumps(blob, separators=(',', ':')))
print(f'{equation} {solver} O{order} {precision}: {len(recorded)} kernels, '
      f'{time.monotonic() - start:.0f} s, {pathlib.Path(out).stat().st_size // 1024} kB'
      + (f', memory layout {", ".join(sorted(set(layouts)))}' if layouts else ''))
