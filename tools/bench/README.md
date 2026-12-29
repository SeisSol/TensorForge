<!--
    SPDX-FileCopyrightText: 2026 SeisSol Group

    SPDX-License-Identifier: MIT
-->

# Measurement

Unlike `tools/`'s diagnostics, these build and run things. Two tools over one
suite definition: a vendor-neutral timing run that needs only a toolchain and a
device, and a profiling run that drives the vendor's own tool and collects its
reports.

They are separate on purpose. Counter access is a privilege — NVIDIA gates it
behind `NVreg_RestrictProfilingToAdminUsers`, and on a shared cluster it is
often simply unavailable — so a benchmark that depended on the profiler would
be unusable exactly where the machines are. What they share is the workload: one
driver binary, two run modes chosen by argument, so that the thing profiled is
the thing timed.

| | |
|---|---|
| `evaluate.py` | **all of the below, in one command, with a manifest** |
| `suite.py` | what to measure: workloads, batches, configurations |
| `suites/` | suite definitions |
| `build.py` | one binary per configuration, with measurement flags |
| `forge.py` | the generators before TensorForge, gemmforge and chainforge, on the same exports |
| `run.py` | the vendor-neutral timing run |
| `profile.py` | the vendor profilers, over the same binary |
| `roofline.py` | measured machine ceilings, and the kernels under them |
| `plot.py` | charts over what the two runs wrote, one machine at a time |
| `compare.py` | charts *across* runs: configurations, orders, machines |
| `compareall.sh` | `compare.py` over data you already have, in one command |
| `campaign.py` | `evaluate.py` on several machines -- ssh, Slurm, modules -- from here |
| `pdfout.py` | the second rendering: every chart as a page of a PDF |
| `describe.py` | what each captured kernel computes, read off the export |
| `publish.py` | the figures and tables for a paper, with their numbers |
| `texout.py` | the third rendering: pgfplots and booktabs, as text |

```bash
python3 tools/bench/evaluate.py --out eval/                  # all of it
python3 tools/bench/evaluate.py --out eval/ --export --profile
./runall.sh                                       # the same, into eval/
```

`evaluate.py` runs the exporter, the ceilings, the timing runs, the split and
the build runs, the profiler, the charts, the comparison and the publication
in the order they depend on each other, and writes `evaluation.json`: what
ran, what was skipped and why, and the versions involved. The manifest is the
reason to do it in one command rather than nine -- a directory of SVGs says
what a kernel did, not which generator built it, which device ran it, or
whether the ceiling beside it came from the same machine, and an evaluation
nobody can reconstruct is a picture rather than a measurement. A step that
fails is recorded and the rest goes on.

What one machine gives the publication, and what it costs, per export:

| run | into | what for |
|---|---|---|
| `seissolbench`, the ramp-up sweep (one simulation) or the suite's batches | `runs/` | everything per kernel; the launch cost and the time step |
| the same run in `tensor-cores` too, where it changes the build (NVIDIA, ESIMD) | `runs/` | the matrix units, against `baseline` on one clock |
| `seissolsplit`, two batches (one simulation) | `split/` | what fusion is worth |
| `seissolforge`, six batches (elastic, one simulation; CUDA and HIP) | `forge/` | what TensorForge gains on gemmforge and chainforge, and from what |
| `seissol.py --build-only`, every kernel | `build/` | what making a configuration costs |
| `profile.py` (`--profile`) | `profiles/` | DRAM traffic against the compulsory bytes |

The sweep is fifteen batches where the suite has four, and a run starts a
process per measurement, so over the sixteen exports the timing runs start 3210
processes where the suite's batches alone start 1032 -- twice that with
`tensor-cores` -- and the split runs 5052 more, one per piece, batch and pass.
`--no-split`, `--no-forge`, `--no-buildcost`, `--no-publish`, `--batches`
and `--configs` take parts out. Across machines, `campaign.py` runs this on
each of them (below).

The driver itself is emitted by `tests/harness/driver_bench.py`, next to the
correctness driver and sharing its operand collection and its launcher call —
two drivers deriving the launcher's parameter order independently is how they
come to disagree about a signature that changed under one of them.

## Across machines: `campaign.py`

```bash
cp tools/bench/machines.example.yaml ~/machines.yaml     # and fill it in
python3 tools/bench/campaign.py prepare ~/machines.yaml  # once: venv, pip
python3 tools/bench/campaign.py submit ~/machines.yaml --campaign paper/
python3 tools/bench/campaign.py status paper/
python3 tools/bench/campaign.py fetch paper/             # whatever is done
python3 tools/bench/campaign.py publish paper/ -- --clustering mesh.csv
```

A machine is an entry: an ssh alias, a directory, the scheduler's options as
`#SBATCH` lines, the setup lines a job needs -- modules, an environment -- a
launch prefix such as `srun`, and arguments for `evaluate.py`. `submit` ships
the commit checked out here, once per host, writes each machine's job script,
keeps a copy beside the campaign and queues it; the job writes a status file
of its own, which `status` reads beside what the scheduler says, and `fetch`
copies a finished tree into `paper/<machine>/eval`. `publish` sets every
fetched tree into `paper/publish`. One campaign is one commit: a tree with
changes is refused unless `--dirty`, and a second commit needs a second
campaign.

It does not log in and it does not wait. Every remote call is
`ssh -o BatchMode=yes` under your own `~/.ssh/config` -- keys, `ProxyJump`,
and for a site behind a second factor a `ControlMaster` connection opened by
hand first -- so a call that would prompt fails rather than hangs. A queue
takes as long as it takes; `fetch` is asked again later. `--dry-run` prints
every job script without touching a machine; an entry that still has a
`<placeholder>` in it is printed, but not shipped or submitted.

## Suites

A suite is a Python module, the same shape a test case is. It defines `NAME`
and `workloads()`, and may set `BATCHES`, `CONFIGS`, `TARGETS`, `DATATYPES`
and `CHECK` (whether its kernels are checked before they are timed, below;
they are where it says nothing).

```bash
TF_BENCH_DUMP=descriptors.json python3 tools/bench/run.py suites/seissol.py
```

Two sources of workloads ship with it. `from_cases()` takes the correctness
corpus, which is the right source of shapes and the wrong source of load —
every case declares a `BATCH` between two and 96, and the launcher sizes its
grid `min(occupancy_gridsize, numElements0)`, so at those batches a run
measures launch overhead. The suite says what batch to run at and the case's
own is dropped. `from_dump()` takes a capture from
`tools/host/dump_descriptors.py`, which is the production corpus: real
operators, real sparsity, real chain lengths.

Captures are not vendored. One is tied to an order, an equation set and a
memory layout, and a checked-in capture would still be measured long after it
stopped describing what SeisSol generates.

`from_dump(..., split=True)` takes each kernel of an export apart into one
workload per operation (`split_description`): the chain a generator launches
that does not fuse, one kernel per product, every temporary a global array in
the layout SeisSol's scratch allocator gives it. The pieces are named for the
kernel and their place in it, `gpu_volume~2-of-5` (`capture.Piece`), and do the
kernel's arithmetic -- the flops sum to its own -- through memory.
`suites/seissolsplit.py` measures every kernel whole and in pieces in one run,
the whole under the name of its own single piece (`gpu_volume~0-of-1`), so that
no other reader sees a second measurement of the kernel -- and the two are
what fusion is worth as a number.

## A kernel cut into launches

A configuration can also cut an exported kernel into launches and time them
as one workload (`Config.partition`): `chains` cuts it where
gemmforge-chainforge, the generators SeisSol used before TensorForge, cut it,
and `ops` into one launch per operation, as yateto launches a kernel through
gemmforge alone. Against `baseline`, the whole kernel in one launch, `chains`
is what fusing the kernel is worth at the launches SeisSol made of it. The cut
is yateto's `FindFusedGemms` on the export (`suite.chain_partition`): runs of
GEMMs as one chain each, every other operation a launch of its own, checked
against a recording of yateto cutting SeisSol's elastic kernels
(`tests/fixtures/forge`, `tests/bench/test_bench_partition.py`). A kernel that
is one chain -- `volume`, `localFluxAll`, the neighbour flux -- is one launch
either way; `derivative` is two copies and then a chain and a copy per time
derivative, `derivativeTaylorExpansion` one copy per derivative.

A configuration that cuts a kernel is timed as the sequence of its launches:
one workload whose `launch` issues them one after the other on one stream,
every tensor one buffer whichever launch names it, a temporary passed between
two of them in global memory as SeisSol's scratch memory holds it
(`driver_bench.emit_sequence_tu`). The wall clock then carries every launch's
overhead, as SeisSol pays it, and the device clock spans the first launch to
the last -- not on SYCL, where the event the driver times by stands for the
last command only, and a sequence has no device clock. Its cost is the
launches' added up (`analysis.cost.sequence_cost`): a temporary between two
launches is written by one and read by the other, an input read again by
every launch that reads it.

## Checked before it is timed

A time says nothing about a kernel that computes something else. So before
anything is timed, every exported kernel, in every configuration, is held
against NumPy on the machine it is timed on (`run.check_units`; `CHECK` in a
suite and `--no-check` leave it out):

* the binary is the one that is timed, and it computes every batch it is timed
  at, since a launcher may have another kernel for a large batch or a small
  one, and 61 elements besides, which leave a block a part of its elements;
* NumPy evaluates the exported description (`harness.expected`), from the
  numbers the driver fills the buffers with. They repeat after 61 elements, so
  that is how many NumPy computes, and the driver compares every element of a
  launch (`compare`);
* every output counts, over the cells its operations name. A number may be
  1e-4 of its output's largest off in F32, and 1e-11 in F64
  (`run.NUMPY_TOLERANCE`);
* nothing else may have changed: the inputs, and an element that every buffer
  has behind the last one of the batch, are to the bit what they were.

A kernel further off is kept out of the timing, with the first output that
differs, the batch, the element and both numbers as its error. The rows of
the others say how far off their farthest number was (`deviation`) and at
which batches it was looked at (`checked`); the `run` block of `bench.json`
sums it up, and `evaluate.py` collects it in `evaluation.json` and ends in
an error where a kernel was wrong. On a failed launch -- a device out of
memory, more shared memory than a runtime gives -- the outputs keep the
numbers they had, which are not NumPy's either: it has no time.

An operation NumPy has no meaning for leaves the configurations to be
compared with each other, by a checksum of the outputs of one launch
(`run.CHECK_TOLERANCE`), and their rows say so.

## Against the generators before TensorForge: `forge.py`

SeisSol generated its GPU kernels with gemmforge and chainforge before
TensorForge (`--device_codegen gemmforge-chainforge`): yateto groups runs of
GEMMs into chains, which chainforge builds as one kernel each, and hands every
other GEMM and every copy-scale-add to gemmforge. `forge.py` builds the
launches of `chains` and `ops` (above) with the two instead
(`Config.generator`), which makes the comparison a ladder of configurations,
each one step from the next (`suite.CONFIGS`):

| configuration | launches (`Config.partition`) | built by (`Config.generator`) |
|---|---|---|
| `baseline` | one (`whole`) | TensorForge |
| `chains` | as gemmforge-chainforge cuts the kernel (`chains`) | TensorForge |
| `gemmforge-chainforge` | the same | gemmforge and chainforge |
| `ops` | one per operation (`ops`) | TensorForge |
| `gemmforge` | the same | gemmforge |

`baseline` over `gemmforge-chainforge` is what SeisSol gained; `chains` parts
it into what fusing the whole kernel is worth (against `baseline`) and what
the code is worth (against `gemmforge-chainforge`), at the launches the old
generators made. Where a kernel is one chain, it is one launch in both, and
the comparison is of the code alone. `suites/seissolforge.py` measures the
kernels of a time step in all five, in one run.

What the two generators are handed -- every matrix's box and region, the
alignment a GEMM's rows are rounded to, the factors -- is yateto's
(`forge.lower`), checked against the same recording as the cut
(`tests/bench/test_bench_forge.py`): the same matrices and factors, and the
same code but for the routines' names. The op list itself is the one yateto
hands both: SeisSol picks the same cost estimator for TensorForge and for
gemmforge-chainforge, and the exports are laid out dense, which is all
gemmforge takes. Products of several simulations are of a rank the two do not
take, and only the elastic system's kernels were checked: the suite takes an
elastic export of one simulation and refuses any other.

The generators are optional: `pip install -r
tools/bench/requirements-forge.txt` installs the commits the lowering was
checked with, and without them the two configurations build nothing and say
why. Their kernels are held against NumPy like any others: their buffers are
filled as TensorForge's are. Like the split
suite's, the workloads carry the kernel's name with a suffix,
`gpu_volume~legacy` (`capture.Legacy`), so that no other reader sees a second
measurement of a kernel. `publish.py` draws what the comparison is worth
(`figures/legacy-*`), where the kernels move under the roof
(`figures/legacy-roofline-*`), what the old generators make of each kernel
(`tables/legacy-*`), and a time step built by each against the elements it
carries, on every machine (`figures/legacy-rampup-*`).

## Symbols and build units

The emitted symbol is `kernel_kernel_<digest>`, a digest of the generated source
with the name taken out. The source records the options it was built with
(`// options: ...`), so two configurations of one workload never share a
symbol, and two workloads that generate the same kernel under one configuration
always do.

The build unit is one binary per `(target, datatype, options, lane ceiling,
partition, generator)`, holding every workload in the suite. Inside a binary
the configuration is fixed; across binaries the configuration is the binary's
identity and goes in the manifest. The batch is a runtime argument and forces
no rebuild.

Unique per kernel is not unique per workload: two workloads can generate the
same kernel — a pointwise operation that does not change with the order, for
one — and one binary cannot define its symbol twice. The second is built into
no binary and reported as `same kernel as <first>`; the first one's number is
its number.

## Why the manifest is not optional

`kernel_kernel_6dfbb1ec88226b8d` is not a name anyone can read. Every run writes
a manifest mapping symbol to workload, descriptors, configuration, launch
geometry and the static figures the compiler reported, and every report is
joined against it.

The digest earns something in return: it is a content key over the generated
source, so the same symbol in two runs is the same kernel, and two different
kernels cannot collide onto one name. Comparing runs is a join, not a guess.

## Why a configuration is measured against another in one run

The device's clock moves between processes, and the runner starts one process
per measurement. On an sm_120 laptop part the same binary timed six times over
`localFluxAll` spanned 6.3 %, while one process's own min-to-p90 stayed under
1 % -- so two configurations timed one after the other differ by the clock as
much as by the code. Two builds of a *byte-identical* kernel came out 7.5 %
apart that way, and the difference was read as a result.

`--repeat` (3 by default) therefore makes a pass over *every* row before
starting the next, and keeps the best; interleaving spreads the drift over all
of them instead of over the order they were built in. The spread across passes
is reported in the `+/-` column, and a difference smaller than it is not a
difference. The same two identical kernels now agree to 0.04 %.

## Across runs: `compare.py`

`plot.py` draws one run. The questions that come after a campaign are about
the field rather than a point in it — does a configuration help everywhere or
only here, does the picture hold as the order grows, does a kernel that is
memory-bound on one machine stay memory-bound on the next. `compare.py` reads
a whole tree of runs at once and writes a PDF.

```bash
./compareall.sh eval/                         # one campaign
./compareall.sh gb200/ mi300/ laptop/         # three machines, rsynced back
./compareall.sh eval/ -- --metric gflops --per-arch-order
python3 tools/bench/compare.py eval/runs eval/ceiling --out eval/compare
```

`evaluate.py` runs it as its last step, so `runall.sh` produces the
cross-cutting views too; `compareall.sh` is for the common case where the
data is already there and possibly from several machines.

| view | needs | the question |
|---|---|---|
| `devices` | | which machines are these, and what did they turn out to do? |
| `bandwidth-peak` | a ceiling with the bus | how much of its own memory bus does each machine deliver? |
| `intensity` | ceilings | is each kernel memory- or compute-bound, on each machine, and by how far? |
| `kernels` | | what each kernel needs and carries — the numbers the charts divide by |
| `flopmix` | `executed_flops` | how much of the arithmetic the kernel issues does the operation need? |
| `configs` | 2+ configurations | does a configuration help everywhere, or only on one kernel? |
| `order` | 2+ orders | how does the cost move as the discretisation order grows? |
| `archs` | 2+ machines | the same kernel on each machine, as it ran |
| `portability` | 2+ ceilings | the same, with each machine's own ceiling divided out |

Two of them are tables rather than charts, and on purpose: six unrelated
quantities about four machines is something a reader looks a value up in, and
a chart of it would be six bar charts sharing an axis they have no business
sharing.

A kernel is its name **and** the export it was captured from. Over the
exports in `data/`, the compulsory intensity under the one name
`gpu_localFluxAll` spans 3.6 to 38 flop/byte (dense, per element), and 141 of
the 142 names spread by more than a factor of two -- the name alone is shared
by every order, precision, simulation count and equation. So `run.py` writes the
export's configuration into every row (`capture`, `equation`, `order`,
`precision`, `simulations`, `mechanisms`; `capture.py`), and the readers key
a kernel by both.

The exports in `data/` are the first captures: seissol21, recorded with the
exporter's first settings (`tools/seissol_export.py`'s defaults: the stars
dense, the fluxes not premultiplied, the stroud rule; and a family's members
numbered as handed over, `--member-order iteration`), and kept as they are
so that what was measured on them stays reproducible.
`data/seissol63/<backend>/<tag>.json.xz` holds the same configurations, with
orders 7 and 8, as SeisSol's GPU builds generate them today: seissol63, each
backend with its build's settings (`cuda`: the fluxes premultiplied; `oneapi`
not; both the dunavant rule, plasticity `sq`, and TensorForge among the gemm
tools, which stores the stars sparse).  sm_90a and sm_100a record the same
descriptions, so `cuda` holds one set.

Both sets are stored compressed, `<tag>.json.xz`: the first one's 170 MB of
JSON are 3 MB then.  Every tool here takes a capture either way, and by the
name it was written under: `data/elastic-4-d-s1.json` is the file with `.xz`
behind it where only that is there (`capture.stored`).  `xz -dk` unpacks one
to look at.

A family of more than one parameter is numbered otherwise in these sets
than SeisSol numbers it.  yateto, and SeisSol with it, calls the member of
parameters p over a space of shape (n0, n1, ...) by its index with the
first parameter fastest, k = p0 + n0*p1 + n0*n1*p2 ...; the first captures,
the seissol63 set and the fixture store (`tests/seissol_suite.py`) number
the members in the order yateto hands them over, the last parameter
fastest: over (n0, n1), k' = p0*n1 + p1.  So the seissol63 set's
`gpu_neighboringFlux[1]` (a family over (4, 4)) is SeisSol's `[4]`; `[0]`
and the diagonal agree.  The same holds for `neighborFluxExt`,
`projectToDR`, `nodalFlux`, `evaluateAndRotateQAtInterpolationPoints`, the
Vtk projections, and the fixture store's three-parameter neighbor fluxes; a
family of one parameter is numbered alike.  Nothing measured or keyed on
these sets reads another member of such a family than `[0]`.
`tools/seissol_export.py` names members as SeisSol does, and says so in the
config (`member_order`); `--member-order iteration` records the sets'
numbering, byte for byte.

A run that predates those fields is placed by its **directory name** --
`elastic-6-s-s1` as `evaluate.py` names an export, or `elastic-linearck-o8-s`
as the recorded suite calls a configuration. A row is believed over its
directory, and a run whose name says neither is left out of the order views
rather than placed at zero.

A machine is its architecture, unless one architecture ran under more than one
backend -- SPMD and ESIMD on an Intel GPU. Then each backend is a machine of
its own, `oneapi-pvc` beside `esimd-pvc`, under the architecture's ceilings:
both make kernels of the same names, and one machine of the two would keep one
backend's measurement and drop the other's.

`archs` and `portability` answer different questions and the difference
matters. `archs` is absolute and ranks the *machines*; a set holding a laptop
part and a data-centre one spans two orders of magnitude, which is why its
axis is logarithmic. `portability` divides each machine's own ceiling out and
ranks what was *made* of them, which is the number a generator is answerable
for.

## Which flop count a chart is against

There are three (below), they differ by 3.6x on `gpu_localFluxAll`, and a
GFLOP/s that does not say which it means is three different numbers. So every
chart says, in its axis, and `--flops` chooses:

```bash
python3 tools/bench/plot.py out/bench.json --flops executed   # the default
./compareall.sh eval/ -- --flops nonzero
```

**`executed` is the default, and the roofline is why.** The question a roof
asks is whether the machine's arithmetic is the limit, and the machine issues
what the *built kernel* performs: a destination twenty rows wide computes on
thirty-two lanes, and the multiply-add filling the other twelve is issued,
retired and counted by the profiler. Against the dense figure the same point
sits 2.2x too low on `gpu_localFluxAll` — the difference between a kernel at a
third of its roof and one at two thirds. Both axes move together: a point
placed at the dense intensity and drawn at the issued rate is on neither
roofline.

What the default costs is worth stating: `executed_flops` is counted off the
emitted program and measured against ncu it is **never below** the hardware
figure and up to 1.53x above it (`derivativeTaylorExpansion`, where arithmetic
reaches fewer lanes than its guard claims; exact on `localFluxAll`, 1.07 on
`volume`, 1.14 on `derivative`). So a fraction of the roof on this basis is a
ceiling, and the needed-over-issued fraction in `flopmix` is a floor.

`nonzero` is the one to ask for when the question is science per second rather
than silicon per second, and `dense` reproduces what these charts drew before.
Where the analysis pass could not count a body, `executed_flops` is missing and
that point falls back to the dense count rather than vanishing from the
chart — the note says how many did.

What the three counts do *not* appear as is one number: `flopmix` draws all
three, because the gap between them is the generator's business and a roofline
drawn honestly about the machine says nothing about it.

## What a kernel is: `describe.py`

A table of kernels written by hand describes the kernels somebody remembered.
An export carries every operation yateto handed the backend, with the tensors'
own names and index labels, so the formula is in it, and `describe.py` reads it
off: temporaries written once and read once are put back into their reader, a
run of statements that differ only in a family index becomes one sum over it,
and a regular recursion becomes one rule.

```bash
python3 tools/bench/describe.py tools/bench/data/elastic-4-d-s1.json \
    --kernels gpu_localFluxAll,gpu_derivativeTaylorExpansion
python3 tools/bench/describe.py tools/bench/data --csv kernels.csv
```

```text
Q[kp] += sum_i rDivM(i)[km] fMrT(i)[ml] I[lq] AplusTAll(i)[qp]  (i in 0..3)
I[ab] = sum_i power(i) dQ(i)[ab]  (i in 0..3)
```

Twelve operations and eight temporaries in the export are that one sum; the
time derivatives, computed one from the other with the time integral
accumulated between them, become the rule
`dQ(j+1)[kp] = sum_i kDivMT(i)[kl] dQ(j)[lq] star(i)[qp]` for each `j` and
the integral once.

Each formula comes in three spellings: plain text, LaTeX (with the names the
generated code uses, or a paper's notation through `NOTATION`), and yateto's
own (`Q['kp'] <= Q['kp'] + sum(... for i in range(4))`). Beside it: the
operations, temporaries and steps the export has, its operators with their
shapes and densities, and the cost model's counts per element. The bytes are
asymptotic -- an operator every element shares is read once per launch -- so
the intensity is the one a large launch approaches.

What is written by hand is only what no export can say: which step of the
scheme a kernel is (`ROLES`) and how a paper spells a tensor (`NOTATION`). The
tests check that every role names a kernel some export has, and that every
tensor an export names appears in its formula.

The export also says how much of each tensor a kernel reaches -- the bounding
boxes of its operations: `dQ(3)` at order 4 is one row of the twenty it has --
and where an operator's nonzeros are (`extents`). `publish.py` draws the
formulas with that, to scale: each tensor a box of what the kernel reaches of
it, filled where every element has its own, framed with its nonzeros where all
elements share it (`figures/operations-*`, in parts where a time step is
taller than a page), and the shared operators beside each other
(`figures/operators-*`).

## Everything as a PDF

Both plotters write SVG and PDF from one list of primitives (`pdfout.py`),
neither converted from the other. The SVG is the better thing to read at the
machine — it carries `<title>` tooltips with the exact figures and a browser
is already there. The PDF is the better thing to send: one file, every chart
in order, printable at any size, and it goes into a paper without a
screenshot.

It is written by hand for the reason the SVG is: this directory runs on a
login node somebody else administers, where `pip install matplotlib` is not a
thing that reliably happens. Nothing here is a chart type a library would draw
better — these are lines, bars, dots and rules — so a library would buy a
dependency rather than a capability. Latin-1 only, and the typographic
characters the charts use are transliterated rather than dropped.

## For a paper: `publish.py`

```bash
python3 tools/bench/publish.py eval/ --out pub/ --compile
python3 tools/bench/publish.py gh200/ mi300a/ pvc/ --out pub/
python3 tools/bench/publish.py eval/ --seissol seissol-runs/ \
    --clustering mesh-clustering.csv@elastic-4-d --out pub/
python3 tools/bench/publish.py --out pub/           # the kernels alone
```

`compare.py` is for looking at a campaign; `publish.py` is for putting one in a
paper. It reads the same trees through the same `collect` and writes pgfplots
figures and booktabs tables (`texout.py`) set in the document's own fonts at
its column width -- a chart drawn here in Helvetica at 760 pixels comes out at
a third of a point per pixel in a 3.5-inch column. Every output is a bare
`tikzpicture` or `tabular` to `\input`, beside the CSV of the numbers it draws,
so that a figure can be set again without being measured again and a number in
the text can be checked against the figure. `standalone/` has each figure as a
document of its own for `\includegraphics`; `preview.tex` sets all of them with
a suggested caption, after a page listing what was not made and why.

| output | the question |
|---|---|
| `tables/kernels` | what does each kernel compute? (`describe.py`) |
| `tables/intensity`, `figures/intensity-*` | how many flops per byte, at each order and precision, against each machine's ridge? |
| `tables/bound-*` | is a kernel memory- or compute-bound on each machine, per order, and how far from the ridge? |
| `figures/operations-*` | what does each kernel multiply, drawn to scale, per equation and order? |
| `figures/operators-*` | where are the nonzeros of the operators the elements share? |
| `tables/machines` | what did each machine turn out to do, per precision? |
| `figures/roofline-*` | where does each kernel sit, and which way does the order move it? |
| `figures/peak-*` | how close to the roof, the bus and the FMA rate does a full launch get? |
| `figures/rampup-*`, `tables/rampup-*` | from how many elements on is a launch worth its cost? |
| `figures/lts-*` | how much of local time stepping do the launch costs leave? |
| `figures/breakdown-*` | where does a time step's time go, per order? |
| `figures/timesplit-*` | where did a SeisSol simulation's time go? |
| `figures/throughput-*` | what did SeisSol get through on each machine? |
| `tables/portability`, `figures/cascade-*` | how evenly does a kernel reach each machine's roof? |
| `figures/machines-peak-*` | at one order, how close does each machine come to its own roof, triad and FMA chain, kernel by kernel? |
| `figures/machines-rate-*` | at one order, what rate and bandwidth does each machine reach, kernel by kernel? |
| `figures/machines-step-*` | what does a time step cost per element on each machine? |
| `figures/machines-rampup-*` | from how many elements on is a time step worth its launches, on each machine? |
| `figures/machines-rampup-time-*` | the same as a time: what does a step take per element, from a few elements to a partition? |
| `figures/machines-roofline-*` | where does each kernel sit under each machine's own roof? |
| `figures/configs-*` | does a configuration -- the matrix units, another generator -- help? |
| `figures/fusion-*` | what is fusing a kernel's chain worth? |
| `figures/legacy-*` | what does TensorForge gain on gemmforge and chainforge -- and how much of it is fusion, how much the code? |
| `figures/legacy-roofline-*` | where does a kernel move under the roof, from the old generators' launches to one? |
| `tables/legacy-*` | how many launches do the old generators make of a kernel, and what do they move? |
| `figures/legacy-rampup-*` | what does a time step take per element, built by TensorForge and by the old generators, against the elements it carries, on each machine? |
| `figures/steprate-*`, `-hw-*`, `-nz-*` | SeisSol's proxy figure per machine: what rate does a time step reach, against its time and against its elements, built by each -- in the dense count and the nonzero one, each alone? |
| `figures/lanes-*` | how much of the arithmetic a kernel issues is needed? |
| `figures/resources-*` | registers, spills and code against the instruction cache, per order |
| `figures/precision-*` | what does double cost against single, beside what bytes and FMA rates say? |
| `figures/simulations-*` | what are fused simulations worth per simulation? |
| `figures/traffic-*` | how much more than it had to did a kernel move through DRAM? |
| `tables/buildcost-*` | what did generating and compiling the kernels cost? |

A figure is one machine, one precision and one equation, and a line joins the
orders of one kernel: a kernel is its name and its export (`capture.py`), never
its name alone; the figures across machines are the exception (below). A run
of another generator brought in with its own `config` label is drawn against
the reference like any configuration.

**What a kernel is called.** A figure or a table sets a kernel under a short
label of its part in the scheme (`LABELS`), the same for an elastic kernel and
its viscoelastic counterpart, as their colors are (`SLOTS`): `derivative`;
`integral` for `derivativeTaylorExpansion` and `derivativeTaylorExpansionEla`,
which form `I = sum_j tau_j d_t^j Q` from the time derivatives -- a time
integral or, with other weights, a point in time; `volume` for `volume` and
`volumeExt`; `local` for `localFluxAll` and `fluxLocalAll`; `neighbor` for
`neighboringFlux` and `neighborFluxExt`; and `anelastic` for the viscoelastic
`neighbor`, the anelastic update after the neighbor fluxes -- its `local`, the
same update after the local fluxes on its own, is `anelasticLocal`. A variant
keeps its index but for `[0]`, and any other kernel keeps SeisSol's name. The
kernel table sets SeisSol's name under each label; the CSVs, the comments atop
the files and the list of what was not made keep SeisSol's names, as the data
has them. Each equation's kernels are drawn apart from the other's, or under
its name in a table of both, so that no figure or table sets two kernels under
one label.

**Which side of the ridge.** `tables/bound-*` is the intensity table made lean
for a paper: one precision, the orders as columns, the flops the operation needs
per compulsory byte (`--flops dense` for a dense implementation's) -- and beside
each number a mark per machine, in the order `tables/machines` lists them: a
circle below the ridge, where the memory bounds the kernel, a square above it,
where the arithmetic does, the darker the further from the ridge -- within a
factor of two, of eight, or beyond (`BOUND_STEPS`). The backends of one GPU
share its ridge and its mark.

**What each machine did.** `tables/machines` gives per precision the FMA
chain, the triad over that type and the ridge, the one over the other: the
ridge every roofline and every mark is drawn against, which therefore follows
from the two printed beside it -- the triad over floats and the one over
doubles differ where scalar loads hold the first back. Each roofline names the
precision of its roofs. The bus is left out where the runtime reports a memory
clock that does not give it (`BUS_UNREPORTED`: gfx942, whose HBM3 it reports
at half its rate).

**The time step.** The breakdown and the ramp-up add the kernels up the way
SeisSol launches them on a GPU (`STEP`, read off SeisSol's
`src/Kernels/LinearCK*` with the local fluxes combined, the default): the
neighbour flux once per face and face relation, sixteen launches of about a
quarter of the elements each, the four relations of a face on streams of their
own. Per element that is the neighbour flux four times, which is what the
breakdown stacks -- the kernels piled up roughly by what they take of a step,
the most at the foot and the volume integral on top, the key listing them as
they stand (`STACK`). The ramp-up depends on the launches themselves, and the
streams are where it is uncertain: the solid line takes the relations of a face
as one launch, the most the streams can give, the dashed one has them run one
after another, the least. A measured step lies between the two. Both need every
batch's quarter measured, which the sweep in `RAMPUP_BATCHES` has, and which
`evaluate.py` runs every export of one simulation over.

**The cost of a launch.** `t(n) = t0 + c n` is fitted per kernel and order,
weighted by `1/t^2` so that the small launches the fit is about are not drowned
by the large ones, and `n_1/2 = t0/c` is the batch at which a launch reaches
half its asymptotic rate (Hockney). The table gives `t0` from the lowest to the
highest over the orders and `n_1/2` per order; the CSV adds the smallest batch
that measured half the best rate, and how far the worst point lies from the
line.

**Portability.** Pennycook's performance portability: the harmonic mean, over
the machines with a roof in the precision, of the fraction of each one's own
roof a full launch reaches. A machine that built or ran the kernel and produced
no number makes it zero, as the definition has it -- `collect` keeps those rows
in `Field.failed` -- and one that was not asked to run it leaves it open: a
gap in a campaign is not a failure of the code.

**Across machines.** The figures named `machines-*` turn the others round: one
equation, one precision and one order -- every order measured, each a figure
of its own -- and the machines side by side, each in the place and the colour
it keeps in all of them, by name with its numbers by value (`sm_80` before
`sm_100`). The peak's bars stand per machine rather than per order, as shares
of the machine's own roof, triad and FMA chain (`machines-peak`) and as the
rates themselves (`machines-rate`); a cross at the foot of a bar is a kernel
the machine built or ran and got no number from. The time step is the
breakdown's stack per machine, the ramp-up the step's rate per machine, and
the roofline divides each machine's ridge and FMA chain out, so that one roof
stands for all of them, a panel per kernel. A figure needs two machines; the
shares and the roofline, two with a ceiling in the precision.
`machines-rampup-time` is the ramp-up as a time: what a step takes per
element, the relations of a face taken as one launch (the CSV adds them one
after another where the quarters were measured), on the axes of
`legacy-rampup`, which sets TensorForge's step (solid, filled) against the old
generators' (dashed, hollow), both from each machine's legacy run, with their
time over TensorForge's below. A time and not a rate, as their kernels carry no
count of what they issue; that one needs a single machine.

Three options set the figures across machines for a page. `--machines A,B,...`
draws those machines alone, each in the place and the color it has among all
of them, so that a figure of four machines of six has the colors of the one of
six. `--common-axes` puts the rate figures of one precision and order -- one
per equation -- on the same scales, so that the elastic and the viscoelastic
one read alike. `--bandwidth-unit TB/s` draws their bandwidth in TB/s; the CSV
keeps GB/s. On the default flop count a rate figure stands on two counts where
a kernel reached a matrix unit and so carries no count of what it issued: its
bars are on the dense count, which the note atop the figure counts.
`--flops nonzero` puts every bar on what the operation needs.

`steprate` is SeisSol's proxy figure drawn from the benchmark, per machine: the
rate a step reaches against the time a step of n elements takes, both
logarithmic, the steps of one n joined across the builds, and against n from a
thousand on. TensorForge and ChainForge (gemmforge-chainforge) come from the
machine's legacy run, TensorForge alone from its main run where it has none, at
the order nearest `--order`. Its hardware flops are the dense count, the same
for both builds, from TensorForge's rows, so that the curves stand apart by
their times alone. The nonzero count is a second ordinate on the right of each
panel: the same curves on a scale the nonzero flops over the dense times the
left one, a unit and not another measure. `steprate-hw-*` and `steprate-nz-*`
are the figure in one count each, its ordinate on the left; the CSV has both.
Each panel is a figure of its own, for a grid of them, and the pair is a third.

`--provenance TEXT` (repeatable) puts what the trees do not all say -- the
campaign, its commit, the jobs -- as a comment atop every figure and table,
after the one saying what generated it, and into `manifest.json`.

**Local time stepping.** A clustering is what local time stepping makes of a
mesh, and SeisSol writes it down itself: `<prefix>-clustering.csv`, per rank,
cluster and layer -- interior or copy -- the cells a launch carries and the
cluster's timestep. `--clustering FILE[@TAG]` reads one, TAG naming the export
its kernels are at (`elastic-4-d`); a run under `--seissol` brings its own.
Every layer is a launch of its own once per step of its cluster, so with a time
step costing `t0 + c n` the clustering prices itself (`seissolrun.py`): the
ideal speed-up over global time stepping counts cell updates only -- SeisSol's
"theoretical speedup" -- and the predicted one adds a launch's fixed cost to
every layer and step, on the slowest rank. The figure puts the two beside the
speed-up a pair of runs measured, and the cell updates by launch size beside
each machine's `n_1/2`. `--clustering synthetic` is the series in
`clusterings/`, written down to lay the figure out until a mesh's is at hand;
every figure drawn from it says so. Left out of the model, and said: the Taylor
expansion a cell computes for a neighbour in another cluster, dynamic rupture,
and everything outside the kernels.

**What the runs say.** `--seissol` reads SeisSol's run summaries
(`<prefix>-summary.json`, schema `seissol-run-summary/1`): the cell updates per
second and rank for the throughput, the time per compute region, the compute
outside them and the blocking IO for where a simulation's time went, and
SeisSol's own fit of a region's time against the cells a launch carried, which
the LTS figure draws dashed beside the benchmark's `n_1/2`.

**Fusion.** `suites/seissolsplit.py` measures every kernel whole and as one
launch per operation (`split_description`), in one run; the figure adds the
pieces up per batch and sets the sum against the whole kernel of the same run,
at the largest launch and at the smallest, where the pieces' extra launches
weigh most, beside the bytes they move against the kernel's.

**What explains the curves.** The share of the issued arithmetic the operation
needs, and what a dense implementation would do against it, per order and
machine; registers and spills as the compiler reported them, and the code the
emitter laid down against the instruction cache TensorForge assumes for the
target (`analysis.icache`); double against single beside the two ratios a bound
kernel would show -- 2 for the bytes, the machine's for its FMA rates; fused
simulations; and, where `profile.py` ran, the DRAM bytes it counted over the
compulsory ones, matched to the run by the machine and the kernel's symbol.
`build.py` records what generating and compiling every kernel cost, which the
build tables sum per export -- for all of a configuration's kernels with
`suites/seissol.py` and `--build-only`. The matrix units are a configuration of
their own, `tensor-cores`, drawn against the reference with the rest.

Nothing is drawn that was not measured: no roofline without a ceiling of the
kernel's own precision, no ramp-up from fewer than three batches, no time step
with one of its kernels missing at a batch. What was left out is listed, with
the reason, in `manifest.json` and on the preview's first page.

## Reading the output

The launcher sizes its grid `min(occupancy_gridsize, numElements0)`, so below
saturation a kernel is launch-bound and its throughput describes the runtime
rather than the code. That is why the runner sweeps the batch and prints
nanoseconds per element beside the totals: where that column has stopped
falling, the grid is full. A single batch would produce one number and no way
to tell which regime it came from.

Two clocks per row. Wall time over back-to-back launches on one stream includes
the launch overhead, which SeisSol pays for real — it dispatches thousands of
small kernels per timestep. Device event time around one launch excludes the
queueing and is what an achieved FLOP-per-second should be divided by. A SYCL
launcher submits internally and does not return its event; the driver takes
it from the in-order queue instead (`sycl_ext_oneapi_in_order_queue_events`,
queue built with `enable_profiling`). Where the extension is missing, the
device clock is reported absent rather than as a zero.

## Three flop counts, and which one a rate is against

A row carries three, because "how many floating-point operations is this
kernel" has three answers and they differ by more than a factor of three:

| field | what it counts | `gpu_localFluxAll`, elastic o4 |
|---|---|---|
| `nonzero_flops` | what the operation needs, structural zeros taken out | 25 092 |
| `flops` | what a dense implementation performs | 40 680 |
| `executed_flops` | what the built kernel performs, and what a profiler counts | 90 576 |

The first two come from `analysis.cost` and are of the *operation*: they count
the destination box. `nonzero_flops` matches yateto's `nonZeroFlops` exactly
for 113 of 119 kernels of an elastic order-4 export, so it is the figure to
quote as the science's arithmetic. The third comes from the emitted program
(`analysis.pipeline.executed_flops`) and is the only one that knows a
destination twenty rows wide is computed on thirty-two lanes.

`gflops` divides by `flops`, which is the middle one and the conservative
reading of "what this implementation is for". Dividing by `nonzero_flops`
would credit the kernel for sparsity it does not exploit; dividing by
`executed_flops` would credit it for padding. Both are recorded so a plot can
say which it meant -- and their ratio is the two things worth improving, named
separately.

`executed_flops` is an upper bound rather than an identity. Against `ncu`'s
`smsp__sass_thread_inst_executed_op_{fadd,fmul,ffma}_pred_on` on sm_120 it is
exact for `gpu_localFluxAll`, 7-14 % over for `volume`, `neighboringFlux` and
`derivative`, and 53 % over for `derivativeTaylorExpansion`: what it cannot
see is arithmetic that reaches fewer lanes than the guard it sits under
claims.

## Profiling

`profile.py` runs the same binary in its `profile` mode — a fixed number of
dispatches after the warm-up, no clock of its own — under `ncu`, `rocprofv3`,
`unitrace` or `vtune`. One workload per process, which keeps a counter
collection small and keeps `rocprof-compute`, which re-runs the application
once per counter pass, to a runtime measured in seconds.

```bash
# what is installed, and which metrics it knows
python3 tools/bench/profile.py --probe

python3 tools/bench/profile.py suites/corpus.py --dry-run
python3 tools/bench/profile.py suites/seissol.py --tool rocprofv3 --out prof/
```

Only a short set is normalized: duration, DRAM bytes each way, L2 bytes,
achieved occupancy, launch geometry. Everything else stays in the vendor's own
file, kept beside the normalized rows rather than parsed. Normalizing more
would mean claiming `dram__bytes_read.sum` and `FETCH_SIZE` are the same
quantity in more places than they are, and that claim fails as a table that
looks comparable and is not. Cross-vendor comparison belongs to `run.py`: a
launch counted with a steady clock is the same measurement everywhere and a
hardware counter is not.

The column worth the trouble is `x`, the traffic amplification: measured DRAM
bytes over the compulsory bytes the cost model says the operation could not
avoid. For a batched small-operator kernel that ratio is the whole question —
an `Addressing.NONE` operator matrix is read by every block and should be an L2
hit, so near one means the cache did its job and near the block count means it
did not. No timing run can tell those apart; they differ in where the bytes
came from, not in how many arrived.

Once the traffic is what it has to be, the next question is what the kernel
waits for. `--metrics` takes the vendor's own names for that, a leading `+`
adds them to the short set, and the figures stand in a table below it:

```bash
P=pct_of_peak_sustained_elapsed
M=l1tex__data_pipe_lsu_wavefronts.avg.$P,lts__throughput.avg.$P
M=$M,dram__throughput.avg.$P,sm__inst_issued.avg.$P
python3 tools/bench/profile.py suites/seissol.py --tool ncu \
    --configs one-element,multi-element --batch 131072 --metrics +$M
```

The first of these is the one nothing else shows on NVIDIA: how busy the data
stage of the L1 cache is, which every access passes, those to shared memory as
well, a cycle for each group of threads whose addresses it takes at once. On a
GH200 it is 74 to 86 % busy in the kernels of one element a block of SeisSol's
predictor at orders 5 to 7 and of its volume integral at orders 6 and 7, with
L2 and the memory at no more than half of what they can do: fewer and wider
accesses are what makes those faster, not fewer operations. Where none of the
four is near its peak, the threads wait for results of their own and for loads
that are under way, and what is left is more of them on a multiprocessor, or
fewer steps that depend on each other. The predictors of several elements a
block at orders 6 and 7 are such kernels: 14 and 10 % of the instructions a
multiprocessor can issue, 26 and 17 % of the data stage.

Intel has two entries. `unitrace` is the default because it needs no license
and gives kernel timings; the memory counters are behind `--tool vtune`, which
collects and then reports, hence two commands. A roofline on that stack is
Advisor's own (`advisor --collect=roofline --profile-gpu`) and is named rather
than wrapped — it runs its own calibration, and a wrapper that got the
calibration wrong would produce a plot that looks like Advisor's and is not.

Vendor command lines move between releases, so every flag lives in one adapter,
`--dry-run` prints the exact command without running it, and `--probe` asks the
installed tool which of the default metrics it knows (`ncu --query-metrics`,
`rocprofv3-avail pmc-check`). A metric the tool rejects is dropped with a note
rather than failing the run.

Counter access is a privilege. Without `CAP_PERFMON`, or with the NVIDIA
driver's `NVreg_RestrictProfilingToAdminUsers` at its default, `ncu` collects
nothing — which is a machine configuration and not something a flag here can
work around. `run.py` never needs it.

## Rooflines

The ceilings are measured, not looked up. `hw_descr_db.yml` carries what the
code generator may emit and deliberately not what the hardware sustains — a
clock rate is not a code-generation constraint, and a database with one in it
is wrong every time a machine is power-capped. A datasheet peak is worse: it is
a number at a boost clock the machine may never hold, for an instruction mix
the vendor picked, and "we are at 12% of peak" is then mostly a statement about
the divisor.

```bash
python3 tools/bench/roofline.py --ceiling-only            # just the roof
python3 tools/bench/roofline.py --ceiling-only --datatype F64 --out ceil/F64
python3 tools/bench/roofline.py out/bench.json --out roof/
```

A roof is one precision's. The FMA chain is built for one type, and a
double-precision kernel placed under the single-precision roof sits as far
below it as the part's two rates differ -- twice on a data-centre part,
sixty-four times on a consumer one. So `evaluate.py` measures one ceiling per
precision its exports are in (`ceiling/F32`, `ceiling/F64`), and the readers
place a row only under the roof of its own precision; where there is none, the
row has no roofline point rather than the other precision's.

A matrix unit, or a precision emulated on one, is a further roof over the same
memory roof, and is recorded beside the measured one rather than in its place:
`--unit matrix:m8n8k4=19.5` (TFLOP/s; from `rocprof-compute --roof-only`, say)
or `--unit emulated:3xtf32=...` (the native rate over the scheme's passes). The
form is part of the name because the rate is the form's. The fraction of the
roof stays taken against the vector roof: nothing in a row says yet which unit
a kernel was built for, and `executed_flops` is absent for a build with a
matrix instruction in it.

Two microbenchmarks, built with the same recipe as everything else here: an FMA
chain with enough independent accumulators to cover the pipeline, and a STREAM
triad over a buffer far past the last level of cache, counted at three arrays
the way STREAM counts it. The first repetition of each is discarded — it
carries the module load and, on a JIT stack, the compile — and the rest are
reduced with a maximum, because a ceiling is the best the machine did and a
mean over a run that was descheduled once reports the scheduler.

Where the vendor has its own roofline it is better than this one, because it
knows its own machine: `rocprof-compute --roof-only` on MI200 and newer, Intel
Advisor on the oneAPI stack. Neither is wrapped. `--peak-flops` and
`--peak-bytes` take a figure from either, and it is recorded as supplied so a
later reader can tell it from a measurement.

Points get three labels, not two. On the memory slope the lever is reuse; on
the flat it is arithmetic; and a point below half the roof its intensity allows
is bound by something the roofline does not draw — occupancy, launch overhead,
latency — which for batched small operators is the common case. Calling that
one *memory bound* would send a reader to optimize reuse that was never the
constraint.

## Charts

`roofline.py` answers one question at one launch size. The questions that come
up next are about the shape of the curve rather than a point on it, so
`plot.py` draws a family of views over the same two files. It runs nothing and
builds nothing.

```bash
python3 tools/bench/plot.py out/bench.json --peak-flops 51.8 --peak-bytes 2100
python3 tools/bench/plot.py out/bench.json \
    --roofline-json ceil/F32/roofline.json \
    --roofline-json ceil/F64/roofline.json
python3 tools/bench/plot.py a/bench.json b/bench.json --label before --label after
python3 tools/bench/plot.py out/bench.json --profile prof/ --out plots/
```

| view | needs | the question |
|---|---|---|
| `scaling` | | where does the rate stop rising with the launch size? |
| `bandwidth` | | the same against compulsory bytes |
| `latency` | | what does one element cost, and from which batch on? |
| `spread` | | is the measurement steady enough for the difference claimed? |
| `roofline` | ceilings | is the kernel allowed to go faster? |
| `trajectory` | ceilings | how does it climb toward its roof as the launch grows? |
| `efficiency` | ceilings | the same climb with the roof divided out |
| `compare` | 2+ runs | which build is ahead, per kernel, and by how much? |
| `traffic` | a profile with byte counters | how much of the traffic was compulsory? |
| `occupancy` | a profile | does the rate follow how much of the machine was busy? |
| `measured-roofline` | a profile with byte counters | where does the point move at the intensity the memory controller saw? |

On Intel the byte counters are the gap:
`vtune -collect gpu-hotspots -knob characterization-mode=overview`
carries the kernel's time, its occupancy and its SIMD utilization
but no traffic in bytes, and `global-local-accesses` refused to
collect on this stack. Advisor has them and is not wrapped,
so `traffic` and `measured-roofline` are NVIDIA and AMD for now.

Everything lands in one `index.html` beside the individual SVGs, and with
`--pdf` also in `report.pdf`, one page per view, plus a PDF per chart. A view
whose data is missing is skipped with the reason rather than drawn empty —
most often *only one batch size in the run*, which the suite's `BATCHES`
fixes.

Three of them matter more than they look. `spread` draws min to p90 from
columns `run.py` already writes, and a difference smaller than that bar is not
a difference. `compare` prints the ratio rather than two absolute axes,
pointing it the right way round for the quantity — reference over candidate
where lower is better. And `measured-roofline` draws the compulsory point
hollow beside the measured one filled: where a kernel re-reads an operand the
point slides left, often off the flat onto the slope, which changes what the
chart says to do about it.

The charts do not smooth, fit or extrapolate, and a gap in the data breaks the
line rather than being drawn across — an interpolated roofline point is a
statement about a launch that never happened. Nor do they average over
configurations: two configurations of one kernel are two curves, because
collapsing them is how one that wins everywhere and one that wins nowhere come
to look alike.

The plot is a hand-written SVG with no plotting dependency: this directory
exists to run on a login node somebody else administers, where `pip install
matplotlib` is not always a thing that happens, and an SVG opens in a browser
and diffs as text.

## Build flags

`tests/harness/toolchain.py` compiles with no optimization flag at all, which is
right for a correctness harness and wrong here — under `hipcc` that is `-O0`.
The measurement path builds with `-O3 -DNDEBUG` through its own recipe.
`-DNDEBUG` also turns `CHECK_ERR` into a no-op, so correctness has to have been
established elsewhere before a number from this path means anything.

## What a launch finds in the cache

A launch takes the same elements every time, so that up to a batch of the
last cache's size everything it reads is there: 126 MB on a GPU of a GB200,
204 MB on a stack of a Max 1550. A solver's launch finds little of its data
in the cache, since the rest of a time step has gone through it in between.
`run.py --elements N` (`evaluate.py` hands it on) sets N elements up
and lets every launch take the next batch of them, from the first again where
fewer are left; every row says how many there were (`elements`). Take N such
that its elements hold several times the cache's bytes -- 262144 for SeisSol's
kernels -- and at least two batches, or the launch is the warm one again.
`compare.py` keeps the two apart where it is given runs of both kinds: the
configuration is then `baseline, 262144 elements` beside `baseline`.

For most kernels the two agree on what is faster. The ones that wait for
memory change places: eight lanes an element instead of 32 took 1.04 to 1.08
of the time at 16384 to 32768 elements on a GB200 with the data in the cache,
and 0.92 without. A profile takes the variable the option sets,
`TFB_ELEMENTS=262144`.

## What a launch shares the device with

A launch of the benchmark waits for the one before and has the whole device.
The time of a small batch is then little more than one element's chain of
operations, and the kernel that spreads an element over more threads wins it.
A solver that hands the parts of a time step to several streams has launches
of several kernels on the device at once, each with a part of it, and what
counts is how much a kernel gets done with that.

`run.py --streams N` (`evaluate.py` hands it on) sends the launches to N
streams in turn, each over a batch of its own; a row's `wall_ns` is the run's
time over its launches, and there is no `event_ns`. `compare.py` keeps such
runs apart from the others as it does those of `--elements`: `baseline, 3
streams` beside `baseline`. For a profile the variable is `TFB_STREAMS=3`.

## What has to be warmed up

The launcher caches its grid size in a function-local `static` and does the
occupancy query and `cudaFuncSetAttribute` on the first call only. The first
launch is therefore not comparable with the rest: the timing mode discards
warm-up iterations, and the profiling mode skips the first dispatch
(`ncu --launch-skip`, `rocprofv3 --kernel-iteration-range`).
