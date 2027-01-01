<!--
    SPDX-FileCopyrightText: 2026 SeisSol Group

    SPDX-License-Identifier: MIT
-->

# Options

A kernel needs none: the defaults are chosen by the device and, where there are
measurements, by the kernel. Each option is declared in `common/options.py`
with its default, its variable and what is known about it, measurements
included. This prints all of them as they are for a device:

```python
from tensorforge.common.options import Options, registry
from tensorforge.common.target import Target

values = Options().resolve(Target('sm_90', 'cuda'))
for name, option in sorted(registry().items()):
    print(f'{name} = {getattr(values, name)!r}  ({option.env or "-"})')
```

`print(registry()['accuracy'].doc)` says what one of them does.

## Setting one

The first of these that says something holds:

1. what the caller passes, `Context(..., options=Options(multi_element='off'))`,
2. the option's own variable, `TF_MULTI_ELEMENT=off`,
3. `TF_OPTIONS`, which takes every option:
   `TF_OPTIONS=multi_element=off,lanes_per_mult=16`,
4. what the kernel's description asks for (`options`, from version 10 on),
5. the default.

What a caller sets goes into the name of the kernel, so two settings never
share one.

## Those that matter most

| Option | Variable | |
|---|---|---|
| `multi_element` | `TF_MULTI_ELEMENT` | several elements a block: `auto`, where that was measured to be faster, `force`, wherever it can be, `off` |
| `accuracy` | `TF_ACCURACY` | the least accurate arithmetic the generator may choose: `relaxed`, `ffma`, `better`, `ffma-strict` |
| `lanes_per_mult` | `TF_LANES` | over how many lanes an element goes |
| `form_dispatch`, `ceiling_dispatch`, `lanes_dispatch` | `TF_FORM_DISPATCH`, `TF_CEILING_DISPATCH`, `TF_LANES_DISPATCH` | whether the launcher has another kernel for small or large batches |
| `programmatic_launch` | `TF_PROGRAMMATIC_LAUNCH` | NVIDIA: launch before the kernel ahead has ended, where that one allows it |
| `autotune` | `TF_AUTOTUNE` | build variants, and take the one that is cheapest by the compiler's listing |

For looking into the generator:

| Option | Variable | |
|---|---|---|
| `ir_debug` | `TF_IR_DEBUG` | `1` prints what the verifier finds, `dump` every pass |
| `ir_verify` | `TF_IR_VERIFY` | `ends` or `passes`: a finding ends the generation |
