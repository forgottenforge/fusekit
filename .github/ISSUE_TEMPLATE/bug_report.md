---
name: Bug report
about: Something in FUSE does not behave as documented
title: "[bug] "
labels: bug
assignees: ''
---

## What happened

A clear description of the problem.

## Minimal reproduction

```python
import numpy as np
from fusepoint import analyze

x = ...
y = ...
r = analyze(x, y)
print(r.verdict, r.summary())
```

Attach the data (CSV) or a generator if you can.

## What you expected

## Environment

- `fusepoint` version: (`python -c "import fusepoint; print(fusepoint.__version__)"`)
- `sigma-c-framework` version: (`python -c "import sigma_c; print(sigma_c.__version__)"`)
- Python / OS:
- Where: library call / `fuse` CLI / `fuse-ui` / Hugging Face Space

## Layer

- [ ] Kernel reading (verdict, regime, sigma_c, band, gamma_O, blindness map, citations)
- [ ] Statistical layer (score, CI, p-value, sharpness, safety margin)
- [ ] Card / sheet / table rendering
- [ ] Web UI / CLI

If it is the kernel reading, please also check whether `sigma_c.analyze` alone shows the
same thing (`r.kernel.result.summary()`); kernel findings belong upstream at
https://github.com/forgottenforge/sigma-c-framework.
