---
name: Feature request
about: Suggest an addition to FUSE
title: "[feature] "
labels: enhancement
assignees: ''
---

## The problem

What can you not do today, or what is awkward?

## The proposal

What should FUSE do? A sketch of the API or the card element helps.

## Where it lives

- [ ] Kernel reading — shows a kernel field that FUSE does not surface yet (say which)
- [ ] Statistical layer
- [ ] Card / sheet / tables / exports
- [ ] Web UI / CLI

## Conventions

If the proposal adds a knob that changes the reading, say how it would be recorded in
`result.settings` and swept on the sheet. Knobs that silently change a reading are out
of scope.

## Kernel changes

If the feature needs the kernel to compute something new, open that part upstream at
https://github.com/forgottenforge/sigma-c-framework and link it here.
