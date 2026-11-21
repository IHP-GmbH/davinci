## What this changes

<!-- One or two sentences: the behaviour before, the behaviour after, and why. -->

## How it was checked

- [ ] `pytest testing -n auto` passes, with no skip
- [ ] `flake8 python/davinci testing examples` is clean
- [ ] a new or changed command has a test that asserts a property, not a snapshot
- [ ] answers that KLayout also gives were compared with KLayout 0.30.9 (say how)
- [ ] the documentation (`docs/SYNTAX.md`, `docs/USAGE.md` and their Sphinx pages) says what the code now does

## Performance and memory

<!-- If the change touches a hot path: the design, the time and peak memory before and after, and the machine. -->

See [CONTRIBUTING.md](../CONTRIBUTING.md) for the engine's rules.
