# Faster training on other simulators: plan

> Spec: [train-on-backends.md](train-on-backends.md). Done in this session, task by task, test first.

**Goal:** training on a backend no longer rebuilds the circuit for every run.

**Architecture:** a model's circuit is recorded once as a qcml `Circuit` whose angles
are `Parameter`s; JAX computes the angles, the backend gets one table of rows, and a
custom JAX gradient applies the parameter-shift rule.

## Global constraints

- Same results as today's path (to 8 decimals); nothing changes without a backend.
- A circuit that cannot be recorded runs as today.

## Review focus

- Controlled rotations need the four-term rule.
- A gradient with respect to the data must raise, not return zeros.
- Circuits with array gates or sampling must fall back.
- A backend added by the user must work.
- Several measurements must keep the shape PennyLane returns.

## Task 1: the recorded circuit, used by `VanillaQNN` (the trial)

**Files:** `qcml/backends/recorded.py` (new), `qcml/models/quantum/vanilla_qnn.py`,
`tests/test_recorded_circuits.py` (new).

**Interface:** `model_qnode(dev, **settings)`, a decorator used where `qml.qnode` is.
It returns a normal `QNode` unless `dev` is a `BackendDevice`.

- [ ] Failing tests: trained weights equal those without a backend; PennyLane's
  device is not called; controlled rotation gradient; fallback; data gradient raises.
- [ ] Implement, run the tests, commit.
- [ ] Measure 5 training steps on Qulacs before and after. **Stop if under 3 times faster.**

## Task 2: the other trainable models

One commit per model, each with the comparison test of task 1.

## Task 3: measurements and words

`tools/speed.py`, `docs/guides/speed.md`, the slow-training warning, `CHANGELOG.md`.
