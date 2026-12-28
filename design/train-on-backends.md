# Faster training on other simulators (issue #28)

Status: built; see the pull request for the measured numbers.

## Why

qcml lets you pick the simulator with `backend=`. Albert's goal for #28 is that
any layer can be picked at any time and runs fast, or that we know why not.
Training on a backend other than PennyLane is slow today.

## How it works today

A trainable quantum model is a PennyLane circuit (a `QNode`). With
`backend="qulacs"` (or any other), PennyLane runs it on `BackendDevice`
(`qcml/backends/pennylane_device.py`):

1. To learn how to change each trained number, PennyLane runs the circuit twice
   more per angle (the *parameter-shift rule*).
2. For **each** of those runs, PennyLane builds a new circuit object, breaks it
   into simple gates, and qcml converts it into its own `Circuit`.

In a profile of 2 training steps of `VanillaQNN` on Qulacs, step 2 was most of
the time.

## Goal

Training on any backend, also one you add yourself, spends its time in the
simulator and not in rebuilding circuits. Results stay the same.

**Not a goal:** being as fast as training without a backend. That path gets all
changes in one pass through the circuit; the parameter-shift rule cannot.

**Would count as failure:** different numbers than today, or a model that used
to train on a backend and now raises an error.

## Approaches

| Way | Idea | For | Against |
|---|---|---|---|
| **A. Record once** (chosen) | Record the gate list once; afterwards only compute the angles and call the backend | Every backend, including your own; models barely change | New code in the shared part |
| B. Simulator's own gradients | Use each simulator's built-in way to get gradients | Could be faster than A | Code per simulator; added backends may not have it |
| C. Trim waste | Cache and skip checks | Small, safe | An estimate of only 20 to 30% |

B can be added later on top of A.

## The design

One new function in `pennylane_device.py` replaces `qml.qnode(...)` when a
backend is set. A model changes only the line that makes its `QNode`. Without a
backend nothing changes.

It does four things:

1. **Record.** On the first call, turn the PennyLane circuit into simple gates.
   Keep the gate names and qubits as a qcml `Circuit` whose angles are
   `Parameter(0)`, `Parameter(1)`, ... Keep what is measured.
2. **Angles.** A JAX function `(weights, x) -> angles` computes all gate angles.
   It is compiled by JAX, so any arithmetic the model does on its inputs works.
3. **Run.** One call to `backend.expectation` or `backend.probabilities` with a
   table of angle rows: one row per data point, plus the moved rows when a
   gradient is needed. Nothing is rebuilt.
4. **Gradient.** A JAX custom gradient: the parameter-shift rule gives the
   change of the output per angle, and JAX carries it back to the weights.
   Only angles that depend on the weights are moved, not those from the data.

A small check showed that steps 1 and 2 work for a circuit like `VanillaQNN`'s:
40 gates, 28 angles, about 11 microseconds per call to compute the angles.

**When recording is not possible**, qcml uses today's path, unchanged, and logs
why. That covers: gates that take an array (`AmplitudeEmbedding`,
`QubitUnitary`), sampling with shots, measurements other than expectation
values and probabilities, and a gate list that depends on the data.

## Order of work

1. **Trial on one model** (`VanillaQNN`, Qulacs, 5 training steps). Continue only
   if it gives today's results to 8 decimals and is at least 3 times faster.
   Otherwise stop and report the measured numbers.
2. Move the other trainable models over, one at a time, each with a test that
   compares it with today's path and with training without a backend.
3. Run `tools/speed.py`, and update the speed guide, the warning text and the
   changelog with measured numbers.

## Left to the builder

- How to find which angles depend on the weights (differentiating the angle
  function once is one way; moving all angles is correct but slower).
- How large the table of rows may get before it is split (`max_vmap` is the
  obvious limit).
- How hardware backends batch these rows into jobs (they already have
  `prefetch`).

## Expected gain

Not measured yet. A guess from the profile is several times faster, at most
about 10 times. Step 1 gives the real number.
