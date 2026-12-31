# Backlog for version 2

Written on 31 December 2026, the day of qcml 1.0.0 and of version 1 of the paper.

"Version 2" is **version 2 of the paper**: the same paper with results from a real quantum
computer. The library work that it needs, and the work that can follow it, is listed too.
That work goes into releases 1.1, 1.2 and so on. Only part K would need a qcml 2.0.

## How to read this list

- **P0**: version 2 of the paper cannot be published without it.
- **P1**: makes version 2 clearly better; do it if P0 is safe.
- **P2**: good for the library, not needed for the paper.
- **P3**: an idea. Decide first whether we want it.
- **Needs you**: a decision, an account or money that only the maintainer has.
- Each item says when it is done. Tick it only when that is true, with tests, docs and a
  line in `CHANGELOG.md` where the library changed. The rules in `AGENTS.md` apply.

### Order

1. Part A (decisions) and part B (rehearsal) come first: no job is paid for before both
   are finished.
2. Part C (the runs) needs A and B. Part D (analysis) is written before the runs.
3. Part E (paper text) needs C and D.
4. Parts F to J can be done at any time. Items there that change a number in the paper must
   be done before C, or wait until after the paper.

### Rules for every hardware result

- The question, the data, the settings and the test are committed **before** the first
  real job, in the way of `paper/experiments/ENTANGLEMENT_TEST.md`.
- Every result is reported, also a bad one. A failed or repeated job is listed with the
  reason.
- Raw counts are kept, with the job number, chip, date, qubits, compiled circuits, shots
  and the chip's calibration at that time.
- Every hardware number has two others beside it: the exact simulation, and a simulation
  with only the shot noise. Without them nobody can tell a machine error from bad luck.
- No tuning on the machine with the test data.
- A small run does not show a quantum advantage, and the text says so.

---

## A. Decisions before anything is sent

- [ ] **A1. Choose the provider and the account.** P0. Needs you.
      IBM and Amazon Braket are both supported by `qcml.hardware`. IBM is the simplest
      first choice, because its fake chips are already used in the tests.
      Check on the provider's own page which plan the account has, how much machine time
      it gives, and which chips it may use; plans change, so do not rely on memory.
      *Done when:* the provider, plan, chips and available machine time are written here.
- [ ] **A2. Set the limit.** P0. Needs you.
      The largest cost or machine time for all runs together, and who confirms each job.
      It is given to `HardwareBackend(max_total_shots=..., confirm=...)`.
      *Done when:* the number is written here and the script refuses to go beyond it.
- [ ] **A3. Choose the main question.** P0. Needs you.
      Proposal: *How close is a kernel matrix measured on a real chip to the exact one,
      and does error mitigation bring it closer?* It can be answered with little machine
      time and does not depend on a model being good.
      Second question: *does the accuracy of the classifier change?* With few test
      points this can only be described, not tested.
- [ ] **A4. One chip or two.** P1. Needs you.
      A second chip, or a second provider, shows whether the result is about one machine.
      It doubles the cost.
- [ ] **A5. Decide what happens when a run fails.** P0.
      Rules for: a job that is cancelled, a chip that goes offline, a calibration that
      changes between two jobs, the limit reached half way.
      *Done when:* the rules are in the test plan of B7.
- [ ] **A6. Decide the form of version 2.** P1. Needs you.
      A new version of the same arXiv entry (proposed), and whether it is also sent to a
      journal or conference. A journal may set limits on length and on format.

## B. Rehearsal and preparation

- [ ] **B1. Save the account on the computer that will run it.** P0. Needs you.
      The access token must never go into the repository, a log, a result file or a chat.
      Cloud sessions cannot reach a provider that their network does not allow, so decide
      whether the run is made from your own computer.
      *Done when:* `IBMDevice(name)` connects and shows the chip, without sending a job.
- [ ] **B2. Rehearse on the simulated device.** P0.
      `paper/experiments/hardware.py OUTPUT_DIR` without `--chip`.
      *Done when:* it finishes and the files have every column the paper needs.
- [ ] **B3. Rehearse on a fake chip.** P0.
      The same with `--chip fake`. The script uses `FakeManilaV2` today, a 5-qubit chip.
      Use the fake version that is closest to the real chip.
      *Done when:* the errors have the size that the chip's noise model predicts.
- [ ] **B4. Rehearse an interruption.** P0.
      Stop the script after a job was sent, start it again with the same `--jobs` file,
      and check that the job is collected and not paid for twice. Test it with a
      stop before sending, while waiting, and while the counts are written.
      *Done when:* a test in `tests/test_hardware.py` covers the three cases.
- [ ] **B5. Save everything that the analysis may need.** P0.
      The script saves kernel values today. Add: raw counts, job numbers, chip name and
      version, the qubits used, the compiled circuit (gates, depth, two-qubit gates),
      calibration data with their time, start and end of each job, and the machine time
      that was billed.
      *Done when:* every number and figure can be made again from the files alone.
- [ ] **B6. Fix the size of the experiment.** P0.
      Today: 24 points, 16 for training, 276 pairs for each of 2 kernels, 1000 shots,
      which is 552 000 shots. Calculate the expected error from the shots alone and from
      the noise model, for several numbers of points and shots, and choose the smallest
      experiment that can answer A3.
      *Done when:* a table of cost against expected precision is here, with the choice.
- [ ] **B7. Write the test plan and commit it.** P0.
      `paper/experiments/HARDWARE_TEST.md`: question, data, seeds, kernels, scale of the
      data, shots, qubits, mitigation, the statistic, the threshold, and what counts as
      each answer. State everything that was already seen.
      *Done when:* it is committed before the first real job.
- [ ] **B8. Choose the data.** P0.
      The script uses the hyperplanes data with a width of 0.3. Check in simulation that
      the kernel values are spread out and not all near 0 or 1: a matrix of equal values
      would look accurate on any machine.
      *Done when:* the choice and its reason are in the test plan.
- [ ] **B9. Check the measured circuits.** P0.
      On a device each pair runs the map of one point and then the inverse of the map of
      the other. Compare the compiled circuits with the exact kernel in a simulation
      without noise.
      *Done when:* the largest difference is rounding only.
- [ ] **B10. Check the compiler settings.** P1.
      `IBMDevice` uses `optimization_level=1`. Compare the number of two-qubit gates for
      levels 0 to 3 and choose before the run. All circuits of one matrix must use
      the same qubits, or the errors differ from pair to pair.
- [ ] **B11. Choose the qubits.** P1.
      Use the chip's calibration to pick qubits with low errors, record them, and keep
      them for the whole experiment.
      *Done when:* the choice is made by a script and not by hand.

## C. The hardware runs

- [ ] **C1. Smoke run.** P0. Needs you to confirm the job.
      A Bell pair and one pair of points. It checks the account, qubit order, the counts,
      the job file and the bill. Its data are not used in the analysis.
- [ ] **C2. The machine on that day.** P0.
      Readout errors, and randomized benchmarking of the qubits used
      (`qcml.device_tests`), next to the kernel runs. They explain the errors found later.
- [ ] **C3. Kernel matrix of the separable kernel.** P0.
      No two-qubit gates: it shows the errors of single qubits and of the readout.
- [ ] **C4. Kernel matrix of the ZZ kernel.** P0.
      With two-qubit gates. C3 against C4 shows what these gates cost.
- [ ] **C5. The same pairs again.** P0.
      Measure a small, fixed group of pairs at the beginning, in the middle and at the end.
      It shows whether the chip drifted during the experiment.
- [ ] **C6. The diagonal.** P1.
      The kernel of a point with itself is exactly 1, so its measured value shows the
      machine's error directly. Measure it for a few points and do not assume it.
- [ ] **C7. The same with error mitigation.** P1.
      Existing methods in `qcml.mitigation`: readout correction, extrapolation to zero
      noise, dynamical decoupling and Pauli twirling. Start with readout correction. Report
      the extra shots; compare also with the plain run given the same number of shots.
- [ ] **C8. More qubits.** P1.
      The error of the ZZ kernel at 2, 4, 6 and 8 qubits with a few pairs each. It shows
      where the kernel value can no longer be told from noise.
- [ ] **C9. Projected kernel.** P2.
      It needs one set of measurements for each point and not for each pair, so its cost
      grows more slowly. Compare the cost for the same precision.
- [ ] **C10. One trained circuit, prediction only.** P2.
      Train in simulation, then predict on the chip. Training on the chip needs two
      circuits for each angle, each point and each step, which is too expensive now.
- [ ] **C11. A second chip or provider.** P1. Depends on A4.
      The same plan, without changes.

## D. Analysis

- [ ] **D1. Write the analysis before the run.** P0.
      A script that reads the files of B5 and makes every table and number, tested with
      the rehearsal data. `make_tables.py` reads no hardware file today.
- [ ] **D2. Separate the sources of error.** P0.
      Compare the measured matrix with: the exact one; exact with the same shots; the
      noise model from the chip's calibration. What is left was not predicted.
- [ ] **D3. Measures of the matrix.** P0.
      Mean and largest error, correlation with the exact values, bias (are values
      too low or too high?), the smallest eigenvalue, and kernel alignment.
- [ ] **D4. Uncertainty.** P0.
      All pairs of one matrix share points, so they are not independent. Resample points
      and not pairs. Calculate in simulation whether the interval covers the true value as
      often as it says.
- [ ] **D5. Matrices that are not valid kernels.** P0.
      A measured matrix can have negative eigenvalues. Decide before the run whether it is
      repaired and how (`qcml.kernels.analysis`), and report both results.
- [ ] **D6. Accuracy of the classifier.** P1.
      With 8 test points one point changes the accuracy by 12.5 percentage points. Show it
      with the number of points, and draw no conclusion from it alone.
- [ ] **D7. Was the noise model right?** P1.
      Version 1 uses a simple noise model. Compare its prediction with the machine and
      say in the paper how far it was wrong.
- [ ] **D8. Figures.** P0.
      Measured against exact values for every pair; error against number of qubits;
      with and without mitigation.

## E. The paper, version 2

- [ ] **E1. New section: a kernel on a real quantum computer.** P0.
      Question, set-up, result, limits. Name the chip, the date and the qubits.
- [ ] **E2. Correct every sentence that says "not yet".** P0.
      The abstract, the note under the comparison table, the limitations, and in the
      docs `real-hardware.md` ("What has been tested").
- [ ] **E3. Say what changed since version 1.** P0.
      A short list at the end of the paper and in the arXiv comment. If a number of version
      1 changed, name the old and the new value and the reason.
- [ ] **E4. Check the comparison table again.** P0.
      New versions of the other packages may have new features. Check each entry in the
      source code and state the versions.
- [ ] **E5. Update the related work.** P0.
      Search again for papers since December 2026, especially about quantum kernels on
      real hardware. Read each one that is cited, not only its abstract.
- [ ] **E6. Read the sources that were not read.** P1.
      Some modules say that the paper of their method was not read: `optim.py`,
      `metrics.py`, `kernels/approximation.py`, `kernels/multiple.py`,
      `kernels/analysis.py`, `kernels/classical/arc_cosine_kernel.py` and
      `algorithms/integrals.py`. Read them, compare the formulas, and update the text.
- [ ] **E7. An outside reader.** P1. Needs you.
      Someone who did not write the paper reads it and runs one example.
- [ ] **E8. Independent repeat.** P1.
      Make all tables again on another computer from a clean installation. Scores must be
      equal, or the difference explained; times may differ.
- [ ] **E9. Archive the data.** P1. Needs you.
      A Zenodo record with raw counts and results, cited in the paper.
- [ ] **E10. Follow the rules of the provider.** P0.
      Check whether it asks for a sentence of thanks or a statement in publications.

## F. Stronger studies

These answer weak points of version 1. Each gets its plan before its run.

- [ ] **F1. More real datasets.** P1.
      The many undecided comparisons on the KEEL data come from the strict test for
      repeated splits. More datasets help more than more seeds. Fix the rule for choosing
      them first.
- [ ] **F2. How large a difference could we have seen?** P1.
      Calculate the power of the tests used, so that "not decided" gets a meaning.
- [ ] **F3. Larger data.** P2.
      Learning curves at 500, 1000, 2000 and 5000 samples for the models that can do it.
- [ ] **F4. A test for the trained circuits on new datasets.** P1.
      The entanglement test of version 1 uses new seeds; a repeat with other datasets is
      stronger.
- [ ] **F5. Same number of trained parameters.** P2.
      Compare trained circuits with neural networks of the same size, and not only with
      tuned ones.
- [ ] **F6. Regression.** P2.
      The library has quantum regressors, but the paper has no study of them.
- [ ] **F7. Data from quantum systems.** P1.
      The data most likely to suit a quantum model. The generators exist
      (`qcml.data.quantum_states`). Compare with classical models that get the same
      information, and say what information that is.
- [ ] **F8. Can a classical model copy it?** P2.
      Apply the surrogates and the geometric difference of qcml to every case where a
      quantum model does well.
- [ ] **F9. Noise that is closer to a chip.** P1.
      Repeat the noise study with models from calibration data, different for each qubit
      and with crosstalk.
- [ ] **F10. 16 qubits.** P2.
      Left out of the scaling study because one run of the projected kernel took 9
      minutes. Find out where the time goes; see G2.

## G. Speed

Measure first; keep only what a measurement shows to help. No result may change by more
than rounding.

- [ ] **G1. 16 qubits and more on one core.** P1.
      PennyLane Lightning was faster than qcml in the timing of version 1 (0.93 s against
      1.11 s for the ZZ map, 0.83 s against 1.00 s for the IQP map). Find out why. Things to
      measure: the use of wide processor instructions, joining neighbouring gates, and
      doing all diagonal gates of a layer in one pass.
- [ ] **G2. Projected kernel with many qubits.** P1.
      Measure state preparation, the three measurements for each qubit and the Gaussian
      part separately at 12 to 16 qubits.
- [ ] **G3. IQP circuit classifier with 8 features.** P2.
      It is the slowest model of the trained study. The same work on diagonal gates helps
      here.
- [ ] **G4. Single precision as an option.** P2.
      Half the memory. Double precision stays the default. Say how large the error is.
- [ ] **G5. Graphics processors.** P3. Needs a decision and a machine with one.
      `qcml[gpu]` only shows information about the card today; no simulation runs on it.
- [ ] **G6. Very large kernel matrices.** P2.
      Calculate in blocks and write to disk when the states do not fit in memory.
- [ ] **G7. A speed test in CI (issue 28).** P2.
      It must not fail because the CI machine is busy: compare with a reference loop on the
      same machine.
- [ ] **G8. Finish issue 28.** P1.
      Compare its list with what 1.0 does, note what is left, and close it.

## H. Library: hardware

- [ ] **H1. Plan the cost of a whole experiment.** P1.
      `plan` works for one job. Add up a kernel matrix or a model before anything is sent.
- [ ] **H2. One limit across programs.** P1.
      The limit holds in one Python program today. Two programs together can go beyond it.
      Keep the used shots in the job file, safely when two programs write.
- [ ] **H3. Mitigation as a setting of the backend.** P1.
      Today the user calls the methods by hand. A setting would make them usable in
      kernels and benchmarks, and must report the extra shots.
- [ ] **H4. Fixed qubits.** P1.
      Let the user give the chip's qubits, and return the ones that were used.
- [ ] **H5. Return the record of a job.** P0 for B5.
      Job number, times, compiled circuits and calibration through a public function.
- [ ] **H6. More circuits in one job.** P2.
      Split by the provider's own limit, and test the split with a simulated device.
- [ ] **H7. More providers.** P3.
      A guide for writing a `Device` for another provider, checked with an example.

## I. Library: noise, annealing and simulation

- [ ] **I1. Noise on more than 12 qubits.** P2.
      Random runs exist (`simulate_trajectories`). Let models and kernels choose them, and
      report the uncertainty from the number of runs.
- [ ] **I2. Compare the noise methods with each other.** P1.
      Density matrix, random runs and matrix product states on the same circuits, with a
      statistical test for the random ones.
- [ ] **I3. An angle that depends on a measurement.** P3.
      Not possible today; it is listed under "Limits" in the measurement guide.
- [ ] **I4. Annealing.** P3. Needs a decision.
      The annealing samplers and their noise belong to the package `real-sv-` and not to
      qcml, and are followed in its `docs/architecture/anneal_backlog.md`. Decide whether
      qcml should offer them through a plug-in. Open there on 31 December 2026:
  - [ ] errors that change during the anneal;
  - [ ] flux noise that is correlated between problems solved one after the other;
  - [ ] rounding of the fields and couplings to the steps of the device;
  - [ ] effects of the input and output lines;
  - [ ] a scale that differs from qubit to qubit;
  - [ ] a source for slow drift and for contact with the surroundings, chosen before code is
        written. Simulated quantum annealing samples an equilibrium, so it cannot show how
        a quantum state decays in time;
  - [ ] whether the `large_girth` optimisers need noise at all.
- [ ] **I5. Compare annealing noise with a real annealer.** P3. Needs an account.
      Without this the noise model has only been compared with the manufacturer's text.

## J. Library: quality

- [ ] **J1. Line-by-line review of the maths.** P1.
      The audit before 1.0 did not include it. One module at a time, against the source
      that the module names, with a note of what was checked. Begin with what the paper uses.
- [ ] **J2. More independent checks.** P1.
      `agreement.py` covers a part of the methods. List the methods without an independent
      reference, and add the ones where a reference exists.
- [ ] **J3. Tests with random inputs.** P2.
      Rules that must always hold: kernels are symmetric and valid, probabilities add up to
      1, a circuit followed by its inverse changes nothing.
- [ ] **J4. JAX 0.11 and later.** P1.
      The version is limited because of PennyLane. Test each new PennyLane release and lift
      the limit when it works.
- [ ] **J5. New versions of Python and of the libraries.** P1.
      A weekly CI run with the newest versions, which warns but does not block.
- [ ] **J6. Macs with an Intel chip.** P2.
      No ready file exists, so the installation needs Rust there. It costs one more machine
      in each CI run.
- [ ] **J7. Type checks.** P2.
      Check the public functions with a type checker in CI, one package at a time.
- [ ] **J8. Fold the seed rules into one place.** P2.
      Check that every random function takes a seed and gives the same result twice.
- [ ] **J9. Tutorials.** P1.
      A first kernel; a fair comparison; a first run on a chip with a cost limit; how to
      read the statistical tests. Each one runs in CI.
- [ ] **J10. Documentation in Spanish.** P3. Needs a decision.
      Only the README exists in Spanish. Each translated page must be kept up to date.
- [ ] **J11. Help from others.** P2.
      A few small, well described issues for new contributors.

## K. Changes that would break existing code

They need a qcml 2.0 and are collected here, so that they come together. None is urgent.

- [ ] **K1. Remove `n_iter` of the perceptrons.** P3. Deprecated in 1.0 in favour of
      `max_iter`.
- [ ] **K2. Remove settings that do nothing on the built-in simulator.** P3.
      Find out for each of `jit`, `max_vmap`, `dev_type` and `qnode_kwargs` who still needs
      it, warn in a 1.x release first, and remove it only later.
- [ ] **K3. One name for one thing.** P3.
      List arguments with the same meaning and different names (`random_state` and `seed`,
      `scale` and `scaling`), choose, and warn first.

## Finished when

Version 2 of the paper can be published when every P0 item is ticked, and:

- [ ] the plan of B7 was committed before the first job, and all its results are reported;
- [ ] all tables and figures are made from saved files by one command;
- [ ] the full tests, the docs and the build are green on the commit that was used;
- [ ] the maintainer has read the text, the references and the results.
