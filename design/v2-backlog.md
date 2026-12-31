# Backlog for version 2 of the paper

Written on 31 December 2026, the day of version 1 of the paper.

Version 2 is the same paper with results from a real quantum computer. The plan for the
library, up to qcml 2.0, is in [qcml-2.0-roadmap.md](qcml-2.0-roadmap.md); numbers such as
"2.1.2" below are items of that file.

## How to read this list

- **P0**: version 2 of the paper cannot be published without it.
- **P1**: makes version 2 clearly better; do it if P0 is safe.
- **P2**: useful, not needed for version 2.
- **Needs you**: a decision, an account or money that only the maintainer has.
- Each item says when it is done. Tick it only when that is true, with tests, docs and a
  line in `CHANGELOG.md` where the library changed. The rules in `AGENTS.md` apply.

### Order

1. Part A (decisions) and part B (rehearsal) come first: no job is paid for before both
   are finished.
2. Part C (the runs) needs A and B. Part D (analysis) is written before the runs.
3. Part E (paper text) needs C and D.
4. Part F can be done at any time. A study there that changes a number in the paper must be
   done before C, or wait until after version 2.
5. The library items 2.1.2 to 2.1.5 and the first part of 2.5 (Azure) of the roadmap come before
   part C.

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

- [x] **A1. Choose the providers.** Decided by the maintainer on 31 December 2026: **IBM and Azure
      Quantum**. Amazon Braket is out, because there is no access.
- [ ] **A1.1 Accounts and machines.** P0. Needs you.
      For each of the two: plan, machine time or credits, price, and the chips that the account may
      use, read on the provider's own page and not from memory. Azure offers machines of
      several makers: choose one, with a price for the whole experiment.
      *Done when:* both are written here, without keys or account numbers.
- [ ] **A2. Set the limits.** P0. Needs you.
      The largest cost or machine time for IBM and for Azure, and who confirms each job.
      It is given to `HardwareBackend(max_total_shots=..., confirm=...)`.
      *Done when:* the number is written here and the script refuses to go beyond it.
- [ ] **A3. Choose the main question.** P0. Needs you.
      Proposal: *How close is a kernel matrix measured on a real chip to the exact one,
      and does error mitigation bring it closer?* It can be answered with little machine
      time and does not depend on a model being good.
      Second question: *does the accuracy of the classifier change?* With few test
      points this can only be described, not tested.
- [x] **A4. One chip or two.** Two, one on each provider (follows from A1).
- [ ] **A4.1 What the two are compared for.** P0.
      The question is whether the result of A3 holds on both machines. It is **not** which provider
      is better: one chip of each on one day cannot show that, and the text says so.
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
      that was billed. The library part is item 2.1.2.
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

- [ ] **B12. Write the Azure device.** P0.
      qcml cannot send jobs to Azure yet. Roadmap items 2.5.1 to 2.5.10, 2.5.12 to 2.5.18 and 2.5.20.
      `paper/experiments/hardware.py` gets a choice of provider.
      *Done when:* B2 to B5 also pass on a free Azure simulator.
- [ ] **B13. A size that both can pay.** P0. Before B6 is decided.
      Azure's Qiskit way takes one circuit for each job, so 276 pairs are 276 jobs for each kernel.
      If the cost is too high, use the same smaller set of pairs on **both** machines. The larger
      matrix can then run on IBM as an addition.
- [ ] **B14. The same circuits on both.** P0.
      The same data, kernels, pairs and shots, fixed in the plan. The compiled circuits differ, because
      the gates and the connections of the chips differ: report both.
- [ ] **B15. The IBM run does not wait.** P1.
      If Azure is late, IBM can run first with the same fixed plan. Its results do not change the plan
      for Azure.

## C. The hardware runs

Every item is done on IBM and on Azure, unless it says otherwise.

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
- [ ] **C11. The second machine.** P0.
      C1 to C5 on the other provider, without changes to the plan. Randomized benchmarking (C2) only
      if the cost allows it; readout errors always.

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
- [ ] **D9. Both machines side by side.** P0.
      The same measures for the same pairs, each with its interval, and the simulation next to it.
      Machine time, waiting time and price for each. No ranking of the providers.
- [ ] **D8. Figures.** P0.
      Measured against exact values for every pair; error against number of qubits;
      with and without mitigation.

## E. The paper, version 2

- [ ] **E1. New section: a kernel on a real quantum computer.** P0.
      Question, set-up, result, limits. Name both chips, the dates and the qubits.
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
      minutes. Item 4.2.1 comes first.

## Finished when

Version 2 of the paper can be published when every P0 item is ticked, and:

- [ ] the plan of B7 was committed before the first job, and all its results are reported;
- [ ] all tables and figures are made from saved files by one command;
- [ ] the full tests, the docs and the build are green on the commit that was used;
- [ ] the maintainer has read the text, the references and the results.
