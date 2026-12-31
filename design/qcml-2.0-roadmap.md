# Roadmap from qcml 1.0 to qcml 2.0

Written on 31 December 2026, at the release of 1.0.0. This is the plan for the **library**.
Version 2 of the **paper**, with real hardware, is in [v2-backlog.md](v2-backlog.md).

## What 2.0 should be

> A researcher can ask "does this quantum method help on my problem?", run the same question
> on a simulator and on a real chip, and get an answer with its cost, its uncertainty and
> everything needed to repeat it.

Four changes lead there:

1. **One set of names and rules** in the whole library (part 1).
2. **Hardware as a normal way to run**, with costs and errors handled for the user (part 2).
3. **Experiments and not only models**: planning, statistics and repeatable records (part 3).
4. **Larger problems**, as far as a measurement shows that it is worth it (part 4).

### What it will not be

- Not another framework for writing circuits: qcml reads them and runs them elsewhere.
- Not a claim of quantum advantage.
- Not a collection of every algorithm. A new method needs a user, a source and a check.
- No tools for error-corrected computers beyond the present codes and decoder, no light-based
  (continuous-variable) circuits and no training of pulse shapes, unless asked for.

## How the versions work

| Release | Main subject | May it break code? |
| --- | --- | --- |
| 1.0.x | Fixes only | No |
| 1.1 | Hardware runs on IBM and Azure Quantum, and their records (needed by the paper) | No |
| 1.2 | Experiments and statistics | No |
| 1.3 | Speed and larger problems | No |
| 1.4 | New names next to the old ones, with warnings | No |
| 1.5 | Azure Quantum: full support (the first part is in 1.1) | No |
| 1.6 | Framework to evaluate variational quantum algorithms (part 5.5) | No |
| 2.0 beta | Old names removed; tried by users | Yes |
| 2.0 | The same after fixes, with a guide for moving | Yes |

There are no dates here on purpose. A release is made when its list is done. Every removal
in 2.0 gives a warning in at least one 1.x release first. New functions of 1.5 and 1.6 use the
names chosen in 1.4 from the start.

**Priorities.** P0: 2.0 is not released without it. P1: planned. P2: if there is time.
P3: an idea that needs a decision. "Needs you" marks a decision, account or money that only the
maintainer has. An item is ticked when its "done when" is true, with tests, docs and a line in
`CHANGELOG.md`, following `AGENTS.md`.

---

## 1. One set of names and rules (1.4, then 2.0)

Counted in the code of 1.0.0, as the number of files that use a name for an argument.

### 1.1 Names

- [ ] **1.1.1 One name for the seed.** P0. `random_state` in 50 files and `seed` in 46.
      Proposal: `random_state` for models, as scikit-learn requires, and `seed` everywhere
      else. *Done when:* a test reads all public functions and finds no exception.
- [ ] **1.1.2 One name for the data scale.** P0. `scaling` (19 files, models) and `scale`
      (3 files, kernels) mean the same thing.
- [ ] **1.1.3 One name for the number of layers.** P0. `layers`, `n_layers`, `repeats` and
      `encoding_layers` are all used. Decide which mean the same; keep two names only for two
      different things, and explain the difference.
- [ ] **1.1.4 One name for the number of steps.** P0. `max_steps`, `max_iter`, `epochs`, `steps`
      and `n_steps`. For training use `max_iter`, as scikit-learn does.
- [ ] **1.1.5 One rule for stopping.** P1. `convergence_interval`, `convergence_threshold` and
      `tol`. The result of a default model must not change.
- [ ] **1.1.6 Consistent class names.** P1. `ProjectedQuantumKernel` and `QuantumKitchenSinks` are
      classifiers, but their names do not say so. The variants of `DataReuploadingClassifier`
      and `DressedQuantumCircuitClassifier` (8 classes) could be settings of two classes.
- [ ] **1.1.7 A test for names.** P0. It fails when a new public function uses a forbidden name.
      *Done when:* it runs in CI with a short list of explained exceptions.

### 1.2 Settings that are left over

- [ ] **1.2.1 `jit`, `max_vmap` and `qnode_kwargs`.** P0. In 19, 19 and 16 files. They belong to
      the time when models were trained with JAX. Find out what each still does, on the
      built-in simulator and on PennyLane. Warn when a setting has no effect.
- [ ] **1.2.2 `dev_type` and `backend`.** P0. Two ways to say where a circuit runs (20 and 68
      files). Keep `backend`, and pass the PennyLane device to the PennyLane backend.
- [ ] **1.2.3 `n_iter` of the perceptrons.** P0. Deprecated since 1.0; remove it.

### 1.3 Results

- [ ] **1.3.1 One form of result.** P1. Compare the result objects of all algorithms (energy,
      probabilities, solution, history). Agree on common fields, such as circuit, parameters,
      number of runs and seed.
- [ ] **1.3.2 Save and load.** P1. Any result can be written to a file without `pickle` and read
      back by a later version. The format has a version number.
- [ ] **1.3.3 The type of the returned arrays.** P0. NumPy in, NumPy out; JAX in, JAX out; PyTorch
      in, PyTorch out. Write the rule down, test it for every public kernel, and list where it
      does not hold.

### 1.4 What is public

- [ ] **1.4.1 List of public names.** P0. Everything that is not on it starts with `_`. Under
      semantic versioning this list is what a 1.x or 2.x release must not break.
- [ ] **1.4.2 Review `qcml.utils`.** P1. It holds helpers for logging, display, storage, GPU
      information and plots. For each: public, private or removed.
- [ ] **1.4.3 Review the old image and CSV loaders in `qcml.data`.** P2. Compare them with the
      registry and keep one way.
- [ ] **1.4.4 Fewer extras.** P2. There are 17 optional groups. Join the ones that nobody would
      install separately, and check the size of `qcml[all]`.
- [ ] **1.4.5 The names of the packages.** P2. `qcml.qml` repeats `qcml.kernels` and
      `qcml.models`. Keep one place.
- [ ] **1.4.6 Update the description in `qcml/__init__.py`.** P1. It does not name the algorithms,
      noise and hardware.

### 1.5 Types and docstrings

- [ ] **1.5.1 Types.** P1. Of 1344 functions without a leading underscore, 632 have no return
      type. Begin with the public list of 1.4.1 and check it in CI, one package at a time.
- [ ] **1.5.2 Docstrings.** P1. 420 of them have none (many are methods with a known meaning).
      Every name on the public list gets one with arguments, result, the maths and an example.
- [ ] **1.5.3 Units and ranges.** P1. Angles, times, energies and probabilities say their unit.

### 1.6 Moving from 1.x to 2.0

- [ ] **1.6.1 Guide.** P0. A table of old and new names, with an example for each.
- [ ] **1.6.2 Warnings that say what to write.** P0. Every warning shows the new code.
- [ ] **1.6.3 Same numbers.** P0. The reference results and the paper's kernel study give the
      same scores in the last 1.x and in 2.0. Every difference is explained in the changelog.
- [ ] **1.6.4 Old experiment files.** P1. Files and saved results from 1.x can be read, or the
      error says how to convert them.
- [ ] **1.6.5 Support of 1.x.** P1. Needs you. Decide how long 1.x gets fixes after 2.0.

---

## 2. Real quantum computers (1.1)

### 2.1 Running jobs

- [ ] **2.1.1 First run on a real chip.** P0. Needs you. Parts A to C of the paper's backlog.
- [ ] **2.1.10 A run on IBM.** P0. Needs you. `IBMDevice` is written and tested with fake chips only.
      *Done when:* a Bell pair and a small kernel matrix ran on a real IBM chip, and the date, chip
      and results are in the documentation.
- [ ] **2.1.2 Record of a job.** P0. A public object with job number, provider, chip, time in the
      queue and on the machine, compiled circuits, qubits, shots, raw counts and calibration. The
      paper needs it first.
- [ ] **2.1.3 Cost of a whole experiment before it starts.** P0. `plan` knows one job. Add up a
      kernel matrix, a model or a benchmark: circuits, shots, jobs and expected time.
- [ ] **2.1.4 A limit that holds across programs.** P0. The limit holds in one Python program.
      Keep the used shots in a file that two programs can write to safely.
- [ ] **2.1.5 Fixed qubits.** P0. The user can give the chip's qubits; the used ones are recorded.
- [ ] **2.1.6 Choice of qubits from the calibration.** P1. Compare with the provider's compiler on a
      fake chip, and keep it only if it is better.
- [ ] **2.1.7 Many circuits.** P1. Split them by the provider's limit, continue after a failure of
      one part, and never pay twice.
- [ ] **2.1.8 Do not block the program.** P1. Send, close the computer, collect later: a public way
      to do in several steps what `job_file` does inside.
- [ ] **2.1.9 Read-only status.** P2. A command that lists the jobs of a file and their state.

### 2.2 Fewer errors

- [ ] **2.2.1 Mitigation as a setting of the backend.** P0. The methods exist in
      `qcml.mitigation` but are called by hand. As a setting they work in kernels, models and
      benchmarks. The extra shots are counted and reported.
- [ ] **2.2.2 Does it help?** P0. For each method: the error with it, against the plain run with the
      same total number of shots. A method that loses is documented as such.
- [ ] **2.2.3 Order of the methods.** P1. Which can be combined, and in which order.
- [ ] **2.2.4 Uncertainty.** P1. Every mitigated value comes with an interval that includes the
      uncertainty of the calibration.

### 2.3 Kernels and models on a device

- [ ] **2.3.1 Shots where they matter.** P1. A kernel matrix does not need the same precision
      everywhere. Compare equal shots with a plan that gives more to the uncertain pairs.
- [ ] **2.3.2 Fewer pairs.** P1. The Nystrom method exists for large data. Measure how much accuracy
      it costs when the pairs are measured with noise.
- [ ] **2.3.3 Repair of a measured matrix.** P1. Compare the ways to make it a valid kernel again,
      and choose a default with a reason.
- [ ] **2.3.4 Training with few jobs.** P2. The parameter-shift rule needs two circuits for each
      angle. Compare it on a simulated device with the shot-saving optimizers of
      `qcml.algorithms`.

### 2.4 Other providers

The order is IBM (2.1.10), then Azure Quantum (2.5). Amazon Braket waits for access.

- [ ] **2.4.1 A run on Amazon Braket.** P3. **On hold: no access to AWS.** The code exists and is
      tested with Braket's local simulator only. Keep these tests green, and say in the docs that it
      was never used on a real machine.
- [ ] **2.4.2 Guide and checks for a new provider.** P1. `check_backend` tests simulators; write the
      same for a `Device`: qubit order, shots, interruption, limits.
- [ ] **2.4.3 Plug-ins for devices.** P2. An entry point like `qcml.backends`, so that another
      package can add a machine.

### 2.5 Azure Quantum (releases 1.1 and 1.5)

Version 2 of the paper uses IBM **and** Azure, so what its runs need comes in 1.1: items 2.5.1 to
2.5.10, 2.5.12 to 2.5.18, and 2.5.20 to 2.5.22. The others complete the support in 1.5: measurement
during a circuit, noise models, the guide, and the decision about neutral atoms.

Goal: `HardwareBackend(AzureDevice(...))` does everything that it does with IBM: kernels, models,
algorithms, limits, saved jobs and mitigation.

What is known was read in the source of `azure-quantum` 3.14.0 (PyPI, 31 December 2026). Microsoft's
web pages were not read for this plan. Read them first, and check each fact again: targets and
prices change.

- It has targets of IonQ, Quantinuum, Rigetti, Pasqal and QCI. A workspace shows which of
  them it can use.
- Its Qiskit backends take **one circuit for each job** and refuse a list with more.
- Standard input formats differ: `ionq.circuit.v1`, `honeywell.openqasm.v1` (Quantinuum),
  `rigetti.quil.v1`, `pasqal.pulser.v1`, and `qir.v1` in the general case.
- A job can be read again from its number (`Workspace.get_job`), cancelled, and grouped with
  others in a session.

#### Before writing code

- [ ] **2.5.1 Workspace and access.** P0. Needs you. An Azure subscription with a Quantum workspace.
      Write down region, providers, plan, credits and quota, without any key or subscription number.
- [ ] **2.5.2 Run it from the maintainer's Mac.** P0. Needs you. `azure-quantum` is plain Python and
      `qdk` has a file for Macs with an Apple chip, so sending jobs should work there. The graphics
      processor is not used for this. *Done when:* a new environment on the Mac lists the
      targets of the workspace without sending a job.
- [ ] **2.5.3 Choose the way in.** P0. Three choices: the Qiskit provider of `azure-quantum`, the
      newer `qdk` package, or `Workspace` with a format for each provider. Proposal: Qiskit, because
      `IBMDevice` already translates to it. Check that the needed versions fit with qcml's.
- [ ] **2.5.4 Choose the first machine.** P0. Needs you. Gate-based machines only: Pasqal's
      machines are programmed in another way (see 2.5.19). Compare price for each shot, smallest
      charge, qubits and errors on the provider's own pages.

#### The device

- [ ] **2.5.5 `AzureDevice`.** P0. In `qcml/hardware/azure.py`, with `compile`, `submit`, `status` and
      `counts` like the other devices. An extra `qcml[azure]`; nothing is loaded before it is used.
- [ ] **2.5.6 One circuit for each job.** P0. `Device` returns one job number for a list of circuits.
      Decide: `max_circuits = 1`, or a group of jobs under one number, for example a session. It
      must be possible to continue after half of a group failed.
- [ ] **2.5.7 What this costs for kernels.** P0. The matrix planned for the paper has 276 pairs, so it
      would be 276 jobs for each kernel, and a smallest charge for a job counts 276 times. Calculate
      it before sending. Compare with the projected kernel, which needs jobs for each point and not
      for each pair.
- [ ] **2.5.8 Order of the bits.** P0. qcml writes qubit 0 on the left. The package reverses the bits
      in some paths and not in others. *Done when:* for each provider, a circuit that is not
      symmetric gives the right string on its free simulator.
- [ ] **2.5.9 Counts and not probabilities.** P0. Some results come as fractions. Turn them back into
      whole counts that add up to the shots, or read the single shots; never invent precision.
- [ ] **2.5.10 Gates of each machine.** P0. All qcml gates, also user matrices, arrive correctly.
      Check it with `check_backend` on simulators and with known circuits.
- [ ] **2.5.11 Measurement during a circuit.** P1. Which targets allow it, and `if`? The others give
      a clear error before anything is sent.
- [ ] **2.5.12 States of a job.** P0. Translate every state into the four of qcml. An unknown new state
      must not count as finished.

#### Money and safety

- [ ] **2.5.13 Cost before sending.** P0. Shots alone do not tell the price: providers may also charge
      for each gate or job. Show the estimate with its currency, or say that there is none, and ask
      `confirm`.
- [ ] **2.5.14 Limit in money.** P0. Next to `max_total_shots`, for all providers.
- [ ] **2.5.15 Never pay twice.** P0. Test stops before sending, while waiting and while reading, with
      `job_file`. Test the case where the network fails after Azure received the job.
- [ ] **2.5.16 Signing in.** P0. Use Azure's own sign-in. No key in code, logs, errors, the job
      file or a result; a test looks for them.
- [ ] **2.5.17 Results that disappear.** P1. Find out how long results are kept, and save them on the
      user's disk as soon as a job is done.

#### Use and proof

- [ ] **2.5.18 Tests without an account.** P0. A false workspace for CI that copies the states, errors
      and result formats of the real one.
- [ ] **2.5.19 Neutral-atom machines.** P3. Needs a decision. They run pulses on atoms and not gates.
      It would be a separate feature.
- [ ] **2.5.20 Rehearsal on free targets.** P0. Needs you. The syntax checkers and simulators of the
      workspace, after checking that they cost nothing. All kernels and one algorithm.
- [ ] **2.5.21 First paid run.** P0. Needs you to confirm it. A Bell pair, then a circuit that shows the
      order of the bits, then 10 pairs of a kernel matrix.
- [ ] **2.5.22 The same experiment on IBM and Azure.** P0. The plan of the paper's hardware part without
      changes, with shots, price, time in the queue and error of each.
- [ ] **2.5.23 Noise model.** P1. IBM gives a noise model from its calibration. Find out which data
      each provider gives through Azure, and build one only where the data are enough.
- [ ] **2.5.24 Guide.** P0. From the empty account to the first result: signing in, choosing a target,
      the estimate, the limit, getting results later, and deleting what may cost money.

---

## 3. Experiments that can be trusted (1.2)

### 3.1 Before the run

- [ ] **3.1.1 How many datasets and seeds are needed?** P0. A function that calculates, for a
      difference that matters, the chance to find it. Many comparisons in the paper ended "not
      decided", and this would have told us before.
- [ ] **3.1.2 A plan that can be fixed.** P1. Write question, models, data, test and threshold to a
      file; the report says whether the run followed it.
- [ ] **3.1.3 Equal effort.** P1. Besides the number of settings, allow the same time or the same
      number of circuit runs for every model.
- [ ] **3.1.4 A warning for unfair set-ups.** P1. For example different scalings for two models,
      tuning on test data, a hidden preprocessing step, or a quantum model against an untuned
      classical one.

### 3.2 During the run

- [ ] **3.2.1 One way to continue.** P1. The grid search, the benchmark and the runs over several
      machines each save their progress. Describe the differences and join what can be joined.
- [ ] **3.2.2 Better search.** P2. Compare the present random search and halving with a model-based
      search, with the same budget, on the reference datasets.
- [ ] **3.2.3 Progress.** P2. Time left, finished and failed runs, without printing from the library.
- [ ] **3.2.4 Threads.** P1. Parallel runs on one computer must not slow each other down: set the
      threads of the Rust part and of the linear algebra from the number of workers.

### 3.3 After the run

- [ ] **3.3.1 Intervals and not only p-values.** P0. Every comparison gives the size of the
      difference and its interval.
- [ ] **3.3.2 Bayesian comparison.** P2. A result such as "probably equal within the margin" for
      repeated splits. Read and cite the source first.
- [ ] **3.3.3 Which part helped?** P1. Turn off entanglement, trained angles or scaling one at a
      time, with one command. The separable models are an example of this.
- [ ] **3.3.4 Can a classical computer copy it?** P1. Run the surrogates and the geometric difference
      on the best quantum model, and put the answer in the report.
- [ ] **3.3.5 Record for others.** P1. One archive with plan, versions, raw scores, tables and
      checksums, which another person can check with one command.
- [ ] **3.3.6 Public table of results.** P3. Needs a decision. Results sent by others need rules
      and someone who checks them.

### 3.4 Data

- [ ] **3.4.1 A fixed collection of datasets.** P1. A named, versioned list with a rule for what is
      in it, so that two studies use the same data.
- [ ] **3.4.2 Data from real quantum experiments.** P2. Find public data with a licence that allows
      it.
- [ ] **3.4.3 Data where the answer is known.** P1. More cases built so that a quantum model must
      win or must lose, to test the benchmark itself.
- [ ] **3.4.4 Checksums of downloaded data.** P1. A changed file on a server must not change a
      result without a message.

---

## 4. Speed and larger problems (1.3)

Rules: measure first, keep only what helps, no result changes by more than rounding, and the
measurement stays in the repository.

### 4.1 The simulator

- [ ] **4.1.1 16 qubits and more on one core.** P0. PennyLane Lightning was faster there: 0.93 s
      against 1.11 s for the ZZ map and 0.83 s against 1.00 s for the IQP map. Find the reason.
- [ ] **4.1.2 All diagonal gates of a layer in one pass.** P1. The ZZ and IQP maps have one
      two-qubit phase for each pair of qubits, and all of them can be joined.
- [ ] **4.1.3 Join neighbouring gates.** P1. Several gates on the same qubits become one matrix.
- [ ] **4.1.4 Wide processor instructions.** P1. Choose them when the program runs, because one file
      is installed on many processors.
- [ ] **4.1.5 Order of the memory.** P2. Avoid slow access for gates on the first qubits.
- [ ] **4.1.6 Single precision as an option.** P2. Half the memory; show the size of the error.
- [ ] **4.1.7 Memory check.** P1. Before a run, say how much memory it needs, and stop with a clear
      message when it does not fit.

### 4.2 Kernels and models

- [ ] **4.2.1 Projected kernel with many qubits.** P0. One run with 16 qubits and 60 samples took 9
      minutes. Measure states, measurements and the Gaussian part separately.
- [ ] **4.2.2 Matrices larger than the memory.** P1. Calculate in blocks and write them to disk.
- [ ] **4.2.3 Kernels with matrix product states.** P2. For circuits with little entanglement and
      many qubits. Give the error caused by the limited bond.
- [ ] **4.2.4 The slowest trained models.** P1. The IQP circuit with 8 features first.
- [ ] **4.2.5 Predict without keeping all training data.** P2. Only the support vectors are needed.

### 4.3 Graphics processors

- [ ] **4.3.1 Decide.** P3. Needs you. The maintainer's Mac has a graphics processor that is used
      through Apple's Metal, so it can serve for a trial. Check first whether it can calculate in
      double precision; without it, 4.1.6 comes before. qcml has no simulation on a graphics
      processor; `qcml[gpu]` only shows information about the card. Choices: a backend from
      another library as a plug-in (proposed first), or own code.
- [ ] **4.3.2 Measure when it pays.** P3. It is of little use for small circuits.

### 4.4 Keep it fast

- [ ] **4.4.1 Speed test in CI (issue 28).** P1. Compare with a reference loop on the same machine,
      so that a busy machine does not make it fail.
- [ ] **4.4.2 Close issue 28.** P1. Compare its list with 1.0 and move what is left to this file.
- [ ] **4.4.3 Time to import.** P2. `qcml.bench` took 1.7 s and `qcml.models` 1.4 s on a busy
      machine. Find what is loaded too early.

---

## 5. Circuits, noise and algorithms

### 5.1 Circuits

- [ ] **5.1.1 Angles that depend on a measurement.** P2. Not possible today, on any backend.
- [ ] **5.1.2 More of OpenQASM 3.** P2. Arrays with several dimensions, more kinds of `pow`, a `box`
      with a duration, and `return` that depends on a measurement are refused now, with a clear
      error. Do them when a user needs them.
- [ ] **5.1.3 Convert from and to other libraries directly.** P1. Today the way goes through
      OpenQASM text. Check what is lost, such as parameter names.
- [ ] **5.1.4 Named parameters.** P1. Parameters are numbered. Names help with large circuits.
- [ ] **5.1.5 Better compiler for a chip without the provider's.** P3. Compare first with Qiskit's
      result; it may not be worth it.

### 5.2 Noise

- [ ] **5.2.1 More than 12 qubits in models and kernels.** P1. The density matrix stops at 12. Let
      them use the random runs that exist, and give the uncertainty.
- [ ] **5.2.2 The noise methods against each other.** P0. Density matrix, random runs and noisy
      matrix product states on the same circuits.
- [ ] **5.2.3 The noise model against a real chip.** P1. Data come from the paper's hardware runs.
- [ ] **5.2.4 Learn the noise from few measurements.** P2. Test `learn_gate_noise` on a chip.
- [ ] **5.2.5 Noise from correlated errors in time.** P2. `SlowNoise` exists; test it against a
      closed formula and use it in a kernel study.

### 5.3 Algorithms

- [ ] **5.3.1 Which methods are used?** P1. Needs you. Ask users before adding or removing any.
- [ ] **5.3.2 Every algorithm on a device.** P1. A table: runs on counts, needs states, or too long
      for present chips. An algorithm that cannot run says so.
- [ ] **5.3.3 Resources for large problems.** P2. Count gates and qubits for sizes that cannot be
      simulated, and compare with numbers from papers.
- [ ] **5.3.4 Start values.** P2. Several algorithms need a good start. Compare the present random
      starts with ones from the literature.
- [ ] **5.3.5 Chemistry beyond small molecules.** P3. Needs a decision: own integrals in Python are
      slow; reading them from another program may be the better way.

### 5.4 Annealing

- [ ] **5.4.1 Decide whether it belongs to qcml.** P3. Needs you. The samplers and their noise are
      in `real-sv-`. Proposal: qcml offers an interface for samplers (`ising` and `qubo`
      problems exist already), and another package brings the sampler.
- [ ] **5.4.2 Finish the noise there.** Followed in `docs/architecture/anneal_backlog.md` of that
      repository. Open: errors that change during the anneal, correlated flux noise, rounding of
      the fields, input and output effects, a scale that differs between qubits, slow drift and
      contact with the surroundings (a source comes first), and whether the `large_girth`
      optimisers need noise at all.
- [ ] **5.4.3 Compare with a real annealer.** P3. Needs an account.
- [ ] **5.4.4 QAOA against annealing against classical solvers.** P2. The same problems, the same
      time, and the statistics of part 3. Use the measures of part 5.5.

### 5.5 A framework to evaluate variational algorithms (release 1.6)

Source: E. Mamedaliev, V. Libov, A. Nieto-Morales, O. Słowik and A. K. Bishwas, "A framework to
evaluate the performance of Variational Quantum Algorithms", <https://arxiv.org/abs/2601.18812>
(version 1, 21 January 2026). The equation numbers below are from that version.

A variational algorithm gives a different result in each run, so one run says little. The paper
repeats an algorithm many times on a QUBO problem (a cost of yes-or-no variables to make as small as
possible). Each run is a point in a **quality diagram**: how many circuits it used, and how likely its
final circuit is to give the best answer. Three numbers describe the cloud of points:

| Measure | Question | Equations |
| --- | --- | --- |
| Feasibility | How often does a run reach the wanted probability? | 6, 7 |
| Quality | How good is the result for the circuits used? | 9 to 11 |
| Reproducibility | How close together are the runs? From the entropy | 8, 17, 18 |

An algorithm is accepted if it passes a threshold for each, one after another.

qcml already has: QUBO, Ising, MaxCut and independent-set problems, QAOA and VQE, COBYLA and other
optimizers, shots, noise, the number of evaluations of a run, and hardware. The code of the paper is
on another computer of the maintainer.

#### The existing code

- [ ] **5.5.1 Bring the code.** P0. Needs you. Copy it from the other computer to a private place first,
      with its history, the QUBO matrix, the first parameters and the raw results. Look for keys and
      private data before anything is pushed: this repository is public.
- [ ] **5.5.2 Permission and licence.** P0. Needs you. The paper has five authors. Settle in writing who
      owns the code and that it may be published under Apache 2.0. The paper's own licence (CC BY 4.0)
      covers the text, not the code. *Done when:* the answer is noted here, before 5.5.4.
- [ ] **5.5.3 Run it unchanged.** P0. Repeat one row of the paper's tables in its original
      environment. Write down versions and seeds.
- [ ] **5.5.4 Compare paper and code.** P0. Write every difference down. The text of version 1 does not
      give the values of the probability threshold and of the largest number of circuits: take
      them from the code. Also: does a threshold apply to the value or to the end of its
      interval, and is "equal to the threshold" a success? (Equations 6 and 9 differ here.)

#### In the library

- [ ] **5.5.5 The measures.** P0. `feasibility`, `quality` and `reproducibility` from the two numbers of
      each run, without any circuit, so that they work for results from elsewhere. Tests with values
      calculated by hand.
- [ ] **5.5.6 Uncertainty.** P0. The intervals of the paper (equations 13 to 23), and a check by
      simulation that they hold the true value as often as they say. Compare with resampling,
      especially near 0 and 1 and with few runs.
- [ ] **5.5.7 Entropy with few runs.** P1. 400 runs in 100 boxes give an entropy that is too low on
      average. Measure the effect for each number of runs, and offer a correction from a source that
      was read. The paper's formula stays available.
- [ ] **5.5.8 Size of the boxes.** P1. Reproducibility depends on the grid (0.1 × 0.1 in the paper).
      Keep it as a setting, report it, and show how much the result changes.
- [ ] **5.5.9 Read the three together.** P0. An algorithm that always fails in the same way has a high
      reproducibility. The report must not show that number alone.
- [ ] **5.5.10 CVaR.** P0. The mean of the best part of the measured costs. qcml has no such cost
      function. Read its source, add it for shots and exact states, and check that a part of 1 gives
      the normal mean.
- [ ] **5.5.11 The circuit of the paper.** P0. RealAmplitudes with reverse-linear entanglement and one
      repetition, compared with Qiskit's as a matrix.
- [ ] **5.5.12 Count the circuits.** P0. One rule for all optimizers: every circuit that is run counts,
      also the ones for gradients. Report shots in total too, because 100 circuits with 1000 shots
      cost less than 100 with 100 000.
- [ ] **5.5.13 Many runs.** P0. `evaluate_vqa(algorithm, problem, n_runs=...)`: parallel, with a seed for
      each run, saved as it goes, and possible to continue. Use the engine of `qcml.bench` and not a
      second one.
- [ ] **5.5.14 How many runs?** P1. The paper uses 400, from the wanted precision (equation 13). Give a
      function for it, together with 3.1.1.
- [ ] **5.5.15 Quality diagram.** P0. Points, density, the threshold and lines of equal quality. Follow
      the paper's figure 1.
- [ ] **5.5.16 Selection.** P0. The steps of section II-D, with the reason for each refusal. The
      thresholds are chosen before the runs and are part of the saved plan (3.1.2).
- [ ] **5.5.17 Any algorithm.** P1. QAOA, VQE and a user's own function give the same two numbers for
      a run.

#### Proof

- [ ] **5.5.18 Repeat the paper.** P0. The 16-qubit problem, 5 values of CVaR, 9 numbers of shots and 400
      runs: 18 000 optimizations. Measure the time of a few before planning. Compare with Tables I to
      III; explain every difference that is larger than the intervals.
- [ ] **5.5.19 Problems where the best answer is unknown.** P1. The measures need the probability of the
      best answer, so somebody must know it. For large problems use the best known answer, or a cost
      close enough to it, and say so in the result.
- [ ] **5.5.20 More problems.** P1. The paper used one problem, one circuit and one optimizer, and names
      this as its limit. Use groups of problems of several sizes and kinds, with a fixed list.
- [ ] **5.5.21 More algorithms.** P1. QAOA against RealAmplitudes, several optimizers, and different
      starts. Compare with the paired tests and corrections of qcml.
- [ ] **5.5.22 Classical opponents.** P0. Simulated annealing, a greedy search and random guesses with
      the same number of samples. Without them a good score says nothing about being useful.
- [ ] **5.5.23 With noise.** P1. The same with the noise models of qcml.
- [ ] **5.5.24 On a real chip.** P2. Needs you. Hundreds of full optimizations are too expensive. Study
      which smaller plan still gives a useful answer, for example optimizing in simulation and
      measuring only the final circuits. On IBM first, then Azure.
- [ ] **5.5.25 Annealers.** P3. Can the same diagram be used, with samples instead of circuits? See 5.4.

#### Documentation

- [ ] **5.5.26 Guide with an example.** P0. From a problem to the choice of an algorithm, with a small
      example that finishes in about a minute.
- [ ] **5.5.27 Name the source.** P0. The five authors and the paper in the module, in the guide and
      under "How to cite".
- [ ] **5.5.28 A follow-up paper.** P3. Needs you and the co-authors. 5.5.20 to 5.5.24 are the future
      work that the paper names.

---

## 6. New work on models

Each needs a source that was read, a check against it, and a reason that is not "nobody has
it".

- [ ] **6.1 Any encoding in any model.** P1. `Encoding` objects work in the general kernels. Check
      every trained model, and list the ones with a fixed circuit.
- [ ] **6.2 Any ansatz in any trained model.** P1. A user's circuit, with its gradients and a test,
      in the place of the built-in one.
- [ ] **6.3 Regression on the same level as classification.** P1. Benchmarks, reference results and
      a study like the paper's.
- [ ] **6.4 Learning from quantum data.** P1. States as input and not only numbers, for example for
      phases of matter. State which information the classical models get.
- [ ] **6.5 Sequences and time series.** P2. The reservoir and the datasets exist; strong
      classical baselines for them are missing.
- [ ] **6.6 Several outputs at once.** P2. Classes are handled one against the rest. Compare this
      with one circuit that has an output for each class.
- [ ] **6.7 Uncertainty of predictions.** P2. Are the probabilities right? Add a calibration
      check to the benchmark.
- [ ] **6.8 Generative models.** P2. Compare the Born machine, the restricted Boltzmann machine and
      a simple classical model with the same measures.
- [ ] **6.9 Warn before a hopeless training.** P1. The checks for barren plateaus and for kernels
      with almost equal values exist. Offer them before a long run.
- [ ] **6.10 Strong classical opponents.** P1. Review the baselines each year, so that quantum models
      are never compared with old ones.

---

## 7. Correctness

- [ ] **7.1 Line-by-line review of the maths.** P0. It was not part of the audit before 1.0. One
      module at a time against its source, with a public list of what was checked and by whom.
- [ ] **7.2 Read the sources that were not read.** P0. `optim.py`, `metrics.py`,
      `kernels/approximation.py`, `kernels/multiple.py`, `kernels/analysis.py`,
      `kernels/classical/arc_cosine_kernel.py` and `algorithms/integrals.py` say so.
- [ ] **7.3 An independent check for every method.** P0. A table: method, reference, tolerance, date.
      Methods without a reference are marked in the docs.
- [ ] **7.4 Random inputs.** P1. Rules that always hold: a kernel is symmetric and has no negative
      eigenvalue, probabilities add up to 1, a circuit and its inverse cancel.
- [ ] **7.5 Do the tests notice an error?** P1. Change the code on purpose, for example a sign, and
      see whether a test fails. Begin with kernels, gradients and noise.
- [ ] **7.6 Statistics of random functions.** P1. Test distributions and not one fixed seed only.
- [ ] **7.7 The same numbers on all systems.** P1. Linux, macOS and Windows, x86 and ARM: compare
      the reference results and state the difference.
- [ ] **7.8 Bugs found after 1.0.** P0. Every bug gets a test, and a sentence about why the tests did
      not find it.

## 8. Installation and safety

- [ ] **8.1 New versions of the dependencies.** P0. A weekly run with the newest ones. It warns and
      does not block.
- [ ] **8.2 JAX 0.11.** P0. Lift the limit when a PennyLane release works with it.
- [ ] **8.3 New and old Python versions.** P0. Write down when a version is added and dropped.
- [ ] **8.4 Macs with an Intel chip.** P2. Needs you. One more machine in every CI run.
- [ ] **8.5 conda-forge.** P2. Needs someone who maintains the package there.
- [ ] **8.6 Signed releases.** P1. Check what the present upload to PyPI already provides, and
      document how a user can verify a file.
- [ ] **8.7 Files from others.** P0. Look for every place that reads a file or a name from a user
      (`pickle`, OpenQASM `include`, experiment files, the job file) and test bad ones.
- [ ] **8.8 Access tokens.** P0. A test that no token can get into a log, a result or an error.
- [ ] **8.9 Smaller installation.** P2. Measure the size of a plain installation and its parts.

## 9. Documentation and people

- [ ] **9.1 Four ways in.** P0. "I know machine learning", "I know quantum computing", "I want to
      compare models" and "I want to use a chip". Each leads to a first result.
- [ ] **9.2 Tutorials.** P0. A first kernel, a fair comparison, a run on a device with a limit,
      reading the statistics, and your own model. All run in CI.
- [ ] **9.3 What to choose.** P1. Tables that help to choose a kernel, a model, a backend and a noise
      method, including "use a classical model".
- [ ] **9.4 Limits in one page.** P1. Largest sizes, what is approximate, what was not tested.
- [ ] **9.5 Docs for each version.** P1. Users of 1.x can still read the docs of 1.x.
- [ ] **9.6 Spanish.** P3. Needs you. Only the README is translated.
- [ ] **9.7 Tell us what you use.** P1. Needs you. A short survey or discussion page; no hidden
      collection of data.
- [ ] **9.8 First tasks for new contributors.** P1. Small issues with the file, the expected result
      and the test.
- [ ] **9.9 More than one maintainer.** P1. Needs you. Who can review, and who can release?
- [ ] **9.10 A paper in a software journal.** P2. Needs you. Check its rules on tests, docs and
      contributions early.

---

## First steps

In this order:

1. Fix what is found in 1.0 (7.8), with releases 1.0.x.
2. 2.1.2 to 2.1.5 and the first part of 2.5, because the hardware runs of the paper need them.
3. 3.1.1 and 3.3.1: they improve the next study, whatever it is about.
4. 7.1 to 7.3, a few modules in every release.
5. 1.4.1, the public list. All other work of part 1 needs it.

## Decisions for the maintainer

| Question | Proposal | Item |
| --- | --- | --- |
| Which limit for the runs on IBM and on Azure? | Open | 2.1.1 |
| Which machine first on Azure? | Open; needs the workspace's list and prices | 2.5.4 |
| May the code of the framework be published? | Settle it with the co-authors first | 5.5.2 |
| Does annealing belong to qcml? | Only an interface | 5.4.1 |
| Own code for graphics processors? | No, a plug-in first | 4.3.1 |
| How long is 1.x supported after 2.0? | Open | 1.6.5 |
| Intel Macs? | Only if users ask | 8.4 |
| Docs in Spanish? | The first tutorial only | 9.6 |
| Who else can review and release? | Open | 9.9 |

## 2.0 is ready when

- [ ] every P0 item is ticked;
- [ ] a 2.0 beta was public and its reported problems are answered;
- [ ] the reference results are the same as in the last 1.x release, or each change is explained;
- [ ] one real study was done with it from the plan to the report, including a run on a chip;
- [ ] the guide for moving was tried on code written for 1.0;
- [ ] tests, docs and all installation files are green on the released commit.
