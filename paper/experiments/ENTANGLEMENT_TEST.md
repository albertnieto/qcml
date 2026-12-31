# Does entanglement help the data re-uploading circuit? The test, stated before the runs

Written on 31 December 2026 and committed before the runs that it judges.

**What was already known.** A run with seeds 0 to 4 on the datasets with at most 6
features showed a higher mean accuracy with entangling gates on every dataset with two
qubits. The question below comes from that result, so it is not tested on those seeds.

While the script was written, a trial of it ran seeds 5 to 7 on a few datasets with 60
samples, and its result (on three datasets, not significant) was seen. So the judged
seeds start at 10.

**Models.** `DataReuploadingClassifier` and `DataReuploadingClassifierSeparable`, tuned
with the same grid, settings, budget and folds (`networks.py`).

**Data.** Seeds 10 to 29. The datasets that were not built for a quantum kernel and have at
least 4 features, so at least two qubits (the circuit puts 3 features on a qubit). The
generated data are new for these seeds. A KEEL dataset is split again for each seed, so
its samples were seen before; only the splits are new.

**Unit and statistic.** One number per dataset: the mean over the seeds of test accuracy
with entangling gates minus without. A two-sided Wilcoxon signed-rank test on these
numbers, one test, at 0.05.

**Reading.** Below 0.05 with a positive mean: entangling gates helped on these datasets.
Otherwise: no difference was shown. A mean difference below 3 points of accuracy, the
margin of the whole study, is called small whatever the p-value.
