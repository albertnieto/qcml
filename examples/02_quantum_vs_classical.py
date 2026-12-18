"""Compare quantum and classical classifiers fairly on a benchmark dataset.

Each model gets its own hyperparameter grid. Hyperparameters are chosen by
3-fold cross-validation on the training data, and the chosen model is scored
once on test data it has never seen.

Run: python examples/02_quantum_vs_classical.py
"""

import logging
import warnings

from sklearn.exceptions import ConvergenceWarning
from sklearn.svm import SVC

from qcml.bench import GridSearch
from qcml.data import generate_two_curves
from qcml.models import IQPKernelClassifier, ProjectedQuantumKernel

logging.basicConfig(level=logging.WARNING)  # set to INFO to see progress
warnings.filterwarnings("ignore", category=ConvergenceWarning)

# Two noisy curves in 3 dimensions. Labels are -1 and 1, as quantum models expect.
X, y = generate_two_curves(
    n_samples=80, n_features=3, degree=3, offset=0.1, noise=0.01, random_state=1
)

search = GridSearch(
    classifiers=[SVC, IQPKernelClassifier, ProjectedQuantumKernel],
    param_grid={
        SVC: {"C": [0.1, 1, 10], "gamma": [0.1, 1, 10]},
        IQPKernelClassifier: {"C": [0.1, 1, 10], "repeats": [1, 2]},
        ProjectedQuantumKernel: {"C": [0.1, 1, 10], "gamma_factor": [0.1, 1, 10]},
    },
    cv=3,  # choose hyperparameters by 3-fold cross-validation
    split_ratio="75/25",  # keep 25 % of the data as the final test set
    random_state=0,
    results_path="results/two_curves",  # one CSV per model, all combinations
)
search.run(X=X, y=y)

summary = search.summary_frame()
print(summary[["classifier", "best_params", "score", "test_accuracy"]].to_string())
print("\nscore = mean cross-validation accuracy of the chosen hyperparameters")
print("test_accuracy = accuracy on the 25 % held-out data (report this one)")
