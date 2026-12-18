"""Train a variational quantum classifier and look at what it learned.

Run: python examples/03_variational_model.py
"""

import warnings

import numpy as np
from sklearn.exceptions import ConvergenceWarning
from sklearn.model_selection import train_test_split

from qcml.data import generate_linearly_separable
from qcml.models import DataReuploadingClassifier

X, y = generate_linearly_separable(
    n_samples=80, n_features=2, margin=0.1, random_state=0
)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=0, stratify=y
)

model = DataReuploadingClassifier(
    n_layers=2,
    max_steps=300,  # a short run; the default is 10 000 steps
    learning_rate=0.05,
    random_state=0,  # the same seed gives the same model every time
)

# If training stops at max_steps before the loss settles, qcml warns (like
# scikit-learn) and keeps the parameters it has.
with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter("always", ConvergenceWarning)
    model.fit(X_train, y_train)
if any(issubclass(w.category, ConvergenceWarning) for w in caught):
    print("Note: training stopped at max_steps before converging.")

print(f"Training steps run: {len(model.loss_history_)}")
# loss_history_ is divided by its largest absolute value, so it starts near 1.
print(
    f"Scaled loss: first {model.loss_history_[0]:.3f}, last {model.loss_history_[-1]:.3f}"
)
print(f"Test accuracy: {model.score(X_test, y_test):.2f}")

proba = model.predict_proba(X_test[:3])
print("Class probabilities of three test points (columns: classes -1, 1):")
print(np.round(proba, 3))
