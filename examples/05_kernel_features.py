"""Use kernels as feature maps for a linear model, and search over them.

kernel_transform replaces each point x by its kernel values with a few
"centres" chosen from the training data: (k(x, c_1), ..., k(x, c_m)). A linear
model on these features can draw curved boundaries. GridSearch tries every
kernel and every number of centres.

Run: python examples/05_kernel_features.py
"""

from sklearn.linear_model import RidgeClassifier

from qcml.bench import GridSearch
from qcml.data import generate_hidden_manifold_model
from qcml.kernels import iqp_embedding_kernel, rbf_kernel
from qcml.utils.kernel import kernel_transform

X, y = generate_hidden_manifold_model(
    n_samples=100, n_features=4, manifold_dimension=2, random_state=0
)

search = GridSearch(
    classifiers=[RidgeClassifier],
    param_grid={"alpha": [0.1, 1.0]},
    transformations=[kernel_transform],
    transformation_params=[
        {
            "kernel_func": [rbf_kernel, iqp_embedding_kernel],
            "n_centers": [5, 20],
            "scale_data": ["minmax"],  # fitted on the training part only
            "random_state": [0],  # which training points become centres
        }
    ],
    cv=3,
    random_state=0,
    results_path="results/kernel_features",
)
results = search.run(X=X, y=y)[0]

print("mean cv accuracy | alpha | kernel | centres")
for row in sorted(results, key=lambda r: -r["accuracy"]):
    t = row["transf_params"]
    print(
        f"{row['accuracy']:.2f} ± {row['accuracy_std']:.2f}   | {row['params']['alpha']:<5}"
        f" | {t['kernel_func'].__name__:<20} | {t['n_centers']}"
    )
print(
    f"\nHeld-out accuracy of the best combination: {search.summary_[0]['test_accuracy']:.2f}"
)
