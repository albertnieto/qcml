# Copyright 2026 Albert Nieto
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http:#www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""What works after ``pip install qcml`` alone, and what the errors say otherwise.

Each test runs in a new process in which no optional library can be imported.
"""

import subprocess
import sys
import textwrap

import pytest

START = """
import sys, warnings
class Missing:
    names = {"jax", "flax", "optax", "pennylane", "torch", "qiskit", "qutip"}
    def find_spec(self, name, path=None, target=None):
        if name.partition(".")[0] in self.names:
            raise ModuleNotFoundError(f"No module named {name!r}", name=name)
sys.meta_path.insert(0, Missing())
warnings.simplefilter("ignore")
import numpy as np
rng = np.random.default_rng(0)
X = rng.normal(size=(24, 4)); y = np.where(X[:, 0] > 0, 1, -1)
"""


def _run(code: str) -> str:
    code = START + textwrap.dedent(code)
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert done.returncode == 0, done.stderr
    return done.stdout


def test_every_model_except_the_neural_networks():
    out = _run("""
        import inspect
        import qcml.models as M
        from qcml.models.quantum._base import QuantumClassifier
        images = np.abs(np.hstack([X] * 4))
        done = 0
        for name in M.__all__:
            if name in M._LATER or not issubclass(getattr(M, name), QuantumClassifier):
                continue
            model = getattr(M, name)
            settings = {"max_steps": 2, "batch_size": 8, "max_vmap": 8, "n_episodes": 5}
            known = inspect.signature(model).parameters
            settings = {k: v for k, v in settings.items() if k in known}
            data = images if name == "WeiNet" else X
            model = model(**settings).fit(data, y)
            assert set(model.predict(data)) <= {-1, 1}, name
            done += 1
        print(done)
    """)
    assert int(out) >= 22


def test_generative_models():
    _run("""
        from qcml.models.generative import DeepEBM, RestrictedBoltzmannMachine
        for model in (DeepEBM(max_steps=3), RestrictedBoltzmannMachine(2, n_iter=2)):
            assert model.fit((X > 0).astype(int)).sample(5, 3).shape == (5, 4)
    """)


def test_kernels_circuits_and_algorithms():
    _run("""
        import qcml.kernels as K
        from qcml.algorithms import vqe
        from qcml.algorithms.ansatz import hardware_efficient
        from qcml.backends import available_backends, check_backend, get_backend
        from qcml.circuits import Circuit, Parameter
        for name in K._QUANTUM_KERNELS:
            kernel = getattr(K, name)
            if hasattr(kernel, "gram_matrix") and name != "covariant_kernel":
                assert kernel.gram_matrix(X, X).shape == (24, 24), name
        for name in ("rbf_kernel", "matern_kernel", "linear_kernel"):
            assert np.isfinite(getattr(K, name)(X[0], X[1]))
        check_backend("qcml")
        assert "qcml" in available_backends()
        circuit = Circuit(2, [("rx", (0,), Parameter(0)), ("cx", (0, 1))])
        get_backend().gradient(circuit, [("ZZ", 1.0)], [0.3])
        result = vqe([("ZZ", 1.0), ("XI", 0.5)], hardware_efficient(2, 1))
        assert result.energy < -1
    """)


def test_shot_optimizers_need_no_extra():
    _run("""
        from qcml.circuits import Circuit, Parameter
        from qcml.optim import circuit_fidelity, icans
        circuit = Circuit(1, [("ry", (0,), Parameter(0))])
        assert np.isclose(circuit_fidelity(circuit)([0.3], [0.3]), 1)
        icans(circuit, [("Z", 1.0)], [0.3], total_shots=200)
    """)


@pytest.mark.parametrize(
    ("code", "extra"),
    [
        ("from qcml.backends import get_backend; get_backend('pennylane')", "pennylane"),
        ("from qcml.models import VanillaQNN\n"
         "VanillaQNN(max_steps=1, backend='pennylane').fit(X, y)", "pennylane"),
        ("from qcml.models import VanillaQNN\n"
         "VanillaQNN(max_steps=1, dev_type='lightning.qubit').fit(X, y)", "pennylane"),
        ("from qcml.models import IQPKernelClassifier\n"
         "IQPKernelClassifier(dev_type='lightning.qubit').fit(X, y)", "pennylane"),
        ("from qcml.models import QuanvolutionalNeuralNetwork", "pennylane"),
        ("from qcml.models import ConvolutionalNeuralNetwork", "jax"),
        ("from qcml.nn import ImageClassifier", "nn"),
        ("from qcml.models import KernelMLPClassifier", "jax"),
        ("from qcml.kernels import fidelity_kernel; fidelity_kernel(lambda x, wires: 0)",
         "pennylane"),
        ("from qcml.kernels import rbf_kernel; rbf_kernel(1., 2., backend='jax')", "jax"),
        ("from qcml.circuits import get_ansatz", "pennylane"),
        ("from qcml.encoding import AngleEncoding; AngleEncoding().apply([1.0])",
         "pennylane"),
    ],
)  # fmt: skip
def test_the_error_says_what_to_install(code, extra):
    code = textwrap.indent(code, "    ").strip()
    out = _run(f"try:\n    {code}\nexcept ImportError as error:\n    print(error)")
    assert f"qcml[{extra}]" in out
