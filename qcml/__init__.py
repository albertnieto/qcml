# Copyright 2024 Albert Nieto

# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at

#     http://www.apache.org/licenses/LICENSE-2.0

# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""qcml: benchmarking tools for quantum and classical machine learning.

The package is organised in sub-packages that are imported on demand:

* :mod:`qcml.kernels` - classical kernels (NumPy / JAX / PyTorch) and quantum kernels.
* :mod:`qcml.models` - scikit-learn compatible quantum and classical classifiers.
* :mod:`qcml.bench` - grid-search engine, parameter grids and checkpoints.
* :mod:`qcml.data` - synthetic dataset generators and CSV loaders.
* :mod:`qcml.circuits` and :mod:`qcml.backends` - describe a circuit once and run it
  on several simulators.
"""

from importlib.metadata import PackageNotFoundError, version

try:
    __version__ = version("qcml")
except PackageNotFoundError:  # pragma: no cover - only when running from a raw checkout
    __version__ = "0.0.0+unknown"

__all__ = ["__version__"]
