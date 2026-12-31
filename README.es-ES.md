![QCML: computación cuántica y aprendizaje automático](https://raw.githubusercontent.com/albertnieto/qcml/main/docs/assets/qcml-banner.jpg)

# qcml

**Biblioteca de métodos de computación cuántica: circuitos que se ejecutan en varios backends, aprendizaje automático cuántico y comparaciones justas con métodos clásicos.**

[![CI](https://github.com/albertnieto/qcml/actions/workflows/ci.yml/badge.svg)](https://github.com/albertnieto/qcml/actions/workflows/ci.yml)
[![PyPI](https://img.shields.io/pypi/v/qcml.svg)](https://pypi.org/project/qcml/)
[![Python](https://img.shields.io/pypi/pyversions/qcml.svg)](https://pypi.org/project/qcml/)
[![Licencia](https://img.shields.io/badge/licencia-Apache%202.0-blue.svg)](LICENSE)
[![DOI](https://zenodo.org/badge/724659579.svg)](https://zenodo.org/doi/10.5281/zenodo.13632281)

*Read in [English](README.md).*

**Documentación (en inglés):** [guías, tutorial y referencia de la API](https://albertnieto.github.io/qcml/) ·
[ejemplos](examples/) · [changelog](CHANGELOG.md)

qcml ayuda a responder una pregunta de forma justa: **¿un modelo cuántico
supera a uno clásico en este conjunto de datos?** En un solo paquete ofrece:

- **Circuitos** — describe un circuito una vez y ejecútalo con PennyLane o
  Qiskit; lee y escribe OpenQASM 3
  ([guía](https://albertnieto.github.io/qcml/guides/circuits/)).
- **Algoritmos**
  - VQE, ADAPT-VQE, SSVQE, VQD, QAOA y evolución temporal variacional, con
    modelos de espines y problemas de grafos
    ([guía](https://albertnieto.github.io/qcml/guides/algorithms/)).
  - Evolución temporal, estimación de fase, búsqueda de Grover y estimación de
    amplitud
    ([guía](https://albertnieto.github.io/qcml/guides/quantum-algorithms/)).
  - Codificación en bloques, qubitización, QSVT y caminatas cuánticas
    ([guía](https://albertnieto.github.io/qcml/guides/spectral/)).
- **Preparación para hardware** — reescribe circuitos con puertas pequeñas,
  simplifícalos, cuenta los recursos, córtalos en dos y simula pulsos
  ([guía](https://albertnieto.github.io/qcml/guides/hardware/)).
- **Medidas y ruido** — medidas en mitad del circuito, ruido, un número
  limitado de ejecuciones, sombras clásicas, mitigación de errores y tomografía
  ([guía](https://albertnieto.github.io/qcml/guides/measurement/)).
- **Kernels** — 18 kernels clásicos que funcionan con NumPy, JAX o PyTorch, y 11
  kernels cuánticos construidos con [PennyLane](https://pennylane.ai).
- **Modelos** — 24 clasificadores cuánticos (incluidas variantes) y modelos
  clásicos de referencia, todos con la interfaz `fit` / `predict` de
  scikit-learn.
- **Un motor de benchmarking** — búsqueda en rejilla sobre modelos,
  hiperparámetros y transformaciones kernel, con resultados en CSV y puntos de
  control (checkpoints) para reanudar.
- **Conjuntos de datos** — generadores de los benchmarks sintéticos usados en
  la literatura de QML (two curves, hidden manifold, hyperplanes, bars and
  stripes, …).

## Instalación

```bash
pip install qcml
```

qcml necesita Python 3.11 o superior, en Linux, macOS con chip de Apple o Windows (los
sistemas que admite JAX). Las funciones opcionales se instalan
con "extras":

| Extra | Añade | Instalación |
| --- | --- | --- |
| `torch` | Backend PyTorch para kernels y simulador | `pip install "qcml[torch]"` |
| `viz` | Utilidades de gráficos (matplotlib, seaborn) | `pip install "qcml[viz]"` |
| `datasets` | Conjuntos de imágenes (MNIST, EuroSAT, DeepSat) | `pip install "qcml[datasets]"` |
| `all` | Todo lo anterior y más | `pip install "qcml[all]"` |

Para trabajar en el propio qcml, consulta [CONTRIBUTING.md](CONTRIBUTING.md).

## Primeros pasos

### Kernels clásicos en cualquier backend

```python
import numpy as np
from qcml.kernels import rbf_kernel, polynomial_kernel

x = np.array([1.0, 2.0, 3.0])
y = np.array([2.0, 0.0, 1.0])

rbf_kernel(x, y, gamma=0.5)  # NumPy (por defecto) -> 0.0111
rbf_kernel(x, y, backend="jax", gamma=0.5)  # mismo valor, como array de JAX
polynomial_kernel(x, y, degree=2, coef0=1)  # -> 36.0
```

Cada backend solo se importa cuando se usa, así que PyTorch no es necesario
salvo que pidas `backend="torch"`.

### Un kernel cuántico con scikit-learn

```python
from sklearn.datasets import make_moons
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
from sklearn.svm import SVC

from qcml.kernels import iqp_embedding_kernel

X, y = make_moons(n_samples=60, noise=0.1, random_state=0)
X = MinMaxScaler((-1, 1)).fit_transform(X)
X_train, X_test, y_train, y_test = train_test_split(X, y, random_state=0)

# Simula cada punto una vez y calcula los solapamientos de los estados cuánticos.
K_train = iqp_embedding_kernel.gram_matrix(X_train, X_train)
K_test = iqp_embedding_kernel.gram_matrix(X_test, X_train)

svc = SVC(kernel="precomputed").fit(K_train, y_train)
print(f"Test accuracy: {svc.score(K_test, y_test):.2f}")  # Test accuracy: 0.93
```

Cada kernel cuántico se puede llamar con dos vectores, `kernel(x1, x2)`, o con
dos conjuntos de datos, `kernel.gram_matrix(X1, X2)`. `compute_gram_matrix`
elige la forma rápida automáticamente. Los valores son exactos (sin ruido de
medida).

| Kernel | Qué calcula | Fuente |
| --- | --- | --- |
| `iqp_embedding_kernel` | solapamiento de estados, embedding tipo IQP (`IQPEmbedding` de PennyLane) | Havlíček et al. 2019; Bowles et al. 2024 |
| `projected_quantum_kernel` | kernel gaussiano sobre los valores esperados X, Y, Z de cada qubit | Huang et al. 2021 |
| `separable_kernel` | solapamiento de estados, embedding producto (sin entrelazamiento) | Bowles et al. 2024 |
| `angle_embedding_kernel` | solapamiento de estados, una rotación por variable | |
| `amplitude_embedding_kernel` | solapamiento de estados, variables como amplitudes | |

Cada docstring escribe la fórmula y, si las hay, las diferencias con el
artículo.

### Comparar modelos cuánticos y clásicos

```python
from sklearn.datasets import make_classification
from sklearn.svm import SVC

from qcml.bench import GridSearch
from qcml.models import IQPKernelClassifier

X, y = make_classification(
    n_samples=40, n_features=3, n_informative=2, n_redundant=0, random_state=0
)
y = 2 * y - 1  # los modelos cuánticos esperan etiquetas -1 y 1

search = GridSearch(
    classifiers=[SVC, IQPKernelClassifier],
    param_grid={  # una rejilla por modelo
        SVC: {"C": [0.1, 1.0, 10.0]},
        IQPKernelClassifier: {"C": [0.1, 1.0, 10.0], "repeats": [1, 2]},
    },
    cv=3,  # elige los hiperparámetros con validación cruzada de 3 pliegues...
    results_path="results/",  # un CSV por clasificador y conjunto de datos
)
search.run(X=X, y=y)
# ...y evalúa el ganador una sola vez con datos que no usó para elegir
print(search.summary_frame()[["classifier", "best_params", "test_accuracy"]])
```

### Simular un circuito

```python
from qcml.backends import get_backend
from qcml.circuits import Circuit

bell = Circuit(2, [("h", (0,)), ("cx", (0, 1))])

backend = get_backend("pennylane")
backend.probabilities(bell)  # array([0.5, 0. , 0. , 0.5])
backend.sample(bell, shots=10, seed=7)  # solo 00 y 11, una fila por medida
```

## Contenido

| Módulo | Contenido |
| --- | --- |
| `qcml.kernels` | Kernels clásicos (lineal, polinómico, sigmoide, RBF, gaussiano, laplaciano, ANOVA, chi-cuadrado, intersección de histogramas) y cuánticos (kernels de fidelidad IQP, de ángulo y de amplitud, kernel cuántico proyectado, kernel separable, mapas de Pauli, eficiente en hardware, covariante y de sombras clásicas). |
| `qcml.models` | Clasificadores cuánticos de la literatura y modelos clásicos de referencia (SVC, SVC lineal, perceptrón, perceptrón kernel, MLP, MLP kernel). |
| `qcml.bench` | `GridSearch`, `ParameterGrid`, `ModelEvaluator`, rejillas de kernels predefinidas y utilidades de checkpoints. |
| `qcml.data` | Generadores de datos sintéticos y un cargador de CSV. |
| `qcml.circuits`, `qcml.backends` | Circuitos que se describen una vez y se simulan con PennyLane, Qiskit, Cirq, QuTiP o Qulacs. |
| `qcml.utils` | Cálculo de matrices de Gram, transformaciones kernel, logging y gráficos. |

## Estado

qcml es software para investigación. Desde la versión 1.0 sigue el
[versionado semántico](https://semver.org/lang/es/): un cambio que rompa código existente
solo llega con una nueva versión mayor. Todos los cambios están en el
[registro de cambios](CHANGELOG.md).

## Referencias

Artículos en los que se basan los kernels cuánticos:

- V. Havlíček et al., "Supervised learning with quantum-enhanced feature
  spaces", *Nature* 567, 209 (2019). [arXiv:1804.11326](https://arxiv.org/abs/1804.11326)
- H.-Y. Huang et al., "Power of data in quantum machine learning",
  *Nature Communications* 12, 2631 (2021). [arXiv:2011.01938](https://arxiv.org/abs/2011.01938)
- J. Bowles, S. Ahmed and M. Schuld, "Better than classical? The subtle art of
  benchmarking quantum machine learning models" (2024).
  [arXiv:2403.07059](https://arxiv.org/abs/2403.07059)

## Cómo citar qcml

Si qcml te resulta útil en tu investigación, por favor cítalo. GitHub muestra
un botón "Cite this repository" generado a partir de
[CITATION.cff](CITATION.cff).

## Agradecimientos

Muchos de los modelos cuánticos y generadores de datos están adaptados de
[qml-benchmarks](https://github.com/XanaduAI/qml-benchmarks) de Xanadu
(Apache 2.0), que acompaña al artículo *"Better than classical? The subtle art
of benchmarking quantum machine learning models"* de Bowles, Ahmed y Schuld
(2024). Los ficheros derivados de ese proyecto conservan el aviso de copyright
de Xanadu.

## Contribuir

Las contribuciones son bienvenidas: informes de errores, nuevos modelos,
kernels, conjuntos de datos o documentación. Empieza por
[CONTRIBUTING.md](CONTRIBUTING.md). Se espera que todas las personas
participantes sigan el [Código de Conducta](CODE_OF_CONDUCT.md).

## Licencia

qcml se publica bajo la [Licencia Apache 2.0](LICENSE).
