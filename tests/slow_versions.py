# Copyright 2026 Albert Nieto
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Loops that qcml runs in Rust, written in plain Python.

They follow the papers line by line and are slow. The tests compare both.
"""

import numpy as np

from qcml.stabilizer import StabilizerState


def _one_matrix(rho, matrix, qubits, n: int):
    """``K rho K^dagger`` for the matrix ``K`` on ``qubits``."""
    k = len(qubits)
    if not k:
        return rho * abs(matrix[0, 0]) ** 2
    tensor = matrix.reshape((rho.shape[0],) * (2 * k))  # 3 levels with leakage
    inputs = list(range(k, 2 * k))
    rho = np.tensordot(tensor, rho, axes=(inputs, list(qubits)))
    rho = np.moveaxis(rho, range(k), qubits)
    columns = [n + q for q in qubits]
    rho = np.tensordot(tensor.conj(), rho, axes=(inputs, columns))
    return np.moveaxis(rho, range(k), columns)


def apply_channels(rho, channels):
    n = len(rho).bit_length() - 1
    tensor = rho.reshape((2,) * (2 * n))
    for kraus, qubits in channels:
        tensor = sum(_one_matrix(tensor, k, qubits, n) for k in kraus)
    return tensor.reshape(rho.shape)


def apply_matrix(state, matrix, qubits, n: int) -> np.ndarray:
    """A small matrix on some qubits of a state vector; qubit 0 is the first bit."""
    k = len(qubits)
    out = np.zeros(2**n, dtype=complex)
    places = [n - 1 - q for q in qubits]
    for i in range(2**n):
        row = sum(((i >> p) & 1) << (k - 1 - j) for j, p in enumerate(places))
        rest = i & ~sum(1 << p for p in places)
        for column in range(2**k):
            put = sum(((column >> (k - 1 - j)) & 1) << p for j, p in enumerate(places))
            out[i] += matrix[row, column] * state[rest | put]
    return out


def union_find(edges, around, first_boundary, defects, erased) -> list[int]:
    """Algorithm 1 of Delfosse and Nickerson with weighted growth, then peeling."""
    parent = list(range(len(around)))
    members: dict[int, list[int]] = {}
    odd: dict[int, int] = {}
    open_end: dict[int, bool] = {}

    known: set = set()

    def add(v: int) -> int:
        if v not in known:  # merged vertices are no longer keys of ``members``
            known.add(v)
            members[v] = [v]
            odd[v] = int(v in defects)
            open_end[v] = v >= first_boundary
        return find(v)

    def find(v: int) -> int:
        while parent[v] != v:
            parent[v] = parent[parent[v]]
            v = parent[v]
        return v

    def union(u: int, v: int) -> None:
        a, b = add(u), add(v)
        if a == b:
            return
        if len(members[a]) < len(members[b]):
            a, b = b, a
        parent[b] = a
        members[a] += members.pop(b)
        odd[a] ^= odd.pop(b)
        open_end[a] |= open_end.pop(b)

    growth = [0] * len(edges)  # half-edges covered

    def boundary_size(root: int) -> int:
        """Vertices of the cluster that still have an edge to grow."""
        return sum(any(growth[e] < 2 for e in around[v]) for v in members[root])

    for number in erased:
        growth[number] = 2
        union(*edges[number][:2])
    for v in defects:
        add(v)
    turns: dict[int, int] = {}
    while True:
        active = [r for r in members if odd[r] and not open_end[r]]
        if not active:
            break
        # Weighted growth (section 5): only the cluster with the smallest
        # boundary grows, which raises the threshold.
        # Among equals the one that grew least goes first, so that all get
        # their turn.
        root = min(active, key=lambda r: (boundary_size(r), turns.get(r, 0), r))
        turns[root] = turns.get(root, 0) + 1
        fused = []
        for v in members[root]:
            for number in around[v]:
                if growth[number] < 2:
                    growth[number] += 1
                    if growth[number] == 2:
                        fused.append(number)
        for number in fused:
            union(*edges[number][:2])

    # Peeling: a spanning forest of the covered edges, taken apart from its
    # leaves. Trees start at an open end where there is one.
    covered = [number for number, g in enumerate(growth) if g == 2]
    ends = sorted({v for number in covered for v in edges[number][:2]})
    seen: set = set()
    order: list = []  # (vertex, its parent, edge)
    for start in sorted(ends, key=lambda v: v < first_boundary):
        if start in seen:
            continue
        seen.add(start)
        queue = [start]
        for v in queue:
            for number in around[v]:
                if growth[number] == 2:
                    u, w = edges[number][:2]
                    other = w if u == v else u
                    if other not in seen:
                        seen.add(other)
                        queue.append(other)
                        order.append((other, v, number))
    marked = set(defects)
    chosen = []
    for v, above, number in reversed(order):
        if v in marked:
            chosen.append(number)
            marked ^= {above}
    return chosen


class SlowState(StabilizerState):
    """Aaronson and Gottesman, arXiv:quant-ph/0406196, on tables of bits."""

    def _gates(self, table) -> None:
        for kind, a, b in table:
            (self.h, self.s, self.cx)[kind](*((a, b) if kind == 2 else (a,)))

    def h(self, a: int) -> None:
        """Hadamard gate on qubit ``a``."""
        x, z = self.x[:, a].copy(), self.z[:, a].copy()
        self.r[:, 0] ^= x & z
        self.x[:, a], self.z[:, a] = z, x

    def s(self, a: int) -> None:
        """Phase gate ``diag(1, i)`` on qubit ``a``."""
        self.r[:, 0] ^= self.x[:, a] & self.z[:, a]
        self.z[:, a] ^= self.x[:, a]

    def cx(self, a: int, b: int) -> None:
        """CNOT with control ``a`` and target ``b``."""
        xa, za, xb, zb = self.x[:, a], self.z[:, a], self.x[:, b], self.z[:, b]
        self.r[:, 0] ^= xa & zb & ~(xb ^ za)
        xb ^= xa
        za ^= zb

    def _rowsum(self, rows: np.ndarray, i: int) -> None:
        """Multiply each row in ``rows`` by row ``i`` (the paper's ``rowsum``)."""
        x1, z1 = self.x[i].astype(np.int8), self.z[i].astype(np.int8)
        x2, z2 = self.x[rows].astype(np.int8), self.z[rows].astype(np.int8)
        # g: the power of i that appears when the two Pauli matrices multiply.
        g = np.where(
            x1 & z1,
            z2 - x2,
            np.where(x1, z2 * (2 * x2 - 1), np.where(z1, x2 * (1 - 2 * z2), 0)),
        )
        self.r[rows] ^= self.r[i]
        self.r[rows, 0] ^= g.sum(axis=1) % 4 >= 2
        self.x[rows] ^= self.x[i]
        self.z[rows] ^= self.z[i]

    def _product(self, destabilizers: np.ndarray) -> None:
        """In the working row, the product of the matching stabilizers."""
        n = self.n_qubits
        self.x[2 * n] = self.z[2 * n] = False
        self.r[2 * n] = False
        working = np.array([2 * n])
        for i in destabilizers:
            self._rowsum(working, i + n)

    def _measure(self, a: int, new_sign) -> np.ndarray:
        """Measure qubit ``a``; ``new_sign()`` gives the sign of a random result."""
        n = self.n_qubits
        candidates = np.flatnonzero(self.x[n : 2 * n, a])
        if len(candidates) == 0:  # the result is certain
            self._product(np.flatnonzero(self.x[:n, a]))
            return self.r[2 * n].copy()
        p = n + candidates[0]
        rows = np.flatnonzero(self.x[: 2 * n, a])
        self._rowsum(rows[rows != p], p)
        for table in (self.x, self.z, self.r):
            table[p - n] = table[p]
            table[p] = False
        self.z[p, a] = True
        self.r[p] = new_sign()
        return self.r[p].copy()


def perceptron(X, y, passes: int) -> tuple:
    """Rosenblatt's rule, one sample after the other."""
    weights, bias = np.zeros(X.shape[1]), 0.0
    for _ in range(passes):
        for x, label in zip(X, y, strict=True):
            if label * (x @ weights + bias) <= 0:
                weights, bias = weights + label * x, bias + label
    return weights, bias


def kernel_perceptron(K, y, passes: int) -> np.ndarray:
    """The same rule with a kernel matrix: how often each sample was wrong."""
    alpha = np.zeros(len(K))
    for _ in range(passes):
        for i in range(len(K)):
            if y[i] * np.sum(K[:, i] * alpha * y) <= 0:
                alpha[i] += 1
    return alpha


def threefry(first, second, count):
    """See ``rust/src/random.rs``."""
    key = np.array([first, second], dtype=np.uint32)
    counters = np.arange(count, dtype=np.uint64)
    keys = (key[0], key[1], key[0] ^ key[1] ^ np.uint32(0x1BD11BDA))
    a = (counters >> np.uint64(32)).astype(np.uint32) + keys[0]
    b = (counters & np.uint64(0xFFFFFFFF)).astype(np.uint32) + keys[1]
    rotations = (13, 15, 26, 6, 17, 29, 16, 24)
    for step in range(20):
        turn = np.uint32(rotations[step % 8])
        a = a + b
        b = ((b << turn) | (b >> (np.uint32(32) - turn))) ^ a
        if step % 4 == 3:
            count = step // 4 + 1
            a = a + keys[count % 3]
            b = b + keys[(count + 1) % 3] + np.uint32(count)
    return np.stack([a, b], axis=1)
