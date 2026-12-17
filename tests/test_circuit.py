import numpy as np
from qiskit import QuantumCircuit
from qiskit.quantum_info import Statevector

from qaoa_circuit import append_w_state, decode_counts


def test_w_state_is_exact_and_positive():
    for size in range(2, 7):
        circuit = QuantumCircuit(size)
        append_w_state(circuit, range(size))
        state = np.asarray(Statevector.from_instruction(circuit).data)
        expected = np.zeros(2**size, dtype=complex)
        expected[[1 << label for label in range(size)]] = 1 / np.sqrt(size)
        assert np.max(np.abs(state - expected)) < 1e-12


def test_decode_counts_separates_invalid_states():
    valid, invalid = decode_counts({"000001": 4, "001000": 3, "001001": 2, "000000": 1}, 6)
    assert valid.tolist() == [4, 0, 0, 3, 0, 0]
    assert invalid == 3

