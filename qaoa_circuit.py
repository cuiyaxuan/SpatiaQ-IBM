"""Six-qubit, one-hot QAOA circuit with an efficient exact W-state initializer."""

import numpy as np

from qaoa_problem import path_mixer, reference_probabilities


def qubit_index(cell, label, n_classes):
    return int(cell) * int(n_classes) + int(label)


def append_w_state(circuit, qubits):
    """Prepare positive real W_n using 3(n-1) logical controlled operations."""
    qubits = list(qubits)
    circuit.x(qubits[0])
    for index in range(len(qubits) - 1):
        remaining = len(qubits) - index
        theta = 2.0 * np.arccos(1.0 / np.sqrt(remaining))
        circuit.cry(theta, qubits[index], qubits[index + 1])
        circuit.cx(qubits[index + 1], qubits[index])


def ordered_class_path(classes, ordinal_labels):
    _, sequence = path_mixer(classes, ordinal_labels)
    return [int(value) for value in sequence]


def build_qaoa_circuit(block, ordinal_labels, mixer_reps=2, measure=True, name=None):
    from qiskit import ClassicalRegister, QuantumCircuit
    from qiskit.circuit.library import XXPlusYYGate

    local = np.asarray(block["local"], dtype=float)
    pair_i = np.asarray(block["pair_i"], dtype=int)
    pair_j = np.asarray(block["pair_j"], dtype=int)
    pair_values = np.asarray(block["pair_values"], dtype=float)
    costs = np.asarray(block["costs"], dtype=float)
    angles = np.asarray(block["angles"], dtype=float)
    classes = [str(value) for value in np.asarray(block["classes"])]
    n_cells, n_classes = local.shape
    n_qubits = n_cells * n_classes
    circuit = QuantumCircuit(n_qubits, name=name)
    for cell in range(n_cells):
        append_w_state(circuit, [qubit_index(cell, label, n_classes) for label in range(n_classes)])
    circuit.barrier()
    span = max(float(costs.max() - costs.min()), 1e-9)
    path = ordered_class_path(classes, ordinal_labels)
    edges = list(zip(path[:-1], path[1:]))
    reps = max(1, int(mixer_reps))
    for layer in range(len(angles) // 2):
        gamma, beta = float(angles[2 * layer]), float(angles[2 * layer + 1])
        for cell in range(n_cells):
            for label in range(n_classes):
                theta = -gamma * float(local[cell, label]) / span
                if theta:
                    circuit.p(theta, qubit_index(cell, label, n_classes))
        for edge, (left_cell, right_cell) in enumerate(zip(pair_i, pair_j)):
            for left_label in range(n_classes):
                for right_label in range(n_classes):
                    theta = -gamma * float(pair_values[edge, left_label, right_label]) / span
                    if theta:
                        circuit.cp(theta, qubit_index(left_cell, left_label, n_classes), qubit_index(right_cell, right_label, n_classes))
        half_step = beta / reps
        for _ in range(reps):
            for cell in range(n_cells):
                for left, right in edges:
                    circuit.append(XXPlusYYGate(half_step), [qubit_index(cell, left, n_classes), qubit_index(cell, right, n_classes)])
                for left, right in reversed(edges):
                    circuit.append(XXPlusYYGate(half_step), [qubit_index(cell, left, n_classes), qubit_index(cell, right, n_classes)])
        circuit.barrier()
    if measure:
        measured = ClassicalRegister(n_qubits, "meas")
        circuit.add_register(measured)
        circuit.measure(range(n_qubits), measured)
    return circuit


def decode_bitstring(bitstring, n_classes):
    value = int(str(bitstring).replace(" ", "").replace("_", ""), 2)
    active = [label for label in range(n_classes) if (value >> label) & 1]
    return active[0] if len(active) == 1 else None


def decode_counts(counts, n_classes):
    valid = np.zeros(n_classes, dtype=np.int64)
    invalid = 0
    for bitstring, count in counts.items():
        label = decode_bitstring(bitstring, n_classes)
        if label is None:
            invalid += int(count)
        else:
            valid[label] += int(count)
    return valid, invalid


def statevector_label_probabilities(statevector, n_classes):
    all_probabilities = np.abs(np.asarray(statevector, dtype=np.complex128)) ** 2
    valid = np.asarray([all_probabilities[1 << label] for label in range(n_classes)])
    return valid, max(0.0, 1.0 - float(valid.sum()))


def compare_to_exact(block, statevector, ordinal_labels):
    classes = [str(value) for value in np.asarray(block["classes"])]
    hardware, invalid = statevector_label_probabilities(statevector, len(classes))
    mixer, _ = path_mixer(classes, ordinal_labels)
    reference = reference_probabilities(block["angles"], block["costs"], mixer).reshape(-1)
    return {
        "tvd": 0.5 * (float(np.abs(hardware - reference).sum()) + invalid),
        "onehot_probability": float(hardware.sum()),
        "circuit_probability": hardware,
        "exact_probability": reference,
    }
