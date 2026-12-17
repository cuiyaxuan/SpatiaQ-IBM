"""Classical problem construction matching QuantumReuploadST_v12."""

import numpy as np


def knn_graph(coords, k):
    from scipy.sparse import csr_matrix
    from sklearn.neighbors import NearestNeighbors

    n = len(coords)
    k = min(int(k), n - 1)
    if k < 1:
        return csr_matrix((n, n))
    index = NearestNeighbors(n_neighbors=k + 1).fit(coords).kneighbors(
        coords, return_distance=False
    )[:, 1:]
    rows = np.repeat(np.arange(n), k)
    graph = csr_matrix((np.ones(len(rows)), (rows, index.ravel())), shape=(n, n))
    graph = ((graph + graph.T) > 0).astype(np.float64)
    graph.setdiag(0)
    graph.eliminate_zeros()
    return graph.tocsr()


def ordinal_penalty(classes, order, w2):
    rank = {str(label): i for i, label in enumerate(order)}
    values = np.array([rank.get(str(value), np.nan) for value in classes])
    difference = np.abs(values[:, None] - values[None, :])
    weights = np.where(difference == 0, 0.0, np.where(difference == 1, 1.0, float(w2)))
    weights[np.isnan(difference)] = float(w2)
    np.fill_diagonal(weights, 0.0)
    return weights


def anneal(unary, graph, weights, lam, seed=0, sweeps=6):
    rng = np.random.default_rng(seed)
    n, n_classes = unary.shape
    eye = np.eye(n_classes)
    labels = unary.argmin(1)
    field = np.asarray(graph @ eye[labels])
    temperatures = list(2.0 * (0.02 / 2.0) ** (np.arange(sweeps) / max(1, sweeps - 1))) + [0.0] * 10
    graph_csc = graph.tocsc()
    for temperature in temperatures:
        changes = 0
        for block in np.array_split(rng.permutation(n), 16):
            local = unary[block] + lam * field[block] @ weights
            if temperature:
                logits = -(local - local.min(1, keepdims=True)) / temperature
                probability = np.exp(logits)
                probability /= probability.sum(1, keepdims=True)
                new = (probability.cumsum(1) > rng.random((len(block), 1))).argmax(1)
            else:
                new = local.argmin(1)
            moved = new != labels[block]
            if moved.any():
                cells = block[moved]
                delta = eye[new[moved]] - eye[labels[cells]]
                field += np.asarray(graph_csc[:, cells] @ delta)
                labels[cells] = new[moved]
                changes += int(moved.sum())
        if temperature == 0 and changes == 0:
            break
    return labels


def patch_terms(cells, unary, graph, weights, lam, context):
    cells = [int(value) for value in cells]
    n_classes = unary.shape[1]
    inside = {cell: i for i, cell in enumerate(cells)}
    local = np.zeros((len(cells), n_classes), dtype=np.float64)
    pair_i, pair_j, pair_values = [], [], []
    for i, cell in enumerate(cells):
        local[i] = unary[cell]
        neighbours = graph.indices[graph.indptr[cell] : graph.indptr[cell + 1]]
        for neighbour in neighbours:
            if int(neighbour) not in inside:
                local[i] += lam * weights[:, context[int(neighbour)]]
    for i, cell in enumerate(cells):
        neighbours = graph.indices[graph.indptr[cell] : graph.indptr[cell + 1]]
        for neighbour in neighbours:
            j = inside.get(int(neighbour))
            if j is not None and j > i:
                pair_i.append(i)
                pair_j.append(j)
                pair_values.append(lam * weights)
    values = np.stack(pair_values) if pair_values else np.empty((0, n_classes, n_classes))
    return local, np.asarray(pair_i, dtype=int), np.asarray(pair_j, dtype=int), values


def costs_from_terms(local, pair_i, pair_j, pair_values):
    local = np.asarray(local, dtype=np.float64)
    n_cells, n_classes = local.shape
    costs = np.zeros((n_classes,) * n_cells, dtype=np.float64)
    for i in range(n_cells):
        shape = [1] * n_cells
        shape[i] = n_classes
        costs += local[i].reshape(shape)
    for index, (i, j) in enumerate(zip(pair_i, pair_j)):
        shape = [1] * n_cells
        shape[int(i)] = shape[int(j)] = n_classes
        costs += pair_values[index].reshape(shape)
    return costs


def path_mixer(classes, order):
    rank = {str(label): i for i, label in enumerate(order)}
    ranks = np.array([rank.get(str(value), 1e9) for value in classes])
    sequence = np.argsort(ranks, kind="mergesort")
    hop = np.zeros((len(classes), len(classes)))
    for left, right in zip(sequence[:-1], sequence[1:]):
        hop[left, right] = hop[right, left] = 1.0
    return np.linalg.eigh(hop), sequence


def reference_probabilities(params, costs, mixer):
    costs = np.asarray(costs, dtype=np.float64)
    low = float(costs.min())
    span = max(float(costs.max() - low), 1e-9)
    normalised = (costs - low) / span
    eigenvalues, eigenvectors = mixer
    state = np.full(normalised.shape, 1.0 / np.sqrt(normalised.size), dtype=np.complex128)
    for layer in range(len(params) // 2):
        gamma, beta = params[2 * layer], params[2 * layer + 1]
        state *= np.exp(-1j * gamma * normalised)
        unitary = (eigenvectors * np.exp(-1j * beta * eigenvalues)) @ eigenvectors.T
        for axis in range(normalised.ndim):
            state = np.moveaxis(np.tensordot(unitary, state, axes=([1], [axis])), 0, axis)
    probability = np.abs(state) ** 2
    return probability / probability.sum()

