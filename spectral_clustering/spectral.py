"""Спектральная кластеризация и расчёт 47 метапризнаков для модели."""

import numpy as np
from scipy.linalg import eigh
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import laplacian
from scipy.sparse.linalg import ArpackError, eigsh
from scipy.spatial import ConvexHull, QhullError
from scipy.spatial.distance import pdist, squareform
from scipy.stats import kurtosis, skew
from sklearn.cluster import KMeans
from sklearn.neighbors import NearestNeighbors


FEATURE_NAMES = tuple(f"f{i}" for i in range(47))
K_VALUES = range(2, 21)


def neighbors(X, count):
    """Найти соседей каждой точки, исключая саму точку."""
    return NearestNeighbors(n_neighbors=count).fit(X).kneighbors()


def _affinity_graph(distances, indices, sigma, k):
    n = len(sigma)
    rows = np.repeat(np.arange(n), k)
    columns = indices[:, :k].ravel()
    sigma = np.maximum(sigma, 1e-12)
    # Наше ядро: exp(−d²/(2σᵢσⱼ)). У Зельник-Манор и Пероны знаменатель равен σᵢσⱼ.
    weights = np.exp(-distances[:, :k].ravel() ** 2 / (2 * sigma[rows] * sigma[columns]))
    graph = csr_matrix((weights, (rows, columns)), shape=(n, n))
    # Усреднение делает граф симметричным и уменьшает вес одностороннего ребра вдвое.
    return (graph + graph.T) / 2


def smallest_eigenpairs(matrix, count):
    n = matrix.shape[0]
    if n > 100 and count < n:
        try:
            values, vectors = eigsh(
                matrix, k=count, sigma=-1e-6, which="LM",
                tol=1e-8, v0=np.random.default_rng(42).standard_normal(n),
            )
            order = np.argsort(values)
            return values[order], vectors[:, order]
        except ArpackError:
            # При сбое разреженного решателя используем плотное разложение.
            pass
    return eigh(matrix.toarray(), subset_by_index=[0, count - 1])


class SpectralExperiment:
    """Переиспользовать поиск ближайших соседей при переборе значений k."""

    def __init__(self, X, max_k=None, k_sigma=None):
        X = np.asarray(X, dtype=np.float64)
        if X.ndim != 2 or X.shape[0] < 3 or X.shape[1] < 1:
            raise ValueError("Expected a 2D array with at least three points")
        self.n = len(X)
        self.max_k = min(self.n - 1, max(K_VALUES)) if max_k is None else max_k
        if k_sigma is None:
            k_sigma = _default_sigma_rank(self.n)
        if not 1 <= self.max_k < self.n or not 1 <= k_sigma < self.n:
            raise ValueError("Neighbor counts must be between 1 and n - 1")
        self.distances, self.indices = neighbors(X, max(k_sigma, self.max_k))
        self.sigma = self.distances[:, k_sigma - 1]

    def cluster(self, k):
        """Разбить точки при заданном числе соседей в графе."""
        if not 1 <= k <= self.max_k:
            raise ValueError(f"k must be between 1 and {self.max_k}")
        graph = _affinity_graph(self.distances, self.indices, self.sigma, k)
        matrix = laplacian(graph, normed=True).tocsr()
        values, vectors = smallest_eigenpairs(matrix, _eigenvalue_count(self.n))
        return _partition(values, vectors)


def _default_sigma_rank(n):
    """Определить ранг соседа для локального масштаба по размеру набора."""
    return min(n - 1, 40, max(10, n // 25))


def _eigenvalue_count(n):
    return min(12, max(2, n // 30)) + 1


def _partition(values, vectors):
    gaps = np.diff(values)
    # Ищем наибольший относительный разрыв среди вариантов с двумя и более кластерами.
    relative = gaps[1:] / (np.maximum(values[2:], 0) + 1e-10)
    n_clusters = int(np.argmax(relative)) + 2
    embedding = vectors[:, :n_clusters]
    norms = np.linalg.norm(embedding, axis=1, keepdims=True)
    embedding = embedding / np.where(norms > 0, norms, 1)
    labels = KMeans(n_clusters=n_clusters, random_state=42, n_init=20).fit_predict(embedding)
    return labels, n_clusters, values


def spectral_clustering(X, k_graph, k_sigma=None):
    """Вернуть метки, оценку числа кластеров и наименьшие собственные значения лапласиана."""
    return SpectralExperiment(X, max_k=k_graph, k_sigma=k_sigma).cluster(k_graph)


def full_graph_clustering(X, k_sigma=None):
    """Кластеризовать точки с тем же правилом выбора масштаба и рёбрами между всеми парами."""
    X = np.asarray(X, dtype=np.float64)
    if X.ndim != 2 or X.shape[0] < 3 or X.shape[1] < 1:
        raise ValueError("Expected a 2D array with at least three points")
    n = len(X)
    if k_sigma is None:
        k_sigma = _default_sigma_rank(n)
    if not 1 <= k_sigma < n:
        raise ValueError("k_sigma must be between 1 and n - 1")
    distances, _ = neighbors(X, k_sigma)
    sigma = np.maximum(distances[:, -1], 1e-12)
    weights = squareform(pdist(X, metric="sqeuclidean"))
    # То же гауссово ядро с множителем 2, теперь для всех пар точек.
    weights /= -2 * sigma[:, None] * sigma[None, :]
    np.exp(weights, out=weights)
    np.fill_diagonal(weights, 0)
    matrix = laplacian(weights, normed=True, copy=False)
    values, vectors = eigh(matrix, subset_by_index=[0, _eigenvalue_count(n) - 1], overwrite_a=True)
    return _partition(values, vectors)


def extract_meta_features(X, rng=None):
    """Собрать 47 признаков в порядке f0–f46."""
    n = len(X)
    if n < 2:
        raise ValueError("Expected at least two points")
    if rng is None:
        rng = np.random.default_rng(42)
    try:
        volume = ConvexHull(X).volume
        geometry = [volume, n / volume]
    except QhullError:
        geometry = [0.0, 0.0]
    pairwise = pdist(X[rng.choice(n, min(n, 500), replace=False)])
    moments = [skew(pairwise), kurtosis(pairwise)] if len(pairwise) > 2 and np.ptp(pairwise) else [0, 0]
    features = [np.log(n), *geometry, pairwise.mean(), pairwise.std(), *moments]

    singular = np.linalg.svd(X - X.mean(axis=0), compute_uv=False)
    if len(singular) >= 2:
        first, second = singular[:2]
        features.extend([
            first, second, first / (second + 1e-8),
            first / (singular.sum() + 1e-8), first / (singular[-1] + 1e-8),
        ])
    else:
        features.extend([singular[0], 0, 0, 0, 0])

    distances, indices = neighbors(X, min(20, n - 1))
    for k in (3, 10, 20):
        column = distances[:, k - 1] if n > k else np.zeros(1)
        features.extend([column.mean(), column.std()])

    # Для пробных графов масштаб фиксирован по 15-му соседу или последнему доступному.
    sigma = distances[:, min(15, n - 1) - 1]
    for k in (5, 10, 15, 20):
        if n <= k + 1:
            features.extend([0.0] * 6)
            continue
        graph = _affinity_graph(distances, indices, sigma, k)
        matrix = laplacian(graph, normed=True).tocsr()
        values, _ = smallest_eigenpairs(matrix, 4)
        features.extend([*values[:3], *np.diff(values)])

    if n > 16:
        graph = _affinity_graph(distances, indices, sigma, 15)
        active = graph > 1e-6
        degrees = active.getnnz(axis=1)
        weights = graph.data[graph.data > 1e-6]
        features.extend([
            active.nnz / n**2, degrees.mean(), degrees.std(),
            weights.mean() if len(weights) else 0.0,
            weights.std() if len(weights) else 0.0,
        ])
    else:
        features.extend([0.0] * 5)
    return np.asarray(features, dtype=np.float32)
