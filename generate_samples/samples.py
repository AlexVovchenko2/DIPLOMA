"""Генерация двумерных наборов точек с эталонными метками кластеров."""

import numpy as np


FAMILIES = ("rings", "ellipses", "moons", "spirals", "blobs", "anisotropic_blobs")


def _assemble(groups):
    labels = [np.full(len(group), i) for i, group in enumerate(groups)]
    return np.vstack(groups), np.concatenate(labels)


def make_rings(counts, noise, rng, radius_step=2.0):
    groups = []
    for i, (count, level) in enumerate(zip(counts, noise, strict=True)):
        angle = rng.uniform(0, 2 * np.pi, count)
        radius = 1 + i * radius_step + rng.normal(0, level, count)
        groups.append(radius[:, None] * np.column_stack((np.cos(angle), np.sin(angle))))
    return _assemble(groups)


def make_demo_rings(n_rings, n_samples_per_ring=275, noise=0.04, random_state=42):
    return make_rings(
        [n_samples_per_ring] * n_rings,
        [noise] * n_rings,
        np.random.default_rng(random_state),
    )


def make_olympic_rings(n_samples_per_ring=275, noise=0.025, random_state=20261212, *,
                       spacing=1.85, row_offset=0.95):
    """Создать пять пересекающихся колец с точками в каждом угловом секторе."""
    rng = np.random.default_rng(random_state)
    centers = np.array([
        [-spacing, 0.0], [0.0, 0.0], [spacing, 0.0],
        [-spacing / 2, -row_offset], [spacing / 2, -row_offset],
    ])
    sectors = np.arange(n_samples_per_ring)
    groups = []
    for center in centers:
        angle = 2 * np.pi * (sectors + rng.random(n_samples_per_ring)) / n_samples_per_ring
        radius = 1 + rng.normal(0, noise, n_samples_per_ring)
        circle = np.column_stack((np.cos(angle), np.sin(angle)))
        groups.append(center + radius[:, None] * circle)
    X, labels = _assemble(groups)
    order = rng.permutation(len(X))
    return X[order], labels[order]


def make_legacy_sample(rng):
    n_clusters = int(rng.integers(2, 5))
    counts = rng.integers(200, 350, size=n_clusters)
    return make_rings(counts, rng.uniform(0.02, 0.05, n_clusters), rng)


def _rotation(angle):
    cos, sin = np.cos(angle), np.sin(angle)
    return np.array([[cos, -sin], [sin, cos]])


def make_sample(family, rng, *, n_clusters=None, counts=None, separation=1.0, noise_scale=1.0):
    """Сгенерировать точки заданного семейства и их эталонные метки."""
    if family not in FAMILIES:
        raise ValueError(f"Unknown sample family: {family}")
    if n_clusters is None:
        n_clusters = 2 if family == "moons" else int(rng.integers(2, 5))
    if counts is None:
        counts = rng.integers(140, 320, size=n_clusters)
    if len(counts) != n_clusters:
        raise ValueError("Expected one point count per cluster")

    if family in ("rings", "ellipses"):
        X, labels = make_rings(
            counts, noise_scale * rng.uniform(0.02, 0.09, n_clusters), rng,
            radius_step=separation * rng.uniform(1.7, 3.2),
        )
        if family == "ellipses":
            X[:, 1] *= rng.uniform(0.5, 0.85)
    else:
        groups = []
        spacing = separation * rng.uniform(4.0, 6.5)
        noise = noise_scale * rng.uniform(0.025, 0.085)
        for i, count in enumerate(counts):
            if family == "moons":
                theta = rng.uniform(0, np.pi, count)
                curve = np.column_stack((np.cos(theta), np.sin(theta)))
                if i % 2:
                    curve = np.array([1.0, rng.uniform(0.15, 0.4)]) - curve
                curve[:, 0] += (i // 2) * 2.6 * separation
                group = curve + rng.normal(0, noise / 2, curve.shape)
            elif family == "spirals":
                t = rng.uniform(0, 1, count)
                theta = 2 * np.pi * i / n_clusters + rng.uniform(2.4, 3.7) * t
                radius = 0.8 + 4 * t * separation
                group = radius[:, None] * np.column_stack((np.cos(theta), np.sin(theta)))
                group += rng.normal(0, noise, group.shape)
            else:
                angle = 2 * np.pi * i / n_clusters
                center = spacing * np.array([np.cos(angle), np.sin(angle)])
                scale = noise_scale * rng.uniform(0.25, 0.9)
                group = rng.normal(0, scale, size=(count, 2))
                if family == "anisotropic_blobs":
                    group[:, 0] *= rng.uniform(1.6, 2.5)
                    group = group @ _rotation(rng.uniform(0, np.pi))
                group += center
            groups.append(group)
        X, labels = _assemble(groups)

    # Поворачиваем и масштабируем весь набор, затем перемешиваем точки вместе с метками.
    X = rng.uniform(0.65, 1.7) * (X @ _rotation(rng.uniform(0, 2 * np.pi)))
    order = rng.permutation(len(X))
    return X[order], labels[order]


def make_challenge_sample(family, n_clusters, rng):
    """Создать проверочный набор со сближенными кластерами разного размера."""
    counts = rng.permutation(np.rint(np.geomspace(85, 360, n_clusters)).astype(int))
    return make_sample(
        family, rng, n_clusters=n_clusters, counts=counts,
        separation=0.72 if n_clusters == 4 else 0.62,
        noise_scale=1.25 if n_clusters == 4 else 1.40,
    )
