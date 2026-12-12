"""Графики и статистика экспериментов с кластеризацией."""

from dataclasses import dataclass

import matplotlib.pyplot as plt
import numpy as np


@dataclass(frozen=True)
class ClusteringResult:
    labels: np.ndarray
    cluster_count: int
    eigenvalues: np.ndarray
    ari: float
    seconds: float


def print_case(n_rings, n_points, predicted, scores, inference_seconds, sweep, k_ln, *, case_name=None):
    print(f"\n{case_name or f'Колец {n_rings}'}, точек {n_points}")
    print("Топ-3 (k, оценка сети)", list(zip(predicted, [round(score, 4) for score in scores])))
    print(f"Метапризнаки и нейросеть {inference_seconds:.3f} с")
    print(f"{'k':>3} {'Кластеры':>9} {'ARI':>8} {'Время, с':>10}")
    for k, result in sweep.items():
        marker = "  ← ln(n)" if k == k_ln else ""
        print(f"{k:3d} {result.cluster_count:9d} {result.ari:8.4f} {result.seconds:10.3f}{marker}")


def summary_row(n_rings, predicted_k, k_ln, sweep, *, best_k=None):
    if best_k is None:
        best_k = max(sweep, key=lambda k: sweep[k].ari)
    return n_rings, predicted_k, sweep[predicted_k].ari, k_ln, sweep[k_ln].ari, best_k, sweep[best_k].ari


def print_summary(rows):
    print(f"\n{'Колец':>5} {'k модели':>9} {'ARI модели':>11} {'k ln(n)':>8} {'ARI ln(n)':>10} {'Лучший k':>9} {'Макс. ARI':>10}")
    for rings, k, ari, k_ln, ari_ln, best_k, best_ari in rows:
        print(f"{rings:5d} {k:9d} {ari:11.4f} {k_ln:8d} {ari_ln:10.4f} {best_k:9d} {best_ari:10.4f}")


def plot_case(X, n_rings, predicted_k, k_ln, sweep, output, *, best_k=None, example=None, truth=None,
              full_result=None):
    """Сохранить графики разбиений, спектра лапласиана и зависимости ARI от k."""
    output.mkdir(parents=True, exist_ok=True)
    if best_k is None:
        best_k = max(sweep, key=lambda k: sweep[k].ari)
    case_name, suffix = example or (f"{n_rings} колец", f"{n_rings}_rings")
    result = sweep[predicted_k]
    if truth is None:
        fig, (original, predicted, spectrum) = plt.subplots(1, 3, figsize=(15, 5), layout="constrained")
        original.scatter(*X.T, c="gray", s=12)
        original.set_title(f"Исходные данные ({case_name})")
    else:
        fig, axes = plt.subplots(2, 3, figsize=(15, 8), layout="constrained")
        original, predicted, heuristic, exhaustive, spectrum, full = axes.flat
        fig.suptitle(case_name)
        original.scatter(*X.T, c=truth, cmap="tab20", s=12)
        original.set_title(f"Эталон · кластеров {len(np.unique(truth))}")
        full.set_axis_off()
        if full_result is not None:
            full.scatter(*X.T, c=full_result.labels, cmap="tab20", s=12)
            full.set_aspect("equal")
            full.set_title(f"Полносвязный граф\nкластеров={full_result.cluster_count}, ARI={full_result.ari:.3f}")
        for axis, name, k in ((heuristic, "Эвристика ln(n)", k_ln), (exhaustive, "Лучший при переборе", best_k)):
            baseline = sweep[k]
            axis.scatter(*X.T, c=baseline.labels, cmap="tab20", s=12)
            axis.set_title(f"{name} · k={k}\nкластеров={baseline.cluster_count}, ARI={baseline.ari:.3f}")
            axis.set_aspect("equal")
            axis.axis("off")
    predicted.scatter(*X.T, c=result.labels, cmap="tab20", s=12)
    predicted.set_title(f"Модель · k={predicted_k}\nкластеров={result.cluster_count}, ARI={result.ari:.3f}")
    for axis in (original, predicted):
        axis.set_aspect("equal")
        axis.axis("off")
    spectrum.plot(result.eigenvalues, "o-")
    # При нумерации с нуля выбранный разрыв лежит между λ(c−1) и λ(c).
    spectrum.axvline(result.cluster_count - 0.5, color="tab:red", linestyle="--", label="Выбранный разрыв")
    spectrum.set(xlabel="i", ylabel="λᵢ", title=f"Спектр лапласиана при k={predicted_k}")
    spectrum.legend()
    fig.savefig(output / f"prediction_result_{suffix}.png", dpi=150)
    plt.show()
    plt.close(fig)

    candidates = list(sweep)
    fig, axis = plt.subplots(figsize=(10, 5), layout="constrained")
    axis.plot(candidates, [result.ari for result in sweep.values()], "o-", label="Перебор k")
    axis.axvline(predicted_k, color="tab:red", linestyle="--", label=f"Модель (k={predicted_k}, ARI={result.ari:.3f})")
    axis.axvline(k_ln, color="tab:purple", linestyle="-.", label=f"ln(n) (k={k_ln}, ARI={sweep[k_ln].ari:.3f})")
    axis.scatter(best_k, sweep[best_k].ari, color="tab:blue", zorder=3,
                 label=f"Перебор (k={best_k}, ARI={sweep[best_k].ari:.3f})")
    axis.set(xlabel="k (число соседей)", ylabel="ARI", xticks=candidates,
             title=f"Качество кластеризации · {case_name}")
    axis.grid(alpha=0.25)
    axis.legend()
    fig.savefig(output / f"ari_vs_k_{suffix}.png", dpi=150)
    plt.show()
    plt.close(fig)
