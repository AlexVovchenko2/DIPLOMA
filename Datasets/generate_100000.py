"""Генерация обучающих задач с разметкой подходящих значений k."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import os
from pathlib import Path
import sys

import numpy as np
from sklearn.metrics import adjusted_rand_score
from threadpoolctl import threadpool_limits
from tqdm import tqdm

if __package__ != "Datasets":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from generate_samples.samples import FAMILIES, make_legacy_sample, make_sample
from spectral_clustering.spectral import FEATURE_NAMES, K_VALUES, SpectralExperiment, extract_meta_features


def generate_case(task, *, return_points=False):
    """Создать набор точек и оценить все k по эталонной разметке."""
    index, seed, min_ari, legacy = task
    rng = np.random.default_rng(np.random.SeedSequence([seed, index]))
    family = "rings" if legacy else FAMILIES[index % len(FAMILIES)]
    with threadpool_limits(limits=1):
        for _ in range(100):
            X, truth = make_legacy_sample(rng) if legacy else make_sample(family, rng)
            experiment = SpectralExperiment(X)
            scores = [float(adjusted_rand_score(truth, experiment.cluster(k)[0])) for k in K_VALUES]
            # В разметку входят все значения k, прошедшие порог ARI.
            good_ks = [k for k, score in zip(K_VALUES, scores) if score >= min_ari]
            if good_ks:
                features = extract_meta_features(X, rng)
                row = {
                    "features": dict(zip(FEATURE_NAMES, map(float, features), strict=True)),
                    "good_ks": good_ks,
                    "n_clusters": int(np.unique(truth).size),
                    "n_points": len(X),
                    "max_ari": max(scores),
                }
                if not legacy:
                    row.update(family=family, ari_scores=dict(zip(map(str, K_VALUES), scores)))
                if return_points:
                    return row, X, truth
                return row
    raise RuntimeError(f"Example {index} ({family}): no k reached ARI >= {min_ari} after 100 attempts")


def generate_dataset(args, legacy=False):
    output = args.output.resolve()
    if output.exists():
        raise FileExistsError(f"Choose a new output path: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    journal = output.with_name(output.name + ".jsonl")
    temporary = output.with_name(output.name + ".tmp")
    settings = {"count": args.count, "seed": args.seed, "min_ari": args.min_ari,
                "legacy": legacy}
    if not journal.exists():
        with journal.open("x", encoding="utf-8") as file:
            file.write(json.dumps(settings) + "\n")
    with journal.open("r+b") as file:
        if json.loads(file.readline()) != settings:
            raise ValueError(f"Resume with the original count, seed and min-ari: {journal}")
        completed = 0
        while line := file.readline():
            if not line.endswith(b"\n"):
                file.truncate(file.tell() - len(line))
                file.seek(0, os.SEEK_END)
                break
            completed += 1
        batch_size = args.workers * 4
        with ProcessPoolExecutor(max_workers=args.workers) as pool, tqdm(
            total=args.count, initial=completed, unit="case"
        ) as progress:
            # Ограничиваем число поставленных задач, чтобы остановка не затягивалась.
            for start in range(completed, args.count, batch_size):
                stop = min(start + batch_size, args.count)
                batch = ((i, args.seed, args.min_ari, legacy) for i in range(start, stop))
                for case in pool.map(generate_case, batch):
                    file.write((json.dumps(case, allow_nan=False) + "\n").encode("utf-8"))
                    file.flush()
                    progress.update()

    with journal.open(encoding="utf-8") as source, temporary.open("w", encoding="utf-8") as target:
        next(source)
        target.write("[\n")
        for i, line in enumerate(source):
            if i:
                target.write(",\n")
            target.write(line.rstrip())
        target.write("\n]\n")
    temporary.replace(output)
    journal.unlink()


def main(legacy=False):
    parser = argparse.ArgumentParser(description=__doc__)
    count = 1000 if legacy else 100_000
    parser.add_argument("--count", type=int, default=count)
    parser.add_argument("--output", type=Path, default=Path(__file__).with_name(f"dataset_{count}.json"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--min-ari", type=float, default=0.99)
    parser.add_argument("--workers", type=int, default=min(4, os.cpu_count() or 1))
    args = parser.parse_args()
    if args.count < 1 or args.workers < 1 or args.seed < 0 or not -1 <= args.min_ari <= 1:
        parser.error("Expected positive count/workers, a nonnegative seed and min-ari in [-1, 1]")
    generate_dataset(args, legacy)


if __name__ == "__main__":
    main()
