"""Модель PyTorch для предсказания нескольких подходящих значений k."""

import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

MODEL_PATH = Path(__file__).with_name("best_model.pth")
FEATURE_NAMES = tuple(f"f{i}" for i in range(47))
MIN_K, MAX_K = 2, 20


class KPredictorNN(nn.Module):
    def __init__(self, input_dim, max_k=MAX_K):
        super().__init__()
        layers = []
        width = input_dim
        for size, dropout in ((512, 0.4), (256, 0.3), (128, 0.3), (64, 0.2)):
            layers.extend((nn.Linear(width, size), nn.BatchNorm1d(size), nn.ReLU(), nn.Dropout(dropout)))
            width = size
        self.network = nn.Sequential(*layers, nn.Linear(width, max_k + 1), nn.Sigmoid())

    def forward(self, features):
        return self.network(features)


class KPredictor:
    def __init__(self, model, mean, scale):
        self.model = model.eval()
        self.mean = np.asarray(mean)
        self.scale = np.asarray(scale)

    @classmethod
    def load(cls, path=MODEL_PATH):
        # Старые файлы весов хранят объект StandardScaler. Загружайте только доверенные файлы.
        checkpoint = torch.load(path, map_location="cpu", weights_only=False)
        if tuple(checkpoint["feature_names"]) != FEATURE_NAMES or checkpoint.get("max_k") != MAX_K:
            raise ValueError("Unexpected checkpoint feature schema or k range")
        model = KPredictorNN(len(FEATURE_NAMES))
        model.load_state_dict(checkpoint["model_state_dict"])
        if "scaler" in checkpoint:
            scaler = checkpoint["scaler"]
            return cls(model, scaler.mean_, scaler.scale_)
        return cls(model, checkpoint["mean"], checkpoint["scale"])

    @torch.inference_mode()
    def predict(self, features, top_n=3):
        """Вернуть наиболее подходящие значения k и их оценки."""
        features = np.asarray(features, dtype=np.float64)
        if features.shape != (len(FEATURE_NAMES),) or not np.isfinite(features).all():
            raise ValueError("Expected 47 finite features in order f0 to f46")
        if not 1 <= top_n <= MAX_K - MIN_K + 1:
            raise ValueError("top_n is outside the candidate k range")
        vector = torch.as_tensor((features - self.mean) / self.scale, dtype=torch.float32)
        # Выходы с индексами 0 и 1 не соответствуют допустимым k.
        outputs = self.model(vector[None, :])[0, MIN_K:]
        probabilities, indices = torch.topk(outputs, top_n)
        return (indices + MIN_K).tolist(), probabilities.tolist()


def _read_dataset(path):
    with Path(path).open(encoding="utf-8") as file:
        rows = json.load(file)
    X = np.asarray([[row["features"][name] for name in FEATURE_NAMES] for row in rows], dtype=np.float32)
    y = np.zeros((len(rows), MAX_K + 1), dtype=np.float32)
    for i, row in enumerate(rows):
        ks = row["good_ks"]
        if not ks or any(not isinstance(k, int) or not MIN_K <= k <= MAX_K for k in ks):
            raise ValueError(f"Invalid good_ks at row {i}")
        y[i, np.asarray(ks)] = 1
    if len(rows) < 10 or not np.isfinite(X).all():
        raise ValueError("Expected at least 10 examples with finite features")
    return X, y


@torch.inference_mode()
def _evaluate(model, batches, loss_fn):
    model.eval()
    total_loss, hits, count = 0.0, 0, 0
    for X, y in batches:
        scores = model(X)
        total_loss += loss_fn(scores, y).item() * len(X)
        top = scores[:, MIN_K:].topk(3, dim=1).indices + MIN_K
        hits += y.gather(1, top).bool().any(dim=1).sum().item()
        count += len(X)
    return total_loss / count, hits / count


def train_model(dataset, output=MODEL_PATH, epochs=200, batch_size=64, seed=42):
    if epochs < 1 or batch_size < 2:
        raise ValueError("Expected at least one epoch and a batch size of at least two")
    torch.manual_seed(seed)
    X, y = _read_dataset(dataset)
    train_X, holdout_X, train_y, holdout_y = train_test_split(X, y, test_size=0.2, random_state=seed)
    val_X, test_X, val_y, test_y = train_test_split(holdout_X, holdout_y, test_size=0.5, random_state=seed)
    # Средние и масштабы рассчитываются только по обучающей части.
    scaler = StandardScaler().fit(train_X)

    def batches(features, targets, training=False):
        data = TensorDataset(torch.from_numpy(scaler.transform(features)), torch.from_numpy(targets))
        return DataLoader(
            data, batch_size=batch_size, shuffle=training,
            drop_last=training and len(data) % batch_size == 1,
        )

    train = batches(train_X, train_y, training=True)
    validation = batches(val_X, val_y)
    test = batches(test_X, test_y)
    model = KPredictorNN(len(FEATURE_NAMES))
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-5)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=10)
    loss_fn = nn.BCELoss()
    best = (-1.0, -float("inf"))
    output = Path(output)
    for epoch in range(epochs):
        model.train()
        for features, targets in train:
            optimizer.zero_grad()
            loss = loss_fn(model(features), targets)
            loss.backward()
            optimizer.step()

        validation_loss, accuracy = _evaluate(model, validation, loss_fn)
        scheduler.step(validation_loss)
        print(f"Epoch {epoch + 1}/{epochs} | validation loss {validation_loss:.4f} | top-3 hit rate {accuracy:.4f}")
        score = (accuracy, -validation_loss)
        if score > best:
            best = score
            torch.save({
                "model_state_dict": model.state_dict(), "feature_names": FEATURE_NAMES, "max_k": MAX_K,
                "mean": torch.from_numpy(scaler.mean_), "scale": torch.from_numpy(scaler.scale_),
                "epoch": epoch, "accuracy": accuracy,
            }, output)
    trained = KPredictor.load(output)
    loss, hit_rate = _evaluate(trained.model, test, loss_fn)
    print(f"Test loss {loss:.4f} | top-3 hit rate {hit_rate:.4f}")
    return trained


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("--output", type=Path, default=MODEL_PATH.with_name("trained_model.pth"))
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--batch-size", type=int, default=64)
    args = parser.parse_args()
    train_model(args.dataset, args.output, args.epochs, args.batch_size)
