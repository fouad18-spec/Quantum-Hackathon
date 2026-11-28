"""Episode-held-out expert-action classification with four-qubit kernels."""

import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from .data import transform


SEEDS = (7, 17, 27)
TRAIN_SIZES = (256, 1024)
SCALES = (0.30, 0.60, 1.00)
RIDGES = (0.003, 0.03, 0.3)
MODELS = ("rbf", "quantum", "no_cz", "linear_angles")
POSITION = (0, 1, 4, 6)
VELOCITY = (2, 3, 5, 7)
BASIS = np.arange(16)
BIT_PAIRS = [(BASIS[(BASIS & (1 << wire)) == 0],
              BASIS[(BASIS & (1 << wire)) != 0]) for wire in range(4)]
CZ_RING = np.prod([1 - 2 * ((BASIS >> a) & (BASIS >> b) & 1)
                   for a, b in ((0, 1), (1, 2), (2, 3), (3, 0))], axis=0)


def rotate(state, angles, wire, axis):
    low, high = BIT_PAIRS[wire]
    zero, one = state[:, low], state[:, high]
    cosine = np.cos(angles / 2)[:, None]
    sine = np.sin(angles / 2)[:, None]
    if axis == "y":
        state[:, low] = cosine * zero - sine * one
        state[:, high] = sine * zero + cosine * one
    else:
        state[:, low] = cosine * zero - 1j * sine * one
        state[:, high] = -1j * sine * zero + cosine * one


def encode(x, scale, model):
    if model == "rbf":
        return x * scale
    angles = np.arctan(x) if model != "linear_angles" else x
    angles = (scale * angles).astype(np.float32)
    state = np.zeros((len(x), 16), dtype=np.complex64)
    state[:, 0] = 1
    for multiplier in (1.0, 0.5):
        if multiplier == 0.5 and model != "no_cz":
            state *= CZ_RING
        for wire, (position, velocity) in enumerate(zip(POSITION, VELOCITY)):
            rotate(state, multiplier * angles[:, position], wire, "y")
            rotate(state, multiplier * angles[:, velocity], wire, "x")
    return state


def kernel(x, reference, model):
    if model != "rbf":
        return np.abs(x @ reference.conj().T) ** 2
    distance = np.sum(x * x, axis=1)[:, None] + np.sum(reference * reference, axis=1)
    distance -= 2 * (x @ reference.T)
    return np.exp(-0.5 * np.maximum(distance, 0))


def predict(x, reference, model, coefficients):
    encoded = [kernel(x[start:start + 2048], reference, model) @ coefficients
               for start in range(0, len(x), 2048)]
    return np.concatenate(encoded).argmax(axis=-1)


def confusion(y, prediction):
    return np.bincount(4 * y + prediction, minlength=16).reshape(4, 4)


def macro_f1(matrix):
    denominator = matrix.sum(axis=-1) + matrix.sum(axis=-2)
    return (2 * np.diagonal(matrix, axis1=-2, axis2=-1)
            / np.maximum(denominator, 1)).mean(axis=-1)


def fit(x, y, x_val, y_val, model):
    best = None
    targets = np.eye(4)[y]
    for scale in SCALES:
        train = encode(x, scale, model)
        validation = kernel(encode(x_val, scale, model), train, model)
        gram = kernel(train, train, model).astype(np.float64)
        values, vectors = np.linalg.eigh((gram + gram.T) / 2)
        projected = vectors.T @ targets
        for ridge in RIDGES:
            dual = vectors @ (projected / (np.maximum(values, 0) + ridge)[:, None])
            labels = (validation @ dual).argmax(axis=1)
            f1 = float(macro_f1(confusion(y_val, labels)))
            if best is None or f1 > best["val_macro_f1"]:
                best = {"scale": scale, "ridge": ridge, "val_macro_f1": f1,
                        "reference": train, "dual": dual}
    return best


def episode_confusions(y, prediction, episode):
    bins = 16 * episode + 4 * y + prediction
    return np.bincount(bins, minlength=16 * (episode.max() + 1)).reshape(-1, 4, 4)


def paired_interval(left, right):
    """Bootstrap full test episodes, pairing all models and averaging fixed seeds."""
    rng = np.random.default_rng(12026)
    count = left.shape[1]
    draws = rng.multinomial(count, np.full(count, 1 / count), size=2000)
    left_draws = np.einsum("be,seij->sbij", draws, left)
    right_draws = np.einsum("be,seij->sbij", draws, right)
    deltas = (macro_f1(left_draws) - macro_f1(right_draws)).mean(axis=0)
    return np.quantile(deltas, [0.025, 0.975]).tolist()


def load_data(path):
    with np.load(path) as archive:
        data = dict(archive)
    episodes = data["episodes"]
    split = {name: set(episodes[data[name]]) for name in ("train", "val", "test")}
    if any(split[a] & split[b] for a, b in (("train", "val"), ("train", "test"), ("val", "test"))):
        raise ValueError("An episode crosses data splits")
    if not np.isin(data["fit"], data["train"]).all():
        raise ValueError("Training pool includes held-out rows")
    return data, split


def validation_rows(data):
    return np.random.default_rng(2026).choice(data["val"], size=4096, replace=False)


def training_subset(data, size, seed, *evaluation_rows):
    train = np.random.default_rng(seed).permutation(data["fit"])[:size]
    if len(train) != size:
        raise ValueError("Requested training subset exceeds the training pool")
    x, y = data["x"], data["y"]
    mean = x[train, :6].mean(0)
    std = np.maximum(x[train, :6].std(0), 1e-6)
    return [(transform(x[rows], mean, std), y[rows]) for rows in (train, *evaluation_rows)]


def run(path):
    data, split = load_data(path)
    episodes = data["episodes"]
    y = data["y"]
    val = validation_rows(data)
    test = data["test"]
    test_episodes, episode = np.unique(episodes[test], return_inverse=True)
    result = {
        "data_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "split_episode_counts": {name: len(group) for name, group in split.items()},
        "test_rows": len(test), "test_episode_ids": test_episodes.tolist(),
        "test_class_counts": np.bincount(y[test], minlength=4).tolist(),
        "validation_rows": len(val), "validation_episodes": len(set(episodes[val])),
        "scales": SCALES, "ridges": RIDGES, "seeds": SEEDS,
        "primary_contrast": "quantum minus rbf at 1024 rows",
        "majority_test_macro_f1": float(macro_f1(confusion(
            y[test], np.full(len(test), np.bincount(y[data["fit"]]).argmax())))),
        "sizes": {},
    }
    for size in TRAIN_SIZES:
        records = {key: [] for key in MODELS}
        matrices = {key: [] for key in MODELS}
        for seed in SEEDS:
            (x_train, y_train), (x_val, y_val), (x_test, y_test) = training_subset(
                data, size, seed, val, test
            )
            for model in MODELS:
                start = perf_counter()
                fitted = fit(x_train, y_train, x_val, y_val, model)
                fit_seconds = perf_counter() - start
                predicted = predict(encode(x_test, fitted["scale"], model),
                                    fitted["reference"], model, fitted["dual"])
                grouped = episode_confusions(y_test, predicted, episode)
                matrix = grouped.sum(axis=0)
                metrics = {key: fitted[key] for key in ("scale", "ridge", "val_macro_f1")}
                metrics.update(seed=seed, macro_f1=float(macro_f1(matrix)),
                               accuracy=float(np.trace(matrix) / matrix.sum()),
                               fit_seconds=fit_seconds, confusion=matrix.tolist())
                matrices[model].append(grouped)
                records[model].append(metrics)
                print(f"{size:4d} seed {seed:2d} {model:13s} F1 {metrics['macro_f1']:.4f}",
                      flush=True)
        result["sizes"][size] = {
            "models": records,
            "paired_macro_f1": {
                f"quantum_minus_{other}": {
                    "mean": float(np.mean([a["macro_f1"] - b["macro_f1"]
                                           for a, b in zip(records["quantum"], records[other])])),
                    "episode_bootstrap_95": paired_interval(np.asarray(matrices["quantum"]),
                                                            np.asarray(matrices[other])),
                } for other in ("rbf", "no_cz", "linear_angles")
            },
        }
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/prepared.npz"))
    parser.add_argument("--out", type=Path, default=Path("results/kernel_study.json"))
    args = parser.parse_args()
    result = run(args.data)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
