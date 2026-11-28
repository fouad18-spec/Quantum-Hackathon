"""Finite measurement and landmark audit for the LunarLander kernels."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from . import kernel_study as study


TRAIN_SIZE = 1024
TEST_SIZE = 2048
TEST_SEED = 61026
VAL_SIZE = 1024
LANDMARKS = 128
LANDMARK_RANK = 32
SHOT_COUNTS = (64, 256, 1024, 4096)
SHOT_RIDGES = (*study.RIDGES, 3.0, 30.0)
REPEATS = 2
MODELS = ("quantum", "no_cz")
METHODS = ("exact_train", "shot_train_psd", "shot_train_landmark",
           "tuned_exact_train", "tuned_psd", "tuned_dense_rank32", "tuned_landmark")
TUNED_METHODS = METHODS[3:]


def product_bloch(x, scale):
    """Calculate four independent Bloch vectors without a register simulator."""
    angles = scale * np.arctan(x.astype(np.float64))
    y_angles = angles[:, study.POSITION]
    x_angles = angles[:, study.VELOCITY]
    bx = np.zeros_like(y_angles)
    by = np.zeros_like(y_angles)
    bz = np.ones_like(y_angles)
    for multiplier in (1.0, 0.5):
        cy, sy = np.cos(multiplier * y_angles), np.sin(multiplier * y_angles)
        cx, sx = np.cos(multiplier * x_angles), np.sin(multiplier * x_angles)
        bx, bz = cy * bx + sy * bz, -sy * bx + cy * bz
        by, bz = cx * by - sx * bz, sx * by + cx * bz
    return np.stack((bx, by, bz), axis=1)


def product_kernel(left, right):
    result = np.ones((len(left), len(right)))
    for qubit in range(left.shape[-1]):
        overlap = (1 + left[:, :, qubit] @ right[:, :, qubit].T) / 2
        result *= np.clip(overlap, 0, 1)
    return result


def estimate(probability, shots, rng):
    return rng.binomial(shots, np.clip(probability, 0, 1)) / shots


def measured_gram(probability, shots, rng):
    """Estimate each distinct pair once. The diagonal is known to be one."""
    rows, cols = np.triu_indices(len(probability), k=1)
    values = estimate(probability[rows, cols], shots, rng)
    measured = np.eye(len(probability))
    measured[rows, cols] = values
    measured[cols, rows] = values
    return measured


def mode_duals(vectors, eigenvalues, targets, ridges):
    projected = vectors.T @ targets
    return {ridge: vectors @ (projected / (eigenvalues[:, None] + ridge))
            for ridge in ridges}


def psd_duals(gram, targets, ridges, rank):
    """Fit on positive modes. Test scores ignore discarded training modes."""
    eigenvalues, eigenvectors = np.linalg.eigh(gram)
    keep = eigenvalues > 1e-10
    positive = eigenvectors[:, keep]
    spectrum = eigenvalues[keep]
    dense = mode_duals(positive, spectrum, targets, ridges)
    truncated = mode_duals(positive[:, -rank:], spectrum[-rank:], targets, ridges)
    negative_mass = -np.minimum(eigenvalues, 0).sum() / np.abs(eigenvalues).sum()
    return dense, truncated, float(negative_mass)


def landmark_duals(train_cross, landmark_gram, targets, ridges, rank):
    """Nyström features fitted using landmark columns and all training labels."""
    eigenvalues, eigenvectors = np.linalg.eigh(landmark_gram)
    modes = np.flatnonzero(eigenvalues > 1e-10)[-rank:]
    basis = eigenvectors[:, modes] / np.sqrt(eigenvalues[modes])
    features = train_cross @ basis
    gram = features.T @ features
    projected = features.T @ targets
    identity = np.eye(len(modes))
    return {ridge: basis @ np.linalg.solve(gram + ridge * identity, projected)
            for ridge in ridges}


def pair_counts(train_size, test_size, landmarks, validation_size):
    full_train = train_size * (train_size - 1) // 2
    landmark_train = landmarks * (train_size - landmarks) + landmarks * (landmarks - 1) // 2
    return {
        "exact_train": test_size * train_size,
        "shot_train_psd": full_train + test_size * train_size,
        "shot_train_landmark": landmark_train + test_size * landmarks,
        "tuned_exact_train": (test_size + validation_size) * train_size,
        "tuned_psd": full_train + (test_size + validation_size) * train_size,
        "tuned_dense_rank32": full_train + (test_size + validation_size) * train_size,
        "tuned_landmark": landmark_train + (test_size + validation_size) * landmarks,
    }


def summarize(matrices, baseline=None):
    matrices = np.asarray(matrices)
    f1 = study.macro_f1(matrices.sum(axis=1))
    summary = {"mean_macro_f1": float(f1.mean()), "run_macro_f1": f1.tolist()}
    if baseline is not None:
        summary["delta_vs_exact_episode_bootstrap_95"] = study.paired_interval(matrices, baseline)
    return summary


def select_ridge(cross, y, duals):
    return max(duals, key=lambda ridge: study.macro_f1(
        study.confusion(y, (cross @ duals[ridge]).argmax(1))
    ))


def audit_model(data, test, validation, episode, model, configs, counts):
    exact = []
    exact_landmark = []
    sampled = {shots: {method: [] for method in METHODS} for shots in SHOT_COUNTS}
    tuned = {shots: {method: [] for method in TUNED_METHODS} for shots in SHOT_COUNTS}
    negative_mass = {shots: [] for shots in SHOT_COUNTS}
    max_bloch_error = 0.0
    if [row["seed"] for row in configs] != list(study.SEEDS):
        raise ValueError(f"{model} reference models use different training seeds")
    for config in configs:
        seed, scale, ridge = (config[key] for key in ("seed", "scale", "ridge"))
        (x, y), (x_test, y_test), (x_val, y_val) = study.training_subset(
            data, TRAIN_SIZE, seed, test, validation
        )
        encoded_train = study.encode(x, scale, model)
        encoded_test = study.encode(x_test, scale, model)
        gram = study.kernel(encoded_train, encoded_train, model).astype(float)
        cross = study.kernel(encoded_test, encoded_train, model).astype(float)
        validation_cross = study.kernel(study.encode(x_val, scale, model), encoded_train, model)
        if model == "no_cz":
            train_bloch = product_bloch(x, scale)
            test_bloch = product_bloch(x_test, scale)
            errors = (abs(gram - product_kernel(train_bloch, train_bloch)).max(),
                      abs(cross - product_kernel(test_bloch, train_bloch)).max())
            max_bloch_error = max(max_bloch_error, *map(float, errors))
            if max_bloch_error > 1e-5:
                raise RuntimeError("Independent Bloch calculation disagrees with circuit fidelity")

        targets = np.eye(4)[y]
        ridges = sorted(set(SHOT_RIDGES) | {ridge})
        values, vectors = np.linalg.eigh((gram + gram.T) / 2)
        ideal_duals = mode_duals(vectors, np.maximum(values, 0), targets, ridges)
        ideal_dual = ideal_duals[ridge]
        landmarks = np.random.default_rng(seed + 904).choice(TRAIN_SIZE, LANDMARKS, replace=False)
        index = np.ix_(landmarks, landmarks)

        def score(similarity, coefficients):
            labels = (similarity @ coefficients).argmax(1)
            return study.episode_confusions(y_test, labels, episode)

        exact.append(score(cross, ideal_dual))
        exact_landmark.append(score(cross[:, landmarks], landmark_duals(
            gram[:, landmarks], gram[index], targets, (ridge,), LANDMARK_RANK
        )[ridge]))
        for shots in SHOT_COUNTS:
            for repeat in range(REPEATS):
                rng = np.random.default_rng(np.random.SeedSequence([729, seed, shots, repeat]))
                estimated_train = measured_gram(gram, shots, rng)
                estimated_test = estimate(cross, shots, rng)
                estimated_val = estimate(validation_cross, shots, rng)
                duals, truncated, rejected = psd_duals(estimated_train, targets, ridges, LANDMARK_RANK)
                low_rank = landmark_duals(estimated_train[:, landmarks], estimated_train[index],
                                          targets, ridges, LANDMARK_RANK)
                sampled[shots]["exact_train"].append(score(estimated_test, ideal_dual))
                sampled[shots]["shot_train_psd"].append(score(estimated_test, duals[ridge]))
                sampled[shots]["shot_train_landmark"].append(score(estimated_test[:, landmarks], low_rank[ridge]))
                for method, columns, candidates in (
                    ("tuned_exact_train", slice(None), ideal_duals),
                    ("tuned_psd", slice(None), duals),
                    ("tuned_dense_rank32", slice(None), truncated),
                    ("tuned_landmark", landmarks, low_rank),
                ):
                    selected = select_ridge(estimated_val[:, columns], y_val, candidates)
                    sampled[shots][method].append(score(estimated_test[:, columns], candidates[selected]))
                    tuned[shots][method].append(selected)
                negative_mass[shots].append(rejected)
        print(f"{model:8s} seed {seed:2d} finished all shot budgets", flush=True)

    repeated_exact = np.repeat(exact, REPEATS, axis=0)
    result = {
        "reference_parameters": [{key: row[key] for key in ("seed", "scale", "ridge")} for row in configs],
        "exact_dense": summarize(exact),
        "exact_landmark": summarize(exact_landmark, np.asarray(exact)),
        "by_shots": {
            shots: {
                "mean_negative_spectral_mass": float(np.mean(negative_mass[shots])),
                "circuit_executions": {method: pairs * shots for method, pairs in counts.items()},
                    "selected_ridges": tuned[shots],
                "methods": {method: summarize(sampled[shots][method], repeated_exact) for method in METHODS},
            } for shots in SHOT_COUNTS
        },
    }
    if model == "no_cz":
        result["max_bloch_fidelity_error"] = max_bloch_error
    return result


def audit(path, reference):
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest != reference["data_sha256"]:
        raise ValueError("Reference hyperparameters were selected on a different data snapshot")
    if reference["seeds"] != list(study.SEEDS):
        raise ValueError("Reference file uses different training seeds")
    data, _ = study.load_data(path)
    test = np.sort(np.random.default_rng(TEST_SEED).choice(data["test"], TEST_SIZE, replace=False))
    validation = study.validation_rows(data)[:VAL_SIZE]
    episode_ids, episode = np.unique(data["episodes"][test], return_inverse=True)
    counts = pair_counts(TRAIN_SIZE, TEST_SIZE, LANDMARKS, VAL_SIZE)
    configs = reference["sizes"][str(TRAIN_SIZE)]["models"]
    return {
        "data_sha256": digest, "train_rows": TRAIN_SIZE, "test_rows": TEST_SIZE,
        "test_seed": TEST_SEED, "test_episodes": len(episode_ids),
        "test_class_counts": np.bincount(data["y"][test], minlength=4).tolist(),
        "validation_rows_for_shot_retuning": VAL_SIZE, "shot_ridges": SHOT_RIDGES,
        "shot_counts": SHOT_COUNTS, "shot_repeats_per_seed": REPEATS,
        "landmarks": LANDMARKS, "landmark_rank": LANDMARK_RANK,
        "overlap_estimates_per_run": counts,
        "models": {model: audit_model(data, test, validation, episode, model, configs[model], counts)
                   for model in MODELS},
    }


def print_summary(result):
    pairs = result["overlap_estimates_per_run"]
    savings = pairs["tuned_psd"] / pairs["tuned_landmark"]
    print(f"Landmarks use {savings:.2f}x fewer overlap estimates than tuned dense fitting.")
    for model, record in result["models"].items():
        ideal = record["exact_dense"]["mean_macro_f1"]
        print(f"\n{model}: exact dense macro-F1 {ideal:.2%}")
        print("Shots    Exact fit*    PSD tuned    Rank 32    Landmarks")
        for shots, row in record["by_shots"].items():
            scores = [row["methods"][method]["mean_macro_f1"] for method in TUNED_METHODS]
            print(f"{shots:>5}   " + "  ".join(f"{score:>10.2%}" for score in scores))
    print("\n* Exact training overlaps, sampled validation and test overlaps.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/prepared.npz"))
    parser.add_argument("--reference", type=Path, default=Path("results/kernel_study.json"))
    parser.add_argument("--out", type=Path, default=Path("results/kernel_shots.json"))
    args = parser.parse_args()
    result = audit(args.data, json.loads(args.reference.read_text(encoding="utf-8")))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print_summary(result)


if __name__ == "__main__":
    main()
