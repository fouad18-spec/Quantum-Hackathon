"""Test reflection-aware kernels on held-out LunarLander flights."""

import argparse
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path

import numpy as np

from . import kernel_study as study
from .data import transform


MODELS = ("rbf", "quantum")
METHODS = ("baseline", "score_average", "reflection_kernel")
TRAIN_SIZE = 1024
ROLLOUT_TRAIN_SEED = 17
ACTION_REFLECTION = np.array([0, 3, 2, 1])
OBSERVATION_ORDER = np.array([0, 1, 2, 3, 4, 5, 7, 6])
OBSERVATION_SIGN = np.array([-1, 1, -1, 1, -1, -1, 1, 1])


def reflect(states):
    return (states[..., OBSERVATION_ORDER] * OBSERVATION_SIGN).astype(states.dtype)


def orbit_kernels(left, right, model):
    """Kernels of the average and half-difference of two reflected feature maps."""
    direct = study.kernel(left[0], right[0], model) + study.kernel(left[1], right[1], model)
    crossed = study.kernel(left[0], right[1], model) + study.kernel(left[1], right[0], model)
    return (direct + crossed) * 0.25, (direct - crossed) * 0.25


@dataclass(frozen=True)
class Policy:
    model: str
    method: str
    scale: float
    ridge: float
    validation_f1: float
    mean: np.ndarray
    std: np.ndarray
    references: tuple
    coefficients: tuple

    def scores(self, raw):
        direct = study.encode(transform(raw, self.mean, self.std), self.scale, self.model)
        if self.method == "baseline":
            return study.kernel(direct, self.references[0], self.model) @ self.coefficients[0]
        reflected = study.encode(transform(reflect(raw), self.mean, self.std), self.scale, self.model)
        if self.method == "score_average":
            original = study.kernel(direct, self.references[0], self.model) @ self.coefficients[0]
            mirror = study.kernel(reflected, self.references[0], self.model) @ self.coefficients[0]
            return (original + mirror[:, ACTION_REFLECTION]) * 0.5
        even, odd = orbit_kernels((direct, reflected), self.references, self.model)
        return even @ self.coefficients[0] + odd @ self.coefficients[1]


def spectral_fit(gram, targets):
    gram = gram.astype(np.float64)
    values, vectors = np.linalg.eigh((gram + gram.T) / 2)
    return np.maximum(values, 0), vectors, vectors.T @ targets


def ridge_coefficients(spectrum, ridge):
    values, vectors, projected = spectrum
    return vectors @ (projected / (values + ridge)[:, None])


def split_for_seed(data, seed):
    train = np.random.default_rng(seed).permutation(data["fit"])[:TRAIN_SIZE]
    if len(train) != TRAIN_SIZE:
        raise ValueError("Training pool is too small for the reflection benchmark")
    return train, study.validation_rows(data)


def fit_policies(data, model, seed):
    train, val = split_for_seed(data, seed)
    raw, labels = data["x"][train], data["y"][train]
    raw_val, labels_val = data["x"][val], data["y"][val]
    mean = raw[:, :6].mean(0)
    std = np.maximum(raw[:, :6].std(0), 1e-6)
    train_pair = (transform(raw, mean, std), transform(reflect(raw), mean, std))
    val_pair = (transform(raw_val, mean, std), transform(reflect(raw_val), mean, std))
    target = np.eye(4)[labels]
    swapped = target[:, ACTION_REFLECTION]
    even_target, odd_target = (target + swapped) * 0.5, (target - swapped) * 0.5
    best = {}
    for scale in study.SCALES:
        references = tuple(study.encode(states, scale, model) for states in train_pair)
        validation = tuple(study.encode(states, scale, model) for states in val_pair)
        raw_train = study.kernel(references[0], references[0], model)
        raw_val_kernels = tuple(study.kernel(states, references[0], model) for states in validation)
        even_train, odd_train = orbit_kernels(references, references, model)
        even_val, odd_val = orbit_kernels(validation, references, model)
        raw_spectrum = spectral_fit(raw_train, target)
        even_spectrum = spectral_fit(even_train, even_target)
        odd_spectrum = spectral_fit(odd_train, odd_target)
        for ridge in study.RIDGES:
            raw_dual = ridge_coefficients(raw_spectrum, ridge)
            direct, mirrored = (kernel @ raw_dual for kernel in raw_val_kernels)
            even_dual, odd_dual = (ridge_coefficients(spectrum, ridge)
                                   for spectrum in (even_spectrum, odd_spectrum))
            candidates = {
                "baseline": (direct, (raw_dual,)),
                "score_average": ((direct + mirrored[:, ACTION_REFLECTION]) * 0.5, (raw_dual,)),
                "reflection_kernel": (even_val @ even_dual + odd_val @ odd_dual, (even_dual, odd_dual)),
            }
            for method, (scores, coefficients) in candidates.items():
                f1 = float(study.macro_f1(study.confusion(labels_val, scores.argmax(1))))
                if method not in best or f1 > best[method].validation_f1:
                    best[method] = Policy(model, method, scale, ridge, f1, mean, std, references, coefficients)
    return best


def run_classification(data, path):
    test = data["test"]
    episodes, episode = np.unique(data["episodes"][test], return_inverse=True)
    raw, labels = data["x"][test], data["y"][test]
    saved = {}
    rollout_policies = {}
    for model in MODELS:
        per_method = {method: [] for method in METHODS}
        matrices = {method: [] for method in METHODS}
        for seed in study.SEEDS:
            policies = fit_policies(data, model, seed)
            if seed == ROLLOUT_TRAIN_SEED:
                rollout_policies[model] = policies
            for method, policy in policies.items():
                scores = np.concatenate([policy.scores(raw[i:i + 2048])
                                         for i in range(0, len(raw), 2048)])
                grouped = study.episode_confusions(labels, scores.argmax(1), episode)
                matrix = grouped.sum(0)
                reflected = policy.scores(reflect(raw[:2048]))
                disagreement = np.mean(reflected.argmax(1) != ACTION_REFLECTION[scores[:2048].argmax(1)])
                per_method[method].append({
                    "seed": seed, "scale": policy.scale, "ridge": policy.ridge,
                    "validation_macro_f1": policy.validation_f1,
                    "macro_f1": float(study.macro_f1(matrix)),
                    "recall": (matrix.diagonal() / matrix.sum(1)).tolist(),
                    "mirror_action_disagreement": float(disagreement),
                    "confusion": matrix.tolist(),
                })
                matrices[method].append(grouped)
                print(f"{model:7s} {seed:2d} {method:18s} {study.macro_f1(matrix):.2%}", flush=True)
        saved[model] = {
            "runs": per_method,
            "paired_vs_baseline_95": {
                method: study.paired_interval(np.asarray(matrices[method]), np.asarray(matrices["baseline"]))
                for method in METHODS[1:]
            },
        }
    return {
        "data_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "train_rows": TRAIN_SIZE, "validation_rows": len(study.validation_rows(data)),
        "test_rows": len(test), "test_episodes": len(episodes),
        "seeds": study.SEEDS, "scales": study.SCALES, "ridges": study.RIDGES, "models": saved,
    }, rollout_policies


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/prepared.npz"))
    parser.add_argument("--out", type=Path, default=Path("results/kernel_reflection.json"))
    parser.add_argument("--rollouts", action="store_true", help="Also run paired LunarLander-v3 flights")
    parser.add_argument("--video", type=Path, help="Render a selected paired rollout to MP4 (implies --rollouts)")
    parser.add_argument("--ffmpeg", default="ffmpeg", help="Encoder path for --video")
    args = parser.parse_args()
    data, _ = study.load_data(args.data)
    result, policies = run_classification(data, args.data)
    if args.rollouts or args.video:
        from .reflection_flight import flight_study

        result["rollouts"] = flight_study(policies, ROLLOUT_TRAIN_SEED)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    if args.video:
        from .reflection_video import render_video

        render_video(result["rollouts"], args.video, args.ffmpeg)


if __name__ == "__main__":
    main()
