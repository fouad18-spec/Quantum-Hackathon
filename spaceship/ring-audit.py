"""Compare probe layouts using the original Umbra Run debris cases.

Run from the repository root: python spaceship/ring-audit.py
Requires NumPy and Node.js. Use --node to select a Node executable.
"""

import argparse
from functools import lru_cache
import json
from pathlib import Path
import subprocess

import numpy as np


PRODUCT = (1,) * 8
FILM = (4, 4)


def partitions(total, minimum=1):
    if total == 0:
        yield ()
    for size in range(minimum, total + 1):
        for rest in partitions(total - size, size):
            yield (size, *rest)


@lru_cache(maxsize=None)
def layout_indices(layout):
    basis = np.arange(2 ** len(layout))
    bits = (basis[:, None] >> np.arange(len(layout))) & 1
    orders = bits @ layout
    changes = np.abs(bits[:, None, :] - bits[None, :, :])
    distance = changes @ layout
    links = changes @ (np.asarray(layout) - 1)
    return orders[:, None] - orders[None, :], distance, links


def decision_terms(front):
    phase = np.array([case["phase"] for case in front["cases"]])
    safe = np.array([case["safe"] for case in front["cases"]], dtype=float)
    difference = safe[:, 0] - safe[:, 1]
    orders = np.arange(-8, 9)
    moments = difference @ np.exp(1j * np.outer(phase, orders)) / len(safe)
    return {
        "moments": moments,
        "starboard": float(safe[:, 1].mean()),
        "open_loop": float(safe.mean(axis=0).max()),
        "oracle": float(safe.max(axis=1).mean()),
    }


def positive_spectrum(matrix):
    return float(np.maximum(np.linalg.eigvalsh(matrix), 0).sum())


def optimal_readout(terms, layout, visibility, link_visibility=1.0):
    """Exact binary measurement for this fixed balanced preparation."""
    order, distance, links = layout_indices(layout)
    # Coherences decay once for every physical interaction on which the
    # two components differ.
    matrix = (terms["moments"][8 + order] * visibility ** distance
              * link_visibility ** links / len(order))
    return terms["starboard"] + positive_spectrum(matrix)


def ideal_product_score(terms, populations):
    """Compress a pure product state to nine excitation-number amplitudes."""
    weights = np.array([1.0])
    for p in populations:
        weights = np.convolve(weights, [1 - p, p])
    orders = np.arange(9)
    kernel = terms["moments"][8 + orders[:, None] - orders[None, :]]
    amplitude = np.sqrt(weights)
    return terms["starboard"] + positive_spectrum(kernel * np.outer(amplitude, amplitude))


def optimize_ideal_product(terms, seed=71):
    """Numerically tune all eight product populations at ideal visibility."""
    rng = np.random.default_rng(seed)
    best = np.full(8, 0.5)
    best_score = ideal_product_score(terms, best)
    for start in [best, *rng.uniform(0.08, 0.92, size=(4, 8))]:
        current = start.copy()
        current_score = ideal_product_score(terms, current)
        for step in (0.20, 0.08, 0.025, 0.01):
            for _ in range(2):
                for probe in rng.permutation(len(current)):
                    candidate = current.copy()
                    before = current[probe]
                    for shift in (-step, step):
                        candidate[probe] = np.clip(before + shift, 0, 1)
                        score = ideal_product_score(terms, candidate)
                        if score > current_score + 1e-12:
                            current = candidate.copy()
                            current_score = score
        if current_score > best_score:
            best, best_score = current, current_score
    return {"score": best_score, "populations": best.tolist()}


def mission(rates):
    return float(np.prod(rates))


def layout_sweep(terms, layouts, visibility, link_visibility=1.0):
    scores = {layout: [optimal_readout(front, layout, visibility, link_visibility)
                       for front in terms] for layout in layouts}
    fixed = max(layouts, key=lambda layout: mission(scores[layout]))
    specialized = [max(layouts, key=lambda layout: scores[layout][i])
                   for i in range(len(terms))]
    return {
        "visibility": visibility,
        "link_visibility": link_visibility,
        "independent_joint": mission(scores[PRODUCT]),
        "ghz_4_4_joint": mission(scores[FILM]),
        "ghz_8_joint": mission(scores[(8,)]),
        "best_fixed_layout": fixed,
        "best_fixed_completion": mission(scores[fixed]),
        "per_front_layouts": specialized,
        "per_front_completion": mission([scores[layout][i]
                                         for i, layout in enumerate(specialized)]),
    }


def audit(fronts, visibility_values):
    terms = [decision_terms(front) for front in fronts]
    layouts = list(partitions(8))
    tuned = [optimize_ideal_product(front) for front in terms]
    return {
        "layout_count": len(layouts),
        "open_loop": mission([front["open_loop"] for front in terms]),
        "oracle": mission([front["oracle"] for front in terms]),
        "tuned_product_ideal": mission([front["score"] for front in tuned]),
        "tuned_product_fronts": tuned,
        "rows": [layout_sweep(terms, layouts, visibility) for visibility in visibility_values],
        "link_sensitivity": [layout_sweep(terms, layouts, visibility, link_visibility)
                             for visibility in (0.8, 0.9, 1.0)
                             for link_visibility in (0.9, 0.95, 0.98, 1.0)],
    }


def read_fronts(node):
    source = Path(__file__).with_name("ring-run.js")
    return json.loads(subprocess.check_output([node, str(source), "--cases"], text=True))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--node", default="node")
    parser.add_argument("--json", action="store_true", help="Print the full audit as JSON")
    args = parser.parse_args()
    result = audit(read_fronts(args.node), [0.0, *[i / 100 for i in range(70, 101, 2)]])
    if args.json:
        print(json.dumps(result, indent=2))
        return
    print(f"No sensing: {result['open_loop']:.2%}   Perfect map: {result['oracle']:.2%}")
    print(f"Tuned ideal product + joint readout: {result['tuned_product_ideal']:.2%}")
    print("Visibility   Independent       4+4         8       Best fixed layout")
    for row in result["rows"]:
        layout = "+".join(map(str, row["best_fixed_layout"]))
        print(f"{row['visibility']:>9.0%}   {row['independent_joint']:>11.2%}   "
              f"{row['ghz_4_4_joint']:>8.2%}  {row['ghz_8_joint']:>8.2%}   "
              f"{row['best_fixed_completion']:>7.2%}  ({layout})")
    print("\nAdditional coherence retained per preparation link")
    print("Visibility   Per link   Independent       4+4   Best fixed layout")
    for row in result["link_sensitivity"]:
        layout = "+".join(map(str, row["best_fixed_layout"]))
        print(f"{row['visibility']:>9.0%}  {row['link_visibility']:>9.0%}   "
              f"{row['independent_joint']:>11.2%}   {row['ghz_4_4_joint']:>8.2%}  "
              f"{row['best_fixed_completion']:>7.2%}  ({layout})")


if __name__ == "__main__":
    main()
