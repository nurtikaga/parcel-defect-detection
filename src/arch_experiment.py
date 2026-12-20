"""Pretrained backbones: fixed plan on validation, one locked evaluation on the personal test.

Plan for every architecture in pretrained.ARCHS, three seeds each:
  real_0   100 intact + 50 real damaged
  sdxl_50  + 50 SDXL defects  (50% of the damaged class)
  sdxl_75  + 150 SDXL defects (75% of the damaged class)
  classical_N  + N classical augmentations, N = size of the better SDXL mix on validation
"""
from datetime import datetime, timezone
from hashlib import sha256
from pathlib import Path
import json

import numpy as np

import pretrained
from pretrained import ARCHS, encode, load_model, run_condition, scores
from classifier import DATA, ROOT, SEEDS, Example, images_digest, metrics, read_csv, real_data, summary, write_csv
from check_test_manifest import check as check_manifest
from controls import classical
from experiment import paired_box_ci
from review_data import examples

MIXES = {"sdxl_50": 50, "sdxl_75": 150}
TEST_ROOT = DATA / "test"
RULES = {
    "threshold": "per seed: the 6th highest score among 100 intact validation photos; damaged if score is strictly above",
    "best_synthetic": "per architecture: higher mean validation recall of sdxl_50 and sdxl_75; ties favor sdxl_50",
    "classical_control": "same number of added images as the chosen SDXL mix, same steps",
    "main_arch": "highest mean validation recall of the real_0 baseline; ties follow the order in ARCHS",
    "main_comparison": "best SDXL mix minus real_0 on the main architecture, paired bootstrap over damaged test boxes",
}
PUBLIC_TEST_COMMIT = None


def configure(commit_url, runs_dir=None):
    """Send all training output to a folder tied to the public commit of the frozen test set.

    The reported run is results/02_pretrained_226f0e299637. Pass runs_dir to retrain into another folder.
    """
    global PUBLIC_TEST_COMMIT
    commit_url = str(commit_url).strip()
    if not commit_url.startswith("https://") or "/commit/" not in commit_url:
        raise ValueError("Set the public GitHub commit URL that contains the frozen test_manifest.csv.")
    PUBLIC_TEST_COMMIT = commit_url
    tag = sha256(commit_url.encode()).hexdigest()[:12]
    pretrained.RUNS = Path(runs_dir).resolve() if runs_dir else ROOT / "results" / f"02_pretrained_{tag}"
    pretrained.RUNS.mkdir(parents=True, exist_ok=True)
    return pretrained.RUNS


def mean_recall(runs):
    return float(np.mean([r["recall"] for r in runs]))


def run_architecture(arch):
    results = {"real_0": run_condition(arch, "real_0")}
    for name, count in MIXES.items():
        results[name] = run_condition(arch, name, examples(count))
    # max() keeps the first of equal values, so a tie selects sdxl_50.
    winner = max(MIXES, key=lambda name: mean_recall(results[name]))
    control = f"classical_{MIXES[winner]}"
    results[control] = run_condition(arch, control, classical(MIXES[winner]))
    return results, winner, control


def run_all(archs=ARCHS):
    runs = pretrained.RUNS
    runs.mkdir(parents=True, exist_ok=True)
    selection = {"public_test_commit": PUBLIC_TEST_COMMIT,
                 "locked_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                 "rules": RULES, "seeds": list(SEEDS), "steps": pretrained.STEPS, "archs": {}}
    table, all_results = [], {}
    for arch in archs:
        results, winner, control = run_architecture(arch)
        all_results[arch] = results
        table += [dict(arch=arch, **row) for row in summary(results)]
        selection["archs"][arch] = {
            "best_synthetic": winner, "classical_control": control,
            "val_recall_mean": {name: round(mean_recall(r), 6) for name, r in results.items()},
            "thresholds": {name: {str(r["seed"]): r["threshold"] for r in values} for name, values in results.items()},
        }
    selection["main_arch"] = max(archs, key=lambda a: selection["archs"][a]["val_recall_mean"]["real_0"])
    write_csv(runs / "validation_summary.csv", table)
    (runs / "locked_validation_selection.json").write_text(json.dumps(selection, indent=2), encoding="utf-8")
    plot_curves({arch: list(results) for arch, results in all_results.items()})
    return all_results, selection


def plot_curves(conditions_by_arch, path=None):
    """Learning curves: mean over seeds, band = min..max. Diagnostic only, the step count is fixed."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    runs = pretrained.RUNS
    colors = {"real_0": "#1f4e79", "sdxl_50": "#2e8b57", "sdxl_75": "#d98c1f"}
    fig, axes = plt.subplots(len(conditions_by_arch), 3, figsize=(15, 3.6 * len(conditions_by_arch)), squeeze=False)
    panels = (("train_loss", "train loss (mean of last 25 steps)"), ("val_loss", "val loss"),
              ("val_recall", "val recall at 5% FPR"))
    for row, (arch, names) in enumerate(conditions_by_arch.items()):
        for name in names:
            curves = [read_csv(runs / arch / f"{name}_{seed}_curve.csv") for seed in SEEDS]
            steps = [int(r["step"]) for r in curves[0]]
            for col, (key, title) in enumerate(panels):
                first = 1 if key == "train_loss" else 0  # No train loss before the first step.
                values = np.array([[float(r[key]) for r in c[first:]] for c in curves])
                ax = axes[row][col]
                color = colors.get(name, "#8b1e3f")
                ax.plot(steps[first:], values.mean(axis=0), color=color, label=name)
                ax.fill_between(steps[first:], values.min(axis=0), values.max(axis=0), color=color, alpha=.15)
                ax.set_title(f"{arch} · {title}", fontsize=10)
                ax.set_xlabel("step")
                ax.grid(alpha=.3)
        axes[row][0].legend(fontsize=8)
    fig.suptitle(f"Learning curves · mean over seeds {', '.join(map(str, SEEDS))}, band = min–max", fontsize=12)
    fig.tight_layout()
    path = path or runs / "learning_curves.png"
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def load_test(manifest):
    manifest = Path(manifest)
    problems, rows = check_manifest(manifest)
    if problems:
        raise ValueError(f"{len(problems)} problems in {manifest.name}; run src/check_test_manifest.py. First: {problems[0]}")
    test = [Example(TEST_ROOT / r["file"], int(r["label"] == "damaged"), r["defect_type"], r["box_id"]) for r in rows]
    known = {sha256(x.path.read_bytes()).digest() for split in real_data().values() for x in split}
    found = {sha256(x.path.read_bytes()).digest() for x in test}
    if len(found) < len(test) or known & found:
        raise ValueError("Exact duplicates inside the test set or shared with train/val.")
    return test


def evaluate_test(manifest, public_test_commit):
    """Apply the frozen models and validation thresholds to the personal test set. Runs once."""
    runs = pretrained.RUNS
    destination = runs / "test"
    if destination.exists():
        raise FileExistsError(f"{destination} already exists. The test set is evaluated once.")
    selection = json.loads((runs / "locked_validation_selection.json").read_text(encoding="utf-8"))
    if not public_test_commit or selection.get("public_test_commit") != str(public_test_commit).strip():
        raise ValueError("These models were not trained in the run configured for this public test commit.")
    test = load_test(manifest)
    values = encode(test)
    damaged_boxes = [x.group for x in test if x.label]
    predictions, table, evidence = [], [], {}
    for arch, info in selection["archs"].items():
        per_condition, hits = {}, {}
        for name, cutoffs in info["thresholds"].items():
            per_condition[name], hits[name] = [], []
            for seed in SEEDS:
                cutoff = cutoffs[str(seed)]
                model = load_model(arch, runs / arch / f"{name}_{seed}.pt")
                pred = scores(model, values, arch)
                saved = json.loads((runs / arch / f"{name}_{seed}.json").read_text(encoding="utf-8"))
                per_condition[name].append(dict(**metrics(test, pred, cutoff), seed=seed,
                                                **{k: saved[k] for k in ("n_intact", "n_real_damage", "n_extra_damage", "steps")}))
                hits[name].append([float(p) > cutoff for x, p in zip(test, pred) if x.label])
                predictions += [dict(arch=arch, condition=name, seed=seed, file=x.path.relative_to(TEST_ROOT).as_posix(),
                                     box_id=x.group, label=x.label, defect_type=x.defect, score=f"{p:.9g}",
                                     threshold=cutoff, predicted=int(p > cutoff))
                                for x, p in zip(test, pred)]
        table += [dict(arch=arch, **row) for row in summary(per_condition)]
        best, control = info["best_synthetic"], info["classical_control"]
        evidence[arch] = {
            f"{best} - real_0": paired_box_ci(damaged_boxes, hits["real_0"], hits[best]),
            f"{best} - {control}": paired_box_ci(damaged_boxes, hits[control], hits[best]),
        }
    destination.mkdir()
    write_csv(destination / "predictions.csv", predictions)
    write_csv(destination / "summary.csv", table)
    main = selection["main_arch"]
    result = {
        "main_arch": main,
        "main_comparison": f"{selection['archs'][main]['best_synthetic']} - real_0",
        "main_result": evidence[main][f"{selection['archs'][main]['best_synthetic']} - real_0"],
        "all": evidence,
        "public_test_commit": public_test_commit,
        "test_manifest_sha256": sha256(Path(manifest).read_bytes()).hexdigest(),
        "test_images_sha256": images_digest(test),
        "num_photos": len(test), "num_damaged_photos": len(damaged_boxes),
        "num_damaged_boxes": len(set(damaged_boxes)),
    }
    (destination / "paired_bootstrap.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


def predict_image(path, arch=None, condition=None, seed=SEEDS[0]):
    """One-image demo with a saved model and its frozen validation threshold."""
    selection = json.loads((pretrained.RUNS / "locked_validation_selection.json").read_text(encoding="utf-8"))
    arch = arch or selection["main_arch"]
    condition = condition or selection["archs"][arch]["best_synthetic"]
    threshold = selection["archs"][arch]["thresholds"][condition][str(seed)]
    model = load_model(arch, pretrained.RUNS / arch / f"{condition}_{seed}.pt")
    score = float(scores(model, encode([Example(Path(path), 0)]), arch)[0])
    return dict(arch=arch, condition=condition, seed=seed, score=round(score, 4), threshold=round(threshold, 4),
                prediction="damaged" if score > threshold else "intact")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--commit", required=True, help="public commit URL with the frozen test_manifest.csv")
    parser.add_argument("--test", type=Path, help="evaluate the frozen models on this manifest (once)")
    parser.add_argument("--runs", type=Path, help="output folder for a retraining run (default: the reported run)")
    args = parser.parse_args()
    configure(args.commit, args.runs)
    if args.test:
        print(json.dumps(evaluate_test(args.test, args.commit), indent=2))
    else:
        _, locked = run_all()
        print(json.dumps({a: {k: v for k, v in i.items() if k != "thresholds"} for a, i in locked["archs"].items()}, indent=2))
        print("Main architecture:", locked["main_arch"])
