"""Run the fixed experimental plan and optionally evaluate a frozen test manifest."""
from collections import defaultdict
from pathlib import Path
import json
from hashlib import sha256

import numpy as np
import torch

from classifier import (
    DATA, DEVICE, ROOT, RUNS, SEEDS, TYPES, Example, encode, images_digest, metrics, network,
    read_csv, real_data, run_condition, scores, summary, write_csv,
)
from controls import classical
from review_data import examples


def best_synthetic(results):
    eligible = ("sdxl_50", "sdxl_75")
    # Maximize mean validation recall at the calibrated threshold. Break ties with the smaller mix.
    return max(eligible,key=lambda name: np.mean([r["recall"] for r in results[name]]))


PUBLIC_TEST_COMMIT = None


def configure_formal(commit_url):
    """Use a separate run directory for training after a public test commit."""
    import classifier

    global RUNS, PUBLIC_TEST_COMMIT
    commit_url = str(commit_url).strip()
    if not commit_url.startswith("https://") or "/commit/" not in commit_url:
        raise ValueError("Set a public repository commit URL for the frozen test.")
    PUBLIC_TEST_COMMIT = commit_url
    tag = sha256(commit_url.encode()).hexdigest()[:12]
    RUNS = ROOT / "results" / f"01_small_cnn_formal_{tag}"
    RUNS.mkdir(parents=True, exist_ok=True)
    classifier.RUNS = RUNS
    return RUNS


def run_all():
    results = {"real_0":run_condition("real_0")}
    results["sdxl_50"] = run_condition("sdxl_50",examples(50))
    results["sdxl_75"] = run_condition("sdxl_75",examples(150))
    winner = best_synthetic(results)
    count = {"sdxl_50":50,"sdxl_75":150}[winner]
    control = f"classical_{count}"
    results[control] = run_condition(control,classical(count))
    write_csv(RUNS/"validation_summary.csv",summary(results))
    choice = {
        "public_test_commit":PUBLIC_TEST_COMMIT,
        "criterion":"highest mean validation recall at the calibrated threshold; ties favor 50%",
        "best_synthetic":winner, "classical_control":control, "seeds":SEEDS,
        "thresholds":{name:{str(v["seed"]):v["threshold"] for v in runs} for name,runs in results.items()},
    }
    (RUNS/"locked_validation_selection.json").write_text(json.dumps(choice,indent=2),encoding="utf-8")
    return results, choice


def paired_box_ci(box_groups, baseline_hits, synthetic_hits, repetitions=10000, seed=7611):
    """Resample damaged box IDs. Average recall differences across the three paired seeds."""
    indices = defaultdict(list)
    for i, group in enumerate(box_groups):
        indices[group].append(i)
    groups = list(indices.values())
    baseline = np.asarray(baseline_hits,dtype=float)
    synthetic = np.asarray(synthetic_hits,dtype=float)
    assert baseline.shape == synthetic.shape == (len(SEEDS),len(box_groups))
    diff_per_image = (synthetic-baseline).mean(axis=0)
    group_diff = np.asarray([diff_per_image[g].sum() for g in groups])
    group_size = np.asarray([len(g) for g in groups])
    rng = np.random.default_rng(seed)
    choices = rng.integers(len(groups),size=(repetitions,len(groups)))
    difference = group_diff[choices].sum(axis=1)/group_size[choices].sum(axis=1)
    return {
        "paired_delta_recall": float(diff_per_image.mean()),
        "ci_95": np.quantile(difference,[.025,.975]).tolist(),
        "num_damage_box_groups": len(groups),
        "replicates": repetitions,
    }


def evaluate_test(test_root, manifest, public_test_commit):
    """Evaluate once after the public pretraining commit and manual test labels are available."""
    test_root = Path(test_root).resolve()
    manifest = Path(manifest)
    if not str(public_test_commit).strip():
        raise ValueError("Supply the public commit URL for the frozen test set.")
    destination = RUNS/"test"
    if destination.exists():
        raise FileExistsError("Test output already exists. A course test is evaluated once.")
    choice = json.loads((RUNS/"locked_validation_selection.json").read_text())
    if choice.get("public_test_commit") != public_test_commit:
        raise ValueError("This model was not trained in the formal run for that public test commit.")
    rows = read_csv(manifest)
    examples = []
    for row in rows:
        file = (test_root/row["file"]).resolve()
        if not file.is_relative_to(test_root) or not file.is_file() or not row["box_id"].strip():
            raise ValueError(f"Check path and physical box ID for {row['file']}")
        label = {"intact":0,"damaged":1}[row["label"]]
        defect = row["defect_type"]
        if (label and defect not in TYPES) or (not label and defect):
            raise ValueError(f"Check manual defect type for {row['file']}")
        examples.append(Example(file,label,defect,row["box_id"]))
    if len(examples)<120 or sum(x.label for x in examples)<30 or all(x.label for x in examples):
        raise ValueError("The test must contain at least 120 photos and 30 damaged examples, with intact examples present.")
    source = real_data()
    known = {sha256(x.path.read_bytes()).digest() for split in source.values() for x in split}
    candidates = {sha256(x.path.read_bytes()).digest() for x in examples}
    if len(candidates)<len(examples) or known & candidates:
        raise ValueError("Exact duplicates detected within the test or with the source splits.")
    test_values = encode(examples)
    test_results = {}
    all_predictions = []
    hit_by_name = defaultdict(list)
    for name, cutoffs in choice["thresholds"].items():
        test_results[name] = []
        for seed in SEEDS:
            cutoff = cutoffs[str(seed)]
            model = network().to(DEVICE)
            model.load_state_dict(torch.load(RUNS/f"{name}_{seed}.pt",map_location=DEVICE,weights_only=True))
            pred = scores(model,test_values)
            row = metrics(examples,pred,cutoff)
            config = json.loads((RUNS/f"{name}_{seed}.json").read_text())
            test_results[name].append(dict(**row, **{k:config[k] for k in ("n_intact","n_real_damage","n_extra_damage","steps")}))
            hit_by_name[name].append([float(p)>cutoff for x,p in zip(examples,pred) if x.label])
            all_predictions.extend([
                dict(file=x.path.relative_to(test_root).as_posix(),box_id=x.group,label=x.label,defect_type=x.defect,
                     condition=name,seed=seed,score=float(p),threshold=cutoff,predicted=int(p>cutoff))
                for x,p in zip(examples,pred)])
    confidence = paired_box_ci([x.group for x in examples if x.label],hit_by_name["real_0"],hit_by_name[choice["best_synthetic"]])
    destination.mkdir()
    write_csv(destination/"predictions.csv",all_predictions)
    write_csv(destination/"summary.csv",summary(test_results))
    evidence = dict(**confidence, public_test_commit=public_test_commit, test_digest=images_digest(examples),
                    comparison=choice["best_synthetic"]+" - real_0")
    (destination/"paired_bootstrap.json").write_text(json.dumps(evidence,indent=2),encoding="utf-8")
    return evidence


def predict_image(path, condition="real_0", seed=SEEDS[0]):
    model = network().to(DEVICE)
    model.load_state_dict(torch.load(RUNS/f"{condition}_{seed}.pt",map_location=DEVICE,weights_only=True))
    threshold = json.loads((RUNS/f"{condition}_{seed}.json").read_text())["threshold"]
    score = float(scores(model,encode([Example(Path(path),0)]))[0])
    return dict(score=score,threshold=threshold,prediction="damaged" if score>threshold else "intact")


if __name__ == "__main__":
    _, selection = run_all()
    print(json.dumps(selection,ensure_ascii=False,indent=2),flush=True)

