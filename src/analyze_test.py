"""Reproduce the reported test numbers from the saved predictions only (no models needed).

    python src/analyze_test.py

1. Recall and FPR per architecture and condition, mean ± SD over three seeds (= test/summary.csv).
2. FPR split into the 11 fully intact boxes and the undamaged sides of the 17 damaged boxes.
3. The paired box bootstrap of the main comparison (= test/paired_bootstrap.json).
Writes test/fpr_by_box_group.csv.
"""
from collections import defaultdict
import json
from pathlib import Path
from statistics import mean, stdev

from classifier import ROOT, SEEDS, read_csv, write_csv
from experiment import paired_box_ci

TEST = ROOT / "results" / "02_pretrained_226f0e299637" / "test"


def main():
    rows = read_csv(TEST / "predictions.csv")
    damaged_boxes = {r["box_id"] for r in rows if r["label"] == "1"}
    runs = defaultdict(list)
    for r in rows:
        runs[(r["arch"], r["condition"], int(r["seed"]))].append(r)

    def rate(items):
        return sum(int(r["predicted"]) for r in items) / len(items)

    table = []
    print(f"{'arch':16}{'condition':14}{'recall':>16}{'FPR all':>10}{'FPR intact boxes':>18}{'FPR undamaged sides':>21}")
    for arch, condition in dict.fromkeys((a, c) for a, c, _ in runs):
        recall, fpr, fpr_box, fpr_side = [], [], [], []
        for seed in SEEDS:
            items = runs[(arch, condition, seed)]
            intact = [r for r in items if r["label"] == "0"]
            recall.append(rate([r for r in items if r["label"] == "1"]))
            fpr.append(rate(intact))
            fpr_box.append(rate([r for r in intact if r["box_id"] not in damaged_boxes]))
            fpr_side.append(rate([r for r in intact if r["box_id"] in damaged_boxes]))
        n_box = sum(1 for r in runs[(arch, condition, SEEDS[0])] if r["label"] == "0" and r["box_id"] not in damaged_boxes)
        n_side = sum(1 for r in runs[(arch, condition, SEEDS[0])] if r["label"] == "0" and r["box_id"] in damaged_boxes)
        table.append(dict(arch=arch, condition=condition, recall_mean=round(mean(recall), 6), recall_sd=round(stdev(recall), 6),
                          fpr_all=round(mean(fpr), 6), fpr_intact_boxes=round(mean(fpr_box), 6), n_intact_box_photos=n_box,
                          fpr_undamaged_sides=round(mean(fpr_side), 6), n_undamaged_side_photos=n_side))
        print(f"{arch:16}{condition:14}{100 * mean(recall):9.1f} ± {100 * stdev(recall):4.1f}{100 * mean(fpr):9.1f}%"
              f"{100 * mean(fpr_box):17.1f}%{100 * mean(fpr_side):20.1f}%")
    write_csv(TEST / "fpr_by_box_group.csv", table)

    saved = json.loads((TEST / "paired_bootstrap.json").read_text(encoding="utf-8"))
    arch = saved["main_arch"]
    best = saved["main_comparison"].split(" - ")[0]
    hits = {}
    for condition in ("real_0", best):
        hits[condition] = [[r["predicted"] == "1" for r in runs[(arch, condition, seed)] if r["label"] == "1"] for seed in SEEDS]
    boxes = [r["box_id"] for r in runs[(arch, "real_0", SEEDS[0])] if r["label"] == "1"]
    again = paired_box_ci(boxes, hits["real_0"], hits[best])
    print(f"\nMain comparison {arch} {best} - real_0 from predictions.csv: "
          f"{100 * again['paired_delta_recall']:+.1f} pp, 95% CI [{100 * again['ci_95'][0]:+.1f}, {100 * again['ci_95'][1]:+.1f}] "
          f"over {again['num_damage_box_groups']} damaged boxes")
    print("Matches paired_bootstrap.json:", again == saved["main_result"])


if __name__ == "__main__":
    main()
