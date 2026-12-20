"""One-command inference demo on new photos.

    python src/predict.py photo.jpg [more.jpg ...]
    python src/predict.py photo.jpg --arch resnet18 --condition real_0 --seed 5114

Defaults: the locked main architecture (ViT-Tiny) with its best synthetic mix (sdxl_50).
The score is compared with the threshold that gives 5% false alarms on intact validation photos.
Weights: run `python src/download_weights.py` once if the .pt files are missing.
"""
import argparse
import json
from pathlib import Path

import pretrained
from arch_experiment import predict_image
from classifier import ROOT, SEEDS

RUN = ROOT / "results" / "02_pretrained_226f0e299637"  # Run tied to the frozen test commit 1e46a16.


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("images", nargs="+", type=Path)
    parser.add_argument("--arch", choices=pretrained.ARCHS)
    parser.add_argument("--condition", choices=("real_0", "sdxl_50", "sdxl_75", "classical_50"))
    parser.add_argument("--seed", type=int, default=SEEDS[0], choices=SEEDS)
    args = parser.parse_args()
    pretrained.RUNS = RUN
    selection = json.loads((RUN / "locked_validation_selection.json").read_text(encoding="utf-8"))
    arch = args.arch or selection["main_arch"]
    condition = args.condition or selection["archs"][arch]["best_synthetic"]
    weights = RUN / arch / f"{condition}_{args.seed}.pt"
    if not weights.exists():
        raise SystemExit(f"Missing {weights.relative_to(ROOT)}. Run: python src/download_weights.py")
    for image in args.images:
        result = predict_image(image, arch, condition, args.seed)
        print(f"{image.name}: {result['prediction']}  score={result['score']:.4f}  threshold={result['threshold']:.4f}  "
              f"({result['arch']}, {result['condition']}, seed {result['seed']})")


if __name__ == "__main__":
    main()
