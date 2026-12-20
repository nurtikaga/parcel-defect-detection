"""Fixed-step binary parcel classifier, data validation and evaluation."""
from collections import Counter
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
import csv
import json
import platform
import random
import statistics
import time

import numpy as np
from PIL import Image, ImageOps
import torch
from torch import nn
import torchvision

ROOT = Path(__file__).resolve().parent.parent  # Repository root; this file is in src/.
DATA = ROOT / "data"
RUNS = ROOT / "results" / "01_small_cnn"
SEEDS = (5113, 5114, 5115)
STEPS = 150
BATCH_PER_CLASS = 8
IMAGE_SIZE = 160
TYPES = ("dent", "tear", "wet_stain", "crushed_corner")
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
RUNS.mkdir(exist_ok=True)
torch.set_num_threads(4)


@dataclass(frozen=True)
class Example:
    path: Path
    label: int
    defect: str = ""
    group: str = ""


def write_csv(path, rows):
    if not rows:
        raise ValueError(f"No rows for {path}")
    with path.open("w", encoding="utf-8", newline="") as log:
        writer = csv.DictWriter(log, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as source:
        return list(csv.DictReader(source))


def image_rgb(path):
    with Image.open(path) as image:
        return ImageOps.exif_transpose(image).convert("RGB")


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def real_data():
    rows = read_csv(DATA / "manifest.csv")
    samples = {"train": [], "val": []}
    for row in rows:
        path = DATA / row["file"]
        label = {"intact": 0, "damaged": 1}[row["label"]]
        samples[row["split"]].append(Example(path, label, row["defect_type"], row["group_id"]))
    assert not ({x.group for x in samples["train"]} & {x.group for x in samples["val"]})
    assert len({sha256(x.path.read_bytes()).digest() for split in samples.values() for x in split}) == 300
    for split, records in samples.items():
        assert Counter(x.label for x in records) == {0: 100, 1: 50}, split
        assert set(x.defect for x in records if x.label) == set(TYPES), split
    return samples


def config_record():
    return {
        "python": platform.python_version(), "torch": torch.__version__, "torchvision": torchvision.__version__,
        "numpy": np.__version__, "device": str(DEVICE),
        "gpu": torch.cuda.get_device_name(0) if DEVICE.type == "cuda" else "",
        "cuda": torch.version.cuda, "seeds": SEEDS, "steps": STEPS, "batch_size": 2 * BATCH_PER_CLASS,
        "image_size": IMAGE_SIZE, "optimizer": "AdamW", "learning_rate": .001, "weight_decay": .005,
        "manifest_sha256": sha256((DATA / "manifest.csv").read_bytes()).hexdigest(),
        "train_and_val_images_sha256": images_digest(real_data()["train"] + real_data()["val"]),
    }


def images_digest(rows):
    digest = sha256()
    for row in rows:
        digest.update(sha256(row.path.read_bytes()).digest())
    return digest.hexdigest()


def network():
    layers = []
    in_channels = 3
    for out_channels in (24, 48, 72, 96):
        layers += [
            nn.Conv2d(in_channels, out_channels, 3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(out_channels), nn.SiLU(),
            nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels), nn.SiLU(),
        ]
        in_channels = out_channels
    return nn.Sequential(*layers, nn.AdaptiveAvgPool2d((2, 2)), nn.Flatten(), nn.Dropout(.15), nn.Linear(384, 1))


def tensor_image(path):
    image = image_rgb(path).resize((IMAGE_SIZE, IMAGE_SIZE), Image.Resampling.BILINEAR)
    return torch.from_numpy(np.asarray(image).copy()).permute(2, 0, 1)


def encode(records):
    return torch.stack([tensor_image(r.path) for r in records])


def normalized(tensor):
    return tensor.to(DEVICE, dtype=torch.float32).div_(127.5).sub_(1)


@torch.inference_mode()
def scores(model, values):
    model.eval()
    return torch.cat([model(normalized(x)).squeeze(1).sigmoid().cpu() for x in values.split(32)]).numpy()


def validation_threshold(records, predictions):
    intact = sorted((float(p) for row, p in zip(records, predictions) if not row.label), reverse=True)
    allowed = int(.05 * len(intact))
    return intact[allowed]  # Predict damaged strictly above this threshold.


def metrics(records, predictions, threshold):
    y = np.asarray([r.label for r in records], dtype=bool)
    positive = np.asarray(predictions) > threshold
    tp = int((positive & y).sum())
    fp = int((positive & ~y).sum())
    result = {
        "threshold": float(threshold),
        "recall": tp / int(y.sum()),
        "false_alarm": fp / int((~y).sum()),
        "precision": tp / max(1, tp + fp),
        "f1": 2 * tp / max(1, int(y.sum()) + int(positive.sum())),
    }
    for name in TYPES:
        idx = [i for i, row in enumerate(records) if row.defect == name]
        result[f"recall_{name}"] = float(positive[idx].mean()) if idx else None
        result[f"n_{name}"] = len(idx)
    return result


def add_to_log(row):
    path = RUNS / "experiment_log.csv"
    with path.open("a", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(row))
        if handle.tell() == 0:
            writer.writeheader()
        writer.writerow(row)


def refuse_to_overwrite(folder, name, seed_list, signature):
    """Saved runs are evidence. Reuse them only with an identical signature; never retrain over them."""
    stale = [seed for seed in seed_list if (folder / f"{name}_{seed}.json").exists()
             and json.loads((folder / f"{name}_{seed}.json").read_text(encoding="utf-8")).get("signature") != signature]
    if stale:
        raise RuntimeError(
            f"{folder.name}/{name} seeds {stale}: the saved runs have a different signature (code, config, data or "
            "initial weights changed). They are kept unchanged. Train into a new folder to reproduce them.")


def run_condition(name, extra=(), seed_list=SEEDS):
    samples = real_data()
    train, val = samples["train"], samples["val"]
    intact = [r for r in train if not r.label]
    damaged = [r for r in train if r.label]
    extra = list(extra)
    assert all(x.label == 1 for x in extra)
    config = config_record()
    signature_data = {"config": config, "extra": images_digest(extra), "code": sha256(Path(__file__).read_bytes()).hexdigest()}
    signature = sha256(json.dumps(signature_data, sort_keys=True).encode()).hexdigest()
    refuse_to_overwrite(RUNS, name, seed_list, signature)
    (RUNS / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    negatives = encode(intact)
    positives = encode(damaged + extra)
    validation = encode(val)
    result = []
    for seed in seed_list:
        prefix = RUNS / f"{name}_{seed}"
        metric_path = prefix.with_suffix(".json")
        if metric_path.exists():
            cached = json.loads(metric_path.read_text())
            if cached.get("signature") == signature and prefix.with_suffix(".pt").exists():
                result.append(cached)
                print(f"Cached {name}, seed {seed}: recall={cached['recall']:.3f}", flush=True)
                continue
        start = time.perf_counter()
        log = dict(condition=name, seed=seed, steps=STEPS, n_intact=len(intact),
                   n_real_damage=len(damaged), n_extra_damage=len(extra))
        try:
            seed_everything(seed)
            model = network().to(DEVICE, memory_format=torch.channels_last)
            opt = torch.optim.AdamW(model.parameters(), lr=.001, weight_decay=.005)
            criterion = nn.BCEWithLogitsLoss()
            sampler_n = torch.Generator().manual_seed(seed)
            sampler_p = torch.Generator().manual_seed(seed + 100000)
            model.train()
            target = torch.cat((torch.zeros(BATCH_PER_CLASS), torch.ones(BATCH_PER_CLASS))).to(DEVICE)
            for step in range(STEPS):
                a = torch.randint(len(negatives), (BATCH_PER_CLASS,), generator=sampler_n)
                b = torch.randint(len(positives), (BATCH_PER_CLASS,), generator=sampler_p)
                batch = torch.cat((negatives[a], positives[b]))
                opt.zero_grad(set_to_none=True)
                prediction = model(normalized(batch).contiguous(memory_format=torch.channels_last)).squeeze(1)
                loss = criterion(prediction, target)
                loss.backward()
                opt.step()
            pred = scores(model, validation)
            cutoff = validation_threshold(val, pred)
            report = dict(**log, **metrics(val, pred, cutoff), signature=signature,
                          seconds=round(time.perf_counter()-start, 2))
            write_csv(prefix.with_suffix(".csv"), [
                dict(file=x.path.relative_to(DATA).as_posix(), label=x.label, defect_type=x.defect,
                     group_id=x.group, score=f"{p:.9g}", threshold=cutoff, predicted=int(p > cutoff))
                for x, p in zip(val, pred)
            ])
            torch.save(model.state_dict(), prefix.with_suffix(".pt"))
            metric_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
            result.append(report)
            add_to_log(dict(**log, status="ok", seconds=report["seconds"], error=""))
            print(f"{name}, seed {seed}: recall={report['recall']:.3f}, FPR={report['false_alarm']:.3f}, {report['seconds']} s", flush=True)
        except Exception as error:
            add_to_log(dict(**log, status="failed", seconds=round(time.perf_counter()-start, 2), error=repr(error)))
            raise
    return result


def summary(results):
    output = []
    columns = ("recall", "false_alarm", "precision", "f1", *(f"recall_{t}" for t in TYPES))
    for condition, values in results.items():
        row = dict(condition=condition, seeds=len(values), n_intact=values[0]["n_intact"],
                   n_real_damage=values[0]["n_real_damage"], n_extra_damage=values[0]["n_extra_damage"],
                   steps=values[0]["steps"])
        for k in columns:
            observed = [v[k] for v in values if v[k] is not None]
            row[f"{k}_mean"] = round(statistics.mean(observed), 6) if observed else ""
            row[f"{k}_sd"] = round(statistics.stdev(observed), 6) if len(observed)>1 else ""
        output.append(row)
    return output


if __name__ == "__main__":
    run_condition("real_0")

