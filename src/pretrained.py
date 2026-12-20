"""Fine-tune ImageNet-pretrained backbones on the fixed parcel splits.

The data, seeds, threshold rule and per-class sampling match classifier.py.
Only the network, the input size and the optimizer settings differ.
"""
import os

# Deterministic cuBLAS needs this before the first CUDA call.
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

from functools import lru_cache
from hashlib import sha256
from pathlib import Path
import csv
import json
import platform
import time

import numpy as np
from PIL import Image, ImageOps
import timm
import torch
from torch import nn
import torchvision
from torchvision import models

from classifier import (
    DATA, DEVICE, ROOT, SEEDS, TYPES, Example, image_rgb, images_digest, metrics,
    real_data, refuse_to_overwrite, seed_everything, validation_threshold, write_csv,
)

ARCHS = ("resnet18", "efficientnet_b0", "vit_tiny")
VIT_NAME = "vit_tiny_patch16_224.augreg_in21k_ft_in1k"
STEPS = 300
BATCH_PER_CLASS = 8
EVAL_EVERY = 25  # Learning-curve resolution in steps.
IMAGE_SIZE = 224
LR_BACKBONE = 1e-4
LR_HEAD = 1e-3
WEIGHT_DECAY = 0.01
PAD_RGB = (124, 116, 104)  # ImageNet mean colour, used for letterbox borders.
IMAGENET = ((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))
NORM = {"resnet18": IMAGENET, "efficientnet_b0": IMAGENET, "vit_tiny": ((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))}
RUNS = ROOT / "results" / "dev"  # Draft folder; arch_experiment.configure() selects the real one.


def build(arch, pretrained=True):
    """Return the network with a single-logit head and the head module."""
    if arch == "resnet18":
        model = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None)
        model.fc = nn.Linear(model.fc.in_features, 1)
        head = model.fc
    elif arch == "efficientnet_b0":
        model = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.IMAGENET1K_V1 if pretrained else None)
        model.classifier[1] = nn.Linear(model.classifier[1].in_features, 1)
        head = model.classifier
    elif arch == "vit_tiny":
        model = timm.create_model(VIT_NAME, pretrained=pretrained, num_classes=1)
        expected = tuple(model.pretrained_cfg["mean"]), tuple(model.pretrained_cfg["std"])
        if expected != NORM["vit_tiny"]:
            raise ValueError(f"Unexpected ViT normalization {expected}")
        head = model.head
    else:
        raise ValueError(f"Unknown architecture {arch}")
    return model, head


def split_parameters(model, head):
    head_ids = {id(p) for p in head.parameters()}
    backbone = [p for p in model.parameters() if id(p) not in head_ids]
    return backbone, list(head.parameters())


@lru_cache(maxsize=None)
def initial_weights_sha256(arch):
    """Digest of the downloaded backbone weights. The new head is excluded."""
    model, head = build(arch, pretrained=True)
    head_ids = {id(p) for p in head.parameters()}
    head_names = {name for name, p in model.named_parameters() if id(p) in head_ids}
    digest = sha256()
    for name, value in sorted(model.state_dict().items()):
        if name not in head_names:
            digest.update(name.encode())
            digest.update(value.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def count_parameters(arch):
    model, _ = build(arch, pretrained=False)
    return sum(p.numel() for p in model.parameters())


def letterbox(image, size=IMAGE_SIZE):
    """Fit the whole photo into a square without changing its aspect ratio."""
    image = ImageOps.contain(image, (size, size), Image.Resampling.BILINEAR)
    canvas = Image.new("RGB", (size, size), PAD_RGB)
    canvas.paste(image, ((size - image.width) // 2, (size - image.height) // 2))
    return canvas


def tensor_image(path):
    image = letterbox(image_rgb(path))
    return torch.from_numpy(np.asarray(image).copy()).permute(2, 0, 1)


def encode(records):
    return torch.stack([tensor_image(r.path) for r in records])


def normalized(batch, arch):
    mean, std = (torch.tensor(v, device=DEVICE).view(1, 3, 1, 1) for v in NORM[arch])
    return (batch.to(DEVICE, dtype=torch.float32) / 255 - mean) / std


@torch.inference_mode()
def scores(model, values, arch):
    model.eval()
    return torch.cat([model(normalized(x, arch)).squeeze(1).sigmoid().cpu() for x in values.split(32)]).numpy()


def load_model(arch, weights_path):
    model, _ = build(arch, pretrained=False)
    model.load_state_dict(torch.load(weights_path, map_location="cpu", weights_only=True))
    return model.to(DEVICE)


def config_record():
    samples = real_data()
    return {
        "python": platform.python_version(), "torch": torch.__version__, "torchvision": torchvision.__version__,
        "timm": timm.__version__, "numpy": np.__version__, "device": str(DEVICE),
        "gpu": torch.cuda.get_device_name(0) if DEVICE.type == "cuda" else "",
        "cuda": torch.version.cuda, "seeds": SEEDS, "steps": STEPS, "batch_size": 2 * BATCH_PER_CLASS,
        "image_size": IMAGE_SIZE, "resize": "letterbox", "optimizer": "AdamW",
        "lr_backbone": LR_BACKBONE, "lr_head": LR_HEAD, "weight_decay": WEIGHT_DECAY,
        "loss": "BCEWithLogitsLoss", "vit_name": VIT_NAME, "eval_every": EVAL_EVERY,
        "weights": {"resnet18": "torchvision ResNet18_Weights.IMAGENET1K_V1",
                    "efficientnet_b0": "torchvision EfficientNet_B0_Weights.IMAGENET1K_V1",
                    "vit_tiny": f"timm {VIT_NAME}"},
        "manifest_sha256": sha256((DATA / "manifest.csv").read_bytes()).hexdigest(),
        "train_and_val_images_sha256": images_digest(samples["train"] + samples["val"]),
    }


def add_to_log(row):
    path = RUNS / "experiment_log.csv"
    with path.open("a", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(row))
        if handle.tell() == 0:
            writer.writeheader()
        writer.writerow(row)


@torch.inference_mode()
def validation_point(model, values, rows, arch):
    """Val loss and recall at the 5% false-alarm threshold. Diagnostic only: steps stay fixed."""
    model.eval()
    logits = torch.cat([model(normalized(x, arch)).squeeze(1).cpu() for x in values.split(32)])
    model.train()
    target = torch.tensor([float(r.label) for r in rows])
    loss = nn.functional.binary_cross_entropy_with_logits(logits, target).item()
    probability = logits.sigmoid().numpy()
    recall = metrics(rows, probability, validation_threshold(rows, probability))["recall"]
    return loss, recall


def train(arch, negatives, positives, seed, val_values=None, val_rows=None):
    """Fixed-step fine-tuning. With val data, also returns a learning curve.

    Validation passes run in eval mode without gradients. They do not update weights,
    BatchNorm statistics or any random generator, so the trained model is the same with or without them.
    """
    seed_everything(seed)
    torch.use_deterministic_algorithms(True, warn_only=True)
    model, head = build(arch, pretrained=True)
    model = model.to(DEVICE)
    backbone, head_params = split_parameters(model, head)
    optimizer = torch.optim.AdamW(
        [{"params": backbone, "lr": LR_BACKBONE}, {"params": head_params, "lr": LR_HEAD}],
        weight_decay=WEIGHT_DECAY,
    )
    criterion = nn.BCEWithLogitsLoss()
    # Separate generators: for one seed the intact batches are identical in every condition.
    sampler_n = torch.Generator().manual_seed(seed)
    sampler_p = torch.Generator().manual_seed(seed + 100000)
    target = torch.cat((torch.zeros(BATCH_PER_CLASS), torch.ones(BATCH_PER_CLASS))).to(DEVICE)
    losses, curve = [], []
    model.train()

    def checkpoint(step):
        if val_values is not None:
            val_loss, val_recall = validation_point(model, val_values, val_rows, arch)
            curve.append(dict(step=step, train_loss=round(float(np.mean(losses[-EVAL_EVERY:])), 5) if losses else "",
                              val_loss=round(val_loss, 5), val_recall=round(val_recall, 5)))

    checkpoint(0)
    for step in range(1, STEPS + 1):
        a = torch.randint(len(negatives), (BATCH_PER_CLASS,), generator=sampler_n)
        b = torch.randint(len(positives), (BATCH_PER_CLASS,), generator=sampler_p)
        batch = torch.cat((negatives[a], positives[b]))
        optimizer.zero_grad(set_to_none=True)
        loss = criterion(model(normalized(batch, arch)).squeeze(1), target)
        loss.backward()
        optimizer.step()
        losses.append(loss.item())
        if step % EVAL_EVERY == 0 or step == STEPS:
            checkpoint(step)
    return model, losses, curve


def run_condition(arch, name, extra=(), seed_list=SEEDS):
    """Train one condition for every seed and save validation predictions, weights and metrics."""
    samples = real_data()
    train_rows, val = samples["train"], samples["val"]
    intact = [r for r in train_rows if not r.label]
    damaged = [r for r in train_rows if r.label]
    extra = list(extra)
    assert all(x.label == 1 for x in extra)
    folder = RUNS / arch
    folder.mkdir(parents=True, exist_ok=True)
    config = config_record()
    signature = sha256(json.dumps({
        "arch": arch, "config": config, "init": initial_weights_sha256(arch), "extra": images_digest(extra),
        "code": sha256(Path(__file__).read_bytes()).hexdigest(),
    }, sort_keys=True).encode()).hexdigest()
    refuse_to_overwrite(folder, name, seed_list, signature)
    (RUNS / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    negatives = encode(intact)
    positives = encode(damaged + extra)
    validation = encode(val)
    results = []
    for seed in seed_list:
        prefix = folder / f"{name}_{seed}"
        metric_path = prefix.with_suffix(".json")
        if metric_path.exists() and prefix.with_suffix(".pt").exists():
            cached = json.loads(metric_path.read_text(encoding="utf-8"))
            if cached.get("signature") == signature:
                results.append(cached)
                print(f"Cached {arch} {name}, seed {seed}: recall={cached['recall']:.3f}", flush=True)
                continue
        start = time.perf_counter()
        log = dict(arch=arch, condition=name, seed=seed, steps=STEPS, n_intact=len(intact),
                   n_real_damage=len(damaged), n_extra_damage=len(extra))
        try:
            model, losses, curve = train(arch, negatives, positives, seed, validation, val)
            pred = scores(model, validation, arch)
            cutoff = validation_threshold(val, pred)
            torch.save(model.state_dict(), prefix.with_suffix(".pt"))
            write_csv(folder / f"{name}_{seed}_curve.csv", curve)
            write_csv(folder / f"{name}_{seed}_loss.csv", [dict(step=i, train_loss=f"{v:.6g}") for i, v in enumerate(losses, 1)])
            report = dict(**log, **metrics(val, pred, cutoff), signature=signature,
                          final_loss=round(float(np.mean(losses[-20:])), 5),
                          weights_sha256=sha256(prefix.with_suffix(".pt").read_bytes()).hexdigest(),
                          seconds=round(time.perf_counter() - start, 2))
            write_csv(prefix.with_suffix(".csv"), [
                dict(file=x.path.relative_to(DATA).as_posix(), label=x.label, defect_type=x.defect,
                     group_id=x.group, score=f"{p:.9g}", threshold=cutoff, predicted=int(p > cutoff))
                for x, p in zip(val, pred)
            ])
            metric_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
            results.append(report)
            add_to_log(dict(**log, status="ok", recall=round(report["recall"], 4),
                            final_loss=report["final_loss"], seconds=report["seconds"], error=""))
            print(f"{arch} {name}, seed {seed}: recall={report['recall']:.3f}, "
                  f"FPR={report['false_alarm']:.3f}, loss={report['final_loss']:.3f}, {report['seconds']} s", flush=True)
        except Exception as error:
            add_to_log(dict(**log, status="failed", recall="", final_loss="",
                            seconds=round(time.perf_counter() - start, 2), error=repr(error)))
            raise
    return results
