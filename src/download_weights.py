"""Download the 36 fine-tuned classifiers from the GitHub release and verify every file.

    python src/download_weights.py            # download, extract, verify
    python src/download_weights.py --verify   # only check files that are already in place

Each run's JSON in results/02_pretrained_226f0e299637/<arch>/ stores weights_sha256;
every extracted .pt is checked against it.
"""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import shutil
import tempfile
import urllib.request
import zipfile

ROOT = Path(__file__).resolve().parent.parent  # Repository root; this file is in src/.
RUN = ROOT / "results" / "02_pretrained_226f0e299637"
URL = ("https://github.com/nurtikaga/parcel-defect-detection/releases/download/"
       "Trained_weights/weights_226f0e299637.zip")
ZIP_SHA256 = "360926d7a67eec90854b2aeba8092964a8f255dd3a7644f988544588fa49ae7d"


def file_sha256(path):
    digest = sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def verify():
    archs = ("resnet18", "efficientnet_b0", "vit_tiny")
    reports = sorted(p for arch in archs for p in (RUN / arch).glob("*.json"))
    bad = []
    for report in reports:
        expected = json.loads(report.read_text(encoding="utf-8"))["weights_sha256"]
        weights = report.with_suffix(".pt")
        if not weights.exists() or file_sha256(weights) != expected:
            bad.append(weights.relative_to(RUN).as_posix())
    print(f"{len(reports) - len(bad)}/{len(reports)} weight files present and verified.")
    for name in bad:
        print(" missing or changed:", name)
    return not bad


def download():
    with tempfile.TemporaryDirectory() as folder:
        archive = Path(folder) / "weights.zip"
        print("Downloading", URL)
        with urllib.request.urlopen(URL) as response, archive.open("wb") as out:
            shutil.copyfileobj(response, out, 1 << 20)
        if file_sha256(archive) != ZIP_SHA256:
            raise SystemExit("The archive checksum does not match ZIP_SHA256.")
        with zipfile.ZipFile(archive) as bundle:
            for member in bundle.namelist():
                target = (RUN / member).resolve()
                if RUN.resolve() not in target.parents or not member.endswith(".pt"):
                    raise SystemExit(f"Unexpected entry in archive: {member}")
            bundle.extractall(RUN)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    if not args.verify:
        download()
    raise SystemExit(0 if verify() else 1)
