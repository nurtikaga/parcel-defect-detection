"""Check test_manifest.csv before the public commit. Standard library only.

Usage: python src/check_test_manifest.py [path_to_manifest]
"""
from collections import Counter, defaultdict
from pathlib import Path
import csv
import sys

ROOT = Path(__file__).resolve().parent.parent  # Repository root; this file is in src/.
TEST = ROOT / "data" / "test"
TYPES = ("dent", "tear", "wet_stain", "crushed_corner")  # Same as classifier.TYPES.
HEADER = ["file", "label", "defect_type", "box_id"]


def check(path):
    errors = []
    text = path.read_text(encoding="utf-8-sig")
    first = text.splitlines()[0] if text else ""
    if ";" in first and "," not in first:
        return ["The file uses ';' as a separator. In Excel, save it as 'CSV UTF-8 (comma delimited)'."], None
    rows = list(csv.DictReader(text.splitlines()))
    if not rows or list(rows[0].keys()) != HEADER:
        return [f"The header must be exactly: {','.join(HEADER)}"], None

    on_disk = {p.relative_to(TEST).as_posix() for p in TEST.rglob("*") if p.is_file()}
    listed = Counter(r["file"].strip() for r in rows)
    for name, n in listed.items():
        if n > 1:
            errors.append(f"{name}: listed {n} times")
    for name in sorted(on_disk - set(listed)):
        errors.append(f"{name}: present in data/test but missing from the manifest")
    for name in sorted(set(listed) - on_disk):
        errors.append(f"{name}: listed in the manifest but missing from data/test")

    for i, r in enumerate(rows, start=2):
        name, label = r["file"].strip(), r["label"].strip()
        defect, box = r["defect_type"].strip(), r["box_id"].strip()
        where = f"line {i} ({name})"
        if label not in ("intact", "damaged"):
            errors.append(f"{where}: label must be intact or damaged, got '{label}'")
        elif name.split("/")[0] != label:
            errors.append(f"{where}: label '{label}' does not match the folder")
        if label == "damaged" and defect not in TYPES:
            errors.append(f"{where}: defect_type must be one of {', '.join(TYPES)}, got '{defect}'")
        if label == "intact" and defect:
            errors.append(f"{where}: an intact photo must have an empty defect_type")
        if not box:
            errors.append(f"{where}: box_id is empty")
        if r["file"] != name or r["box_id"] != box or r["defect_type"] != defect:
            errors.append(f"{where}: remove leading or trailing spaces")
    return errors, rows


def report(rows):
    boxes = defaultdict(set)
    photos = Counter()
    for r in rows:
        boxes[r["box_id"].strip()].add(r["label"].strip())
        photos[r["box_id"].strip()] += 1
    damaged = {b for b, labels in boxes.items() if "damaged" in labels}
    intact = {b for b, labels in boxes.items() if "intact" in labels}
    print(f"Photos: {len(rows)} · damaged {sum(r['label'] == 'damaged' for r in rows)} · intact {sum(r['label'] == 'intact' for r in rows)}")
    print(f"Physical boxes: {len(boxes)} · with damaged photos {len(damaged)} · with intact photos {len(intact)}")
    print("Damaged photos by type:", dict(Counter(r["defect_type"] for r in rows if r["label"] == "damaged")))
    both = sorted(damaged & intact)
    if both:
        print(f"Note: {len(both)} boxes have both intact and damaged photos. Describe this rule in the README: {', '.join(both)}")
    print("Most photographed boxes:", ", ".join(f"{b}={n}" for b, n in photos.most_common(5)))


if __name__ == "__main__":
    manifest = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "test_manifest.csv"
    problems, records = check(manifest)
    if problems:
        print(f"{len(problems)} problems found in {manifest.name}:")
        for line in problems[:40]:
            print(" -", line)
        if len(problems) > 40:
            print(f" ... and {len(problems) - 40} more")
        sys.exit(1)
    report(records)
    print("OK: the manifest is ready to commit.")
