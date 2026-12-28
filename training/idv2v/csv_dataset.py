"""Portable CSV index with verified videos, immutable masks and source-group splits."""

from __future__ import annotations
import argparse
import csv
import hashlib
import json
from pathlib import Path

FIELDS = [
    "clip",
    "source_id",
    "split",
    "video",
    "caption",
    "annotation_dir",
    "video_sha256",
    "source_frames",
    "origin",
    "semantic_verified",
    "record_json",
]


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def splits(rows):
    sources = sorted(
        {r["source_id"] for r in rows},
        key=lambda x: hashlib.sha256(("idv2v-42-" + x).encode()).digest(),
    )
    validation = set(sources[: max(1, round(len(sources) * 0.1))])
    return {
        r["clip"]: ("validation" if r["source_id"] in validation else "train")
        for r in rows
    }


def verify(row):
    if digest(row["video"]) != row["video_sha256"]:
        raise ValueError("Video hash differs: " + row["clip"])
    folder = Path(row["annotation_dir"])
    for key, name in (
        ("qwen_sha256", "qwen.json"),
        ("qc_sha256", "qc.json"),
        ("sam_status_sha256", "sam-status.json"),
    ):
        if row.get(key) and digest(folder / name) != row[key]:
            raise ValueError("Annotation evidence hash differs: " + row["clip"])
    bundles = [
        {"file": str(p.relative_to(folder)), "sha256": digest(p)}
        for p in sorted(folder.glob("sam/shot-*/concept-*.json"))
    ]
    if not bundles or len(bundles) != row["mask_bundle_count"]:
        raise ValueError("Incomplete annotations: " + row["clip"])
    if (
        row.get("mask_bundle_hashes") is not None
        and row["mask_bundle_hashes"] != bundles
    ):
        raise ValueError("Mask hashes differ: " + row["clip"])
    return {**row, "mask_bundle_hashes": bundles}


def write_csv(path, rows):
    assignment = splits(rows)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".csv.tmp")
    with temp.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS)
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {
                    **{
                        k: row.get(k, "")
                        for k in FIELDS
                        if k not in ("record_json", "split")
                    },
                    "split": assignment[row["clip"]],
                    "semantic_verified": str(
                        row.get("semantic_verified", False)
                    ).lower(),
                    "record_json": json.dumps(row, ensure_ascii=False, sort_keys=True),
                }
            )
    temp.replace(path)


def read_csv(path):
    # Existing object-mask hash inventories can exceed the default 128 KiB field limit.
    csv.field_size_limit(max(csv.field_size_limit(), 16 * 1024 * 1024))
    with Path(path).open(newline="", encoding="utf-8") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames != FIELDS:
            raise ValueError("Unexpected dataset CSV columns")
        records = list(reader)
    rows = [json.loads(r["record_json"]) for r in records]
    if len({r["clip"] for r in rows}) != len(rows):
        raise ValueError("Duplicate clip ids in CSV")
    assignment = splits(rows)
    for record, row in zip(records, rows):
        expected = {
            k: str(row.get(k, ""))
            for k in FIELDS
            if k not in ("record_json", "split", "semantic_verified")
        }
        expected.update(
            split=assignment[row["clip"]],
            semantic_verified=str(row.get("semantic_verified", False)).lower(),
        )
        if any(record[k] != v for k, v in expected.items()):
            raise ValueError(
                "CSV columns disagree with their frozen record: " + row["clip"]
            )
    return rows


def load_rows(root):
    root = Path(root)
    manifest = json.loads((root / "dataset_manifest.json").read_text())
    path = root / "dataset.csv"
    if not path.exists():
        return manifest["included"]
    rows = read_csv(path)
    if rows != manifest["included"]:
        raise ValueError("CSV differs from the frozen manifest")
    return rows


def merge(manifests, root):
    rows = []
    seen = {}
    clips = set()
    for manifest in manifests:
        data = json.loads(Path(manifest).read_text())
        for original in data["included"]:
            row = verify(original)
            if row["video_sha256"] in seen:
                if row["source_id"] != seen[row["video_sha256"]]:
                    raise ValueError("Identical video has conflicting source ids")
                continue
            if row["clip"] in clips:
                raise ValueError("Different videos use the same clip id")
            seen[row["video_sha256"]] = row["source_id"]
            clips.add(row["clip"])
            row.setdefault("origin", "newly_curated")
            rows.append(row)
    if not rows:
        raise ValueError("No verified input rows")
    rows.sort(key=lambda x: x["clip"])
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    manifest = {
        "schema_version": 1,
        "included": rows,
        "included_count": len(rows),
        "quality_scope": "Automated structural QA; semantic review remains pending",
        "input_manifests": [{"path": str(p), "sha256": digest(p)} for p in manifests],
    }
    path = root / "dataset_manifest.json"
    if path.exists() and json.loads(path.read_text()) != manifest:
        raise ValueError("Merged dataset changed; use a new output root")
    if not path.exists():
        temp = path.with_suffix(".json.tmp")
        temp.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")
        temp.replace(path)
    write_csv(root / "dataset.csv", rows)
    assert load_rows(root) == rows
    return {
        "rows": len(rows),
        "sources": len(set(r["source_id"] for r in rows)),
        "splits": {
            s: sum(x == s for x in splits(rows).values())
            for s in ("train", "validation")
        },
        "csv": str(root / "dataset.csv"),
        "csv_sha256": digest(root / "dataset.csv"),
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifest", type=Path, nargs="+", required=True)
    p.add_argument("--root", type=Path, required=True)
    args = p.parse_args()
    print(json.dumps(merge(args.manifest, args.root)), flush=True)


if __name__ == "__main__":
    main()
