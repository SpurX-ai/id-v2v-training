"""Run dataset discovery, object curation, and a configured fine-tuning backend."""

import hashlib
import importlib
import json
from pathlib import Path

from training.idv2v import pipeline

REPO = Path(__file__).resolve().parents[1]
STAGES = ("scan", "models", "prepare", "annotate", "freeze", "train")


def resolve(base, value):
    return (base / Path(value).expanduser()).resolve()


def run(config_file, action):
    cfg = json.loads(config_file.read_text())
    base = config_file.resolve().parent
    dataset = resolve(base, cfg["dataset_root"])
    assets = resolve(base, cfg["model_assets"])
    output = resolve(base, cfg["output_root"])
    if any(
        p.is_relative_to(dataset) or dataset.is_relative_to(p) for p in (output, assets)
    ):
        raise ValueError(
            "Use separate directories for raw videos, model assets and results"
        )
    if not dataset.is_dir():
        raise FileNotFoundError(dataset)
    settings = cfg["model"]
    adapter_name = settings.get("adapter") or settings["backend"]
    # The run directory is also a checkpoint key. Keep it stable across the rename.
    run_model = dict(settings)
    run_model.pop("adapter", None)
    run_model["backend"] = (
        "backends.wan" if adapter_name == "model_adapters.wan_vace" else adapter_name
    )
    devices = [str(i) for i in cfg["devices"]]
    if not devices or len(set(devices)) != len(devices):
        raise ValueError("Choose at least one distinct CUDA device")
    config = dict(
        sources=[dict(kind="directory", path=str(dataset))],
        curation_code=str(REPO / "curation"),
        curation_runtime=str(assets),
        **cfg["clips"],
    )
    entries = list(pipeline.source_entries(config["sources"][0]))
    if not entries:
        raise ValueError(f"No supported videos under {dataset}")
    signature = hashlib.sha256()
    signature.update(
        json.dumps(
            [config, run_model, cfg["training"], devices, str(assets)],
            sort_keys=True,
        ).encode()
    )
    for _, path, _, _ in entries:
        stat = path.stat()
        signature.update(
            json.dumps(
                [str(path.relative_to(dataset)), stat.st_size, stat.st_mtime_ns]
            ).encode()
        )
    root = output / signature.hexdigest()[:20]
    print(
        json.dumps(
            {"dataset": str(dataset), "videos": len(entries), "run_root": str(root)},
            ensure_ascii=False,
        ),
        flush=True,
    )
    if action == "scan":
        return
    stages = STAGES[1:] if action == "all" else (action,)
    if "models" in stages or "train" in stages:
        adapter = importlib.import_module(
            "model_adapters.wan_vace"
            if adapter_name == "backends.wan"
            else adapter_name
        )
    with pipeline.owned_root(root, config), pipeline.database(root) as db:
        for stage in stages:
            if stage == "models":
                adapter.prepare_models(assets, settings)
            elif stage == "prepare":
                pipeline.migrate(root, config, db)
                pipeline.prepare(root, config, db)
            elif stage == "annotate":
                if not pipeline.prepared_records(db):
                    raise ValueError("Prepare eligible clips before annotation")
                pipeline.annotate(root, config, devices)
            elif stage == "freeze":
                pipeline.freeze(root, config, db)
            elif stage == "train":
                if not (root / "dataset.csv").is_file():
                    raise ValueError("Freeze the curated dataset before training")
                adapter.train(root, assets, devices, settings, cfg["training"])
