"""Download conditioning, curation and VACE models from Hugging Face on the target host."""

from __future__ import annotations
import argparse
import json
from pathlib import Path
from huggingface_hub import HfApi, snapshot_download
from . import hf_auth

SOURCES = {
    "wan": (
        "Wan-AI/Wan2.1-VACE-1.3B-diffusers",
        "ec4d2cb062b548996b179d493fdd05340de702a1",
        [
            "model_index.json",
            "scheduler/*",
            "text_encoder/*.json",
            "text_encoder/*.safetensors",
            "tokenizer/*",
            "transformer/*",
            "vae/*",
        ],
    ),
    "sd15": (
        "stablediffusionapi/realistic-vision-v51",
        "19e3643d7d963c156d01537188ec08f0b79a514a",
        [
            "model_index.json",
            "scheduler/*",
            "tokenizer/*",
            "text_encoder/*.json",
            "text_encoder/*.safetensors",
            "unet/*.json",
            "unet/*.safetensors",
            "vae/*.json",
            "vae/*.safetensors",
        ],
    ),
    "iclight": (
        "lllyasviel/ic-light",
        "9cad1878695f546a7fb9eaca14e2a89131ba5ffe",
        ["iclight_sd15_fc.safetensors"],
    ),
    "depth": (
        "depth-anything/Depth-Anything-V2-Large-hf",
        "7581137eff8d4e94f6e796d3baea0e9fa79b22d2",
        ["config.json", "preprocessor_config.json", "model.safetensors"],
    ),
}

CURATION_SOURCES = {
    "qwen38-27b": (
        "Qwen/Qwen3.8-27B",
        "1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0",
        ["*.json", "*.safetensors", "*.txt", "*.model", "*.jinja"],
    ),
    "sam31": (
        "facebook/sam3.1",
        "daa63191845a41281374e725f4c9e51c7a824460",
        ["sam3.1_multiplex.pt"],
    ),
}


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--only", nargs="+", choices=list(SOURCES))
    p.add_argument("--wan-model", choices=("1.3B", "14B"), default="1.3B")
    p.add_argument("--include-qwen", action="store_true")
    p.add_argument("--include-sam", action="store_true")
    p.add_argument(
        "--curation-only", action="store_true", help="Download only Qwen and SAM"
    )
    hf_auth.add_arguments(p)
    args = p.parse_args(argv)
    if args.curation_only and (args.only or args.wan_model != "1.3B"):
        p.error("--curation-only cannot select training models")
    token = hf_auth.resolve_token(args)
    requested = dict(CURATION_SOURCES if args.curation_only else SOURCES)
    if not args.curation_only and args.wan_model == "14B":
        requested["wan"] = (
            "Wan-AI/Wan2.1-VACE-14B-diffusers",
            "db79b90c60bbb45ceec9e41b9d5a4df934538ac4",
            SOURCES["wan"][2],
        )
    if args.include_qwen:
        requested["qwen38-27b"] = CURATION_SOURCES["qwen38-27b"]
    if args.include_sam:
        requested["sam31"] = CURATION_SOURCES["sam31"]
    dest = args.root / "models"
    dest.mkdir(parents=True, exist_ok=True)
    lock_file = dest / "model_sources.json"
    if lock_file.exists():
        sources = json.loads(lock_file.read_text())
        for name, (repo, _, _) in requested.items():
            if name not in sources or sources[name]["repo"] != repo:
                raise ValueError(
                    f"Existing model lock excludes or conflicts with {name}; use a new root"
                )
    else:
        sources = {
            k: {
                "repo": repo,
                "revision": revision or HfApi(token=token).model_info(repo).sha,
                "allow_patterns": patterns,
            }
            for k, (repo, revision, patterns) in requested.items()
        }
        from .pipeline import atomic

        atomic(lock_file, sources)
    for name in requested:
        source = sources[name]
        if args.only and name not in args.only:
            continue
        print(
            json.dumps(
                {"stage": "downloading", "model": name, "revision": source["revision"]}
            ),
            flush=True,
        )
        snapshot_download(
            repo_id=source["repo"],
            revision=source["revision"],
            token=token,
            local_dir=dest / name,
            allow_patterns=source["allow_patterns"],
            max_workers=4,
        )
        print(json.dumps({"stage": "downloaded", "model": name}), flush=True)
    print(json.dumps({"stage": "models_ready", "directory": str(dest)}), flush=True)


if __name__ == "__main__":
    main()
