"""기본적으로 메인 Wan을 고정하고 별도 VACE DiT 제어부만 학습합니다."""

from __future__ import annotations
from training.h100.training_memory_runtime import (
    event,
    initialize_input_group,
    input_ready_barrier,
)
import argparse
from contextlib import nullcontext
from datetime import timedelta
import json
import math
import os
from pathlib import Path
import random
import signal
import time
import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import Dataset, DataLoader, DistributedSampler
from torch.utils.tensorboard import SummaryWriter
from .data import atomic_json, sha256
from .scheduling import accumulation_plan, epoch_steps
from .multicontrol import MultiControlWan
from .preview import fixed_input, preview
from .csv_dataset import load_rows

STOP = False
CONTROL_MODULES = ("vace_patch_embedding", "vace_blocks")


def configure_trainable_parameters(model, *, freeze_backbone=True):
    """Keep gradients through the main DiT while excluding its weights from training."""
    model.requires_grad_(not freeze_backbone)
    if freeze_backbone:
        for name in CONTROL_MODULES:
            module = getattr(model, name, None)
            if module is None:
                raise ValueError("Missing separate VACE DiT module: " + name)
            module.requires_grad_(True)
            module.float()
    trainable = [p for p in model.parameters() if p.requires_grad]
    if not trainable:
        raise ValueError("No trainable parameters")
    if freeze_backbone:
        for name, p in model.named_parameters():
            control = name.startswith(tuple(prefix + "." for prefix in CONTROL_MODULES))
            if p.requires_grad != control:
                raise ValueError("Unexpected parameter training scope: " + name)
    return trainable


def enforce_cached_epoch(dataset, val_dataset, *, distributed=False):
    """After epoch one, missing cache inputs are errors, never generation requests."""
    if distributed:
        input_ready_barrier(phase="evaluation_or_epoch_boundary")
    dataset.require_cached()
    val_dataset.require_cached(indices=range(min(4, len(val_dataset))))
    dataset.cache_only = val_dataset.cache_only = True
    dataset.release_builder()


# 완료된 캐시 window를 PyTorch Dataset으로 노출합니다.
class CachedWindows(Dataset):
    def __init__(self, paths):
        self.paths = paths

    def __len__(self):
        return len(self.paths)

    # latent/조건 텐서와 프롬프트 임베딩을 읽고 원본 경로도 함께 반환합니다.
    def __getitem__(self, index):
        path = self.paths[index]
        sample = torch.load(path, map_location="cpu", weights_only=True)
        prompt = torch.load(
            path.parent / "prompt.pt", map_location="cpu", weights_only=True
        )
        return sample, prompt, str(path)


# batch_size=1의 collate 결과에서 샘플 하나를 꺼냅니다.
def one(batch):
    return batch[0]


# 완료 마커를 기준으로 생성이 끝난 학습/검증 window 경로를 수집합니다.
def cache_paths(cache, smoke):
    train, val = [], []
    completed = list(cache.glob("*/*/completed.json"))
    for record in completed:
        info = json.loads(record.read_text())
        out = val if info["split"] == "validation" else train
        out.extend(
            record.parent / f"window-{start:06d}.pt" for start in info["window_starts"]
        )
    if smoke and not train:
        train = val[:]
    if not train:
        raise ValueError("No completed training windows")
    return sorted(train), sorted(val), completed


# 인자 검증, 데이터/모델 준비, 학습, 저장과 종료 검증을 관리하는 진입점입니다.
def main():
    global STOP
    # CLI 인자는 실행할 때 덮어쓸 수 있고, 생략하면 아래 기본 설정을 사용합니다.
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--cache", type=Path)
    p.add_argument(
        "--online-cache",
        action="store_true",
        help="Generate missing windows during training",
    )
    p.add_argument("--long-edge", type=int, default=512)
    p.add_argument("--frames", type=int, default=81)
    p.add_argument("--relit-steps", type=int, default=25)
    p.add_argument("--object-batch", type=int, default=8)
    p.add_argument("--run")
    p.add_argument("--max-steps", type=int, default=2000)
    p.add_argument(
        "--epochs",
        type=int,
        help="Train this many complete epochs; overrides --max-steps",
    )
    p.add_argument(
        "--cache-only-after-first-epoch",
        action="store_true",
        help="Require complete train/evaluation caches after epoch one; reject later misses",
    )
    p.add_argument("--accumulation", type=int, default=2)
    p.add_argument("--lr", type=float, default=1e-5)
    p.add_argument("--warmup", type=int, default=100)
    p.add_argument("--checkpoint-every", type=int, default=100)
    p.add_argument("--validate-every", type=int, default=50)
    p.add_argument("--preview-every", type=int, default=200)
    p.add_argument("--preview-steps", type=int, default=16)
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--train-scope", choices=("joint", "controls"), default="controls")
    p.add_argument(
        "--freeze-backbone",
        action="store_true",
        help="Freeze the main Wan weights and train only the separate VACE DiT controls",
    )
    p.add_argument("--weight-dtype", choices=("float32", "bfloat16"), default="float32")
    p.add_argument("--optimizer", choices=("adamw", "adafactor"), default="adamw")
    p.add_argument("--control-fusion", choices=("mean", "sum"), default="mean")
    p.add_argument("--h100-offload", action="store_true")
    args = p.parse_args()
    os.environ["IDV2V_RUN_ROOT"] = str(args.root.resolve())
    os.environ["IDV2V_H100_OFFLOAD"] = "1" if args.h100_offload else "0"
    if args.h100_offload:
        from training.h100 import training_memory_runtime as h100

        h100.install()
    if args.freeze_backbone and args.train_scope != "controls":
        p.error("--freeze-backbone requires --train-scope controls")
    # The default and explicit controls scope both freeze the main model.
    args.freeze_backbone = args.train_scope == "controls"
    # 0 이하 간격은 저장/평가 로직에서 유효하지 않으므로 미리 거부합니다.
    if (
        min(
            args.max_steps,
            args.accumulation,
            args.checkpoint_every,
            args.validate_every,
            args.preview_every,
            args.preview_steps,
        )
        < 1
    ):
        p.error("Step counts and accumulation must be positive")
    # 사전 생성 캐시와 온라인 캐시는 입력 방식이므로 정확히 하나만 선택합니다.
    if bool(args.cache) == args.online_cache:
        p.error("Choose --cache or --online-cache")
    if args.epochs is not None and args.epochs < 1:
        p.error("--epochs must be positive")
    if args.cache_only_after_first_epoch and not args.online_cache:
        p.error("--cache-only-after-first-epoch requires --online-cache")
    args.run = args.run or ("objects-512-online" if args.online_cache else "objects-v1")
    # torchrun이 설정하는 전역/로컬 rank와 전체 프로세스 수입니다.
    rank = int(os.environ.get("RANK", 0))
    world = int(os.environ.get("WORLD_SIZE", 1))
    local = int(os.environ.get("LOCAL_RANK", 0))
    torch.cuda.set_device(local)
    torch.set_num_threads(8)
    if world > 1:
        # Rank 0이 전체 해상도 미리보기 추론/인코딩을 하는 동안 다른 rank는 동기화 지점에서 기다립니다.
        dist.init_process_group("nccl", timeout=timedelta(minutes=30))
        initialize_input_group()
    seed = 42 + rank
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    # 종료 신호는 즉시 끊지 않고 다음 안전 지점에서 멈추도록 표시합니다.
    def stopping(signum, frame):
        global STOP
        STOP = True

    signal.signal(signal.SIGINT, stopping)
    signal.signal(signal.SIGTERM, stopping)
    # 온라인 캐시는 누락 window를 학습 중 생성하고, 오프라인은 기존 설정을 읽습니다.
    if args.online_cache:
        from .online import OnlineWindows, open_online_cache

        args.cache, cache_config = open_online_cache(
            args.root, args.long_edge, args.frames, args.relit_steps, args.object_batch
        )
    else:
        cache_config = json.loads((args.cache / "config.json").read_text())
    manifest = args.root / "dataset_manifest.json"
    # A present CSV is the authoritative row input and must match the frozen manifest.
    load_rows(args.root)
    csv_path = args.root / "dataset.csv"
    csv_hash = sha256(csv_path) if csv_path.exists() else None
    # 캐시가 현재 데이터셋 manifest에 대응하는지 해시로 확인합니다.
    if cache_config["manifest_sha256"] != sha256(manifest):
        raise ValueError("Cached controls belong to a different dataset manifest")
    if not args.smoke and cache_config["max_source_frames"] is not None:
        raise ValueError("Full training cannot use a truncated smoke cache")
    # 모드에 맞춰 학습/검증 dataset과 경로를 준비합니다.
    val_dataset = None
    if args.online_cache:
        dataset = OnlineWindows(
            args.root,
            args.cache,
            cache_config,
            device=f"cuda:{local}",
            smoke=args.smoke,
        )
        val_dataset = OnlineWindows(
            args.root,
            args.cache,
            cache_config,
            split="validation",
            device=f"cuda:{local}",
            runtime=dataset.runtime,
        )
        train_paths, val_paths = dataset.paths, val_dataset.paths
        if not train_paths:
            raise ValueError("No training windows in the frozen manifest")
    else:
        train_paths, val_paths, records = cache_paths(args.cache, args.smoke)
        if not args.smoke:
            selected = {r["clip"] for r in json.loads(manifest.read_text())["included"]}
            actual = {json.loads(record.read_text())["clip"] for record in records}
            if actual != selected:
                raise ValueError(
                    "Cached clip ids do not equal the frozen manifest selection"
                )
        dataset = CachedWindows(train_paths)
    # 각 rank에 서로 다른 인덱스를 배정하고 epoch마다 seed 기반으로 셔플합니다.
    sampler = DistributedSampler(
        dataset, num_replicas=world, rank=rank, shuffle=True, seed=42
    )
    loader = DataLoader(
        dataset, batch_size=1, sampler=sampler, num_workers=0, collate_fn=one
    )
    if len(loader) < args.accumulation:
        raise ValueError(
            "Not enough per-rank windows for one complete accumulation; use accumulation=1 for smoke"
        )
    if args.epochs is not None:
        args.max_steps = args.epochs * epoch_steps(len(loader), args.accumulation)
    # 사전학습 transformer를 불러오고 기대한 Wan2.1 VACE 구성인지 검사합니다.
    models = args.root / "models"
    model = MultiControlWan.from_pretrained(
        models / "wan",
        subfolder="transformer",
        torch_dtype=getattr(torch, args.weight_dtype),
        local_files_only=True,
    ).to(local)
    if (
        model.config.in_channels != 16
        or model.config.num_layers not in (30, 40)
        or model.config.vace_in_channels != 96
    ):
        raise ValueError("Expected a Wan2.1 VACE 1.3B or 14B transformer")
    if args.control_fusion != "mean":
        model.register_to_config(control_fusion=args.control_fusion)
    trainable = configure_trainable_parameters(
        model, freeze_backbone=args.freeze_backbone
    )
    print(
        json.dumps(
            {
                "stage": "model_ready",
                "layers": model.config.num_layers,
                "train_scope": args.train_scope,
                "backbone_frozen": args.freeze_backbone,
                "trainable_module_prefixes": list(CONTROL_MODULES)
                if args.freeze_backbone
                else ["all"],
                "trainable_parameters": sum(p.numel() for p in trainable),
                "total_parameters": sum(p.numel() for p in model.parameters()),
                "weight_dtype": args.weight_dtype,
                "control_fusion": args.control_fusion,
            }
        ),
        flush=True,
    )
    # activation을 재계산해 메모리를 절약하면서 모델 전체를 학습 모드로 둡니다.
    model.enable_gradient_checkpointing()
    model.train()
    # AdamW를 사용하며 학습률은 optimizer 업데이트 직전에 스케줄로 갱신합니다.
    optimizer = (
        torch.optim.AdamW(
            trainable, lr=args.lr, betas=(0.9, 0.999), weight_decay=0.01, eps=1e-8
        )
        if args.optimizer == "adamw"
        else torch.optim.Adafactor(trainable, lr=args.lr)
    )
    run = args.root / "runs" / args.run
    run.mkdir(parents=True, exist_ok=True)
    # 모든 평가 시점에 같은 입력을 사용해 preview 결과를 비교합니다.
    preview_path = preview_config = None
    if not args.smoke and not args.online_cache:
        if rank == 0:
            preview_path, preview_config = fixed_input(
                val_paths, manifest, run, args.preview_steps
            )
        if world > 1:
            input_ready_barrier(phase="evaluation_or_epoch_boundary")
            preview_config = json.loads((run / "preview-input.json").read_text())
            preview_path = Path(preview_config["window"])
    # 재개용 체크포인트에는 모델, optimizer와 epoch 내부 진행 위치를 함께 저장합니다.
    latest = run / "latest.pt"
    step = epoch = offset = 0
    # 이전 실행이 있으면 가중치/optimizer와 step, epoch, offset을 복원합니다.
    if latest.exists():
        saved = torch.load(latest, map_location="cpu", weights_only=True)
        if saved["cache"] != str(args.cache):
            raise ValueError("Checkpoint cache differs from current controls")
        if (
            saved.get("world_size", world) != world
            or saved.get("accumulation", args.accumulation) != args.accumulation
        ):
            raise ValueError(
                "Resume requires the same GPU count and accumulation; use a new run for a new layout"
            )
        for key, current in (
            ("train_scope", args.train_scope),
            ("control_fusion", args.control_fusion),
            ("weight_dtype", args.weight_dtype),
            ("optimizer_kind", args.optimizer),
            ("csv_sha256", csv_hash),
        ):
            if (
                saved.get(
                    key,
                    {
                        "train_scope": "joint",
                        "control_fusion": "mean",
                        "weight_dtype": "float32",
                        "optimizer_kind": "adamw",
                        "csv_sha256": None,
                    }[key],
                )
                != current
            ):
                raise ValueError("Resume configuration changed: " + key)
        if args.train_scope == "controls":
            expected = {name for name, p in model.named_parameters() if p.requires_grad}
            if set(saved["model"]) != expected:
                raise ValueError(
                    "Control checkpoint parameters differ from the base model"
                )
            model.load_state_dict(saved["model"], strict=False)
        else:
            model.load_state_dict(saved["model"], strict=True)
        optimizer.load_state_dict(saved["optimizer"])
        step = saved["step"]
        epoch = saved["epoch"]
        offset = saved["offset"]
        del saved
    if args.cache_only_after_first_epoch and epoch >= 1:
        enforce_cached_epoch(dataset, val_dataset, distributed=world > 1)
    # 다중 GPU는 DDP로 gradient를 동기화하고 단일 GPU는 원 모델을 사용합니다.
    parallel = (
        DistributedDataParallel(model, device_ids=[local], gradient_as_bucket_view=True)
        if world > 1
        else model
    )
    frozen_versions = {
        name: p._version for name, p in model.named_parameters() if not p.requires_grad
    }
    if args.h100_offload:
        if not args.freeze_backbone:
            raise ValueError("H100 offload needs a frozen backbone")
        from training.h100.frozen_block_streaming import install_frozen_block_streaming
        from training.h100 import cooperative_cache

        install_frozen_block_streaming(model, count=16, event=event)
        if args.online_cache and not args.smoke and epoch == 0 and world > 1:
            cooperative_cache.bootstrap(
                dataset, offset, h100.INPUT_GROUP, h100.place_builder, event
            )
    writer = (
        SummaryWriter(
            str(args.root / "tensorboard" / args.run), purge_step=step, flush_secs=10
        )
        if rank == 0
        else None
    )
    # 실행 설정, 데이터 크기, manifest 해시와 모델 정보를 기록해 재현을 돕습니다.
    config = {
        **vars(args),
        "root": str(args.root),
        "cache": str(args.cache),
        "world_size": world,
        "effective_batch_size": world * args.accumulation,
        "train_windows": len(train_paths),
        "validation_windows": len(val_paths),
        "manifest_sha256": sha256(args.root / "dataset_manifest.json"),
        "joint_dit_vace": args.train_scope == "joint",
        "backbone_frozen": args.freeze_backbone,
        "trainable_module_prefixes": list(CONTROL_MODULES)
        if args.freeze_backbone
        else ["all"],
        "cache_policy": "online_first_epoch_then_cache_only"
        if args.cache_only_after_first_epoch
        else "online"
        if args.online_cache
        else "offline",
        "parameter_count": sum(x.numel() for x in model.parameters()),
        "trainable_parameter_count": sum(x.numel() for x in trainable),
        "csv_sha256": csv_hash,
        "hyperparameters_are_paper_reported": False,
        "fixed_preview": preview_config,
        "distributed_timeout_minutes": 30,
        "input_ready_timeout_hours": 6,
        "input_readiness_backend": "gloo",
        "checkpoint_first_steps": 3,
        "first_epoch_checkpoint_max_interval_seconds": 1800,
        "cooperative_cache_prefetch": args.h100_offload,
        "exact_input_relight_reuse": args.h100_offload,
        "frozen_backbone_streamed_blocks": 16 if args.h100_offload else 0,
        "checkpoint_first_update_after_resume": True,
    }
    if rank == 0:
        atomic_json(run / "config.json", config)
        writer.add_text("training/config", json.dumps(config, default=str, indent=2))

    # rank 0만 저장합니다. latest는 임시 파일 작성 후 교체해 부분 저장을 피합니다.
    def checkpoint():
        if rank != 0:
            return
        tmp = latest.with_suffix(".tmp")
        state = (
            model.state_dict()
            if args.train_scope == "joint"
            else {
                name: p.detach()
                for name, p in model.named_parameters()
                if p.requires_grad
            }
        )
        if any(
            p._version != frozen_versions[name]
            for name, p in model.named_parameters()
            if name in frozen_versions
        ):
            raise RuntimeError("Frozen backbone parameters changed")
        torch.save(
            {
                "model": state,
                "optimizer": optimizer.state_dict(),
                "step": step,
                "train_scope": args.train_scope,
                "freeze_backbone": args.freeze_backbone,
                "control_fusion": args.control_fusion,
                "weight_dtype": args.weight_dtype,
                "optimizer_kind": args.optimizer,
                "csv_sha256": csv_hash,
                "epoch": epoch,
                "offset": offset,
                "cache": str(args.cache),
                "world_size": world,
                "accumulation": args.accumulation,
            },
            tmp,
        )
        tmp.replace(latest)
        # 주기적으로 추론용 모델을 내보내고 optimizer 복구 상태는 latest.pt에 보관합니다.
        if step % args.checkpoint_every == 0 or step == args.max_steps or args.smoke:
            if args.train_scope == "joint":
                model.save_pretrained(
                    run / f"model-step-{step:06d}", safe_serialization=True
                )
            else:
                from safetensors.torch import save_file

                adapter = run / f"controls-step-{step:06d}.safetensors"
                temp_adapter = adapter.with_suffix(".tmp")
                save_file(
                    {k: v.contiguous() for k, v in state.items()}, str(temp_adapter)
                )
                temp_adapter.replace(adapter)
                atomic_json(
                    run / "control-adapter.json",
                    {
                        "base": str(models / "wan"),
                        "model_sources_sha256": sha256(models / "model_sources.json"),
                        "control_fusion": args.control_fusion,
                        "step": step,
                        "backbone_frozen": True,
                        "adapter": str(adapter),
                    },
                )

    optimizer.zero_grad(set_to_none=True)
    losses = []
    start = time.monotonic()
    step_tick = start
    compute_ranges = []
    first_steps = []
    last_checkpoint_at = time.monotonic()
    first_optimizer_checkpoint_after_resume = step > 0
    # step은 미니배치 수가 아니라 optimizer 업데이트 횟수입니다.
    while step < args.max_steps:
        sampler.set_epoch(epoch)
        # 재개 시 이미 처리한 인덱스는 데이터 로드나 누락 조건 생성 전에 건너뜁니다.
        # 재개 시 처리한 인덱스는 다시 읽거나 온라인 생성하지 않도록 건너뜁니다.
        remaining = list(sampler)[offset:]
        epoch_loader = DataLoader(
            dataset, batch_size=1, sampler=remaining, num_workers=0, collate_fn=one
        )
        processed = 0
        for batch_index, (sample, prompt, path) in enumerate(
            epoch_loader, start=offset
        ):
            input_ready_barrier(
                phase="training_inputs",
                epoch=epoch + 1,
                batch_index=batch_index,
                clip=sample["clip"],
            )
            tick = time.monotonic()
            compute_begin = torch.cuda.Event(enable_timing=True)
            compute_end = torch.cuda.Event(enable_timing=True)
            compute_begin.record()
            # clean은 목표 latent, controls는 VACE 조건, embed는 텍스트 임베딩입니다.
            clean = sample["target"].to(local)
            controls = [c.to(local) for c in sample["controls"]]
            # 10% 확률로 빈 텍스트 조건을 골라 무조건 생성 경로도 학습합니다.
            embed = (prompt["empty"] if random.random() < 0.1 else prompt["prompt"]).to(
                local
            )
            # clean과 noise 사이 임의 지점에서 속도장을 예측하는 flow matching 입력입니다.
            noise = torch.randn_like(clean)
            sigma = torch.sigmoid(torch.randn((clean.shape[0],), device=local))
            # sigma를 latent의 batch 외 축에 broadcast할 수 있도록 차원을 늘립니다.
            s = sigma[:, None, None, None, None]
            noisy = (1 - s) * clean + s * noise
            # accumulation 마지막 미니배치에서만 gradient 동기화와 optimizer 업데이트를 합니다.
            group_size, synchronizing = accumulation_plan(
                processed, len(remaining), args.accumulation
            )
            context = (
                parallel.no_sync() if world > 1 and not synchronizing else nullcontext()
            )
            with context, torch.autocast("cuda", dtype=torch.bfloat16):
                pred = parallel(
                    noisy, sigma * 1000, embed, control_hidden_states=controls
                ).sample
                # 목표 속도(noise-clean)에 대한 평균제곱 오차가 flow matching 학습 손실입니다.
                loss = torch.nn.functional.mse_loss(
                    pred.float(), (noise - clean).float()
                )
                scaled = loss / group_size
            if not torch.isfinite(loss):
                raise ValueError("Nonfinite flow matching loss")
            # accumulation 크기로 나눈 loss의 gradient를 누적합니다.
            scaled.backward()
            compute_end.record()
            compute_ranges.append((compute_begin, compute_end))
            losses.append(float(loss.detach()))
            processed += 1
            offset = batch_index + 1
            if not synchronizing:
                continue
            # 누적 gradient norm을 제한해 지나치게 큰 업데이트를 줄입니다.
            optimizer_begin = torch.cuda.Event(enable_timing=True)
            optimizer_end = torch.cuda.Event(enable_timing=True)
            optimizer_begin.record()
            grad = torch.nn.utils.clip_grad_norm_(trainable, 1.0)
            if not torch.isfinite(grad):
                raise ValueError("Nonfinite gradient norm")
            # warmup 중 선형 증가하고 이후 cosine 항으로 최대 step까지 감소합니다.
            warm = min(1, (step + 1) / max(1, args.warmup))
            cosine = 0.5 * (
                1
                + math.cos(
                    math.pi
                    * max(0, step - args.warmup)
                    / max(1, args.max_steps - args.warmup)
                )
            )
            lr = args.lr * warm * cosine
            for group in optimizer.param_groups:
                group["lr"] = lr
            # 누적 gradient로 가중치를 갱신한 뒤 다음 업데이트를 위해 gradient를 비웁니다.
            probe = model.vace_patch_embedding.weight
            probe_before = probe.detach().clone()
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            update_max = float((probe.detach() - probe_before).abs().max())
            del probe_before
            if not math.isfinite(update_max):
                raise ValueError("Nonfinite optimizer parameter update")
            step += 1
            # rank 내부 평균을 구하고 DDP에서는 rank 간 평균으로 로그값을 맞춥니다.
            mean = torch.tensor(sum(losses) / len(losses), device=local)
            if world > 1:
                dist.all_reduce(mean)
                mean /= world
            losses.clear()
            optimizer_end.record()
            torch.cuda.synchronize()
            backward_seconds = sum(a.elapsed_time(b) for a, b in compute_ranges) / 1000
            optimizer_seconds = optimizer_begin.elapsed_time(optimizer_end) / 1000
            event(
                "training_compute_timing",
                step=step,
                epoch=epoch + 1,
                microbatches=len(compute_ranges),
                forward_backward_seconds=backward_seconds,
                optimizer_seconds=optimizer_seconds,
                seconds=backward_seconds + optimizer_seconds,
            )
            compute_ranges.clear()
            elapsed = time.monotonic() - step_tick
            step_tick = time.monotonic()
            if rank == 0:
                stats = {
                    "stage": "training",
                    "step": step,
                    "max_steps": args.max_steps,
                    "loss": float(mean),
                    "grad_norm": float(grad),
                    "parameter_update_max": update_max,
                    "learning_rate": lr,
                    "step_seconds": elapsed,
                    "gpu_peak_gib": torch.cuda.max_memory_allocated(local) / 2**30,
                    "clip": sample["clip"],
                    "wall_seconds": time.monotonic() - start,
                    "epoch": epoch + 1,
                    "cache_generated": dataset.generated if args.online_cache else 0,
                    "cache_hits": dataset.hits if args.online_cache else 0,
                    "cache_only": dataset.cache_only if args.online_cache else True,
                    "backbone_frozen": args.freeze_backbone,
                }
                print(json.dumps(stats), flush=True)
                atomic_json(run / "status.json", {**stats, "updated_at": time.time()})
                for tag, value in stats.items():
                    if isinstance(value, (int, float)):
                        writer.add_scalar("train/" + tag, value, step)
                first_steps.append(stats)
            save_now = torch.tensor(
                int(
                    step <= 3
                    or first_optimizer_checkpoint_after_resume
                    or step % args.checkpoint_every == 0
                    or step == args.max_steps
                    or (
                        rank == 0
                        and epoch == 0
                        and time.monotonic() - last_checkpoint_at >= 1800
                    )
                ),
                device=local,
            )
            if world > 1:
                dist.broadcast(save_now, src=0)
            if bool(save_now.item()):
                checkpoint()
                input_ready_barrier(phase="checkpoint_published", step=step)
                last_checkpoint_at = time.monotonic()
                first_optimizer_checkpoint_after_resume = False
                event("recovery_checkpoint_published", step=step)
            # 고정 검증 샘플에 sigma=0.5 노이즈를 적용해 validation MSE를 기록합니다.
            if step % args.validate_every == 0 and val_paths and not args.smoke:
                if world > 1:
                    input_ready_barrier(phase="evaluation_or_epoch_boundary")
                if rank == 0:
                    model.eval()
                    values = []
                    with torch.inference_mode():
                        for vpath in val_paths[:4]:
                            if args.online_cache:
                                v, vp, _ = val_dataset[val_paths.index(vpath)]
                            else:
                                v = torch.load(
                                    vpath, map_location="cpu", weights_only=True
                                )
                                vp = torch.load(
                                    vpath.parent / "prompt.pt",
                                    map_location="cpu",
                                    weights_only=True,
                                )
                            target = v["target"].to(local)
                            vc = [c.to(local) for c in v["controls"]]
                            vn = torch.randn_like(target)
                            vs = 0.5
                            with torch.autocast("cuda", dtype=torch.bfloat16):
                                prediction = model(
                                    0.5 * target + 0.5 * vn,
                                    torch.tensor([500.0], device=local),
                                    vp["prompt"].to(local),
                                    control_hidden_states=vc,
                                ).sample
                            values.append(
                                float(
                                    torch.nn.functional.mse_loss(
                                        prediction.float(), (vn - target).float()
                                    )
                                )
                            )
                    writer.add_scalar(
                        "validation/loss", sum(values) / len(values), step
                    )
                    model.train()
                if world > 1:
                    input_ready_barrier(phase="evaluation_or_epoch_boundary")
            # 정량 loss와 별도로 고정 입력에서 실제 생성 영상을 주기적으로 만듭니다.
            if step % args.preview_every == 0 and val_paths and not args.smoke:
                if world > 1:
                    input_ready_barrier(phase="evaluation_or_epoch_boundary")
                if rank == 0:
                    if args.online_cache:
                        val_dataset[0]
                        preview_path, preview_config = fixed_input(
                            val_paths, manifest, run, args.preview_steps
                        )
                    vpath = preview_path
                    v = torch.load(vpath, map_location="cpu", weights_only=True)
                    vp = torch.load(
                        vpath.parent / "prompt.pt",
                        map_location="cpu",
                        weights_only=True,
                    )
                    preview(
                        model, v, vp, vpath, models, writer, step, run, preview_config
                    )
                if world > 1:
                    input_ready_barrier(phase="evaluation_or_epoch_boundary")
            # 종료 신호를 rank 간 공유해 모든 GPU 프로세스가 같은 안전 지점에서 나옵니다.
            stop = torch.tensor(int(STOP), device=local)
            if world > 1:
                dist.all_reduce(stop, op=dist.ReduceOp.MAX)
            STOP = bool(stop.item())
            if STOP or step >= args.max_steps:
                break
        # 마지막 작은 accumulation 묶음도 실제 크기로 정규화해 반영했습니다.
        optimizer.zero_grad(set_to_none=True)
        losses.clear()
        if STOP or step >= args.max_steps:
            break
        if args.cache_only_after_first_epoch and epoch == 0:
            if world > 1:
                input_ready_barrier(phase="evaluation_or_epoch_boundary")
            if rank == 0:
                for index in range(min(4, len(val_dataset))):
                    val_dataset[index]
            enforce_cached_epoch(dataset, val_dataset, distributed=world > 1)
            if rank == 0:
                print(
                    json.dumps(
                        {
                            "stage": "cache_only",
                            "completed_epochs": 1,
                            "train_windows": len(dataset),
                        }
                    ),
                    flush=True,
                )
        if args.online_cache:
            dataset.release_builder()
        epoch += 1
        offset = 0
    if args.online_cache:
        dataset.release_builder()
    checkpoint()
    if world > 1:
        input_ready_barrier(phase="evaluation_or_epoch_boundary")
    if rank == 0:
        # 저장 파일이 존재하는 것만으로 끝내지 않고 주요 가중치가 현재 모델과 일치하는지 확인합니다.
        saved = torch.load(latest, map_location="cpu", weights_only=True)
        check_names = (
            ("vace_patch_embedding.weight",)
            if args.train_scope == "controls"
            else (
                "patch_embedding.weight",
                "vace_patch_embedding.weight",
                "proj_out.weight",
            )
        )
        for name in check_names:
            torch.testing.assert_close(
                saved["model"][name], model.state_dict()[name].cpu(), rtol=0, atol=0
            )
        final = {
            "stage": "stopped" if STOP else "training_complete",
            "step": step,
            "checkpoint": str(latest),
            "checkpoint_reload_checked": True,
            "world_size": world,
            "first_steps": first_steps[:3],
            "epoch": epoch + 1,
            "offset": offset,
            "cache_generated": dataset.generated if args.online_cache else 0,
            "cache_hits": dataset.hits if args.online_cache else 0,
            "backbone_frozen": args.train_scope == "controls",
            "csv_sha256": csv_hash,
            "updated_at": time.time(),
        }
        atomic_json(run / "status.json", final)
        print(json.dumps(final), flush=True)
        writer.flush()
        writer.close()
    if world > 1:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
