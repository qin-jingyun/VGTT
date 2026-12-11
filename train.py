"""Train VGTT on CO3Dv2 with one process per device."""

import argparse
import math
import os
import random
import tempfile
import uuid
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader

from vgtt.codec import LARA
from vgtt.data import CO3DBatchSampler, CO3DDataset
from vgtt.losses import VGTTLoss
from vgtt.model import VGTT


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--stage", type=int, choices=(1, 2), required=True)
    p.add_argument("--data-root", type=Path, required=True)
    p.add_argument("--annotation-root", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, help="Run directory (defaults to the resume directory or runs/vgtt).")
    source = p.add_mutually_exclusive_group(required=True)
    source.add_argument("--vggt-checkpoint", type=Path, help="Pretrained VGGT weights for Stage I.")
    source.add_argument("--stage1-checkpoint", type=Path, help="Trained Stage I weights for Stage II.")
    source.add_argument("--resume", type=Path, help="Continue a same-stage training checkpoint.")
    p.add_argument("--snr-db", type=float, nargs="+", help="Discrete training SNRs in dB.")
    p.add_argument("--cbr", type=float, nargs="+", help="Discrete patch CBRs in complex uses per source value.")
    p.add_argument("--channel", choices=("awgn", "rayleigh"))
    p.add_argument("--epochs", type=int)
    p.add_argument("--lr", type=float, help="Peak learning rate.")
    p.add_argument("--warmup-steps", type=int)
    p.add_argument("--weight-decay", type=float)
    p.add_argument("--grad-clip", type=float)
    p.add_argument("--batch-size", type=int, help="Scenes per device and microbatch.")
    p.add_argument("--accumulation-steps", type=int)
    p.add_argument("--min-views", type=int)
    p.add_argument("--max-views", type=int)
    p.add_argument("--image-size", type=int)
    p.add_argument("--seed", type=int)
    p.add_argument("--device", choices=("cpu", "cuda"), default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--precision", choices=("fp32", "bf16", "fp16"))
    p.add_argument("--num-workers", type=int, default=2)
    p.add_argument("--log-interval", type=int, default=10)
    args = p.parse_args(argv)
    if args.vggt_checkpoint and args.stage != 1:
        p.error("--vggt-checkpoint initializes Stage I")
    if args.stage1_checkpoint and args.stage != 2:
        p.error("--stage1-checkpoint initializes Stage II")
    if args.num_workers < 0 or args.log_interval <= 0:
        p.error("--num-workers must be non-negative and --log-interval must be positive")
    if args.output_dir is None:
        args.output_dir = args.resume.parent if args.resume else Path("runs/vgtt")
    return args


def training_config(args, previous, device, stage1_config=None):
    precision = "fp32"
    if device.type == "cuda":
        precision = "bf16" if torch.cuda.is_bf16_supported() else "fp16"
    defaults = dict(
        epochs=200 if args.stage == 1 else 100, lr=1e-4 if args.stage == 1 else 1e-5,
        warmup_steps=1000, weight_decay=0.05, grad_clip=1.0, batch_size=1,
        accumulation_steps=4, min_views=4, max_views=16, image_size=518, seed=0,
        precision=precision, channel="awgn", snr_db=[1, 4, 7, 10, 13],
        cbr=[d / (6 * 14**2) for d in (64, 128, 256, 512)],
    )
    if stage1_config is not None:
        for key in ("channel", "snr_db", "cbr", "image_size", "min_views", "max_views"):
            defaults[key] = stage1_config[key]
    config = {}
    for key, default in defaults.items():
        supplied = getattr(args, key)
        if previous is not None:
            if supplied is not None and supplied != previous[key]:
                raise ValueError(f"Resume requires the saved {key}={previous[key]}; received {supplied}")
            config[key] = previous[key]
        else:
            config[key] = default if supplied is None else supplied
    if not config["snr_db"] or not config["cbr"]:
        raise ValueError("Specify the training operating points with --snr-db and --cbr")
    if not all(math.isfinite(x) for x in config["snr_db"]):
        raise ValueError("SNR values must be finite")
    for cbr in config["cbr"]:
        if not math.isfinite(cbr) or not 2 <= round(6 * 14**2 * cbr) <= 512:
            raise ValueError(f"Invalid CBR {cbr} for a 14-pixel patch and 512-dimensional bottleneck")
    if any(config[k] <= 0 for k in ("epochs", "batch_size", "accumulation_steps", "image_size")):
        raise ValueError("Epochs, batch size, accumulation steps, and image size must be positive")
    if config["warmup_steps"] < 0 or config["image_size"] % 14:
        raise ValueError("Warmup must be non-negative and image size must be divisible by 14")
    if config["seed"] < 0:
        raise ValueError("Seed must be non-negative")
    if not 2 <= config["min_views"] <= config["max_views"]:
        raise ValueError("Expected 2 <= min_views <= max_views")
    if any(not math.isfinite(config[k]) or config[k] <= 0 for k in ("lr", "grad_clip")):
        raise ValueError("Learning rate and gradient clip norm must be finite and positive")
    if not math.isfinite(config["weight_decay"]) or config["weight_decay"] < 0:
        raise ValueError("Weight decay must be finite and non-negative")
    if device.type == "cpu" and config["precision"] == "fp16":
        raise ValueError("Use fp32 or bf16 on CPU")
    if device.type == "cuda" and config["precision"] == "bf16" and not torch.cuda.is_bf16_supported():
        raise ValueError("This CUDA device does not support bf16")
    return config


def learning_rate(update, total_updates, warmup, peak):
    """Return the rate for a zero-based optimizer update, before taking the step."""
    if update < warmup:
        return peak * (update + 1) / warmup
    progress = (update - warmup) / max(1, total_updates - warmup)
    return peak * 0.5 * (1.0 + math.cos(math.pi * progress))


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed % 2**32)
    torch.manual_seed(seed)


def save_atomic(payload, path):
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        tmp = Path(stream.name)
    try:
        torch.save(payload, tmp)
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def load_checkpoint(path):
    state = torch.load(path, map_location="cpu", mmap=True, weights_only=True)
    if state.get("format") != "vgtt-training-v1":
        raise ValueError(f"Expected a VGTT training checkpoint at {path}")
    return state


def restore_best(args, checkpoint):
    """Carry the best available weights into the output directory when resuming."""
    name = f"stage{args.stage}_best.pt"
    destination = args.output_dir / name
    for path in dict.fromkeys((destination, args.resume.parent / name)):
        if path.is_file():
            candidate = load_checkpoint(path)
            if (candidate.get("run_id") == checkpoint["run_id"]
                    and candidate["completed_epochs"] == checkpoint["best_epoch"]):
                if path.resolve() != destination.resolve():
                    save_atomic(candidate, destination)
                return
    if checkpoint["best_epoch"] != checkpoint["completed_epochs"]:
        print("Historical best weights unavailable. Selecting from the resumed epoch onward.", flush=True)
        checkpoint["best_epoch"] = checkpoint["completed_epochs"]
        checkpoint["best_train_loss"] = checkpoint["epoch_train_loss"]
    weights = {k: v for k, v in checkpoint.items() if k not in ("optimizer", "scaler")}
    save_atomic(weights, destination)


def train_epoch(net, criterion, loader, optimizer, scaler, params, config, device,
                channel_rng, update, total_updates, rank, log_interval, epoch):
    net.train()
    epoch_total = torch.zeros((), dtype=torch.float64, device=device)
    count = len(loader)
    accumulation = config["accumulation_steps"]
    amp_dtype = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}[config["precision"]]
    for i, batch in enumerate(loader):
        if i % accumulation == 0:
            optimizer.zero_grad(set_to_none=True)
            window = min(accumulation, count - i)
            snr = channel_rng.choice(config["snr_db"])
            cbr = channel_rng.choice(config["cbr"])
            alpha = channel_rng.uniform(LARA.alpha_min, LARA.alpha_max) if channel_rng.random() < 0.5 else None
            lr = learning_rate(update, total_updates, config["warmup_steps"], config["lr"])
            for group in optimizer.param_groups:
                group["lr"] = lr
        flush = (i + 1) % accumulation == 0 or i + 1 == count
        sync = net.no_sync() if isinstance(net, DistributedDataParallel) and not flush else nullcontext()
        batch = {k: v.to(device, non_blocking=True) if torch.is_tensor(v) else v for k, v in batch.items()}
        with sync:
            with torch.autocast(device.type, dtype=amp_dtype, enabled=config["precision"] != "fp32"):
                prediction = net(batch["images"], snr, cbr, sampled_alpha=alpha)
            losses = criterion(prediction, batch)
            total = losses["total"]
            finite = torch.isfinite(total.detach()).to(torch.int32)
            if dist.is_initialized():
                dist.all_reduce(finite, op=dist.ReduceOp.MIN)
            if not finite.item():
                raise FloatingPointError(f"Nonfinite loss at epoch {epoch + 1}, batch {i + 1}")
            scaler.scale(total / window).backward()
        epoch_total += total.detach()
        if flush:
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(params, config["grad_clip"], error_if_nonfinite=not scaler.is_enabled())
            old_scale = scaler.get_scale()
            scaler.step(optimizer)
            scaler.update()
            if scaler.get_scale() >= old_scale:
                update += 1
            if rank == 0 and (i + 1 == count or (i // accumulation + 1) % log_interval == 0):
                metrics = " ".join(f"{k}={v.detach().item():.5g}" for k, v in losses.items())
                print(f"epoch={epoch + 1} batch={i + 1}/{count} update={update} lr={lr:.4g} "
                      f"snr_db={snr:g} cbr={cbr:g} {metrics}", flush=True)
        del prediction, losses, total, batch
    if dist.is_initialized():
        dist.all_reduce(epoch_total)
    world = dist.get_world_size() if dist.is_initialized() else 1
    return update, epoch_total.item() / (count * world)


def train(args, rank, world, device):
    checkpoint = None
    if args.resume or args.stage1_checkpoint:
        checkpoint = load_checkpoint(args.resume or args.stage1_checkpoint)
        expected = args.stage if args.resume else 1
        if checkpoint["stage"] != expected:
            raise ValueError(f"Expected Stage {expected} weights, received Stage {checkpoint['stage']}")
        if args.resume and "optimizer" not in checkpoint:
            raise ValueError("--resume requires a last checkpoint containing the optimizer")
    config = training_config(args, checkpoint["config"] if args.resume else None, device,
                             stage1_config=checkpoint["config"] if args.stage1_checkpoint else None)
    set_seed(config["seed"])
    dataset = CO3DDataset(args.data_root, args.annotation_root, image_size=config["image_size"])
    sampler = CO3DBatchSampler(
        dataset, batch_size=config["batch_size"], min_views=config["min_views"],
        max_views=config["max_views"], seed=config["seed"], rank=rank, world_size=world,
    )
    generator = torch.Generator()
    loader = DataLoader(dataset, batch_sampler=sampler, num_workers=args.num_workers,
                        pin_memory=device.type == "cuda", generator=generator,
                        prefetch_factor=1 if args.num_workers else None)
    if not len(loader):
        raise ValueError("No complete training batch is available for this dataset and world size")
    layout = dict(world_size=world, sequences=len(dataset), batches_per_rank=len(loader))
    if args.resume and checkpoint["layout"] != layout:
        raise ValueError(f"Resume requires the original dataset and batch layout: {checkpoint['layout']}")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    if args.resume and rank == 0:
        restore_best(args, checkpoint)
    run_id = checkpoint["run_id"] if args.resume else uuid.uuid4().hex
    model = VGTT(channel_type=config["channel"])
    model.set_stage(1 if args.stage1_checkpoint else args.stage)
    if checkpoint is None:
        model.load_vggt_pretrained(args.vggt_checkpoint, assign=True)
    else:
        model.load_state_dict(checkpoint.pop("model"), strict=True, assign=True)
    if args.stage1_checkpoint:
        model.set_stage(2)
    model.to(device=device, dtype=torch.float32)
    net = model
    if world > 1:
        net = DistributedDataParallel(model, device_ids=[device.index] if device.type == "cuda" else None,
                                      find_unused_parameters=True, gradient_as_bucket_view=True)
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=config["lr"], weight_decay=config["weight_decay"])
    scaler = torch.amp.GradScaler("cuda", enabled=config["precision"] == "fp16")
    criterion = VGTTLoss(stage=args.stage).to(device)
    start, update, best_epoch, best = 0, 0, 0, math.inf
    if args.resume:
        optimizer.load_state_dict(checkpoint["optimizer"])
        scaler.load_state_dict(checkpoint["scaler"])
        start, update = checkpoint["completed_epochs"], checkpoint["updates"]
        best_epoch, best = checkpoint["best_epoch"], checkpoint["best_train_loss"]
    del checkpoint
    total_updates = config["epochs"] * math.ceil(len(loader) / config["accumulation_steps"])
    if rank == 0:
        print(f"Stage {args.stage} | device={device} | world_size={world} | train={config}", flush=True)
    for epoch in range(start, config["epochs"]):
        # Re-seeding at epoch boundaries makes resumption independent of worker prefetch.
        epoch_id = 2 * epoch + args.stage
        sampler.set_epoch(epoch_id)
        stream_seed = config["seed"] + epoch_id * world + rank
        set_seed(stream_seed)
        generator.manual_seed(stream_seed)
        channel_rng = random.Random(config["seed"] + epoch_id)
        update, mean = train_epoch(net, criterion, loader, optimizer, scaler, params, config, device,
                                   channel_rng, update, total_updates, rank, args.log_interval, epoch)
        improved = mean < best
        if improved:
            best, best_epoch = mean, epoch + 1
        if rank == 0:
            weights = dict(format="vgtt-training-v1", run_id=run_id, stage=args.stage, model=model.state_dict(),
                           config=config, layout=layout, completed_epochs=epoch + 1,
                           updates=update, epoch_train_loss=mean, best_train_loss=best, best_epoch=best_epoch)
            if improved:
                save_atomic(weights, args.output_dir / f"stage{args.stage}_best.pt")
            save_atomic(dict(weights, optimizer=optimizer.state_dict(), scaler=scaler.state_dict()),
                        args.output_dir / f"stage{args.stage}_last.pt")
            print(f"epoch={epoch + 1} mean_train_loss={mean:.6g} best_train_loss={best:.6g}", flush=True)
        if world > 1:
            dist.barrier()


def run(args):
    world = int(os.environ.get("WORLD_SIZE", "1"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    device = torch.device("cuda", local_rank) if args.device == "cuda" else torch.device("cpu")
    if device.type == "cuda":
        torch.cuda.set_device(device)
    if world > 1:
        dist.init_process_group("nccl" if device.type == "cuda" else "gloo")
    try:
        train(args, dist.get_rank() if world > 1 else 0, world, device)
    finally:
        if world > 1:
            dist.destroy_process_group()


if __name__ == "__main__":
    run(parse_args())
