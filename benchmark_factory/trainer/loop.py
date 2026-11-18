"""Own training loop (decision N2-b (a)): validation only, explicit protocol, per-epoch checkpoint and resume.

Equivalences with core/cnn/trainer.BaseTrainer (verified by tests/factory parity test):
- precision policy: autocast fp16 with GradScaler, bf16 without scaling, fp32 plain; same clipping order;
- per-epoch loss = sum(loss * batch) / examples; accuracy in percent (core Accuracy metric);
- optimizer built by core.cnn.master.create_optimizer (reused);
- aggregation of validation accuracy over the evaluation window: max | mean | last.
Differences (by design): the official test split is never loaded; there is no silent timeout (exceeding
``max_wall_s`` is a ``failed_final`` with cause ``timeout``); the scheduler steps once per epoch in every phase.
"""
import math
import os
import time

import torch
from torch.amp import GradScaler, autocast
from torch.optim.lr_scheduler import CosineAnnealingLR, LambdaLR, MultiStepLR

from core.cnn.master import create_optimizer
from core.device import check_precision

from . import checkpoint as ckpt
from .protocol import optimizer_params


class TrainingFailure(Exception):
    def __init__(self, cause, final=True, detail=""):
        super().__init__(f"{cause}: {detail}")
        self.cause, self.final, self.detail = cause, final, detail


class Interrupted(Exception):
    """Raised by the test hook ``stop_after_epoch`` after the checkpoint of that epoch is on disk."""


def _scheduler(name, optimizer, epochs, warmup_epochs=0):
    if name in (None, "none"):
        return None
    if name == "cosine" and warmup_epochs:
        # NSS protocols: linear warmup over the first w epochs (lr_e = base * e / (w + 1), e = 1..w), then cosine
        # annealing to 0 over the remaining epochs; stepped once per epoch like every other schedule here.
        w, E = int(warmup_epochs), int(epochs)
        if not 0 < w < E:
            raise ValueError("warmup_epochs must be in (0, epochs)")
        return LambdaLR(optimizer, lambda i: (i + 1) / (w + 1) if i < w else
                        0.5 * (1.0 + math.cos(math.pi * (i - w) / (E - w))))
    if name == "cosine":
        return CosineAnnealingLR(optimizer, T_max=epochs, eta_min=0)
    if name == "multistep":
        return MultiStepLR(optimizer, milestones=[int(0.5 * epochs), int(0.75 * epochs)], gamma=0.1)
    raise ValueError(name)


def _labels(y):
    return y.reshape(-1).long() if y.dim() > 1 else y.long()


def train_and_validate(model, train_loader, val_loader, protocol, eval_id, device="cpu", ckpt_root=None,
                       stop_after_epoch=None, on_epoch_end=None):
    p = protocol
    dev = torch.device(device)
    precision = p["precision"]
    if precision == "fp16" and dev.type == "cpu":
        raise TrainingFailure("unsupported_precision", detail="fp16 autocast is not supported on CPU")
    if precision == "bf16" and dev.type == "cuda" and not torch.cuda.is_bf16_supported():
        raise TrainingFailure("unsupported_precision", detail="device has no native bf16")
    try:
        check_precision(dev, precision)
    except RuntimeError as e:
        raise TrainingFailure("unsupported_precision", detail=str(e))
    amp_dtype = {"fp16": torch.float16, "bf16": torch.bfloat16}.get(precision, torch.float32)
    amp_on = precision in ("fp16", "bf16")

    model = model.to(dev)
    optimizer = create_optimizer(model, optimizer_params(p))
    scheduler = _scheduler(p["lr_scheduler"], optimizer, p["epochs"], p.get("warmup_epochs", 0))
    scaler = GradScaler(dev.type, enabled=True) if precision == "fp16" else None
    criterion = torch.nn.CrossEntropyLoss()
    clip = p["grad_clip_norm"]

    hist = {"train_loss": [], "train_accuracy": [], "val_epoch": [], "val_accuracy": [], "val_loss": [], "lr": [],
            "epoch_time_s": [], "train_time_s": [], "val_time_s": [], "data_time_s": []}
    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats(dev)
    start_epoch, segments, resumed = 1, [], False
    best_val, last_path, best_path = -1.0, None, None
    if ckpt_root:
        last_path, best_path = ckpt.paths(ckpt_root, eval_id)
        if os.path.exists(last_path):
            s = ckpt.load(last_path, eval_id, p["protocol_id"])
            model.load_state_dict(s["model"])
            optimizer.load_state_dict(s["optimizer"])
            if scheduler is not None:
                scheduler.load_state_dict(s["scheduler"])
            if scaler is not None and s.get("scaler"):
                scaler.load_state_dict(s["scaler"])
            ckpt.set_rng_state(s["rng"])
            hist, start_epoch, segments, best_val = s["hist"], s["epoch"] + 1, s["segments"], s["best_val"]
            resumed = True

    first_eval = p["epochs"] - p["eval_window"] + 1
    t_seg = time.time()
    for epoch in range(start_epoch, p["epochs"] + 1):
        t0 = time.time()
        hist["lr"].append(optimizer.param_groups[0]["lr"])
        tr = _run_epoch(model, train_loader, epoch, True, optimizer, scaler, criterion, clip, dev, amp_dtype, amp_on)
        hist["train_time_s"].append(tr["time_s"])
        hist["data_time_s"].append(tr["data_s"])
        hist["train_loss"].append(tr["loss"])
        hist["train_accuracy"].append(tr["accuracy"])
        if epoch >= first_eval:
            va = _run_epoch(model, val_loader, epoch, False, None, None, criterion, None, dev, amp_dtype, amp_on)
            hist["val_epoch"].append(epoch)
            hist["val_accuracy"].append(va["accuracy"])
            hist["val_loss"].append(va["loss"])
            hist["val_time_s"].append(va["time_s"])
            if not math.isfinite(va["loss"]):
                raise TrainingFailure("nan", detail=f"validation loss at epoch {epoch}")
        if scheduler is not None:
            scheduler.step()
        hist["epoch_time_s"].append(time.time() - t0)
        elapsed = sum(segments) + (time.time() - t_seg)
        if elapsed > p["max_wall_s"]:
            raise TrainingFailure("timeout", detail=f"{elapsed:.1f}s > max_wall_s={p['max_wall_s']}")
        if ckpt_root:
            state = {"eval_id": eval_id, "protocol_id": p["protocol_id"], "epoch": epoch,
                     "model": model.state_dict(), "optimizer": optimizer.state_dict(),
                     "scheduler": scheduler.state_dict() if scheduler is not None else None,
                     "scaler": scaler.state_dict() if scaler is not None else None, "rng": ckpt.rng_state(),
                     "hist": hist, "segments": segments + [time.time() - t_seg], "best_val": best_val}
            if hist["val_epoch"] and hist["val_epoch"][-1] == epoch and hist["val_accuracy"][-1] > best_val:
                state["best_val"] = best_val = hist["val_accuracy"][-1]
                ckpt.save(best_path, {"eval_id": eval_id, "protocol_id": p["protocol_id"], "epoch": epoch,
                                      "model": model.state_dict()})
            ckpt.save(last_path, state)
        if on_epoch_end is not None:
            on_epoch_end(epoch)
        if stop_after_epoch is not None and epoch == stop_after_epoch:
            raise Interrupted(f"stopped after epoch {epoch}")
    segments = segments + [time.time() - t_seg]
    peak = torch.cuda.max_memory_allocated(dev) / 2 ** 20 if dev.type == "cuda" else None
    return {"metrics": aggregate(hist, p), "curves": hist, "wall_s": float(sum(segments)),
            "segments_s": [float(x) for x in segments], "resumed": resumed, "gpu_mem_peak_mb": peak}


def aggregate(hist, p):
    acc, loss, ep = hist["val_accuracy"], hist["val_loss"], hist["val_epoch"]
    agg = p["aggregation"]
    if agg == "max":
        k = max(range(len(acc)), key=lambda i: (acc[i], -i))
        a, l, sel = acc[k], loss[k], ep[k]
    elif agg == "mean":
        a, l, sel = sum(acc) / len(acc), sum(loss) / len(loss), ep[-1]
    else:
        a, l, sel = acc[-1], loss[-1], ep[-1]
    return {"val_accuracy": float(a), "val_loss": float(l), "selected_epoch": int(sel), "aggregation": agg,
            "eval_window": int(p["eval_window"])}


def _run_epoch(model, loader, epoch, training, optimizer, scaler, criterion, clip, dev, amp_dtype, amp_on):
    model.train(training)
    if hasattr(loader, "set_epoch"):
        loader.set_epoch(epoch)
    total, n, correct, data_s = 0.0, 0, 0, 0.0
    t_start = time.time()
    ctx = torch.enable_grad() if training else torch.no_grad()
    with ctx:
        it = iter(loader)
        while True:
            t_d = time.time()
            try:
                inputs, labels = next(it)
            except StopIteration:
                break
            data_s += time.time() - t_d
            inputs, labels = inputs.to(dev), _labels(labels).to(dev)
            with autocast(dev.type, dtype=amp_dtype, enabled=amp_on):
                out = model(inputs)
                loss = criterion(out, labels)
            if training:
                if not torch.isfinite(loss):
                    raise TrainingFailure("nan", detail=f"training loss at epoch {epoch}")
                optimizer.zero_grad()
                if scaler is not None:
                    scaler.scale(loss).backward()
                    if clip is not None:
                        scaler.unscale_(optimizer)
                        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=clip)
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    loss.backward()
                    if clip is not None:
                        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=clip)
                    optimizer.step()
            bs = inputs.size(0)
            total += loss.item() * bs
            n += bs
            correct += (out.detach().argmax(1) == labels).sum().item()
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)
    return {"loss": total / max(1, n), "accuracy": 100.0 * correct / max(1, n), "time_s": time.time() - t_start,
            "data_s": data_s}
