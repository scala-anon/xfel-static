"""Minimal training loop for a single cell's head (+ optionally the trunk).

provenance: LCLS_FEL_modeling/train_fel_model.py::train_model, distilled to Adam + MSE
+ optional trunk freeze; drift/anti-forgetting is layered on by the continual stage.
"""

from __future__ import annotations

import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

from xfel.core.atomic import atomic_write

import torch

__all__ = ["train_cell", "resolve_device"]


def resolve_device(spec: str | torch.device | None = "auto") -> torch.device:
    """Resolve a device spec. ``"auto"``/``None`` -> cuda if available, else cpu.

    CPU is ~100x slower here; on S3DF iana (CUDA-built torch) ``"auto"`` lands on cuda.
    """
    if isinstance(spec, torch.device):
        return spec
    if spec in (None, "auto"):
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(spec)


def _save_checkpoint(
    path: Path, model: Any, optimizer: Any, epoch: int, history: list[float]
) -> None:
    # Atomic write: a preemption mid-write can't corrupt the live file.
    state = {
        "epoch": epoch,
        "model": model.state_dict(),
        "optim": optimizer.state_dict(),
        "history": history,
    }
    atomic_write(path, lambda tmp: torch.save(state, tmp))


def train_cell(
    model: Any,
    loader: Any,
    cell: Any,
    *,
    epochs: int = 50,
    lr: float = 1e-5,
    weight_decay: float = 1e-4,
    freeze_trunk: bool = False,
    device: str | torch.device | None = "auto",
    log_every: int = 1,
    checkpoint_path: str | Path | None = None,
    grad_clip_norm: float | None = None,
    on_epoch: "Callable[[int, float], None] | None" = None,
) -> list[float]:
    """Train ``model``'s ``cell`` head on ``loader``; return per-epoch mean loss.

    ``freeze_trunk`` learns only this head (transfer path); the optimizer is built over
    trainable params only, so a frozen trunk gets no update. With ``checkpoint_path`` the
    (model, optimizer, epoch, history) state is saved every epoch and, if that file
    already exists on entry, training resumes from it -- so a preempted run continues
    rather than restarting. ``grad_clip_norm`` caps the gradient norm, but ONLY in
    distributional mode (the model carries a ``quantile_spec``) -- point mode never clips, so the
    golden / v1 path stays byte-identical.

    ``on_epoch(epoch_index, mean_loss)`` is called after each completed epoch, with the model left
    in ``train()`` mode. It exists so a driver can score the holdout DURING a long run instead of
    only at the end: at a 10,000-epoch budget an endpoint alone cannot show where the fit converged
    or when it began to overfit. A callback that evaluates must restore ``model.train()`` itself.

    ⚠ ``on_epoch`` defaults to ``None`` and the ``None`` path is byte-identical to before it
    existed -- no call, no mode change, no RNG draw. A callback that only evaluates is also
    RNG-neutral (dropout is off under ``eval()``), but that is the CALLER's guarantee to keep, not
    this function's.
    """
    from xfel.train.losses import cell_training_loss

    dev = resolve_device(device)
    distributional = (
        getattr(model, "quantile_spec", None) is not None
        or getattr(model, "distribution", None) == "gamma"
    )
    clip = grad_clip_norm if distributional else None
    model.to(dev)
    if freeze_trunk:
        model.freeze_trunk(True)
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.Adam(params, lr=lr, weight_decay=weight_decay)

    history: list[float] = []
    start_epoch = 0
    ckpt = Path(checkpoint_path) if checkpoint_path is not None else None
    if ckpt is not None and ckpt.exists():
        # weights_only=False: our own file carries the optimizer state (not just tensors).
        state = torch.load(ckpt, map_location=dev, weights_only=False)
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optim"])
        history = list(state["history"])
        start_epoch = int(state["epoch"])
        print(
            f"[xfel]   resumed {ckpt.name} at epoch {start_epoch}/{epochs}",
            file=sys.stderr,
            flush=True,
        )

    model.train()
    for epoch in range(start_epoch, epochs):
        batch_losses: list[float] = []
        for x, y in loader:
            x, y = x.to(dev), y.to(dev)
            optimizer.zero_grad()
            loss = cell_training_loss(model, x, y, cell)
            loss.backward()
            if clip is not None:
                # Remark 3.1 (isolation): clip ONLY the distributional heads, never a global norm
                # over trunk + mean head. A global clip lets a large NLL/pinball gradient scale the
                # mean head's + trunk's MSE gradient down with it, coupling the point path (the
                # deliverable) to the distributional gradient. Point mode has no distributional
                # params -> no clip, so the golden / v1 path stays byte-identical.
                dist_params = [p for p in model.distributional_parameters() if p.requires_grad]
                if dist_params:
                    torch.nn.utils.clip_grad_norm_(dist_params, clip)
            optimizer.step()
            batch_losses.append(float(loss.detach()))
        mean_loss = sum(batch_losses) / len(batch_losses) if batch_losses else float("nan")
        history.append(mean_loss)
        if ckpt is not None:
            _save_checkpoint(ckpt, model, optimizer, epoch + 1, history)
        if log_every and (epoch % log_every == 0 or epoch == epochs - 1):
            print(
                f"[xfel]   epoch {epoch + 1}/{epochs}  train MSE {mean_loss:.4g}  ({dev})",
                file=sys.stderr,
                flush=True,
            )
        if on_epoch is not None:
            on_epoch(epoch, mean_loss)
    return history
