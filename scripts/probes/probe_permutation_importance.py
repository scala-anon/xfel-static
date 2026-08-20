"""Do the inputs carry any information about the target? Permutation importance on a frozen model.

THE QUESTION. The 10,000-epoch sase run fits its training block (R2 0.83) and then predicts close
to a constant on the holdout: across truth deciles the truth moves 0.266 mJ while the prediction
moves 0.048 mJ, and it loses to a one-row lag on 99.7% of rolling windows. Two explanations remain
after :mod:`probe_split_shift` has ruled on distribution shift:

  (1) the inputs genuinely do not determine the target at this cadence; or
  (2) they do, and the model failed to use them.

Permutation importance separates these. Shuffle ONE input column across rows -- destroying its
relationship to the target while preserving its marginal distribution exactly -- and re-score. A
column the model actually relies on makes the error jump. If NO column matters, the model is not
using its inputs, and (1) and (2) collapse into "there is nothing here to learn from these 255
columns as fed".

⚠ THIS SCORES A FROZEN MODEL AND TRAINS NOTHING. It loads the best-validation checkpoint the run
already saved and runs forward passes only. Nothing is fit, nothing is updated, no artifact is
mutated -- the static-pipeline prohibition is not in play.

⚠ IMPORTANCE IS MEASURED ON THE BLOCK YOU NAME, AND THE DEFAULT IS VALIDATION. Permuting on the
test block and then quoting test numbers elsewhere is repeated use of the block you report once.
Pass ``--block test`` only when the test number is not going to be reported again.

⚠ CORRELATED INPUTS SHARE CREDIT. If two PVs carry the same information, permuting either alone
barely moves the error, because the model reads the other. So a flat ranking is evidence that no
input matters ONLY when read together with the baseline error -- which is why the baseline is
printed first and dumped alongside. Low importance everywhere plus an error already at the
constant-predictor level is the informative combination.

⚠ REPEATS ARE NOT OPTIONAL. One shuffle is one draw from a random permutation; the spread across
repeats is the noise floor against which any ranking has to clear.

Run on S3DF (needs the checkpoint the run wrote; minutes, GPU optional):

    xa; python scripts/probes/probe_permutation_importance.py \\
        --checkpoint $XFEL_HOME/checkpoints/epoch_sweep/sxr_sase_e10000/sase__SXR__SC_best.pt \\
        --out $XFEL_HOME/measurements/probes/perm_importance_sase

Then render with ``scripts/readers/plot_importance.py``.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
from typing import Any

import numpy as np

from xfel.core.cell import Cell
from xfel.core.config import load_recipe
from xfel.core.modes import MODE_COL
from xfel.evaluate.census.common import calendar_csv_for
from xfel.measure import FileRunRecorder, Measurements
from xfel.preprocess.datasets import build_cell_datasets
from xfel.preprocess.features import target_for
from xfel.train.loading import load_and_label

#: Rows scored per pass. Permutation importance is a ranking, and a large random subsample gives
#: the same ranking as the full block for a fraction of the forward passes.
DEFAULT_SAMPLE = 50_000
#: Independent shuffles per column. The spread across these IS the noise floor.
DEFAULT_REPEATS = 3


def _predict(net: Any, x: np.ndarray, cell: Cell, *, device: str, batch: int = 8192) -> np.ndarray:
    """Forward-only prediction for ``x``. No grad, eval mode, batched to bound memory."""
    import torch

    net.eval()
    out: list[np.ndarray] = []
    with torch.no_grad():
        for i in range(0, len(x), batch):
            chunk = torch.as_tensor(x[i : i + batch], dtype=torch.float32, device=device)
            out.append(net(chunk, cell).squeeze(-1).cpu().numpy())
    return np.concatenate(out) if out else np.empty(0)


def _rmse(y: np.ndarray, p: np.ndarray) -> float:
    return float(np.sqrt(np.mean((p - y) ** 2)))


def main(argv: list[str] | None = None) -> int:
    import torch

    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--checkpoint", required=True, help="the run's *_best.pt")
    ap.add_argument("--recipe", default="static-sxr-v2", help="recipe the run used")
    ap.add_argument("--cell", default="sase|SXR|SC", help="cell key")
    ap.add_argument("--block", default="validation", choices=("validation", "test"))
    ap.add_argument("--out", default="measurements/probes/perm_importance", help="dump directory")
    ap.add_argument("--repeats", type=int, default=DEFAULT_REPEATS)
    ap.add_argument("--sample", type=int, default=DEFAULT_SAMPLE, help="rows scored (0 = all)")
    ap.add_argument("--subsample-step", type=int, default=5)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)

    xfel_home = os.environ.get("XFEL_HOME", ".")
    _meta, cfg = load_recipe(
        args.recipe,
        env="s3df",
        overrides=[
            f"data.pickle_dir={os.environ.get('XFEL_DATA_ROOT', '')}",
            f"data.subsample_step={args.subsample_step}",
            "data.save_pickle=true",
            f"data.pickle_output_dir={xfel_home}/cache",
        ],
    )
    cell = Cell.from_key(args.cell)
    target = target_for(cell.line)
    calendar = str(calendar_csv_for(cfg.paths.calendar_dir, cell.line))

    print(f"loading + labelling {cell.line} at sub={args.subsample_step} ...")
    labeled = load_and_label(cfg, [cell], calendar)
    impute: dict[str, Any] = {}
    train_df, val_df, test_df = build_cell_datasets(
        labeled, cell, cfg.data, mode_col=MODE_COL, impute_report=impute
    )
    block_df = val_df if args.block == "validation" else test_df
    if block_df is None or block_df.empty:
        raise SystemExit(
            f"{args.block} block is empty -- is data.val_fraction set in {args.recipe}?"
        )

    features = [c for c in block_df.columns if c != target]
    x = block_df[features].to_numpy(np.float32)
    y = block_df[target].to_numpy(float)
    print(f"  {args.block} block: {len(y):,} rows x {len(features)} inputs")

    rng = np.random.default_rng(args.seed)
    if args.sample and args.sample < len(y):
        sel = rng.choice(len(y), size=args.sample, replace=False)
        x, y = x[sel], y[sel]
        print(f"  scoring a random subsample of {len(y):,} rows (--sample 0 for all)")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    state = ckpt.get("model", ckpt)
    from xfel.model.net import MultiTaskFELNet

    net = MultiTaskFELNet(
        input_size=x.shape[1],
        cells=[cell],
        trunk_dims=cfg.model.trunk_dims,
        head_dims=cfg.model.head_dims,
        dropout=cfg.model.dropout,
    )
    net.load_state_dict(state)
    net.to(device)
    print(f"  checkpoint epoch {ckpt.get('epoch', '?')} on {device}")

    base = _rmse(y, _predict(net, x, cell, device=device))
    const = _rmse(y, np.full_like(y, float(np.mean(y))))
    print(f"\n  baseline RMSE      : {base:.6f}")
    print(f"  constant predictor : {const:.6f}   <- the bar a useless model already clears")

    print(f"\n  permuting {len(features)} columns x {args.repeats} repeats ...")
    means = np.zeros(len(features))
    stds = np.zeros(len(features))
    for j, name in enumerate(features):
        deltas = []
        for r in range(args.repeats):
            shuffled = x.copy()
            perm = np.random.default_rng(args.seed + 1000 * r + j).permutation(len(shuffled))
            shuffled[:, j] = shuffled[perm, j]
            deltas.append(_rmse(y, _predict(net, shuffled, cell, device=device)) - base)
        means[j], stds[j] = float(np.mean(deltas)), float(np.std(deltas))
        if (j + 1) % 25 == 0:
            print(f"    {j + 1}/{len(features)}")

    order = np.argsort(means)[::-1]
    print(f"\n  TOP 20 by mean RMSE increase when shuffled (baseline {base:.6f})")
    print(f"    {'rank':>4} {'delta RMSE':>12} {'+/- sd':>9} {'% of base':>10}  feature")
    for rank, j in enumerate(order[:20], 1):
        print(
            f"    {rank:>4} {means[j]:>+12.6f} {stds[j]:>9.6f} "
            f"{100 * means[j] / base:>9.2f}%  {features[j]}"
        )

    top = float(means[order[0]])
    print(f"\n  largest single-column effect: {top:+.6f} ({100 * top / base:.2f}% of baseline)")
    if base >= const * 0.98:
        print("\n  READING: the model's own error is at or above the constant predictor, so the")
        print("  ranking below is a ranking of noise. It is not using its inputs.")
    elif top < 0.02 * base:
        print("\n  READING: no single column moves the error by 2% of the baseline. Either no")
        print("  input matters, or the information is spread across correlated columns that")
        print("  cover for each other. Re-run on grouped columns before concluding the former.")

    Path(args.out).mkdir(parents=True, exist_ok=True)
    FileRunRecorder(args.out).record(
        Measurements(
            stage="train",
            scalars={
                "baseline_rmse": base,
                "constant_predictor_rmse": const,
                "n_scored": int(len(y)),
                "n_features": len(features),
                "repeats": args.repeats,
                "checkpoint_epoch": ckpt.get("epoch"),
            },
            series={
                "importance_mean": means[order].tolist(),
                "importance_std": stds[order].tolist(),
                "importance_rank": list(range(1, len(features) + 1)),
            },
            tables={
                "importance": __import__("pandas").DataFrame(
                    {
                        "feature": [features[j] for j in order],
                        "delta_rmse_mean": means[order],
                        "delta_rmse_std": stds[order],
                        "pct_of_baseline": 100 * means[order] / base,
                    }
                )
            },
            provenance={
                "probe": "permutation_importance",
                "cell": cell.key,
                "block": args.block,
                "recipe": args.recipe,
                "checkpoint": str(args.checkpoint),
                "target_pv": target,
                "subsample_step": args.subsample_step,
                "seed": args.seed,
                "impute_report": impute,
                "units": "delta_rmse is in the target PV's own units (mJ on SXR)",
            },
        )
    )
    print(f"\n[probe] wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
