"""Training loss vs validation loss, on ONE axis in ONE unit system.

WHAT THIS READS. Any ``xfel train --measure DIR`` dump (single-cell or ``--mode-feature``)::

    <dir>/train/series/train_loss.*      scaled MSE, one row per epoch, all of them
    <dir>/train/series/holdout_epoch.*   the epochs the mid-run evaluation fired on
    <dir>/train/series/holdout_mse.*     scaled MSE on the evaluated block, same units
    <dir>/train/scalars.json             provenance: which block, which scaler, best epoch

WHY THIS IS A SEPARATE READER FROM ``plot_epoch_sweep``. That one answers "is the budget right"
and plots the validation curve as RMSE against train loss as MSE on a twin axis, which is two
unit systems in one frame. This one answers the textbook question instead -- does the model
overfit, and where -- and to answer it the two curves have to be COMPARABLE. They are:
``train_loss`` is scaled MSE and ``holdout_mse`` is scaled MSE, so both go on one axis with no
conversion, and the vertical gap between them IS the generalization gap.

⚠ UNITS. The mid-run trajectory is written in the SCALED target space, not mJ
(``mode_feature.py`` logs it as ``RMSE ... (scaled)``). This reader plots scaled MSE and labels it
scaled, and where it quotes an RMSE in mJ it derives the conversion from the dump's own paired
scalars (``mJ_<cell>_rmse / scaled_<cell>_rmse``) rather than hardcoding a range. If no such pair
is in the dump it says so and stays in scaled units. Never relabel a scaled number as mJ.

⚠ WHICH BLOCK. ``provenance.eval_split`` decides whether the curve is VALIDATION (choosing an
epoch from it is legitimate) or TEST (choosing an epoch from it is selection on the reported
block). It is printed first and written into the figure subtitle, because a train/val loss plot
drawn against the test block is a different and much weaker object than it looks.

Usage:  .venv/bin/python scripts/readers/plot_loss_curves.py --dir measurements/mode_feature/<tag>
        --out PATH      figure path (default <dir>/loss_curves.png)
        --zoom N        also emit <out stem>_zoom.png over the first N epochs (default 50; 0 off)
        --no-figure     print the table only
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))

#: Epochs the table prints in full before it thins. The interesting part of an overfitting curve
#: is the first few evaluations, and on this corpus the minimum landed at epoch 5.
_HEAD_ROWS = 10
#: Rows the thinned tail aims for, so a 10,000-epoch dump stays readable on one screen.
_TAIL_ROWS = 12


def _read_frame(path: Path):
    import pandas as pd

    return pd.read_parquet(path) if path.suffix == ".parquet" else pd.read_csv(path)


def load_curves(root: Path) -> dict[str, Any]:
    """``train_loss``, the evaluation trajectory, and the provenance needed to label them."""
    stage = root / "train" if (root / "train").is_dir() else root
    manifest = json.loads((stage / "manifest.json").read_text())
    scalars_doc = json.loads((stage / "scalars.json").read_text())

    series: dict[str, np.ndarray] = {}
    for art in manifest["artifacts"]:
        if art["kind"] != "series":
            continue
        path = Path(art["path"])
        if not path.is_absolute():
            path = stage / path
        if not path.exists():  # dump moved since it was written -- resolve by name
            hits = sorted((stage / "series").glob(f"{art['name']}.*"))
            if not hits:
                continue
            path = hits[0]
        series[art["name"]] = _read_frame(path)[art["name"]].to_numpy(float)

    if "train_loss" not in series:
        raise SystemExit(f"no train_loss series under {root} -- was --measure passed?")
    return {
        "series": series,
        "scalars": scalars_doc["scalars"],
        "provenance": scalars_doc["provenance"],
    }


def scaled_to_mJ(scalars: dict[str, Any]) -> float | None:  # noqa: N802 -- mJ is the unit
    """mJ per scaled unit, DERIVED from any paired ``mJ_*_rmse`` / ``scaled_*_rmse`` in the dump.

    Returns ``None`` when the dump carries only one unit system, which is the single-cell shape.
    Never guess a range: a wrong factor here relabels every number in the figure.
    """
    for key, mj in scalars.items():
        if not (key.startswith("mJ_") and key.endswith("_rmse")):
            continue
        sc = scalars.get("scaled_" + key[len("mJ_") :])
        if isinstance(sc, int | float) and isinstance(mj, int | float) and sc > 0:
            return float(mj) / float(sc)
    return None


def _rows(n: int) -> list[int]:
    """Indices to print: every one of the first ``_HEAD_ROWS``, then log-spaced to the end."""
    if n <= _HEAD_ROWS + _TAIL_ROWS:
        return list(range(n))
    tail = np.unique(np.geomspace(_HEAD_ROWS, n - 1, _TAIL_ROWS).astype(int))
    return list(range(_HEAD_ROWS)) + [int(i) for i in tail if i >= _HEAD_ROWS]


def print_curves(dump: dict[str, Any]) -> dict[str, Any]:
    """The raw table. Numbers first; the figure derives from these, never the other way round."""
    series, scalars, prov = dump["series"], dump["scalars"], dump["provenance"]
    loss = series["train_loss"]
    ep = series.get("holdout_epoch")
    vmse = series.get("holdout_mse")
    split = str(prov.get("eval_split", "unknown"))
    scaler = prov.get("target_scaler_kind")
    # No target scaler means the curves are ALREADY physical: one scaled unit is one mJ. Falling
    # back to "not derivable" here would withhold an mJ reading that is exactly correct.
    factor = 1.0 if scaler is None else scaled_to_mJ(scalars)

    print("=" * 78)
    print("LOSS CURVES   train vs held-out, same axis, same units")
    print("=" * 78)
    print(f"  arm            : {scalars.get('arm', prov.get('arm', 'single-cell'))}")
    print(f"  epochs trained : {len(loss)}")
    print(f"  target scaler  : {scaler}")
    if scaler is None:
        print("  units          : none applied -- MSE is mJ^2 and RMSE is mJ, already physical")
    elif factor:
        print(f"  mJ per scaled  : {factor:.6g}   (derived from this dump's paired scalars)")
    else:
        print("  mJ per scaled  : not derivable from this dump -- staying in scaled units")
    if split == "validation":
        print(f"  evaluated on   : VALIDATION (val_fraction={prov.get('val_fraction')}) -- an")
        print("                   epoch chosen from this curve is a legitimate choice.")
    else:
        print(f"  evaluated on   : {split.upper()} -- ⚠ choosing an epoch from this curve is")
        print("                   selection on the reported block, not model selection.")

    if ep is None or vmse is None:
        print("\n  no held-out trajectory in this dump -- train loss only, so there is no")
        print("  generalization gap to read. Rerun with eval_every > 0.")
        return {"best_epoch": None, "factor": factor, "split": split}

    idx = np.asarray(ep, int) - 1  # trajectory epochs are 1-based; train_loss is 0-based
    tr_at_eval = loss[np.clip(idx, 0, len(loss) - 1)]
    best = int(np.argmin(vmse))
    gap = vmse / np.where(tr_at_eval > 0, tr_at_eval, np.nan)

    unit = "  val RMSE mJ" if factor else "             "
    print(f"\n{'epoch':>7} {'train MSE':>12} {'val MSE':>12} {'val/train':>10} {unit:>12}")
    for i in _rows(len(ep)):
        mj = f"{np.sqrt(vmse[i]) * factor:>12.5f}" if factor else " " * 12
        mark = "  <- best" if i == best else ""
        print(f"{int(ep[i]):>7} {tr_at_eval[i]:>12.6g} {vmse[i]:>12.6g} {gap[i]:>10.2f} {mj}{mark}")

    rose = int(np.sum(np.diff(vmse) > 0))
    print(f"\n  best held-out MSE   : {vmse[best]:.6g} at epoch {int(ep[best])}", end="")
    if factor:
        print(f"   (RMSE {np.sqrt(vmse[best]) * factor:.5f} mJ)")
    else:
        print()
    print(f"  final held-out MSE  : {vmse[-1]:.6g} at epoch {int(ep[-1])}", end="")
    if factor:
        print(f"   (RMSE {np.sqrt(vmse[-1]) * factor:.5f} mJ)")
    else:
        print()
    print(
        f"  degradation         : {vmse[-1] / vmse[best] - 1:+.1%} MSE  "
        f"({np.sqrt(vmse[-1] / vmse[best]) - 1:+.1%} RMSE, unit-free)"
    )
    print(f"  train loss          : {loss[0]:.6g} -> {loss[-1]:.6g}")
    print(f"  train loss minimum  : epoch {int(np.argmin(loss)) + 1} of {len(loss)}")
    print(f"  held-out rose on    : {rose}/{len(vmse) - 1} consecutive intervals")
    print(f"  val/train gap       : {gap[0]:.2f} at first eval -> {gap[-1]:.2f} at last")

    still_falling = int(np.argmin(loss)) >= len(loss) - 2
    if still_falling and best < len(vmse) - 1:
        print("\n  READING: train loss still falling at the end while held-out error is past its")
        print("  minimum. That is overfitting, not an insufficient budget. More epochs will not")
        print("  help; capacity, regularization or the input set is what to change.")
    elif best == len(vmse) - 1:
        print("\n  READING: held-out error is still at its minimum on the last evaluation, so the")
        print("  budget has not been exhausted. A longer run is worth spending.")

    if best == 0:
        print(f"\n  ⚠ the minimum is the FIRST evaluation point (epoch {int(ep[0])}), so the true")
        print("  optimum may lie below it and was never sampled. Rerun with eval_every=1 over a")
        print("  short budget before quoting this epoch as the best one.")

    return {"best_epoch": int(ep[best]), "factor": factor, "split": split, "gap": gap}


def figure(dump: dict[str, Any], out: Path, *, zoom: int = 0) -> list[Path]:
    """Two panels: the two losses on one axis, and the val/train ratio beneath them."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    series, scalars, prov = dump["series"], dump["scalars"], dump["provenance"]
    loss = series["train_loss"]
    ep = series.get("holdout_epoch")
    vmse = series.get("holdout_mse")
    split = str(prov.get("eval_split", "held-out"))
    factor = scaled_to_mJ(scalars)
    # None means the target was never scaled, so the curves are already physical.
    scaler = prov.get("target_scaler_kind")
    arm = scalars.get("arm", prov.get("arm", ""))
    cells = scalars.get("cells", prov.get("cells", []))

    written: list[Path] = []
    limits = [None] + ([zoom] if zoom and zoom < len(loss) else [])
    for lim in limits:
        te = np.arange(1, len(loss) + 1)
        m_tr = slice(None) if lim is None else slice(0, lim)
        if ep is not None and vmse is not None:
            m_ev = np.ones(len(ep), bool) if lim is None else (np.asarray(ep) <= lim)
        else:
            m_ev = None

        has_gap = m_ev is not None and int(np.sum(m_ev)) > 1
        fig, axes = plt.subplots(
            2 if has_gap else 1,
            1,
            figsize=(10, 7 if has_gap else 4.6),
            sharex=True,
            height_ratios=[3, 1.5] if has_gap else None,
            squeeze=False,
        )
        ax = axes[0][0]
        title = f"Training loss vs {split} loss"
        if arm:
            title += f"  --  arm {arm}"
        if lim is not None:
            title += f"  (first {lim} epochs)"
        sub = ", ".join(cells) if isinstance(cells, list) else str(cells)
        fig.suptitle(
            f"{title}\n{sub}" if sub else title,
            fontsize=12,
            fontweight="600",
            ha="left",
            x=0.09,
        )

        ax.plot(te[m_tr], loss[m_tr], lw=1.4, color="#1a1a1a", label="train loss")
        if m_ev is not None and vmse is not None and np.any(m_ev):
            ax.plot(
                np.asarray(ep)[m_ev],
                vmse[m_ev],
                lw=1.8,
                color="#c1442a",
                marker="o",
                ms=3,
                label=f"{split} loss",
            )
            b = int(np.argmin(vmse))
            if m_ev[b]:
                ax.axvline(ep[b], ls="--", lw=1.0, color="#c1442a", alpha=0.6)
                note = f"best: epoch {int(ep[b])}\n{vmse[b]:.5g}"
                if factor:
                    note += f"\n({np.sqrt(vmse[b]) * factor:.4f} mJ RMSE)"
                ax.annotate(
                    note,
                    xy=(ep[b], vmse[b]),
                    xytext=(24, 10),
                    textcoords="offset points",
                    fontsize=9,
                    color="#c1442a",
                    fontweight="600",
                )
        ax.set_yscale("log")
        # ⚠ target_scaler_kind=None means NO target scaling was applied, so these are physical
        # mJ^2, not scaled units. Labelling that axis "scaled" is the unit mismatch CLAUDE.md
        # names, and on a log axis it is invisible -- the curve looks identical either way.
        ax.set_ylabel("MSE (mJ$^2$)" if scaler is None else "MSE (scaled target space)")
        ax.legend(loc="center right", fontsize=9, framealpha=0.95)
        ax.grid(alpha=0.15, which="both")

        if has_gap and vmse is not None:
            axg = axes[1][0]
            idx = np.clip(np.asarray(ep, int) - 1, 0, len(loss) - 1)
            gap = vmse / np.where(loss[idx] > 0, loss[idx], np.nan)
            axg.plot(np.asarray(ep)[m_ev], gap[m_ev], lw=1.5, color="#2a5d8f")
            axg.axhline(1.0, color="#888", lw=0.9, ls="--")
            axg.annotate(
                "1.0 = held-out error equals train error",
                xy=(np.asarray(ep)[m_ev][-1], 1.0),
                xytext=(-230, 6),
                textcoords="offset points",
                fontsize=8.5,
                color="#666",
            )
            axg.set_ylabel("val / train")
            axg.grid(alpha=0.15)
            axg.set_xlabel("epoch")
        else:
            ax.set_xlabel("epoch")

        foot = (
            "Both curves are MSE in physical mJ$^2$ (no target scaler was applied), "
            if scaler is None
            else f"Both curves are MSE in the {scaler}-scaled target space, "
        ) + "so the vertical gap is the generalization gap.\n"
        if factor:
            foot += f"1 scaled unit = {factor:.5g} mJ, derived from this dump's paired scalars. "
        if split != "validation":
            foot += f"⚠ the curve scored the {split.upper()} block: an epoch chosen here is "
            foot += "selection on the reported block."
        fig.text(0.09, 0.015, foot, fontsize=8, color="#555", va="bottom")
        fig.tight_layout(rect=[0, 0.07, 1, 0.92])

        path = out if lim is None else out.with_name(f"{out.stem}_zoom{out.suffix}")
        path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, dpi=160)
        plt.close(fig)
        written.append(path)
        print(f"[figure] wrote {path}")
    return written


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dir", required=True, help="measurement dump root (contains train/)")
    ap.add_argument("--out", default=None, help="figure path (default <dir>/loss_curves.png)")
    ap.add_argument("--zoom", type=int, default=50, help="also emit a first-N-epoch panel (0 off)")
    ap.add_argument("--no-figure", action="store_true", help="print the table only")
    args = ap.parse_args(argv)

    root = Path(args.dir)
    dump = load_curves(root)
    print_curves(dump)
    if not args.no_figure:
        figure(dump, Path(args.out) if args.out else root / "loss_curves.png", zoom=args.zoom)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
