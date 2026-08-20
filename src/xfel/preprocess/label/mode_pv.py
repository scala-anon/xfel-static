"""Delivered-mode tagging from the undulator mode PVs -- two sources, one output.

Ernest Williams (Jul 17 2026) gave the canonical per-line undulator mode-state PVs (mbbi
enums) that report operating mode directly from the machine:

- SXR: ``MPS:UNDS:3500:SXRSS_MODE`` -- 0 Undefined, 1 SASE, 2 Seeded, 3 Delay Line, 4 SLIT.
- HXR: ``MPS:UNDH:2850:HXRSS_MODE`` -- 0 Undefined, 1 Seeded, 2 SASE / Phase Shift.

The mbbi is a *derived* record: the MPS PLC computes it from mechanical device limit
switches (provenance: SLAC ``MpsSupport`` -- ``HXRSS-imps-inputs.vdb`` / ``subImps.c``).
Two consequences drive this module:

1. The HXR mbbi CONFLATES SASE and phase-shifter into one enum value (2) -- it cannot split
   them. Only the self-seed chicane magnet (``BEND:UNDH:2810`` ON/OFF) can.
2. Neither the mbbi nor its device inputs are in the 112 GB corpus, so both paths stay
   inert (``absent`` no-op) until a re-pull lands.

So this module accepts EITHER source and emits the same flag columns:

- ``mbbi`` path (:func:`_decode`): the enum column, when present. Lossy on HXR (no phase_shift).
- ``device`` path (:func:`_reconstruct_from_devices`): the MPS limit switches, when present.
  Reconstructs the full split INCLUDING ``phase_shift`` via the chicane. Preferred when
  available because it is richer than the mbbi.

Archiver-frame counterpart to the taper labelling in :mod:`xfel.preprocess.label.taper_label`.
Callers opt in via ``use_mode_pv``; device PVs land on the frame via
:mod:`xfel.preprocess.label.inject` before this runs.
"""

from __future__ import annotations

from typing import Final

import numpy as np
import pandas as pd

from xfel.core import modes

__all__ = [
    "MODE_PV",
    "ENUM_MAPS",
    "DEVICE_PVS",
    "MODE_PV_STATE",
    "MODE_PV_CLASS",
    "SEEDING_INSERTED",
    "SASE_CONFIRMED",
    "PHASE_SHIFT_CONFIRMED",
    "SASE",
    "SELF_SEED",
    "PHASE_SHIFT",
    "UNDEFINED",
    "ABSENT",
    "POSITIVE_MODES",
    "mode_pv_for",
    "enum_map_for",
    "has_mode_pv",
    "has_mode_devices",
    "add_mode_pv_flags",
]

# Per-line mode-state PV (mbbi enum). Same numbers as pv_modes.csv / pvs_<line>.csv.
MODE_PV: Final[dict[str, str]] = {
    "HXR": "MPS:UNDH:2850:HXRSS_MODE",
    "SXR": "MPS:UNDS:3500:SXRSS_MODE",
}

# Per-line MPS device limit switches the mbbi is derived from -- the *device* path. The
# reconstruction below reads these directly, which (on HXR) recovers the SASE/phase_shift
# split the mbbi throws away. Names + rules provenance: pv_modes.csv (role mode_recon).
DEVICE_PVS: Final[dict[str, dict[str, str]]] = {
    "HXR": {
        "crystal_in": "XTAL:UNDH:2850:IN_ENCDR_MPS",  # seed crystal inserted
        "crystal_out": "XTAL:UNDH:2850:OUT_LMTSW_MPS",  # seed crystal retracted
        "chicane_on": "BEND:UNDH:2810:ON_MPS",  # self-seed chicane energized
        "chicane_off": "BEND:UNDH:2810:OFF_MPS",  # self-seed chicane off
    },
    "SXR": {
        "grating_in": "MIRR:UNDS:3520:IN_LIMIT_MPS",  # grating/M1 inserted
        "grating_out": "MIRR:UNDS:3520:OUT_LIMIT_MPS",  # grating/M1 retracted
        "m2_out": "MIRR:UNDS:3560:OUT_LIMIT_MPS",
        "m3_out": "MIRR:UNDS:3565:OUT_LIMIT_MPS",
        "slit_in": "SLIT:UNDS:3555:IN_LIMIT_MPS",  # SLIT-mode slit inserted
        "slit_out": "SLIT:UNDS:3555:OUT_LIMIT_MPS",
        "slit_sw2": "SLIT:UNDS:3555:SW2:LIMIT_POSITION",  # delay-line slit position
    },
}

# Enum index -> (raw state label, canonical mode class). The class buckets every
# grating/crystal-inserted state (Seeded, and on SXR also Delay Line + SLIT, which all
# insert the mono) into ``self_seed``; the plain-lasing state into ``sase``; index 0 stays
# ``undefined`` (never overrides a schedule/heuristic tag).
ENUM_MAPS: Final[dict[str, dict[int, tuple[str, str]]]] = {
    "HXR": {
        0: ("Undefined State", "undefined"),
        1: ("Seeded Mode", "self_seed"),
        2: ("SASE / Phase Shift Mode", "sase"),
    },
    "SXR": {
        0: ("Undefined State", "undefined"),
        1: ("SASE Mode", "sase"),
        2: ("Seeded Mode", "self_seed"),
        3: ("Delay Line Mode", "self_seed"),
        4: ("SLIT Mode", "self_seed"),
    },
}

MODE_PV_STATE = "mode_pv_state"  # raw enum/device label per row (str)
MODE_PV_CLASS = (
    "mode_pv_class"  # canonical class: sase / self_seed / phase_shift / undefined / absent
)
SEEDING_INSERTED = "seeding_inserted"  # bool: grating/crystal inserted (class == self_seed)
SASE_CONFIRMED = "sase_confirmed"  # bool: mode PV positively reports SASE
PHASE_SHIFT_CONFIRMED = (
    "phase_shift_confirmed"  # bool: crystal OUT & chicane ON (HXR, device path only)
)

# Canonical class values (names owned by :mod:`xfel.core.modes`).
SASE = modes.SASE
SELF_SEED = modes.SELF_SEED
PHASE_SHIFT = modes.PHASE_SHIFT  # HXR only; the mbbi cannot see it, the device path can
UNDEFINED = modes.UNDEFINED  # enum index 0 / no device match -- machine reports no valid mode
ABSENT = modes.ABSENT  # neither the mbbi nor the device PVs are present (pre-re-pull data)

# Modes a positive detector already claimed; a bare SASE confirmation must not clobber them.
POSITIVE_MODES: Final[frozenset[str]] = frozenset({modes.XLEAP, modes.SELF_SEED, modes.PHASE_SHIFT})


def mode_pv_for(line: str) -> str:
    """Mode-state PV name for ``"HXR"``/``"SXR"`` (case-insensitive)."""
    try:
        return MODE_PV[line.upper()]
    except KeyError:
        raise KeyError(f"unknown line {line!r}; expected one of {sorted(MODE_PV)}") from None


def enum_map_for(line: str) -> dict[int, tuple[str, str]]:
    """Enum-index -> (label, class) map for ``line``."""
    try:
        return ENUM_MAPS[line.upper()]
    except KeyError:
        raise KeyError(f"unknown line {line!r}; expected one of {sorted(ENUM_MAPS)}") from None


def has_mode_pv(df: pd.DataFrame, line: str) -> bool:
    """True if the frame carries this line's mode-state (mbbi) column."""
    return mode_pv_for(line) in df.columns


def has_mode_devices(df: pd.DataFrame, line: str) -> bool:
    """True if the frame carries this line's MPS device limit switches (the device path).

    Requires the discriminating switches to be present -- the crystal + chicane on HXR, the
    grating + slit on SXR -- so a partial re-pull can't half-fire the reconstruction.
    """
    dev = DEVICE_PVS[line.upper()]
    if line.upper() == "HXR":
        required = ("crystal_in", "crystal_out", "chicane_on", "chicane_off")
    else:
        required = ("grating_in", "grating_out", "m2_out", "m3_out", "slit_in", "slit_out")
    return all(dev[k] in df.columns for k in required)


def _decode(values: pd.Series, line: str) -> tuple[pd.Series, pd.Series]:
    """Decode the raw enum column into (state-label, canonical-class) string series.

    Robust to the two ways the archiver can store an mbbi: the numeric enum *index*
    (the common case) or the string label. Unknown / NaN entries fall back to ``undefined``.
    """
    enum = enum_map_for(line)
    label_to_class = {label: klass for label, klass in enum.values()}

    # Numeric path: round to the nearest valid index (enum readbacks are integral).
    numeric = pd.to_numeric(values, errors="coerce")
    idx = numeric.round()

    states = np.full(len(values), UNDEFINED, dtype=object)
    classes = np.full(len(values), UNDEFINED, dtype=object)
    for i, (raw, code) in enumerate(zip(values.to_numpy(), idx.to_numpy())):
        if np.isfinite(code) and int(code) in enum:
            states[i], classes[i] = enum[int(code)]
        elif isinstance(raw, str) and raw in label_to_class:
            states[i], classes[i] = raw, label_to_class[raw]
        # else: leave as undefined
    return (
        pd.Series(states, index=values.index, dtype=object),
        pd.Series(classes, index=values.index, dtype=object),
    )


def _asserted(df: pd.DataFrame, pv: str) -> np.ndarray:
    """Boolean array: is this MPS limit-switch PV asserted (truthy, non-NaN) per row?

    Archived MPS state PVs read as 0/1 (or an enum index); any finite non-zero counts as
    asserted. Encoding is PROVISIONAL -- confirm the ok/fault polarity against a real
    re-pull with David Cesar / Zihan before trusting the reconstructed classes.
    """
    return pd.to_numeric(df[pv], errors="coerce").fillna(0.0).to_numpy() != 0.0


def _reconstruct_from_devices(df: pd.DataFrame, line: str) -> tuple[pd.Series, pd.Series]:
    """Reconstruct (state-label, canonical-class) from the MPS device limit switches.

    The mbbi's own derivation, re-implemented on the archived device PVs. On HXR this
    recovers the SASE/phase_shift split the mbbi collapses. Rules: pv_modes.csv (mode_recon)
    / SLAC ``MpsSupport`` (``HXRSS-imps-inputs.vdb``, ``subImps.c::subSxrssMode``).
    """
    dev = DEVICE_PVS[line.upper()]
    n = len(df)
    states = np.full(n, UNDEFINED, dtype=object)
    classes = np.full(n, UNDEFINED, dtype=object)

    if line.upper() == "HXR":
        crystal_in = _asserted(df, dev["crystal_in"])
        crystal_out = _asserted(df, dev["crystal_out"])
        chicane_on = _asserted(df, dev["chicane_on"])
        chicane_off = _asserted(df, dev["chicane_off"])
        seeded = crystal_in & chicane_on
        sase = crystal_out & chicane_off
        phase = crystal_out & chicane_on & ~seeded  # crystal OUT & chicane ON
        states[seeded], classes[seeded] = "Seeded (device)", SELF_SEED
        states[sase], classes[sase] = "SASE (device)", SASE
        states[phase], classes[phase] = "Phase Shifter (device)", PHASE_SHIFT
    else:  # SXR: all optics out = SASE; grating/slit inserted = seeded family
        grating_in = _asserted(df, dev["grating_in"])
        optics_out = (
            _asserted(df, dev["grating_out"])
            & _asserted(df, dev["m2_out"])
            & _asserted(df, dev["m3_out"])
        )
        slit_in = _asserted(df, dev["slit_in"])
        slit_sw2 = (
            _asserted(df, dev["slit_sw2"]) if dev["slit_sw2"] in df.columns else np.zeros(n, bool)
        )
        sase = optics_out & _asserted(df, dev["slit_out"])
        seeded = grating_in  # grating/M1 inserted
        slit_mode = slit_in & optics_out
        delay = slit_sw2 & optics_out
        seed_family = (seeded | slit_mode | delay) & ~sase
        states[sase], classes[sase] = "SASE (device)", SASE
        states[seed_family], classes[seed_family] = "Seeded (device)", SELF_SEED

    return (
        pd.Series(states, index=df.index, dtype=object),
        pd.Series(classes, index=df.index, dtype=object),
    )


def add_mode_pv_flags(df: pd.DataFrame, *, line: str) -> pd.DataFrame:
    """Add mode-PV flag columns to a wide archiver frame, from whichever source is present.

    Adds ``mode_pv_state`` (raw label), ``mode_pv_class`` (canonical
    sase/self_seed/phase_shift/undefined), ``seeding_inserted``, ``sase_confirmed`` and
    ``phase_shift_confirmed`` (bool). Source precedence:

    1. the MPS **device** limit switches (:func:`_reconstruct_from_devices`) when present --
       richer, splits phase_shift out of SASE on HXR;
    2. else the **mbbi** enum column (:func:`_decode`);
    3. else no source -> every row ``absent`` and all booleans ``False`` (a safe no-op on the
       pre-re-pull corpus, so callers can run unconditionally).
    """
    out = df.copy()
    if has_mode_devices(out, line):
        states, classes = _reconstruct_from_devices(out, line)
    elif has_mode_pv(out, line):
        states, classes = _decode(out[mode_pv_for(line)], line)
    else:
        out[MODE_PV_STATE] = ABSENT
        out[MODE_PV_CLASS] = ABSENT
        out[SEEDING_INSERTED] = False
        out[SASE_CONFIRMED] = False
        out[PHASE_SHIFT_CONFIRMED] = False
        return out

    out[MODE_PV_STATE] = states
    out[MODE_PV_CLASS] = classes
    out[SEEDING_INSERTED] = classes == SELF_SEED
    out[SASE_CONFIRMED] = classes == SASE
    out[PHASE_SHIFT_CONFIRMED] = classes == PHASE_SHIFT
    return out
