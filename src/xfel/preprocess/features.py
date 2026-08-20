"""Per-line model-input PV lists and the regression target -- single source of truth.

provenance: HXR transcribed verbatim from LCLS_FEL_modeling/train_fel_model.py plus that
repo's ``quad_mapping.csv``. SXR asserted 2026-07-22 from scripts/probes/probe_sxr_features.py --
every soft-line PV confirmed to exist + be archived in SXR-era windows (exact archiver
probes, not the flaky name service); it reuses the line-invariant groups verbatim and adds
UNDS/soft-line equivalents. Both line targets (HXR gas detector, SXR GMD) are confirmed.
"""

from __future__ import annotations

from typing import Final

from xfel.core.beamlines import HXR, SXR

__all__ = ["TARGET", "TARGETS", "target_for", "FEATURE_GROUPS", "FEATURE_SETS", "feature_list"]

# Per-line regression target -- read from the ``Beamline`` registry (the single source of
# truth). HXR = FEE1 gas-detector pulse energy; SXR = the GMD (soft line has no gas
# detector). EM2K0:XGMD is the 2nd SXR detector, not the primary target.
TARGETS: Final[dict[str, str]] = {HXR.name: HXR.target_pv, SXR.name: SXR.target_pv}

# Backward-compatible HXR default (production paths use target_for(line); synthetic tests
# use this as a generic single-output column name).
TARGET: Final[str] = TARGETS["HXR"]


def target_for(line: str) -> str:
    """Return the regression-target PV for ``line`` ("HXR"/"SXR")."""
    try:
        return TARGETS[line]
    except KeyError:
        raise KeyError(
            f"No target defined for line {line!r}; known lines: {sorted(TARGETS)}"
        ) from None


_QUADS: list[str] = [
    "QUAD:LI21:211:BACT",
    "QUAD:LI21:221:BACT",
    "QUAD:LI21:243:BACT",
    "QUAD:LI21:251:BACT",
    "QUAD:LI21:271:BACT",
    "QUAD:LI21:335:BACT",
    "QUAD:LI24:713:BACT",
    "QUAD:LI24:740:BACT",
    "QUAD:LI24:860:BACT",
    "QUAD:LI24:892:BACT",
    "QUAD:LI24:902:BACT",
    "QUAD:CLTH:140:BACT",
    "QUAD:CLTH:170:BACT",
    "QUAD:BSYH:445:BACT",
    "QUAD:LTUH:285:BACT",
    "QUAD:LTUH:295:BACT",
    "QUAD:LTUH:385:BACT",
    "QUAD:LTUH:395:BACT",
    "QUAD:LTUH:440:BACT",
    "QUAD:LTUH:460:BACT",
    "QUAD:LTUH:485:BACT",
    "QUAD:LTUH:495:BACT",
    "QUAD:LTUH:585:BACT",
    "QUAD:LTUH:595:BACT",
    "QUAD:LTUH:665:BACT",
    "QUAD:DMPH:300:BACT",
    "QUAD:DMPH:380:BACT",
    "QUAD:DMPH:500:BACT",
    "QUAD:DMPH:600:BACT",
    "QUAD:BSYH:465:BACT",
    "QUAD:BSYH:640:BACT",
    "QUAD:BSYH:735:BACT",
    "QUAD:BSYH:910:BACT",
    "QUAD:LTUH:110:BACT",
    "QUAD:LTUH:120:BACT",
    "QUAD:LTUH:180:BACT",
    "QUAD:LTUH:190:BACT",
    "QUAD:LTUH:130:BACT",
    "QUAD:LTUH:150:BACT",
    "QUAD:LTUH:170:BACT",
    "QUAD:LTUH:350:BACT",
    "QUAD:LTUH:450:BACT",
    "QUAD:LTUH:550:BACT",
    "QUAD:LTUH:290:BACT",
    "QUAD:LTUH:390:BACT",
    "QUAD:LTUH:490:BACT",
    "QUAD:LTUH:590:BACT",
    "QUAD:LTUH:250:BACT",
    "QUAD:LTUH:620:BACT",
    "QUAD:LTUH:640:BACT",
    "QUAD:LTUH:660:BACT",
    "QUAD:LTUH:680:BACT",
    "QUAD:LTUH:720:BACT",
    "QUAD:LTUH:730:BACT",
    "QUAD:LTUH:740:BACT",
    "QUAD:LTUH:750:BACT",
    "QUAD:LTUH:760:BACT",
    "QUAD:LTUH:770:BACT",
    "QUAD:LTUH:820:BACT",
    "QUAD:LTUH:840:BACT",
    "QUAD:LTUH:860:BACT",
    "QUAD:LTUH:880:BACT",
    "QUAD:UNDH:1380:BACT",
    "QUAD:UNDH:1480:BACT",
    "QUAD:UNDH:1580:BACT",
    "QUAD:UNDH:1680:BACT",
    "QUAD:UNDH:1780:BACT",
    "QUAD:UNDH:1880:BACT",
    "QUAD:UNDH:1980:BACT",
    "QUAD:UNDH:2080:BACT",
    "QUAD:UNDH:2180:BACT",
    "QUAD:UNDH:2280:BACT",
    "QUAD:UNDH:2380:BACT",
    "QUAD:UNDH:2480:BACT",
    "QUAD:UNDH:2580:BACT",
    "QUAD:UNDH:2680:BACT",
    "QUAD:UNDH:2780:BACT",
    "QUAD:UNDH:2880:BACT",
    "QUAD:UNDH:2980:BACT",
    "QUAD:UNDH:3080:BACT",
    "QUAD:UNDH:3180:BACT",
    "QUAD:UNDH:3280:BACT",
    "QUAD:UNDH:3380:BACT",
    "QUAD:UNDH:3480:BACT",
    "QUAD:UNDH:3580:BACT",
    "QUAD:UNDH:3680:BACT",
    "QUAD:UNDH:3780:BACT",
    "QUAD:UNDH:3880:BACT",
    "QUAD:UNDH:3980:BACT",
    "QUAD:UNDH:4080:BACT",
    "QUAD:UNDH:4180:BACT",
    "QUAD:UNDH:4280:BACT",
    "QUAD:UNDH:4380:BACT",
    "QUAD:UNDH:4480:BACT",
    "QUAD:UNDH:4580:BACT",
    "QUAD:UNDH:4680:BACT",
    "QUAD:LI21:201:BACT",
    "QUAD:LI21:301:BACT",
    "QUAD:LI24:701:BACT",
    "QUAD:LI21:401:BACT",
    "QUAD:LI21:501:BACT",
    "QUAD:LI21:601:BACT",
    "QUAD:LI21:701:BACT",
    "QUAD:LI21:801:BACT",
    "QUAD:LI21:901:BACT",
    "QUAD:LI22:201:BACT",
    "QUAD:LI22:301:BACT",
    "QUAD:LI22:401:BACT",
    "QUAD:LI22:501:BACT",
    "QUAD:LI22:601:BACT",
    "QUAD:LI22:701:BACT",
    "QUAD:LI22:801:BACT",
    "QUAD:LI22:901:BACT",
    "QUAD:LI23:201:BACT",
    "QUAD:LI23:301:BACT",
    "QUAD:LI23:401:BACT",
    "QUAD:LI23:501:BACT",
    "QUAD:LI23:601:BACT",
    "QUAD:LI23:701:BACT",
    "QUAD:LI23:801:BACT",
    "QUAD:LI23:901:BACT",
    "QUAD:LI24:201:BACT",
    "QUAD:LI24:301:BACT",
    "QUAD:LI24:401:BACT",
    "QUAD:LI24:501:BACT",
    "QUAD:LI24:601:BACT",
    "QUAD:LI24:702:BACT",
    "QUAD:LI24:901:BACT",
    "QUAD:LI25:201:BACT",
    "QUAD:LI25:301:BACT",
    "QUAD:LI25:401:BACT",
    "QUAD:LI25:501:BACT",
    "QUAD:LI25:601:BACT",
    "QUAD:LI25:701:BACT",
    "QUAD:LI25:801:BACT",
    "QUAD:LI25:901:BACT",
    "QUAD:LI26:201:BACT",
    "QUAD:LI26:301:BACT",
    "QUAD:LI26:401:BACT",
    "QUAD:LI26:501:BACT",
    "QUAD:LI26:601:BACT",
    "QUAD:LI26:701:BACT",
    "QUAD:LI26:801:BACT",
    "QUAD:LI26:901:BACT",
    "QUAD:LI27:201:BACT",
    "QUAD:LI27:301:BACT",
    "QUAD:LI27:401:BACT",
    "QUAD:LI27:501:BACT",
    "QUAD:LI27:601:BACT",
    "QUAD:LI27:701:BACT",
    "QUAD:LI27:801:BACT",
    "QUAD:LI27:901:BACT",
    "QUAD:LI28:201:BACT",
    "QUAD:LI28:301:BACT",
    "QUAD:LI28:401:BACT",
    "QUAD:LI28:501:BACT",
    "QUAD:LI28:601:BACT",
    "QUAD:LI28:701:BACT",
    "QUAD:LI28:801:BACT",
    "QUAD:LI28:901:BACT",
    "QUAD:LI29:201:BACT",
    "QUAD:LI29:301:BACT",
    "QUAD:LI29:401:BACT",
    "QUAD:LI29:501:BACT",
    "QUAD:LI29:601:BACT",
    "QUAD:LI29:701:BACT",
    "QUAD:LI29:801:BACT",
    "QUAD:LI29:901:BACT",
    "QUAD:LI30:201:BACT",
    "QUAD:LI30:301:BACT",
    "QUAD:LI30:401:BACT",
    "QUAD:LI30:501:BACT",
    "QUAD:LI30:601:BACT",
    "QUAD:LI30:701:BACT",
    "QUAD:LI30:801:BACT",
    "QUAD:IN20:631:BACT",
    "QUAD:IN20:651:BACT",
    "QUAD:IN20:731:BACT",
    "QUAD:IN20:771:BACT",
    "QUAD:IN20:781:BACT",
    "QUAD:LI21:131:BACT",
    "QUAD:LI21:161:BACT",
    "QUAD:LI21:278:BACT",
    "QUAD:LI21:315:BACT",
    "SOLN:IN20:121:BACT",
    "SOLN:IN20:311:BACT",
    "QUAD:IN20:121:BACT",
    "QUAD:IN20:122:BACT",
    "QUAD:IN20:361:BACT",
    "QUAD:IN20:371:BACT",
    "QUAD:IN20:425:BACT",
    "QUAD:IN20:441:BACT",
    "QUAD:IN20:511:BACT",
    "QUAD:IN20:525:BACT",
]

_RF_AMPLS: list[str] = [
    "ACCL:LI21:1:L1S_S_AV",
    "ACCL:LI21:180:L1X_S_AV",
    "ACCL:LI22:1:ADES",
    "ACCL:LI25:1:ADES",
]

_RF_PHASES: list[str] = [
    "ACCL:LI21:1:L1S_S_PV",
    "ACCL:LI21:180:L1X_S_PV",
    "ACCL:LI22:1:PDES",
    "ACCL:LI25:1:PDES",
]

_VCC_PROFILE: list[str] = [
    "CAMR:IN20:186:XRMS",
    "CAMR:IN20:186:YRMS",
]

_BLEN: list[str] = [
    "BLEN:LI21:265:AIMAX1H",
    "BLEN:LI24:886:BIMAX1H",
]

_BCHARGE: list[str] = [
    "SIOC:SYS0:ML00:CALC038",
    "SIOC:SYS0:ML00:CALC252",
]

_HXR_ENERGY: list[str] = [
    "BEND:DMPH:400:BACT",
    "SIOC:SYS0:ML00:AO627",
]

_UNDH_CORR_X: list[str] = [
    "XCOR:UNDH:1380:BACT",
    "XCOR:UNDH:1480:BACT",
    "XCOR:UNDH:1580:BACT",
    "XCOR:UNDH:1680:BACT",
    "XCOR:UNDH:1780:BACT",
    "XCOR:UNDH:1880:BACT",
    "XCOR:UNDH:1980:BACT",
    "XCOR:UNDH:2080:BACT",
    "XCOR:UNDH:2180:BACT",
    "XCOR:UNDH:2280:BACT",
    "XCOR:UNDH:2380:BACT",
    "XCOR:UNDH:2480:BACT",
    "XCOR:UNDH:2580:BACT",
    "XCOR:UNDH:2680:BACT",
    "XCOR:UNDH:2780:BACT",
    "XCOR:UNDH:2880:BACT",
    "XCOR:UNDH:2980:BACT",
    "XCOR:UNDH:3080:BACT",
    "XCOR:UNDH:3180:BACT",
    "XCOR:UNDH:3280:BACT",
    "XCOR:UNDH:3380:BACT",
    "XCOR:UNDH:3480:BACT",
    "XCOR:UNDH:3580:BACT",
    "XCOR:UNDH:3680:BACT",
    "XCOR:UNDH:3780:BACT",
    "XCOR:UNDH:3880:BACT",
    "XCOR:UNDH:3980:BACT",
    "XCOR:UNDH:4080:BACT",
    "XCOR:UNDH:4180:BACT",
    "XCOR:UNDH:4280:BACT",
    "XCOR:UNDH:4380:BACT",
    "XCOR:UNDH:4480:BACT",
    "XCOR:UNDH:4580:BACT",
    "XCOR:UNDH:4680:BACT",
    "XCOR:UNDH:4780:BACT",
]

_UNDH_CORR_Y: list[str] = [
    "YCOR:UNDH:1380:BACT",
    "YCOR:UNDH:1480:BACT",
    "YCOR:UNDH:1580:BACT",
    "YCOR:UNDH:1680:BACT",
    "YCOR:UNDH:1780:BACT",
    "YCOR:UNDH:1880:BACT",
    "YCOR:UNDH:1980:BACT",
    "YCOR:UNDH:2080:BACT",
    "YCOR:UNDH:2180:BACT",
    "YCOR:UNDH:2280:BACT",
    "YCOR:UNDH:2380:BACT",
    "YCOR:UNDH:2480:BACT",
    "YCOR:UNDH:2580:BACT",
    "YCOR:UNDH:2680:BACT",
    "YCOR:UNDH:2780:BACT",
    "YCOR:UNDH:2880:BACT",
    "YCOR:UNDH:2980:BACT",
    "YCOR:UNDH:3080:BACT",
    "YCOR:UNDH:3180:BACT",
    "YCOR:UNDH:3280:BACT",
    "YCOR:UNDH:3380:BACT",
    "YCOR:UNDH:3480:BACT",
    "YCOR:UNDH:3580:BACT",
    "YCOR:UNDH:3680:BACT",
    "YCOR:UNDH:3780:BACT",
    "YCOR:UNDH:3880:BACT",
    "YCOR:UNDH:3980:BACT",
    "YCOR:UNDH:4080:BACT",
    "YCOR:UNDH:4180:BACT",
    "YCOR:UNDH:4280:BACT",
    "YCOR:UNDH:4380:BACT",
    "YCOR:UNDH:4480:BACT",
    "YCOR:UNDH:4580:BACT",
    "YCOR:UNDH:4680:BACT",
    "YCOR:UNDH:4780:BACT",
]

_UNDH_SHIFTER: list[str] = [
    "PHAS:UNDH:1495:GapAct",
    "PHAS:UNDH:1595:GapAct",
    "PHAS:UNDH:1695:GapAct",
    "PHAS:UNDH:1795:GapAct",
    "PHAS:UNDH:1895:GapAct",
    "PHAS:UNDH:1995:GapAct",
    "PHAS:UNDH:2095:GapAct",
    "PHAS:UNDH:2295:GapAct",
    "PHAS:UNDH:2395:GapAct",
    "PHAS:UNDH:2495:GapAct",
    "PHAS:UNDH:2595:GapAct",
    "PHAS:UNDH:2695:GapAct",
    "PHAS:UNDH:2795:GapAct",
    "PHAS:UNDH:2995:GapAct",
    "PHAS:UNDH:3095:GapAct",
    "PHAS:UNDH:3195:GapAct",
    "PHAS:UNDH:3295:GapAct",
    "PHAS:UNDH:3395:GapAct",
    "PHAS:UNDH:3495:GapAct",
    "PHAS:UNDH:3595:GapAct",
    "PHAS:UNDH:3695:GapAct",
    "PHAS:UNDH:3795:GapAct",
    "PHAS:UNDH:3895:GapAct",
    "PHAS:UNDH:3995:GapAct",
    "PHAS:UNDH:4095:GapAct",
    "PHAS:UNDH:4195:GapAct",
    "PHAS:UNDH:4295:GapAct",
    "PHAS:UNDH:4395:GapAct",
    "PHAS:UNDH:4495:GapAct",
    "PHAS:UNDH:4595:GapAct",
    "PHAS:UNDH:4695:GapAct",
]

_UNDH_GAP: list[str] = [
    "USEG:UNDH:1450:GapAct",
    "USEG:UNDH:1550:GapAct",
    "USEG:UNDH:1650:GapAct",
    "USEG:UNDH:1750:GapAct",
    "USEG:UNDH:1850:GapAct",
    "USEG:UNDH:1950:GapAct",
    "USEG:UNDH:2050:GapAct",
    "USEG:UNDH:2250:GapAct",
    "USEG:UNDH:2350:GapAct",
    "USEG:UNDH:2450:GapAct",
    "USEG:UNDH:2550:GapAct",
    "USEG:UNDH:2650:GapAct",
    "USEG:UNDH:2750:GapAct",
    "USEG:UNDH:2950:GapAct",
    "USEG:UNDH:3050:GapAct",
    "USEG:UNDH:3150:GapAct",
    "USEG:UNDH:3250:GapAct",
    "USEG:UNDH:3350:GapAct",
    "USEG:UNDH:3450:GapAct",
    "USEG:UNDH:3550:GapAct",
    "USEG:UNDH:3650:GapAct",
    "USEG:UNDH:3750:GapAct",
    "USEG:UNDH:3850:GapAct",
    "USEG:UNDH:3950:GapAct",
    "USEG:UNDH:4050:GapAct",
    "USEG:UNDH:4150:GapAct",
    "USEG:UNDH:4250:GapAct",
    "USEG:UNDH:4350:GapAct",
    "USEG:UNDH:4450:GapAct",
    "USEG:UNDH:4550:GapAct",
    "USEG:UNDH:4650:GapAct",
    "USEG:UNDH:4750:GapAct",
]

# --- SXR (soft-line) groups -----------------------------------------------------------
# ASSERTED 2026-07-22 from scripts/probes/probe_sxr_features.py: every PV below was confirmed to
# EXIST + be ARCHIVED in both an SXR-era 2022 and 2024 window (exact archiver probes, NOT
# the flaky name service). Segment numbers are listed explicitly so they diff cleanly
# against the probe CSV. Naming reality: UNDS=soft (vs UNDH=hard); soft undulator K is the
# native KAct readback (not GapAct); diagnostics sit at x80, the segment K at x50, phase
# shifters at x70. Dead/empty segments dropped: USEG 2150/2250/2350 (no data),
# 2450/2550 (registered but empty), 3550 (absent); PHAS 3570/4770 (absent); QUAD:UNDS 4880.
_SXR_CLTS_QUADS: list[str] = [
    f"QUAD:CLTS:{s}:BACT" for s in (420, 450, 470, 500, 510, 530, 540, 570, 590, 620)
]
_SXR_BSYS_QUADS: list[str] = [f"QUAD:BSYS:{s}:BACT" for s in (820, 865)]
_SXR_LTUS_QUADS: list[str] = [
    f"QUAD:LTUS:{s}:BACT"
    for s in (
        110,
        120,
        150,
        180,
        235,
        270,
        300,
        345,
        370,
        430,
        450,
        470,
        500,
        510,
        540,
        550,
        560,
        570,
        580,
        620,
        640,
        660,
        665,
        680,
        720,
        725,
        730,
        740,
        750,
        760,
        772,
        780,
        820,
        840,
        860,
        880,
    )
]
_UNDS_QUADS: list[str] = [f"QUAD:UNDS:{s}:BACT" for s in range(2680, 4781, 100)]
_UNDS_CORR_X: list[str] = [f"XCOR:UNDS:{s}:BACT" for s in range(2680, 4781, 100)]
_UNDS_CORR_Y: list[str] = [f"YCOR:UNDS:{s}:BACT" for s in range(2680, 4781, 100)]
_UNDS_SHIFTER: list[str] = [
    f"PHAS:UNDS:{s}:GapAct"
    for s in range(2670, 4771, 100)
    if s not in (3570, 4770)  # not archived
]
_UNDS_GAP: list[str] = [
    f"USEG:UNDS:{s}:KAct"
    for s in range(2650, 4751, 100)
    if s != 3550  # not archived
]
# Soft dump field (beam energy) + SXR photon energy eV -- analogs of _HXR_ENERGY
# (BEND:DMPH:400 + SIOC:SYS0:ML00:AO627). AO628 verified as the soft readback (~290 eV
# live vs AO627's ~8.3 keV); AO629/AO547 were dead (constant 0).
_SXR_ENERGY: list[str] = ["BEND:DMPS:400:BACT", "SIOC:SYS0:ML00:AO628"]

# RF and bunch-length are NOT line-invariant (corrected by Matt Gibbs, 2026-07-24). LCLS
# multiplexes the linac pulse-by-pulse to interleave HXR + SXR users, and the RF controllers
# hold a DIFFERENT setpoint per beam code. The archiver can't sample pulse-by-pulse, so there
# are beam-code-specific PVs; the UN-suffixed names in _RF_AMPLS/_RF_PHASES/_BLEN return the
# HXR (beam code 1) value or a "random" 1 Hz sample -- i.e. for SXR shots they were feeding
# the wrong line's values in, "generally not correlated with the SXR gas energy monitor at
# all". Conventions differ per stage: L1S/L1X append `2`, L2/L3 use a `:SETDATA_1` suffix
# (index 1 IS the soft-line slot there), BLEN inserts `CUS`, and ACCL:LI25:1:PDES is the one
# genuine invariant (no pulse-by-pulse control on L3 phase). HXR keeps the un-suffixed names.
_SXR_RF_AMPLS: list[str] = [
    "ACCL:LI21:1:L1S_S_AV2",
    "ACCL:LI21:180:L1X_S_AV2",
    "ACCL:LI22:1:ADES:SETDATA_1",
    "ACCL:LI25:1:ADES:SETDATA_1",
]

_SXR_RF_PHASES: list[str] = [
    "ACCL:LI21:1:L1S_S_PV2",
    "ACCL:LI21:180:L1X_S_PV2",
    "ACCL:LI22:1:PDES:SETDATA_1",
    "ACCL:LI25:1:PDES",  # no pulse-by-pulse control on L3 phase -- shared with HXR
]

_SXR_BLEN: list[str] = [
    "BLEN:LI21:265:AIMAXCUS1H",
    "BLEN:LI24:886:BIMAXCUS1H",
]

# Injector + linac quads are LINE-INVARIANT (upstream of the hard/soft split): the SXR
# feature set reuses them verbatim. Derived by dropping the hard-line-specific areas from
# _QUADS -- order-preserving, and it never mutates _QUADS (so the HXR set is untouched).
_HARD_QUAD_AREAS: Final[tuple[str, ...]] = ("CLTH", "BSYH", "LTUH", "DMPH", "UNDH")
_INJECTOR_LINAC_QUADS: list[str] = [
    pv for pv in _QUADS if not any(f":{area}:" in pv for area in _HARD_QUAD_AREAS)
]

# Order matches the reference script's concatenation; exposed so callers reference a
# coherent subset (e.g. undulator gap PVs for taper detection) without re-hardcoding.
FEATURE_GROUPS: Final[dict[str, list[str]]] = {
    "quads": _QUADS,
    "rf_ampls": _RF_AMPLS,
    "rf_phases": _RF_PHASES,
    "vcc_profile": _VCC_PROFILE,
    "blen": _BLEN,
    "bcharge": _BCHARGE,
    "hxr_energy": _HXR_ENERGY,
    "undh_corr_x": _UNDH_CORR_X,
    "undh_corr_y": _UNDH_CORR_Y,
    "undh_shifter": _UNDH_SHIFTER,
    "undh_gap": _UNDH_GAP,
}

# Which HXR groups are LINE-INVARIANT (electron source + linac, upstream of the hard/soft
# split) vs HARD-LINE-SPECIFIC (undulator line + hard dump). The SXR feature set reuses the
# invariant groups verbatim and needs UNDS/soft-line equivalents of the specific ones.
#   invariant: vcc_profile, bcharge, and the LI*/IN20 injector-linac quads inside _QUADS
#              (NOT the LTUH/UNDH/DMPH/BSYH-hard quads).
#   hard-only: hxr_energy (DMPH dump), undh_corr_x/y, undh_shifter (PHAS:UNDH),
#              undh_gap (USEG:UNDH), and the LTUH/UNDH/DMPH quads.
#   beam-code-specific: rf_ampls, rf_phases, blen -- these LOOK invariant (same linac
#              hardware) but are multiplexed per beam code, so SXR needs its own suffixed
#              variants (_SXR_RF_AMPLS/_SXR_RF_PHASES/_SXR_BLEN). See their comment above.

# Per-line ordered input lists; "HXR" concatenates every group above.
FEATURE_SETS: Final[dict[str, list[str]]] = {
    "HXR": [
        *_QUADS,
        *_RF_AMPLS,
        *_RF_PHASES,
        *_VCC_PROFILE,
        *_BLEN,
        *_BCHARGE,
        *_HXR_ENERGY,
        *_UNDH_CORR_X,
        *_UNDH_CORR_Y,
        *_UNDH_SHIFTER,
        *_UNDH_GAP,
    ],
    # SXR (soft line): line-invariant groups reused verbatim (rf/vcc/blen/bcharge + the
    # injector-linac quads) + soft-line equivalents of the hard-specific groups, every PV
    # archiver-verified (see the SXR groups above). Mirrors HXR's group order.
    "SXR": [
        *_INJECTOR_LINAC_QUADS,
        *_SXR_RF_AMPLS,
        *_SXR_RF_PHASES,
        *_VCC_PROFILE,
        *_SXR_BLEN,
        *_BCHARGE,
        *_SXR_ENERGY,
        *_SXR_CLTS_QUADS,
        *_SXR_BSYS_QUADS,
        *_SXR_LTUS_QUADS,
        *_UNDS_QUADS,
        *_UNDS_CORR_X,
        *_UNDS_CORR_Y,
        *_UNDS_SHIFTER,
        *_UNDS_GAP,
    ],
}


def feature_list(line: str) -> list[str]:
    """Return a fresh copy of the model-input PV names for ``line`` (target excluded)."""
    try:
        return list(FEATURE_SETS[line])
    except KeyError:
        raise KeyError(
            f"No feature set defined for line {line!r}; known lines: {sorted(FEATURE_SETS)}."
        ) from None
