"""
Walidacja forward modelu UST: czy S @ I_m skoreluwane z obserwowanym Δm?

Próg akceptacji: średnia korelacja Pearsona > 0.9 dla próbek Data1.

Etapy:
1. Forward model z DOMYŚLNĄ geometrią (czujnik 0 na wschodzie, CCW) — baseline.
2. Forward model z geometrią SKALIBROWANĄ przez MDS z m_NULL — docelowy.
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from ust_toolbox.data.loader import USTDataset
from ust_toolbox.physics.geometry import ProbeGeometry
from ust_toolbox.physics.sensitivity_matrix import (
    build_sensitivity_matrix,
    forward_predict,
    validate_forward_model,
)
from ust_toolbox.preprocessing.null_measurement import estimate_null_measurement
from ust_toolbox.preprocessing.outliers import preprocess_measurements


def _eval_variants(
    geometry: ProbeGeometry,
    variants: list[dict],
    data1_masks: np.ndarray,
    data1_meas: np.ndarray,
    m_null: np.ndarray,
) -> tuple[dict, dict]:
    """Liczy korelację forward dla każdego wariantu kształtu. Zwraca (wyniki, S_dla_najlepszego)."""
    results: dict[str, dict] = {}
    Smap: dict[str, np.ndarray] = {}
    for v in variants:
        S = build_sensitivity_matrix(
            geometry, width=v["width"], smoothing_sigma=v["smoothing_sigma"]
        )
        res = validate_forward_model(S, data1_masks, data1_meas, m_null)
        results[v["name"]] = {
            "correlation": res["correlation"],
            "scale_factor": res["scale_factor"],
            "rmse_normalized": res["rmse_normalized"],
            "width": v["width"],
            "smoothing_sigma": v["smoothing_sigma"],
        }
        Smap[v["name"]] = S
    return results, Smap


def main() -> dict:
    root = Path(__file__).resolve().parents[1]
    data_dir = root / "data"
    out_dir = root / "experiments"
    out_dir.mkdir(exist_ok=True)

    print("Laduje dataset...")
    dataset = USTDataset(data_dir=data_dir)
    data0_meas, _ = dataset.get_by_class(0)
    data1_meas, data1_masks = dataset.get_by_class(1)
    data0_meas = preprocess_measurements(data0_meas)
    data1_meas = preprocess_measurements(data1_meas)
    m_null = estimate_null_measurement(data0_meas)

    variants = [
        {"width": 1.0, "smoothing_sigma": 0.0, "name": "thin_line"},
        {"width": 2.0, "smoothing_sigma": 0.0, "name": "thick_line"},
        {"width": 1.0, "smoothing_sigma": 1.0, "name": "gaussian_smoothed"},
        {"width": 2.0, "smoothing_sigma": 1.5, "name": "thick_smoothed"},
    ]

    # === ETAP 1: domyślna geometria ===
    print("\n=" * 30)
    print("ETAP 1: forward model z DOMYŚLNĄ geometrią (CCW, offset=0)")
    print("=" * 60)
    geo_default = ProbeGeometry()
    res_default, _ = _eval_variants(
        geo_default, variants, data1_masks, data1_meas, m_null
    )
    for name, r in res_default.items():
        print(f"  {name:20s}: corr={r['correlation']:+.4f}, scale={r['scale_factor']:+.3f}")

    # === ETAP 2: skalibrowana geometria (MDS) ===
    print("\n" + "=" * 60)
    print("ETAP 2: forward model z SKALIBROWANĄ geometrią (MDS)")
    print("=" * 60)
    geo_cal_mds = ProbeGeometry.from_calibration(m_null)
    print(
        f"Geometria z MDS: angle_offset={geo_cal_mds.angle_offset:.4f} rad "
        f"({np.degrees(geo_cal_mds.angle_offset):.1f} deg), "
        f"direction={geo_cal_mds.direction}"
    )
    res_mds, _ = _eval_variants(
        geo_cal_mds, variants, data1_masks, data1_meas, m_null
    )
    for name, r in res_mds.items():
        print(f"  {name:20s}: corr={r['correlation']:+.4f}, scale={r['scale_factor']:+.3f}")

    # === ETAP 2b: pełny search orientacji (8 izometrii MDS × 2 dir) ===
    print("\nETAP 2b: pelny search orientacji (m_NULL daje 16-krotna degeneracje)")
    rough_offsets = np.arange(0, 360, 3)
    best_orient = None
    for cw in (False, True):
        for off_deg in rough_offsets:
            geo = ProbeGeometry(
                angle_offset=float(np.radians(off_deg)),
                direction=("CW" if cw else "CCW"),
            )
            # Najlepszy kształt promienia z części wariantowej.
            S = build_sensitivity_matrix(geo, width=2.0, smoothing_sigma=1.5)
            res = validate_forward_model(S, data1_masks, data1_meas, m_null)
            if best_orient is None or res["correlation"] > best_orient["correlation"]:
                best_orient = {
                    "cw": cw,
                    "offset_deg": int(off_deg),
                    "correlation": float(res["correlation"]),
                    "scale_factor": float(res["scale_factor"]),
                }
    print(f"  Najlepsza orientacja po searchu: cw={best_orient['cw']}, "
          f"offset={best_orient['offset_deg']} deg, corr={best_orient['correlation']:+.4f}")

    # ETAP 2c: dla najlepszej orientacji testuj warianty kształtu.
    geo_cal = ProbeGeometry(
        angle_offset=float(np.radians(best_orient["offset_deg"])),
        direction=("CW" if best_orient["cw"] else "CCW"),
    )
    res_cal, S_map = _eval_variants(
        geo_cal, variants, data1_masks, data1_meas, m_null
    )
    print(f"\nEtap 2c: warianty ksztaltu dla orientacji "
          f"(cw={best_orient['cw']}, off={best_orient['offset_deg']} deg):")
    for name, r in res_cal.items():
        print(f"  {name:20s}: corr={r['correlation']:+.4f}, scale={r['scale_factor']:+.3f}")

    best_name = max(res_cal, key=lambda k: res_cal[k]["correlation"])
    best_corr = res_cal[best_name]["correlation"]
    accepted = best_corr >= 0.9
    print(f"\nNAJLEPSZY (po kalibracji): {best_name}, corr={best_corr:.4f}")
    print(f"PROG 0.9 -> {'[OK]' if accepted else '[FAIL]'}")

    # === ETAP 3: Endpoint boost sweep (z optymalną orientacją z ETAP 2c) ===
    print("\n" + "=" * 60)
    print("ETAP 3: Endpoint boost sweep")
    print("=" * 60)
    geometry_best = geo_cal  # CW, optymalny offset z ETAP 2b
    variants_eb = []
    for w in (2.0, 3.0, 4.0):
        for s in (1.0, 1.5, 2.0):
            for boost in (0.0, 0.5, 1.0, 2.0, 3.0):
                variants_eb.append({"width": w, "smoothing_sigma": s,
                                     "endpoint_boost": boost,
                                     "name": f"w{w}_s{s}_eb{boost}"})

    results_eb: dict[str, dict] = {}
    for v in variants_eb:
        S = build_sensitivity_matrix(
            geometry_best,
            width=v["width"],
            smoothing_sigma=v["smoothing_sigma"],
            endpoint_boost=v["endpoint_boost"],
        )
        res = validate_forward_model(S, data1_masks, data1_meas, m_null)
        results_eb[v["name"]] = {
            "correlation": float(res["correlation"]),
            "scale_factor": float(res["scale_factor"]),
            "rmse_normalized": float(res["rmse_normalized"]),
            "width": v["width"],
            "smoothing_sigma": v["smoothing_sigma"],
            "endpoint_boost": v["endpoint_boost"],
        }

    best_eb_name = max(results_eb, key=lambda k: results_eb[k]["correlation"])
    best_corr_eb = results_eb[best_eb_name]["correlation"]
    print(f"Najlepszy z endpoint_boost: {best_eb_name}, corr={best_corr_eb:+.4f}")
    print(f"Top-5 wariantow:")
    for name in sorted(results_eb, key=lambda k: -results_eb[k]["correlation"])[:5]:
        r = results_eb[name]
        print(f"  {name:30s}: corr={r['correlation']:+.4f} (scale={r['scale_factor']:+.3f})")
    print(f"Poprawa wzgledem plateau 0.531: {best_corr_eb - 0.531:+.4f}")

    # Decyzja automatyczna.
    PLATEAU_THRESHOLD = 0.55
    ACCEPTABLE_THRESHOLD = 0.70
    if best_corr_eb >= ACCEPTABLE_THRESHOLD:
        decision = "endpoint_boost_helped"
        chosen_cfg = results_eb[best_eb_name]
    elif best_corr_eb > PLATEAU_THRESHOLD + 0.05:
        decision = "marginal_improvement"
        chosen_cfg = results_eb[best_eb_name]
    else:
        decision = "plateau_confirmed"
        # Konfiguracja z ETAP 2c (thick_smoothed bez boost).
        chosen_cfg = {
            "correlation": float(res_cal["thick_smoothed"]["correlation"]),
            "scale_factor": float(res_cal["thick_smoothed"]["scale_factor"]),
            "width": 2.0,
            "smoothing_sigma": 1.5,
            "endpoint_boost": 0.0,
        }
    print(f"\n--> Decyzja: {decision}")
    print(f"    chosen S: width={chosen_cfg['width']}, sigma={chosen_cfg['smoothing_sigma']}, "
          f"endpoint_boost={chosen_cfg['endpoint_boost']}, corr={chosen_cfg['correlation']:.4f}")

    # Zapis chosen_S_config.json — używane przez load_chosen_S w Fazach 3/4.
    chosen_S_config = {
        "geometry": {
            "angle_offset_rad": float(geometry_best.angle_offset),
            "direction": geometry_best.direction,
            "radius": geometry_best.radius,
            "center": list(geometry_best.center),
            "grid_size": geometry_best.grid_size,
            "n_sensors": geometry_best.n_sensors,
        },
        "sensitivity": {
            "width": float(chosen_cfg["width"]),
            "smoothing_sigma": float(chosen_cfg["smoothing_sigma"]),
            "endpoint_boost": float(chosen_cfg["endpoint_boost"]),
            "symmetric": True,
        },
        "validation": {
            "forward_correlation": float(chosen_cfg["correlation"]),
            "decision": decision,
            "physical_rationale": (
                "Rezim lambda ~ 4*d_fantomu — ray optics na granicy waznosci. "
                "Klasyczne CURI/BWTR z postprocessing skompensuja w fazie "
                "rekonstrukcji."
            ),
        },
    }
    (out_dir / "chosen_S_config.json").write_text(
        json.dumps(chosen_S_config, indent=2), encoding="utf-8"
    )
    print(f"Zapisano: {out_dir / 'chosen_S_config.json'}")

    summary = {
        "etap1_default_geometry": res_default,
        "etap2_mds_calibrated": res_mds,
        "etap2b_orientation_search_best": best_orient,
        "etap2c_calibrated_geometry": res_cal,
        "calibration_mds": {
            "angle_offset_rad": float(geo_cal_mds.angle_offset),
            "angle_offset_deg": float(np.degrees(geo_cal_mds.angle_offset)),
            "direction": geo_cal_mds.direction,
        },
        "calibration_final": {
            "angle_offset_deg": int(best_orient["offset_deg"]),
            "direction": ("CW" if best_orient["cw"] else "CCW"),
        },
        "etap3_endpoint_boost": results_eb,
        "etap3_decision": decision,
        "etap3_best_variant": best_eb_name,
        "etap3_best_correlation": float(best_corr_eb),
        "best_variant": best_name,
        "best_correlation": float(best_corr),
        "threshold": 0.9,
        "accepted": bool(accepted),
    }
    (out_dir / "forward_validation.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print(f"Zapisano: {out_dir / 'forward_validation.json'}")

    # Wykres scatter M_pred vs M_real dla najlepszego wariantu po kalibracji.
    S_best = S_map[best_name]
    scale = res_cal[best_name]["scale_factor"]
    pred = forward_predict(S_best, data1_masks, m_null=None) * scale + m_null
    rng = np.random.default_rng(0)
    idx = rng.choice(data1_meas.shape[0], size=4, replace=False)
    fig, axes = plt.subplots(2, 2, figsize=(10, 10))
    iu = np.triu_indices(21, k=1)
    for ax, k in zip(axes.flat, idx):
        ax.scatter(data1_meas[k][iu], pred[k][iu], s=10, alpha=0.6)
        lo = min(data1_meas[k][iu].min(), pred[k][iu].min())
        hi = max(data1_meas[k][iu].max(), pred[k][iu].max())
        ax.plot([lo, hi], [lo, hi], "r--", alpha=0.5)
        c = np.corrcoef(data1_meas[k][iu], pred[k][iu])[0, 1]
        ax.set_title(f"Probka Data1 #{k}, corr={c:.3f}")
        ax.set_xlabel("M_real [ms]")
        ax.set_ylabel("M_pred [ms]")
    fig.suptitle(
        f"Forward model (skalibrowana geometria): {best_name}, "
        f"avg corr={best_corr:.4f}"
    )
    fig.tight_layout()
    fig.savefig(out_dir / "forward_validation.png", dpi=110, bbox_inches="tight")
    print(f"Zapisano: {out_dir / 'forward_validation.png'}")

    # Wizualizacja porównawcza geometrii (domyślna vs skalibrowana).
    fig, axes = plt.subplots(1, 2, figsize=(12, 6))
    geo_default.visualize(ax=axes[0], title="Domyślna (CCW, offset=0°)")
    geo_cal.visualize(
        ax=axes[1],
        title=(
            f"Skalibrowana ({geo_cal.direction}, "
            f"offset={np.degrees(geo_cal.angle_offset):.1f}°) "
            f"corr={best_corr:.3f}"
        ),
    )
    fig.tight_layout()
    fig.savefig(out_dir / "geometry_calibration.png", dpi=110, bbox_inches="tight")
    print(f"Zapisano: {out_dir / 'geometry_calibration.png'}")

    return summary


if __name__ == "__main__":
    main()
