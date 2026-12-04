"""
Validates the jamming detector two ways:
  1. False-alarm check: calibrate on wp5, score the untouched, real wp7 --
     confirm it does NOT fire pervasively on the sensor's natural ~4.7%
     background dropout rate (that would mean it's just re-detecting noise).
  2. Sensitivity check: inject a SYNTHETIC sustained jamming block into a
     copy of wp7 and confirm the detector flags that block specifically.
"""
import json
import os

from jamming_detector import JammingDetector, inject_synthetic_jamming, _windowed_degraded_fraction, _degraded_mask

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_REPO_ROOT = os.path.dirname(_THIS_DIR)
DATA = os.path.join(_REPO_ROOT, "data", "waypoint_injection")
WP5_GPS = os.path.join(DATA, "mission_2_wp_23_attack_add_wp_5_alt_0005_gps.csv")
WP7_GPS = os.path.join(DATA, "mission_2_wp_23_attack_add_wp_7_alt_0001_gps.csv")


def main():
    det = JammingDetector(margin_rows=3)
    threshold = det.calibrate(WP5_GPS)
    print(f"Calibrated on wp5 (real data): background median={det.calib_median:.3f}, "
          f"worst normal window={det.calib_max:.3f}, threshold={threshold:.3f}")

    # 1. False-alarm check: real, untouched wp7
    real_result = det.score(WP7_GPS)
    print(f"\n[1] Real wp7 (untouched): {len(real_result.flagged_indices)}/{real_result.num_windows} "
          f"windows flagged ({100*len(real_result.flagged_indices)/real_result.num_windows:.1f}%)")
    print(f"    Flagged indices: {real_result.flagged_indices}")

    # 2. Sensitivity check: synthetic jamming block injected into a copy of wp7
    df_synth, start_row, end_row = inject_synthetic_jamming(WP7_GPS, start_frac=0.55, duration_frac=0.06)
    degraded = _degraded_mask(df_synth)
    fracs = _windowed_degraded_fraction(degraded, det.window_size, det.overlap)
    flagged_synth = (fracs > det.threshold)
    stride = det.window_size - det.overlap
    expected_windows = [i for i in range(len(fracs))
                         if not (i * stride + det.window_size < start_row or i * stride > end_row)]

    print(f"\n[2] Synthetic jamming block injected: rows {start_row}-{end_row} "
          f"({100*(end_row-start_row)/len(df_synth):.1f}% of mission)")
    print(f"    Windows overlapping the injected block: {expected_windows}")
    print(f"    Windows flagged by detector: {flagged_synth.nonzero()[0].tolist()}")
    hit = set(expected_windows) & set(flagged_synth.nonzero()[0].tolist())
    print(f"    Overlap-window recall: {len(hit)}/{len(expected_windows)} "
          f"({100*len(hit)/max(1,len(expected_windows)):.0f}%)")

    out = {
        "note": "No real jamming event exists in the provided dataset; both missions show a "
                "~4.7-4.8% background GPS-dropout rate uniformly across the whole flight, which "
                "is simulator sensor noise, not an attack. This detector is calibrated to that "
                "background rate. The sensitivity check below uses a clearly synthetic, injected "
                "jamming block since no real one is available to test against.",
        "calibration": {"source": "wp5 (real)", "median": det.calib_median, "worst_normal_window": det.calib_max,
                         "margin_rows": det.margin_rows, "threshold": det.threshold},
        "false_alarm_check_real_wp7": {
            "num_windows": real_result.num_windows,
            "num_flagged": len(real_result.flagged_indices),
            "flagged_fraction": len(real_result.flagged_indices) / real_result.num_windows,
            "flagged_indices": real_result.flagged_indices,
        },
        "sensitivity_check_synthetic_jamming": {
            "injected_row_range": [start_row, end_row],
            "injected_fraction_of_mission": (end_row - start_row) / len(df_synth),
            "windows_overlapping_injection": expected_windows,
            "windows_flagged": flagged_synth.nonzero()[0].tolist(),
            "overlap_recall": len(hit) / max(1, len(expected_windows)),
        },
    }
    with open(os.path.join(_THIS_DIR, "jamming_detector_eval_results.json"), "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nSaved {os.path.join(_THIS_DIR, 'jamming_detector_eval_results.json')}")


if __name__ == "__main__":
    main()
