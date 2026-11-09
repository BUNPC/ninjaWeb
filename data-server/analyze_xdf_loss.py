"""
Offline transport-loss check for a recorded XDF (LabRecorder) file.
===================================================================

Companion to lsl_loss_checker.py: instead of checking a live stream, this reads
a saved .xdf and verifies that the ninjaNIRS_Data stream's channel 0
(sample_index) arrived with no gaps -- i.e. that no scan row was dropped
anywhere in the Pi -> Wi-Fi -> LabRecorder chain. It cross-checks channel 1
(frame_count, packet-level) and any separate frame-count marker stream.

A gap in sample_index == lost data. The exit code is 0 on no loss, 1 on loss,
so this can be dropped into a script or CI check.

Requires:  pip install pyxdf numpy

Usage
    python analyze_xdf_loss.py recording.xdf
    python analyze_xdf_loss.py recording.xdf --stream ninjaNIRS_Data
    python analyze_xdf_loss.py recording.xdf --marker ninjaNIRS_FrameCount
"""

import argparse
import sys

import numpy as np
import pyxdf


def sinfo(stream, key, default=None):
    """Pull a scalar out of pyxdf's list-wrapped info dict."""
    v = stream["info"].get(key, [default])
    return v[0] if isinstance(v, list) else v


def channel_labels(stream):
    try:
        chans = stream["info"]["desc"][0]["channels"][0]["channel"]
        return [c["label"][0] for c in chans]
    except Exception:
        return []


def find_stream(streams, name):
    return next((s for s in streams if sinfo(s, "name") == name), None)


def analyze_index(idx, label, timestamps=None):
    """Check a monotonic-by-1 index for gaps. Returns (missing, n_gaps, n_resets)."""
    idx = np.rint(np.asarray(idx, dtype=np.float64)).astype(np.int64)
    n = idx.size
    print(f"  [{label}]")
    if n == 0:
        print("      no samples")
        return 0, 0, 0

    diff = np.diff(idx)
    gap_mask = diff > 1
    reset_mask = diff <= 0
    missing = int(np.sum(diff[gap_mask] - 1))
    n_gaps = int(np.sum(gap_mask))
    n_resets = int(np.sum(reset_mask))
    span = int(idx[-1] - idx[0] + 1)
    largest = int(diff.max() - 1) if diff.size and diff.max() > 1 else 0

    print(f"      samples received : {n}")
    print(f"      index span       : {span}   (first={int(idx[0])}, last={int(idx[-1])})")
    print(f"      missing rows     : {missing}")
    print(f"      gap events       : {n_gaps}")
    if n_gaps:
        locs = np.where(gap_mask)[0]
        t0 = float(timestamps[0]) if timestamps is not None and len(timestamps) else None
        for i in locs[:10]:
            when = ""
            if t0 is not None:
                when = f"  @ t={float(timestamps[i + 1]) - t0:.1f}s"
            print(f"          gap: {int(diff[i] - 1)} missing after index {int(idx[i])}{when}")
        if len(locs) > 10:
            print(f"          ... and {len(locs) - 10} more")
        print(f"      largest gap      : {largest} rows")
    print(f"      backward/dupes   : {n_resets}")
    return missing, n_gaps, n_resets


def main():
    ap = argparse.ArgumentParser(description="Transport-loss check on a recorded XDF file")
    ap.add_argument("xdf_path", help="path to the .xdf recording")
    ap.add_argument("--stream", default="ninjaNIRS_Data", help="data stream name")
    ap.add_argument("--marker", default="ninjaNIRS_FrameCount", help="frame-count marker stream name")
    args = ap.parse_args()

    print(f"Loading {args.xdf_path}\n")
    try:
        streams, _ = pyxdf.load_xdf(args.xdf_path, dejitter_timestamps=True)
    except Exception as e:
        print(f"Failed to load XDF: {e}")
        sys.exit(2)

    print(f"Found {len(streams)} stream(s):")
    for s in streams:
        ts = np.asarray(s["time_stamps"], dtype=np.float64)
        ns = ts.size
        dur = (ts[-1] - ts[0]) if ns > 1 else 0.0
        eff = (ns / dur) if dur > 0 else 0.0
        print(f"  - '{sinfo(s,'name')}'  type={sinfo(s,'type')}  "
              f"ch={int(sinfo(s,'channel_count',0))}  "
              f"nominal={float(sinfo(s,'nominal_srate',0)):.3f}Hz  "
              f"samples={ns}  dur={dur:.1f}s  effective={eff:.3f}Hz")
    print()

    data = find_stream(streams, args.stream)
    if data is None:
        print(f"!! No '{args.stream}' stream in this file.")
        print("   Stream names present:", [sinfo(s, "name") for s in streams])
        sys.exit(2)

    x = np.asarray(data["time_series"])
    ts = np.asarray(data["time_stamps"], dtype=np.float64)
    labels = channel_labels(data)
    dur = (ts[-1] - ts[0]) if ts.size > 1 else 0.0

    print("=" * 64)
    print(f" {args.stream}  (payload transport test)")
    print("=" * 64)
    print(f"  channel_count : {x.shape[1]}   (expected 2 + n_channels)")
    if labels:
        print(f"  ch0,ch1 labels: {labels[:2]}")
    print(f"  duration      : {dur:.1f} s")
    print(f"  effective rate: {x.shape[0] / dur if dur > 0 else 0:.3f} Hz "
          f"(nominal {float(sinfo(data, 'nominal_srate', 0)):.3f} Hz)\n")

    if x.shape[1] < 2:
        print("!! Stream has < 2 channels; expected ch0=sample_index, ch1=frame_count.")
        sys.exit(2)

    missing, n_gaps, _ = analyze_index(x[:, 0], "ch0 sample_index  -> ROW-LEVEL LOSS", ts)

    fc = np.rint(x[:, 1].astype(np.float64)).astype(np.int64)
    fc_unique = fc[np.concatenate(([True], np.diff(fc) != 0))]  # collapse per-packet repeats
    print()
    analyze_index(fc_unique, "ch1 frame_count   -> PACKET-LEVEL LOSS")

    ndata = x.shape[1] - 2
    with np.errstate(invalid="ignore"):
        nan_frac = float(np.isnan(x[:, 2:]).mean()) if ndata > 0 else float("nan")
    print(f"\n  data channels    : {ndata}")
    print(f"  NaN fraction     : {nan_frac:.3f}  (some NaN is normal for unused meas-list slots)")

    marker = find_stream(streams, args.marker)
    if marker is not None:
        print("\n" + "=" * 64)
        print(f" {args.marker}  (frame-count marker, for reference)")
        print("=" * 64)
        analyze_index(np.asarray(marker["time_series"]).ravel(),
                      "frame_count marker",
                      np.asarray(marker["time_stamps"], dtype=np.float64))

    print("\n" + "=" * 64)
    if missing == 0 and n_gaps == 0:
        print(f" VERDICT ({args.stream}, row-level): NO LOSS")
        code = 0
    else:
        print(f" VERDICT ({args.stream}, row-level): LOSS DETECTED "
              f"-- {missing} rows in {n_gaps} gaps")
        code = 1
    print("=" * 64)
    sys.exit(code)


if __name__ == "__main__":
    main()
