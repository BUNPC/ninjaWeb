"""
LSL loss checker for the ninjaNIRS_Data stream  (transport test 1b, receiver)
=============================================================================

Run this on the OTHER computer (the one that will eventually do the recon). It
subscribes to the "ninjaNIRS_Data" stream from the Pi and verifies that
channel 0 (sample_index) arrives with no gaps -- i.e. that no scan row was
dropped in transit. A gap in the index == lost data.

What it measures
  * samples received vs. index span
  * missing rows (sum of index gaps) and gap events
  * largest gap, sender restarts, effective rate vs. nominal
  * a plain NO LOSS / LOSS DETECTED verdict

Requires (on the receiver):
    pip install pylsl numpy
    # plus liblsl itself -- Linux: `sudo apt install liblsl` or conda-forge;
    # Windows/mac: pylsl wheels usually bundle it.

Usage
    python lsl_loss_checker.py                     # run until Ctrl-C
    python lsl_loss_checker.py --duration 120      # stop after 120 s
    python lsl_loss_checker.py --save run1.npz     # save indices + timestamps
    python lsl_loss_checker.py --save run1.npz --save-full   # also save payload

Tip: keep the default (counters only). --save-full stores every row and can
itself make a slow receiver fall behind, which would look like transport loss.
"""

import argparse
import sys
import time

import numpy as np
from pylsl import resolve_byprop, StreamInlet


def main():
    ap = argparse.ArgumentParser(description="ninjaNIRS_Data transport loss checker")
    ap.add_argument("--name", default="ninjaNIRS_Data", help="LSL stream name")
    ap.add_argument("--duration", type=float, default=0.0,
                    help="seconds to run; 0 = until Ctrl-C")
    ap.add_argument("--report-interval", type=float, default=1.0,
                    help="seconds between live status lines")
    ap.add_argument("--resolve-timeout", type=float, default=10.0)
    ap.add_argument("--save", default=None, help="npz path for indices+timestamps")
    ap.add_argument("--save-full", action="store_true",
                    help="also store the full data payload (may slow the receiver)")
    args = ap.parse_args()

    print(f"Resolving LSL stream '{args.name}' ...")
    streams = resolve_byprop("name", args.name, timeout=args.resolve_timeout)
    if not streams:
        print(f"  No stream named '{args.name}' found. Is the Pi sending, and are "
              f"both machines on the same subnet?")
        sys.exit(1)

    # Generous receive buffer so WE don't drop; recover=True survives brief
    # Wi-Fi hiccups (the gap will still show in the index, which is what we want).
    inlet = StreamInlet(streams[0], max_buflen=120, max_chunklen=0, recover=True)
    info = inlet.info()
    ch_count = info.channel_count()
    srate = info.nominal_srate()
    print(f"Connected: {ch_count} channels @ nominal {srate:.3f} Hz "
          f"({max(ch_count - 2, 0)} data channels)")
    print("Pulling...  (Ctrl-C to stop)\n")

    n_recv = 0
    expected = None
    first_idx = last_idx = None
    missing = 0
    gaps = []          # (index_where_gap_starts, size)
    resets = 0

    idx_log, fc_log, ts_log = [], [], []
    data_log = [] if args.save_full else None

    t0 = time.monotonic()
    t_report = t0
    n_since_report = 0

    try:
        while True:
            samples, timestamps = inlet.pull_chunk(timeout=0.5, max_samples=2048)
            for s, ts in zip(samples, timestamps):
                idx = int(round(s[0]))
                fc = int(round(s[1]))
                n_recv += 1
                n_since_report += 1

                if expected is None:            # first sample
                    first_idx = idx
                    expected = idx

                if idx == expected:
                    pass
                elif idx > expected:            # forward jump -> dropped rows
                    gap = idx - expected
                    missing += gap
                    gaps.append((expected, gap))
                    print(f"  [GAP] missing {gap} row(s): expected {expected}, got {idx}")
                    expected = idx
                else:                            # backward jump -> restart / duplicate
                    resets += 1
                    print(f"  [reset] index {last_idx} -> {idx} "
                          f"(sender restarted or duplicate); new segment")
                    expected = idx
                expected += 1
                last_idx = idx

                if args.save is not None:
                    idx_log.append(idx)
                    fc_log.append(fc)
                    ts_log.append(ts)
                    if data_log is not None:
                        data_log.append(np.asarray(s[2:], dtype=np.float32))

            now = time.monotonic()
            if now - t_report >= args.report_interval:
                inst_rate = n_since_report / (now - t_report)
                denom = missing + n_recv
                loss_pct = 100.0 * missing / denom if denom else 0.0
                print(f"  t={now - t0:6.1f}s  recv={n_recv:>8}  "
                      f"missing={missing:>5} ({loss_pct:5.2f}%)  "
                      f"gaps={len(gaps):>3}  rate={inst_rate:5.2f} Hz")
                t_report = now
                n_since_report = 0

            if args.duration and (now - t0) >= args.duration:
                break
    except KeyboardInterrupt:
        print("\nInterrupted.")

    elapsed = time.monotonic() - t0
    span = (last_idx - first_idx + 1) if first_idx is not None else 0
    denom = missing + n_recv
    loss_pct = 100.0 * missing / denom if denom else 0.0

    print("\n" + "=" * 62)
    print(" TRANSPORT LOSS SUMMARY  (ninjaNIRS_Data)")
    print("=" * 62)
    print(f"  duration            : {elapsed:8.1f} s")
    print(f"  samples received    : {n_recv:8d}")
    print(f"  index span          : {span:8d}   (first={first_idx}, last={last_idx})")
    print(f"  missing rows        : {missing:8d}")
    print(f"  gap events          : {len(gaps):8d}")
    if gaps:
        biggest = max(gaps, key=lambda g: g[1])
        print(f"  largest gap         : {biggest[1]:8d}   rows (before index {biggest[0]})")
    print(f"  sender restarts     : {resets:8d}")
    print(f"  loss rate           : {loss_pct:8.3f} %")
    print(f"  effective rate      : {n_recv / elapsed if elapsed else 0.0:8.3f} Hz "
          f"(nominal {srate:.3f} Hz)")
    verdict = "NO LOSS ✓" if (missing == 0 and not gaps) else "LOSS DETECTED ✗"
    print(f"  VERDICT             : {verdict}")
    print("=" * 62)

    if args.save is not None:
        out = dict(index=np.asarray(idx_log, dtype=np.int64),
                   frame_count=np.asarray(fc_log, dtype=np.int64),
                   timestamp=np.asarray(ts_log, dtype=np.float64),
                   missing=int(missing), n_gaps=int(len(gaps)))
        if data_log:
            out["data"] = np.vstack(data_log)
        np.savez_compressed(args.save, **out)
        print(f"  saved -> {args.save}")


if __name__ == "__main__":
    main()
