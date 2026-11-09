"""
Auto-collector for the ninjaNIRS_Data LSL stream.
==================================================

Sits idle until the sender (the acquisition Pi) starts advertising the
'ninjaNIRS_Data' stream, then automatically records the run -- checking for
dropped rows as it goes -- to a timestamped .npz. When the run ends (the
stream goes quiet for --idle-timeout seconds) it saves, prints a loss summary,
and goes back to waiting for the next run. Runs until Ctrl-C; Ctrl-C during a
run saves what it has before exiting.

This is also the skeleton for the recon receiver: swap the "append to buffers"
step for "convert to dOD and apply W" and you have live reconstruction.

Requires: pip install pylsl numpy

Usage:
    python lsl_auto_collector.py                       # save to ./nn_recordings
    python lsl_auto_collector.py --outdir ~/nn_recordings
    python lsl_auto_collector.py --idle-timeout 8
    python lsl_auto_collector.py --no-data             # loss-check only, save no payload
"""

import argparse
import os
import time
from datetime import datetime

import numpy as np
from pylsl import resolve_byprop, StreamInlet


def collect_run(inlet, save_data, idle_timeout, report_interval):
    """Pull one run until the stream is quiet for idle_timeout seconds (or Ctrl-C).

    Returns a results dict including the recorded arrays and loss stats.
    """
    idx_log, fc_log, ts_log = [], [], []
    data_log = [] if save_data else None
    n_recv = 0
    expected = None
    first_idx = last_idx = None
    missing = n_gaps = n_resets = 0
    interrupted = False

    t_start = time.monotonic()
    last_data = t_start
    t_report = t_start
    n_since = 0

    try:
        while True:
            samples, timestamps = inlet.pull_chunk(timeout=0.5, max_samples=4096)
            now = time.monotonic()

            if timestamps:
                last_data = now
                for s, ts in zip(samples, timestamps):
                    idx = int(round(s[0]))
                    fc = int(round(s[1]))
                    n_recv += 1
                    n_since += 1
                    if expected is None:
                        first_idx = idx
                        expected = idx
                    if idx == expected:
                        pass
                    elif idx > expected:
                        missing += idx - expected
                        n_gaps += 1
                        print(f"    [GAP] {idx - expected} row(s) missing at index {expected}")
                        expected = idx
                    else:
                        n_resets += 1
                        expected = idx
                    expected += 1
                    last_idx = idx
                    idx_log.append(idx)
                    fc_log.append(fc)
                    ts_log.append(ts)
                    if data_log is not None:
                        data_log.append(np.asarray(s[2:], dtype=np.float32))
            else:
                # nothing this pull -- has the run ended?
                if n_recv > 0 and (now - last_data) >= idle_timeout:
                    break

            if now - t_report >= report_interval:
                rate = n_since / (now - t_report) if now > t_report else 0.0
                print(f"    recording... recv={n_recv}  missing={missing}  "
                      f"gaps={n_gaps}  rate={rate:.2f} Hz")
                t_report = now
                n_since = 0
    except KeyboardInterrupt:
        interrupted = True

    return dict(
        n_recv=n_recv, missing=missing, n_gaps=n_gaps, n_resets=n_resets,
        first_idx=first_idx, last_idx=last_idx,
        dur=(last_data - t_start),
        interrupted=interrupted,
        index=np.asarray(idx_log, np.int64),
        frame_count=np.asarray(fc_log, np.int64),
        timestamp=np.asarray(ts_log, np.float64),
        data=(np.vstack(data_log) if data_log else None),
    )


def main():
    ap = argparse.ArgumentParser(description="Auto-collect the ninjaNIRS_Data LSL stream")
    ap.add_argument("--name", default="ninjaNIRS_Data", help="LSL stream name to wait for")
    ap.add_argument("--outdir", default="./nn_recordings", help="where to save .npz recordings")
    ap.add_argument("--idle-timeout", type=float, default=5.0,
                    help="seconds of no data before a run is considered ended")
    ap.add_argument("--report-interval", type=float, default=2.0)
    ap.add_argument("--no-data", action="store_true",
                    help="track loss only; do not store the data payload")
    args = ap.parse_args()

    os.makedirs(args.outdir, exist_ok=True)
    save_data = not args.no_data
    print(f"Auto-collector for '{args.name}'")
    print(f"Saving to: {os.path.abspath(args.outdir)}   (payload: {'yes' if save_data else 'no'})")
    print("Waiting for the sender...  (Ctrl-C to quit)\n")

    run_no = 0
    stopping = False
    try:
        while not stopping:
            # ---- WAIT for the stream ----
            wait_since = time.monotonic()
            streams = []
            while not streams:
                streams = resolve_byprop("name", args.name, timeout=2.0)
                if not streams and time.monotonic() - wait_since >= 20:
                    print(f"  ... still waiting for '{args.name}' ...")
                    wait_since = time.monotonic()

            # ---- CONNECT ----
            inlet = StreamInlet(streams[0], max_buflen=120, recover=True)
            info = inlet.info()
            srate = info.nominal_srate()
            ch = info.channel_count()
            run_no += 1
            stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            print(f"[run {run_no}] stream found: {ch} ch @ {srate:.3f} Hz  "
                  f"({stamp}) -- recording")

            # ---- COLLECT ----
            res = collect_run(inlet, save_data, args.idle_timeout, args.report_interval)
            try:
                inlet.close_stream()
            except Exception:
                pass

            if res["interrupted"]:
                stopping = True  # save this partial run, then exit

            if res["n_recv"] == 0:
                print(f"[run {run_no}] no data received; back to waiting.\n")
                continue

            # ---- SAVE ----
            fname = os.path.join(args.outdir, f"ninjaNIRS_{stamp}.npz")
            out = dict(index=res["index"], frame_count=res["frame_count"],
                       timestamp=res["timestamp"], nominal_srate=srate,
                       missing=res["missing"], n_gaps=res["n_gaps"])
            if res["data"] is not None:
                out["data"] = res["data"]
            np.savez_compressed(fname, **out)

            # ---- SUMMARY ----
            span = (res["last_idx"] - res["first_idx"] + 1) if res["first_idx"] is not None else 0
            if res["missing"] == 0 and res["n_gaps"] == 0:
                verdict = "NO LOSS"
            else:
                verdict = f"LOSS: {res['missing']} rows in {res['n_gaps']} gaps"
            tail = " (interrupted)" if res["interrupted"] else ""
            print(f"[run {run_no}] ended{tail}: {res['n_recv']} samples, "
                  f"{res['dur']:.1f}s, span {span}, {verdict}")
            print(f"[run {run_no}] saved -> {fname}")
            if not stopping:
                print("\nWaiting for the next run...  (Ctrl-C to quit)\n")
    except KeyboardInterrupt:
        pass

    print("\nStopped.")


if __name__ == "__main__":
    main()
