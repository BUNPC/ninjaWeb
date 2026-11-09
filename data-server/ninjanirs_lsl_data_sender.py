"""
ninjaNIRS2024 parsed-data sender over Lab Streaming Layer  (transport test 1b)
=============================================================================

SEPARATE from ninjanirs_lsl_sender.py (the frame-count marker, left untouched
and already verified in test 1a). This module streams the full parsed
measurement matrix `data_ml` so we can confirm that nothing is dropped once the
real payload rides the Wi-Fi link off the 512 MB Pi Zero 2 W.

Stream layout  (name "ninjaNIRS_Data", one LSL sample per ~9 Hz scan row):

    channel 0  : sample_index   monotonic, +1 every row   <-- LOSS DETECTOR
    channel 1  : frame_count     the parser's per-packet counter (lets us
                                 cross-check against the existing frame-count
                                 marker stream from test 1a)
    channel 2..: data_ml row     one value per measurement channel

`data_ml` has shape (n_sub, n_channels) = (scan rows in this packet,
meas_list length); every row is one complete scan, so each row is pushed as
its own LSL sample. A break in channel 0 on the receiver == dropped data.

Pi Zero 2 W notes (why the defaults are what they are):
  * float32 payload   -> half the bandwidth/buffer of float64
  * max_buffered=2 s  -> a lagging receiver cannot balloon the send buffer into
                         the Zero's scarce RAM (liblsl's default is 360 s!)
  * outlet built lazily in THIS (forked) process -- liblsl is NOT fork-safe,
    same reason the frame-count sender builds its outlet lazily
  * push_sample is non-blocking; it will not stall the parser loop

Limitation: channel 0 is float32, exact for integers up to 2**24
(~21 days @ 9 Hz) -- more than enough for a transport test.

Setup (one time, on the Pi):
    sudo apt install -y liblsl        # or build; see pylsl docs
    pip install pylsl

Integration (in nn_parser.py, next to the existing send_frame_count call):
    from ninjanirs_lsl_data_sender import send_frame_data
    send_frame_data(frame_count, data_ml, nominal_srate=1.0/dt)
"""

import socket
import numpy as np
from pylsl import StreamInfo, StreamOutlet, cf_float32

STREAM_NAME = "ninjaNIRS_Data"
STREAM_TYPE = "NIRS"
SOURCE_ID = f"ninjanirs2024_data_{socket.gethostname()}"

_outlet = None
_n_channels = None      # meas_list length; fixed once the outlet exists
_sample_idx = 0         # monotonic per-row counter -- the loss detector


def init_data_outlet(n_channels, nominal_srate, max_buffered=2):
    """Create the data outlet in the CURRENT process (call after any fork).

    Kept small on purpose: max_buffered is in SECONDS when nominal_srate > 0,
    so a stalled receiver can buffer at most ~2 s of samples on the Pi.
    """
    global _outlet, _n_channels
    _n_channels = int(n_channels)
    ch_count = 2 + _n_channels                      # idx + frame_count + data
    info = StreamInfo(STREAM_NAME, STREAM_TYPE, ch_count,
                      float(nominal_srate), cf_float32, SOURCE_ID)
    d = info.desc()
    d.append_child_value("device", "ninjaNIRS2024")
    d.append_child_value("n_channels", str(_n_channels))
    d.append_child_value("layout", "ch0=sample_index, ch1=frame_count, ch2+=data_ml")
    chns = d.append_child("channels")
    for lbl in ("sample_index", "frame_count"):
        c = chns.append_child("channel")
        c.append_child_value("label", lbl)
        c.append_child_value("type", "Count")
    # individual data-channel labels are not required by LabRecorder / pyxdf
    _outlet = StreamOutlet(info, chunk_size=0, max_buffered=max_buffered)
    print(f"[data-lsl] outlet '{STREAM_NAME}' up: {ch_count} ch "
          f"@ {nominal_srate:.3f} Hz  (max_buffered={max_buffered}s)")
    return _outlet


def send_frame_data(frame_count, data_ml, nominal_srate=9.0):
    """Push every row of `data_ml` as one LSL sample.

    ch0 = monotonic sample index, ch1 = frame_count, ch2.. = the row's channel
    values. The outlet is built lazily from the first frame's channel count.
    Returns the number of rows pushed (0 if skipped).
    """
    global _outlet, _n_channels, _sample_idx
    arr = np.asarray(data_ml, dtype=np.float32)
    if arr.ndim == 1:
        arr = arr[np.newaxis, :]
    n_sub, n_ch = arr.shape

    if _outlet is None:
        init_data_outlet(n_ch, nominal_srate)
    if n_ch != _n_channels:
        # channel_count is fixed at outlet creation; a change means the montage
        # changed mid-run. Skip rather than corrupt the stream, and say so.
        print(f"[data-lsl] WARN frame {frame_count}: {n_ch} channels != "
              f"{_n_channels}; skipped (montage changed?)")
        return 0

    fc = np.float32(frame_count)
    for r in range(n_sub):
        sample = np.empty(2 + _n_channels, dtype=np.float32)
        sample[0] = np.float32(_sample_idx)
        sample[1] = fc
        sample[2:] = arr[r]
        _outlet.push_sample(sample)
        _sample_idx += 1
    return n_sub


def reset_index():
    """Optional: reset the monotonic sample index (e.g. on acquisition restart).

    Not required -- leaving the index monotonic across restarts is simplest, and
    the receiver treats any backward jump as a new segment either way.
    """
    global _sample_idx
    _sample_idx = 0


# Standalone smoke test: stream synthetic frames at ~9 Hz so you can point the
# receiver checker at it without the hardware.
#   python ninjanirs_lsl_data_sender.py --channels 1122 --rate 9 --drop 0.0
if __name__ == "__main__":
    import argparse
    import time

    ap = argparse.ArgumentParser(description="Synthetic ninjaNIRS_Data sender")
    ap.add_argument("--channels", type=int, default=1122)
    ap.add_argument("--rate", type=float, default=9.0, help="rows per second")
    ap.add_argument("--nsub", type=int, default=1, help="rows pushed per frame")
    ap.add_argument("--drop", type=float, default=0.0,
                    help="probability of dropping a whole frame (to test the checker)")
    args = ap.parse_args()

    import random
    print(f"Synthetic stream: {args.channels} data channels @ {args.rate} Hz "
          f"(nsub={args.nsub}, drop={args.drop})")
    period = args.nsub / args.rate
    frame = 0
    next_t = time.monotonic()
    try:
        while True:
            block = np.random.rand(args.nsub, args.channels).astype(np.float32)
            if random.random() >= args.drop:
                send_frame_data(frame, block, nominal_srate=args.rate)
            else:
                # simulate a lost frame: advance the index WITHOUT sending, so the
                # receiver should report exactly nsub missing rows here.
                _sample_idx += args.nsub
                print(f"[data-lsl] (dropped frame {frame})")
            frame += 1
            next_t += period
            sleep = next_t - time.monotonic()
            if sleep > 0:
                time.sleep(sleep)
            else:
                next_t = time.monotonic()
    except KeyboardInterrupt:
        print("\nstopped.")
