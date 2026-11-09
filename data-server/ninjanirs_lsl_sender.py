"""
ninjaNIRS2024 frame-count sender over Lab Streaming Layer.

Creates a single LSL outlet on import and exposes `send_frame_count(n)` to
push one int32 sample per frame. Any LabRecorder on the same subnet will
auto-discover the stream and align it with other LSL streams (e.g. Pupil
Labs Neon) using LSL's clock-sync.

Setup (one time, on the host running this module):
    sudo apt install -y liblsl
    pip install pylsl

Integration:
    from ninjanirs_lsl_sender import send_frame_count
    send_frame_count(current_frame)

Standalone test:
    python ninjanirs_lsl_sender.py            # 10 Hz incrementing counter
    python ninjanirs_lsl_sender.py --rate 20  # custom rate
    python ninjanirs_lsl_sender.py --random   # random int payload
"""

import argparse
import socket
import time

from pylsl import StreamInfo, StreamOutlet, IRREGULAR_RATE, cf_int32


STREAM_NAME = "ninjaNIRS_FrameCount"
STREAM_TYPE = "FrameCount"
SOURCE_ID = f"ninjanirs2024_{socket.gethostname()}"


def _build_outlet():
    print(f"Creating LSL outlet: {STREAM_NAME} (source_id: {SOURCE_ID})")
    info = StreamInfo(
        name=STREAM_NAME,
        type=STREAM_TYPE,
        channel_count=1,
        nominal_srate=IRREGULAR_RATE,
        channel_format=cf_int32,
        source_id=SOURCE_ID,
    )
    desc = info.desc()
    desc.append_child_value("device", "ninjaNIRS2024")
    desc.append_child_value("unit", "frame_index")
    channels = desc.append_child("channels")
    ch = channels.append_child("channel")
    ch.append_child_value("label", "frame_count")
    ch.append_child_value("type", "Marker")
    outlet = StreamOutlet(info)
    print(f"LSL outlet created successfully: {outlet}")
    return outlet


# NOTE: The outlet is created lazily (see init_outlet) rather than at import
# time. liblsl's background networking threads are NOT fork-safe: an outlet
# built in a parent process before multiprocessing.fork() will still advertise
# the stream but never deliver samples from the forked child. Creating it on
# first use guarantees it lives in the process that actually pushes samples.
_outlet = None


def init_outlet():
    """Create the LSL outlet in the CURRENT process (idempotent).

    Call this once, after any multiprocessing fork, before send_frame_count().
    """
    global _outlet
    if _outlet is None:
        _outlet = _build_outlet()
    return _outlet


def send_frame_count(count):
    """Push one frame-count sample to the LSL outlet.

    Call once per completed ninjaNIRS frame. LSL timestamps the sample
    on the local clock; downstream recorders handle cross-device sync.
    """
    if _outlet is None:
        init_outlet()
    try:
        _outlet.push_sample([int(count)])
    except Exception as e:
        print(f"ERROR in send_frame_count: {e}")
        raise


def _demo(rate_hz, random_mode):
    import random
    init_outlet()
    period = 1.0 / rate_hz
    frame = 0
    mode = "random" if random_mode else "incrementing"
    print(f"Streaming '{STREAM_NAME}' at ~{rate_hz} Hz ({mode}). Ctrl-C to stop.")
    next_t = time.monotonic()
    while True:
        value = random.randint(0, 1_000_000) if random_mode else frame
        send_frame_count(value)
        frame += 1
        next_t += period
        sleep = next_t - time.monotonic()
        if sleep > 0:
            time.sleep(sleep)
        else:
            next_t = time.monotonic()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--rate", type=float, default=10.0, help="demo rate in Hz")
    ap.add_argument("--random", action="store_true", help="send random ints")
    args = ap.parse_args()
    try:
        _demo(args.rate, args.random)
    except KeyboardInterrupt:
        pass
