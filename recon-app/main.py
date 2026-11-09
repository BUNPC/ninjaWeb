"""
Standalone Bokeh app: live fNIRS image reconstruction (playback mode).
======================================================================

A SEPARATE Bokeh app from the ninjaWeb acquisition UI. It loads the recon
operator (recon_operator.npz) and a saved recording, plays it back through the
reconstruction, and shows a parcel HbO/HbR topography with a time slider,
play/pause, and a click-to-inspect time course.

This is the playback scaffold. Live mode later swaps the "load a recording"
block for an LSL inlet feeding recon_core.reconstruct_frame() per sample.

Run (on the Pi, in the venv with bokeh + numpy [+ pyxdf for .xdf]):
    bokeh serve recon-app --address 0.0.0.0 --allow-websocket-origin='*' \
        --args /home/NinjaNIRS/nn_recordings/ninjaNIRS_XXReplaceXX.npz
then open  http://<pi-host>:5006/recon-app

The recording path can also come from the RECON_RECORDING env var, and the
operator from RECON_OPERATOR (defaults to recon_operator.npz next to this file).
"""

import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import recon_core as rc

from bokeh.plotting import figure, curdoc
from bokeh.models import (ColumnDataSource, Slider, Button, RadioButtonGroup,
                          LinearColorMapper, ColorBar, Div, Span)
from bokeh.layouts import column, row
from bokeh.palettes import RdBu11

APP_DIR = os.path.dirname(os.path.abspath(__file__))
OP_PATH = os.environ.get("RECON_OPERATOR", os.path.join(APP_DIR, "recon_operator.npz"))
REC_PATH = os.environ.get("RECON_RECORDING")
if not REC_PATH and len(sys.argv) > 1:
    REC_PATH = sys.argv[1]

# ---------- load operator ----------
op = rc.load_operator(OP_PATH)
W = op["W"]
nP = op["n_parcels"]
names = np.asarray(op["parcel_names"])
xy = np.asarray(op["parcel_xy"], float)
net = np.asarray(op["parcel_net"])

# ---------- load + reconstruct recording ----------
if REC_PATH and os.path.exists(REC_PATH):
    data, ts, sr = rc.load_recording(REC_PATH)
    sr = sr or 9.0
    base = slice(0, max(min(int(30 * sr), data.shape[0] // 4), 1))
    dod = rc.compute_dod(data, base)
    if os.environ.get("RECON_NOISE_WEIGHT", "1") != "0":      # noise-weight W from baseline
        W = rc.noise_weighted_W(op, rc.compute_cmeas(data[base]))
    HBO, HBR = rc.reconstruct(W, dod)
    smooth_s = float(os.environ.get("RECON_SMOOTH", "2.0"))   # temporal low-pass (s); 0 = off
    HBO = rc.smooth_time(HBO, sr, smooth_s)
    HBR = rc.smooth_time(HBR, sr, smooth_s)
    nfr = HBO.shape[0]
    src_txt = os.path.basename(REC_PATH)
    baseline_txt = (f"baseline = first {base.stop} samples ({base.stop / sr:.0f}s), "
                    f"smoothing = {smooth_s:g}s")
else:
    nfr, sr = 1, 9.0
    HBO = np.zeros((1, nP))
    HBR = np.zeros((1, nP))
    src_txt = "(no recording — pass one with --args /path/to/recording.npz)"
    baseline_txt = ""

tvec = np.arange(nfr) / sr


def robust_vmax(arr):
    v = float(np.nanpercentile(np.abs(arr), 98))
    return v if v > 0 else 1e-6


# ---------- sources ----------
cds = ColumnDataSource(dict(x=xy[:, 0], y=xy[:, 1], val=HBO[0].astype(float),
                            name=names, net=net))
sel = {"j": int(np.argmax(HBO.std(axis=0)))}  # default: most active parcel
tc = ColumnDataSource(dict(t=tvec, hbo=HBO[:, sel["j"]], hbr=HBR[:, sel["j"]]))

# ---------- topography figure ----------
mapper = LinearColorMapper(palette=RdBu11[::-1], low=-robust_vmax(HBO), high=robust_vmax(HBO))
p = figure(title="Parcel HbO topography", match_aspect=True,
           tools="tap,hover,wheel_zoom,pan,reset", width=560, height=520)
p.axis.visible = False
p.grid.visible = False
p.hover.tooltips = [("parcel", "@name"), ("network", "@net"), ("value", "@val{0.000e0}")]
p.scatter("x", "y", size=14, source=cds, marker="circle",
          fill_color={"field": "val", "transform": mapper},
          line_color="black", line_width=0.4, nonselection_alpha=0.85)
p.add_layout(ColorBar(color_mapper=mapper, title="Δconc (a.u.)"), "right")

# ---------- time-course figure ----------
tcfig = figure(title=f"Time course — {names[sel['j']]}", width=560, height=220,
               tools="", x_axis_label="time (s)", y_axis_label="Δconc (a.u.)")
tcfig.line("t", "hbo", source=tc, color="crimson", legend_label="HbO", line_width=1.5)
tcfig.line("t", "hbr", source=tc, color="navy", legend_label="HbR", line_width=1.5)
tcfig.legend.location = "top_left"
tcfig.legend.padding = 3
tline = Span(location=0.0, dimension="height", line_color="gray", line_dash="dashed")
tcfig.add_layout(tline)

# ---------- widgets ----------
frame_slider = Slider(start=0, end=max(nfr - 1, 1), value=0, step=1, title="frame")
play_btn = Button(label="▶ Play", width=90, button_type="success")
chrom = RadioButtonGroup(labels=["HbO", "HbR"], active=0)
title = Div(text=(f"<b>{src_txt}</b> &nbsp;|&nbsp; {nfr} frames @ {sr:.2f} Hz "
                  f"&nbsp;|&nbsp; {nP} parcels &nbsp;|&nbsp; {baseline_txt}"
                  "<br><span style='color:#888'>units are arbitrary (uncalibrated); "
                  "pattern is what's meaningful</span>"))

_state = {"cb": None}


def cur():
    return HBO if chrom.active == 0 else HBR


def draw(f):
    f = int(f)
    d = dict(cds.data)
    d["val"] = cur()[f].astype(float)
    cds.data = d
    tline.location = f / sr
    p.title.text = f"Parcel {['HbO','HbR'][chrom.active]} topography  —  t = {f / sr:5.1f} s"


def on_slider(attr, old, new):
    draw(new)


def on_chrom(attr, old, new):
    vm = robust_vmax(cur())
    mapper.low, mapper.high = -vm, vm
    draw(frame_slider.value)


def on_tap(attr, old, new):
    if new:
        j = int(new[0])
        sel["j"] = j
        tc.data = dict(t=tvec, hbo=HBO[:, j], hbr=HBR[:, j])
        tcfig.title.text = f"Time course — {names[j]}"


def step():
    frame_slider.value = 0 if frame_slider.value >= nfr - 1 else frame_slider.value + 1


def toggle_play():
    if _state["cb"] is None:
        _state["cb"] = curdoc().add_periodic_callback(step, 66)  # ~15 fps
        play_btn.label = "❚❚ Pause"
        play_btn.button_type = "warning"
    else:
        curdoc().remove_periodic_callback(_state["cb"])
        _state["cb"] = None
        play_btn.label = "▶ Play"
        play_btn.button_type = "success"


frame_slider.on_change("value", on_slider)
chrom.on_change("active", on_chrom)
cds.selected.on_change("indices", on_tap)
play_btn.on_click(toggle_play)

draw(0)
curdoc().add_root(column(title, row(p, tcfig),
                         row(frame_slider, play_btn, Div(text="chromophore:"), chrom)))
curdoc().title = "ninjaNIRS live recon (playback)"
