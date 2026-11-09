"""
Standalone interactive 3D brain-surface reconstruction (Plotly).
================================================================

Loads the recon operator (which now carries the icbm152 brain mesh) and a saved
recording, reconstructs per-parcel HbO/HbR, paints it onto the cortical surface,
and writes a single self-contained HTML you can rotate, scrub, play, and share.

Bokeh can't do 3D, so this is separate from the live app. The browser does the
WebGL rendering; the Pi only generates the file.

Needs:  pip install plotly numpy   (+ pyxdf if the recording is .xdf)

Usage:
    python make_recon_3d.py ~/nn_recordings/YOUR_FILE.npz
    python make_recon_3d.py REC.npz --chrom hbr --max-frames 60 --out brain.html
Then open the HTML in any browser.
"""

import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import recon_core as rc

HERE = os.path.dirname(os.path.abspath(__file__))


def main():
    ap = argparse.ArgumentParser(description="Generate a 3D brain-surface recon HTML")
    ap.add_argument("recording", help="recording .npz (or .xdf)")
    ap.add_argument("--operator", default=os.path.join(HERE, "recon_operator.npz"))
    ap.add_argument("--out", default="recon_3d.html")
    ap.add_argument("--chrom", choices=["hbo", "hbr"], default="hbo")
    ap.add_argument("--max-frames", type=int, default=80, help="downsample playback to this many frames")
    ap.add_argument("--smooth", type=float, default=4.0, help="temporal low-pass seconds (0=off)")
    ap.add_argument("--noise-weight", action=argparse.BooleanOptionalAction, default=True,
                    help="noise-weight W (C_meas) from the baseline window")
    ap.add_argument("--cdn", action="store_true", help="load plotly.js from CDN (smaller file, needs internet)")
    args = ap.parse_args()

    import plotly.graph_objects as go

    op = rc.load_operator(args.operator)
    V = np.asarray(op["brain_vertices"], float)
    F = np.asarray(op["brain_faces"], int)
    vpi = np.asarray(op["vertex_parcel_idx"], int)
    if V.shape[0] == 0:
        sys.exit("Operator has no brain mesh. Rebuild it with cedalion:\n"
                 "  python build_recon_operator.py --alpha 10")

    data, ts, sr = rc.load_recording(args.recording)
    sr = sr or 9.0
    base = slice(0, max(min(int(30 * sr), data.shape[0] // 4), 1))
    dod = rc.compute_dod(data, base)
    W = rc.noise_weighted_W(op, rc.compute_cmeas(data[base])) if args.noise_weight else op["W"]
    hbo, hbr = rc.reconstruct(W, dod)
    img = (hbo if args.chrom == "hbo" else hbr)
    img = rc.smooth_time(img, sr, args.smooth)          # (nfr, nP)
    nfr = img.shape[0]

    # downsample frames for a reasonable HTML size
    step = max(1, int(np.ceil(nfr / args.max_frames)))
    fidx = np.arange(0, nfr, step)

    # per-vertex value = its parcel's value (unsensed vertices -> 0, neutral)
    mask = vpi >= 0
    def vert_vals(parcel_row):
        vv = np.zeros(V.shape[0], np.float32)
        vv[mask] = parcel_row[vpi[mask]]
        return vv

    vmax = float(np.nanpercentile(np.abs(img[fidx]), 98)) or 1e-9
    # scale to [-1,1] and round -> keeps the HTML small without losing visual info
    intens = [np.clip(vert_vals(img[f]) / vmax, -1, 1).round(3) for f in fidx]

    x, y, z = V[:, 0], V[:, 1], V[:, 2]
    i, j, k = F[:, 0], F[:, 1], F[:, 2]
    mesh0 = go.Mesh3d(
        x=x, y=y, z=z, i=i, j=j, k=k, intensity=intens[0],
        colorscale="RdBu", reversescale=True, cmin=-1, cmax=1,
        showscale=True, colorbar=dict(title=dict(text=f"Δ{args.chrom.upper()} (a.u.)")),
        lighting=dict(ambient=0.55, diffuse=0.6, specular=0.15, roughness=0.9),
        lightposition=dict(x=100, y=200, z=300), flatshading=False, name="brain",
    )
    frames = [go.Frame(data=[go.Mesh3d(intensity=intens[n])], traces=[0],
                       name=f"{fidx[n] / sr:.1f}") for n in range(len(fidx))]
    steps = [dict(method="animate", label=fr.name,
                  args=[[fr.name], dict(mode="immediate",
                                        frame=dict(duration=0, redraw=True),
                                        transition=dict(duration=0))]) for fr in frames]

    fig = go.Figure(data=[mesh0], frames=frames)
    fig.update_layout(
        title=f"ninjaNIRS 3D recon — Δ{args.chrom.upper()} — {os.path.basename(args.recording)}"
              f"  ({len(fidx)} frames @ ~{sr:.1f} Hz, {args.smooth:g}s smooth, a.u.)",
        scene=dict(xaxis=dict(visible=False), yaxis=dict(visible=False),
                   zaxis=dict(visible=False), aspectmode="data",
                   camera=dict(eye=dict(x=1.4, y=1.3, z=0.9))),
        updatemenus=[dict(type="buttons", showactive=False, x=0.0, y=0.0,
                          xanchor="right", yanchor="top", pad=dict(t=0, r=8),
                          buttons=[
                              dict(label="▶ Play", method="animate",
                                   args=[None, dict(fromcurrent=True,
                                                    frame=dict(duration=90, redraw=True),
                                                    transition=dict(duration=0))]),
                              dict(label="❚❚ Pause", method="animate",
                                   args=[[None], dict(mode="immediate",
                                                      frame=dict(duration=0, redraw=True))])])],
        sliders=[dict(active=0, x=0.08, y=0.0, len=0.9,
                      currentvalue=dict(prefix="t = ", suffix=" s"), steps=steps)],
        margin=dict(l=0, r=0, t=48, b=0),
    )
    fig.write_html(args.out, include_plotlyjs=("cdn" if args.cdn else True), auto_play=False)
    print(f"wrote {args.out}  ({len(fidx)} frames, {V.shape[0]} verts, "
          f"{os.path.getsize(args.out) / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
