"""
Live interactive 3D fNIRS image reconstruction in the browser.
==============================================================

A small Tornado server (Tornado ships with Bokeh, so no new heavy dependency)
that renders the cortical surface with Plotly.js. The brain mesh is sent to the
browser ONCE; after that the page polls /frame ~1x/s and calls Plotly.restyle to
update only the per-vertex colours -- so your rotation/zoom is preserved (via
Plotly `uirevision`). The Pi does the recon; the browser does the WebGL.

Two data sources:
  --source replay --replay REC.npz   stream a saved recording through the live
                                     path (develop/demo today, no sender needed)
  --source lsl                       subscribe to the ninjaNIRS_Data LSL stream

Run on the Pi:
  python live_recon_server.py --source lsl --port 5008
  python live_recon_server.py --source replay --replay ~/nn_recordings/REC.npz --port 5008
Then open  http://<pi-host>:5008/

Needs: numpy, tornado (from bokeh), plotly.js (CDN). pylsl for --source lsl.
"""

import argparse
import json
import os
import sys
import threading
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import recon_core as rc

import tornado.ioloop
import tornado.web

HERE = os.path.dirname(os.path.abspath(__file__))


# ------------------------------------------------------------------ state
class State:
    def __init__(self, n_vertices, hp_cutoff=0.0, lp_cutoff=0.04):
        self.lock = threading.Lock()
        self.intensity = np.zeros(n_vertices, np.float32)   # normalized [-1,1] per vertex
        self.t = 0.0
        self.baseline_set = False
        self.request_baseline = False
        self.chrom = "hbo"
        self.n_frames = 0
        self.connected = False
        self.hp_cutoff = hp_cutoff          # high-pass cutoff on dOD (Hz); 0 = off
        self.lp_cutoff = lp_cutoff          # low-pass cutoff on dOD (Hz); 0 = off
        self.auto_scale = True              # auto colour scale (default on)
        self.manual_max = 1e-6              # fixed +/- colour max when auto is off (a.u.)
        self.vmax = 1e-6                    # current effective max, reported to the page
        self.gmr = False                    # global mean suppression on the image (default off)


# ------------------------------------------------------------------ sources
def replay_source(args):
    """Yield (intensity_frame(n_meas,), t_seconds) from a saved recording, looping."""
    data, ts, sr = rc.load_recording(args.replay)
    sr = sr or 9.0
    step = max(1, int(round(sr / args.rate)))
    print(f"[live] replay {os.path.basename(args.replay)}: {data.shape[0]} frames "
          f"@ {sr:.1f} Hz, step {step} (loops)")
    period = 1.0 / args.rate
    while True:
        for f in range(0, data.shape[0], step):
            yield data[f], f / sr
            time.sleep(period)


def lsl_source(args):
    """Yield (intensity_frame(n_meas,), t_seconds) from the ninjaNIRS_Data LSL stream.

    Keeps retrying resolution, so you can start this server BEFORE the sender and
    it connects when the stream appears; it also re-resolves if the stream goes
    away (run stopped, "Stream data" unticked, sender restarted). Averages all
    frames arriving within one recon period into a single frame.
    """
    from pylsl import resolve_byprop, resolve_streams, StreamInlet
    period = 1.0 / args.rate
    idle_limit = max(int(args.reconnect_after / period), 1)
    while True:
        streams = resolve_byprop("name", args.stream_name, timeout=3.0)
        if not streams:
            # self-diagnosing: report what IS visible on the network
            visible = [f"{s.name()}@{s.hostname()}" for s in resolve_streams(1.0)]
            if visible:
                print(f"[live] '{args.stream_name}' not found. Visible LSL streams: {visible}"
                      f"  (FrameCount but no Data => tick 'Stream data (LSL)' / start a run)")
            else:
                print("[live] NO LSL streams visible at all -> network/multicast issue "
                      "(put both Pis on the same WiFi, or use --peer <sender-ip>)")
            yield None, 0.0
            time.sleep(1.0)
            continue
        try:
            inlet = StreamInlet(streams[0], max_buflen=60, recover=True)
            info = inlet.info()
            print(f"[live] connected: {info.channel_count()} ch @ {info.nominal_srate():.2f} Hz")
        except Exception as e:
            print(f"[live] inlet error: {e}")
            time.sleep(1.0)
            continue
        t0 = None
        misses = 0
        while True:
            t_start = time.monotonic()
            try:
                samples, timestamps = inlet.pull_chunk(timeout=period, max_samples=4096)
            except Exception as e:
                print(f"[live] pull error, re-resolving: {e}")
                break
            if timestamps:
                misses = 0
                arr = np.asarray(samples, float)          # (n, 2 + n_meas): idx, fc, data...
                I = np.nanmean(arr[:, 2:], axis=0)        # average this period's frames
                if t0 is None:
                    t0 = timestamps[0]
                yield I, timestamps[-1] - t0
            else:
                misses += 1
                yield None, 0.0
                if misses >= idle_limit:                  # stream gone -> re-resolve
                    print("[live] stream idle; re-resolving")
                    break
            rem = period - (time.monotonic() - t_start)
            if rem > 0:
                time.sleep(rem)


# --------------------------------------------------------- global mean suppression
def gms_regress(stat, y, w_norm, lam, warmup, apply_):
    """Recursive weighted global-mean regression (Kalman-style, exponential forgetting).

    Supervisor's pseudo code: g = weighted mean across vertices; keep running
    Sgg = sum(lam^k g^2) and Sgy = sum(lam^k g*y_p); beta_p = Sgy/Sgg; residual
    r_p = y_p - beta_p*g. `stat` = [Sgg (float), Sgy (vec), n_seen] is updated in place.
    Stats update on every call so the regressor stays warm even while the display toggle
    is off; the subtraction is applied only when `apply_` and past `warmup` samples.
    """
    g = float(np.dot(w_norm, y))
    stat[0] = lam * stat[0] + g * g
    stat[1] = lam * stat[1] + g * y
    stat[2] += 1
    # if not apply_ or stat[2] < warmup:
    #     return y
    beta = stat[1] / (stat[0] + 1e-12)
    return y - beta * g


# ------------------------------------------------------------------ recon worker
def recon_worker(op, state, source, args):
    cedalion = op.get("mode") == "cedalion_vertex"
    nV = op["brain_vertices"].shape[0]
    if cedalion:
        W = None                          # rebuilt at each baseline from live C_meas
        vpi = mask = nP = None
    else:
        W = op["W"]
        nP = op["n_parcels"]
        vpi = op["vertex_parcel_idx"]
        mask = vpi >= 0

    lp_state = None                      # low-pass EMA state on dOD (per channel)
    base_vmax = 1e-9                      # fast-tracking auto colour scale
    cur_chrom = state.chrom
    base_buf = []
    I0 = None
    dt = 1.0 / args.rate
    need = max(int(args.baseline * args.rate), 1)
    last_data = time.monotonic()
    hp_base = None                        # high-pass running baseline (per channel)
    # global mean suppression (GMS): recursive weighted regression on the recon OUTPUT,
    # which is per-parcel for the parcel operator (nP) and per-brain-vertex for cedalion (nV).
    n_out = nV if cedalion else nP
    gmr_tau = max(getattr(args, "gmr_tau", 30.0), 1e-3)
    gmr_lam = float(np.exp(-dt / gmr_tau))          # forgetting factor (filter convention)
    gmr_warm = max(int(round(gmr_tau / dt)), 1)     # warm-up samples before subtracting

    def _norm_w(v):
        v = np.where(np.isfinite(v) & (v > 0), v, 0.0)
        return v / (v.sum() + 1e-30)

    gw = np.asarray(op["gmr_weight"], float) if "gmr_weight" in op else np.zeros((0, 0))
    if gw.shape == (2, n_out):                       # Laura's 1/posterior-variance, per chromophore
        gmr_w = {"hbo": _norm_w(gw[0]), "hbr": _norm_w(gw[1])}
        gmr_wsrc = "1/posterior-variance"
    elif cedalion and "Dbrain" in op:                # fallback: per-vertex sensitivity from D = R*A^T
        bw = _norm_w(np.abs(np.asarray(op["Dbrain"], float)).sum(axis=(0, 2)))   # (nV,)
        gmr_w = {"hbo": bw, "hbr": bw}
        gmr_wsrc = "sensitivity"
    else:                                            # uniform (area), e.g. parcel operator
        bw = _norm_w(np.ones(n_out))
        gmr_w = {"hbo": bw, "hbr": bw}
        gmr_wsrc = "uniform"
    print(f"[live] GMS weight source: {gmr_wsrc} ({n_out} units)")
    gms = {"hbo": [0.0, np.zeros(n_out), 0], "hbr": [0.0, np.zeros(n_out), 0]}  # [Sgg, Sgy, n]

    for I, tsec in source:
        if I is None:
            with state.lock:
                state.connected = (time.monotonic() - last_data) < 3.0   # grace: don't flicker
            continue
        last_data = time.monotonic()
        with state.lock:
            state.connected = True
            do_reset = state.request_baseline
            if do_reset:
                state.baseline_set = False
                state.request_baseline = False
            chrom = state.chrom
            hp_fc = state.hp_cutoff
            lp_fc = state.lp_cutoff
            auto_scale = state.auto_scale
            manual_max = state.manual_max
            gmr_on = state.gmr
        if do_reset:                         # re-baseline requested from the page
            base_buf = []
            I0 = None
            hp_base = None
            lp_state = None
            gms = {"hbo": [0.0, np.zeros(n_out), 0], "hbr": [0.0, np.zeros(n_out), 0]}
            W = None if cedalion else op["W"]   # revert until rebuilt at baseline
        if chrom != cur_chrom:            # switched HbO/HbR -> rescale colour range
            cur_chrom = chrom
            base_vmax = 1e-9

        # ---- baseline capture ----
        if I0 is None:
            base_buf.append(np.asarray(I, float))
            if len(base_buf) >= need:
                frames = np.array(base_buf)
                I0 = np.nanmean(frames, axis=0)
                I0 = np.where(np.abs(I0) < 1e-12, np.nan, I0)
                cmeas = rc.compute_cmeas(frames)
                if cedalion:
                    W, gmr_pv = rc.rebuild_W_cedalion(op, cmeas)
                    if gmr_pv is not None:              # posterior-variance weight from live C_meas
                        gmr_w = {"hbo": _norm_w(gmr_pv[0]), "hbr": _norm_w(gmr_pv[1])}
                        gmr_wsrc = "1/posterior-variance (live C_meas)"
                    print(f"[live] baseline set; cedalion W rebuilt (Laura params, live C_meas); "
                          f"GMS weight = {gmr_wsrc}")
                elif args.noise_weight:
                    W = rc.noise_weighted_W(op, cmeas)
                    print("[live] baseline set; W rebuilt with C_meas noise weighting")
                else:
                    print("[live] baseline set (uniform weighting)")
                with state.lock:
                    state.baseline_set = True
            else:
                with state.lock:
                    state.intensity = np.zeros(nV, np.float32)
                    state.t = tsec
                    state.n_frames += 1
                continue

        # ---- dOD -> temporal filters (measurement space) -> recon -> per-vertex ----
        ratio = np.asarray(I, float) / I0
        ratio = np.where(ratio > 0, ratio, np.nan)
        dod = np.nan_to_num(-np.log(ratio), nan=0.0, posinf=0.0, neginf=0.0)
        # high-pass on dOD (first-order, cutoff hp_fc Hz; 0 = off): removes drift and
        # sustained movement offsets.
        if hp_fc and hp_fc > 0:
            beta = 1.0 - np.exp(-dt / (1.0 / (2 * np.pi * hp_fc)))
            hp_base = dod.copy() if hp_base is None else hp_base + beta * (dod - hp_base)
            dod = dod - hp_base
        else:
            hp_base = None
        # low-pass on dOD (first-order EMA, cutoff lp_fc Hz; 0 = off) -- the partner of
        # the HP, same units. In measurement space, so all temporal filtering precedes
        # the reconstruction (equivalent to smoothing the image since W is linear).
        if lp_fc and lp_fc > 0:
            alpha = 1.0 - np.exp(-2 * np.pi * lp_fc * dt)
            lp_state = dod.copy() if lp_state is None else lp_state + alpha * (dod - lp_state)
            dod = lp_state
        else:
            lp_state = None
        # reconstruct the filtered dOD
        hbo, hbr = rc.reconstruct_frame(W, dod)
        # global mean suppression on the image (stats tracked always; applied when on)
        hbo = gms_regress(gms["hbo"], hbo, gmr_w["hbo"], gmr_lam, gmr_warm, gmr_on)
        hbr = gms_regress(gms["hbr"], hbr, gmr_w["hbr"], gmr_lam, gmr_warm, gmr_on)
        img = hbo if chrom == "hbo" else hbr
        # colour scale: auto = fast-tracking robust max (recovers ~5 s after motion);
        # manual = fixed +/- max set on the page. Report whichever as state.vmax.
        p95 = float(np.percentile(np.abs(img), 95))
        av = 1.0 - np.exp(-dt / 5.0)                    # ~5 s tracker, up AND down
        base_vmax = max(base_vmax + av * (p95 - base_vmax), 1e-12)
        scale = base_vmax if auto_scale else max(manual_max, 1e-12)
        if cedalion:                        # img is already per brain vertex
            vv = np.clip(img / scale, -1, 1).astype(np.float32)
        else:                               # parcel value -> its vertices
            vv = np.zeros(nV, np.float32)
            vv[mask] = np.clip(img[vpi[mask]] / scale, -1, 1)
        with state.lock:
            state.intensity = vv
            state.t = tsec
            state.n_frames += 1
            state.vmax = float(scale)


# ------------------------------------------------------------------ web
PAGE = """<!doctype html><html><head><meta charset="utf-8">
<title>ninjaNIRS live recon</title>
<script src="https://cdn.plot.ly/plotly-2.35.2.min.js"></script>
<style>
 body{margin:0;font-family:system-ui,sans-serif;background:#111;color:#eee}
 #bar{padding:8px 12px;display:flex;flex-direction:column;gap:6px;background:#1a1a1a}
 .row{display:flex;gap:8px;align-items:center;flex-wrap:wrap}
 .sep{color:#555;margin:0 2px}
 .vlabel{color:#888;font-size:13px}
 .brand{color:#c0273d;font-weight:700;margin-right:4px}
 .chk{color:#eee;font-size:13px;display:flex;align-items:center;gap:5px;cursor:pointer}
 #cmax{width:96px}
 #cmax:read-only{opacity:.55}
 button{background:#2a2a2a;color:#eee;border:1px solid #444;border-radius:6px;padding:6px 12px;cursor:pointer}
 button:hover{border-color:#c0273d}
 input[type=number],input[type=text]{width:64px;background:#2a2a2a;color:#eee;border:1px solid #444;border-radius:5px;padding:5px;font-size:13px}
 #status{font-family:monospace;font-size:13px;color:#aaa;margin-left:auto}
 #brain{width:100vw;height:calc(100vh - 46px)}
</style></head><body>
<div id="bar">
  <div class="row">
    <b class="brand">ninjaNIRS live recon</b>
    <button onclick="setBaseline()">Set baseline</button>
    <span class="sep">|</span>
    <button onclick="setChrom('hbo')">HbO</button>
    <button onclick="setChrom('hbr')">HbR</button>
    <span class="sep">|</span>
    <span class="vlabel">HP</span>
    <input id="hp" type="number" min="0" step="0.005" value="__HP0__" oninput="setHP(this.value)"><span class="vlabel">Hz</span>
    <span class="vlabel">LP</span>
    <input id="lp" type="number" min="0" step="0.01" value="__LP0__" oninput="setLP(this.value)"><span class="vlabel">Hz</span>
    <span class="sep">|</span>
    <label class="chk"><input type="checkbox" id="auto" checked onchange="setAuto(this.checked)"> Auto scale</label>
    <span class="vlabel">max &plusmn;</span>
    <input id="cmax" type="text" value="" oninput="onCmaxInput(this.value)" readonly>
    <span class="sep">|</span>
    <label class="chk" title="Global mean suppression: regress out the weighted spatial-mean signal"><input type="checkbox" id="gmr" onchange="setGmr(this.checked)"> GMS</label>
  </div>
  <div class="row">
    <span class="vlabel">view</span>
    <button onclick="setView('left')">Left</button>
    <button onclick="setView('right')">Right</button>
    <button onclick="setView('anterior')">Anterior</button>
    <button onclick="setView('posterior')">Posterior</button>
    <button onclick="setView('superior')">Superior</button>
    <span id="status">connecting…</span>
  </div>
</div>
<div id="brain"></div>
<script>
const G = __GEOM__;
const N = G.x.length;
const trace = {type:'mesh3d', x:G.x, y:G.y, z:G.z, i:G.i, j:G.j, k:G.k,
  intensity:new Array(N).fill(0),
  // +ve change -> red, -ve -> blue (HbO increase = red; HbR decrease = blue): fNIRS convention
  colorscale:[[0,'rgb(5,48,97)'],[0.5,'rgb(247,247,247)'],[1,'rgb(103,0,31)']],
  cmin:-1, cmax:1, showscale:true, colorbar:{title:'Δ (a.u.)'},
  lighting:{ambient:.55,diffuse:.6,specular:.15,roughness:.9},
  lightposition:{x:100,y:200,z:300}, flatshading:false};
const layout = {paper_bgcolor:'#111', font:{color:'#eee'},
  scene:{xaxis:{visible:false},yaxis:{visible:false},zaxis:{visible:false},
         aspectmode:'data', camera:{eye:{x:1.4,y:1.3,z:0.9}}},
  uirevision:'keep', margin:{l:0,r:0,t:0,b:0}};
Plotly.newPlot('brain',[trace],layout,{responsive:true});
async function tick(){
  try{
    const d = await (await fetch('/frame')).json();
    Plotly.restyle('brain', {intensity:[d.intensity]}, [0]);
    if(document.getElementById('auto').checked && d.vmax!=null){
      document.getElementById('cmax').value = d.vmax.toExponential(2);  // show live max
    }
    const st = document.getElementById('status');
    if(!d.connected){
      st.textContent = '○ waiting for data · '+d.chrom.toUpperCase();
    } else if(!d.baseline_set){
      st.textContent = '● live · capturing baseline… · '+d.chrom.toUpperCase();
    } else {
      st.textContent = '● live · t='+d.t.toFixed(1)+'s · '+d.chrom.toUpperCase()+' · '+d.n+' frames';
    }
  }catch(e){ document.getElementById('status').textContent='server unreachable'; }
}
setInterval(tick, 1000); tick();
function setBaseline(){ fetch('/baseline',{method:'POST'}); }
function setGmr(on){ fetch('/gmr?on='+(on?1:0)); }
function setChrom(c){ fetch('/chrom?c='+c); }
function setHP(v){ fetch('/hp?f='+encodeURIComponent(v||0)); }
function setLP(v){ fetch('/lp?f='+encodeURIComponent(v||0)); }
function setScale(v){ const x=parseFloat(v); if(isFinite(x)&&x>0) fetch('/scale?max='+encodeURIComponent(x)); }
function onCmaxInput(v){ if(!document.getElementById('auto').checked) setScale(v); }
function setAuto(on){
  fetch('/autoscale?on='+(on?1:0));
  const box=document.getElementById('cmax');
  box.readOnly = on;                          // editable only in manual mode
  if(!on && box.value) setScale(box.value);   // seed manual from the current max
}
// anatomical camera presets (mesh is RAS+: +x=Right, +y=Anterior, +z=Superior)
const D = 2.2;
const VIEWS = {
  left:      {eye:{x:-D,y:0,z:0}, up:{x:0,y:0,z:1}},
  right:     {eye:{x: D,y:0,z:0}, up:{x:0,y:0,z:1}},
  anterior:  {eye:{x:0,y: D,z:0}, up:{x:0,y:0,z:1}},
  posterior: {eye:{x:0,y:-D,z:0}, up:{x:0,y:0,z:1}},
  superior:  {eye:{x:0,y:0,z: D}, up:{x:0,y:1,z:0}}   // looking down, anterior points up
};
let viewRev = 0;
function setView(n){
  const v = VIEWS[n]; if(!v) return;
  viewRev++;  // bump uirevision so the explicit camera wins, then stays put on data updates
  Plotly.relayout('brain', {'scene.camera':{eye:v.eye, up:v.up, center:{x:0,y:0,z:0}},
                            uirevision:'v'+viewRev});
}
</script></body></html>"""


class IndexHandler(tornado.web.RequestHandler):
    def initialize(self, html):
        self.html = html

    def get(self):
        self.write(self.html)


class FrameHandler(tornado.web.RequestHandler):
    def initialize(self, state):
        self.state = state

    def get(self):
        with self.state.lock:
            payload = dict(intensity=self.state.intensity.round(3).tolist(),
                           t=self.state.t, baseline_set=self.state.baseline_set,
                           chrom=self.state.chrom, n=self.state.n_frames,
                           connected=self.state.connected, vmax=self.state.vmax)
        self.set_header("Content-Type", "application/json")
        self.write(json.dumps(payload))


class BaselineHandler(tornado.web.RequestHandler):
    def initialize(self, state):
        self.state = state

    def post(self):
        with self.state.lock:
            self.state.request_baseline = True
        self.write("ok")


class ChromHandler(tornado.web.RequestHandler):
    def initialize(self, state):
        self.state = state

    def get(self):
        c = self.get_argument("c", "hbo")
        if c in ("hbo", "hbr"):
            with self.state.lock:
                self.state.chrom = c
        self.write("ok")


class HPHandler(tornado.web.RequestHandler):
    def initialize(self, state):
        self.state = state

    def get(self):
        try:
            f = max(0.0, float(self.get_argument("f", "0")))
        except ValueError:
            f = 0.0
        with self.state.lock:
            self.state.hp_cutoff = f
        self.write("ok")


class LPHandler(tornado.web.RequestHandler):
    def initialize(self, state):
        self.state = state

    def get(self):
        try:
            f = max(0.0, float(self.get_argument("f", "0")))
        except ValueError:
            f = 0.0
        with self.state.lock:
            self.state.lp_cutoff = f
        self.write("ok")


class AutoScaleHandler(tornado.web.RequestHandler):
    def initialize(self, state):
        self.state = state

    def get(self):
        on = self.get_argument("on", "1") in ("1", "true", "on")
        with self.state.lock:
            self.state.auto_scale = on
        self.write("ok")


class ScaleHandler(tornado.web.RequestHandler):
    def initialize(self, state):
        self.state = state

    def get(self):
        try:
            m = abs(float(self.get_argument("max", "1e-6")))
        except ValueError:
            m = 1e-6
        with self.state.lock:
            self.state.manual_max = max(m, 1e-12)
        self.write("ok")


class GmrHandler(tornado.web.RequestHandler):
    def initialize(self, state):
        self.state = state

    def get(self):
        on = self.get_argument("on", "0") in ("1", "true", "on")
        with self.state.lock:
            self.state.gmr = on
        self.write("ok")


def main():
    ap = argparse.ArgumentParser(description="Live 3D fNIRS recon server")
    ap.add_argument("--source", choices=["lsl", "replay"], default="lsl")
    ap.add_argument("--replay", help="recording .npz/.xdf for --source replay")
    ap.add_argument("--operator", default=os.path.join(HERE, "recon_operator.npz"))
    ap.add_argument("--port", type=int, default=5008)
    ap.add_argument("--rate", type=float, default=2.0, help="recon/update rate (Hz)")
    ap.add_argument("--lp-cutoff", type=float, default=0.04,
                    help="low-pass cutoff on dOD in Hz (0 = off); partner of --hp-cutoff")
    ap.add_argument("--baseline", type=float, default=15.0, help="baseline window (s)")
    ap.add_argument("--stream-name", default="ninjaNIRS_Data")
    ap.add_argument("--resolve-timeout", type=float, default=10.0)
    ap.add_argument("--reconnect-after", type=float, default=8.0,
                    help="seconds of no data before re-resolving the stream")
    ap.add_argument("--noise-weight", action=argparse.BooleanOptionalAction, default=True,
                    help="rebuild W with per-channel C_meas noise weighting at baseline")
    ap.add_argument("--peer", default=None,
                    help="sender IP to add as an LSL KnownPeer (bypasses multicast discovery)")
    ap.add_argument("--hp-cutoff", type=float, default=0.0,
                    help="high-pass cutoff on dOD in Hz (0 = off); removes drift/movement offsets")
    ap.add_argument("--gmr-tau", type=float, default=30.0,
                    help="global-mean-suppression regression memory in seconds (forgetting factor)")
    args = ap.parse_args()

    if args.peer:
        # write ~/lsl_api/lsl_api.cfg so liblsl also unicasts to the sender (no multicast needed)
        cfgdir = os.path.expanduser("~/lsl_api")
        os.makedirs(cfgdir, exist_ok=True)
        with open(os.path.join(cfgdir, "lsl_api.cfg"), "w") as f:
            f.write(f"[lab]\nKnownPeers = {{{args.peer}}}\n")
        print(f"[live] KnownPeers={args.peer} -> {cfgdir}/lsl_api.cfg (unicast discovery)")

    op = rc.load_operator(args.operator)
    V = np.asarray(op["brain_vertices"], float)
    F = np.asarray(op["brain_faces"], int)
    if V.shape[0] == 0:
        sys.exit("Operator has no brain mesh — rebuild with build_recon_operator.py")
    if args.source == "replay" and not args.replay:
        sys.exit("--source replay needs --replay PATH")

    geom = dict(x=V[:, 0].round(2).tolist(), y=V[:, 1].round(2).tolist(),
                z=V[:, 2].round(2).tolist(),
                i=F[:, 0].tolist(), j=F[:, 1].tolist(), k=F[:, 2].tolist())
    page = (PAGE.replace("__GEOM__", json.dumps(geom))
                .replace("__HP0__", f"{args.hp_cutoff:g}")
                .replace("__LP0__", f"{args.lp_cutoff:g}"))

    state = State(V.shape[0], hp_cutoff=args.hp_cutoff, lp_cutoff=args.lp_cutoff)
    source = replay_source(args) if args.source == "replay" else lsl_source(args)
    threading.Thread(target=recon_worker, args=(op, state, source, args), daemon=True).start()

    app = tornado.web.Application([
        (r"/", IndexHandler, dict(html=page)),
        (r"/frame", FrameHandler, dict(state=state)),
        (r"/baseline", BaselineHandler, dict(state=state)),
        (r"/chrom", ChromHandler, dict(state=state)),
        (r"/hp", HPHandler, dict(state=state)),
        (r"/lp", LPHandler, dict(state=state)),
        (r"/autoscale", AutoScaleHandler, dict(state=state)),
        (r"/scale", ScaleHandler, dict(state=state)),
        (r"/gmr", GmrHandler, dict(state=state)),
    ])
    app.listen(args.port, address="0.0.0.0")
    print(f"[live] serving on http://0.0.0.0:{args.port}/  (source={args.source}, "
          f"rate={args.rate} Hz, LP={args.lp_cutoff} Hz)")
    tornado.ioloop.IOLoop.current().start()


if __name__ == "__main__":
    main()
