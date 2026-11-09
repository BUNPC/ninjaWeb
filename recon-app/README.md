# ninjaWeb live image reconstruction (`recon-app`)

A **standalone** diffuse-optical image-reconstruction app for the ninjaNIRS /
ninjaWeb system. It is deliberately separate from the ninjaWeb acquisition UI:
the acquisition Pi streams data over LSL, and this app reconstructs a cortical
HbO/HbR image from it — in playback (saved file) or live (LSL) mode, in 2D or
on a 3D brain surface.

> **Scope:** real-time image reconstruction for live monitoring on a Raspberry Pi.
> Two operators are supported, chosen at run time with `--operator`: a lightweight
> **parcel** approximation (pure numpy, arbitrary units) and a full-resolution
> **cedalion** operator that reproduces cedalion's `ImageRecon` with Laura's
> parameters (25 000 vertices, µM). Either way the Pi runs **pure numpy** at run
> time. See [Two operators](#two-operators) and [Raspberry Pi setup](#raspberry-pi-setup-recon-pi).

---

## Two operators

Pick one at run time with `--operator`:

| | `recon_operator.npz` (parcel) | `recon_operator_cedalion.npz` (cedalion) |
|---|---|---|
| Built by | `build_recon_operator.py` (numpy) | `build_W_cedalion.py` (cedalion `ImageRecon`) |
| Spatial units | 396 Schaefer parcels | 25 000 brain vertices (full resolution) |
| Math | numpy Tikhonov + diagonal `C_meas` | cedalion's exact `W`, Laura's params, reduced to numpy |
| Units | arbitrary | µM (via cedalion's `mua2conc`) |
| In the repo? | yes (~5 MB) | **no** — 102 MB, build or copy it (see setup) |
| Runtime deps | numpy | numpy (cedalion only to *build* it) |

**Either way the Pi runs pure numpy at run time.** cedalion is used only offline
(or once on the Pi) to *build* the cedalion operator: `build_W_cedalion.py` extracts
cedalion's C_meas-independent factors (`D`, `F`, `λ`, `mua2conc`, prior `R0`), and
`recon_core.rebuild_W_cedalion()` reproduces cedalion's `W` from them at each
baseline (verified against `ImageRecon` to ~1e-8). Both operators then feed the same
per-frame `W · ΔOD` matvec.

Global mean suppression (GMS), the HbO/HbR toggle, HP/LP filters on ΔOD, auto/manual
colour scale, and the anatomical view buttons work with either operator. With the
cedalion operator, GMS uses Laura's `1/posterior-variance` weighting
(`get_image_noise_posterior`), recomputed from the live baseline noise.

Sensitivity matrix `Adot` (`sensitivity.nc`) and the brain mesh both come from your
cedalion MCX forward on icbm152, computed offline once.

---

## Two stages

```
OFFLINE (laptop, cedalion env, once per probe+head model)
  sensitivity.nc (Adot 561ch x 35018vtx x 2wl)  ─┐
  probe .SD (MeasList, 2D optode positions)      ─┼─►  build_recon_operator.py  ─►  recon_operator.npz
  icbm152 head model (brain mesh)                ─┘        (W: 2*396 x 1122, ~3.6 MB, + mesh)

ONLINE (Pi, numpy only)
  intensity frame (1122)  ─►  ΔOD vs baseline  ─►  img = W · ΔOD  ─►  ΔHbO/ΔHbR per parcel  ─►  2D / 3D display
```

Everything expensive is offline. The live step is a single matrix–vector
multiply plus an exponential moving average.

---

## The reconstruction math

### Offline — building `W` (`build_recon_operator.py`)

**1. Collapse the forward model to Schaefer parcels.** `Adot[ch, vtx, λ]` is the
sensitivity of each channel's optical density to absorption change at each brain
vertex. Sum each parcel's vertices (`P` = vertex→parcel 0/1 membership):

```
A_λ = Adot[:, :, λ] · P            # (561 channels × 396 parcels), per wavelength
```

Each parcel becomes one spatial basis function. Only the **396 parcels the probe
actually senses** (of 601 Schaefer parcels) are kept.

**2. Regularized minimum-norm inverse, per wavelength (Tikhonov):**

```
W_λ    = A_λᵀ (A_λ A_λᵀ + λ_reg I)⁻¹        # (396 × 561)
λ_reg  = α · trace(A_λ A_λᵀ) / 561          # α = 10 (default --alpha)
```

Solves `minimize ‖y − A_λ x‖² + λ_reg‖x‖²`. The inverse is done in
*measurement space* (`A_λ A_λᵀ` is 561×561) so it stays small at any parcel count.
`λ_reg` is scaled to the forward model's mean eigenvalue — **it is regularization,
not a noise estimate** (see [Noise](#how-noise-is-handled)).

**3. Wavelengths → HbO/HbR (modified Beer–Lambert).**
`Δμa(λ) = ε_HbO(λ)·ΔHbO + ε_HbR(λ)·ΔHbR`, so per parcel:

```
[ΔHbO; ΔHbR] = E⁻¹ [Δμa_760; Δμa_850]      E = Prahl extinction matrix (2×2)
```

**4. Bake into one operator.** Channel matching (`.SD` MeasList ↔ Adot's
`S{src}D{det}` labels), the two `W_λ`, and `E⁻¹` fold into a single matrix
**`W` of shape (2·396 × 1122)** that maps a full ΔOD frame straight to
`[ΔHbO(396); ΔHbR(396)]`. Also saved: parcel names / 2D positions, and the brain
mesh (25 000 verts, 49 992 faces, vertex→parcel map) for the 3D view.

### Online — live/playback recon (`recon_core.py`, `live_recon_server.py`)

Per update (~2 Hz live, or per frame in playback), for intensity frame `I` (1122):

```
I₀   = mean intensity over the baseline window          # first ~15 s, or "Set baseline"
ΔOD  = −ln(I / I₀)                                       # natural log; bad/≤0 channels → 0
ΔOD  = highpass(ΔOD); ΔOD = lowpass(ΔOD)                 # optional first-order EMA filters (Hz)
img  = W · ΔOD                                           # the reconstruction (one matvec)
ΔHbO = img[:n], ΔHbR = img[n:]                           # n = 396 parcels or 25 000 vertices
img  = gms(img)                                          # optional global mean suppression
```

At baseline the live server also estimates `C_meas` from the window and rebuilds `W`
(parcel: whitened Tikhonov; cedalion: Laura's `W` from the live noise). Display
colours each vertex by its value (cedalion) or its parcel's value (parcel):
**blue = negative, red = positive** (HbO increase = red).

---

## How noise is handled

This app now estimates per-channel measurement noise from the baseline window and
folds it into the operator as `C_meas` (on by default). Three *different* "noise"
ideas exist in the wider system — don't conflate them:

1. **ninjaWeb acquisition noise estimation** (sender side, `data-server/nn_parser.py`).
   The "Noise Estimation" button collects a window of frames and computes, per
   channel, `noise_snr = std/mean` (coefficient of variation) for the
   signal-quality / cap-fit display. It is saved to `noise_estimation.mat`.
   **It is not streamed over LSL and not used by this recon.**

2. **cedalion's recon `C_meas`** (your offline snakemake pipeline:
   `Cmeas: enable: true`, `noise_est_method: posterior`). cedalion weights its
   inverse by the measurement covariance so noisy channels count less.
   **This app does none of that.**

3. **This recon-app.** At baseline it computes per-channel `C_meas = (std/mean)²`
   over the baseline intensity window and rebuilds `W` with **channel whitening**
   (noisy channels down-weighted, near-dead channels dropped) — see below. A scalar
   Tikhonov `λ_reg = α·trace(ÃÃᵀ)/n_ch` still sets the overall strength, and a ~4 s
   temporal EMA smooths in time. Toggle with `--noise-weight/--no-noise-weight`
   (live & 3D) or `RECON_NOISE_WEIGHT=0` (2D).

### How the noise weighting works

The baseline window doubles as the noise estimate: since `OD = −ln(I/I₀)`, error
propagation gives `var(ΔOD) ≈ (std/mean)²` per channel — computed by
`recon_core.compute_cmeas()`. `recon_core.noise_weighted_W()` then whitens each
channel of the parcel forward model by `C_meas^{-1/2}`, solves the Tikhonov inverse
on the whitened problem, and bakes `C_meas^{-1/2}` back in so the result still
applies to raw ΔOD (the online matvec is unchanged):

```
Ã_λ = C_meas^{-1/2} · A_λ           # whiten channels
W_λ = Ã_λᵀ (Ã_λ Ã_λᵀ + λ_reg I)⁻¹ · C_meas^{-1/2}
```

`C_meas` is normalised to its median (relative weighting) and clipped, so noisier-
than-typical channels are down-weighted and near-dead channels drop out. The live
server rebuilds `W` the moment a baseline is set (and on every "Set baseline"); the
saved-file views build it from the baseline slice. It's a **diagonal** `C_meas`
(per-channel variance) — not cedalion's full posterior covariance, but it captures
the dominant effect: bad channels stop smearing into the maps.

---

## Differences from cedalion / limitations

Your snakemake config runs a much more rigorous recon. This app omits, on purpose:

- **Resolution:** 396 **parcels** here vs cedalion's ~35 000 **vertices**
  (`spatial_basis: false`, `BRAIN_ONLY: false`). Biggest difference; why maps look blocky.
- **Regularization:** scalar α **+ a diagonal `C_meas`** (per-channel variance from
  the baseline std/mean) here, vs cedalion's `alpha_meas: 1e4`, `alpha_spatial: 1e-3`,
  `lambda_spatial_depth`, and full posterior `C_meas`. No spatial/depth weighting here.
- **Units:** arbitrary — Prahl ε folded directly, natural-log OD, **no DPF/unit
  calibration** (cedalion's `mua2conc`). Pattern is meaningful; absolute μM is not.
- No channel pruning, short-separation regression, or motion correction.

For anything quantitative, use cedalion's offline pipeline as the reference.

---

## Files

| File | Runs on | Purpose |
|---|---|---|
| `build_recon_operator.py` | laptop (cedalion) | Build the **parcel** `recon_operator.npz` from `sensitivity.nc` + probe `.SD` + head model. |
| `build_W_cedalion.py` | laptop or Pi (cedalion) | Build the **cedalion** `recon_operator_cedalion.npz` (cedalion `ImageRecon`, Laura's params); `--check` self-verifies vs cedalion. |
| `recon_operator.npz` | — | Parcel operator `W` + parcel info + brain mesh (generated; ships in repo, ~5 MB). |
| `recon_operator_cedalion.npz` | — | Cedalion operator: factors `D/F/λ/mua2conc/R0` + mesh (generated; **not** in repo, 102 MB). |
| `recon_core.py` | both | Shared numpy: load operator/recording, ΔOD, `C_meas`, `W·y`, parcel & cedalion `W` rebuild. No cedalion/bokeh. |
| `main.py` | Pi/laptop | 2D Bokeh app — parcel topography playback of a saved file. |
| `make_recon_3d.py` | Pi/laptop | Writes a standalone interactive 3D brain HTML (Plotly) from a saved file. |
| `live_recon_server.py` | Pi/laptop | **Live** 3D brain in the browser (Tornado + Plotly.js); LSL or replay; HP/LP, GMS, views. |
| `nnrecon-live.service` | Pi | systemd unit to run `live_recon_server.py` at boot. |

## Raspberry Pi setup (recon Pi)

The recon Pi is a **receiver**: the acquisition Pi (Pi Zero 2 W) streams intensity
over LSL (`ninjaNIRS_Data`), and this Pi reconstructs the image and serves the 3D
brain page. Tested on a **Raspberry Pi 5 (8 GB)**, Raspberry Pi OS 64-bit
(Bookworm), user `NinjaNIRS`. Both Pis must be on the same network.

> The runtime is **pure numpy** — you do **not** need cedalion on the Pi to *run*
> recon. cedalion is only needed if you want to *build* the cedalion operator on the
> Pi (step 6); otherwise build it on the laptop and copy it over.

### 1. System packages
```bash
sudo apt update
sudo apt install -y git cmake build-essential python3-venv python3-dev
```

### 2. liblsl (build from source — no aarch64 wheel)
```bash
git clone --depth 1 https://github.com/sccn/liblsl.git ~/liblsl
cmake -S ~/liblsl -B ~/liblsl/build -DCMAKE_BUILD_TYPE=Release
cmake --build ~/liblsl/build -j4
sudo cmake --install ~/liblsl/build        # installs /usr/local/lib/liblsl.so
sudo ldconfig
```

### 3. Python venv + runtime dependencies
```bash
python3 -m venv ~/nnrecon-env
~/nnrecon-env/bin/pip install --upgrade pip
~/nnrecon-env/bin/pip install numpy tornado pylsl plotly
# point pylsl at the liblsl we just built (the systemd unit also sets this):
export PYLSL_LIB=/usr/local/lib/liblsl.so
```

### 4. Copy the app + an operator
```bash
mkdir -p ~/recon-app
# from the laptop repo, copy the code + the parcel operator (ships in the repo):
scp recon-app/*.py recon-app/nnrecon-live.service recon-app/recon_operator.npz \
    NinjaNIRS@ninja-pi-testSK:~/recon-app/
```
The **parcel** operator (`recon_operator.npz`) runs out of the box. The
full-resolution **cedalion** operator (`recon_operator_cedalion.npz`, 102 MB) is
**not** in the repo — either copy it from the laptop or build it (step 6):
```bash
scp recon-app/recon_operator_cedalion.npz NinjaNIRS@ninja-pi-testSK:~/recon-app/
```

### 5. Run
```bash
# parcel operator (default):
~/nnrecon-env/bin/python ~/recon-app/live_recon_server.py --source lsl --port 5008
# full-resolution cedalion operator:
~/nnrecon-env/bin/python ~/recon-app/live_recon_server.py --source lsl \
    --operator ~/recon-app/recon_operator_cedalion.npz --port 5008
# then open http://<pi-ip>:5008/  (rotate/zoom, Set baseline, HbO/HbR, GMS, views)
```
If the stream isn't found (different subnet / Tailscale), bypass multicast
discovery with the sender's IP: `--peer <acquisition-pi-ip>`. Test without hardware
using a saved recording: `--source replay --replay RECORDING.npz`.

### 6. (Optional) build the cedalion operator on the Pi
Only needed to (re)generate `recon_operator_cedalion.npz` on the Pi. cedalion's
declared deps have two aarch64 snags, worked around here:
```bash
git clone https://github.com/ibs-lab/cedalion.git ~/cedalion
# (a) pmcxcl = OpenCL Monte-Carlo forward engine: no aarch64 wheel, never used here
sed -i '/pmcxcl/d' ~/cedalion/pyproject.toml
~/nnrecon-env/bin/pip install vtk
~/nnrecon-env/bin/pip install -e ~/cedalion
# (b) pyvista 0.45 pins vtk<9.5 but the Pi has vtk 9.7; pyvista is only imported
#     (mesh decimation we never call), so install it without its vtk cap:
~/nnrecon-env/bin/pip install scooby
~/nnrecon-env/bin/pip install --no-deps "pyvista==0.45.*"
~/nnrecon-env/bin/python -c "import cedalion.dot.image_recon; print('cedalion import OK')"
# build (needs sensitivity.nc + probe .SD on the Pi):
~/nnrecon-env/bin/python ~/recon-app/build_W_cedalion.py \
    --sensitivity ~/path/to/sensitivity.nc --sd ~/recon-app/probe.SD
```
Building `W` takes ~10–20 s per "Set baseline" on the Pi (two 561×561 solves); that
is the only noticeable pause. Per-frame recon is a single matvec (~10–20 ms).

### 7. Start on boot (systemd)
`nnrecon-live.service` runs the server at boot and restarts it on crash. Edit its
`ExecStart` (user/paths/port, and add `--operator .../recon_operator_cedalion.npz`
or `--peer <ip>` if needed), then:
```bash
sudo cp ~/recon-app/nnrecon-live.service /etc/systemd/system/
sudo systemctl daemon-reload
sudo systemctl enable --now nnrecon-live.service
journalctl -u nnrecon-live.service -f      # watch logs / confirm it found the stream
```

---

## Running

**Build the operator (laptop, once):**
```bash
python build_recon_operator.py --alpha 10          # parcel operator
python build_W_cedalion.py --check                 # cedalion operator (+ self-check vs cedalion)
```

**2D playback (Bokeh):**
```bash
bokeh serve . --address 0.0.0.0 --allow-websocket-origin='*' --args RECORDING.npz
# open http://<host>:5006/recon-app
```

**Static 3D HTML from a saved file:**
```bash
python make_recon_3d.py RECORDING.npz --out recon_3d.html
```

**Live 3D server** (replay to test, LSL for real):
```bash
python live_recon_server.py --source replay --replay RECORDING.npz --port 5008
python live_recon_server.py --source lsl --port 5008                        # parcel operator
python live_recon_server.py --source lsl --operator recon_operator_cedalion.npz --port 5008
# open http://<host>:5008/  — rotate/zoom, Set baseline, HbO/HbR, GMS, HP/LP, views
```
Runs alongside `lsl_auto_collector.py` (both are independent LSL consumers), so
you can record and view live at the same time. To deploy on the Pi, see
[Raspberry Pi setup](#raspberry-pi-setup-recon-pi).

## Dependencies

- Offline build: `cedalion`, `xarray`, `scipy`, `numpy` (the cedalion env).
- Pi runtime: `numpy`, `bokeh` (2D) / `tornado` (live, ships with bokeh) /
  `plotly` (static 3D), `pylsl` (live). No cedalion.

## Key numbers (this probe / head model)

- `Adot`: 561 channels × 35 018 vertices × 2 wavelengths (760/850 nm); 25 000
  brain + 10 018 scalp vertices; 601 Schaefer parcels (**396 sensed** by the probe).
- Measurements per frame: 561 × 2 = **1122**. Acquisition ~9 Hz; recon ~1–2 Hz.
- `W`: (792 × 1122) float32; operator file ~4.6 MB incl. mesh.
