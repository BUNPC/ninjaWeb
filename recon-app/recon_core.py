"""
Shared reconstruction core for the live recon app.
==================================================

Pure numpy -- no cedalion, no bokeh. Used by both the offline validation and
the Bokeh app so the math is identical in playback and (later) live mode.

Pipeline:  intensity -> dOD (vs baseline) -> W @ dOD -> dHbO, dHbR per parcel.
"""

import numpy as np


def load_operator(path):
    """Load a recon operator .npz.

    Two kinds are supported, distinguished by the "mode" field:
      * "parcel" (default / build_recon_operator.py): a baked parcel-space W plus
        the parcel->vertex map for display.
      * "cedalion_vertex" (build_W_cedalion.py): the C_meas-independent factors
        (Dbrain, F, lambda_R, lambda_meas, mua2conc) so W is rebuilt per baseline
        with live C_meas -- output is per brain vertex (no parcel step).
    """
    d = np.load(path, allow_pickle=True)
    mode = str(d["mode"]) if "mode" in d else "parcel"

    if mode == "cedalion_vertex":
        return {
            "mode": "cedalion_vertex",
            "Dbrain": d["Dbrain"].astype(np.float32),    # (n_wl, nV, n_ch)
            "F": d["F"].astype(np.float64),              # (n_wl, n_ch, n_ch)
            "lambda_R": d["lambda_R"].astype(np.float64),        # (n_wl,)
            "lambda_meas": d["lambda_meas"].astype(np.float64),  # (n_wl,)
            "mua2conc": d["mua2conc"].astype(np.float64),        # (2, n_wl) [HbO;HbR], uM
            "gmr_weight": d["gmr_weight"].astype(np.float64) if "gmr_weight" in d
                          else np.zeros((0, 0)),                 # (2, nV) 1/posterior-var, or empty
            "prior_R": d["prior_R"].astype(np.float64) if "prior_R" in d
                       else np.zeros((0, 0)),                    # (n_wl, nV) unscaled prior, live wt
            "col_ch": np.asarray(d["col_ch"], int),
            "col_wl": np.asarray(d["col_wl"], int),
            "chan_xy": d["chan_xy"],
            "wavelengths": d["wavelengths"],
            "n_vertices": int(d["n_vertices"]),
            "n_meas": int(d["n_meas"]),
            "n_ch": int(d["n_ch"]),
            "brain_vertices": d["brain_vertices"],       # (nV, 3), aligned with Dbrain
            "brain_faces": d["brain_faces"],             # (F, 3)
        }

    return {
        "mode": "parcel",
        "W": d["W"].astype(np.float32),                 # (2nP, n_meas)
        "n_parcels": int(d["n_parcels"]),
        "n_meas": int(d["n_meas"]),
        "parcel_names": d["parcel_names"],
        "parcel_xy": d["parcel_xy"],                     # (nP, 2)
        "parcel_net": d["parcel_net"],
        "parcel_hemi": d["parcel_hemi"],
        "chan_xy": d["chan_xy"],                         # (n_meas, 2)
        "wavelengths": d["wavelengths"],
        # brain mesh for the 3D view (empty arrays if the operator predates it)
        "brain_vertices": d["brain_vertices"] if "brain_vertices" in d else np.zeros((0, 3), np.float32),
        "brain_faces": d["brain_faces"] if "brain_faces" in d else np.zeros((0, 3), np.int32),
        "vertex_parcel_idx": d["vertex_parcel_idx"] if "vertex_parcel_idx" in d else np.zeros((0,), np.int32),
        # for on-the-fly noise-weighted rebuild of W (empty/defaults if operator predates it)
        "col_ch": d["col_ch"] if "col_ch" in d else np.zeros((0,), int),
        "col_wl": d["col_wl"] if "col_wl" in d else np.zeros((0,), int),
        "A_parcel": d["A_parcel"] if "A_parcel" in d else np.zeros((0, 0, 0), np.float32),
        "Einv": d["Einv"] if "Einv" in d else np.eye(2),
        "n_ch": int(d["n_ch"]) if "n_ch" in d else 0,
        "alpha": float(d["alpha"]) if "alpha" in d else 10.0,
    }


def load_recording(path):
    """Load a saved recording. Returns (data, timestamps, srate).

    data: (n_samples, n_meas) intensity, in MeasList column order.
    Supports .npz (from lsl_auto_collector) and .xdf (from LabRecorder).
    """
    if path.endswith(".npz"):
        d = np.load(path, allow_pickle=True)
        if "data" not in d:
            raise ValueError("this .npz has no 'data' array (saved with --no-data?)")
        data = np.asarray(d["data"], dtype=np.float64)
        ts = np.asarray(d["timestamp"], float) if "timestamp" in d else None
        sr = float(d["nominal_srate"]) if "nominal_srate" in d else None
        return data, ts, sr

    if path.endswith(".xdf"):
        import pyxdf
        streams, _ = pyxdf.load_xdf(path, dejitter_timestamps=True)
        s = next(st for st in streams if st["info"]["name"][0] == "ninjaNIRS_Data")
        x = np.asarray(s["time_series"], dtype=np.float64)
        data = x[:, 2:]                                  # drop ch0=sample_index, ch1=frame_count
        ts = np.asarray(s["time_stamps"], float)
        sr = float(s["info"]["nominal_srate"][0])
        return data, ts, sr

    raise ValueError(f"unknown recording type: {path} (expected .npz or .xdf)")


def compute_dod(data, baseline_slice):
    """intensity -> change in optical density vs a baseline window.

    data: (n_samples, n_meas). baseline_slice: slice or index array for I0.
    Bad/zero/negative channels are zeroed (they must not feed NaN into the
    matvec, which would poison every parcel).
    """
    I0 = np.nanmean(data[baseline_slice], axis=0)
    I0 = np.where(np.abs(I0) < 1e-12, np.nan, I0)
    ratio = data / I0
    ratio = np.where(ratio > 0, ratio, np.nan)
    dod = -np.log(ratio)
    return np.nan_to_num(dod, nan=0.0, posinf=0.0, neginf=0.0)   # (n_samples, n_meas)


def reconstruct(W, dod):
    """Apply the operator. dod: (n_samples, n_meas) -> (dHbO, dHbR) each (n_samples, nP)."""
    img = dod @ W.T.astype(np.float64)                  # (n_samples, 2nP)
    nP = W.shape[0] // 2
    return img[:, :nP], img[:, nP:]


def reconstruct_frame(W, dod_row):
    """Single-frame version for live mode. dod_row: (n_meas,) -> (dHbO, dHbR) each (nP,)."""
    img = W.astype(np.float64) @ dod_row
    nP = W.shape[0] // 2
    return img[:nP], img[nP:]


def smooth_time(x, sr, seconds=2.0):
    """Centered boxcar low-pass along time (axis 0). Dependency-free (numpy only).

    Hemodynamics live below ~0.1 Hz, so a ~2 s moving average removes most of the
    per-frame measurement/pulsatile noise that swamps single-frame recon maps.
    seconds<=0 disables it.
    """
    if not sr or sr <= 0 or seconds <= 0:
        return x
    w = int(round(seconds * sr))
    if w <= 1 or x.shape[0] <= w:
        return x
    c = np.cumsum(np.insert(x, 0, 0.0, axis=0), axis=0)     # (n+1, k)
    ma = (c[w:] - c[:-w]) / w                                # (n-w+1, k)
    pad_l = (w - 1) // 2
    pad_r = (w - 1) - pad_l
    return np.pad(ma, ((pad_l, pad_r), (0, 0)), mode="edge")


def compute_cmeas(frames):
    """Per-channel measurement variance C_meas from a baseline window of intensity.

    frames: (B, n_meas) raw intensity. Uses the std of the first difference of I,
    std(diff(I)): differencing acts as a high-pass, so slow drifts do not inflate the
    noise estimate -- only genuine (fast) measurement noise counts. Dividing by
    mean(I) turns it into an OD-noise estimate, since dOD = -ln(I/I0):
        C_meas ~= ( std(diff(I)) / mean(I) )^2
    Dead/near-zero channels get a huge value (-> down-weighted to ~0 by whitening).
    Returns C_meas (n_meas,).
    """
    frames = np.asarray(frames, float)
    mean = np.nanmean(frames, axis=0)
    if frames.shape[0] >= 2:
        std = np.nanstd(np.diff(frames, axis=0), axis=0)   # std of diff(I): drift removed
    else:
        std = np.nanstd(frames, axis=0)                    # fallback if only one frame
    with np.errstate(divide="ignore", invalid="ignore"):
        cv = np.where(np.abs(mean) > 1e-12, std / np.abs(mean), np.inf)
    return cv ** 2                                           # (n_meas,)


def noise_weighted_W(op, cmeas):
    """Rebuild the operator W with per-channel noise weighting (C_meas).

    Whitens the parcel forward model by C_meas^{-1/2} per channel, solves the
    Tikhonov inverse on the whitened problem, and bakes C_meas^{-1/2} back in so the
    result still applies to raw dOD (the online matvec is unchanged). Noisy channels
    contribute less; dead channels drop out. Falls back to the shipped W if the
    operator has no forward model stored.
    """
    A = np.asarray(op["A_parcel"], float)                    # (n_ch, nP, 2)
    if A.size == 0:
        return op["W"]
    n_ch, nP, n_wl = A.shape
    col_ch = np.asarray(op["col_ch"], int)
    col_wl = np.asarray(op["col_wl"], int)
    Einv = np.asarray(op["Einv"], float)
    alpha = float(op.get("alpha", 10.0))
    n_meas = col_ch.shape[0]
    cmeas = np.asarray(cmeas, float)

    # gather C per (Adot channel, wavelength) from the per-recording-column estimate
    C = np.full((n_wl, n_ch), np.nan)
    for c in range(n_meas):
        a, w = col_ch[c], col_wl[c]
        if a >= 0 and 0 <= w < n_wl:
            C[w, a] = cmeas[c]

    W_wl = []
    for w in range(n_wl):
        Cw = C[w].copy()
        finite = np.isfinite(Cw) & (Cw > 0)
        med = np.median(Cw[finite]) if finite.any() else 1.0
        Cw = np.where(finite, Cw, med) / med                 # relative to median (~1 typical)
        Cw = np.clip(Cw, 1e-3, 1e3)                          # guard extremes
        wgt = 1.0 / np.sqrt(Cw)                              # channel weight: noisy -> small
        Aw = A[:, :, w] * wgt[:, None]                       # whiten channels (rows)
        AAt = Aw @ Aw.T
        lam = alpha * np.trace(AAt) / n_ch
        Wt = Aw.T @ np.linalg.inv(AAt + lam * np.eye(n_ch))  # inverse on whitened y
        W_wl.append(Wt * wgt[None, :])                       # bake C^{-1/2} -> applies to raw dOD

    W_full = np.zeros((2 * nP, n_meas), np.float32)
    for c in range(n_meas):
        a, w = col_ch[c], col_wl[c]
        if a < 0 or not (0 <= w < n_wl):
            continue
        col = W_wl[w][:, a]
        W_full[:nP, c] = (Einv[0, w] * col).astype(np.float32)
        W_full[nP:, c] = (Einv[1, w] * col).astype(np.float32)
    return W_full


def rebuild_W_cedalion(op, cmeas):
    """Rebuild W for a "cedalion_vertex" operator from live C_meas (pure numpy).

    Reproduces cedalion.dot.image_recon.ImageRecon._get_W exactly, per wavelength:
        W_w = lambda_R_w * D_w @ inv( lambda_R_w * F_w + lambda_meas_w * diag(C_w) )
    then bakes cedalion's mua2conc (uM) and the channel matching into a single
    W_full (2*nV x n_meas), so the per-frame matvec (reconstruct_frame) is identical
    to the parcel path. Output rows are brain vertices (aligned with brain_vertices),
    [HbO(nV); HbR(nV)]. Verified against cedalion to ~3e-8 by build_W_cedalion.py.

    cmeas: (n_meas,) per recording-column OD-noise variance (from compute_cmeas).
    Returns (W_full, gmr_weight): W_full (2*nV, n_meas) float32; gmr_weight (2, nV)
    per-chromophore 1/posterior-variance for GMS (None if the prior R0 was not shipped).
    """
    D = np.asarray(op["Dbrain"], float)          # (n_wl, nV, n_ch)
    F = np.asarray(op["F"], float)               # (n_wl, n_ch, n_ch)
    lamR = np.asarray(op["lambda_R"], float)     # (n_wl,)
    lam_meas = np.asarray(op["lambda_meas"], float)
    m2c = np.asarray(op["mua2conc"], float)      # (2, n_wl)
    col_ch = np.asarray(op["col_ch"], int)
    col_wl = np.asarray(op["col_wl"], int)
    n_meas = int(op["n_meas"])
    n_wl, nV, n_ch = D.shape
    cmeas = np.asarray(cmeas, float)

    # per-channel C for each wavelength (default 1.0 where unmeasured/bad)
    C = np.ones((n_wl, n_ch))
    for c in range(n_meas):
        a, w = col_ch[c], col_wl[c]
        if a >= 0 and 0 <= w < n_wl and np.isfinite(cmeas[c]) and cmeas[c] > 0:
            C[w, a] = cmeas[c]

    W_wl = []
    for w in range(n_wl):
        M = lamR[w] * F[w] + lam_meas[w] * np.diag(C[w])
        W_wl.append(lamR[w] * D[w] @ np.linalg.inv(M))       # (nV, n_ch)

    W_full = np.zeros((2 * nV, n_meas), np.float32)
    for c in range(n_meas):
        a, w = col_ch[c], col_wl[c]
        if a < 0 or not (0 <= w < n_wl):
            continue
        col = W_wl[w][:, a]
        W_full[:nV, c] = (m2c[0, w] * col).astype(np.float32)
        W_full[nV:, c] = (m2c[1, w] * col).astype(np.float32)

    # posterior-variance GMS weight from this same live C_meas (Laura's
    # get_image_noise_posterior reduced to numpy). Needs the unscaled prior R0:
    #   mse_post_w = lambda_R_w * (R0_w - rowsum(W_w (x) D_w));  post_var = mua2conc^2 @ mse_post
    gmr_weight = None
    R0 = np.asarray(op.get("prior_R", np.zeros((0, 0))), float)
    if R0.shape == (n_wl, nV):
        mse = np.empty((n_wl, nV))
        for w in range(n_wl):
            mse[w] = lamR[w] * (R0[w] - np.einsum("vc,vc->v", W_wl[w], D[w]))
        mse = np.clip(mse, 0.0, None)                        # guard tiny negatives
        post_var = (m2c ** 2) @ mse                          # (2, n_wl)@(n_wl, nV) -> (2, nV)
        with np.errstate(divide="ignore", invalid="ignore"):
            gmr_weight = np.where(np.isfinite(post_var) & (post_var > 0), 1.0 / post_var, 0.0)
    return W_full, gmr_weight
