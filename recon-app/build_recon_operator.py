"""
Build the parcel-space image-reconstruction operator for the live recon app.
=============================================================================

RUN THIS ON THE LAPTOP (cedalion env) -- it needs the sensitivity matrix and
the probe .SD file. It produces a single compact file, `recon_operator.npz`,
that the Bokeh app loads on the Pi. No cedalion is needed at run time on the Pi
-- just numpy.

What it bakes into one matrix W (shape 2*nP x 1122):
  * channel matching: recording column c (in MeasList order) -> (Adot channel,
    wavelength), from the .SD MeasList vs Adot's 'S{src}D{det}' labels
  * parcel forward model: A_parcel = Adot summed over the brain vertices in each
    Schaefer parcel (parcels are the spatial basis)
  * Tikhonov pseudo-inverse per wavelength (measurement space, 561x561 solve)
  * wavelength -> HbO/HbR mixing via the 2x2 extinction matrix

So the Pi app just does:  img = W @ dOD   ->   [dHbO(nP); dHbR(nP)].

Also saved: parcel names and a 2D topographic position per parcel (the
sensitivity-weighted centroid of its channels' scalp positions), plus the raw
channel 2D positions -- everything the display needs, no head mesh required.

NOTE ON UNITS: HbO/HbR come out in arbitrary units. The spatial/temporal
pattern is meaningful; absolute concentrations need DPF/units calibration
against cedalion's own recon (a later step). The extinction values below are
the standard Prahl/Homer values.

Usage:
    python build_recon_operator.py \
        --sensitivity  ".../derivatives/cedalion/forward/icbm512/sensitivity.nc" \
        --sd           ".../probes/fullhead_..._s45moved.SD" \
        --out          "recon_operator.npz" \
        --alpha 0.1
"""

import argparse
import re

import numpy as np
import scipy.io as sio
import scipy.sparse as sp
import xarray as xr

# Standard molar extinction coefficients [cm^-1 / M]  (Prahl / Homer table)
#           HbO        HbR
EXT = {760: (1486.59, 3843.71),
       850: (2526.39, 1798.64)}

DEFAULTS = dict(
    sensitivity=r"C:/Users/sreek/Documents/software/fnirs_data/iRacing/derivatives/cedalion/forward/icbm512/sensitivity.nc",
    sd=r"C:/Users/sreek/Documents/software/ninjaWeb-system01/ninjaWeb/probes/fullhead_56x144_System2_update14_edited_FINAL_s45moved.SD",
    out=r"C:/Users/sreek/Documents/software/ninjaWeb-system01/ninjaWeb/recon-app/recon_operator.npz",
)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sensitivity", default=DEFAULTS["sensitivity"])
    ap.add_argument("--sd", default=DEFAULTS["sd"])
    ap.add_argument("--out", default=DEFAULTS["out"])
    ap.add_argument("--alpha", type=float, default=0.1,
                    help="Tikhonov regularization (fraction of mean eigenvalue)")
    ap.add_argument("--min-sens", type=float, default=1e-3,
                    help="keep parcels whose relative total sensitivity exceeds this")
    args = ap.parse_args()

    print(f"Loading sensitivity: {args.sensitivity}")
    ds = xr.open_dataset(args.sensitivity)
    A = ds["__xarray_dataarray_variable__"]                 # (channel, vertex, wl)
    adot_ch = [str(c) for c in ds["channel"].values]        # 'S10D127' ...
    wls = [float(w) for w in ds["wavelength"].values]       # [760., 850.]
    is_brain = ds["is_brain"].values                         # (vertex,)
    parcels = np.array([str(p) for p in ds["parcel"].values])
    n_ch, n_vtx, n_wl = A.shape
    print(f"  Adot: {n_ch} ch x {n_vtx} vtx x {n_wl} wl; wavelengths={wls}")

    ch_to_idx = {lab: i for i, lab in enumerate(adot_ch)}

    # ---- probe / MeasList ----
    print(f"Loading probe SD: {args.sd}")
    SD = sio.loadmat(args.sd)["SD"][0, 0]
    ML = np.asarray(SD["MeasList"]).astype(int)              # (1122, 4): src det _ wlIdx
    src2d = np.asarray(SD["SrcPos2D"], float)               # (nSrc, 2)
    det2d = np.asarray(SD["DetPos2D"], float)               # (nDet, 2)
    sd_lambda = np.asarray(SD["Lambda"], float).ravel()
    n_meas = ML.shape[0]
    print(f"  MeasList: {ML.shape}, Lambda={sd_lambda}, SrcPos2D={src2d.shape}, DetPos2D={det2d.shape}")

    # ---- channel matching: recording column c -> (adot channel idx, wl idx) ----
    col_ch = np.full(n_meas, -1, dtype=int)      # adot channel index per recording column
    col_wl = np.full(n_meas, -1, dtype=int)      # wavelength index (0/1) per recording column
    col_xy = np.full((n_meas, 2), np.nan)        # channel 2D pos per recording column
    unmatched = 0
    for c in range(n_meas):
        src, det, _, wl_idx = ML[c]
        lab = f"S{src}D{det}"
        a = ch_to_idx.get(lab, -1)
        if a < 0:
            unmatched += 1
            continue
        col_ch[c] = a
        col_wl[c] = wl_idx - 1                    # MeasList wl is 1-based
        col_xy[c] = 0.5 * (src2d[src - 1] + det2d[det - 1])
    print(f"  matched {int((col_ch >= 0).sum())}/{n_meas} columns "
          f"({unmatched} unmatched)")

    # ---- parcel forward model: A_parcel[wl] = Adot summed over brain vertices per parcel ----
    keep_vtx = is_brain.copy()
    # drop non-cortex parcels (medial wall / background)
    for p_i, p in enumerate(parcels):
        if ("Background" in p) or ("Medial_Wall" in p):
            keep_vtx[p_i] = False
    uniq = sorted(set(parcels[keep_vtx]))
    p_to_col = {p: j for j, p in enumerate(uniq)}
    nP0 = len(uniq)
    print(f"  brain parcels (excl. medial wall/background): {nP0}")

    # membership matrix P: (vertex, parcel), 1 where a kept brain vertex belongs
    rows, cols = [], []
    for v in np.where(keep_vtx)[0]:
        rows.append(v)
        cols.append(p_to_col[parcels[v]])
    P = sp.csr_matrix((np.ones(len(rows), np.float32), (rows, cols)),
                      shape=(n_vtx, nP0))

    Avals = A.values.astype(np.float64)          # (ch, vtx, wl)
    Aparc = np.stack([Avals[:, :, w] @ P for w in range(n_wl)], axis=2)  # (ch, nP0, wl)
    print(f"  A_parcel: {Aparc.shape}")

    # keep only parcels the probe actually senses
    tot = np.abs(Aparc).sum(axis=(0, 2))
    tot_rel = tot / (tot.max() + 1e-30)
    keepP = tot_rel > args.min_sens
    nP = int(keepP.sum())
    Aparc = Aparc[:, keepP, :]
    parcel_names = np.array(uniq)[keepP]
    print(f"  parcels sensed by probe: {nP}/{nP0}")

    # ---- Tikhonov inverse per wavelength: W_wl (nP x n_ch) ----
    W_wl = np.zeros((n_wl, nP, n_ch))
    for w in range(n_wl):
        Aw = Aparc[:, :, w].T                     # (nP, n_ch)  maps parcel->channel forward is Aw.T
        # measurement-space Tikhonov: W = A^T (A A^T + lam I)^-1, A = channel x parcel
        Achp = Aparc[:, :, w]                      # (n_ch, nP)
        AAt = Achp @ Achp.T                        # (n_ch, n_ch)
        lam = args.alpha * (np.trace(AAt) / n_ch)
        W_wl[w] = Achp.T @ np.linalg.inv(AAt + lam * np.eye(n_ch))
        print(f"  wl {wls[w]:.0f}nm: lam={lam:.3e}, W_wl={W_wl[w].shape}")

    # ---- extinction 2x2 and its inverse: [dmua_760; dmua_850] = E [dHbO; dHbR] ----
    E = np.array([[EXT[int(round(wls[0]))][0], EXT[int(round(wls[0]))][1]],
                  [EXT[int(round(wls[1]))][0], EXT[int(round(wls[1]))][1]]], float)
    Einv = np.linalg.inv(E)
    print(f"  extinction E=\n{E}\n  Einv=\n{Einv}")

    # ---- bake everything into W_full (2nP x n_meas), operating on dOD in recording order ----
    # For recording column c = (adot channel a, wl w):
    #   HbO rows  += Einv[0, w] * W_wl[w][:, a]
    #   HbR rows  += Einv[1, w] * W_wl[w][:, a]
    W_full = np.zeros((2 * nP, n_meas), dtype=np.float32)
    for c in range(n_meas):
        a, w = col_ch[c], col_wl[c]
        if a < 0 or w < 0:
            continue
        col = W_wl[w][:, a]                         # (nP,)
        W_full[:nP, c] = (Einv[0, w] * col).astype(np.float32)
        W_full[nP:, c] = (Einv[1, w] * col).astype(np.float32)

    # ---- parcel 2D topographic positions: sensitivity-weighted channel centroids ----
    sens_ch_parcel = np.abs(Aparc).sum(axis=2)     # (n_ch, nP)  channel sensitivity to each parcel
    parcel_xy = np.full((nP, 2), np.nan)
    for j in range(nP):
        wsum = 0.0
        acc = np.zeros(2)
        for c in range(n_meas):
            a = col_ch[c]
            if a < 0:
                continue
            s = sens_ch_parcel[a, j]
            if np.isfinite(col_xy[c, 0]) and s > 0:
                acc += s * col_xy[c]
                wsum += s
        if wsum > 0:
            parcel_xy[j] = acc / wsum

    # network label from Schaefer name (e.g. 'ContA_IPS_1_LH' -> 'ContA', hemi 'LH')
    def net(nm):
        m = re.match(r"([A-Za-z]+)", nm.split("_")[0]) if "_" in nm else None
        return nm.split("_")[0] if "_" in nm else nm
    def hemi(nm):
        return "LH" if nm.endswith("LH") else ("RH" if nm.endswith("RH") else "?")
    parcel_net = np.array([net(n) for n in parcel_names])
    parcel_hemi = np.array([hemi(n) for n in parcel_names])

    # ---- brain surface mesh (for the 3D view) from the SAME icbm152 head model ----
    # Same head model that produced Adot, so its 25000 brain vertices align in order
    # with Adot's is_brain vertices -> each mesh vertex maps to its parcel's value.
    brain_vertices = np.zeros((0, 3), np.float32)
    brain_faces = np.zeros((0, 3), np.int32)
    vertex_parcel_idx = np.zeros((0,), np.int32)
    try:
        import cedalion.dot.head_model as _hm
        print("  loading icbm152 head model for the brain mesh ...")
        _head = _hm.get_standard_headmodel("icbm152")
        brain_vertices = np.asarray(_head.brain.vertices, dtype=np.float32)      # (25000, 3)
        brain_faces = np.asarray(_head.brain.mesh.faces, dtype=np.int32)         # (F, 3)
        parcels_brain = parcels[is_brain]                                        # names, brain order
        name_to_kept = {n: i for i, n in enumerate(parcel_names)}
        vertex_parcel_idx = np.array([name_to_kept.get(p, -1) for p in parcels_brain], dtype=np.int32)
        assert brain_vertices.shape[0] == parcels_brain.shape[0], "brain vertex/parcel count mismatch"
        print(f"  brain mesh: {brain_vertices.shape[0]} verts, {brain_faces.shape[0]} faces, "
              f"{int((vertex_parcel_idx >= 0).sum())} verts in sensed parcels")
    except Exception as e:
        print(f"  WARNING: could not load brain mesh ({e}); 3D view will be unavailable")

    np.savez_compressed(
        args.out,
        W=W_full,                                  # (2nP, n_meas) float32
        n_parcels=nP,
        n_meas=n_meas,
        parcel_names=parcel_names,
        parcel_xy=parcel_xy,                       # (nP, 2)
        parcel_net=parcel_net,
        parcel_hemi=parcel_hemi,
        chan_xy=col_xy,                            # (n_meas, 2)  per recording column
        col_ch=col_ch, col_wl=col_wl,
        wavelengths=np.array(wls),
        alpha=args.alpha,
        brain_vertices=brain_vertices,          # (nV, 3) for the 3D surface
        brain_faces=brain_faces,                # (F, 3) triangle indices
        vertex_parcel_idx=vertex_parcel_idx,    # (nV,) -> sensed-parcel index, or -1
        # ---- for on-Pi noise-weighted rebuild of W (C_meas) ----
        A_parcel=Aparc.astype(np.float32),      # (n_ch, nP, wl) parcel forward model
        Einv=Einv,                              # (2,2) extinction inverse
        n_ch=n_ch,                              # 561
    )
    print(f"\nSaved operator -> {args.out}")
    print(f"  W: {W_full.shape} float32 ({W_full.nbytes/1e6:.1f} MB), "
          f"{nP} parcels, {int(np.isfinite(parcel_xy[:,0]).sum())} with positions")


if __name__ == "__main__":
    main()
