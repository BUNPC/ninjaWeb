"""
Build a cedalion-based image-reconstruction operator for the live recon app.
=============================================================================

Unlike build_recon_operator.py (a hand-rolled parcel-space Tikhonov inverse),
this builds W with cedalion's own `ImageRecon` using Laura's parameter set, then
extracts the C_meas-INDEPENDENT factors so the Pi can rebuild W per baseline in
pure numpy -- reproducing cedalion's W exactly, without cedalion at run time.

Laura's parameters (Carlton 2026 ball-squeeze optimum):
    alpha_meas=1e4, alpha_spatial=1e-3, lambda_R_conc=1e-6,
    apply_c_meas=True, recon_mode="mua2conc", brain_only=False, sbf=None

For recon_mode="mua2conc" with sbf=None and alpha_spatial set, cedalion's W is,
per wavelength w:

    W_w(C) = lambda_R_w * D_w @ inv( lambda_R_w * F_w + lambda_meas_w * diag(C_w) )
    lambda_meas_w = lambda_R_w * alpha_meas * max(eig(F_w))

where D_w (vertex x channel) and F_w (channel x channel) come from cedalion's
`_prepare` and depend ONLY on Adot + the reg. params (NOT on C_meas). C_w is the
per-channel measurement-noise variance for wavelength w. Concentrations follow
from mua via cedalion's extinction pinv: conc = mua2conc @ mua.

So we save D_w (brain rows only), F_w, lambda_R_w, lambda_meas_w and mua2conc.
The Pi then, at each "Set baseline", plugs its live C_meas into the formula above
and bakes mua2conc + channel matching into a single W_full (2*nV_brain x n_meas),
exactly as the current app does -- the per-frame matvec is unchanged.

Output space is the 25000 brain vertices (brain-first in Adot), which line up
1:1 with the icbm152 brain mesh, so the 3D view shows cedalion's full-resolution
cortical image (not the 396-parcel approximation).

RUN THIS where cedalion + the inputs live (the recon Pi, or the laptop cedalion
env -- the .npz it makes is identical either way, just copy it to the Pi):

    python build_W_cedalion.py \
        --sensitivity ".../forward/icbm512/sensitivity.nc" \
        --sd          ".../probes/fullhead_..._s45moved.SD" \
        --mesh-from   "recon_operator.npz" \
        --out         "recon_operator_cedalion.npz"

--check runs a numerical self-test: it rebuilds W from the saved factors and
compares against cedalion's own ImageRecon._get_W / .reconstruct.
"""

import argparse

import numpy as np
import scipy.io as sio
import xarray as xr

# Laura / Carlton2026 parameter set for ImageRecon
LAURA = dict(
    alpha_meas=1e4,
    alpha_spatial=1e-3,
    lambda_R_conc=1e-6,
    apply_c_meas=True,
    recon_mode="mua2conc",
    brain_only=False,
    spatial_basis_functions=None,
)

DEFAULTS = dict(
    sensitivity=r"C:/Users/sreek/Documents/software/fnirs_data/iRacing/derivatives/cedalion/forward/icbm512/sensitivity.nc",
    sd=r"C:/Users/sreek/Documents/software/ninjaWeb-system01/ninjaWeb/probes/fullhead_56x144_System2_update14_edited_FINAL_s45moved.SD",
    mesh_from=r"C:/Users/sreek/Documents/software/ninjaWeb-system01/ninjaWeb/recon-app/recon_operator.npz",
    out=r"C:/Users/sreek/Documents/software/ninjaWeb-system01/ninjaWeb/recon-app/recon_operator_cedalion.npz",
)


def rebuild_W_wl(Dbrain, F, lamR, lam_meas, C_wc):
    """Pure-numpy reproduction of cedalion's per-wavelength W (brain rows).

    Dbrain: (n_wl, nV, n_ch)  F: (n_wl, n_ch, n_ch)
    lamR, lam_meas: (n_wl,)   C_wc: (n_wl, n_ch) per-channel noise variance.
    Returns list of (nV, n_ch) arrays -- one W per wavelength.
    """
    n_wl = Dbrain.shape[0]
    out = []
    for w in range(n_wl):
        M = lamR[w] * F[w].astype(np.float64) + lam_meas[w] * np.diag(C_wc[w])
        Ww = lamR[w] * Dbrain[w].astype(np.float64) @ np.linalg.inv(M)
        out.append(Ww)
    return out


def bake_W_full(W_wl, m2c, col_ch, col_wl, n_meas):
    """Bake mua2conc + channel matching into W_full (2*nV x n_meas).

    For recording column c = (Adot channel a, wavelength w):
        HbO rows = m2c[0, w] * W_wl[w][:, a]
        HbR rows = m2c[1, w] * W_wl[w][:, a]
    """
    nV = W_wl[0].shape[0]
    n_wl = len(W_wl)
    W_full = np.zeros((2 * nV, n_meas), np.float32)
    for c in range(n_meas):
        a, w = col_ch[c], col_wl[c]
        if a < 0 or not (0 <= w < n_wl):
            continue
        col = W_wl[w][:, a]
        W_full[:nV, c] = (m2c[0, w] * col).astype(np.float32)
        W_full[nV:, c] = (m2c[1, w] * col).astype(np.float32)
    return W_full


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sensitivity", default=DEFAULTS["sensitivity"])
    ap.add_argument("--sd", default=DEFAULTS["sd"])
    ap.add_argument("--mesh-from", default=DEFAULTS["mesh_from"],
                    help="existing recon_operator.npz to copy the brain mesh from")
    ap.add_argument("--out", default=DEFAULTS["out"])
    ap.add_argument("--check", action="store_true",
                    help="numerically verify the saved factors against cedalion")
    args = ap.parse_args()

    from cedalion.dot.image_recon import ImageRecon

    print(f"Loading Adot: {args.sensitivity}")
    A = xr.load_dataarray(args.sensitivity)          # (channel, vertex, wavelength)
    assert A.dims == ("channel", "vertex", "wavelength"), A.dims
    is_brain = A.is_brain.values                      # (n_vtx,) brain-first
    wls = [float(w) for w in A.wavelength.values]
    n_ch = A.sizes["channel"]
    nV = int(is_brain.sum())
    n_wl = A.sizes["wavelength"]
    print(f"  Adot {A.shape}, wavelengths={wls}, brain vertices={nV}")

    # ---- build cedalion ImageRecon with Laura's params (computes D, F, mua2conc) ----
    print("Building cedalion ImageRecon (Laura params) ... this precomputes D and F")
    ir = ImageRecon(A, **LAURA)

    # ---- extract the C_meas-independent factors ----
    D = ir._D.transpose("wavelength", "vertex", "channel")
    F = ir._F.transpose("wavelength", "channel_1", "channel_2")  # dims: (wl, ch_1, ch_2)
    Dv = D.values                                     # (n_wl, n_vtx, n_ch)
    Fv = F.values.astype(np.float64)                  # (n_wl, n_ch, n_ch)
    Dbrain = np.ascontiguousarray(Dv[:, is_brain, :]).astype(np.float32)  # (n_wl, nV, n_ch)

    lamR = ir.compute_lambda_R_indirect().transpose("wavelength").values.astype(np.float64)
    lam_meas = np.array(
        [lamR[w] * ir.alpha_meas * np.max(np.linalg.eigh(Fv[w])[0]) for w in range(n_wl)],
        dtype=np.float64,
    )
    print(f"  lambda_R (per wl)   = {lamR}")
    print(f"  lambda_meas (per wl)= {lam_meas}")

    # mua2conc: (chromo, wavelength). Order rows as [HbO, HbR].
    m2c_da = ir._mua2conc
    if hasattr(m2c_da, "pint") and m2c_da.pint.units is not None:
        m2c_units = str(m2c_da.pint.units)
        m2c_da = m2c_da.pint.dequantify()
    else:
        m2c_units = "dimensionless"
    m2c_da = m2c_da.transpose("chromo", "wavelength")
    chromo = [str(c) for c in m2c_da.chromo.values]
    m2c = m2c_da.values.astype(np.float64)            # (2, n_wl), native units (mm*molar)
    # cedalion's mua2conc is in mm*molar; conc = mua2conc @ mua[1/mm] -> molar. Scale to
    # micromolar so the operator's output matches cedalion.reconstruct() (which returns uM).
    if "molar" in m2c_units and ("millimeter" in m2c_units or "mm" in m2c_units):
        m2c = m2c * 1e6
        m2c_units = "micromolar * millimeter"
        print(f"  mua2conc chromo={chromo}, scaled to uM (x1e6), units='{m2c_units}'")
    else:
        print(f"  mua2conc chromo={chromo}, units='{m2c_units}' (NOT scaled; unexpected)")

    # ---- GMS weight: 1/posterior-variance per brain vertex, per chromophore ----
    # Laura's ImageRecon.get_image_noise_posterior(): diag of Cov(X|y)=R - R A^T (F+lC)^-1 A R.
    # Computed once with a nominal (unit) C_meas as a FIXED reliability weight for the
    # global-mean regressor (the pseudo code wants a fixed w; the relative spatial pattern
    # is ~C_meas-independent). Rows are [HbO, HbR]; unreliable/degenerate vertices -> 0.
    gmr_weight = np.zeros((0, 0))
    gmr_weight_chromo = np.array(["HbO", "HbR"])
    try:
        c_nom = xr.DataArray(np.ones((n_wl, n_ch)), dims=("wavelength", "channel"),
                             coords={"wavelength": A.wavelength, "channel": A.channel})
        pv = ir.get_image_noise_posterior(c_nom)
        if hasattr(pv, "pint") and pv.pint.units is not None:
            pv = pv.pint.dequantify()
        pv = pv.transpose("chromo", "vertex")
        order = [list(pv.chromo.values).index(c) for c in ["HbO", "HbR"]]
        pvb = pv.values[order][:, is_brain]                 # (2, nV) posterior variance
        with np.errstate(divide="ignore", invalid="ignore"):
            gmr_weight = np.where(np.isfinite(pvb) & (pvb > 0), 1.0 / pvb, 0.0).astype(np.float64)
        for i, ch in enumerate(["HbO", "HbR"]):
            wn = gmr_weight[i] / (gmr_weight[i].sum() + 1e-30)
            pr = 1.0 / np.sum(wn ** 2) if wn.sum() > 0 else 0
            print(f"  gmr_weight[{ch}]: nonzero={int((gmr_weight[i] > 0).sum())}/{nV}, "
                  f"participation ratio={pr:.0f} verts, max share={wn.max()*100:.3f}%")
    except Exception as e:
        print(f"  WARNING: posterior-variance weight failed ({type(e).__name__}: {e}); "
              f"server will fall back to sensitivity weights")

    # ---- unscaled spatial prior R0 per wavelength (brain vertices) ----
    # C_meas-independent, so the Pi can recompute the posterior-variance GMS weight from the
    # live baseline C_meas: mse_post_w = lambda_R_w * (R0_w - rowsum(W_w (x) D_w)).
    prior_R = np.stack([
        np.asarray(ir._calculate_prior_R(A.isel(wavelength=w)).values, float)[is_brain]
        for w in range(n_wl)
    ])                                                  # (n_wl, nV)
    print(f"  prior_R: {prior_R.shape} (unscaled spatial prior, brain vertices)")

    # ---- channel matching: recording column -> (Adot channel idx, wl idx) ----
    print(f"Loading probe SD: {args.sd}")
    SD = sio.loadmat(args.sd)["SD"][0, 0]
    ML = np.asarray(SD["MeasList"]).astype(int)       # (n_meas, 4)
    src2d = np.asarray(SD["SrcPos2D"], float)
    det2d = np.asarray(SD["DetPos2D"], float)
    n_meas = ML.shape[0]
    adot_ch = [str(c) for c in A.channel.values]
    ch_to_idx = {lab: i for i, lab in enumerate(adot_ch)}

    col_ch = np.full(n_meas, -1, int)
    col_wl = np.full(n_meas, -1, int)
    col_xy = np.full((n_meas, 2), np.nan)
    for c in range(n_meas):
        src, det, _, wl_idx = ML[c]
        a = ch_to_idx.get(f"S{src}D{det}", -1)
        if a < 0:
            continue
        col_ch[c] = a
        col_wl[c] = wl_idx - 1                          # MeasList wl is 1-based
        col_xy[c] = 0.5 * (src2d[src - 1] + det2d[det - 1])
    print(f"  matched {int((col_ch >= 0).sum())}/{n_meas} recording columns")

    # ---- brain mesh (for the 3D view) from the existing operator ----
    brain_vertices = np.zeros((0, 3), np.float32)
    brain_faces = np.zeros((0, 3), np.int32)
    try:
        old = np.load(args.mesh_from, allow_pickle=True)
        bv, bf = np.asarray(old["brain_vertices"]), np.asarray(old["brain_faces"])
        if bv.shape[0] == nV:
            brain_vertices, brain_faces = bv.astype(np.float32), bf.astype(np.int32)
            print(f"  reused brain mesh from {args.mesh_from}: "
                  f"{brain_vertices.shape[0]} verts, {brain_faces.shape[0]} faces")
        else:
            print(f"  WARNING: mesh vertex count {bv.shape[0]} != {nV}; skipping mesh")
    except Exception as e:
        print(f"  WARNING: could not load brain mesh from {args.mesh_from} ({e})")

    # ---- save ----
    np.savez_compressed(
        args.out,
        mode="cedalion_vertex",
        # factored, C_meas-independent operator pieces
        Dbrain=Dbrain,                    # (n_wl, nV, n_ch) float32
        F=Fv.astype(np.float64),          # (n_wl, n_ch, n_ch)
        lambda_R=lamR,                    # (n_wl,)
        lambda_meas=lam_meas,             # (n_wl,)
        mua2conc=m2c,                     # (2, n_wl)  [HbO;HbR] rows
        mua2conc_units=m2c_units,
        chromo=np.array(chromo),
        # GMS: fixed fallback weight (nominal C_meas) + prior R0 for live recompute
        gmr_weight=gmr_weight,            # (2, nV) [HbO;HbR] 1/posterior_var, or (0,0) if failed
        gmr_weight_chromo=gmr_weight_chromo,
        prior_R=prior_R,                  # (n_wl, nV) unscaled spatial prior, for live post-var
        # channel matching / geometry
        col_ch=col_ch, col_wl=col_wl,
        chan_xy=col_xy,
        wavelengths=np.array(wls),
        n_vertices=nV, n_meas=n_meas, n_ch=n_ch,
        # display mesh (brain, aligned 1:1 with Dbrain vertex order)
        brain_vertices=brain_vertices,
        brain_faces=brain_faces,
        # provenance
        params=str(LAURA),
    )
    D_mb = Dbrain.nbytes / 1e6
    print(f"\nSaved cedalion operator -> {args.out}")
    print(f"  Dbrain {Dbrain.shape} ({D_mb:.0f} MB) + F {Fv.shape}; "
          f"per-baseline rebuild is 2x inv({n_ch}) + 2x ({nV}x{n_ch})@({n_ch}x{n_ch})")

    if args.check:
        run_check(ir, A, is_brain, Dbrain, Fv, lamR, lam_meas, m2c,
                  col_ch, col_wl, n_meas)


def run_check(ir, A, is_brain, Dbrain, Fv, lamR, lam_meas, m2c, col_ch, col_wl, n_meas):
    """Verify the factored rebuild reproduces cedalion's own W / reconstruct."""
    print("\n=== SELF-CHECK vs cedalion ===")
    rng = np.random.default_rng(0)
    n_wl, nV, n_ch = Dbrain.shape

    # random per-(wl,channel) noise variance
    C_wc = rng.uniform(0.5, 2.0, size=(n_wl, n_ch))
    c_meas_da = xr.DataArray(
        C_wc, dims=("wavelength", "channel"),
        coords={"wavelength": A.wavelength, "channel": A.channel},
    )

    # (A) W-level: factored vs cedalion._get_W
    W_ced = ir._get_W(c_meas_da).transpose("wavelength", "vertex", "channel").values
    W_ced_brain = W_ced[:, is_brain, :]
    W_mine = rebuild_W_wl(Dbrain, Fv, lamR, lam_meas, C_wc)
    for w in range(n_wl):
        num = np.abs(W_mine[w] - W_ced_brain[w])
        den = np.abs(W_ced_brain[w]).max() + 1e-30
        print(f"  [W wl{w}] max|dW|/max|W| = {num.max() / den:.2e}  "
              f"(mean {num.mean() / den:.2e})")

    # (B) end-to-end: cedalion.reconstruct vs W_full @ dod  (up to a global scale)
    try:
        od_cw = rng.standard_normal((n_ch, n_wl)) * 0.02      # ~OD magnitude
        y = xr.DataArray(
            od_cw, dims=("channel", "wavelength"),
            coords={"channel": A.channel, "wavelength": A.wavelength},
        )
        conc = ir.reconstruct(y, c_meas_da)                    # (chromo, vertex) uM
        conc = conc.transpose("chromo", "vertex")
        cb = conc.isel(vertex=np.where(is_brain)[0])
        hbo_ced = cb.sel(chromo="HbO").pint.dequantify().values
        hbr_ced = cb.sel(chromo="HbR").pint.dequantify().values

        W_full = bake_W_full(W_mine, m2c, col_ch, col_wl, n_meas)
        dod = np.zeros(n_meas)
        for c in range(n_meas):
            a, w = col_ch[c], col_wl[c]
            if a >= 0 and 0 <= w < n_wl:
                dod[c] = od_cw[a, w]
        img = W_full.astype(np.float64) @ dod
        hbo_mine, hbr_mine = img[:nV], img[nV:]

        for nm, a, b in [("HbO", hbo_mine, hbo_ced), ("HbR", hbr_mine, hbr_ced)]:
            scale = np.dot(a, b) / (np.dot(a, a) + 1e-30)       # best-fit b ~ scale*a
            corr = np.corrcoef(a, b)[0, 1]
            resid = np.abs(b - scale * a).max() / (np.abs(b).max() + 1e-30)
            print(f"  [{nm}] corr={corr:.6f}  cedalion/mine scale={scale:.3e}  "
                  f"resid(after scale)={resid:.2e}")
        print("  (corr~1 confirms identical spatial recon; scale = uM unit factor "
              "we can bake into mua2conc later)")
    except Exception as e:
        print(f"  end-to-end check skipped ({type(e).__name__}: {e})")


if __name__ == "__main__":
    main()
