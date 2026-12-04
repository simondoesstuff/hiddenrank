"""
lowrank_project.py  --  APPM 5370 final project, Victor's part (v3, Dec 2026)

Mastrogiuseppe & Ostojic (2018), "Linking connectivity, dynamics, and computations
in low-rank recurrent neural networks" -- replication of Fig. 2B-D plus the
connectivity-recovery extension.

Model:   dx_i/dt = -x_i + sum_j J_ij tanh(x_j) + I_i,   J = g*chi + m n^T / N,  chi_ij ~ N(0, 1/N)
Vectors: m = M_m + S_m*x1,  n = M_n + S_n*x2,  I = S_perp*h + c*x2   (x1, x2, h independent N(0,1))
         so c = Sigma_nI is the overlap of the input with n.

Outputs (folder ./figures):
  fig2_BC.pdf        Report Fig. 1: step input. A traces, B m-I projection,
                     C PCA z-scored (as in MO), D PCA mean-subtracted (main), E single network
  fig2_D.pdf         Report Fig. 2: kappa vs input strength, three geometries (sims + mean-field theory)
  ext_recovery.pdf   Report Fig. 3: recovering m.  A vs g (SVD of J vs activity residual),
                     B partial observation (random fraction p of neurons)
  numbers.txt        every number quoted in the report text, from this run
                     (with --only PART the file is numbers_PART.txt, so a partial run never
                     overwrites the full list)

Usage:
  python lowrank_project.py              full size (about 15-25 min on a laptop)
  python lowrank_project.py --quick      small sizes for testing (about 2-3 min)
  python lowrank_project.py --replot     redraw figures from saved results (seconds)
  python lowrank_project.py --only ext   run one part: fig1, fig2 or ext
Requires numpy, scipy, matplotlib.
"""
import os
import sys
import pickle
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec, GridSpecFromSubplotSpec
from scipy.optimize import brentq
from scipy.sparse.linalg import svds

QUICK = "--quick" in sys.argv
REPLOT = "--replot" in sys.argv
ONLY = sys.argv[sys.argv.index("--only") + 1] if "--only" in sys.argv else None
OUT = "figures"
os.makedirs(OUT, exist_ok=True)
plt.rcParams.update({"font.size": 12, "legend.fontsize": 10, "axes.spines.top": False, "axes.spines.right": False,
                     "savefig.bbox": "tight", "savefig.dpi": 200})
C_SIM, C_THY, C_ALT = "#2f2f2f", "#3a6ea5", "#c0504d"
G_COLORS = {0.8: "#3a6ea5", 1.2: "#c0504d", 1.6: "#8a5a00"}
NUMBERS = []          # lines written to figures/numbers.txt


def note(line):
    print(line, flush=True)
    NUMBERS.append(line)


phi = np.tanh


def dphi(x):
    return 1.0 / np.cosh(x) ** 2


def panel_label(ax, letter, dx=-0.3, dy=1.02):
    ax.text(dx, dy, letter, transform=ax.transAxes, fontsize=15, fontweight="bold", va="bottom")


# ---------------------------------------------------------------------------
# Network construction and simulation
# ---------------------------------------------------------------------------
def make_vectors(N, rng, Mm=0.0, Mn=0.0, Sm=1.0, Sn=1.0):
    """Return m, n, and the input directions x2 (= n's zero-mean part n_perp) and h."""
    x1, x2, h = rng.standard_normal((3, N))
    return Mm + Sm * x1, Mn + Sn * x2, x2, h


def make_J(N, g, m, n, rng):
    chi = rng.standard_normal((N, N)) / np.sqrt(N)
    return g * chi + np.outer(m, n) / N


def relax(J, I, x0, T=40.0, dt=0.1):
    """Forward Euler with constant input until (near) equilibrium; returns the final state."""
    x = x0.copy()
    for _ in range(int(T / dt)):
        x += dt * (-x + J @ phi(x) + I)
    return x


def kappa_of(x, n):
    return n @ phi(x) / len(n)


# ---------------------------------------------------------------------------
# Mean-field theory with input, report Eqs. (10)-(11) (MO Eqs. 94, 98)
#   kappa  = M_n <[phi]> + Sigma_nI <[phi']>          (Sigma_mn = 0 here)
#   Delta0 = g^2 <[phi^2]> + S_m^2 kappa^2 + Sigma_I^2,  mean mu = M_m kappa
# Gaussian averages <[f]> = int Dz f(mu + sqrt(Delta0) z) by Gauss-Hermite quadrature.
# ---------------------------------------------------------------------------
GH_Z, GH_W = np.polynomial.hermite_e.hermegauss(121)
GH_W = GH_W / GH_W.sum()


def gavg(f, mu, var):
    return np.sum(GH_W * f(mu + np.sqrt(var) * GH_Z))


def delta0_given_kappa(k, g, Mm, Sm, c, Sperp, iters=200):
    D = 1.0
    for _ in range(iters):
        D = g**2 * gavg(lambda x: phi(x) ** 2, Mm * k, D) + Sm**2 * k**2 + c**2 + Sperp**2
    return D


def kappa_residual(k, g, Mm, Mn, Sm, c, Sperp):
    D = delta0_given_kappa(k, g, Mm, Sm, c, Sperp)
    return Mn * gavg(phi, Mm * k, D) + c * gavg(dphi, Mm * k, D) - k


def kappa_theory(g, Mm, Mn, Sm, c, Sperp, kgrid=np.linspace(-3, 3, 241)):
    """All solutions kappa of Eq. (10), sorted. With three, the middle one is unstable."""
    r = np.array([kappa_residual(k, g, Mm, Mn, Sm, c, Sperp) for k in kgrid])
    roots = []
    for a, b, ra, rb in zip(kgrid[:-1], kgrid[1:], r[:-1], r[1:]):
        if ra == 0:
            roots.append(a)
        elif ra * rb < 0:
            roots.append(brentq(kappa_residual, a, b, args=(g, Mm, Mn, Sm, c, Sperp)))
    return sorted(roots)


# ---------------------------------------------------------------------------
# Report Fig. 1 (MO Fig. 2B-C): step input, m perp n, input overlaps n
# MO: g = 0.8, N = 3500, 20 networks (chi resampled; m, n, I fixed)
# ---------------------------------------------------------------------------
def sim_fig1(g=0.8, N=3500, n_net=20, c_low=0.2, c_high=2.0, t_on=4.0, t_off=12.0,
             T=20.0, dt=0.05, seed=1):
    rng = np.random.default_rng(seed)
    m, n, x2, h = make_vectors(N, rng)
    I_of = lambda c: h + c * x2
    c_t = lambda t: c_high if t_on <= t < t_off else c_low
    ts = np.arange(0.0, T, dt)
    e_m = m / np.linalg.norm(m)                       #projection plane: m, and I_high orthogonalized to m
    I_hi = I_of(c_high)
    e_I = I_hi - (I_hi @ e_m) * e_m
    e_I /= np.linalg.norm(e_I)
    X_sum = np.zeros((len(ts), N))
    proj = np.zeros((n_net, len(ts), 2))
    for k in range(n_net):
        J = make_J(N, g, m, n, rng)
        x = relax(J, I_of(c_low), np.zeros(N))        # quilibrium of the low input
        X = np.zeros((len(ts), N))
        for it, t in enumerate(ts):
            X[it] = x
            x = x + dt * (-x + J @ phi(x) + I_of(c_t(t)))
        X_sum += X
        proj[k] = np.c_[X @ e_I, X @ e_m] / np.sqrt(N)
        if k == 0:
            X_single = X.copy()
        print(f"  fig1: network {k + 1}/{n_net}", flush=True)
    return dict(ts=ts, c_t=np.array([c_t(t) for t in ts]), X_avg=X_sum / n_net,
                X_single=X_single, proj=proj, m=m, dI=x2)


def pca(X, zscore, n_pc=8):
    """Rows = time points, columns = neurons. Center each column; z-score if asked.
    Fraction of std explained by PC l: s_l / sum_k s_k (s = singular values = sqrt of eigenvalues)."""
    Xc = X - X.mean(0)
    if zscore:
        Xc = Xc / (Xc.std(0) + 1e-12)
    _, s, Vt = np.linalg.svd(Xc, full_matrices=False)
    return Vt[:n_pc], (s / s.sum())[:n_pc]


def corr_abs(a, b):
    return abs(np.corrcoef(a, b)[0, 1])


def participation_ratio(A):
    """Effective rank of a matrix: (sum s^2)^2 / sum s^4 over its singular values s."""
    s2 = np.linalg.svd(A, compute_uv=False) ** 2
    return float(s2.sum() ** 2 / (s2 ** 2).sum())


def pca_panel(fig, spec, X, d, zscore, title, letter):
    pcs, fstd = pca(X, zscore)
    H = np.array([[corr_abs(pc, d["m"]) for pc in pcs], [corr_abs(pc, d["dI"]) for pc in pcs]])
    sub = GridSpecFromSubplotSpec(2, 1, subplot_spec=spec, height_ratios=[1, 2.6], hspace=0.25)
    axh = fig.add_subplot(sub[0])
    axh.imshow(H, cmap="Greys", vmin=0, vmax=1, aspect="auto")
    for (r, c), v in np.ndenumerate(H[:, :2]):
        axh.text(c, r, f"{v:.2f}".lstrip("0"), ha="center", va="center", fontsize=9.5,
                 color="white" if v > 0.55 else "black")
    axh.set_yticks([0, 1]); axh.set_yticklabels(["$m$", "$\\Delta I$"]); axh.set_xticks([])
    axh.set_title(title, fontsize=11.5)
    panel_label(axh, letter, dx=-0.3, dy=1.12)
    axb = fig.add_subplot(sub[1])
    axb.bar(np.arange(1, len(fstd) + 1), fstd, color=C_THY)
    axb.set_xticks(np.arange(1, len(fstd) + 1)); axb.set_ylim(0, 1)
    axb.set_xlabel("PC number"); axb.set_ylabel("fraction of std")
    return pcs, fstd, H


def plot_fig1(d, fname=f"{OUT}/fig2_BC.pdf"):
    fig = plt.figure(figsize=(11, 7.6))
    outer = GridSpec(2, 1, figure=fig, height_ratios=[1, 1.05], hspace=0.42)
    top = GridSpecFromSubplotSpec(1, 2, subplot_spec=outer[0], wspace=0.3, width_ratios=[1.25, 1])
    # A: input and five units
    subA = GridSpecFromSubplotSpec(2, 1, subplot_spec=top[0], height_ratios=[1, 3], hspace=0.15)
    ax0 = fig.add_subplot(subA[0]); ax0.plot(d["ts"], d["c_t"], color=C_SIM)
    ax0.set_ylabel("input $c$"); ax0.set_xticks([]); panel_label(ax0, "A", dx=-0.12, dy=1.05)
    ax1 = fig.add_subplot(subA[1])
    idx = np.random.default_rng(0).choice(d["X_single"].shape[1], 5, replace=False)
    for j, i in enumerate(idx):
        tr = d["X_single"][:, i]
        ax1.plot(d["ts"], tr - tr[0] - 2.0 * j, color=C_SIM, lw=1)
    ax1.set_yticks([]); ax1.set_xlabel("time (units of $\\tau$)"); ax1.set_ylabel("activation $x_i$ (offset)")
    # B: m-I projection
    ax2 = fig.add_subplot(top[1])
    for p in d["proj"]:
        ax2.plot(p[:, 0], p[:, 1], color=C_SIM, lw=0.6, alpha=0.5)
    ax2.set_xlabel("projection on $I$"); ax2.set_ylabel("projection on $m$")
    panel_label(ax2, "B", dx=-0.18, dy=1.02)
    # C-E: PCA
    bot = GridSpecFromSubplotSpec(1, 3, subplot_spec=outer[1], wspace=0.38)
    res = {}
    for col, (key, z, title, letter) in enumerate([
            ("X_avg", True, "averaged, z-scored (as MO)", "C"),
            ("X_avg", False, "averaged, mean-subtracted", "D"),
            ("X_single", False, "single network, mean-subtracted", "E")]):
        res[letter] = pca_panel(fig, bot[col], d[key], d, z, title, letter)
    fig.savefig(fname); fig.savefig(fname.replace(".pdf", ".png")); plt.close(fig)

    note("== Report Fig. 1 (MO Fig. 2B-C) ==")
    for letter, name in [("C", "z-scored, averaged"), ("D", "mean-subtracted, averaged"),
                         ("E", "mean-subtracted, single network")]:
        pcs, fstd, H = res[letter]
        note(f"[{letter}] {name}: fraction of std PC1-4 = {np.round(fstd[:4], 2)}")
        note(f"     |corr(PC, dI)| PC1,PC2 = {H[1, 0]:.2f}, {H[1, 1]:.2f}   "
             f"|corr(PC, m)| PC1,PC2 = {H[0, 0]:.2f}, {H[0, 1]:.2f}")
    pc1_z = res["C"][0][0]
    note(f"     check: |corr(z-scored PC1, sign(dI))| = {corr_abs(pc1_z, np.sign(d['dI'])):.2f}   "
         f"(sqrt(2/pi) = {np.sqrt(2 / np.pi):.3f})")


# ---------------------------------------------------------------------------
# Report Fig. 2 (MO Fig. 2D): equilibrium kappa vs input strength, three geometries
# ---------------------------------------------------------------------------
def sim_fig2(g=0.8, N=2500, n_net=3, cs=np.linspace(0, 2, 11), seed=2):
    rng = np.random.default_rng(seed)
    # MO only give M_m M_n = 3.5 for panel C; M_m = 3.5, M_n = 1, S_perp = 1 reproduces their curve.
    cases = {"A": (0.0, 0.0, 1.0, lambda c, x2, h: c * h),         #input orthogonal to m and n
             "B": (0.0, 0.0, 1.0, lambda c, x2, h: h + c * x2),    #input overlaps n
             "C": (3.5, 1.0, 1.0, lambda c, x2, h: h + c * x2)}    #m.n/N = 3.5, input along n_perp
    out = {}
    for name, (Mm, Mn, Sperp, I_of) in cases.items():
        sims = {+1: np.zeros((n_net, len(cs))), -1: np.zeros((n_net, len(cs)))}
        for k in range(n_net):
            m, n, x2, h = make_vectors(N, rng, Mm=Mm, Mn=Mn)
            J = make_J(N, g, m, n, rng)
            for sgn in ((+1, -1) if name == "C" else (+1,)):
                for j, c in enumerate(cs):
                    sims[sgn][k, j] = kappa_of(relax(J, I_of(c, x2, h), sgn * m, T=60.0), n)
            print(f"  fig2 {name}: network {k + 1}/{n_net}", flush=True)
        cfine = np.linspace(0, 2, 81)
        thy = [[0.0] for _ in cfine] if name == "A" else \
              [kappa_theory(g, Mm, Mn, 1.0, c, Sperp) for c in cfine]
        out[name] = dict(cs=cs, sims=sims, cfine=cfine, thy=thy, n_net=n_net, N=N)
    return out


def plot_fig2(d, fname=f"{OUT}/fig2_D.pdf"):
    fig, axs = plt.subplots(1, 3, figsize=(12, 3.6))
    xl = {"A": "input strength (orthogonal to $n$)", "B": "input strength on $n$",
          "C": "input strength on $n_\\perp$"}
    for ax, name in zip(axs, "ABC"):
        r = d[name]
        panel_label(ax, name, dx=-0.22)
        up, mid, lo = [], [], []
        for c, roots in zip(r["cfine"], r["thy"]):
            if len(roots) == 3:
                lo.append((c, roots[0])); mid.append((c, roots[1])); up.append((c, roots[2]))
            elif roots:
                up.append((c, roots[-1]))
        for pts, ls in [(up, "-"), (lo, "-"), (mid, "--")]:
            if pts:
                p = np.array(pts); ax.plot(p[:, 0], p[:, 1], ls, color=C_THY, lw=1.5)
        for sgn, s in r["sims"].items():
            if np.any(s):
                ax.errorbar(r["cs"], s.mean(0), yerr=s.std(0) / np.sqrt(len(s)), fmt="o",
                            ms=3.5, color=C_SIM, mfc="white", lw=0.8)
        if name == "A":
            ax.set_ylim(-0.4, 0.4)
        ax.axhline(0, color="0.8", lw=0.6, zorder=0)
        ax.set_xlabel(xl[name]); ax.set_ylabel("activity along $m$ ($\\kappa$)")
    fig.tight_layout(); fig.savefig(fname); fig.savefig(fname.replace(".pdf", ".png")); plt.close(fig)

    note("== Report Fig. 2 (MO Fig. 2D) ==")
    B, C = d["B"], d["C"]
    for c in (1.0, 2.0):
        j = int(np.argmin(abs(B["cs"] - c)))
        note(f"[B] c={c}: theory kappa = {kappa_theory(0.8, 0, 0, 1.0, c, 1.0)[-1]:.2f}, "
             f"simulation = {B['sims'][+1][:, j].mean():.2f}")
    note(f"[C] c=0: theory kappa = {np.round(kappa_theory(0.8, 3.5, 1.0, 1.0, 0.0, 1.0), 2)}")
    cstar = next(c for c in np.arange(0, 2, 0.005) if len(kappa_theory(0.8, 3.5, 1.0, 1.0, c, 1.0)) < 3)
    note(f"[C] negative state disappears (theory) at c = {cstar:.2f}")
    neg = C["sims"][-1].mean(0)
    last_neg = max([c for c, v in zip(C["cs"], neg) if v < 0], default=None)
    note(f"[C] runs from -m stay negative up to c = {last_neg} (simulation grid step {C['cs'][1]:.1f})")


# ---------------------------------------------------------------------------
# Report Fig. 3: recovering m in the Fig. 1 geometry (m perp n)
#  (i)  connectivity: top left singular vector of J.  Theory (Benaych-Georges & Nadakuditi 2012):
#       cos^2 = 1 - (g/theta)^2 for g < theta, else 0, theta = |m||n|/N.
#       Submatrix of a fraction p of neurons: cos^2 = 1 - g^2/p (needs p > g^2).
#  (ii) activity: residual r(t) = dx/dt + x - I(t) = m kappa(t) + g chi phi(x(t)), from the
#       recorded x(t) (finite differences) and the known input. Center over time, take the
#       top left singular vector.  Partial observation: rows of r for a random subset of neurons.
#  (iii) effective rank (participation ratio) of the centered residual, of its random-connectivity
#        part g chi phi(x(t)) alone, and of the full random matrix chi, to check that the residual
#        contains chi only along the few directions explored by the activity.
# ---------------------------------------------------------------------------
def sim_ext(gs_=np.linspace(0.2, 1.8, 9), N=2000, n_net=3, T=20.0, dt=0.05, seed=3,
            fracs=(0.1, 0.2, 0.3, 0.5, 0.75, 1.0), n_sub=10, g_partial=(0.8, 1.2, 1.6)):
    rng = np.random.default_rng(seed)
    rng_sub = np.random.default_rng(seed + 100)       # subsets drawn separately (main results unchanged)
    res = {"svdJ": np.zeros((n_net, len(gs_))), "resid": np.zeros((n_net, len(gs_))),
           "part_resid": {g: np.zeros((n_net, len(fracs))) for g in g_partial},
           "part_J": {g: np.zeros((n_net, len(fracs))) for g in g_partial},
           "pr_resid": np.zeros((n_net, len(gs_))), "pr_noise": np.zeros((n_net, len(gs_))),
           "pr_chi": np.zeros(n_net)}
    theta = []
    ts = np.arange(0, T, dt)
    for k in range(n_net):
        m, n, x2, h = make_vectors(N, rng)
        theta.append(np.linalg.norm(m) * np.linalg.norm(n) / N)
        chi = rng.standard_normal((N, N)) / np.sqrt(N)
        res["pr_chi"][k] = participation_ratio(chi)      # same for g*chi (scale-free)
        for j, g in enumerate(gs_):
            J = g * chi + np.outer(m, n) / N
            u = svds(J, k=1)[0][:, 0]
            res["svdJ"][k, j] = abs(u @ m) / np.linalg.norm(m)
            I_of = lambda c: h + c * x2
            x = relax(J, I_of(0.2), np.zeros(N))
            R = np.zeros((N, len(ts)))
            kap = np.zeros(len(ts))
            for it, t in enumerate(ts):
                I_t = I_of(2.0 if 4.0 <= t < 12.0 else 0.2)
                ph = phi(x)
                kap[it] = n @ ph / N
                x_new = x + dt * (-x + J @ ph + I_t)
                R[:, it] = (x_new - x) / dt + x - I_t   # finite-difference derivative of the recording
                x = x_new
            R -= R.mean(1, keepdims=True)
            res["pr_resid"][k, j] = participation_ratio(R)
            res["pr_noise"][k, j] = participation_ratio(R - np.outer(m, kap - kap.mean()))
            u1 = np.linalg.svd(R, full_matrices=False)[0][:, 0]
            res["resid"][k, j] = abs(u1 @ m) / np.linalg.norm(m)
            gk = round(g, 1)
            if gk in res["part_resid"]:
                for q, p in enumerate(fracs):
                    vals_r, vals_J = [], []
                    for s in range(n_sub if p < 1 else 1):
                        S = rng_sub.choice(N, int(round(p * N)), replace=False) if p < 1 else np.arange(N)
                        uS = np.linalg.svd(R[S], full_matrices=False)[0][:, 0]
                        vals_r.append(abs(uS @ m[S]) / np.linalg.norm(m[S]))
                        if s < 3:
                            uJ = svds(J[np.ix_(S, S)], k=1)[0][:, 0]
                            vals_J.append(abs(uJ @ m[S]) / np.linalg.norm(m[S]))
                    res["part_resid"][gk][k, q] = np.mean(vals_r)
                    res["part_J"][gk][k, q] = np.mean(vals_J)
        print(f"  ext: network {k + 1}/{n_net}", flush=True)
    th = float(np.mean(theta))
    gf = np.linspace(gs_[0], gs_[-1], 300)
    res.update(gs=gs_, gf=gf, thy=np.sqrt(np.clip(1 - (gf / th) ** 2, 0, None)), theta=th,
               fracs=np.array(fracs), N=N, n_net=n_net)
    return res


def plot_ext(r, fname=f"{OUT}/ext_recovery.pdf"):
    fig, axs = plt.subplots(1, 2, figsize=(11, 4.3), gridspec_kw=dict(wspace=0.3))
    ax = axs[0]
    ax.plot(r["gf"], r["thy"], color=C_THY, lw=1.5, label="SVD of $J$: theory")
    for key, col, lab in [("svdJ", C_THY, "SVD of $J$: simulation"),
                          ("resid", C_ALT, "activity residual: simulation")]:
        s = r[key]
        ax.errorbar(r["gs"], s.mean(0), yerr=s.std(0) / np.sqrt(len(s)), fmt="o", ms=4, color=col,
                    mfc="white" if key == "svdJ" else col, lw=0.8, label=lab)
    ax.axvline(r["theta"], color="0.7", ls=":", lw=1)
    ax.set_xlabel("random strength $g$"); ax.set_ylabel("recovery $|\\cos(\\hat m, m)|$")
    ax.set_ylim(0, 1.05); ax.legend(frameon=False, fontsize=10, loc="upper right")
    panel_label(ax, "A", dx=-0.17)
    ax = axs[1]
    fr = r["fracs"]
    for g, s in r["part_resid"].items():
        ax.errorbar(fr, s.mean(0), yerr=s.std(0) / np.sqrt(len(s)), fmt="o-", ms=4, lw=1.2,
                    color=G_COLORS.get(g, C_SIM), label=f"$g = {g}$")
    fq = np.linspace(fr.min(), 1, 200)
    g0 = min(r["part_J"])                              # connectivity comparison at the smallest g (0.8)
    sJ = r["part_J"][g0]
    ax.plot(fq, np.sqrt(np.clip(1 - g0**2 / fq, 0, None)), "-", color=G_COLORS.get(g0, C_SIM), lw=0.8, alpha=0.6)
    ax.errorbar(fr, sJ.mean(0), yerr=sJ.std(0) / np.sqrt(len(sJ)), fmt="s--", ms=4, lw=1, mfc="white",
                color=G_COLORS.get(g0, C_SIM), label=f"SVD of observed $J_{{SS}}$, $g = {g0}$")
    ax.plot(fq, np.sqrt(2 / (np.pi * fq * r["N"])), ":", color="0.6", lw=1, label="chance")
    ax.set_xlabel("fraction of neurons observed $p$"); ax.set_ylabel("recovery $|\\cos(\\hat m_S, m_S)|$")
    ax.set_ylim(0, 1.05); ax.set_xlim(0, 1.03)
    hs, ls = ax.get_legend_handles_labels()
    order = sorted(range(len(ls)), key=lambda i: (ls[i] == "chance", "SVD" in ls[i], ls[i]))
    ax.legend([hs[i] for i in order], [ls[i] for i in order], frameon=False, fontsize=9.5,
              loc="upper left", ncol=2, columnspacing=1.0, handlelength=1.8)
    ax.set_title("partial observation (circles: activity residual)", fontsize=11.5)
    panel_label(ax, "B", dx=-0.17)
    fig.savefig(fname); fig.savefig(fname.replace(".pdf", ".png")); plt.close(fig)

    note("== Report Fig. 3 (extension) ==")
    note(f"theta = |m||n|/N = {r['theta']:.3f};  N = {r['N']}, {r['n_net']} networks")
    note("g     SVD(J) sim   SVD(J) theory   residual sim")
    for j, g in enumerate(r["gs"]):
        thy = np.sqrt(max(0.0, 1 - (g / r["theta"]) ** 2))
        note(f"{g:.1f}   {r['svdJ'][:, j].mean():.2f}         {thy:.2f}            {r['resid'][:, j].mean():.2f}")
    note("partial observation, residual |cos| (rows: g; columns: p = " + ", ".join(f"{p:g}" for p in fr) + ")")
    for g, s in r["part_resid"].items():
        note(f"g={g}: " + "  ".join(f"{v:.2f}" for v in s.mean(0)))
    note("partial observation, SVD of the observed connectivity submatrix J_SS (theory cos^2 = 1 - g^2/p)")
    for g, s in r["part_J"].items():
        thy = [np.sqrt(max(0.0, 1 - g**2 / p)) for p in fr]
        note(f"g={g}: sim " + "  ".join(f"{v:.2f}" for v in s.mean(0)) +
             "   | theory " + "  ".join(f"{v:.2f}" for v in thy))
    note("chance level sqrt(2/(pi p N)): " + "  ".join(f"{np.sqrt(2 / (np.pi * p * r['N'])):.2f}" for p in fr))
    if "pr_resid" in r:
        note("effective rank (participation ratio) of the centered residual, per g:")
        note("g:               " + "  ".join(f"{g:5.1f}" for g in r["gs"]))
        note("residual:        " + "  ".join(f"{v:5.2f}" for v in r["pr_resid"].mean(0)))
        note("random part only:" + "  ".join(f"{v:5.2f}" for v in r["pr_noise"].mean(0)))
        note(f"full random matrix chi (for comparison): {r['pr_chi'].mean():.0f}   (N/2 = {r['N'] / 2:.0f})")


# ---------------------------------------------------------------------------
def cached(name, fn, **kw):
    path = f"{OUT}/cache_{name}.pkl"
    if REPLOT and os.path.exists(path):
        with open(path, "rb") as f:
            return pickle.load(f)
    out = fn(**kw)
    with open(path, "wb") as f:
        pickle.dump(out, f)
    return out


if __name__ == "__main__":
    if QUICK:
        k1, k2, k3 = dict(N=1500, n_net=6), dict(N=1500, n_net=2), dict(N=1000, n_net=2, n_sub=4)
    else:
        k1, k2, k3 = dict(N=3500, n_net=20), dict(N=2500, n_net=3), dict(N=2000, n_net=3)
    if ONLY in (None, "fig1"):
        print("Report Fig. 1 ..."); plot_fig1(cached("fig1", sim_fig1, **k1))
    if ONLY in (None, "fig2"):
        print("Report Fig. 2 ..."); plot_fig2(cached("fig2", sim_fig2, **k2))
    if ONLY in (None, "ext"):
        print("Report Fig. 3 ..."); plot_ext(cached("ext", sim_ext, **k3))
    nfile = f"{OUT}/numbers.txt" if ONLY is None else f"{OUT}/numbers_{ONLY}.txt"
    with open(nfile, "w") as f:
        f.write("\n".join(NUMBERS) + "\n")
    print(f"Saved figures and {nfile}")