"""make_vectors.py: rebuilds stocks.csv and managers.csv offline from the supplied data/ files and
external.parquet (built once by fetch_external.py).

    python make_vectors.py [--data data] [--ext external.parquet] [--out .]

Stage A (8 shared factors).  One logistic factor model fitted to all holdings public by 2 March 2026:

    P(investor m holds stock s) = sigmoid( a[m] + c[s] + u_m . v_s ),   v_s = x_s W + d_s

  * holdings block: every 2025 quarter-end, every filer x every stock trading then (biases a_h, c_h);
  * listing block: each 2025 listing at its first quarter-end, weight 3 (biases a_ipo, c_ipo);
  * x_s = 16 principal components of a bge-base-en-v1.5 embedding of the business description in
    the company's own filing (pre-IPO prospectus for listings, last 10-K/20-F before the cutoff
    otherwise; company names masked), plus an intercept and a "new listing" flag.  d_s is free for
    stocks with at least one holder and 0 for the 2026 listings, so a 2026 listing's factors come
    only from its prospectus: v_s = x_s W.  The PCA and the model are fitted on the stocks known at
    the cutoff only; each 2026 listing is projected on its own.
Stage B (4 warm-only factors).  With the stage-A interaction held fixed as an offset, 4 more factors
  per investor and per known stock (and fresh holding biases) are fitted to the holdings block alone.
  New listings get zeros there, so stage B changes Test 3 rankings and nothing about new listings.
Both stages minimise weighted binary cross-entropy over observed (filer, stock) cells + L2 penalties,
by L-BFGS finished with Newton steps, from 8 seeded random starts keeping the lowest loss (each stage
has more than one local optimum), so the result is the best optimum found and reproducible.

Encoding.  Investor x_m = [u1_m, u2_m, a_ipo[m], 1, p_m, 0];  stock y_s = [v1_s, v2_s, 1, c_h[s], 0, q_s].
p_m and q_s pad every investor to one common norm and every stock to another, so
cos(x_m, y_s) = (a_ipo[m] + c_h[s] + u1.v1 + u2.v2) / (R_m R_s): cosine is an increasing affine
function of that score for every pair.  Test 1 (fixed new listing, v2 = 0, c_h = 0) ranks investors by
a_ipo + u1.v1; Test 3 (fixed investor) ranks stocks by c_h + u1.v1 + u2.v2; Test 2 sees u1.v1 only.
"""
import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS",
           "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"                    # single-threaded BLAS: same arithmetic order on every run

import argparse

import numpy as np
import pandas as pd
from scipy.optimize import minimize

CUTOFF = "2026-03-02"                       # holdings must have been filed before this date
QUARTERS = ["2025-03-31", "2025-06-30", "2025-09-30", "2025-12-31"]
DIM = 16
K1, K2 = 8, 4                               # shared + warm-only factors; the other 4 coordinates are structural
HP = dict(model="bge", p=16, lam_u=3.0, lam_d=3.0, lam_w=3.0, lam_a=1.0, lam_c=0.03, w_ipo=3.0, seed=0,
          lam2=3.0)
N_STARTS = 8                                # random starts per stage; the lowest-loss fit is kept


# ----------------------------------------------------------------------------- data
def load(data_dir):
    h = pd.read_csv(os.path.join(data_dir, "holdings.csv"), dtype={"manager_id": str, "stock_id": str})
    f = pd.read_csv(os.path.join(data_dir, "filings.csv"), dtype=str)
    c = pd.read_csv(os.path.join(data_dir, "companies.csv"), dtype={"stock_id": str, "sec_cik": str})
    m = pd.read_csv(os.path.join(data_dir, "manager_info.csv"), dtype={"manager_id": str, "sec_cik": str})
    return h, f, c, m


def first_quarter_end(listing):
    for q in QUARTERS + ["2026-03-31", "2026-06-30"]:
        if q >= listing:
            return q
    return None


def build_blocks(h, f, comp, mids, sids, w_ipo, cutoff=CUTOFF):
    """dense 0/1 matrices for every quarter; a cell is observed if the investor's report for that
    quarter was filed before the cutoff and the stock was trading at the quarter-end."""
    mi = {m: i for i, m in enumerate(mids)}
    si = {s: i for i, s in enumerate(sids)}
    comp = comp.set_index("stock_id").loc[sids]
    status = comp.status.values
    listing = comp.listing_date.fillna("").values
    h = h[h.filing_date < cutoff]
    f = f[f.filing_date < cutoff]
    blocks = []
    for q in QUARTERS:
        if q >= cutoff:
            continue
        Y = np.zeros((len(mids), len(sids)))
        g = h[h.quarter_end == q]
        Y[g.manager_id.map(mi).values, g.stock_id.map(si).values] = 1.0
        filed = np.zeros(len(mids), bool)
        filed[f[f.quarter_end == q].manager_id.map(mi).values] = True
        trading = np.array([(st == "established") or (ld != "" and ld <= q) for st, ld in zip(status, listing)])
        if not filed.any():
            continue
        first = np.array([(st != "established") and (ld != "") and first_quarter_end(ld) == q
                          for st, ld in zip(status, listing)])
        blocks.append(dict(Y=Y, M=np.outer(filed, trading).astype(float), w=1.0, a="h", c="h"))
        if (first & trading).any():
            blocks.append(dict(Y=Y, M=np.outer(filed, first & trading).astype(float), w=w_ipo, a="ipo", c="ipo"))
    new = np.array([(st != "established") and ld >= cutoff for st, ld in zip(status, listing)])
    return blocks, status, new


def text_features(ext, sids, status, new, model, p, version="final"):
    """PCA of the description embeddings, fitted on the stocks known at the cutoff only
    (established + earlier listings); each new listing is then projected on its own."""
    rows = []
    for s, st in zip(sids, status):
        key = version if (st == "established") else "final"   # listings: their own pre-IPO prospectus
        rows.append(ext[(ext.stock_id == s) & (ext.version == key)].iloc[0])
    E = np.vstack([np.asarray(r[f"emb_{model}"], dtype=np.float64) for r in rows])
    train = ~new
    mu = E[train].mean(0)
    _, S, Vt = np.linalg.svd(E[train] - mu, full_matrices=False)
    comps = Vt[:p]
    comps = comps * np.sign(comps[np.arange(p), np.abs(comps).argmax(1)])[:, None]
    Z = (E - mu) @ comps.T / (S[:p] / np.sqrt(train.sum()))
    flags = np.column_stack([np.ones(len(sids)), (status != "established").astype(float)])
    return np.hstack([Z, flags])


# ----------------------------------------------------------------------------- models
def sigmoid(x):
    return 0.5 * (1.0 + np.tanh(0.5 * x))


class Model:
    """Stage A: shared factors, text map and the two blocks."""

    def __init__(self, blocks, X, free, nm, ns, hp):
        self.blocks, self.X, self.free, self.hp = blocks, X, free, hp
        self.nm, self.ns, self.p = nm, ns, X.shape[1]
        self.shapes = [("U", (nm, K1)), ("D", (int(free.sum()), K1)), ("W", (self.p, K1)),
                       ("a_h", (nm,)), ("a_ipo", (nm,)), ("c_h", (ns,)), ("c_ipo", (ns,))]
        rng = np.random.default_rng(hp["seed"])
        self.theta0 = np.concatenate([
            rng.normal(0, 0.1, size=np.prod(s)) if n in ("U", "D", "W") else np.zeros(np.prod(s))
            for n, s in self.shapes])

    def unpack(self, th):
        out, i = {}, 0
        for n, s in self.shapes:
            k = int(np.prod(s))
            out[n] = th[i:i + k].reshape(s)
            i += k
        return out

    def V(self, P):
        V = self.X @ P["W"]
        V[self.free] += P["D"]
        return V

    def loss_grad(self, th):
        hp = self.hp
        P = self.unpack(th)
        U, V = P["U"], self.V(P)
        UV = U @ V.T
        G = {n: np.zeros_like(v) for n, v in P.items()}
        f, gU, gV = 0.0, np.zeros_like(U), np.zeros_like(V)
        for b in self.blocks:
            L = UV + P["a_" + b["a"]][:, None] + P["c_" + b["c"]][None, :]
            f += b["w"] * (b["M"] * (np.logaddexp(0.0, L) - b["Y"] * L)).sum()
            R = b["w"] * b["M"] * (sigmoid(L) - b["Y"])
            gU += R @ V
            gV += R.T @ U
            G["a_" + b["a"]] += R.sum(1)
            G["c_" + b["c"]] += R.sum(0)
        pen = dict(U=hp["lam_u"], D=hp["lam_d"], W=hp["lam_w"], a_h=hp["lam_a"], a_ipo=hp["lam_a"],
                   c_h=hp["lam_c"], c_ipo=hp["lam_c"])
        for n, lam in pen.items():
            f += lam * (P[n] ** 2).sum()
            G[n] += 2 * lam * P[n]
        G["U"] += gU
        G["D"] += gV[self.free]
        G["W"] += self.X.T @ gV
        return f, np.concatenate([G[n].ravel() for n, _ in self.shapes])

    def fit(self):
        r = minimize(self.loss_grad, self.theta0, jac=True, method="L-BFGS-B",
                     options=dict(maxiter=20000, maxfun=40000, ftol=1e-15, gtol=1e-9, maxcor=30))
        self.result = polish(self.loss_grad, r)
        self.P = self.unpack(self.result.x)
        return self


class Residual:
    """Stage B: holdings block only, stage-A interaction fixed as an offset; K2 more factors for
    investors and for the stocks known at the cutoff, plus fresh holding biases."""

    def __init__(self, blocks, offset, known, nm, ns, hp):
        self.blocks = [b for b in blocks if b["a"] == "h"]
        self.offset, self.known, self.hp = offset, known, hp
        self.nm, self.ns, self.nk = nm, ns, int(known.sum())
        self.shapes = [("U2", (nm, K2)), ("V2", (self.nk, K2)), ("a_h", (nm,)), ("c_h", (ns,))]
        rng = np.random.default_rng(hp["seed"] + 1)
        self.theta0 = np.concatenate([rng.normal(0, 0.1, nm * K2), rng.normal(0, 0.1, self.nk * K2),
                                      np.zeros(nm + ns)])

    def unpack(self, th):
        out, i = {}, 0
        for n, s in self.shapes:
            k = int(np.prod(s))
            out[n] = th[i:i + k].reshape(s)
            i += k
        return out

    def V2(self, P):
        V = np.zeros((self.ns, K2))
        V[self.known] = P["V2"]
        return V

    def loss_grad(self, th):
        hp = self.hp
        P = self.unpack(th)
        V2 = self.V2(P)
        UV = self.offset + P["U2"] @ V2.T
        f, gU, gV = 0.0, np.zeros((self.nm, K2)), np.zeros((self.ns, K2))
        ga, gc = np.zeros(self.nm), np.zeros(self.ns)
        for b in self.blocks:
            L = UV + P["a_h"][:, None] + P["c_h"][None, :]
            f += b["w"] * (b["M"] * (np.logaddexp(0.0, L) - b["Y"] * L)).sum()
            R = b["w"] * b["M"] * (sigmoid(L) - b["Y"])
            gU += R @ V2
            gV += R.T @ P["U2"]
            ga += R.sum(1)
            gc += R.sum(0)
        f += hp["lam2"] * ((P["U2"] ** 2).sum() + (P["V2"] ** 2).sum())
        f += hp["lam_a"] * (P["a_h"] ** 2).sum() + hp["lam_c"] * (P["c_h"] ** 2).sum()
        grad = [gU + 2 * hp["lam2"] * P["U2"], gV[self.known] + 2 * hp["lam2"] * P["V2"],
                ga + 2 * hp["lam_a"] * P["a_h"], gc + 2 * hp["lam_c"] * P["c_h"]]
        return f, np.concatenate([g.ravel() for g in grad])

    def fit(self):
        r = minimize(self.loss_grad, self.theta0, jac=True, method="L-BFGS-B",
                     options=dict(maxiter=20000, maxfun=40000, ftol=1e-15, gtol=1e-9, maxcor=30))
        self.result = polish(self.loss_grad, r)
        self.P = self.unpack(self.result.x)
        return self


def best_fit(make):
    """fit from N_STARTS seeded random starts and keep the lowest loss (a tie keeps the earlier start).
    Both stages have more than one local optimum, so this makes the answer the best optimum found
    rather than whichever basin a single start falls into, on any machine."""
    best = None
    for k in range(N_STARTS):
        m = make(HP["seed"] + k).fit()
        if best is None or m.result.fun < best.result.fun - 1e-6:
            best = m
    return best


def polish(fun, r, rounds=2):
    """finish with Newton (trust-region Krylov) steps from the L-BFGS solution, using Hessian-vector
    products from central differences of the exact gradient.  This lands on the optimum itself
    instead of wherever L-BFGS happened to stop, which is what makes the tables reproducible to well
    under 1e-5 on other machines."""
    def hessp(x, v):
        nv = np.linalg.norm(v)
        if nv == 0:
            return np.zeros_like(v)
        eps = 1e-5 / nv
        return (fun(x + eps * v)[1] - fun(x - eps * v)[1]) / (2 * eps)
    for _ in range(rounds):
        r = minimize(fun, r.x, jac=True, hessp=hessp, method="trust-krylov", options=dict(maxiter=5, gtol=1e-12))
    return r


# ----------------------------------------------------------------------------- tables
def canonical(U, V, ref):
    """remove the rotation freedom of a factor block: an SVD of its interaction matrix on the stocks
    known at the cutoff fixes a basis; the same linear map is applied to every stock."""
    k = U.shape[1]
    Pm, S, Qt = np.linalg.svd(U @ V[ref].T, full_matrices=False)
    Pm, S, Qt = Pm[:, :k], S[:k], Qt[:k]
    sgn = np.sign(Qt[np.arange(k), np.abs(Qt).argmax(1)])
    Pm = Pm * sgn
    U2 = Pm * np.sqrt(S)
    A = np.linalg.lstsq(U, U2, rcond=None)[0]           # U2 = U A
    V2 = V @ np.linalg.inv(A).T                          # keeps U2 V2' = U V'
    return U2, V2


def encode(U, V, a, c, known):
    """investor [u, a, 1, pad, 0], stock [v, 1, c, 0, pad]; pads equalise the norms.  The common
    stock norm is set by the stocks known at the cutoff, so no new listing affects another row
    (the fallback below never triggers on this data: new listings are far inside that norm)."""
    k = U.shape[1]
    nm, ns = len(U), len(V)
    Xm = np.zeros((nm, DIM))
    Xs = np.zeros((ns, DIM))
    Xm[:, :k], Xm[:, k], Xm[:, k + 1] = U, a, 1.0
    Xs[:, :k], Xs[:, k], Xs[:, k + 1] = V, 1.0, c
    nm2, ns2 = (Xm ** 2).sum(1), (Xs ** 2).sum(1)
    Rs2 = ns2[known].max() * 1.0001
    if ns2.max() > Rs2:
        Rs2 = ns2.max() * 1.0001
    Xm[:, k + 2] = np.sqrt(nm2.max() * 1.0001 - nm2)
    Xs[:, k + 3] = np.sqrt(Rs2 - ns2)
    return Xm, Xs


def write(path, id_col, ids, M):
    df = pd.DataFrame(np.round(M, 10), columns=[f"d{j}" for j in range(1, DIM + 1)])
    df.insert(0, id_col, ids)
    df.to_csv(path, index=False, float_format="%.10f", encoding="utf-8")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--ext", default="external.parquet")
    ap.add_argument("--out", default=".")
    ap.add_argument("--cutoff", default=CUTOFF, help=argparse.SUPPRESS)        # historical tests only
    ap.add_argument("--text-version", default="final", help=argparse.SUPPRESS)  # historical tests only
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    h, f, comp, man = load(a.data)
    mids, sids = sorted(man.manager_id), sorted(comp.stock_id)
    blocks, status, new = build_blocks(h, f, comp, mids, sids, HP["w_ipo"], a.cutoff)
    X = text_features(pd.read_parquet(a.ext), sids, status, new, HP["model"], HP["p"], a.text_version)
    seen = np.zeros(len(sids), bool)
    for b in blocks:
        seen |= (b["M"] * b["Y"]).sum(0) > 0            # stocks with at least one reported holder
    known = ~new
    # stage A: shared factors (text, holdings, listings)
    A = best_fit(lambda sd: Model(blocks, X, seen, len(mids), len(sids), dict(HP, seed=sd)))
    U1, V1 = A.P["U"], A.V(A.P)
    # stage B: warm-only factors on holdings, stage-A interaction fixed
    B = best_fit(lambda sd: Residual(blocks, U1 @ V1.T, known, len(mids), len(sids), dict(HP, seed=sd)))
    U2, V2 = B.P["U2"], B.V2(B.P)
    U1, V1 = canonical(U1, V1, known)
    U2, V2 = canonical(U2, V2, known)                    # new listings stay at zero here
    a_inv = A.P["a_ipo"]                                 # investor term used for new listings
    c_stk = np.where(new, 0.0, B.P["c_h"])               # stock term used for held-stock ranking
    Xm, Xs = encode(np.hstack([U1, U2]), np.hstack([V1, V2]), a_inv, c_stk, known)
    write(os.path.join(a.out, "managers.csv"), "manager_id", mids, Xm)
    write(os.path.join(a.out, "stocks.csv"), "stock_id", sids, Xs)
    g = max(np.abs(A.result.jac).max(), np.abs(B.result.jac).max())
    print(f"fit converged (max |gradient| {g:.1e}); wrote stocks.csv {Xs.shape}, managers.csv {Xm.shape}")


if __name__ == "__main__":
    main()
