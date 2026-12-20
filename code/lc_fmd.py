"""MS-2026-019: long COVID and frequent mental distress (FMD) in US adults, BRFSS 2023 with a 2022 replication.

    python lc_fmd.py <out folder> [--src <folder with LLCP2022/2023 XPT or zip>] [--quick]

Fixed before any estimate is seen (decisions recorded in the project, 19/12/2026):
- data: public CDC BRFSS combined landline and cell phone files, 2023 (primary) and 2022 (replication), read from the
  CDC site during the run (or from --src); SAS transport zeros (about 5e-79) are set to exact 0 (defect R-60);
- population: adults who reported ever having COVID-19 and answered the long COVID question (1 yes or 2 no; 7, 9 and
  missing excluded), with MENTHLTH answered (0-30; 88 = none = 0; 77/99/missing excluded) and a positive weight;
- exposure, 2023 (primary): current long COVID = COVIDSM1 1 ("currently have symptoms lasting 3 months or longer that
  you did not have prior to having COVID-19"); 2022 (replication): ever long COVID = COVIDSMP 1 ("did you have any
  symptoms lasting 3 months or longer"); the two questions differ and are never pooled;
- outcome: FMD = 14 or more of the past 30 days with mental health not good;
- dose (2023): COVIDACT among adults with long COVID: activity reduced a lot / a little / not at all; each level
  against adults without long COVID;
- negative-control outcome: ever told had skin cancer (CHCSCNC1 / CHCSCNCR), expected to show little adjusted
  association;
- confounders (main): age group, sex, race and ethnicity, education, household income, smoking, BMI group,
  leisure-time physical activity, diabetes, health insurance (any / none), marital status, state; missing answers
  kept as their own category; not in the main set because they may lie on the path from long COVID to distress:
  employment and lifetime depression diagnosis (each added in a sensitivity analysis), and heart disease, stroke,
  asthma and COPD (added together in a sensitivity analysis);
- estimator: cross-fitted AIPW (5 folds, gradient boosting) for the survey-weighted adjusted prevalence difference
  (PD) and ratio (PR); propensity trimming 0.01-0.99 (sensitivity: none and 0.05-0.95); logistic nuisance models;
  conventional survey-weighted logistic OR; E-values;
- variance: Taylor linearization of the influence function with strata (_STSTR) and PSUs (_PSU);
- heterogeneity (2023): DR-learner pseudo-outcomes; best linear projection on age, sex, income, race, smoking,
  diabetes, BMI (WLS, PSU-robust), Wald test per modifier with Holm; sorted group average effects (GATES) by quintile
  of the out-of-fold CATE; subgroup AIPW effects.
Only aggregated numbers are written.
"""
import argparse
import io
import json
import time
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import OneHotEncoder

T0 = time.time()
SEED, TRIM = 20261219, (0.01, 0.99)
URL = "https://www.cdc.gov/brfss/annual_data/{y}/files/LLCP{y}XPT.zip"
VARS = dict(lc=["COVIDSM1", "COVIDSMP"], pos=["COVIDPO1", "COVIDPOS"], act=["COVIDACT"], ment=["MENTHLTH"],
            skin=["CHCSCNC1", "CHCSCNCR"], age=["_AGEG5YR"], sex=["SEXVAR", "_SEX"], race=["_RACEGR3"],
            edu=["_EDUCAG"], inc=["_INCOMG1"], smoke=["_SMOKER3"], bmi=["_BMI5CAT"], active=["_TOTINDA"],
            diab=["DIABETE4"], ins=["PRIMINS1"], marital=["MARITAL"], state=["_STATE"], employ=["EMPLOY1"],
            dep=["ADDEPEV3"], mi=["CVDINFR4"], chd=["CVDCRHD4"], stroke=["CVDSTRK3"], asthma=["ASTHMA3"],
            copd=["CHCCOPD3"], psu=["_PSU"], strata=["_STSTR"], w=["_LLCPWT"])
COVARS = ["age", "sex", "race", "edu", "inc", "smoke", "bmi", "active", "diab", "ins", "marital", "state"]
EXTRA = dict(employ=["employ"], dep=["dep"], chronic=["mi", "chd", "stroke", "asthma", "copd"])
VALID = dict(age=range(1, 14), sex=(1, 2), race=range(1, 6), edu=range(1, 5), inc=range(1, 8), smoke=range(1, 5),
             bmi=range(1, 5), active=(1, 2), diab=range(1, 5), ins=(1, 2), marital=range(1, 7), state=range(1, 80),
             employ=range(1, 9), dep=(1, 2), mi=(1, 2), chd=(1, 2), stroke=(1, 2), asthma=(1, 2), copd=(1, 2))
MODIFIERS = ["age", "sex", "inc", "race", "smoke", "diab", "bmi"]
K = 5


def log(*a):
    s = f"[{time.time() - T0:8.1f}s] " + " ".join(str(x) for x in a)
    print(s, flush=True)
    LOG.write(s + "\n")
    LOG.flush()


def _zero(df):
    """SAS transport files store 0 as a tiny float (about 5.4e-79); set those values back to exact 0."""
    num = df.select_dtypes("number").columns
    df[num] = df[num].mask(df[num].abs() < 1e-10, 0.0)
    return df


# ------------------------------------------------------------------ data
def read_xpt(y, src, quick=False):
    """Read one BRFSS year, keeping only the study variables."""
    raw = None
    if src:
        f = next((p for p in Path(src).rglob("*") if p.is_file() and f"LLCP{y}" in p.name.upper()
                  and p.suffix.lower().strip(" _") in (".zip", ".xpt")), None)
        if f is not None:
            raw = f.read_bytes()
            log(y, "read from", f.name)
    if raw is None and not quick:
        for t in range(4):
            try:
                req = urllib.request.Request(URL.format(y=y), headers={"User-Agent": "Mozilla/5.0"})
                raw = urllib.request.urlopen(req, timeout=300).read()
                log(y, "downloaded", round(len(raw) / 1e6, 1), "MB")
                break
            except Exception as ex:
                log(y, "download attempt", t + 1, "failed:", type(ex).__name__)
                time.sleep(10 * (t + 1))
    if raw is None:
        return None
    if raw[:2] == b"PK":
        z = zipfile.ZipFile(io.BytesIO(raw))
        raw = z.read(next(n for n in z.namelist() if "LLCP" in n.upper()))
    rd = pd.read_sas(io.BytesIO(raw), format="xport", encoding="latin-1", chunksize=50000)
    parts, pick = [], None
    for ch in rd:
        if pick is None:
            pick = {k: next((c for c in v if c in ch.columns), None) for k, v in VARS.items()}
            log(y, "variables used:", {k: c for k, c in pick.items()}, "missing:", [k for k, c in pick.items() if c is None])
        parts.append(_zero(ch[[c for c in pick.values() if c]].copy()))
        if quick and len(parts) >= 2:
            break
    t = pd.concat(parts, ignore_index=True)
    return pd.DataFrame({k: (t[c].to_numpy() if c else np.nan) for k, c in pick.items()}), pick


def prepare(y, src, quick):
    out = read_xpt(y, src, quick)
    if out is None:
        log(y, "LEFT OUT: file not available")
        return None, None
    d, pick = out
    n0 = len(d)
    flow = {"year": y, "records": n0, "exposure_question": pick["lc"]}
    d["ment"] = d["ment"].replace(88, 0)
    d = d[d["pos"].isin([1, 3]) | d["lc"].isin([1, 2])]
    flow["ever_covid_or_asked"] = len(d)
    d = d[d["lc"].isin([1, 2])]
    flow["long_covid_answered"] = len(d)
    d = d[d["ment"].between(0, 30) & d["w"].gt(0)].copy()
    flow["analysed"] = len(d)
    if quick:
        d = d.sample(min(len(d), 30000), random_state=SEED)
    d["A"] = (d["lc"] == 1).astype(int)
    d["Y"] = (d["ment"] >= 14).astype(int)
    d["NC"] = np.where(d["skin"].isin([1, 2]), (d["skin"] == 1).astype(float), np.nan)
    d["act"] = np.where(d["A"].eq(1) & d["act"].isin([1, 2, 3]), d["act"], 0).astype(int)
    d["ins"] = np.select([d["ins"].between(1, 10), d["ins"].eq(88)], [1, 2], 0)
    for v, ok in VALID.items():
        d[v] = np.where(d[v].isin(list(ok)), d[v], 0).astype(int)              # 0 = missing category
    d["cluster"] = d["strata"].fillna(0).astype(np.int64)
    d["psu_id"] = d["cluster"].astype(str) + "_" + d["psu"].fillna(-1).astype(np.int64).astype(str)
    d = d.reset_index(drop=True)
    log(y, "analysed", len(d), "long COVID", round(np.average(d["A"], weights=d["w"]), 4),
        "FMD", round(np.average(d["Y"], weights=d["w"]), 4))
    return d, flow


class CatGB:
    """Histogram gradient boosting with every coded column declared categorical, so nominal codes (race, marital
    status, employment...) are not read as ordered numbers (review 20 Dec 2026)."""
    def __init__(self, binary=True):
        self.binary = binary

    def fit(self, X, y, sample_weight=None):
        X = np.asarray(X, float)
        cat = np.array([bool(np.nanmin(c) >= 0 and np.nanmax(c) < 255 and np.allclose(c, np.round(c))) for c in X.T])
        cls = HistGradientBoostingClassifier if self.binary else HistGradientBoostingRegressor
        self.m = cls(max_iter=200, learning_rate=0.08, max_leaf_nodes=31, min_samples_leaf=200, l2_regularization=1.0,
                     categorical_features=cat, random_state=SEED)
        self.m.fit(X, y, sample_weight=sample_weight)
        return self

    def predict_proba(self, X):
        return self.m.predict_proba(np.asarray(X, float))

    def predict(self, X):
        return self.m.predict(np.asarray(X, float))


def psu_folds(d, rng):
    """Cross-fitting folds drawn per primary sampling unit, so one PSU never sits on both sides of a split."""
    g = pd.factorize(d["psu_id"])[0]
    return rng.integers(0, K, g.max() + 1)[g]


# ------------------------------------------------------------------ AIPW
def gb(binary=True):
    return CatGB(binary)


class OneHotLR:
    def __init__(self):
        self.enc = OneHotEncoder(handle_unknown="ignore")
        self.m = LogisticRegression(max_iter=1000)

    def fit(self, X, y, sample_weight=None):
        self.m.fit(self.enc.fit_transform(X), y, sample_weight=sample_weight)
        return self

    def predict_proba(self, X):
        return self.m.predict_proba(self.enc.transform(X))


def model(kind):
    return OneHotLR() if kind == "lr" else gb()


def aipw(d, cols, outcome="Y", kind="gb", trim=TRIM, seed=0):
    """Cross-fitted AIPW: per-row potential-outcome terms (psi1, psi0), out-of-fold propensity, kept rows."""
    rng = np.random.default_rng(SEED + seed)
    n = len(d)
    fold = psu_folds(d, rng)
    X, A, Y, w = d[cols].to_numpy(float), d["A"].to_numpy(), d[outcome].to_numpy(), d["w"].to_numpy()
    w = w / w.mean()
    e, m1, m0 = np.zeros(n), np.zeros(n), np.zeros(n)
    for k in range(K):
        tr, te = fold != k, fold == k
        e[te] = model(kind).fit(X[tr], A[tr], sample_weight=w[tr]).predict_proba(X[te])[:, 1]
        mo = model(kind).fit(np.column_stack([X[tr], A[tr]]), Y[tr], sample_weight=w[tr])
        m1[te] = mo.predict_proba(np.column_stack([X[te], np.ones(te.sum())]))[:, 1]
        m0[te] = mo.predict_proba(np.column_stack([X[te], np.zeros(te.sum())]))[:, 1]
    keep = np.ones(n, bool) if trim is None else (e >= trim[0]) & (e <= trim[1])
    e = np.clip(e, 1e-3, 1 - 1e-3)
    psi1 = m1 + A * (Y - m1) / e
    psi0 = m0 + (1 - A) * (Y - m0) / (1 - e)
    return psi1, psi0, e, keep


def lin_var(z, d, keep):
    """Taylor linearization variance of a weighted mean of the centred values z."""
    w = d["w"].to_numpy() * keep
    t = pd.DataFrame({"z": z * w, "psu": d["psu_id"].to_numpy(), "st": d["cluster"].to_numpy()})
    p = t.groupby(["st", "psu"])["z"].sum().reset_index()
    v = 0.0
    for _, g in p.groupby("st"):
        nh = len(g)
        if nh > 1:
            v += nh / (nh - 1) * ((g["z"] - g["z"].mean()) ** 2).sum()
    return v / w.sum() ** 2


def evalue(rr, lo, hi):
    def ev(r):
        r = 1 / r if r < 1 else r
        return r + np.sqrt(r * (r - 1))
    near = lo if rr >= 1 else hi
    return dict(E_value=ev(rr), E_value_CI=1.0 if lo <= 1 <= hi else ev(near))


def effects(psi1, psi0, d, keep):
    w = d["w"].to_numpy() * keep
    mu1, mu0 = np.average(psi1, weights=w), np.average(psi0, weights=w)
    pdif = mu1 - mu0
    se = np.sqrt(lin_var(psi1 - psi0 - pdif, d, keep))
    se_l = np.sqrt(lin_var((psi1 - mu1) / mu1 - (psi0 - mu0) / mu0, d, keep))
    pr = mu1 / mu0
    out = dict(n=int(keep.sum()), n_exposed=int((d["A"].to_numpy() * keep).sum()), risk_exposed=mu1,
               risk_unexposed=mu0, PD=pdif, PD_low=pdif - 1.96 * se, PD_high=pdif + 1.96 * se, PR=pr,
               PR_low=pr * np.exp(-1.96 * se_l), PR_high=pr * np.exp(1.96 * se_l), p_PD=float(2 * norm.sf(abs(pdif) / se)))
    out.update(evalue(pr, out["PR_low"], out["PR_high"]))
    return out


def conventional(d, cols):
    import statsmodels.api as sm
    Z = pd.get_dummies(d[cols].astype(str), drop_first=True).astype(float)
    Z.insert(0, "LC", d["A"].astype(float).to_numpy())
    Z = sm.add_constant(Z)
    fit = sm.GLM(d["Y"].to_numpy(), Z, family=sm.families.Binomial(), freq_weights=(d["w"] / d["w"].mean()).to_numpy()).fit(
        cov_type="cluster", cov_kwds={"groups": pd.factorize(d["psu_id"])[0]})
    b, s = fit.params["LC"], fit.bse["LC"]
    return dict(OR=np.exp(b), OR_low=np.exp(b - 1.96 * s), OR_high=np.exp(b + 1.96 * s))


def holm(p):
    p = np.asarray(p, float)
    o, adj, run = np.argsort(p), np.empty(len(p)), 0.0
    for r, i in enumerate(o):
        run = max(run, min(1.0, (len(p) - r) * p[i]))
        adj[i] = run
    return adj


# ------------------------------------------------------------------ heterogeneity
def blp(tau, d, keep):
    import statsmodels.api as sm
    Z = sm.add_constant(pd.get_dummies(d[MODIFIERS].astype(str), drop_first=True).astype(float))
    fit = sm.WLS(tau[keep], Z[keep], weights=d["w"].to_numpy()[keep]).fit(
        cov_type="cluster", cov_kwds={"groups": pd.factorize(d["psu_id"][keep])[0]})
    coef = pd.DataFrame({"term": fit.params.index, "coef": fit.params.values, "se": fit.bse.values, "p": fit.pvalues.values})
    tests = []
    for m in MODIFIERS:
        cs = [c for c in Z.columns if c.startswith(m + "_")]
        if not cs:
            continue
        R = np.zeros((len(cs), len(Z.columns)))
        for i, c in enumerate(cs):
            R[i, list(Z.columns).index(c)] = 1
        wt = fit.wald_test(R, scalar=True)
        tests.append({"modifier": m, "df": len(cs), "chi2": float(wt.statistic), "p": float(wt.pvalue)})
    t = pd.DataFrame(tests)
    t["p_holm"] = holm(t["p"])
    return coef, t


def gates(tau, d, keep, cols):
    rng = np.random.default_rng(SEED + 99)
    fold = psu_folds(d, rng)
    X, w = d[cols].to_numpy(float), d["w"].to_numpy()
    cate = np.zeros(len(d))
    for k in range(K):
        tr, te = (fold != k) & keep, fold == k
        cate[te] = gb(False).fit(X[tr], tau[tr], sample_weight=w[tr] / w[tr].mean()).predict(X[te])
    sub = d[keep].reset_index(drop=True)
    q = pd.qcut(pd.Series(cate[keep]).rank(method="first"), 5, labels=False).to_numpy()
    tk, rows, prof = tau[keep], [], []
    for g in range(5):
        s = q == g
        est = np.average(tk, weights=sub["w"].to_numpy() * s)
        se = np.sqrt(lin_var(tk - est, sub, s.astype(float)))
        rows.append({"quintile": g + 1, "mean_predicted_cate": float(cate[keep][s].mean()), "GATE_PD": est,
                     "low": est - 1.96 * se, "high": est + 1.96 * se})
    for m in MODIFIERS:
        for lvl in sorted(sub[m].unique()):
            prof.append({"modifier": m, "level": int(lvl),
                         "share_bottom": np.average(sub[m][q == 0] == lvl, weights=sub["w"][q == 0]),
                         "share_top": np.average(sub[m][q == 4] == lvl, weights=sub["w"][q == 4])})
    return pd.DataFrame(rows), pd.DataFrame(prof)


def subgroups(psi1, psi0, d, keep):
    rows = []
    for m in MODIFIERS:
        for lvl in sorted(d[m].unique()):
            s = keep & (d[m].to_numpy() == lvl)
            if s.sum() < 500 or d["A"][s].sum() < 50 or d["Y"][s].sum() < 30:
                continue
            e = effects(psi1, psi0, d, s)
            rows.append({"modifier": m, "level": int(lvl), **{k: e[k] for k in
                         ("n", "n_exposed", "risk_exposed", "risk_unexposed", "PD", "PD_low", "PD_high", "PR", "PR_low", "PR_high")}})
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ tables
def wshare(d, col, mask=None):
    """Weighted share of col == 1 with its linearization CI."""
    keep = np.ones(len(d), bool) if mask is None else np.asarray(mask)
    x = d[col].to_numpy(float)
    est = np.average(x, weights=d["w"].to_numpy() * keep)
    se = np.sqrt(lin_var(x - est, d, keep.astype(float)))
    return est, est - 1.96 * se, est + 1.96 * se


def describe(d, y):
    rows = []
    for v in ["all"] + MODIFIERS + ["dep", "employ"]:
        levels = ["all"] if v == "all" else sorted(d[v].unique())
        for lvl in levels:
            s = np.ones(len(d), bool) if v == "all" else (d[v] == lvl).to_numpy()
            if s.sum() < 50:
                continue
            lc, lo, hi = wshare(d, "A", s)
            f1 = np.average(d["Y"][s & (d["A"] == 1)], weights=d["w"][s & (d["A"] == 1)]) if (s & (d["A"] == 1)).sum() else np.nan
            f0 = np.average(d["Y"][s & (d["A"] == 0)], weights=d["w"][s & (d["A"] == 0)]) if (s & (d["A"] == 0)).sum() else np.nan
            rows.append({"year": y, "variable": v, "level": lvl if v == "all" else int(lvl), "respondents": int(s.sum()),
                         "long_covid": lc, "long_covid_low": lo, "long_covid_high": hi,
                         "FMD_with_long_covid": f1, "FMD_without_long_covid": f0})
    return pd.DataFrame(rows)


def main():
    global LOG
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--src", default="")
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args()
    out = Path(a.out)
    tab = out / "tables"
    tab.mkdir(parents=True, exist_ok=True)
    LOG = open(out / "run_log.txt", "a", encoding="utf-8")
    flows, desc = [], []
    d23, f23 = prepare(2023, a.src, a.quick)
    if d23 is None:
        raise SystemExit("2023 file not available")
    flows.append(f23)
    desc.append(describe(d23, 2023))
    cols = COVARS
    rows = []
    psi1, psi0, e, keep = aipw(d23, cols)
    rows.append({"year": 2023, "analysis": "main: current long COVID, GB, trim 0.01-0.99", **effects(psi1, psi0, d23, keep)})
    log("main done", effects(psi1, psi0, d23, keep)["PR"])
    q = [0, .01, .05, .25, .5, .75, .95, .99, 1]
    pd.DataFrame({"quantile": q, "long_covid": np.quantile(e[d23["A"] == 1], q),
                  "no_long_covid": np.quantile(e[d23["A"] == 0], q)}).to_csv(tab / "S1_overlap.csv", index=False)
    for tr, nm in ((None, "no trimming"), ((0.05, 0.95), "trim 0.05-0.95")):
        k2 = np.ones(len(d23), bool) if tr is None else (e >= tr[0]) & (e <= tr[1])
        rows.append({"year": 2023, "analysis": f"sensitivity: {nm}", **effects(psi1, psi0, d23, k2)})
    p1, p0, _, kk = aipw(d23, cols, kind="lr", seed=1)
    rows.append({"year": 2023, "analysis": "sensitivity: logistic nuisance models", **effects(p1, p0, d23, kk)})
    for i, (nm, extra) in enumerate(EXTRA.items()):
        p1, p0, _, kk = aipw(d23, cols + extra, seed=2 + i)
        rows.append({"year": 2023, "analysis": f"sensitivity: + {nm}", **effects(p1, p0, d23, kk)})
    log("sensitivity done")
    nc = d23[d23["NC"].notna()].reset_index(drop=True)
    nc["Y"] = nc["NC"].astype(int)
    p1, p0, _, kk = aipw(nc, cols, seed=6)
    rows.append({"year": 2023, "analysis": "negative-control outcome: skin cancer", **effects(p1, p0, nc, kk)})
    try:
        conv = conventional(d23, cols)
    except Exception as ex:
        conv = {"error": type(ex).__name__}
    rows.append({"year": 2023, "analysis": "conventional: survey-weighted logistic OR", **conv})

    # dose: activity limitation level against no long COVID
    dose = []
    for lvl, nm in ((1, "activity reduced a lot"), (2, "activity reduced a little"), (3, "activity not reduced")):
        s = d23[(d23["A"] == 0) | (d23["act"] == lvl)].reset_index(drop=True)
        p1, p0, _, kk = aipw(s, cols, seed=10 + lvl)
        dose.append({"level": nm, **effects(p1, p0, s, kk)})
    pd.DataFrame(dose).to_csv(tab / "T3_dose_activity_limitation.csv", index=False)
    log("dose done")

    # heterogeneity (2023)
    tau = psi1 - psi0
    coef, tests = blp(tau, d23, keep)
    coef.to_csv(tab / "T5_best_linear_projection.csv", index=False)
    tests.to_csv(tab / "T6_modifier_tests.csv", index=False)
    g, prof = gates(tau, d23, keep, cols)
    g.to_csv(tab / "T7_GATES_quintiles.csv", index=False)
    prof.to_csv(tab / "S2_GATES_profile.csv", index=False)
    subgroups(psi1, psi0, d23, keep).to_csv(tab / "T8_subgroup_effects.csv", index=False)
    log("heterogeneity done")
    del d23

    # replication (2022, ever long COVID; different question)
    d22, f22 = prepare(2022, a.src, a.quick)
    if d22 is not None:
        flows.append(f22)
        desc.append(describe(d22, 2022))
        p1, p0, _, kk = aipw(d22, cols, seed=20)
        rows.append({"year": 2022, "analysis": "replication: ever long COVID (2022 question), GB, trim 0.01-0.99",
                     **effects(p1, p0, d22, kk)})
        nc = d22[d22["NC"].notna()].reset_index(drop=True)
        nc["Y"] = nc["NC"].astype(int)
        p1, p0, _, kk = aipw(nc, cols, seed=21)
        rows.append({"year": 2022, "analysis": "replication negative-control outcome: skin cancer", **effects(p1, p0, nc, kk)})
    pd.DataFrame(flows).to_csv(tab / "T0_flow.csv", index=False)
    pd.concat(desc).to_csv(tab / "T1_long_covid_and_FMD_by_group.csv", index=False)
    pd.DataFrame(rows).to_csv(tab / "T2_main_sensitivity_replication.csv", index=False)
    (tab / "T0_run.json").write_text(json.dumps({"K": K, "trim": TRIM, "seed": SEED, "quick": a.quick,
                                                 "minutes": round((time.time() - T0) / 60, 1)}, indent=1))
    log("DONE", round((time.time() - T0) / 60, 1), "min")


if __name__ == "__main__":
    main()
