#!/usr/bin/env python3
"""Fraud detection workflow: clean -> features -> model -> thresholds -> report, plus a scoring mode.

  evaluate : labelled train + labelled holdout  -> model, metrics, threshold tables, recommendations, report
  score    : new transactions (labels optional) -> scores and flags using a saved model bundle

Every modelling choice lives in config.json (nothing is tuned per run). The business inputs
(the two cost multipliers) can be overridden on the command line.

Privacy: card numbers are replaced by a keyed hash (HMAC-SHA256) the moment a file is loaded, and personal columns are
dropped, so raw card numbers never reach the rest of the pipeline or any output. The secret key comes from the
environment and must be the same for every run:  export FRAUD_HASH_KEY='<at least 16 characters>'

  python fraud_workflow.py evaluate --train fraudTrain.csv --holdout fraudTest.csv --out run1/
  python fraud_workflow.py score --bundle run1/model_bundle.pkl --history fraudTrain.csv --new new_txns.csv --out scored.csv
"""
import argparse
import hashlib
import hmac
import json
import os
import pickle
import re
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.metrics import average_precision_score, roc_auc_score

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import feature_engineering as fe  # noqa: E402

REQUIRED_RAW = ["trans_date_trans_time", "cc_num", "merchant", "category", "gender", "state", "amt",
                "lat", "long", "merch_lat", "merch_long", "city_pop", "dob"]       # input contract
REQUIRED = [c for c in REQUIRED_RAW if c != "dob"] + ["age_at_txn"]                  # after load_csv(): dob is replaced by age
NUMERIC = ["amt", "lat", "long", "merch_lat", "merch_long", "city_pop"]
PLACEHOLDERS = {"n/a", "na", "null", "none", "nan", "?", "tbd"}
BASE = ["amt", "category", "gender", "state", "age", "city_pop_log", "dist_km", "hour", "dow"]
NON_FEATURE = ["trans_date_trans_time", "cc_num", "merchant", "category", "gender", "state", "is_fraud", "_src", "trans_num"]
BINS = [0, .01, .05, .2, .5, .8, .95, 1.0001]


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


# --------------------------------------------------------------------------- config
def load_config(args):
    cfg = json.loads((HERE / "config.json").read_text())
    if getattr(args, "fn_mult", None) is not None: cfg["costs"]["fn_mult"] = args.fn_mult
    if getattr(args, "fp_mult", None) is not None: cfg["costs"]["fp_mult"] = args.fp_mult
    if getattr(args, "history", None) is not None: cfg["history"] = args.history
    return cfg


# --------------------------------------------------------------------------- 0. privacy: hash card ids, drop personal columns
def get_hash_key():
    key = os.environ.get("FRAUD_HASH_KEY", "")
    if len(key) < 16:
        sys.exit("FRAUD_HASH_KEY is not set (or is shorter than 16 characters). Card numbers are hashed with a secret key "
                 "(HMAC-SHA256) before anything else, and the same key must be used for every run. "
                 "Set it, for example:  export FRAUD_HASH_KEY='<long random secret>'")
    return key.encode()


def key_fingerprint(key):
    """Short, non-reversible id of the key; stored in the model bundle to catch a key mix-up at scoring time."""
    return hashlib.sha256(b"fraud-workflow-key-id:" + key).hexdigest()[:12]


def _norm_card(x):
    s = str(x).strip()
    s = re.sub(r"\.0+$", "", s)            # float artefact (spreadsheets, pandas)
    return re.sub(r"[\s-]", "", s)         # spaces and hyphens


def load_csv(path, name, need_label, cfg, key):
    """Read a raw CSV and, before anything else: (1) replace the card number by a keyed hash, (2) compute age from the
    date of birth, then drop the date of birth and the other personal columns. Returns (frame, info)."""
    raw = pd.read_csv(path, dtype={"cc_num": str, "zip": str})
    missing = [c for c in REQUIRED_RAW if c not in raw.columns]
    if need_label and cfg["target"] not in raw.columns:
        missing.append(cfg["target"])
    if missing:
        sys.exit(f"[{name}] missing required columns: {missing}")
    nchars = cfg["privacy"]["card_hash_hex_chars"]
    s = raw["cc_num"].astype("string").str.strip()
    s = s.mask(s.isna() | (s == "") | s.str.lower().isin(PLACEHOLDERS))      # blank ids stay missing (dropped later)
    spelling = {u: _norm_card(u) for u in s.dropna().unique()}                 # '123', '123.0', ' 123 ' are one card
    hashes = {n: hmac.new(key, n.encode(), hashlib.sha256).hexdigest()[:nchars] for n in set(spelling.values())}
    if len(set(hashes.values())) != len(hashes):
        sys.exit(f"[{name}] hash collision between two different card numbers; raise privacy.card_hash_hex_chars")
    mapping = {u: hashes[n] for u, n in spelling.items()}
    raw["cc_num"] = s.map(mapping).astype(object)
    ts = pd.to_datetime(raw["trans_date_trans_time"], errors="coerce")
    age = (ts - pd.to_datetime(raw["dob"], errors="coerce")).dt.days / 365.25
    bad_age = age < 0                                                        # date of birth after the transaction
    raw["age_at_txn"] = age.mask(bad_age)
    drop = [c for c in cfg["privacy"]["drop_columns"] + ["dob"] if c in raw.columns]
    raw = raw.drop(columns=drop)
    return raw, {"card_ids_hashed": len(hashes), "personal_columns_dropped": drop,
                 "dob_after_transaction_set_missing": int(bad_age.sum())}


def _guard(obj, what):
    """Refuse to write anything that looks like a card number (13-19 digits)."""
    fr = obj if isinstance(obj, pd.DataFrame) else obj.to_frame()
    for c in fr.columns:
        col = fr[c]
        if col.dtype == object or str(col.dtype) in ("string", "str"):
            if col.astype("string").str.fullmatch(r"\d{13,19}").fillna(False).any():
                sys.exit(f"output guard: column '{c}' of {what} contains 13-19 digit numbers (possible card numbers); not written")
        elif col.dtype.kind in "iu" and len(col) and col.abs().max() >= 10 ** 12:
            sys.exit(f"output guard: integer column '{c}' of {what} has values with 13+ digits (possible card numbers); not written")


def safe_to_csv(obj, path, **kw):
    _guard(obj, str(path))
    obj.to_csv(path, **kw)


# --------------------------------------------------------------------------- 1. cleaning
def clean(df, name, need_label, cfg):
    """Apply the cleaning rules; returns (clean_df, report). The input contract is documented in README.md."""
    target = cfg["target"]
    rep = {"source": name, "rows_in": int(len(df)), "actions": {}}
    act = rep["actions"]
    missing = [c for c in REQUIRED if c not in df.columns]
    if need_label and target not in df.columns:
        missing.append(target)
    if missing:
        sys.exit(f"[{name}] missing required columns: {missing}")
    if df["cc_num"].astype("string").str.fullmatch(r"\d{13,19}").fillna(False).any():
        sys.exit(f"[{name}] card numbers look unhashed (13-19 digit values in cc_num). Read files with load_csv(), which hashes them first.")
    df = df.copy()

    drop_cols = [c for c in ("Unnamed: 0", "unix_time") if c in df.columns]   # row index / inconsistent epoch
    df = df.drop(columns=drop_cols)
    act["dropped_columns"] = drop_cols

    # text: strip, blanks/placeholders -> missing
    n_blank = 0
    for c in df.columns:
        if df[c].dtype == object or str(df[c].dtype) in ("string", "str"):
            s = df[c].astype("string").str.strip()
            bad = s.isna() | (s == "") | s.str.lower().isin(PLACEHOLDERS)
            n_blank += int((bad & df[c].notna()).sum())
            df[c] = s.mask(bad).astype(object)
    act["blank_or_placeholder_text_values_set_missing"] = n_blank

    df["gender"] = df["gender"].str.upper()
    df["state"] = df["state"].str.upper()
    df["category"] = df["category"].str.lower()
    df["merchant"] = df["merchant"].str.replace(r"^fraud_", "", regex=True)

    # types
    df["trans_date_trans_time"] = pd.to_datetime(df["trans_date_trans_time"], errors="coerce")
    for c in NUMERIC + ["age_at_txn"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    cc = df["cc_num"].astype("string").str.strip().str.replace(r"\.0+$", "", regex=True)
    cc = cc.mask(cc == "")

    # label
    if target in df.columns:
        y = pd.to_numeric(df[target], errors="coerce")
        if need_label:
            if (y.notna() & ~y.isin([0, 1])).any():
                sys.exit(f"[{name}] target '{target}' has values other than 0/1")
            bad_y = y.isna()
        else:
            y = y.where(y.isin([0, 1]), -1)          # -1 = label unknown
            bad_y = pd.Series(False, index=df.index)
    else:
        y = pd.Series(-1, index=df.index)
        bad_y = pd.Series(False, index=df.index)

    # rows that cannot be used
    bad = {"missing_or_invalid_timestamp": df["trans_date_trans_time"].isna(),
           "missing_card_id": cc.isna(),
           "missing_or_nonpositive_amount": df["amt"].isna() | (df["amt"] <= 0),
           "missing_label": bad_y}
    drop = pd.Series(False, index=df.index)
    for k, m in bad.items():
        act["rows_dropped_" + k] = int(m.sum())
        drop |= m
    df, y, cc = df[~drop].copy(), y[~drop], cc[~drop]
    df["cc_num"] = cc.astype(object)        # hashed card ids (text)
    df[target] = y.astype("int8")

    # fill categorical gaps, null out impossible numerics (trees handle NaN)
    filled = 0
    for c in ("category", "gender", "state", "merchant"):
        filled += int(df[c].isna().sum())
        df[c] = df[c].fillna("unknown")
    act["categorical_values_filled_unknown"] = filled
    bad_geo = 0
    for c, lo, hi in (("lat", -90, 90), ("merch_lat", -90, 90), ("long", -180, 180), ("merch_long", -180, 180)):
        m = df[c].notna() & ~df[c].between(lo, hi)
        bad_geo += int(m.sum()); df.loc[m, c] = np.nan
    m = df["city_pop"].notna() & (df["city_pop"] <= 0)
    act["impossible_numeric_set_missing"] = bad_geo + int(m.sum())
    df.loc[m, "city_pop"] = np.nan
    act["remaining_missing_values_left_for_model"] = int(df[NUMERIC + ["age_at_txn"]].isna().sum().sum())

    # duplicates
    n = len(df)
    if "trans_num" in df.columns:
        df = df.drop_duplicates(subset="trans_num", keep="first")
    df = df.drop_duplicates(keep="first")
    act["duplicate_rows_dropped"] = int(n - len(df))

    df = df.sort_values("trans_date_trans_time", kind="stable").reset_index(drop=True)
    rep["rows_out"] = int(len(df))
    rep["dropped_fraction"] = 1 - rep["rows_out"] / max(rep["rows_in"], 1)
    return df, rep


# --------------------------------------------------------------------------- 2/3. features + model
def feature_columns(f):
    eng = [c for c in f.columns if c not in NON_FEATURE]
    return BASE + [c for c in eng if c not in BASE]


def cast_cats(f, cats, states, genders):
    f = f.copy()
    f["category"] = pd.Categorical(f["category"].astype(str), categories=cats)
    f["state"] = pd.Categorical(f["state"].astype(str), categories=states)
    f["gender"] = pd.Categorical(f["gender"].astype(str), categories=genders)
    return f


def fit(cfg, X, y):
    return lgb.LGBMClassifier(**cfg["model_params"]).fit(X, y)


# --------------------------------------------------------------------------- 4/5. thresholds
def at(y, amt, p, t, cfg):
    flag = p >= t
    pos = y == 1
    tp, fp, fn = flag & pos, flag & ~pos & (y == 0), ~flag & pos
    caught, missed, blocked = amt[tp].sum(), amt[fn].sum(), amt[fp].sum()
    n_pos = max(int(pos.sum()), 1)
    return dict(threshold=round(float(t), 4), flagged=int(flag.sum()),
                flag_ratio_count=float(flag.mean()), flag_ratio_amt=float(amt[flag].sum() / amt.sum()),
                TP=int(tp.sum()), FP=int(fp.sum()), FN=int(fn.sum()),
                precision_count=tp.sum() / max(flag.sum(), 1), recall_count=tp.sum() / n_pos,
                precision_amt=caught / max(caught + blocked, 1e-9), recall_amt=caught / max(caught + missed, 1e-9),
                f1=2 * tp.sum() / max(2 * tp.sum() + fp.sum() + fn.sum(), 1),
                fraud_usd_caught=caught, fraud_usd_missed=missed, legit_usd_blocked=blocked,
                savings_vs_no_model=cfg["costs"]["fn_mult"] * caught - cfg["costs"]["fp_mult"] * blocked)


def threshold_table(y, amt, p, cfg):
    grid = np.round(np.arange(0, 1, cfg["threshold_grid_step"]), 4)
    t = pd.DataFrame([at(y, amt, p, g, cfg) for g in grid])
    return t.sort_values("threshold", ascending=False).reset_index(drop=True)


def card_bootstrap(y, amt, p, card, thr, cfg, p_base=None):
    """95% intervals by resampling whole cards. Frauds cluster on a card, so resampling single transactions would
    understate the uncertainty. If baseline scores are given they are scored on the same resamples, so the PR-AUC
    gain over the baseline gets a paired interval."""
    B, seed = cfg["bootstrap"]["resamples"], cfg["bootstrap"]["seed"]
    rng = np.random.default_rng(seed)
    cards, inv = np.unique(card, return_inverse=True)
    nc = len(cards)
    flag, pos = p >= thr, (y == 1)
    caught = np.bincount(inv, weights=amt * (flag & pos), minlength=nc)          # per-card sums: savings need no row loop
    blocked = np.bincount(inv, weights=amt * (flag & (y == 0)), minlength=nc)
    npos = np.bincount(inv, weights=pos.astype(float), minlength=nc)
    keys = ["pr_auc", "savings"] + (["pr_auc_base", "pr_auc_gain"] if p_base is not None else [])
    draws = {k: [] for k in keys}
    for _ in range(B):
        wc = np.bincount(rng.integers(0, nc, nc), minlength=nc).astype(float)   # how often each card is drawn
        if wc @ npos == 0:                                                       # resample with no fraud: PR-AUC undefined, skip
            continue
        w = wc[inv]
        ap = average_precision_score(y, p, sample_weight=w)
        draws["pr_auc"].append(ap)
        draws["savings"].append(cfg["costs"]["fn_mult"] * (wc @ caught) - cfg["costs"]["fp_mult"] * (wc @ blocked))
        if p_base is not None:
            apb = average_precision_score(y, p_base, sample_weight=w)
            draws["pr_auc_base"].append(apb); draws["pr_auc_gain"].append(ap - apb)
    return {k: (np.percentile(v, [2.5, 97.5]) if len(v) else np.array([np.nan, np.nan])) for k, v in draws.items()}


def recommend(cfg):
    """One threshold, set from the cost assumptions: flag when score >= c_FP / (c_FP + c_FN)."""
    fp_, fn_ = cfg["costs"]["fp_mult"], cfg["costs"]["fn_mult"]
    return {"Profit-driven": dict(threshold=round(fp_ / (fp_ + fn_), 4),
                                  rule=f"score >= c_FP/(c_FP+c_FN) = {fp_:g}/({fp_:g}+{fn_:g})")}


# --------------------------------------------------------------------------- evaluate mode
def cmd_evaluate(args):
    cfg = load_config(args)
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    log("loading data")
    key = get_hash_key(); key_id = key_fingerprint(key)
    raw_tr, info_tr = load_csv(args.train, "train", True, cfg, key)
    raw_ho, info_ho = load_csv(args.holdout, "holdout", True, cfg, key)

    log("1/6 cleaning")
    tr, rep_tr = clean(raw_tr, "train", True, cfg); rep_tr["actions"].update(info_tr)
    ho, rep_ho = clean(raw_ho, "holdout", True, cfg); rep_ho["actions"].update(info_ho)

    if tr.empty or ho.empty:
        sys.exit("Training and holdout inputs must each contain usable transactions.")
    if tr.trans_date_trans_time.max() >= ho.trans_date_trans_time.min():
        sys.exit("Holdout transactions must start strictly after the training period.")
    cut = tr.trans_date_trans_time.quantile(cfg["validation_fraction"])
    early = tr.trans_date_trans_time <= cut
    if any(labels.nunique() != 2 for labels in (tr.loc[early, "is_fraud"], tr.loc[~early, "is_fraud"], ho.is_fraud)):
        sys.exit("Early training, validation, and holdout each need both fraud and non-fraud transactions.")

    log(f"2/6 feature engineering (train {len(tr):,} rows)")
    ftr = fe.build(tr)
    ref = ftr.attrs["ref"]
    log(f"    holdout features, history={cfg['history']} ({len(ho):,} rows)")
    if cfg["history"] == "warm":
        tr_, ho_ = tr.assign(_src="train"), ho.assign(_src="holdout")
        fb = fe.build(pd.concat([tr_, ho_], ignore_index=True), ref)
        fho = fb[fb["_src"] == "holdout"].reset_index(drop=True)
    else:
        fho = fe.build(ho, ref)

    cats = sorted(ftr.category.astype(str).unique())
    states = sorted(ftr.state.astype(str).unique())
    genders = sorted(ftr.gender.astype(str).unique())
    ftr_c, fho_c = cast_cats(ftr, cats, states, genders), cast_cats(fho, cats, states, genders)
    ALL = feature_columns(ftr)

    log("3/6 training (validation model on early train period, final model on all train, raw-feature baseline)")
    early_ref = fe.build(tr.loc[early]).attrs["ref"]
    validation_features = fe.build(tr, early_ref)
    early_features = validation_features[validation_features.trans_date_trans_time <= cut]
    validation_features = cast_cats(
        validation_features,
        sorted(early_features.category.astype(str).unique()),
        sorted(early_features.state.astype(str).unique()),
        sorted(early_features.gender.astype(str).unique()),
    )
    a = validation_features[validation_features.trans_date_trans_time <= cut]
    b = validation_features[validation_features.trans_date_trans_time > cut]
    pv = fit(cfg, a[ALL], a.is_fraud).predict_proba(b[ALL])[:, 1]
    final = fit(cfg, ftr_c[ALL], ftr_c.is_fraud)
    ph = final.predict_proba(fho_c[ALL])[:, 1]
    pb = fit(cfg, ftr_c[BASE], ftr_c.is_fraud).predict_proba(fho_c[BASE])[:, 1]

    log("4/6 evaluating and building threshold tables")
    yv, av = b.is_fraud.values, b.amt.values
    yh, ah = fho_c.is_fraud.values, fho_c.amt.values
    val_tab = threshold_table(yv, av, pv, cfg)
    hold_tab = threshold_table(yh, ah, ph, cfg)
    safe_to_csv(val_tab, out / "threshold_table_validation.csv", index=False)
    safe_to_csv(hold_tab, out / "threshold_table_holdout.csv", index=False)

    metrics = pd.DataFrame([
        dict(model="engineered", dataset="validation", PR_AUC=average_precision_score(yv, pv), ROC_AUC=roc_auc_score(yv, pv)),
        dict(model="engineered", dataset="holdout", PR_AUC=average_precision_score(yh, ph), ROC_AUC=roc_auc_score(yh, ph)),
        dict(model="raw-feature baseline", dataset="holdout", PR_AUC=average_precision_score(yh, pb), ROC_AUC=roc_auc_score(yh, pb)),
    ])

    log(f"5/6 threshold recommendation and card-level bootstrap intervals ({cfg['bootstrap']['resamples']} resamples)")
    picks = recommend(cfg)
    thr_p = picks["Profit-driven"]["threshold"]
    bs = card_bootstrap(yh, ah, ph, fho_c["cc_num"].values, thr_p, cfg, p_base=pb)
    metrics["ci_low"], metrics["ci_high"] = np.nan, np.nan
    m_eng = (metrics.model == "engineered") & (metrics.dataset == "holdout")
    m_base = metrics.model == "raw-feature baseline"
    metrics.loc[m_eng, "ci_low"], metrics.loc[m_eng, "ci_high"] = bs["pr_auc"]
    metrics.loc[m_base, "ci_low"], metrics.loc[m_base, "ci_high"] = bs["pr_auc_base"]
    safe_to_csv(metrics, out / "model_metrics.csv", index=False)

    rows = []
    for name, p in picks.items():
        h = at(yh, ah, ph, p["threshold"], cfg)
        v = at(yv, av, pv, p["threshold"], cfg)
        rows.append(dict(strategy=name, rule=p["rule"], **h,
                         savings_ci_low=bs["savings"][0], savings_ci_high=bs["savings"][1],
                         val_flag_ratio_count=v["flag_ratio_count"], val_precision_count=v["precision_count"]))
    rec = pd.DataFrame(rows)
    safe_to_csv(rec, out / "threshold_recommendations.csv", index=False)

    imp = pd.Series(final.booster_.feature_importance("gain"), index=ALL)
    safe_to_csv((imp / imp.sum() * 100).sort_values(ascending=False).round(3), out / "feature_importance.csv", header=["gain_pct"])

    # holdout scores for audit
    keep = [c for c in ("trans_num", "trans_date_trans_time", "cc_num", "merchant", "category", "amt", "is_fraud") if c in fho.columns or c == "amt"]
    sc = fho_c[[c for c in keep if c in fho_c.columns]].copy(); sc["score"] = ph
    safe_to_csv(sc, out / "holdout_scores.csv.gz", index=False)

    log("6/6 health checks, chart, report, bundle")
    checks = health_checks(cfg, rep_tr, rep_ho, ftr, fho, yv, metrics, rec, tr, ho, ph, yh, bs)
    make_chart(out / "threshold_chart.png", hold_tab, rec)
    bundle = dict(model=final, hash_key_id=key_id, features=ALL, cats=cats, states=states, genders=genders, ref=ref, cfg=cfg,
                  thresholds={r["strategy"]: r["threshold"] for r in rows}, created=time.strftime("%Y-%m-%d %H:%M:%S"),
                  trained_through=str(tr.trans_date_trans_time.max()))
    pickle.dump(bundle, open(out / "model_bundle.pkl", "wb"))
    write_report(out / "report.md", cfg, rep_tr, rep_ho, ftr, fho, metrics, rec, checks, ph, yh, imp, bs, key_id)
    json.dump(dict(train=rep_tr, holdout=rep_ho), open(out / "data_quality.json", "w"), indent=2, default=str)
    log(f"done -> {out}")
    print("\n" + (out / "report.md").read_text())


def health_checks(cfg, rep_tr, rep_ho, ftr, fho, yv, metrics, rec, tr, ho, ph, yh, bs):
    hc = cfg["health_checks"]; res = []
    def add(ok, check, detail): res.append(dict(status="OK" if ok else "WARN", check=check, detail=detail))
    for r in (rep_tr, rep_ho):
        add(r["dropped_fraction"] <= hc["max_dropped_row_fraction"], f"rows dropped in cleaning ({r['source']})",
            f"{r['dropped_fraction']:.2%} of {r['rows_in']:,} rows")
    nf = int((yv == 1).sum())
    add(nf >= hc["min_validation_frauds"], "enough frauds in validation period for a stable validation PR-AUC",
        f"{nf} frauds (minimum {hc['min_validation_frauds']}); fewer means the validation PR-AUC is noisy")
    rt, rh = ftr.is_fraud.mean(), fho.is_fraud.mean()
    chg = abs(rh - rt) / max(rt, 1e-9)
    add(chg <= hc["fraud_rate_change_warn"], "fraud rate stable between train and holdout",
        f"train {rt:.3%} vs holdout {rh:.3%} ({chg:+.0%} relative change); alert volume and score calibration shift when the rate moves")
    m = metrics.set_index(["model", "dataset"]).PR_AUC
    drop = m[("engineered", "validation")] - m[("engineered", "holdout")]
    add(drop <= hc["pr_auc_drop_warn"], "holdout PR-AUC close to validation PR-AUC",
        f"validation {m[('engineered','validation')]:.3f} vs holdout {m[('engineered','holdout')]:.3f}")
    gain = m[("engineered", "holdout")] - m[("raw-feature baseline", "holdout")]
    g_lo, g_hi = bs["pr_auc_gain"]
    add(g_lo > 0, "engineered features beat the raw-feature baseline (95% confidence)",
        f"PR-AUC gain {gain:+.3f} (paired 95% interval {g_lo:+.3f} to {g_hi:+.3f})")
    p_lo, p_hi = bs["pr_auc"]
    add((p_hi - p_lo) <= hc["max_pr_auc_interval_width"], "holdout PR-AUC is estimated precisely enough",
        f"95% interval {p_lo:.3f} to {p_hi:.3f} (width {p_hi - p_lo:.3f}, limit {hc['max_pr_auc_interval_width']}); a wide interval means too few frauds or cards to trust small differences")
    add(ho.trans_date_trans_time.min() > tr.trans_date_trans_time.max(), "holdout is strictly after train (no time overlap)",
        f"train ends {tr.trans_date_trans_time.max():%Y-%m-%d}, holdout starts {ho.trans_date_trans_time.min():%Y-%m-%d}")
    seen = ho.cc_num.drop_duplicates().isin(tr.cc_num).mean()
    add(True, "share of holdout cards also seen in train (info)", f"{seen:.0%}")
    r = rec.iloc[0]
    add(r["savings_ci_low"] > 0, "recommended threshold beats flagging nothing on holdout (95% confidence)",
        f"threshold {r['threshold']:.2f}: savings ${r['savings_vs_no_model']:,.0f} (95% interval ${r['savings_ci_low']:,.0f} to ${r['savings_ci_high']:,.0f}), "
        f"flag ratio {r['flag_ratio_count']:.3%}, precision {r['precision_count']:.1%}")
    hi = ph >= 0.95
    if hi.sum() >= 50:
        add(yh[hi].mean() >= 0.90, "scores >= 0.95 are really >= 90% fraud (calibration at the top)",
            f"{yh[hi].mean():.1%} fraud among {int(hi.sum()):,} transactions")
    return res


def make_chart(path, hold_tab, rec):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    t = hold_tab[hold_tab.threshold > 0].sort_values("threshold")      # threshold 0 flags everything: excluded from the plot
    colors = {"Profit-driven": "#d95f0e"}
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.8))
    y = t.savings_vs_no_model / 1e6
    ax[0].plot(t.threshold, y, color="#2c7fb8")
    pad = max((y.max() - y.min()) * 0.15, 0.01)
    ax[0].set_ylim(y.min() - pad, y.max() + pad)
    ax[0].set_title("Holdout savings vs. no model ($M), thresholds 0.01-0.99"); ax[0].set_xlabel("threshold"); ax[0].set_ylabel("$M")
    ax[1].plot(t.threshold, t.precision_count * 100, label="precision, count (%)", color="#2c7fb8")
    ax[1].plot(t.threshold, t.recall_count * 100, label="recall, count (%)", color="#e6550d")
    ax[1].set_ylim(0, 105); ax[1].set_xlabel("threshold"); ax[1].set_ylabel("%")
    ax2 = ax[1].twinx()
    ax2.plot(t.threshold, t.flag_ratio_count * 100, color="#31a354", ls="--", label="flag ratio, count (% of txns, right axis)")
    ax2.set_ylim(0, max(t.flag_ratio_count.max() * 100 * 1.15, 0.1)); ax2.set_ylabel("flag ratio (%)")
    ax[1].set_title("Operating curve (holdout)")
    h1, l1 = ax[1].get_legend_handles_labels(); h2, l2 = ax2.get_legend_handles_labels()
    ax[1].legend(h1 + h2, l1 + l2, loc="lower right", fontsize=8)
    for _, r in rec.iterrows():
        if r.get("threshold") is not None and not pd.isna(r.get("threshold")):
            for a_ in ax: a_.axvline(r["threshold"], color=colors[r["strategy"]], lw=1.3, alpha=0.9)
            ax[0].text(r["threshold"], ax[0].get_ylim()[0], " " + r["strategy"].split("-")[0], color=colors[r["strategy"]], rotation=90, va="bottom", fontsize=8)
    plt.tight_layout(); plt.savefig(path, dpi=110); plt.close()


def pct(x): return f"{x * 100:.2f}%"


def write_report(path, cfg, rep_tr, rep_ho, ftr, fho, metrics, rec, checks, ph, yh, imp, bs, key_id):
    L = ["# Fraud workflow report", ""]
    L += [f"- Train: {len(ftr):,} transactions, {int(ftr.is_fraud.sum()):,} fraud ({ftr.is_fraud.mean():.2%}), "
          f"{ftr.trans_date_trans_time.min():%Y-%m-%d} to {ftr.trans_date_trans_time.max():%Y-%m-%d}",
          f"- Holdout: {len(fho):,} transactions, {int(fho.is_fraud.sum()):,} fraud ({fho.is_fraud.mean():.2%}), "
          f"{fho.trans_date_trans_time.min():%Y-%m-%d} to {fho.trans_date_trans_time.max():%Y-%m-%d}",
          f"- Costs: missed fraud = {cfg['costs']['fn_mult']:g}x amount, false alarm = {cfg['costs']['fp_mult']:g}x amount, passed legit = 0",
          f"- Feature history for holdout: {cfg['history']}",
          f"- Privacy: card ids replaced by a keyed hash (HMAC-SHA256, key id {key_id}); personal columns dropped before processing: "
          f"{', '.join(rep_tr['actions'].get('personal_columns_dropped', []))}", ""]
    L += ["## Model quality (PR-AUC is the headline metric; random guessing = fraud rate)", "",
          "| Model | Dataset | PR-AUC | 95% interval | ROC-AUC |", "|---|---|---|---|---|"]
    for _, r in metrics.iterrows():
        ci = f"{r.ci_low:.3f} to {r.ci_high:.3f}" if pd.notna(r.ci_low) else "n/a"
        L.append(f"| {r['model']} | {r['dataset']} | {r.PR_AUC:.3f} | {ci} | {r.ROC_AUC:.3f} |")
    g_lo, g_hi = bs["pr_auc_gain"]
    gain = metrics[(metrics.model == "engineered") & (metrics.dataset == "holdout")].PR_AUC.iloc[0] - metrics[metrics.model == "raw-feature baseline"].PR_AUC.iloc[0]
    L += ["", f"Engineered minus baseline PR-AUC on the holdout: {gain:+.3f} (paired 95% interval {g_lo:+.3f} to {g_hi:+.3f}).",
          f"Intervals are 95%, from a card-level bootstrap with {cfg['bootstrap']['resamples']} resamples (whole cards are resampled because frauds cluster on a card; "
          "resampling single transactions would understate the uncertainty). The validation row has no interval."]
    L += ["", "## Recommended threshold (set from the cost assumptions; metrics shown on the holdout)", "",
          "| Strategy | Rule | Threshold | Flagged | Flag ratio (count / $) | Precision (count / $) | Recall (count / $) | Savings vs no model |",
          "|---|---|---|---|---|---|---|---|"]
    for _, r in rec.iterrows():
        L.append(f"| {r['strategy']} | {r['rule']} | {r['threshold']:.2f} | {int(r['flagged']):,} | "
                 f"{pct(r['flag_ratio_count'])} / {pct(r['flag_ratio_amt'])} | {pct(r['precision_count'])} / {pct(r['precision_amt'])} | "
                 f"{pct(r['recall_count'])} / {pct(r['recall_amt'])} | ${r['savings_vs_no_model']:,.0f} |")
    r0 = rec.iloc[0]
    L += ["", f"Savings at threshold {r0['threshold']:.2f}: ${r0['savings_vs_no_model']:,.0f} (95% interval ${r0['savings_ci_low']:,.0f} to ${r0['savings_ci_high']:,.0f}). "
          "Differences between thresholds smaller than this interval should not be read as real."]
    L += [""]
    L += ["## Health checks", "", "| Status | Check | Detail |", "|---|---|---|"]
    for c in checks: L.append(f"| {c['status']} | {c['check']} | {c['detail']} |")
    L += ["", "## Calibration on holdout (is a score of 0.8 really ~80% fraud?)", "",
          "| Score bin | Transactions | Mean score | Fraud rate |", "|---|---|---|---|"]
    d = pd.DataFrame(dict(p=ph, y=yh)); d["bin"] = pd.cut(d.p, BINS, right=False)
    for k, g in d.groupby("bin", observed=True):
        L.append(f"| {k} | {len(g):,} | {g.p.mean():.3f} | {g.y.mean():.3f} |")
    L += ["", "## Top 10 features by gain", "", "| Feature | Gain % |", "|---|---|"]
    for k, v in (imp / imp.sum() * 100).sort_values(ascending=False).head(10).items(): L.append(f"| {k} | {v:.1f} |")
    L += ["", "## Data cleaning actions", ""]
    for r in (rep_tr, rep_ho):
        done = "; ".join(f"{k.replace('_', ' ')} = {v}" for k, v in r["actions"].items() if v not in (0, [], None))
        L.append(f"**{r['source']}** ({r['rows_in']:,} -> {r['rows_out']:,} rows): " + (done or "no changes needed"))
    L += ["", "Files: threshold_table_holdout.csv, threshold_table_validation.csv, threshold_recommendations.csv, model_metrics.csv, "
          "feature_importance.csv, holdout_scores.csv.gz, threshold_chart.png, data_quality.json, model_bundle.pkl"]
    Path(path).write_text("\n".join(L))


# --------------------------------------------------------------------------- score mode
def cmd_score(args):
    bundle = pickle.load(open(args.bundle, "rb"))
    cfg = bundle["cfg"]
    for k, v in json.loads((HERE / "config.json").read_text()).items():     # bundles built by older versions lack newer sections
        cfg.setdefault(k, v)
    log("cleaning history and new data")
    key = get_hash_key(); kid = key_fingerprint(key)
    if bundle.get("hash_key_id") is None:
        log("WARNING: this bundle predates card hashing; card ids are hashed with the current key for this run only")
    elif bundle["hash_key_id"] != kid:
        sys.exit(f"FRAUD_HASH_KEY does not match the key used to build this bundle (bundle key id {bundle['hash_key_id']}, current {kid}). "
                 "Card history would not link; use the original key.")
    def _load(p, nm):
        raw, info = load_csv(p, nm, False, cfg, key)
        return clean(raw, nm, False, cfg)[0]
    hist = pd.concat([_load(p, f"history:{Path(p).name}") for p in args.history], ignore_index=True)
    new = _load(args.new, "new")
    if "trans_num" in hist.columns:
        hist = hist.drop_duplicates(subset="trans_num", keep="first")
    if "trans_num" in new.columns and "trans_num" in hist.columns:
        hist = hist[~hist.trans_num.isin(new.trans_num)]
    if hist.trans_date_trans_time.max() > new.trans_date_trans_time.min():
        log("WARNING: history contains transactions later than the start of the new data; features will use them")
    log(f"building features ({len(hist):,} history + {len(new):,} new rows)")
    both = pd.concat([hist.assign(_src="hist"), new.assign(_src="new")], ignore_index=True)
    fb = fe.build(both, bundle["ref"])
    f = cast_cats(fb[fb["_src"] == "new"].reset_index(drop=True), bundle["cats"], bundle["states"], bundle["genders"])
    p = bundle["model"].predict_proba(f[bundle["features"]])[:, 1]
    out = f[[c for c in ("trans_num", "trans_date_trans_time", "cc_num", "merchant", "category", "amt") if c in f.columns]].copy()
    out["score"] = p
    thr = bundle["thresholds"]["Profit-driven"]
    out["flag_profit"] = (p >= thr).astype(int)
    safe_to_csv(out, args.out, index=False)
    log(f"scored {len(out):,} transactions -> {args.out}")
    for c in [c for c in out.columns if c.startswith("flag_")]:
        print(f"  {c}: {int(out[c].sum()):,} flagged ({out[c].mean():.3%})")
    y = f["is_fraud"].values
    if (y >= 0).all() and (y == 1).any():
        r = at(y, f["amt"].values, p, thr, cfg)
        print(f"  labelled check @ threshold {thr:.2f}: precision {r['precision_count']:.1%}, recall {r['recall_count']:.1%}, savings ${r['savings_vs_no_model']:,.0f}")
    print(f"  model trained through {bundle['trained_through']}; new data starts {new.trans_date_trans_time.min()}")


# --------------------------------------------------------------------------- CLI
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("evaluate", help="train on labelled train data, evaluate on a labelled holdout, recommend thresholds")
    e.add_argument("--train", required=True); e.add_argument("--holdout", required=True); e.add_argument("--out", required=True)
    e.add_argument("--history", choices=["warm", "cold"], help="holdout feature history (default from config.json)")
    s = sub.add_parser("score", help="score new transactions with a saved model bundle")
    s.add_argument("--bundle", required=True); s.add_argument("--new", required=True); s.add_argument("--out", required=True)
    s.add_argument("--history", nargs="+", required=True, help="earlier transactions (any labelled/unlabelled files) so card history features are warm")
    for p in (e,):
        p.add_argument("--fn-mult", type=float, help="missed-fraud cost multiplier (default 2.0)")
        p.add_argument("--fp-mult", type=float, help="false-alarm cost multiplier (default 0.5)")
    args = ap.parse_args()
    {"evaluate": cmd_evaluate, "score": cmd_score}[args.cmd](args)


if __name__ == "__main__":
    main()
