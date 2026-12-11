"""Transaction features and historical aggregates for the fraud workflow."""
import numpy as np
import pandas as pd

def haversine(lat1, lon1, lat2, lon2):
    lat1, lon1, lat2, lon2 = map(np.radians, [lat1, lon1, lat2, lon2])
    a = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return 6371 * 2 * np.arcsin(np.sqrt(a))

def window_stats(t, vals, seconds):
    """For each row (sorted by time within a card): sum/count of `vals` over the
    previous `seconds`, excluding the current row."""
    left = np.searchsorted(t, t - seconds, side="left")
    pos = np.arange(len(t))
    cs = np.concatenate([[0.0], np.cumsum(vals)])
    return cs[pos] - cs[left]            # sum of vals[left:pos]

def build(src, ref=None):
    """ref: optional dict of train-fitted constants (cat_med, gl_night, gl_anom) so that a
    holdout set is transformed with statistics from the training data only."""
    ref = ref or {}
    if isinstance(src, pd.DataFrame):
        df = src.copy()
    else:
        df = pd.read_csv(src, parse_dates=["trans_date_trans_time", "dob"])
    df = df.sort_values(["cc_num", "trans_date_trans_time"], kind="stable").reset_index(drop=True)
    ts = df["trans_date_trans_time"]
    df["t"] = (ts - pd.Timestamp("1970-01-01")).dt.total_seconds()
    g = df.groupby("cc_num", sort=False)
    F = pd.DataFrame(index=df.index)

    # ---------- A. Time -----------------------------------------------------
    hour = ts.dt.hour
    F["hour"] = hour
    F["hour_sin"] = np.sin(2 * np.pi * hour / 24)
    F["hour_cos"] = np.cos(2 * np.pi * hour / 24)
    F["is_night"] = hour.isin([22, 23, 0, 1, 2, 3]).astype(int)
    F["dow"] = ts.dt.dayofweek
    F["is_weekend"] = (F["dow"] >= 5).astype(int)

    # ---------- B. Card history (past-only) ----------------------------------
    n_prior = g.cumcount()
    F["card_n_prior"] = n_prior
    safe_n = n_prior.replace(0, np.nan)
    df["amt_sq"] = df["amt"] ** 2
    prior_sum = g["amt"].cumsum() - df["amt"]
    prior_sq = g["amt_sq"].cumsum() - df["amt_sq"]
    prior_mean = prior_sum / safe_n
    prior_std = np.sqrt((prior_sq / safe_n - prior_mean ** 2).clip(lower=0))
    prior_median = g["amt"].transform(lambda s: s.expanding().median().shift())
    prior_max = g["amt"].transform(lambda s: s.expanding().max().shift())

    F["amt"] = df["amt"]
    F["amt_log"] = np.log1p(df["amt"])
    F["amt_over_card_median"] = df["amt"] / prior_median
    F["amt_over_card_mean"] = df["amt"] / prior_mean
    F["amt_zscore_card"] = (df["amt"] - prior_mean) / prior_std.replace(0, np.nan)
    F["amt_over_card_max"] = df["amt"] / prior_max
    F["is_new_card_max"] = (df["amt"] > prior_max).astype(float).where(n_prior > 0)
    # amount vs category norm (category medians from the first 70% of the timeline)
    cut = ts.quantile(0.70)
    cat_med = ref["cat_med"] if "cat_med" in ref else df[ts <= cut].groupby("category")["amt"].median()
    F["amt_over_category_median"] = df["amt"] / df["category"].map(cat_med)

    # ---------- C. Velocity / burst structure --------------------------------
    anomalous = (df["amt"] > 3 * prior_median).fillna(False).astype(float)   # label-free "unusual spend"
    night = F["is_night"].astype(float)
    new_cat = (df.groupby(["cc_num", "category"]).cumcount() == 0).astype(float)
    new_mer = (df.groupby(["cc_num", "merchant"]).cumcount() == 0).astype(float)
    cols = {k: np.zeros(len(df)) for k in
            ["cnt_1h", "cnt_6h", "cnt_24h", "sum_amt_24h", "night_cnt_24h", "anom_cnt_6h", "anom_cnt_24h",
             "new_merchant_cnt_24h", "new_category_cnt_24h"]}
    for _, idx in g.indices.items():
        t = df["t"].to_numpy()[idx].astype(float)
        a = df["amt"].to_numpy()[idx]
        ones = np.ones(len(idx))
        cols["cnt_1h"][idx] = window_stats(t, ones, 3600)
        cols["cnt_6h"][idx] = window_stats(t, ones, 6 * 3600)
        cols["cnt_24h"][idx] = window_stats(t, ones, 86400)
        cols["sum_amt_24h"][idx] = window_stats(t, a, 86400)
        cols["night_cnt_24h"][idx] = window_stats(t, night.to_numpy()[idx], 86400)
        cols["anom_cnt_6h"][idx] = window_stats(t, anomalous.to_numpy()[idx], 6 * 3600)
        cols["anom_cnt_24h"][idx] = window_stats(t, anomalous.to_numpy()[idx], 86400)
        cols["new_merchant_cnt_24h"][idx] = window_stats(t, new_mer.to_numpy()[idx], 86400)
        cols["new_category_cnt_24h"][idx] = window_stats(t, new_cat.to_numpy()[idx], 86400)
    for k, v in cols.items():
        F[k] = v
    gap = g["t"].diff()
    F["secs_since_last"] = gap
    F["log_secs_since_last"] = np.log1p(gap)
    elapsed = df["t"] - g["t"].transform("first")
    mean_gap = elapsed / safe_n                              # card's average spacing so far
    F["gap_ratio"] = gap / mean_gap.replace(0, np.nan)       # <1 => faster than this card's norm
    daily_avg = prior_sum / ((elapsed / 86400).clip(lower=1))
    F["spend_24h_vs_daily_avg"] = F["sum_amt_24h"] / daily_avg.replace(0, np.nan)
    F["burst_accel"] = F["cnt_1h"] / (F["cnt_24h"] + 1)
    F["night_share_24h"] = F["night_cnt_24h"] / F["cnt_24h"].replace(0, np.nan)

    # ---------- D. Novelty / familiarity --------------------------------------
    F["is_new_merchant"] = new_mer
    F["is_new_category"] = new_cat
    F["merchant_visits_prior"] = df.groupby(["cc_num", "merchant"]).cumcount()
    F["category_share_prior"] = df.groupby(["cc_num", "category"]).cumcount() / safe_n
    bucket = hour // 4
    df["_bucket"] = bucket
    F["hour_bucket_share_prior"] = df.groupby(["cc_num", "_bucket"]).cumcount() / safe_n   # how typical is this time of day for the card?
    F["night_share_prior_card"] = (g["is_night"].cumsum() - F["is_night"]) / safe_n if "is_night" in df else (
        (night.groupby(df["cc_num"]).cumsum() - night) / safe_n)

    # ---------- E. Geo ----------------------------------------------------------
    dist = haversine(df["lat"], df["long"], df["merch_lat"], df["merch_long"])
    df["dist_km"] = dist
    F["dist_km"] = dist
    d_sum = g["dist_km"].cumsum() - dist
    d_sq = (df["dist_km"] ** 2).groupby(df["cc_num"]).cumsum() - dist ** 2
    d_mean = d_sum / safe_n
    d_std = np.sqrt((d_sq / safe_n - d_mean ** 2).clip(lower=0))
    F["dist_zscore_card"] = (dist - d_mean) / d_std.replace(0, np.nan)
    plat, plon = g["merch_lat"].shift(), g["merch_long"].shift()
    d_prev = haversine(df["merch_lat"], df["merch_long"], plat, plon)
    F["dist_from_prev_merchant"] = d_prev
    F["implied_speed_kmh"] = d_prev / (gap / 3600).clip(lower=1 / 60)   # "impossible travel"
    clat = (g["merch_lat"].cumsum() - df["merch_lat"]) / safe_n
    clon = (g["merch_long"].cumsum() - df["merch_long"]) / safe_n
    F["dist_from_merchant_centroid"] = haversine(df["merch_lat"], df["merch_long"], clat, clon)
    F["age"] = df["age_at_txn"] if "age_at_txn" in df.columns else ((ts - df["dob"]).dt.days / 365.25)
    F["city_pop_log"] = np.log1p(df["city_pop"])

    # ---------- F. Merchant behaviour (label-free, past-only) ---------------------
    # sort by merchant & time for expanding stats, then map back
    order = df.sort_values(["merchant", "t"], kind="stable").index
    m = df.loc[order, ["merchant", "amt"]].copy()
    m["night"] = night.loc[order].values
    m["anom"] = anomalous.loc[order].values
    gm = m.groupby("merchant", sort=False)
    mn = gm.cumcount()
    msafe = mn.replace(0, np.nan)
    m_mean = (gm["amt"].cumsum() - m["amt"]) / msafe
    # smoothed shares (prior of the global rate, weight 20) avoid noise for rarely seen merchants
    gl_night = ref.get("gl_night", night.mean()); gl_anom = ref.get("gl_anom", anomalous.mean()); k = 20
    night_sh = ((gm["night"].cumsum() - m["night"]) + k * gl_night) / (mn + k)
    anom_sh = ((gm["anom"].cumsum() - m["anom"]) + k * gl_anom) / (mn + k)
    mf = pd.DataFrame({"merchant_n_prior": mn, "merchant_mean_amt_prior": m_mean,
                       "merchant_night_share_prior": night_sh, "merchant_anom_share_prior": anom_sh}, index=order)
    mf = mf.loc[df.index]
    F = F.join(mf)
    F["amt_over_merchant_mean"] = df["amt"] / F["merchant_mean_amt_prior"]

    extra = [c for c in ("_src", "trans_num") if c in df.columns]
    out = pd.concat([df[["trans_date_trans_time", "cc_num", "merchant", "category", "gender", "state", "is_fraud"] + extra], F], axis=1)
    out = out.sort_values("trans_date_trans_time", kind="stable").reset_index(drop=True)
    out.attrs["ref"] = {"cat_med": cat_med, "gl_night": gl_night, "gl_anom": gl_anom}
    return out
