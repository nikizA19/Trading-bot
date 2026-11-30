"""Learn which setups to take. Walk-forward only: every score comes from a model
trained on setups that had fully finished before the scored period began."""
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

FEATURES = ["side", "tf", "minutes_from_open", "weekday", "risk_atr", "rr", "sweep_depth_atr",
            "n_swept", "swept_pd", "swept_asia", "swept_london", "swept_equal", "minutes_to_bos",
            "displacement_atr", "zone_fvg", "zone_atr", "atr_regime", "prev_day_dir",
            "pos_in_prev_range", "day_move_atr"]


def model():
    # Deliberately simple and strongly regularised: a few hundred trades cannot support more.
    return make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=1000))


def walk_forward(trades: pd.DataFrame, cfg: dict, features=FEATURES) -> pd.DataFrame:
    """Adds p_win and take columns to filled trades. Unscored rows have NaN."""
    m = cfg["ml"]
    f = trades[trades["filled"]].sort_values("fill_time").copy()
    f["p_win"], f["thr"] = np.nan, np.nan
    start = f["fill_time"].iloc[0].normalize()
    edges = pd.date_range(start, f["fill_time"].iloc[-1] + pd.offsets.MonthBegin(1),
                          freq=f"{m['retrain_months']}MS", tz=start.tz)
    for lo, hi in zip(edges[:-1], edges[1:]):
        train = f[f["exit_time"] < lo]
        if m.get("train_years"):  # learn only from the recent market
            train = train[train["fill_time"] >= lo - pd.DateOffset(years=m["train_years"])]
        test = (f["fill_time"] >= lo) & (f["fill_time"] < hi)
        if len(train) < m["min_train_setups"] or not test.any():
            continue
        y = (train["R"] > 0).astype(int)
        clf = model().fit(train[features], y)
        f.loc[test, "p_win"] = clf.predict_proba(f.loc[test, features])[:, 1]
        f.loc[test, "thr"] = y.mean() if m["threshold"] == "auto" else float(m["threshold"])
    f["take"] = f["p_win"] >= f["thr"]
    return f


ORB_FEATURES = ["side", "or_vs_avg", "body_share", "gap_atr", "or_atr", "weekday"]
