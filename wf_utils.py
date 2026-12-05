"""VaR 프로젝트 공용 유틸 (실험 명세서 v1.3). 직접 수정하지 말고, 바꿔야 하면 명세서를 개정한다."""
import os
import numpy as np
import pandas as pd

SPEC_VERSION = "v1.3"
DATA_END = pd.Timestamp("2026-11-30")
WINDOW = 60
TAUS = (0.05, 0.01)
OWN = ["r", "abs_r", "log_r2", "rv5", "rv22", "rv66", "ret5", "ret22", "gk"]
FEATURE_SETS = {"OWN": OWN, "VIX": OWN + ["vix_log", "vix_chg"]}
TUNE_YEARS = list(range(2008, 2013))
TEST_YEARS = list(range(2013, 2027))
MODEL_IDS = ["HS250", "EWMA94", "GARCH_N", "GARCH_T", "LQR_OWN", "LQR_VIX", "LSTM_OWN", "LSTM_VIX"]
PRED_COLS = ["model_id", "forecast_date", "target_date", "fold", "tau", "var", "y"]


def load_data(path="processed/KOSPI.parquet"):
    df = pd.read_parquet(path)
    df.index = pd.to_datetime(df.index)
    df["target_date"] = pd.to_datetime(df["target_date"])
    return df


def fold_bounds(year):
    """예측 연도 year의 학습 끝(정답 날짜 기준)과 예측 구간."""
    train_end = pd.Timestamp(f"{year - 1}-12-31")
    test_start = pd.Timestamp(f"{year}-01-01")
    test_end = min(pd.Timestamp(f"{year}-12-31"), DATA_END)
    return train_end, test_start, test_end


def pinball(y, q, tau):
    u = np.asarray(y) - np.asarray(q)
    return np.mean(np.maximum(tau * u, (tau - 1) * u))


def get_fold(df, feature_set, year, window=WINDOW):
    """명세서 5절. 반환:
    X_seq_{train,test}: (n, window, k) LSTM 입력 / X_flat_{train,test}: (n, k) 예측일 하루 피처
    y_*: 다음날 수익률(%), forecast_date_*, target_date_*, scaler(mean, std), features
    """
    cols = FEATURE_SETS[feature_set]
    train_end, test_start, test_end = fold_bounds(year)
    rows = df.index <= train_end
    mean = df.loc[rows, cols].mean()
    std = df.loc[rows, cols].std().replace(0, 1.0)
    Z = ((df[cols] - mean) / std).values.astype("float32")
    y_all = df["target"].values.astype("float32")
    td_all = df["target_date"].values

    idx = np.arange(window - 1, len(df))
    X_seq = np.stack([Z[i - window + 1:i + 1] for i in idx])
    ok = ~np.isnan(X_seq).any(axis=(1, 2)) & ~np.isnan(y_all[idx]) & ~pd.isna(td_all[idx])
    td = pd.to_datetime(td_all[idx])
    m_train = ok & (td <= train_end)
    m_test = ok & (td >= test_start) & (td <= test_end)

    out = {"features": cols, "year": year, "scaler": {"mean": mean, "std": std}}
    for part, m in (("train", m_train), ("test", m_test)):
        sel = idx[m]
        out[f"X_seq_{part}"] = X_seq[m]
        out[f"X_flat_{part}"] = Z[sel]
        out[f"y_{part}"] = y_all[sel]
        out[f"forecast_date_{part}"] = df.index[sel]
        out[f"target_date_{part}"] = pd.DatetimeIndex(td_all[sel])
    assert out["target_date_train"].max() <= train_end < out["target_date_test"].min()
    return out


def returns_until(df, date):
    """기준선용: date(예측일)까지의 수익률 r (결측 제외)."""
    return df.loc[:pd.Timestamp(date), "r"].dropna()


def save_predictions(model_id, frame, tune=False, root="."):
    """명세서 7절 형식 검사 후 저장. frame 열: forecast_date, target_date, tau, var, y (fold는 자동)."""
    assert model_id in MODEL_IDS, f"model_id는 {MODEL_IDS} 중 하나"
    f = frame.copy()
    f["model_id"] = model_id
    f["forecast_date"] = pd.to_datetime(f["forecast_date"])
    f["target_date"] = pd.to_datetime(f["target_date"])
    f["fold"] = f["target_date"].dt.year
    assert set(f["tau"].unique()) <= set(TAUS), "tau는 0.05, 0.01만"
    assert not f.duplicated(["target_date", "tau"]).any(), "(target_date, tau) 중복"
    assert (f["target_date"] > f["forecast_date"]).all()
    assert np.isfinite(f["var"]).all() and np.isfinite(f["y"]).all()
    years = TUNE_YEARS if tune else TEST_YEARS
    bad = sorted(set(f["fold"]) - set(years))
    assert not bad, f"허용되지 않은 연도: {bad} (튜닝 연도는 tune=True로 따로 저장)"
    d = os.path.join(root, "predictions_tune" if tune else "predictions")
    os.makedirs(d, exist_ok=True)
    f = f[PRED_COLS].sort_values(["tau", "target_date"])
    f["forecast_date"] = f["forecast_date"].dt.strftime("%Y-%m-%d")
    f["target_date"] = f["target_date"].dt.strftime("%Y-%m-%d")
    path = os.path.join(d, f"{model_id}.csv")
    f.to_csv(path, index=False)
    return path
