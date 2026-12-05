"""튜닝 점수 (실험 명세서 6-4절). LQR과 LSTM이 같은 함수를 쓴다. 수정하지 말 것.

점수 = 튜닝 연도(2008~2012)별 [모델 평균 pinball loss / 같은 해 GARCH_T 평균 pinball loss]의 평균. 작을수록 좋다.

사용 예:
    from tuning import tune_score
    score, by_year = tune_score(pred, tau=0.05)
    # pred: DataFrame, 열 target_date, tau, var, y  (튜닝 연도 예측. 여러 tau가 섞여 있어도 됨)
"""
import os
import numpy as np
import pandas as pd
from wf_utils import pinball, TUNE_YEARS

_GARCH_CACHE = {}


def _garch_yearly(tau, root="."):
    key = (tau, root)
    if key not in _GARCH_CACHE:
        path = os.path.join(root, "predictions_tune", "GARCH_T.csv")
        if not os.path.exists(path):
            raise FileNotFoundError(f"{path} 없음. 먼저 baselines.py로 GARCH_T 튜닝 예측을 만들 것")
        g = pd.read_csv(path, parse_dates=["target_date"])
        g = g[g["tau"] == tau]
        _GARCH_CACHE[key] = g.groupby(g["target_date"].dt.year).apply(lambda d: pinball(d["y"], d["var"], tau))
    return _GARCH_CACHE[key]


def tune_score(pred, tau=0.05, root="."):
    """반환: (점수, 연도별 표). 튜닝 연도 중 하나라도 예측이 없으면 오류."""
    p = pred.copy()
    p["target_date"] = pd.to_datetime(p["target_date"])
    if "tau" in p:
        p = p[p["tau"] == tau]
    years = p["target_date"].dt.year
    missing = sorted(set(TUNE_YEARS) - set(years))
    if missing:
        raise ValueError(f"튜닝 연도 예측 누락: {missing}")
    model = p.groupby(years).apply(lambda d: pinball(d["y"], d["var"], tau))
    garch = _garch_yearly(tau, root)
    table = pd.DataFrame({"model": model, "garch_t": garch}).loc[TUNE_YEARS]
    table["ratio"] = table["model"] / table["garch_t"]
    return float(table["ratio"].mean()), table
