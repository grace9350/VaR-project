"""기준선 참조 구현 (실험 명세서 v1.0, 6-1절). 명세와 다르게 고치지 말 것.

사용:
    python baselines.py            # 4개 기준선 전부, 2008~2026 예측 저장
    python baselines.py GARCH_T    # 하나만
"""
import sys
import warnings
import numpy as np
import pandas as pd
from scipy import stats
from wf_utils import load_data, save_predictions, TAUS, TUNE_YEARS, TEST_YEARS

warnings.filterwarnings("ignore")
YEARS = TUNE_YEARS + TEST_YEARS
GARCH_WINDOW = 1000
HS_WINDOW = 250
EWMA_LAMBDA = 0.94


def forecast_rows(df, years=YEARS):
    """예측할 행: target_date가 years에 속하고 정답이 있는 날."""
    m = df["target_date"].dt.year.isin(years) & df["target"].notna()
    return df.loc[m]


def _frame(rows, var_by_tau):
    parts = [pd.DataFrame({"forecast_date": rows.index, "target_date": rows["target_date"].values,
                           "tau": tau, "var": var_by_tau[tau], "y": rows["target"].values}) for tau in TAUS]
    return pd.concat(parts, ignore_index=True)


def hs250(df):
    r = df["r"]
    rows = forecast_rows(df)
    out = {tau: [] for tau in TAUS}
    for t in rows.index:
        w = r.loc[:t].dropna().iloc[-HS_WINDOW:]
        for tau in TAUS:
            out[tau].append(np.percentile(w.values, 100 * tau))
    return _frame(rows, out)


def ewma94(df):
    r = df["r"].dropna()
    s2 = pd.Series(np.nan, index=r.index)              # s2[t] = 예측일 t에 계산한 σ²_{t+1}
    var = r.iloc[:HS_WINDOW].var()                      # 초기값: 처음 250개 표본분산 (σ²_251)
    for i in range(HS_WINDOW, len(r)):
        var = EWMA_LAMBDA * var + (1 - EWMA_LAMBDA) * r.iloc[i] ** 2
        s2.iloc[i] = var
    rows = forecast_rows(df)
    sig = np.sqrt(s2.reindex(rows.index).values)
    return _frame(rows, {tau: sig * stats.norm.ppf(tau) for tau in TAUS})


def garch(df, dist):
    from arch import arch_model
    r = df["r"].dropna()
    rows = forecast_rows(df)
    weeks = pd.Series(rows.index, index=rows.index).dt.to_period("W")
    out = {tau: np.full(len(rows), np.nan) for tau in TAUS}
    pos = {d: i for i, d in enumerate(rows.index)}
    for _, days in pd.Series(rows.index, index=rows.index).groupby(weeks):
        first = days.iloc[0]
        est = r.loc[:first].iloc[:-1].iloc[-GARCH_WINDOW:]          # 직전 거래일까지 최근 1,000개
        am = arch_model(est, mean="Constant", vol="GARCH", p=1, q=1, dist=dist, rescale=False)
        params = am.fit(disp="off", show_warning=False).params
        mu = params["mu"]
        for t in days:
            win = r.loc[:t].iloc[-GARCH_WINDOW:]                     # 그날까지의 r로 σ 갱신 (파라미터 고정)
            fixed = arch_model(win, mean="Constant", vol="GARCH", p=1, q=1, dist=dist, rescale=False).fix(params)
            sigma = float(np.sqrt(fixed.forecast(horizon=1, reindex=False).variance.iloc[-1, 0]))
            for tau in TAUS:
                if dist == "t":
                    nu = params["nu"]
                    z = stats.t.ppf(tau, nu) * np.sqrt((nu - 2) / nu)   # 표준화 t 분위수
                else:
                    z = stats.norm.ppf(tau)
                out[tau][pos[t]] = mu + sigma * z
    return _frame(rows, out)


MODELS = {"HS250": hs250, "EWMA94": ewma94,
          "GARCH_N": lambda d: garch(d, "normal"), "GARCH_T": lambda d: garch(d, "t")}


def run(model_id, df=None):
    df = load_data() if df is None else df
    pred = MODELS[model_id](df)
    yr = pd.to_datetime(pred["target_date"]).dt.year
    p1 = save_predictions(model_id, pred[yr.isin(TUNE_YEARS)], tune=True)
    p2 = save_predictions(model_id, pred[yr.isin(TEST_YEARS)])
    print(f"{model_id}: {p1}, {p2}")
    return pred


if __name__ == "__main__":
    targets = sys.argv[1:] or list(MODELS)
    data = load_data()
    for m in targets:
        run(m, data)
