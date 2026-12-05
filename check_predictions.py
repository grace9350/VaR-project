"""예측 파일 점검 (실험 명세서 v1.0, 7절 형식). 정식 평가가 아니라 '파일이 맞게 만들어졌나' 확인용.

사용:
    python check_predictions.py LSTM_VIX          # predictions/LSTM_VIX.csv
    python check_predictions.py GARCH_T --tune    # predictions_tune/GARCH_T.csv
    python check_predictions.py --all             # predictions/ 안의 모든 파일
결과: 항목마다 OK / 주의 / 실패. '실패'가 하나라도 있으면 그 파일은 평가에 쓰지 않는다.
"""
import os
import sys
import numpy as np
import pandas as pd
from scipy import stats
from wf_utils import load_data, PRED_COLS, TAUS, TUNE_YEARS, TEST_YEARS, MODEL_IDS


def _kupiec_p(x, n, p):
    ph = x / n
    ll0 = (n - x) * np.log(1 - p) + x * np.log(p)
    ll1 = ((n - x) * np.log(1 - ph) if x < n else 0) + (x * np.log(ph) if x > 0 else 0)
    return float(stats.chi2.sf(-2 * (ll0 - ll1), 1))


def check(model_id, tune=False, df=None, root="."):
    path = os.path.join(root, "predictions_tune" if tune else "predictions", f"{model_id}.csv")
    res = []
    add = lambda name, level, msg: res.append((name, level, msg))
    if not os.path.exists(path):
        add("파일", "실패", f"{path} 없음")
        return _report(model_id, path, res)
    p = pd.read_csv(path, parse_dates=["forecast_date", "target_date"])

    add("열", "OK" if list(p.columns) == PRED_COLS else "실패", f"{list(p.columns)}")
    add("model_id", "OK" if (p["model_id"] == model_id).all() and model_id in MODEL_IDS else "실패",
        ", ".join(map(str, p["model_id"].unique())))
    add("tau", "OK" if set(p["tau"]) == set(TAUS) else "실패", f"{sorted(p['tau'].unique())}")

    # 기대한 날짜를 모두 채웠나 (정답이 있는 모든 target_date)
    df = load_data() if df is None else df
    years = TUNE_YEARS if tune else TEST_YEARS
    expected = set(df.loc[df["target_date"].dt.year.isin(years) & df["target"].notna(), "target_date"])
    for tau in TAUS:
        got = set(p.loc[p["tau"] == tau, "target_date"])
        miss, extra = expected - got, got - expected
        lvl = "OK" if not miss and not extra else ("주의" if len(miss) <= 0.01 * len(expected) and not extra else "실패")
        add(f"날짜 범위 τ={tau}", lvl, f"기대 {len(expected):,} / 있음 {len(got):,} / 누락 {len(miss)} / 초과 {len(extra)}")

    # 정답 y가 데이터와 같은가 (단위·날짜 밀림 검출)
    truth = df.dropna(subset=["target_date"]).set_index("target_date")["target"]
    diff = (p["y"].values - truth.reindex(p["target_date"]).values)
    add("y 일치", "OK" if np.nanmax(np.abs(diff)) < 1e-4 else "실패", f"최대 차이 {np.nanmax(np.abs(diff)):.2e}")

    # VaR 부호·교차
    add("VaR 음수", "OK" if (p["var"] < 0).mean() > 0.99 else "실패", f"음수 비율 {(p['var'] < 0).mean():.1%}")
    w = p.pivot_table(index="target_date", columns="tau", values="var")
    if set(TAUS) <= set(w.columns):
        cross = int((w[0.01] > w[0.05]).sum())
        add("교차 (99% > 95%)", "OK" if cross == 0 else "주의", f"{cross}일")

    # 위반율이 상식 범위인가
    for tau in TAUS:
        q = p[p["tau"] == tau]
        x, n = int((q["y"] < q["var"]).sum()), len(q)
        rate = x / n if n else np.nan
        lvl = "OK" if 0.3 * tau <= rate <= 3 * tau else "실패"
        add(f"위반율 τ={tau}", lvl, f"{x}/{n} = {rate:.2%} (Kupiec p={_kupiec_p(x, n, tau):.3f})")

    by_year = (p.assign(hit=p["y"] < p["var"]).groupby(["fold", "tau"])["hit"].agg(["sum", "count"])
                 .unstack("tau"))
    return _report(model_id, path, res, by_year)


def _report(model_id, path, res, by_year=None):
    print(f"\n===== {model_id} ({path}) =====")
    for name, lvl, msg in res:
        print(f"  [{lvl:2s}] {name}: {msg}")
    if by_year is not None:
        print("  연도별 위반 횟수 / 일수:")
        print("  " + by_year.to_string().replace("\n", "\n  "))
    failed = any(l == "실패" for _, l, _ in res)
    print(f"  → {'실패: 평가에 쓰지 말 것' if failed else '통과'}")
    return not failed


if __name__ == "__main__":
    args = sys.argv[1:]
    tune = "--tune" in args
    if "--all" in args:
        d = "predictions_tune" if tune else "predictions"
        ids = [f[:-4] for f in sorted(os.listdir(d)) if f.endswith(".csv")]
    else:
        ids = [a for a in args if not a.startswith("--")]
    data = load_data()
    ok = [check(m, tune, data) for m in ids]
    sys.exit(0 if all(ok) else 1)
