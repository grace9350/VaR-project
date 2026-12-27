"""평가 모듈 (실험 명세서 v1.3: 4절, 8절, 11-4절).

사용:
    python evaluate.py              # predictions/*.csv 전부 채점 → results/
    python evaluate.py --selftest   # 11-4절 2번 구현 검증만 실행

산출물 (11-4절 6번):
    results/summary_full.csv     2013-01-01 ~ 2026-11-30, 모델 × τ × 지표
    results/summary_ex2026.csv   2013-01-01 ~ 2025-12-31
    results/dm.csv               DM 검정 (두 기간 버전 × τ × 쌍)
    results/crisis.csv           위기 구간별 위반 횟수, 평균 pinball loss
    results/figures/             위기 구간별 실제 수익률과 VaR 선

'check_predictions.py'에서 실패한 파일은 채점하지 않는다 (7절).
명세서에 없어 단순하게 정한 선택은 results/evaluate_NOTES.md에 적는다.
"""
import contextlib
import io
import os
import sys

import numpy as np
import pandas as pd
from scipy import stats

from wf_utils import TAUS, MODEL_IDS, load_data
import check_predictions

PRED_DIR = "predictions"
OUT_DIR = "results"
FIG_DIR = os.path.join(OUT_DIR, "figures")

VERSIONS = {  # 8절: target_date 기준, 두 버전
    "full": ("2013-01-01", "2026-11-30"),
    "ex2026": ("2013-01-01", "2025-12-31"),
}
CRISES = {  # 8절 위기 구간 (target_date 기준). 평시 = 2013~2026 중 나머지
    "코로나": ("2020-02-01", "2020-06-30"),
    "금리 인상기": ("2022-01-01", "2022-12-31"),
    "2026 중동전쟁 급락": ("2026-03-01", "2026-07-31"),
}
CALM = "평시"
DM_PAIRS = [  # 11-4절 4번 최소 목록. (A, B): DM < 0 이면 A의 손실이 더 작다
    ("LSTM_VIX", "GARCH_T"),
    ("LQR_VIX", "GARCH_T"),
    ("LSTM_VIX", "LQR_VIX"),
    ("LSTM_VIX", "LSTM_OWN"),
    ("LQR_VIX", "LQR_OWN"),
]
ALPHA = 0.05


# ---------------------------------------------------------------- 지표 (4절, 8절)
def pinball_losses(y, q, tau):
    """4절: L_τ(y, q) = max(τ(y − q), (τ − 1)(y − q)), 날짜별 값."""
    u = np.asarray(y, float) - np.asarray(q, float)
    return np.maximum(tau * u, (tau - 1) * u)


def _xlog(n, p):
    """n·ln(p), 0·ln(0) = 0."""
    return n * np.log(p) if n > 0 else 0.0


def kupiec(x, T, tau):
    """8절 Kupiec POF. 반환 (LR, p)."""
    lr = -2 * (_xlog(T - x, 1 - tau) + _xlog(x, tau) - _xlog(T - x, 1 - x / T) - _xlog(x, x / T))
    lr = max(lr, 0.0)
    return lr, float(stats.chi2.sf(lr, 1))


def christoffersen(hits):
    """8절 Christoffersen 독립성: 위반 지표의 1차 마르코프 전이 확률로 LR, χ²(1). 반환 (LR, p)."""
    h = np.asarray(hits, int)
    a, b = h[:-1], h[1:]
    n00 = int(((a == 0) & (b == 0)).sum()); n01 = int(((a == 0) & (b == 1)).sum())
    n10 = int(((a == 1) & (b == 0)).sum()); n11 = int(((a == 1) & (b == 1)).sum())
    n = n00 + n01 + n10 + n11
    pi = (n01 + n11) / n if n else 0.0
    pi01 = n01 / (n00 + n01) if n00 + n01 else 0.0
    pi11 = n11 / (n10 + n11) if n10 + n11 else 0.0
    ll0 = _xlog(n00 + n10, 1 - pi) + _xlog(n01 + n11, pi)
    ll1 = _xlog(n00, 1 - pi01) + _xlog(n01, pi01) + _xlog(n10, 1 - pi11) + _xlog(n11, pi11)
    lr = max(-2 * (ll0 - ll1), 0.0)
    return lr, float(stats.chi2.sf(lr, 1))


def dm_test(loss_a, loss_b):
    """8절 DM: d_t = L_A − L_B, DM = mean(d) / sqrt(LRV/T),
    LRV = Newey-West (Bartlett 가중치), lag = floor(T^(1/3)). 양측 정규 p값. 반환 (DM, p, lag)."""
    d = np.asarray(loss_a, float) - np.asarray(loss_b, float)
    T = len(d)
    lag = int(np.floor(T ** (1 / 3)))
    if np.allclose(d, 0):
        return 0.0, 1.0, lag
    e = d - d.mean()
    lrv = e @ e / T
    for k in range(1, lag + 1):
        lrv += 2 * (1 - k / (lag + 1)) * (e[k:] @ e[:-k]) / T
    dm = d.mean() / np.sqrt(lrv / T)
    return float(dm), float(2 * stats.norm.sf(abs(dm))), lag


# ---------------------------------------------------------------- 데이터
def load_predictions():
    """check_predictions를 통과한 predictions/{model_id}.csv만 읽는다. 반환 (dict, 제외 목록)."""
    data = load_data()
    preds, skipped = {}, []
    for m in MODEL_IDS:
        path = os.path.join(PRED_DIR, f"{m}.csv")
        if not os.path.exists(path):
            skipped.append((m, "파일 없음"))
            continue
        with contextlib.redirect_stdout(io.StringIO()):
            ok = check_predictions.check(m, tune=False, df=data)
        if not ok:
            skipped.append((m, "check_predictions 실패"))
            continue
        p = pd.read_csv(path, parse_dates=["target_date"])
        preds[m] = p
    return preds, skipped


def _cut(p, start, end):
    return p[(p["target_date"] >= start) & (p["target_date"] <= end)]


# ---------------------------------------------------------------- 결과표
def summary_table(preds, start, end):
    rows = []
    for m, p in preds.items():
        for tau in TAUS:
            q = _cut(p[p["tau"] == tau], start, end).sort_values("target_date")
            hits = (q["y"] < q["var"]).values
            T, x = len(q), int(hits.sum())
            lr_uc, p_uc = kupiec(x, T, tau)
            lr_ind, p_ind = christoffersen(hits)
            lr_cc = lr_uc + lr_ind
            p_cc = float(stats.chi2.sf(lr_cc, 2))
            rows.append(dict(model_id=m, tau=tau, start=start, end=end, T=T, violations=x,
                             violation_rate=x / T, kupiec_lr=lr_uc, kupiec_p=p_uc, kupiec_reject=p_uc < ALPHA,
                             ind_lr=lr_ind, ind_p=p_ind, ind_reject=p_ind < ALPHA,
                             cc_lr=lr_cc, cc_p=p_cc, cc_reject=p_cc < ALPHA,
                             pinball=pinball_losses(q["y"], q["var"], tau).mean()))
    return pd.DataFrame(rows)


def dm_table(preds):
    rows = []
    for ver, (start, end) in VERSIONS.items():
        for tau in TAUS:
            for a, b in DM_PAIRS:
                base = dict(version=ver, tau=tau, model_a=a, model_b=b)
                missing = [m for m in (a, b) if m not in preds]
                if missing:
                    rows.append(dict(base, status=f"예측 없음: {', '.join(missing)}"))
                    continue
                qa = _cut(preds[a][preds[a]["tau"] == tau], start, end)[["target_date", "y", "var"]]
                qb = _cut(preds[b][preds[b]["tau"] == tau], start, end)[["target_date", "y", "var"]]
                j = qa.merge(qb, on="target_date", suffixes=("_a", "_b"))
                la = pinball_losses(j["y_a"], j["var_a"], tau)
                lb = pinball_losses(j["y_b"], j["var_b"], tau)
                dm, pval, lag = dm_test(la, lb)
                if pval < ALPHA:
                    verdict = f"{a}가 낫다" if dm < 0 else f"{b}가 낫다"
                else:
                    verdict = "유의한 차이 없음"
                rows.append(dict(base, status="ok", T=len(j), pinball_a=la.mean(), pinball_b=lb.mean(),
                                 mean_d=float((la - lb).mean()), dm=dm, p=pval, nw_lag=lag, verdict=verdict))
    return pd.DataFrame(rows)


def crisis_masks(td):
    start, end = VERSIONS["full"]
    in_eval = (td >= start) & (td <= end)
    masks, any_crisis = {}, np.zeros(len(td), bool)
    for name, (s, e) in CRISES.items():
        m = (td >= s) & (td <= e)
        masks[name] = m
        any_crisis |= m
    masks[CALM] = in_eval & ~any_crisis
    return masks


def crisis_table(preds):
    rows = []
    for m, p in preds.items():
        for tau in TAUS:
            q = p[p["tau"] == tau]
            for name, mask in crisis_masks(q["target_date"]).items():
                s = q[mask.values]
                rows.append(dict(period=name, model_id=m, tau=tau, T=len(s),
                                 violations=int((s["y"] < s["var"]).sum()),
                                 pinball=pinball_losses(s["y"], s["var"], tau).mean()))
    return pd.DataFrame(rows)


def crisis_figures(preds):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    have = {f.name for f in font_manager.fontManager.ttflist}
    plt.rcParams["font.family"] = [f for f in ("AppleGothic", "Malgun Gothic", "NanumGothic") if f in have] + ["DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    os.makedirs(FIG_DIR, exist_ok=True)
    paths = []
    order = [m for m in MODEL_IDS if m in preds]
    for i, (name, (s, e)) in enumerate(CRISES.items(), 1):
        for tau in TAUS:
            fig, ax = plt.subplots(figsize=(11, 4.5))
            y = None
            for m in order:
                q = _cut(preds[m][preds[m]["tau"] == tau], s, e).sort_values("target_date")
                if y is None:
                    y = q[["target_date", "y"]]
                ax.plot(q["target_date"], q["var"], lw=1.2, label=m)
            ax.bar(y["target_date"], y["y"], color="0.75", width=1.0, label="실제 수익률 r(t+1)")
            ax.axhline(0, color="0.4", lw=0.6)
            ax.set_title(f"{name} ({s} ~ {e}), {int(round((1 - tau) * 100))}% VaR (τ={tau})")
            ax.set_ylabel("수익률 (%)")
            ax.legend(ncol=4, fontsize=8, loc="lower left")
            fig.tight_layout()
            path = os.path.join(FIG_DIR, f"crisis{i}_tau{tau}.png")
            fig.savefig(path, dpi=130)
            plt.close(fig)
            paths.append(path)
    return paths


# ---------------------------------------------------------------- 구현 검증 (11-4절 2번)
def selftest():
    ok = True
    for x, lr_exp, p_exp in [(17, 4.09, 0.043), (5, 3.09, 0.079)]:
        lr, p = kupiec(x, 1000, 0.01)
        good = abs(lr - lr_exp) < 0.01 and abs(p - p_exp) < 0.001
        ok &= good
        print(f"  Kupiec T=1000, x={x}: LR {lr:.3f} (기대 ≈ {lr_exp}), p {p:.4f} (기대 ≈ {p_exp}) {'OK' if good else '실패'}")
    rng = np.random.default_rng(0)
    l = rng.random(500)
    dm, p, _ = dm_test(l, l)
    good = dm == 0.0
    ok &= good
    print(f"  같은 예측끼리 DM: {dm} {'OK' if good else '실패'}")
    print("  교육자료 9-4절 S&P 500 재현: 이 폴더에 교육자료 데이터가 없어 실행하지 않음")
    return ok


# ---------------------------------------------------------------- 실행
def main():
    print("구현 검증 (11-4절 2번)")
    if not selftest():
        sys.exit("구현 검증 실패: 채점하지 않음")
    preds, skipped = load_predictions()
    print(f"\n채점 모델: {list(preds)}")
    for m, why in skipped:
        print(f"  제외: {m} ({why})")
    os.makedirs(OUT_DIR, exist_ok=True)
    for ver, (start, end) in VERSIONS.items():
        t = summary_table(preds, start, end)
        t.to_csv(os.path.join(OUT_DIR, f"summary_{ver}.csv"), index=False)
        print(f"\n[{ver}: {start} ~ {end}]")
        print(t[["model_id", "tau", "T", "violations", "violation_rate", "kupiec_p", "ind_p", "cc_p",
                 "pinball"]].round(4).to_string(index=False))
    d = dm_table(preds)
    d.to_csv(os.path.join(OUT_DIR, "dm.csv"), index=False)
    print("\n[DM 검정]")
    print(d.round(4).to_string(index=False))
    c = crisis_table(preds)
    c.to_csv(os.path.join(OUT_DIR, "crisis.csv"), index=False)
    print("\n[위기 구간]")
    print(c.round(4).to_string(index=False))
    for path in crisis_figures(preds):
        print("그림:", path)


if __name__ == "__main__":
    if "--selftest" in sys.argv:
        sys.exit(0 if selftest() else 1)
    main()
