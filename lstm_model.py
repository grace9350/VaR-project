"""LSTM_VIX / LSTM_OWN (실험 명세서 v1.3: 6-3, 6-4, 6-5, 7, 11-3절)

실행 순서는 LSTM_실행.ipynb를 따른다. 공용 파일(wf_utils.py, tuning.py)은 수정하지 않고 가져다 쓴다.

단계
  0) quick_test        : 설정 1개 × 회차 1개로 동작 확인, 에폭당 시간 측정
  1) run_tuning        : 설정 번호 목록 × 시드 {0,1,2} × 튜닝 회차 2008~2012, 100에폭, 매 에폭 테스트 예측 기록
                         (끝난 (설정, 시드, 회차)는 건너뜀 → 세션이 끊겨도 이어서 실행 가능)
  2) finalize_tuning   : 20개 설정 요약을 모아 설정·에폭 선택 → results/tuning_LSTM.json
  3) save_tune_predictions : 고른 설정·에폭의 튜닝 예측 저장 (LSTM_VIX, LSTM_OWN, tune=True)
  4) run_evaluation    : 평가 회차 2013~2026, 고정 에폭으로 학습 → LSTM_VIX, LSTM_OWN 저장
  5) write_notes       : 명세에 없는 선택을 predictions/LSTM_*_NOTES.md에 기록

중간 결과는 work/{이름}/lstm/ 아래에 저장된다 (README: work/는 git에 올리지 않음).
"""
import glob
import itertools
import json
import os
import random
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

from wf_utils import (load_data, get_fold, save_predictions, pinball,
                      TUNE_YEARS, TEST_YEARS, TAUS, SPEC_VERSION, FEATURE_SETS)
from tuning import tune_score

# ---------------------------------------------------------------- 명세 6-3, 11-3
MAX_EPOCHS = 100
SEEDS = (0, 1, 2)
WITHIN = 0.01          # "1% 이내"
GRID = list(itertools.product([16, 32, 64], [1, 2], [0.1, 0.3], [1e-3, 3e-4], [0, 1e-4], [64, 256]))
CONFIGS = random.Random(2026).sample(GRID, 20)   # 순서: (hidden, layers, dropout, lr, wd, batch)
DEVICE = torch.device("cpu")   # 팀 결정: CPU로 학습 (시드 고정만으로 결과가 똑같이 재현됨). GPU를 쓰려면 L.DEVICE = torch.device("cuda")
RESULT_PATH = os.path.join("results", "tuning_LSTM.json")
EPOCH_TABLE_PATH = os.path.join("results", "tuning_LSTM_epoch_by_year.csv")
LAST_EPOCH_SECONDS = []   # 마지막 train() 호출의 에폭별 소요 시간 (quick_test 시간 추정용)


def config_dict(i):
    h, l, d, lr, wd, b = CONFIGS[i]
    return dict(hidden=h, layers=l, dropout=d, lr=lr, wd=wd, batch=b)


def config_table():
    rows = [dict(id=i, **config_dict(i), n_params=n_params(config_dict(i))) for i in range(len(CONFIGS))]
    return pd.DataFrame(rows).set_index("id")


def device_info():
    """어떤 장치로 돌렸는지 기록용 (팀 결정 ②)."""
    import platform
    info = dict(device=str(DEVICE), torch=torch.__version__, threads=torch.get_num_threads(),
                machine=platform.platform(), processor=platform.processor() or platform.machine())
    if DEVICE.type == "cuda":
        info["gpu"] = torch.cuda.get_device_name(0)
    return info


def set_seed(s):
    """명세 11-3 1번."""
    torch.manual_seed(s)
    np.random.seed(s)
    random.seed(s)


# ---------------------------------------------------------------- 모델 (명세 6-3)
class QuantileLSTM(nn.Module):
    """입력 (배치, 60, k) → LSTM → 마지막 시점 hidden → Linear(H→2) → (q_0.05, q_0.01)."""

    def __init__(self, n_features, hidden, layers, dropout):
        super().__init__()
        self.lstm = nn.LSTM(n_features, hidden, num_layers=layers, batch_first=True,
                            dropout=dropout if layers > 1 else 0.0)
        # L=1이면 LSTM 내부 dropout 대신 출력 전 Dropout 층
        self.drop = nn.Dropout(dropout) if layers == 1 else nn.Identity()
        self.head = nn.Linear(hidden, 2)

    def forward(self, x):
        out, _ = self.lstm(x)
        h = self.drop(out[:, -1, :])
        a, b = self.head(h).unbind(-1)
        q05 = a
        q01 = a - F.softplus(b)            # 교차 방지: 99% VaR가 항상 95% VaR보다 낮음
        return torch.stack([q05, q01], dim=-1)   # 열 순서 = TAUS = (0.05, 0.01)


def n_params(cfg, n_features=len(FEATURE_SETS["VIX"])):
    m = QuantileLSTM(n_features, cfg["hidden"], cfg["layers"], cfg["dropout"])
    return int(sum(p.numel() for p in m.parameters()))


def pinball_loss(y, q):
    """L_0.05(y, q_0.05) + L_0.01(y, q_0.01) 의 배치 평균 (명세 6-3)."""
    loss = 0.0
    for j, tau in enumerate(TAUS):
        u = y - q[:, j]
        loss = loss + torch.maximum(tau * u, (tau - 1) * u).mean()
    return loss


def _predict(model, X):
    model.eval()
    with torch.no_grad():
        return model(X).cpu().numpy()


def train(fold, cfg, seed, epochs, record_test=False, verbose=False):
    """fold = wf_utils.get_fold() 결과. 반환: (에폭별 테스트 예측 (epochs, n, 2) 또는 None, 마지막 테스트 예측 (n, 2))."""
    set_seed(seed)
    Xtr = torch.tensor(fold["X_seq_train"], device=DEVICE)
    ytr = torch.tensor(fold["y_train"], device=DEVICE)
    Xte = torch.tensor(fold["X_seq_test"], device=DEVICE)
    model = QuantileLSTM(Xtr.shape[2], cfg["hidden"], cfg["layers"], cfg["dropout"]).to(DEVICE)
    opt = torch.optim.Adam(model.parameters(), lr=cfg["lr"], weight_decay=cfg["wd"])
    gen = torch.Generator().manual_seed(seed)          # 배치 섞기 순서도 시드로 고정
    n, B = len(Xtr), cfg["batch"]
    history = []
    LAST_EPOCH_SECONDS.clear()
    for ep in range(1, epochs + 1):
        t0 = time.time()
        model.train()
        perm = torch.randperm(n, generator=gen).to(DEVICE)
        tot = 0.0
        for k in range(0, n, B):
            idx = perm[k:k + B]
            opt.zero_grad()
            loss = pinball_loss(ytr[idx], model(Xtr[idx]))
            loss.backward()
            opt.step()
            tot += loss.item() * len(idx)
        if record_test:
            history.append(_predict(model, Xte))
        LAST_EPOCH_SECONDS.append(time.time() - t0)
        if verbose:
            print(f"    에폭 {ep:3d}  학습 손실 {tot / n:.4f}  ({time.time() - t0:.2f}초)")
    final = _predict(model, Xte)
    return (np.stack(history).astype("float32") if record_test else None), final


def _frame(fd, td, y, q):
    """예측 표 (명세 7절 열: forecast_date, target_date, tau, var, y). q: (n, 2), 열 순서 TAUS."""
    parts = [pd.DataFrame({"forecast_date": pd.to_datetime(fd), "target_date": pd.to_datetime(td),
                           "tau": tau, "var": q[:, j].astype(float), "y": np.asarray(y, dtype=float)})
             for j, tau in enumerate(TAUS)]
    return pd.concat(parts, ignore_index=True)


def _save_npz(path, **arrays):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp.npz"
    np.savez_compressed(tmp, **arrays)
    os.replace(tmp, path)                               # 저장 도중 끊겨도 깨진 파일이 남지 않게


def _dates(idx):
    return np.asarray(pd.DatetimeIndex(idx).strftime("%Y-%m-%d")).astype("U10")


# ---------------------------------------------------------------- 0) 동작 확인
def quick_test(config_id=0, year=2008, epochs=5, df=None):
    """설정 1개 × 회차 1개로 몇 에폭만 돌려서 에러 없이 도는지, 시간이 얼마나 걸리는지 본다."""
    from tuning import _garch_yearly
    df = load_data() if df is None else df
    cfg = config_dict(config_id)
    f = get_fold(df, "VIX", year)
    print(f"장치: {DEVICE} | 설정 {config_id}: {cfg} | 파라미터 {n_params(cfg):,}개")
    print(f"회차 {year}: 학습 {f['X_seq_train'].shape}, 테스트 {f['X_seq_test'].shape}")
    hist, final = train(f, cfg, seed=0, epochs=epochs, record_test=True, verbose=True)
    sec = float(np.median(LAST_EPOCH_SECONDS[1:] or LAST_EPOCH_SECONDS))   # 첫 에폭은 준비 시간이 섞여 제외
    g = float(_garch_yearly(0.05).loc[year])
    for e in range(epochs):
        m = pinball(f["y_test"], hist[e][:, 0], 0.05)
        print(f"  에폭 {e + 1}: {year}년 pinball(0.05) {m:.4f} / GARCH_T {g:.4f} = 비율 {m / g:.3f}")
    print(f"마지막 예측: q05 평균 {final[:, 0].mean():.2f}%, q01 평균 {final[:, 1].mean():.2f}%, "
          f"교차 {int((final[:, 1] > final[:, 0]).sum())}건, 음수 비율 {(final < 0).mean():.1%}")
    est = sec * MAX_EPOCHS * len(SEEDS) * len(TUNE_YEARS) / 60
    print(f"에폭당 약 {sec:.2f}초 → 이 설정 하나 튜닝(100에폭 × 시드 3 × 회차 5) 약 {est:.0f}분 (회차가 뒤로 갈수록 조금 더 걸림)")
    return sec


def estimate_tuning_time(epochs=2, year=2010, config_ids=None, df=None):
    """설정마다 2에폭씩만 돌려 에폭당 시간을 재고, 튜닝 전체(100에폭 × 시드 3 × 회차 5) 시간을 추정한다.
    2010년 회차는 튜닝 회차(2008~2012)의 가운데 크기라 평균에 가깝다."""
    df = load_data() if df is None else df
    ids = list(range(len(CONFIGS))) if config_ids is None else list(config_ids)
    f = get_fold(df, "VIX", year)
    print(f"장치: {device_info()}")
    print(f"{year}년 회차 학습 샘플 {len(f['X_seq_train']):,}개로 설정마다 {epochs}에폭씩 측정\n")
    rows = []
    for i in ids:
        train(f, config_dict(i), seed=0, epochs=epochs)
        sec = float(np.median(LAST_EPOCH_SECONDS[1:] or LAST_EPOCH_SECONDS))
        minutes = sec * MAX_EPOCHS * len(SEEDS) * len(TUNE_YEARS) / 60
        rows.append(dict(id=i, **config_dict(i), sec_per_epoch=round(sec, 3), tune_minutes=round(minutes, 1)))
        print(f"  설정 {i:02d}: 에폭당 {sec:.2f}초 → 튜닝 약 {minutes:.0f}분")
    t = pd.DataFrame(rows).set_index("id")
    tot = t["tune_minutes"].sum() / 60
    a = t.loc[[i for i in t.index if i < 10], "tune_minutes"].sum() / 60
    b = t.loc[[i for i in t.index if i >= 10], "tune_minutes"].sum() / 60
    print(f"\n혼자 전부: 약 {tot:.1f}시간 | 나눠서: 0~9 약 {a:.1f}시간, 10~19 약 {b:.1f}시간")
    print("(설정별 요약 계산 시간이 조금 더 붙음. 반나절 = 약 4~5시간 기준으로 판단)")
    return t


# ---------------------------------------------------------------- 1) 튜닝 (명세 6-4, 11-3 3~4번)
def _work(name):
    return os.path.join("work", name, "lstm")


def _tune_path(name, i, s, Y):
    return os.path.join(_work(name), "tune", f"cfg{i:02d}_seed{s}_{Y}.npz")


def run_tuning(config_ids, name, df=None):
    """설정 번호 목록을 튜닝한다. 끝난 (설정, 시드, 회차)는 건너뛴다."""
    df = load_data() if df is None else df
    folds = {}
    for i in config_ids:
        cfg = config_dict(i)
        print(f"\n=== 설정 {i:02d} {cfg} (파라미터 {n_params(cfg):,}개) ===")
        for s in SEEDS:
            for Y in TUNE_YEARS:
                path = _tune_path(name, i, s, Y)
                if os.path.exists(path):
                    print(f"  시드 {s} {Y}: 이미 있음, 건너뜀")
                    continue
                if Y not in folds:
                    folds[Y] = get_fold(df, "VIX", Y)
                f = folds[Y]
                t0 = time.time()
                hist, _ = train(f, cfg, s, MAX_EPOCHS, record_test=True)
                _save_npz(path, preds=hist, y=f["y_test"],
                          forecast_date=_dates(f["forecast_date_test"]),
                          target_date=_dates(f["target_date_test"]))
                print(f"  시드 {s} {Y}: {time.time() - t0:.0f}초")
        summarize_config(i, name)


def pick_epoch(curve):
    """최저점과 1% 이내인 에폭 중 가장 이른 에폭 (에폭 번호는 1부터). 반환: (에폭, 그 에폭 점수, 최저점)."""
    c = np.asarray(curve, dtype=float)
    best = float(np.nanmin(c))
    ok = np.where(c <= best * (1 + WITHIN))[0]
    e = int(ok[0])
    return e + 1, float(c[e]), best


def _load_config_preds(name, i):
    """설정 i의 튜닝 예측: {회차: (시드평균 에폭별 예측 (100, n, 2), 시드별 예측 리스트, y, forecast_date, target_date)}."""
    out = {}
    for Y in TUNE_YEARS:
        per_seed = []
        for s in SEEDS:
            path = _tune_path(name, i, s, Y)
            if not os.path.exists(path):
                raise FileNotFoundError(f"{path} 없음. run_tuning([{i}], ...)을 먼저 끝낼 것")
            z = np.load(path, allow_pickle=False)
            per_seed.append(z["preds"])
            y, fd, td = z["y"], z["forecast_date"], z["target_date"]
        out[Y] = (np.mean(per_seed, axis=0), per_seed, y, fd, td)
    return out


def _score_curve(data, seed=None):
    """에폭별 tune_score(τ=0.05). seed=None이면 시드 평균 예측으로, 숫자면 그 시드 예측으로."""
    curve, by_year = [], []
    for e in range(MAX_EPOCHS):
        frames = []
        for Y, (avg, per_seed, y, fd, td) in data.items():
            q = avg[e] if seed is None else per_seed[seed][e]
            frames.append(pd.DataFrame({"target_date": td, "tau": 0.05, "var": q[:, 0], "y": y}))
        score, table = tune_score(pd.concat(frames, ignore_index=True), tau=0.05)
        curve.append(score)
        by_year.append(table["ratio"].to_dict())
    return curve, by_year


def summarize_config(i, name):
    """설정 i의 점수 곡선과 에폭을 work/{이름}/lstm/summary/cfg{i}.json에 저장."""
    data = _load_config_preds(name, i)
    curve, by_year = _score_curve(data)            # 팀 확정: 세 시드 예측을 평균한 뒤 tune_score (명세 11-3 4번)
    epoch, score_at, best = pick_epoch(curve)
    year_best = {int(Y): int(np.argmin([by_year[e][Y] for e in range(MAX_EPOCHS)])) + 1 for Y in TUNE_YEARS}
    summ = dict(config_id=i, config=config_dict(i), n_params=n_params(config_dict(i)), tuned_by=name,
                best_score=best, epoch=epoch, score_at_epoch=score_at,
                curve=[float(x) for x in curve],
                device=device_info(),
                year_ratio_at_epoch={int(Y): float(by_year[epoch - 1][Y]) for Y in TUNE_YEARS},
                year_best_epoch=year_best)
    path = os.path.join(_work(name), "summary", f"cfg{i:02d}.json")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as fp:
        json.dump(summ, fp, indent=1, ensure_ascii=False)
    print(f"  → 설정 {i:02d}: 최저점 {best:.4f}, 선택 에폭 {epoch} (점수 {score_at:.4f}), 회차별 최적 에폭 {year_best}")
    return summ


# ---------------------------------------------------------------- 2) 설정 선택 (명세 6-4 5~9번)
def finalize_tuning(n_configs=len(CONFIGS)):
    """work/*/lstm/summary/cfg*.json (팀원 몫 포함)을 모아 설정·에폭을 고르고 results/tuning_LSTM.json에 저장."""
    summ = {}
    for p in sorted(glob.glob(os.path.join("work", "*", "lstm", "summary", "cfg*.json"))):
        with open(p) as fp:
            s = json.load(fp)
        summ[s["config_id"]] = s
    missing = sorted(set(range(n_configs)) - set(summ))
    if missing:
        raise ValueError(f"요약이 없는 설정: {missing}. 팀원 몫 summary 폴더를 work/ 아래에 넣을 것")

    table = pd.DataFrame([dict(id=i, **s["config"], n_params=s["n_params"], best_score=s["best_score"],
                               epoch=s["epoch"], score_at_epoch=s["score_at_epoch"], tuned_by=s["tuned_by"])
                          for i, s in summ.items()]).set_index("id").sort_values("best_score")
    top = table["best_score"].min()
    cand = table[table["best_score"] <= top * (1 + WITHIN)]                # 1% 이내면 파라미터 수가 적은 설정
    chosen = int(cand.sort_values(["n_params", "best_score"]).index[0])
    sel = summ[chosen]

    # 회차별 최적 에폭 표 (명세 6-4 8번, 팀 결정: 수치 기준 없이 표를 항상 보고)
    years = [str(Y) for Y in TUNE_YEARS]
    ep_table = pd.DataFrame({i: {Y: s["year_best_epoch"][Y] for Y in years} for i, s in summ.items()}).T
    ep_table.index.name = "config_id"
    ep_table["selected_epoch"] = [summ[i]["epoch"] for i in ep_table.index]
    ep_table = ep_table.sort_index()
    os.makedirs("results", exist_ok=True)
    ep_table.to_csv(EPOCH_TABLE_PATH)
    print(table.round(4).to_string())
    print(f"\n선택: 설정 {chosen} {sel['config']}, 에폭 {sel['epoch']}, 최저점 {sel['best_score']:.4f} "
          f"(1% 이내 후보 {list(cand.index)})")
    print("\n회차별 최적 에폭 (선택한 설정):")
    print("  " + "  ".join(f"{Y}: {sel['year_best_epoch'][Y]}" for Y in years) + f"  → 선택 에폭 {sel['epoch']}")
    print("  학습 데이터가 늘수록(2008→2012) 최적 에폭이 뚜렷하게 줄어드는 추세면 팀에 보고 (명세 6-4 8번)")
    print(f"\n전체 설정의 회차별 최적 에폭 표: {EPOCH_TABLE_PATH}")
    print("사용 장치:", " / ".join(f"{s['tuned_by']}: {s.get('device', {}).get('device', '?')}"
                                  for s in {v["tuned_by"]: v for v in summ.values()}.values()))

    result = dict(spec_version=SPEC_VERSION, created=pd.Timestamp.now().strftime("%Y-%m-%d %H:%M"),
                  selected=dict(config_id=chosen, config=sel["config"], n_params=sel["n_params"],
                                epoch=sel["epoch"], best_score=sel["best_score"],
                                score_at_epoch=sel["score_at_epoch"],
                                year_ratio_at_epoch=sel["year_ratio_at_epoch"]),
                  candidates_within_1pct=[int(x) for x in cand.index],
                  year_best_epoch=sel["year_best_epoch"],
                  year_best_epoch_all={int(i): s["year_best_epoch"] for i, s in summ.items()},
                  devices={s["tuned_by"]: s.get("device") for s in summ.values()},
                  rules=dict(score="tune_score(τ=0.05), 시드 평균 예측 기준 (명세 11-3 4번)",
                             epoch="최저점 × 1.01 이하 중 가장 이른 에폭",
                             config="최저점 × 1.01 이하 중 파라미터 수가 가장 적은 설정 (VIX 묶음 11개 피처 기준)"),
                  configs={int(i): dict(config=s["config"], n_params=s["n_params"], best_score=s["best_score"],
                                        epoch=s["epoch"], score_at_epoch=s["score_at_epoch"],
                                        tuned_by=s["tuned_by"], device=s.get("device"),
                                        curve=s["curve"]) for i, s in summ.items()})
    os.makedirs("results", exist_ok=True)
    with open(RESULT_PATH, "w") as fp:
        json.dump(result, fp, indent=1, ensure_ascii=False)
    print(f"\n저장: {RESULT_PATH}  ← 팀 문서에 기록한 뒤에는 바꾸지 않는다 (명세 6-4 9번)")
    return result


def load_selection():
    if not os.path.exists(RESULT_PATH):
        raise FileNotFoundError(f"{RESULT_PATH} 없음. finalize_tuning()을 먼저 실행할 것")
    with open(RESULT_PATH) as fp:
        sel = json.load(fp)["selected"]
    return sel["config_id"], sel["config"], int(sel["epoch"])


# ---------------------------------------------------------------- 고정 설정·에폭 학습 (튜닝 예측의 OWN, 평가)
def _fixed_path(name, fs, Y, s):
    return os.path.join(_work(name), "fixed", f"{fs}_{Y}_seed{s}.npz")


def run_fixed(feature_set, years, name, df=None):
    """고른 설정·에폭으로 years 각 회차를 시드 {0,1,2}로 학습해 시드 평균 예측 표를 돌려준다. 끝난 것은 건너뜀."""
    df = load_data() if df is None else df
    cid, cfg, epoch = load_selection()
    frames = []
    for Y in years:
        f = None
        per_seed = []
        for s in SEEDS:
            path = _fixed_path(name, feature_set, Y, s)
            if not os.path.exists(path):
                if f is None:
                    f = get_fold(df, feature_set, Y)
                t0 = time.time()
                _, final = train(f, cfg, s, epoch)
                _save_npz(path, q=final, y=f["y_test"], forecast_date=_dates(f["forecast_date_test"]),
                          target_date=_dates(f["target_date_test"]))
                print(f"  {feature_set} {Y} 시드 {s}: {time.time() - t0:.0f}초")
            z = np.load(path, allow_pickle=False)
            per_seed.append(z["q"])
            y, fd, td = z["y"], z["forecast_date"], z["target_date"]
        frames.append(_frame(fd, td, y, np.mean(per_seed, axis=0)))
        print(f"  {feature_set} {Y}: 완료")
    return pd.concat(frames, ignore_index=True)


# ---------------------------------------------------------------- 3) 튜닝 예측 저장 (명세 11-3 6~7번)
def save_tune_predictions(name, df=None):
    df = load_data() if df is None else df
    cid, cfg, epoch = load_selection()
    # LSTM_VIX: 튜닝 때 기록한 고른 에폭의 예측 (시드 평균). 없으면 다시 학습해서 채움
    if any(not os.path.exists(_tune_path(name, cid, s, Y)) for s in SEEDS for Y in TUNE_YEARS):
        print(f"설정 {cid}의 튜닝 예측이 이 폴더에 없어 다시 학습합니다 (팀원이 튜닝한 설정일 때)")
        run_tuning([cid], name, df)
    data = _load_config_preds(name, cid)
    vix = pd.concat([_frame(fd, td, y, avg[epoch - 1]) for Y, (avg, _, y, fd, td) in data.items()],
                    ignore_index=True)
    print("LSTM_VIX 튜닝 예측:", save_predictions("LSTM_VIX", vix, tune=True),
          f"| 점수 {tune_score(vix, tau=0.05)[0]:.4f}")
    # LSTM_OWN: 같은 설정·에폭으로 OWN 묶음 학습
    own = run_fixed("OWN", TUNE_YEARS, name, df)
    print("LSTM_OWN 튜닝 예측:", save_predictions("LSTM_OWN", own, tune=True),
          f"| 점수 {tune_score(own, tau=0.05)[0]:.4f}")


# ---------------------------------------------------------------- 4) 평가 (명세 6-5, 11-3 7번)
def run_evaluation(name, feature_sets=("VIX", "OWN"), df=None):
    df = load_data() if df is None else df
    for fs in feature_sets:
        pred = run_fixed(fs, TEST_YEARS, name, df)
        print(f"LSTM_{fs} 평가 예측:", save_predictions(f"LSTM_{fs}", pred))


# ---------------------------------------------------------------- 5) 명세에 없는 선택 기록 (명세 7절)
NOTES = """# {model_id} 구현 노트 (명세서 {spec})

명세서에 정해지지 않아 가장 단순한 선택을 한 항목:

- 옵티마이저: Adam 기본 betas(0.9, 0.999), 학습률 스케줄 없음, 기울기 클리핑 없음
- 가중치 초기화: PyTorch 기본값 (출력층 편향 포함)
- 배치 구성: 매 에폭 학습 샘플을 섞음(시드로 고정한 torch.Generator), 마지막 배치가 작아도 버리지 않음
- dropout: L=2이면 LSTM 층 사이 dropout만 쓰고 출력 전 Dropout 층은 두지 않음 (L=1이면 출력 전 Dropout 층)
- 예측 시 eval 모드 (dropout 끔)
- "1% 이내": 최저점 × 1.01 이하
- 파라미터 수 비교: VIX 묶음(피처 11개) 기준
- 튜닝 점수: 세 시드 예측을 평균한 뒤 tune_score (명세 11-3 4번, 팀 확정)
- 학습 장치: CPU (팀 결정. 시드 고정만으로 결과가 재현됨). 실제 사용 장치는 results/tuning_LSTM.json의 devices에 기록
- 회차별 최적 에폭 추세(명세 6-4 8번): 수치 기준 없이 표(results/tuning_LSTM_epoch_by_year.csv)로 보고 (팀 결정)
- 연산 정밀도: float32

선택한 설정: 설정 {cid} {cfg}, 에폭 {epoch} (results/tuning_LSTM.json)
"""


def write_notes():
    cid, cfg, epoch = load_selection()
    for mid in ("LSTM_VIX", "LSTM_OWN"):
        path = os.path.join("predictions", f"{mid}_NOTES.md")
        os.makedirs("predictions", exist_ok=True)
        with open(path, "w") as fp:
            fp.write(NOTES.format(model_id=mid, spec=SPEC_VERSION, cid=cid, cfg=cfg, epoch=epoch))
        print("저장:", path)
