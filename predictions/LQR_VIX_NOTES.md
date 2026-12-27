# LQR_VIX 구현 메모 (명세서 v1.3)

- 모델: sklearn QuantileRegressor(quantile=τ, alpha=α, solver="highs"), 절편 포함, τ별 따로 학습.
- 선택한 α: τ=0.05 → 0.001, τ=0.01 → 0.001 (results/tuning_LQR.json).
- 동점 규칙: 최저 점수의 1% 이내이면 동점으로 보고 가장 큰 α (11-2절의 "1% 이내 동점이면 큰 α"를 위와 같이 해석).
- 명세서에 없어 sklearn 기본값을 쓴 것: tol 등 solver 세부값, 입력을 float64로 변환.
- 두 τ를 따로 적합하므로 분위수 교차 방지 장치는 없다(LSTM과 다름). 교차는 저장 후 집계만 하고 보정하지 않았다.
- 입력은 wf_utils.get_fold()의 X_flat (회차별 학습 구간 통계로 정규화), 학습 샘플은 target_date <= (Y-1)-12-31.
