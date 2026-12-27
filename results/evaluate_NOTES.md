# evaluate.py 구현 노트 (명세서 v1.3)

## 구현 검증 (11-4절 2번)

| 항목 | 결과 |
| --- | --- |
| Kupiec T=1000, x=17, τ=0.01 | LR 4.091, p 0.0431 (기대 ≈ 4.09, 0.043) |
| Kupiec T=1000, x=5, τ=0.01 | LR 3.094, p 0.0786 (기대 ≈ 3.09, 0.079) |
| 같은 예측끼리 DM | 0 |
| DM 통계량 | 별도 구현(np.correlate로 자기공분산 계산)과 소수 4자리까지 일치 (LSTM_VIX vs GARCH_T, 두 τ) |
| Christoffersen | 손으로 센 전이 횟수로 계산한 LR과 일치 |
| 교육자료 9-4절 S&P 500 재현 | **하지 않음**. 이 레포에 교육자료 데이터가 없음 |

## 명세서에 정해지지 않아 가장 단순한 선택을 한 항목

- 채점 대상: `predictions/`에서 `check_predictions.check()`를 통과한 파일만 쓴다 (7절). 파일이 없는 모델은 건너뛰고, 그 모델이 들어간 DM 쌍은 `status`에 "예측 없음"으로 남긴다.
- Newey-West 가중치: Bartlett (1 − k/(lag+1)), 자기공분산은 T로 나눈다.
- DM 부호: d_t = L_A − L_B. DM < 0 이면 A의 손실이 더 작다. `verdict`는 p < 0.05일 때만 "~가 낫다", 그 외에는 "유의한 차이 없음".
- DM 표본: 두 모델의 같은 `target_date`만 쓴다 (inner join). 현재 모든 모델의 날짜가 같아 T는 3411(전체), 3188(2026 제외).
- 0·ln(0) = 0으로 처리한다. 위반이 0개인 경우에도 Kupiec와 Christoffersen LR을 계산할 수 있게 하기 위해서다. LR이 부동소수 오차로 음수가 되면 0으로 둔다.
- Christoffersen 전이 횟수: 연속한 두 거래일 (t, t+1) 쌍으로 센다 (T−1쌍). 조건부 커버리지 = LR_uc(T일) + LR_ind(T−1쌍), χ²(2).
- 위기 구간 '평시': 2013-01-01 ~ 2026-11-30 중 세 위기 구간을 뺀 날.
- 그림: 위기 구간 3개 × τ 2개 = 6장. 채점한 모델의 VaR 선을 모두 그리고, 실제 수익률은 회색 막대로 그린다.

## 현재 상태 (2026-12-27)

- 채점한 모델: 8개 전부 (HS250, EWMA94, GARCH_N, GARCH_T, LQR_OWN, LQR_VIX, LSTM_OWN, LSTM_VIX)
- LSTM 예측: PR #1의 파일을 그대로 사용 (작성자 환경: Apple Silicon CPU, torch 2.15)
- LQR 예측: PR #3의 노트북 `VaR_2단계_선형분위수회귀_v1.3.ipynb`를 **수정 없이** 위에서부터 실행해 만듦 (nbclient, Intel Mac, Python 3.12.8, scikit-learn 1.9.1, 약 2분 30초). 고른 α는 네 경우 모두 0.001 (`results/tuning_LQR.json`). 예측 4개 파일 모두 `check_predictions` 통과, 분위수 교차 0일
