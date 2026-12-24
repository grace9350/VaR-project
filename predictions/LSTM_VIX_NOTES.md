# LSTM_VIX 구현 노트 (명세서 v1.3)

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

선택한 설정: 설정 1 {'hidden': 32, 'layers': 1, 'dropout': 0.3, 'lr': 0.001, 'wd': 0, 'batch': 64}, 에폭 14 (results/tuning_LSTM.json)
