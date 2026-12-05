# VaR 프로젝트 (KOSPI 1일 VaR)

실험의 유일한 기준은 [`VaR_실험명세서_v1.3.md`](VaR_실험명세서_v1.3.md)다. 작업 전에 맨 위 규칙과 11절의 역할별 작업 지시를 읽는다.

- 데이터 준비 순서: [`실행순서.txt`](실행순서.txt)
- `raw/`, `processed/`, 공용 코드(`wf_utils.py`, `baselines.py`, `tuning.py`, `check_predictions.py`)는 수정하지 않는다. 바꿔야 하면 명세서를 먼저 개정한다.
- 각자 자기 모델 파일만 `predictions/`, `predictions_tune/`에 저장하고, 저장 직후 `python check_predictions.py {model_id}` (튜닝은 `--tune`)로 점검한다.
- 개인 중간 결과는 `work/{이름}/`에 둔다 (git에 올리지 않음).
