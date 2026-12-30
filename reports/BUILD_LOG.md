# 작업 기록

무엇을 언제 돌렸고 결과가 어땠는지 적는다. 시각은 KST.

GPU 단계는 Kaggle T4 두 장에서 돌렸다. 커널이 받는 묶음은 비공개 데이터셋 seongyunpark0411/ko-char-throughput-bundle(git HEAD 코드 + KLUE 지문·민원 질의응답으로 만든 프롬프트 풀)이고, 측정이 끝나면 지운다.

## 진행

| 날짜 | 단계 | 커널 | GPU 시간 | 결과 파일 | 막힌 점 | 다음 |
|---|---|---|---:|---|---|---|
| 10-28 | 저장소·텍스트·토크나이저 측정 (로컬) | - | 0 | reports/tokens/tokens_per_1000.json, profile_tokens.json | 다산콜센터 FAQ는 인증키 필요 → 국민권익위 민원 질의응답으로 대체 | 점검 커널 |
| 10-28 12:31 | 점검 커널 v1 | kct-smoke v1 | 0 (즉시 종료) | - | 템플릿 머리 주석의 자리표시자가 계획으로 치환돼 파이썬 문법 오류 | 템플릿 수정(d60c835), 렌더링 테스트 추가 |
| 10-28 12:33 | 점검 커널 v2 (kanana-2.1b 단독 c=1·16 반복 1, A.X TP=2 rag·summary c=1·4) | kct-smoke v2 (번들 599e121) | 0.3 (벽시계 16분) | reports/bench/raw/kct-smoke/, reports/bench/logs/kct-smoke/ | 없음. T4 전력 한도 70W에서 SM 클럭 약 1,245MHz로 내려감(dmon). 요약형 c=16 TTFT p95 152초 | 본 측정 요청 수 그대로, 예열 강화, 출력 표본 저장(db6addf) |
| 10-28 13:03 | 본 측정 1: TP=1 3모델 (GPU0 Qwen3-4B, GPU1 kanana-2.1b → Midm) | kct-tp1 v1 (번들 db6addf), 커널 안 마감 2.5시간 | 12.0 (측정은 2.4, 11-12 확인) | reports/bench/raw/kct-tp1/, reports/bench/logs/kct-tp1/ | 12:52 동시 GPU 세션 2개 한도로 11분 대기. 측정은 15:28 에 끝났는데 계획의 인자 없는 `wait` 가 백그라운드 dmon 까지 기다려 10-29 01:03 (시작 12시간 뒤) 까지 GPU 를 잡음. 이 프로젝트에 잡은 주 8h 를 넘김 (합 12.3h) | 11-12 행 |
| 11-12 09:14 | kct-tp1 결과 받기·집계 (로컬) | kct-tp1 v1 출력 내려받기만 | 0 | 원본 kaggle/out/kct-tp1-v1-canceled/ (커밋 안 함) → reports/bench/raw/kct-tp1/, reports/bench/logs/kct-tp1/, reports/bench/summary.json, reports/RESULTS.md | 상태는 CANCEL_ACKNOWLEDGED 지만 3모델 모두 45점, 요청 1,752건씩, 오류 0, 건너뜀 0 으로 끝나 있었음. 그래서 재실행 안 함. Midm 은 반복 3(15점)만 Qwen 이 끝난 뒤 혼자 돎 (docs/kaggle_t4.md). README 에 측정 설계·모델·데이터·실행 방법을 씀 (f389c22) | 끝나지 않는 커널 → 인자 없는 wait 금지, 커널 전체를 마감 + 30분에서 timeout (6f3384d). 다음은 kct-tp2 (A.X → kanana-8b), 커널 안 마감 4.5시간 |
| 11-12 10:13 | kct-tp2 준비 | 올리지 않음. 데이터셋의 묶음은 25249d9 | 0 | - | 없음 | kct-tp2 예상 3h: 설치 4분, A.X 약 0.8h, kanana-8b 약 2h. 점검 커널에서 A.X 의 벽시계가 같은 점 Qwen3-4B 의 0.25~0.41배였다. 결과는 reports/bench/raw·logs/kct-tp2/ 에 두고 configs/runs.yaml 에 더한 뒤 `make analyze report` |
| 12-29 | README 결과·한계 정리 (로컬) | - | 0 | README.md | kct-tp2 는 아직 돌리지 않음. 출력 표본 144개(40자 이상) 가운데 50개가 KLUE 지문을 40자 넘게 옮긴 것을 확인해 README 라이선스 절에 출처와 CC BY-SA 4.0 을 적음. 민원 자료에서 옮긴 것은 0건 | kct-tp2: 묶음을 새 버전으로 올린 뒤 `make kaggle-push SLUG=kct-tp2 HOURS=3.5` (예상 3h, 커널 전체 상한 4h). 결과를 받으면 configs/runs.yaml 에 더하고 `make analyze report`, README 표의 '재지 않음' 두 줄을 채움 |
| 12-29 16:31 | 본 측정 2: TP=2 2모델 (A.X-4.0-Light → kanana-1.5-8b) | kct-tp2 v1 (번들 e00ef75), 커널 안 마감 3.5시간, 17:33 시작 | 1.4 (ALL_DONE 5,069초) | reports/bench/raw/kct-tp2/, reports/bench/logs/kct-tp2/ | 없음. 두 모델 모두 45점, 요청 1,752건씩, 오류 0, 건너뜀 0 | 결과 받기 |
| 12-30 | kct-tp2 결과 받기·집계 (로컬) | - | 0 | configs/runs.yaml, reports/bench/summary.json, reports/RESULTS.md, README.md | kanana-1.5-8b 는 답을 일찍 끝내 관측 글자/토큰이 기준보다 작음 (분류형 0.55, RAG형 0.89, 기준 1.65). README 한계에 적음. KLUE 지문을 40자 넘게 옮긴 출력 표본은 239개 중 60개 | 계획한 5모델 측정 끝. 비공개 데이터셋 정리 |
| 12-30 | 환산값과 관측값 구분 (로컬, 재측정 없음) | - | 0 | src/kochar/analyze.py, src/kochar/report.py, reports/bench/summary.json, reports/RESULTS.md, README.md, docs/method.md | 요약의 글자/s 배율이 실측처럼 읽혀 환산값임을 밝히고, 원자료의 생성 글자 수로 낸 관측 배율을 더함 (RAG형 동시성 4·16·64 Midm / Qwen3-4B: 환산 1.48~1.51배, 관측 1.10~1.17배). p95 가 최댓값인 점과 수용량의 부하 방식도 적음 | 없음 |
