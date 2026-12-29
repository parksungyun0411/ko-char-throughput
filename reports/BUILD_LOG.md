# 작업 기록

이 파일만 읽고 다음 세션이 이어서 할 수 있게 적는다. 시각은 KST.

## 고정 사항

- 저장소: GitHub parksungyun0411/ko-char-throughput (2026-12-29 기준 비공개)
- 커밋: `git -c user.name=parksungyun0411 -c user.email=154411170+parksungyun0411@users.noreply.github.com commit`, 커밋마다 `gitleaks detect --no-banner --redact` 먼저
- Kaggle 계정 seongyunpark0411, CLI ~/.local/bin/kaggle. 이번 주(10-24 토 기준) 이 프로젝트 몫은 최대 8 GPU 시간. 공동 장부: kaggle_gpu_ledger.md (저장소 밖)
- 만든 Kaggle 데이터셋(나중에 지울 것): 아래 표

| Kaggle 데이터셋 | 공개 | 내용 | 상태 |
|---|---|---|---|
| seongyunpark0411/ko-char-throughput-bundle | 비공개 | git HEAD 코드 + 프롬프트 풀(KLUE 지문·민원 질의응답에서 만든 글) | 사용 중. 측정이 끝나면 `yes \| kaggle datasets delete seongyunpark0411/ko-char-throughput-bundle` |

## 진행

| 날짜 | 단계 | 커널 | GPU 시간 | 결과 파일 | 막힌 점 | 다음 |
|---|---|---|---:|---|---|---|
| 10-28 | 저장소·텍스트·토크나이저 측정 (로컬) | - | 0 | reports/tokens/tokens_per_1000.json, profile_tokens.json | 다산콜센터 FAQ는 인증키 필요 → 국민권익위 민원 질의응답으로 대체 | 점검 커널 |
| 10-28 12:31 | 점검 커널 v1 | kct-smoke v1 | 0 (즉시 종료) | - | 템플릿 머리 주석의 자리표시자가 계획으로 치환돼 파이썬 문법 오류 | 템플릿 수정(d60c835), 렌더링 테스트 추가 |
| 10-28 12:33 | 점검 커널 v2 (kanana-2.1b 단독 c=1·16 반복 1, A.X TP=2 rag·summary c=1·4) | kct-smoke v2 (번들 599e121) | 0.3 (벽시계 16분) | reports/bench/raw/kct-smoke/, reports/bench/logs/kct-smoke/ | 없음. T4 전력 한도 70W에서 SM 클럭 약 1,245MHz로 내려감(dmon). 요약형 c=16 TTFT p95 152초 | 본 측정 요청 수 그대로, 예열 강화, 출력 표본 저장(db6addf) |
| 10-28 13:03 | 본 측정 1: TP=1 3모델 (GPU0 Qwen3-4B, GPU1 kanana-2.1b → Midm) | kct-tp1 v1 (번들 db6addf), 커널 안 마감 2.5시간 | 12.0 (측정은 2.4, 11-12 확인) | reports/bench/raw/kct-tp1/, reports/bench/logs/kct-tp1/ | 12:52 동시 GPU 세션 2개 한도로 11분 대기. 측정은 15:28 에 끝났는데 계획의 인자 없는 `wait` 가 백그라운드 dmon 까지 기다려 10-29 01:03 (시작 12시간 뒤) 까지 GPU 를 잡음. 이 주 몫 8h 를 넘김 (합 12.3h) | 11-12 행 |
| 11-12 09:14 | kct-tp1 결과 받기·집계 (로컬) | kct-tp1 v1 출력 내려받기만 | 0 | 원본 kaggle/out/kct-tp1-v1-canceled/ (커밋 안 함) → reports/bench/raw/kct-tp1/, reports/bench/logs/kct-tp1/, reports/bench/summary.json, reports/RESULTS.md | 상태는 CANCEL_ACKNOWLEDGED 지만 3모델 모두 45점, 요청 1,752건씩, 오류 0, 건너뜀 0 으로 끝나 있었음. 그래서 재실행 안 함. Midm 은 반복 3(15점)만 Qwen 이 끝난 뒤 혼자 돎 (docs/kaggle_t4.md). README.md 미커밋 수정 (10-28 13:44 소개 초안: 측정 설계·모델·데이터·실행 방법, 결과는 '측정 중') 은 설정·코드와 대조해 맞아서 그대로 커밋 (f389c22) | 끝나지 않는 커널 → 인자 없는 wait 금지, 커널 전체를 마감 + 30분에서 timeout (6f3384d) | kct-tp2 (A.X → kanana-8b), 커널 안 마감 4.5시간 |
| 11-12 10:13 | 중단 | 소유자 지시로 멈춤. kct-tp2 는 올리지 않음. 이 프로젝트에서 돌고 있는 커널 없음. 비공개 데이터셋 ko-char-throughput-bundle 에는 묶음 25249d9 가 올라가 있음 (ready). 공동 장부 kct-tp1 줄은 실제 12.0h·취소로 고침 | 없음 | 0 (이번 주 몫 8h 중 0h) | - | 없음 | 다음 세션: (1) 이 기록 커밋으로 HEAD 가 바뀌었으므로 `scripts/kaggle_bundle.sh version` 으로 묶음을 다시 올림 (코드는 25249d9 와 같음). (2) 공동 장부에 줄을 먼저 쓰고 `make kaggle-push SLUG=kct-tp2 HOURS=4.5` (커널 전체 상한 5h). 예상 3h 의 근거: 설치 4분, A.X 약 0.8h, kanana-8b 약 2h. 점검 커널에서 A.X 의 벽시계가 같은 점 Qwen3-4B 의 0.25~0.41배였다. (3) 끝나면 새 빈 폴더로 받음: `kaggle kernels output seongyunpark0411/kct-tp2 -p kaggle/out/kct-tp2-v1`. 받은 것은 reports/bench/raw·logs/kct-tp2/ 로 옮기고 configs/runs.yaml 에 더한 뒤 `make analyze report`. (4) 측정이 끝나면 비공개 데이터셋을 지움 |
| 12-29 | README 결과·한계 정리 (로컬) | - | 0 | README.md | kct-tp2 는 아직 올리지 않음(묶음 올리기와 실행은 소유자 승인 뒤). 출력 표본 144개(40자 이상) 가운데 50개가 KLUE 지문을 40자 넘게 옮긴 것을 확인해 README 라이선스 절에 출처와 CC BY-SA 4.0 을 적음. 민원 자료에서 옮긴 것은 0건 | kct-tp2: 묶음을 새 버전으로 올리고 공동 장부에 줄을 쓴 뒤 `make kaggle-push SLUG=kct-tp2 HOURS=3.5` (예상 3h, 커널 전체 상한 4h). 결과를 받으면 configs/runs.yaml 에 더하고 `make analyze report`, README 표의 '재지 않음' 두 줄을 채움 |
