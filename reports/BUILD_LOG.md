# 작업 기록

이 파일만 읽고 다음 세션이 이어서 할 수 있게 적는다. 시각은 KST.

## 고정 사항

- 저장소: /Users/psyreo/Documents/GitHub/personal/ko-char-throughput (GitHub 원격 없음, 푸시하지 않음)
- 커밋: `git -c user.name=parksungyun0411 -c user.email=154411170+parksungyun0411@users.noreply.github.com commit`, 커밋마다 `gitleaks detect --no-banner --redact` 먼저
- Kaggle 계정 seongyunpark0411, CLI ~/.local/bin/kaggle. 이번 주(10-24 토 기준) 이 프로젝트 몫은 최대 8 GPU 시간. 공동 장부: ~/Library/Mobile Documents/com~apple~CloudDocs/Personal/개발_측정_이어하기/kaggle_gpu_ledger.md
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
| 10-28 13:03 | 본 측정 1: TP=1 3모델 (GPU0 Qwen3-4B, GPU1 kanana-2.1b → Midm) | kct-tp1 v1 (번들 db6addf), 커널 안 마감 2.5시간 | 진행 중 | (끝나면) reports/bench/raw/kct-tp1/ | 12:52 동시 GPU 세션 2개 한도로 11분 대기 | 끝나면 kct-tp2 (A.X → kanana-8b) |
