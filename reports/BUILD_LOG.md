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
