# 단계별 실행. 로컬 단계는 토크나이저 파일만 받는다(가중치 없음). GPU 단계는 Kaggle 커널로 돈다.
SHELL := /bin/bash
.DEFAULT_GOAL := help

PY    ?= .venv/bin/python
SLUG  ?= kct-smoke
HOURS ?= 0.75

.PHONY: help setup-dev test lint data tokenizers tokens prompts budget kaggle-bundle kaggle-push analyze report

help:
	@grep -E '^[a-z-]+:.*## ' $(MAKEFILE_LIST) | awk -F':.*## ' '{printf "  %-14s %s\n", $$1, $$2}'

# ── 로컬 ────────────────────────────────────────────────
setup-dev: ## 로컬 환경 (.venv, Python 3.12, uv.lock 고정)
	uv sync --python 3.12 --extra tok --extra dev

test: ## pytest (가짜 스트리밍 서버로 부하 측정기까지 확인)
	$(PY) -m pytest -q

lint: ## ruff
	$(PY) -m ruff check .
	$(PY) -m ruff format --check .

# ── ① 텍스트·토크나이저 (GPU 불필요) ─────────────────────
data: ## 텍스트 3종 → data/texts/*.jsonl, data/manifest.json (MINWON_CORPUS=민원 corpus.jsonl)
	$(PY) -m kochar.data

tokenizers: ## 모델별 토크나이저·config 파일만 내려받기 → data/hf/
	$(PY) -m kochar.tokens download

tokens: ## 1,000자당 토큰 → reports/tokens/tokens_per_1000.json
	$(PY) -m kochar.tokens measure

prompts: ## 부하 프로파일 프롬프트 풀 → data/prompts/*.jsonl
	$(PY) -m kochar.prompts build

budget: ## 모델별 입력 토큰·출력 max_tokens → reports/tokens/profile_tokens.json
	$(PY) -m kochar.prompts budget

# ── ② vLLM 부하 측정 (Kaggle T4) ─────────────────────────
kaggle-bundle: ## 커밋된 코드 + 프롬프트 풀을 비공개 데이터셋으로 갱신
	scripts/kaggle_bundle.sh version

kaggle-push: ## 커널 올리기 (SLUG=kaggle/plans 이름 HOURS=커널 안 마감 시간)
	$(PY) scripts/kaggle_push.py $(SLUG) --hours $(HOURS)

# ── ③ 집계·보고서 ───────────────────────────────────────
analyze: ## 원자료 → reports/bench/summary.json (configs/runs.yaml의 실행만)
	$(PY) -m kochar.analyze

report: ## reports/RESULTS.md 생성
	$(PY) -m kochar.report
