# 한국어 글자 기준 LLM 서빙 처리량 (ko-char-throughput)

[![CI](https://github.com/parksungyun0411/ko-char-throughput/actions/workflows/ci.yml/badge.svg)](https://github.com/parksungyun0411/ko-char-throughput/actions/workflows/ci.yml) ![Python](https://img.shields.io/badge/python-3.12-3776AB?logo=python&logoColor=white) [![License](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

모델마다 토크나이저가 달라서 같은 한국어 1,000자가 만드는 토큰 수가 다릅니다. 그래서 서빙 벤치마크의 tokens/s를 그대로 비교하면 사용자가 실제로 받는 글자 속도와 어긋날 수 있습니다. 이 저장소는 한국어 오픈 모델을 Kaggle T4에서 vLLM으로 띄우고, tokens/s와 p95 TTFT를 잰 뒤 처리량을 한국어 글자/s와 100만 자당 GPU 시간으로 바꿔 비교합니다. 글자/s는 두 가지입니다. 환산 글자/s는 tokens/s에 모델마다 민원 답변에서 잰 글자/토큰 비율을 곱한 값이고, 관측 글자/s는 측정 중에 실제로 생성된 글자를 센 값입니다. 모델 5종의 토큰 수와 서빙 처리량을 쟀고, 서빙은 3종이 T4 한 장, 2종이 두 장입니다.

구축형 사업의 사이징 질문은 "하루 문서 몇 쪽, 동시 사용자 몇 명"입니다. 토큰 단가로 견적을 내면 토크나이저 차이만큼 틀어지므로, 입력·출력 길이를 처음부터 글자로 정해 부하를 걸었습니다.

## 결과 요약

RAG형 부하(입력 3,000자, 출력 300자)의 동시성 4·16·64에서 Qwen3-4B와 Midm-2.0-Mini의 tokens/s는 거의 같았습니다(차이 2~4%, 동시성 4와 16에서는 반복 3회의 범위가 겹침). 민원 답변 비율로 환산한 글자/s는 Midm-2.0-Mini가 약 1.5배입니다. 이 배율은 거의 토크나이저 차이(1,000자당 669 대 435토큰)에서 나온 계산값이고, 실제로 생성된 글자로 센 관측 글자/s는 1.10~1.17배였습니다. 관측 글자에는 영문과 기호도 들어 있어, 한글 음절만 세면 1.61~1.91배입니다. 동시성 1에서는 Midm-2.0-Mini가 tokens/s(20.6 대 17.1), 환산 글자/s(47.3 대 25.6), 관측 글자/s(43.6 대 26.5) 모두 높았습니다.

T4 두 장에 나눠 띄운 7~8B 모델에서는 글자로 바꾸면 차이가 더 벌어졌습니다. RAG형 동시성 64에서 A.X-4.0-Light는 kanana-1.5-8b보다 tokens/s가 1.8배, 환산 글자/s가 2.5배, 관측 글자/s가 5.3배였습니다. 관측 배율이 더 큰 것은 kanana-1.5-8b가 정해진 토큰 수를 채우는 동안 글자를 적게 냈기 때문입니다([한계](#한계)).

아래 표는 동시성 64에서 반복 3회의 중앙값입니다. 이때 RAG형 p95 TTFT가 46~290초라 실제로 쓸 수 있는 조건이 아니라 최대 처리량으로 읽어야 합니다. 100만 자당 GPU 시간도 환산 글자/s로 계산한 값이라, 관측 글자/s가 환산의 절반인 kanana-1.5-8b의 RAG형은 실제로 나온 글자를 기준으로 하면 약 두 배가 듭니다.

T4 한 장 (2026-10-28)

| 모델 | 1,000자당 토큰 (민원 답변) | RAG형 tokens/s | RAG형 글자/s (민원 답변 기준 환산) | RAG형 글자/s (관측) | RAG형 p95 TTFT (초) | 100만 자당 GPU 시간 (환산 기준, 분류 / RAG / 요약) |
|---|---:|---:|---:|---:|---:|---:|
| kanana-1.5-2.1b | 605 | 66.2 | 109.4 | 105.2 | 160.10 | 1.46 / 2.54 / 4.70 |
| Midm-2.0-Mini | 435 | 37.0 | 85.2 | 81.7 | 208.71 | 9.95 / 3.26 / 5.00 |
| Qwen3-4B | 669 | 38.5 | 57.6 | 70.1 | 289.65 | 2.55 / 4.82 / 8.45 |

T4 두 장, 텐서 병렬 (2026-12-29)

| 모델 | 1,000자당 토큰 (민원 답변) | RAG형 tokens/s | RAG형 글자/s (민원 답변 기준 환산) | RAG형 글자/s (관측) | RAG형 p95 TTFT (초) | 100만 자당 GPU 시간 (환산 기준, 분류 / RAG / 요약) |
|---|---:|---:|---:|---:|---:|---:|
| A.X-4.0-Light | 428 | 134.1 | 313.6 | 338.1 | 46.40 | 3.29 / 1.77 / 2.49 |
| kanana-1.5-8b | 605 | 76.4 | 126.3 | 63.6 | 121.96 | 5.11 / 4.40 / 7.07 |

두 표의 tokens/s와 글자/s는 GPU 장수가 달라 서로 비교하지 않습니다. GPU 시간은 장수를 곱한 값이라 함께 볼 수 있고, 두 장 구성에는 GPU 사이 통신 비용이 들어 있습니다.

- T4 한 장의 분류형은 tokens/s, 환산 글자/s, 관측 글자/s의 순위가 모두 같았고 Midm-2.0-Mini가 가장 느렸습니다. 이 모델의 채팅 템플릿은 요청마다 기본 시스템 프롬프트를 넣어, 본문 300자짜리 요청의 입력이 636토큰입니다(Qwen3-4B는 218토큰).
- T4 한 장으로 RAG형 p95 TTFT 1초를 지킨 모델은 없었습니다. 동시 요청이 하나일 때도 1.37~2.61초였습니다. 두 장에서는 A.X-4.0-Light가 동시 요청이 하나일 때만 0.79초로 지켰습니다. RAG형 동시성 1은 반복마다 요청이 4건뿐이라 이 p95는 4건 중 최댓값이고, 표의 값은 반복 3회의 중앙값입니다.
- 전체 표(동시성별 처리량, 지연, 수용량, KV 캐시)는 [reports/RESULTS.md](reports/RESULTS.md)에 있습니다.

## 측정 설계

| 단계 | 내용 | GPU |
|---|---|---|
| ① 1,000자당 토큰 | 텍스트 3종(민원 질의응답, 뉴스·위키 지문, 일상 대화) × 원천 자료의 역할(질의·답변 등)마다 토큰 수를 셉니다. 토크나이저 파일만 받습니다 | 불필요 |
| ② 부하 프로파일 | 분류형(입력 300자/출력 10자), RAG형(3,000자/300자), 요약형(6,000자/600자). 입력 본문을 정확히 그 글자 수로 자르고, 출력은 모델마다 같은 글자 수에 해당하는 토큰 수로 고정합니다 | 불필요 |
| ③ vLLM 부하 측정 | 동시성 1·4·16·64(분류형은 2·8·32도), 반복 3회. 스트리밍으로 TTFT, 출력 tokens/s, E2E 지연을 잽니다 | Kaggle T4 |
| ④ 글자 환산 | 출력 tokens/s를 민원 답변 비율로 환산한 글자/s로, 다시 100만 자당 GPU 시간과 가정 단가의 달러로 바꿉니다 | 불필요 |
| ⑤ 순위 비교 | 같은 구성 안에서 tokens/s 순위와 환산 글자/s 순위가 뒤집히는 쌍을 찾고, 관측 글자/s의 배율을 나란히 냅니다 | 불필요 |
| ⑥ 수용량 | p95 TTFT 1초(처음에 정한 목표)와 3초·10초 기준으로 GPU 한 장이 받을 수 있는 동시 요청 수를 셉니다 | 불필요 |

글자는 NFC 정규화 뒤 공백·줄바꿈을 포함한 문자 수입니다. 정의와 집계 규칙은 GPU 측정 전에 [docs/method.md](docs/method.md)에 적어 두었습니다.

## 모델

상업 이용이 가능한 라이선스만 썼습니다. 2026-10-28에 Hugging Face 모델 카드 메타데이터로 라이선스를 확인했고, 리비전은 [configs/models.yaml](configs/models.yaml)에 커밋 해시로 고정했습니다. EXAONE은 비상업 라이선스(EXAONE AI Model License 1.2 - NC)라 넣지 않았습니다.

| 모델 | Hugging Face | 라이선스 | 파라미터 | T4 구성 |
|---|---|---|---:|---|
| Qwen3-4B | `Qwen/Qwen3-4B` | Apache-2.0 | 4.02B | 1장 (`enable_thinking=false`) |
| kanana-1.5-2.1b | `kakaocorp/kanana-1.5-2.1b-instruct-2505` | Apache-2.0 | 2.32B | 1장 |
| Midm-2.0-Mini | `K-intelligence/Midm-2.0-Mini-Instruct` | MIT | 2.31B | 1장 |
| kanana-1.5-8b | `kakaocorp/kanana-1.5-8b-instruct-2505` | Apache-2.0 | 8.03B | 2장 (TP=2) |
| A.X-4.0-Light | `skt/A.X-4.0-Light` | Apache-2.0 | 7.26B | 2장 (TP=2) |

T4는 bf16이 없어 모두 fp16으로 띄웠습니다. 7~8B 모델은 fp16 가중치만 14.5~16GB라 15GB T4 한 장에 들어가지 않아 두 장에 텐서 병렬로 나눴습니다(AWQ 양자화본은 쓰지 않음). 순위표는 GPU 한 장 구성과 두 장 구성을 섞지 않고 따로 만듭니다.

## 데이터

| 종류 | 자료 | 라이선스 | 저장소에 넣은 것 |
|---|---|---|---|
| 민원 | [국민권익위원회 민원정책 질의응답](https://www.data.go.kr/data/15074671/openapi.do) 2,000건 | 공공데이터포털 이용허락범위 제한 없음 | 표본 id |
| 뉴스·위키 | [KLUE MRC](https://huggingface.co/datasets/klue/klue) 검증 분할 지문 2,000개 | CC-BY-SA-4.0 | 표본 id, 원천 파일 sha256 |
| 대화체 | [songys/Chatbot_data](https://github.com/songys/Chatbot_data) 11,823쌍 | MIT | 원천 파일 sha256 |

원문 파일과 그로 만든 프롬프트는 커밋하지 않고 `make data`, `make prompts`로 다시 만듭니다. 받은 파일은 sha256으로 확인합니다([configs/data.yaml](configs/data.yaml), [data/manifest.json](data/manifest.json)).

처음에는 서울시 다산콜센터 FAQ(공공누리 1유형, 100행)를 쓰려 했습니다. 이 자료는 파일 내려받기 없이 서울 열린데이터광장 OpenAPI로만 제공되고, 샘플 키는 한 번에 5건까지라 개인 인증키 없이는 100건을 받을 수 없었습니다. 같은 민원 질의응답 성격이면서 표본이 큰 위 자료로 바꿨습니다. 민원 원천은 같은 저장소 소유자의 [minwon-rag](https://github.com/parksungyun0411/minwon-rag) 수집기가 공공데이터포털 API로 받은 파일입니다. 대화체는 처음에 쓰려던 제주어 문장(AI Hub 파생) 대신 MIT 라이선스 공개 자료로 바꿨습니다.

## 기술 스택

| 영역 | 기술 |
|---|---|
| 언어 | ![Python](https://img.shields.io/badge/Python_3.12-3776AB?logo=python&logoColor=white) ![uv](https://img.shields.io/badge/uv-DE5FE9) |
| 토큰 측정 | ![Transformers](https://img.shields.io/badge/Transformers-토크나이저만-FFD21E?logo=huggingface&logoColor=black) |
| 서빙·부하 | ![vLLM](https://img.shields.io/badge/vLLM_0.30.0-5B6770) ![httpx](https://img.shields.io/badge/httpx-스트리밍-5B6770) |
| 실행 환경 | ![Kaggle](https://img.shields.io/badge/Kaggle-T4_×2-20BEFF?logo=kaggle&logoColor=white) |
| 코드 품질 | ![pytest](https://img.shields.io/badge/pytest-0A9EDC?logo=pytest&logoColor=white) ![Ruff](https://img.shields.io/badge/Ruff-D7FF64?logo=ruff&logoColor=black) ![GitHub Actions](https://img.shields.io/badge/GitHub_Actions-2088FF?logo=githubactions&logoColor=white) |

## 실행 방법

로컬 단계는 Python 3.12와 uv로 돌아갑니다. 토크나이저 파일만 받고 모델 가중치는 받지 않습니다.

```bash
make setup-dev
make data          # 텍스트 3종 (민원은 MINWON_CORPUS=minwon-rag의 corpus.jsonl 경로)
make tokenizers    # 토크나이저·config 파일만
make tokens        # reports/tokens/tokens_per_1000.json
make prompts budget
make test lint
```

GPU 단계는 Kaggle 커널로 돌렸습니다. 묶음 만들기, 커널 올리기, 단계별 소요 시간과 실행 중 생긴 문제는 [docs/kaggle_t4.md](docs/kaggle_t4.md)에 있습니다.

```bash
scripts/kaggle_bundle.sh version            # 커밋된 코드 + 프롬프트 풀 → 비공개 데이터셋
make kaggle-push SLUG=kct-tp1 HOURS=2.5     # kaggle/plans/kct-tp1.sh
make analyze report                         # 원자료 → reports/bench/summary.json → reports/RESULTS.md
```

GPU가 있는 리눅스 머신에서는 커널 없이 직접 돌릴 수 있습니다(vllm 0.30.0을 깐 환경에 `pip install -e .`).

```bash
VLLM=vllm scripts/with_vllm.sh Qwen/Qwen3-4B qwen3-4b \
  --revision 1cfa9a7208912126459214e8b04321603b3df60c --dtype float16 \
  --max-model-len 8192 --no-enable-prefix-caching -- \
  python -m kochar.bench --model-key qwen3-4b --served qwen3-4b \
    --out reports/bench/raw/local/qwen3-4b.json
```

## 프로젝트 구조

```
configs/            모델(리비전·TP), 텍스트 원천, 부하 프로파일, 가정 단가, 결과에 넣을 실행 목록
src/kochar/
  chars.py          글자 수 정의 (NFC, 공백 포함)
  data.py           텍스트 3종 내려받기·표본 → data/texts, data/manifest.json
  tokens.py         토크나이저만으로 1,000자당 토큰, 템플릿 덧붙임, KV 바이트/토큰
  prompts.py        프로파일별 프롬프트 풀(정확히 N자), 모델별 입력 토큰·max_tokens
  bench.py          vLLM 스트리밍 부하 측정 (요청 단위 원자료 JSON)
  analyze.py        반복 집계, 글자 환산, 순위 뒤집힘, 수용량, GPU 시간
  report.py         reports/RESULTS.md 생성
  compat.py         kanana-1.5-2.1b 설정 검증 우회 (vLLM 플러그인)
scripts/            with_vllm.sh, Kaggle 묶음·커널 올리기
kaggle/             커널 템플릿과 실행 계획
reports/            tokens/, bench/raw·logs (원자료), RESULTS.md, BUILD_LOG.md
tests/              가짜 스트리밍 서버로 부하 측정기까지 확인
```

## 한계

- T4 한 장 구성과 두 장 구성은 두 달 간격으로 쟀습니다. vLLM과 torch 버전은 같지만 transformers(5.21.0, 5.27.1) 등 다른 패키지는 버전이 다릅니다.
- 환산 글자/s는 모델이 민원 답변 같은 글을 쓴다고 가정한 값입니다. 실제 생성 글은 영문·기호가 섞여 비율이 다릅니다. RAG형에서 Qwen3-4B의 관측 글자/s는 동시성 64에서 환산값의 1.22배, Midm-2.0-Mini는 0.96배라서 두 모델의 차이가 1.48배에서 1.17배로 줄어듭니다. 요약형 동시성 4·16·64에서는 kanana-1.5-2.1b와 Midm-2.0-Mini의 순위가 환산과 관측에서 서로 반대입니다(어느 쪽이든 차이 7% 이내).
- 관측 글자/s에는 `ignore_eos` 때문에 답을 끝낸 뒤 이어 쓴 글도 들어 있습니다. 그래서 관측값도 사용자가 읽을 답의 속도로 볼 수는 없습니다. 모델 쌍의 배율은 RESULTS.md 8절에 있습니다. 특히 kanana-1.5-8b는 답을 일찍 끝내 정해진 토큰 수를 채우는 동안 글자가 적게 나왔습니다. RAG형 관측값이 토큰당 0.89자로, 환산에 쓴 1.65자의 절반쯤입니다.
- T4 한 장 구성은 두 모델 서버를 GPU 한 장씩 나눠 동시에 띄워 CPU를 함께 썼습니다. kanana-1.5-2.1b를 단독으로 잰 점과 비교하면 tokens/s가 분류형·RAG형은 2~5% 낮고 요약형은 비슷했습니다. 예열 조건도 달라 간섭만의 효과로 보지 않습니다. Midm-2.0-Mini의 반복 3은 Qwen3-4B 측정이 끝난 뒤 단독으로 돌아, 이 모델의 중앙값에는 두 조건이 섞여 있습니다.
- 출력 길이를 고정하려고 `ignore_eos`를 썼고 답의 품질은 평가하지 않았습니다. 처리량이 높다고 더 나은 모델이라는 뜻은 아닙니다.
- Kaggle T4 한 종류, vLLM 한 버전, fp16으로만 쟀습니다. 다른 GPU나 양자화에서는 순위가 다를 수 있습니다.

## AI 도구 사용

이 저장소의 코드와 문서를 작성하고 고치는 데 AI 코딩 도구(Claude Code)를 썼습니다. 서빙 측정값과 관측 글자/s는 `reports/bench/raw/`의 원자료(요청별 생성 글자 수와 한글 음절 수 포함)에서 `make analyze report`로 다시 계산할 수 있고, 1,000자당 토큰은 `reports/tokens/`에 있습니다. 생성 글 전문은 저장하지 않아 글자 수 자체를 다시 셀 수는 없습니다.

## 라이선스

코드는 [MIT](LICENSE)입니다. 텍스트 자료는 각 원천의 라이선스를 따르며 원문 파일은 저장소에 넣지 않았습니다.

`reports/bench/raw/`의 `out_text_sample`은 모델이 생성한 글의 앞 600자까지입니다. 이 가운데 일부는 입력으로 준 KLUE MRC 지문을 그대로 옮겼습니다(40자 이상 같은 표본 60개, 가장 긴 구간 239자). 그 구간은 [KLUE](https://github.com/KLUE-benchmark/KLUE)의 저작물로 [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/deed.ko)을 따르며 MIT 적용 대상이 아닙니다.
