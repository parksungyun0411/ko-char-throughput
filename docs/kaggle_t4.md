# Kaggle T4 실행 기록

계획서는 RTX 4090 한 장을 가정했지만, 쓸 수 있는 GPU가 Kaggle 무료 T4 두 장뿐이라 T4에서 쟀다.
모든 수치는 `reports/bench/raw/`의 원자료와 `reports/bench/logs/`의 로그에서 나온다. 결과 표는 [reports/RESULTS.md](../reports/RESULTS.md).

## 환경

값은 커널 로그(`gpu.txt`, `versions.txt`, `cpu.txt`, `vllm_*.log`)에서 옮겼다.

| 항목 | 값 |
|---|---|
| 실행 | Kaggle 스크립트 커널, `kaggle kernels push --accelerator NvidiaTeslaT4` (CLI 2.2.4), 비공개 |
| GPU | Tesla T4 15,360MiB × 2, compute capability 7.5 (bf16·FlashAttention 2 없음), 드라이버 580.178.04, CUDA 13.0 |
| 전력·클럭 | 전력 한도 70W, 최대 SM 클럭 1,590MHz. 부하 중에는 전력 한도에 걸려 SM 클럭이 1,200MHz대로 내려갔다(`dmon.txt`) |
| GPU 사이 연결 | P2P 없음. vLLM이 사용자 정의 all-reduce를 끄고 NCCL로 통신했다(TP=2 로그) |
| VM | CPU 4개, RAM 31GB |
| 서빙 | vllm 0.30.0, torch 2.13.0+cu130, transformers 5.21.0 (Python 3.13 venv, 고정 버전은 `freeze.txt`) |
| vLLM 설정 | V1 엔진, `TRITON_ATTN` attention(FlashAttention 2는 cc 8.0 이상만), chunked prefill 켜짐, CUDA 그래프 켜짐, 접두 캐시 끔 |
| 한도 | 주 30시간을 다른 프로젝트와 나눠 이 프로젝트는 최대 8시간. 동시 GPU 세션은 2개까지 |

## 절차

```bash
make prompts budget                       # 로컬: 프롬프트 풀과 모델별 max_tokens
git commit ...                            # 커널은 커밋된 코드만 받는다
scripts/kaggle_bundle.sh version          # git HEAD + data/prompts → 비공개 데이터셋 ko-char-throughput-bundle
make kaggle-push SLUG=kct-tp1 HOURS=2.5   # kaggle/plans/kct-tp1.sh를 커널 템플릿에 넣어 올린다
kaggle kernels status seongyunpark0411/kct-tp1
kaggle kernels output seongyunpark0411/kct-tp1 -p kaggle/out/kct-tp1   # 끝난 뒤에만 받을 수 있다
```

커널은 묶음을 풀고 vLLM venv를 만든 뒤 계획 파일의 `run_model <모델> <GPU> <포트>`를 차례로 실행한다.
`run_model`은 `scripts/with_vllm.sh`로 서버를 띄우고 `kochar.bench`를 돌린 뒤 서버를 내린다.
`HOURS`는 커널 안 마감이다. 마감을 넘기면 남은 측정점을 건너뛰고 `skipped`에 남긴다.

## 실행 순서와 소요 시간

### kct-smoke (점검, 2026-10-28 03:33 UTC, 16분)

| GPU | 단계 | 시작 (UTC) | 소요 |
|---|---|---|---:|
| - | vLLM 설치 | 03:33 | 1분 26초 |
| 0 | kanana-1.5-2.1b: 기동 169초, 3개 프로파일 × c=1·16, 반복 1 | 03:34 | 8분 34초 |
| 0·1 | A.X-4.0-Light TP=2: 기동 249초, RAG·요약 × c=1·4, 반복 1 | 03:43 | 5분 59초 |

v1은 템플릿 머리 주석의 자리표시자가 계획 내용으로 바뀌어 파이썬 문법 오류로 바로 끝났다. 주석을 고치고 렌더링한 커널을 파싱하는 테스트를 넣었다(`tests/test_kernel.py`).

## 문제와 대응

1. macOS tar 확장 속성: 묶음을 macOS tar로 만들자 리눅스 tar가 파일마다 `LIBARCHIVE.xattr.com.apple.provenance` 경고를 냈다. 압축은 정상으로 풀렸고, 이후 묶음은 `--no-xattrs --no-mac-metadata`로 만든다.
2. 무해한 경고: venv에서 `Error in sitecustomize … No module named 'wrapt'`가 찍힌다. Kaggle 기본 파이썬의 sitecustomize가 venv에 없는 wrapt를 불러서 나는 메시지로, jeju-emotion-lora에서도 같았고 서빙에는 영향이 없었다.
3. 첫 요청의 JIT 컴파일: 점검 커널 로그에 `Triton kernel JIT compilation during inference: kernel_unified_attention` 경고가 있었다. 본 측정에서는 측정 전에 프로파일마다 예열 요청(분류형 16건 동시 16, RAG·요약형 4건 동시 4)을 보낸다.
4. 동시 GPU 세션 한도: 다른 프로젝트 커널 두 개가 돌고 있어 kct-tp1을 올릴 때 `Maximum batch GPU session count of 2 reached`가 났다. 2분마다 다시 올리는 반복문으로 11분 뒤에 올렸다.
