# ko-char-throughput Kaggle T4 커널. scripts/kaggle_push.sh가 __SLUG__·__HOURS__·__PLAN__을 채운다.
# 코드는 비공개 데이터셋 ko-char-throughput-bundle의 bundle.tgz(git archive + 프롬프트 풀)로 받는다.
# 결과: /kaggle/working/out/raw/<모델>.json (요청 단위 원자료), /kaggle/working/logs/ (vLLM 로그·GPU 상태·단계 시각)
import subprocess

SH = r"""
set -u
W=/kaggle/working; mkdir -p $W/logs $W/out/raw
export HF_HOME=/tmp/hf PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false
log() { echo "$(date -u +%FT%TZ) $*" | tee -a $W/logs/steps.log; }
T_START=$(date +%s)
DEADLINE=$(( T_START + __HOURS_S__ ))
log "START __SLUG__ deadline=$(date -u -d @$DEADLINE +%FT%TZ)"

B=$(find /kaggle/input -name bundle.tgz | head -1)
[ -n "$B" ] || { log "BUNDLE_MISSING"; find /kaggle/input -maxdepth 4; exit 1; }
mkdir -p /tmp/repo && tar xzf "$B" -C /tmp/repo && cd /tmp/repo || { log "UNTAR_FAILED"; exit 1; }
log "bundle sha=$(cat BUNDLE_SHA)"
nvidia-smi --query-gpu=index,name,driver_version,memory.total,power.limit,clocks.max.sm --format=csv | tee $W/logs/gpu.txt
nvidia-smi topo -m > $W/logs/topo.txt 2>&1
nproc > $W/logs/cpu.txt; free -g >> $W/logs/cpu.txt
# 전력·온도·사용률·클럭을 10초마다 기록 (T4 발열 감속 확인용)
nvidia-smi dmon -s pucm -d 10 -o T > $W/logs/dmon.txt 2>&1 &
DMON=$!

which uv >/dev/null || pip install -q uv
log "SETUP vllm"
uv venv -q --python 3.13 /tmp/vs && uv pip install --python /tmp/vs "vllm==__VLLM__" -e . > $W/logs/setup.log 2>&1 \
  || { log "SETUP_FAILED"; tail -30 $W/logs/setup.log; exit 1; }
uv pip freeze --python /tmp/vs/bin/python > $W/logs/freeze.txt
/tmp/vs/bin/python -c "import vllm, torch, transformers; print('vllm', vllm.__version__, 'torch', torch.__version__, 'transformers', transformers.__version__, 'cuda', torch.version.cuda)" | tee $W/logs/versions.txt
/tmp/vs/bin/python -c "from importlib.metadata import entry_points; print([e.name for e in entry_points(group='vllm.general_plugins')])" | tee -a $W/logs/versions.txt
/tmp/vs/bin/vllm serve --help=all > $W/logs/vllm_help.txt 2>&1 || /tmp/vs/bin/vllm serve --help > $W/logs/vllm_help.txt 2>&1
log "SETUP_DONE $(head -1 $W/logs/versions.txt)"

export VLLM=/tmp/vs/bin/vllm LOG_DIR=$W/logs
SERVE_ARGS="--dtype float16 --max-model-len 8192 --no-enable-prefix-caching"

run_model() {  # run_model <모델 키> <GPU 목록> <포트> [kochar.bench 추가 인자...]
  local key=$1
  local gpus=$2
  local port=$3
  shift 3
  local hf
  local rev
  local tp
  hf=$(/tmp/vs/bin/python -m kochar.config "$key" hf_id)
  rev=$(/tmp/vs/bin/python -m kochar.config "$key" revision)
  tp=$(/tmp/vs/bin/python -m kochar.config "$key" tp)
  local t0=$(date +%s)
  log "START $key gpus=$gpus tp=$tp"
  CUDA_VISIBLE_DEVICES=$gpus PORT=$port bash scripts/with_vllm.sh "$hf" "$key" --revision "$rev" \
    --tensor-parallel-size "$tp" $SERVE_ARGS -- \
    /tmp/vs/bin/python -m kochar.bench --base-url "http://localhost:$port/v1" --model-key "$key" \
      --served "$key" --out "$W/out/raw/$key.json" --tp "$tp" --gpu "Tesla T4" --dtype float16 \
      --server-args "--tensor-parallel-size $tp $SERVE_ARGS --gpu-memory-utilization 0.90 --seed 42" \
      --deadline "$DEADLINE" "$@" > "$W/logs/bench_$key.log" 2>&1
  local rc=$?
  tail -n +1 "$W/logs/bench_$key.log" | grep -E "^\[|저장" | tail -60
  log "END $key rc=$rc $(( $(date +%s) - t0 ))s"
  return 0
}

__PLAN__

kill $DMON 2>/dev/null
log "ALL_DONE $(( $(date +%s) - T_START ))s"
"""
subprocess.run(["bash", "-c", SH])
print(open("/kaggle/working/logs/steps.log").read())
