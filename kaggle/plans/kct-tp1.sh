# 본 측정 1: T4 한 장(TP=1) 모델 3개. GPU 0에 Qwen3-4B, GPU 1에 kanana-1.5-2.1b → Midm-2.0-Mini를 동시에 돌린다.
# 두 서버가 CPU 4개를 나눠 쓴다. kanana의 일부 점은 점검 커널(kct-smoke, 단독 실행)에서도 쟀으므로 간섭을 비교할 수 있다.
( run_model qwen3-4b 0 8000 ) &
( run_model kanana-2.1b 1 8001; run_model midm-mini 1 8001 ) &
wait
