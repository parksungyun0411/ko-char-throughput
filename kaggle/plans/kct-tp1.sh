# 본 측정 1: T4 한 장(TP=1) 모델 3개. GPU 0에 Qwen3-4B, GPU 1에 kanana-1.5-2.1b → Midm-2.0-Mini를 동시에 돌린다.
# 두 서버가 CPU 4개를 나눠 쓴다. kanana의 일부 점은 점검 커널(kct-smoke, 단독 실행)에서도 쟀으므로 간섭을 비교할 수 있다.
# 기다릴 PID를 적는다. 인자 없는 wait는 백그라운드 nvidia-smi dmon까지 기다려 커널이 끝나지 않는다
# (10-28 v1은 측정을 2.4시간에 끝내고도 Kaggle 12시간 상한까지 GPU를 잡았다).
( run_model qwen3-4b 0 8000 ) &
P0=$!
( run_model kanana-2.1b 1 8001; run_model midm-mini 1 8001 ) &
P1=$!
wait "$P0" "$P1"
