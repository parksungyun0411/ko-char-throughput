# 점검 커널: 설치·kanana 설정 우회 플러그인·TP=2 기동 확인, 프로파일별 처리 속도로 본 실행 요청 수 정하기
run_model kanana-2.1b 0 8000 --repeats 1 --concurrency 1 16
run_model ax4-light 0,1 8001 --repeats 1 --profiles rag summary --concurrency 1 4
