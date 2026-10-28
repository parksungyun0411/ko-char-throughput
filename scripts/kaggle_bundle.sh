#!/usr/bin/env bash
# 커널이 받을 코드 묶음: git HEAD + 프롬프트 풀(data/prompts, git에 없음) → 비공개 Kaggle 데이터셋.
#   scripts/kaggle_bundle.sh create   # 처음 한 번
#   scripts/kaggle_bundle.sh version  # 이후 갱신
# 커밋하지 않은 변경이 있으면 멈춘다 (커널 로그의 BUNDLE_SHA가 실제 코드와 같아야 한다).
set -euo pipefail
cd "$(dirname "$0")/.."

MODE=${1:?create|version}
KAGGLE=${KAGGLE:-$HOME/.local/bin/kaggle}
USER_ID=${KAGGLE_USER:-seongyunpark0411}
DIR=kaggle/build/bundle

[[ -z "$(git status --porcelain --untracked-files=no)" ]] || { echo "커밋하지 않은 변경이 있다" >&2; exit 1; }
for p in classify rag summary; do [[ -f data/prompts/$p.jsonl ]] || { echo "data/prompts/$p.jsonl 없음 (make prompts)" >&2; exit 1; }; done

rm -rf "$DIR" && mkdir -p "$DIR/stage"
git archive HEAD | tar x -C "$DIR/stage"
git rev-parse HEAD > "$DIR/stage/BUNDLE_SHA"
mkdir -p "$DIR/stage/data/prompts" && cp data/prompts/*.jsonl "$DIR/stage/data/prompts/"
# macOS 확장 속성(com.apple.provenance)을 빼야 리눅스 tar가 경고를 줄줄이 내지 않는다
COPYFILE_DISABLE=1 tar --no-xattrs --no-mac-metadata -czf "$DIR/bundle.tgz" -C "$DIR/stage" . && rm -rf "$DIR/stage"
cat > "$DIR/dataset-metadata.json" <<EOF
{"title": "ko-char-throughput-bundle", "id": "$USER_ID/ko-char-throughput-bundle", "licenses": [{"name": "other"}]}
EOF
echo "bundle $(git rev-parse --short HEAD) $(du -h "$DIR/bundle.tgz" | cut -f1)"

if [[ "$MODE" == create ]]; then
  "$KAGGLE" datasets create -p "$DIR"            # 기본값이 비공개
else
  "$KAGGLE" datasets version -p "$DIR" -m "bundle $(git rev-parse --short HEAD)"
fi
