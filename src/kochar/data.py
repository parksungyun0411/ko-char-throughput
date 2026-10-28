"""텍스트 3종 준비: 내려받기·sha256 확인 → data/texts/{minwon,klue,chat}.jsonl, data/manifest.json.

  python -m kochar.data            # 내려받기 + 텍스트 파일 + manifest
  python -m kochar.data --verify   # 받은 파일의 sha256만 확인

texts 파일의 한 줄은 {"id", "role", "text"}다. role은 원천 자료에서의 자리다.
  minwon: question(시민 질의) / answer(기관 답변)
  klue:   context(뉴스·위키 지문) / question(지문에 대한 질문)
  chat:   question(사용자 발화) / answer(응답 발화)
원문은 저장소에 넣지 않는다. manifest.json에는 고른 표본의 id·건수·글자 수·파일 해시만 남긴다.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import random
from pathlib import Path

import httpx

from kochar.chars import count_chars, normalize
from kochar.config import ROOT, load_yaml

TEXTS = ROOT / "data" / "texts"
MANIFEST = ROOT / "data" / "manifest.json"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def fetch(src: dict) -> Path:
    """고정 주소에서 받아 sha256을 확인한다. 이미 있으면 확인만 한다."""
    local = ROOT / src["local"]
    if not local.exists():
        local.parent.mkdir(parents=True, exist_ok=True)
        with httpx.stream("GET", src["file"], follow_redirects=True, timeout=120) as r:
            r.raise_for_status()
            with open(local, "wb") as f:
                for chunk in r.iter_bytes():
                    f.write(chunk)
    got = sha256(local)
    if got != src["sha256"]:
        raise ValueError(f"{local}: sha256 불일치 {got} != {src['sha256']}")
    return local


def read_jsonl(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def minwon_rows(src: dict, seed: int) -> list[dict]:
    corpus = Path(os.environ.get("MINWON_CORPUS", ROOT / src["corpus"]))
    if not corpus.exists():
        raise FileNotFoundError(
            f"{corpus} 없음. minwon-rag 수집 결과(corpus.jsonl) 경로를 MINWON_CORPUS로 지정"
        )
    recs = []
    for r in read_jsonl(corpus):
        q, a = normalize(r["question"]), normalize(r["answer"])
        if (
            count_chars(q) >= src["min_question_chars"]
            and count_chars(a) >= src["min_answer_chars"]
        ):
            recs.append({"docid": str(r["docid"]), "title": normalize(r["title"]), "q": q, "a": a})
    recs.sort(key=lambda r: r["docid"])
    picked = random.Random(seed).sample(recs, src["sample"])
    rows = []
    for r in picked:
        rows.append({"id": r["docid"], "role": "question", "text": r["q"], "title": r["title"]})
        rows.append({"id": r["docid"], "role": "answer", "text": r["a"]})
    return rows


def klue_rows(path: Path, n: int, seed: int) -> list[dict]:
    import pyarrow.parquet as pq

    first: dict[str, dict] = {}
    for r in pq.read_table(path).to_pylist():
        first.setdefault(r["context"], r)  # 지문이 겹치면 처음 나온 질문 하나만
    recs = sorted(first.values(), key=lambda r: r["guid"])
    picked = random.Random(seed).sample(recs, n)
    rows = []
    for r in picked:
        rows.append(
            {
                "id": r["guid"],
                "role": "context",
                "text": normalize(r["context"]),
                "title": normalize(r["title"]),
                "source": r["source"],
            }
        )
        rows.append({"id": r["guid"], "role": "question", "text": normalize(r["question"])})
    return rows


def chat_rows(path: Path) -> list[dict]:
    rows = []
    with open(path, encoding="utf-8") as f:
        for i, r in enumerate(csv.DictReader(f)):
            rows.append({"id": f"row{i}", "role": "question", "text": normalize(r["Q"])})
            rows.append({"id": f"row{i}", "role": "answer", "text": normalize(r["A"])})
    return [r for r in rows if r["text"]]


def summarize(rows: list[dict]) -> dict:
    by_role: dict[str, dict] = {}
    for r in rows:
        s = by_role.setdefault(r["role"], {"n": 0, "chars": 0})
        s["n"] += 1
        s["chars"] += count_chars(r["text"])
    return by_role


def build() -> dict:
    cfg = load_yaml("data.yaml")
    seed = cfg["seed"]
    srcs = cfg["sources"]
    klue_n = srcs["minwon"]["sample"]  # 지문도 민원과 같은 수로 뽑는다
    built = {
        "minwon": minwon_rows(srcs["minwon"], seed),
        "klue": klue_rows(fetch(srcs["klue"]), klue_n, seed),
        "chat": chat_rows(fetch(srcs["chat"])),
    }
    manifest = {"seed": seed, "char_unit": "NFC 정규화 뒤 공백·줄바꿈 포함 문자 수", "sources": {}}
    for name, rows in built.items():
        path = TEXTS / f"{name}.jsonl"
        write_jsonl(path, rows)
        ids = sorted({r["id"] for r in rows})
        manifest["sources"][name] = {
            "name": srcs[name]["name"],
            "license": srcs[name]["license"],
            "url": srcs[name]["url"],
            "roles": summarize(rows),
            "texts_sha256": sha256(path),
            "ids": ids if name != "chat" else f"전체 {len(ids)}행 (row0~)",
        }
    MANIFEST.write_text(json.dumps(manifest, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    return manifest


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--verify", action="store_true", help="받은 원천 파일의 sha256만 확인")
    args = p.parse_args()
    if args.verify:
        srcs = load_yaml("data.yaml")["sources"]
        for name in ("klue", "chat"):
            print(name, fetch(srcs[name]), "sha256 확인")
        return
    m = build()
    for name, s in m["sources"].items():
        print(name, {k: v for k, v in s["roles"].items()})


if __name__ == "__main__":
    main()
