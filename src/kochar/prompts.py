"""부하 프로파일별 프롬프트 풀과 모델별 토큰 예산.

프롬프트 풀은 data/prompts/{프로파일}.jsonl, 토큰 예산은 reports/tokens/profile_tokens.json에 쓴다.

  python -m kochar.prompts build    # 프롬프트 풀 (data/texts 필요)
  python -m kochar.prompts budget   # 모델별 입력 토큰(템플릿 포함)·출력 max_tokens

프롬프트 본문은 정확히 input_chars 글자다. 마지막 문서를 글자 단위로 잘라 길이를 맞춘다.
  classify: 민원 제목·질의·답변을 이어 붙인 글 → 담당 분야를 짧게 답하게 한다
  rag:      KLUE 지문(정답 지문이 맨 앞) + 다른 지문들 + 질문
  summary:  KLUE 지문 여러 개를 이어 붙인 글 → 요약하게 한다
"""

from __future__ import annotations

import argparse
import json
import random

from kochar.chars import count_chars
from kochar.config import ROOT, models, profiles
from kochar.data import TEXTS, read_jsonl, sha256, write_jsonl

PROMPTS = ROOT / "data" / "prompts"
BUDGET = ROOT / "reports" / "tokens" / "profile_tokens.json"
RATIOS = ROOT / "reports" / "tokens" / "tokens_per_1000.json"

HEADERS = {
    "classify": "다음 민원을 읽고 담당 분야를 {out}자 이내로 답하세요.\n\n민원:\n",
    "rag": "다음 문서를 참고해 질문에 {out}자 안팎으로 답하세요.\n\n",
    "summary": "다음 문서들을 {out}자 안팎으로 요약하세요.\n\n",
}


def fill(header: str, parts: list[str], tail: str, target: int) -> str:
    """header + parts(빈 줄로 구분) + tail이 정확히 target 글자가 되게 본문 끝을 자른다."""
    budget = target - count_chars(header) - count_chars(tail)
    body = "\n\n".join(parts)[:budget]
    if count_chars(body) < budget:
        raise ValueError(f"재료가 모자란다: {count_chars(body)} < {budget}")
    out = header + body + tail
    assert count_chars(out) == target, (count_chars(out), target)
    return out


def build_classify(cfg: dict, seed: int) -> list[dict]:
    rows = read_jsonl(TEXTS / "minwon.jsonl")
    by_id: dict[str, dict] = {}
    for r in rows:
        by_id.setdefault(r["id"], {})[r["role"]] = r
    header = HEADERS["classify"].format(out=cfg["output_chars"])
    docs = []
    for doc_id, d in sorted(by_id.items()):
        body = "\n".join(
            [d["question"].get("title", ""), d["question"]["text"], d["answer"]["text"]]
        )
        if count_chars(header) + count_chars(body) >= cfg["input_chars"]:
            docs.append((doc_id, body))
    random.Random(seed).shuffle(docs)
    if len(docs) < cfg["pool"]:
        raise ValueError(f"classify 재료 {len(docs)}건 < pool {cfg['pool']}")
    return [
        {"id": doc_id, "content": fill(header, [body], "", cfg["input_chars"])}
        for doc_id, body in docs[: cfg["pool"]]
    ]


def klue_items(seed: int) -> list[dict]:
    rows = read_jsonl(TEXTS / "klue.jsonl")
    by_id: dict[str, dict] = {}
    for r in rows:
        by_id.setdefault(r["id"], {})[r["role"]] = r["text"]
    items = [{"id": k, **v} for k, v in sorted(by_id.items())]
    random.Random(seed).shuffle(items)
    return items


def build_rag(cfg: dict, seed: int) -> list[dict]:
    items = klue_items(seed)
    header = HEADERS["rag"].format(out=cfg["output_chars"])
    out = []
    for i in range(cfg["pool"]):
        gold = items[i]
        # 정답 지문 뒤에 이어지는 다른 지문을 채운다 (풀 안에서 돌려 쓴다)
        others = [items[(i + 1 + k) % len(items)]["context"] for k in range(12)]
        parts = [f"[문서 1]\n{gold['context']}"] + [
            f"[문서 {k + 2}]\n{c}" for k, c in enumerate(others)
        ]
        tail = f"\n\n질문: {gold['question']}"
        out.append({"id": gold["id"], "content": fill(header, parts, tail, cfg["input_chars"])})
    return out


def build_summary(cfg: dict, seed: int) -> list[dict]:
    items = klue_items(seed + 1)  # rag와 다른 순서
    header = HEADERS["summary"].format(out=cfg["output_chars"])
    out = []
    for i in range(cfg["pool"]):
        docs = [items[(i * 7 + k) % len(items)] for k in range(20)]
        parts = [f"[문서 {k + 1}]\n{d['context']}" for k, d in enumerate(docs)]
        out.append({"id": docs[0]["id"], "content": fill(header, parts, "", cfg["input_chars"])})
    return out


BUILDERS = {"classify": build_classify, "rag": build_rag, "summary": build_summary}


def build() -> dict:
    seed = 0
    manifest = {}
    for name, cfg in profiles()["profiles"].items():
        rows = BUILDERS[name](cfg, seed)
        for k, r in enumerate(rows):
            r["idx"] = k
            r["input_chars"] = count_chars(r["content"])
        path = PROMPTS / f"{name}.jsonl"
        write_jsonl(path, rows)
        manifest[name] = {
            "n": len(rows),
            "sha256": sha256(path),
            "source_ids": [r["id"] for r in rows],
        }
        print(name, len(rows), "prompts,", rows[0]["input_chars"], "chars each")
    (ROOT / "data" / "prompts_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return manifest


def output_budget(output_chars: int, tokens_per_1000: float) -> int:
    """출력 글자 목표를 그 모델의 토큰 수로 바꾼 max_tokens (최소 1)."""
    return max(1, round(output_chars * tokens_per_1000 / 1000))


def budget() -> dict:
    from kochar.tokens import load_tokenizer

    pcfg = profiles()
    src, role = pcfg["output_ratio_source"]
    ratios = json.loads(RATIOS.read_text(encoding="utf-8"))["models"]
    pools = {name: read_jsonl(PROMPTS / f"{name}.jsonl") for name in pcfg["profiles"]}
    result = {"output_ratio_source": f"{src}/{role}", "models": {}}
    for key, m in models().items():
        tok = load_tokenizer(key)
        kwargs = m.get("chat_template_kwargs") or {}
        r = ratios[key]["texts"][src][role]["tokens_per_1000"]
        entry = {"output_tokens_per_1000": r, "profiles": {}}
        for name, cfg in pcfg["profiles"].items():
            lens = []
            for p in pools[name][:200]:
                ids = tok.apply_chat_template(
                    [{"role": "user", "content": p["content"]}],
                    add_generation_prompt=True,
                    tokenize=True,
                    **kwargs,
                )
                if hasattr(ids, "keys"):
                    ids = ids["input_ids"]
                lens.append(len(ids))
            entry["profiles"][name] = {
                "input_chars": cfg["input_chars"],
                "prompt_tokens_mean": sum(lens) / len(lens),
                "prompt_tokens_min": min(lens),
                "prompt_tokens_max": max(lens),
                "output_chars": cfg["output_chars"],
                "max_tokens": output_budget(cfg["output_chars"], r),
            }
        result["models"][key] = entry
        print(
            key,
            {
                n: (round(e["prompt_tokens_mean"]), e["max_tokens"])
                for n, e in entry["profiles"].items()
            },
        )
    BUDGET.write_text(json.dumps(result, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    return result


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("step", choices=["build", "budget"])
    args = p.parse_args()
    build() if args.step == "build" else budget()


if __name__ == "__main__":
    main()
