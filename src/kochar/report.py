"""reports/RESULTS.md 생성. 손으로 고치지 않는다.

  python -m kochar.report

읽는 파일: reports/tokens/tokens_per_1000.json, reports/tokens/profile_tokens.json,
reports/bench/summary.json(없으면 처리량 절은 '측정 전'으로 둔다).
"""

from __future__ import annotations

import json

from kochar.config import ROOT, models, profiles

OUT = ROOT / "reports" / "RESULTS.md"
TOK = ROOT / "reports" / "tokens" / "tokens_per_1000.json"
BUDGET = ROOT / "reports" / "tokens" / "profile_tokens.json"
SUMMARY = ROOT / "reports" / "bench" / "summary.json"

NAMES = {
    "qwen3-4b": "Qwen3-4B",
    "kanana-2.1b": "kanana-1.5-2.1b",
    "midm-mini": "Midm-2.0-Mini",
    "kanana-8b": "kanana-1.5-8b",
    "ax4-light": "A.X-4.0-Light",
    "qwen3-4b-2507": "Qwen3-4B-Instruct-2507",
}
PROFILE_NAMES = {"classify": "분류형", "rag": "RAG형", "summary": "요약형"}
ROLES = [
    ("minwon", "question", "민원 질의"),
    ("minwon", "answer", "민원 답변"),
    ("klue", "context", "뉴스·위키 지문"),
    ("klue", "question", "지문 질문"),
    ("chat", "question", "대화 질문"),
    ("chat", "answer", "대화 답변"),
]


def fmt(v, nd=1) -> str:
    if v is None:
        return "—"
    return f"{v:,.{nd}f}"


def fmt_spread(s: dict, nd=1) -> str:
    """중앙값 (최소~최대)."""
    if not s or s.get("median") is None:
        return "—"
    if s["n"] == 1:
        return fmt(s["median"], nd)
    return f"{fmt(s['median'], nd)} ({fmt(s['min'], nd)}~{fmt(s['max'], nd)})"


def section_tokens(tok: dict) -> list[str]:
    ms = tok["models"]
    lines = [
        "## 1. 한국어 1,000자당 토큰",
        "",
        "토크나이저 파일만 내려받아 셌다(GPU 불필요). 본문 토큰만 세고 특수 토큰은 뺐다. "
        "낮을수록 같은 글자를 적은 토큰으로 담는다.",
        "",
        "| 모델 | 어휘 수 | " + " | ".join(r[2] for r in ROLES) + " | 템플릿 덧붙임 (토큰/요청) |",
        "|---|---:|" + "---:|" * len(ROLES) + "---:|",
    ]
    for key, m in ms.items():
        vals = [fmt(m["texts"][s][r]["tokens_per_1000"], 0) for s, r, _ in ROLES]
        lines.append(
            f"| {NAMES.get(key, key)} | {m['vocab_size']:,} | "
            + " | ".join(vals)
            + f" | {m['template']['overhead']} |"
        )
    n = {
        s: {
            r: ms["qwen3-4b"]["texts"][s][r]["docs"]
            for _, r, _ in ROLES
            if r in ms["qwen3-4b"]["texts"][s]
        }
        for s, _, _ in ROLES
    }
    c = {s: {r: ms["qwen3-4b"]["texts"][s][r]["chars"] for r in n[s]} for s in n}
    lines += [
        "",
        "표본: "
        + ", ".join(f"{label} {n[s][r]:,}건 {c[s][r]:,}자" for s, r, label in ROLES)
        + ". 원천과 라이선스는 [docs/method.md](../docs/method.md).",
    ]
    same = [
        k for k in ms if k != "qwen3-4b" and ms[k]["fingerprint"] == ms["qwen3-4b"]["fingerprint"]
    ]
    if same:
        lines.append(
            f"{', '.join(NAMES.get(k, k) for k in same)}는 Qwen3-4B와 어휘·병합 규칙이 같다"
            "(tokenizer.json 해시 일치). 템플릿 덧붙임만 다르다."
        )
    lines.append(
        "kanana-1.5-2.1b와 kanana-1.5-8b도 같은 토크나이저다. Midm-2.0-Mini의 덧붙임이 큰 것은 채팅 템플릿이 "
        "요청마다 긴 기본 시스템 프롬프트(날짜 포함)를 넣기 때문이다."
    )
    return lines


def section_budget(tok: dict, budget: dict) -> list[str]:
    pc = profiles()["profiles"]
    lines = [
        "",
        "## 2. 같은 글자, 다른 토큰: 요청 크기",
        "",
        "프로파일 프롬프트(본문 글자 수 고정)를 각 모델의 채팅 템플릿에 넣어 센 입력 토큰(풀 앞 200개 평균)과, "
        f"출력 글자 목표를 {budget['output_ratio_source']} 비율로 바꾼 max_tokens다. "
        "KV 캐시 크기는 config.json의 층·KV 헤드 수로 계산한 fp16 값이다(측정값 아님).",
        "",
        "| 모델 | "
        + " | ".join(
            f"{PROFILE_NAMES[p]} 입력 {c['input_chars']:,}자 → 토큰" for p, c in pc.items()
        )
        + " | 출력 "
        + "/".join(f"{c['output_chars']}" for c in pc.values())
        + "자 → max_tokens | 컨텍스트 창이 담는 글자 (지문 기준) | KV 캐시 MB/1,000자 (지문 기준) |",
        "|---|" + "---:|" * len(pc) + "---:|---:|---:|",
    ]
    for key, b in budget["models"].items():
        t = tok["models"][key]
        r_ctx = t["texts"]["klue"]["context"]["tokens_per_1000"]
        ctx_chars = t["shape"]["max_position_embeddings"] * 1000 / r_ctx
        kv_mb = t["shape"]["kv_bytes_per_token_fp16"] * r_ctx / 1e6
        lines.append(
            f"| {NAMES.get(key, key)} | "
            + " | ".join(fmt(b["profiles"][p]["prompt_tokens_mean"], 0) for p in pc)
            + " | "
            + "/".join(str(b["profiles"][p]["max_tokens"]) for p in pc)
            + f" | {fmt(ctx_chars, 0)} | {fmt(kv_mb, 1)} |"
        )
    return lines


def section_throughput(summary: dict) -> list[str]:
    lines = ["", "## 3. 처리량", ""]
    if not summary:
        return lines + ["GPU 측정 전이다."]
    pc = profiles()["profiles"]
    lines.append(
        "값은 반복 3회의 중앙값 (최소~최대). 글자/s는 출력 tokens/s를 각 모델의 민원 답변 비율로 바꾼 값이다. "
        "TTFT·E2E는 초."
    )
    for prof, cfg in pc.items():
        lines += [
            "",
            f"### {PROFILE_NAMES[prof]} (입력 {cfg['input_chars']:,}자 / 출력 {cfg['output_chars']}자)",
            "",
            "| 모델 | 구성 | 동시성 | 출력 tokens/s | 출력 글자/s | TTFT p50 | TTFT p95 | E2E p95 |",
            "|---|---|---:|---:|---:|---:|---:|---:|",
        ]
        for key, e in summary["models"].items():
            for c in cfg["concurrency"]:
                pt = e["profiles"].get(prof, {}).get(str(c))
                if not pt:
                    continue
                lines.append(
                    f"| {NAMES.get(key, key)} | T4×{e['tp']} | {c} | "
                    f"{fmt_spread(pt['output_tok_per_s'])} | {fmt_spread(pt['chars_per_s'])} | "
                    f"{fmt_spread(pt['ttft_p50_s'], 2)} | {fmt_spread(pt['ttft_p95_s'], 2)} | "
                    f"{fmt_spread(pt['e2e_p95_s'], 1)} |"
                )
    return lines


def render() -> str:
    tok = json.loads(TOK.read_text(encoding="utf-8"))
    budget = json.loads(BUDGET.read_text(encoding="utf-8"))
    summary = json.loads(SUMMARY.read_text(encoding="utf-8")) if SUMMARY.exists() else None
    head = [
        "# 결과",
        "",
        "`make report`가 reports/tokens와 reports/bench/summary.json에서 만든다. 손으로 고치지 않는다.",
        "글자는 NFC 정규화 뒤 공백·줄바꿈을 포함한 문자 수다. 정의와 절차는 [docs/method.md](../docs/method.md).",
        "",
    ]
    body = section_tokens(tok) + section_budget(tok, budget) + section_throughput(summary)
    models()  # 설정의 라이선스 검사
    return "\n".join(head + body) + "\n"


def main() -> None:
    OUT.write_text(render(), encoding="utf-8")
    print(f"저장: {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
