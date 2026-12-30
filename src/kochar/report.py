"""reports/RESULTS.md 생성. 손으로 고치지 않는다.

  python -m kochar.report

읽는 파일: reports/tokens/tokens_per_1000.json, reports/tokens/profile_tokens.json,
reports/bench/summary.json(없으면 처리량 절은 '측정 전'으로 둔다).
"""

from __future__ import annotations

import json

from kochar.analyze import RATES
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
        return f"{fmt(s['median'], nd)} (n=1)"
    n = f", n={s['n']}" if s["n"] < 3 else ""
    return f"{fmt(s['median'], nd)} ({fmt(s['min'], nd)}~{fmt(s['max'], nd)}{n})"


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
        "값은 반복 3회의 중앙값 (최소~최대). 환산 글자/s는 출력 tokens/s를 각 모델의 민원 답변 글자/토큰 비율로 "
        "바꾼 값이고, 관측 글자/s는 실제로 생성된 글자 수를 벽시계 시간으로 나눈 값이다(8절). TTFT·E2E는 초."
    )
    p95_max = []
    for prof in pc:
        cs = {
            int(c)
            for e in summary["models"].values()
            for c, pt in e["profiles"].get(prof, {}).items()
            if pt["ttft_p95_is_max"]
        }
        if cs:
            p95_max.append(f"{PROFILE_NAMES[prof]} 동시성 {'·'.join(map(str, sorted(cs)))}")
    counts = ", ".join(
        f"{PROFILE_NAMES[p]} max({'' if c['requests_per_client'] == 1 else c['requests_per_client']}c, "
        f"{c['min_requests']})건"
        for p, c in pc.items()
    )
    lines.append(
        f"동시성 c에서 반복 한 번의 요청 수는 {counts}이다. p95는 최근접 순위로 구하므로 요청이 20건보다 적은 "
        f"점({', '.join(p95_max)})의 p95는 그 반복에서 나온 최댓값이다."
    )
    for prof, cfg in pc.items():
        lines += [
            "",
            f"### {PROFILE_NAMES[prof]} (입력 {cfg['input_chars']:,}자 / 출력 {cfg['output_chars']}자)",
            "",
            "| 모델 | 구성 | 동시성 | 출력 tokens/s | 환산 글자/s | 관측 글자/s | TTFT p50 | TTFT p95 | E2E p95 |",
            "|---|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for key, e in summary["models"].items():
            for c in cfg["concurrency"]:
                pt = e["profiles"].get(prof, {}).get(str(c))
                if not pt:
                    continue
                lines.append(
                    f"| {NAMES.get(key, key)} | T4×{e['tp']} | {c} | "
                    f"{fmt_spread(pt['output_tok_per_s'])} | {fmt_spread(pt['chars_per_s'])} | "
                    f"{fmt_spread(pt['chars_per_s_observed'])} | "
                    f"{fmt_spread(pt['ttft_p50_s'], 2)} | {fmt_spread(pt['ttft_p95_s'], 2)} | "
                    f"{fmt_spread(pt['e2e_p95_s'], 1)} |"
                )
    return lines


def section_rankings(summary: dict) -> list[str]:
    lines = [
        "",
        "## 4. tokens/s 순위와 환산 글자/s 순위",
        "",
        "같은 구성(GPU 장수) 안에서만 비교한다. 이 절의 글자/s는 모두 민원 답변 비율로 환산한 값이고, 실제 생성 글자로 "
        "센 배율은 8절에 있다. 뒤집힌 쌍은 tokens/s로는 앞서는데 글자/s로는 뒤지는 모델 쌍이다. "
        "글자/s 차이가 10% 미만이거나 반복 3회의 범위가 겹치면 '차이 작음'으로 적었다.",
        "",
        "| 구성 | 프로파일 | 동시성 | tokens/s 순위 | 환산 글자/s 순위 | 뒤집힌 쌍 (tokens/s 배수 → 환산 글자/s 배수) |",
        "|---|---|---:|---|---|---|",
    ]
    for key, r in summary["rankings"].items():
        tp, prof, c = key.split("/")
        flips = []
        for f in r["flips"]:
            note = " 차이 작음" if f["chars_gap_under_10pct"] or f["chars_ranges_overlap"] else ""
            flips.append(
                f"{NAMES.get(f['faster_in_tokens'])} > {NAMES.get(f['faster_in_chars'])} "
                f"({f['tok_ratio']:.2f}배 → {1 / f['chars_ratio']:.2f}배){note}"
            )
        lines.append(
            f"| T4×{tp[2:]} | {PROFILE_NAMES[prof]} | {c[1:]} | "
            + " > ".join(NAMES.get(k, k) for k in r["by_tokens"])
            + " | "
            + " > ".join(NAMES.get(k, k) for k in r["by_chars"])
            + " | "
            + ("; ".join(flips) or "없음")
            + " |"
        )
    return lines


def section_capacity(summary: dict) -> list[str]:
    pc = profiles()["profiles"]
    slas = summary["sla_ttft_s"]
    lines = [
        "",
        "## 5. p95 TTFT 기준 동시 사용자 수용량",
        "",
        "측정한 동시성 중 반복 3회 모두 p95 TTFT가 기준보다 작은 가장 큰 값이다(측정점 사이는 보간하지 않음). "
        "괄호는 GPU 한 장당 값이다. 0은 동시성 1에서도 기준을 넘었다는 뜻이다. "
        "부하를 거는 방식이 프로파일마다 다르다. 분류형은 클라이언트 c개가 생각 시간 없이 이어서 요청한 경우라 "
        "실제 사용자 수로 읽으면 보수적인 값이다. RAG형·요약형의 동시성 4 이상은 c개 요청이 한꺼번에 "
        "도착한 경우이고, 그 뒤로도 요청이 계속 들어오는 부하는 재지 않았다. "
        "RAG형·요약형의 동시성 1은 요청 4건을 차례로 하나씩 보냈다.",
        "",
        "| 모델 | 구성 | "
        + " | ".join(f"{PROFILE_NAMES[p]} < {sla:g}초" for p in pc for sla in slas)
        + " |",
        "|---|---|" + "---:|" * (len(pc) * len(slas)),
    ]
    for key, e in summary["models"].items():
        cells = []
        for p in pc:
            for sla in slas:
                v = e["capacity"].get(p, {}).get(str(float(sla)))
                if v is None:
                    cells.append("—")
                elif e["tp"] > 1:
                    cells.append(f"{v} ({v / e['tp']:g})")
                else:
                    cells.append(str(v))
        lines.append(f"| {NAMES.get(key, key)} | T4×{e['tp']} | " + " | ".join(cells) + " |")
    return lines


def section_cost(summary: dict) -> list[str]:
    pc = profiles()["profiles"]
    price = summary["price"]
    lines = [
        "",
        "## 6. 출력 100만 자당 GPU 시간과 가정 비용",
        "",
        "동시성 64(가장 높은 부하)의 환산 글자/s로 계산했다. 관측 글자/s로 계산한 값이 아니므로 3절의 두 글자/s가 다른 "
        "모델은 이 값도 그만큼 달라진다. GPU 시간 = GPU 장수 × 10⁶ / (환산 글자/s × 3600). "
        "T4×2 값에는 두 장 사이의 통신 비용이 들어 있다. "
        f"달러는 가정 단가 ${price['assumed_usd_per_gpu_hour']}/GPU·시간을 곱한 값이고 측정값이 아니다. "
        f"단가 출처: {price['source_url']} ({price['read_on']} 조회, {price['what'].split('.')[0]}). "
        "Kaggle 무료 T4에서 쟀으므로 실제로 낸 돈은 없다.",
        "",
        "| 모델 | 구성 | "
        + " | ".join(f"{PROFILE_NAMES[p]} GPU 시간" for p in pc)
        + " | "
        + " | ".join(f"{PROFILE_NAMES[p]} $ (가정)" for p in pc)
        + " |",
        "|---|---|" + "---:|" * (2 * len(pc)),
    ]
    rows = []
    for key, e in summary["models"].items():
        gh, usd = [], []
        for p in pc:
            top = str(max(pc[p]["concurrency"]))
            c = e["cost"].get(p, {}).get(top)
            gh.append(fmt(c["gpu_hours_per_1m_chars"], 2) if c else "—")
            usd.append(fmt(c["usd_per_1m_chars_assumed"], 2) if c else "—")
        rows.append(f"| {NAMES.get(key, key)} | T4×{e['tp']} | " + " | ".join(gh + usd) + " |")
    return lines + rows


def section_server(summary: dict, tok: dict) -> list[str]:
    lines = [
        "",
        "## 7. KV 캐시가 담는 글자",
        "",
        "vLLM이 기동하며 기록한 KV 캐시 토큰 수(`--gpu-memory-utilization 0.90`, fp16)를 뉴스·위키 지문 비율로 글자로 바꿨다.",
        "",
        "| 모델 | 구성 | KV 캐시 토큰 | KV 캐시 글자 (지문 기준) | 8,192토큰 요청 동시 수용 |",
        "|---|---|---:|---:|---:|",
    ]
    for key, e in summary["models"].items():
        sv = e["server"]
        lines.append(
            f"| {NAMES.get(key, key)} | T4×{e['tp']} | {fmt(sv.get('kv_cache_tokens'), 0)} | "
            f"{fmt(sv.get('kv_cache_chars_klue'), 0)} | {fmt(sv.get('max_concurrency'), 2)} |"
        )
    return lines


def section_observed(summary: dict) -> list[str]:
    pc = profiles()["profiles"]
    lines = [
        "",
        "## 8. 실제 생성 텍스트로 센 글자 (참고)",
        "",
        "출력 길이를 `ignore_eos`로 고정했으므로 모델이 답을 끝낸 뒤 이어 쓴 부분까지 들어간다. "
        "그래서 주 지표(기준 환산)가 아니라 참고값이다. 한글 비율은 생성 글자 중 완성형 한글 음절의 비율이다.",
        "",
        "| 모델 | 기준 (민원 답변) 글자/토큰 | "
        + " | ".join(f"{PROFILE_NAMES[p]} 관측 글자/토큰 · 한글 비율" for p in pc)
        + " |",
        "|---|---:|" + "---:|" * len(pc),
    ]
    for key, e in summary["models"].items():
        cells = []
        for p in pc:
            pts = e["profiles"].get(p, {})
            if not pts:
                cells.append("—")
                continue
            vals = [v for v in pts.values() if v["observed_chars_per_token"]]
            cpt = sum(v["observed_chars_per_token"] for v in vals) / len(vals)
            hs = sum(v["observed_hangul_share"] for v in vals) / len(vals)
            cells.append(f"{cpt:.2f} · {hs:.2f}")
        lines.append(
            f"| {NAMES.get(key, key)} | {1000 / e['output_tokens_per_1000']:.2f} | "
            + " | ".join(cells)
            + " |"
        )
    lines += [
        "",
        "아래는 같은 구성·측정점에서 두 모델의 처리량 중앙값을 나눈 배율이다(앞 모델 / 뒤 모델, 앞은 환산 글자/s가 "
        "높은 쪽). 관측 글자는 생성된 글자 전부, 관측 한글은 완성형 한글 음절만 센 것이다. "
        "분류형은 출력이 4~7토큰으로 짧아 표에서 뺐고, 값은 summary.json의 `rankings`에 있다.",
        "",
        "| 구성 | 프로파일 | 동시성 | 모델 쌍 | tokens/s | 환산 글자/s | 관측 글자/s | 관측 한글/s |",
        "|---|---|---:|---|---:|---:|---:|---:|",
    ]
    moved = []
    for key, r in summary["rankings"].items():
        tp, prof, c = key.split("/")
        if r["by_chars"] != r["by_chars_observed"]:
            order = " > ".join(NAMES.get(k, k) for k in r["by_chars_observed"])
            moved.append(f"T4×{tp[2:]} {PROFILE_NAMES[prof]} 동시성 {c[1:]}({order})")
        if prof == "classify":
            continue
        for p in r["pairs"]:
            tok, chars, obs, hangul = (f"{p['ratio'][k]:.2f}배" for k in RATES)
            note = " (범위 겹침)" if p["observed_ranges_overlap"] else ""
            lines.append(
                f"| T4×{tp[2:]} | {PROFILE_NAMES[prof]} | {c[1:]} | "
                f"{NAMES.get(p['a'], p['a'])} / {NAMES.get(p['b'], p['b'])} | "
                f"{tok} | {chars} | {obs}{note} | {hangul} |"
            )
    lines += [
        "",
        "'범위 겹침'은 두 모델의 관측 글자/s가 반복 3회의 최소~최대에서 겹친다는 뜻이다. "
        + (
            f"관측 글자/s로 매긴 순위가 4절의 환산 순위와 다른 점은 {', '.join(moved)}이다."
            if moved
            else "관측 글자/s로 매긴 순위는 모든 점에서 4절의 환산 순위와 같다."
        ),
    ]
    return lines


def section_checks(summary: dict) -> list[str]:
    inter = summary.get("checks", {}).get("interference")
    if not inter:
        return []
    lines = [
        "",
        "## 9. 측정 조건 점검: 두 서버 동시 실행의 간섭",
        "",
        f"{NAMES.get(inter['model'])}를 점검 커널에서 GPU 한 장 단독으로 잰 점(반복 1)과, 본 측정에서 다른 GPU에 "
        "다른 모델 서버가 함께 돈 상태로 잰 점(반복 3의 중앙값)을 비교했다. CPU 4개를 두 서버가 나눠 쓴다. "
        + inter["note"],
        "",
        "| 프로파일 | 동시성 | 단독 tokens/s | 동시 tokens/s | 동시/단독 | 단독 TTFT p95 | 동시 TTFT p95 |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for r in inter["points"]:
        lines.append(
            f"| {PROFILE_NAMES[r['profile']]} | {r['concurrency']} | {fmt(r['tok_per_s_solo'])} | "
            f"{fmt(r['tok_per_s_shared'])} | {r['tok_per_s_ratio']:.2f} | {fmt(r['ttft_p95_solo'], 2)} | "
            f"{fmt(r['ttft_p95_shared'], 2)} |"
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
    if summary:
        body += (
            section_rankings(summary)
            + section_capacity(summary)
            + section_cost(summary)
            + section_server(summary, tok)
            + section_observed(summary)
            + section_checks(summary)
        )
    models()  # 설정의 라이선스 검사
    return "\n".join(head + body) + "\n"


def main() -> None:
    OUT.write_text(render(), encoding="utf-8")
    print(f"저장: {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
