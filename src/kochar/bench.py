"""vLLM OpenAI 호환 서버 부하 측정 (스트리밍). 결과는 요청 단위 원자료까지 JSON 하나에 남긴다.

  python -m kochar.bench --model-key qwen3-4b --served qwen3-4b \
      --out reports/bench/raw/RUN/qwen3-4b.json

동시성 c마다 클라이언트 c개가 쉬지 않고 요청을 보낸다(closed loop). 한 점에서 보내는 요청 수는
max(c × requests_per_client, min_requests)다(configs/profiles.yaml). 반복은 바깥 고리라서
반복 1이 모든 프로파일·동시성을 한 바퀴 돈 뒤 반복 2가 돈다.

요청마다 기록하는 값
  ttft_s: 요청을 보낸 뒤 내용이 있는 첫 조각이 올 때까지 (역할만 담긴 첫 조각은 세지 않는다)
  e2e_s: 마지막 조각까지
  prompt_tokens, completion_tokens: 서버가 돌려준 usage
  out_chars, out_nonspace, out_hangul: 생성 텍스트의 글자 수 (NFC)
"""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import time
from pathlib import Path

import httpx

from kochar.chars import char_stats
from kochar.config import model, profiles
from kochar.data import read_jsonl
from kochar.prompts import BUDGET, PROMPTS

SAMPLE_TEXTS = 2
SAMPLE_CHARS = 600
# 예열 (집계 안 함): 프로파일마다 (요청 수, 동시성).
# Triton attention 커널 JIT 컴파일을 측정 전에 끝내 둔다
WARMUP = {"classify": (16, 16), "rag": (4, 4), "summary": (4, 4)}


def percentile(values: list[float], q: float) -> float:
    """최근접 순위(nearest-rank) 분위수. q는 0~100."""
    if not values:
        raise ValueError("빈 목록")
    if not 0 < q <= 100:
        raise ValueError("q는 (0, 100]")
    s = sorted(values)
    return s[max(0, math.ceil(q / 100 * len(s)) - 1)]


def n_requests(c: int, cfg: dict) -> int:
    return max(c * cfg["requests_per_client"], cfg["min_requests"])


def payload(served: str, content: str, max_tokens: int, template_kwargs: dict | None) -> dict:
    body = {
        "model": served,
        "messages": [{"role": "user", "content": content}],
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "ignore_eos": True,  # vLLM 확장: 출력 길이를 max_tokens로 고정
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    if template_kwargs:
        body["chat_template_kwargs"] = template_kwargs
    return body


async def one_request(client: httpx.AsyncClient, url: str, body: dict, t_origin: float) -> dict:
    t0 = time.perf_counter()
    rec: dict = {"t_start_s": t0 - t_origin, "ttft_s": None, "error": None}
    pieces: list[str] = []
    usage = None
    try:
        async with client.stream("POST", url, json=body) as r:
            if r.status_code != 200:
                rec["error"] = f"HTTP {r.status_code}: {(await r.aread())[:200]!r}"
                return rec
            async for line in r.aiter_lines():
                if not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                if data == "[DONE]":
                    break
                obj = json.loads(data)
                if obj.get("usage"):
                    usage = obj["usage"]
                for ch in obj.get("choices") or []:
                    piece = (ch.get("delta") or {}).get("content")
                    if piece:
                        if rec["ttft_s"] is None:
                            rec["ttft_s"] = time.perf_counter() - t0
                        pieces.append(piece)
    except (httpx.HTTPError, json.JSONDecodeError) as e:
        rec["error"] = f"{type(e).__name__}: {e}"[:300]
        return rec
    rec["e2e_s"] = time.perf_counter() - t0
    text = "".join(pieces)
    st = char_stats(text)
    rec.update(
        text=text,
        prompt_tokens=(usage or {}).get("prompt_tokens"),
        completion_tokens=(usage or {}).get("completion_tokens"),
        out_chars=st["chars"],
        out_nonspace=st["nonspace"],
        out_hangul=st["hangul"],
    )
    if rec["ttft_s"] is None:
        rec["error"] = "내용 조각 없음"
    return rec


def summarize(recs: list[dict], wall_s: float) -> dict:
    ok = [r for r in recs if not r["error"]]
    out: dict = {"n": len(recs), "ok": len(ok), "errors": len(recs) - len(ok), "wall_s": wall_s}
    if not ok:
        return out
    ttft = [r["ttft_s"] for r in ok]
    e2e = [r["e2e_s"] for r in ok]
    tpot = [
        (r["e2e_s"] - r["ttft_s"]) / (r["completion_tokens"] - 1)
        for r in ok
        if (r["completion_tokens"] or 0) > 1
    ]
    out_tok = sum(r["completion_tokens"] or 0 for r in ok)
    out_chars = sum(r["out_chars"] for r in ok)
    out.update(
        prompt_tokens=sum(r["prompt_tokens"] or 0 for r in ok),
        input_chars=sum(r["input_chars"] for r in ok),
        output_tokens=out_tok,
        output_chars=out_chars,
        output_hangul=sum(r["out_hangul"] for r in ok),
        req_per_s=len(ok) / wall_s,
        output_tok_per_s=out_tok / wall_s,
        output_chars_per_s_observed=out_chars / wall_s,
        ttft_p50_s=percentile(ttft, 50),
        ttft_p95_s=percentile(ttft, 95),
        ttft_max_s=max(ttft),
        e2e_p50_s=percentile(e2e, 50),
        e2e_p95_s=percentile(e2e, 95),
        tpot_p50_s=percentile(tpot, 50) if tpot else None,
    )
    return out


async def run_point(
    client: httpx.AsyncClient, url: str, bodies: list[tuple[dict, dict]], concurrency: int
) -> tuple[list[dict], float]:
    """bodies: (프롬프트 메타, 요청 본문). 클라이언트 c개가 목록을 앞에서부터 나눠 가진다."""
    it = iter(range(len(bodies)))
    recs: list[dict] = []
    t_origin = time.perf_counter()

    async def worker() -> None:
        for i in it:  # 이벤트 루프 하나에서 도므로 공유 반복자를 그대로 써도 된다
            meta, body = bodies[i]
            rec = await one_request(client, url, body, t_origin)
            rec.update(prompt_idx=meta["idx"], input_chars=meta["input_chars"])
            # 생성 텍스트는 점마다 처음 끝난 2건만 앞부분을 남긴다 (출력 내용 확인용)
            text = rec.pop("text", None)
            if text is not None and len(recs) < SAMPLE_TEXTS:
                rec["out_text_sample"] = text[:SAMPLE_CHARS]
            recs.append(rec)

    await asyncio.gather(*(worker() for _ in range(concurrency)))
    return recs, time.perf_counter() - t_origin


async def bench(args) -> dict:
    pcfg = profiles()
    m = model(args.model_key)
    budget = json.loads(BUDGET.read_text(encoding="utf-8"))["models"][args.model_key]
    names = args.profiles or list(pcfg["profiles"])
    pools = {n: read_jsonl(PROMPTS / f"{n}.jsonl") for n in names}
    cursor = {n: 0 for n in names}
    url = args.base_url.rstrip("/") + "/chat/completions"
    result = {
        "model_key": args.model_key,
        "hf_id": m["hf_id"],
        "revision": m["revision"],
        "served": args.served,
        "tp": args.tp if args.tp is not None else m["tp"],
        "gpu": args.gpu,
        "dtype": args.dtype,
        "server_args": args.server_args,
        "started_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "output_ratio_source": json.loads(BUDGET.read_text(encoding="utf-8"))[
            "output_ratio_source"
        ],
        "output_tokens_per_1000": budget["output_tokens_per_1000"],
        "points": [],
        "skipped": [],
    }

    def take(name: str, n: int) -> list[dict]:
        pool = pools[name]
        out = [pool[(cursor[name] + k) % len(pool)] for k in range(n)]
        cursor[name] += n
        return out

    limits = httpx.Limits(max_connections=256, max_keepalive_connections=256)
    async with httpx.AsyncClient(timeout=httpx.Timeout(args.timeout), limits=limits) as client:
        for name in names:
            mt = budget["profiles"][name]["max_tokens"]
            n_warm, c_warm = WARMUP.get(name, (2, 2))
            warm = [
                (p, payload(args.served, p["content"], mt, m.get("chat_template_kwargs")))
                for p in take(name, n_warm)
            ]
            await run_point(client, url, warm, c_warm)
        for rep in range(1, args.repeats + 1):
            for name in names:
                cfg = pcfg["profiles"][name]
                mt = budget["profiles"][name]["max_tokens"]
                for c in args.concurrency or cfg["concurrency"]:
                    key = {"profile": name, "concurrency": c, "repeat": rep}
                    if args.deadline and time.time() > args.deadline:
                        result["skipped"].append({**key, "reason": "deadline"})
                        continue
                    prompts = take(name, n_requests(c, cfg))
                    bodies = [
                        (p, payload(args.served, p["content"], mt, m.get("chat_template_kwargs")))
                        for p in prompts
                    ]
                    recs, wall = await run_point(client, url, bodies, c)
                    s = summarize(recs, wall)
                    result["points"].append(
                        {**key, "max_tokens": mt, "summary": s, "requests": recs}
                    )
                    print(
                        f"[{args.model_key}] r{rep} {name} c={c}: n={s['n']} err={s['errors']} "
                        f"wall {wall:.1f}s out {s.get('output_tok_per_s', 0):.1f} tok/s "
                        f"ttft p95 {s.get('ttft_p95_s', float('nan')):.2f}s",
                        flush=True,
                    )
                    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
                    Path(args.out).write_text(json.dumps(result, ensure_ascii=False) + "\n")
    result["finished_at"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    return result


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--base-url", default="http://localhost:8000/v1")
    p.add_argument("--model-key", required=True, help="configs/models.yaml 키")
    p.add_argument("--served", required=True, help="vLLM --served-model-name")
    p.add_argument("--out", required=True)
    p.add_argument("--profiles", nargs="*", help="기본: 전부")
    p.add_argument("--concurrency", nargs="*", type=int, help="기본: 프로파일 설정")
    p.add_argument("--repeats", type=int, default=profiles()["repeats"])
    p.add_argument("--tp", type=int, default=None, help="기록용 (기본: 모델 설정)")
    p.add_argument("--gpu", default="", help="기록용 GPU 이름")
    p.add_argument("--dtype", default="", help="기록용 서버 dtype")
    p.add_argument("--server-args", default="", help="기록용 vLLM 인자")
    p.add_argument(
        "--deadline", type=float, default=0, help="이 epoch 초를 넘기면 남은 점을 건너뛴다"
    )
    p.add_argument("--timeout", type=float, default=3600)
    args = p.parse_args()
    result = asyncio.run(bench(args))
    Path(args.out).write_text(json.dumps(result, ensure_ascii=False) + "\n")
    print(f"저장: {args.out} ({len(result['points'])}점, 건너뜀 {len(result['skipped'])})")


if __name__ == "__main__":
    main()
