import asyncio
import json
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest

from kochar import bench

sys.path.insert(0, str(Path(__file__).parent))
import fake_server  # noqa: E402


def test_percentile_nearest_rank():
    v = [5.0, 1.0, 3.0, 2.0, 4.0]
    assert bench.percentile(v, 50) == 3.0
    assert bench.percentile(v, 95) == 5.0
    assert bench.percentile(v, 100) == 5.0
    assert bench.percentile([7.0], 95) == 7.0
    with pytest.raises(ValueError):
        bench.percentile([], 50)


def test_n_requests():
    cfg = {"requests_per_client": 3, "min_requests": 16}
    assert [bench.n_requests(c, cfg) for c in (1, 4, 8, 64)] == [16, 16, 24, 192]


def test_payload_fixes_output_length():
    body = bench.payload("m", "안녕", 7, {"enable_thinking": False})
    assert body["max_tokens"] == 7 and body["ignore_eos"] is True
    assert body["stream_options"] == {"include_usage": True}
    assert body["chat_template_kwargs"] == {"enable_thinking": False}
    assert "chat_template_kwargs" not in bench.payload("m", "안녕", 7, None)


def _bodies(n, max_tokens):
    metas = [{"idx": i, "input_chars": 10 + i} for i in range(n)]
    return [(m, bench.payload("m", "가" * m["input_chars"], max_tokens, None)) for m in metas]


async def _run(url, bodies, c):
    async with httpx.AsyncClient(timeout=30) as client:
        return await bench.run_point(client, url + "/chat/completions", bodies, c)


def test_run_point_against_fake_server():
    srv, url = fake_server.start(delay=0.002)
    try:
        recs, wall = asyncio.run(_run(url, _bodies(6, 5), 3))
    finally:
        srv.shutdown()
    assert len(recs) == 6 and wall > 0
    assert sorted(r["prompt_idx"] for r in recs) == list(range(6))
    for r in recs:
        assert r["error"] is None
        assert r["completion_tokens"] == 5
        assert r["out_chars"] == 5 * len(fake_server.TOKEN) and r["out_hangul"] == r["out_chars"]
        assert r["prompt_tokens"] == r["input_chars"]
        assert 0 < r["ttft_s"] < r["e2e_s"]
    s = bench.summarize(recs, wall)
    assert s["ok"] == 6 and s["errors"] == 0
    assert s["output_tokens"] == 30
    assert s["output_tok_per_s"] == pytest.approx(30 / wall)
    assert s["ttft_p95_s"] <= s["e2e_p95_s"]
    assert s["tpot_p50_s"] > 0


def test_errors_are_counted_not_raised():
    srv, url = fake_server.start(delay=0.0, fail_every=2)
    try:
        recs, wall = asyncio.run(_run(url, _bodies(4, 3), 1))
    finally:
        srv.shutdown()
    s = bench.summarize(recs, wall)
    assert s["errors"] == 2 and s["ok"] == 2
    assert all(r["error"].startswith("HTTP 500") for r in recs if r["error"])


def test_closed_loop_keeps_concurrency():
    """클라이언트 c개가 동시에 돈다: 지연이 같으면 c=4가 c=1보다 4배 가깝게 빨라야 한다."""
    srv, url = fake_server.start(delay=0.01)
    try:
        _, wall1 = asyncio.run(_run(url, _bodies(8, 5), 1))
        _, wall4 = asyncio.run(_run(url, _bodies(8, 5), 4))
    finally:
        srv.shutdown()
    assert wall4 < wall1 / 2.5


def _setup_pools(tmp_path, monkeypatch):
    prompts = tmp_path / "prompts"
    prompts.mkdir()
    for name in ("classify", "rag", "summary"):
        rows = [
            {"idx": i, "id": str(i), "content": "가" * 20, "input_chars": 20} for i in range(50)
        ]
        (prompts / f"{name}.jsonl").write_text(
            "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
        )
    budget = tmp_path / "profile_tokens.json"
    budget.write_text(
        json.dumps(
            {
                "output_ratio_source": "minwon/answer",
                "models": {
                    "kanana-2.1b": {
                        "output_tokens_per_1000": 600.0,
                        "profiles": {n: {"max_tokens": 3} for n in ("classify", "rag", "summary")},
                    }
                },
            }
        )
    )
    monkeypatch.setattr(bench, "PROMPTS", prompts)
    monkeypatch.setattr(bench, "BUDGET", budget)


def _args(url, out, **kw):
    base = dict(
        base_url=url,
        model_key="kanana-2.1b",
        served="m",
        out=str(out),
        profiles=["classify", "rag"],
        concurrency=[1, 2],
        repeats=2,
        tp=None,
        gpu="fake",
        dtype="fp16",
        server_args="",
        deadline=0,
        timeout=30,
    )
    base.update(kw)
    return SimpleNamespace(**base)


def test_bench_end_to_end(tmp_path, monkeypatch):
    _setup_pools(tmp_path, monkeypatch)
    srv, url = fake_server.start(delay=0.001)
    out = tmp_path / "raw.json"
    try:
        res = asyncio.run(bench.bench(_args(url, out)))
    finally:
        srv.shutdown()
    # 반복 2 × 프로파일 2 × 동시성 2
    assert len(res["points"]) == 8 and not res["skipped"]
    assert [p["repeat"] for p in res["points"]] == [1] * 4 + [2] * 4
    assert res["tp"] == 1 and res["output_tokens_per_1000"] == 600.0
    p = res["points"][0]
    assert p["profile"] == "classify" and p["concurrency"] == 1 and p["max_tokens"] == 3
    assert len(p["requests"]) == 16  # max(1 × 3, 16)
    # 같은 프로파일 안에서 프롬프트를 겹치지 않게 앞에서부터 돌려 쓴다 (예열 다음부터)
    n_warm = bench.WARMUP["classify"][0]
    assert sorted(r["prompt_idx"] for r in p["requests"]) == list(range(n_warm, n_warm + 16))
    # 생성 텍스트 표본은 점마다 2건만
    samples = [r for r in p["requests"] if "out_text_sample" in r]
    assert len(samples) == bench.SAMPLE_TEXTS
    assert samples[0]["out_text_sample"] == fake_server.TOKEN * 3
    assert all("text" not in r for r in p["requests"])
    assert json.loads(out.read_text())["points"][-1]["repeat"] == 2


def test_bench_deadline_skips(tmp_path, monkeypatch):
    _setup_pools(tmp_path, monkeypatch)
    srv, url = fake_server.start(delay=0.0)
    try:
        res = asyncio.run(bench.bench(_args(url, tmp_path / "r.json", deadline=time.time() - 1)))
    finally:
        srv.shutdown()
    assert res["points"] == [] and len(res["skipped"]) == 8
