import pytest

from kochar import analyze


def test_point_metrics_converts_tokens_to_chars():
    s = {
        "ok": 4,
        "output_tok_per_s": 60.0,
        "output_chars_per_s_observed": 90.0,
        "req_per_s": 1.0,
        "ttft_p50_s": 0.1,
        "ttft_p95_s": 0.2,
        "e2e_p95_s": 1.0,
        "tpot_p50_s": 0.05,
    }
    m = analyze.point_metrics(s, out_ratio=600.0)
    assert m["chars_per_s"] == pytest.approx(100.0)  # 60 토큰/s ÷ 0.6 토큰/자
    assert m["chars_per_s_observed"] == 90.0
    assert analyze.point_metrics({"ok": 0}, 600.0)["chars_per_s"] is None


def test_spread():
    assert analyze.spread([3.0, 1.0, 2.0]) == {"median": 2.0, "min": 1.0, "max": 3.0, "n": 3}
    assert analyze.spread([None])["n"] == 0


def test_capacity_requires_every_repeat_under_sla():
    pts = {
        "1": {"ttft_p95_by_repeat": [0.2, 0.3, 0.25]},
        "4": {"ttft_p95_by_repeat": [0.8, 0.9, 1.1]},  # 한 번이라도 넘으면 탈락
        "16": {"ttft_p95_by_repeat": [0.7, 0.6, 0.9]},
        "64": {"ttft_p95_by_repeat": [3.0, 3.1, 2.9]},
    }
    assert analyze.capacity(pts, 1.0) == 16
    assert analyze.capacity(pts, 0.1) == 0
    assert analyze.capacity(pts, 10.0) == 64


def test_rank_flips():
    rows = {
        # A가 토큰은 더 빠르지만 토큰당 글자가 적어 글자/s는 느리다
        "A": {"tok": 120.0, "chars": 170.0, "tok_rng": (118, 122), "chars_rng": (167, 173)},
        "B": {"tok": 100.0, "chars": 230.0, "tok_rng": (99, 101), "chars_rng": (228, 232)},
        "C": {"tok": 90.0, "chars": 120.0, "tok_rng": (89, 91), "chars_rng": (119, 121)},
    }
    flips = analyze.rank_flips(rows)
    assert [(f["faster_in_tokens"], f["faster_in_chars"]) for f in flips] == [("A", "B")]
    f = flips[0]
    assert f["tok_ratio"] == pytest.approx(1.2)
    assert f["chars_ratio"] == pytest.approx(230 / 170)
    assert not f["chars_gap_under_10pct"] and not f["chars_ranges_overlap"]


def test_parse_vllm_log(tmp_path):
    log = tmp_path / "v.log"
    log.write_text(
        "INFO ... GPU KV cache size: 37,984 tokens\n"
        "INFO ... Maximum concurrency for 8,192 tokens per request: 4.64x\n"
    )
    assert analyze.parse_vllm_log(log) == {
        "kv_cache_tokens": 37984,
        "max_concurrency_at": 8192,
        "max_concurrency": 4.64,
    }
    assert analyze.parse_vllm_log(tmp_path / "없음.log") == {}
