import json
import statistics

import pytest

from kochar import analyze
from kochar.config import ROOT, load_yaml


def test_point_metrics_converts_tokens_to_chars():
    s = {
        "ok": 4,
        "output_tok_per_s": 60.0,
        "output_chars": 900,
        "output_hangul": 600,
        "wall_s": 10.0,
        "req_per_s": 1.0,
        "ttft_p50_s": 0.1,
        "ttft_p95_s": 0.2,
        "e2e_p95_s": 1.0,
        "tpot_p50_s": 0.05,
    }
    m = analyze.point_metrics(s, out_ratio=600.0)
    assert m["chars_per_s"] == pytest.approx(100.0)  # 60 토큰/s ÷ 0.6 토큰/자
    assert m["chars_per_s_observed"] == pytest.approx(90.0)  # 환산값과 별개로 센 값
    assert m["hangul_per_s_observed"] == pytest.approx(60.0)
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


def _point(tok, chars, observed, hangul):
    def s(v):
        return {"median": v, "min": v * 0.95, "max": v * 1.05}

    return {
        "output_tok_per_s": s(tok),
        "chars_per_s": s(chars),
        "chars_per_s_observed": s(observed),
        "hangul_per_s_observed": s(hangul),
    }


def test_pair_ratios():
    pts = {
        "A": _point(100.0, 150.0, 200.0, 90.0),
        "B": _point(98.0, 225.0, 210.0, 180.0),
    }
    [p] = analyze.pair_ratios(pts)
    assert (p["a"], p["b"]) == ("B", "A")  # 환산 글자/s가 높은 쪽이 앞
    assert p["ratio"]["output_tok_per_s"] == pytest.approx(0.98)
    assert p["ratio"]["chars_per_s"] == pytest.approx(1.5)
    assert p["ratio"]["chars_per_s_observed"] == pytest.approx(1.05)
    assert p["ratio"]["hangul_per_s_observed"] == pytest.approx(2.0)
    assert p["observed_ranges_overlap"]
    pts["B"] = _point(98.0, 225.0, 400.0, 180.0)
    assert not analyze.pair_ratios(pts)[0]["observed_ranges_overlap"]


def test_p95_is_max_only_when_requests_are_few():
    def raw(p95, mx):
        summary = {
            "n": 4,
            "ok": 4,
            "errors": 0,
            "wall_s": 10.0,
            "prompt_tokens": 40,
            "output_tokens": 40,
            "output_chars": 60,
            "output_hangul": 50,
            "output_tok_per_s": 4.0,
            "ttft_p95_s": p95,
            "ttft_max_s": mx,
        }
        return {
            "points": [{"profile": "rag", "concurrency": 1, "max_tokens": 10, "summary": summary}]
        }

    assert analyze.aggregate_model(raw(2.0, 2.0), 600.0)["rag"]["1"]["ttft_p95_is_max"]
    assert not analyze.aggregate_model(raw(2.0, 2.1), 600.0)["rag"]["1"]["ttft_p95_is_max"]


@pytest.mark.parametrize("key", sorted(load_yaml("runs.yaml")["main"]))
def test_committed_observed_rates_match_request_records(key):
    """summary.json의 관측 글자/s를 요청별 원자료의 글자 수에서 다시 계산해 맞춘다."""
    summary = json.loads(analyze.OUT.read_text(encoding="utf-8"))["models"][key]["profiles"]
    raw = json.loads(
        (ROOT / load_yaml("runs.yaml")["main"][key]["raw"]).read_text(encoding="utf-8")
    )
    rates: dict = {}
    for p in raw["points"]:
        for name, field in [
            ("chars_per_s_observed", "out_chars"),
            ("hangul_per_s_observed", "out_hangul"),
        ]:
            total = sum(r[field] for r in p["requests"] if not r["error"])
            rates.setdefault((p["profile"], str(p["concurrency"]), name), []).append(
                total / p["summary"]["wall_s"]
            )
    assert len(rates) == 2 * 15
    for (prof, c, name), vals in rates.items():
        assert summary[prof][c][name]["median"] == pytest.approx(statistics.median(vals))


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
