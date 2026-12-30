"""부하 측정 원자료 집계 → reports/bench/summary.json.

  python -m kochar.analyze

configs/runs.yaml에 적힌 원자료만 읽는다(점검 커널 결과는 넣지 않는다). 정의는 docs/method.md.
반복 3회의 값은 중앙값·최소·최대로 남긴다.
"""

from __future__ import annotations

import itertools
import json
import re
import statistics
from pathlib import Path

from kochar.config import ROOT, load_yaml, models, profiles

OUT = ROOT / "reports" / "bench" / "summary.json"
RATIOS = ROOT / "reports" / "tokens" / "tokens_per_1000.json"
METRICS = [
    "output_tok_per_s",
    "chars_per_s",
    "chars_per_s_observed",
    "hangul_per_s_observed",
    "req_per_s",
    "ttft_p50_s",
    "ttft_p95_s",
    "e2e_p95_s",
    "tpot_p50_s",
]
# 모델 쌍의 배율을 내는 처리량. chars_per_s만 환산값이고 나머지는 잰 값이다
RATES = ["output_tok_per_s", "chars_per_s", "chars_per_s_observed", "hangul_per_s_observed"]


def spread(values: list[float]) -> dict:
    vals = [v for v in values if v is not None]
    if not vals:
        return {"median": None, "min": None, "max": None, "n": 0}
    return {
        "median": statistics.median(vals),
        "min": min(vals),
        "max": max(vals),
        "n": len(vals),
    }


def point_metrics(summary: dict, out_ratio: float) -> dict:
    """한 측정점 요약에 글자/s를 더한다. out_ratio는 그 모델의 출력 기준 1,000자당 토큰.

    chars_per_s는 tokens/s를 out_ratio로 환산한 값, *_observed는 실제 생성 글자 수로 낸 값이다.
    """
    if not summary.get("ok"):
        return {k: None for k in METRICS}
    m = {k: summary.get(k) for k in METRICS if k in summary}
    m["chars_per_s"] = summary["output_tok_per_s"] * 1000 / out_ratio
    m["chars_per_s_observed"] = summary["output_chars"] / summary["wall_s"]
    m["hangul_per_s_observed"] = summary["output_hangul"] / summary["wall_s"]
    return m


def parse_vllm_log(path: Path) -> dict:
    """vLLM 로그에서 KV 캐시 토큰 수와 '요청당 최대 동시성'을 찾는다. 없으면 빈 dict."""
    if not path.exists():
        return {}
    text = path.read_text(encoding="utf-8", errors="replace")
    out = {}
    m = re.findall(r"GPU KV cache size: ([\d,]+) tokens", text)
    if m:
        out["kv_cache_tokens"] = int(m[-1].replace(",", ""))
    m = re.findall(r"Maximum concurrency for ([\d,]+) tokens per request: ([\d.]+)x", text)
    if m:
        out["max_concurrency_at"] = int(m[-1][0].replace(",", ""))
        out["max_concurrency"] = float(m[-1][1])
    return out


def aggregate_model(raw: dict, out_ratio: float) -> dict:
    """(프로파일, 동시성)별로 반복을 모은다."""
    groups: dict[tuple[str, int], list[dict]] = {}
    for p in raw["points"]:
        groups.setdefault((p["profile"], p["concurrency"]), []).append(p)
    out: dict[str, dict] = {}
    for (prof, c), pts in sorted(groups.items(), key=lambda kv: (kv[0][0], kv[0][1])):
        per_rep = [point_metrics(p["summary"], out_ratio) for p in pts]
        ok = [p["summary"] for p in pts if p["summary"].get("ok")]
        tok = sum(s["output_tokens"] for s in ok)
        chars = sum(s["output_chars"] for s in ok)
        n_ok = sum(s["ok"] for s in ok)
        entry = {
            "repeats": len(pts),
            "max_tokens": pts[0]["max_tokens"],
            "requests": sum(s["n"] for s in (p["summary"] for p in pts)),
            "errors": sum(p["summary"]["errors"] for p in pts),
            "prompt_tokens_mean": (sum(s["prompt_tokens"] for s in ok) / n_ok) if n_ok else None,
            "observed_chars_per_token": chars / tok if tok else None,
            "observed_hangul_share": (sum(s["output_hangul"] for s in ok) / chars)
            if chars
            else None,
            "ttft_p95_by_repeat": [m["ttft_p95_s"] for m in per_rep],
            # 요청이 20건보다 적으면 최근접 순위 p95는 그 반복의 최댓값이다
            "ttft_p95_is_max": bool(ok) and all(s["ttft_p95_s"] == s["ttft_max_s"] for s in ok),
        }
        for k in METRICS:
            entry[k] = spread([m.get(k) for m in per_rep])
        out.setdefault(prof, {})[str(c)] = entry
    return out


def capacity(points: dict, sla: float) -> int:
    """반복 모두 p95 TTFT < sla인 가장 큰 동시성. 하나도 없으면 0. 측정점 사이는 보간하지 않는다."""
    best = 0
    for c, e in points.items():
        reps = e["ttft_p95_by_repeat"]
        if reps and all(v is not None and v < sla for v in reps):
            best = max(best, int(c))
    return best


def rank_flips(rows: dict[str, dict]) -> list[dict]:
    """tokens/s로는 A > B인데 글자/s로는 A < B인 쌍.

    rows: 모델 → {"tok": tokens/s 중앙값, "chars": 글자/s 중앙값, "tok_rng", "chars_rng"}.
    글자/s 차이가 10% 미만이거나 반복 범위가 겹치면 표시한다.
    """
    flips = []
    keys = sorted(rows)
    for a in keys:
        for b in keys:
            ra, rb = rows[a], rows[b]
            if ra["tok"] > rb["tok"] and ra["chars"] < rb["chars"]:
                gap = rb["chars"] / ra["chars"] - 1
                overlap = ra["chars_rng"][1] >= rb["chars_rng"][0]
                flips.append(
                    {
                        "faster_in_tokens": a,
                        "faster_in_chars": b,
                        "tok_ratio": ra["tok"] / rb["tok"],
                        "chars_ratio": rb["chars"] / ra["chars"],
                        "chars_gap_under_10pct": gap < 0.10,
                        "chars_ranges_overlap": overlap,
                    }
                )
    return flips


def pair_ratios(points: dict[str, dict]) -> list[dict]:
    """같은 측정점의 모델 쌍마다 처리량 중앙값의 배율 (a / b). a는 환산 글자/s가 높은 쪽.

    points: 모델 → aggregate_model의 한 칸. 관측 글자/s의 반복 범위가 겹치면 표시한다.
    """
    order = sorted(points, key=lambda k: -points[k]["chars_per_s"]["median"])
    out = []
    for a, b in itertools.combinations(order, 2):
        pa, pb = points[a], points[b]
        oa, ob = pa["chars_per_s_observed"], pb["chars_per_s_observed"]
        out.append(
            {
                "a": a,
                "b": b,
                "ratio": {r: pa[r]["median"] / pb[r]["median"] for r in RATES},
                "observed_ranges_overlap": oa["min"] <= ob["max"] and ob["min"] <= oa["max"],
            }
        )
    return out


def interference(cfg: dict) -> dict:
    """같은 모델을 GPU 한 장 단독(solo)과 두 서버 동시(shared)로 잰 공통 측정점의 비율."""
    solo = json.loads((ROOT / cfg["solo_raw"]).read_text(encoding="utf-8"))
    shared = json.loads((ROOT / cfg["shared_raw"]).read_text(encoding="utf-8"))

    def by_point(raw: dict) -> dict:
        out: dict[tuple[str, int], list[dict]] = {}
        for p in raw["points"]:
            out.setdefault((p["profile"], p["concurrency"]), []).append(p["summary"])
        return out

    a, b = by_point(solo), by_point(shared)
    rows = []
    for key in sorted(set(a) & set(b)):
        med = {
            m: (
                statistics.median(s[m] for s in a[key]),
                statistics.median(s[m] for s in b[key]),
            )
            for m in ("output_tok_per_s", "ttft_p95_s")
        }
        rows.append(
            {
                "profile": key[0],
                "concurrency": key[1],
                "solo_repeats": len(a[key]),
                "shared_repeats": len(b[key]),
                "tok_per_s_solo": med["output_tok_per_s"][0],
                "tok_per_s_shared": med["output_tok_per_s"][1],
                "tok_per_s_ratio": med["output_tok_per_s"][1] / med["output_tok_per_s"][0],
                "ttft_p95_solo": med["ttft_p95_s"][0],
                "ttft_p95_shared": med["ttft_p95_s"][1],
            }
        )
    return {"model": cfg["model"], "note": cfg.get("note", ""), "points": rows}


def analyze() -> dict:
    runs = load_yaml("runs.yaml")
    ratios = json.loads(RATIOS.read_text(encoding="utf-8"))["models"]
    pcfg = profiles()
    src, role = pcfg["output_ratio_source"]
    price = load_yaml("price.yaml")
    ms = models()
    result: dict = {
        "output_ratio_source": f"{src}/{role}",
        "price": price,
        "sla_ttft_s": pcfg["sla_ttft_s"],
        "models": {},
    }
    for key, run in (runs.get("main") or {}).items():
        raw = json.loads((ROOT / run["raw"]).read_text(encoding="utf-8"))
        out_ratio = ratios[key]["texts"][src][role]["tokens_per_1000"]
        assert abs(out_ratio - raw["output_tokens_per_1000"]) < 1e-6, key
        tp = raw["tp"]
        log = parse_vllm_log(ROOT / run["log"]) if run.get("log") else {}
        if "kv_cache_tokens" in log:
            ctx_ratio = ratios[key]["texts"]["klue"]["context"]["tokens_per_1000"]
            log["kv_cache_chars_klue"] = log["kv_cache_tokens"] * 1000 / ctx_ratio
        agg = aggregate_model(raw, out_ratio)
        entry = {
            "tp": tp,
            "n_gpu": tp,
            "kernel": run.get("kernel"),
            "params_b": ms[key]["params_b"],
            "output_tokens_per_1000": out_ratio,
            "server": log,
            "skipped": raw.get("skipped", []),
            "profiles": agg,
            "capacity": {},
            "cost": {},
        }
        for prof, pts in agg.items():
            entry["capacity"][prof] = {str(s): capacity(pts, s) for s in pcfg["sla_ttft_s"]}
            cost = {}
            for c, e in pts.items():
                cps = e["chars_per_s"]["median"]
                if cps:
                    gpu_h = tp * 1e6 / (cps * 3600)
                    cost[c] = {
                        "gpu_hours_per_1m_chars": gpu_h,
                        "usd_per_1m_chars_assumed": gpu_h * price["assumed_usd_per_gpu_hour"],
                    }
            entry["cost"][prof] = cost
        result["models"][key] = entry

    # 순위 뒤집힘: 같은 구성(TP) 안에서만 비교
    flips = {}
    for tp in sorted({e["tp"] for e in result["models"].values()}):
        group = {k: e for k, e in result["models"].items() if e["tp"] == tp}
        for prof in pcfg["profiles"]:
            for c in pcfg["profiles"][prof]["concurrency"]:
                rows, points = {}, {}
                for k, e in group.items():
                    pt = e["profiles"].get(prof, {}).get(str(c))
                    if pt and pt["output_tok_per_s"]["median"]:
                        points[k] = pt
                        rows[k] = {
                            "tok": pt["output_tok_per_s"]["median"],
                            "chars": pt["chars_per_s"]["median"],
                            "tok_rng": (
                                pt["output_tok_per_s"]["min"],
                                pt["output_tok_per_s"]["max"],
                            ),
                            "chars_rng": (pt["chars_per_s"]["min"], pt["chars_per_s"]["max"]),
                        }
                if len(rows) >= 2:
                    flips[f"tp{tp}/{prof}/c{c}"] = {
                        "by_tokens": sorted(rows, key=lambda k: -rows[k]["tok"]),
                        "by_chars": sorted(rows, key=lambda k: -rows[k]["chars"]),
                        "by_chars_observed": sorted(
                            points, key=lambda k: -points[k]["chars_per_s_observed"]["median"]
                        ),
                        "flips": rank_flips(rows),
                        "pairs": pair_ratios(points),
                    }
    result["rankings"] = flips
    result["checks"] = {}
    inter = (runs.get("checks") or {}).get("interference")
    if inter:
        result["checks"]["interference"] = interference(inter)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(result, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(f"저장: {OUT.relative_to(ROOT)} (모델 {len(result['models'])}개)")
    return result


def main() -> None:
    analyze()


if __name__ == "__main__":
    main()
