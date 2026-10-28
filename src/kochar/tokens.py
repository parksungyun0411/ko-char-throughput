"""토크나이저만으로 재는 "한국어 1,000자당 토큰 수" (GPU 불필요).

  python -m kochar.tokens download   # 토크나이저·config 파일만 받는다 (가중치는 받지 않는다)
  python -m kochar.tokens measure    # → reports/tokens/tokens_per_1000.{json,md}

토큰 수는 특수 토큰(BOS 등) 없이 본문만 센다. 채팅 템플릿이 요청마다 붙이는 토큰은 따로 잰다.
1,000자당 토큰은 묶음 합계로 낸다(1000 × 토큰 합 / 글자 합).
짧은 문장이 많은 대화체도 글자 수만큼 가중된다.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from kochar.chars import count_chars
from kochar.config import ROOT, models
from kochar.data import TEXTS, read_jsonl

HF_DIR = ROOT / "data" / "hf"
OUT = ROOT / "reports" / "tokens"
ALLOW = [
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "vocab.json",
    "merges.txt",
    "chat_template.jinja",
    "chat_template.json",
    "config.json",
    "generation_config.json",
]
SOURCES = {
    "minwon": ["question", "answer"],
    "klue": ["context", "question"],
    "chat": ["question", "answer"],
}
# 템플릿 덧붙임을 잴 때 쓰는 사용자 발화 (내용은 상관없다)
PROBE = "서울시 민원 처리 기간은 보통 얼마나 걸리나요?"


def local_dir(key: str) -> Path:
    return HF_DIR / key


def download() -> None:
    from huggingface_hub import snapshot_download

    for key, m in models(include_tokenizer_only=True).items():
        path = snapshot_download(
            m["hf_id"], revision=m["revision"], allow_patterns=ALLOW, local_dir=local_dir(key)
        )
        files = sorted(p.name for p in Path(path).iterdir() if p.is_file())
        print(key, m["hf_id"], files)


def load_tokenizer(key: str):
    from transformers import AutoTokenizer

    from kochar import compat

    compat.apply()  # kanana-1.5-2.1b config 검증 우회
    return AutoTokenizer.from_pretrained(local_dir(key))


def percentile(values: list[float], q: float) -> float:
    """최근접 순위(nearest-rank) 분위수. q는 0~100."""
    if not values:
        raise ValueError("빈 목록")
    s = sorted(values)
    k = max(0, -(-len(s) * q // 100) - 1)
    return s[int(k)]


def ratio_stats(tok, texts: list[str]) -> dict:
    """묶음 합계 1,000자당 토큰 + 문서별 분포 (20자 이상 문서만)."""
    enc = tok(texts, add_special_tokens=False)["input_ids"]
    n_tok = [len(e) for e in enc]
    n_chr = [count_chars(t) for t in texts]
    per_doc = [1000 * t / c for t, c in zip(n_tok, n_chr, strict=True) if c >= 20]
    out = {
        "docs": len(texts),
        "chars": sum(n_chr),
        "tokens": sum(n_tok),
        "tokens_per_1000": 1000 * sum(n_tok) / sum(n_chr),
    }
    if per_doc:
        out.update(
            per_doc_p10=percentile(per_doc, 10),
            per_doc_p50=percentile(per_doc, 50),
            per_doc_p90=percentile(per_doc, 90),
        )
    return out


def template_overhead(tok, kwargs: dict | None) -> dict:
    """사용자 발화 하나에 채팅 템플릿이 덧붙이는 토큰 수 (생성 프롬프트 포함)."""
    msgs = [{"role": "user", "content": PROBE}]
    ids = tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=True, **(kwargs or {}))
    if isinstance(ids, dict) or hasattr(ids, "keys"):
        ids = ids["input_ids"]
    body = len(tok(PROBE, add_special_tokens=False)["input_ids"])
    return {"with_template": len(ids), "body": body, "overhead": len(ids) - body}


def tokenizer_fingerprint(key: str) -> str:
    """tokenizer.json의 model(어휘·병합 규칙)과 added_tokens 해시. 같으면 같은 토크나이저로 본다."""
    tj = json.loads((local_dir(key) / "tokenizer.json").read_text(encoding="utf-8"))
    core = {"model": tj.get("model"), "added_tokens": tj.get("added_tokens")}
    blob = json.dumps(core, sort_keys=True, ensure_ascii=False).encode()
    return hashlib.sha256(blob).hexdigest()[:16]


def model_shape(key: str) -> dict:
    """config.json의 층·헤드 수와 fp16 KV 캐시 바이트/토큰.

    KV 바이트/토큰 = 2(K·V) × 층 × KV 헤드 × head_dim × 2바이트.
    """
    cfg = json.loads((local_dir(key) / "config.json").read_text(encoding="utf-8"))
    head_dim = cfg.get("head_dim") or cfg["hidden_size"] // cfg["num_attention_heads"]
    layers, kv_heads = cfg["num_hidden_layers"], cfg["num_key_value_heads"]
    return {
        "max_position_embeddings": cfg.get("max_position_embeddings"),
        "num_hidden_layers": layers,
        "hidden_size": cfg["hidden_size"],
        "num_key_value_heads": kv_heads,
        "head_dim": head_dim,
        "kv_bytes_per_token_fp16": 2 * layers * kv_heads * head_dim * 2,
    }


def measure() -> dict:
    texts = {
        src: {
            role: [r["text"] for r in read_jsonl(TEXTS / f"{src}.jsonl") if r["role"] == role]
            for role in roles
        }
        for src, roles in SOURCES.items()
    }
    result = {"char_unit": "NFC 정규화 뒤 공백·줄바꿈 포함 문자 수", "probe": PROBE, "models": {}}
    for key, m in models(include_tokenizer_only=True).items():
        tok = load_tokenizer(key)
        entry = {
            "hf_id": m["hf_id"],
            "revision": m["revision"],
            "vocab_size": len(tok),
            "fingerprint": tokenizer_fingerprint(key),
            "shape": model_shape(key),
            "template": template_overhead(tok, m.get("chat_template_kwargs")),
            "texts": {},
        }
        for src, roles in texts.items():
            entry["texts"][src] = {role: ratio_stats(tok, ts) for role, ts in roles.items()}
        result["models"][key] = entry
        t = entry["texts"]
        print(
            f"{key:14s} vocab {entry['vocab_size']:>7d}  "
            + "  ".join(
                f"{s}/{r} {t[s][r]['tokens_per_1000']:.0f}" for s in SOURCES for r in SOURCES[s]
            )
        )
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "tokens_per_1000.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=1) + "\n", encoding="utf-8"
    )
    return result


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("step", choices=["download", "measure"])
    args = p.parse_args()
    download() if args.step == "download" else measure()


if __name__ == "__main__":
    main()
