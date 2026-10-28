"""설정 파일 읽기. 셸·Makefile에서는 `python -m kochar.config <모델 키> <필드>`로 값을 꺼낸다."""

from __future__ import annotations

import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
CONFIGS = ROOT / "configs"


def load_yaml(name: str) -> dict:
    return yaml.safe_load((CONFIGS / name).read_text(encoding="utf-8"))


def models(include_tokenizer_only: bool = False) -> dict[str, dict]:
    cfg = load_yaml("models.yaml")
    out = dict(cfg["models"])
    if include_tokenizer_only:
        out.update(cfg.get("tokenizer_only", {}))
    allowed = set(cfg["allowed_licenses"])
    for key, m in out.items():
        if m["license"] not in allowed:
            raise ValueError(f"{key}: 허용하지 않은 라이선스 {m['license']}")
    return out


def model(key: str) -> dict:
    ms = models(include_tokenizer_only=True)
    if key not in ms:
        raise KeyError(f"모르는 모델 키: {key} (configs/models.yaml)")
    return ms[key]


def profiles() -> dict:
    return load_yaml("profiles.yaml")


def main() -> None:
    if len(sys.argv) != 3:
        print("사용법: python -m kochar.config <모델 키> <필드>", file=sys.stderr)
        sys.exit(2)
    print(model(sys.argv[1])[sys.argv[2]])


if __name__ == "__main__":
    main()
