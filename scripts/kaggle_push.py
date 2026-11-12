"""Kaggle 커널 묶음을 만들어 올린다.

  python scripts/kaggle_push.py <slug> --hours 2.5 [--dry-run]

kaggle/plans/<slug>.sh(실행 계획, run_model 호출 목록)를 kaggle/kernel_template.py에 넣어
kaggle/build/<slug>/{run.py,kernel-metadata.json}을 만들고 T4 두 장으로 올린다.
--hours는 커널 안의 마감 시각이다. 마감을 넘기면 kochar.bench가 남은 측정점을 건너뛴다.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
USER = os.environ.get("KAGGLE_USER", "seongyunpark0411")
KAGGLE = os.environ.get("KAGGLE", str(Path.home() / ".local/bin/kaggle"))
VLLM_VERSION = "0.30.0"
# 줄 처음이나 ; & | ( 뒤에 오고, 뒤에 PID 없이 끝나는 wait
BARE_WAIT = re.compile(r"(?:^|[;&|(])\s*wait\s*(?:$|[;&|)#])", re.MULTILINE)


def render(plan: str, slug: str, hours: float) -> str:
    """커널 템플릿의 자리표시자를 채운 run.py 본문."""
    if '"""' in plan:
        raise ValueError("계획 파일에 큰따옴표 세 개를 쓸 수 없다")
    if BARE_WAIT.search(plan):
        raise ValueError(
            "계획 파일에 인자 없는 wait를 쓸 수 없다. 백그라운드 nvidia-smi dmon까지 기다려 "
            "커널이 끝나지 않는다. 기다릴 PID를 적는다"
        )
    src = (ROOT / "kaggle" / "kernel_template.py").read_text(encoding="utf-8")
    return (
        src.replace("__SLUG__", slug)
        .replace("__HOURS_S__", str(int(hours * 3600)))
        .replace("__VLLM__", VLLM_VERSION)
        .replace("__PLAN__", plan.strip())
    )


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("slug")
    p.add_argument("--hours", type=float, required=True)
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args()

    plan = (ROOT / "kaggle" / "plans" / f"{args.slug}.sh").read_text(encoding="utf-8")
    run = render(plan, args.slug, args.hours)
    out = ROOT / "kaggle" / "build" / args.slug
    out.mkdir(parents=True, exist_ok=True)
    (out / "run.py").write_text(run, encoding="utf-8")
    meta = {
        "id": f"{USER}/{args.slug}",
        "title": args.slug,
        "code_file": "run.py",
        "language": "python",
        "kernel_type": "script",
        "is_private": True,
        "enable_gpu": True,
        "enable_internet": True,
        "dataset_sources": [f"{USER}/ko-char-throughput-bundle"],
        "competition_sources": [],
        "kernel_sources": [],
        "model_sources": [],
    }
    (out / "kernel-metadata.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print(f"{out}/run.py")
    if not args.dry_run:
        subprocess.run(
            [KAGGLE, "kernels", "push", "-p", str(out), "--accelerator", "NvidiaTeslaT4"],
            check=True,
        )


if __name__ == "__main__":
    main()
