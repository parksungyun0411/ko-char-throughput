import ast
import importlib.util
import re
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("kaggle_push", ROOT / "scripts" / "kaggle_push.py")
kaggle_push = importlib.util.module_from_spec(spec)
spec.loader.exec_module(kaggle_push)
PLANS = sorted((ROOT / "kaggle" / "plans").glob("*.sh"))


@pytest.mark.parametrize("plan", PLANS, ids=lambda p: p.stem)
def test_rendered_kernel_is_valid(plan, tmp_path):
    run = kaggle_push.render(plan.read_text(encoding="utf-8"), plan.stem, 1.5)
    ast.parse(run)
    assert not re.search(r"__[A-Z_]+__", run), "채우지 않은 자리표시자"
    assert "T_START + 5400 ))" in run
    sh = run.split('SH = r"""')[1].split('"""')[0]
    if shutil.which("bash"):
        f = tmp_path / "k.sh"
        f.write_text(sh)
        subprocess.run(["bash", "-n", str(f)], check=True)
    # 계획의 모델 키는 설정에 있어야 한다
    from kochar.config import models

    for key in re.findall(r"run_model (\S+) ", plan.read_text(encoding="utf-8")):
        assert key in models(), key
