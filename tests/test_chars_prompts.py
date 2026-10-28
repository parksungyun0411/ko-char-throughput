import unicodedata

import pytest

from kochar import chars, config, prompts


def test_nfd_counts_like_nfc():
    s = "한국어 글자"
    nfd = unicodedata.normalize("NFD", s)
    assert len(nfd) > len(s)
    assert chars.count_chars(nfd) == chars.count_chars(s) == 6


def test_char_stats():
    st = chars.char_stats("가나 abc\n다")
    assert st == {"chars": 8, "nonspace": 6, "hangul": 3}


def test_truncate():
    assert chars.truncate_chars("가나다 라", 4) == "가나다"
    assert chars.truncate_chars("가나다라", 10) == "가나다라"


def test_fill_exact_length():
    out = prompts.fill("머리\n", ["가" * 50, "나" * 50], "\n꼬리", 60)
    assert chars.count_chars(out) == 60
    assert out.startswith("머리\n가") and out.endswith("\n꼬리")
    # 첫 부분이 모자라면 빈 줄 뒤에 다음 부분을 잇는다
    out = prompts.fill("", ["가" * 5, "나" * 50], "", 10)
    assert out == "가" * 5 + "\n\n" + "나" * 3


def test_fill_raises_when_short():
    with pytest.raises(ValueError):
        prompts.fill("", ["가" * 5], "", 10)


def test_output_budget():
    assert prompts.output_budget(300, 669.0) == 201
    assert prompts.output_budget(10, 403.0) == 4
    assert prompts.output_budget(1, 100.0) == 1


def test_models_config():
    ms = config.models()
    assert set(ms) == {"qwen3-4b", "kanana-2.1b", "midm-mini", "kanana-8b", "ax4-light"}
    for key, m in ms.items():
        assert len(m["revision"]) == 40, key
        # T4 15GB: fp16 가중치(2바이트 × 파라미터)가 14GB를 넘으면 두 장에 나눠야 한다
        assert m["tp"] == (2 if m["params_b"] * 2 > 14 else 1), key
    assert "exaone" not in " ".join(m["hf_id"].lower() for m in ms.values())


def test_profiles_config():
    p = config.profiles()
    assert {n: (c["input_chars"], c["output_chars"]) for n, c in p["profiles"].items()} == {
        "classify": (300, 10),
        "rag": (3000, 300),
        "summary": (6000, 600),
    }
    for c in p["profiles"].values():
        assert {1, 4, 16, 64} <= set(c["concurrency"])
    assert p["repeats"] >= 3
