"""글자 수 정의.

이 저장소의 "글자"는 NFC 정규화 뒤의 유니코드 문자 수다.
공백·줄바꿈을 포함한다(한글 문서의 "공백 포함 글자 수").
같은 글자가 조합형(NFD)으로 들어오면 자모 단위로 세어지므로, 세기 전에 항상 NFC로 바꾼다.
"""

from __future__ import annotations

import unicodedata


def normalize(text: str) -> str:
    """NFC 정규화 + 앞뒤 공백 제거."""
    return unicodedata.normalize("NFC", text).strip()


def count_chars(text: str) -> int:
    """공백 포함 글자 수 (NFC 기준)."""
    return len(unicodedata.normalize("NFC", text))


def is_hangul_syllable(ch: str) -> bool:
    """완성형 한글 음절(가~힣)."""
    return "가" <= ch <= "힣"


def char_stats(text: str) -> dict:
    """글자 수, 공백 제외 글자 수, 한글 음절 수."""
    t = unicodedata.normalize("NFC", text)
    return {
        "chars": len(t),
        "nonspace": sum(1 for c in t if not c.isspace()),
        "hangul": sum(1 for c in t if is_hangul_syllable(c)),
    }


def truncate_chars(text: str, n: int) -> str:
    """NFC 기준 앞에서 n글자. 끝의 공백은 지운다(그래서 n보다 짧을 수 있다)."""
    t = unicodedata.normalize("NFC", text)
    return t[:n].rstrip()
