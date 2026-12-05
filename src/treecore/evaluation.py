from decimal import Decimal

from fractions import Fraction

import re

def numeric_answer(text):
    text = text.strip().replace(" ", "")
    latex = re.fullmatch(r"\\(?:d?frac)\{([+-]?\d+)\}\{([+-]?\d+)\}", text)
    if latex:
        return Fraction(int(latex[1]), int(latex[2]))
    if re.fullmatch(r"[+-]?\d+/[+-]?\d+", text):
        return Fraction(text)
    if not re.fullmatch(r"[+-]?(?:\d+|\d{1,3}(?:,\d{3})+)(?:\.\d+)?", text):
        raise ValueError("Not a supported scalar numeric answer")
    return Fraction(Decimal(text.replace(",", "")))

def last_boxed(text):
    start = text.rfind(r"\boxed{")
    if start < 0:
        return None
    start += len(r"\boxed{")
    depth = 1
    for i in range(start, len(text)):
        if text[i] == "{":
            depth += 1
        elif text[i] == "}":
            depth -= 1
            if depth == 0:
                return text[start:i]
    return None
