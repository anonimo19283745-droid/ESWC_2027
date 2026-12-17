from __future__ import annotations

from config import TABLES


def num(v, nd=2):
    return f"{v:.{nd}f}".replace("-", "$-$")


def write(name: str, columns: str, lines: list[str]):
    TABLES.mkdir(parents=True, exist_ok=True)
    body = "\n".join([rf"\begin{{tabular}}{{{columns}}}", r"\toprule", *lines, r"\bottomrule", r"\end{tabular}", ""])
    (TABLES / f"{name}.tex").write_text(body, encoding="utf-8", newline="\n")
    print(f"tables/{name}.tex\n{body}")
