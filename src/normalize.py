"""Deterministic Markdown stripper: removes formatting, keeps content.

Main mode (latex="keep"): strips headers, emphasis, list markers, code fences,
inline-code backticks, blockquotes, horizontal rules, table pipes and link
syntax. Code inside fences and math (LaTeX) are left exactly as written.

Sensitivity mode (latex="convert"): additionally turns LaTeX math into plain
text (e.g. \\frac{a}{b} -> a/b, \\sqrt{2} -> √2), closer to what RM-Bench's
plain rewrites do for math.
"""

import re

from pylatexenc.latex2text import LatexNodes2Text

FENCE = re.compile(r"^\s*(```|~~~)")
# Math spans, protected from emphasis stripping. Order matters: $$ before $.
MATH = re.compile(
    r"\$\$.+?\$\$"
    r"|\\\[.+?\\\]"
    r"|\\\(.+?\\\)"
    r"|(?<![\\$\w])\$(?=\S)[^$\n]+?(?<=\S)\$(?![\w$])",
    re.S,
)
INLINE_CODE = re.compile(r"(`+)(.+?)\1", re.S)

HEADER = re.compile(r"^(\s{0,3})#{1,6}\s+(.*?)(\s+#+\s*)?$")
SETEXT = re.compile(r"^\s{0,3}(=+|-+)\s*$")
HRULE = re.compile(r"^\s{0,3}([-*_])(\s*\1){2,}\s*$")
BLOCKQUOTE = re.compile(r"^\s{0,3}>\s?")
BULLET = re.compile(r"^\s*[-*+]\s+(\[[ xX]\]\s+)?")
NUMBERED = re.compile(r"^\s*\d{1,3}[.)]\s+")
TABLE_SEP = re.compile(r"^\s*\|?\s*:?-+:?\s*(\|\s*:?-+:?\s*)+\|?\s*$")
TABLE_ROW = re.compile(r"^\s*\|.*\|\s*$")

IMAGE = re.compile(r"!\[([^\]]*)\]\(([^)\s]+)[^)]*\)")
LINK = re.compile(r"\[([^\]]+)\]\(([^)\s]+)[^)]*\)")
# Not after a word character or ")": keeps 10**(n-1) and F**k in unfenced text (Nov 10 fix).
BOLD_STAR = re.compile(r"(?<![\w)\]])\*\*(?=\S)(.+?)(?<=\S)\*\*(?![\w(])", re.S)
BOLD_UNDER = re.compile(r"(?<!\w)__(?=[^\s_])(.+?)(?<=[^\s_])__(?!\w)", re.S)  # leaves ____ blanks alone; __init__ kept below
STRIKE = re.compile(r"~~(?=\S)(.+?)(?<=\S)~~", re.S)
ITALIC_STAR = re.compile(r"(?<![\w*])\*(?=[^\s*])(.+?)(?<=[^\s*])\*(?![\w*])")
# Opening _ only at line start or after a space or bracket: keeps '_' and sum_(k=0) in unfenced text (Nov 10 fix).
ITALIC_UNDER = re.compile(r"(?<![^\s(\[])_(?=[^\s_])(.+?)(?<=[^\s_])_(?!\w)")

_latex = LatexNodes2Text(math_mode="text", strict_latex_spaces=True)


def _protect(text, pattern, store, transform=lambda m: m.group(0), mark="\x00"):
    def repl(m):
        store.append(transform(m))
        return f"{mark}{len(store) - 1}{mark}"

    return pattern.sub(repl, text)


def _restore(text, store, mark="\x00"):
    # Placeholders can nest (math inside inline code), so loop.
    while mark in text:
        text = re.sub(f"{mark}(\\d+){mark}", lambda m: store[int(m.group(1))], text)
    return text


def _latex_to_text(span):
    out = _latex.latex_to_text(span)
    return re.sub(r"[ \t]+", " ", out).strip()


def _strip_inline(line, latex):
    store = []
    if latex == "convert":
        line = _protect(line, MATH, store, lambda m: _latex_to_text(m.group(0)))
    else:
        line = _protect(line, MATH, store)
    line = _protect(line, INLINE_CODE, store, lambda m: m.group(2))
    line = IMAGE.sub(lambda m: f"{m.group(1)} ({m.group(2)})" if m.group(1) else m.group(2), line)
    line = LINK.sub(lambda m: m.group(1) if m.group(1) == m.group(2) else f"{m.group(1)} ({m.group(2)})", line)
    for _ in range(2):  # handles ***bold italic*** and nesting
        line = BOLD_STAR.sub(r"\1", line)
        line = BOLD_UNDER.sub(lambda m: m.group(0) if re.fullmatch(r"[a-z0-9_]+", m.group(1)) else m.group(1), line)
        line = STRIKE.sub(r"\1", line)
        line = ITALIC_STAR.sub(r"\1", line)
        line = ITALIC_UNDER.sub(r"\1", line)
    return _restore(line, store)


def _table_cells(line):
    cells = [c.strip() for c in line.strip().strip("|").split("|")]
    return ", ".join(c for c in cells if c)


def normalize(text, latex="keep"):
    """Strip Markdown formatting from `text`. latex: "keep" or "convert"."""
    if latex not in ("keep", "convert"):
        raise ValueError("latex must be 'keep' or 'convert'")
    text = text.replace("\x00", "").replace("\x01", "")  # reserved for placeholders

    # Split into fenced code and prose first, so code is never touched.
    segments, buf, in_code = [], [], False
    for line in text.split("\n"):
        if FENCE.match(line):
            segments.append((in_code, buf))
            buf, in_code = [], not in_code
        else:
            buf.append(line)
    segments.append((in_code, buf))

    # Display math can span lines: protect it as a whole before going line by line.
    store, lines = [], []
    for is_code, seg in segments:
        if is_code:
            lines += [(True, l) for l in seg]
            continue
        chunk = "\n".join(seg)
        if latex == "convert":
            chunk = _protect(chunk, MATH, store, lambda m: _latex_to_text(m.group(0)), mark="\x01")
        else:
            chunk = _protect(chunk, MATH, store, mark="\x01")
        lines += [(False, l) for l in chunk.split("\n")]

    # Pipes make a table only if the answer has a separator line such as |---|---|;
    # otherwise |x| + |y| is plain-text math and stays as written (Nov 10 fix).
    has_table = any(TABLE_SEP.match(l) for is_code, l in lines if not is_code)

    out, prev = [], ""
    for is_code, line in lines:
        if is_code:
            out.append(line)  # code is kept verbatim
            continue
        if HRULE.match(line) or TABLE_SEP.match(line):
            continue
        if SETEXT.match(line) and prev.strip():
            continue
        line = BLOCKQUOTE.sub("", line)
        m = HEADER.match(line)
        if m:
            line = m.group(2)
        if has_table and TABLE_ROW.match(line):
            line = _table_cells(line)
        line = NUMBERED.sub("", line)
        line = BULLET.sub("", line)
        emphasized = line.lstrip().startswith(("*", "_"))
        line = _strip_inline(line, latex).rstrip()
        if emphasized:  # e.g. "**1. Pizza**" -> "1. Pizza" -> "Pizza"
            line = NUMBERED.sub("", line)
        out.append(line)
        prev = line

    text = _restore("\n".join(out), store, mark="\x01")
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def has_markdown(text):
    """True if `text` contains Markdown formatting that normalize() would remove."""
    return normalize(text) != re.sub(r"\n{3,}", "\n\n", "\n".join(l.rstrip() for l in text.split("\n"))).strip()
