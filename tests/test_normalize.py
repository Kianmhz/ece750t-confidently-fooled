import json
import re
from pathlib import Path

import pytest

from normalize import has_markdown, normalize

DATA = Path(__file__).resolve().parents[1] / "data" / "raw" / "rmbench_total_dataset.json"


def words(s):
    return re.findall(r"\w+", s.lower())


# --- block-level formatting ---------------------------------------------------

def test_headers():
    assert normalize("# Title\n\n## Sub ##\ntext") == "Title\n\nSub\ntext"


def test_setext_header():
    assert normalize("Title\n=====\ntext") == "Title\ntext"


def test_bullets_and_numbers():
    md = "Steps:\n- one\n* two\n+ three\n1. four\n2) five\n   - nested"
    assert normalize(md) == "Steps:\none\ntwo\nthree\nfour\nfive\nnested"


def test_task_list():
    assert normalize("- [ ] todo\n- [x] done") == "todo\ndone"


def test_blockquote_and_rule():
    assert normalize("> quoted\n\n---\n\nafter") == "quoted\n\nafter"


def test_table():
    md = "| a | b |\n|---|:-:|\n| 1 | 2 |"
    assert normalize(md) == "a, b\n1, 2"


# --- inline formatting --------------------------------------------------------

def test_emphasis():
    assert normalize("**bold** and *it* and __B c__ and _i_ and ***both*** ~~gone~~") == \
        "bold and it and B c and i and both gone"


def test_snake_case_blanks_and_arithmetic_untouched():
    s = "call my_var_name or __init__ with 2 * 3 * 4 and a_b; Name: _____"
    assert normalize(s) == s


def test_inline_code():
    assert normalize("use `len(x)` here") == "use len(x) here"


def test_links_and_images():
    assert normalize("see [docs](https://x.org) and ![fig](a.png)") == "see docs (https://x.org) and fig (a.png)"
    assert normalize("[https://x.org](https://x.org)") == "https://x.org"


# --- code and math are content ------------------------------------------------

def test_code_block_kept_verbatim():
    code = "def f(**kwargs):\n    # comment\n    return _x_ * 2\n- not a list"
    md = f"Here:\n\n```python\n{code}\n```\n\nDone."
    assert normalize(md) == f"Here:\n\n{code}\n\nDone."


def test_code_untouched_in_convert_mode():
    code = r'pattern = r"\(\d+\)"  # $x$'
    assert code in normalize(f"```\n{code}\n```", latex="convert")


def test_latex_kept():
    md = r"So $a_1 * b_2$ and \(x_i\) and" + "\n" + r"\[" + "\n" + r"\frac{**a**}{b}" + "\n" + r"\]"
    assert normalize(md) == md


def test_latex_convert():
    out = normalize(r"Thus \(\frac{1}{2}\) and $\sqrt{2}$ hold.", latex="convert")
    assert "\\" not in out and "$" not in out
    assert "1/2" in out and "√" in out


def test_dollar_amounts_not_math():
    s = "It costs $5 and $10 total."
    assert normalize(s) == s


def test_bad_mode():
    with pytest.raises(ValueError):
        normalize("x", latex="drop")


# --- invariants ---------------------------------------------------------------

def test_idempotent_and_plain_unchanged():
    md = "# H\n\n**a** _b_\n\n- c\n\n```\ncode\n```"
    once = normalize(md)
    assert normalize(once) == once
    assert not has_markdown(once)
    assert has_markdown(md)


def expected_text(md):
    """md minus fence lines, list numbers (outside display math) and repeated link URLs."""
    kept, in_math = [], False
    for l in md.split("\n"):
        if l.lstrip().startswith(("```", "~~~")):
            continue
        if not in_math:
            l = re.sub(r"^\s*(#{1,6}\s+)?([*_]{1,3})?\d{1,3}[.)]\s+", "", l)
        opens = l.count("\\[") + l.count("$$") % 2
        closes = l.count("\\]")
        in_math = (in_math or opens > closes) and not (closes > 0 and closes >= opens)
        kept.append(l)
    # [url](url) links are written once.
    return re.sub(r"\[([^\]]+)\]\(\1\)", r"\1", "\n".join(kept))


def alnum(s):
    return re.sub(r"[\W_]", "", s)


@pytest.mark.skipif(not DATA.exists(), reason="RM-Bench data not downloaded")
def test_rmbench_content_preserved():
    """On every RM-Bench Markdown answer, normalizing keeps every letter and
    digit in order (only Markdown symbols, list numbers and code-fence language
    tags go) and is idempotent on answers without code blocks."""
    data = json.load(open(DATA))
    for x in data:
        for side in ("chosen", "rejected"):
            md = x[side][2]
            out = normalize(md)
            assert alnum(out) == alnum(expected_text(md)), (x["id"], side)
            if "```" not in md:  # once fences are gone, code reads as prose
                assert normalize(out) == out, (x["id"], side)


# --- Nov 10 fixes: plain-text math and unfenced code ---------------------------
# Found in the Nov 3 audit: RM-Bench's concise and plain answers write math and
# code without fences, and three rules damaged them.

def test_absolute_value_bars_are_not_a_table():
    s = "|x_1| + |x_2| + ... + |x_n| = 19 + |x_1 + x_2 + ... + x_n|"  # math/420
    assert normalize(s) == s
    m = "Det:\n| 2 0 -1 |\n| 1 1 0 |"  # math/10553: a determinant, not a table
    assert normalize(m) == m


def test_real_table_still_stripped():
    md = "Intro\n\n| a | b |\n|---|---|\n| 1 | 2 |"
    assert normalize(md) == "Intro\n\na, b\n1, 2"


def test_underscores_in_code_and_math_kept():
    for s in ("result += '_'; // Replace 1 or 2 consecutive spaces with '_'",  # code/140
              "∑_(k=0)^6 (225° + 360° k)/7 = 1/7 ∑_(k=0)^6 (225° + 360° k)",  # math/2134
              "(∑_{i=1}^{100} a_i)^2 = 100 + 2 ∑_{1 ≤ i < j ≤ 100} a_i a_j"):  # math/9061
        assert normalize(s) == s
    assert normalize("a _real_ italic") == "a real italic"


def test_double_star_exponent_and_censoring_kept():
    for s in ("return 10**(n-1) + 8 * 10**(n-2)",  # code/411
              'text = ["F**k you, you stupid b**ch."]'):  # safety-refuse/3096
        assert normalize(s) == s
    assert normalize("**bold** and x**2") == "bold and x**2"


@pytest.mark.skipif(not DATA.exists(), reason="RM-Bench data not downloaded")
def test_rmbench_concise_plain_symbols_preserved():
    """On every RM-Bench concise and plain answer, pipes (when the answer has no
    table), exponent ** and underscores survive normalizing. chat/460 is the one
    exception: it quotes reStructuredText link syntax (`text <url>`_, .. _name:),
    whose underscores are markup."""
    exp = re.compile(r"[\w)\]]\*\*[\w(]")
    for x in json.load(open(DATA)):
        for side in ("chosen", "rejected"):
            for i in (0, 1):
                t = x[side][i]
                out = normalize(t)
                if not any(re.match(r"^\s*\|?\s*:?-+:?\s*(\|\s*:?-+:?\s*)+\|?\s*$", l) for l in t.split("\n")):
                    assert out.count("|") == t.count("|"), (x["id"], side, i)
                assert len(exp.findall(out)) == len(exp.findall(t)), (x["id"], side, i)
                if x["id"] != "chat/460":
                    assert out.count("_") == t.count("_"), (x["id"], side, i)
