"""Math-answer canonicalization. `cluster_answers` is the batch API;
`MathCanonicalizer` is the incremental analog. Both expose a {raw ->
canonical} mapping. Also re-exports `math_correct(pred, gold)`."""

import re
from fractions import Fraction
from functools import lru_cache

try:
    from sympy import simplify
    from sympy.parsing.latex import parse_latex
    HAS_SYMPY = True
except ImportError:
    HAS_SYMPY = False


# --- Lexical normalization ---------------------------------------------------

def normalize_latex(text):
    if not text:
        return ""
    text = text.strip().rstrip(".")
    text = text.strip("$").strip()
    for src, dst in (("\\dfrac", "\\frac"), ("\\tfrac", "\\frac"),
                     ("\\dbinom", "\\binom"), ("\\tbinom", "\\binom"),
                     ("\\geq", "\\ge"), ("\\leq", "\\le"), ("\\neq", "\\ne"),
                     ("\\cdot", "")):
        text = text.replace(src, dst)
    for cmd in ("\\displaystyle", "\\textstyle", "\\left", "\\right",
                "\\,", "\\;", "\\:", "\\!", "\\bigl", "\\bigr",
                "\\Bigl", "\\Bigr", "\\qquad", "\\quad"):
        text = text.replace(cmd, "")
    text = re.sub(r"\^?\{?\\circ\}?", "", text)
    text = text.replace("°", "")
    text = re.sub(r"\s*=\s*", "=", text)
    text = re.sub(r"\s+", "", text).lower()
    text = re.sub(r"\{(\w)\}", r"\1", text)
    text = re.sub(r"\\(?=\d)", "", text)
    return text


def strip_lhs(text):
    m = re.match(r"^(.+?)(?<![<>!=])=(?!=)(.+)$", text, re.DOTALL)
    return m.group(2).strip() if m else text


def canon(s):
    """Deterministic lex canonical form (no equivalence detection)."""
    if s is None:
        return None
    return strip_lhs(normalize_latex(s))


# --- Math equivalence (math_correct) -----------------------------------------

def _sympy_friendly(s):
    return re.sub(r"\\(sqrt|cbrt)(\w)", r"\\\1{\2}", s)


def _sympy_equal(a, b):
    if not HAS_SYMPY:
        return None
    try:
        ea = parse_latex(_sympy_friendly(a))
        eb = parse_latex(_sympy_friendly(b))
        if ea.free_symbols or eb.free_symbols:
            return None
        return bool(simplify(ea - eb) == 0)
    except Exception:
        return None


_FRAC_RE = re.compile(r"\\frac\{?(-?\d+)\}?\{?(-?\d+)\}?")


def _try_fraction(s):
    if not s:
        return None
    s = re.sub(r"\s+", "", s.replace("\\dfrac", "\\frac").replace("\\tfrac", "\\frac"))
    m = _FRAC_RE.fullmatch(s)
    if m:
        try:
            return Fraction(int(m.group(1)), int(m.group(2)))
        except ZeroDivisionError:
            return None
    try:
        return Fraction(s).limit_denominator(10**12)
    except (ValueError, ZeroDivisionError):
        return None


def _set_equal(a, b):
    if "," not in a or "," not in b:
        return False
    pa = sorted(x for x in re.split(r",\s*", a.strip("()[]{}")) if x)
    pb = sorted(x for x in re.split(r",\s*", b.strip("()[]{}")) if x)
    return bool(pa) and pa == pb


def _canonicalize_single_var(s):
    no_cmd = re.sub(r"\\[a-zA-Z]+", "", s)
    letters = set(re.findall(r"[a-zA-Z]", no_cmd))
    if len(letters) != 1:
        return s
    v = letters.pop()
    out, i = [], 0
    while i < len(s):
        if s[i] == "\\" and i + 1 < len(s) and s[i + 1].isalpha():
            j = i + 1
            while j < len(s) and s[j].isalpha():
                j += 1
            out.append(s[i:j])
            i = j
        elif s[i] == v:
            out.append("\x00")
            i += 1
        else:
            out.append(s[i])
            i += 1
    return "".join(out)


def _split_multicase(s):
    if not s:
        return [s]
    parts = [p.strip() for p in re.split(r"\n+", s) if p.strip()]
    blocks = re.findall(r"\$([^$]+)\$", s)
    if len(parts) == 1 and len(blocks) >= 2:
        return [b.strip() for b in blocks]
    out = []
    for p in parts:
        out.append(p)
        idx = p.find("(")
        if idx > 0:
            head = p[:idx].strip()
            if head:
                out.append(head)
                out.append(head.strip("$").strip())
    return out


@lru_cache(maxsize=200000)
def _math_correct_cached(pred, gold):
    np_ = normalize_latex(pred)
    pred_set = {np_, strip_lhs(np_)}
    gold_set = set()
    for gc in _split_multicase(gold):
        ng = normalize_latex(gc)
        gold_set.add(ng)
        gold_set.add(strip_lhs(ng))
    for cp in pred_set:
        for tg in gold_set:
            if cp == tg:
                return True
            if _sympy_equal(cp, tg) is True:
                return True
            fa, fg = _try_fraction(cp), _try_fraction(tg)
            if fa is not None and fg is not None and fa == fg:
                return True
            if _set_equal(cp, tg):
                return True
            if _canonicalize_single_var(cp) == _canonicalize_single_var(tg) and cp != tg:
                if re.search(r"[a-zA-Z]", re.sub(r"\\[a-zA-Z]+", "", cp)):
                    return True
    return False


def math_correct(pred, gold):
    """Semantic equivalence between a predicted answer and gold; True/False."""
    if pred is None:
        return False
    if not isinstance(pred, str):
        pred = str(pred)
    if not isinstance(gold, str):
        gold = str(gold)
    return _math_correct_cached(pred, gold)


# --- Public API: cluster / canonicalize --------------------------------------

def cluster_answers(raw_answers, gold):
    """Bucket raws into math-equivalent clusters; pick a canonical per cluster.

    Returns `(mapping, canonical_gold)` where mapping[raw] is the canonical
    string for every non-None raw in `raw_answers`. The gold-equivalent
    cluster (if any) maps to `canon(gold)`; other clusters map to the
    lex-min `canon(member)` across the cluster.
    """
    canonical_gold = canon(gold)
    unique = list(dict.fromkeys(a for a in raw_answers if a is not None))

    clusters = []
    for ans in unique:
        for cl in clusters:
            if math_correct(ans, cl[0]):
                cl.append(ans)
                break
        else:
            clusters.append([ans])

    mapping = {}
    for cl in clusters:
        gold_cluster = any(math_correct(m, gold) for m in cl)
        canonical = canonical_gold if gold_cluster else min(canon(m) for m in cl)
        for m in cl:
            mapping[m] = canonical
    return mapping, canonical_gold


class MathCanonicalizer:
    """Incremental cluster_answers: maintain (clusters, mapping) as answers arrive.

    `.add(raw)` returns the current canonical for `raw`. The mapping for
    previously-added answers may change when a new answer:
      * joins a cluster that was non-gold and turns out to be gold-equivalent
        (entire cluster re-maps to canonical_gold), or
      * becomes the new lex-min `canon(member)` of a non-gold cluster
        (entire cluster re-maps to the new canonical).

    `.mapping` is the live raw -> canonical dict; callers that need a
    consistent final mapping should query it AFTER all answers are added,
    or re-derive parsed_math_answer fields at write time.
    """

    def __init__(self, gold, seed=()):
        self.gold = gold
        self.canonical_gold = canon(gold)
        self.clusters = []
        self.cluster_canonical = []
        self.gold_cluster_idx = None
        self.mapping = {}
        for a in seed:
            self.add(a)

    def _recanon_cluster(self, idx):
        cl = self.clusters[idx]
        if idx == self.gold_cluster_idx:
            canonical = self.canonical_gold
        else:
            canonical = min(canon(m) for m in cl)
        if canonical != self.cluster_canonical[idx]:
            self.cluster_canonical[idx] = canonical
            for m in cl:
                self.mapping[m] = canonical

    def add(self, raw):
        if raw is None:
            return None
        if raw in self.mapping:
            return self.mapping[raw]

        for i, cl in enumerate(self.clusters):
            if math_correct(raw, cl[0]):
                cl.append(raw)
                if self.gold_cluster_idx is None and math_correct(raw, self.gold):
                    self.gold_cluster_idx = i
                self.mapping[raw] = self.cluster_canonical[i]
                self._recanon_cluster(i)
                return self.mapping[raw]

        # new cluster
        self.clusters.append([raw])
        idx = len(self.clusters) - 1
        is_gold = math_correct(raw, self.gold)
        if is_gold:
            self.gold_cluster_idx = idx
            canonical = self.canonical_gold
        else:
            canonical = canon(raw)
        self.cluster_canonical.append(canonical)
        self.mapping[raw] = canonical
        return canonical


# Stateless alias for `canon`; the pipeline runs equivalence detection
# through cluster_answers, not through per-answer parsing.
def parse_math_answer(raw):
    return canon(raw)
