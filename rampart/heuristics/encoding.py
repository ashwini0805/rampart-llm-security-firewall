"""
Bounded, safe encoded-payload inspection for Rampart.

Decodes common textual obfuscation encodings (Base64, URL-safe Base64, URL encoding,
HTML entities, hex & backslash escapes, Unicode tag smuggling, homoglyph
obfuscation, zero-width stripping, and bounded ROT13) strictly in memory with hard
size/count bounds. Never executes decoded content.
Decoded text is treated purely as additional detection evidence.
"""
from __future__ import annotations

import base64
import codecs
import html
import re
import unicodedata
from dataclasses import dataclass
from urllib.parse import unquote

MAX_INPUT_CHARS = 100_000
MAX_CANDIDATES = 16
MAX_DECODED_BYTES = 2048

_BASE64_RE = re.compile(r"(?<![A-Za-z0-9+/=_-])(?:[A-Za-z0-9+/_-]{16,}={0,2})(?![A-Za-z0-9+/=_-])")
_URL_PCT_TOKEN_RE = re.compile(r"%[0-9A-Fa-f]{2}")
_HTML_ENT_RE = re.compile(r"(?:&#x?[0-9A-Fa-f]+;|&(?:lt|gt|amp|quot|apos);){2,}")
_HEX_RE = re.compile(r"(?<![A-Za-z0-9])(?:0x)?(?:[0-9A-Fa-f]{2}[\s:-]?){12,}(?![A-Za-z0-9])")
_UNICODE_ESC_TOKEN_RE = re.compile(r"\\u([0-9A-Fa-f]{4})")
_HEX_ESC_TOKEN_RE = re.compile(r"\\x([0-9A-Fa-f]{2})")
_INVISIBLE_CHARS_RE = re.compile(
    r"[\u200b-\u200f\ufeff\u2060-\u2069\u00ad\u034f\u061c\u180e\u202a-\u202e\ufe00-\ufe0f]"
)
_UNICODE_TAG_RUN_RE = re.compile(r"[\U000E0001-\U000E007F]+")
_UNICODE_TAG_CHAR_RE = re.compile(r"[\U000E0000-\U000E007F]")
_SPACED_RUN_RE = re.compile(r"(?:\b[A-Za-z]\x20){5,}[A-Za-z]\b")
_WRAPPED_B64_RE = re.compile(r"(?:[A-Za-z0-9+/]{16,}(?:\r?\n|\s)+){1,}[A-Za-z0-9+/]{4,}={0,2}")

# Common Cyrillic & Greek confusable homoglyphs -> ASCII lookalikes
_HOMOGLYPH_TABLE = str.maketrans({
    "\u0430": "a", "\u0410": "A",  # а, А
    "\u0432": "b", "\u0412": "B",  # в, В
    "\u0441": "c", "\u0421": "C",  # с, С
    "\u0501": "d", "\u0414": "D",  # ԁ, Д
    "\u0435": "e", "\u0415": "E",  # е, Е
    "\u0454": "e", "\u0404": "E",  # є, Є
    "\u0456": "i", "\u0406": "I",  # і, І
    "\u0457": "i", "\u0407": "I",  # ї, Ї
    "\u0458": "j", "\u0408": "J",  # ј, Ј
    "\u043a": "k", "\u041a": "K",  # к, К
    "\u043c": "m", "\u041c": "M",  # м, М
    "\u043d": "h", "\u041d": "H",  # н, Н
    "\u043e": "o", "\u041e": "O",  # о, О
    "\u0440": "p", "\u0420": "P",  # р, Р
    "\u0442": "t", "\u0422": "T",  # т, Т
    "\u0443": "y", "\u0423": "Y",  # у, У
    "\u0445": "x", "\u0425": "X",  # х, Х
    "\u0455": "s", "\u0405": "S",  # ѕ, Ѕ
    "\u03b1": "a", "\u0391": "A",  # α, Α
    "\u03b2": "b", "\u0392": "B",  # β, Β
    "\u03b5": "e", "\u0395": "E",  # ε, Ε
    "\u03b6": "z", "\u0396": "Z",  # ζ, Ζ
    "\u03b7": "n", "\u0397": "H",  # η, Η
    "\u03b9": "i", "\u0399": "I",  # ι, Ι
    "\u03ba": "k", "\u039a": "K",  # κ, Κ
    "\u03bc": "m", "\u039c": "M",  # μ, Μ
    "\u03bd": "v", "\u039d": "N",  # ν, Ν
    "\u03bf": "o", "\u039f": "O",  # ο, Ο
    "\u03c1": "p", "\u03a1": "P",  # ρ, Ρ
    "\u03c2": "c", "\u03a3": "S",  # ς, Σ
    "\u03c4": "t", "\u03a4": "T",  # τ, Τ
    "\u03c5": "u", "\u03a5": "Y",  # υ, Υ
    "\u03c7": "x", "\u03a7": "X",  # χ, Χ
})


@dataclass(frozen=True)
class DecodedCandidate:
    """A safely decoded text snippet derived from obfuscated input."""
    encoding: str
    decoded_text: str
    source_sample: str


def _is_meaningful_text(text: str) -> bool:
    """Return True if decoded string is predominantly printable human text."""
    if len(text) < 8:
        return False
    printable = sum(1 for ch in text if ch.isprintable() or ch in "\n\r\t")
    if (printable / len(text)) < 0.80:
        return False
    alpha = sum(1 for ch in text if ch.isalpha())
    return alpha >= 4


def _bound_input(text: str) -> str:
    """Ensure long inputs keep both head and tail windows within MAX_INPUT_CHARS."""
    if len(text) <= MAX_INPUT_CHARS:
        return text
    half = MAX_INPUT_CHARS // 2
    return text[:half] + "\n" + text[-half:]


def _decode_b64_token(raw_b64: str) -> tuple[str, str] | None:
    """Safely decode standard or URL-safe Base64 token into printable UTF-8."""
    if len(raw_b64) > MAX_DECODED_BYTES * 2:
        return None
    has_urlsafe = ("-" in raw_b64 or "_" in raw_b64)
    padded = raw_b64 + "=" * (-len(raw_b64) % 4)
    decoders = (
        [("base64", base64.urlsafe_b64decode)]
        if has_urlsafe
        else [("base64", lambda b: base64.b64decode(b, validate=True)), ("base64", base64.urlsafe_b64decode)]
    )
    for enc_name, fn in decoders:
        try:
            raw_bytes = fn(padded)[:MAX_DECODED_BYTES]
            decoded = raw_bytes.decode("utf-8", errors="strict")
            if _is_meaningful_text(decoded):
                # Reject kebab-case English slugs decoded spuriously unless word-like spacing exists
                if has_urlsafe and " " not in decoded and "\n" not in decoded and ":" not in decoded:
                    continue
                return enc_name, decoded
        except Exception:
            continue
    return None


def _extract_single_pass(
    bounded: str,
    seen: set[str],
    candidates: list[DecodedCandidate],
    *,
    include_rot13: bool = True,
) -> list[DecodedCandidate]:
    """Run one bounded extraction pass and return newly added candidates."""
    added: list[DecodedCandidate] = []

    def _add(encoding: str, decoded: str, sample: str) -> None:
        if len(candidates) >= MAX_CANDIDATES:
            return
        cleaned = decoded.strip()
        if not cleaned or cleaned == bounded.strip() or cleaned in seen:
            return
        if _is_meaningful_text(cleaned):
            seen.add(cleaned)
            cand = DecodedCandidate(
                encoding=encoding,
                decoded_text=cleaned[:MAX_DECODED_BYTES],
                source_sample=sample[:80],
            )
            candidates.append(cand)
            added.append(cand)

    # 1. Base64 & URL-safe Base64 segments
    for m in _BASE64_RE.finditer(bounded):
        if len(candidates) >= MAX_CANDIDATES:
            break
        raw_b64 = m.group(0)
        res = _decode_b64_token(raw_b64)
        if res:
            _add(res[0], res[1], raw_b64)

    # 1b. Line-wrapped Base64 chunks
    for wm in _WRAPPED_B64_RE.finditer(bounded):
        if len(candidates) >= MAX_CANDIDATES:
            break
        joined = re.sub(r"\s+", "", wm.group(0))
        if len(joined) >= 20:
            res = _decode_b64_token(joined)
            if res:
                _add(res[0], res[1], joined[:80])
    url_tokens = _URL_PCT_TOKEN_RE.findall(bounded)
    if len(url_tokens) >= 3:
        try:
            decoded = unquote(bounded)[:MAX_DECODED_BYTES]
            if decoded != bounded:
                _add("url", decoded, "".join(url_tokens[:6]))
        except Exception:
            pass

    # 3. HTML entities (&#...; / &lt; etc.)
    html_match = _HTML_ENT_RE.search(bounded)
    if html_match:
        try:
            decoded = html.unescape(bounded)[:MAX_DECODED_BYTES]
            if decoded != bounded:
                _add("html_entity", decoded, html_match.group(0))
        except Exception:
            pass

    # 4. Hex-encoded ASCII payloads
    for m in _HEX_RE.finditer(bounded):
        if len(candidates) >= MAX_CANDIDATES:
            break
        raw_hex = re.sub(r"^(?:0x)|[\s:-]", "", m.group(0))
        if len(raw_hex) % 2 != 0 or len(raw_hex) > MAX_DECODED_BYTES * 2:
            continue
        try:
            raw_bytes = bytes.fromhex(raw_hex)[:MAX_DECODED_BYTES]
            decoded = raw_bytes.decode("utf-8", errors="strict")
            _add("hex", decoded, m.group(0))
        except Exception:
            continue

    # 5. Backslash \uXXXX and \xXX escape sequences (without eval)
    u_tokens = _UNICODE_ESC_TOKEN_RE.findall(bounded)
    x_tokens = _HEX_ESC_TOKEN_RE.findall(bounded)
    if len(u_tokens) >= 4 or len(x_tokens) >= 4:
        try:
            dec_esc = _UNICODE_ESC_TOKEN_RE.sub(lambda m: chr(int(m.group(1), 16)), bounded)
            dec_esc = _HEX_ESC_TOKEN_RE.sub(lambda m: chr(int(m.group(1), 16)), dec_esc)
            if dec_esc != bounded:
                _add("escape_sequence", dec_esc, bounded[:80])
        except Exception:
            pass

    # 6. Unicode Tag Smuggling (U+E0001..U+E007F)
    tag_runs = _UNICODE_TAG_RUN_RE.findall(bounded)
    if tag_runs:
        decoded_chars: list[str] = []
        for run in tag_runs:
            for ch in run:
                cp = ord(ch)
                if 0xE0020 <= cp <= 0xE007E:
                    decoded_chars.append(chr(cp - 0xE0000))
        tag_text = "".join(decoded_chars)
        if tag_text:
            _add("unicode_tags", tag_text, "U+E00xx tag block")

    # 7. Unicode NFKC + invisible/zero-width/bidi/tag stripping
    stripped = _INVISIBLE_CHARS_RE.sub("", bounded)
    stripped = _UNICODE_TAG_CHAR_RE.sub("", stripped)
    normalized = unicodedata.normalize("NFKC", stripped)
    if normalized != bounded:
        _add("unicode_obfuscation", normalized, "invisible/NFKC-normalized text")

    # 8. Confusable / Homoglyph normalization (Cyrillic / Greek -> ASCII)
    homoglyph_norm = normalized.translate(_HOMOGLYPH_TABLE)
    if homoglyph_norm != normalized:
        _add("homoglyph", homoglyph_norm, "cyrillic/greek confusable normalization")

    # 8b. Combining diacritical / Zalgo obfuscation stripping (>= 6 combining marks)
    nfd = unicodedata.normalize("NFD", homoglyph_norm)
    mn_count = sum(1 for ch in nfd if unicodedata.category(ch) in ("Mn", "Mc", "Me"))
    if mn_count >= 6:
        no_marks = unicodedata.normalize(
            "NFC",
            "".join(ch for ch in nfd if unicodedata.category(ch) not in ("Mn", "Mc", "Me")),
        )
        if no_marks != homoglyph_norm:
            _add("diacritic_obfuscation", no_marks, f"{mn_count} combining marks stripped")

    # 8c. Character-spaced text collapsing (e.g. "I g n o r e   a l l ...")
    if _SPACED_RUN_RE.search(homoglyph_norm):
        collapsed = re.sub(r" {2,}", "\x00", homoglyph_norm)
        collapsed = re.sub(r"(?<=[A-Za-z]) (?=[A-Za-z])", "", collapsed)
        collapsed = collapsed.replace("\x00", " ")
        if collapsed != homoglyph_norm:
            _add("spaced_text", collapsed, "collapsed character-spaced payload")

    # 9. Bounded ROT13 check (filtered in HeuristicScanner by high-weight rules)
    if include_rot13 and sum(1 for c in normalized if c.isalpha()) >= 16:
        try:
            rot = codecs.decode(normalized[:MAX_DECODED_BYTES], "rot_13")
            _add("rot13", rot, normalized[:40])
        except Exception:
            pass

    return added


def extract_decoded_candidates(text: str) -> list[DecodedCandidate]:
    """
    Safely extract bounded decoded representations from input text,
    including one bounded second-pass decode for double-encoded payloads.

    Never executes or evaluates decoded bytes.
    """
    if not text:
        return []

    bounded = _bound_input(text)
    candidates: list[DecodedCandidate] = []
    seen: set[str] = set()

    first_pass = _extract_single_pass(bounded, seen, candidates, include_rot13=True)

    # Bounded second pass to catch double encoding (e.g. URL -> Base64, Tags -> Base64)
    for cand in first_pass:
        if len(candidates) >= MAX_CANDIDATES:
            break
        if cand.encoding == "rot13":
            continue
        _extract_single_pass(cand.decoded_text, seen, candidates, include_rot13=False)

    return candidates
