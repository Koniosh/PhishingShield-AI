"""
utils.py — Feature extraction for Phishing URL Detection

IMPORTANT:
This file mirrors the feature engineering logic used during training.
It extracts exactly 27 features in the same order expected by scaler.pkl
and the trained machine-learning models.
"""

import re
from urllib.parse import urlparse


# ─────────────────────────────────────────────────────────────────────────────
# CONSTANTS FROM TRAINING PIPELINE
# ─────────────────────────────────────────────────────────────────────────────

SENSITIVE_WORDS = [
    "login", "verify", "bank", "secure", "update", "account",
    "signin", "password", "confirm", "ebayisapi", "webscr",
    "paypal", "free", "lucky", "service", "bonus", "redirect",
]

SHORTENING_SERVICES = {
    "bit.ly", "goo.gl", "tinyurl.com", "t.co", "ow.ly",
    "is.gd", "buff.ly", "adf.ly", "bit.do", "mcaf.ee",
    "shorte.st", "go2l.ink", "x.co", "ity.im", "q.gs",
    "po.st", "bc.vc", "twitthis.com", "u.to", "j.mp",
    "buzurl.com", "cutt.us", "u.bb", "yourls.org",
    "prettylinkpro.com", "scrnch.me", "filoops.info", "vzturl.com",
}


# IPv4 address pattern used during training
_IP_PATTERN = re.compile(
    r"(?:(?:25[0-5]|2[0-4]\d|[01]?\d\d?)\.){3}"
    r"(?:25[0-5]|2[0-4]\d|[01]?\d\d?)"
)

_SENSITIVE_RE = re.compile(
    "|".join(re.escape(word) for word in SENSITIVE_WORDS),
    re.IGNORECASE,
)


# ─────────────────────────────────────────────────────────────────────────────
# SAFE URL PARSING
# ─────────────────────────────────────────────────────────────────────────────

def _safe_parse(url: str):
    """
    Add http:// when no scheme exists so urlparse correctly
    identifies the hostname.

    Gracefully handles malformed URLs.
    """

    url_str = str(url).strip()

    if not url_str.startswith(("http://", "https://", "ftp://")):
        url_str = "http://" + url_str

    try:
        return urlparse(url_str)
    except ValueError:
        return urlparse("")


# ─────────────────────────────────────────────────────────────────────────────
# FEATURE EXTRACTION
# ─────────────────────────────────────────────────────────────────────────────

def extract_features(url: str) -> list:
    """
    Extract exactly the same 27 features used during training.

    Feature order:

    Structural (7):
        url_length
        hostname_length
        path_length
        query_length
        fragment_length
        num_subdomains
        path_depth

    Character counts (12):
        count_dot
        count_hyphen
        count_underscore
        count_slash
        count_question
        count_equals
        count_at
        count_ampersand
        count_exclaim
        count_hash
        count_percent
        count_plus

    Statistical (3):
        digit_count
        letter_count
        digit_letter_ratio

    Security signals (5):
        has_ip
        has_sensitive_word
        is_shortened
        https_in_hostname
        uses_https
    """

    # Keep the original URL string for character counts
    url_str = str(url).strip()

    # Parse safely
    parsed = _safe_parse(url_str)

    # Match training logic
    hostname = (parsed.netloc or "").lower()
    path = parsed.path or ""
    query = parsed.query or ""
    fragment = parsed.fragment or ""
    scheme = (parsed.scheme or "").lower()

    url_lower = url_str.lower()

    # ── Structural features ────────────────────────────────────────────────

    url_length = len(url_str)
    hostname_length = len(hostname)
    path_length = len(path)
    query_length = len(query)
    fragment_length = len(fragment)

    # Training logic:
    # number of dots in hostname - 1
    num_subdomains = max(0, hostname.count(".") - 1)

    path_depth = path.count("/")

    # ── Character counts ──────────────────────────────────────────────────

    count_dot = url_str.count(".")
    count_hyphen = url_str.count("-")
    count_underscore = url_str.count("_")
    count_slash = url_str.count("/")
    count_question = url_str.count("?")
    count_equals = url_str.count("=")
    count_at = url_str.count("@")
    count_ampersand = url_str.count("&")
    count_exclaim = url_str.count("!")
    count_hash = url_str.count("#")
    count_percent = url_str.count("%")
    count_plus = url_str.count("+")

    # ── Statistical features ──────────────────────────────────────────────

    digit_count = sum(char.isdigit() for char in url_str)
    letter_count = sum(
        char.isalpha() and char.isascii()
        for char in url_str
    )

    # EXACT training formula
    digit_letter_ratio = digit_count / (letter_count + 1)

    # ── Security signals ──────────────────────────────────────────────────

    # 1. IPv4 address anywhere in URL
    has_ip = int(bool(_IP_PATTERN.search(url_str)))

    # 2. Sensitive word anywhere in URL
    has_sensitive_word = int(bool(_SENSITIVE_RE.search(url_lower)))

    # 3. URL shortening service as host
    # Remove port if present
    bare_host = hostname.split(":")[0]

    is_shortened = int(bare_host in SHORTENING_SERVICES)

    # 4. "https" appears inside hostname
    https_in_hostname = int("https" in hostname)

    # 5. Actual HTTPS scheme
    uses_https = int(scheme == "https")

    # ── Return EXACT order used during training ───────────────────────────

    return [
        # Structural (7)
        url_length,
        hostname_length,
        path_length,
        query_length,
        fragment_length,
        num_subdomains,
        path_depth,

        # Character counts (12)
        count_dot,
        count_hyphen,
        count_underscore,
        count_slash,
        count_question,
        count_equals,
        count_at,
        count_ampersand,
        count_exclaim,
        count_hash,
        count_percent,
        count_plus,

        # Statistical (3)
        digit_count,
        letter_count,
        digit_letter_ratio,

        # Security signals (5)
        has_ip,
        has_sensitive_word,
        is_shortened,
        https_in_hostname,
        uses_https,
    ]


# ─────────────────────────────────────────────────────────────────────────────
# FEATURE NAMES
# ─────────────────────────────────────────────────────────────────────────────

FEATURE_NAMES = [
    "url_length",
    "hostname_length",
    "path_length",
    "query_length",
    "fragment_length",
    "num_subdomains",
    "path_depth",

    "count_dot",
    "count_hyphen",
    "count_underscore",
    "count_slash",
    "count_question",
    "count_equals",
    "count_at",
    "count_ampersand",
    "count_exclaim",
    "count_hash",
    "count_percent",
    "count_plus",

    "digit_count",
    "letter_count",
    "digit_letter_ratio",

    "has_ip",
    "has_sensitive_word",
    "is_shortened",
    "https_in_hostname",
    "uses_https",
]