"""Comprehensive Unambiguous English Code-Switching Lexicon & Morphological Detector.

Prevents Vietnamese run-on word splitters, Telex preprocessors, and neural SLMs from
corrupting English words typed inside Vietnamese conversations (e.g. preventing
`delete` -> `de le te` -> `để lề trét`, or Windows IME `delête`/`dêlte` -> `lề trét`),
while NEVER colliding with valid Vietnamese syllables (`cho`, `con`, `ban`, `lam`, `tin`)
or raw Vietnamese Telex tokens (`vis`->`ví`, `nhuw`->`như`, `suawr`->`sửa`, `thif`->`thì`).
"""

from __future__ import annotations

from typing import Dict, List, Set, Tuple

from .teencode_lexicon import PRESERVED_TEENCODE_TOKENS, PROTECTED_CODE_SWITCH_WORDS
from .telex_engine import compose_telex, decompose_to_telex
from .vietnamese_phonology import (
    CHAR_TO_VOWEL_TONE,
    HIGH_FREQ_SYLLABLES,
    VOWEL_TONE_TABLE,
    build_syllable_lexicon,
    is_valid_vietnamese_syllable,
    normalize_nfc,
    strip_all_diacritics,
)

# High-frequency English words commonly used in Vietnamese chat, UI, keyboard, study & dev
_RAW_ENGLISH_ROOTS: Tuple[str, ...] = (
    # Keyboard, UI & Editing actions
    "delete", "backspace", "insert", "enter", "return", "shift", "ctrl", "control",
    "space", "spacebar", "escape", "esc", "caps", "capslock", "pageup", "pagedown",
    "home", "arrow", "click", "select", "copy", "paste", "undo", "redo", "save",
    "open", "close", "cancel", "submit", "reset", "clear", "remove", "erase",
    "create", "edit", "rename", "modify", "change", "search", "find", "replace",
    "filter", "sort", "group", "view", "preview", "zoom", "scroll", "drag", "drop",
    "hover", "focus", "blur", "toggle", "switch", "enable", "disable", "install",
    "uninstall", "download", "upload", "import", "export", "print", "share", "send",
    "receive", "connect", "disconnect", "refresh", "reload", "restart", "reboot",
    "shutdown", "sleep", "lock", "unlock", "login", "logout", "signup", "signin",
    "register", "verify", "confirm", "accept", "reject", "ignore", "dismiss", "allow",
    "block", "pause", "resume", "start", "stop", "finish", "complete", "continue",
    "retry", "skip", "next", "previous", "back", "forward",
    # Everyday CVCe & CV+CV words prone to false Vietnamese syllable splitting
    "time", "name", "date", "rate", "late", "gate", "hate", "mate", "fate", "state",
    "plate", "create", "update", "locate", "rotate", "donate", "relate", "debate",
    "case", "base", "phase", "chase", "line", "fine", "mine", "nine", "wine", "pine",
    "side", "site", "bite", "kite", "cite", "white", "write", "quite", "suite",
    "size", "type", "mode", "node", "note", "code", "vote", "quote", "route",
    "mute", "cute", "rule", "role", "hole", "pole", "sole", "whole", "stole",
    "some", "come", "done", "none", "gone", "tone", "zone", "bone", "stone", "phone",
    "alone", "clone", "drone", "more", "core", "store", "score", "shore", "ignore",
    "explore", "restore", "before", "care", "bare", "rare", "dare", "ware", "aware",
    "software", "hardware", "firmware", "malware", "here", "there", "where", "were",
    "make", "take", "wake", "bake", "fake", "lake", "sake", "shake", "snake", "brake",
    "give", "live", "love", "move", "above", "prove", "drive", "alive", "arrive",
    "have", "wave", "cave", "gave", "pave", "slave", "brave", "grave", "leave",
    "page", "cage", "rage", "wage", "stage", "image", "usage", "manage", "damage",
    "package", "message", "storage", "average", "language",
    "like", "bike", "hike", "strike", "life", "wife", "knife", "safe", "cafe",
    "same", "game", "frame", "flame", "blame", "shame", "style", "smile", "while",
    "file", "pile", "mile", "tile", "profile", "compile", "mobile", "agile",
    "scale", "sale", "male", "tale", "pale", "whale", "place", "grace", "trace",
    "cache", "price", "slice", "twice", "voice", "choice", "notice", "office",
    "device", "service", "advice", "practice", "police",
    "guide", "hide", "ride", "wide", "slide", "pride", "inside", "outside", "beside",
    "divide", "provide", "decide",
    "demo", "memo", "hero", "zero", "solo", "logo", "auto", "todo", "sudo", "repo",
    "meta", "beta", "data", "info", "menu", "icon", "item", "user", "admin", "guest",
    "host", "port", "form", "card", "list", "grid", "flex", "font", "bold", "dark",
    "light", "left", "right", "width", "height", "margin", "padding", "border",
    "shadow", "color", "theme", "panel", "modal", "dialog", "popup", "popover",
    "tooltip", "toast", "badge", "button", "input", "label", "option", "checkbox",
    "radio", "slider", "canvas", "table", "column", "header", "footer", "navbar",
    "sidebar", "widget", "plugin", "addon", "extension",
    # Software, AI, Research & Office vocabulary
    "module", "method", "object", "string", "number", "boolean", "float", "double",
    "struct", "class", "interface", "library", "framework", "runtime", "compiler",
    "daemon", "worker", "helper", "handler", "manager", "process", "thread", "socket",
    "stream", "buffer", "memory", "tensor", "vector", "matrix", "gradient", "weight",
    "layer", "token", "tokenizer", "prompt", "context", "history", "summary", "detail",
    "default", "current", "initial", "final", "total", "global", "local", "native",
    "remote", "custom", "normal", "simple", "single", "random", "active", "status",
    "result", "output", "source", "target", "config", "setting", "system", "server",
    "client", "router", "switch", "bridge", "driver", "kernel", "folder", "directory",
    "archive", "backup", "branch", "commit", "merge", "deploy", "release", "version",
    "feature", "issue", "ticket", "project", "product", "company", "account", "contact",
    "channel", "thread", "comment", "review", "feedback", "report", "meeting", "deadline",
    "schedule", "calendar", "document", "sheet", "slide", "video", "audio", "media",
    "camera", "screen", "monitor", "window", "windows", "keyboard", "mouse", "laptop",
    "desktop", "tablet", "iphone", "android", "ubuntu", "linux", "macos", "docker",
    "python", "golang", "kotlin", "swift", "rust", "java", "react", "vue", "angular",
    "svelte", "nextjs", "nodejs", "typescript", "javascript", "tailwind", "prisma",
    "postgres", "mongodb", "redis", "sqlite", "supabase", "firebase", "cloudflare",
    "netlify", "vercel", "kaggle", "colab", "jupyter", "notebook", "github", "gitlab",
    "google", "chrome", "firefox", "safari", "brave", "edge", "vscode", "pycharm",
    "cursor", "claude", "openai", "chatgpt", "gemini", "sailor", "qwen", "llama",
    "phobert", "visobert", "bamibert", "bartpho", "vit5", "onnx", "gguf", "lora",
    "qlora", "finetune", "dataset", "benchmark", "latency", "accuracy", "precision",
    "recall", "metric", "ablation", "baseline", "paper", "thesis", "abstract",
    "script", "command", "terminal", "shell", "console", "debug", "error", "warning",
    "success", "failed", "loading", "pending", "running", "stopped", "paused",
    "online", "offline", "website", "internet", "wifi", "bluetooth", "network",
    "request", "response", "payload", "timeout", "cookie", "session", "oauth",
    "password", "username", "email", "inbox", "draft", "trash", "spam", "folder",
    "check", "test", "build", "train", "eval", "push", "pull", "fetch", "stash",
    "rebase", "cherry", "patch", "diff", "blame", "status", "init", "remote",
    "origin", "master", "main", "head", "tag", "hook", "workflow", "action",
    "async", "await", "const", "return", "break", "import", "from", "export",
    "true", "false", "null", "none", "void", "self", "super", "yield", "lambda",
    # Common conversational English words in bilingual chat
    "hello", "sorry", "please", "thanks", "thank", "welcome", "maybe", "sure",
    "okay", "okie", "okela", "awesome", "great", "nice", "good", "best", "cool",
    "better", "worse", "worst", "first", "second", "third", "last", "every",
    "other", "another", "about", "after", "again", "always", "never", "often",
    "sometimes", "already", "still", "just", "only", "even", "very", "much",
    "many", "little", "small", "large", "short", "clean", "dirty", "empty",
    "full", "free", "busy", "ready", "early", "quick", "fast", "slow", "easy",
    "hard", "smart", "funny", "happy", "angry", "tired", "crazy", "weird",
    "chill", "vibe", "stress", "crush", "bestie", "drama", "toxic", "healing",
    "order", "voucher", "bonus", "deal", "freeship", "booking", "hotel", "resort",
    "coffee", "pizza", "burger", "sushi", "ramen", "buffet", "cinema", "music",
    "movie", "story", "stories", "reel", "reels", "shorts", "podcast", "stream",
    "livestream", "follow", "follower", "followers", "unfollow", "block", "report",
    "wao", "wow", "bro", "sis", "boss", "team", "club", "group", "member",
)

# Suffixes for recognizing inflected forms of SAFE_ENGLISH_WORDS (`deleted`, `deleting`, `deletes`, `folders`)
_ENGLISH_SUFFIXES: Tuple[str, ...] = (
    "ings", "ing", "ed", "es", "s", "ly", "ers", "er", "ors", "or",
    "tion", "tions", "sion", "sions", "ment", "ments", "ness", "able", "ible",
)


def _build_safe_english_tables() -> Tuple[Set[str], Set[str]]:
    """Build `(SAFE_ENGLISH_WORDS, ALL_VIETNAMESE_TELEX_FORMS)` guaranteeing zero collision
    with valid Vietnamese syllables (`ban`, `con`, `cho`, `lam`, `main`!=VN) or Vietnamese Telex (`vis`, `nhuw`, `suawr`).
    """
    lex = build_syllable_lexicon()
    vn_ascii_roots: Set[str] = set()
    vn_telex_forms: Set[str] = set()

    for syl, freq in lex.items():
        if freq >= 7.5 or syl in HIGH_FREQ_SYLLABLES:
            vn_ascii_roots.add(strip_all_diacritics(syl))
            for tx in decompose_to_telex(syl):
                vn_telex_forms.add(tx)

    # Explicit overrides that ARE predominantly English in Vietnamese chat even if short
    explicit_keep = set(PROTECTED_CODE_SWITCH_WORDS) | {
        "delete", "remove", "insert", "select", "create", "update", "cancel", "submit",
        "button", "window", "system", "config", "folder", "format", "filter", "header",
        "footer", "import", "export", "return", "string", "number", "object", "method",
        "module", "server", "client", "socket", "thread", "memory", "buffer", "plugin",
        "widget", "dialog", "canvas", "toggle", "scroll", "search", "change", "active",
        "status", "result", "output", "target", "source", "public", "static", "global",
        "custom", "random", "normal", "simple", "single", "double", "native", "remote",
        "mobile", "device", "camera", "screen", "record", "upload", "backup", "manage",
        "handle", "helper", "worker", "daemon", "demo", "memo", "hero", "zero", "solo",
        "logo", "auto", "todo", "sudo", "repo", "meta", "beta", "data", "info", "menu",
        "icon", "item", "user", "admin", "host", "port", "form", "card", "list", "grid",
        "flex", "font", "bold", "dark", "light", "left", "right", "width", "height",
        "code", "mode", "node", "note", "vote", "quote", "route", "mute", "cute", "rule",
        "role", "home", "some", "come", "done", "none", "gone", "phone", "more", "core",
        "care", "here", "there", "where", "make", "take", "save", "date", "late", "rate",
        "case", "base", "line", "time", "name", "type", "size", "site", "side", "file",
        "style", "scale", "state", "space", "place", "price", "guide", "hide", "slide",
        "table", "value", "field", "query", "proxy", "cookie", "session", "backspace",
        "enter", "shift", "ctrl", "escape", "click", "copy", "paste", "undo", "redo",
        "open", "close", "reset", "clear", "edit", "rename", "find", "replace", "sort",
        "view", "zoom", "drag", "drop", "focus", "blur", "switch", "enable", "disable",
        "install", "download", "print", "share", "send", "refresh", "reload", "restart",
        "sleep", "lock", "login", "logout", "verify", "confirm", "accept", "reject",
        "ignore", "dismiss", "allow", "block", "pause", "resume", "start", "stop",
        "finish", "complete", "continue", "retry", "skip", "next", "back", "main",
    }

    safe_en: Set[str] = set()
    for w in set(_RAW_ENGLISH_ROOTS) | explicit_keep:
        low = w.lower().strip()
        if len(low) < 2 or low in PRESERVED_TEENCODE_TOKENS:
            continue
        if low in explicit_keep:
            safe_en.add(low)
            continue
        # Exclude single-syllable Vietnamese homographs ('ban', 'con', 'cho', 'tin', 'nam', ...)
        if low in vn_ascii_roots or low in vn_telex_forms:
            continue
        # Exclude words that compose directly into a valid Vietnamese syllable ('vis'->'ví', 'nos'->'nó')
        comp = compose_telex(low)
        if comp != low and is_valid_vietnamese_syllable(comp):
            continue
        safe_en.add(low)

    return safe_en, vn_telex_forms


SAFE_ENGLISH_WORDS, _VN_TELEX_FORMS = _build_safe_english_tables()


def is_english_word(token: str) -> bool:
    """Return True if `token` is a known English word or regular English inflection,
    without colliding with Vietnamese syllables or raw Vietnamese Telex.
    """
    low = normalize_nfc(token.lower().strip())
    if len(low) < 2 or not low.isascii() or not low.isalpha():
        return False
    if low in SAFE_ENGLISH_WORDS:
        return True
    if low in _VN_TELEX_FORMS:
        return False
    comp = compose_telex(low)
    if comp != low and is_valid_vietnamese_syllable(comp):
        return False

    # Check regular English inflections ('deleted'->'delete', 'deleting'->'delete', 'buttons'->'button')
    for suf in _ENGLISH_SUFFIXES:
        if len(low) >= len(suf) + 3 and low.endswith(suf):
            stem = low[: -len(suf)]
            if stem in SAFE_ENGLISH_WORDS:
                return True
            # Silent-e restoration ('deleting' -> 'delet' + 'e' = 'delete', 'updated' -> 'updat' + 'e' = 'update')
            if (stem + "e") in SAFE_ENGLISH_WORDS:
                return True
            # Doubled consonant restoration ('stopped' -> 'stop', 'running' -> 'run')
            if len(stem) >= 3 and stem[-1] == stem[-2] and stem[:-1] in SAFE_ENGLISH_WORDS:
                return True

    return False


def generate_ime_corruptions_for_english(word: str) -> List[str]:
    """Generate ALL realistic UniKey AND Windows Built-in Telex IME corruptions of an English word.

    Handles both first-pair circumflex (`delete` -> `dêlte`) AND syllable-reset second-pair
    circumflex (`delete` -> `delête` in Windows 10/11 Built-in Vietnamese IME!), plus `w`->`ư`
    and `r/s/f/x/j` tone keys (`folder` -> `fỏlde`, `review` -> `rêviư`, `web` -> `ưeb`).
    """
    w = word.lower()
    variants: Set[str] = set()

    # 1. Sequential buffer simulation (UniKey style: 'delete'->'dêlte', 'review'->'rêviư', 'web'->'ưeb')
    tone_map = {"f": 1, "s": 2, "r": 3, "x": 4, "j": 5}
    buf: List[str] = []
    for ch in w:
        if ch == "d" and buf and buf[-1] == "d":
            buf[-1] = "đ"
            continue
        if ch in ("a", "e", "o"):
            hat = {"a": "â", "e": "ê", "o": "ô"}[ch]
            placed = False
            for idx in range(len(buf) - 1, -1, -1):
                bt = CHAR_TO_VOWEL_TONE.get(buf[idx])
                if bt and bt[0] == ch:
                    buf[idx] = VOWEL_TONE_TABLE[hat][bt[1]]
                    placed = True
                    break
            if not placed:
                buf.append(ch)
            continue
        if ch == "w":
            placed = False
            for idx in range(len(buf) - 1, -1, -1):
                bt = CHAR_TO_VOWEL_TONE.get(buf[idx])
                if bt and bt[0] in ("u", "o", "a"):
                    horn = {"u": "ư", "o": "ơ", "a": "ă"}[bt[0]]
                    buf[idx] = VOWEL_TONE_TABLE[horn][bt[1]]
                    placed = True
                    break
            if not placed:
                buf.append("ư")
            continue
        if ch in tone_map:
            tid = tone_map[ch]
            placed = False
            for idx in range(len(buf) - 1, -1, -1):
                bt = CHAR_TO_VOWEL_TONE.get(buf[idx])
                if bt and bt[1] == 0:
                    buf[idx] = VOWEL_TONE_TABLE[bt[0]][tid]
                    placed = True
                    break
            if not placed:
                buf.append(ch)
            continue
        buf.append(ch)
    variants.add(normalize_nfc("".join(buf)))

    # 2. Windows 10/11 Built-in Vietnamese IME syllable-local circumflex/tone corruptions
    #    e.g. 'delete' -> 'delêt' (2nd 'e' consumed) AND 'delête' (explicit 'ee' / TSF commit)
    for v_ch, hat_ch in (("a", "â"), ("e", "ê"), ("o", "ô")):
        positions = [i for i, c in enumerate(w) if c == v_ch]
        for i1 in positions:
            variants.add(normalize_nfc(w[:i1] + hat_ch + w[i1 + 1 :]))
        for p_idx in range(len(positions) - 1):
            i1, i2 = positions[p_idx], positions[p_idx + 1]
            if i2 - i1 <= 3:
                cand = w[:i1] + hat_ch + w[i1 + 1 : i2] + w[i2 + 1 :]
                variants.add(normalize_nfc(cand))

    variants.add(compose_telex(w))
    return [v for v in variants if v != w and not v.isascii()]
