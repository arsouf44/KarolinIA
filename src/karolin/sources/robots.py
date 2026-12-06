"""Respect des robots.txt avant toute acquisition automatisée (décision D-011).

Une URL n'est acquise que si le robots.txt de son hôte l'autorise à la fois pour notre agent
(`karolin-universalis`) et pour les agents d'IA d'Anthropic (`ClaudeBot`, `anthropic-ai`) :
un site qui refuse nommément les robots d'IA (dMGH, Regesta Imperii…) est respecté même si notre
agent n'y est pas nommé. Les signaux de contenu (`Content-Signal: ai-train=no` ou `ai-input=no`,
réserve de droits au sens de l'art. 4 de la directive 2019/790) valent aussi refus. Un opérateur
qui refuse les agents d'IA sur un hôte est réputé les refuser sur tous ses hôtes (OPERATORS).
Un robots.txt introuvable (404) vaut autorisation ; un refus d'accès au robots.txt lui-même
(401/403) vaut refus. Les redirections sont suivies. Résultats mis en cache par hôte.
"""
from __future__ import annotations

import urllib.parse
import urllib.robotparser

from karolin.sources.readonly_http import request

import re

AGENTS = ("karolin-universalis", "ClaudeBot", "anthropic-ai", "Claude-Web")
# Hôtes d'un même opérateur : le refus exprimé sur l'hôte principal s'applique à tous.
OPERATORS = {
    r"(^|\.)hal\.science$|(^|\.)archives-ouvertes\.fr$|^dumas\.ccsd\.cnrs\.fr$|\.hal\.science$|^hal\.[a-z.-]+\.fr$": "https://hal.science",
    r"(^|\.)persee\.fr$": "https://www.persee.fr",
    r"(^|\.)academia\.edu$": "https://www.academia.edu",
    r"(^|\.)dmgh\.de$|(^|\.)mgh\.de$": "https://www.dmgh.de",
}
_cache: dict[str, object] = {}
_signals: dict[str, str] = {}


def _parser(base: str):
    if base in _cache:
        return _cache[base]
    try:
        status, _, body = request(base + "/robots.txt", timeout=30, retries=2)
    except Exception:
        _cache[base] = False          # hôte injoignable : on n'acquiert pas
        return False
    if status in (401, 403):
        rp: urllib.robotparser.RobotFileParser | bool = False
    elif status >= 400:
        rp = True                     # pas de robots.txt : aucune restriction déclarée
    else:
        txt = body.decode("utf-8", "replace")
        p = urllib.robotparser.RobotFileParser()
        p.parse(txt.splitlines())
        rp = p
        sig = re.findall(r"(?im)^\s*content-signal\s*:\s*(.+)$", txt)
        bad = [x.strip() for x in sig if re.search(r"ai-(train|input)\s*=\s*no", x, re.I)]
        if bad:
            _signals[base] = "; ".join(bad)
    _cache[base] = rp
    return rp


def allowed(url: str) -> tuple[bool, str]:
    u = urllib.parse.urlsplit(url)
    if u.scheme not in ("http", "https") or not u.netloc:
        return False, "URL non HTTP"
    host = u.netloc.lower()
    for pat, main in OPERATORS.items():
        if re.search(pat, host) and main != f"{u.scheme}://{host}":
            ok, why = allowed(main + "/")
            if not ok:
                return False, f"{host} : même opérateur que {main} — {why}"
    base = f"{u.scheme}://{u.netloc}"
    rp = _parser(base)
    if base in _signals:
        return False, f"{u.netloc} : signal de contenu « {_signals[base]} »"
    if rp is True:
        return True, f"{u.netloc} : pas de robots.txt"
    if rp is False:
        return False, f"{u.netloc} : robots.txt inaccessible ou hôte injoignable"
    refused = [a for a in AGENTS if not rp.can_fetch(a, url)]
    if refused:
        return False, f"{u.netloc} : robots.txt refuse {', '.join(refused)}"
    return True, f"{u.netloc} : autorisé par robots.txt"
