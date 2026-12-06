"""Client HTTP en lecture seule.

Règle du commanditaire : AUCUNE modification sur Cloudflare. Ce module est le seul
point d'accès réseau aux API Cloudflare du projet ; il refuse par construction toute
méthode autre que GET/HEAD. Les jetons sont lus dans l'environnement, jamais écrits
dans le code, les journaux ou le dépôt.
"""
from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.parse
import urllib.request

ALLOWED_METHODS = {"GET", "HEAD"}
USER_AGENT = "karolin-universalis/0.1 (research; read-only)"


class ReadOnlyViolation(RuntimeError):
    pass


def request(url: str, method: str = "GET", headers: dict | None = None,
            timeout: float = 60.0, retries: int = 4, backoff: float = 2.0) -> tuple[int, dict, bytes]:
    method = method.upper()
    if method not in ALLOWED_METHODS:
        raise ReadOnlyViolation(f"Méthode {method} interdite : accès en lecture seule.")
    h = {"User-Agent": USER_AGENT}
    if headers:
        h.update(headers)
    last_err: Exception | None = None
    for attempt in range(retries + 1):
        req = urllib.request.Request(url, method=method, headers=h)
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return resp.status, dict(resp.headers), resp.read()
        except urllib.error.HTTPError as e:  # 4xx definitive except 429
            if e.code in (429, 500, 502, 503, 504) and attempt < retries:
                time.sleep(backoff ** (attempt + 1))
                last_err = e
                continue
            return e.code, dict(e.headers or {}), e.read() if e.fp else b""
        except (urllib.error.URLError, TimeoutError, ConnectionError) as e:
            last_err = e
            if attempt < retries:
                time.sleep(backoff ** (attempt + 1))
                continue
            raise
    raise RuntimeError(f"échec après {retries} tentatives : {last_err}")


def get_json(url: str, headers: dict | None = None, **kw) -> dict:
    status, _, body = request(url, "GET", headers=headers, **kw)
    if status != 200:
        raise RuntimeError(f"GET {url[:200]} -> HTTP {status}: {body[:300]!r}")
    return json.loads(body)


def cloudflare_headers() -> dict:
    tok = os.environ.get("CF_API_TOKEN")
    if not tok:
        raise RuntimeError("CF_API_TOKEN absent de l'environnement (voir deployment/SECRETS.md).")
    return {"Authorization": f"Bearer {tok}"}


def quote(s: str) -> str:
    return urllib.parse.quote(s, safe="")
