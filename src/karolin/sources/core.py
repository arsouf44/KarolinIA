"""CORE (core.ac.uk) : textes intégraux agrégés depuis les archives ouvertes (dont HAL).

Pourquoi CORE : HAL, Persée, Academia et d'autres plateformes refusent les agents d'IA dans leur
robots.txt (décisions D-011, D-013). CORE moissonne les archives ouvertes et sa documentation
(API v3, « PDF download policy ») prévoit expressément : « Where users are prevented, restricted or
blocked from reaching the resource specified in the downloadUrl, then CORE API users can also use
GET https://api.core.ac.uk/v3/outputs/{identifier}/download ». Le moissonnage hors API (serveur de
fichiers) est interdit par CORE : ce module n'utilise QUE l'API, dans les limites de jetons.

Clé : en-tête `Authorization: Bearer` injecté par le mandataire réseau si la clé a été enregistrée
comme secret d'environnement, ou variable `CORE_API_KEY` (~/.config/karolin/secrets.env). Sans clé :
100 jetons/jour et pas de texte intégral ; clé personnelle 1 000/jour ; académique 5 000/jour.

Cibles, par priorité : (1) textes HAL mis à l'écart, (2) notices HAL sans fichier, (3) articles
Persée non retrouvés dans Internet Archive, (4) liste du commanditaire (research/bibliography/
seeds_commanditaire.json). Appariement par titre (Jaccard des mots ≥ 0,8) et année (± 1).
Reprise : research/bibliography/core_cache.jsonl (aucune requête n'est refaite).

Usage : python -m karolin.sources.core [--max-tokens N] [--targets hal,persee,seeds]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sqlite3
import sys
import time
import urllib.parse
from pathlib import Path

from karolin.sources.hal import extract_pages
from karolin.sources.ia_volumes import fold
from karolin.sources.readonly_http import request
from karolin.sources.robots import allowed

ROOT = Path(__file__).resolve().parents[3]
DB = ROOT / "knowledge" / "karolin.db"
BIB = ROOT / "research" / "bibliography"
LIT = ROOT / "data" / "literature" / "core"
API = "https://api.core.ac.uk/v3"
CACHE = BIB / "core_cache.jsonl"
DECL = "oui (autorisations signées des auteurs déclarées par le commanditaire le 2026-12-06)"


class Budget(Exception):
    pass


class Core:
    def __init__(self, max_tokens: int):
        self.headers = {}
        if os.environ.get("CORE_API_KEY"):
            self.headers["Authorization"] = "Bearer " + os.environ["CORE_API_KEY"]
        self.max_tokens, self.used, self.remaining = max_tokens, 0, None
        self.cache = {}
        if CACHE.exists():
            for l in CACHE.open(encoding="utf-8"):
                r = json.loads(l)
                self.cache[r["key"]] = r["value"]

    def _get(self, path: str, binary: bool = False):
        if self.used >= self.max_tokens or (self.remaining is not None and self.remaining < 5):
            raise Budget(f"budget de jetons atteint (utilisés {self.used}, restants {self.remaining})")
        url = API + path
        ok, why = allowed(url)
        if not ok:
            raise RuntimeError(f"refus : {why}")
        st, h, body = request(url, headers=self.headers, timeout=180, retries=2)
        self.used += 1
        rem = {k.lower(): v for k, v in h.items()}.get("x-ratelimit-remaining")
        if rem is not None:
            try:
                self.remaining = int(float(rem))
            except ValueError:
                pass
        if st == 429:
            raise Budget("HTTP 429 (limite CORE)")
        time.sleep(2.5)                       # ≤ 25 requêtes/min (clé personnelle)
        if binary:
            return st, h, body
        if st != 200:
            return {"_status": st, "_body": body[:200].decode("utf-8", "replace")}
        return json.loads(body)

    def cached(self, key: str, fn):
        if key in self.cache:
            return self.cache[key]
        v = fn()
        self.cache[key] = v
        with CACHE.open("a", encoding="utf-8") as f:
            f.write(json.dumps({"key": key, "value": v}, ensure_ascii=False) + "\n")
        return v

    def search_title(self, title: str, year: int | None) -> dict | None:
        words = re.findall(r"\w+", title)[:14]
        if len(words) < 2:
            return None
        q = "title:(" + " ".join(words) + ")"
        res = self.cached("search:" + q, lambda: self._get(
            "/search/outputs?" + urllib.parse.urlencode({"q": q, "limit": 10})))
        best, score = None, 0.0
        for o in (res or {}).get("results", []) if isinstance(res, dict) else []:
            s = jaccard(title, o.get("title") or "")
            oy = o.get("yearPublished")
            if year and oy and abs(int(oy) - int(year)) > 1:
                continue
            if s > score:
                best, score = o, s
        if best is not None and score >= 0.8:
            return {"output": best, "score": round(score, 3)}
        return None


def jaccard(a: str, b: str) -> float:
    A = set(w for w in re.findall(r"[a-z0-9]+", fold(a)) if len(w) > 2)
    B = set(w for w in re.findall(r"[a-z0-9]+", fold(b)) if len(w) > 2)
    return len(A & B) / len(A | B) if A and B else 0.0


def targets(kinds: list[str]) -> list[dict]:
    con = sqlite3.connect(DB)
    out = []
    if "hal" in kinds:
        for l in (BIB / "coverage_hal.jsonl").open(encoding="utf-8"):
            r = json.loads(l)
            if r["status"].startswith("mis à l'écart") or r["status"].startswith("localisé"):
                t, y = con.execute("SELECT title, year FROM publication WHERE id=?", (r["pub_id"],)).fetchone() or (None, None)
                if t:
                    out.append({"pub_id": r["pub_id"], "title": t, "year": _int(y), "origin": "hal",
                                "prio": 0 if r["status"].startswith("mis") else 1})
    if "persee" in kinds:
        got = set()
        p = BIB / "coverage_iavol.jsonl"
        if p.exists():
            got = {json.loads(l)["pub_id"] for l in p.open(encoding="utf-8")}
        for l in (BIB / "persee_metadata.jsonl").open(encoding="utf-8"):
            r = json.loads(l)
            if r["pub_id"] in got:
                continue
            t, y = con.execute("SELECT title, year FROM publication WHERE id=?", (r["pub_id"],)).fetchone() or (None, None)
            if t:
                out.append({"pub_id": r["pub_id"], "title": t, "year": _int(y), "origin": "persee", "prio": 2})
    if "seeds" in kinds and (BIB / "seeds_commanditaire.json").exists():
        for s in json.loads((BIB / "seeds_commanditaire.json").read_text())["items"]:
            out.append({"pub_id": s["id"], "title": s["title"], "year": s.get("year"), "origin": "seeds", "prio": 0,
                        "publication": {k: s.get(k) for k in ("title", "authors", "year", "venue", "url")} | {"category": "commanditaire"}})
    return sorted(out, key=lambda x: x["prio"])


def _int(y):
    m = re.search(r"\d{4}", str(y or ""))
    return int(m.group()) if m else None


def fetch_pdf(core: Core, o: dict) -> tuple[bytes | None, str]:
    du = o.get("downloadUrl")
    if du:
        ok, why = allowed(du)
        if ok:
            st, _, b = request(du, timeout=300, retries=2)
            if st == 200 and b.startswith(b"%PDF"):
                return b, f"source d'origine ({why})"
    st, _, b = core._get(f"/outputs/{o['id']}/download", binary=True)
    if st == 200 and b.startswith(b"%PDF"):
        return b, "copie CORE par l'API (/outputs/{id}/download), source d'origine inaccessible"
    return None, f"téléchargement CORE HTTP {st}"


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-tokens", type=int, default=900)
    ap.add_argument("--targets", default="hal,seeds,persee")
    a = ap.parse_args(argv)
    core = Core(a.max_tokens)
    LIT.mkdir(parents=True, exist_ok=True)
    cov_p = BIB / "coverage_core.jsonl"
    done = {}
    if cov_p.exists():
        for l in cov_p.open(encoding="utf-8"):
            r = json.loads(l)
            done[r["pub_id"]] = r
    counts: dict[str, int] = {}
    try:
        for t in targets(a.target.split(",") if hasattr(a, "target") else a.targets.split(",")):
            if t["pub_id"] in done and done[t["pub_id"]]["status"] == "texte extrait":
                continue
            m = core.search_title(t["title"], t["year"])
            rec = {"pub_id": t["pub_id"], "origin": t["origin"], "rights": {"C": "oui", "S": "oui (copie privée, non redistribuée)",
                   "E": DECL, "R": "non", "basis": "texte agrégé par CORE"}}
            if t.get("publication"):
                rec["publication"] = t["publication"]
            if not m:
                rec["status"] = "localisé (non trouvé dans CORE)"
            else:
                o = m["output"]
                rec.update(doc_id=str(o["id"]), match_score=m["score"], core_title=o.get("title"))
                pages_p = LIT / f"{o['id']}.pages.jsonl"
                if not pages_p.exists():
                    pdf, how = fetch_pdf(core, o)
                    if pdf is None:
                        rec["status"] = f"localisé dans CORE ({how})"
                    else:
                        tmp = LIT / f"{o['id']}.pdf"
                        tmp.write_bytes(pdf)
                        pages = extract_pages(tmp)
                        rec["sha256"] = hashlib.sha256(pdf).hexdigest()
                        tmp.unlink()
                        with pages_p.open("w", encoding="utf-8") as f:
                            for i, txt in enumerate(pages, 1):
                                f.write(json.dumps({"page": i, "label": None, "text": txt}, ensure_ascii=False) + "\n")
                        rec["via"] = how
                if pages_p.exists():
                    rows = [json.loads(l) for l in pages_p.open(encoding="utf-8")]
                    chars = sum(len(r["text"]) for r in rows)
                    rec.update(pages=len(rows), chars=chars,
                               status="texte extrait" if chars >= max(500, 100 * len(rows)) else "acquis (OCR requis)")
            done[t["pub_id"]] = rec
            counts[rec["status"]] = counts.get(rec["status"], 0) + 1
            print(t["origin"], t["pub_id"], rec["status"], f"jetons={core.used} restants={core.remaining}", file=sys.stderr)
    except Budget as e:
        print(f"ARRÊT : {e}", file=sys.stderr)
    finally:
        with cov_p.open("w", encoding="utf-8") as f:
            for r in done.values():
                f.write(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n")
        print(json.dumps({"session": counts, "jetons": core.used, "restants": core.remaining}, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
