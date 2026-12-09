"""Fenêtre de discussion KAROLIN pour notebook (ipywidgets) : modèle L2 sous barrière, mémoire exacte, pensées.

    from karolin.inference.chat_ui import lance
    lance()                      # charge le modèle (Kaggle : entrées montées) puis ouvre la fenêtre

Chaque question passe par `karolin.inference.free` : comprise, reposée au modèle sous la forme de son entraînement,
réponse du modèle gardée seulement si la barrière la vérifie, sinon mémoire exacte avec sa source. Options : voir
les pensées du modèle (génération libre en mode réflexion, NON VÉRIFIÉE), probabilités de chaque mot de sa réponse,
réponse brute seule (NON VÉRIFIÉE).
"""
from __future__ import annotations

import glob
import hashlib
import html
import importlib.util
import json
import os
import sys
import time
from pathlib import Path

OUVRE = "<|im_start|>user\n"
SANS_REFLEXION = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
AVEC_REFLEXION = "<|im_end|>\n<|im_start|>assistant\n"
EXEMPLES = ["Le sceau de Charles III le Simple", "Légende du sceau de Charles le Chauve",
            "Monogramme de Philippe Ier : quelles études ?", "Types de sceaux de Louis VII chez Douët d'Arcq",
            "Dans quel état est le sceau de l'acte AD14-H-1502-1269 ?"]

STYLE = """<style>
.k-wrap{font-family:Georgia,'Times New Roman',serif;max-width:900px}
.k-head{background:#3b2a1a;color:#f3e7d3;padding:14px 18px;border-radius:10px 10px 0 0}
.k-head h2{margin:0;font-size:20px;letter-spacing:.5px} .k-head small{opacity:.8}
.k-user{background:#efe6d8;border-radius:12px;padding:8px 12px;margin:14px 0 6px auto;max-width:80%;
        font-family:system-ui,sans-serif;font-size:14px;text-align:right}
.k-card{border-left:5px solid #2e7d32;background:#f4faf4;border-radius:8px;padding:10px 14px;margin:6px 0;
        font-family:system-ui,sans-serif;font-size:14px}
.k-card.no{border-color:#b7791f;background:#fffaf0} .k-card.raw{border-color:#888;background:#f5f5f5}
.k-label{font-size:12px;color:#555;text-transform:uppercase;letter-spacing:.4px}
.k-ans{font-size:15px;margin:4px 0 6px 0;color:#1b1b1b}
.k-badge{display:inline-block;font-size:11px;padding:1px 8px;border-radius:9px;background:#2e7d32;color:#fff}
.k-badge.m{background:#1565c0} .k-badge.a{background:#b7791f} .k-badge.r{background:#c62828}
.k-det{font-size:12px;color:#444;margin-top:4px} .k-det code{white-space:pre-wrap}
.k-think{font-family:ui-monospace,monospace;font-size:12px;color:#555;white-space:pre-wrap}
.k-prob{font-family:ui-monospace,monospace;font-size:12px;border-collapse:collapse}
.k-prob td{padding:1px 8px;border-bottom:1px solid #eee}
</style>"""


# ------------------------------------------------------------------ modèle
def _find_base(base: str = "") -> str:
    if base:
        return base
    cands = sorted({str(Path(c).parent) for c in glob.glob("/kaggle/input/**/config.json", recursive=True)
                    if glob.glob(str(Path(c).parent / "*.safetensors")) and "adapter" not in c})
    if not cands:
        raise SystemExit("Modèle de base introuvable : ajouter « Qwen3 8B » (qwen-lm/qwen-3, transformers, 8b) dans Input.")
    return cands[0]


def _find_adapter(adapter: str = "") -> Path:
    if adapter:
        return Path(adapter)
    for m in glob.glob("/kaggle/input/**/ADAPTER_MANIFEST.json", recursive=True):
        return Path(m).parent
    raise SystemExit("Adaptateur introuvable : ajouter le jeu karolin-l2-adapter-v1 dans Input.")


def _torchao_guard() -> None:
    try:
        import importlib.metadata as md
        from packaging import version
        if version.parse(md.version("torchao")) >= version.parse("0.16.0"):
            return
    except Exception:
        return
    import peft.import_utils as iu
    iu.is_torchao_available = lambda: False
    try:
        import peft.tuners.lora.torchao as t
        t.is_torchao_available = lambda: False
    except ImportError:
        pass


class Moteur:
    """Le modèle L2 chargé, et ses trois façons de répondre."""

    def __init__(self, model, tok, info: str):
        self.model, self.tok, self.info = model, tok, info
        self.device = next(model.parameters()).device
        self.derniers_details = None

    def une_ligne(self, prompt: str, max_jetons: int = 300, details: bool = False) -> str:
        """Comme à l'évaluation : gabarit d'entraînement, décodage glouton, première ligne."""
        import torch
        enc = self.tok(OUVRE + prompt + SANS_REFLEXION, return_tensors="pt").to(self.device)
        with torch.inference_mode():
            out = self.model.generate(**enc, max_new_tokens=max_jetons, do_sample=False,
                                      pad_token_id=self.tok.eos_token_id, stop_strings=["\n", "<|im_end|>"],
                                      tokenizer=self.tok, output_scores=details, return_dict_in_generate=True)
        gen = out.sequences[0, enc["input_ids"].shape[1]:]
        if details:
            rows = []
            for i, sc in enumerate(out.scores):
                p = torch.softmax(sc[0].float(), dim=-1)
                top = torch.topk(p, 4)
                c = int(gen[i])
                alts = [(self.tok.decode([int(j)]), float(v)) for v, j in zip(top.values, top.indices) if int(j) != c][:3]
                rows.append((self.tok.decode([c]), float(p[c]), alts))
            self.derniers_details = rows
        return self.tok.decode(gen, skip_special_tokens=True).strip().split("\n")[0].strip()

    def flux(self, texte: str, max_jetons: int, sortie=None) -> str:
        """Génération affichée en direct (pensées ou réponse brute)."""
        import torch
        from transformers import TextStreamer
        enc = self.tok(texte, return_tensors="pt").to(self.device)
        streamer = TextStreamer(self.tok, skip_prompt=True, skip_special_tokens=False)
        with torch.inference_mode():
            if sortie is not None:
                with sortie:
                    g = self.model.generate(**enc, max_new_tokens=max_jetons, do_sample=False,
                                            pad_token_id=self.tok.eos_token_id, streamer=streamer)
            else:
                g = self.model.generate(**enc, max_new_tokens=max_jetons, do_sample=False,
                                        pad_token_id=self.tok.eos_token_id, streamer=streamer)
        return self.tok.decode(g[0, enc["input_ids"].shape[1]:], skip_special_tokens=False)


def charger(base: str = "", adapter: str = "", sans_adaptateur: bool = False, work: str = "/kaggle/working") -> Moteur:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    t0 = time.time()
    base = _find_base(base or os.environ.get("KAROLIN_BASE", ""))
    gpu = torch.cuda.is_available()
    dtype = torch.float16 if gpu else (torch.float32 if sans_adaptateur else torch.bfloat16)
    print("Chargement du modèle de base…", flush=True)
    tok = AutoTokenizer.from_pretrained(base)
    model = AutoModelForCausalLM.from_pretrained(base, dtype=dtype, device_map="auto" if gpu else None)
    if not sans_adaptateur:
        from peft import PeftModel
        ad = _find_adapter(adapter or os.environ.get("KAROLIN_ADAPTER", ""))
        man = json.loads((ad / "ADAPTER_MANIFEST.json").read_text())
        for f, h in man["files"].items():
            if hashlib.sha256((ad / f).read_bytes()).hexdigest() != h:
                raise SystemExit(f"{f} : empreinte différente du manifeste de l'adaptateur, arrêt.")
        spec = importlib.util.spec_from_file_location("l2_export", ad / "l2_export.py")
        ex = importlib.util.module_from_spec(spec)
        sys.modules["l2_export"] = ex
        spec.loader.exec_module(ex)
        print("Pose de l'adaptateur KAROLIN L2…", flush=True)
        peft_dir = Path(work) / "peft_adapter"
        ex.export(ad / man["lora_file"], Path(base) / "config.json", peft_dir, base_name=man.get("base", "Qwen/Qwen3-8B"))
        _torchao_guard()
        model = PeftModel.from_pretrained(model, str(peft_dir))
    model.eval()
    if not gpu:
        torch.set_num_threads(os.cpu_count() or 4)
    info = (f"{'GPU' if gpu else 'processeur (lent : 1 à 5 min par réponse)'} · "
            f"{'Qwen3 seul (test)' if sans_adaptateur else 'Qwen3-8B + adaptateur KAROLIN L2'} · prêt en {time.time() - t0:.0f} s")
    print(info, flush=True)
    return Moteur(model, tok, info)


# ------------------------------------------------------------------ rendu
def _e(s) -> str:
    return html.escape(str(s or ""))


SOURCE = {"modele_verifie": ("modèle — vérifié par la barrière", "m"), "memoire_exacte": ("mémoire exacte KAROLIN", ""),
          "modele_abstention": ("modèle — abstention", "a"), "abstention_barriere": ("abstention", "a")}


def carte_reponses(res: dict) -> str:
    if not res["comprise"]:
        out = (f"<div class='k-card no'><div class='k-label'>Question non reconnue</div>"
               f"<div class='k-ans'>{_e(res['message'])}</div></div>")
        if res.get("modele_non_verifie"):
            out += (f"<div class='k-card raw'><div class='k-label'>Sortie brute du modèle — NON VÉRIFIÉE, ne pas citer</div>"
                    f"<div class='k-ans'>{_e(res['modele_non_verifie'])}</div></div>")
        return out
    parts = []
    for r in res["reponses"]:
        src, cls = SOURCE.get(r["par"], (r["par"], "a"))
        det = ""
        if "modele_brut" in r:
            b = r["barriere"]
            ok = b["decision"] == "verifie"
            det = (f"<details class='k-det'><summary>Ce que le modèle a répondu · barrière : "
                   f"<span class='k-badge {'' if ok else 'r'}'>{_e(b['decision'])}</span></summary>"
                   f"<code>{_e(r['modele_brut'])}</code><br>{_e(b.get('raison', ''))}</details>")
        sig = f"<div class='k-det'>Détails accessoires signalés : {_e(r['signalements'])}</div>" if r.get("signalements") else ""
        parts.append(f"<div class='k-card'><div class='k-label'>{_e(r['label'])}</div>"
                     f"<div class='k-ans'>{_e(r['reponse'])}</div><span class='k-badge {cls}'>{_e(src)}</span>{sig}{det}</div>")
    return "".join(parts)


def table_probas(rows) -> str:
    if not rows:
        return ""
    lignes = "".join(f"<tr><td>{_e(repr(t))}</td><td>{p:.1%}</td><td>"
                     + " · ".join(f"{_e(repr(s))} {v:.1%}" for s, v in alts) + "</td></tr>" for t, p, alts in rows)
    return (f"<details class='k-det' open><summary>Probabilités des mots de la réponse du modèle</summary>"
            f"<table class='k-prob'><tr><td><b>mot</b></td><td><b>prob.</b></td><td><b>autres mots envisagés</b></td></tr>"
            f"{lignes}</table></details>")


# ------------------------------------------------------------------ fenêtre
def repondre(moteur: Moteur | None, question: str, pensees: bool = False, probas: bool = False, brut: bool = False,
             sortie_flux=None) -> tuple[str, str]:
    """(HTML des réponses, texte brut des pensées/de la sortie brute). Utilisable sans widgets."""
    from karolin.inference.free import answer
    from karolin.training.sft_v3 import SYSTEM_CB
    flux = ""
    if brut and moteur is not None:
        texte = OUVRE + f"{SYSTEM_CB}\n\nQuestion : {question.strip()}\nRéponse :" + (AVEC_REFLEXION if pensees else SANS_REFLEXION)
        flux = moteur.flux(texte, 2048 if pensees else 400, sortie_flux)
        return "", flux
    first = {"done": False}

    def ask(p):
        d = probas and not first["done"]
        first["done"] = True
        return moteur.une_ligne(p, details=d)
    res = answer(question, ask if moteur is not None else None)
    out = carte_reponses(res)
    if probas and moteur is not None:
        out += table_probas(moteur.derniers_details)
    if pensees and moteur is not None and res["comprise"]:
        p = res["reponses"][0]["question_canonique"] if res["reponses"] else question
        texte = OUVRE + f"{SYSTEM_CB}\n\nQuestion : {p}\nRéponse :" + AVEC_REFLEXION
        flux = moteur.flux(texte, 1024, sortie_flux)
    return out, flux


def lance(moteur: Moteur | None = None, demo: list[str] | None = None, **charge) -> dict | None:
    from IPython.display import HTML, display
    if moteur is None and os.environ.get("KAROLIN_SANS_MODELE") != "1":
        charge.setdefault("sans_adaptateur", os.environ.get("KAROLIN_NO_ADAPTER") == "1")
        moteur = charger(**charge)
    if demo:                                         # passage de validation non interactif
        display(HTML(STYLE))
        for q in demo:
            t = time.time()
            out, flux = repondre(moteur, q, pensees=False, probas=True)
            display(HTML(f"<div class='k-wrap'><div class='k-user'>{_e(q)}</div>{out}</div>"))
            print(f"[{time.time() - t:.0f} s] {q}")
        if moteur is not None:                       # le mode pensées, en bref
            print(moteur.flux(OUVRE + "Combien de types de sceaux de Raoul Douët d'Arcq inventorie-t-il ?" + AVEC_REFLEXION, 8))
        return None
    import ipywidgets as w
    entete = w.HTML(STYLE + "<div class='k-wrap'><div class='k-head'><h2>KAROLIN — sceaux, légendes, monogrammes, actes</h2>"
                    f"<small>{_e(moteur.info if moteur else 'mémoire exacte seule')} · chaque réponse est vérifiée dans la "
                    "base KAROLIN ; ce qui ne l'est pas est signalé</small></div></div>")
    histo = w.VBox(layout=w.Layout(max_width="900px"))
    champ = w.Text(placeholder="Posez votre question… ex. « Le sceau de Charles III le Simple »",
                   layout=w.Layout(width="70%"), continuous_update=False)
    bouton = w.Button(description="Envoyer", button_style="primary", icon="paper-plane")
    c_pensees = w.Checkbox(description="Voir ses pensées (non vérifié)", indent=False)
    c_probas = w.Checkbox(description="Probabilités des mots", indent=False)
    c_brut = w.Checkbox(description="Réponse brute seule (non vérifiée)", indent=False)
    exemples = [w.Button(description=e[:38] + ("…" if len(e) > 38 else ""), tooltip=e,
                         layout=w.Layout(width="auto")) for e in EXEMPLES]
    etat = w.HTML()

    def envoyer(_=None, question=None):
        q = (question or champ.value).strip()
        if not q or bouton.disabled:
            return
        champ.value = ""
        bouton.disabled = True
        user = w.HTML(STYLE + f"<div class='k-wrap'><div class='k-user'>{_e(q)}</div></div>")
        rep = w.HTML()
        flux = w.Output(layout=w.Layout(border="1px solid #ddd", padding="4px", max_height="320px", overflow="auto"))
        titre_flux = w.HTML()
        histo.children = histo.children + (user, rep, titre_flux, flux)
        flux.layout.display = "none"
        t = time.time()
        etat.value = "<i>⏳ Le modèle travaille… (sur processeur, 1 à 5 minutes)</i>"
        try:
            if c_pensees.value or c_brut.value:
                flux.layout.display = None
                titre_flux.value = (STYLE + "<div class='k-wrap'><div class='k-label'>"
                                    + ("Pensées du modèle" if c_pensees.value else "Réponse brute du modèle")
                                    + " — en direct, NON VÉRIFIÉES</div></div>")
            out, _ = repondre(moteur, q, c_pensees.value, c_probas.value, c_brut.value, sortie_flux=flux)
            rep.value = STYLE + f"<div class='k-wrap'>{out}</div>" if out else ""
            etat.value = f"<small>Répondu en {time.time() - t:.0f} s.</small>"
        except Exception as e:                       # une erreur s'affiche dans la fenêtre au lieu de la bloquer
            rep.value = STYLE + f"<div class='k-wrap'><div class='k-card no'><div class='k-label'>Erreur</div>" \
                                f"<div class='k-ans'>{_e(type(e).__name__)} : {_e(e)}</div></div></div>"
            etat.value = ""
        finally:
            bouton.disabled = False

    bouton.on_click(envoyer)
    champ.observe(lambda ch: envoyer() if ch["name"] == "value" and ch["new"].strip() else None, names="value")
    for b in exemples:
        b.on_click(lambda b: envoyer(question=b.tooltip))
    fenetre = w.VBox([entete, histo, etat, w.HBox([champ, bouton]), w.HBox([c_pensees, c_probas, c_brut]),
                    w.HTML("<small>Exemples :</small>"), w.HBox(exemples, layout=w.Layout(flex_flow="row wrap"))])
    display(fenetre)
    return {"envoyer": envoyer, "histo": histo, "pensees": c_pensees, "probas": c_probas, "brut": c_brut, "champ": champ}
