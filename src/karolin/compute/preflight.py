"""Contrôle avant lancement Kaggle : AUCUN noyau GPU/TPU n'est soumis si tout n'est pas prêt.

Règle du commanditaire (2026-12-06) : « N'utilise pas le GPU ni le TPU inutilement : pour lancer,
il faut que le modèle soit prêt et que le dataset aussi. Tout doit être prêt. »

Un noyau qui demande un accélérateur doit contenir `PREFLIGHT.json` :
{
  "estimated_hours": 1.5,                    # durée estimée (mesurée sur un test CPU ou une exécution antérieure)
  "smoke": {"command": "...", "passed_commit": "<sha git>", "date": "AAAA-MM-JJ"},
  "inputs_ready": ["arsenegomez/karolin-d0-images"],  # noyaux sources dont READY.json doit dire ready=true
  "internet_justification": null             # internet coupé par défaut sur GPU/TPU (rien à télécharger)
}
Contrôles : (1) test CPU réussi sur le commit courant du code du noyau ; (2) toutes les entrées
montées (`kernel_sources`) sont terminées et déclarées prêtes ; (3) internet désactivé ou justifié ;
(4) quota restant ≥ 1,25 × durée estimée ; (5) délai maximal (`-t`) ≤ 1,5 × estimation.
Les noyaux CPU passent sans condition (pas de quota d'accélérateur).

Usage :
  python -m karolin.compute.preflight check kaggle/<noyau>
  python -m karolin.compute.preflight push  kaggle/<noyau>     # ne soumet que si tout passe
  python -m karolin.compute.preflight quota

Total déclaré : KAROLIN_GPU_QUOTA_TOTAL_H / KAROLIN_TPU_QUOTA_TOTAL_H remplacent le total renvoyé par
l'API quand la page du compte affiche autre chose (2026-12-08 : API 6 h, page 30 h pour le GPU).
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]


def quota() -> dict:
    """Quota d'accélérateurs réel du compte (API Kaggle, lecture seule)."""
    from kaggle.api.kaggle_api_extended import KaggleApi
    from kagglesdk.kernels.types.kernels_api_service import ApiGetAcceleratorQuotaStatisticsRequest
    api = KaggleApi(); api.authenticate()
    with api.build_kaggle_client() as kc:
        d = kc.kernels.kernels_api_client.get_accelerator_quota_statistics(
            ApiGetAcceleratorQuotaStatisticsRequest()).to_dict()

    def sec(s):
        return float(str(s).rstrip("s").split(".")[0] or 0) if s else 0.0
    out = {"refresh": d.get("quotaRefreshTime")}
    for k in ("gpuQuota", "tpuQuota"):
        q = d.get(k, {})
        used, total = sec(q.get("timeUsed")), sec(q.get("totalTimeAllowed"))
        out[k] = {"used_h": round(used / 3600, 2), "total_h": round(total / 3600, 2),
                  "remaining_h": round((total - used) / 3600, 2), "total_source": "api"}
    return apply_declared_totals(out)


def apply_declared_totals(out: dict, env: dict | None = None) -> dict:
    """Total hebdomadaire déclaré par l'opérateur, lu sur la page Kaggle.

    Constat du 2026-12-08 : l'API renvoie totalTimeAllowed = 6 h pour le GPU alors que la page
    du compte affiche 30 h (« 25h 26m available of 30h », avec le même temps consommé). Le temps
    consommé reste celui de l'API ; seul le total est remplacé, et la source est consignée.
    """
    env = os.environ if env is None else env
    for k, var in (("gpuQuota", "KAROLIN_GPU_QUOTA_TOTAL_H"), ("tpuQuota", "KAROLIN_TPU_QUOTA_TOTAL_H")):
        v = env.get(var)
        if v and k in out:
            total = float(v)
            out[k]["api_total_h"] = out[k]["total_h"]
            out[k]["total_h"] = total
            out[k]["remaining_h"] = round(total - out[k]["used_h"], 2)
            out[k]["total_source"] = f"déclaré ({var}, page du compte Kaggle)"
    return out


def kernel_status(ref: str) -> str:
    r = subprocess.run(["kaggle", "kernels", "status", ref], capture_output=True, text=True, timeout=120)
    return (r.stdout + r.stderr).strip()


def input_ready(ref: str) -> tuple[bool, str]:
    st = kernel_status(ref)
    if "COMPLETE" not in st:
        return False, f"{ref} : statut {st!r}"
    with tempfile.TemporaryDirectory() as d:
        subprocess.run(["kaggle", "kernels", "output", ref, "-p", d, "--file-pattern", r"^READY\.json$"],
                       capture_output=True, text=True, timeout=300)
        p = Path(d) / "READY.json"
        if not p.exists():
            return False, f"{ref} : READY.json absent de la sortie"
        r = json.loads(p.read_text())
    if not r.get("ready") or r.get("smoke"):
        return False, f"{ref} : READY.json ready={r.get('ready')} smoke={r.get('smoke')}"
    return True, f"{ref} : prêt ({r.get('photographs', '?')} éléments, manifeste {str(r.get('manifest_sha256'))[:12]})"


def git_head_for(path: Path) -> str:
    r = subprocess.run(["git", "log", "-1", "--format=%H", "--", str(path)], capture_output=True, text=True, cwd=ROOT)
    return r.stdout.strip()


def check(kdir: Path, timeout_s: int | None = None) -> tuple[bool, list[str]]:
    meta = json.loads((kdir / "kernel-metadata.json").read_text())
    accel = meta.get("enable_gpu") or meta.get("enable_tpu")
    msgs = []
    if not accel:
        return True, [f"{meta['id']} : noyau CPU (aucun quota d'accélérateur consommé)"]
    pf_path = kdir / "PREFLIGHT.json"
    if not pf_path.exists():
        return False, [f"{meta['id']} demande un accélérateur mais n'a pas de PREFLIGHT.json"]
    pf = json.loads(pf_path.read_text())
    ok = True
    # (1) test CPU sur le code courant
    code = kdir / meta["code_file"]
    head = git_head_for(code)
    smoke = pf.get("smoke") or {}
    if not smoke.get("passed_commit"):
        ok = False; msgs.append("ÉCHEC test CPU : aucun test réussi déclaré")
    elif head and not head.startswith(smoke["passed_commit"]) and not smoke["passed_commit"].startswith(head[:12]):
        ok = False; msgs.append(f"ÉCHEC test CPU : déclaré pour {smoke['passed_commit'][:12]}, code modifié depuis ({head[:12]})")
    else:
        msgs.append(f"ok test CPU ({smoke.get('command')}) sur {smoke['passed_commit'][:12]}")
    r = subprocess.run(["git", "status", "--porcelain", "--", str(kdir)], capture_output=True, text=True, cwd=ROOT)
    if r.stdout.strip():
        ok = False; msgs.append("ÉCHEC : modifications non committées dans le dossier du noyau")
    # (2) entrées prêtes
    declared = set(pf.get("inputs_ready") or [])
    mounted = set(meta.get("kernel_sources") or [])
    if declared != mounted:
        ok = False; msgs.append(f"ÉCHEC : inputs_ready {sorted(declared)} ≠ kernel_sources {sorted(mounted)}")
    for ref in sorted(mounted):
        good, m = input_ready(ref)
        ok &= good; msgs.append(("ok " if good else "ÉCHEC ") + m)
    for ref in meta.get("dataset_sources") or []:           # jeux privés : doivent exister et être prêts
        r = subprocess.run(["kaggle", "datasets", "status", ref], capture_output=True, text=True, timeout=120)
        st = (r.stdout + r.stderr).strip().lower()
        good = r.returncode == 0 and "ready" in st
        ok &= good; msgs.append(("ok " if good else "ÉCHEC ") + f"jeu {ref} : {st[-80:] or 'statut inconnu'}")
    for ref in meta.get("model_sources") or []:              # modèles : l'instance doit exister (lecture seule)
        inst = "/".join(ref.split("/")[:4])
        r = subprocess.run(["kaggle", "models", "instances", "get", inst], capture_output=True, text=True, timeout=120)
        good = r.returncode == 0 and '"versionId"' in r.stdout
        ok &= good; msgs.append(("ok " if good else "ÉCHEC ") + f"modèle {ref}")
    if not mounted and not meta.get("dataset_sources") and not meta.get("model_sources"):
        ok = False; msgs.append("ÉCHEC : aucune donnée montée — un noyau GPU/TPU ne télécharge pas ses données")
    # (3) internet
    if meta.get("enable_internet") and not pf.get("internet_justification"):
        ok = False; msgs.append("ÉCHEC : internet activé sans justification (tout doit être monté à l'avance)")
    # (4) quota et (5) délai maximal
    est = float(pf.get("estimated_hours") or 0)
    if est <= 0:
        ok = False; msgs.append("ÉCHEC : estimated_hours manquant")
    q = quota()
    rem = q["tpuQuota" if meta.get("enable_tpu") else "gpuQuota"]["remaining_h"]
    if rem < 1.25 * est:
        ok = False; msgs.append(f"ÉCHEC quota : reste {rem} h < 1,25 × {est} h")
    else:
        qk = q["tpuQuota" if meta.get("enable_tpu") else "gpuQuota"]
        msgs.append(f"ok quota : reste {rem} h pour {est} h estimées (total {qk['total_source']}, renouvellement {q['refresh']})")
    if timeout_s and est > 0 and timeout_s > 1.5 * est * 3600:
        ok = False; msgs.append(f"ÉCHEC : délai maximal {timeout_s} s > 1,5 × estimation")
    return ok, msgs


def push(kdir: Path) -> int:
    meta = json.loads((kdir / "kernel-metadata.json").read_text())
    pf = json.loads((kdir / "PREFLIGHT.json").read_text()) if (kdir / "PREFLIGHT.json").exists() else {}
    timeout_s = int(1.5 * float(pf.get("estimated_hours", 0)) * 3600) or None
    if timeout_s and pf.get("max_session_hours"):   # plafond de session déclaré (TPU Kaggle : ~9 h signalées)
        timeout_s = min(timeout_s, int(float(pf["max_session_hours"]) * 3600))
    ok, msgs = check(kdir, timeout_s)
    print("\n".join(msgs))
    if not ok:
        print("REFUS : le noyau n'est pas soumis.")
        return 2
    cmd = ["kaggle", "kernels", "push", "-p", str(kdir)]
    if meta.get("enable_gpu"):
        cmd += ["--accelerator", meta.get("accelerator", "NvidiaTeslaT4")]
    elif meta.get("enable_tpu"):
        cmd += ["--accelerator", meta.get("accelerator", "TpuV5E8")]
    if timeout_s:
        cmd += ["-t", str(timeout_s)]
    print("soumission :", " ".join(cmd))
    return subprocess.run(cmd).returncode


def main(argv=None):
    a = argv or sys.argv[1:]
    if not a or a[0] not in ("check", "push", "quota"):
        print(__doc__); return 1
    if a[0] == "quota":
        print(json.dumps(quota(), indent=1)); return 0
    kdir = Path(a[1])
    if a[0] == "check":
        ok, msgs = check(kdir)
        print("\n".join(msgs)); print("PRÊT" if ok else "NON PRÊT"); return 0 if ok else 2
    return push(kdir)


if __name__ == "__main__":
    sys.exit(main())
