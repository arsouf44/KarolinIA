# Versions figées

| Fichier | Usage | Origine |
|---|---|---|
| `lock-cpu.txt` | reproduction CPU complète : tests, mesures CPU, export et service int8 de L2, outils MCP | `pip freeze` de l'environnement où la suite a été exécutée (Python 3.13.18, 2026-12-07), filtré sur les paquets que le code importe |
| `lock-ci.txt` | intégration continue (`.github/workflows/ci.yml`) : ensemble léger, sans mémoire réelle ni torch | sous-ensemble de `lock-cpu.txt` |
| `lock-tpu-kernel.txt` | test fumée CPU du noyau L2 (KerasHub/JAX, 8 appareils simulés) | venv local du test fumée ; sur Kaggle, la pile JAX/Keras de l'image TPU est conservée et seul `keras-hub==0.34.0` est installé si besoin |
| `lock-htr.txt` | interpréteur séparé du HTR (Kraken), désigné par `KAROLIN_HTR_PYTHON` | venv de la mesure E5 |

```bash
pip install -r requirements/lock-cpu.txt --extra-index-url https://download.pytorch.org/whl/cpu
PYTHONPATH=src python -m pytest -q tests -o tmp_path_retention_policy=none
```

Les plages de `pyproject.toml` restent souples (installation en bibliothèque) ; ces fichiers fixent la
reproduction exacte. Sans la mémoire réelle (`knowledge/karolin.db`, ~2 Go, régénérable par
`python3 -m karolin.kb.build`), les tests qui la lisent sont sautés ; `KAROLIN_TEST_NO_DB=1` simule son
absence sur une machine qui l'a. Les tests qui demandent une dépendance optionnelle absente sont sautés
(`pytest.importorskip`), jamais en échec.
