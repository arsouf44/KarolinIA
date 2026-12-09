# Faire tourner KAROLIN (L2) sur un PC Windows — PowerShell

Prérequis : Windows 10/11 64 bits, **16 Go de mémoire vive au moins**, **≈ 40 Go libres** (base Qwen3-8B téléchargée
≈ 16 Go le temps de la construction, version int8 ≈ 9 Go, mémoire KAROLIN ≈ 2,5 Go), Python 3.13 et Git installés
(`winget install Python.Python.3.13` puis `winget install Git.Git`), un jeton d'API Kaggle (compte `arsenegomez`).
Pas de GPU nécessaire : tout tourne sur le processeur (lent : plusieurs secondes par réponse courte).

## 1. Code et environnement
```powershell
git clone https://github.com/arsouf44/KarolinIA.git
cd KarolinIA
git checkout claude/determined-dirac-l2gm82
py -3.13 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements\lock-cpu.txt --extra-index-url https://download.pytorch.org/whl/cpu
pip install six
$env:PYTHONPATH = "src"
```
Si PowerShell refuse `Activate.ps1` : `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`.

## 2. Accès Kaggle (jeux privés)
```powershell
$env:KAGGLE_API_TOKEN = "KGAT_xxxxxxxx"   # le jeton seul, sans < >
```
(ou fichier `%USERPROFILE%\.kaggle\kaggle.json`). Ne jamais mettre ce jeton dans le dépôt (public).

## 3. Mémoire KAROLIN (obligatoire : barrière, mémoire exacte, outils)
```powershell
kaggle datasets download arsenegomez/karolin-backup-knowledge-db -p . --unzip
```
L'archive contient déjà le dossier `knowledge\` : on la décompresse à la racine (`-p .`). Vérifie que `knowledge\karolin.db` existe (≈ 2,5 Go).

## 4. Le modèle L2 entraîné
**Voie A — version int8 prête (dès que le jeu `karolin-l2-int8-v1` est publié)** :
```powershell
kaggle datasets download arsenegomez/karolin-l2-int8-v1 -p models\l2_int8 --unzip
```
**Voie B — la construire soi-même à partir de l'adaptateur (disponible dès maintenant)** :
```powershell
kaggle datasets download arsenegomez/karolin-l2-adapter-v1 -p models\l2_adapter --unzip
python -m karolin.inference.int8 build models\qwen3_8b models\l2_int8 --lora models\l2_adapter\l2_lora.weights.lora.h5 --hf-repo Qwen/Qwen3-8B
```
La voie B télécharge Qwen3-8B (Apache-2.0) fragment par fragment depuis Hugging Face, fusionne le LoRA et quantifie
en int8 ; empreintes dans `models\l2_int8\QUANT_MANIFEST.json`. Le dossier `models\qwen3_8b` peut être supprimé ensuite.

## 5. Utiliser
**Poser soi-même ses questions au modèle** (au clavier ; ligne vide ou `q` pour sortir) :
```powershell
$env:KAROLIN_L2_DIR = "models\l2_int8"
python -m karolin.inference.ask
```
Chaque réponse affiche la sortie brute du modèle (non vérifiée : une question libre n'a pas d'identifiants que la
barrière sait recalculer) et, quand les règles KAROLIN traitent la question, leur réponse vérifiée. Une seule question :
`python -m karolin.inference.ask "De mémoire, quels types de sceaux de Raoul inventorie Douët d'Arcq ?"`.
Lecture d'un passage : `python -m karolin.inference.ask --preuve passage.txt "Que dit ce passage du sceau ?"`.

Lecteur de notices sous barrière :
```powershell
python -m karolin.inference.reader "Où l'acte K-1-7-2 a-t-il été donné ?"
```
Mesure sous barrière universelle (jeu tenu à l'écart v3) :
```powershell
python -m karolin.inference.reader --eval-v3 34
```
Mémoire exacte d'abord (sans modèle, toutes les formes « de mémoire ») ; il faut le jeu tenu à l'écart v3 :
```powershell
kaggle datasets download arsenegomez/karolin-grounded-sft-v3 -p data\training\grounded_sft_v3 --unzip
python -m karolin.inference.exact_memory --eval
```
Avec Claude (Claude Code ou Claude Desktop), serveur d'outils MCP — fichier `.mcp.json` à la racine du dépôt :
```json
{"mcpServers": {"karolin": {"command": ".venv\\Scripts\\python.exe", "args": ["integration/mcp_server.py"],
  "env": {"PYTHONPATH": "src", "KAROLIN_L2_DIR": "models\\l2_int8"}}}}
```
Les variables `$env:` ne valent que pour la fenêtre PowerShell ouverte : les redéfinir à chaque nouvelle fenêtre.
