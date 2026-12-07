# Intégration avec Claude (MCP) et CLI

## Serveur MCP (stdio)
Prérequis : `pip install -e .[mcp]` puis mémoire construite (`python -m karolin.kb.build`) ou
récupérée (voir `deployment/ARTIFACTS.md`).

Configuration Claude Code — fichier `.mcp.json` à la racine d'un projet :
```json
{
  "mcpServers": {
    "karolin": {
      "command": "python",
      "args": ["integration/mcp_server.py"],
      "env": {"PYTHONPATH": "src"}
    }
  }
}
```

Outils exposés (29), par usage :

- **Étude de la littérature et inédit (D-025)** : `open_questions` (questions, débats, anomalies déclarés par
  les auteurs ; filtre appris, précision 0,74), `novelty_check` (une idée a-t-elle déjà été formulée dans le
  corpus lu ?), `pattern_candidates` (régularités et exceptions mesurées), `test_hypothesis` et `list_traits`
  (mettre une hypothèse à l'épreuve sur les actes, les témoins ou les types de sceaux), `first_attestations`.
- **Sceaux et monogrammes** : `sovereign_atlas`, `seal_legends`, `monogram_passages`, `get_seal_types`.
- **Actes** : `search_acts`, `get_act_dossier`, `search_edition_acts`, `get_edition_act`, `build_chronology`,
  `corpus_statistics`, `find_counterexamples`.
- **Littérature** : `search_literature`, `search_literature_fulltext`.
- **Réponse vérifiée et dossiers** : `answer_question`, `verify_proposition`, `build_dossier`, `get_dossier`,
  `list_dossiers`, `coverage_report`.
- **Modèle de langue L2** : `ask_model_literature` (le modèle lit des passages de la littérature retrouvés par
  BM25 ; ne sort qu'une citation mot pour mot avec référence et page imprimée), `ask_model` (le modèle lit la notice de la mémoire exacte ; seule sort une valeur
  retrouvée mot pour mot dans la preuve puis validée par V1–V6 ; `modele_absent` tant que `KAROLIN_L2_DIR` ne
  désigne pas le dossier int8 produit après l'entraînement).
- **Images et écriture** : `similar_images`, `read_handwriting` (Kraken CATMuS, CER 3,1 % ; `available:false`
  si le moteur n'est pas installé).

Chaque réponse porte ses sources, sa qualification (mesure, limites) et ne présente jamais une capacité
absente comme disponible.

## CLI
```bash
PYTHONPATH=src python -m karolin.cli search "monogramme" --sovereign robert2
```
```bash
PYTHONPATH=src python -m karolin.cli dossier K-1-7-1
```
```bash
PYTHONPATH=src python -m karolin.cli counter seal_status conserve --sovereign louis7
```

## Capacités non exposées (déclarées)
identification de sceau avec dossier d'expertise, comparaison visuelle de sceaux et de monogrammes,
reconstitution d'empreinte, traduction, collation des variantes entre témoins : non implémentées
(voir `registers/REQUIREMENTS_MATRIX.md`). Le LLM affiné (L2) n'est pas encore entraîné.
