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

Outils exposés : `search_acts`, `get_act_dossier`, `search_literature`, `get_seal_types`,
`build_chronology`, `corpus_statistics`, `find_counterexamples`, `verify_proposition`,
`similar_images`, `coverage_report`.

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

## Capacités prévues (non encore exposées)
identification de sceau avec dossier d'expertise, comparaison de sceaux et de monogrammes,
reconstitution d'empreinte, transcription, traduction, comparaison de formulaires, dossiers
explicatifs. Elles seront ajoutées après validation expérimentale.
