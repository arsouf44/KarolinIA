# research/ai — recherche fondamentale en intelligence artificielle (cahier §6, §26)

| Fichier | Contenu |
|---|---|
| `ARCHITECTURES_CANDIDATES.md` | comparaison des architectures candidates (RAG sur généraliste, modèle affiné seul, hybride retenu, multimodal de bout en bout) et des options de perception visuelle, avec les mesures réelles et ce qui changerait la décision |

État déclaré : le cahier §6 demande l'étude d'une quarantaine de familles (Transformer, espaces d'état, mémoire
externe, graphes, neuro-symbolique, JEPA, calibration, détection hors distribution…). Seules sont **prototypées et
mesurées** dans ce dépôt : la mémoire exacte avec vérification symbolique, l'apprentissage métrique multitâche
(E2a), l'adaptation LoRA (E2b, L1) et la recherche lexicale. Aucune revue écrite des autres familles n'existe
encore ici ; elle n'est pas simulée.
