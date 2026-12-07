# benchmarks/cases — cas historiques d'apprentissage et d'évaluation (cahier §26)

État au 2026-12-07 : **aucun cas n'est encore rangé ici**. Les jeux de vérité réels existent, mais dans
`evaluation/`, à côté du code qui les note. Ce dossier fixe le format commun des futurs cas, notamment de
l'« examen par cœur » demandé en phase A (`OBJECTIF.md`), qui n'existe pas encore.

## Jeux de vérité existants (versionnés)

| Fichier | Lignes | Tâche | Annoté par | Résultat |
|---|---|---|---|---|
| `evaluation/acts/segmentation_gold.jsonl` | 80 | bornes des actes extraits des éditions (début et fin justes) | l'agent | `evaluation/results/acts_extraction.json` |
| `evaluation/relevance/relevance_gold.jsonl` | 128 | pertinence d'une page de littérature (calibration, dev, test) | l'agent | `evaluation/results/relevance.json` |
| `evaluation/context/p4_context_gold.jsonl` | 122 | formule authentique ou citation éditoriale (P4, D-019) | l'agent | `evaluation/results/context_classifier_p4.json` |
| `evaluation/knowledge/open_questions_gold.jsonl` | 80 | passage signalant une question ouverte (calibration, test) | Claude | `evaluation/knowledge/open_questions_filter.json` |
| `evaluation/knowledge/open_questions_train.jsonl` | 120 | idem, entraînement du filtre appris | Claude | idem |
| `evaluation/inference/grounded_questions.jsonl` | 9 911 | questions sur les champs des notices (gabarits, paraphrases, entités inventées, prémisses fausses, hors domaine) | généré par l'agent | `evaluation/results/grounded_inference.json` |
| `evaluation/splits/T1…T5*.jsonl` | — | tâches visuelles (souverain, date, type, détail → recto, ensemble ouvert) | métadonnées du site Karolin | `evaluation/results/e1_baselines.json`, `e2a_adapter_dinov3Hp.json`, `e2b_lora.json` |

Limites communes : petits effectifs (80 à 128 cas par tâche annotée), un seul annotateur, aucune relecture par un
spécialiste. Le banc des 9 911 questions ne compte que 20 formulations de test croisées avec 211 témoins.

## Format prévu d'un cas (`<tâche>/<id>.json`)

```json
{"id": "...", "tache": "par_coeur|legende|formule|recherche_inverse|...", "question": "...",
 "attendu": {"valeur": "...", "abstention_admise": false},
 "preuves": [{"ref_type": "witness|publication|edition_act|region", "ref_id": "...", "page": null, "quote": "..."}],
 "annotation": {"par": ["agent", "session Claude indépendante"], "arbitrage": "commanditaire|null", "date": "..."},
 "partition": "dev|test", "groupe_independance": "..."}
```

Règle : un cas de test n'est jamais utilisé pour régler un composant ; double annotation, arbitrage par le
commanditaire ; au moins 200 cas par tâche avant de publier un taux.
