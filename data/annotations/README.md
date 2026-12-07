# data/annotations — annotations scientifiques (cahier §26)

État au 2026-12-07 : **aucune annotation n'est stockée dans ce dossier**. Les annotations réelles du projet
sont versionnées à côté de leur évaluation, dans `evaluation/` (liste et effectifs : `benchmarks/cases/README.md`).

| Annotation | Emplacement | Annotateur | Droits |
|---|---|---|---|
| Bornes de 80 actes d'édition | `evaluation/acts/segmentation_gold.jsonl` | l'agent | identifiants d'actes seulement, aucun texte |
| Pertinence de 128 pages | `evaluation/relevance/relevance_gold.jsonl` | l'agent | identifiants de pages, aucun texte |
| Contexte de 122 citations P4 | `evaluation/context/p4_context_gold.jsonl` | l'agent | citations courtes (≤ 300 caractères) |
| Questions ouvertes (200 extraits) | `evaluation/knowledge/open_questions_{gold,train}.jsonl` | Claude | indices et empreintes, citations courtes |
| Régions de souscription (76) | table `region` de la mémoire exacte, depuis le catalogue Karolin | catalogue du site | données du commanditaire |

Aucune annotation n'a été relue par un spécialiste. Les annotations futures qui contiendraient du texte de la
littérature au-delà de citations courtes restent hors dépôt (dépôt public ; `data/` lourd est ignoré par Git).
