# Registre des tâches et dépendances

Statuts : `à faire` · `en cours` · `exécutée` · `vérifiée` · `bloquée`.
Chaque tâche a des critères d'acceptation ; « vérifiée » exige une preuve (fichier, test, mesure).

| ID | Tâche | Dépend de | Critères d'acceptation | Statut |
|---|---|---|---|---|
| A1 | Audit environnement (CPU/GPU, réseau, accès) | — | `registers/BLOCKED_ACCESS.md` à jour | vérifiée |
| A2 | Vérifier jetons Kaggle/HF/Cloudflare (lecture) | — | appels authentifiés réussis | vérifiée |
| A3 | Infrastructure persistante (AGENTS, registres, cahier) | — | fichiers présents, poussés | vérifiée |
| D1 | Instantané versionné du site Karolin | A1 | MANIFEST sha256, JSON normalisé | vérifiée |
| D2 | Inventaire R2 lecture seule | A2 | 7 033 objets, 131,67 Go, jsonl | vérifiée |
| D3 | Manifeste images (MD5, droits, statuts) | D1, D2 | 4 223 apparitions / 4 153 photos ; anomalies listées | vérifiée |
| D4 | Mémoire exacte SQLite+FTS5 | D3 | tests `tests/test_api.py` verts | vérifiée |
| D5 | Politique master JPEG (PNG = décodage) | D3 | comparaison pixel sur échantillon | vérifiée (5 paires) |
| D6 | Acquisition littérature HAL (licences via API) | D4 | registre de couverture + textes acquis | exécutée (132 textes extraits / 149 dépôts ; 969 notices seules) |
| D7 | Acquisition littérature Persée (conditions d'usage) | D4 | idem ; statut E par document | bloquée (robots.txt) ; licences établies (2 457 × CC BY-NC-SA) |
| D7b | Internet Archive (domaine public) | D4 | textes + pagination imprimée | exécutée (229 volumes IA entiers + 1 075 articles des premiers volumes Persée, pagination imprimée) |
| D8 | Alignement transcriptions/éditions (MGH, CARo, Tardif) | D4 | jeu aligné ligne ↔ image | en cours (étape 1 vérifiée : 501 mentions de cotes AN dans 56 publications, sous-numéros respectés ; Tardif reporté : OCR IA brouillé) |
| D9 | Jeu d'images prétraité (noyau Kaggle CPU `karolin-d0-images`, pyramide 1024/2048, tar + READY.json) | D3 | READY.json ready=true, 0 erreur MD5 | vérifiée (READY.json : 4 142 photographies, 0 erreur MD5/taille, 172 corrections EXIF) |
| C1 | Contrôle avant lancement GPU/TPU (`karolin.compute.preflight`) | — | refuse E1 a posteriori (pas de PREFLIGHT), accepte CPU | vérifiée |
| E0 | Protocole d'évaluation + partitions sans fuite | D4 | `evaluation/PROTOCOL.md`, tests partitions | vérifiée |
| E1 | Kaggle : matériel + plongements multi-fondations + HOG | E0 | sorties récupérées, débits mesurés | exécutée (ERREUR après dinov3Hp ; plongements dinov2L, dinov3Hp, siglip2 récupérés) |
| E1e | Évaluation des baselines (T1–T5) | E1 | `evaluation/results/e1_baselines.json` | exécutée (fichier présent : 3 fondations × cls/avg, kNN + sonde, IC bootstrap ; reconnaissance ouverte AUROC 0,69 seulement) |
| E2a | KAROLIN-Adapter (projection multi-tâche) — CV groupée | E1 | gain mesuré vs gelé, même protocole | vérifiée (dinov3Hp, CV groupée 5 plis : T1 sceau→souverain 0,42→0,54 ; T4 0,34→0,53 ; T2 MAE 34,6→20,8 ans ; T5 R@10 0,17→0,48 ; IC bootstrap disjoints) |
| E2b | LoRA de la meilleure fondation (Kaggle) | E2a | gain mesuré vs E2a | **fait, mesuré** (v2, 1,08 h T4×2) : LoRA > gelé (sceau +11,5 pts, document +9,6, datation −10,3 ans) mais < adaptateur E2a (document −14,6 pts [−20,5 ; −7,5], détail→recto −19,5) ; ablation : adaptateur E2a conservé (§22). `evaluation/results/e2b_lora.json` |
| E3 | Reconnaissance ouverte conforme | E2a | couverture empirique ≥ niveau visé | à faire |
| E4 | Appariement local géométrique (sceaux/monogrammes) | E1 | preuve localisée sur paires connues | à faire |
| E5 | HTR (CATMuS/CREMMA) évalué puis affiné | D8 | CER mesuré | fait (évalué, non affiné) : Kraken CATMuS Medieval 1.6, test CATMuS latin ≤ XIVe s. (855 lignes tenues à l'écart) CER 3,11 %, chartes 3,78 % ; souscriptions en lettres allongées non lues (essai arrêté, D-025) ; outil `read_handwriting` ; TrOCR comparé (4 modèles, CER 0,31–0,41 sur les mêmes lignes) et écarté |
| K1 | Vérificateur déterministe V1–V6 | D4 | tests adversariaux verts | vérifiée |
| I1 | API + CLI | D4 | tests verts | vérifiée |
| I2 | Serveur MCP | I1 | appel réel par client MCP | vérifiée |
| R1 | Moteur explicatif : schéma de dossier + dossiers pilotes | D4, D8 | dossier vérifié par K1 | en cours : moteur `karolin.engine.dossier` + MCP ; contrôle de contexte `karolin.epistemic.context` (D-019, mesuré sur échantillons tenus à l'écart : 26/29 en v3) ; P4 v2 (citation éditoriale Arnulfus écartée ; 6 faits focaux qualifiés « formule dans l'acte » ou « citation secondaire » ; H1 indécidable) ; P1 v1 (contrôle de pertinence : sceau-gemme de Carloman, buste de ménade d'après Böhmer-Mühlbacher ; antériorité Geib 1891 ; tests indécidables, un seul objet) ; validation par spécialistes non faite |
| P1 | Publication des artefacts (HF) + récupération reproductible | E2a | `deployment/ARTIFACTS.md`, test de rechargement | à faire |
| D10 | Corpus texte v0 (fiches + littérature à droit E), manifeste, sondes | D4, D6, D7b | partitions par publication sans fuite ; sha256 ; jeu Kaggle privé « ready » | vérifiée (≈ 168 M jetons Qwen3 en train ; 22 k sondes train / 2,4 k éval tenues à l'écart ; `arsenegomez/karolin-text-v0`) |
| D11 | Dépôt KAROLINDataset du commanditaire (264 PDF, manifestes) | D4 | provenance + licences déclarées ; texte ou OCR | vérifiée (264 PDF ingérés) |
| D12 | Suivi des citations : sources citées dans chaque PDF ingéré | D10 | références extraites, résolues sans invention (titre ≥ 0,8 + auteur/année), acquises si robots.txt l'autorise | arrêtée au budget de requêtes, reprise possible (4 189 références repérées, 416 identifiées, 23 textes ouverts acquis ; le reste consigné « non identifié ») |
| D13 | Éditions de sources et ouvrages de référence (IA, domaine public ou autorisés) | D4 | robots.txt ; repli DjVu XML ; pas de doublon en mémoire | vérifiée (55 volumes, 43 666 pages ; Pertz 1872 absent d'IA ; étiquette Sickel 1873 corrigée) |
| D14 | Quasi-doublons entre publications ; partitions par groupe | D10 | inclusion de bardeaux ≥ 0,5 | vérifiée (701 paires, 187 groupes ; fuite v0 négligeable : 1 paire) |
| D15 | Pertinence de la littérature par page ; corpus v1 pondéré | D10, D14 | seuils sur calibration, mesure sur test jamais vu | fait : `karolin.training.relevance` (score lexical lissé, plancher par publication) ; test (40 pages) : 6/6 pages pertinentes gardées, 16/23 hors sujet à poids nul, précision des paliers pertinents 0,43 (le périphérique reste souvent à poids plein) ; 54 % des mots pondérés ; corpus v1 `data/training/text_v1` (priorité par palier) |
| K2 | Inférence vérifiée (réponse sourcée, prémisse, entité inconnue, abstention) + banc d'hallucination | K1, D4 | 0 affirmation fausse sur un jeu jamais utilisé pour régler | fait (D-022) : 0/9 911 affirmations fausses ; test B2 4 220/4 220 correctes ; outil MCP `answer_question`, CLI `karolin ask` ; questions ouvertes : moteur de dossiers (non mesuré à cette échelle) |
| L2a | Supervision « lecture fidèle » (preuve → réponse ou abstention ; autre témoin ; prémisse) | K2, D10 | témoins tenus à l'écart et formulations B2 réservés à l'évaluation | fait : `karolin.training.grounded_sft` — 25 963 exemples d'entraînement, 2 688 d'évaluation (manifeste `research/training/grounded_sft_manifest.json`) ; pas encore entraîné |
| L2b | Mesure TPU : Qwen3-8B + LoRA réparti sur 8 cœurs (KerasHub/JAX), corpus v1 pondéré | D15 | test CPU sur 8 appareils simulés ; préflight PRÊT | soumis (`arsenegomez/karolin-l2-tpu` v1) ; résultat en attente |
| L1r | Rechargement de L1 dans un environnement propre (§25) | L1 | empreintes, même tirage, comparaison aux sorties GPU | fait : artefacts complets et vérifiés ; comportement partiellement reproduit (6/10 identiques ; abstention 71,4 % sur base bf16 contre 90,7 % sur NF4) → servir L1 sur sa base NF4. `evaluation/results/l1_reload.json` |
| L1 | LLM Qwen3-8B QLoRA : CPT + SFT, mesure avant/après (perplexité, sondes, invention) | D10, C1 | test CPU réussi ; préflight PRÊT ; gain déclaré même nul | **fait, mesuré** (2026-12-07, 2,44 h T4) : perplexité val 9,65 → 7,92 ; sondes tenues à l'écart : exactitude 9,6 % → 48,2 % (majorité par champ : 32,8 %), abstention 0 → 90,7 % (majorité 77,1 %), invention 100 % → 9,3 % ; dates 2/57 ; CPT ≈ 3 % du corpus v0 (161 jetons/s) — mesure de référence, pas modèle final. `evaluation/results/l1_text_qlora.json` |
| D16 | Dépôt du commanditaire du 2026-12-07 (Crystal clear EN, extrait Henri de France) | D10 | OCR, provenance, corpus en entraînement | fait (D-024) : OCR 0,994 ; corpus v1 reconstruit et publié sur Kaggle avant L2 |
| K3 | Connaissance de la littérature pour l'étude : questions ouvertes, légendes, monogrammes, passages sur les sceaux | D10 | précision mesurée sur test tenu à l'écart | fait (D-025) : 1 723 questions/débats/anomalies (précision 0,55 [0,40–0,69]), 1 210 lectures de légendes, 3 607 passages monogrammes, 2 320 passages sigillaires |
| K4 | Contrôle de nouveauté (« déjà dit par… / non trouvé dans le corpus lu ») | K3 | retrouve un fait connu ; verdict relatif au corpus | fait : `novelty_check` ; Romanorum d'Otton II (981) reconnu comme connu |
| K5 | Fouille de la mémoire exacte : régularités, règles et exceptions, débuts/abandons d'usages, avec nouveauté | K4 | tests statistiques corrigés ; exceptions nommées | fait (v1) : 130 candidats, 2 non trouvés dans le corpus lu ; traits encore grossiers |
| K6 | Atlas sigillaire et des monogrammes par souverain (139) avec lacunes | K3 | lacunes explicites | fait (v1) : 63 souverains avec passages, 71 sans rien ; outil `sovereign_atlas` |
| K7 | Détecteur d'antériorités (première attestation affirmée vs attestation datée en mémoire) | K3, K5 | candidats avec les deux références | en cours |
| D17 | Ouvrages de sigillographie du domaine public (IA) | D13 | robots.txt ; contrôle du titre et de la date | fait : Vrais portraits 1636, Roman 1912, Seyler 1894, Ilgen 1912, Ewald 1914, Demay Flandre t. 1–2 ; Lecoy 1889 et Demay Normandie sans couche OCR ; Posse, Heffner, Trésor 1834 absents d'IA ; Dalas 1991 et Nielen 2011 (corpus royaux) non acquis : dépôt du commanditaire souhaitable |
