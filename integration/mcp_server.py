"""Serveur MCP de KAROLIN UNIVERSALIS (transport stdio) — interface d'interrogation pour Claude.

Lancement :  PYTHONPATH=src python integration/mcp_server.py
Configuration Claude Code (.mcp.json) : voir integration/README.md.

Chaque outil renvoie un objet JSON structuré et auditable (sources, statut épistémique,
caractère exhaustif ou non). Les capacités non encore validées le disent explicitement.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from mcp.server.mcpserver import MCPServer  # noqa: E402

from karolin import api  # noqa: E402

server = MCPServer(
    name="karolin-universalis",
    title="KAROLIN UNIVERSALIS",
    version="0.1.0",
    instructions=(
        "Mémoire scientifique et outils d'analyse des actes royaux, sceaux et chancelleries "
        "(époque mérovingienne – 1364). Les résultats distinguent information éditoriale, "
        "observation, résultat expérimental et hypothèse. Utiliser verify_proposition avant de "
        "présenter une affirmation comme validée. Le mode exhaustive=True renvoie TOUS les résultats."
    ),
)


@server.tool(description="Recherche d'actes (témoins) par texte (FTS5 : OR, NOT, préfixe*), souverain, années, "
                         "classe de tradition (original, pseudo_original, faux_medieval, vidimus…), état du sceau, type.")
def search_acts(query: str = "", sovereign: str = "", year_from: int | None = None, year_to: int | None = None,
                tradition_class: str = "", seal_status: str = "", act_type: str = "",
                limit: int = 50, exhaustive: bool = False) -> dict:
    return api.search_witnesses(query or None, sovereign or None, year_from, year_to, tradition_class or None,
                                seal_status or None, act_type or None, None, limit, exhaustive)


@server.tool(description="Réponse VÉRIFIÉE à une question sur un témoin (date, lieu, type, tradition, support, sceau, "
                         "monogramme, cote, bénéficiaire, souverain) : valeur tirée de la notice et contrôlée mot pour mot "
                         "par le vérificateur, prémisse fausse signalée, témoin inexistant refusé, abstention sinon. "
                         "Statuts : repondu, premisse_corrigee, abstention, entite_inconnue, question_non_prise_en_charge.")
def answer_question(question: str) -> dict:
    return api.answer_question(question)


@server.tool(description="Question sur un témoin lue par le MODÈLE DE LANGUE L2 (Qwen3-8B entraîné à la lecture fidèle, "
                         "int8 sur CPU) : le modèle lit la notice tirée de la mémoire exacte ; sa réponse ne sort que si la "
                         "barrière la retrouve mot pour mot dans la notice et que le vérificateur V1–V6 l'accepte, sinon "
                         "abstention motivée (sortie brute consignée). Les règles d'answer_question restent la réponse de "
                         "référence ; le modèle sert aux formulations qu'elles ne reconnaissent pas (statut "
                         "repondu_par_le_modele, champ lu déclaré). Sans modèle installé (KAROLIN_L2_DIR) : modele_absent.")
def ask_model(question: str) -> dict:
    return api.ask_model(question)


@server.tool(description="Question sur la LITTÉRATURE lue par le modèle L2 : passages retrouvés dans le texte intégral (requête "
                         "`query`, sinon la question), mis en forme comme à l'entraînement ; ne sort qu'une citation retrouvée "
                         "mot pour mot dans le passage désigné, avec référence et page imprimée (statut cite), un renvoi "
                         "vérifié (renvoi) ou une abstention. Sans modèle installé : modele_absent (passages renvoyés).")
def ask_model_literature(question: str, query: str = "") -> dict:
    return api.ask_model_literature(question, query)


@server.tool(description="CONTRÔLE DE NOUVEAUTÉ d'une hypothèse : cherche dans toute la littérature lue (≈ 237 000 pages, "
                         "toutes langues) les passages réunissant les mêmes éléments (souverains, notions, années, mots rares). "
                         "Verdicts : deja_formule_probable, partiellement_formule, non_trouve_dans_le_corpus_lu (jamais « inédit » absolu).")
def novelty_check(claim: str, k: int = 10) -> dict:
    return api.novelty_check(claim, k)


@server.tool(description="Questions OUVERTES déclarées par les auteurs : non résolu, débat, anomalie signalée, étude à faire ; "
                         "filtres thème (sceau, legende, monogramme, chancellerie, acte…), souverain (id), catégorie, mot. "
                         "Filtre appris par défaut (précision 0,74, rappel 0,77 sur test ; relevé brut 0,55) ; "
                         "probables_seulement=false rend tout le relevé. Passages à lire avant usage.")
def open_questions(topic: str = "", sovereign: str = "", category: str = "", query: str = "", limit: int = 50,
                   probables_seulement: bool = True) -> dict:
    return api.open_questions(topic, sovereign, category, query, limit, probables_seulement)


@server.tool(description="LÉGENDES SIGILLAIRES : catalogue Douët d'Arcq + toutes les lectures relevées dans la littérature "
                         "(publication, page, nom latin lu, souverains nommés autour).")
def seal_legends(sovereign: str = "", query: str = "", limit: int = 100) -> dict:
    return api.seal_legends(sovereign, query, limit)


@server.tool(description="PREMIÈRES ATTESTATIONS : affirmations de la littérature (« pour la première fois », « n'est pas connu "
                         "avant », « erstmals », « earliest »…) et attestations datées de la mémoire, côte à côte, pour une notion "
                         "(contre-sceau, intaille, cristal, plomb, or, buste, couronne, sceptre, trone, lauree, lys, globe, "
                         "monogramme, lacs) : vérifier ou réfuter une antériorité.")
def first_attestations(concept: str, sovereign: str = "") -> dict:
    return api.first_attestations(concept, sovereign)


@server.tool(description="ATLAS d'un souverain ou d'une reine (id, ex. charles2, louis7, l1, judith) : sceaux (types Douët d'Arcq, "
                         "état des sceaux des témoins, photographies, légendes lues dans la littérature, passages descriptifs "
                         "et traits observés, questions ouvertes) et monogrammes (passages, traits, notices, images), avec les lacunes.")
def sovereign_atlas(sovereign: str) -> dict:
    return api.sovereign_atlas(sovereign)


@server.tool(description="DOSSIER SIGILLAIRE approfondi d'un souverain (id, ex. raoul, carloman2) : chaque témoin et l'état "
                         "de son sceau, les vues du sceau et leur position dans l'image entière (coordonnées du maître), les types "
                         "Douët d'Arcq avec corrections argumentées (ex. C-001), les légendes lues, les pages de la littérature "
                         "classées (homonymes pénalisés), les voisins chronologiques et les lacunes. Pour l'étude d'un sceau précis.")
def seal_dossier(sovereign: str) -> dict:
    return api.seal_dossier(sovereign)


@server.tool(description="SITE KAROLIN, rubriques hors notices : trésors et objets royaux (bagues et matrices sigillaires : "
                         "Childéric, Radegonde, Constance de Castille, saint Louis…), effigies, les 52 souscriptions du diplôme de "
                         "Clovis II (K 2 n° 3) avec lecture, traduction et biographie de chaque souscripteur, articles (monogramme "
                         "royal, chancellerie et cour, derniers Carolingiens, testament de Philippe Auguste), maires du palais, "
                         "éditions de référence. kind = tresor, portrait, souscription, article, personne, maire_du_palais, editions…")
def site_knowledge(query: str = "", kind: str = "", sovereign: str = "", entry_id: str = "", limit: int = 30) -> dict:
    return api.site_knowledge(query, kind, sovereign, entry_id, limit)


@server.tool(description="TEXTES DES ACTES : texte latin établi et traduction française de 321 actes (formules, invocation, "
                         "suscription, annonce du sceau, souscriptions, date), avec édition suivie, état (complet/partiel) et "
                         "remarques. lang = latin | french | remarks. Le texte d'un acte précis est aussi dans get_witness.")
def act_texts(query: str = "", sovereign: str = "", lang: str = "", limit: int = 30) -> dict:
    return api.act_texts(query, sovereign, lang, limit)


@server.tool(description="MONOGRAMMES : passages de la littérature (par souverain ou mot) et mentions des notices Karolin.")
def monogram_passages(sovereign: str = "", query: str = "", limit: int = 100) -> dict:
    return api.monogram_passages(sovereign, query, limit)


@server.tool(description="CANDIDATS À L'INÉDIT : régularités, règles et exceptions nommées, débuts/abandons d'usages mesurés "
                         "dans les actes et les témoins, avec test statistique et verdict de nouveauté contre la littérature. "
                         "Filtre verdict=non_trouve_dans_le_corpus_lu pour la frontière.")
def pattern_candidates(kind: str = "", verdict: str = "", group: str = "", limit: int = 50) -> dict:
    return api.pattern_candidates(kind, verdict, group, limit)


@server.tool(description="METTRE À L'ÉPREUVE UNE HYPOTHÈSE sur les actes des éditions (population=actes), les témoins "
                         "Karolin (temoins) ou les types de sceaux royaux du catalogue Douët d'Arcq (sceaux : traits de "
                         "légende leg_* et d'image img_*). si = trait A, alors = trait B (facultatif). Trait : nom (list_traits), "
                         "re:<regex> sur le texte latin normalisé, a & b & !c, ou a | b. Renvoie table 2×2, Fisher, "
                         "exceptions NOMMÉES avec extrait, répartition par émetteur et quart de siècle, bornes datées ; "
                         "comparer_emetteur ou coupure_annee pour comparer deux groupes ; enonce = l'hypothèse en une "
                         "phrase, contrôlée contre la littérature lue. À appeler avant d'avancer toute hypothèse.")
def test_hypothesis(si: str, alors: str = "", population: str = "actes", emetteur: str = "",
                    annee_min: int | None = None, annee_max: int | None = None, comparer_emetteur: str = "",
                    coupure_annee: int | None = None, enonce: str = "", edition: str = "",
                    annees_sures: bool = True, max_exceptions: int = 30) -> dict:
    return api.test_hypothesis(si, alors, population, emetteur, annee_min, annee_max, comparer_emetteur,
                               coupure_annee, enonce, edition, annees_sures, max_exceptions)


@server.tool(description="Traits disponibles pour test_hypothesis (formules, recognitions, notaires, sceaux, attaches…) "
                         "avec leur fréquence, et syntaxe des traits composés.")
def list_traits(population: str = "actes") -> dict:
    return api.list_traits(population)


@server.tool(description="Lecture HTR qualifiée (Kraken + CATMuS Medieval 1.6) d'une image locale : ligne déjà "
                         "découpée (line=true) ou page entière (segmentation automatique). Texte graphématique NON ÉDITÉ "
                         "(abréviations non résolues), confiance par ligne, CER mesuré sur le test CATMuS ; "
                         "available=false si le moteur n'est pas installé.")
def read_handwriting(image_path: str, line: bool = False) -> dict:
    return api.read_handwriting(image_path, line)


@server.tool(description="Dossier intégral d'un témoin (ex. K-1-7-1) : notice, acte juridique, images et repères, "
                         "régions, propositions éditoriales, types de sceaux du souverain, liens externes.")
def get_act_dossier(witness_id: str) -> dict:
    return api.get_witness(witness_id)


@server.tool(description="Recherche dans le TEXTE INTÉGRAL des actes extraits un par un des éditions de sources "
                         "(FTS5 sur texte, intitulation, date, recognition) ; renvoie édition, page, numéro, qualité.")
def search_edition_acts(query: str = "", publication: str = "", linked_only: bool = False, limit: int = 50,
                        exhaustive: bool = False) -> dict:
    return api.search_edition_acts(query or None, publication or None, linked_only, limit, exhaustive)


@server.tool(description="Texte intégral d'un acte d'édition (ex. act:1a2b3c4d5e6f) : en-tête de l'éditeur, apparat, "
                         "intitulation, date, recognition, liens aux témoins Karolin (forts ou probables).")
def get_edition_act(act_id: str) -> dict:
    return api.get_edition_act(act_id)


@server.tool(description="Recherche dans la bibliographie (titres, auteurs, revues), filtrable par souverain.")
def search_literature(query: str = "", sovereign: str = "", category: str = "", limit: int = 50,
                      exhaustive: bool = False) -> dict:
    return api.search_literature(query or None, sovereign or None, category or None, limit, exhaustive)


@server.tool(description="Recherche dans le texte intégral de la littérature acquise légalement (page par page, "
                         "avec extrait) ; indique la portée (publications dont le texte est acquis).")
def search_literature_fulltext(query: str, publication: str = "", sovereign: str = "", limit: int = 50,
                               exhaustive: bool = False) -> dict:
    return api.search_fulltext(query, publication or None, sovereign or None, limit, exhaustive)


@server.tool(description="Types de sceaux royaux décrits par Douët d'Arcq (1863), par souverain ou par mots de "
                         "la description et de la légende.")
def get_seal_types(sovereign: str = "", query: str = "") -> dict:
    return api.seal_types(sovereign or None, query or None)


@server.tool(description="Chronologie des témoins d'un souverain ou d'une recherche (exhaustive).")
def build_chronology(sovereign: str = "", query: str = "", originals_only: bool = False) -> dict:
    return api.chronology(sovereign or None, query or None, originals_only)


@server.tool(description="Tableau croisé (statistiques) sur le corpus : group_by et field parmi sovereign_id, "
                         "act_type, tradition_class, seal_status, support, depository.")
def corpus_statistics(group_by: str = "sovereign_id", field: str = "seal_status", originals_only: bool = True) -> dict:
    return api.statistics(group_by, field, originals_only)


@server.tool(description="Contre-exemples à une régularité : témoins d'une population ne présentant pas "
                         "claim_field = claim_value.")
def find_counterexamples(claim_field: str, claim_value: str, sovereign: str = "",
                         year_from: int | None = None, year_to: int | None = None) -> dict:
    return api.find_counterexamples(claim_field, claim_value, sovereign or None, year_from, year_to)


@server.tool(description="Vérification déterministe d'une proposition (existence des références, citations exactes, "
                         "chronologie, coordonnées, statut). Entrée : JSON {statement, kind, evidence:[{stance, "
                         "ref_type, ref_id, quote?}], subject_type?, subject_id?, predicate?, value?}.")
def verify_proposition(proposition_json: str) -> dict:
    return api.verify_proposition(json.loads(proposition_json))


@server.tool(description="Images visuellement proches (index de représentations pré-calculé), en excluant le même témoin.")
def similar_images(image_id: str, model_key: str = "default", k: int = 20) -> dict:
    return api.similar_images(image_id, model_key, k)


@server.tool(description="Moteur explicatif (dossier d'enquête vérifié, cahier §17.1) : relevé exhaustif d'une formule "
                         "dans toute la mémoire, regroupement par acte, historiographie, tests à critères fixés, hypothèses "
                         "concurrentes, vérification V1–V6 de chaque citation. Entrée : spécification JSON (modèle : "
                         "research/dossiers/specs/P4_recognitions.json ; get_dossier('P4_recognitions')['spec']). "
                         "save=True écrit une nouvelle version versionnée.")
def build_dossier(spec_json: str, save: bool = False) -> dict:
    return api.build_dossier(json.loads(spec_json), save)


@server.tool(description="Dossier explicatif enregistré (dernière version si version=0), avec spécification, faits "
                         "vérifiés, tests, hypothèses, historiographie, pistes et conclusion.")
def get_dossier(dossier_id: str, version: int = 0) -> dict:
    return api.get_dossier(dossier_id, version)


@server.tool(description="Liste des dossiers explicatifs et des spécifications disponibles.")
def list_dossiers() -> dict:
    return api.list_dossiers()


@server.tool(description="Inventaire de couverture et lacunes déclarées de la mémoire.")
def coverage_report() -> dict:
    return api.coverage()


def main():
    server.run("stdio")


if __name__ == "__main__":
    main()
