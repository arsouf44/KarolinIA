"""Contexte d'un passage cité : formule authentique, commentaire éditorial, citation secondaire…

Une citation exacte ne prouve rien si elle n'est pas ce qu'on croit. Exemple réel (dossier P4 v1) :
« Arnulfus Cancellarius seu Notarius jussu Imperatoris quedam Diplomata recognovit » (Bouquet,
*RHF* t. 9, p. 674). Le passage a été compté comme une formule de recognition. C'est en fait la
notice de l'éditeur sur le personnel de Louis de Provence (« Archicancellarios habuit… Notario usus
est… »), placée avant le diplôme n° I.

Ce module classe le passage autour d'une occurrence par des indices déterministes, publiés avec le
verdict :

- ``formule_dans_acte`` : indices d'eschatocole (Signum, Data/Datum, Actum, indiction, années de
  règne, Amen, Bene valete) ou de protocole à proximité, sans indice éditorial dans la proposition ;
- ``commentaire_editorial`` : vocabulaire de l'éditeur dans la proposition elle-même (habuit,
  usus est, quaedam diplomata, ex schedis, apud…), ou en-tête d'édition juste avant un acte
  numéroté, sans eschatocole proche ;
- ``citation_secondaire`` : formule citée dans une étude en langue moderne. Elle peut être
  authentique, mais la preuve est de seconde main et la source primaire reste à retrouver ;
- ``paraphrase`` : reformulation en langue moderne d'une formule ;
- ``formule_generique`` : formule schématique d'un manuel (« N. ad vicem X. recognovi ») ;
- ``apparat_critique`` : leçon de variante dans l'apparat (« (b) recognovi B. — ») ;
- ``incertain`` : aucun indice décisif.

Ce n'est pas un modèle génératif ; les indices et leurs positions sont rendus pour audit.
"""
from __future__ import annotations

import re

ESCHATOCOL = re.compile(
    r"(?:\bs\s*ignum\w*|\b(?:data|datum|actum|indictione|indictio|regnante|amen|feliciter|bene\s+valete|"
    r"anno\s+(?:\w+\s+){0,4}?regni|in\s+dei\s+nomine\s+feliciter|anno\s+incarnationis|"
    r"anno\s+dominic[ae]\s+incarnationis|locus\s+sigilli|[ij]udicatum|datum\s+quod\s+f[ie]cit)\b|(?-i:\bDat[uvi][a-z]{1,3}\b))", re.I)
# corroboration et souscriptions abrégées : texte d'acte (« de anulo nostro … sigillari », « S. Walteri »)
CORROBORATION = re.compile(
    r"\b(?:anul[io]\s+nostr\w*|annul[io]\s+nostr\w*|sigillari|sigillare|signari|insigniri|manu\s+propria|"
    r"propria\s+manu|subter\s+firmavimus|impressione|bull\w*\s+nostr\w*)\b|(?-i:\bS\.\s*[(*&A-Z])", re.I)
PROTOCOL = re.compile(
    r"\b(?:in\s+nomine\s+(?:sanct|domini|dei)|divina\s+(?:ordinante|propitiante|favente|annuente)|"
    r"gratia\s+dei\s+rex|dei\s+gratia\s+rex|notum\s+sit|noverit|cognoscat)\w*", re.I)
# vocabulaire de l'éditeur ou du commentateur (latin d'érudition et apparat), cherché dans la
# proposition qui porte l'occurrence
EDITORIAL_STRONG = re.compile(
    r"\b(?:habuit|habuisse|usus\s+est|usi\s+sunt|quedam|quaedam|nonnulla|aliquot|plerumque|plerisque|"
    r"saepius|sepius|interdum|aliquando|diplomata|praecepta|precepta|chartas|privilegia|instrumenta|"
    r"ex\s+schedis|apud\s+[A-Z]|ex\s+autographo|ex\s+chartulario|ex\s+cartulario|ex\s+archivo|ex\s+tabulario|"
    r"edidit|editum|editus|legitur|leguntur|occurrit|occurrunt|reperitur|inveni|invenimus|observat|monet|"
    r"videtur|videntur|vide|cf\.|sic\s+in|in\s+margine|archicancellarios\s+habuit|notarios\s+habuit|"
    r"cancellarios\s+habuit)\b", re.I)
MODERN = re.compile(
    r"\b(?:le|la|les|des|du|une|est|sont|avec|dans|pour|par|qui|que|cette|formule|acte|actes|au|aux|il|ils|"
    r"on|son|ses|ces|sur|mais|aussi|fait|été|nous|leur|"
    r"der|die|das|und|ist|sind|mit|von|einer|urkunde|den|dem|ein|eine|im|auf|zu|nicht|auch|sich|wird|wir|bei|"
    r"aus|nach|the|and|of|which|with)\b", re.I)
# corps du dispositif ou des clauses finales (texte d'acte), cherché avant l'occurrence
ACT_BODY = re.compile(
    r"\b(?:perpetualiter|perpetuo|concedimus|concessimus|concessum|indultum|iubemus|jubemus|decernimus|"
    r"praecipimus|precipimus|praecipientes|precipientes|confirmamus|valeat|valiat|obtineat|vigorem|"
    r"inviolabiliter|subscripsi|subscripsit)\b", re.I)
RUNNING_HEAD = re.compile(r"\b[A-ZÀ-Ý]{4,}\b")
MODERN_PARAPHRASE = re.compile(
    r"\b(?:a\s+reconnu|reconnut|a\s+relu|relut|sur\s+l['’]ordre|par\s+ordre|en\s+l['’]absence|"
    r"au\s+lieu\s+de|à\s+la\s+place\s+de|on\s+the\s+order)\b", re.I)
FIRST_PERSON = re.compile(r"\b(?:ego|recognovi|relegi|subscripsi|scripsi|optuli)\b", re.I)
# formule schématique d'un manuel : « N. ad vicem X. recognovi », « ad vices N. recognovit »
GENERIC = re.compile(r"(?-i:\b[NX]\.\s*,?\s*(?:ad\s*vic|advic|vice|recog|relegi))|(?:ad\s*vices?|advicem|vice)\s+(?-i:[NX]\.)|"
                     r"(?:recognov|relegi|optul|subscrips)\w*\s+(?:\([^)]{0,20}\)\s*)?in\s+(?-i:DD)\b", re.I)
# apparat critique : « (b) recognovi B. — », « e) recognovi M  f) »
APPARATUS_AFTER = re.compile(r"\s*(?-i:[A-Z][A-Z']{0,3})\b\.?\s*(?:[—–-]|[a-z]\)|\(|\n|$)")
APPARATUS_BEFORE = re.compile(r"(?:\(\s*[a-z]\s*\)|\b[a-z]\))\s*\S*\s*$")
# début d'acte numéroté dans une édition (« I. Villas concedit… », « N nomine sancte… »)
ACT_HEAD = re.compile(r"(?:^|\n)\s*(?:[IVXLC]{1,7}|\d{1,4})\.\s+[A-Z][a-z]|(?:^|\n)\s*I?N\s+NOMINE|\bIn\s+nomine\s+sanct", re.M)


def _hits(rx: re.Pattern, s: str) -> list[str]:
    return [m.group(0) for m in rx.finditer(s)]


def classify(text: str, start: int, end: int, *, edition: bool, clause: tuple[int, int] | None = None,
             near: int = 400) -> dict:
    """Classe l'occurrence ``text[start:end]`` (ancre) ; ``clause`` = bornes de la proposition.

    Renvoie ``{"class", "signals"}`` (indices trouvés, par zone). Ordre des règles : formule
    schématique, apparat, commentaire (vocabulaire d'éditeur dans la proposition), texte d'acte
    (eschatocole, corroboration, dispositif ou souscriptions avant, première personne), citation en
    langue moderne, incertain.
    """
    cs, ce = clause or (start, end)
    prop = text[cs:ce]
    win = text[max(0, cs - near):min(len(text), ce + near)]
    around = text[max(0, cs - 200):min(len(text), ce + 200)]
    sig = {
        "eschatocol_near": _hits(ESCHATOCOL, win)[:6],
        "corroboration_near": _hits(CORROBORATION, text[max(0, cs - near):ce])[:6],
        "protocol_near": _hits(PROTOCOL, text[max(0, cs - 2500):cs])[-3:],
        # titres courants en capitales (« DIPLOMATA ») retirés : ils ne sont pas dans la proposition
        "editorial_in_clause": _hits(EDITORIAL_STRONG, RUNNING_HEAD.sub(" ", prop))[:6],
        "act_body_before": _hits(ACT_BODY, text[max(0, cs - near):cs])[:6],
        "editorial_near": _hits(EDITORIAL_STRONG, text[max(0, cs - 250):min(len(text), ce + 250)])[:6],
        "first_person": _hits(FIRST_PERSON, prop)[:3],
        "modern_words": len(MODERN.findall(around)),
        "modern_in_clause": len(MODERN.findall(prop)),
        "modern_paraphrase": _hits(MODERN_PARAPHRASE, around)[:3],
        "generic": _hits(GENERIC, around)[:2],
        "apparatus": bool(APPARATUS_AFTER.match(text, end) and APPARATUS_BEFORE.search(text[max(0, cs - 40):start])),
    }
    after = text[ce:min(len(text), ce + 1200)]
    head = ACT_HEAD.search(after)
    sig["act_starts_after"] = bool(head and not ESCHATOCOL.search(after[:head.start()]))
    actlike = bool(sig["eschatocol_near"] or sig["corroboration_near"] or len(sig["act_body_before"]) >= 2)
    if sig["generic"]:
        cls = "formule_generique"
    elif sig["apparatus"]:
        cls = "apparat_critique"
    elif sig["modern_paraphrase"] and sig["modern_in_clause"] >= 3:
        cls = "paraphrase"
    elif sig["editorial_in_clause"] and not (actlike and sig["first_person"]):
        cls = "commentaire_editorial"
    elif actlike or (sig["first_person"] and sig["protocol_near"]):
        cls = "formule_dans_acte" if (edition or sig["modern_words"] < 4) else "citation_secondaire"
    elif sig["modern_words"] >= 4:
        cls = "citation_secondaire"
    elif sig["first_person"] and edition and not sig["editorial_near"]:
        cls = "formule_dans_acte"
    else:
        cls = "incertain"
    return {"class": cls, "signals": sig}


ADMISSIBLE_DEFAULT = ("formule_dans_acte", "citation_secondaire")
