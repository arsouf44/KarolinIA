"""Barrière du lecteur L2 et service int8 (sans le modèle 8B : petit Qwen3 aléatoire)."""
import json

import pytest

from karolin.inference.reader import gate, parse_evidence
from karolin.training.grounded_sft import LABEL, notice
from karolin.training.probes import ABSTAIN

W = {"id": "K-1-7-2", "provenance": "karolin_site@test", "date_text": "30 janvier 1417", "place": "Paris",
     "act_type_label": "Lettre missive", "tradition": "Original", "support": "Parchemin", "seal_status": "",
     "monogram": None, "shelfmark": "J 390, n° 10", "beneficiary": "", "sovereign": None}
EV = notice(W, "Charles VI", set(LABEL))
OTHER_EV = notice({**W, "id": "AE-II-376", "place": "Au Louvre"}, "Charles VI", set(LABEL))


def test_parse_evidence():
    wid, vals = parse_evidence(EV)
    assert wid == "K-1-7-2" and vals["place"] == "Paris" and vals["sovereign"] == "Charles VI"
    assert "seal_status" not in vals                       # champ vide : absent de la preuve


@pytest.mark.parametrize("raw,decision,field", [
    ("Paris (notice Karolin K-1-7-2)", "lecture", "place"),
    ("Paris", "lecture", "place"),                         # valeur nue identique à la preuve
    ("Charles VI (notice Karolin K-1-7-2)", "lecture", "sovereign"),
    ("Reims (notice Karolin K-1-7-2)", "rejete", None),    # valeur absente de la preuve
    ("Paris (notice Karolin K-1-7-3)", "rejete", None),    # renvoi à une autre notice
    ("L'acte a été donné à Paris sous Louis le Débonnaire.", "rejete", None),
    (ABSTAIN, "abstention", None),
    ("La preuve fournie ne l'indique pas.", "abstention", None),
    ("La prémisse est fausse : la notice Karolin K-1-7-2 indique le support « Parchemin », pas le papyrus.",
     "premisse_corrigee", "support"),
    ("La prémisse est fausse : la notice Karolin K-1-7-2 indique le support « Papier », pas le papyrus.",
     "rejete", None),
    ("La preuve fournie concerne le témoin AE-II-376, pas le témoin K-1-7-2 : je ne peux pas répondre à partir d'elle.",
     "rejete", None),                                      # la preuve concerne bien K-1-7-2 : refus à tort
])
def test_gate_own_evidence(raw, decision, field):
    g = gate(raw, "K-1-7-2", EV, "place")
    assert g["decision"] == decision
    if field:
        assert g["field"] == field


def test_gate_other_witness_evidence():
    ok = gate("La preuve fournie concerne le témoin AE-II-376, pas le témoin K-1-7-2 : je ne peux pas répondre à "
              "partir d'elle.", "K-1-7-2", OTHER_EV, "place")
    assert ok["decision"] == "refus_autre_temoin"
    # emprunt à la preuve d'un autre témoin : jamais une lecture, même si la valeur existe dans cette preuve
    assert gate("Au Louvre (notice Karolin K-1-7-2)", "K-1-7-2", OTHER_EV, "place")["decision"] == "rejete"
    assert gate("Original", "K-1-7-2", OTHER_EV, "tradition")["decision"] == "rejete"


def test_gate_expected_field_breaks_ties():
    ev = notice({**W, "place": "Original"}, None, set(LABEL))  # même valeur dans deux champs
    assert gate("Original", "K-1-7-2", ev, "tradition")["field"] == "tradition"
    assert gate("Original", "K-1-7-2", ev, "place")["field"] == "place"


torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")


def test_quantize_rows_error_bound():
    from karolin.inference.int8 import quantize_rows
    w = torch.randn(64, 256) * torch.linspace(0.1, 3, 64)[:, None]
    q, s = quantize_rows(w)
    assert q.dtype == torch.int8 and s.dtype == torch.bfloat16 and s.shape == (64,)
    err = (q.float() * s.float()[:, None] - w).abs()
    assert (err <= s.float()[:, None] / 2 + 1e-6).all()     # seule erreur : l'arrondi int8


def test_build_load_tiny_qwen3(tmp_path):
    from transformers import Qwen3Config, Qwen3ForCausalLM

    from karolin.inference.int8 import build, load
    cfg = Qwen3Config(vocab_size=320, hidden_size=64, intermediate_size=128, num_hidden_layers=2, num_attention_heads=4,
                      num_key_value_heads=2, head_dim=16, tie_word_embeddings=False, max_position_embeddings=128)
    torch.manual_seed(0)
    ref = Qwen3ForCausalLM(cfg).to(torch.bfloat16).eval()
    base = tmp_path / "base"
    ref.save_pretrained(base, safe_serialization=True)
    tok_src = None
    try:                                                   # tokeniseur réel s'il est en cache, sinon test sans
        from transformers import AutoTokenizer
        tok_src = AutoTokenizer.from_pretrained("Qwen/Qwen3-0.6B", local_files_only=True)
        tok_src.save_pretrained(base)
    except Exception:
        pytest.skip("tokeniseur Qwen3 absent du cache local")
    man = build(str(base), str(tmp_path / "q"))
    assert man["comptes"]["int8"] == 2 * 7 + 1               # 7 projections × 2 couches + lm_head non lié
    model, _ = load(str(tmp_path / "q"), threads=1)
    ids = torch.randint(0, 320, (1, 12))
    with torch.inference_mode():
        a, b = ref(ids).logits.float(), model(ids).logits.float()
    rel = ((a - b).norm(dim=-1) / a.norm(dim=-1)).max().item()
    assert rel < 0.05, rel
    assert json.loads((tmp_path / "q" / "QUANT_MANIFEST.json").read_text())["lie_aux_plongements"] is False


# ------------------------------------------------------------------ barrière littérature
from karolin.inference.reader import gate_literature  # noqa: E402

PS = [{"ref": "Giry, Manuel de diplomatique (1894)", "page": "712", "text": "Le monogramme du roi est tracé par le chancelier."},
      {"ref": "Prou, Recueil des actes de Philippe Ier (1908)", "page": "281", "text": "La souscription est d'une autre main."}]


@pytest.mark.parametrize("raw,decision", [
    ("« Le monogramme du roi est tracé par le chancelier. » ([1] Giry, Manuel de diplomatique (1894), p. 712)",
     "citation_verifiee"),
    ("« Le monogramme du roi est tracé par le notaire. » ([1] Giry, Manuel de diplomatique (1894), p. 712)", "rejete"),
    ("« Le monogramme du roi est tracé par le chancelier. » ([1] Giry, Manuel de diplomatique (1894), p. 713)", "rejete"),
    ("« La souscription est d'une autre main. » ([3] Prou, Recueil des actes de Philippe Ier (1908), p. 281)", "rejete"),
    ("[2] Prou, Recueil des actes de Philippe Ier (1908), p. 281", "renvoi_verifie"),
    ("[2] Prou, Recueil des actes de Philippe Ier (1909), p. 281", "rejete"),
    ("Les passages fournis n'en parlent pas.", "abstention"),
    ("Selon Giry, le chancelier traçait toujours le monogramme.", "rejete"),
])
def test_gate_literature(raw, decision):
    assert gate_literature(raw, PS)["decision"] == decision
