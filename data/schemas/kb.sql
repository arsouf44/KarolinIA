-- KAROLIN UNIVERSALIS — schéma de la mémoire scientifique exacte (espace documentaire,
-- relationnel et épistémique). SQLite ≥ 3.38 avec FTS5.
-- Principe : on distingue l'acte juridique (legal_act), ses témoins documentaires (witness),
-- les photographies (image) et les régions d'image (region). Toute donnée importée garde sa
-- provenance (source_snapshot + champ d'origine) et son JSON brut.

PRAGMA foreign_keys = ON;

CREATE TABLE IF NOT EXISTS source_snapshot (
  id TEXT PRIMARY KEY,            -- ex. karolin_site@2026-12-06
  kind TEXT NOT NULL,             -- site, r2_inventory, edition, publication…
  path TEXT, url TEXT, retrieved TEXT, sha256 TEXT, notes TEXT
);

CREATE TABLE IF NOT EXISTS sovereign (
  id TEXT PRIMARY KEY,            -- clé Karolin (ex. clotaire2)
  name TEXT, dynasty TEXT, reign TEXT, birth TEXT, death TEXT, burial TEXT,
  kind TEXT,                      -- roi | reine | autre
  bio TEXT, genealogy_json TEXT, fmg_url TEXT, best_seal_witness TEXT,
  provenance TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS legal_act (
  id TEXT PRIMARY KEY,            -- act:<witness principal> par défaut
  sovereign_id TEXT, date_text TEXT, year INTEGER, place TEXT, analysis TEXT,
  act_type TEXT, act_type_label TEXT, beneficiary TEXT,
  provenance TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS witness (
  id TEXT PRIMARY KEY,            -- identifiant Karolin (ex. K-1-7-1)
  legal_act_id TEXT REFERENCES legal_act(id),
  shelfmark TEXT,                 -- cote
  shelfmark_museum TEXT,          -- cote AE/II
  depository TEXT, depository_full TEXT,
  sovereign_id TEXT, queen_id TEXT,
  title TEXT, analysis TEXT, date_text TEXT, year INTEGER, place TEXT,
  tradition TEXT,                 -- texte de la tradition (Original, Pseudo-original…)
  tradition_class TEXT,           -- classe normalisée (cf. cahier §9)
  is_original INTEGER,            -- drapeau Karolin o
  support TEXT, material TEXT, dimensions TEXT,
  seal_status TEXT,               -- conserve | disparu | fragment | NULL
  monogram TEXT,
  act_type TEXT, act_type_label TEXT,
  beneficiary TEXT,
  bibliography TEXT,              -- chaîne bibliographique Karolin (bi)
  notes TEXT, commentary TEXT, tardif_json TEXT,
  siv_url TEXT, siv_museum_url TEXT,
  links_json TEXT, raw_json TEXT NOT NULL,
  provenance TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS image (
  id TEXT PRIMARY KEY,            -- ex. K-1-7-1/recto
  witness_id TEXT REFERENCES witness(id),   -- premier témoin rencontré (voir image_witness)
  ord INTEGER, view TEXT, width INTEGER, height INTEGER,
  master_format TEXT, master_key TEXT, master_bytes INTEGER, master_md5 TEXT,
  jpg_key TEXT, png_key TEXT,
  source_cliche TEXT, credit TEXT, caption TEXT, mark_kind TEXT,
  transcription TEXT, translation_note TEXT,
  rights_class TEXT, acquisition_status TEXT,
  raw_json TEXT NOT NULL
);

-- Une photographie peut porter plusieurs témoins (ex. feuillet de recueil BnF) : relation n-n.
CREATE TABLE IF NOT EXISTS image_witness (
  image_id TEXT NOT NULL REFERENCES image(id),
  witness_id TEXT NOT NULL REFERENCES witness(id),
  ord INTEGER, view TEXT,
  PRIMARY KEY (image_id, witness_id)
);

-- Régions d'image : toute observation visuelle est localisée dans le repère du master.
CREATE TABLE IF NOT EXISTS region (
  id TEXT PRIMARY KEY,
  image_id TEXT NOT NULL REFERENCES image(id),
  x0 REAL, y0 REAL, x1 REAL, y1 REAL,  -- pixels du master
  kind TEXT,                       -- sceau, monogramme, souscription, ligne, caractère…
  label TEXT,
  derived_image_id TEXT,           -- image recadrée correspondante si elle existe
  method TEXT,                     -- catalogue | manuel | modèle:<nom@version>
  confidence REAL,
  provenance TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS seal_type (     -- Douët d'Arcq 1863, sceaux royaux
  id TEXT PRIMARY KEY,             -- douet:<num>
  num INTEGER, sovereign_id TEXT, person TEXT, type TEXT, years TEXT,
  form_dim TEXT, description TEXT, legend TEXT, page TEXT, conservation TEXT, note TEXT,
  raw_json TEXT NOT NULL, provenance TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS publication (
  id TEXT PRIMARY KEY,             -- pub:<hash court de l'URL ou du titre>
  title TEXT, authors TEXT, year TEXT, venue TEXT, url TEXT, category TEXT,
  pages TEXT, access_status TEXT DEFAULT 'localisé',  -- localisé|acquis|lu intégralement|analysé|vérifié|inaccessible
  rights TEXT DEFAULT '?', raw_json TEXT NOT NULL, provenance TEXT NOT NULL
);
-- Texte intégral acquis légalement (une ligne par page PDF ; page = rang dans le PDF, pas la pagination imprimée).
CREATE TABLE IF NOT EXISTS literature_page (
  publication_id TEXT REFERENCES publication(id), page INTEGER NOT NULL, text TEXT NOT NULL,
  source TEXT NOT NULL, sha256 TEXT, label TEXT,   -- label = pagination imprimée si établie
  PRIMARY KEY (publication_id, page)
);
CREATE TABLE IF NOT EXISTS publication_sovereign (
  publication_id TEXT REFERENCES publication(id), sovereign_id TEXT,
  PRIMARY KEY (publication_id, sovereign_id)
);

CREATE TABLE IF NOT EXISTS external_link (
  witness_id TEXT REFERENCES witness(id), url TEXT, label TEXT,
  PRIMARY KEY (witness_id, url)
);

-- Espace épistémique : propositions et preuves.
CREATE TABLE IF NOT EXISTS proposition (
  id TEXT PRIMARY KEY,
  statement TEXT NOT NULL,
  kind TEXT NOT NULL CHECK (kind IN ('observation_directe','information_editoriale',
    'information_archivistique','resultat_experimental','fait_documente',
    'interpretation_historiographique','inference','hypothese','reconstruction','inconnu')),
  subject_type TEXT, subject_id TEXT,        -- witness, image, region, seal_type, sovereign…
  predicate TEXT, value TEXT,                -- forme structurée (sujet, prédicat, valeur)
  time_scope TEXT,
  status TEXT NOT NULL DEFAULT 'non_verifie'
    CHECK (status IN ('non_verifie','verifie','conteste','retire','indecidable')),
  confidence REAL,
  provenance TEXT NOT NULL,                  -- d'où vient l'énoncé (source_snapshot:champ)
  created_by TEXT NOT NULL,                  -- import | modèle:<nom@version> | humain:<id>
  created_at TEXT NOT NULL,
  notes TEXT
);
CREATE TABLE IF NOT EXISTS evidence (
  proposition_id TEXT NOT NULL REFERENCES proposition(id),
  stance TEXT NOT NULL CHECK (stance IN ('soutient','contredit','contexte')),
  ref_type TEXT NOT NULL,                    -- witness, image, region, publication, seal_type, experiment
  ref_id TEXT NOT NULL,
  locator TEXT,                              -- page, ligne, coordonnées, champ
  quote TEXT,                                -- citation exacte si texte
  independence_group TEXT,                   -- même groupe = même source sous-jacente
  PRIMARY KEY (proposition_id, ref_type, ref_id, stance, locator)
);
CREATE TABLE IF NOT EXISTS proposition_dependency (
  proposition_id TEXT REFERENCES proposition(id),
  depends_on TEXT REFERENCES proposition(id),
  PRIMARY KEY (proposition_id, depends_on)
);

-- Index lexicaux exhaustifs (mémoire exacte, pas seulement top-k vectoriel).
CREATE VIRTUAL TABLE IF NOT EXISTS fts_witness USING fts5(
  id UNINDEXED, title, analysis, notes, commentary, bibliography, tradition, beneficiary, place,
  tokenize = 'unicode61 remove_diacritics 2');
CREATE VIRTUAL TABLE IF NOT EXISTS fts_publication USING fts5(
  id UNINDEXED, title, authors, venue, tokenize = 'unicode61 remove_diacritics 2');
CREATE VIRTUAL TABLE IF NOT EXISTS fts_literature USING fts5(
  publication_id UNINDEXED, page UNINDEXED, text, tokenize = 'unicode61 remove_diacritics 2');
CREATE VIRTUAL TABLE IF NOT EXISTS fts_seal_type USING fts5(
  id UNINDEXED, person, type, description, legend, note, tokenize = 'unicode61 remove_diacritics 2');
CREATE VIRTUAL TABLE IF NOT EXISTS fts_image USING fts5(
  id UNINDEXED, caption, transcription, translation_note, credit, tokenize = 'unicode61 remove_diacritics 2');

CREATE INDEX IF NOT EXISTS ix_witness_sov ON witness(sovereign_id);
CREATE INDEX IF NOT EXISTS ix_witness_year ON witness(year);
CREATE INDEX IF NOT EXISTS ix_image_witness ON image(witness_id);
CREATE INDEX IF NOT EXISTS ix_iw_w ON image_witness(witness_id);
CREATE INDEX IF NOT EXISTS ix_region_image ON region(image_id);
CREATE INDEX IF NOT EXISTS ix_prop_subject ON proposition(subject_type, subject_id);
CREATE INDEX IF NOT EXISTS ix_evidence_ref ON evidence(ref_type, ref_id);

-- Actes extraits des éditions de sources, un par un (karolin.acts.extract), et leurs liens
-- aux actes et témoins Karolin (cote imprimée : « forte » ; métadonnées : « probable »).
CREATE TABLE IF NOT EXISTS edition_act (
  id TEXT PRIMARY KEY,
  publication_id TEXT REFERENCES publication(id),
  seq INTEGER,
  number TEXT, number_value INTEGER, number_check TEXT,
  page_start INTEGER, label_start TEXT, page_end INTEGER, label_end TEXT,
  intitulatio TEXT, place TEXT, dating TEXT, recognition TEXT,
  header TEXT, apparatus TEXT, text TEXT, chars INTEGER, sha256 TEXT,
  end_by TEXT, has_invocation INTEGER, quality_json TEXT, provenance TEXT
);
CREATE TABLE IF NOT EXISTS edition_act_link (
  act_id TEXT REFERENCES edition_act(id),
  legal_act_id TEXT REFERENCES legal_act(id),
  witness_id TEXT REFERENCES witness(id),
  strength TEXT, score REAL, evidence_json TEXT, provenance TEXT
);
CREATE VIRTUAL TABLE IF NOT EXISTS fts_edition_act USING fts5(
  id UNINDEXED, intitulatio, dating, recognition, text, tokenize = 'unicode61 remove_diacritics 2');
CREATE INDEX IF NOT EXISTS ix_edact_pub ON edition_act(publication_id, seq);
CREATE INDEX IF NOT EXISTS ix_edlink_w ON edition_act_link(witness_id);
CREATE INDEX IF NOT EXISTS ix_edlink_a ON edition_act_link(act_id);
