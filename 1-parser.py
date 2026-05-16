"""
================================================================================
PASO 1 — PARSER RIS + PREPROCESAMIENTO TEXTUAL  (v2 — auditado)
================================================================================
Cambios respecto a v1:
  [P1-B1] FIXED: Guiones → espacio ANTES de eliminar puntuación.
          "inquiry-based" tokeniza como ["inquiry","based"], no "inquirybased".
  [P1-B2] FIXED: all_tokens desde listas en memoria, sin serialización doble.
  [P1-B3] FIXED: extract_institution maneja formato WoS C1 con bloques [Nombres].
  [P1-I1] ADDED: Columna source_db.
  [P1-I2] REPLACED: extract_country con estrategia 3 capas:
            Capa 1 — extracción estructural del último segmento de afiliación
            Capa 2 — validación con pycountry (base ISO local, sin API)
            Capa 3 — diccionario de fallback para abreviaciones académicas
  ADDED: extract_all_countries() para análisis de colaboración internacional.
  ADDED: output/unknown_affiliations.csv para revisión manual de "Unknown".

Dependencias nuevas:
    pip install pycountry
================================================================================
"""

import re
import sys
import json
import string
import logging
import unicodedata
from pathlib import Path
from datetime import datetime

import pandas as pd
import numpy as np

import nltk
for _res, _kind in [("stopwords","corpora"),("wordnet","corpora"),
                    ("omw-1.4","corpora"),("punkt","tokenizers")]:
    try:
        nltk.data.find(f"{_kind}/{_res}")
    except LookupError:
        nltk.download(_res, quiet=True)

from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

try:
    import pycountry
    _PYCOUNTRY_AVAILABLE = True
except ImportError:
    _PYCOUNTRY_AVAILABLE = False
    print("AVISO: pycountry no instalado. pip install pycountry\n"
          "La extracción de países usará solo el diccionario de fallback.")

# ── CONFIGURACIÓN ─────────────────────────────────────────────────────────────

INPUT_RIS:  str  = "code/data/new_corpus.ris"
OUTPUT_DIR: Path = Path("output")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

DOMAIN_STOPWORDS: set[str] = {
    "study","paper","research","article","result","results","finding","findings",
    "analysis","conclusion","conclusions","discuss","discussion","examine",
    "examined","suggest","suggests","aim","aims","purpose","objective",
    "objectives","investigate","investigated","explore","explored","present",
    "presented","use","used","using","based","among","also","however",
    "show","showed","shown","indicate","indicated","provide","provided",
    "data","two","three","four","one","high","low","may","might","would",
    "could","should",
    # Términos de dominio que no diferencian subtemas en este corpus:
    "teacher","teachers","student","students","school","science",
    "education","educational","learning","teaching",
}

# ── LOGGING POR MÓDULO (no basicConfig global) ────────────────────────────────

def _get_logger() -> logging.Logger:
    logger = logging.getLogger("paso1")
    if not logger.handlers:
        logger.setLevel(logging.INFO)
        fmt = logging.Formatter("%(asctime)s [%(levelname)s] %(message)s")
        fh = logging.FileHandler(OUTPUT_DIR / "paso1_run.log", encoding="utf-8")
        ch = logging.StreamHandler(sys.stdout)
        fh.setFormatter(fmt); ch.setFormatter(fmt)
        logger.addHandler(fh); logger.addHandler(ch)
    return logger

log = _get_logger()

# ── MAPA DE ETIQUETAS RIS ─────────────────────────────────────────────────────

RIS_MAP = {
    "TI":"title",    "T1":"title",
    "AU":"authors",  "A1":"authors",
    "PY":"year",     "Y1":"year",
    "DO":"doi",      "DI":"doi",
    "JO":"journal",  "JF":"journal",  "T2":"journal",  "SO":"journal",
    "AB":"abstract", "N2":"abstract",
    "KW":"keywords", "DE":"keywords",
    "AD":"affiliation",
    "C1":"affiliation",      # WoS: "[Autor] Inst, Ciudad, País"
    "RP":"reprint_address",
    "TA":"journal_abbr",
    "SN":"issn",
    "DB":"source_db",        # presente en algunos exports
    "ER":"__END__",
    "TY":"__TYPE__",
}

# ── PARSER RIS ────────────────────────────────────────────────────────────────

def parse_ris(filepath: str) -> pd.DataFrame:
    path = Path(filepath)
    if not path.exists():
        log.error(f"No encontrado: {filepath}"); sys.exit(1)

    for enc in ("utf-8","utf-8-sig","latin-1","cp1252"):
        try:
            lines = path.read_text(encoding=enc).splitlines()
            log.info(f"Leído con {enc}: {len(lines)} líneas"); break
        except UnicodeDecodeError:
            continue
    else:
        log.error("No se pudo leer el RIS."); sys.exit(1)

    tag_re = re.compile(r"^([A-Z][A-Z0-9])\s{2}-\s(.*)$")
    records, current, last_tag = [], {}, None

    def flush(rec):
        if not rec: return
        for f in ("title","abstract","journal","doi","year",
                  "journal_abbr","issn","reprint_address","source_db"):
            if f in rec: rec[f] = " ".join(rec[f]).strip()
        for f in ("authors","keywords"):
            if f in rec: rec[f] = "; ".join(v.strip() for v in rec[f] if v.strip())
        if "affiliation" in rec:
            rec["affiliation"] = " | ".join(v.strip() for v in rec["affiliation"] if v.strip())
        records.append(rec)

    for line in lines:
        line = line.rstrip()
        m = tag_re.match(line)
        if m:
            tag, value = m.group(1), m.group(2).strip()
            std = RIS_MAP.get(tag)
            if std == "__END__":
                flush(current); current, last_tag = {}, None; continue
            if std == "__TYPE__":
                last_tag = None; continue
            if std:
                current.setdefault(std, []).append(value)
                last_tag = std
            else:
                last_tag = None
        elif not line.strip():
            last_tag = None
        elif last_tag and last_tag in current:
            current[last_tag][-1] += " " + line.strip()

    if current: flush(current)

    df = pd.DataFrame(records)
    for col in ("title","authors","year","doi","journal","abstract",
                "keywords","affiliation","source_db"):
        if col not in df.columns: df[col] = np.nan
    df["record_id"] = [f"R{i+1:03d}" for i in range(len(df))]
    log.info(f"Registros parseados: {len(df)}")
    return df


# ── EXTRACCIÓN DE PAÍS — 3 CAPAS ──────────────────────────────────────────────

# Capa 3 — Fallback para abreviaciones académicas que pycountry no resuelve
_FALLBACK: dict[str,str] = {
    "usa":"United States", "u.s.a.":"United States", "u.s.a":"United States",
    "united states of america":"United States",
    "uk":"United Kingdom",  "u.k.":"United Kingdom",
    "england":"United Kingdom", "scotland":"United Kingdom", "wales":"United Kingdom",
    "peoples r china":"China", "p.r. china":"China", "prc":"China",
    "republic of china":"Taiwan", "roc":"Taiwan",
    "south korea":"South Korea", "republic of korea":"South Korea",
    "korea":"South Korea",
    "türkiye":"Turkey", "turkiye":"Turkey",
    "uae":"United Arab Emirates", "u.a.e.":"United Arab Emirates",
    "czech republic":"Czechia", "slovak republic":"Slovakia",
    "iran":"Iran",  # pycountry usa "Iran (Islamic Republic of)"
    "russia":"Russia",
    "vietnam":"Vietnam",
    "bolivia":"Bolivia",
}
_FALLBACK_RE: list[tuple[str,re.Pattern]] = [
    (v, re.compile(rf"(?i)^{re.escape(k)}$"))
    for k, v in _FALLBACK.items()
]


def _clean_wos_c1(text: str) -> str:
    """[P1-B3 FIX] Elimina bloques [Nombres] del formato WoS C1."""
    text = re.sub(r"\[[^\]]*\]\s*", "", text)
    text = re.sub(r"^\s*\d+[.)\]]\s*", "", text)
    return text.strip()


def _candidate_segment(affiliation: str) -> str:
    """
    Capa 1: extrae el candidato a país del último segmento significativo
    de la cadena de afiliación.
    """
    first = affiliation.split("|")[0]
    first = _clean_wos_c1(first)
    segs  = [s.strip() for s in first.split(",") if s.strip()]
    for seg in reversed(segs):
        if re.match(r"^\d+$", seg): continue        # código postal puro
        if re.match(r"^[A-Z]{2}$", seg): continue   # estado/provincia 2 letras
        if len(seg) < 3: continue
        return seg
    return segs[-1] if segs else ""


def extract_country(affiliation: object) -> str:
    """
    Extrae el país principal de la cadena de afiliación.

    Capa 1 — extracción estructural: el país es el último segmento
             significativo separado por coma (válido para Scopus y WoS).
    Capa 2 — pycountry: valida contra la base ISO 3166 (sin internet).
    Capa 3 — fallback dict: cubre abreviaciones como USA, UK, PRC.

    No requiere APIs externas. Para N < 100 registros el tiempo de
    ejecución es < 1 s.
    """
    if pd.isna(affiliation) or not str(affiliation).strip():
        return "Unknown"

    candidate = _candidate_segment(str(affiliation))
    if not candidate:
        return "Unknown"

    # Capa 3 primero (más rápida para abreviaciones comunes)
    for country_name, pat in _FALLBACK_RE:
        if pat.match(candidate.strip()):
            return country_name

    # Capa 2: pycountry
    if _PYCOUNTRY_AVAILABLE:
        try:
            return pycountry.countries.lookup(candidate).name
        except LookupError:
            pass
        try:
            results = pycountry.countries.search_fuzzy(candidate)
            if results:
                return results[0].name
        except LookupError:
            pass

    log.debug(f"País no identificado — candidato: '{candidate}'")
    return "Unknown"


def extract_all_countries(affiliation: object) -> list[str]:
    """
    Retorna lista de todos los países en una afiliación multi-institución.
    Útil para análisis de colaboración internacional.
    """
    if pd.isna(affiliation) or not str(affiliation).strip():
        return []
    seen, result = set(), []
    for seg in str(affiliation).split("|"):
        c = extract_country(seg.strip())
        if c != "Unknown" and c not in seen:
            seen.add(c); result.append(c)
    return result


def extract_institution(affiliation: object) -> str:
    """[P1-B3 FIX] Extrae primera institución. Maneja formato WoS C1."""
    if pd.isna(affiliation) or not str(affiliation).strip():
        return "Unknown"
    text = str(affiliation).split("|")[0]
    text = _clean_wos_c1(text)
    parts = [p.strip() for p in text.split(",") if p.strip()]
    if not parts: return "Unknown"
    inst = parts[0]
    if len(inst) < 8 and len(parts) > 1:
        inst = f"{parts[0]}, {parts[1]}"
    return inst[:120]


# ── PREPROCESAMIENTO TEXTUAL ──────────────────────────────────────────────────

_lemmatizer   = WordNetLemmatizer()
_sw           = set(stopwords.words("english")) | DOMAIN_STOPWORDS
# [P1-B1 FIX] Eliminar puntuación SIN incluir guion (los guiones se tratan aparte)
_punct_table  = str.maketrans("", "", string.punctuation.replace("-", ""))


def preprocess_text(text: object) -> tuple[str, list[str]]:
    """
    Preprocesa un texto (título o abstract).

    Pasos:
      1. Unicode NFD → ASCII
      2. Minúsculas
      3. Eliminar URLs
      4. [FIX] Guiones/barras → espacio (preserva "inquiry-based" → "inquiry based")
      5. Eliminar puntuación restante
      6. Eliminar números aislados
      7. Tokenizar, filtrar stopwords y tokens cortos
      8. Lematizar

    Retorna (clean_text: str, tokens: list[str])
    """
    if pd.isna(text) or not str(text).strip():
        return "", []
    t = str(text)
    t = unicodedata.normalize("NFD", t).encode("ascii","ignore").decode("ascii")
    t = t.lower()
    t = re.sub(r"http\S+|www\.\S+", " ", t)
    t = re.sub(r"[-–—/]", " ", t)                      # [FIX P1-B1]
    t = t.translate(_punct_table)
    t = re.sub(r"\b\d+\b", " ", t)
    t = re.sub(r"\s+", " ", t).strip()
    raw = t.split()
    filtered = [w for w in raw if w not in _sw and len(w) >= 3]
    tokens   = [_lemmatizer.lemmatize(w) for w in filtered]
    return " ".join(tokens), tokens


# ── PIPELINE PRINCIPAL ────────────────────────────────────────────────────────

def run_paso1() -> pd.DataFrame:
    log.info("══════════════════════════════════════════════")
    log.info("PASO 1 — PARSER RIS + PREPROCESAMIENTO  v2")
    log.info("══════════════════════════════════════════════")

    df = parse_ris(INPUT_RIS)

    # Año
    df["year"] = pd.to_numeric(
        df["year"].astype(str).str.extract(r"(\d{4})")[0], errors="coerce"
    ).astype("Int64")

    # source_db
    df["source_db"] = df["source_db"].fillna("corpus")

    # País e institución
    log.info("Extrayendo país e institución...")
    df["country"]     = df["affiliation"].apply(extract_country)
    df["country_all"] = df["affiliation"].apply(
        lambda x: "; ".join(extract_all_countries(x))
    )
    df["institution"] = df["affiliation"].apply(extract_institution)

    n_unk = (df["country"] == "Unknown").sum()
    log.info(f"  País identificado: {len(df)-n_unk}/{len(df)}")
    if n_unk:
        log.warning(f"  {n_unk} registros Unknown → output/unknown_affiliations.csv")
        df[df["country"]=="Unknown"][["record_id","title","affiliation"]].to_csv(
            OUTPUT_DIR/"unknown_affiliations.csv", index=False, encoding="utf-8-sig"
        )

    # Preprocesamiento
    log.info("Preprocesando títulos...")
    t_proc = df["title"].apply(preprocess_text)
    t_clean, t_tok = t_proc.apply(lambda x: x[0]), t_proc.apply(lambda x: x[1])

    log.info("Preprocesando abstracts...")
    a_proc = df["abstract"].apply(preprocess_text)
    a_clean, a_tok = a_proc.apply(lambda x: x[0]), a_proc.apply(lambda x: x[1])

    df["title_clean"]    = t_clean
    df["abstract_clean"] = a_clean
    # [P1-B2 FIX] all_tokens desde listas en memoria
    df["all_tokens"]      = [json.dumps(t+a) for t,a in zip(t_tok, a_tok)]
    df["title_tokens"]    = t_tok.apply(json.dumps)
    df["abstract_tokens"] = a_tok.apply(json.dumps)

    # Normalizar revista
    df["journal"] = df["journal"].str.strip().str.title()

    # Ordenar columnas
    cols = ["record_id","source_db","title","authors","year","journal","doi",
            "abstract","keywords","country","country_all","institution",
            "affiliation","title_clean","abstract_clean",
            "title_tokens","abstract_tokens","all_tokens"]
    extra = [c for c in df.columns if c not in cols]
    df = df[[c for c in cols if c in df.columns] + extra]

    # Guardar
    df.to_csv(OUTPUT_DIR/"corpus_df.csv", index=False, encoding="utf-8-sig")
    df.to_pickle(OUTPUT_DIR/"corpus_df.pkl")
    log.info(f"corpus_df.csv guardado ({len(df)} registros)")

    # Resumen
    n = len(df)
    lines = [
        "="*62, "PASO 1 — RESUMEN DE COBERTURA", "="*62,
        f"Fecha: {datetime.now():%Y-%m-%d %H:%M}  |  Registros: {n}",
        "", "── COBERTURA DE CAMPOS ──────────────────────────────────────",
    ] + [
        f"  {c:<16}: {df[c].notna().sum():>3}/{n} ({df[c].notna().sum()/n*100:.1f}%)"
        for c in ("title","abstract","year","doi","journal","country","keywords","affiliation")
    ] + ["","── DISTRIBUCIÓN TEMPORAL ────────────────────────────────────"] + [
        f"  {yr}: {cnt}"
        for yr, cnt in df["year"].value_counts().sort_index().items()
    ] + ["","── PAÍSES (top 15) ──────────────────────────────────────────"] + [
        f"  {c:<28}: {nc}"
        for c, nc in df["country"].value_counts().head(15).items()
    ] + ["="*62]

    (OUTPUT_DIR/"paso1_summary.txt").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))
    log.info("PASO 1 COMPLETADO")
    return df


if __name__ == "__main__":
    corpus = run_paso1()
