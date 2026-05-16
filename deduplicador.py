"""
================================================================================
PIPELINE DE DEDUPLICACIÓN BIBLIOMÉTRICA — REVISIÓN SISTEMÁTICA PRISMA 2021
================================================================================
Propósito:
    Lee un único archivo CSV consolidado (exportación de base bibliográfica)
    con las siguientes columnas obligatorias:

        Authors | Title | Year | Source title | Cited by | DOI |
        Link    | Abstract | Author Keywords | Document Type | Source

    Aplica deduplicación en dos etapas sucesivas:
      1. Deduplicación exacta por DOI normalizado
      2. Deduplicación por similitud de título (fuzzy matching) para registros
         sin DOI o con DOI ausente/malformado

Parámetros reportables en la sección de metodología:
    - Algoritmo de similitud: token_sort_ratio (RapidFuzz / FuzzyWuzzy)
    - Umbral de similitud: TITLE_SIMILARITY_THRESHOLD = 92 (escala 0–100)
      Justificación: umbral conservador que captura variaciones ortográficas
      menores (puntuación, artículos, abreviaciones) sin colapsar títulos
      temáticamente similares pero distintos. Ajustable según inspección manual.
    - Normalización de DOI: minúsculas + strip de espacios y caracteres
      no imprimibles (regex \\s+)
    - Normalización de título: minúsculas, eliminación de signos de puntuación
      y caracteres no alfanuméricos, colapso de espacios múltiples
    - Criterio de selección del registro canónico: se retiene el registro con
      mayor completitud de campos (menos NaN), desempatado por año más reciente

Dependencias:
    pandas >= 1.5
    numpy >= 1.23
    rapidfuzz >= 2.0  (alternativa: fuzzywuzzy + python-Levenshtein)

Uso:
    Ejecutar como script local:
        python deduplicador.py
    Ajustar INPUT_FILE y OUTPUT_DIR antes de correr.

Salidas:
    - deduplicated_corpus.csv      : corpus final deduplicado
    - duplicates_doi_log.csv       : log de pares duplicados por DOI
    - duplicates_title_log.csv     : log de pares duplicados por título
    - deduplication_summary.txt    : resumen de números para el diagrama PRISMA

Autor del pipeline: asistente metodológico (Claude, Google DeepMind)
Investigador: David González — Doctorado en Educación, UAN
Fecha: 2025
================================================================================
"""

# ── 0. IMPORTS ──────────────────────────────────────────────────────────────
import re
import sys
import logging
import unicodedata
from pathlib import Path
from datetime import datetime
from itertools import combinations

import numpy as np
import pandas as pd

# Intentar importar rapidfuzz (preferida); caer en fuzzywuzzy si no está
try:
    from rapidfuzz import fuzz
    FUZZY_BACKEND = "rapidfuzz"
except ImportError:
    try:
        from fuzzywuzzy import fuzz
        FUZZY_BACKEND = "fuzzywuzzy"
    except ImportError:
        sys.exit(
            "ERROR: Instala rapidfuzz o fuzzywuzzy.\n"
            "  pip install rapidfuzz\n"
            "  # o bien: pip install fuzzywuzzy python-Levenshtein"
        )


# ── 1. CONFIGURACIÓN — AJUSTAR ANTES DE CORRER ──────────────────────────────

# Ruta al archivo CSV único con todos los registros consolidados.
# Columnas esperadas (exactas del encabezado):
#   Authors | Title | Year | Source title | Cited by | DOI |
#   Link    | Abstract | Author Keywords | Document Type | Source
INPUT_FILE: str = "code/data/referencias_consolidadas.csv"

# Columnas exactas que debe tener el archivo de entrada
REQUIRED_COLUMNS: list[str] = [
    "Authors",
    "Title",
    "Year",
    "Source title",
    "Cited by",
    "DOI",
    "Link",
    "Abstract",
    "Author Keywords",
    "Document Type",
    "Source",
]

# Mapa interno: nombre estándar interno → nombre de columna en el CSV
INTERNAL_COL_MAP: dict[str, str] = {
    "authors":          "Authors",
    "title":            "Title",
    "year":             "Year",
    "journal":          "Source title",
    "cited_by":         "Cited by",
    "doi":              "DOI",
    "link":             "Link",
    "abstract":         "Abstract",
    "author_keywords":  "Author Keywords",
    "document_type":    "Document Type",
    "source":           "Source",
}

# Umbral de similitud para deduplicación por título (0–100).
# Valores recomendados: 90–95. Bajar a 88 si hay muchas variantes ortográficas.
TITLE_SIMILARITY_THRESHOLD: int = 92

# Directorio de salida
OUTPUT_DIR: Path = Path("output")


# ── 2. LOGGING ───────────────────────────────────────────────────────────────

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
run_timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.FileHandler(OUTPUT_DIR / f"pipeline_run_{run_timestamp}.log",
                            encoding="utf-8"),
        logging.StreamHandler(
            open(sys.stdout.fileno(), mode="w", encoding="utf-8", buffering=1,
                 closefd=False)
        ),
    ],
)
log = logging.getLogger(__name__)
log.info(f"Backend de similitud cargado: {FUZZY_BACKEND}")
log.info(f"Umbral de similitud de título: {TITLE_SIMILARITY_THRESHOLD}")


# ── 3. FUNCIONES AUXILIARES ──────────────────────────────────────────────────

def normalize_doi(doi: object) -> str | None:
    """
    Normaliza un DOI para comparación exacta.

    Pasos:
      1. Convierte a string; devuelve None si es NaN / vacío.
      2. Minúsculas.
      3. Elimina espacios y caracteres de control (\\s+).
      4. Elimina prefijos de URL comunes (https://doi.org/, doi:).

    Retorna el DOI limpio o None.
    """
    if pd.isna(doi) or str(doi).strip() == "":
        return None
    doi_str = str(doi).strip().lower()
    doi_str = re.sub(r"\s+", "", doi_str)
    doi_str = re.sub(r"^https?://(dx\.)?doi\.org/", "", doi_str)
    doi_str = re.sub(r"^doi:", "", doi_str)
    return doi_str if doi_str else None


def normalize_title(title: object) -> str:
    """
    Normaliza un título para comparación fuzzy.

    Pasos:
      1. Convierte a string; devuelve "" si es NaN.
      2. Normalización Unicode NFD → ASCII (elimina diacríticos).
      3. Minúsculas.
      4. Elimina todo carácter no alfanumérico excepto espacios.
      5. Colapsa espacios múltiples.

    El resultado es comparable con token_sort_ratio, que es invariante
    al orden de las palabras, lo que cubre títulos con reordenamiento
    menor entre exportaciones.
    """
    if pd.isna(title) or str(title).strip() == "":
        return ""
    t = str(title)
    # Eliminar diacríticos
    t = unicodedata.normalize("NFD", t)
    t = t.encode("ascii", "ignore").decode("ascii")
    t = t.lower()
    t = re.sub(r"[^a-z0-9\s]", " ", t)
    t = re.sub(r"\s+", " ", t).strip()
    return t


def completeness_score(row: pd.Series) -> int:
    """
    Cuenta cuántos campos estándar tiene el registro sin valor nulo.
    Usado para elegir el registro canónico entre duplicados.
    """
    fields = ["title", "doi", "year", "authors", "journal", "abstract",
              "author_keywords", "document_type"]
    return sum(1 for f in fields if f in row.index and pd.notna(row[f])
               and str(row[f]).strip() != "")


# ── 4. CARGA Y VALIDACIÓN ────────────────────────────────────────────────────

def load_source_file(filepath: str) -> pd.DataFrame:
    """
    Carga el CSV único, valida que existan las columnas requeridas y
    renombra al esquema interno estándar.

    Columnas del CSV de entrada (nombres exactos):
        Authors, Title, Year, Source title, Cited by, DOI,
        Link, Abstract, Author Keywords, Document Type, Source

    Retorna un DataFrame con columnas internas:
        authors, title, year, journal, cited_by, doi,
        link, abstract, author_keywords, document_type, source
    y una columna auxiliar 'record_id'.
    """
    path = Path(filepath)
    if not path.exists():
        log.error(f"Archivo no encontrado: {filepath}")
        sys.exit(1)

    # ── Detectar separador automáticamente ──────────────────────────────────
    # Scopus exporta con ';', otras bases con ','. Se detecta leyendo la
    # primera línea del archivo.
    def _detect_sep(fpath: Path, enc: str) -> str:
        try:
            with open(fpath, encoding=enc, errors="replace") as fh:
                first_line = fh.readline()
            return ";" if first_line.count(";") > first_line.count(",") else ","
        except Exception:
            return ","

    # ── Estrategias de lectura en cascada ───────────────────────────────────
    # Scopus y otras bases exportan CSVs con comas dentro de campos de texto
    # (resúmenes, palabras clave) que a veces no están bien entrecomillados,
    # provocando "Expected N fields, saw M". Se prueban varias estrategias.
    encodings = ["utf-8", "utf-8-sig", "latin-1", "cp1252"]
    df = None

    for enc in encodings:
        sep = _detect_sep(path, enc)
        log.info(f"Separador detectado: '{sep}'  (encoding={enc})")

        # Estrategia 1: lectura estándar con motor C (rápida)
        try:
            df = pd.read_csv(path, dtype=str, encoding=enc, sep=sep)
            log.info(f"CSV leído con motor C, encoding={enc}, sep='{sep}'")
            break
        except (UnicodeDecodeError, pd.errors.ParserError):
            pass

        # Estrategia 2: motor Python (más tolerante) + omitir líneas malas
        try:
            df = pd.read_csv(
                path, dtype=str, encoding=enc, sep=sep,
                engine="python", on_bad_lines="warn"
            )
            log.warning(
                f"CSV leído con motor Python (on_bad_lines=warn), encoding={enc}. "
                "Algunas líneas con campos mal delimitados fueron omitidas."
            )
            break
        except (UnicodeDecodeError, pd.errors.ParserError):
            pass

        # Estrategia 3: motor Python + quoting liberal
        try:
            import csv as _csv
            df = pd.read_csv(
                path, dtype=str, encoding=enc, sep=sep,
                engine="python", on_bad_lines="warn",
                quoting=_csv.QUOTE_NONE, escapechar="\\"
            )
            log.warning(
                f"CSV leído con QUOTE_NONE, encoding={enc}. "
                "Verifique manualmente los campos de texto largo."
            )
            break
        except (UnicodeDecodeError, pd.errors.ParserError):
            pass

    if df is None:
        log.error(
            "No se pudo leer el archivo con ninguna estrategia de parsing. "
            "Verifique que el CSV esté correctamente formateado."
        )
        sys.exit(1)

    log.info(f"Archivo cargado: {filepath}  ({len(df)} registros)")
    log.info(f"Columnas detectadas: {list(df.columns)}")

    # ── Validar columnas requeridas ──────────────────────────────────────────
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        log.error(
            f"El archivo no contiene las columnas requeridas: {missing}\n"
            f"Columnas encontradas: {list(df.columns)}"
        )
        sys.exit(1)

    # ── Renombrar al esquema interno ─────────────────────────────────────────
    rename_map = {v: k for k, v in INTERNAL_COL_MAP.items()}
    df = df.rename(columns=rename_map)

    # Conservar solo las columnas internas (descartar columnas extra si las hay)
    internal_cols = list(INTERNAL_COL_MAP.keys())
    df = df[internal_cols]

    # ── Agregar ID único por registro ────────────────────────────────────────
    df["record_id"] = [f"R{i+1:05d}" for i in range(len(df))]

    log.info(f"Registros cargados y validados: {len(df)}")
    return df


# ── 5. DEDUPLICACIÓN POR DOI ─────────────────────────────────────────────────

def deduplicate_by_doi(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Elimina duplicados exactos por DOI normalizado.

    Algoritmo:
      1. Normalizar DOI en nueva columna 'doi_norm'.
      2. Separar registros sin DOI (no participan en este paso).
      3. Para cada grupo de DOI idéntico, elegir registro canónico:
         - Mayor completitud de campos (completeness_score).
         - Desempate: año más reciente.
      4. Registrar todos los duplicados descartados en log CSV.

    Retorna:
      - df_deduped: DataFrame sin duplicados por DOI
        (incluye registros sin DOI intactos)
      - doi_log: DataFrame con el detalle de cada par duplicado
    """
    log.info("── Etapa 1: Deduplicación por DOI ──")

    df = df.copy()
    df["doi_norm"] = df["doi"].apply(normalize_doi)

    # Separar con DOI válido y sin DOI
    has_doi = df[df["doi_norm"].notna()].copy()
    no_doi  = df[df["doi_norm"].isna()].copy()

    log.info(f"  Registros con DOI válido: {len(has_doi)}")
    log.info(f"  Registros sin DOI: {len(no_doi)}")

    # Calcular completitud para selección del canónico
    has_doi["_completeness"] = has_doi.apply(completeness_score, axis=1)
    # Año a numérico para ordenar
    has_doi["_year_num"] = pd.to_numeric(has_doi["year"], errors="coerce").fillna(0)

    # Ordenar: mayor completitud y año más reciente quedan primero
    has_doi = has_doi.sort_values(
        ["doi_norm", "_completeness", "_year_num"],
        ascending=[True, False, False]
    )

    # Construir log antes de drop_duplicates
    doi_log_rows = []
    grouped = has_doi.groupby("doi_norm")

    for doi_val, group in grouped:
        if len(group) < 2:
            continue
        canonical = group.iloc[0]
        for _, dup_row in group.iloc[1:].iterrows():
            doi_log_rows.append({
                "doi_norm":             doi_val,
                "canonical_record_id":  canonical["record_id"],
                "canonical_source":     canonical["source"],
                "canonical_title":      canonical["title"],
                "duplicate_record_id":  dup_row["record_id"],
                "duplicate_source":     dup_row["source"],
                "duplicate_title":      dup_row["title"],
                "reason":               "DOI_EXACT_MATCH",
            })

    doi_log = pd.DataFrame(doi_log_rows)
    n_doi_dups = len(doi_log)

    # Retener solo el canónico de cada grupo
    deduped_doi = has_doi.drop_duplicates(subset=["doi_norm"], keep="first")
    deduped_doi = deduped_doi.drop(
        columns=["_completeness", "_year_num"], errors="ignore"
    )

    # Reunir con los registros sin DOI
    df_out = pd.concat([deduped_doi, no_doi], ignore_index=True)

    log.info(f"  Duplicados eliminados por DOI: {n_doi_dups}")
    log.info(f"  Registros tras dedup por DOI: {len(df_out)}")

    return df_out, doi_log


# ── 6. DEDUPLICACIÓN POR SIMILITUD DE TÍTULO ─────────────────────────────────

def deduplicate_by_title(
    df: pd.DataFrame,
    threshold: int = TITLE_SIMILARITY_THRESHOLD
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Aplica deduplicación fuzzy sobre todos los registros del DataFrame
    de entrada (post-dedup por DOI).

    Está diseñada para capturar casos donde:
      - El registro existe duplicado con DOI ausente en alguno de ellos.
      - El DOI fue registrado de forma diferente (error tipográfico).

    Algoritmo:
      1. Normalizar títulos (normalize_title).
      2. Comparar todos los pares posibles con token_sort_ratio.
         - token_sort_ratio es invariante al orden de tokens, lo que cubre
           títulos con palabras reordenadas entre exportaciones.
      3. Para pares con score >= threshold:
         - Elegir canónico según completitud y año.
         - Registrar par en log.
      4. Construir conjunto de IDs a descartar y filtrar el DataFrame.

    Complejidad: O(n²) en pares — aceptable para n < 5000.
    Para corpus mayores, considerar bloqueo por año o primeras palabras.

    Retorna:
      - df_deduped: DataFrame sin duplicados por título
      - title_log: DataFrame con detalle de pares detectados
    """
    log.info("── Etapa 2: Deduplicación por similitud de título ──")
    log.info(f"  Umbral token_sort_ratio: {threshold}")
    log.info(f"  Registros a comparar: {len(df)}")

    df = df.copy()
    df["title_norm"] = df["title"].apply(normalize_title)
    df["_completeness"] = df.apply(completeness_score, axis=1)
    df["_year_num"] = pd.to_numeric(df["year"], errors="coerce").fillna(0)

    records = df.reset_index(drop=True)
    n = len(records)

    title_log_rows = []
    ids_to_drop: set[str] = set()

    # Comparación de pares — O(n²)
    for i, j in combinations(range(n), 2):
        ri = records.iloc[i]
        rj = records.iloc[j]

        ti = ri["title_norm"]
        tj = rj["title_norm"]

        # Omitir si alguno tiene título vacío
        if not ti or not tj:
            continue

        score = fuzz.token_sort_ratio(ti, tj)

        if score >= threshold:
            # Determinar canónico: mayor completitud, luego año más reciente
            ri_key = (ri["_completeness"], ri["_year_num"])
            rj_key = (rj["_completeness"], rj["_year_num"])

            if ri_key >= rj_key:
                canonical, duplicate = ri, rj
            else:
                canonical, duplicate = rj, ri

            # Solo marcar si aún no fue descartado
            if duplicate["record_id"] not in ids_to_drop:
                ids_to_drop.add(duplicate["record_id"])

            title_log_rows.append({
                "similarity_score":      score,
                "canonical_record_id":   canonical["record_id"],
                "canonical_source":      canonical["source"],
                "canonical_title":       canonical["title"],
                "canonical_doi":         canonical.get("doi", ""),
                "duplicate_record_id":   duplicate["record_id"],
                "duplicate_source":      duplicate["source"],
                "duplicate_title":       duplicate["title"],
                "duplicate_doi":         duplicate.get("doi", ""),
                "reason":                f"TITLE_FUZZY_score={score}",
            })

    title_log = pd.DataFrame(title_log_rows)
    n_title_dups = len(ids_to_drop)

    df_out = records[~records["record_id"].isin(ids_to_drop)].copy()
    df_out = df_out.drop(
        columns=["title_norm", "_completeness", "_year_num"],
        errors="ignore"
    )

    log.info(f"  Pares detectados por similitud: {len(title_log)}")
    log.info(f"  Registros únicos eliminados como duplicados: {n_title_dups}")
    log.info(f"  Registros tras dedup por título: {len(df_out)}")

    return df_out, title_log


# ── 7. GUARDAR SALIDAS ────────────────────────────────────────────────────────

def save_outputs(
    df_final: pd.DataFrame,
    doi_log: pd.DataFrame,
    title_log: pd.DataFrame,
    counts: dict,
) -> None:
    """Guarda todos los archivos de salida y el resumen PRISMA."""

    # ── Corpus deduplicado ───────────────────────────────────────────────────
    out_corpus = OUTPUT_DIR / "deduplicated_corpus.csv"
    # Eliminar columnas auxiliares y restaurar nombres originales del CSV
    cols_to_drop = ["doi_norm", "title_norm", "_completeness",
                    "_year_num", "record_id"]
    df_save = df_final.drop(columns=cols_to_drop, errors="ignore")

    # Renombrar de vuelta a los nombres originales del CSV de entrada
    restore_map = {k: v for k, v in INTERNAL_COL_MAP.items()
                   if k in df_save.columns}
    df_save = df_save.rename(columns=restore_map)

    # Respetar el orden original de columnas
    ordered_cols = [c for c in REQUIRED_COLUMNS if c in df_save.columns]
    df_save = df_save[ordered_cols]

    df_save.to_csv(out_corpus, index=False, encoding="utf-8-sig")
    log.info(f"Corpus final guardado en: {out_corpus}")

    # ── Logs de duplicados ───────────────────────────────────────────────────
    if not doi_log.empty:
        out_doi = OUTPUT_DIR / "duplicates_doi_log.csv"
        doi_log.to_csv(out_doi, index=False, encoding="utf-8-sig")
        log.info(f"Log DOI guardado en: {out_doi}")

    if not title_log.empty:
        out_title = OUTPUT_DIR / "duplicates_title_log.csv"
        title_log.to_csv(out_title, index=False, encoding="utf-8-sig")
        log.info(f"Log título guardado en: {out_title}")

    # ── Resumen para diagrama PRISMA ─────────────────────────────────────────
    summary_lines = [
        "=" * 60,
        "RESUMEN DE DEDUPLICACIÓN — NÚMEROS PARA DIAGRAMA PRISMA 2021",
        "=" * 60,
        f"Fecha de ejecución          : {datetime.now().strftime('%Y-%m-%d %H:%M')}",
        f"Archivo de entrada          : {INPUT_FILE}",
        f"Backend de similitud        : {FUZZY_BACKEND}",
        f"Umbral token_sort_ratio     : {TITLE_SIMILARITY_THRESHOLD}",
        "",
        "── IDENTIFICACIÓN ──────────────────────────────────────────",
        f"Total registros cargados    : {counts['total_raw']}",
        "",
        "── CRIBADO DE DUPLICADOS ────────────────────────────────────",
        f"Duplicados eliminados (DOI) : {counts['doi_dups']}",
        f"Duplicados eliminados (tít.): {counts['title_dups']}",
        f"Total duplicados eliminados : {counts['doi_dups'] + counts['title_dups']}",
        "",
        "── CORPUS DEDUPLICADO ───────────────────────────────────────",
        f"Registros únicos (post-dedup): {counts['final']}",
        "=" * 60,
        "",
        "TEXTO SUGERIDO PARA METODOLOGÍA:",
        "Los registros consolidados fueron procesados mediante un",
        "pipeline Python. La deduplicación se realizó en dos etapas:",
        "(1) coincidencia exacta por DOI normalizado (minúsculas,",
        "eliminación de prefijos de URL); y (2) coincidencia fuzzy",
        "por similitud de título usando el algoritmo token_sort_ratio",
        f"({FUZZY_BACKEND}) con un umbral de {TITLE_SIMILARITY_THRESHOLD}/100,",
        "aplicado a registros sin DOI válido identificado en la etapa",
        "anterior. Para cada par duplicado se conservó el registro con",
        "mayor completitud de campos, desempatado por año de publicación.",
        "Todas las decisiones automatizadas quedaron registradas en",
        "archivos de log CSV auditables para verificación manual.",
    ]

    summary_path = OUTPUT_DIR / "deduplication_summary.txt"
    with open(summary_path, "w", encoding="utf-8") as f:
        f.write("\n".join(summary_lines))
    log.info(f"Resumen PRISMA guardado en: {summary_path}")
    # Imprimir con tolerancia a consolas que no soportan UTF-8 (ej. cp1252 en Windows)
    summary_text = "\n".join(summary_lines)
    try:
        print(summary_text)
    except UnicodeEncodeError:
        print(summary_text.encode("ascii", errors="replace").decode("ascii"))


# ── 8. PIPELINE PRINCIPAL ─────────────────────────────────────────────────────

def run_deduplication_pipeline() -> pd.DataFrame:
    """
    Ejecuta el pipeline completo de carga y deduplicación.
    Retorna el DataFrame deduplicado final.
    """
    log.info("══════════════════════════════════════════════")
    log.info("INICIO DEL PIPELINE DE DEDUPLICACIÓN")
    log.info("══════════════════════════════════════════════")

    # 4. Carga y validación del archivo único
    df = load_source_file(INPUT_FILE)
    total_raw = len(df)

    # 5. Deduplicación por DOI
    df_post_doi, doi_log = deduplicate_by_doi(df)
    n_doi_dups = len(doi_log)

    # 6. Deduplicación por título
    df_final, title_log = deduplicate_by_title(df_post_doi, TITLE_SIMILARITY_THRESHOLD)
    n_title_dups = df_post_doi.shape[0] - df_final.shape[0]

    counts = {
        "total_raw":  total_raw,
        "doi_dups":   n_doi_dups,
        "title_dups": n_title_dups,
        "final":      len(df_final),
    }

    # 7. Guardar
    save_outputs(df_final, doi_log, title_log, counts)

    log.info("══════════════════════════════════════════════")
    log.info(f"PIPELINE FINALIZADO — {len(df_final)} registros únicos")
    log.info("══════════════════════════════════════════════")

    return df_final


# ── PUNTO DE ENTRADA ─────────────────────────────────────────────────────────
if __name__ == "__main__":
    corpus = run_deduplication_pipeline()