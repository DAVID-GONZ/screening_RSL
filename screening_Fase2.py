"""
================================================================================
FASE 3a — CRIBADO SEMIAUTOMATIZADO POR RELEVANCIA TEMÁTICA
================================================================================
Propósito:
    Calcular una puntuación de relevancia temática para cada registro del
    corpus deduplicado, basada en la presencia ponderada de términos de los
    Bloques B y C de la ecuación de búsqueda en título y abstract.

    NO toma decisiones de inclusión/exclusión automáticas.
    Produce una lista priorizada para guiar la revisión manual eficiente.

Lógica de puntuación:
    ┌─────────────────────────────────┬─────────┬──────────┐
    │ Término                         │ Título  │ Abstract │
    ├─────────────────────────────────┼─────────┼──────────┤
    │ Bloque B (concepciones NdC)     │  +3 pts │  +1 pt   │
    │ Bloque C (indagación)           │  +3 pts │  +1 pt   │
    └─────────────────────────────────┴─────────┴──────────┘

    La puntuación máxima teórica por campo es ilimitada (cada término
    distinto activa la suma), pero en la práctica un artículo muy relevante
    acumula entre 6 y 20 puntos.

    Penalización por bloque único:
    Si score_B > 0 y score_C == 0 (o viceversa), se aplica penalización
    configurada en SINGLE_BLOCK_PENALTY (por defecto -2). Esto baja
    artículos que abordan NdC sin indagación o indagación sin NdC.

Niveles de prioridad:
    alto   : relevance_score >= THRESHOLD_HIGH  (revisar primero)
    medio  : THRESHOLD_MED <= score < THRESHOLD_HIGH
    bajo   : score < THRESHOLD_MED              (revisar al final)

Parámetros reportables en metodología:
    - Esquema de ponderación: título ×3, abstract ×1
    - Términos del Bloque B: ver BLOCK_B_TERMS
    - Términos del Bloque C: ver BLOCK_C_TERMS
    - Coincidencia: subcadena normalizada (minúsculas, sin puntuación)
      con soporte de comodines de sufijo (*) → regex \\w*
    - Penalización bloque único: SINGLE_BLOCK_PENALTY = -2
    - Umbrales: THRESHOLD_HIGH = 6, THRESHOLD_MED = 3
    - Todos los términos activados por registro quedan en columna
      'matched_terms' para auditoría manual

Input:
    corpus_deduplicado.csv  (salida del pipeline de deduplicación)

Outputs:
    corpus_priorizado.csv          — corpus con scores, prioridad y términos activados
    screening_summary.txt          — resumen de distribución para PRISMA
    screening_run_<timestamp>.log  — log detallado de cada registro

Dependencias:
    pandas >= 1.5, numpy >= 1.23
    (sin dependencias de ML — reproducible en cualquier entorno)

Autor del pipeline: asistente metodológico (Claude, Anthropic)
Investigador: David González — Doctorado en Educación, UAN
================================================================================
"""

import re
import sys
import logging
from pathlib import Path
from datetime import datetime

import numpy as np
import pandas as pd


# ── 1. CONFIGURACIÓN ─────────────────────────────────────────────────────────

# Archivo de entrada (salida del pipeline de deduplicación)
INPUT_FILE: str = "output/deduplicated_corpus.csv"

# Directorio de salida
OUTPUT_DIR: Path = Path("output")

# ── PESOS DE PUNTUACIÓN ──────────────────────────────────────────────────────
WEIGHT_TITLE:    int = 3   # Puntos por término encontrado en título
WEIGHT_ABSTRACT: int = 1   # Puntos por término encontrado en abstract

# ── PENALIZACIÓN POR BLOQUE ÚNICO ────────────────────────────────────────────
# Se aplica cuando solo uno de los dos bloques aporta puntos (sin cobertura relacional)
SINGLE_BLOCK_PENALTY: int = -2

# ── UMBRALES DE PRIORIDAD ────────────────────────────────────────────────────
THRESHOLD_HIGH: int = 6    # score >= 6  → prioridad ALTA
THRESHOLD_MED:  int = 3    # score 3–5   → prioridad MEDIA
                            # score < 3   → prioridad BAJA

# ── BLOQUE B: Concepciones epistemológicas sobre la NdC ──────────────────────
# Fuente: ecuación de búsqueda corregida, Bloque B (términos sobre NdC y
# creencias epistemológicas) + términos del Bloque C original (teacher views)
# El comodín * al final se convierte en \\w* para capturar variantes morfológicas
# Ejemplo: "epistemic*" captura "epistemic", "epistemically", "epistemics"

BLOCK_B_TERMS: list[str] = [
    # Naturaleza de la ciencia
    "nature of science",
    "nature of scientific inquiry",
    "NOS views",
    "views about scientific inquiry",
    # Creencias epistemológicas
    "epistemic belief*",
    "epistemological belief*",
    "epistemic cognition",
    "epistemic view*",
    "epistemological view*",
    # Concepciones docentes (Bloque C de la ecuación original, semántica B)
    "teacher* view*",
    "teacher* belief*",
    "teacher* conception*",
    "teacher* understanding*",
    "teacher* perception*",
    # Términos adicionales de alta especificidad para NdC
    "tentativeness",
    "theory-ladenness",
    "nature of knowledge",
    "scientific epistemolog*",
    "epistemic agenc*",
]

# ── BLOQUE C: Indagación científica ──────────────────────────────────────────
BLOCK_C_TERMS: list[str] = [
    "inquiry-based learning",
    "inquiry-based teaching",
    "inquiry-based science",
    "inquiry-based instruction",
    "science inquiry",
    "scientific inquiry",
    "inquiry teaching",
    "inquiry practices",
    "teaching inquiry",
    "inquiry competenc*",
    "inquiry skill*",
    # Variantes frecuentes en literatura anglosajona
    "inquiry-oriented",
    "inquiry approach*",
    "inquiry pedagog*",
    "investigative practice*",
    "scientific practice*",
    "science practice*",
    "evidence-based reasoning",
    "argumentation in science",
]


# ── 2. LOGGING ────────────────────────────────────────────────────────────────

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
run_ts = datetime.now().strftime("%Y%m%d_%H%M%S")

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.FileHandler(
            OUTPUT_DIR / f"screening_run_{run_ts}.log", encoding="utf-8"
        ),
        logging.StreamHandler(
            open(sys.stdout.fileno(), mode="w", encoding="utf-8",
                 buffering=1, closefd=False)
        ),
    ],
)
log = logging.getLogger(__name__)


# ── 3. COMPILACIÓN DE PATRONES REGEX ─────────────────────────────────────────

def compile_patterns(terms: list[str]) -> list[tuple[str, re.Pattern]]:
    """
    Convierte una lista de términos (con posible comodín * al final) en
    pares (término_original, patrón_compilado).

    Reglas de conversión:
      - El término se normaliza a minúsculas.
      - El comodín * final se reemplaza por \\w* (cero o más caracteres
        alfanuméricos), capturando variantes morfológicas.
      - Los demás metacaracteres regex se escapan.
      - Se añaden aserciones de límite de palabra (\\b) para evitar
        coincidencias parciales espurias (ej. "inquiry" no debería
        activar "inquiry-based" si buscamos "inquiry" como término).
        EXCEPCIÓN: si el término contiene guion o espacio, la aserción
        se aplica al inicio y fin del término completo.

    Parámetros reportables:
      Búsqueda insensible a mayúsculas; coincidencia de subcadena
      con límites de palabra; comodines de sufijo → regex \\w*
    """
    compiled = []
    for term in terms:
        t_lower = term.lower().strip()
        # Separar el comodín si existe al final
        has_wildcard = t_lower.endswith("*")
        t_core = t_lower.rstrip("*") if has_wildcard else t_lower
        # Escapar metacaracteres excepto espacios y guiones (parte del término)
        t_escaped = re.escape(t_core)
        # re.escape convierte guion en \- y espacio en \ ; restituir legibilidad
        # para espacios en frases (no afecta la lógica del match)
        pattern_str = t_escaped + (r"\w*" if has_wildcard else r"")
        # Límites de palabra al inicio y al final del patrón
        pattern_str = r"\b" + pattern_str + r"\b"
        compiled.append((term, re.compile(pattern_str, re.IGNORECASE)))
    return compiled


def normalize_text(text: object) -> str:
    """
    Normaliza texto para la búsqueda:
      - Convierte a string; retorna "" si es NaN.
      - Minúsculas.
      - Reemplaza guiones y guiones largos por espacio (para que
        'inquiry-based' y 'inquiry based' sean equivalentes).
      - Colapsa espacios múltiples.
    """
    if pd.isna(text) or str(text).strip() == "":
        return ""
    t = str(text).lower()
    t = re.sub(r"[-–—]", " ", t)   # normalizar guiones
    t = re.sub(r"\s+", " ", t).strip()
    return t


# ── 4. FUNCIÓN DE PUNTUACIÓN ──────────────────────────────────────────────────

def score_record(
    title: str,
    abstract: str,
    block_b_patterns: list[tuple[str, re.Pattern]],
    block_c_patterns: list[tuple[str, re.Pattern]],
) -> dict:
    """
    Calcula la puntuación de relevancia para un registro.

    Retorna un dict con:
      score_b_title    : puntos de Bloque B en título
      score_b_abstract : puntos de Bloque B en abstract
      score_c_title    : puntos de Bloque C en título
      score_c_abstract : puntos de Bloque C en abstract
      score_b_total    : score_b_title + score_b_abstract
      score_c_total    : score_c_title + score_c_abstract
      penalty          : penalización por bloque único (0 o SINGLE_BLOCK_PENALTY)
      relevance_score  : puntuación final
      matched_b_title  : términos B activados en título
      matched_b_abs    : términos B activados en abstract
      matched_c_title  : términos C activados en título
      matched_c_abs    : términos C activados en abstract
      matched_terms    : resumen legible de todos los términos activados
    """
    title_norm    = normalize_text(title)
    abstract_norm = normalize_text(abstract)

    def match_block(patterns, text_title, text_abstract):
        """Busca cada patrón en título y abstract; retorna (score_t, score_a, hits_t, hits_a)."""
        score_t, score_a = 0, 0
        hits_t, hits_a = [], []
        seen = set()  # evitar contar el mismo término más de una vez por campo
        for term_orig, pat in patterns:
            if term_orig not in seen:
                if text_title and pat.search(text_title):
                    score_t += WEIGHT_TITLE
                    hits_t.append(term_orig)
                    seen.add(term_orig)
            if term_orig not in seen:
                if text_abstract and pat.search(text_abstract):
                    score_a += WEIGHT_ABSTRACT
                    hits_a.append(term_orig)
                    seen.add(term_orig)
            # Resetear seen por campo (un término puede aparecer en ambos)
        # Recalcular correctamente separando campos
        seen_t, seen_a = set(), set()
        score_t, score_a = 0, 0
        hits_t, hits_a = [], []
        for term_orig, pat in patterns:
            if term_orig not in seen_t and text_title and pat.search(text_title):
                score_t += WEIGHT_TITLE
                hits_t.append(term_orig)
                seen_t.add(term_orig)
            if term_orig not in seen_a and text_abstract and pat.search(text_abstract):
                score_a += WEIGHT_ABSTRACT
                hits_a.append(term_orig)
                seen_a.add(term_orig)
        return score_t, score_a, hits_t, hits_a

    sbt, sba, hbt, hba = match_block(block_b_patterns, title_norm, abstract_norm)
    sct, sca, hct, hca = match_block(block_c_patterns, title_norm, abstract_norm)

    score_b = sbt + sba
    score_c = sct + sca

    # Penalización por bloque único
    if (score_b > 0) != (score_c > 0):   # XOR: solo uno activo
        penalty = SINGLE_BLOCK_PENALTY
    else:
        penalty = 0

    final_score = score_b + score_c + penalty

    # Resumen legible de términos activados para auditoría
    matched_parts = []
    if hbt: matched_parts.append("B_título:[" + "|".join(hbt) + "]")
    if hba: matched_parts.append("B_abstract:[" + "|".join(hba) + "]")
    if hct: matched_parts.append("C_título:[" + "|".join(hct) + "]")
    if hca: matched_parts.append("C_abstract:[" + "|".join(hca) + "]")
    matched_terms = "; ".join(matched_parts) if matched_parts else "NINGUNO"

    return {
        "score_b_title":    sbt,
        "score_b_abstract": sba,
        "score_c_title":    sct,
        "score_c_abstract": sca,
        "score_b_total":    score_b,
        "score_c_total":    score_c,
        "penalty":          penalty,
        "relevance_score":  final_score,
        "matched_b_title":  "|".join(hbt),
        "matched_b_abs":    "|".join(hba),
        "matched_c_title":  "|".join(hct),
        "matched_c_abs":    "|".join(hca),
        "matched_terms":    matched_terms,
    }


# ── 5. ASIGNACIÓN DE PRIORIDAD ────────────────────────────────────────────────

def assign_priority(score: int) -> str:
    """
    Asigna nivel de prioridad de revisión manual según el score.

    alto   : score >= THRESHOLD_HIGH  → revisar primero
    medio  : THRESHOLD_MED <= score < THRESHOLD_HIGH → revisar segundo
    bajo   : score < THRESHOLD_MED   → revisar al final con lupa
    """
    if score >= THRESHOLD_HIGH:
        return "alto"
    elif score >= THRESHOLD_MED:
        return "medio"
    else:
        return "bajo"


# ── 6. PIPELINE PRINCIPAL ─────────────────────────────────────────────────────

def run_screening_pipeline() -> pd.DataFrame:
    """
    Carga el corpus deduplicado, calcula scores de relevancia y guarda
    el corpus priorizado con logs auditables.
    """
    log.info("══════════════════════════════════════════════════════")
    log.info("FASE 3a — CRIBADO SEMIAUTOMATIZADO DE RELEVANCIA")
    log.info("══════════════════════════════════════════════════════")
    log.info(f"Input: {INPUT_FILE}")
    log.info(f"Pesos: título={WEIGHT_TITLE}, abstract={WEIGHT_ABSTRACT}")
    log.info(f"Penalización bloque único: {SINGLE_BLOCK_PENALTY}")
    log.info(f"Umbrales: alto>={THRESHOLD_HIGH}, medio>={THRESHOLD_MED}")
    log.info(f"Términos Bloque B: {len(BLOCK_B_TERMS)}")
    log.info(f"Términos Bloque C: {len(BLOCK_C_TERMS)}")

    # ── Carga del corpus ──────────────────────────────────────────────────
    input_path = Path(INPUT_FILE)
    if not input_path.exists():
        log.error(f"Archivo no encontrado: {INPUT_FILE}")
        sys.exit(1)

    def _detect_sep(fpath: Path, enc: str) -> str:
        """Detecta si el CSV usa coma o punto y coma como separador."""
        try:
            with open(fpath, encoding=enc, errors="replace") as fh:
                first_line = fh.readline()
            return ";" if first_line.count(";") > first_line.count(",") else ","
        except Exception:
            return ","

    df = None
    for enc in ("utf-8", "utf-8-sig", "latin-1", "cp1252"):
        sep = _detect_sep(input_path, enc)
        # Estrategia 1: motor C estándar
        try:
            df = pd.read_csv(input_path, dtype=str, encoding=enc, sep=sep)
            log.info(f"CSV leído con motor C, encoding={enc}, sep='{sep}'")
            break
        except (UnicodeDecodeError, pd.errors.ParserError):
            pass
        # Estrategia 2: motor Python tolerante
        try:
            df = pd.read_csv(
                input_path, dtype=str, encoding=enc, sep=sep,
                engine="python", on_bad_lines="warn"
            )
            log.warning(f"CSV leído con motor Python, encoding={enc}. "
                        "Algunas líneas mal delimitadas fueron omitidas.")
            break
        except (UnicodeDecodeError, pd.errors.ParserError):
            pass
    if df is None:
        log.error("No se pudo leer el archivo con ninguna estrategia de parsing.")
        sys.exit(1)

    log.info(f"Registros cargados: {len(df)}")
    log.info(f"Columnas detectadas: {list(df.columns)}")

    # Normalizar nombres de columnas a minúsculas para compatibilidad
    # (el corpus puede tener 'Title'/'Abstract' o 'title'/'abstract')
    df.columns = [c.lower().strip() for c in df.columns]

    # Verificar columnas mínimas
    for col in ("title", "abstract"):
        if col not in df.columns:
            log.error(f"Columna requerida ausente: '{col}'. "
                      f"Columnas disponibles: {list(df.columns)}")
            sys.exit(1)

    # ── Compilar patrones ─────────────────────────────────────────────────
    block_b_patterns = compile_patterns(BLOCK_B_TERMS)
    block_c_patterns = compile_patterns(BLOCK_C_TERMS)
    log.info("Patrones regex compilados.")

    # ── Calcular scores ───────────────────────────────────────────────────
    results = []
    for idx, row in df.iterrows():
        rec = score_record(
            title=row.get("title", ""),
            abstract=row.get("abstract", ""),
            block_b_patterns=block_b_patterns,
            block_c_patterns=block_c_patterns,
        )
        results.append(rec)

        # Log detallado de registros que activan al menos un término
        if rec["relevance_score"] != 0 or rec["matched_terms"] != "NINGUNO":
            record_id = row.get("record_id", f"idx_{idx}")
            log.debug(
                f"[{record_id}] score={rec['relevance_score']} | "
                f"{rec['matched_terms']}"
            )

    scores_df = pd.DataFrame(results)

    # ── Integrar al DataFrame principal ──────────────────────────────────
    df = pd.concat([df.reset_index(drop=True), scores_df], axis=1)
    df["priority"] = df["relevance_score"].astype(int).apply(assign_priority)

    # ── Ordenar: alta prioridad primero, luego por score descendente ──────
    priority_order = {"alto": 0, "medio": 1, "bajo": 2}
    df["_priority_sort"] = df["priority"].map(priority_order)
    df = df.sort_values(
        ["_priority_sort", "relevance_score"],
        ascending=[True, False]
    ).drop(columns=["_priority_sort"])
    df = df.reset_index(drop=True)
    df["review_order"] = df.index + 1  # Orden sugerido de revisión manual

    # ── Guardar corpus priorizado ─────────────────────────────────────────
    out_path = OUTPUT_DIR / "corpus_priorizado.csv"
    df.to_csv(out_path, index=False, encoding="utf-8-sig")
    log.info(f"Corpus priorizado guardado: {out_path}")

    # ── Estadísticas de distribución ─────────────────────────────────────
    n_total  = len(df)
    n_alto   = (df["priority"] == "alto").sum()
    n_medio  = (df["priority"] == "medio").sum()
    n_bajo   = (df["priority"] == "bajo").sum()
    n_cero   = (df["relevance_score"] == 0).sum()
    n_ninguno = (df["matched_terms"] == "NINGUNO").sum()

    # Registros con cobertura bilateral (ambos bloques activos → más relevantes)
    n_bilateral = ((df["score_b_total"] > 0) & (df["score_c_total"] > 0)).sum()
    n_solo_b    = ((df["score_b_total"] > 0) & (df["score_c_total"] == 0)).sum()
    n_solo_c    = ((df["score_b_total"] == 0) & (df["score_c_total"] > 0)).sum()

    summary_lines = [
        "=" * 65,
        "FASE 3a — RESUMEN DE CRIBADO SEMIAUTOMATIZADO",
        "=" * 65,
        f"Fecha de ejecución          : {datetime.now().strftime('%Y-%m-%d %H:%M')}",
        f"Registros evaluados         : {n_total}",
        "",
        "── DISTRIBUCIÓN POR PRIORIDAD ──────────────────────────────",
        f"  ALTA  (score >= {THRESHOLD_HIGH})      : {n_alto:>4}  "
        f"({n_alto/n_total*100:.1f}%)  ← revisar primero",
        f"  MEDIA (score {THRESHOLD_MED}–{THRESHOLD_HIGH-1})       : {n_medio:>4}  "
        f"({n_medio/n_total*100:.1f}%)",
        f"  BAJA  (score < {THRESHOLD_MED})       : {n_bajo:>4}  "
        f"({n_bajo/n_total*100:.1f}%)  ← revisar al final",
        f"  Score = 0 (sin términos)  : {n_cero:>4}  "
        f"({n_cero/n_total*100:.1f}%)",
        "",
        "── COBERTURA TEMÁTICA ───────────────────────────────────────",
        f"  Activan Bloque B y C      : {n_bilateral:>4}  (cobertura bilateral)",
        f"  Solo Bloque B (NdC)       : {n_solo_b:>4}",
        f"  Solo Bloque C (indagación): {n_solo_c:>4}",
        f"  Sin activación            : {n_ninguno:>4}",
        "",
        f"  Parámetros: título×{WEIGHT_TITLE} / abstract×{WEIGHT_ABSTRACT} / "
        f"penalización bloque único={SINGLE_BLOCK_PENALTY}",
        f"  Umbral alto>={THRESHOLD_HIGH} / medio>={THRESHOLD_MED}",
        "=" * 65,
        "",
        "TEXTO SUGERIDO PARA METODOLOGÍA:",
        f"Se calculó una puntuación de relevancia temática para los",
        f"{n_total} registros del corpus deduplicado, basada en la",
        f"presencia de términos de los Bloques B (concepciones NdC,",
        f"n={len(BLOCK_B_TERMS)} términos) y C (indagación,",
        f"n={len(BLOCK_C_TERMS)} términos) de la ecuación de búsqueda.",
        f"La ponderación asignó {WEIGHT_TITLE} puntos por término",
        f"detectado en título y {WEIGHT_ABSTRACT} punto en abstract.",
        f"Los registros con activación de un solo bloque recibieron",
        f"una penalización de {abs(SINGLE_BLOCK_PENALTY)} puntos por",
        f"ausencia de cobertura relacional. Los registros se",
        f"clasificaron en tres niveles de prioridad para la revisión",
        f"manual: alta (score ≥ {THRESHOLD_HIGH}, n={n_alto}), media",
        f"(score {THRESHOLD_MED}–{THRESHOLD_HIGH-1}, n={n_medio}) y baja",
        f"(score < {THRESHOLD_MED}, n={n_bajo}). La detección se realizó",
        f"mediante búsqueda de subcadena con expresiones regulares",
        f"(Python re, insensible a mayúsculas), con soporte de",
        f"comodines de sufijo para variantes morfológicas.",
    ]

    summary_path = OUTPUT_DIR / "screening_summary.txt"
    with open(summary_path, "w", encoding="utf-8") as f:
        f.write("\n".join(summary_lines))

    log.info(f"Resumen guardado: {summary_path}")
    summary_text = "\n" + "\n".join(summary_lines)
    try:
        print(summary_text)
    except UnicodeEncodeError:
        print(summary_text.encode("ascii", errors="replace").decode("ascii"))

    return df


# ── UTILIDAD: INSPECCIONAR TÉRMINOS MÁS FRECUENTES ────────────────────────────

def term_frequency_report(df: pd.DataFrame) -> pd.DataFrame:
    """
    Genera un reporte de frecuencia de cada término activado,
    separado por bloque y campo. Útil para calibrar el umbral y
    detectar términos con baja o nula activación (candidatos a revisión).

    Llamar después de run_screening_pipeline() con el DataFrame retornado.
    """
    rows = []
    for block_col in ("matched_b_title", "matched_b_abs", "matched_c_title", "matched_c_abs"):
        block = "B" if "_b_" in block_col else "C"
        field = "título" if "title" in block_col else "abstract"
        series = df[block_col].dropna()
        for cell in series:
            if cell:
                for term in cell.split("|"):
                    term = term.strip()
                    if term:
                        rows.append({"bloque": block, "campo": field, "term": term})

    if not rows:
        log.warning("No se encontraron términos activados para el reporte de frecuencias.")
        return pd.DataFrame()

    freq_df = (
        pd.DataFrame(rows)
        .groupby(["bloque", "campo", "term"])
        .size()
        .reset_index(name="frecuencia")
        .sort_values(["bloque", "campo", "frecuencia"], ascending=[True, True, False])
    )

    out_path = Path("output") / "term_frequency_report.csv"
    freq_df.to_csv(out_path, index=False, encoding="utf-8-sig")
    log.info(f"Reporte de frecuencias guardado: {out_path}")
    return freq_df


# ── PUNTO DE ENTRADA ──────────────────────────────────────────────────────────

if __name__ == "__main__":
    corpus_priorizado = run_screening_pipeline()

    # Reporte de frecuencias de términos (opcional, para calibración)
    freq_report = term_frequency_report(corpus_priorizado)
    if not freq_report.empty:
        try:
            print("\n-- Top 10 terminos mas frecuentes --")
            print(freq_report.head(10).to_string(index=False))
        except UnicodeEncodeError:
            top10 = freq_report.head(10).to_string(index=False)
            print(top10.encode("ascii", errors="replace").decode("ascii"))