"""
================================================================================
FASE 3b — FILTRO DE EXCLUSIÓN AUTOMATIZADA (CRITERIOS PRISMA)
================================================================================
Propósito:
    Aplicar exclusiones automáticas a los registros del corpus_priorizado.csv
    cuando título o abstract contienen términos inequívocamente asociados a
    criterios de exclusión definidos. Solo se excluyen casos no ambiguos;
    los casos dudosos pasan al cribado manual con una bandera de advertencia.

Criterios implementados:
    C.E.1 — Nivel educativo distinto a básica/media secundaria:
        Términos disparadores en título O abstract:
          'higher education', 'university students', 'college students',
          'undergraduate', 'elementary school', 'primary school'
        Excepción (NO excluir si coocurre en el mismo texto):
          'pre-service teacher' → se examinará bajo C.E.3
          Para 'elementary'/'primary': si el texto también menciona
          'secondary' o 'middle school', el registro es ambiguo → bandera,
          no exclusión automática.
        Nota especial: 'pre-service teacher*' sin coocurrencia de 'in-service'
          se trata bajo C.E.3. Aquí solo se aplica C.E.1 para los demás términos.

    C.E.3 — Solo formación inicial sin práctica profesional:
        Excluir si título O abstract contiene 'pre-service' O 'preservice'
        Y NO contiene 'in-service' O 'inservice'.
        Si ambos coocurren (estudio comparativo inicial/en servicio),
        el registro pasa sin exclusión.

    C.E.4 — Estudios puramente teóricos sin datos:
        Excluir si el TÍTULO contiene alguno de:
          'theoretical framework', 'literature review', 'systematic review',
          'meta-analysis', 'meta analysis', 'scoping review',
          'conceptual framework', 'conceptual paper'
        Y el ABSTRACT no contiene términos empíricos como:
          'data', 'sample', 'participant*', 'interview*', 'survey',
          'questionnaire', 'observation*', 'experiment*', 'measure*',
          'finding*', 'result*', 'analys*', 'coding', 'n =', 'n='

Lógica de decisión para cada registro:
    EXCLUIDO     → al menos un criterio de exclusión activa sin ambigüedad
    AMBIGUO      → el patrón dispara pero hay condiciones que impiden
                   la exclusión automática → pasa al manual con advertencia
    INCLUIDO     → no dispara ningún criterio → pasa al cribado manual limpio

Parámetros reportables en metodología:
    - Todos los patrones se compilan como regex con límites de palabra (\b),
      insensibles a mayúsculas, sobre texto normalizado (guiones → espacios).
    - C.E.1: exclusión por presencia de término + ausencia de condición
      salvaguarda en el mismo campo (título o abstract evaluados por separado
      y luego combinados).
    - C.E.3: exclusión por presencia de término de formación inicial sin
      coocurrencia de término de formación en servicio en título+abstract
      concatenados.
    - C.E.4: exclusión por término teórico en título + ausencia de al menos
      un término empírico en abstract. Umbral: 0 términos empíricos detectados.
    - Los registros excluidos reciben columnas: 'exclusion_criterion',
      'exclusion_trigger', 'exclusion_note' para auditoría.
    - Los registros ambiguos reciben 'flag_manual_review' con descripción
      del conflicto.

Inputs:
    corpus_priorizado.csv   (salida de Fase 3a)

Outputs:
    corpus_para_revision_manual.csv   — registros que pasan al cribado manual
    corpus_excluidos_automatico.csv   — registros excluidos con razón detallada
    exclusion_summary.txt             — resumen de números para diagrama PRISMA
    exclusion_run_<timestamp>.log

Dependencias: pandas >= 1.5  (sin dependencias adicionales)

Autor: asistente metodológico (Claude, Anthropic)
Investigador: David González — Doctorado en Educación, UAN
================================================================================
"""

import re
import sys
import logging
from pathlib import Path
from datetime import datetime

import pandas as pd


# ── 1. CONFIGURACIÓN ──────────────────────────────────────────────────────────

INPUT_FILE:  str   = "output/corpus_priorizado.csv"
OUTPUT_DIR:  Path  = Path("output")


# ── TÉRMINOS DE EXCLUSIÓN POR CRITERIO ────────────────────────────────────────

# C.E.1 — Términos que indican nivel educativo fuera del alcance
CE1_TRIGGER_TERMS: list[str] = [
    "higher education",
    "university students",
    "university-level",
    "college students",
    "undergraduate",
    "tertiary education",
    "elementary school",
    "primary school",
    "primary education",
    "elementary education",
    "early childhood",
    "kindergarten",
]

# C.E.1 — Salvaguardas: si alguno de estos coocurre en el MISMO texto,
# el registro es AMBIGUO (puede abarcar múltiples niveles) → no excluir auto
CE1_SAFEGUARD_TERMS: list[str] = [
    "secondary school",
    "secondary education",
    "high school",
    "middle school",
    "junior high",
    "secondary science",
    "secondary teacher*",
    "grades 6",
    "grades 7",
    "grades 8",
    "grades 9",
    "grades 10",
    "grades 11",
    "grades 12",
    "6th grade",
    "7th grade",
    "8th grade",
    "9th grade",
    "10th grade",
    "11th grade",
    "12th grade",
]

# C.E.3 — Términos de formación inicial (disparadores)
CE3_PRESERVICE_TERMS: list[str] = [
    "pre-service",
    "preservice",
    "pre service",
    "student teacher*",
    "prospective teacher*",
    "trainee teacher*",
    "initial teacher training",
    "teacher education program*",
    "teacher preparation program*",
]

# C.E.3 — Términos de docentes en servicio (salvaguardas / coocurrencia)
CE3_INSERVICE_TERMS: list[str] = [
    "in-service",
    "inservice",
    "in service",
    "practicing teacher*",
    "experienced teacher*",
    "professional development",
    "teacher professional learning",
    "working teacher*",
]

# C.E.4 — Términos teóricos disparadores (solo se buscan en TÍTULO)
CE4_THEORETICAL_TITLE_TERMS: list[str] = [
    "theoretical framework",
    "literature review",
    "systematic review",
    "scoping review",
    "meta-analysis",
    "meta analysis",
    "metaanalysis",
    "conceptual framework",
    "conceptual paper",
    "narrative review",
    "integrative review",
    "research synthesis",
]

# C.E.4 — Términos empíricos (se buscan en ABSTRACT para descartar exclusión)
# Si al menos uno está presente en el abstract, el estudio tiene datos → no excluir
CE4_EMPIRICAL_ABSTRACT_TERMS: list[str] = [
    "data",
    "sample",
    "participant*",
    "interview*",
    "survey",
    "questionnaire",
    "observation*",
    "experiment*",
    "measure*",
    "finding*",
    "result*",
    "analys*",
    "coding",
    "n =",
    "n=",
    "respondent*",
    "classroom*",
    "lesson*",
    "field note*",
    "case stud*",
    "collected",
    "instrument",
]


# ── 2. LOGGING ────────────────────────────────────────────────────────────────

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
run_ts = datetime.now().strftime("%Y%m%d_%H%M%S")

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.FileHandler(
            OUTPUT_DIR / f"exclusion_run_{run_ts}.log", encoding="utf-8"
        ),
        logging.StreamHandler(sys.stdout),
    ],
)
log = logging.getLogger(__name__)


# ── 3. FUNCIONES DE NORMALIZACIÓN Y COMPILACIÓN ───────────────────────────────

def normalize(text: object) -> str:
    """Minúsculas, guiones → espacios, colapso de espacios múltiples."""
    if pd.isna(text) or str(text).strip() == "":
        return ""
    t = str(text).lower()
    t = re.sub(r"[-–—]", " ", t)
    t = re.sub(r"\s+", " ", t).strip()
    return t


def compile_terms(terms: list[str]) -> list[tuple[str, re.Pattern]]:
    """
    Compila una lista de términos en patrones regex con límites de palabra.
    El comodín * al final se convierte en \\w*.
    Devuelve lista de (término_original, patrón_compilado).
    """
    compiled = []
    for term in terms:
        t = term.lower().strip()
        has_wc = t.endswith("*")
        t_core = re.escape(t.rstrip("*"))
        pattern_str = r"\b" + t_core + (r"\w*" if has_wc else r"") + r"\b"
        compiled.append((term, re.compile(pattern_str, re.IGNORECASE)))
    return compiled


def any_match(text: str, patterns: list[tuple[str, re.Pattern]]) -> list[str]:
    """Retorna lista de términos originales que hacen match en el texto."""
    return [orig for orig, pat in patterns if pat.search(text)]


# Compilar todos los conjuntos de patrones
_CE1_TRIGGER   = compile_terms(CE1_TRIGGER_TERMS)
_CE1_SAFEGUARD = compile_terms(CE1_SAFEGUARD_TERMS)
_CE3_PRE       = compile_terms(CE3_PRESERVICE_TERMS)
_CE3_IN        = compile_terms(CE3_INSERVICE_TERMS)
_CE4_THEORY    = compile_terms(CE4_THEORETICAL_TITLE_TERMS)
_CE4_EMPIRICAL = compile_terms(CE4_EMPIRICAL_ABSTRACT_TERMS)


# ── 4. FUNCIONES DE EVALUACIÓN POR CRITERIO ───────────────────────────────────

def evaluate_CE1(title_n: str, abstract_n: str) -> dict:
    """
    C.E.1 — Nivel educativo fuera del alcance.

    Lógica:
      - Buscar términos disparadores en título y abstract (combinados).
      - Si hay disparadores Y hay salvaguardas en el mismo corpus de texto
        → AMBIGUO (estudio puede abarcar secundaria también).
      - Si hay disparadores Y NO hay salvaguardas → EXCLUIR.
      - Si no hay disparadores → PASS.

    Retorna dict con keys: decision, trigger, note
      decision: "EXCLUIDO" | "AMBIGUO" | "PASS"
    """
    full_text = title_n + " " + abstract_n
    triggers   = any_match(full_text, _CE1_TRIGGER)
    safeguards = any_match(full_text, _CE1_SAFEGUARD)

    if not triggers:
        return {"decision": "PASS", "trigger": "", "note": ""}

    if safeguards:
        return {
            "decision": "AMBIGUO",
            "trigger":  "; ".join(triggers),
            "note":     (f"C.E.1: término de exclusión detectado "
                         f"({'; '.join(triggers)}) pero coocurre con "
                         f"indicador de nivel secundario "
                         f"({'; '.join(safeguards)}). Requiere revisión manual."),
        }

    return {
        "decision": "EXCLUIDO",
        "trigger":  "; ".join(triggers),
        "note":     (f"C.E.1: nivel educativo fuera del alcance. "
                     f"Términos detectados: {'; '.join(triggers)}."),
    }


def evaluate_CE3(title_n: str, abstract_n: str) -> dict:
    """
    C.E.3 — Solo formación inicial sin práctica profesional.

    Lógica:
      - Concatenar título + abstract para evaluar coocurrencia global.
      - Si hay términos pre-service Y términos in-service → PASS
        (estudio puede incluir o comparar docentes en ejercicio).
      - Si hay términos pre-service Y NO hay in-service → EXCLUIR.
      - Si no hay términos pre-service → PASS.
    """
    full_text = title_n + " " + abstract_n
    pre_hits  = any_match(full_text, _CE3_PRE)
    in_hits   = any_match(full_text, _CE3_IN)

    if not pre_hits:
        return {"decision": "PASS", "trigger": "", "note": ""}

    if in_hits:
        return {
            "decision": "PASS",
            "trigger":  "",
            "note":     (f"C.E.3: detectado '{'; '.join(pre_hits)}' pero "
                         f"coocurre con '{'; '.join(in_hits)}'. "
                         f"Posible estudio comparativo — no excluir."),
        }

    return {
        "decision": "EXCLUIDO",
        "trigger":  "; ".join(pre_hits),
        "note":     (f"C.E.3: solo formación inicial sin docentes en ejercicio. "
                     f"Términos detectados: {'; '.join(pre_hits)}."),
    }


def evaluate_CE4(title_n: str, abstract_n: str) -> dict:
    """
    C.E.4 — Estudio puramente teórico sin datos empíricos.

    Lógica:
      - Buscar términos teóricos SOLO en el título.
      - Si no hay → PASS.
      - Si hay → buscar términos empíricos en el ABSTRACT.
        - Si abstract tiene al menos un término empírico → PASS
          (el estudio reporta datos aunque su encuadre sea revisión).
        - Si abstract no tiene ningún término empírico → EXCLUIR.
        - Si abstract está vacío → AMBIGUO (no se puede confirmar sin abstract).
    """
    theory_hits = any_match(title_n, _CE4_THEORY)

    if not theory_hits:
        return {"decision": "PASS", "trigger": "", "note": ""}

    if not abstract_n.strip():
        return {
            "decision": "AMBIGUO",
            "trigger":  "; ".join(theory_hits),
            "note":     (f"C.E.4: título teórico ({'; '.join(theory_hits)}) "
                         f"pero abstract ausente — no se puede confirmar. "
                         f"Requiere revisión manual."),
        }

    empirical_hits = any_match(abstract_n, _CE4_EMPIRICAL)

    if empirical_hits:
        return {
            "decision": "PASS",
            "trigger":  "",
            "note":     (f"C.E.4: título teórico ({'; '.join(theory_hits)}) "
                         f"pero abstract contiene términos empíricos "
                         f"({'; '.join(empirical_hits[:3])}…). No excluir."),
        }

    return {
        "decision": "EXCLUIDO",
        "trigger":  "; ".join(theory_hits),
        "note":     (f"C.E.4: estudio teórico sin evidencia de datos empíricos. "
                     f"Título: {'; '.join(theory_hits)}. "
                     f"Abstract: sin términos empíricos detectados."),
    }


# ── 5. EVALUADOR GLOBAL POR REGISTRO ─────────────────────────────────────────

def evaluate_record(title: object, abstract: object) -> dict:
    """
    Aplica los tres criterios en secuencia a un registro.

    Prioridad de decisión final:
      EXCLUIDO > AMBIGUO > PASS
    Un solo EXCLUIDO basta para excluir el registro.
    Si hay al menos un AMBIGUO (y ningún EXCLUIDO), pasa como AMBIGUO.
    Solo pasa limpio si los tres criterios devuelven PASS.

    Retorna dict con:
      final_decision     : "EXCLUIDO" | "AMBIGUO" | "PASS"
      exclusion_criterion: criterio(s) que dispararon la decisión
      exclusion_trigger  : términos exactos detectados
      exclusion_note     : descripción detallada para el log
      flag_manual_review : texto de advertencia si AMBIGUO, vacío si no
    """
    title_n    = normalize(title)
    abstract_n = normalize(abstract)

    results = {
        "C.E.1": evaluate_CE1(title_n, abstract_n),
        "C.E.3": evaluate_CE3(title_n, abstract_n),
        "C.E.4": evaluate_CE4(title_n, abstract_n),
    }

    exclusions = {k: v for k, v in results.items() if v["decision"] == "EXCLUIDO"}
    ambiguous  = {k: v for k, v in results.items() if v["decision"] == "AMBIGUO"}

    if exclusions:
        criteria  = "; ".join(exclusions.keys())
        triggers  = "; ".join(v["trigger"] for v in exclusions.values() if v["trigger"])
        notes     = " | ".join(v["note"] for v in exclusions.values() if v["note"])
        return {
            "final_decision":      "EXCLUIDO",
            "exclusion_criterion": criteria,
            "exclusion_trigger":   triggers,
            "exclusion_note":      notes,
            "flag_manual_review":  "",
        }

    if ambiguous:
        criteria = "; ".join(ambiguous.keys())
        notes    = " | ".join(v["note"] for v in ambiguous.values() if v["note"])
        # Incluir también notas de PASS con advertencias (ej. C.E.3 con coocurrencia)
        pass_notes = " | ".join(
            v["note"] for v in results.values()
            if v["decision"] == "PASS" and v["note"]
        )
        all_notes = " | ".join(filter(None, [notes, pass_notes]))
        return {
            "final_decision":      "AMBIGUO",
            "exclusion_criterion": criteria,
            "exclusion_trigger":   "",
            "exclusion_note":      "",
            "flag_manual_review":  all_notes,
        }

    # Capturar notas informativas de PASS (ej. coocurrencia C.E.3)
    pass_notes = " | ".join(
        v["note"] for v in results.values()
        if v["decision"] == "PASS" and v["note"]
    )
    return {
        "final_decision":      "PASS",
        "exclusion_criterion": "",
        "exclusion_trigger":   "",
        "exclusion_note":      "",
        "flag_manual_review":  pass_notes,
    }


# ── 6. PIPELINE PRINCIPAL ─────────────────────────────────────────────────────

def run_exclusion_filter() -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Carga el corpus priorizado, aplica el filtro de exclusión y
    guarda los tres archivos de salida.

    Retorna (df_manual, df_excluidos).
    """
    log.info("══════════════════════════════════════════════════════")
    log.info("FASE 3b — FILTRO DE EXCLUSIÓN AUTOMATIZADA")
    log.info("══════════════════════════════════════════════════════")

    # ── Carga ─────────────────────────────────────────────────────────────
    input_path = Path(INPUT_FILE)
    if not input_path.exists():
        log.error(f"Archivo no encontrado: {INPUT_FILE}")
        sys.exit(1)

    for enc in ("utf-8", "utf-8-sig", "latin-1"):
        try:
            df = pd.read_csv(input_path, dtype=str, encoding=enc)
            break
        except UnicodeDecodeError:
            continue
    else:
        log.error("No se pudo leer el archivo con ninguna codificación estándar.")
        sys.exit(1)

    log.info(f"Registros cargados: {len(df)}")

    for col in ("title", "abstract"):
        if col not in df.columns:
            log.error(f"Columna requerida ausente: '{col}'")
            sys.exit(1)

    # ── Evaluación ────────────────────────────────────────────────────────
    eval_rows = []
    for _, row in df.iterrows():
        result = evaluate_record(row.get("title", ""), row.get("abstract", ""))
        eval_rows.append(result)

        rec_id = row.get("record_id", row.get("title", "")[:60])
        if result["final_decision"] != "PASS":
            log.info(
                f"[{result['final_decision']}] {rec_id} | "
                f"Criterio: {result['exclusion_criterion'] or result['exclusion_criterion']} | "
                f"Trigger: {result['exclusion_trigger'] or '—'}"
            )

    eval_df = pd.DataFrame(eval_rows)
    df = pd.concat([df.reset_index(drop=True), eval_df], axis=1)

    # ── Separar corpus ────────────────────────────────────────────────────
    df_excluidos = df[df["final_decision"] == "EXCLUIDO"].copy()
    df_ambiguos  = df[df["final_decision"] == "AMBIGUO"].copy()
    df_pass      = df[df["final_decision"] == "PASS"].copy()

    # Los AMBIGUOS pasan al manual con su flag
    df_manual = pd.concat([df_pass, df_ambiguos], ignore_index=True)

    # Reordenar manual: primero prioridad alta (si existe la columna del paso anterior)
    if "priority" in df_manual.columns:
        priority_order = {"alto": 0, "medio": 1, "bajo": 2}
        df_manual["_psort"] = df_manual["priority"].map(priority_order).fillna(3)
        df_manual = df_manual.sort_values(
            ["_psort", "relevance_score" if "relevance_score" in df_manual.columns
             else "_psort"],
            ascending=[True, False]
        ).drop(columns=["_psort"])

    df_manual = df_manual.reset_index(drop=True)

    # ── Guardar salidas ───────────────────────────────────────────────────
    out_manual   = OUTPUT_DIR / "corpus_para_revision_manual.csv"
    out_excluidos = OUTPUT_DIR / "corpus_excluidos_automatico.csv"

    df_manual.to_csv(out_manual, index=False, encoding="utf-8-sig")
    df_excluidos.to_csv(out_excluidos, index=False, encoding="utf-8-sig")

    log.info(f"Corpus para revisión manual ({len(df_manual)}) → {out_manual}")
    log.info(f"Corpus excluidos ({len(df_excluidos)}) → {out_excluidos}")

    # ── Distribución de exclusiones por criterio ──────────────────────────
    ce_counts: dict[str, int] = {}
    for criteria_str in df_excluidos["exclusion_criterion"].dropna():
        for crit in criteria_str.split(";"):
            crit = crit.strip()
            if crit:
                ce_counts[crit] = ce_counts.get(crit, 0) + 1

    # ── Resumen PRISMA ────────────────────────────────────────────────────
    n_total    = len(df)
    n_excluidos = len(df_excluidos)
    n_ambiguos  = len(df_ambiguos)
    n_pass      = len(df_pass)
    n_manual    = len(df_manual)

    summary_lines = [
        "=" * 65,
        "FASE 3b — RESUMEN DEL FILTRO DE EXCLUSIÓN AUTOMATIZADA",
        "=" * 65,
        f"Fecha                        : {datetime.now().strftime('%Y-%m-%d %H:%M')}",
        f"Registros evaluados          : {n_total}",
        "",
        "── RESULTADOS ──────────────────────────────────────────────",
        f"  EXCLUIDOS automáticamente  : {n_excluidos}",
        f"  AMBIGUOS → revisión manual : {n_ambiguos}",
        f"  PASS limpio                : {n_pass}",
        f"  Total para revisión manual : {n_manual}",
        "",
        "── DESGLOSE POR CRITERIO (registros excluidos) ─────────────",
    ]
    for crit, count in sorted(ce_counts.items()):
        summary_lines.append(f"  {crit:<10}: {count}")

    summary_lines += [
        "",
        "── DISTRIBUCIÓN DE AMBIGUOS POR CRITERIO ────────────────────",
    ]
    ce_ambig: dict[str, int] = {}
    for criteria_str in df_ambiguos["exclusion_criterion"].dropna():
        for crit in criteria_str.split(";"):
            crit = crit.strip()
            if crit:
                ce_ambig[crit] = ce_ambig.get(crit, 0) + 1
    for crit, count in sorted(ce_ambig.items()):
        summary_lines.append(f"  {crit:<10}: {count} registros con revisión requerida")

    summary_lines += [
        "",
        "=" * 65,
        "",
        "TEXTO SUGERIDO PARA METODOLOGÍA:",
        f"Tras el cribado de relevancia temática, se aplicó un filtro",
        f"de exclusión automatizada sobre los {n_total} registros",
        f"basado en tres criterios del protocolo PRISMA: C.E.1",
        f"(nivel educativo), C.E.3 (solo formación inicial) y C.E.4",
        f"(estudios teóricos sin datos). La detección se realizó",
        f"mediante búsqueda de patrones regex (Python re) con límites",
        f"de palabra en título y abstract normalizados. Los criterios",
        f"C.E.1 y C.E.3 incorporan condiciones de coocurrencia para",
        f"evitar exclusiones espurias en estudios que abarcan múltiples",
        f"niveles o comparan formación inicial y en servicio.",
        f"C.E.4 requiere la ausencia simultánea de términos empíricos",
        f"en el abstract para confirmar la exclusión. Los registros",
        f"con condiciones ambiguas (n={n_ambiguos}) no se excluyeron",
        f"automáticamente y se incorporaron al cribado manual con una",
        f"bandera de advertencia. El proceso resultó en {n_excluidos}",
        f"exclusiones automáticas y {n_manual} registros remitidos",
        f"a revisión manual de título/abstract.",
    ]

    summary_path = OUTPUT_DIR / "exclusion_summary.txt"
    with open(summary_path, "w", encoding="utf-8") as f:
        f.write("\n".join(summary_lines))

    print("\n" + "\n".join(summary_lines))
    log.info(f"Resumen guardado: {summary_path}")

    return df_manual, df_excluidos


# ── PUNTO DE ENTRADA ──────────────────────────────────────────────────────────

if __name__ == "__main__":
    df_manual, df_excluidos = run_exclusion_filter()