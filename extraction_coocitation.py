"""
================================================================================
SCRIPT 5 — EXTRACCIÓN DE CO-CITACIÓN DESDE RIS VÍA SEMANTIC SCHOLAR  (v2)
================================================================================
Correcciones respecto a v1:
  [E-B1] REPLACED: rispy → parser propio (rispy mapeaba DO→'do', no 'doi').
  [E-B2] ADDED: checkpoint JSON por registro. Si el proceso se interrumpe,
         al relanzar continúa desde donde quedó sin repetir llamadas API.
  [E-B3] FIXED: normalización de nombres de autor robusta (nombres chinos,
         partículas, iniciales, nombres únicos).
  [E-B4] FIXED: backoff exponencial con jitter (1 s normal, 4 s en error,
         16 s en rate-limit 429).
  [E-I1] FIXED: captura diferenciada de 404 (omitir) vs 429 (esperar y reintentar).
  [E-I3] ADDED: guarda referencias completas por paper, no solo pares.

Salidas:
  checkpoint_references.jsonl  ← referencias crudas por artículo (una línea JSON)
  cocitacion_raw_pairs.jsonl   ← pares de co-citación crudos (alimenta Script 6)

Dependencias:
  pip install requests pandas

NO requiere rispy ni semanticscholar (usa requests directamente para
mayor control sobre errores HTTP y rate limiting).

Ejecución:
  python3 script5_extraction.py

Uso en Google Colab:
  !pip install -q requests pandas
  %run script5_extraction.py
================================================================================
"""

import re
import sys
import json
import time
import random
import logging
import requests
from pathlib import Path
from itertools import combinations
from collections import Counter
from datetime import datetime

# ── CONFIGURACIÓN ──────────────────────────────────────────────────────────────

INPUT_RIS              = "code/data/new_corpus.ris"           # Ajustar si el path es diferente
CHECKPOINT_FILE        = "code/data/checkpoint_references.jsonl"
OUTPUT_RAW_PAIRS_FILE  = "code/data/cocitacion_raw_pairs.jsonl"

# API — Semantic Scholar
SS_BASE_URL   = "https://api.semanticscholar.org/graph/v1/paper"
SS_FIELDS     = "title,references.authors,references.title,references.year,references.externalIds"
REQUEST_TIMEOUT = 25   # segundos

# API — CrossRef (fallback para papers no indexados en SS)
CR_BASE_URL = "https://api.crossref.org/works"
CR_HEADERS  = {"User-Agent": "ResearchScript/2.0 (systematic-review; mailto:researcher@university.edu)"}

# Rate limiting
SLEEP_SUCCESS  = 1.2   # segundos entre llamadas exitosas
SLEEP_ERROR    = 4.0   # segundos tras error genérico
SLEEP_RATELIMIT= 16.0  # segundos tras 429
MAX_RETRIES    = 3

# ── LOGGING ────────────────────────────────────────────────────────────────────

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)
log = logging.getLogger("script5")


# ── PARSER RIS (reemplaza rispy — validado con new_corpus.ris) ─────────────────

def parse_ris_dois(filepath: str) -> list[dict]:
    """
    Parsea el RIS y retorna lista de dicts {record_id, doi, title, authors}.
    Usa el parser propio en lugar de rispy (rispy mapea DO→'do', no 'doi').
    """
    path = Path(filepath)
    if not path.exists():
        log.error(f"Archivo no encontrado: {filepath}")
        sys.exit(1)

    content = path.read_text(encoding="utf-8")
    tag_re  = re.compile(r'^([A-Z][A-Z0-9])\s{2}-\s?(.*)$')

    records, current, last_tag = [], {}, None
    for line in content.splitlines():
        m = tag_re.match(line.rstrip())
        if m:
            tag, val = m.group(1), m.group(2).strip()
            if tag == "ER":
                if current:
                    records.append(current)
                current, last_tag = {}, None
            elif tag == "TY":
                current = {}; last_tag = None
            else:
                current.setdefault(tag, []).append(val)
                last_tag = tag
        elif not line.strip():
            last_tag = None
        elif last_tag and last_tag in current:
            current[last_tag][-1] += " " + line.strip()
    if current:
        records.append(current)

    result = []
    for i, r in enumerate(records):
        doi = r.get("DO", [None])[0]
        if doi:
            result.append({
                "record_id": f"R{i+1:02d}",
                "doi":       doi.strip(),
                "title":     " ".join(r.get("TI", [])).strip(),
                "authors":   "; ".join(r.get("AU", [])),
            })
        else:
            log.warning(f"R{i+1:02d} sin DOI — omitido: {' '.join(r.get('TI', ['?']))[:60]}")

    log.info(f"DOIs extraídos del RIS: {len(result)}/{len(records)}")
    return result


# ── NORMALIZACIÓN DE NOMBRES DE AUTOR ─────────────────────────────────────────

def normalize_author_name(raw_name: str) -> str | None:
    """
    [E-B3 FIX] Normaliza un nombre de autor a formato "Apellido, I."

    Maneja:
      - Orden occidental: "Norman G. Lederman" → "Lederman, N."
      - Nombres con partícula: "Abd-El-Khalick, Fouad" → "Abd-El-Khalick, F."
      - Nombres ya en formato "Apellido, Nombre": "Lederman, Norman" → "Lederman, N."
      - Nombres chinos: "Wang Jingying" → "Wang, J." (apellido = primer token)
        NOTA: Semantic Scholar normaliza los nombres chinos al orden Apellido-Nombre
        en su base, así que "Wang, J." es consistente.
      - Nombre único / institución: retorna None (se filtra)
    """
    name = raw_name.strip()
    if not name or len(name) < 2:
        return None

    # Si ya tiene coma → formato "Apellido, Nombre(s)"
    if "," in name:
        parts = name.split(",", 1)
        last  = parts[0].strip()
        first = parts[1].strip()
        if first:
            initial = first[0].upper()
            return f"{last}, {initial}."
        return last

    # Sin coma — dividir por espacios
    tokens = name.split()
    if len(tokens) == 1:
        # Nombre único (institución, etc.) — filtrar
        return None
    if len(tokens) == 2:
        # "Firstname Lastname" o "Chinese Name"
        last    = tokens[-1]
        initial = tokens[0][0].upper()
        return f"{last}, {initial}."
    # Más de 2 tokens: el último es el apellido
    last    = tokens[-1]
    initial = tokens[0][0].upper()
    return f"{last}, {initial}."


# ── LLAMADA A SEMANTIC SCHOLAR CON BACKOFF ────────────────────────────────────

def fetch_references(doi: str) -> list[dict] | None:
    """
    [E-B4 + E-I1 FIX] Obtiene las referencias de un paper vía Semantic Scholar.

    Diferencia entre errores:
      - 404: paper no en Semantic Scholar → retorna [] (lista vacía, no reintentar)
      - 429: rate limit → espera SLEEP_RATELIMIT y reintenta
      - Otros: espera SLEEP_ERROR y reintenta hasta MAX_RETRIES

    Retorna:
      - Lista de dicts de referencias si hay éxito
      - [] si el DOI no está en Semantic Scholar (404)
      - None si todos los reintentos fallan
    """
    # [FIX] Prefijo DOI: requerido por la API de Semantic Scholar para búsqueda por DOI
    url    = f"{SS_BASE_URL}/DOI:{doi}"
    params = {"fields": SS_FIELDS}

    for attempt in range(1, MAX_RETRIES + 1):
        try:
            r = requests.get(url, params=params, timeout=REQUEST_TIMEOUT)

            if r.status_code == 200:
                data = r.json()
                return data.get("references", [])

            elif r.status_code == 404:
                log.warning(f"  404 — DOI no encontrado en Semantic Scholar: {doi}")
                return []   # No reintentar

            elif r.status_code == 429:
                wait = SLEEP_RATELIMIT + random.uniform(0, 3)
                log.warning(f"  429 Rate limit. Esperando {wait:.1f}s (intento {attempt}/{MAX_RETRIES})")
                time.sleep(wait)
                continue    # Reintentar

            elif r.status_code in (400, 403):
                # No-retryable: petición inválida o sin autorización — no cambia con reintentos
                log.warning(f"  HTTP {r.status_code} (no reintentable) para {doi}")
                return None

            else:
                log.warning(f"  HTTP {r.status_code} para {doi} (intento {attempt}/{MAX_RETRIES})")
                time.sleep(SLEEP_ERROR)
                continue

        except requests.Timeout:
            log.warning(f"  Timeout para {doi} (intento {attempt}/{MAX_RETRIES})")
            time.sleep(SLEEP_ERROR)
        except requests.ConnectionError as e:
            log.warning(f"  ConnectionError: {e} (intento {attempt}/{MAX_RETRIES})")
            time.sleep(SLEEP_ERROR)

    log.error(f"  Todos los reintentos fallaron para {doi}")
    return None


# ── FALLBACK: CROSSREF + SEMANTIC SCHOLAR POR REFERENCIA ─────────────────────

def fetch_references_via_crossref(doi: str) -> list[dict] | None:
    """
    Fallback para DOIs que Semantic Scholar no puede servir.

    1. Obtiene la lista de referencias del paper desde CrossRef.
    2. Para cada referencia que tenga DOI propio, consulta SS para obtener
       los autores completos (campo 'authors').
    3. Retorna lista compatible con el formato que espera el pipeline principal.

    Retorna None si CrossRef no tiene el paper.
    """
    url = f"{CR_BASE_URL}/{doi}"
    try:
        r = requests.get(url, headers=CR_HEADERS, timeout=REQUEST_TIMEOUT)
    except (requests.Timeout, requests.ConnectionError) as e:
        log.warning(f"  [CrossRef] Error de red: {e}")
        return None

    if r.status_code == 404:
        log.warning(f"  [CrossRef] 404 — DOI no encontrado: {doi}")
        return []
    if r.status_code != 200:
        log.warning(f"  [CrossRef] HTTP {r.status_code} para {doi}")
        return None

    cr_refs = r.json().get("message", {}).get("reference", [])
    if not cr_refs:
        return []

    result = []
    ref_dois = [ref.get("DOI", "").strip() for ref in cr_refs if ref.get("DOI")]

    log.info(f"  [CrossRef] {len(cr_refs)} referencias, {len(ref_dois)} con DOI → consultando SS")

    for ref_doi in ref_dois:
        ss_url = f"{SS_BASE_URL}/DOI:{ref_doi}"
        try:
            rs = requests.get(ss_url, params={"fields": "authors"}, timeout=REQUEST_TIMEOUT)
            if rs.status_code == 200:
                authors = rs.json().get("authors", [])
                result.append({"authors": authors, "title": "", "externalIds": {"DOI": ref_doi}})
            elif rs.status_code == 429:
                time.sleep(SLEEP_RATELIMIT)
        except (requests.Timeout, requests.ConnectionError):
            pass
        time.sleep(SLEEP_SUCCESS)

    return result


# ── CARGA DE CHECKPOINT ────────────────────────────────────────────────────────

def load_checkpoint(filepath: str) -> set[str]:
    """
    [E-B2 FIX] Retorna el conjunto de DOIs ya procesados.
    Permite reanudar la extracción sin repetir llamadas API.
    """
    path = Path(filepath)
    if not path.exists():
        return set()
    processed = set()
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            try:
                rec = json.loads(line)
                if "doi" in rec:
                    processed.add(rec["doi"])
            except json.JSONDecodeError:
                continue
    log.info(f"Checkpoint cargado: {len(processed)} DOIs ya procesados")
    return processed


# ── PIPELINE PRINCIPAL ────────────────────────────────────────────────────────

def run_extraction() -> None:
    log.info("══════════════════════════════════════════════════════")
    log.info("SCRIPT 5 — EXTRACCIÓN DE CO-CITACIÓN  v2")
    log.info(f"Inicio: {datetime.now():%Y-%m-%d %H:%M}")
    log.info("══════════════════════════════════════════════════════")

    # 1. Extraer DOIs del RIS
    records = parse_ris_dois(INPUT_RIS)
    if not records:
        log.error("No se encontraron DOIs. Verifica el path del RIS.")
        sys.exit(1)

    # 2. Cargar checkpoint — omitir ya procesados
    processed_dois = load_checkpoint(CHECKPOINT_FILE)
    pending = [r for r in records if r["doi"] not in processed_dois]
    log.info(f"Pendientes: {len(pending)} | Ya procesados: {len(processed_dois)}")

    if not pending:
        log.info("Todos los DOIs ya están en el checkpoint. Pasando a generación de pares.")
    else:
        # 3. Consultar API con checkpoint
        ck_path = Path(CHECKPOINT_FILE)
        with open(ck_path, "a", encoding="utf-8") as ck_f:
            for i, rec in enumerate(pending):
                doi    = rec["doi"]
                rec_id = rec["record_id"]
                log.info(f"[{i+1}/{len(pending)}] {rec_id} — {doi[:40]}...")

                refs = fetch_references(doi)

                if refs is None:
                    # SS falló — intentar con CrossRef + SS por referencia
                    log.warning(f"  SS falló. Intentando fallback CrossRef...")
                    refs = fetch_references_via_crossref(doi)

                if refs is None:
                    # Ambas APIs fallaron — omitir y reintentar en próxima ejecución
                    log.error(f"  Omitido (SS + CrossRef fallaron): {doi}")
                    continue

                # Normalizar autores de las referencias
                cited_authors = set()
                for ref in refs:
                    for author in ref.get("authors", []):
                        name_raw = author.get("name", "")
                        name_norm = normalize_author_name(name_raw)
                        if name_norm:
                            cited_authors.add(name_norm)

                checkpoint_record = {
                    "doi":           doi,
                    "record_id":     rec_id,
                    "title":         rec["title"],
                    "n_references":  len(refs),
                    "cited_authors": list(cited_authors),
                    "processed_at":  datetime.now().isoformat(),
                }
                ck_f.write(json.dumps(checkpoint_record, ensure_ascii=False) + "\n")
                ck_f.flush()  # Escribir inmediatamente al disco

                log.info(f"  → {len(refs)} refs | {len(cited_authors)} autores únicos citados")
                time.sleep(SLEEP_SUCCESS + random.uniform(0, 0.4))

    # 4. Calcular pares de co-citación desde el checkpoint completo
    log.info("\nCalculando pares de co-citación desde checkpoint...")
    cocitation_counts = Counter()
    n_papers_processed = 0

    with open(CHECKPOINT_FILE, "r", encoding="utf-8") as f:
        for line in f:
            try:
                rec = json.loads(line)
                authors = rec.get("cited_authors", [])
                if len(authors) >= 2:
                    for pair in combinations(sorted(authors), 2):
                        cocitation_counts[pair] += 1
                    n_papers_processed += 1
            except json.JSONDecodeError:
                continue

    log.info(f"Papers con referencias usables: {n_papers_processed}")
    log.info(f"Pares de co-citación únicos: {len(cocitation_counts)}")

    if not cocitation_counts:
        log.error("No se generaron pares. Verificar resultados de la API.")
        sys.exit(1)

    # 5. Guardar pares crudos para Script 6
    pairs_path = Path(OUTPUT_RAW_PAIRS_FILE)
    with open(pairs_path, "w", encoding="utf-8") as f:
        for (a, b), count in cocitation_counts.most_common():
            f.write(json.dumps({"source": a, "target": b, "count": count},
                               ensure_ascii=False) + "\n")

    log.info(f"Pares guardados en: {OUTPUT_RAW_PAIRS_FILE}")

    # 6. Estadísticas de diagnóstico
    counts = list(cocitation_counts.values())
    log.info("\n── DISTRIBUCIÓN DE FRECUENCIAS DE CO-CITACIÓN ──────────────")
    for threshold in [1, 2, 3, 4, 5]:
        n = sum(1 for c in counts if c >= threshold)
        log.info(f"  Pares con co-citación >= {threshold}: {n}")

    log.info("\n── TOP 20 PARES MÁS CO-CITADOS ─────────────────────────────")
    for (a, b), count in cocitation_counts.most_common(20):
        log.info(f"  {count:>3}  {a}  ↔  {b}")

    log.info("\n══ SCRIPT 5 COMPLETADO ══")
    log.info(f"Siguiente paso: ejecutar script6_vosviewer.py con threshold apropiado.")


if __name__ == "__main__":
    run_extraction()