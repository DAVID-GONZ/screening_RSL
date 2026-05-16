"""
================================================================================
SCRIPT 6 — GENERACIÓN DE ARCHIVOS VOSVIEWER PARA RED DE CO-CITACIÓN  (v2)
================================================================================
Correcciones respecto a v1:
  [V-B1] FIXED: Network File usa IDs enteros (no nombres), como requiere VOSviewer.
  [V-B2] FIXED: Map File incluye weight<Links> y weight<Total link strength>
         para dimensionar nodos en el mapa.
  [V-B3] FIXED: Lee JSONL (una línea JSON por par) en lugar de JSON array.
  [V-I1] ADDED: Reporte diagnóstico completo antes de generar archivos.

Formato de archivos generados:
  cocitacion_map.txt — Map File de VOSviewer:
    id  label  weight<Links>  weight<Total link strength>
    1   Lederman, N.  8  15
    ...

  cocitacion_network.txt — Network File de VOSviewer:
    from_id  to_id  strength
    1  2  5
    ...

Cómo cargar en VOSviewer:
  1. Abrir VOSviewer
  2. Create > Create a map based on network data
  3. Advanced  →  VOSviewer network file: cocitacion_network.txt
  4. VOSviewer map file: cocitacion_map.txt
  5. OK

Dependencias: pandas

Ejecución:
  python3 script6_vosviewer.py [--threshold N]
  (si no se pasa threshold, usa COCITATION_THRESHOLD del código)
================================================================================
"""

import sys
import json
import logging
import argparse
from pathlib import Path
from collections import defaultdict

import pandas as pd

# ── CONFIGURACIÓN ──────────────────────────────────────────────────────────────

INPUT_RAW_PAIRS    = "code/data/cocitacion_raw_pairs.jsonl"
OUTPUT_MAP_FILE    = "code/data/cocitacion_map.txt"
OUTPUT_NETWORK_FILE= "code/data/cocitacion_network.txt"
OUTPUT_STATS_FILE  = "code/data/cocitacion_stats.txt"

# Umbral por defecto — ajustar según la densidad de la red
# Para corpus pequeños (< 50 papers), empezar con 2
COCITATION_THRESHOLD = 2

# ── LOGGING ────────────────────────────────────────────────────────────────────

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)
log = logging.getLogger("script6")


# ── CARGA DE PARES CRUDOS ─────────────────────────────────────────────────────

def load_raw_pairs(filepath: str) -> list[dict]:
    """
    [V-B3 FIX] Lee cocitacion_raw_pairs.jsonl (una línea JSON por par).
    Formato esperado por línea: {"source": "...", "target": "...", "count": N}
    """
    path = Path(filepath)
    if not path.exists():
        log.error(
            f"Archivo no encontrado: '{filepath}'.\n"
            f"Ejecuta primero script5_extraction.py para generarlo."
        )
        sys.exit(1)

    pairs = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            try:
                pairs.append(json.loads(line))
            except json.JSONDecodeError:
                continue

    log.info(f"Pares cargados desde '{filepath}': {len(pairs)}")
    return pairs


# ── DIAGNÓSTICO DE DISTRIBUCIÓN ───────────────────────────────────────────────

def print_diagnostics(pairs: list[dict]) -> None:
    """
    [V-I1 FIX] Muestra la distribución de frecuencias para elegir el umbral.
    """
    counts = [p["count"] for p in pairs]
    if not counts:
        return

    log.info("\n── DISTRIBUCIÓN DE CO-CITACIÓN ──────────────────────────────")
    log.info(f"  Pares únicos totales : {len(counts)}")
    log.info(f"  Co-citación máxima   : {max(counts)}")
    log.info(f"  Co-citación media    : {sum(counts)/len(counts):.2f}")
    log.info("")
    log.info("  Umbral  │  Pares retenidos  │  % del total")
    log.info("  ────────┼──────────────────┼──────────────")
    for t in range(1, min(max(counts) + 1, 11)):
        n = sum(1 for c in counts if c >= t)
        pct = n / len(counts) * 100
        marker = " ← recomendado" if t == 2 and n > 0 else ""
        log.info(f"     >= {t}  │  {n:>6}            │  {pct:>5.1f}%{marker}")

    log.info("\n── TOP 20 PARES MÁS CO-CITADOS ─────────────────────────────")
    top_pairs = sorted(pairs, key=lambda x: x["count"], reverse=True)[:20]
    for p in top_pairs:
        log.info(f"  {p['count']:>3}  {p['source']}  ↔  {p['target']}")
    log.info("")


# ── GENERACIÓN DE ARCHIVOS VOSVIEWER ─────────────────────────────────────────

def generate_vosviewer_files(pairs: list[dict], threshold: int) -> None:
    """
    [V-B1 + V-B2 FIX] Genera Map File y Network File en formato correcto
    para VOSviewer.

    Map File:
      - id: entero (1-based)
      - label: nombre del autor citado
      - weight<Links>: número de co-autores con quienes comparte co-citación
        (= grado del nodo)
      - weight<Total link strength>: suma de todas las co-citaciones del nodo

    Network File:
      - from_id / to_id: IDs enteros del Map File
      - strength: frecuencia de co-citación del par
    """
    # Filtrar por umbral
    filtered = [p for p in pairs if p["count"] >= threshold]

    if not filtered:
        log.error(
            f"Ningún par supera el umbral >= {threshold}. "
            f"Prueba con un umbral menor."
        )
        return

    log.info(f"Umbral {threshold}: {len(filtered)} pares retenidos "
             f"de {len(pairs)} totales ({len(filtered)/len(pairs)*100:.1f}%)")

    # Construir índice de autores
    all_authors = set()
    for p in filtered:
        all_authors.add(p["source"])
        all_authors.add(p["target"])

    # Asignar IDs enteros
    author_to_id = {author: i + 1 for i, author in enumerate(sorted(all_authors))}

    # Calcular métricas por nodo
    node_links:    defaultdict[str, int]   = defaultdict(int)
    node_strength: defaultdict[str, float] = defaultdict(float)

    for p in filtered:
        s, t, w = p["source"], p["target"], p["count"]
        node_links[s]    += 1
        node_links[t]    += 1
        node_strength[s] += w
        node_strength[t] += w

    # ── Map File ──────────────────────────────────────────────────────────────
    map_rows = []
    for author, aid in sorted(author_to_id.items(), key=lambda x: x[1]):
        map_rows.append({
            "id":                             aid,
            "label":                          author,
            "weight<Links>":                  node_links[author],
            "weight<Total link strength>":    node_strength[author],
        })

    map_df = pd.DataFrame(map_rows)
    map_df.to_csv(OUTPUT_MAP_FILE, sep="\t", index=False)
    log.info(f"Map File guardado: '{OUTPUT_MAP_FILE}' ({len(map_df)} nodos)")

    # ── Network File ──────────────────────────────────────────────────────────
    net_rows = []
    for p in filtered:
        net_rows.append({
            "from_id":  author_to_id[p["source"]],
            "to_id":    author_to_id[p["target"]],
            "strength": p["count"],
        })

    net_df = pd.DataFrame(net_rows)
    net_df.to_csv(OUTPUT_NETWORK_FILE, sep="\t", index=False)
    log.info(f"Network File guardado: '{OUTPUT_NETWORK_FILE}' ({len(net_df)} enlaces)")

    # ── Estadísticas finales ──────────────────────────────────────────────────
    stats_lines = [
        "=" * 60,
        f"RED DE CO-CITACIÓN — threshold >= {threshold}",
        "=" * 60,
        f"Nodos (autores citados) : {len(all_authors)}",
        f"Enlaces                 : {len(filtered)}",
        f"Densidad                : {len(filtered) / (len(all_authors)*(len(all_authors)-1)/2):.4f}",
        "",
        "TOP 15 AUTORES MÁS CO-CITADOS (por fuerza total):",
    ] + [
        f"  {r['label']:<35} links={r['weight<Links>']:>3}  "
        f"fuerza={r['weight<Total link strength>']:>4.0f}"
        for r in sorted(map_rows, key=lambda x: -x["weight<Total link strength>"])[:15]
    ] + [
        "",
        "INSTRUCCIONES PARA VOSVIEWER:",
        "  1. Create > Create a map based on network data",
        "  2. Advanced → VOSviewer network file: " + OUTPUT_NETWORK_FILE,
        "  3. VOSviewer map file: " + OUTPUT_MAP_FILE,
        "  4. OK → el mapa se genera con nodos dimensionados por co-citación",
        "=" * 60,
    ]

    stats_path = Path(OUTPUT_STATS_FILE)
    stats_path.write_text("\n".join(stats_lines), encoding="utf-8")
    log.info(f"Estadísticas guardadas: '{OUTPUT_STATS_FILE}'")
    print("\n" + "\n".join(stats_lines))


# ── PUNTO DE ENTRADA ──────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Genera archivos VOSviewer para red de co-citación"
    )
    parser.add_argument(
        "--threshold", "-t",
        type=int,
        default=COCITATION_THRESHOLD,
        help=f"Umbral mínimo de co-citación (por defecto: {COCITATION_THRESHOLD})"
    )
    args = parser.parse_args()

    log.info("══════════════════════════════════════════════════════")
    log.info("SCRIPT 6 — GENERACIÓN DE ARCHIVOS VOSVIEWER  v2")
    log.info(f"Umbral aplicado: >= {args.threshold}")
    log.info("══════════════════════════════════════════════════════")

    pairs = load_raw_pairs(INPUT_RAW_PAIRS)
    print_diagnostics(pairs)
    generate_vosviewer_files(pairs, args.threshold)

    log.info("\n══ SCRIPT 6 COMPLETADO ══")


if __name__ == "__main__":
    main()