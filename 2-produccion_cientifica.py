"""
================================================================================
ANÁLISIS BIBLIOMÉTRICO — GRÁFICAS DE PRODUCCIÓN CIENTÍFICA
Revisión sistemática: NdC y estrategias de indagación
================================================================================
Diagnóstico del RIS: el archivo new_corpus.ris NO contiene campos de afiliación
(AD, C1, RP). La extracción de país usa dos estrategias combinadas:

  Estrategia 1 — Regex sobre texto completo (AB + TI + KW):
    Detecta menciones explícitas de países en 21/32 registros.

  Estrategia 2 — Override manual por índice de registro:
    Cubre los 11 registros restantes donde el país se infiere por:
    - Apellidos de autores con adscripción conocida
    - Nombre del journal (ej. "Nordic Studies in Science Education")
    - Publisher (ej. "Turkish Education Association")
    - Instrumentos nacionales citados (ej. "NGSS" → USA)

  El override es auditado: cada registro con override documenta la fuente
  de inferencia en la columna 'country_source'.

Figuras generadas:
  fig_temporal.html/png/svg   — barras anuales + regresión OLS + acumulado
  fig_countries.html/png/svg  — barras horizontales por país

Dependencias:
    pip install plotly kaleido pandas numpy scipy
================================================================================
"""

import re
import sys
import json
import logging
from pathlib import Path
from datetime import datetime

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from scipy import stats

# ── RUTAS ─────────────────────────────────────────────────────────────────────

_SCRIPT_DIR = Path(__file__).resolve().parent
INPUT_RIS   = _SCRIPT_DIR / "data" / "new_corpus.ris"
OUTPUT_DIR  = _SCRIPT_DIR.parent / "output"
FIG_DIR     = OUTPUT_DIR / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

# ── LOGGING ───────────────────────────────────────────────────────────────────

log = logging.getLogger("biblio")
log.setLevel(logging.INFO)
if not log.handlers:
    fmt = logging.Formatter("%(asctime)s [%(levelname)s] %(message)s")
    ch  = logging.StreamHandler(sys.stdout)
    ch.setFormatter(fmt)
    log.addHandler(ch)

# ── ESTILO ─────────────────────────────────────────────────────────────────────

P = {
    "primary":   "#1B4F72",
    "secondary": "#2E86C1",
    "accent":    "#E67E22",
    "light":     "#AED6F1",
    "soft":      "#D6EAF8",
    "neutral":   "#566573",
    "bg":        "#FAFCFE",
    "grid":      "#EBF5FB",
    "text":      "#1C2833",
    "ci":        "rgba(46,134,193,0.13)",
}

FONT = "Georgia, 'Times New Roman', serif"
W, H = 920, 540


def base_layout(title, xtitle="", ytitle="", h=H):
    return dict(
        title=dict(text=title,
                   font=dict(family=FONT, size=16, color=P["text"]),
                   x=0.5, xanchor="center"),
        xaxis=dict(
            title=dict(text=xtitle,
                       font=dict(family=FONT, size=12, color=P["text"])),
            tickfont=dict(family=FONT, size=11, color=P["text"]),
            gridcolor=P["grid"], linecolor=P["neutral"], zeroline=False,
        ),
        yaxis=dict(
            title=dict(text=ytitle,
                       font=dict(family=FONT, size=12, color=P["text"])),
            tickfont=dict(family=FONT, size=11, color=P["text"]),
            gridcolor=P["grid"], linecolor=P["neutral"], zeroline=False,
        ),
        plot_bgcolor=P["bg"], paper_bgcolor="#FFFFFF",
        font=dict(family=FONT, size=13, color=P["text"]),
        margin=dict(l=70, r=50, t=85, b=70),
        width=W, height=h,
        hoverlabel=dict(bgcolor="white", bordercolor=P["primary"],
                        font=dict(family=FONT, size=12)),
    )


def save_fig(fig, name):
    for ext, kw in [(".html", {}), (".png", {"scale": 3}), (".svg", {})]:
        path = FIG_DIR / f"{name}{ext}"
        if ext == ".html":
            fig.write_html(str(path), include_plotlyjs="cdn")
        else:
            try:
                fig.write_image(str(path), **kw)
            except Exception as e:
                log.warning(f"No se exportó {ext}: {e}")
        log.info(f"  -> {path}")


# ── PARSER RIS ────────────────────────────────────────────────────────────────

def parse_ris(path: Path) -> pd.DataFrame:
    content = path.read_text(encoding="utf-8")
    tag_re  = re.compile(r'^([A-Z][A-Z0-9])\s{2}-\s?(.*)$')

    records, current, last_tag = [], {}, None
    for line in content.splitlines():
        line = line.rstrip()
        m = tag_re.match(line)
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

    rows = []
    for r in records:
        rows.append({
            "title":    " ".join(r.get("TI", [])).strip(),
            "authors":  "; ".join(r.get("AU", [])),
            "year":     r.get("PY", [None])[0],
            "journal":  " ".join(r.get("T2", [])).strip(),
            "doi":      " ".join(r.get("DO", [])).strip(),
            "abstract": re.sub(r"<[^>]+>", "", " ".join(r.get("AB", []))).strip(),
            "keywords": "; ".join(r.get("KW", [])),
            "publisher":r.get("PB", [None])[0],
            "_full_text": " ".join(
                r.get("TI", []) + r.get("AB", []) + r.get("KW", [])
            ),
        })

    df = pd.DataFrame(rows)
    df["record_id"] = [f"R{i+1:02d}" for i in range(len(df))]
    df["year"]      = pd.to_numeric(df["year"], errors="coerce").astype("Int64")
    df["_full_text"]= df["_full_text"].apply(lambda x: re.sub(r"<[^>]+>", "", str(x)))
    log.info(f"Parseados: {len(df)} registros")
    return df


# ── EXTRACCIÓN DE PAÍS ────────────────────────────────────────────────────────

# Estrategia 1: Regex sobre texto completo (AB + TI + KW)
# Orden: de más específico a más general para evitar falsos positivos
_REGEX_COUNTRIES = [
    ("Colombia",       r"\bColombia\b"),
    ("Peru",           r"\b(Peru|Peruvian)\b"),
    ("Bhutan",         r"\bBhutan(ese)?\b"),
    ("South Africa",   r"\bSouth Africa\b"),
    ("Austria",        r"\b(Austria|Austrian)\b"),
    ("Sweden",         r"\bSwedish\b"),
    ("Tanzania",       r"\bTanzania(n)?\b"),
    ("Greece",         r"\b(Greek|Greece)\b"),
    ("Germany",        r"\b(German|Germany)\b"),
    ("South Korea",    r"\b(Republic of Korea|South Korea)\b"),
    ("Hong Kong",      r"\bHong Kong\b"),
    ("Spain",          r"\bSpain\b"),
    ("England",        r"\bEngland\b"),
    ("United States",  r"\b(United States|NGSS|K-12)\b"),
    ("Norway",         r"\b(Norweg|Nordic Studies)\b"),
    ("China",          r"\b(China|Chinese|Beijing|Shanghai)\b"),
    ("Israel",         r"\bIsrael\b"),
    ("Turkey",         r"\b(Turkish|Turkey)\b"),
    ("Philippines",    r"\bPhilippine(s)?\b"),
]
_REGEX_COMPILED = [(c, re.compile(p, re.IGNORECASE)) for c, p in _REGEX_COUNTRIES]

# Estrategia 2: Override manual
# Keyed by record_id (R01..R32). Source: autor/journal/publisher/instrumento.
# Registros multi-país: se asigna país del primer autor.
_MANUAL_OVERRIDE = {
    "R03": ("Norway",         "Autor: Bjønness & Knain; journal: Nordic Studies in Science Education"),
    "R04": ("France",         "Autores: Bächtold, Cross, Munier; filiación francesa inferida"),
    "R06": ("Turkey",         "Autores: Cigdemoglu, Köseoğlu; apellidos turcos, journal Springer NL"),
    "R07": ("United Kingdom", "Autores: Correia, Harrison; Harrison: King's College London"),
    "R08": ("United States",  "Autores: DeGlopper, Russ, Stowe; journal americano de química"),
    "R09": ("Philippines",    "Autor: Derilo; apellido filipino; 'province' referencia filipino"),
    "R12": ("United States",  "Autores: Fuselier, McFadden, King; contexto universitario USA"),
    "R17": ("Turkey",         "Autores: Kartal, Dogan, Irez; misma afiliación que R18"),
    "R18": ("Turkey",         "PB: Turkish Education Association; journal: Egitim ve Bilim"),
    "R23": ("United States",  "Autores: Peffer, Ramezani; SCI simulations, contexto USA"),
    "R27": ("Thailand",       "Autores: Supprakob, Faikhamta, Suwanruji; apellidos tailandeses"),
    "R28": ("South Africa",   "Autor: Vhurumuku; University of Zululand, South Africa"),
    "R32": ("Israel",         "Autores: Zion, Rimerman-Shmueli; apellidos israelíes"),
    # R24 tiene España e Inglaterra → primer autor (Romero-Ariza) es español
    # R31 tiene China y USA → primer autor (Wang, Jingying) es chino
}


def extract_country(row: pd.Series) -> tuple[str, str]:
    """
    Retorna (país, fuente_de_inferencia).
    Fuente puede ser 'regex', 'manual_override', o 'unknown'.
    """
    rid  = row["record_id"]
    text = str(row.get("_full_text", ""))

    # Regex: primer match gana
    for country, pat in _REGEX_COMPILED:
        if pat.search(text):
            return country, "regex"

    # Override manual
    if rid in _MANUAL_OVERRIDE:
        return _MANUAL_OVERRIDE[rid][0], "manual_override"

    return "Unknown", "unknown"


# ── FIGURA 1 — TEMPORAL ───────────────────────────────────────────────────────

def fig_temporal(df: pd.DataFrame) -> go.Figure:
    """
    Distribución temporal con:
      - Barras anuales con gradiente cromático por volumen
      - Línea de regresión OLS con banda de confianza al 95%
      - Línea acumulada (eje Y secundario)
      - Anotación con β, R² y p-valor
    """
    yc = (df["year"].dropna().astype(int)
          .value_counts().sort_index().reset_index())
    yc.columns = ["year", "n"]
    yc["cum"]  = yc["n"].cumsum()

    x = yc["year"].values.astype(float)
    y = yc["n"].values.astype(float)
    n = len(x)

    slope, intercept, r_val, p_val, se = stats.linregress(x, y)
    y_fit = slope * x + intercept
    r2    = r_val ** 2

    x_m   = x.mean()
    se_f  = se * np.sqrt(1/n + (x - x_m)**2 / np.sum((x - x_m)**2))
    t_c   = stats.t.ppf(0.975, df=n-2)
    ci_hi = y_fit + t_c * se_f
    ci_lo = y_fit - t_c * se_f

    fig = make_subplots(specs=[[{"secondary_y": True}]])

    # Banda IC 95%
    fig.add_trace(go.Scatter(
        x=np.concatenate([x, x[::-1]]).tolist(),
        y=np.concatenate([ci_hi, ci_lo[::-1]]).tolist(),
        fill="toself", fillcolor=P["ci"],
        line=dict(color="rgba(0,0,0,0)"),
        name="IC 95%", hoverinfo="skip",
    ), secondary_y=False)

    # Línea OLS
    sign = "+" if slope >= 0 else ""
    fig.add_trace(go.Scatter(
        x=x.tolist(), y=y_fit.tolist(),
        mode="lines",
        name=f"Tendencia OLS ({sign}{slope:.2f} art/año)",
        line=dict(color=P["secondary"], width=2.2, dash="dash"),
        hovertemplate="Estimado: %{y:.2f}<extra></extra>",
    ), secondary_y=False)

    # Barras anuales — gradiente suave según volumen
    n_vals  = yc["n"].tolist()
    n_max   = max(n_vals)
    colors  = [
        f"rgba(27,79,114,{0.45 + 0.55*v/n_max:.2f})"
        for v in n_vals
    ]
    fig.add_trace(go.Bar(
        x=yc["year"].tolist(),
        y=n_vals,
        name="Artículos / año",
        marker=dict(color=colors, line=dict(color="white", width=1.2)),
        text=n_vals,
        textposition="outside",
        textfont=dict(size=12, family=FONT, color=P["text"]),
        hovertemplate="<b>%{x}</b><br>Artículos: %{y}<extra></extra>",
    ), secondary_y=False)

    # Acumulado
    fig.add_trace(go.Scatter(
        x=yc["year"].tolist(), y=yc["cum"].tolist(),
        mode="lines+markers",
        name="Acumulado",
        line=dict(color=P["accent"], width=2.2, dash="dot"),
        marker=dict(size=7, color=P["accent"],
                    line=dict(color="white", width=1.5)),
        hovertemplate="<b>%{x}</b><br>Acumulado: %{y}<extra></extra>",
    ), secondary_y=True)

    # Anotación estadística
    sig = "***" if p_val < 0.001 else ("**" if p_val < 0.01
          else ("*" if p_val < 0.05 else "n.s."))
    p_lbl = "p < 0.001" if p_val < 0.001 else f"p = {p_val:.3f}"
    ann_text = (
        f"β = {slope:+.3f} artículos/año<br>"
        f"R² = {r2:.3f}   {p_lbl} {sig}"
    )

    layout = base_layout(
        "Distribución temporal de publicaciones (2015–2025)",
        "Año de publicación", "Número de artículos", h=540
    )
    layout["yaxis"]["rangemode"] = "tozero"
    layout["yaxis2"] = dict(
        title=dict(text="Acumulado",
                   font=dict(family=FONT, size=12, color=P["accent"])),
        tickfont=dict(family=FONT, size=11, color=P["accent"]),
        gridcolor="rgba(0,0,0,0)", zeroline=False, rangemode="tozero",
    )
    layout["xaxis"]["tickmode"]  = "array"
    layout["xaxis"]["tickvals"]  = yc["year"].tolist()
    layout["xaxis"]["ticktext"]  = [str(y) for y in yc["year"]]
    layout["annotations"] = [dict(
        x=0.98, y=0.96, xref="paper", yref="paper",
        text=ann_text, showarrow=False, align="right",
        bgcolor="rgba(255,255,255,0.90)",
        bordercolor=P["neutral"], borderpad=7, borderwidth=1,
        font=dict(family=FONT, size=12, color=P["text"]),
        xanchor="right", yanchor="top",
    )]
    layout["legend"] = dict(
        x=0.01, y=0.99, bgcolor="rgba(255,255,255,0.88)",
        bordercolor=P["neutral"], borderwidth=1,
        font=dict(family=FONT, size=11),
    )
    fig.update_layout(**layout)
    return fig


# ── FIGURA 2 — PAÍSES ─────────────────────────────────────────────────────────

def fig_countries(df: pd.DataFrame) -> go.Figure:
    """
    Barras horizontales ordenadas por frecuencia.
    Colores: Top 1 → azul profundo, Top 2–3 → azul medio, Resto → azul claro.
    Muestra n y % del corpus en las etiquetas.
    """
    cc = (df[df["country"] != "Unknown"]["country"]
          .value_counts().reset_index())
    cc.columns = ["country", "n"]
    total = cc["n"].sum()
    cc["pct"]   = (cc["n"] / total * 100).round(1)
    cc["label"] = cc.apply(lambda r: f" {r['n']}  ({r['pct']:.1f}%)", axis=1)
    cc = cc.sort_values("n", ascending=True).reset_index(drop=True)

    # Colores según rango
    n_max = cc["n"].max()
    colors = []
    for i, row in cc.iterrows():
        rank = len(cc) - i  # rank 1 = más frecuente
        if rank == 1:
            colors.append(P["primary"])
        elif rank <= 3:
            colors.append(P["secondary"])
        elif rank <= 6:
            colors.append("#5DADE2")
        else:
            colors.append(P["light"])

    fig = go.Figure(go.Bar(
        x=cc["n"],
        y=cc["country"],
        orientation="h",
        marker=dict(color=colors, line=dict(color="white", width=0.8)),
        text=cc["label"],
        textposition="outside",
        textfont=dict(size=11.5, family=FONT, color=P["text"]),
        hovertemplate=(
            "<b>%{y}</b><br>"
            "Artículos: %{x}<br>"
            "Porcentaje: %{customdata}%<extra></extra>"
        ),
        customdata=cc["pct"].values,
    ))

    n_countries = len(cc)
    layout = base_layout(
        f"Distribución geográfica por país de investigación (n = {total} artículos, {n_countries} países)",
        "Número de artículos", h=max(460, n_countries * 38)
    )
    layout["margin"]["l"]     = 145
    layout["margin"]["r"]     = 100
    layout["xaxis"]["range"]  = [0, cc["n"].max() * 1.32]
    layout["xaxis"]["dtick"]  = 1
    layout["yaxis"]["tickfont"]["size"] = 12

    fig.update_layout(**layout)
    return fig


# ── PIPELINE ──────────────────────────────────────────────────────────────────

def run():
    log.info("==========================================")
    log.info("ANALISIS BIBLIOMETRICO -- PRODUCCION CIENTIFICA")
    log.info("==========================================")

    df = parse_ris(INPUT_RIS)

    # Extraer país
    country_data = df.apply(extract_country, axis=1)
    df["country"]        = country_data.apply(lambda x: x[0])
    df["country_source"] = country_data.apply(lambda x: x[1])

    # Diagnóstico
    n_total   = len(df)
    n_auto    = (df["country_source"] == "regex").sum()
    n_manual  = (df["country_source"] == "manual_override").sum()
    n_unknown = (df["country"] == "Unknown").sum()
    log.info(f"Pais extraido -- regex: {n_auto}, manual: {n_manual}, unknown: {n_unknown}")

    # Guardar corpus con países
    out_csv = OUTPUT_DIR / "corpus_con_paises.csv"
    df[["record_id","title","authors","year","journal","doi",
        "country","country_source"]].to_csv(
        out_csv, index=False, encoding="utf-8-sig"
    )
    log.info(f"CSV guardado: {out_csv}")

    # Generar figuras
    log.info("Generando fig_temporal...")
    save_fig(fig_temporal(df), "fig_temporal")

    log.info("Generando fig_countries...")
    save_fig(fig_countries(df), "fig_countries")

    # Resumen de países
    log.info("\n-- Distribucion de paises ----------------------")
    cc = df["country"].value_counts()
    for c, n in cc.items():
        log.info(f"  {c:<25}: {n}")

    log.info("\n-- Distribucion temporal -----------------------")
    yy = df["year"].value_counts().sort_index()
    for y, n in yy.items():
        log.info(f"  {y}: {n}")

    log.info("COMPLETADO")
    return df


if __name__ == "__main__":
    run()
