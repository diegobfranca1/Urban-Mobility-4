"""
GoIA / SAD-OD + PlanMob v1.1 — Plataforma Multi-Cidade de Mobilidade Urbana
Identidade Visual Oficial GoIA: Deep Navy (#091D42) & Gold/Orange (#F09510)

Esteira Completa (6 Abas Principais + 2 Abas Técnicas Ocultas por Padrão):
  1. Base & Zoneamento: Base oficial IBGE Censo 2022 dos 184 municípios do Ceará (Bairros N102
     + Polígonos oficiais + Distritos N10 + Setores Urbanos CD2022), Frota real SENATRAN 2024
     (IBGE Pesquisa 22), Perfil Institucional IBGE MUNIC (Pesquisa 1), busca rápida de planos
     municipais, upload opcional de PDDU/PlanMob e APIs Google (Places + Routes).
  2. Mapa de Fluxos: Plotly 6 MapLibre (Scattermap) com polígonos oficiais IBGE e Geral + 4 Modos.
  3. Decomposição & Modal: Base IBGE vs. Polos POIs + Divisão Modal calculada por cidade + Curva por distância.
  4. Matriz O/D & Exportação: Geral + Auto + Moto + TP + Ativo, Heatmap, Top Corredores e Validação PDDU.
  5. Plano de Mobilidade (5 Sub-módulos): Diagnóstico, Prognóstico 5/10/20a, Proposições (8 Eixos),
     Análise Custo-Benefício (VPL, TIR, B/C, Payback Social) e Minuta Final + Projeto de Lei PNMU.
  6. Metodologia Geral: Documentação técnica replicável e benchmarks Fortaleza/Barbalha.
  + Salvar / Carregar Projeto completo (.goia.json) sem custo de servidor.
"""

from __future__ import annotations

import json
from typing import Any, Dict, List, Optional
from urllib.parse import quote_plus

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from fontes_geoespaciais import (
    carregar_catalogo_ceara,
    carregar_projeto_goia,
    carregar_zoneamento_oficial_ibge,
    estimar_divisao_modal_cidade,
    gerar_poligonos_voronoi_ibge,
    serializar_projeto_goia,
)
from gerador_planmob import (
    PerfilMunicipioPlanMob,
    avaliar_corredores_plano_anterior,
    calcular_acb_planmob,
    diagnosticar_od_para_planmob,
    exportar_minuta_html_a4,
    exportar_minuta_markdown,
    gerar_eixos_e_orcamento_planmob,
    gerar_minuta_projeto_lei,
    gerar_prognostico_planmob,
)
from google_apis import (
    PESOS_POIS_PADRAO,
    GoogleMapsClient,
    aplicar_pesos_pois,
    resolver_api_key,
)
from ibge_api import (
    consultar_frota_senatran_ibge,
    consultar_munic_ibge,
    consultar_municipio_ibge,
    extrair_texto_plano_setorial,
)
from modelo_sad_od import (
    CIRCUIDADE_REF,
    GAMMA_PILOTO_REF,
    INDICADORES_OFICIAIS_BARBALHA_2026,
    TAXA_BASAL_REF,
    avaliar_corredores_pddu_barbalha,
    calcular_curva_concentracao,
    calcular_divisao_modal_4_modos,
    carregar_bairros_fortaleza,
    carregar_dados_vivo,
    carregar_geojson_zonas_vivo,
    carregar_od_pasfor_bairros,
    carregar_template_juazeiro_do_norte,
    carregar_zonas_barbalha,
    selecionar_bairros_escopo,
    simular_nova_cidade,
    simular_od_fortaleza,
)

# ==========================================
# PALETA OFICIAL GOIA
# ==========================================
GOIA_NAVY = "#091D42"
GOIA_NAVY_LIGHT = "#143266"
GOIA_GOLD = "#F09510"
GOIA_TEAL = "#0E7C7B"
GOIA_SLATE = "#4A5B78"
GOIA_BG = "#F7F9FC"
GOIA_BORDER = "#DCE3EE"

MODO_CORES = {
    "Geral": GOIA_GOLD,
    "Transporte Ativo (A Pé)": "#10B981",
    "Moto": GOIA_GOLD,
    "Auto": "#2563EB",
    "Transporte Público": "#7C3AED",
}

DESTAQUES_CE_CODS = [
    "2301901",  # Barbalha
    "2304400",  # Fortaleza
    "2307304",  # Juazeiro do Norte
    "2304202",  # Crato
    "2312908",  # Sobral
    "2307650",  # Maracanaú
    "2303709",  # Caucaia
    "2305506",  # Iguatu
    "2311306",  # Quixadá
]

# ==========================================
# CONFIGURAÇÃO DA PÁGINA E CSS GOIA
# ==========================================
st.set_page_config(
    page_title="GoIA | SAD-OD & PlanMob v1.1 — Ceará",
    page_icon="🧭",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    f"""
    <style>
    .stApp {{ background-color: {GOIA_BG}; }}
    section[data-testid="stSidebar"] {{ background-color: {GOIA_NAVY}; color: #FFFFFF; }}
    section[data-testid="stSidebar"] h1,
    section[data-testid="stSidebar"] h2,
    section[data-testid="stSidebar"] h3,
    section[data-testid="stSidebar"] label,
    section[data-testid="stSidebar"] p,
    section[data-testid="stSidebar"] .stCaption {{ color: #F0F4FA !important; }}
    section[data-testid="stSidebar"] .stMarkdown hr {{ border-color: rgba(255, 255, 255, 0.16); }}
    .goia-hero {{
        background: linear-gradient(110deg, {GOIA_NAVY} 0%, {GOIA_NAVY_LIGHT} 72%, #1C4280 100%);
        border-bottom: 4px solid {GOIA_GOLD};
        border-radius: 12px;
        padding: 1.20rem 1.60rem;
        margin-bottom: 1.00rem;
        color: #FFFFFF;
        box-shadow: 0 6px 20px rgba(9, 29, 66, 0.14);
    }}
    .goia-badge {{
        display: inline-block;
        background-color: {GOIA_GOLD};
        color: {GOIA_NAVY};
        font-weight: 700;
        font-size: 0.72rem;
        letter-spacing: 0.08em;
        text-transform: uppercase;
        padding: 0.22rem 0.65rem;
        border-radius: 999px;
        margin-bottom: 0.45rem;
    }}
    .goia-hero h1 {{ margin: 0; font-size: 1.65rem; font-weight: 800; color: #FFFFFF; line-height: 1.2; }}
    .goia-hero p {{ margin: 0.38rem 0 0 0; font-size: 0.91rem; color: #D7E2F2; }}
    div[data-testid="stMetric"] {{
        background-color: #FFFFFF;
        border: 1px solid {GOIA_BORDER};
        border-left: 4px solid {GOIA_GOLD};
        border-radius: 10px;
        padding: 0.78rem 0.92rem;
        box-shadow: 0 2px 8px rgba(9, 29, 66, 0.04);
    }}
    div[data-testid="stMetricLabel"] p {{ color: {GOIA_SLATE} !important; font-weight: 600 !important; font-size: 0.79rem !important; }}
    div[data-testid="stMetricValue"] {{ color: {GOIA_NAVY} !important; font-weight: 800 !important; }}
    .stTabs [data-baseweb="tab-list"] {{
        gap: 6px; background-color: #FFFFFF; padding: 6px; border-radius: 10px; border: 1px solid {GOIA_BORDER};
    }}
    .stTabs [data-baseweb="tab"] {{ border-radius: 7px; padding: 0.48rem 0.90rem; font-weight: 600; color: {GOIA_SLATE}; }}
    .stTabs [aria-selected="true"] {{ background-color: {GOIA_NAVY} !important; color: #FFFFFF !important; }}
    .goia-callout {{
        background-color: #FFFFFF; border: 1px solid {GOIA_BORDER}; border-left: 4px solid {GOIA_NAVY};
        border-radius: 8px; padding: 0.85rem 1.05rem; margin: 0.5rem 0 0.9rem 0;
        font-size: 0.90rem; color: #1E293B;
    }}
    </style>
    """,
    unsafe_allow_html=True,
)


# ==========================================
# UTILITÁRIOS DE FORMATAÇÃO E CACHE
# ==========================================
def fmt_int(val: float) -> str:
    return f"{int(round(float(val))):,}".replace(",", ".")


def fmt_dec(val: float, casas: int = 2) -> str:
    return f"{float(val):,.{casas}f}".replace(",", "X").replace(".", ",").replace("X", ".")


def fmt_brl(val: float) -> str:
    return "R$ " + fmt_dec(val, 2)


@st.cache_data(show_spinner=False)
def get_bases_estaticas():
    df_ce = carregar_catalogo_ceara()
    df_b_fort = carregar_bairros_fortaleza()
    df_od_fort = carregar_od_pasfor_bairros()
    vivo = carregar_dados_vivo()
    geo_vivo = carregar_geojson_zonas_vivo()
    return df_ce, df_b_fort, df_od_fort, vivo, geo_vivo


def get_google_key() -> str:
    chave_secret = ""
    try:
        chave_secret = str(st.secrets.get("GOOGLE_MAPS_API_KEY", "")).strip()
    except Exception:
        chave_secret = ""
    return resolver_api_key(st.session_state.get("google_api_key_manual", "") or chave_secret)


# Armazenamento de projetos por código IBGE na sessão (permite alternar entre cidades sem perder edições!)
if "projetos_cidades" not in st.session_state:
    st.session_state["projetos_cidades"] = {}
if "google_api_key_manual" not in st.session_state:
    st.session_state["google_api_key_manual"] = ""
if "cidade_forcada_cod" not in st.session_state:
    st.session_state["cidade_forcada_cod"] = None


def get_proj(cod_ibge: str) -> Dict[str, Any]:
    store = st.session_state["projetos_cidades"]
    if cod_ibge not in store:
        store[cod_ibge] = {
            "dados_ibge": None,
            "df_zonas_custom": None,
            "geojson_zonas": None,
            "osm_msg": "",
            "tipo_base_zonas": "",
            "incluir_rurais": True,
            "max_zonas_ibge": 45,
            "frota_live": None,
            "munic_live": None,
            "matriz_routes_dist": None,
            "score_pois_google": None,
            "planos_docs": [],
            "diretrizes_txt": "",
            "df_corredores_pddu": pd.DataFrame(columns=["referencia", "corredor", "zona_a", "zona_b"]),
            "frota_override": None,
            "motos_override": None,
        }
    return store[cod_ibge]


# ==========================================
# MAPA UNIVERSAL COMPATÍVEL COM PLOTLY 6 (MAPLIBRE) E PLOTLY 5
# ==========================================
def build_mapa_fluxos_universal(
    df_zonas: pd.DataFrame,
    df_pares: pd.DataFrame,
    col_fluxo: str = "viagens_exibir",
    zona_foco: Optional[str] = None,
    top_n_fluxos: int = 40,
    cor_linha: str = GOIA_GOLD,
    geojson_overlay: Optional[Dict[str, Any]] = None,
    mostrar_poligono: bool = True,
    altura: int = 580,
) -> go.Figure:
    fig = go.Figure()
    use_maplibre = hasattr(go, "Scattermap")
    TraceMap = go.Scattermap if use_maplibre else go.Scattermapbox
    map_layout_key = "map" if use_maplibre else "mapbox"

    # Camada opcional de polígonos (Voronoi ZTs / Limite IBGE / Zonas Vivo)
    if mostrar_poligono and geojson_overlay and geojson_overlay.get("features"):
        lim_lats: List[Optional[float]] = []
        lim_lons: List[Optional[float]] = []
        zt_lats: List[Optional[float]] = []
        zt_lons: List[Optional[float]] = []

        for feat in geojson_overlay["features"]:
            geom = feat.get("geometry") or {}
            props = feat.get("properties") or {}
            gtype = geom.get("type")
            coords = geom.get("coordinates") or []
            aneis = coords if gtype == "Polygon" else [r for p in coords for r in p]
            is_zt = props.get("camada") in ("zt_voronoi", "bairro_ibge_2022")
            tgt_lat, tgt_lon = (zt_lats, zt_lons) if is_zt else (lim_lats, lim_lons)
            for anel in aneis:
                for pt in anel:
                    tgt_lon.append(pt[0])
                    tgt_lat.append(pt[1])
                tgt_lon.append(None)
                tgt_lat.append(None)

        if lim_lats:
            fig.add_trace(
                TraceMap(
                    lat=lim_lats,
                    lon=lim_lons,
                    mode="lines",
                    line=dict(width=2.0, color="rgba(9, 29, 66, 0.72)"),
                    hoverinfo="skip",
                    name="Limites Distritais / Municipal (IBGE)",
                )
            )
        if zt_lats:
            fig.add_trace(
                TraceMap(
                    lat=zt_lats,
                    lon=zt_lons,
                    mode="lines",
                    line=dict(width=1.25, color="rgba(14, 124, 123, 0.62)"),
                    hoverinfo="skip",
                    name="Polígonos Bairros / ZTs (IBGE)",
                )
            )

    pares = df_pares.copy()
    if zona_foco and zona_foco != "Todas as zonas":
        pares = pares[(pares["origem"] == zona_foco) | (pares["destino"] == zona_foco)]
    pares = pares[pares[col_fluxo] > 0].sort_values(col_fluxo, ascending=False).head(top_n_fluxos)

    max_v = float(pares[col_fluxo].max()) if not pares.empty else 1.0
    for idx_row, row in enumerate(pares.itertuples(index=False)):
        v = float(getattr(row, col_fluxo))
        norm = v / max(max_v, 1.0)
        largura = 1.4 + (norm ** 0.85) * 7.2
        fig.add_trace(
            TraceMap(
                lat=[row.lat_o, row.lat_d],
                lon=[row.lon_o, row.lon_d],
                mode="lines",
                line=dict(width=largura, color=cor_linha),
                opacity=0.36 + norm * 0.56,
                hoverinfo="text",
                text=(
                    f"<b>{row.origem} → {row.destino}</b><br>"
                    f"Viagens/dia: <b>{fmt_int(v)}</b><br>"
                    f"Distância viária: {fmt_dec(row.distancia_km, 1)} km"
                ),
                name="Corredores O/D",
                showlegend=(idx_row == 0),
            )
        )

    atr_max = max(float(df_zonas["atracao_sintetica_total"].max()), 1.0)
    tamanhos = 10.0 + np.sqrt(df_zonas["atracao_sintetica_total"].clip(lower=0) / atr_max) * 23.0
    hover_txt = [
        (
            f"<b>{r.zona}</b> ({r.grupo})<br>"
            f"População: <b>{fmt_int(r.populacao)}</b> hab.<br>"
            f"Atração Total: <b>{fmt_int(r.atracao_sintetica_total)}</b> viag/dia<br>"
            f"Share POI: <b>{fmt_dec(r.share_poi_pct, 1)}%</b>"
        )
        for r in df_zonas.itertuples(index=False)
    ]

    fig.add_trace(
        TraceMap(
            lat=df_zonas["lat"],
            lon=df_zonas["lon"],
            mode="markers+text" if len(df_zonas) <= 26 else "markers",
            text=df_zonas["zona"].str.replace(r"^ZT-\d+\s+", "", regex=True).str.slice(0, 18),
            textposition="top center",
            textfont=dict(size=10, color=GOIA_NAVY),
            marker=dict(
                size=tamanhos,
                color=df_zonas["share_poi_pct"],
                colorscale=[[0.0, "#1E40AF"], [0.5, GOIA_TEAL], [1.0, GOIA_GOLD]],
                cmin=0,
                cmax=max(45.0, float(df_zonas["share_poi_pct"].max())),
                opacity=0.90,
                colorbar=dict(title="Share POI (%)", thickness=13, len=0.65),
            ),
            hoverinfo="text",
            hovertext=hover_txt,
            name="Zonas / Bairros",
        )
    )

    dz_zoom = df_zonas
    if "situacao" in df_zonas.columns and (df_zonas["situacao"].astype(str) != "Externa").any():
        dz_zoom = df_zonas[df_zonas["situacao"].astype(str) != "Externa"]
    lat_span = max(float(dz_zoom["lat"].max() - dz_zoom["lat"].min()), 0.01)
    lon_span = max(float(dz_zoom["lon"].max() - dz_zoom["lon"].min()), 0.01)
    span = max(lat_span, lon_span)
    zoom = 12.2 if span < 0.09 else (11.1 if span < 0.22 else (9.8 if span < 0.55 else 8.8))

    fig.update_layout(
        **{
            map_layout_key: dict(
                style="carto-positron",
                center=dict(lat=float(dz_zoom["lat"].mean()), lon=float(dz_zoom["lon"].mean())),
                zoom=zoom,
            )
        },
        margin=dict(l=0, r=0, t=10, b=0),
        height=altura,
        legend=dict(orientation="h", yanchor="bottom", y=0.01, xanchor="left", x=0.01, bgcolor="rgba(255,255,255,0.85)"),
    )
    return fig


def montar_pares_de_matriz(
    matriz: pd.DataFrame,
    matriz_dist: pd.DataFrame,
    df_zonas: pd.DataFrame,
) -> pd.DataFrame:
    nomes = list(matriz.index)
    coord = df_zonas.set_index("zona")[["lat", "lon"]].to_dict("index")
    arr = matriz.to_numpy(dtype=float)
    d_arr = matriz_dist.reindex(index=nomes, columns=nomes).fillna(2.5).to_numpy(dtype=float)
    n = len(nomes)
    mask = (~np.eye(n, dtype=bool)) & (arr > 0)
    ii, jj = np.where(mask)
    rows = []
    for i, j in zip(ii, jj):
        o, d = nomes[i], nomes[j]
        if o not in coord or d not in coord:
            continue
        rows.append(
            {
                "origem": o,
                "destino": d,
                "lat_o": coord[o]["lat"],
                "lon_o": coord[o]["lon"],
                "lat_d": coord[d]["lat"],
                "lon_d": coord[d]["lon"],
                "distancia_km": round(float(d_arr[i, j]), 2),
                "viagens_exibir": int(round(arr[i, j])),
            }
        )
    if not rows:
        return pd.DataFrame(columns=["origem", "destino", "lat_o", "lon_o", "lat_d", "lon_d", "distancia_km", "viagens_exibir"])
    return pd.DataFrame(rows).sort_values("viagens_exibir", ascending=False).reset_index(drop=True)


# ==========================================
# CARREGAMENTO DAS BASES ESTÁTICAS
# ==========================================
df_ce_184, df_bairros_fort, df_od_pasfor_fort, dados_vivo, geojson_vivo = get_bases_estaticas()

# Monta lista ordenada com os principais polos do Ceará no topo + todos os 184 municípios
dest_rows = [df_ce_184[df_ce_184["cod_ibge"] == c].iloc[0] for c in DESTAQUES_CE_CODS if (df_ce_184["cod_ibge"] == c).any()]
outros_rows = [r for _, r in df_ce_184[~df_ce_184["cod_ibge"].isin(DESTAQUES_CE_CODS)].sort_values("municipio").iterrows()]
opcoes_cidades: List[str] = []
mapa_label_para_cod: Dict[str, str] = {}
for r in dest_rows:
    tag = " ★" if r["cod_ibge"] in ("2301901", "2304400", "2307304") else ""
    lbl = f"{r['municipio']} — CE ({fmt_int(r['pop_censo_2022'])} hab.){tag}"
    opcoes_cidades.append(lbl)
    mapa_label_para_cod[lbl] = str(r["cod_ibge"])
for r in outros_rows:
    lbl = f"{r['municipio']} — CE ({fmt_int(r['pop_censo_2022'])} hab.)"
    opcoes_cidades.append(lbl)
    mapa_label_para_cod[lbl] = str(r["cod_ibge"])


# ==========================================
# SIDEBAR AZUL — SELETOR DE CIDADE (CEARÁ 184), BAIRROS E PROJETO
# ==========================================
with st.sidebar:
    st.markdown(
        f"""
        <div style="padding: 0.35rem 0 0.65rem 0; border-bottom: 2px solid {GOIA_GOLD}; margin-bottom: 0.85rem;">
            <div style="font-size: 1.55rem; font-weight: 900; letter-spacing: 0.04em; color: #FFFFFF;">
                Go<span style="color: {GOIA_GOLD};">IA</span>
            </div>
            <div style="font-size: 0.74rem; color: #C7D4EA; letter-spacing: 0.05em;">
                SAD-OD &amp; PLANMOB v1.1 • CEARÁ (184 MUN.)
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.subheader("🏙️ Escolher Cidade (Ceará)")
    idx_inicial = 0
    if st.session_state["cidade_forcada_cod"]:
        for i_op, l_op in enumerate(opcoes_cidades):
            if mapa_label_para_cod[l_op] == st.session_state["cidade_forcada_cod"]:
                idx_inicial = i_op
                break
        st.session_state["cidade_forcada_cod"] = None

    cidade_lbl = st.selectbox(
        "Município ativo (comanda todas as abas)",
        options=opcoes_cidades,
        index=idx_inicial,
        help="Selecione qualquer um dos 184 municípios do Ceará. Os marcados com ★ possuem bases piloto pré-calibradas.",
    )
    cod_ibge_at = mapa_label_para_cod[cidade_lbl]
    row_ce = df_ce_184[df_ce_184["cod_ibge"] == cod_ibge_at].iloc[0]
    proj_at = get_proj(cod_ibge_at)

    st.caption(f"📍 {row_ce['regiao_metropolitana']} • Porte: **{row_ce['porte_urbano']}**")

    st.markdown("---")
    st.subheader("🧭 Visão de Bairros / Zonas")

    fort_escopo = "Piloto 10 Bairros"
    fort_regionais: List[str] = []
    barb_gran = "35_zts"
    barb_horiz = "2026"
    barb_portais = "rmc_8"
    barb_macro_filtro: List[str] = []
    barb_usar_renda = True
    barb_usar_cache_google = True
    filtro_distrito_gen: List[str] = []

    if cod_ibge_at == "2304400":  # Fortaleza
        fort_escopo = st.selectbox(
            "Recorte de Bairros",
            options=["Piloto 10 Bairros", "Top 25 Polos", "Top 50 Bairros", "Toda Fortaleza (119 Bairros)"],
            index=0,
        )
        regionais_disp = sorted(df_bairros_fort["regional"].dropna().unique().tolist())
        fort_regionais = st.multiselect("Filtrar por Regional (SER)", options=regionais_disp, default=[], placeholder="Todas")
    elif cod_ibge_at == "2301901":  # Barbalha
        gran_lbl = st.radio("Zoneamento", options=["35 ZTs PlanMob (Oficial)", "16 Macrozonas (ZAMs)"], index=0)
        barb_gran = "35_zts" if gran_lbl.startswith("35") else "16_zams"
        barb_horiz = st.selectbox("Horizonte Populacional", options=["2026", "2022"], index=0)
        port_lbl = st.selectbox(
            "Portais RM Cariri (RMC)",
            options=["8 Portais RMC (Completo)", "4 Fronteiras Diretas", "Apenas Barbalha Interna"],
            index=0,
        )
        barb_portais = "rmc_8" if port_lbl.startswith("8") else ("fronteira_4" if port_lbl.startswith("4") else "nenhum")
        df_b_prev = carregar_zonas_barbalha(horizonte=barb_horiz, portais_rmc=barb_portais, granularidade=barb_gran)
        barb_macro_filtro = st.multiselect(
            "Filtrar Macrosetor / Distrito",
            options=sorted(df_b_prev["macrosetor"].dropna().unique().tolist()),
            default=[],
            placeholder="Todos os setores",
        )
        barb_usar_renda = st.checkbox("Elasticidade de Renda (IPECE)", value=True)
        barb_usar_cache_google = st.checkbox("Usar 1.806 Rotas Google em Cache", value=True)
    else:
        # Carrega automaticamente a base oficial IBGE Censo 2022 na primeira seleção do município
        if proj_at["df_zonas_custom"] is None:
            res_auto = carregar_zoneamento_oficial_ibge(
                cod_ibge=cod_ibge_at,
                renda_media_mun=float(row_ce["renda_media_rs"]),
                incluir_rurais=bool(proj_at.get("incluir_rurais", True)),
                max_zonas=int(proj_at.get("max_zonas_ibge", 45)),
            )
            if res_auto["ok"]:
                proj_at["df_zonas_custom"] = res_auto["df_zonas"]
                proj_at["geojson_zonas"] = res_auto["geojson"]
                proj_at["osm_msg"] = res_auto["msg"]
                proj_at["tipo_base_zonas"] = res_auto["tipo_base"]

        if proj_at["df_zonas_custom"] is not None:
            dz_p = proj_at["df_zonas_custom"]
            rot_base = (
                "IBGE Bairros CD2022"
                if proj_at.get("tipo_base_zonas") == "bairros_ibge_2022"
                else ("IBGE Setores + Distritos" if proj_at.get("tipo_base_zonas") == "setores_distritos_ibge_2022" else "Customizada")
            )
            st.success(f"Base ativa: **{len(dz_p)} zonas** ({rot_base})")
            if "distrito" in dz_p.columns:
                d_opts = sorted(dz_p["distrito"].dropna().astype(str).unique().tolist())
                if len(d_opts) > 1:
                    filtro_distrito_gen = st.multiselect("Filtrar Distrito / Setor", options=d_opts, default=[], placeholder="Todos")
        else:
            st.info("Use a **Aba 1** para atualizar os dados oficiais do IBGE ou subir um CSV de zonas.")

    st.markdown("---")
    st.subheader("⚙️ Calibração Gravitacional")
    taxa_basal = st.slider("Taxa Basal (viag/hab)", 1.00, 2.40, TAXA_BASAL_REF, 0.02)
    gamma_def = GAMMA_PILOTO_REF if cod_ibge_at == "2304400" else (1.05 if cod_ibge_at == "2301901" else 0.95)
    gamma_val = st.slider("Atrito Espacial (γ)", 0.35, 2.20, float(gamma_def), 0.01)
    fator_circuidade = st.slider("Circuidade Viária (Haversine)", 1.10, 1.60, CIRCUIDADE_REF, 0.05)
    incluir_diagonal = st.checkbox("Incluir viagens intrazonais", value=True)

    st.markdown("---")
    st.subheader("💾 Projeto Portátil (.goia.json)")
    up_proj = st.file_uploader("📂 Abrir projeto salvo", type=["json"], key="up_goia_proj")
    if up_proj is not None:
        try:
            loaded = carregar_projeto_goia(up_proj.getvalue())
            c_load = str(loaded["cod_ibge"])
            p_slot = get_proj(c_load)
            p_slot["dados_ibge"] = loaded.get("dados_ibge")
            p_slot["df_zonas_custom"] = loaded.get("df_zonas") if not loaded["df_zonas"].empty else None
            p_slot["geojson_zonas"] = loaded.get("geojson_zonas")
            p_slot["df_corredores_pddu"] = loaded.get("df_corredores_pddu")
            p_slot["planos_docs"] = loaded.get("planos_docs", [])
            p_slot["diretrizes_txt"] = loaded.get("diretrizes_txt", "")
            p_slot["matriz_routes_dist"] = loaded.get("matriz_routes_dist")
            p_slot["score_pois_google"] = loaded.get("score_pois_google")
            p_slot["frota_override"] = (loaded.get("parametros") or {}).get("frota_total")
            p_slot["motos_override"] = (loaded.get("parametros") or {}).get("pct_motos_frota")
            st.session_state["cidade_forcada_cod"] = c_load
            st.success(f"Projeto **{loaded['municipio']}** carregado!")
        except Exception as exc:
            st.error(f"Erro ao abrir projeto: {exc}")

    st.markdown("---")
    mostrar_modo_tecnico = st.checkbox("🔧 Modo Técnico (Validação & APIs)", value=False)


# ==========================================
# FUNÇÃO CENTRAL: MONTA O CONTEXTO DA CIDADE ATIVA (`ctx`)
# ==========================================
def _obter_frota_e_munic_ativos() -> Dict[str, Any]:
    """Resolve Frota Real SENATRAN 2024 e Perfil Institucional IBGE MUNIC (prioriza consulta ao vivo, fallback catálogo oficial)."""
    fl = proj_at.get("frota_live")
    if fl and fl.get("ok"):
        fr_tot = int(fl["frota_total"])
        fr_motos = int(fl["motos"])
        fr_autos = int(fl["autos"])
        fr_onibus = int(fl["onibus"])
        fr_cam = int(fl["caminhoes"])
        pct_m = float(fl["pct_motos"])
        pct_a = float(fl["pct_autos"])
        fonte_f = str(fl.get("fonte", "IBGE Pesquisa 22 / SENATRAN (2024)"))
    else:
        fr_tot = int(row_ce["frota_est"])
        fr_motos = int(row_ce["frota_motos_2024"]) if "frota_motos_2024" in row_ce.index else int(round(fr_tot * float(row_ce["pct_motos_frota"]) / 100.0))
        fr_autos = int(row_ce["frota_autos_2024"]) if "frota_autos_2024" in row_ce.index else int(round(fr_tot * float(row_ce["pct_autos_frota"]) / 100.0))
        fr_onibus = int(row_ce["frota_onibus_2024"]) if "frota_onibus_2024" in row_ce.index else 0
        fr_cam = int(row_ce["frota_caminhoes_2024"]) if "frota_caminhoes_2024" in row_ce.index else 0
        pct_m = float(row_ce["pct_motos_frota"])
        pct_a = float(row_ce["pct_autos_frota"])
        fonte_f = "IBGE Pesquisa 22 / SENATRAN (2024)"

    # Ajuste manual opcional (se ativado pelo consultor no expander avançado)
    if proj_at.get("frota_override"):
        fr_tot = int(proj_at["frota_override"])
        fonte_f = "Ajuste Manual do Consultor"
    if proj_at.get("motos_override"):
        pct_m = float(proj_at["motos_override"])
        fr_motos = int(round(fr_tot * pct_m / 100.0))

    ml = proj_at.get("munic_live")
    if ml and ml.get("ok"):
        munic = {
            "plano_diretor": ml.get("plano_diretor", "Sem informação"),
            "planmob": ml.get("planmob", "Sem informação"),
            "conselho_transp": ml.get("conselho_transp", "Sem informação"),
            "fundo_transp": ml.get("fundo_transp", "Sem informação"),
            "passe_livre_pcd": ml.get("passe_livre_pcd", "Sem informação"),
            "fonte": ml.get("fonte", "IBGE MUNIC (ao vivo)"),
        }
    else:
        munic = {
            "plano_diretor": str(row_ce["munic_plano_diretor"]) if "munic_plano_diretor" in row_ce.index else "Sem informação",
            "planmob": str(row_ce["munic_planmob"]) if "munic_planmob" in row_ce.index else "Sem informação",
            "conselho_transp": str(row_ce["munic_conselho_transp"]) if "munic_conselho_transp" in row_ce.index else "Sem informação",
            "fundo_transp": str(row_ce["munic_fundo_transp"]) if "munic_fundo_transp" in row_ce.index else "Sem informação",
            "passe_livre_pcd": str(row_ce["munic_passe_livre_pcd"]) if "munic_passe_livre_pcd" in row_ce.index else "Sem informação",
            "fonte": "IBGE MUNIC (Pesquisa 1 — 2020/2021/2023)",
        }

    return {
        "frota_total": fr_tot,
        "motos": fr_motos,
        "autos": fr_autos,
        "onibus": fr_onibus,
        "caminhoes": fr_cam,
        "pct_motos": pct_m,
        "pct_autos": pct_a,
        "fonte_frota": fonte_f,
        "munic": munic,
    }


def construir_contexto_cidade() -> Dict[str, Any]:
    pop_ibge = int(row_ce["pop_censo_2022"])
    area_ibge = float(row_ce["area_km2"]) if "area_km2" in row_ce.index and float(row_ce["area_km2"]) > 0 else 320.0
    fm_info = _obter_frota_e_munic_ativos()
    frota_base = fm_info["frota_total"]
    pct_motos_base = fm_info["pct_motos"]
    pct_autos_base = fm_info["pct_autos"]
    munic_info = fm_info["munic"]
    renda_mun = float(row_ce["renda_media_rs"])
    tem_tp = bool(int(row_ce["tem_tp_regular"]) == 1)

    # Divisão modal calculada especificamente para a cidade ativa (ancorada no piloto Fortaleza!)
    modal_calc = estimar_divisao_modal_cidade(
        populacao=pop_ibge if cod_ibge_at != "2301901" else (82602 if barb_horiz == "2026" else 75033),
        frota_total=frota_base,
        pct_motos_frota=pct_motos_base,
        pct_autos_frota=pct_autos_base,
        pct_urbana=float(row_ce["pct_urbana_est"]),
        tem_tp_regular=tem_tp,
    )

    resumo_munic = (
        f"IBGE MUNIC: Plano Diretor={munic_info['plano_diretor']}; "
        f"PlanMob/Transporte={munic_info['planmob']}; "
        f"Conselho de Transporte={munic_info['conselho_transp']}; "
        f"Fundo de Transporte={munic_info['fundo_transp']}; "
        f"Passe Livre PCD={munic_info['passe_livre_pcd']}."
    )
    docs = proj_at["planos_docs"]
    temas_set = sorted({t for d in docs for t in d.get("temas_detectados", [])})
    trechos_set = [resumo_munic, proj_at["diretrizes_txt"].strip()] + [
        f"[{d['arquivo']}]: {d['trecho_resumo'][:450]}" for d in docs if d.get("trecho_resumo")
    ]
    resumo_set = " | ".join([x for x in trechos_set if x])

    # 1. FORTALEZA (Piloto Calibrado PASFOR)
    if cod_ibge_at == "2304400" and proj_at["df_zonas_custom"] is None:
        res = simular_od_fortaleza(
            df_bairros=df_bairros_fort,
            df_od_pasfor=df_od_pasfor_fort,
            escopo=fort_escopo,
            regionais_filtro=fort_regionais or None,
            taxa_basal=taxa_basal,
            gamma=gamma_val,
            fator_circuidade=fator_circuidade,
            incluir_diagonal=incluir_diagonal,
        )
        dz = res["df_zonas"].copy()
        dz["zona"] = dz["bairro_nome"]
        dz["grupo"] = dz["regional"]
        dz["populacao"] = dz["populacao_2010"]
        dz["excedente_pois"] = dz["excedente_pois_ativo"]
        dz["renda_media_rs"] = renda_mun
        dz["situacao"] = "Urbana"

        mat_od = res["matriz_sintetica"]
        mat_dist = res["matriz_distancias"]
        dp = res["df_pares"].rename(columns={"sintetico_goia": "viagens_sinteticas", "dist_km": "distancia_km"})
        div_modal = calcular_divisao_modal_4_modos(mat_od, mat_dist, dz, shares_alvo=modal_calc["shares_alvo_frac"])
        pop_rec = int(dz["populacao"].sum())

        perfil = PerfilMunicipioPlanMob(
            municipio="Fortaleza",
            uf="CE",
            regiao_metropolitana=str(row_ce["regiao_metropolitana"]),
            ano_base=2026,
            populacao_base=pop_rec,
            area_km2=312.4,
            frota_total=int(round(frota_base * (pop_rec / max(pop_ibge, 1)))),
            pct_motos_frota=pct_motos_base,
            pct_autos_frota=pct_autos_base,
            obitos_moto_pct=float(row_ce["obitos_moto_pct"]),
            share_ativo=modal_calc["ativo_pct"],
            share_moto=modal_calc["moto_pct"],
            share_auto=modal_calc["auto_pct"],
            share_tp=modal_calc["tp_pct"],
            notas_legais="PNMU (Lei 12.587/2012), PlanMob Fortaleza (PASFOR) e Plano Diretor Participativo.",
            planos_setoriais_resumo=resumo_set,
            temas_setoriais=", ".join(temas_set),
        )
        return {
            "pronta": True,
            "cod_ibge": cod_ibge_at,
            "cidade_nome": "Fortaleza",
            "uf": "CE",
            "badge": f"Fortaleza/CE • Piloto Calibrado PASFOR (R² = {fmt_dec(res['metricas_hibrido']['r2'], 4)})",
            "subtitulo": f"{fort_escopo} ({len(dz)} bairros) • {row_ce['regiao_metropolitana']}",
            "df_zonas": dz,
            "matriz_od": mat_od,
            "matriz_dist": mat_dist,
            "df_pares": dp,
            "divisao_modal": div_modal,
            "modal_calc": modal_calc,
            "geojson": geojson_vivo,
            "perfil_planmob": perfil,
            "renda_media_mun": renda_mun,
            "extras": {"tipo": "fortaleza", "res_fort": res},
        }

    # 2. BARBALHA (Caso Validado 35 ZTs + 8 RMC + Cache Google Routes)
    if cod_ibge_at == "2301901" and proj_at["df_zonas_custom"] is None:
        df_b = carregar_zonas_barbalha(horizonte=barb_horiz, portais_rmc=barb_portais, granularidade=barb_gran)
        if barb_macro_filtro:
            df_b = df_b[df_b["macrosetor"].isin(barb_macro_filtro)].reset_index(drop=True)
        if len(df_b) < 2:
            df_b = carregar_zonas_barbalha(horizonte=barb_horiz, portais_rmc=barb_portais, granularidade=barb_gran)

        mat_imp_real = proj_at["matriz_routes_dist"]
        usou_routes_cache = mat_imp_real is not None and mat_imp_real.shape == (len(df_b), len(df_b))
        if not usou_routes_cache and barb_usar_cache_google:
            cli_c = GoogleMapsClient(api_key="")
            est_c = cli_c.estimar_consumo(df_b, travel_mode="DRIVE", routing_preference="TRAFFIC_UNAWARE")
            if est_c["routes_a_consultar"] == 0 and est_c["routes_em_cache"] > 0:
                mat_imp_real, _, _ = cli_c.calcular_matriz_routes(
                    df_b["lat"].to_numpy(dtype=float),
                    df_b["lon"].to_numpy(dtype=float),
                    travel_mode="DRIVE",
                    routing_preference="TRAFFIC_UNAWARE",
                )
                usou_routes_cache = True

        score_p = proj_at["score_pois_google"]
        if score_p is None or len(score_p) != len(df_b):
            score_p = df_b["score_pois_ref"].to_numpy(dtype=float) if "score_pois_ref" in df_b.columns else None

        res_b = simular_nova_cidade(
            df_b,
            taxa_basal=taxa_basal,
            gamma=gamma_val,
            fator_circuidade=fator_circuidade,
            fracao_intrazonal=0.30 if incluir_diagonal else 0.0,
            score_pois=score_p,
            matriz_impedancia=mat_imp_real if usou_routes_cache else None,
            usar_elasticidade_renda=barb_usar_renda,
        )
        dz = res_b["df_zonas"].copy()
        dz["grupo"] = dz["macrosetor"] if "macrosetor" in dz.columns else dz["distrito"]
        mat_od = res_b["matriz_od"]
        mat_dist = res_b["matriz_impedancia"]
        div_modal = calcular_divisao_modal_4_modos(mat_od, mat_dist, dz, shares_alvo=modal_calc["shares_alvo_frac"])
        geo_b = proj_at["geojson_zonas"] or gerar_poligonos_voronoi_ibge(dz, proj_at["dados_ibge"]["geojson_distritos"] if proj_at["dados_ibge"] else None)

        pop_b = 82602 if barb_horiz == "2026" else 75033
        perfil = PerfilMunicipioPlanMob(
            municipio="Barbalha",
            uf="CE",
            regiao_metropolitana="Região Metropolitana do Cariri (CRAJUBAR)",
            ano_base=int(barb_horiz),
            populacao_base=pop_b,
            area_km2=608.1,
            frota_total=frota_base,
            pct_motos_frota=pct_motos_base,
            pct_autos_frota=pct_autos_base,
            obitos_moto_pct=INDICADORES_OFICIAIS_BARBALHA_2026["obitos_moto_pct"],
            share_ativo=modal_calc["ativo_pct"],
            share_moto=modal_calc["moto_pct"],
            share_auto=modal_calc["auto_pct"],
            share_tp=modal_calc["tp_pct"],
            notas_legais="PNMU (Lei 12.587/2012), PDDU Barbalha (LC 009/2025 — Arts. 72, 106 e 162) e PlanMob DETRAN-CE 2026.",
            planos_setoriais_resumo=resumo_set,
            temas_setoriais=", ".join(temas_set) if temas_set else "PDDU 2025 (Art. 72), Polo Saúde 495 leitos, Indústria RAIS 28,8%, Frota 54% Motos",
        )
        badge_imp = "Google Routes Real (Cache)" if usou_routes_cache else "Impedância Viária Calibrada"
        return {
            "pronta": True,
            "cod_ibge": cod_ibge_at,
            "cidade_nome": "Barbalha",
            "uf": "CE",
            "badge": f"Barbalha/CE • {badge_imp}",
            "subtitulo": f"Horizonte {barb_horiz} ({fmt_int(pop_b)} hab.) • {len(dz)} ZTs • PDDU 2025 + PlanMob DETRAN-CE 2026",
            "df_zonas": dz,
            "matriz_od": mat_od,
            "matriz_dist": mat_dist,
            "df_pares": res_b["df_pares"],
            "divisao_modal": div_modal,
            "modal_calc": modal_calc,
            "geojson": geo_b,
            "perfil_planmob": perfil,
            "renda_media_mun": renda_mun,
            "extras": {"tipo": "barbalha", "df_art72": avaliar_corredores_pddu_barbalha(res_b["df_pares"])},
        }

    # 3. DEMAIS MUNICÍPIOS DO CEARÁ (Base Oficial IBGE Censo 2022 + Polígonos Oficiais)
    df_z_use = proj_at["df_zonas_custom"]
    if df_z_use is None:
        res_auto = carregar_zoneamento_oficial_ibge(
            cod_ibge=cod_ibge_at,
            renda_media_mun=renda_mun,
            incluir_rurais=bool(proj_at.get("incluir_rurais", True)),
            max_zonas=int(proj_at.get("max_zonas_ibge", 45)),
        )
        if res_auto["ok"]:
            df_z_use = res_auto["df_zonas"]
            proj_at["df_zonas_custom"] = df_z_use
            proj_at["geojson_zonas"] = res_auto["geojson"]
            proj_at["osm_msg"] = res_auto["msg"]
            proj_at["tipo_base_zonas"] = res_auto["tipo_base"]

    if df_z_use is None or len(df_z_use) < 2:
        perfil_vazio = PerfilMunicipioPlanMob(
            municipio=str(row_ce["municipio"]),
            uf="CE",
            regiao_metropolitana=str(row_ce["regiao_metropolitana"]),
            ano_base=2026,
            populacao_base=pop_ibge,
            area_km2=area_ibge,
            frota_total=frota_base,
            pct_motos_frota=pct_motos_base,
            pct_autos_frota=pct_autos_base,
            obitos_moto_pct=float(row_ce["obitos_moto_pct"]),
            share_ativo=modal_calc["ativo_pct"],
            share_moto=modal_calc["moto_pct"],
            share_auto=modal_calc["auto_pct"],
            share_tp=modal_calc["tp_pct"],
            planos_setoriais_resumo=resumo_set,
        )
        return {
            "pronta": False,
            "cod_ibge": cod_ibge_at,
            "cidade_nome": str(row_ce["municipio"]),
            "uf": "CE",
            "badge": f"{row_ce['municipio']}/CE • Aguardando Base Territorial IBGE",
            "subtitulo": f"Censo 2022: {fmt_int(pop_ibge)} hab. • {row_ce['regiao_metropolitana']} • Frota SENATRAN 2024: {fmt_int(frota_base)} veíc.",
            "modal_calc": modal_calc,
            "perfil_planmob": perfil_vazio,
            "renda_media_mun": renda_mun,
            "fm_info": fm_info,
            "extras": {"tipo": "pendente"},
        }

    df_nc = df_z_use.copy()
    df_nc["zona"] = df_nc["zona"].astype(str).str.strip()
    df_nc = df_nc[df_nc["zona"] != ""].dropna(subset=["lat", "lon"]).drop_duplicates(subset=["zona"]).reset_index(drop=True)
    if filtro_distrito_gen and "distrito" in df_nc.columns:
        df_f = df_nc[df_nc["distrito"].astype(str).isin(filtro_distrito_gen)].reset_index(drop=True)
        if len(df_f) >= 2:
            df_nc = df_f

    score_nc = proj_at["score_pois_google"]
    if score_nc is None or len(score_nc) != len(df_nc):
        score_nc = pd.to_numeric(df_nc["score_pois_ref"], errors="coerce").fillna(0.0).to_numpy(dtype=float) if "score_pois_ref" in df_nc.columns else None
    dist_nc = proj_at["matriz_routes_dist"]
    if dist_nc is not None and dist_nc.shape != (len(df_nc), len(df_nc)):
        dist_nc = None

    res_nc = simular_nova_cidade(
        df_nc,
        taxa_basal=taxa_basal,
        gamma=gamma_val,
        fator_circuidade=fator_circuidade,
        fracao_intrazonal=0.33 if incluir_diagonal else 0.0,
        score_pois=score_nc,
        matriz_impedancia=dist_nc,
        usar_elasticidade_renda=("renda_media_rs" in df_nc.columns),
    )
    dz = res_nc["df_zonas"].copy()
    dz["grupo"] = dz["distrito"] if "distrito" in dz.columns else str(row_ce["municipio"])
    if "situacao" not in dz.columns:
        dz["situacao"] = "Urbana"
    if "renda_media_rs" not in dz.columns:
        dz["renda_media_rs"] = renda_mun

    div_modal = calcular_divisao_modal_4_modos(
        res_nc["matriz_od"],
        res_nc["matriz_impedancia"],
        dz,
        shares_alvo=modal_calc["shares_alvo_frac"],
    )
    geo_nc = proj_at["geojson_zonas"] or gerar_poligonos_voronoi_ibge(
        dz, proj_at["dados_ibge"]["geojson_distritos"] if proj_at["dados_ibge"] else None
    )

    perfil = PerfilMunicipioPlanMob(
        municipio=str(row_ce["municipio"]),
        uf="CE",
        regiao_metropolitana=str(row_ce["regiao_metropolitana"]),
        ano_base=2026,
        populacao_base=pop_ibge,
        area_km2=area_ibge,
        frota_total=frota_base,
        pct_motos_frota=pct_motos_base,
        pct_autos_frota=pct_autos_base,
        obitos_moto_pct=float(row_ce["obitos_moto_pct"]),
        share_ativo=modal_calc["ativo_pct"],
        share_moto=modal_calc["moto_pct"],
        share_auto=modal_calc["auto_pct"],
        share_tp=modal_calc["tp_pct"],
        notas_legais=(
            f"PNMU (Lei 12.587/2012) • IBGE MUNIC: Plano Diretor ({munic_info['plano_diretor']}), "
            f"PlanMob ({munic_info['planmob']}), Conselho de Transporte ({munic_info['conselho_transp']})."
        ),
        planos_setoriais_resumo=resumo_set,
        temas_setoriais=", ".join(temas_set) if temas_set else f"IBGE MUNIC (PD: {munic_info['plano_diretor']} | PlanMob: {munic_info['planmob']})",
    )
    base_lbl = (
        "IBGE Censo 2022 (Bairros Oficiais)"
        if proj_at.get("tipo_base_zonas") == "bairros_ibge_2022"
        else "IBGE Censo 2022 (Setores + Distritos)"
    )
    fonte_tag = f"{base_lbl} + Google APIs Reais" if dist_nc is not None else f"{base_lbl} + SENATRAN 2024"
    return {
        "pronta": True,
        "cod_ibge": cod_ibge_at,
        "cidade_nome": str(row_ce["municipio"]),
        "uf": "CE",
        "badge": f"{row_ce['municipio']}/CE • {fonte_tag}",
        "subtitulo": (
            f"Censo 2022: {fmt_int(pop_ibge)} hab. ({fmt_dec(float(row_ce['pct_urbana_est']), 1)}% urb.) • "
            f"{len(dz)} zonas • Área {fmt_dec(area_ibge, 1)} km² • {row_ce['regiao_metropolitana']}"
        ),
        "df_zonas": dz,
        "matriz_od": res_nc["matriz_od"],
        "matriz_dist": res_nc["matriz_impedancia"],
        "df_pares": res_nc["df_pares"],
        "divisao_modal": div_modal,
        "modal_calc": modal_calc,
        "geojson": geo_nc,
        "perfil_planmob": perfil,
        "renda_media_mun": renda_mun,
        "fm_info": fm_info,
        "extras": {"tipo": "generica"},
    }


ctx = construir_contexto_cidade()
perfil_at: PerfilMunicipioPlanMob = ctx["perfil_planmob"]
modal_calc_at: Dict[str, Any] = ctx["modal_calc"]
fm_info_at: Dict[str, Any] = ctx.get("fm_info") or _obter_frota_e_munic_ativos()

# Botão de Salvar Projeto na sidebar (disponível sempre que a cidade estiver pronta)
if ctx["pronta"]:
    with st.sidebar:
        proj_bytes = serializar_projeto_goia(
            cod_ibge=ctx["cod_ibge"],
            municipio=ctx["cidade_nome"],
            uf=ctx["uf"],
            regiao_metropolitana=perfil_at.regiao_metropolitana,
            dados_ibge=proj_at["dados_ibge"],
            df_zonas=ctx["df_zonas"],
            geojson_zonas=ctx["geojson"],
            parametros={
                "taxa_basal": taxa_basal,
                "gamma": gamma_val,
                "frota_total": perfil_at.frota_total,
                "pct_motos_frota": perfil_at.pct_motos_frota,
            },
            df_corredores_pddu=proj_at["df_corredores_pddu"],
            planos_docs=proj_at["planos_docs"],
            diretrizes_txt=proj_at["diretrizes_txt"],
            matriz_routes_dist=proj_at["matriz_routes_dist"],
            score_pois_google=proj_at["score_pois_google"],
        )
        st.download_button(
            f"💾 Salvar Projeto {ctx['cidade_nome']} (.goia.json)",
            data=proj_bytes,
            file_name=f"Projeto_GoIA_{ctx['cidade_nome'].replace(' ', '_')}.goia.json",
            mime="application/json",
            use_container_width=True,
        )


# ==========================================
# CABEÇALHO HERO E KPIs GLOBAIS DA CIDADE ATIVA
# ==========================================
st.markdown(
    f"""
    <div class="goia-hero">
        <span class="goia-badge">{ctx['badge']}</span>
        <h1>GoIA / SAD-OD &amp; PlanMob — {ctx['cidade_nome']} ({ctx['uf']})</h1>
        <p>{ctx['subtitulo']}</p>
    </div>
    """,
    unsafe_allow_html=True,
)

if ctx["pronta"]:
    df_zonas_at = ctx["df_zonas"]
    matriz_od_at = ctx["matriz_od"]
    matriz_dist_at = ctx["matriz_dist"]
    df_pares_at = ctx["df_pares"]
    div_modal_at = ctx["divisao_modal"]
    tot_viagens_at = int(matriz_od_at.to_numpy().sum())
    tot_inter_at = int(tot_viagens_at - np.trace(matriz_od_at.to_numpy()))
    share_poi_medio = float(
        df_zonas_at["excedente_pois"].sum() / max(df_zonas_at["atracao_sintetica_total"].sum(), 1.0) * 100.0
    )
    tot_m = div_modal_at["totais_modais"]
    modo_lider = max(tot_m, key=tot_m.get)

    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric("Zonas / Bairros", f"{len(df_zonas_at)}", delta=f"{len(df_pares_at)} pares O/D")
    k2.metric("População Base", fmt_int(perfil_at.populacao_base), delta=f"Frota: {fmt_int(perfil_at.frota_total)} veíc.")
    k3.metric("Demanda Total O/D", f"{fmt_int(tot_viagens_at)}/dia", delta=f"Interzonais: {fmt_int(tot_inter_at)}")
    k4.metric("Share POI (Atração)", f"{fmt_dec(share_poi_medio, 1)}%", delta=f"Motos frota: {perfil_at.pct_motos_frota:.0f}%")
    k5.metric("Modo Principal", modo_lider.replace("Transporte ", ""), delta=f"{fmt_dec(tot_m[modo_lider] / max(tot_viagens_at, 1) * 100, 1)}% ({fmt_int(tot_m[modo_lider])}/dia)")
else:
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("População IBGE 2022", fmt_int(perfil_at.populacao_base))
    k2.metric("Frota Real (SENATRAN 2024)", fmt_int(perfil_at.frota_total), delta=f"{perfil_at.pct_motos_frota:.1f}% motos")
    k3.metric("Divisão Modal Prevista", f"Ativo {modal_calc_at['ativo_pct']:.0f}% | Moto {modal_calc_at['moto_pct']:.0f}%")
    k4.metric("Status do Zoneamento", "Aguardando Base Territorial IBGE")

st.markdown("")


# ==========================================
# ESTEIRA DE 6 ABAS PRINCIPAIS (+ 2 TÉCNICAS OCULTAS POR PADRÃO)
# ==========================================
titulos_abas = [
    "🗂️ 1. Base & Zoneamento",
    "🗺️ 2. Mapa de Fluxos",
    "📌 3. Decomposição & Modal",
    "📊 4. Matriz O/D & Exportação",
    "📘 5. Plano de Mobilidade",
    "📋 6. Metodologia Geral",
]
if mostrar_modo_tecnico:
    titulos_abas += ["🔬 Validação (PASFOR / Vivo)", "🌐 APIs Google (Avançado)"]

abas = st.tabs(titulos_abas)
tab_base, tab_mapa, tab_decomp, tab_matriz, tab_planmob, tab_metodo = abas[:6]


# ------------------------------------------
# ABA 1: BASE DE DADOS, ZONEAMENTO (IBGE + OSM + VORONOI), PLANOS ANTERIORES & APIS
# ------------------------------------------
with tab_base:
    st.subheader(f"1. Coleta, Zoneamento e Linha de Base — {ctx['cidade_nome']}/{ctx['uf']}")

    # Bloco A: Base Territorial Oficial IBGE Censo 2022 + Atualização On-line (Custo R$ 0)
    st.markdown("#### A. Base Territorial Oficial (IBGE Censo 2022: Bairros N102, Distritos N10 & Setores Urbanos — Custo R$ 0)")
    cb1, cb2, cb3 = st.columns([1.15, 1.15, 1.5])
    with cb1:
        incluir_rur_ui = st.checkbox(
            "Incluir distritos / zona rural",
            value=bool(proj_at.get("incluir_rurais", True)),
            key=f"chk_rur_{cod_ibge_at}",
            help="Mantém os distritos rurais oficiais IBGE N10 para fechar exatamente na população total do Censo 2022.",
        )
    with cb2:
        max_z_ui = st.slider(
            "Limite máximo de zonas",
            10,
            60,
            int(proj_at.get("max_zonas_ibge", 45)),
            5,
            key=f"sld_maxz_{cod_ibge_at}",
        )
    with cb3:
        if st.button(
            f"🔄 Atualizar On-line (IBGE + SENATRAN + MUNIC — {ctx['cidade_nome']})",
            type="primary",
            use_container_width=True,
            key=f"btn_sync_ibge_{cod_ibge_at}",
        ):
            with st.spinner(f"Consultando APIs oficiais IBGE (Censo 2022, Frota SENATRAN 2024 e MUNIC) para {ctx['cidade_nome']}..."):
                proj_at["incluir_rurais"] = incluir_rur_ui
                proj_at["max_zonas_ibge"] = max_z_ui
                d_ibge = consultar_municipio_ibge(cod_ibge_at)
                proj_at["dados_ibge"] = d_ibge
                fl_live = consultar_frota_senatran_ibge(cod_ibge_at)
                if fl_live.get("ok"):
                    proj_at["frota_live"] = fl_live
                ml_live = consultar_munic_ibge(cod_ibge_at)
                if ml_live.get("ok"):
                    proj_at["munic_live"] = ml_live
                res_z = carregar_zoneamento_oficial_ibge(
                    cod_ibge=cod_ibge_at,
                    renda_media_mun=float(row_ce["renda_media_rs"]),
                    incluir_rurais=incluir_rur_ui,
                    max_zonas=max_z_ui,
                    geojson_municipio=d_ibge.get("geojson_distritos"),
                )
                if res_z["ok"]:
                    proj_at["df_zonas_custom"] = res_z["df_zonas"]
                    proj_at["geojson_zonas"] = res_z["geojson"]
                    proj_at["osm_msg"] = res_z["msg"]
                    proj_at["tipo_base_zonas"] = res_z["tipo_base"]
                    proj_at["matriz_routes_dist"] = None
                    proj_at["score_pois_google"] = None
                st.success(f"Bases oficiais sincronizadas para **{ctx['cidade_nome']}/CE**!")
                st.rerun()

    if proj_at["osm_msg"]:
        st.info(f"🛰️ **Base territorial ativa:** {proj_at['osm_msg']}")

    # Bloco B: Editor Interativo de Zonas / Upload CSV / Download GeoJSON IBGE
    st.markdown("#### B. Zoneamento Ativo (Bairros & Distritos Oficiais — Editável ou CSV Próprio)")
    if ctx["pronta"]:
        cols_ed = [c for c in ["zona", "distrito", "situacao", "populacao", "lat", "lon", "renda_media_rs", "score_pois_ref", "origem"] if c in ctx["df_zonas"].columns]
        e_col1, e_col2 = st.columns([2.2, 1.0])
        with e_col1:
            df_edit = st.data_editor(
                ctx["df_zonas"][cols_ed],
                num_rows="dynamic",
                use_container_width=True,
                key=f"ed_zonas_{cod_ibge_at}",
            )
            if st.button("✅ Aplicar Edições na Tabela de Zonas", use_container_width=False):
                proj_at["df_zonas_custom"] = df_edit
                geo_base_m = proj_at["dados_ibge"]["geojson_distritos"] if proj_at["dados_ibge"] else None
                if len(df_edit) != len(ctx["df_zonas"]):
                    proj_at["geojson_zonas"] = gerar_poligonos_voronoi_ibge(df_edit, geo_base_m)
                st.success("Zoneamento atualizado com sucesso!")
                st.rerun()
        with e_col2:
            up_csv_z = st.file_uploader("Subir CSV de bairros/ZTs (`zona,populacao,lat,lon`)", type=["csv"], key=f"up_csv_{cod_ibge_at}")
            if up_csv_z is not None:
                df_up = pd.read_csv(up_csv_z)
                req = {"zona", "populacao", "lat", "lon"}
                if req.issubset(set(df_up.columns)):
                    proj_at["df_zonas_custom"] = df_up
                    proj_at["geojson_zonas"] = gerar_poligonos_voronoi_ibge(
                        df_up, proj_at["dados_ibge"]["geojson_distritos"] if proj_at["dados_ibge"] else None
                    )
                    st.success(f"CSV carregado ({len(df_up)} zonas)!")
                    st.rerun()
                else:
                    st.error(f"Colunas faltando: {sorted(req - set(df_up.columns))}")
            if ctx["geojson"]:
                st.download_button(
                    "🗺️ Exportar Polígonos ZTs (.GeoJSON / QGIS)",
                    data=json.dumps(ctx["geojson"], ensure_ascii=False).encode("utf-8"),
                    file_name=f"GoIA_Zoneamento_{ctx['cidade_nome'].replace(' ', '_')}.geojson",
                    mime="application/geo+json",
                    use_container_width=True,
                )
    else:
        st.warning(f"Clique em **🔄 Atualizar On-line (IBGE + SENATRAN + MUNIC — {ctx['cidade_nome']})** acima para carregar os bairros e liberar todas as abas.")

    # Bloco C: Linha de Base Oficial On-line (Frota SENATRAN 2024 + IBGE MUNIC + Busca de Planos + Upload Opcional)
    st.markdown("---")
    st.markdown("#### C. Linha de Base Oficial On-line (Frota SENATRAN 2024, IBGE MUNIC & Planos Municipais)")

    c_fr, c_mn = st.columns([1.15, 1.15])
    with c_fr:
        motoriz_mil = fm_info_at["frota_total"] / max(perfil_at.populacao_base / 1000.0, 1.0)
        st.markdown(
            f"""
            <div style="background:#FFFFFF;border:1px solid {GOIA_BORDER};border-left:4px solid {GOIA_NAVY};border-radius:8px;padding:0.85rem 1rem;">
                <div style="font-size:0.82rem;font-weight:700;color:{GOIA_NAVY};margin-bottom:0.45rem;">
                    🚘 Frota Oficial Municipal — {fm_info_at['fonte_frota']}
                </div>
                <div style="display:grid;grid-template-columns:repeat(3,1fr);gap:0.45rem;font-size:0.84rem;">
                    <div><span style="color:{GOIA_SLATE};font-size:0.75rem;">Total de Veículos</span><br><b>{fmt_int(fm_info_at['frota_total'])}</b></div>
                    <div><span style="color:{GOIA_SLATE};font-size:0.75rem;">Motos / Motonetas</span><br><b>{fmt_int(fm_info_at['motos'])} ({fmt_dec(fm_info_at['pct_motos'], 1)}%)</b></div>
                    <div><span style="color:{GOIA_SLATE};font-size:0.75rem;">Autos / Utilitários</span><br><b>{fmt_int(fm_info_at['autos'])} ({fmt_dec(fm_info_at['pct_autos'], 1)}%)</b></div>
                    <div><span style="color:{GOIA_SLATE};font-size:0.75rem;">Ônibus / Micro</span><br><b>{fmt_int(fm_info_at['onibus'])}</b></div>
                    <div><span style="color:{GOIA_SLATE};font-size:0.75rem;">Caminhões</span><br><b>{fmt_int(fm_info_at['caminhoes'])}</b></div>
                    <div><span style="color:{GOIA_SLATE};font-size:0.75rem;">Motorização</span><br><b>{fmt_dec(motoriz_mil, 0)} veíc./mil hab.</b></div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with c_mn:
        mn = fm_info_at["munic"]

        def _badge_munic(val: str) -> str:
            v = str(val).strip()
            if v.lower() == "sim":
                return "<span style='background:#DCFCE7;color:#166534;padding:2px 8px;border-radius:10px;font-weight:700;font-size:0.76rem;'>Sim</span>"
            if v.lower() in ("não", "nao"):
                return "<span style='background:#FEE2E2;color:#991B1B;padding:2px 8px;border-radius:10px;font-weight:700;font-size:0.76rem;'>Não</span>"
            return f"<span style='background:#E2E8F0;color:#334155;padding:2px 8px;border-radius:10px;font-weight:600;font-size:0.76rem;'>{v}</span>"

        st.markdown(
            f"""
            <div style="background:#FFFFFF;border:1px solid {GOIA_BORDER};border-left:4px solid {GOIA_GOLD};border-radius:8px;padding:0.85rem 1rem;">
                <div style="font-size:0.82rem;font-weight:700;color:{GOIA_NAVY};margin-bottom:0.45rem;">
                    🏛️ Governança &amp; Planos Municipais — {mn['fonte']}
                </div>
                <div style="display:grid;grid-template-columns:repeat(2,1fr);gap:0.4rem;font-size:0.83rem;">
                    <div>Plano Diretor: {_badge_munic(mn['plano_diretor'])}</div>
                    <div>PlanMob / Transporte: {_badge_munic(mn['planmob'])}</div>
                    <div>Conselho de Transporte: {_badge_munic(mn['conselho_transp'])}</div>
                    <div>Fundo de Transporte: {_badge_munic(mn['fundo_transp'])}</div>
                    <div>Passe Livre PCD (TP): {_badge_munic(mn['passe_livre_pcd'])}</div>
                    <div>Pop. Urbana Real (Censo): <b>{fmt_dec(float(row_ce['pct_urbana_est']), 1)}%</b></div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    # Links diretos 1-clique para localizar PDFs oficiais do município (Plano Diretor, Leis Municipais e Painel PlanMob)
    q_pddu = quote_plus(f'"Plano Diretor" "{ctx["cidade_nome"]}" Ceará filetype:pdf')
    q_leis = quote_plus(f'site:leismunicipais.com.br "{ctx["cidade_nome"]}" "Plano Diretor" OR "Mobilidade"')
    q_planmob = quote_plus(f'"Plano de Mobilidade" "{ctx["cidade_nome"]}" Ceará filetype:pdf')
    lb1, lb2, lb3 = st.columns(3)
    lb1.link_button(f"🔎 Buscar PDF do Plano Diretor ({ctx['cidade_nome']})", f"https://www.google.com/search?q={q_pddu}", use_container_width=True)
    lb2.link_button(f"📜 Pesquisar Leis Municipais ({ctx['cidade_nome']})", f"https://www.google.com/search?q={q_leis}", use_container_width=True)
    lb3.link_button("🏛️ Painel PlanMob (Min. das Cidades)", "https://www.gov.br/cidades/pt-br/acesso-a-informacao/acoes-e-programas/mobilidade-urbana/plano-de-mobilidade-urbana", use_container_width=True)

    st.markdown("")
    pl1, pl2 = st.columns([1.25, 1.75])
    with pl1:
        arqs_pl = st.file_uploader(
            "Anexar Plano Diretor (PDDU), PlanMob anterior ou Relatórios — opcional (.pdf, .docx, .txt, .md, .csv)",
            type=["pdf", "docx", "txt", "md", "csv"],
            accept_multiple_files=True,
            key=f"up_planos_{cod_ibge_at}",
        )
        if arqs_pl:
            docs_lidos = [extrair_texto_plano_setorial(a.name, a.getvalue()) for a in arqs_pl]
            proj_at["planos_docs"] = docs_lidos
            for d in docs_lidos:
                st.caption(f"📄 **{d['arquivo']}** — {fmt_int(d['chars_lidos'])} caracteres | Temas: _{', '.join(d['temas_detectados']) or 'Geral'}_")
                if d["aviso"]:
                    st.warning(d["aviso"])

        with st.expander("⚙️ Ajuste manual de frota (opcional — substituir SENATRAN 2024)", expanded=False):
            st.caption("Use apenas se possuir boletim do DETRAN-CE mais recente que a base oficial IBGE/SENATRAN 2024.")
            usar_ov_frota = st.checkbox(
                "Substituir frota oficial manualmente",
                value=bool(proj_at.get("frota_override") or proj_at.get("motos_override")),
                key=f"chk_ov_fr_{cod_ibge_at}",
            )
            if usar_ov_frota:
                f1, f2 = st.columns(2)
                proj_at["frota_override"] = f1.number_input(
                    "Frota Total", 500, 10000000, int(fm_info_at["frota_total"]), 500, key=f"fr_{cod_ibge_at}"
                )
                proj_at["motos_override"] = f2.slider(
                    "% Motos", 10.0, 80.0, float(fm_info_at["pct_motos"]), 0.5, key=f"mt_{cod_ibge_at}"
                )
            else:
                proj_at["frota_override"] = None
                proj_at["motos_override"] = None
    with pl2:
        proj_at["diretrizes_txt"] = st.text_area(
            "Diretrizes de Planos Anteriores / Observações Locais (incorporadas automaticamente no PlanMob)",
            value=proj_at["diretrizes_txt"],
            height=90,
            placeholder="Ex.: Corredor arterial saturado, previsão de terminal rodoviário, ciclovias previstas no Plano Diretor...",
            key=f"dir_{cod_ibge_at}",
        )
        if ctx["pronta"]:
            st.caption("Corredores previstos em Plano Diretor / PlanMob anterior (cruzados automaticamente com a Matriz O/D na Aba 4):")
            zonas_lista = ctx["df_zonas"]["zona"].tolist()
            proj_at["df_corredores_pddu"] = st.data_editor(
                proj_at["df_corredores_pddu"],
                num_rows="dynamic",
                use_container_width=True,
                column_config={
                    "referencia": st.column_config.TextColumn("Artigo / Lei"),
                    "corredor": st.column_config.TextColumn("Nome do Corredor / Obra"),
                    "zona_a": st.column_config.SelectboxColumn("Zona Origem", options=zonas_lista),
                    "zona_b": st.column_config.SelectboxColumn("Zona Destino", options=zonas_lista),
                },
                key=f"corr_ed_{cod_ibge_at}",
            )

    # Bloco D: Refinamento Premium via APIs Google (Places + Routes)
    if ctx["pronta"]:
        st.markdown("---")
        st.markdown("#### D. Enriquecimento Premium — Google Places API (New) + Google Routes API v2")
        key_g = get_google_key()
        cli_est = GoogleMapsClient(api_key=key_g)
        est_g = cli_est.estimar_consumo(ctx["df_zonas"], raio_m=1500.0, incluir_ratings=True)
        cg1, cg2 = st.columns([2.0, 1.0])
        with cg1:
            st.info(
                f"Status Google Maps: **{'Conectado ✅' if key_g else 'Sem chave (usando cache / Haversine)'}** | "
                f"Places: `{est_g['places_em_cache']}/{est_g['places_total']}` em cache (`{est_g['places_a_consultar']}` novos) | "
                f"Routes: `{est_g['routes_em_cache']}/{est_g['routes_total_pares']}` em cache (`{est_g['routes_a_consultar']}` novos)."
            )
        with cg2:
            if st.button(
                "⚡ Coletar POIs + Rotas Google",
                disabled=(not bool(key_g)),
                use_container_width=True,
                key=f"btn_google_{cod_ibge_at}",
            ):
                cli = GoogleMapsClient(api_key=key_g)
                prog = st.progress(0.0, text="Coletando Google Places + Google Routes...")
                try:
                    dz_g = ctx["df_zonas"]
                    df_pr = cli.coletar_pois_zonas(
                        dz_g, raio_m=1500.0, incluir_ratings=True,
                        progress_cb=lambda p, m: prog.progress(min(0.5, p * 0.5), text=m),
                    )
                    d_rt, _, _ = cli.calcular_matriz_routes(
                        dz_g["lat"].to_numpy(dtype=float),
                        dz_g["lon"].to_numpy(dtype=float),
                        travel_mode="DRIVE",
                        routing_preference="TRAFFIC_UNAWARE",
                        progress_cb=lambda p, m: prog.progress(0.5 + min(0.5, p * 0.5), text=m),
                    )
                    cli.save_cache()
                    proj_at["score_pois_google"] = aplicar_pesos_pois(df_pr, PESOS_POIS_PADRAO)
                    proj_at["matriz_routes_dist"] = d_rt
                    prog.progress(1.0, text="Concluído e salvo no cache!")
                    st.success("POIs reais e distâncias viárias Google aplicadas!")
                    st.rerun()
                except Exception as exc:
                    st.error(f"Erro na consulta Google: {exc}")


# Guard para Abas 2..5 quando a cidade ainda não teve base coletada
def _exigir_base_pronta() -> bool:
    if not ctx["pronta"]:
        st.info(f"👈 Vá para a aba **🗂️ 1. Base & Zoneamento** e clique em **🔄 Atualizar On-line (IBGE + SENATRAN + MUNIC — {ctx['cidade_nome']})** para gerar a Matriz O/D e liberar esta visualização.")
        return False
    return True


# ------------------------------------------
# ABA 2: MAPA DE FLUXOS
# ------------------------------------------
with tab_mapa:
    if _exigir_base_pronta():
        st.subheader(f"2. Mapa Espacial de Fluxos e Polos — {ctx['cidade_nome']}/{ctx['uf']}")
        cm1, cm2, cm3, cm4 = st.columns([1.3, 1.4, 1.1, 0.9])
        with cm1:
            modo_mapa = st.selectbox(
                "Camada de Fluxos",
                options=["Geral", "Transporte Ativo (A Pé)", "Moto", "Auto", "Transporte Público"],
                index=0,
            )
        with cm2:
            zona_foco = st.selectbox("Isolar bacia de uma zona/bairro", options=["Todas as zonas"] + df_zonas_at["zona"].tolist())
        with cm3:
            max_fl = min(140, max(10, len(df_pares_at)))
            top_n_fl = st.slider("Qtd. de corredores no mapa", 5, max_fl, min(40, max_fl), 5)
        with cm4:
            mostrar_poly = st.checkbox("Polígonos ZT / IBGE", value=(ctx["geojson"] is not None), disabled=(ctx["geojson"] is None))

        mat_mapa = matriz_od_at if modo_mapa == "Geral" else div_modal_at["matrizes_modais"][modo_mapa]
        pares_mapa = montar_pares_de_matriz(mat_mapa, matriz_dist_at, df_zonas_at)
        fig_mapa = build_mapa_fluxos_universal(
            df_zonas=df_zonas_at,
            df_pares=pares_mapa,
            col_fluxo="viagens_exibir",
            zona_foco=zona_foco,
            top_n_fluxos=top_n_fl,
            cor_linha=MODO_CORES[modo_mapa],
            geojson_overlay=ctx["geojson"],
            mostrar_poligono=mostrar_poly,
        )
        st.plotly_chart(fig_mapa, use_container_width=True)


# ------------------------------------------
# ABA 3: DECOMPOSIÇÃO POR BAIRRO & DIVISÃO MODAL DA CIDADE
# ------------------------------------------
with tab_decomp:
    if _exigir_base_pronta():
        st.subheader(f"3. Decomposição por Bairro e Divisão Modal Calculada — {ctx['cidade_nome']}/{ctx['uf']}")

        st.markdown(
            f'<div class="goia-callout"><b>Divisão Modal Calculada para {ctx["cidade_nome"]}:</b> {modal_calc_at["justificativa"]}</div>',
            unsafe_allow_html=True,
        )

        # Gráficos lado a lado: Divisão Modal Global + Curva Modal por Faixa de Distância
        dm1, dm2 = st.columns([1.0, 1.35])
        with dm1:
            fig_mbar = px.bar(
                div_modal_at["resumo_modal"],
                x="Modo",
                y="Viagens/dia",
                color="Modo",
                text="Participação (%)",
                title="Divisão Modal Estimada (4 Modos)",
                color_discrete_map=MODO_CORES,
            )
            fig_mbar.update_traces(texttemplate="%{text:.1f}%", textposition="outside")
            fig_mbar.update_layout(height=340, showlegend=False, margin=dict(l=10, r=10, t=38, b=10))
            st.plotly_chart(fig_mbar, use_container_width=True)

        with dm2:
            # Calcula curva de escolha modal por faixa de distância real
            nomes_d = list(matriz_od_at.index)
            n_d = len(nomes_d)
            D_np = matriz_dist_at.reindex(index=nomes_d, columns=nomes_d).fillna(2.5).to_numpy(dtype=float)
            faixas_rows = []
            faixas_spec = [
                ("Intrazonal", np.eye(n_d, dtype=bool)),
                ("Curta (< 2 km)", (~np.eye(n_d, dtype=bool)) & (D_np < 2.0)),
                ("Média (2–5 km)", (~np.eye(n_d, dtype=bool)) & (D_np >= 2.0) & (D_np < 5.0)),
                ("Longa (5–10 km)", (~np.eye(n_d, dtype=bool)) & (D_np >= 5.0) & (D_np < 10.0)),
                ("> 10 km / Regional", (~np.eye(n_d, dtype=bool)) & (D_np >= 10.0)),
            ]
            for rot_f, mask_f in faixas_spec:
                tot_f = float(matriz_od_at.to_numpy()[mask_f].sum())
                if tot_f <= 0:
                    continue
                for m_n in ["Transporte Ativo (A Pé)", "Moto", "Auto", "Transporte Público"]:
                    v_m = float(div_modal_at["matrizes_modais"][m_n].to_numpy()[mask_f].sum())
                    faixas_rows.append({"Faixa": rot_f, "Modo": m_n, "Share (%)": round(v_m / tot_f * 100.0, 1)})
            if faixas_rows:
                fig_fx = px.bar(
                    pd.DataFrame(faixas_rows),
                    x="Share (%)",
                    y="Faixa",
                    color="Modo",
                    orientation="h",
                    title="Curva de Escolha Modal por Faixa de Distância",
                    color_discrete_map=MODO_CORES,
                )
                fig_fx.update_layout(barmode="stack", height=340, legend=dict(orientation="h", y=-0.24), margin=dict(l=10, r=10, t=38, b=10))
                st.plotly_chart(fig_fx, use_container_width=True)

        # Decomposição Base IBGE vs Excedente POIs por Bairro
        st.markdown("#### Decomposição Demográfica (IBGE) vs. Atração por Polos (POIs)")
        dz_ord = df_zonas_at.sort_values("atracao_sintetica_total", ascending=False).head(30)
        fig_dec = go.Figure()
        fig_dec.add_trace(go.Bar(name="Base Demográfica (IBGE)", x=dz_ord["zona"], y=dz_ord["base_demografica"], marker_color=GOIA_NAVY))
        fig_dec.add_trace(go.Bar(name="Excedente POIs (Comércio/Saúde/Ensino)", x=dz_ord["zona"], y=dz_ord["excedente_pois"], marker_color=GOIA_GOLD))
        fig_dec.update_layout(barmode="stack", height=410, xaxis_tickangle=-35, yaxis_title="Viagens / dia", legend=dict(orientation="h", y=1.10))
        st.plotly_chart(fig_dec, use_container_width=True)

        tab_z = df_zonas_at[["zona", "grupo", "populacao", "base_demografica", "excedente_pois", "atracao_sintetica_total", "share_poi_pct"]].copy()
        for m_nome, m_df in div_modal_at["matrizes_modais"].items():
            tab_z[f"Atração {m_nome}"] = m_df.sum(axis=0).reindex(tab_z["zona"]).fillna(0).astype(int).to_numpy()
        tab_z = tab_z.rename(
            columns={
                "zona": "Bairro / ZT",
                "grupo": "Setor / Regional",
                "populacao": "População",
                "base_demografica": "Base IBGE",
                "excedente_pois": "Excedente POIs",
                "atracao_sintetica_total": "Atração Total",
                "share_poi_pct": "Share POI (%)",
            }
        ).sort_values("Atração Total", ascending=False)
        st.dataframe(tab_z, use_container_width=True, hide_index=True)


# ------------------------------------------
# ABA 4: MATRIZ O/D & EXPORTAÇÃO (GERAL + 4 MODOS + VALIDAÇÃO PDDU)
# ------------------------------------------
with tab_matriz:
    if _exigir_base_pronta():
        st.subheader(f"4. Matriz Origem-Destino (Geral e 4 Modos) — {ctx['cidade_nome']}/{ctx['uf']}")

        c_ms, c_hm = st.columns([1.3, 1.7])
        with c_ms:
            modo_tab = st.selectbox("Visualizar Matriz:", options=["Geral", "Auto", "Moto", "Transporte Público", "Transporte Ativo (A Pé)"])
        mat_exibir = matriz_od_at if modo_tab == "Geral" else div_modal_at["matrizes_modais"][modo_tab]
        with c_hm:
            max_hm = min(25, len(mat_exibir))
            n_hm = st.slider("Zonas no Heatmap (por maior atração)", min(4, max_hm), max_hm, min(15, max_hm))

        top_z_hm = mat_exibir.sum(axis=0).sort_values(ascending=False).head(n_hm).index.tolist()
        fig_hm = px.imshow(
            mat_exibir.loc[top_z_hm, top_z_hm],
            color_continuous_scale=["#F8FAFC", "#93C5FD", GOIA_NAVY, GOIA_GOLD],
            aspect="auto",
            title=f"Mapa de Calor O/D — {modo_tab} (Top {n_hm} zonas)",
        )
        fig_hm.update_layout(height=450, margin=dict(l=10, r=10, t=40, b=10))
        st.plotly_chart(fig_hm, use_container_width=True)

        # Top 15 Corredores Bidirecionais
        st.markdown(f"#### Top 15 Corredores Bidirecionais ({modo_tab})")
        nomes_m = list(mat_exibir.index)
        arr_m = mat_exibir.to_numpy(dtype=float)
        arr_d = matriz_dist_at.reindex(index=nomes_m, columns=nomes_m).fillna(2.5).to_numpy(dtype=float)
        corr_rows = []
        for i in range(len(nomes_m)):
            for j in range(i + 1, len(nomes_m)):
                vb = int(round(arr_m[i, j] + arr_m[j, i]))
                if vb > 0:
                    corr_rows.append(
                        {
                            "Corredor Bidirecional": f"{nomes_m[i]} ↔ {nomes_m[j]}",
                            "Distância Média (km)": round((arr_d[i, j] + arr_d[j, i]) / 2.0, 2),
                            f"Viagens/dia ({modo_tab})": vb,
                        }
                    )
        if corr_rows:
            st.dataframe(
                pd.DataFrame(corr_rows).sort_values(f"Viagens/dia ({modo_tab})", ascending=False).head(15),
                use_container_width=True,
                hide_index=True,
            )

        # Cruzamento com Corredores de Planos Anteriores (Art. 72 Barbalha ou tabela customizada)
        if ctx["extras"].get("tipo") == "barbalha" and not ctx["extras"]["df_art72"].empty:
            st.markdown("#### ⚖️ Validação dos Corredores Prioritários do PDDU 2025 (Art. 72 — Barbalha)")
            st.dataframe(ctx["extras"]["df_art72"], use_container_width=True, hide_index=True)

        df_val_prev = avaliar_corredores_plano_anterior(df_pares_at, proj_at["df_corredores_pddu"])
        if not df_val_prev.empty:
            st.markdown("#### ⚖️ Validação dos Corredores do Plano Diretor / PlanMob Anterior")
            st.dataframe(df_val_prev, use_container_width=True, hide_index=True)

        with st.expander("📋 Ver Tabela Completa da Matriz O/D"):
            st.dataframe(mat_exibir, use_container_width=True)

        slug = ctx["cidade_nome"].replace(" ", "_")
        st.markdown("#### 📥 Exportação de Matrizes em CSV (Excel / QGIS / Visum)")
        e1, e2, e3, e4, e5 = st.columns(5)
        e1.download_button("📥 Geral", matriz_od_at.to_csv().encode("utf-8-sig"), f"GoIA_OD_{slug}_Geral.csv", "text/csv", use_container_width=True)
        e2.download_button("🚗 Auto", div_modal_at["matrizes_modais"]["Auto"].to_csv().encode("utf-8-sig"), f"GoIA_OD_{slug}_Auto.csv", "text/csv", use_container_width=True)
        e3.download_button("🏍️ Moto", div_modal_at["matrizes_modais"]["Moto"].to_csv().encode("utf-8-sig"), f"GoIA_OD_{slug}_Moto.csv", "text/csv", use_container_width=True)
        e4.download_button("🚌 Transp. Público", div_modal_at["matrizes_modais"]["Transporte Público"].to_csv().encode("utf-8-sig"), f"GoIA_OD_{slug}_TP.csv", "text/csv", use_container_width=True)
        e5.download_button("🚶 Ativo / A Pé", div_modal_at["matrizes_modais"]["Transporte Ativo (A Pé)"].to_csv().encode("utf-8-sig"), f"GoIA_OD_{slug}_Ativo.csv", "text/csv", use_container_width=True)


# ------------------------------------------
# ABA 5: PLANO DE MOBILIDADE MODULAR (5 SUB-MÓDULOS + ACB + PROJETO DE LEI)
# ------------------------------------------
with tab_planmob:
    if _exigir_base_pronta():
        st.subheader(f"5. Plano de Mobilidade Urbana (PlanMob) — {perfil_at.municipio}/{perfil_at.uf}")

        with st.expander("⚙️ Ajustar Premissas de Prognóstico e Taxa Social da ACB", expanded=False):
            p1, p2, p3, p4 = st.columns(4)
            pm_ano = p1.number_input("Ano Base", 2024, 2035, int(perfil_at.ano_base), 1)
            pm_c_pop = p2.slider("Crescimento Pop. (% a.a.)", 0.3, 3.5, float(perfil_at.taxa_cresc_pop_aa), 0.05)
            pm_c_pib = p3.slider("Crescimento PIB Otimista (% a.a.)", 1.0, 5.0, float(perfil_at.taxa_cresc_pib_aa), 0.10)
            pm_taxa_acb = p4.slider("Taxa Social Desconto ACB (% a.a.)", 5.0, 12.0, 8.5, 0.5, help="Referência BID / Projetos Públicos Brasil: 8,0% a 10,0% a.a.")

        tot_ms = max(sum(div_modal_at["totais_modais"].values()), 1)
        perfil_eff = PerfilMunicipioPlanMob(
            municipio=perfil_at.municipio,
            uf=perfil_at.uf,
            regiao_metropolitana=perfil_at.regiao_metropolitana,
            ano_base=int(pm_ano),
            populacao_base=int(perfil_at.populacao_base),
            area_km2=perfil_at.area_km2,
            taxa_cresc_pop_aa=float(pm_c_pop),
            taxa_cresc_pib_aa=float(pm_c_pib),
            frota_total=int(perfil_at.frota_total),
            pct_motos_frota=float(perfil_at.pct_motos_frota),
            pct_autos_frota=float(perfil_at.pct_autos_frota),
            obitos_moto_pct=float(perfil_at.obitos_moto_pct),
            share_ativo=round(div_modal_at["totais_modais"]["Transporte Ativo (A Pé)"] / tot_ms * 100.0, 1),
            share_moto=round(div_modal_at["totais_modais"]["Moto"] / tot_ms * 100.0, 1),
            share_auto=round(div_modal_at["totais_modais"]["Auto"] / tot_ms * 100.0, 1),
            share_tp=round(div_modal_at["totais_modais"]["Transporte Público"] / tot_ms * 100.0, 1),
            notas_legais=perfil_at.notas_legais,
            planos_setoriais_resumo=perfil_at.planos_setoriais_resumo,
            temas_setoriais=perfil_at.temas_setoriais,
        )

        diag_pm = diagnosticar_od_para_planmob(df_zonas_at, df_pares_at, perfil_eff)
        df_prog_pm = gerar_prognostico_planmob(perfil_eff, float(tot_viagens_at), diag_pm["viagens_externas_est"])
        df_eixos_pm = gerar_eixos_e_orcamento_planmob(perfil_eff, diag_pm)
        acb_pm = calcular_acb_planmob(
            perfil_eff, df_prog_pm, df_eixos_pm, taxa_desconto_aa=float(pm_taxa_acb), renda_media_rs=ctx["renda_media_mun"]
        )

        st_diag, st_prog, st_prop, st_acb, st_minuta = st.tabs(
            [
                "5.1 Diagnóstico",
                "5.2 Prognóstico (5/10/20a)",
                "5.3 Proposições (8 Eixos)",
                "5.4 Análise Custo-Benefício (ACB)",
                "5.5 Minuta Final & Lei",
            ]
        )

        with st_diag:
            dc1, dc2 = st.columns(2)
            with dc1:
                st.markdown("##### Principais Polos Atratores (POIs / Uso do Solo)")
                for p_n in diag_pm["top_atratores"]:
                    st.markdown(f"- **{p_n}**")
            with dc2:
                st.markdown("##### Principais Bairros Geradores / Dormitório")
                for d_n in diag_pm["bairros_dormitorio"]:
                    st.markdown(f"- **{d_n}**")
            st.markdown("##### Alertas Diagnósticos Prioritários")
            for al in diag_pm["alertas_criticos"]:
                st.warning(f"🔎 {al}")
            if perfil_eff.temas_setoriais or perfil_eff.planos_setoriais_resumo:
                st.info(
                    f"**Linha de Base de Planos Anteriores:** {perfil_eff.temas_setoriais}\n\n"
                    f"{perfil_eff.planos_setoriais_resumo[:900]}"
                )

        with st_prog:
            fig_sat = px.line(
                df_prog_pm,
                x="Ano",
                y="Malha Saturada (%)",
                color="Cenário",
                markers=True,
                title=f"Evolução da Saturação Viária ({perfil_eff.ano_base}–{perfil_eff.ano_base + 20})",
                color_discrete_map={
                    "Base Atual": GOIA_NAVY,
                    "Tendencial (Sem Plano)": GOIA_GOLD,
                    "Otimista (Sem Plano)": "#DC2626",
                    "Com PlanMob (Meta)": "#10B981",
                },
            )
            fig_sat.update_layout(height=360, legend=dict(orientation="h", y=-0.22))
            st.plotly_chart(fig_sat, use_container_width=True)
            st.dataframe(df_prog_pm, use_container_width=True, hide_index=True)

        with st_prop:
            capex_tot = float(df_eixos_pm["Custo Estimado (R$)"].sum())
            st.metric("Investimento Total Estimado nos 8 Eixos (20 anos)", fmt_brl(capex_tot), delta=f"≈ {fmt_brl(capex_tot / 20.0)} / ano")
            fig_cap = px.bar(
                df_eixos_pm.sort_values("Custo Estimado (R$)", ascending=True),
                x="Custo Estimado (R$)",
                y="Eixo",
                orientation="h",
                text="Participação CAPEX (%)",
                color="Custo Estimado (R$)",
                color_continuous_scale=["#1E40AF", GOIA_GOLD],
            )
            fig_cap.update_traces(texttemplate="%{text:.1f}%", textposition="outside")
            fig_cap.update_layout(height=340, showlegend=False, coloraxis_showscale=False)
            st.plotly_chart(fig_cap, use_container_width=True)
            st.dataframe(df_eixos_pm, use_container_width=True, hide_index=True)

        with st_acb:
            st.markdown(f"##### Avaliação Socioeconômica (Padrão BID / IPEA / ANTP • Taxa de Desconto `{acb_pm['taxa_desconto_aa']:.1f}% a.a.`)")
            ac1, ac2, ac3, ac4 = st.columns(4)
            ac1.metric("VPL Econômico (20a)", f"R$ {fmt_dec(acb_pm['vpl'] / 1e6, 1)} Mi", delta="Viável ✅" if acb_pm["vpl"] > 0 else "Revisar")
            ac2.metric("Razão Benefício / Custo (B/C)", fmt_dec(acb_pm["bc_ratio"], 2), delta="Meta BID > 1,20")
            tir_lbl = f"{fmt_dec(acb_pm['tir_pct'], 1)}% a.a." if acb_pm["tir_pct"] is not None else "N/A"
            ac3.metric("TIR Econômica", tir_lbl, delta=f"Payback: {acb_pm['payback_anos']} anos" if acb_pm["payback_anos"] else "Payback > 20a")
            ac4.metric("Impacto Social (20a)", f"~{acb_pm['vidas_salvas_20a']} vidas salvas", delta=f"-{fmt_int(acb_pm['tco2_evitadas_20a'])} tCO₂")

            ag1, ag2 = st.columns([1.3, 1.0])
            with ag1:
                df_fl_acb = acb_pm["df_fluxo_anual"]
                fig_acb = go.Figure()
                fig_acb.add_trace(go.Bar(name="CAPEX + OPEX", x=df_fl_acb["Ano"], y=-df_fl_acb["CAPEX + OPEX (R$)"], marker_color="#DC2626"))
                fig_acb.add_trace(go.Bar(name="Benefícios Sociais", x=df_fl_acb["Ano"], y=df_fl_acb["Benefício Total (R$)"], marker_color="#10B981"))
                fig_acb.add_trace(go.Scatter(name="VP Líquido Acumulado", x=df_fl_acb["Ano"], y=df_fl_acb["VP Acumulado (R$)"], line=dict(color=GOIA_NAVY, width=3)))
                fig_acb.update_layout(barmode="relative", title="Fluxo Econômico Anual e VP Acumulado (20 anos)", height=360, legend=dict(orientation="h", y=-0.22))
                st.plotly_chart(fig_acb, use_container_width=True)
            with ag2:
                df_ben_comp = pd.DataFrame(
                    [
                        {"Parcela": "Economia de Tempo (VOT)", "Valor Presente (R$)": acb_pm["vp_vot"]},
                        {"Parcela": "Segurança Viária (IPEA)", "Valor Presente (R$)": acb_pm["vp_seguranca"]},
                        {"Parcela": "Custos Veiculares (VOC) + CO₂", "Valor Presente (R$)": acb_pm["vp_voc_co2"]},
                    ]
                )
                fig_pie = px.pie(
                    df_ben_comp,
                    names="Parcela",
                    values="Valor Presente (R$)",
                    hole=0.45,
                    title="Composição dos Benefícios (VP)",
                    color_discrete_sequence=[GOIA_NAVY, GOIA_GOLD, GOIA_TEAL],
                )
                fig_pie.update_layout(height=360, legend=dict(orientation="h", y=-0.18))
                st.plotly_chart(fig_pie, use_container_width=True)

            with st.expander("📋 Ver Fluxo de Caixa Econômico Ano a Ano (20 anos)"):
                st.dataframe(acb_pm["df_fluxo_anual"], use_container_width=True, hide_index=True)

        with st_minuta:
            md_min = exportar_minuta_markdown(perfil_eff, diag_pm, df_prog_pm, df_eixos_pm, acb=acb_pm)
            html_min = exportar_minuta_html_a4(perfil_eff, diag_pm, df_prog_pm, df_eixos_pm, acb=acb_pm)
            lei_md = gerar_minuta_projeto_lei(perfil_eff, df_eixos_pm, acb=acb_pm)
            slug_pm = perfil_eff.municipio.replace(" ", "_")

            st.markdown("#### 📥 Entregáveis Consolidados Prontos para Prefeitura / Câmara / BID")
            b1, b2, b3, b4, b5 = st.columns(5)
            b1.download_button("📄 Caderno A4 (.HTML→PDF)", html_min.encode("utf-8-sig"), f"Sumario_PlanMob_{slug_pm}.html", "text/html", use_container_width=True)
            b2.download_button("📝 Minuta Completa (.MD)", md_min.encode("utf-8-sig"), f"Minuta_PlanMob_{slug_pm}.md", "text/markdown", use_container_width=True)
            b3.download_button("⚖️ Projeto de Lei (.MD)", lei_md.encode("utf-8-sig"), f"Projeto_Lei_PlanMob_{slug_pm}.md", "text/markdown", use_container_width=True)
            b4.download_button("💹 Fluxo ACB (.CSV)", acb_pm["df_fluxo_anual"].to_csv(index=False).encode("utf-8-sig"), f"PlanMob_ACB_{slug_pm}.csv", "text/csv", use_container_width=True)
            b5.download_button("💰 8 Eixos CAPEX (.CSV)", df_eixos_pm.to_csv(index=False).encode("utf-8-sig"), f"PlanMob_8Eixos_{slug_pm}.csv", "text/csv", use_container_width=True)

            with st.expander("⚖️ Pré-visualizar Minuta do Projeto de Lei Municipal (PNMU)"):
                st.markdown(lei_md)


# ------------------------------------------
# ABA 6: METODOLOGIA GERAL
# ------------------------------------------
with tab_metodo:
    st.subheader("6. Arquitetura Metodológica Replicável — GoIA / SAD-OD & PlanMob v1.0")
    st.markdown(
        """
        A plataforma **GoIA** elimina o gargalo de tempo e custo na elaboração de Matrizes Origem-Destino e Planos de Mobilidade
        integrando **dados abertos oficiais**, **geotecnologia** e **modelagem gravitacional e econômica auditável**:
        """
    )
    m1, m2 = st.columns(2)
    with m1:
        st.markdown(
            """
            #### Esteira de 6 Etapas (Replicável aos 184 Municípios do Ceará)
            1. **Base Oficial (IBGE + SENATRAN + Planos Anteriores):** População Censo 2022, malha municipal oficial, frota motorizada e linha de base documental (PDDU/PlanMob).
            2. **Zoneamento Híbrido (OpenStreetMap + Polígonos Voronoi IBGE):** Extração automática de bairros/distritos reais e geração de células Voronoi recortadas pelo limite municipal.
            3. **Atração e Impedância (Google Places + Google Routes API v2):** POIs ponderados por popularidade (`userRatingCount`) e matriz real de distância/tempo viário (com cache persistente).
            4. **Matriz O/D Furness & Divisão Modal por Cidade:** Parâmetros comportamentais calibrados em Fortaleza (PASFOR) adaptados automaticamente ao porte urbano, frota local e distâncias de cada município.
            5. **Prognóstico 5/10/20 anos & Proposições (8 Eixos):** Dimensionamento físico e orçamentário nos 8 Eixos Temáticos padrão PNMU/BID.
            6. **Análise Custo-Benefício (ACB) & Minuta de Lei:** VPL, TIR, Razão B/C, Payback Social (VOT + Segurança IPEA + VOC/CO₂) e Minuta de Projeto de Lei Municipal.
            """
        )
    with m2:
        st.markdown("#### Formulação Matemática & Benchmarks Empíricos")
        st.latex(r"A_j = \alpha \cdot \text{Pop}_j + \sum_{k=1}^{5} \beta_k \cdot \text{POI}_{j,k} + \beta_r \sum \ln(1 + \text{ratings}_j)")
        st.latex(r"T_{ij} = a_i \, O_i \, b_j \, D_j \, c_{ij}^{-\gamma} \quad \text{e} \quad P_{ij,m} = \frac{e^{U_{ij,m}}}{\sum_{k=1}^{4} e^{U_{ij,k}}}")
        st.latex(r"\text{VPL} = \sum_{t=1}^{20} \frac{(\text{VOT}_t + \text{Seg}_t + \text{VOC}_t) - (\text{CAPEX}_t + \text{OPEX}_t)}{(1 + r)^t}")
        st.markdown(
            """
            - **Validação Fortaleza (PASFOR):** **$R^2 = 0{,}8233$** | RMSE = **1.108** vs. **3.123** só IBGE (**-64% de erro**).
            - **Piloto Replicado Barbalha (43 ZTs):** **175 chamadas Places** (`181` POIs válidos IBGE) + **1.806 rotas reais Google** → `169.256` viag/dia, 8 Eixos (`R$ 193,1 Mi`) e validação direta do Art. 72 do PDDU 2025.
            """
        )


# ------------------------------------------
# ABAS TÉCNICAS (OCULTAS POR PADRÃO)
# ------------------------------------------
if mostrar_modo_tecnico:
    tab_val_tec, tab_api_tec = abas[6], abas[7]

    with tab_val_tec:
        st.subheader("🔬 Auditoria Técnica — Validação Fortaleza (PASFOR Domiciliar & Telefonia Vivo)")
        res_fv = simular_od_fortaleza(
            df_bairros=df_bairros_fort,
            df_od_pasfor=df_od_pasfor_fort,
            escopo="Piloto 10 Bairros" if cod_ibge_at != "2304400" else fort_escopo,
            regionais_filtro=fort_regionais if cod_ibge_at == "2304400" else None,
            taxa_basal=taxa_basal,
            gamma=GAMMA_PILOTO_REF if cod_ibge_at != "2304400" else gamma_val,
            fator_circuidade=fator_circuidade,
        )
        mh, mp = res_fv["metricas_hibrido"], res_fv["metricas_so_ibge"]
        v1, v2, v3, v4 = st.columns(4)
        v1.metric("R² Híbrido GoIA", fmt_dec(mh["r2"], 4), delta=f"Só IBGE: {fmt_dec(mp['r2'], 4)}")
        v2.metric("RMSE Híbrido", f"{fmt_int(mh['rmse'])} viag/par", delta=f"Só IBGE: {fmt_int(mp['rmse'])}")
        v3.metric("MAE", f"{fmt_int(mh['mae'])} viag/par")
        v4.metric("GEH < 10", f"{fmt_dec(mh['geh_lt_10_pct'], 1)}%")

        fig_sc = px.scatter(
            res_fv["df_pares"].head(500),
            x="real_pasfor",
            y="sintetico_goia",
            hover_data=["origem", "destino", "dist_km"],
            title="Dispersão Par a Par: Real PASFOR vs. Sintético GoIA",
            color_discrete_sequence=[GOIA_NAVY],
        )
        mx_s = float(max(res_fv["df_pares"]["real_pasfor"].max(), res_fv["df_pares"]["sintetico_goia"].max()))
        fig_sc.add_trace(go.Scatter(x=[0, mx_s], y=[0, mx_s], mode="lines", line=dict(color=GOIA_GOLD, dash="dash"), name="Identidade 1:1"))
        fig_sc.update_layout(height=400)
        st.plotly_chart(fig_sc, use_container_width=True)

        c_pas = calcular_curva_concentracao(df_bairros_fort["atracao_pasfor"].to_numpy())
        c_viv = calcular_curva_concentracao(dados_vivo[1]["atracao_total"].to_numpy())
        fig_cc = go.Figure()
        fig_cc.add_trace(go.Scatter(x=c_pas["pct_zonas"], y=c_pas["pct_viagens"], name="PASFOR (119 Bairros)", line=dict(color=GOIA_NAVY, width=3)))
        fig_cc.add_trace(go.Scatter(x=c_viv["pct_zonas"], y=c_viv["pct_viagens"], name="Telefonia Vivo (138 Zonas)", line=dict(color=GOIA_GOLD, width=3, dash="dash")))
        fig_cc.update_layout(title="Triangulação Espacial: Curva de Concentração (PASFOR vs. Vivo)", xaxis_title="% Zonas", yaxis_title="% Viagens", height=350)
        st.plotly_chart(fig_cc, use_container_width=True)

    with tab_api_tec:
        st.subheader("🌐 Painel Técnico — Google Maps Platform (Places API New + Routes API v2)")
        ck1, ck2 = st.columns([2.2, 1.0])
        with ck1:
            st.session_state["google_api_key_manual"] = st.text_input(
                "Chave Google Maps API (opcional se já cadastrada em Streamlit Secrets)",
                value=st.session_state["google_api_key_manual"],
                type="password",
            )
        with ck2:
            st.markdown("<div style='height:27px;'></div>", unsafe_allow_html=True)
            if st.button("🔌 Testar Places + Routes", use_container_width=True, disabled=not bool(get_google_key())):
                res_t = GoogleMapsClient(api_key=get_google_key()).testar_conexao()
                st.write("Places API (New):", "✅ " + res_t["places_msg"] if res_t["places_ok"] else "❌ " + res_t["places_msg"])
                st.write("Routes API v2:", "✅ " + res_t["routes_msg"] if res_t["routes_ok"] else "❌ " + res_t["routes_msg"])

        cli_info = GoogleMapsClient(api_key=get_google_key())
        st.info(
            f"**Cache Local Persistente (`dados/cache_google_apis.json`):** "
            f"**{len(cli_info.cache.get('places', {}))}** consultas Places e "
            f"**{len(cli_info.cache.get('routes', {}))}** pares Routes armazenados."
        )

st.markdown("---")
st.caption("💡 GoIA — Tecnologia Aplicada à Gestão | SAD-OD & PlanMob v1.1 (184 Municípios do Ceará • IBGE Censo 2022 + SENATRAN 2024 + IBGE MUNIC + Google APIs + ACB BID)")
