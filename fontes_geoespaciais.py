"""
GoIA / SAD-OD v1.1 — Fontes Geoespaciais Oficiais (IBGE Censo 2022: Bairros N102 + Distritos N10
+ Setores Urbanos CD2022), Frota Real SENATRAN 2024, Perfil IBGE MUNIC, Divisão Modal por Cidade
e Persistência de Projetos (.goia.json).

Dependências leves (zero GDAL/Shapely): apenas numpy, pandas, scipy e requests.
"""

from __future__ import annotations

import gzip
import json
import math
from datetime import datetime
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import requests
from scipy.spatial import Voronoi

from ibge_api import (
    _extrair_aneis_geojson,
    _ponto_em_anel,
    consultar_bairros_sidra_ibge,
    extrair_centroide_e_bbox_geojson,
    gerar_grade_zonas_ibge,
)

DADOS_DIR = Path(__file__).resolve().parent / "dados"
OVERPASS_URLS = (
    "https://overpass-api.de/api/interpreter",
    "https://overpass.kumi.systems/api/interpreter",
)


# ==========================================
# 1. CATÁLOGO OFICIAL DOS 184 MUNICÍPIOS DO CEARÁ
# ==========================================

def carregar_catalogo_ceara(dados_dir: Path = DADOS_DIR) -> pd.DataFrame:
    """
    Carrega o catálogo oficial dos 184 municípios do Ceará:
      - IBGE Censo 2022 (População Total, % Urbana real, Área km², Bairros N102 e Distritos N10)
      - IBGE Pesquisa 22 / SENATRAN 2024 (Frota real: Total, Motos, Autos, Ônibus e Caminhões)
      - IBGE MUNIC (Plano Diretor, PlanMob, Conselho, Fundo e Passe Livre PCD)
    """
    path = dados_dir / "ceara_184_municipios.csv"
    df = pd.read_csv(path, encoding="utf-8", dtype={"cod_ibge": str})
    for col in [
        "pop_censo_2022",
        "pct_urbana_est",
        "area_km2",
        "frota_est",
        "frota_motos_2024",
        "frota_autos_2024",
        "frota_onibus_2024",
        "frota_caminhoes_2024",
        "pct_motos_frota",
        "pct_autos_frota",
        "renda_media_rs",
        "obitos_moto_pct",
        "tem_tp_regular",
        "qtd_bairros_ibge",
        "qtd_distritos_ibge",
    ]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0.0)
    for col_txt in [
        "munic_plano_diretor",
        "munic_planmob",
        "munic_conselho_transp",
        "munic_fundo_transp",
        "munic_passe_livre_pcd",
        "tipo_base_zonas",
    ]:
        if col_txt in df.columns:
            df[col_txt] = df[col_txt].fillna("Sem informação").astype(str)
    return df


# ==========================================
# 1B. BASE OFICIAL DE BAIRROS, DISTRITOS E MANCHAS URBANAS — IBGE CENSO 2022
# ==========================================

@lru_cache(maxsize=2)
def _carregar_zonas_ibge_ceara_raw(gz_path_str: str) -> Dict[str, Any]:
    with gzip.open(gz_path_str, "rt", encoding="utf-8") as f:
        return json.load(f)


def carregar_base_zonas_ibge_ceara(dados_dir: Path = DADOS_DIR) -> Dict[str, Any]:
    """Carrega a malha compactada oficial do IBGE Censo 2022 (184 municípios do Ceará, ~279 KB)."""
    gz_path = dados_dir / "ceara_zonas_ibge_2022.json.gz"
    if not gz_path.exists():
        return {}
    return _carregar_zonas_ibge_ceara_raw(str(gz_path.resolve()))


def _montar_geojson_ibge(poligonos_raw: List[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    features: List[Dict[str, Any]] = []
    for p in poligonos_raw or []:
        coords = p.get("coords")
        if not coords or len(coords) < 4:
            continue
        features.append(
            {
                "type": "Feature",
                "properties": {
                    "camada": p.get("camada", "bairro_ibge_2022"),
                    "zona": p.get("zona", ""),
                    "populacao": int(p.get("populacao", 0)),
                },
                "geometry": {"type": "Polygon", "coordinates": [coords]},
            }
        )
    if not features:
        return None
    return {"type": "FeatureCollection", "features": features}


def carregar_zoneamento_oficial_ibge(
    cod_ibge: str,
    renda_media_mun: float = 2000.0,
    incluir_rurais: bool = True,
    max_zonas: int = 45,
    geojson_municipio: Optional[Dict[str, Any]] = None,
    dados_dir: Path = DADOS_DIR,
) -> Dict[str, Any]:
    """
    Carrega o zoneamento oficial IBGE Censo 2022 (zero dependência de Overpass OSM):
      - Camada 1 (101 municípios do CE com bairros formalizados): Bairros oficiais N102 com
        população censitária exata e polígonos oficiais do IBGE + Distritos oficiais N10.
      - Camada 2 (83 municípios menores do CE): Manchas urbanas reais dos Setores Censitários
        CD2022 + Distritos oficiais N10 com população censitária exata.
    """
    cod7 = str(cod_ibge).strip()
    base = carregar_base_zonas_ibge_ceara(dados_dir=dados_dir)
    entry = base.get(cod7)

    if not entry:
        return {
            "ok": False,
            "df_zonas": pd.DataFrame(),
            "geojson": geojson_municipio,
            "tipo_base": "indisponivel",
            "msg": f"Município {cod7} não encontrado na malha pré-processada do Ceará.",
        }

    zonas_raw = list(entry.get("zonas") or [])
    poligonos_raw = list(entry.get("poligonos") or [])
    tipo_base = str(entry.get("tipo_base", "bairros_ibge_2022"))
    qtd_bairros = int(entry.get("qtd_bairros_ibge", 0))
    qtd_dists = int(entry.get("qtd_distritos_ibge", 0))

    if not incluir_rurais:
        urbanas = [z for z in zonas_raw if str(z.get("situacao", "")).lower() == "urbana"]
        if len(urbanas) >= 3:
            zonas_raw = urbanas

    # Se exceder max_zonas (ex.: cidades muito grandes com >45 bairros), preserva os maiores bairros
    if len(zonas_raw) > max_zonas:
        mantidas = zonas_raw[: max_zonas - 1]
        resto = zonas_raw[max_zonas - 1 :]
        pop_resto = sum(int(r.get("populacao", 0)) for r in resto)
        lat_r = float(np.mean([float(r["lat"]) for r in resto]))
        lon_r = float(np.mean([float(r["lon"]) for r in resto]))
        mantidas.append(
            {
                "zona": f"ZT-{max_zonas:02d} Demais Setores/Bairros ({len(resto)})",
                "distrito": str(entry.get("municipio", "")),
                "situacao": "Urbana/Distrital",
                "populacao": max(100, pop_resto),
                "lat": round(lat_r, 5),
                "lon": round(lon_r, 5),
                "origem": "IBGE CD2022 (agregado)",
            }
        )
        zonas_raw = mantidas

    # Estima gradiente espacial de renda e score inicial de POIs com base na centralidade urbana
    urbanas_pts = [z for z in zonas_raw if str(z.get("situacao", "")).lower() == "urbana"]
    base_c = urbanas_pts if len(urbanas_pts) >= 2 else zonas_raw
    c_lat = float(np.median([float(z["lat"]) for z in base_c]))
    c_lon = float(np.median([float(z["lon"]) for z in base_c]))
    pop_total = max(1, sum(int(z.get("populacao", 0)) for z in zonas_raw))

    linhas: List[Dict[str, Any]] = []
    for idx, z in enumerate(zonas_raw, start=1):
        nome_z = str(z["zona"])
        eh_centro = "centro" in nome_z.lower() or idx == 1
        eh_urb = str(z.get("situacao", "")).lower() == "urbana"
        lat_f, lon_f = float(z["lat"]), float(z["lon"])
        dist_c = math.hypot((lat_f - c_lat) * 111.32, (lon_f - c_lon) * 110.0)
        pop_z = max(50, int(z.get("populacao", 0)))

        fator_renda = 1.32 if eh_centro else (1.06 if (eh_urb and dist_c < 2.2) else (0.94 if eh_urb else 0.72))
        peso_centralidade = 3.2 if eh_centro else (1.45 if (eh_urb and dist_c < 2.0) else (0.95 if eh_urb else 0.45))
        score_poi = round((pop_z * 0.28 + 380.0 * (pop_total / 50000.0)) * peso_centralidade, 0)

        linhas.append(
            {
                "zona": nome_z,
                "distrito": str(z.get("distrito", entry.get("municipio", ""))),
                "situacao": str(z.get("situacao", "Urbana")),
                "populacao": pop_z,
                "lat": round(lat_f, 5),
                "lon": round(lon_f, 5),
                "renda_media_rs": round(max(1100.0, renda_media_mun * fator_renda), 0),
                "score_pois_ref": score_poi,
                "origem": str(z.get("origem", "IBGE Censo 2022")),
            }
        )

    df_z = pd.DataFrame(linhas)[
        ["zona", "distrito", "situacao", "populacao", "lat", "lon", "renda_media_rs", "score_pois_ref", "origem"]
    ]

    # GeoJSON oficial IBGE Censo 2022 (bairros oficiais ou distritos + Voronoi urbano)
    zonas_set = set(df_z["zona"].tolist())
    polys_filtrados = [
        p for p in poligonos_raw
        if p.get("camada") == "distrito_ibge_2022" or p.get("zona") in zonas_set
    ]
    geo_ibge = _montar_geojson_ibge(polys_filtrados)
    if tipo_base == "setores_distritos_ibge_2022":
        # Enriquecer polígonos oficiais de distritos com células Voronoi dos clusters urbanos da sede
        geo_vor = gerar_poligonos_voronoi_ibge(df_z, geo_ibge or geojson_municipio)
        if geo_vor and geo_vor.get("features"):
            geo_ibge = geo_vor

    if tipo_base == "bairros_ibge_2022":
        msg = (
            f"Base oficial IBGE Censo 2022 carregada: {len(df_z)} zonas "
            f"({qtd_bairros} bairros oficiais N102 + distritos N10), "
            f"população censitária exata de {pop_total:,} hab. e polígonos oficiais IBGE."
        ).replace(",", ".")
    else:
        msg = (
            f"Base oficial IBGE Censo 2022 carregada: {len(df_z)} zonas "
            f"(manchas urbanas dos Setores Censitários CD2022 + {qtd_dists} distritos oficiais N10), "
            f"população censitária exata de {pop_total:,} hab."
        ).replace(",", ".")

    return {
        "ok": True,
        "df_zonas": df_z,
        "geojson": geo_ibge or geojson_municipio,
        "tipo_base": tipo_base,
        "msg": msg,
    }


# ==========================================
# 2. BUSCA DE BAIRROS REAIS NO OPENSTREETMAP (OVERPASS API)
# ==========================================

def buscar_bairros_osm(
    bbox: Dict[str, float],
    geojson_municipio: Optional[Dict[str, Any]] = None,
    max_bairros: int = 32,
    timeout: int = 20,
) -> Dict[str, Any]:
    """
    Consulta bairros, distritos e localidades reais no OpenStreetMap (Overpass API) dentro do
    bounding box oficial do IBGE e aplica recorte Point-in-Polygon pelo polígono municipal.
    """
    s, w, n, e = bbox["min_lat"], bbox["min_lon"], bbox["max_lat"], bbox["max_lon"]
    query = (
        f"[out:json][timeout:18];("
        f'node["place"~"^(suburb|neighbourhood|quarter|borough|town|village)$"]({s:.5f},{w:.5f},{n:.5f},{e:.5f});'
        f'way["place"~"^(suburb|neighbourhood|quarter|borough)$"]({s:.5f},{w:.5f},{n:.5f},{e:.5f});'
        f");out center tags;"
    )

    data = None
    erro_ultimo = ""
    for url in OVERPASS_URLS:
        try:
            r = requests.post(
                url,
                data={"data": query},
                headers={"User-Agent": "GoIA-SAD-OD/1.0"},
                timeout=timeout,
            )
            if r.status_code == 200:
                data = r.json()
                break
            erro_ultimo = f"HTTP {r.status_code}"
        except Exception as exc:
            erro_ultimo = str(exc)

    if data is None:
        return {"ok": False, "bairros": pd.DataFrame(), "msg": f"Overpass OSM indisponível ({erro_ultimo})."}

    aneis = _extrair_aneis_geojson(geojson_municipio)
    prioridade_tipo = {
        "suburb": 1,
        "quarter": 2,
        "borough": 2,
        "neighbourhood": 3,
        "town": 4,
        "village": 5,
    }

    candidatos: List[Dict[str, Any]] = []
    for el in data.get("elements", []):
        tags = el.get("tags") or {}
        nome = str(tags.get("name", "")).strip()
        if not nome:
            continue
        lat = el.get("lat") if "lat" in el else (el.get("center") or {}).get("lat")
        lon = el.get("lon") if "lon" in el else (el.get("center") or {}).get("lon")
        if lat is None or lon is None:
            continue
        lat_f, lon_f = float(lat), float(lon)
        if aneis and not any(_ponto_em_anel(lon_f, lat_f, anel) for anel in aneis):
            continue
        tipo = str(tags.get("place", "neighbourhood"))
        candidatos.append(
            {
                "nome": nome,
                "tipo_osm": tipo,
                "prio": prioridade_tipo.get(tipo, 6),
                "lat": round(lat_f, 5),
                "lon": round(lon_f, 5),
            }
        )

    # Ordena por relevância (suburb/quarter antes de village) e deduplica por nome e proximidade (> 350 m)
    candidatos.sort(key=lambda x: (x["prio"], x["nome"]))
    unicos: List[Dict[str, Any]] = []
    nomes_vistos = set()
    for c in candidatos:
        key_n = c["nome"].lower()
        if key_n in nomes_vistos:
            continue
        muito_perto = any(
            math.hypot((c["lat"] - u["lat"]) * 111.32, (c["lon"] - u["lon"]) * 110.0) < 0.35
            for u in unicos
        )
        if muito_perto:
            continue
        nomes_vistos.add(key_n)
        unicos.append(c)
        if len(unicos) >= max_bairros:
            break

    df_osm = pd.DataFrame(unicos)
    return {
        "ok": True,
        "bairros": df_osm,
        "msg": f"{len(df_osm)} bairro(s)/localidade(s) reais encontrados no OpenStreetMap dentro do limite IBGE.",
    }


def montar_zonas_a_partir_osm_e_ibge(
    dados_ibge: Dict[str, Any],
    df_osm: pd.DataFrame,
    renda_media_mun: float = 2000.0,
    n_fallback: int = 10,
) -> pd.DataFrame:
    """
    Combina bairros reais encontrados no OpenStreetMap com a população oficial do IBGE Censo 2022.
    Se o OSM retornar poucos pontos (< 4), faz fallback elegante para a grade espacial IBGE.
    """
    if df_osm is None or len(df_osm) < 4:
        df_fb = gerar_grade_zonas_ibge(dados_ibge, n_zonas=n_fallback)
        if renda_media_mun > 0 and "renda_media_rs" in df_fb.columns:
            fator_r = renda_media_mun / max(float(df_fb["renda_media_rs"].mean()), 1.0)
            df_fb["renda_media_rs"] = np.round(df_fb["renda_media_rs"] * fator_r, 0)
        return df_fb

    municipio = dados_ibge.get("municipio") or "Município"
    pop_total = int(dados_ibge.get("populacao_censo_2022") or 50000)

    # Centro urbano estimado (prioriza nó chamado "Centro" ou mediana dos suburbs)
    suburbs = df_osm[df_osm["tipo_osm"].isin(["suburb", "quarter", "neighbourhood"])]
    base_c = suburbs if len(suburbs) >= 2 else df_osm
    c_lat = float(base_c["lat"].median())
    c_lon = float(base_c["lon"].median())

    linhas: List[Dict[str, Any]] = []
    for idx, row in enumerate(df_osm.itertuples(index=False), start=1):
        eh_centro = "centro" in row.nome.lower()
        eh_urbano = row.tipo_osm in ("suburb", "quarter", "borough", "neighbourhood")
        dist_c = math.hypot((row.lat - c_lat) * 111.32, (row.lon - c_lon) * 110.0)

        # Peso populacional realista: bairros urbanos têm maior densidade que povoados rurais
        peso_pop = 1.35 if eh_centro else (1.15 if eh_urbano else 0.45)
        # Gradiente suave de renda e score inicial de POIs (Centro e entorno imediato)
        fator_renda = 1.35 if eh_centro else (1.05 if dist_c < 2.5 else (0.90 if eh_urbano else 0.68))
        score_poi = (4200.0 if eh_centro else (1500.0 if dist_c < 2.0 else (850.0 if eh_urbano else 350.0))) * (
            pop_total / 75000.0
        )

        linhas.append(
            {
                "zona": f"ZT-{idx:02d} {row.nome}",
                "distrito": municipio if eh_urbano else row.nome,
                "situacao": "Urbana" if eh_urbano else "Rural/Distrital",
                "peso": peso_pop,
                "lat": round(float(row.lat), 5),
                "lon": round(float(row.lon), 5),
                "renda_media_rs": round(renda_media_mun * fator_renda, 0),
                "score_pois_ref": round(score_poi, 0),
            }
        )

    soma_p = sum(x["peso"] for x in linhas)
    for item in linhas:
        item["populacao"] = max(150, int(round(pop_total * item["peso"] / max(soma_p, 1e-6))))
        item.pop("peso", None)

    diff = pop_total - sum(x["populacao"] for x in linhas)
    linhas[0]["populacao"] = max(200, linhas[0]["populacao"] + diff)

    return pd.DataFrame(linhas)[
        ["zona", "distrito", "situacao", "populacao", "lat", "lon", "renda_media_rs", "score_pois_ref"]
    ]


# ==========================================
# 3. POLÍGONOS DE ZONEAMENTO (VORONOI RECORTADO PELO IBGE)
# ==========================================

def _clip_poligono_bbox(
    pts: List[Tuple[float, float]],
    min_x: float,
    max_x: float,
    min_y: float,
    max_y: float,
) -> List[Tuple[float, float]]:
    """Recorte exato Sutherland-Hodgman de um polígono contra o retângulo envolvente."""
    def clip_edge(poly: List[Tuple[float, float]], inside_fn, intersect_fn) -> List[Tuple[float, float]]:
        if not poly:
            return []
        out: List[Tuple[float, float]] = []
        s = poly[-1]
        for e in poly:
            e_in = inside_fn(e)
            s_in = inside_fn(s)
            if e_in:
                if not s_in:
                    out.append(intersect_fn(s, e))
                out.append(e)
            elif s_in:
                out.append(intersect_fn(s, e))
            s = e
        return out

    poly = list(pts)
    # Left (x >= min_x)
    poly = clip_edge(poly, lambda p: p[0] >= min_x, lambda a, b: (min_x, a[1] + (b[1] - a[1]) * (min_x - a[0]) / (b[0] - a[0] + 1e-12)))
    # Right (x <= max_x)
    poly = clip_edge(poly, lambda p: p[0] <= max_x, lambda a, b: (max_x, a[1] + (b[1] - a[1]) * (max_x - a[0]) / (b[0] - a[0] + 1e-12)))
    # Bottom (y >= min_y)
    poly = clip_edge(poly, lambda p: p[1] >= min_y, lambda a, b: (a[0] + (b[0] - a[0]) * (min_y - a[1]) / (b[1] - a[1] + 1e-12), min_y))
    # Top (y <= max_y)
    poly = clip_edge(poly, lambda p: p[1] <= max_y, lambda a, b: (a[0] + (b[0] - a[0]) * (max_y - a[1]) / (b[1] - a[1] + 1e-12), max_y))
    return poly


def gerar_poligonos_voronoi_ibge(
    df_zonas: pd.DataFrame,
    geojson_municipio: Optional[Dict[str, Any]] = None,
) -> Optional[Dict[str, Any]]:
    """
    Gera um FeatureCollection GeoJSON com células Voronoi fechadas para as zonas internas
    da cidade (recortadas ao bounding box do polígono IBGE + limite municipal como camada base).
    """
    if df_zonas is None or len(df_zonas) < 3:
        return geojson_municipio

    dz = df_zonas.copy()
    if "situacao" in dz.columns and (dz["situacao"].astype(str) != "Externa").sum() >= 3:
        dz = dz[dz["situacao"].astype(str) != "Externa"].reset_index(drop=True)

    pts = dz[["lon", "lat"]].to_numpy(dtype=float)
    bbox = extrair_centroide_e_bbox_geojson(geojson_municipio)
    if bbox:
        min_x, max_x = bbox["min_lon"], bbox["max_lon"]
        min_y, max_y = bbox["min_lat"], bbox["max_lat"]
    else:
        pad_x = max(0.015, float(pts[:, 0].max() - pts[:, 0].min()) * 0.25)
        pad_y = max(0.015, float(pts[:, 1].max() - pts[:, 1].min()) * 0.25)
        min_x, max_x = float(pts[:, 0].min()) - pad_x, float(pts[:, 0].max()) + pad_x
        min_y, max_y = float(pts[:, 1].min()) - pad_y, float(pts[:, 1].max()) + pad_y

    # Espelha pontos em torno do bbox para garantir regiões Voronoi finitas para todos os centróides
    dx = max(max_x - min_x, 0.02)
    dy = max(max_y - min_y, 0.02)
    espelhos = np.vstack(
        [
            pts,
            np.column_stack([2 * (min_x - dx) - pts[:, 0], pts[:, 1]]),
            np.column_stack([2 * (max_x + dx) - pts[:, 0], pts[:, 1]]),
            np.column_stack([pts[:, 0], 2 * (min_y - dy) - pts[:, 1]]),
            np.column_stack([pts[:, 0], 2 * (max_y + dy) - pts[:, 1]]),
        ]
    )

    features: List[Dict[str, Any]] = []
    # Inclui limite municipal oficial IBGE como primeira feição de referência
    if geojson_municipio and geojson_municipio.get("features"):
        for f in geojson_municipio["features"]:
            f_cp = json.loads(json.dumps(f))
            f_cp.setdefault("properties", {})["camada"] = "limite_municipal_ibge"
            features.append(f_cp)

    try:
        vor = Voronoi(espelhos)
        aneis_ibge = _extrair_aneis_geojson(geojson_municipio)
        for idx in range(len(pts)):
            reg_idx = vor.point_region[idx]
            verts = vor.regions[reg_idx]
            if not verts or -1 in verts:
                continue
            poly_raw = [(float(vor.vertices[v][0]), float(vor.vertices[v][1])) for v in verts]
            poly_clip = _clip_poligono_bbox(poly_raw, min_x, max_x, min_y, max_y)
            if len(poly_clip) < 3:
                continue

            # Suaviza vértices externos para permanecerem aderentes ao polígono IBGE (bisseção radial)
            if aneis_ibge:
                cx, cy = float(pts[idx, 0]), float(pts[idx, 1])
                ajustado: List[Tuple[float, float]] = []
                for vx, vy in poly_clip:
                    if any(_ponto_em_anel(vx, vy, anel) for anel in aneis_ibge):
                        ajustado.append((vx, vy))
                    else:
                        lo, hi = 0.0, 1.0
                        for _ in range(7):
                            mid = 0.5 * (lo + hi)
                            mx, my = cx + mid * (vx - cx), cy + mid * (vy - cy)
                            if any(_ponto_em_anel(mx, my, anel) for anel in aneis_ibge):
                                lo = mid
                            else:
                                hi = mid
                        ajustado.append((cx + lo * (vx - cx), cy + lo * (vy - cy)))
                poly_clip = ajustado

            ring = [[round(p[0], 5), round(p[1], 5)] for p in poly_clip]
            ring.append(ring[0])
            features.append(
                {
                    "type": "Feature",
                    "properties": {
                        "camada": "zt_voronoi",
                        "zona": str(dz.iloc[idx]["zona"]),
                        "populacao": int(dz.iloc[idx]["populacao"]) if "populacao" in dz.columns else 0,
                    },
                    "geometry": {"type": "Polygon", "coordinates": [ring]},
                }
            )
    except Exception:
        return geojson_municipio

    return {"type": "FeatureCollection", "features": features}


# ==========================================
# 4. DIVISÃO MODAL CALCULADA PARA CADA CIDADE (ANCORADA NO PILOTO FORTALEZA)
# ==========================================

def estimar_divisao_modal_cidade(
    populacao: int,
    frota_total: int,
    pct_motos_frota: float,
    pct_autos_frota: float,
    pct_urbana: float = 75.0,
    tem_tp_regular: bool = True,
) -> Dict[str, Any]:
    """
    Estima a divisão modal alvo `(auto, moto, tp, ativo)` específica de cada cidade a partir de:
      - Parâmetros comportamentais âncora do piloto Fortaleza (PASFOR: 37% Ativo, 28% TP, 19% Auto, 16% Moto);
      - Taxa real de motorização local (`autos/1.000 hab.` e `motos/1.000 hab.` — SENATRAN/IBGE);
      - Porte populacional e existência de sistema regular de transporte público coletivo.
    """
    pop = max(float(populacao), 3000.0)
    motos_mil = (frota_total * (pct_motos_frota / 100.0)) / (pop / 1000.0)
    autos_mil = (frota_total * (pct_autos_frota / 100.0)) / (pop / 1000.0)

    # 1. Transporte Público: cresce com porte urbano e disponibilidade de rede regular (Fortaleza ~28% -> interior sem TP ~7%)
    if pop >= 1_000_000:
        tp_pct = 28.0
    elif pop >= 200_000:
        tp_pct = 18.0 + min(6.0, (pop - 200_000) / 150_000 * 6.0)
    elif pop >= 60_000:
        tp_pct = 12.0 + ((pop - 60_000) / 140_000) * 6.0
    elif pop >= 25_000:
        tp_pct = 9.0 + ((pop - 25_000) / 35_000) * 3.0
    else:
        tp_pct = 6.5
    if not tem_tp_regular:
        tp_pct = max(5.0, tp_pct * 0.65)

    # 2. Transporte Ativo (A Pé / Bike): mais forte em cidades compactas e menor em grandes extensões com alta motorização
    ativo_pct = 37.5 - min(9.0, max(0.0, (motos_mil + autos_mil - 250.0) / 45.0))
    if pop < 40_000:
        ativo_pct += 3.5  # cidades compactas favorecem deslocamentos a pé
    elif pop > 500_000:
        ativo_pct = 37.0  # âncora PASFOR Fortaleza
    ativo_pct = float(np.clip(ativo_pct, 26.0, 46.0))

    # 3. Transporte Individual Motorizado (resto da matriz repartido entre Moto e Auto conforme composição real da frota!)
    restante_motor = max(18.0, 100.0 - tp_pct - ativo_pct)
    # Motos têm maior intensidade de viagens urbanas curtas/médias por veículo (fator 1.08 vs auto 1.00)
    peso_moto = max(5.0, motos_mil * 1.08)
    peso_auto = max(5.0, autos_mil * 1.00)
    moto_pct = restante_motor * (peso_moto / (peso_moto + peso_auto))
    auto_pct = restante_motor - moto_pct

    # Normalização exata para 100.0%
    vals = np.array([auto_pct, moto_pct, tp_pct, ativo_pct], dtype=float)
    vals = np.round(vals / vals.sum() * 100.0, 1)
    vals[3] = round(100.0 - vals[0] - vals[1] - vals[2], 1)

    justificativa = (
        f"Calculado para porte de {int(pop):,} hab. (motorização: {motos_mil:.0f} motos e {autos_mil:.0f} autos/1.000 hab.; "
        f"{'com' if tem_tp_regular else 'sem'} rede regular de ônibus urbano), ancorado nas elasticidades PASFOR Fortaleza."
    ).replace(",", ".")

    return {
        "shares_alvo_frac": (vals[0] / 100.0, vals[1] / 100.0, vals[2] / 100.0, vals[3] / 100.0),
        "auto_pct": float(vals[0]),
        "moto_pct": float(vals[1]),
        "tp_pct": float(vals[2]),
        "ativo_pct": float(vals[3]),
        "motos_por_mil": round(motos_mil, 1),
        "autos_por_mil": round(autos_mil, 1),
        "justificativa": justificativa,
    }


# ==========================================
# 5. PERSISTÊNCIA DE PROJETOS (.goia.json — SEM CUSTO DE SERVIDOR)
# ==========================================

def serializar_projeto_goia(
    cod_ibge: str,
    municipio: str,
    uf: str,
    regiao_metropolitana: str,
    dados_ibge: Optional[Dict[str, Any]],
    df_zonas: pd.DataFrame,
    geojson_zonas: Optional[Dict[str, Any]],
    parametros: Dict[str, Any],
    df_corredores_pddu: Optional[pd.DataFrame] = None,
    planos_docs: Optional[List[Dict[str, Any]]] = None,
    diretrizes_txt: str = "",
    matriz_routes_dist: Optional[np.ndarray] = None,
    score_pois_google: Optional[np.ndarray] = None,
) -> bytes:
    """Empacota todo o estado da cidade em um arquivo portátil `.goia.json`."""
    payload = {
        "formato": "goia-sad-od-project",
        "versao": "1.0",
        "salvo_em": datetime.now().isoformat(timespec="seconds"),
        "cod_ibge": str(cod_ibge),
        "municipio": municipio,
        "uf": uf,
        "regiao_metropolitana": regiao_metropolitana,
        "dados_ibge": dados_ibge,
        "zonas": df_zonas.to_dict(orient="records"),
        "geojson_zonas": geojson_zonas,
        "parametros": parametros,
        "corredores_pddu": df_corredores_pddu.to_dict(orient="records") if df_corredores_pddu is not None else [],
        "planos_docs": planos_docs or [],
        "diretrizes_txt": diretrizes_txt,
        "matriz_routes_dist": matriz_routes_dist.tolist() if matriz_routes_dist is not None else None,
        "score_pois_google": score_pois_google.tolist() if score_pois_google is not None else None,
    }
    return json.dumps(payload, ensure_ascii=False, indent=2).encode("utf-8")


def carregar_projeto_goia(raw_bytes: bytes) -> Dict[str, Any]:
    """Carrega e valida um pacote de projeto `.goia.json` salvo anteriormente."""
    obj = json.loads(raw_bytes.decode("utf-8"))
    if obj.get("formato") != "goia-sad-od-project":
        raise ValueError("Arquivo inválido: não corresponde ao formato GoIA (.goia.json).")
    obj["df_zonas"] = pd.DataFrame(obj.get("zonas", []))
    obj["df_corredores_pddu"] = pd.DataFrame(obj.get("corredores_pddu", []))
    if obj.get("matriz_routes_dist") is not None:
        obj["matriz_routes_dist"] = np.asarray(obj["matriz_routes_dist"], dtype=float)
    if obj.get("score_pois_google") is not None:
        obj["score_pois_google"] = np.asarray(obj["score_pois_google"], dtype=float)
    return obj
