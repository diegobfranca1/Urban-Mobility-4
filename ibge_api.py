"""
GoIA / SAD-OD — Cliente Oficial das APIs Públicas do IBGE (100% Gratuito, sem API Key)
+ Gerador de Grade Inicial de Zonas e Leitor de Planos Setoriais.

Consulta diretamente:
  1. API de Localidades v1: estados, municípios e distritos oficiais do Brasil
  2. API de Agregados v3 (SIDRA Censo 2022 — Tabela 9923): população oficial do município e distritos
  3. API de Malhas Geográficas v3: polígono GeoJSON oficial do município
"""

from __future__ import annotations

import io
import math
import re
import xml.etree.ElementTree as ET
import zipfile
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd
import requests

IBGE_LOCALIDADES_URL = "https://servicodados.ibge.gov.br/api/v1/localidades"
IBGE_AGREGADOS_URL = "https://servicodados.ibge.gov.br/api/v3/agregados"
IBGE_MALHAS_URL = "https://servicodados.ibge.gov.br/api/v3/malhas"
IBGE_PESQUISAS_URL = "https://servicodados.ibge.gov.br/api/v1/pesquisas"

COD_IBGE_BARBALHA = "2301901"
COD_IBGE_JUAZEIRO_NORTE = "2307304"
COD_IBGE_CRATO = "2304202"
COD_IBGE_FORTALEZA = "2304400"

UFS_BRASIL = [
    "CE", "PE", "BA", "RN", "PB", "PI", "MA", "AL", "SE",
    "SP", "RJ", "MG", "ES", "PR", "SC", "RS",
    "DF", "GO", "MT", "MS", "AM", "PA", "TO", "RO", "AC", "AP", "RR",
]


def listar_municipios_uf(sigla_uf: str, timeout: int = 15) -> List[Dict[str, str]]:
    """Lista todos os municípios de uma UF via API de Localidades do IBGE."""
    uf = str(sigla_uf).strip().upper()
    try:
        r = requests.get(
            f"{IBGE_LOCALIDADES_URL}/estados/{uf}/municipios?orderBy=nome",
            timeout=timeout,
        )
        if r.status_code == 200:
            data = r.json()
            return [
                {"cod_ibge": str(item.get("id", "")), "nome": str(item.get("nome", "")), "uf": uf}
                for item in data
                if item.get("id") and item.get("nome")
            ]
    except Exception:
        pass
    return []


def consultar_municipio_ibge(cod_ibge: str, timeout: int = 20) -> Dict[str, Any]:
    """
    Busca dados oficiais do IBGE (Censo 2022 + distritos + malha GeoJSON municipal)
    para qualquer município brasileiro pelo código IBGE de 7 dígitos.
    """
    cod = str(cod_ibge).strip()
    resultado: Dict[str, Any] = {
        "cod_ibge": cod,
        "municipio": "",
        "uf": "",
        "regiao_imediata": "",
        "populacao_censo_2022": None,
        "distritos": [],
        "geojson_distritos": None,
        "erros": [],
    }

    # 1. Metadados do município
    try:
        r_mun = requests.get(f"{IBGE_LOCALIDADES_URL}/municipios/{cod}", timeout=timeout)
        if r_mun.status_code == 200:
            data_m = r_mun.json()
            resultado["municipio"] = data_m.get("nome", "")
            resultado["uf"] = (
                data_m.get("microrregiao", {})
                .get("mesorregiao", {})
                .get("UF", {})
                .get("sigla", "")
            )
            resultado["regiao_imediata"] = (
                data_m.get("regiao-imediata", {}).get("nome", "")
                or data_m.get("microrregiao", {}).get("nome", "")
            )
    except Exception as exc:
        resultado["erros"].append(f"Localidades município: {exc}")

    # 2. Lista oficial de distritos
    distritos_map: Dict[str, str] = {}
    try:
        r_dist = requests.get(f"{IBGE_LOCALIDADES_URL}/municipios/{cod}/distritos", timeout=timeout)
        if r_dist.status_code == 200:
            for d in r_dist.json():
                did = str(d.get("id", ""))
                dnome = str(d.get("nome", ""))
                if did:
                    distritos_map[did] = dnome
                    resultado["distritos"].append({"id_distrito": did, "nome": dnome, "populacao_2022": None})
    except Exception as exc:
        resultado["erros"].append(f"Localidades distritos: {exc}")

    # 3. População Censo 2022 — Tabela 9923 (Município N6)
    try:
        url_pop_mun = f"{IBGE_AGREGADOS_URL}/9923/periodos/2022/variaveis/93?localidades=N6[{cod}]"
        r_pop = requests.get(url_pop_mun, timeout=timeout)
        if r_pop.status_code == 200:
            js = r_pop.json()
            series = js[0]["resultados"][0]["series"]
            if series:
                val = series[0]["serie"].get("2022")
                if val is not None and str(val).isdigit():
                    resultado["populacao_censo_2022"] = int(val)
    except Exception as exc:
        resultado["erros"].append(f"SIDRA 9923 município: {exc}")

    # 4. População Censo 2022 por Distrito (N10) — se disponível na Tabela 9923
    if distritos_map:
        try:
            ids_str = ",".join(distritos_map.keys())
            url_pop_d = f"{IBGE_AGREGADOS_URL}/9923/periodos/2022/variaveis/93?localidades=N10[{ids_str}]"
            r_pd = requests.get(url_pop_d, timeout=timeout)
            if r_pd.status_code == 200:
                js_d = r_pd.json()
                series_d = js_d[0]["resultados"][0]["series"]
                pop_by_id = {}
                for s in series_d:
                    loc_id = str(s.get("localidade", {}).get("id", ""))
                    val = s.get("serie", {}).get("2022")
                    if loc_id and val is not None and str(val).isdigit():
                        pop_by_id[loc_id] = int(val)
                for item in resultado["distritos"]:
                    if item["id_distrito"] in pop_by_id:
                        item["populacao_2022"] = pop_by_id[item["id_distrito"]]
        except Exception as exc:
            resultado["erros"].append(f"SIDRA 9923 distritos: {exc}")

    # 5. Malha GeoJSON oficial do município (API de Malhas v3)
    try:
        url_geo = (
            f"{IBGE_MALHAS_URL}/municipios/{cod}"
            f"?formato=application/vnd.geo+json&qualidade=intermediaria"
        )
        r_geo = requests.get(url_geo, timeout=timeout)
        if r_geo.status_code == 200:
            geo = r_geo.json()
            if isinstance(geo, dict) and geo.get("features"):
                for feat in geo["features"]:
                    props = feat.setdefault("properties", {})
                    props["nome_distrito"] = resultado["municipio"] or f"Município {cod}"
                resultado["geojson_distritos"] = geo
    except Exception as exc:
        resultado["erros"].append(f"Malha GeoJSON IBGE: {exc}")

    return resultado


def consultar_frota_senatran_ibge(cod_ibge: str, ano: str = "2024", timeout: int = 15) -> Dict[str, Any]:
    """
    Consulta on-line a frota oficial de veículos (SENATRAN/DETRAN via IBGE Pesquisa 22)
    para qualquer município brasileiro. Gratuito e sem API Key.
    """
    cod6 = str(cod_ibge).strip()[:6]
    inds = "28120|28122|28123|28124|28125|28126|28127|28128|28129|28130|28132|78164"
    url = f"{IBGE_PESQUISAS_URL}/22/periodos/{ano}/indicadores/{inds}/resultados/{cod6}"
    try:
        r = requests.get(url, headers={"User-Agent": "GoIA-SAD-OD/1.1"}, timeout=timeout)
        if r.status_code != 200:
            return {"ok": False, "erro": f"HTTP {r.status_code}"}
        dados = r.json()
        vals: Dict[int, int] = {}
        for ind in dados:
            iid = int(ind.get("id", 0))
            res_list = ind.get("res") or []
            if res_list:
                raw = (res_list[0].get("res") or {}).get(ano)
                vals[iid] = int(raw) if raw is not None and str(raw).isdigit() else 0
        total = vals.get(28120, 0)
        if total <= 0:
            return {"ok": False, "erro": "Sem registros SENATRAN para o período."}
        motos = vals.get(28128, 0) + vals.get(28129, 0) + vals.get(78164, 0)
        autos = vals.get(28122, 0) + vals.get(28125, 0) + vals.get(28126, 0) + vals.get(28132, 0)
        onibus = vals.get(28130, 0) + vals.get(28127, 0)
        caminhoes = vals.get(28123, 0) + vals.get(28124, 0)
        return {
            "ok": True,
            "ano": ano,
            "frota_total": total,
            "motos": motos,
            "autos": autos,
            "onibus": onibus,
            "caminhoes": caminhoes,
            "pct_motos": round(100.0 * motos / total, 1),
            "pct_autos": round(100.0 * autos / total, 1),
            "fonte": f"IBGE Pesquisa 22 / SENATRAN ({ano})",
        }
    except Exception as exc:
        return {"ok": False, "erro": str(exc)}


def consultar_munic_ibge(cod_ibge: str, timeout: int = 15) -> Dict[str, Any]:
    """
    Consulta on-line o perfil institucional e de planejamento urbano/mobilidade na API IBGE MUNIC
    (Pesquisa 1): Plano Diretor, PlanMob/Plano de Transporte, Conselho, Fundo e Passe Livre PCD.
    """
    cod6 = str(cod_ibge).strip()[:6]
    consultas = [
        ("2020", "92059|92071|92094"),
        ("2021", "94437|94441"),
        ("2023", "284260|284308"),
    ]
    res_map: Dict[int, str] = {}
    erros: List[str] = []
    for ano, inds in consultas:
        url = f"{IBGE_PESQUISAS_URL}/1/periodos/{ano}/indicadores/{inds}/resultados/{cod6}"
        try:
            r = requests.get(url, headers={"User-Agent": "GoIA-SAD-OD/1.1"}, timeout=timeout)
            if r.status_code == 200:
                for ind in r.json():
                    iid = int(ind.get("id", 0))
                    res_list = ind.get("res") or []
                    if res_list:
                        val = str((res_list[0].get("res") or {}).get(ano, "")).strip()
                        if val and val != "-":
                            res_map[iid] = val
        except Exception as exc:
            erros.append(f"MUNIC {ano}: {exc}")

    pd_status = res_map.get(94437) or res_map.get(284260) or "Sem informação"
    elab_pd = res_map.get(94441, "Sem informação")
    planmob = res_map.get(92059, "Sem informação")
    conselho = res_map.get(92071, "Sem informação")
    fundo = res_map.get(92094, "Sem informação")
    passe_pcd = res_map.get(284308, "Sem informação")

    return {
        "ok": len(res_map) > 0,
        "plano_diretor": pd_status,
        "elaborando_plano_diretor": elab_pd,
        "planmob": planmob,
        "conselho_transp": conselho,
        "fundo_transp": fundo,
        "passe_livre_pcd": passe_pcd,
        "fonte": "IBGE MUNIC (Pesquisa 1 — 2020/2021/2023)",
        "erros": erros,
    }


def consultar_bairros_sidra_ibge(cod_ibge: str, timeout: int = 15) -> List[Dict[str, Any]]:
    """
    Consulta on-line os bairros oficiais do IBGE Censo 2022 (Tabela SIDRA 9923 — Nível N102)
    com população residente exata para qualquer município brasileiro.
    """
    cod7 = str(cod_ibge).strip()
    url = f"{IBGE_AGREGADOS_URL}/9923/periodos/2022/variaveis/93?localidades=N102[N6[{cod7}]]"
    bairros: List[Dict[str, Any]] = []
    try:
        r = requests.get(url, headers={"User-Agent": "GoIA-SAD-OD/1.1"}, timeout=timeout)
        if r.status_code != 200:
            return bairros
        js = r.json()
        series = js[0]["resultados"][0]["series"]
        for s in series:
            loc = s.get("localidade") or {}
            nome_full = str(loc.get("nome", "")).strip()
            nome_limpo = nome_full.split(" - ")[0].strip() if " - " in nome_full else nome_full
            val = (s.get("serie") or {}).get("2022")
            pop = int(val) if val is not None and str(val).isdigit() else 0
            if nome_limpo:
                bairros.append({"cod_bairro": str(loc.get("id", "")), "nome": nome_limpo, "populacao": pop})
    except Exception:
        pass
    return bairros


def _extrair_aneis_geojson(geojson: Optional[Dict[str, Any]]) -> List[List[Tuple[float, float]]]:
    """Extrai lista de anéis externos [(lon, lat), ...] de um FeatureCollection GeoJSON."""
    aneis: List[List[Tuple[float, float]]] = []
    if not isinstance(geojson, dict):
        return aneis
    for feat in geojson.get("features", []):
        geom = feat.get("geometry") or {}
        gtype = geom.get("type")
        coords = geom.get("coordinates") or []
        if gtype == "Polygon" and coords:
            aneis.append([(float(p[0]), float(p[1])) for p in coords[0]])
        elif gtype == "MultiPolygon":
            for poly in coords:
                if poly:
                    aneis.append([(float(p[0]), float(p[1])) for p in poly[0]])
    return aneis


def _ponto_em_anel(lon: float, lat: float, anel: List[Tuple[float, float]]) -> bool:
    dentro = False
    n = len(anel)
    j = n - 1
    for i in range(n):
        xi, yi = anel[i]
        xj, yj = anel[j]
        if ((yi > lat) != (yj > lat)) and (lon < (xj - xi) * (lat - yi) / (yj - yi + 1e-12) + xi):
            dentro = not dentro
        j = i
    return dentro


def extrair_centroide_e_bbox_geojson(geojson: Optional[Dict[str, Any]]) -> Optional[Dict[str, float]]:
    """Retorna centroide e bounding box (lat/lon) a partir do polígono oficial IBGE."""
    aneis = _extrair_aneis_geojson(geojson)
    pts = [p for anel in aneis for p in anel]
    if not pts:
        return None
    lons = [p[0] for p in pts]
    lats = [p[1] for p in pts]
    return {
        "lat_centro": sum(lats) / len(lats),
        "lon_centro": sum(lons) / len(lons),
        "min_lat": min(lats),
        "max_lat": max(lats),
        "min_lon": min(lons),
        "max_lon": max(lons),
    }


def gerar_grade_zonas_ibge(
    dados_ibge: Dict[str, Any],
    n_zonas: int = 10,
    lat_sede: Optional[float] = None,
    lon_sede: Optional[float] = None,
) -> pd.DataFrame:
    """
    Gera um zoneamento inicial editável (ZTs) para qualquer município brasileiro consultado no IBGE,
    distribuindo a população oficial do Censo 2022 entre o núcleo central, setores urbanos
    cardeais/colaterais e distritos oficiais dentro do polígono IBGE.
    """
    municipio = dados_ibge.get("municipio") or "Município"
    pop_total = int(dados_ibge.get("populacao_censo_2022") or 50000)
    geo = dados_ibge.get("geojson_distritos")
    bbox = extrair_centroide_e_bbox_geojson(geo)
    aneis = _extrair_aneis_geojson(geo)

    c_lat = lat_sede if lat_sede is not None else (bbox["lat_centro"] if bbox else -7.20)
    c_lon = lon_sede if lon_sede is not None else (bbox["lon_centro"] if bbox else -39.30)

    # Raio urbano proporcional ao porte populacional (1,2 km a 5,5 km) limitado ao bbox do município
    raio_deg_est = min(0.055, max(0.012, 0.014 * ((pop_total / 50000.0) ** 0.35)))
    if bbox:
        max_span = min(bbox["max_lat"] - bbox["min_lat"], bbox["max_lon"] - bbox["min_lon"]) * 0.28
        if max_span > 0.005:
            raio_deg_est = min(raio_deg_est, max_span)

    n_zonas = max(5, min(25, int(n_zonas)))
    distritos_nomes = [d.get("nome", "") for d in dados_ibge.get("distritos", []) if d.get("nome")]
    distritos_extras = [d for d in distritos_nomes if d.lower() != municipio.lower()]

    direcoes = [
        ("Centro / Núcleo Comercial", 0.0, 0.0, 1.35, 3100.0),
        ("Setor Norte", 1.0, 0.0, 1.05, 2400.0),
        ("Setor Sul", -1.0, 0.0, 1.00, 2200.0),
        ("Setor Leste", 0.0, 1.0, 1.00, 2100.0),
        ("Setor Oeste", 0.0, -1.0, 1.05, 1950.0),
        ("Setor Nordeste", 0.72, 0.72, 0.90, 2000.0),
        ("Setor Noroeste", 0.72, -0.72, 0.90, 1850.0),
        ("Setor Sudeste", -0.72, 0.72, 0.85, 1900.0),
        ("Setor Sudoeste", -0.72, -0.72, 0.85, 1800.0),
    ]

    linhas: List[Dict[str, Any]] = []
    for idx in range(n_zonas):
        if idx < len(direcoes):
            nome_base, dlat, dlon, peso_pop, renda_est = direcoes[idx]
            fator_r = 1.0
            dist_lbl = municipio
        else:
            extra_i = idx - len(direcoes)
            ang = (2.0 * math.pi * extra_i) / max(1, n_zonas - len(direcoes))
            dlat, dlon = math.sin(ang), math.cos(ang)
            fator_r = 1.65
            if extra_i < len(distritos_extras):
                nome_base = f"Distrito {distritos_extras[extra_i]}"
                dist_lbl = distritos_extras[extra_i]
            else:
                nome_base = f"Expansão / Setor Periférico {extra_i + 1}"
                dist_lbl = municipio
            peso_pop = 0.65
            renda_est = 1550.0

        z_lat = c_lat + dlat * raio_deg_est * fator_r
        z_lon = c_lon + dlon * raio_deg_est * fator_r
        # Garante que o ponto fique dentro do polígono IBGE (aproximando do centroide se sair)
        if aneis and not any(_ponto_em_anel(z_lon, z_lat, a) for a in aneis):
            z_lat = c_lat + (z_lat - c_lat) * 0.45
            z_lon = c_lon + (z_lon - c_lon) * 0.45

        linhas.append(
            {
                "zona": f"ZT-{idx + 1:02d} {nome_base}",
                "distrito": dist_lbl,
                "peso": peso_pop,
                "lat": round(z_lat, 5),
                "lon": round(z_lon, 5),
                "renda_media_rs": round(renda_est, 0),
                "score_pois_ref": round((3800.0 if idx == 0 else 1100.0 * peso_pop) * (pop_total / 75000.0), 0),
            }
        )

    soma_pesos = sum(x["peso"] for x in linhas)
    for item in linhas:
        item["populacao"] = int(round(pop_total * item["peso"] / soma_pesos))
        item.pop("peso", None)

    # Ajuste fino no Centro para fechar exatamente no Censo 2022
    diff = pop_total - sum(x["populacao"] for x in linhas)
    linhas[0]["populacao"] = max(100, linhas[0]["populacao"] + diff)

    return pd.DataFrame(linhas)[["zona", "distrito", "populacao", "lat", "lon", "renda_media_rs", "score_pois_ref"]]


def extrair_texto_plano_setorial(nome_arquivo: str, conteudo_bytes: bytes, max_chars: int = 12000) -> Dict[str, Any]:
    """
    Extrai texto e palavras-chave estruturantes de documentos de Planos Setoriais enviados
    pelo usuário (.txt, .md, .csv, .docx e .pdf quando pypdf estiver disponível).
    """
    nome_low = nome_arquivo.lower()
    texto = ""
    aviso = ""

    try:
        if nome_low.endswith((".txt", ".md", ".csv")):
            texto = conteudo_bytes.decode("utf-8", errors="ignore")
        elif nome_low.endswith(".docx"):
            with zipfile.ZipFile(io.BytesIO(conteudo_bytes)) as zf:
                xml_data = zf.read("word/document.xml")
            root = ET.fromstring(xml_data)
            partes = [el.text for el in root.iter() if el.tag.endswith("}t") and el.text]
            texto = " ".join(partes)
        elif nome_low.endswith(".pdf"):
            try:
                import pypdf  # type: ignore

                reader = pypdf.PdfReader(io.BytesIO(conteudo_bytes))
                partes = []
                for pg in reader.pages[:25]:
                    partes.append(pg.extract_text() or "")
                texto = "\n".join(partes)
            except Exception:
                aviso = (
                    "Arquivo PDF anexado como referência documental. Para extração automática de texto "
                    "no servidor, cole os trechos-chave no campo de diretrizes ou envie em .DOCX/.TXT."
                )
    except Exception as exc:
        aviso = f"Não foi possível extrair texto automaticamente ({exc})."

    texto_limpo = re.sub(r"\s+", " ", texto).strip()
    temas_detectados: List[str] = []
    dicionario_temas = {
        "Plano Diretor / Zoneamento (PDDU)": r"plano diretor|pddu|zoneamento|macrozona|zeis",
        "Transporte Público Coletivo": r"transporte p[uú]blico|transporte coletivo|[oô]nibus|terminal|tarifa|vlt|brt",
        "Mobilidade Ativa & Cicloviária": r"ciclovia|ciclofaixa|cal[cç]ada|pedestre|acessibilidade|zona 30|nbr 9050",
        "Segurança Viária & Motocicletas": r"sinistro|acidente|motocicleta|moto|renaest|[oó]bito|sem[aá]foro",
        "Logística & Carga Urbana": r"carga|caminh[oõ]es|log[ií]stica|distrito industrial|ceasa",
        "Integração Metropolitana / Rodoviária": r"metropolitan|rodovia|ce-|br-|contorno|anel vi[aá]rio",
    }
    low = texto_limpo.lower()
    for rotulo, padrao in dicionario_temas.items():
        if re.search(padrao, low):
            temas_detectados.append(rotulo)

    return {
        "arquivo": nome_arquivo,
        "chars_lidos": len(texto_limpo),
        "temas_detectados": temas_detectados,
        "trecho_resumo": texto_limpo[:max_chars],
        "aviso": aviso,
    }
