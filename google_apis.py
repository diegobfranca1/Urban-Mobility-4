"""
GoIA / SAD-OD — Cliente Oficial Google Places API (New) & Routes API v2

Responsável pela coleta real de:
  1. Pontos de Interesse (POIs) por categoria urbana via Places API (New) `searchNearby`
  2. Matriz de Impedância Viária real (distância em km e tempo em minutos) via Routes API v2
     `computeRouteMatrix`, com fatiamento automático (chunking) dentro dos limites da API.

Inclui:
  - Cache persistente em disco (`dados/cache_google_apis.json`) para evitar chamadas repetidas
  - Estimador prévio de consumo e cota gratuita mensal do Google Cloud
  - Calibrador não-negativo (NNLS) de pesos β_k contra o gabarito PASFOR para replicação
    em qualquer outra cidade sem pesquisa OD prévia.
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import requests
from scipy.optimize import nnls

DADOS_DIR = Path(__file__).resolve().parent / "dados"
DEFAULT_CACHE_PATH = DADOS_DIR / "cache_google_apis.json"

PLACES_NEARBY_URL = "https://places.googleapis.com/v1/places:searchNearby"
ROUTES_MATRIX_URL = "https://routes.googleapis.com/distanceMatrix/v2:computeRouteMatrix"

# 5 grupos semânticos de POIs (tipos 100% válidos na Tabela A da Places API New)
CATEGORIAS_POIS: Dict[str, List[str]] = {
    "comercio_varejo": [
        "shopping_mall",
        "supermarket",
        "department_store",
        "store",
        "market",
    ],
    "servicos_alimentacao": [
        "restaurant",
        "cafe",
        "bank",
        "gym",
        "hotel",
        "pharmacy",
    ],
    "saude": [
        "hospital",
        "doctor",
        "dentist",
        "drugstore",
    ],
    "educacao": [
        "university",
        "school",
        "secondary_school",
        "primary_school",
    ],
    "transporte_publico": [
        "transit_station",
        "bus_station",
        "subway_station",
        "train_station",
        "airport",
    ],
}

ROTULOS_CATEGORIAS: Dict[str, str] = {
    "comercio_varejo": "Comércio & Varejo",
    "servicos_alimentacao": "Serviços & Alimentação",
    "saude": "Saúde & Hospitais",
    "educacao": "Educação & Ensino",
    "transporte_publico": "Terminais & Transporte",
}

# Pesos de referência iniciais (viagens/dia estimadas por unidade de intensidade de POI)
# Podem ser recalibrados empiricamente via NNLS frente ao PASFOR Fortaleza
PESOS_POIS_PADRAO: Dict[str, float] = {
    "comercio_varejo": 1850.0,
    "servicos_alimentacao": 950.0,
    "saude": 1400.0,
    "educacao": 1300.0,
    "transporte_publico": 2400.0,
    "intensidade_avaliacoes": 520.0,  # multiplicador sobre Σ log(1 + userRatingCount)
}

MODOS_TRANSPORTE_VALIDOS = ("DRIVE", "TWO_WHEELER", "WALK", "TRANSIT")
MODOS_COM_PREFERENCIA_TRAFEGO = ("DRIVE", "TWO_WHEELER")


def resolver_api_key(chave_informada: Optional[str] = None) -> str:
    """Resolve a chave Google Maps por ordem de prioridade: argumento -> env var -> vazio."""
    if chave_informada and chave_informada.strip():
        return chave_informada.strip()
    env_key = os.environ.get("GOOGLE_MAPS_API_KEY", "").strip()
    if env_key:
        return env_key
    return ""


def parse_duration_seconds(duration_str: Optional[str]) -> float:
    """Converte string de duração da Routes API (ex.: '845s' ou '845.2s') para minutos."""
    if not duration_str:
        return 0.0
    s = str(duration_str).strip()
    if s.endswith("s"):
        s = s[:-1]
    try:
        return float(s) / 60.0
    except ValueError:
        return 0.0


def _haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    r = 6371.0
    p1, l1, p2, l2 = map(np.radians, [lat1, lon1, lat2, lon2])
    a = np.sin((p2 - p1) / 2.0) ** 2 + np.cos(p1) * np.cos(p2) * np.sin((l2 - l1) / 2.0) ** 2
    return float(2.0 * r * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0))))


class GoogleMapsClient:
    """
    Cliente enxuto e resiliente para Places API (New) e Routes API v2 com cache local em JSON.
    """

    def __init__(
        self,
        api_key: str,
        cache_path: Path = DEFAULT_CACHE_PATH,
        timeout_sec: int = 25,
    ) -> None:
        self.api_key = (api_key or "").strip()
        self.cache_path = Path(cache_path)
        self.timeout_sec = timeout_sec
        self.cache: Dict[str, Dict[str, Any]] = {"places": {}, "routes": {}}
        self.stats = {
            "places_api_calls": 0,
            "places_cache_hits": 0,
            "routes_api_calls": 0,
            "routes_elements_api": 0,
            "routes_cache_hits": 0,
        }
        self._load_cache()

    def _load_cache(self) -> None:
        if self.cache_path.exists():
            try:
                with open(self.cache_path, "r", encoding="utf-8") as f:
                    data = json.load(f)
                if isinstance(data, dict):
                    self.cache["places"] = data.get("places", {})
                    self.cache["routes"] = data.get("routes", {})
            except Exception:
                self.cache = {"places": {}, "routes": {}}

    def save_cache(self) -> None:
        try:
            self.cache_path.parent.mkdir(parents=True, exist_ok=True)
            tmp_path = self.cache_path.with_suffix(".tmp")
            with open(tmp_path, "w", encoding="utf-8") as f:
                json.dump(self.cache, f, ensure_ascii=False, indent=2)
            tmp_path.replace(self.cache_path)
        except Exception:
            # Em ambientes somente leitura, mantém cache em memória sem interromper execução
            pass

    def limpar_cache(self, tipo: str = "todos") -> None:
        if tipo in ("todos", "places"):
            self.cache["places"] = {}
        if tipo in ("todos", "routes"):
            self.cache["routes"] = {}
        self.save_cache()

    def _require_key(self) -> None:
        if not self.api_key:
            raise ValueError(
                "Chave da API Google Maps não informada. Configure GOOGLE_MAPS_API_KEY "
                "(nos Secrets do Streamlit ou no campo da aba APIs Google)."
            )

    @staticmethod
    def _place_cache_key(
        lat: float,
        lon: float,
        raio_m: float,
        categoria: str,
        incluir_ratings: bool,
    ) -> str:
        return f"{lat:.4f}|{lon:.4f}|{int(round(raio_m))}|{categoria}|{int(incluir_ratings)}"

    @staticmethod
    def _route_cache_key(
        lat_o: float,
        lon_o: float,
        lat_d: float,
        lon_d: float,
        travel_mode: str,
        routing_pref: str,
    ) -> str:
        return f"{lat_o:.4f},{lon_o:.4f}->{lat_d:.4f},{lon_d:.4f}|{travel_mode}|{routing_pref}"

    # ------------------------------------------
    # TESTE DE CONEXÃO E ESTIMATIVA DE CONSUMO
    # ------------------------------------------

    def testar_conexao(self) -> Dict[str, Any]:
        """
        Executa 1 chamada mínima em cada API (Centro → Aldeota em Fortaleza) para validar
        a chave e confirmar que Places API (New) e Routes API estão habilitadas no projeto.
        """
        self._require_key()
        resultado: Dict[str, Any] = {
            "places_ok": False,
            "places_msg": "",
            "routes_ok": False,
            "routes_msg": "",
        }

        # 1. Teste Places API (New)
        try:
            resp = requests.post(
                PLACES_NEARBY_URL,
                headers={
                    "Content-Type": "application/json",
                    "X-Goog-Api-Key": self.api_key,
                    "X-Goog-FieldMask": "places.id,places.displayName",
                },
                json={
                    "includedTypes": ["shopping_mall"],
                    "maxResultCount": 3,
                    "locationRestriction": {
                        "circle": {
                            "center": {"latitude": -3.7275, "longitude": -38.5275},
                            "radius": 1500.0,
                        }
                    },
                },
                timeout=self.timeout_sec,
            )
            if resp.status_code == 200:
                places = resp.json().get("places", [])
                resultado["places_ok"] = True
                resultado["places_msg"] = f"OK ({len(places)} POIs retornados no teste no Centro)."
            else:
                err = resp.json().get("error", {}).get("message", resp.text[:220])
                resultado["places_msg"] = f"HTTP {resp.status_code}: {err}"
        except Exception as exc:
            resultado["places_msg"] = f"Erro de rede/requisição: {exc}"

        # 2. Teste Routes API v2 (1×1)
        try:
            resp_r = requests.post(
                ROUTES_MATRIX_URL,
                headers={
                    "Content-Type": "application/json",
                    "X-Goog-Api-Key": self.api_key,
                    "X-Goog-FieldMask": "originIndex,destinationIndex,status,condition,distanceMeters,duration",
                },
                json={
                    "origins": [
                        {"waypoint": {"location": {"latLng": {"latitude": -3.7275, "longitude": -38.5275}}}}
                    ],
                    "destinations": [
                        {"waypoint": {"location": {"latLng": {"latitude": -3.7380, "longitude": -38.5000}}}}
                    ],
                    "travelMode": "DRIVE",
                    "routingPreference": "TRAFFIC_UNAWARE",
                },
                timeout=self.timeout_sec,
            )
            if resp_r.status_code == 200:
                elems = resp_r.json()
                if isinstance(elems, list) and elems:
                    dist_km = elems[0].get("distanceMeters", 0) / 1000.0
                    dur_min = parse_duration_seconds(elems[0].get("duration"))
                    resultado["routes_ok"] = True
                    resultado["routes_msg"] = (
                        f"OK (Centro → Aldeota: {dist_km:.2f} km | {dur_min:.1f} min)."
                    )
                else:
                    resultado["routes_ok"] = True
                    resultado["routes_msg"] = "OK (resposta vazia recebida)."
            else:
                err = resp_r.json().get("error", {}).get("message", resp_r.text[:220])
                resultado["routes_msg"] = f"HTTP {resp_r.status_code}: {err}"
        except Exception as exc:
            resultado["routes_msg"] = f"Erro de rede/requisição: {exc}"

        return resultado

    def estimar_consumo(
        self,
        df_zonas: pd.DataFrame,
        raio_m: float = 1200.0,
        incluir_ratings: bool = True,
        travel_mode: str = "DRIVE",
        routing_preference: str = "TRAFFIC_UNAWARE",
    ) -> Dict[str, Any]:
        """Calcula antecipadamente quantas chamadas reais (fora do cache) serão feitas."""
        n = len(df_zonas)
        lats = df_zonas["lat"].to_numpy(dtype=float)
        lons = df_zonas["lon"].to_numpy(dtype=float)

        places_total = n * len(CATEGORIAS_POIS)
        places_cached = 0
        for i in range(n):
            for cat in CATEGORIAS_POIS:
                k = self._place_cache_key(lats[i], lons[i], raio_m, cat, incluir_ratings)
                if k in self.cache["places"]:
                    places_cached += 1
        places_novos = places_total - places_cached

        pref_eff = routing_preference if travel_mode in MODOS_COM_PREFERENCIA_TRAFEGO else "NONE"
        routes_total = n * (n - 1)
        routes_cached = 0
        for i in range(n):
            for j in range(n):
                if i == j:
                    continue
                k = self._route_cache_key(lats[i], lons[i], lats[j], lons[j], travel_mode, pref_eff)
                if k in self.cache["routes"]:
                    routes_cached += 1
        routes_novos = routes_total - routes_cached

        # Referência de cota gratuita mensal Google Maps Platform (Essentials / Pro / Enterprise)
        cota_places = 1000 if incluir_ratings else 5000
        cota_routes = 10000 if pref_eff == "TRAFFIC_UNAWARE" else 5000

        return {
            "n_zonas": n,
            "places_total": places_total,
            "places_em_cache": places_cached,
            "places_a_consultar": places_novos,
            "cota_gratuita_places": cota_places,
            "places_sku": "Enterprise (com userRatingCount)" if incluir_ratings else "Pro (contagem e tipo)",
            "routes_total_pares": routes_total,
            "routes_em_cache": routes_cached,
            "routes_a_consultar": routes_novos,
            "cota_gratuita_routes": cota_routes,
            "routes_sku": "Essentials" if pref_eff == "TRAFFIC_UNAWARE" else "Pro (Traffic Aware)",
        }

    # ------------------------------------------
    # COLETA REAL DE POIS — PLACES API (NEW)
    # ------------------------------------------

    def coletar_pois_categoria(
        self,
        lat: float,
        lon: float,
        categoria: str,
        raio_m: float = 1200.0,
        incluir_ratings: bool = True,
        max_result_count: int = 20,
    ) -> Dict[str, Any]:
        """Consulta POIs de uma categoria específica no raio da zona (com cache local)."""
        key = self._place_cache_key(lat, lon, raio_m, categoria, incluir_ratings)
        if key in self.cache["places"]:
            self.stats["places_cache_hits"] += 1
            return self.cache["places"][key]

        self._require_key()
        tipos = CATEGORIAS_POIS[categoria]
        field_mask = (
            "places.id,places.displayName,places.primaryType,places.userRatingCount"
            if incluir_ratings
            else "places.id,places.displayName,places.primaryType"
        )
        payload = {
            "includedTypes": tipos,
            "maxResultCount": int(min(20, max(1, max_result_count))),
            "rankPreference": "POPULARITY",
            "locationRestriction": {
                "circle": {
                    "center": {"latitude": float(lat), "longitude": float(lon)},
                    "radius": float(min(50000.0, max(100.0, raio_m))),
                }
            },
        }
        headers = {
            "Content-Type": "application/json",
            "X-Goog-Api-Key": self.api_key,
            "X-Goog-FieldMask": field_mask,
        }

        resp = requests.post(
            PLACES_NEARBY_URL,
            headers=headers,
            json=payload,
            timeout=self.timeout_sec,
        )
        self.stats["places_api_calls"] += 1

        if resp.status_code != 200:
            err_msg = resp.text[:250]
            try:
                err_msg = resp.json().get("error", {}).get("message", err_msg)
            except Exception:
                pass
            raise RuntimeError(f"Erro Places API ({categoria}, HTTP {resp.status_code}): {err_msg}")

        places = resp.json().get("places", [])
        ratings = [int(p.get("userRatingCount", 0) or 0) for p in places]
        log_ratings = float(np.sum(np.log1p(ratings))) if ratings else 0.0
        top_nomes = [
            p.get("displayName", {}).get("text", "")
            for p in places[:3]
            if p.get("displayName", {}).get("text")
        ]

        res = {
            "count": len(places),
            "ratings_sum": int(sum(ratings)),
            "log_ratings_sum": round(log_ratings, 3),
            "top_places": top_nomes,
        }
        self.cache["places"][key] = res
        return res

    def coletar_pois_zonas(
        self,
        df_zonas: pd.DataFrame,
        raio_m: float = 1200.0,
        incluir_ratings: bool = True,
        pesos: Optional[Dict[str, float]] = None,
        progress_cb: Optional[Callable[[float, str], None]] = None,
    ) -> pd.DataFrame:
        """
        Coleta POIs reais via Google Places API (New) para todas as zonas do DataFrame
        (requer colunas `lat`, `lon` e uma coluna de nome `bairro_nome` ou `zona`).
        """
        w = pesos or PESOS_POIS_PADRAO
        nome_col = "bairro_nome" if "bairro_nome" in df_zonas.columns else (
            "zona" if "zona" in df_zonas.columns else df_zonas.columns[0]
        )

        registros: List[Dict[str, Any]] = []
        total_steps = max(1, len(df_zonas) * len(CATEGORIAS_POIS))
        step = 0

        for row in df_zonas.itertuples(index=False):
            nome = getattr(row, nome_col)
            lat = float(row.lat)
            lon = float(row.lon)

            rec: Dict[str, Any] = {
                nome_col: nome,
                "lat": lat,
                "lon": lon,
            }
            if hasattr(row, "bairro_pasfor"):
                rec["bairro_pasfor"] = getattr(row, "bairro_pasfor")

            log_ratings_total = 0.0
            ratings_total = 0
            destaques: List[str] = []
            score_bruto = 0.0

            for cat in CATEGORIAS_POIS:
                step += 1
                if progress_cb:
                    progress_cb(
                        step / total_steps,
                        f"Coletando POIs ({ROTULOS_CATEGORIAS[cat]}) — {nome} ({step}/{total_steps})",
                    )
                info = self.coletar_pois_categoria(
                    lat=lat,
                    lon=lon,
                    categoria=cat,
                    raio_m=raio_m,
                    incluir_ratings=incluir_ratings,
                )
                rec[f"poi_{cat}"] = info["count"]
                log_ratings_total += float(info["log_ratings_sum"])
                ratings_total += int(info["ratings_sum"])
                score_bruto += info["count"] * float(w.get(cat, 1000.0))
                if info["top_places"]:
                    destaques.append(info["top_places"][0])

            score_bruto += log_ratings_total * float(w.get("intensidade_avaliacoes", 500.0))
            rec["pois_total"] = sum(rec[f"poi_{cat}"] for cat in CATEGORIAS_POIS)
            rec["ratings_total"] = ratings_total
            rec["log_ratings_total"] = round(log_ratings_total, 3)
            rec["score_pois_google_real"] = round(score_bruto, 1)
            rec["polos_destaque"] = " • ".join(destaques[:3])
            registros.append(rec)

        self.save_cache()
        return pd.DataFrame(registros)

    # ------------------------------------------
    # MATRIZ VIÁRIA REAL — ROUTES API v2
    # ------------------------------------------

    def calcular_matriz_routes(
        self,
        lats: np.ndarray,
        lons: np.ndarray,
        travel_mode: str = "DRIVE",
        routing_preference: str = "TRAFFIC_UNAWARE",
        fator_circuidade_fallback: float = 1.30,
        dist_intrazonal_km: float = 1.2,
        tempo_intrazonal_min: float = 6.0,
        progress_cb: Optional[Callable[[float, str], None]] = None,
    ) -> Tuple[np.ndarray, np.ndarray, Dict[str, int]]:
        """
        Calcula matrizes N×N reais de Distância Viária (km) e Tempo de Percurso (min)
        via Google Routes API v2 (`computeRouteMatrix`) com chunking automático e cache.
        """
        if travel_mode not in MODOS_TRANSPORTE_VALIDOS:
            raise ValueError(f"travel_mode inválido: {travel_mode}. Use {MODOS_TRANSPORTE_VALIDOS}.")

        n = len(lats)
        dist_km = np.zeros((n, n), dtype=float)
        tempo_min = np.zeros((n, n), dtype=float)
        np.fill_diagonal(dist_km, dist_intrazonal_km)
        np.fill_diagonal(tempo_min, tempo_intrazonal_min)

        pref_eff = routing_preference if travel_mode in MODOS_COM_PREFERENCIA_TRAFEGO else "NONE"

        # 1. Preenche primeiro o que já está no cache local
        faltantes: List[Tuple[int, int]] = []
        for i in range(n):
            for j in range(n):
                if i == j:
                    continue
                k = self._route_cache_key(lats[i], lons[i], lats[j], lons[j], travel_mode, pref_eff)
                cached = self.cache["routes"].get(k)
                if cached is not None:
                    dist_km[i, j] = float(cached["dist_km"])
                    tempo_min[i, j] = float(cached["tempo_min"])
                    self.stats["routes_cache_hits"] += 1
                else:
                    faltantes.append((i, j))

        resumo = {
            "total_pares": n * (n - 1),
            "cache_hits": n * (n - 1) - len(faltantes),
            "api_consultados": 0,
            "fallbacks": 0,
        }

        if not faltantes:
            if progress_cb:
                progress_cb(1.0, "Matriz viária 100% carregada do cache local!")
            return dist_km, tempo_min, resumo

        self._require_key()

        # Limite oficial da Routes API: 100 elementos para TRANSIT ou TRAFFIC_AWARE_OPTIMAL; 625 nos demais
        max_block = 10 if (travel_mode == "TRANSIT" or pref_eff == "TRAFFIC_AWARE_OPTIMAL") else 25

        # Agrupa índices em blocos (orig_chunk × dest_chunk) contendo pelo menos 1 par faltante
        orig_chunks = [list(range(i, min(i + max_block, n))) for i in range(0, n, max_block)]
        dest_chunks = [list(range(j, min(j + max_block, n))) for j in range(0, n, max_block)]

        faltantes_set = set(faltantes)
        blocos_necessarios = []
        for oc in orig_chunks:
            for dc in dest_chunks:
                if any((i, j) in faltantes_set for i in oc for j in dc):
                    blocos_necessarios.append((oc, dc))

        headers = {
            "Content-Type": "application/json",
            "X-Goog-Api-Key": self.api_key,
            "X-Goog-FieldMask": "originIndex,destinationIndex,status,condition,distanceMeters,duration",
        }

        for b_idx, (oc, dc) in enumerate(blocos_necessarios, start=1):
            if progress_cb:
                progress_cb(
                    b_idx / max(1, len(blocos_necessarios)),
                    f"Consultando Google Routes API — bloco {b_idx}/{len(blocos_necessarios)} ({len(oc)}×{len(dc)})",
                )

            payload: Dict[str, Any] = {
                "origins": [
                    {
                        "waypoint": {
                            "location": {
                                "latLng": {"latitude": float(lats[i]), "longitude": float(lons[i])}
                            }
                        }
                    }
                    for i in oc
                ],
                "destinations": [
                    {
                        "waypoint": {
                            "location": {
                                "latLng": {"latitude": float(lats[j]), "longitude": float(lons[j])}
                            }
                        }
                    }
                    for j in dc
                ],
                "travelMode": travel_mode,
            }
            if travel_mode in MODOS_COM_PREFERENCIA_TRAFEGO:
                payload["routingPreference"] = routing_preference

            resp = requests.post(
                ROUTES_MATRIX_URL,
                headers=headers,
                json=payload,
                timeout=max(self.timeout_sec, 40),
            )
            self.stats["routes_api_calls"] += 1

            if resp.status_code != 200:
                err_msg = resp.text[:250]
                try:
                    err_msg = resp.json().get("error", {}).get("message", err_msg)
                except Exception:
                    pass
                raise RuntimeError(f"Erro Routes API (bloco {b_idx}, HTTP {resp.status_code}): {err_msg}")

            elementos = resp.json()
            if not isinstance(elementos, list):
                elementos = []

            for el in elementos:
                oi_local = el.get("originIndex")
                di_local = el.get("destinationIndex")
                if oi_local is None or di_local is None:
                    continue
                i = oc[int(oi_local)]
                j = dc[int(di_local)]
                if i == j:
                    continue

                cond = el.get("condition", "")
                status = el.get("status", {}) or {}
                ok = (cond == "ROUTE_EXISTS") and (status.get("code", 0) in (0, None))

                if ok and el.get("distanceMeters"):
                    d_km = max(0.3, float(el["distanceMeters"]) / 1000.0)
                    t_min = max(1.0, parse_duration_seconds(el.get("duration")))
                    resumo["api_consultados"] += 1
                    self.stats["routes_elements_api"] += 1
                else:
                    # Fallback seguro Haversine × circuidade
                    d_km = max(0.5, _haversine_km(lats[i], lons[i], lats[j], lons[j]) * fator_circuidade_fallback)
                    vel_kmh = 25.0 if travel_mode == "DRIVE" else (16.0 if travel_mode == "TRANSIT" else 5.0)
                    t_min = max(1.5, d_km / vel_kmh * 60.0)
                    resumo["fallbacks"] += 1

                dist_km[i, j] = round(d_km, 3)
                tempo_min[i, j] = round(t_min, 2)
                k = self._route_cache_key(lats[i], lons[i], lats[j], lons[j], travel_mode, pref_eff)
                self.cache["routes"][k] = {"dist_km": dist_km[i, j], "tempo_min": tempo_min[i, j]}

            # Pequeno intervalo cortês entre blocos para respeitar rate limit de QPS
            if b_idx < len(blocos_necessarios):
                time.sleep(0.15)

        # Salvaguarda final: garante que nenhum par interzonal fique zerado se a API omitir algum elemento
        vel_fb = 25.0 if travel_mode == "DRIVE" else (16.0 if travel_mode == "TRANSIT" else 5.0)
        for i in range(n):
            for j in range(n):
                if i != j and dist_km[i, j] <= 0.0:
                    d_fb = max(0.5, _haversine_km(lats[i], lons[i], lats[j], lons[j]) * fator_circuidade_fallback)
                    dist_km[i, j] = round(d_fb, 3)
                    tempo_min[i, j] = round(max(1.5, d_fb / vel_fb * 60.0), 2)
                    resumo["fallbacks"] += 1

        self.save_cache()
        return dist_km, tempo_min, resumo


# ==========================================
# CALIBRAÇÃO EMPÍRICA DE PESOS β_k (NNLS)
# ==========================================

def calibrar_pesos_pois_nnls(
    df_pois: pd.DataFrame,
    excedente_pasfor: np.ndarray,
) -> Tuple[Dict[str, float], np.ndarray, float]:
    """
    Ajusta pesos não-negativos β_k (Non-Negative Least Squares) relacionando os POIs reais
    coletados via Google Places API ao excedente de atração observado no PASFOR:

        Excedente_j ≈ Σ_k β_k · POI_{j,k} + β_r · log_ratings_j

    Retorna: (dicionário de pesos β_k, vetor de atração estimada por POIs, R² do ajuste).
    """
    feature_cols = [f"poi_{cat}" for cat in CATEGORIAS_POIS] + ["log_ratings_total"]
    X = df_pois[feature_cols].to_numpy(dtype=float)
    y = np.asarray(excedente_pasfor, dtype=float)

    if len(y) < 3 or np.all(X == 0) or np.std(y) == 0:
        pesos = PESOS_POIS_PADRAO.copy()
        y_hat = df_pois["score_pois_google_real"].to_numpy(dtype=float)
        return pesos, y_hat, 0.0

    coef, _ = nnls(X, y)
    y_hat = X @ coef

    r2 = float(np.corrcoef(y, y_hat)[0, 1] ** 2) if np.std(y_hat) > 0 else 0.0
    chaves = list(CATEGORIAS_POIS.keys()) + ["intensidade_avaliacoes"]
    pesos_calibrados = {k: round(float(v), 2) for k, v in zip(chaves, coef)}
    return pesos_calibrados, y_hat, r2


def aplicar_pesos_pois(df_pois: pd.DataFrame, pesos: Dict[str, float]) -> np.ndarray:
    """Calcula o excedente sintético de atração de POIs para qualquer cidade usando pesos β_k."""
    score = np.zeros(len(df_pois), dtype=float)
    for cat in CATEGORIAS_POIS:
        col = f"poi_{cat}"
        if col in df_pois.columns:
            score += df_pois[col].to_numpy(dtype=float) * float(pesos.get(cat, 0.0))
    if "log_ratings_total" in df_pois.columns:
        score += df_pois["log_ratings_total"].to_numpy(dtype=float) * float(
            pesos.get("intensidade_avaliacoes", 0.0)
        )
    return np.maximum(0.0, score)
