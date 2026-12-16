"""
GoIA / SAD-OD — Módulo Gerador Automático de Minuta de Plano de Mobilidade Urbana (PlanMob)
Estrutura consolidada nos 8 Eixos Temáticos (padrão PNMU Lei 12.587/2012 + referência BID/Ceará).

Transforma qualquer Matriz O/D gerada no motor GoIA / SAD-OD em:
  1. Diagnóstico orientado por dados (polos atratores, bairros dormitório, corredores críticos e alertas modais);
  2. Prognóstico 5 / 10 / 20 anos (Cenário Tendencial, Economicamente Otimista PIB e Cenário Com PlanMob);
  3. Portfólio estruturante nos 8 Eixos Temáticos dimensionado à escala da cidade;
  4. Estimativa paramétrica preliminar de CAPEX (referência SINAPI / SEINFRA / BID);
  5. Exportação imediata da Minuta em Markdown (.md) e Caderno Executivo HTML A4 pronto para PDF.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional
import html

import numpy as np
import pandas as pd


@dataclass
class PerfilMunicipioPlanMob:
    municipio: str
    uf: str = "CE"
    regiao_metropolitana: str = "Região Metropolitana"
    ano_base: int = 2026
    populacao_base: int = 82602
    area_km2: float = 608.1
    taxa_cresc_pop_aa: float = 1.65  # % a.a. média no curto prazo (com desaceleração suave)
    taxa_cresc_pib_aa: float = 2.30  # % a.a. referência IPEA Ceará (cenário otimista)
    frota_total: int = 30873
    pct_motos_frota: float = 54.0
    pct_autos_frota: float = 31.0
    obitos_moto_pct: float = 83.3
    share_ativo: float = 34.0
    share_moto: float = 33.0
    share_auto: float = 20.0
    share_tp: float = 13.0
    notas_legais: str = "Política Nacional de Mobilidade Urbana (Lei Federal nº 12.587/2012) e Plano Diretor Municipal vigente."
    planos_setoriais_resumo: str = ""
    temas_setoriais: str = ""


def _fmt_int(val: float) -> str:
    return f"{int(round(float(val))):,}".replace(",", ".")


def _fmt_brl(val: float) -> str:
    s = f"{float(val):,.2f}"
    return "R$ " + s.replace(",", "X").replace(".", ",").replace("X", ".")


def diagnosticar_od_para_planmob(
    df_zonas: pd.DataFrame,
    df_pares: pd.DataFrame,
    perfil: PerfilMunicipioPlanMob,
) -> Dict[str, Any]:
    """
    Extrai diagnóstico estruturado diretamente dos DataFrames produzidos pelo motor SAD-OD
    (compatível tanto com `simular_od_fortaleza` quanto com `simular_nova_cidade`).
    """
    dz = df_zonas.copy()
    dp = df_pares.copy()

    col_nome = "bairro_nome" if "bairro_nome" in dz.columns else ("zona" if "zona" in dz.columns else dz.columns[0])
    col_atr = (
        "atracao_sintetica_total"
        if "atracao_sintetica_total" in dz.columns
        else ("atracao_total" if "atracao_total" in dz.columns else "viagens_totais")
    )
    if col_atr not in dz.columns:
        dz[col_atr] = 0.0
    col_pop = (
        "populacao_2010"
        if "populacao_2010" in dz.columns
        else ("populacao" if "populacao" in dz.columns else ("pop_2026" if "pop_2026" in dz.columns else None))
    )
    col_poi = "share_poi_pct" if "share_poi_pct" in dz.columns else None

    col_fluxo = (
        "sintetico_goia"
        if "sintetico_goia" in dp.columns
        else ("viagens_sinteticas" if "viagens_sinteticas" in dp.columns else "viagens_geral")
    )
    col_dist = "distancia_km" if "distancia_km" in dp.columns else ("dist_km_google" if "dist_km_google" in dp.columns else None)

    viagens_totais = float(dz[col_atr].sum()) if col_atr in dz.columns and dz[col_atr].sum() > 0 else float(dp[col_fluxo].sum())

    # Polos atratores (maior share POI ou maior atração)
    if col_poi is not None:
        top_atratores = dz.sort_values([col_poi, col_atr], ascending=[False, False]).head(5)
        bairros_dormitorio = (
            dz[dz[col_pop] > 0].sort_values([col_poi, col_pop], ascending=[True, False]).head(5)
            if col_pop
            else dz.sort_values(col_poi, ascending=True).head(5)
        )
    else:
        top_atratores = dz.sort_values(col_atr, ascending=False).head(5)
        bairros_dormitorio = dz.sort_values(col_atr, ascending=True).head(5)

    # Corredores bidirecionais
    corredores_map: Dict[tuple, Dict[str, Any]] = {}
    if not dp.empty and col_fluxo in dp.columns:
        col_o = "origem" if "origem" in dp.columns else "zona_origem"
        col_d = "destino" if "destino" in dp.columns else "zona_destino"
        for row in dp.itertuples(index=False):
            o = str(getattr(row, col_o))
            d = str(getattr(row, col_d))
            if o == d:
                continue
            v = float(getattr(row, col_fluxo))
            dk = float(getattr(row, col_dist)) if col_dist else 3.0
            key = (o, d) if o < d else (d, o)
            if key not in corredores_map:
                corredores_map[key] = {"par": f"{key[0]} ↔ {key[1]}", "viagens_bidirecionais": 0.0, "dist_km": dk}
            corredores_map[key]["viagens_bidirecionais"] += v
            corredores_map[key]["dist_km"] = (corredores_map[key]["dist_km"] + dk) * 0.5

    df_top_corr = (
        pd.DataFrame(list(corredores_map.values()))
        .sort_values("viagens_bidirecionais", ascending=False)
        .head(10)
        .reset_index(drop=True)
        if corredores_map
        else pd.DataFrame(columns=["par", "viagens_bidirecionais", "dist_km"])
    )

    # Alertas diagnósticos automáticos
    alertas: List[str] = []
    if perfil.pct_motos_frota >= 40.0 or perfil.share_moto >= 25.0:
        alertas.append(
            f"Hiperdependência de motocicletas ({perfil.pct_motos_frota:.0f}% da frota; {perfil.share_moto:.0f}% das viagens) "
            f"associada a alta letalidade ({perfil.obitos_moto_pct:.1f}% dos óbitos) → exige Programa Moto Segura no Eixo 03."
        )
    if perfil.share_tp < 20.0:
        alertas.append(
            f"Baixa participação do Transporte Público ({perfil.share_tp:.1f}%) → exige reestruturação tronco-alimentadora, "
            "abrigos multimodais e subsídio/integração tarifária no Eixo 05."
        )
    if perfil.share_ativo >= 28.0:
        alertas.append(
            f"Forte vocação para Modos Ativos ({perfil.share_ativo:.1f}% das viagens) → alto retorno social para Zona 30, "
            "padronização de calçadas NBR 9050 e malha cicloviária conectada (Eixos 02 e 04)."
        )

    return {
        "n_zonas": int(len(dz)),
        "viagens_dia_base": round(viagens_totais, 0),
        "viagens_externas_est": round(viagens_totais * 0.21, 0),
        "top_atratores": top_atratores[col_nome].astype(str).tolist(),
        "bairros_dormitorio": bairros_dormitorio[col_nome].astype(str).tolist(),
        "df_top_corredores": df_top_corr,
        "alertas_criticos": alertas,
    }


def gerar_prognostico_planmob(
    perfil: PerfilMunicipioPlanMob,
    viagens_base: float,
    viagens_externas_base: float = 0.0,
) -> pd.DataFrame:
    """
    Modela cenários de 5, 10 e 20 anos (Tendencial, Economicamente Otimista PIB e Com PlanMob)
    seguindo a metodologia de avaliação estratégica adotada no PlanMob Maracanaú / BID.
    """
    horizontes = [
        (0, "Ano Base (0 anos)", 1.00, 1.00),
        (5, "Curto Prazo (5a)", 0.95, 1.00),
        (10, "Médio Prazo (10a)", 0.85, 1.00),
        (20, "Longo Prazo (20a)", 0.72, 1.00),
    ]
    r_pop = perfil.taxa_cresc_pop_aa / 100.0
    r_pib = perfil.taxa_cresc_pib_aa / 100.0
    frac_ext = min(0.45, max(0.0, viagens_externas_base / max(viagens_base, 1.0)))

    linhas: List[Dict[str, Any]] = []
    for dt, rotulo, desac_pop, _ in horizontes:
        ano = perfil.ano_base + dt
        if dt == 0:
            linhas.append(
                {
                    "Ano": ano,
                    "Horizonte": rotulo,
                    "Cenário": "Base Atual",
                    "População Est.": int(perfil.populacao_base),
                    "Viagens/dia Total": int(round(viagens_base)),
                    "Viagens Internas": int(round(viagens_base * (1.0 - frac_ext))),
                    "Viagens Externas/RM": int(round(viagens_base * frac_ext)),
                    "Ativo (%)": round(perfil.share_ativo, 1),
                    "Moto (%)": round(perfil.share_moto, 1),
                    "Auto (%)": round(perfil.share_auto, 1),
                    "TP (%)": round(perfil.share_tp, 1),
                    "Frota Est.": int(perfil.frota_total),
                    "Malha Saturada (%)": 4.8,
                    "Vel. Média (km/h)": 34.5,
                }
            )
            continue

        f_pop_tend = (1.0 + r_pop * desac_pop) ** dt
        f_pop_otim = (1.0 + (r_pop * desac_pop + 0.004)) ** dt
        f_pib_extra = (1.0 + r_pib * 0.35) ** dt  # elasticidade PIB sobre geração de viagens

        pop_t = int(round(perfil.populacao_base * f_pop_tend))
        pop_o = int(round(perfil.populacao_base * f_pop_otim))
        v_t = int(round(viagens_base * f_pop_tend * (1.0 + 0.005 * dt)))
        v_o = int(round(viagens_base * f_pop_otim * f_pib_extra))

        frac = dt / 20.0
        # 1. Tendencial (Sem Plano) — erosão gradual de modos ativos e TP
        at_t = max(18.0, perfil.share_ativo - 8.5 * frac)
        tp_t = max(7.0, perfil.share_tp - 3.5 * frac)
        mo_t = min(46.0, perfil.share_moto + 6.5 * frac)
        au_t = round(100.0 - at_t - tp_t - mo_t, 1)
        frota_t = int(round(perfil.frota_total * (1.0 + 0.044 * dt)))
        sat_t = round(4.8 + 12.0 * frac, 1)
        vel_t = round(max(19.0, 34.5 - 10.0 * frac), 1)

        linhas.append(
            {
                "Ano": ano,
                "Horizonte": rotulo,
                "Cenário": "Tendencial (Sem Plano)",
                "População Est.": pop_t,
                "Viagens/dia Total": v_t,
                "Viagens Internas": int(round(v_t * (1.0 - min(0.50, frac_ext * 1.12)))),
                "Viagens Externas/RM": int(round(v_t * min(0.50, frac_ext * 1.12))),
                "Ativo (%)": round(at_t, 1),
                "Moto (%)": round(mo_t, 1),
                "Auto (%)": round(au_t, 1),
                "TP (%)": round(tp_t, 1),
                "Frota Est.": frota_t,
                "Malha Saturada (%)": sat_t,
                "Vel. Média (km/h)": vel_t,
            }
        )

        # 2. Economicamente Otimista (Sem Plano) — pressão máxima na rede
        at_o = max(16.0, perfil.share_ativo - 11.0 * frac)
        tp_o = max(6.5, perfil.share_tp - 4.5 * frac)
        mo_o = min(47.0, perfil.share_moto + 7.0 * frac)
        au_o = round(100.0 - at_o - tp_o - mo_o, 1)
        frota_o = int(round(perfil.frota_total * (1.0 + 0.062 * dt)))
        sat_o = round(4.8 + 16.7 * frac, 1)
        vel_o = round(max(16.5, 34.5 - 13.1 * frac), 1)

        linhas.append(
            {
                "Ano": ano,
                "Horizonte": rotulo,
                "Cenário": "Otimista (Sem Plano)",
                "População Est.": pop_o,
                "Viagens/dia Total": v_o,
                "Viagens Internas": int(round(v_o * (1.0 - min(0.55, frac_ext * 1.20)))),
                "Viagens Externas/RM": int(round(v_o * min(0.55, frac_ext * 1.20))),
                "Ativo (%)": round(at_o, 1),
                "Moto (%)": round(mo_o, 1),
                "Auto (%)": round(au_o, 1),
                "TP (%)": round(tp_o, 1),
                "Frota Est.": frota_o,
                "Malha Saturada (%)": sat_o,
                "Vel. Média (km/h)": vel_o,
            }
        )

        # 3. Cenário Com PlanMob (Meta de Transferência Modal Sustentável)
        at_p = min(45.0, perfil.share_ativo + 6.0 * frac)
        tp_p = min(35.0, perfil.share_tp + 10.0 * frac)
        mo_p = max(14.0, perfil.share_moto - 11.0 * frac)
        au_p = round(100.0 - at_p - tp_p - mo_p, 1)
        frota_p = int(round(perfil.frota_total * (1.0 + 0.033 * dt)))
        sat_p = round(4.8 + 1.6 * frac, 1)
        vel_p = round(34.5 + 1.7 * frac, 1)

        linhas.append(
            {
                "Ano": ano,
                "Horizonte": rotulo,
                "Cenário": "Com PlanMob (Meta)",
                "População Est.": pop_o,
                "Viagens/dia Total": v_o,
                "Viagens Internas": int(round(v_o * (1.0 - min(0.55, frac_ext * 1.20)))),
                "Viagens Externas/RM": int(round(v_o * min(0.55, frac_ext * 1.20))),
                "Ativo (%)": round(at_p, 1),
                "Moto (%)": round(mo_p, 1),
                "Auto (%)": round(au_p, 1),
                "TP (%)": round(tp_p, 1),
                "Frota Est.": frota_p,
                "Malha Saturada (%)": sat_p,
                "Vel. Média (km/h)": vel_p,
            }
        )

    return pd.DataFrame(linhas)


def gerar_eixos_e_orcamento_planmob(
    perfil: PerfilMunicipioPlanMob,
    diagnostico: Dict[str, Any],
) -> pd.DataFrame:
    """
    Dimensiona os 8 Eixos Temáticos (metas físicas e estimativa paramétrica de CAPEX para 20 anos)
    automaticamente proporcionais à escala populacional e demanda O/D da cidade analisada.
    """
    escala = max(0.35, float(perfil.populacao_base) / 82602.0)
    # Elasticidade sublinear (economias de escala em infraestrutura para cidades maiores)
    f_infra = escala ** 0.85

    km_calcadas = max(10, int(round(32 * f_infra)))
    km_ciclo = max(12, int(round(42 * f_infra)))
    n_conexoes = max(5, int(round(13 * (escala ** 0.55))))
    n_semaforos = max(3, int(round(6 * (escala ** 0.65))))
    n_terminais = max(1, int(round(3 * (escala ** 0.50))))
    n_abrigos = max(20, int(round(65 * f_infra)))
    n_paraciclos = max(10, int(round(25 * f_infra)))

    polos_txt = ", ".join(diagnostico["top_atratores"][:3]) if diagnostico["top_atratores"] else "Área Central"
    dorm_txt = ", ".join(diagnostico["bairros_dormitorio"][:3]) if diagnostico["bairros_dormitorio"] else "Bairros Periféricos"

    eixos = [
        {
            "Eixo": "Eixo 01",
            "Título do Eixo": "Crescimento ordenado e conectividade urbana",
            "Horizonte": "Curto a Longo Prazo",
            "Metas Físicas Dimensionadas": (
                f"{n_conexoes} conexões viárias estruturantes integrando {dorm_txt} a {polos_txt}; "
                "parques lineares, arborização de passeios e incentivo a uso misto em centralidades"
            ),
            "Principais Benefícios": "Redução de até 28% na distância média interbairros e desconcentração de viagens sobre o Centro",
            "Custo Estimado (R$)": round(38_450_000.0 * f_infra, -4),
        },
        {
            "Eixo": "Eixo 02",
            "Título do Eixo": "Democratização dos deslocamentos e acessibilidade universal",
            "Horizonte": "Curto e Médio Prazo",
            "Metas Físicas Dimensionadas": (
                f"{km_calcadas} km de calçadas padronizadas (ABNT NBR 9050/16537 — Padrões A, B e C), "
                f"rotas acessíveis prioritárias em {polos_txt} e 100% dos pontos de TP nivelados"
            ),
            "Principais Benefícios": "Redução de até 25% nos atropelamentos e acessibilidade plena a escolas, hospitais e comércio",
            "Custo Estimado (R$)": round(14_280_000.0 * f_infra, -4),
        },
        {
            "Eixo": "Eixo 03",
            "Título do Eixo": "Segurança viária, proteção ao motociclista e fluidez",
            "Horizonte": "Curto a Longo Prazo",
            "Metas Físicas Dimensionadas": (
                f"Programa Moto Segura ({perfil.obitos_moto_pct:.1f}% dos óbitos locais), {n_semaforos} interseções "
                "semaforizadas inteligentes, binários urbanos, recapeamento ponderado e duplicações críticas"
            ),
            "Principais Benefícios": "Redução de até 45% nas mortes com motocicletas e ganho de +35% na velocidade operacional",
            "Custo Estimado (R$)": round(54_620_000.0 * f_infra, -4),
        },
        {
            "Eixo": "Eixo 04",
            "Título do Eixo": "Estímulo aos modos ativos (pedestre e bicicleta)",
            "Horizonte": "Curto e Médio Prazo",
            "Metas Físicas Dimensionadas": (
                f"Zona 30 na região central ({polos_txt}) e entornos escolares, {km_ciclo} km de malha cicloviária "
                f"(3 lotes: curto/médio/longo), {n_paraciclos} paraciclos/bicicletários e urbanismo tático"
            ),
            "Principais Benefícios": "Elevação de modos ativos para ~40% da matriz e 88% dos domicílios urbanos a ≤500 m de ciclovia",
            "Custo Estimado (R$)": round(18_940_000.0 * f_infra, -4),
        },
        {
            "Eixo": "Eixo 05",
            "Título do Eixo": "Estruturação do transporte coletivo e integração regional",
            "Horizonte": "Curto a Longo Prazo",
            "Metas Físicas Dimensionadas": (
                f"{n_terminais} miniterminal(is) multimodal(is), {n_abrigos} abrigos padronizados com informação/paraciclos, "
                f"rede tronco-alimentadora atendendo {dorm_txt}, bilhetagem integrada e subsídio estudantil/CadÚnico"
            ),
            "Principais Benefícios": f"Elevação do Transporte Público de {perfil.share_tp:.0f}% para {min(35.0, perfil.share_tp + 10.0):.0f}% e cobertura >92% dos domicílios",
            "Custo Estimado (R$)": round(46_800_000.0 * f_infra, -4),
        },
        {
            "Eixo": "Eixo 06",
            "Título do Eixo": "Readequação de áreas de estacionamento",
            "Horizonte": "Curto Prazo",
            "Metas Físicas Dimensionadas": (
                f"Zona Azul Digital em {polos_txt}, bolsões exclusivos para motocicletas no comércio central "
                "e estacionamentos dissuasórios integrados aos miniterminais"
            ),
            "Principais Benefícios": "+120% rotatividade comercial e liberação de calçadas e faixas de rolamento no Centro",
            "Custo Estimado (R$)": round(1_480_000.0 * (escala ** 0.70), -4),
        },
        {
            "Eixo": "Eixo 07",
            "Título do Eixo": "Logística urbana e circulação de veículos de carga",
            "Horizonte": "Curto e Médio Prazo",
            "Metas Físicas Dimensionadas": (
                f"Rotas prioritárias de carga nos eixos rodoviários/industriais, Zona de Restrição de Carga em {polos_txt}, "
                "baías demarcadas de carga/descarga, Plataforma Logística, rotas AET e Pontos do Entregador"
            ),
            "Principais Benefícios": "Proteção do centro urbano contra veículos pesados e redução de 30% nos sinistros de carga",
            "Custo Estimado (R$)": round(16_350_000.0 * f_infra, -4),
        },
        {
            "Eixo": "Eixo 08",
            "Título do Eixo": "Gestão pública, governança e monitoramento digital (GoIA)",
            "Horizonte": "Curto Prazo (Contínuo)",
            "Metas Físicas Dimensionadas": (
                "Conferência Bienal de Mobilidade, 4 Células Técnicas (Ativa, Trânsito, TP, Fiscalização) "
                "e Observatório Digital Permanente GoIA / SAD-OD para revisão de indicadores PNMU"
            ),
            "Principais Benefícios": "Governança baseada em dados O/D e habilitação plena a recursos federais (OGU/PAC) e BID",
            "Custo Estimado (R$)": round(2_180_000.0 * (escala ** 0.55), -4),
        },
    ]

    df = pd.DataFrame(eixos)
    tot = float(df["Custo Estimado (R$)"].sum())
    df["Participação CAPEX (%)"] = np.round(df["Custo Estimado (R$)"] / max(tot, 1.0) * 100.0, 1)
    return df


def calcular_acb_planmob(
    perfil: PerfilMunicipioPlanMob,
    df_prog: pd.DataFrame,
    df_eixos: pd.DataFrame,
    taxa_desconto_aa: float = 8.5,
    renda_media_rs: float = 2150.0,
) -> Dict[str, Any]:
    """
    Análise Custo-Benefício Econômica (ACB — Horizonte 20 anos, padrão BID / IPEA / ANTP):
      - Custos: desembolso CAPEX escalonado (35% anos 1-5, 40% anos 6-10, 25% anos 11-20) + OPEX anual (2,2% do estoque).
      - Benefício 1 (VOT): economia de tempo em viagens motorizadas (Com PlanMob vs. Otimista Sem Plano).
      - Benefício 2 (Segurança Viária — IPEA): redução progressiva de óbitos e sinistros graves (até -42%).
      - Benefício 3 (VOC & Carbono): redução de km motorizados individuais (transferência para Ativo/TP) + tCO₂ evitadas.
    Retorna VPL, TIR (%), Razão B/C, Payback Social, Vidas Salvas, tCO₂ Evitadas e fluxo de caixa anual.
    """
    capex_tot = float(df_eixos["Custo Estimado (R$)"].sum())
    r = max(0.01, float(taxa_desconto_aa) / 100.0)

    # Interpolação linear dos cenários Otimista (Sem Plano) e Com PlanMob para os anos t = 1..20
    otim = df_prog[df_prog["Cenário"].isin(["Base Atual", "Otimista (Sem Plano)"])].sort_values("Ano")
    plan = df_prog[df_prog["Cenário"].isin(["Base Atual", "Com PlanMob (Meta)"])].sort_values("Ano")
    anos_ref = otim["Ano"].to_numpy(dtype=float) - float(perfil.ano_base)

    # Valor da hora de viagem (VOT = 45% do rendimento/hora médio municipal; 176 h/mês)
    vot_hora = max(4.5, (float(renda_media_rs) / 176.0) * 0.45)
    # Taxa basal de sinistros graves/óbitos (calibrada na média estadual CE / RENAEST: ~10 óbitos/100k hab/ano)
    obitos_base_ano = max(2.0, (perfil.populacao_base / 100_000.0) * (8.5 + (perfil.pct_motos_frota - 35.0) * 0.14))
    feridos_base_ano = obitos_base_ano * 5.2
    custo_obito_ipea = 1_150_000.0
    custo_ferido_ipea = 145_000.0
    dist_media_motor_km = 4.8 if perfil.populacao_base < 150_000 else (6.5 if perfil.populacao_base < 600_000 else 8.8)

    fluxos: List[Dict[str, Any]] = []
    capex_acum = 0.0
    vp_custos = 0.0
    vp_benef = 0.0
    vp_vot = 0.0
    vp_seg = 0.0
    vp_voc = 0.0
    vidas_salvas_tot = 0.0
    co2_evitado_tot = 0.0
    saldo_vp_acum = 0.0
    payback_anos: Optional[int] = None
    cfs: List[float] = []

    for t in range(1, 21):
        ano = perfil.ano_base + t
        # Curva de desembolso CAPEX (35% curto 1-5, 40% médio 6-10, 25% longo 11-20)
        if t <= 5:
            capex_t = capex_tot * 0.35 / 5.0
        elif t <= 10:
            capex_t = capex_tot * 0.40 / 5.0
        else:
            capex_t = capex_tot * 0.25 / 10.0
        capex_acum += capex_t
        opex_t = capex_acum * 0.022
        custo_t = capex_t + opex_t

        # Maturidade operacional dos benefícios (sobe suavemente conforme obras entram em operação)
        maturidade = min(1.0, (t / 8.0) ** 1.15)

        viag_t = float(np.interp(t, anos_ref, otim["Viagens/dia Total"].to_numpy(dtype=float)))
        vel_sem = float(np.interp(t, anos_ref, otim["Vel. Média (km/h)"].to_numpy(dtype=float)))
        vel_com = float(np.interp(t, anos_ref, plan["Vel. Média (km/h)"].to_numpy(dtype=float)))
        motor_sem = float(np.interp(t, anos_ref, (otim["Moto (%)"] + otim["Auto (%)"]).to_numpy(dtype=float))) / 100.0
        motor_com = float(np.interp(t, anos_ref, (plan["Moto (%)"] + plan["Auto (%)"]).to_numpy(dtype=float))) / 100.0

        # 1. Benefício VOT (economia de tempo em viagens motorizadas/coletivas — 300 dias úteis eq./ano)
        horas_poupadas_viag = max(0.0, (dist_media_motor_km / max(vel_sem, 12.0)) - (dist_media_motor_km / max(vel_com, 15.0)))
        viag_beneficiadas_dia = viag_t * 0.58  # viagens motorizadas + TP afetadas pela fluidez
        ben_vot_t = viag_beneficiadas_dia * horas_poupadas_viag * 300.0 * vot_hora * maturidade

        # 2. Benefício Segurança Viária (redução progressiva até 42% dos óbitos e 34% dos feridos)
        red_ob = 0.42 * maturidade
        red_fe = 0.34 * maturidade
        fator_pop = (1.0 + perfil.taxa_cresc_pop_aa / 100.0) ** (t * 0.7)
        vidas_t = obitos_base_ano * fator_pop * red_ob
        feridos_ev_t = feridos_base_ano * fator_pop * red_fe
        ben_seg_t = vidas_t * custo_obito_ipea + feridos_ev_t * custo_ferido_ipea
        vidas_salvas_tot += vidas_t

        # 3. Benefício VOC + Emissões CO₂ (transferência de viagens individuais Moto/Auto para Ativo/TP)
        delta_motor = max(0.0, motor_sem - motor_com)
        km_evitados_ano = viag_t * delta_motor * dist_media_motor_km * 300.0 * maturidade
        tco2_t = km_evitados_ano * 0.000125  # 125 g CO₂/km médio (mix moto+auto)
        ben_voc_t = km_evitados_ano * 0.56 + tco2_t * 260.0
        co2_evitado_tot += tco2_t

        ben_tot_t = ben_vot_t + ben_seg_t + ben_voc_t
        liq_t = ben_tot_t - custo_t
        cfs.append(liq_t)

        f_desc = 1.0 / ((1.0 + r) ** t)
        vp_custos += custo_t * f_desc
        vp_benef += ben_tot_t * f_desc
        vp_vot += ben_vot_t * f_desc
        vp_seg += ben_seg_t * f_desc
        vp_voc += ben_voc_t * f_desc
        saldo_vp_acum += liq_t * f_desc
        if payback_anos is None and saldo_vp_acum >= 0:
            payback_anos = t

        fluxos.append(
            {
                "Ano": ano,
                "CAPEX + OPEX (R$)": round(custo_t, 0),
                "Benefício Tempo VOT (R$)": round(ben_vot_t, 0),
                "Benefício Segurança IPEA (R$)": round(ben_seg_t, 0),
                "Benefício VOC + CO₂ (R$)": round(ben_voc_t, 0),
                "Benefício Total (R$)": round(ben_tot_t, 0),
                "Fluxo Líquido (R$)": round(liq_t, 0),
                "VP Acumulado (R$)": round(saldo_vp_acum, 0),
            }
        )

    vpl = vp_benef - vp_custos
    bc_ratio = vp_benef / max(vp_custos, 1.0)

    # Cálculo robusto da TIR Econômica via bissecção (sem dependências extras)
    def _npv(rate: float) -> float:
        return sum(cf / ((1.0 + rate) ** (i + 1)) for i, cf in enumerate(cfs))

    tir_pct: Optional[float] = None
    lo_r, hi_r = -0.20, 1.50
    if _npv(lo_r) > 0 and _npv(hi_r) < 0:
        for _ in range(50):
            mid = 0.5 * (lo_r + hi_r)
            if _npv(mid) > 0:
                lo_r = mid
            else:
                hi_r = mid
        tir_pct = round(0.5 * (lo_r + hi_r) * 100.0, 1)
    elif _npv(hi_r) >= 0:
        tir_pct = 150.0

    return {
        "taxa_desconto_aa": taxa_desconto_aa,
        "vp_custos": round(vp_custos, 2),
        "vp_beneficios": round(vp_benef, 2),
        "vp_vot": round(vp_vot, 2),
        "vp_seguranca": round(vp_seg, 2),
        "vp_voc_co2": round(vp_voc, 2),
        "vpl": round(vpl, 2),
        "bc_ratio": round(bc_ratio, 2),
        "tir_pct": tir_pct,
        "payback_anos": payback_anos,
        "vidas_salvas_20a": int(round(vidas_salvas_tot)),
        "tco2_evitadas_20a": int(round(co2_evitado_tot)),
        "df_fluxo_anual": pd.DataFrame(fluxos),
    }


def avaliar_corredores_plano_anterior(
    df_pares: pd.DataFrame,
    df_corredores: pd.DataFrame,
) -> pd.DataFrame:
    """
    Cruza uma tabela editável de corredores previstos em Plano Diretor / PlanMob anterior
    (colunas: `referencia`, `corredor`, `zona_a`, `zona_b`) com a Matriz O/D calculada.
    """
    if df_pares is None or df_pares.empty or df_corredores is None or df_corredores.empty:
        return pd.DataFrame()
    col_f = "viagens_sinteticas" if "viagens_sinteticas" in df_pares.columns else (
        "sintetico_goia" if "sintetico_goia" in df_pares.columns else "viagens_geral"
    )
    mapa = {
        (str(r.origem), str(r.destino)): float(getattr(r, col_f))
        for r in df_pares.itertuples(index=False)
    }
    tot_inter = max(float(df_pares[col_f].sum()), 1.0)
    linhas = []
    for r in df_corredores.itertuples(index=False):
        za = str(getattr(r, "zona_a", "")).strip()
        zb = str(getattr(r, "zona_b", "")).strip()
        if not za or not zb or za == zb:
            continue
        v = mapa.get((za, zb), 0.0) + mapa.get((zb, za), 0.0)
        linhas.append(
            {
                "Referência Legal": str(getattr(r, "referencia", "Plano Anterior")),
                "Corredor / Intervenção": str(getattr(r, "corredor", f"{za} ↔ {zb}")),
                "Origem ↔ Destino": f"{za} ↔ {zb}",
                "Demanda O/D Bidirecional (viag/dia)": int(round(v)),
                "Participação na Rede (%)": round(v / tot_inter * 100.0, 2),
            }
        )
    if not linhas:
        return pd.DataFrame()
    return pd.DataFrame(linhas).sort_values("Demanda O/D Bidirecional (viag/dia)", ascending=False).reset_index(drop=True)


def gerar_minuta_projeto_lei(
    perfil: PerfilMunicipioPlanMob,
    df_eixos: pd.DataFrame,
    acb: Optional[Dict[str, Any]] = None,
) -> str:
    """Gera uma Minuta Estruturada de Projeto de Lei Municipal do PlanMob (Arts. 24–25 da Lei 12.587/2012)."""
    ano_fim = perfil.ano_base + 20
    capex_tot = float(df_eixos["Custo Estimado (R$)"].sum())
    incisos_eixos = "\n".join(
        f"    {i} — **{r[0]} — {r[1]}:** {r[3]};"
        for i, r in enumerate(df_eixos.itertuples(index=False), start=1)
    )
    bc_txt = f" (Razão Benefício/Custo estimada de {acb['bc_ratio']:.2f} e VPL de {_fmt_brl(acb['vpl'])})" if acb else ""
    return f"""# MINUTA DE PROJETO DE LEI MUNICIPAL Nº ___ / {perfil.ano_base}

**INSTITUI O PLANO DE MOBILIDADE URBANA, CICLOVIÁRIO E DE LOGÍSTICA DO MUNICÍPIO DE {perfil.municipio.upper()}/{perfil.uf} (PLANMOB {perfil.ano_base}–{ano_fim}) E DÁ OUTRAS PROVIDÊNCIAS.**

O PREFEITO MUNICIPAL DE {perfil.municipio.upper()}, Estado do {perfil.uf}, no uso das atribuições legais e em cumprimento à Lei Federal nº 12.587, de 3 de janeiro de 2012 (Política Nacional de Mobilidade Urbana — PNMU), submete à apreciação da Câmara Municipal o seguinte Projeto de Lei:

## CAPÍTULO I — DISPOSIÇÕES PRELIMINARES
- **Art. 1º** Fica instituído o **Plano de Mobilidade Urbana de {perfil.municipio}/{perfil.uf} (PlanMob {perfil.ano_base}–{ano_fim})**, instrumento estratégico de planejamento, gestão e regulação do Sistema Municipal de Mobilidade Urbana, integrado ao Plano Diretor Municipal e à {perfil.regiao_metropolitana}.
- **Art. 2º** O PlanMob orienta-se pela prioridade absoluta dos modos de transporte não motorizados sobre os motorizados e dos serviços de transporte público coletivo sobre o transporte individual motorizado.

## CAPÍTULO II — DIRETRIZES E METAS ESTRATÉGICAS ({perfil.ano_base}–{ano_fim})
- **Art. 3º** Constituem metas indicativas de longo prazo do PlanMob {perfil.municipio} até {ano_fim}:
  - I — Ampliar a participação dos **Modos Ativos (a pé e bicicleta)** de `{perfil.share_ativo:.1f}%` para até **`{min(45.0, perfil.share_ativo + 6.0):.1f}%`** das viagens diárias;
  - II — Elevar a participação do **Transporte Público Coletivo** de `{perfil.share_tp:.1f}%` para até **`{min(35.0, perfil.share_tp + 10.0):.1f}%`**;
  - III — Reduzir em no mínimo **40%** a taxa de mortalidade no trânsito, com foco prioritário na proteção de motociclistas e pedestres;
  - IV — Manter o percentual de vias urbanas saturadas abaixo de **7%** no horizonte de 20 anos.

## CAPÍTULO III — DOS OITO EIXOS ESTRUTURANTES
- **Art. 4º** As ações, obras e programas do PlanMob {perfil.municipio} organizam-se em **8 (oito) Eixos Temáticos**, com investimento indicativo de **{_fmt_brl(capex_tot)}** ao longo de 20 anos{bc_txt}:
{incisos_eixos}

## CAPÍTULO IV — GOVERNANÇA, FINANCIAMENTO E REVISÃO
- **Art. 5º** Fica instituído o **Conselho Municipal de Mobilidade Urbana**, de caráter consultivo e deliberativo paritário, e a **Conferência Municipal de Mobilidade Urbana**, convocada a cada 2 (dois) anos para monitoramento de metas.
- **Art. 6º** O Poder Executivo manterá o **Observatório Digital de Mobilidade Urbana**, com atualização periódica da matriz Origem-Destino, indicadores de sinistralidade (RENAEST) e desempenho da rede viária e de transporte público.
- **Art. 7º** Os programas previstos nesta Lei serão financiados por dotações orçamentárias próprias, receitas de estacionamento rotativo (Zona Azul), multas de trânsito (nos termos do CTB), instrumentos urbanísticos do Plano Diretor e operações de crédito/convênios federais (OGU/PAC) e multilaterais (BID/BNDES).
- **Art. 8º** O PlanMob deverá ser avaliado a cada **2 (dois) anos** e revisado integralmente em prazo não superior a **10 (dez) anos**, nos termos da Lei Federal nº 12.587/2012.
- **Art. 9º** Esta Lei entra em vigor na data de sua publicação.

Gabinete do Prefeito de {perfil.municipio}/{perfil.uf}, ___ de ____________ de {perfil.ano_base}.
"""


def exportar_minuta_markdown(
    perfil: PerfilMunicipioPlanMob,
    diagnostico: Dict[str, Any],
    df_prog: pd.DataFrame,
    df_eixos: pd.DataFrame,
    acb: Optional[Dict[str, Any]] = None,
) -> str:
    """Gera a Minuta Completa do Plano de Mobilidade em Markdown estruturado."""
    capex_tot = float(df_eixos["Custo Estimado (R$)"].sum())
    ano_fim = perfil.ano_base + 20
    lines: List[str] = [
        f"# MINUTA DO PLANO DE MOBILIDADE URBANA, CICLOVIÁRIO E DE LOGÍSTICA — {perfil.municipio.upper()}/{perfil.uf} ({perfil.ano_base}–{ano_fim})",
        "",
        f"> **Gerado pela Plataforma GoIA / SAD-OD** | Horizonte: {perfil.ano_base}–{ano_fim} | Alinhamento: {perfil.notas_legais}",
        "",
        "## 1. Contextualização Municipal",
        f"- **Município:** {perfil.municipio}/{perfil.uf} ({perfil.regiao_metropolitana})",
        f"- **População Base ({perfil.ano_base}):** {_fmt_int(perfil.populacao_base)} hab. | **Área:** {perfil.area_km2:.1f} km²",
        f"- **Frota Motorizada:** {_fmt_int(perfil.frota_total)} veículos ({perfil.pct_motos_frota:.1f}% motocicletas | {perfil.pct_autos_frota:.1f}% automóveis)",
        f"- **Demanda O/D Sintética GoIA:** {_fmt_int(diagnostico['viagens_dia_base'])} viagens/dia em {diagnostico['n_zonas']} zonas de tráfego",
        "",
        "## 2. Diagnóstico Orientado pela Matriz O/D",
        f"- **Principais Polos Atratores (Uso do Solo / POIs):** {', '.join(diagnostico['top_atratores'])}",
        f"- **Principais Bairros Geradores / Dormitório:** {', '.join(diagnostico['bairros_dormitorio'])}",
        f"- **Divisão Modal Base:** Ativo `{perfil.share_ativo:.1f}%` | Moto `{perfil.share_moto:.1f}%` | Auto `{perfil.share_auto:.1f}%` | Transporte Público `{perfil.share_tp:.1f}%`",
        "",
        "### Alertas Diagnósticos Prioritários",
    ]
    for al in diagnostico["alertas_criticos"]:
        lines.append(f"- {al}")

    if perfil.planos_setoriais_resumo or perfil.temas_setoriais:
        lines += ["", "### Diretrizes de Planos Setoriais e Fontes Adicionais Incorporadas"]
        if perfil.temas_setoriais:
            lines.append(f"- **Eixos/Temas detectados nos documentos anexados:** {perfil.temas_setoriais}")
        if perfil.planos_setoriais_resumo:
            lines.append(f"- **Síntese documental / diretrizes locais:** {perfil.planos_setoriais_resumo[:1800]}")

    df_corr = diagnostico["df_top_corredores"]
    if not df_corr.empty:
        lines += ["", "### Top Corredores Bidirecionais Identificados na Matriz O/D", "", "| # | Corredor O/D | Viagens Bidirecionais/dia | Distância Média (km) |", "| :---: | :--- | :---: | :---: |"]
        for i, r in enumerate(df_corr.itertuples(index=False), start=1):
            lines.append(f"| {i} | {r.par} | {_fmt_int(r.viagens_bidirecionais)} | {r.dist_km:.1f} km |")

    lines += [
        "",
        f"## 3. Prognóstico de Demanda e Desempenho da Rede ({perfil.ano_base}–{ano_fim})",
        "",
        "| Ano | Horizonte | Cenário | População | Viagens/dia | Ativo | Moto | Auto | TP | Saturação | Vel. (km/h) |",
        "| :---: | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for r in df_prog.itertuples(index=False):
        lines.append(
            f"| {r[0]} | {r[1]} | {r[2]} | {_fmt_int(r[3])} | {_fmt_int(r[4])} | "
            f"{r[7]:.1f}% | {r[8]:.1f}% | {r[9]:.1f}% | {r[10]:.1f}% | {r[12]:.1f}% | {r[13]:.1f} |"
        )

    lines += ["", "## 4. Propostas Consolidadas nos 8 Eixos Temáticos e Custos Estimados", ""]
    for r in df_eixos.itertuples(index=False):
        lines += [
            f"### {r[0]} — {r[1]} ({_fmt_brl(r[5])} | {r[6]:.1f}% do CAPEX)",
            f"- **Horizonte:** {r[2]}",
            f"- **Intervenções Dimensionadas:** {r[3]}",
            f"- **Principais Benefícios:** {r[4]}",
            "",
        ]

    if acb is not None:
        tir_str = f"{acb['tir_pct']:.1f}% a.a." if acb["tir_pct"] is not None else "N/A"
        pb_str = f"{acb['payback_anos']} anos" if acb["payback_anos"] is not None else "> 20 anos"
        lines += [
            "## 5. Análise Custo-Benefício Econômica (ACB — Padrão BID / IPEA / ANTP)",
            f"- **Taxa Social de Desconto:** `{acb['taxa_desconto_aa']:.1f}% a.a.` | **Horizonte:** 20 anos",
            f"- **Valor Presente dos Custos (CAPEX + OPEX):** {_fmt_brl(acb['vp_custos'])}",
            f"- **Valor Presente dos Benefícios Sociais:** {_fmt_brl(acb['vp_beneficios'])} "
            f"(Tempo VOT: {_fmt_brl(acb['vp_vot'])} | Segurança IPEA: {_fmt_brl(acb['vp_seguranca'])} | VOC + CO₂: {_fmt_brl(acb['vp_voc_co2'])})",
            f"- **VPL (Valor Presente Líquido):** **{_fmt_brl(acb['vpl'])}**",
            f"- **Razão Benefício / Custo (B/C):** **`{acb['bc_ratio']:.2f}`** | **TIR Econômica:** **`{tir_str}`** | **Payback Social:** `{pb_str}`",
            f"- **Impactos Sociais Acumulados (20 anos):** ~`{acb['vidas_salvas_20a']}` vidas salvas e ~`{_fmt_int(acb['tco2_evitadas_20a'])}` tCO₂ evitadas.",
            "",
        ]

    lines += [
        "---",
        f"**INVESTIMENTO TOTAL ESTIMADO (20 ANOS): {_fmt_brl(capex_tot)}** (≈ {_fmt_brl(capex_tot / 20.0)}/ano).",
        "",
        "*Documento preliminar gerado automaticamente pelo módulo Gerador PlanMob — GoIA / SAD-OD.*",
    ]
    return "\n".join(lines)


def exportar_minuta_html_a4(
    perfil: PerfilMunicipioPlanMob,
    diagnostico: Dict[str, Any],
    df_prog: pd.DataFrame,
    df_eixos: pd.DataFrame,
    acb: Optional[Dict[str, Any]] = None,
) -> str:
    """Gera Sumário Executivo HTML A4 pronto para impressão/PDF diretamente do navegador."""
    capex_tot = float(df_eixos["Custo Estimado (R$)"].sum())
    ano_fim = perfil.ano_base + 20
    mun = html.escape(f"{perfil.municipio}/{perfil.uf}")

    prog_rows = []
    for r in df_prog.itertuples(index=False):
        cls = ' class="hl"' if "Com PlanMob" in str(r[2]) else ""
        prog_rows.append(
            f"<tr{cls}><td>{r[0]}</td><td>{html.escape(str(r[2]))}</td><td>{_fmt_int(r[3])}</td>"
            f"<td>{_fmt_int(r[4])}</td><td>{r[7]:.1f}%</td><td>{r[8]:.1f}%</td><td>{r[9]:.1f}%</td>"
            f"<td>{r[10]:.1f}%</td><td>{r[12]:.1f}%</td><td>{r[13]:.1f}</td></tr>"
        )

    eixo_rows = []
    for r in df_eixos.itertuples(index=False):
        eixo_rows.append(
            f"<tr><td><b>{html.escape(str(r[0]))}</b> — {html.escape(str(r[1]))}</td>"
            f"<td>{html.escape(str(r[3]))}</td><td>{html.escape(str(r[4]))}</td>"
            f"<td style='text-align:right;white-space:nowrap;'>{_fmt_brl(r[5])}</td>"
            f"<td style='text-align:right;'>{r[6]:.1f}%</td></tr>"
        )

    alert_html = "".join(f"<li>{html.escape(a)}</li>" for a in diagnostico["alertas_criticos"])
    setorial_html = ""
    if perfil.planos_setoriais_resumo or perfil.temas_setoriais:
        partes_s = []
        if perfil.temas_setoriais:
            partes_s.append(f"<b>Temas identificados:</b> {html.escape(perfil.temas_setoriais)}")
        if perfil.planos_setoriais_resumo:
            partes_s.append(f"<b>Diretrizes incorporadas:</b> {html.escape(perfil.planos_setoriais_resumo[:1200])}")
        setorial_html = (
            "<div style='background:#F8FAFC;border-left:4px solid #091D42;padding:10px 14px;margin:10px 0 14px;font-size:12.5px;'>"
            + "<br/>".join(partes_s)
            + "</div>"
        )

    acb_html = ""
    if acb is not None:
        tir_s = f"{acb['tir_pct']:.1f}% a.a." if acb["tir_pct"] is not None else "N/A"
        pb_s = f"{acb['payback_anos']} anos" if acb["payback_anos"] is not None else "> 20 anos"
        acb_html = f"""
  <h2>4. Análise Custo-Benefício Econômica (ACB — 20 Anos, Taxa {acb['taxa_desconto_aa']:.1f}% a.a.)</h2>
  <table>
    <thead><tr><th>Indicador Econômico (Padrão BID / IPEA)</th><th>Valor Estimado</th><th>Interpretação</th></tr></thead>
    <tbody>
      <tr><td><b>Valor Presente dos Custos (CAPEX + OPEX)</b></td><td>{_fmt_brl(acb['vp_custos'])}</td><td>Desembolso escalonado + manutenção 2,2%/ano</td></tr>
      <tr><td><b>Valor Presente dos Benefícios Sociais</b></td><td>{_fmt_brl(acb['vp_beneficios'])}</td><td>VOT ({_fmt_brl(acb['vp_vot'])}) + Segurança IPEA ({_fmt_brl(acb['vp_seguranca'])}) + VOC/CO₂ ({_fmt_brl(acb['vp_voc_co2'])})</td></tr>
      <tr class="hl"><td><b>VPL (Valor Presente Líquido)</b></td><td>{_fmt_brl(acb['vpl'])}</td><td>Retorno econômico líquido positivo para o município</td></tr>
      <tr class="hl"><td><b>Razão Benefício / Custo (B/C) e TIR</b></td><td>B/C = {acb['bc_ratio']:.2f} &nbsp;|&nbsp; TIR = {tir_s}</td><td>Payback social: {pb_s} • ~{acb['vidas_salvas_20a']} vidas salvas • {_fmt_int(acb['tco2_evitadas_20a'])} tCO₂ evitadas</td></tr>
    </tbody>
  </table>"""

    return f"""<!DOCTYPE html>
<html lang="pt-BR"><head><meta charset="UTF-8" />
<title>Sumário Executivo PlanMob — {mun} ({perfil.ano_base}–{ano_fim})</title>
<style>
  body {{ font-family:'Segoe UI',sans-serif; background:#F1F5F9; color:#1E293B; margin:0; padding:0; line-height:1.5; }}
  .page {{ max-width:980px; margin:20px auto; background:#fff; padding:40px 46px; border-radius:10px; box-shadow:0 4px 18px rgba(9,29,66,.08); }}
  .hero {{ background:linear-gradient(120deg,#091D42,#163872); color:#fff; padding:36px 40px; border-radius:10px; border-bottom:6px solid #F09510; margin-bottom:22px; }}
  .hero small {{ color:#F09510; font-weight:700; letter-spacing:.1em; }}
  .hero h1 {{ margin:8px 0; font-size:26px; }}
  .kpis {{ display:grid; grid-template-columns:repeat(4,1fr); gap:10px; margin-top:18px; }}
  .kpi {{ background:rgba(255,255,255,.1); border:1px solid rgba(240,149,16,.5); border-radius:8px; padding:10px; }}
  .kpi b {{ display:block; font-size:18px; color:#F09510; }}
  h2 {{ color:#091D42; border-left:5px solid #F09510; padding-left:10px; margin:22px 0 10px; font-size:18px; }}
  table {{ width:100%; border-collapse:collapse; font-size:12px; margin:10px 0 18px; }}
  th {{ background:#091D42; color:#fff; padding:7px 8px; text-align:left; }}
  td {{ padding:7px 8px; border-bottom:1px solid #E2E8F0; }}
  tr.hl td {{ background:#ECFDF5; font-weight:700; color:#065F46; }}
  tr.tot td {{ background:#091D42; color:#F09510; font-weight:700; }}
  @media print {{ body {{ background:#fff; }} .page {{ box-shadow:none; margin:0; max-width:100%; }} .hero, th, tr.tot td {{ -webkit-print-color-adjust:exact; print-color-adjust:exact; }} }}
</style></head><body><div class="page">
  <div class="hero">
    <small>GoIA / SAD-OD  •  MINUTA AUTOMATIZADA DE PLANO DE MOBILIDADE URBANA</small>
    <h1>PlanMob {mun} ({perfil.ano_base}–{ano_fim})</h1>
    <p>{html.escape(perfil.regiao_metropolitana)} • {html.escape(perfil.notas_legais)}</p>
    <div class="kpis">
      <div class="kpi"><b>{_fmt_int(perfil.populacao_base)}</b><span>População ({perfil.ano_base})</span></div>
      <div class="kpi"><b>{_fmt_int(diagnostico['viagens_dia_base'])}</b><span>Viagens O/D / dia</span></div>
      <div class="kpi"><b>8 Eixos</b><span>Padrão PNMU / BID</span></div>
      <div class="kpi"><b>{_fmt_brl(capex_tot)}</b><span>CAPEX Estimado (20a)</span></div>
    </div>
  </div>
  <h2>1. Diagnóstico Orientado pela Matriz O/D</h2>
  <p><b>Polos Atratores:</b> {html.escape(', '.join(diagnostico['top_atratores']))}<br/>
     <b>Bairros Geradores / Dormitório:</b> {html.escape(', '.join(diagnostico['bairros_dormitorio']))}</p>
  <ul>{alert_html}</ul>
  {setorial_html}
  <h2>2. Prognóstico 5, 10 e 20 Anos ({perfil.ano_base}–{ano_fim})</h2>
  <table><thead><tr><th>Ano</th><th>Cenário</th><th>População</th><th>Viagens/dia</th><th>Ativo</th><th>Moto</th><th>Auto</th><th>TP</th><th>Sat.%</th><th>Vel.</th></tr></thead>
  <tbody>{''.join(prog_rows)}</tbody></table>
  <h2>3. Propostas Consolidadas nos 8 Eixos Temáticos e Orçamento Paramétrico</h2>
  <table><thead><tr><th>Eixo Temático</th><th>Metas Físicas Dimensionadas</th><th>Benefícios</th><th style="text-align:right;">Custo Estimado</th><th style="text-align:right;">%</th></tr></thead>
  <tbody>{''.join(eixo_rows)}
  <tr class="tot"><td colspan="3">INVESTIMENTO TOTAL ESTIMADO (20 ANOS — ≈ {_fmt_brl(capex_tot / 20.0)}/ano)</td><td style="text-align:right;">{_fmt_brl(capex_tot)}</td><td style="text-align:right;">100,0%</td></tr>
  </tbody></table>
  {acb_html}
</div></body></html>"""
