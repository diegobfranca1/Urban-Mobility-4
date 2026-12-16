# GoIA / SAD-OD & PlanMob v1.0 — Ceará (184 Municípios)

Plataforma analítica multi-cidade para **estimativa de Matriz Origem-Destino (Geral + 4 Modos)** e geração automatizada de **Planos de Mobilidade Urbana (Diagnóstico, Prognóstico 5/10/20 anos, 8 Eixos Temáticos, Análise Custo-Benefício e Minuta de Projeto de Lei PNMU)**.

## Arquitetura Replicável
1. **Base Oficial (IBGE + SENATRAN + Planos Anteriores):** Catálogo dos 184 municípios do Ceará (Censo 2022), malha oficial IBGE, frota motorizada e leitura de documentos PDF/DOCX de Planos Diretores e PlanMobs.
2. **Zoneamento Híbrido (OpenStreetMap + Voronoi IBGE):** Coleta automática de bairros/distritos reais via Overpass API recortados pelo limite IBGE, com edição interativa, upload CSV e exportação `.GeoJSON` (QGIS).
3. **Google Maps Platform (Places API New + Routes API v2):** POIs ponderados por popularidade e matriz viária real (distância e tempo) com cache local persistente (`dados/cache_google_apis.json`).
4. **Motor Gravitacional Furness + Divisão Modal por Cidade:** Calibrado empiricamente em Fortaleza/PASFOR ($R^2 = 0{,}8233$) e adaptado ao porte e motorização real de cada município nos 4 modos (**Auto**, **Moto**, **Transporte Público** e **Transporte Ativo — A Pé**).
5. **Gerador PlanMob + Análise Custo-Benefício (ACB):** VPL, TIR Econômica, Razão Benefício/Custo (B/C), Payback Social (VOT + Segurança IPEA + VOC/CO₂) e exportação em **HTML A4 → PDF**, **Markdown**, **Projeto de Lei PNMU** e **CSVs**.
6. **Projetos Portáteis (`.goia.json`):** Salvar e reabrir estudos completos sem custo de banco de dados.

## Deploy no Streamlit Community Cloud
1. Crie um novo repositório no GitHub com o conteúdo desta pasta na raiz (`app.py`, módulos `.py`, `requirements.txt`, `.streamlit/config.toml` e `dados/`).
2. No [Streamlit Community Cloud](https://share.streamlit.io), selecione o repositório e defina **Main file path** como `app.py`.
3. Em **App Settings → Secrets**, cadastre (opcional, para consultas ao vivo Google Places/Routes):
   ```toml
   GOOGLE_MAPS_API_KEY = "SUA_CHAVE_AQUI"
   ```
   *(Nunca faça commit de `.streamlit/secrets.toml` no GitHub.)*
