import streamlit as st
import pandas as pd
import numpy as np
from pathlib import Path
import altair as alt

st.set_page_config(
    page_title="Análises PIX — EPAE",
    layout="wide",
)

# ==================================
# Helpers gerais
# ==================================

def add_custom_css():
    st.markdown(
        """
        <style>
        /* ===========================
           Sidebar: texto branco geral
        ============================ */
        section[data-testid="stSidebar"] * {
          color: #fff !important;
        }

        /* ===========================
           Global — Select/Multiselect
           (BaseWeb: data-baseweb="select")
        ============================ */

        /* Texto digitado no input do select + placeholder */
        [data-baseweb="select"] input[role="combobox"] {
          color: #fff !important;
          caret-color: #fff !important;
          background: transparent !important;
        }
        [data-baseweb="select"] input[role="combobox"]::placeholder {
          color: rgba(255,255,255,0.75) !important;
        }

        /* Valor “pílula” mostrado quando há um item selecionado (single select) */
        [data-baseweb="select"] div[value] {
          color: #fff !important;
        }

        /* Tags do multiselect (texto do chip e ícone de “x”) */
        [data-baseweb="tag"] *,
        [data-baseweb="select"] [data-baseweb="tag"] * {
          color: #fff !important;
          fill: #fff !important;
        }

        /* Ícones (seta, clear, etc.) */
        [data-baseweb="select"] svg {
          color: #fff !important;
          fill: #fff !important;
        }

        /* Opções selecionadas (quando a lista abre). 
           OBS: se o menu tiver fundo claro, remova este bloco. */
        [role="listbox"] [aria-selected="true"] {
          color: #fff !important;
        }

        /* ===========================
           Calendário/DateInput
        ============================ */
        div[data-baseweb="calendar"] button,
        div[data-testid="stDateInput"] input {
          color: #fff !important;
          background: transparent !important;
          caret-color: #fff !important;
        }

        /* ===========================s
           NumberInput
           (mantive seu padrão: texto preto no campo, preto nos botões)
        ============================ */
        input[data-testid="stNumberInput-Input"],
        input[data-testid="stNumberInputField"] {
          color: #000 !important;
          background: #fff !important;
        }
        button[data-testid="stNumberInputStepDown"],
        button[data-testid="stNumberInputStepUp"] {
          color: #000 !important;
          fill: #000 !important;
        }
        button[data-testid="stNumberInputStepDown"] svg,
        button[data-testid="stNumberInputStepUp"] svg {
          fill: #000 !important;
        }

        /* ===========================
           Container do multiselect (fundo claro)
           — ajuste se estiver usando tema escuro total
        ============================ */
        [data-baseweb="select"] [role="combobox"] {
          background: transparent !important; /* ou #1e1e1e no tema dark */
        }

        /* Evita que alguma regra específica do tema sobrescreva */
        [data-baseweb="select"] * {
          text-shadow: none !important;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )

# Chame assim no início do app:
add_custom_css()

def format_brl(valor: float, casas: int = 2) -> str:
    """Formata número em pt-BR com R$ implícito."""
    if pd.isna(valor):
        return "—"
    fmt = f"{{:,.{casas}f}}"
    return fmt.format(valor).replace(",", "X").replace(".", ",").replace("X", ".")


def df_no_index(df: pd.DataFrame):
    """Tenta esconder o índice das tabelas de forma robusta."""
    df2 = df.reset_index(drop=True)
    try:
        return df2.style.hide(axis="index")
    except Exception:
        return df2


def scale_for_chart(df: pd.DataFrame, value_cols):
    """
    Escala colunas de valor para milhões, devolvendo:
    - df_scaled
    - lista de novos nomes de colunas
    - sufixo de unidade (" (R$ mi)")
    """

    # Normaliza value_cols para sempre ser uma lista "normal"
    if isinstance(value_cols, str):
        value_cols = [value_cols]
    else:
        # aceita Index, ndarray, lista, tupla etc.
        value_cols = list(value_cols)

    # Se não tiver coluna ou df vazio, não faz nada
    if df.empty or len(value_cols) == 0:
        return df, value_cols, ""

    # Garante que estamos olhando só para colunas numéricas
    numeric_cols = [
        c for c in value_cols
        if c in df.columns and pd.api.types.is_numeric_dtype(df[c])
    ]

    if len(numeric_cols) == 0:
        # nada numérico para escalar
        return df, value_cols, ""

    # Como você comentou, vamos deixar tudo em milhões
    factor = 1e6
    suffix = " (R$ mi)"

    df_scaled = df.copy()
    new_cols = []

    for col in numeric_cols:
        df_scaled[col] = df_scaled[col] / factor
        new_name = col + suffix
        df_scaled.rename(columns={col: new_name}, inplace=True)
        new_cols.append(new_name)

    return df_scaled, new_cols, suffix


def build_setor_serie(df_filtrado: pd.DataFrame, coluna_setor: str) -> pd.DataFrame:
    """
    Série mensal de valor e nº de transações por setor (pagador ou recebedor).
    """
    df_setor = (
        df_filtrado.groupby([coluna_setor, "data_ref"], as_index=False)
        .agg(
            valor_total=("valor_total", "sum"),
            n_transacoes=("n_transacoes", "sum"),
        )
        .sort_values(["data_ref", coluna_setor])
    )
    df_setor["ticket_medio"] = np.where(
        df_setor["n_transacoes"] > 0,
        df_setor["valor_total"] / df_setor["n_transacoes"],
        np.nan,
    )
    return df_setor

def compute_cagr_por_setor(df_filtrado: pd.DataFrame, coluna_setor: str) -> pd.DataFrame:
    """
    CAGR de valor_total e participação (%) no total para cada setor.
    """
    # Série mensal por setor
    temp = (
        df_filtrado.groupby([coluna_setor, "ano", "mes"], as_index=False)["valor_total"]
        .sum()
    )
    if temp.empty:
        return pd.DataFrame(columns=[coluna_setor, "valor_total", "participacao_%", "cagr_%"])

    temp["ano_mes_num"] = temp["ano"] * 12 + temp["mes"]
    temp = temp.sort_values([coluna_setor, "ano_mes_num"])

    # Primeiro e último ponto por setor
    g = temp.groupby(coluna_setor, group_keys=False)
    first = g.head(1)[[coluna_setor, "valor_total", "ano_mes_num"]].rename(
        columns={"valor_total": "valor_inicio", "ano_mes_num": "ano_mes_inicio"}
    )
    last = g.tail(1)[[coluna_setor, "valor_total", "ano_mes_num"]].rename(
        columns={"valor_total": "valor_fim", "ano_mes_num": "ano_mes_fim"}
    )
    res = pd.merge(first, last, on=coluna_setor, how="inner")

    # Nº de meses e anos
    res["n_meses"] = res["ano_mes_fim"] - res["ano_mes_inicio"]
    # se n_meses <= 0, vamos tratar como "sem horizonte" → CAGR = 0
    res["n_anos"] = np.where(res["n_meses"] > 0, res["n_meses"] / 12.0, 0.0)

    # CAGR
    def _cagr(row):
        vi, vf, ny = row["valor_inicio"], row["valor_fim"], row["n_anos"]
        # valores não positivos não fazem sentido pra CAGR
        if vi <= 0 or vf <= 0:
            return np.nan
        # se não há horizonte (apenas um ponto / mesmo mês), considera crescimento 0
        if ny <= 0:
            return 0.0
        return (vf / vi) ** (1 / ny) - 1

    res["cagr"] = res.apply(_cagr, axis=1)

    # Total no período e participação
    tot = (
        df_filtrado.groupby(coluna_setor, as_index=False)["valor_total"]
        .sum()
        .rename(columns={"valor_total": "valor_total"})
    )
    total_geral = tot["valor_total"].sum()
    tot["participacao"] = np.where(
        total_geral > 0,
        tot["valor_total"] / total_geral,
        np.nan,
    )

    final = pd.merge(
        tot[[coluna_setor, "valor_total", "participacao"]],
        res[[coluna_setor, "cagr"]],
        on=coluna_setor,
        how="left",
    )

    final["participacao_%"] = final["participacao"] * 100
    final["cagr_%"] = final["cagr"] * 100

    return final[[coluna_setor, "valor_total", "participacao_%", "cagr_%"]]


# ==================================
# 1. Leitura e preparação
# ==================================


@st.cache_data
def load_and_prepare_data(path: str) -> pd.DataFrame:
    """
    Lê o arquivo EPAE.xlsx (ou equivalente) e normaliza os nomes de colunas,
    datas e alguns campos derivados.
    """
    df = pd.read_excel(path, sheet_name="EPAE")

    # Renomear colunas para algo mais amigável
    rename_map = {
        "Instrumento \n(Instrument)": "instrumento",
        "Data\n(Date)": "ano_mes_int",
        "Pagadores \n(Payers)": "pagador",
        "Recebedores  \n(Receivers)": "recebedor",
        "Valor (R$)\n(Value - BRL)": "valor_total",
        "Número de transações \n(Number of transactions)": "n_transacoes",
    }
    df = df.rename(columns=rename_map)

    # Garantir tipo inteiro e string AAAAMM
    df["ano_mes_int"] = df["ano_mes_int"].astype(int)
    df["ano_mes_str"] = df["ano_mes_int"].astype(str).str.zfill(6)

    df["ano"] = df["ano_mes_str"].str[:4].astype(int)
    df["mes"] = df["ano_mes_str"].str[4:].astype(int)

    # Data de referência: primeiro dia do mês (suficiente p/ séries mensais)
    df["data_ref"] = pd.to_datetime(df["ano_mes_str"] + "01", format="%Y%m%d")

    # Ticket médio (cuidado com divisão por zero)
    df["n_transacoes"] = df["n_transacoes"].astype(float)
    df["ticket_medio"] = np.where(
        df["n_transacoes"] > 0,
        df["valor_total"] / df["n_transacoes"],
        np.nan,
    )

    return df


# Caminho padrão (pode ajustar para o seu ambiente)
DEFAULT_PATH = "EPAE.xlsx"

sidebar_file = st.sidebar.file_uploader(
    "Arquivo de dados (EPAE.xlsx)",
    type=["xlsx"],
    help="Se não subir nada, o app tenta usar 'EPAE.xlsx' da mesma pasta.",
)

if sidebar_file is not None:
    df = load_and_prepare_data(sidebar_file)
else:
    path = Path(DEFAULT_PATH)
    if not path.exists():
        st.error(
            f"Não encontrei o arquivo '{DEFAULT_PATH}' na pasta atual. "
            "Faça o upload pela sidebar ou ajuste o caminho no código."
        )
        st.stop()
    df = load_and_prepare_data(path)

st.title("Painel de Análises — Transações PIX (EPAE)")

st.caption(
    "Base agregada por mês, setor do pagador e do recebedor, com valor total e número de transações."
)

# ==================================
# 2. Filtros na sidebar
# ==================================

st.sidebar.header("Filtros")

anos_disponiveis = sorted(df["ano"].unique().tolist())
ano_min, ano_max = int(min(anos_disponiveis)), int(max(anos_disponiveis))

ano_range = st.sidebar.slider(
    "Intervalo de anos (filtros globais)",
    min_value=ano_min,
    max_value=ano_max,
    value=(ano_min, ano_max),
    step=1,
)

df_filtrado = df[(df["ano"] >= ano_range[0]) & (df["ano"] <= ano_range[1])]

# Filtro por categorias de pagador / recebedor
pagadores_unicos = sorted(df_filtrado["pagador"].unique().tolist())
recebedores_unicos = sorted(df_filtrado["recebedor"].unique().tolist())

pagadores_selecionados = st.sidebar.multiselect(
    "Categorias de Pagadores",
    options=pagadores_unicos,
    default=pagadores_unicos,
)

recebedores_selecionados = st.sidebar.multiselect(
    "Categorias de Recebedores",
    options=recebedores_unicos,
    default=recebedores_unicos,
)

if pagadores_selecionados:
    df_filtrado = df_filtrado[df_filtrado["pagador"].isin(pagadores_selecionados)]

if recebedores_selecionados:
    df_filtrado = df_filtrado[df_filtrado["recebedor"].isin(recebedores_selecionados)]

st.sidebar.markdown("---")
st.sidebar.write(f"Linhas após filtros: **{len(df_filtrado):,}**")


# ==================================
# 3. Abas
# ==================================

(
    aba_abs,
    aba_mom,
    aba_matriz,
    aba_crescimento,
    aba_ticket_setor,
    aba_concentracao,
    aba_transicao,
    aba_cross,
    aba_sazonalidade,
    aba_indices,
    aba_clusters,
    aba_outliers,
    aba_netflows,
) = st.tabs(
    [
        "1) Visão Absoluta",
        "2) Série Temporal / MoM",
        "3) Matriz Pagador x Recebedor",
        "4) Crescimento & Penetração",
        "5) Ticket Médio por Setor",
        "6) Concentração de Fluxos",
        "7) Matriz de Transição",
        "8) Valor × Nº Transações",
        "9) Sazonalidade",
        "10) Índices Próprios",
        "11) Clusterização de Setores",
        "12) Outliers / Quebras",
        "13) Net Flows por Setor",
    ]
)

# ----------------------------------
# ABA 1 — Visão Absoluta
# ----------------------------------
with aba_abs:
    st.subheader("Visão Geral Absoluta (com filtros)")

    with st.expander("Metodologia desta aba", expanded=False):
        st.markdown(
            """
            - Soma o **valor total** e o **número de transações** no período filtrado.  
            - Calcula o **ticket médio** como `valor_total / n_transações`.  
            - Permite agrupar por:
              - apenas pagador,
              - apenas recebedor,
              - par pagador → recebedor.
            """
        )

    if df_filtrado.empty:
        st.warning("Nenhum dado com os filtros atuais. Ajuste os filtros na sidebar.")
    else:
        # Métricas gerais
        valor_total = df_filtrado["valor_total"].sum()
        n_trans = df_filtrado["n_transacoes"].sum()
        ticket_medio_geral = valor_total / n_trans if n_trans > 0 else np.nan

        valor_total_bi = valor_total / 1e9

        col1, col2, col3 = st.columns(3)
        col1.metric(
            "Valor total movimentado (R$ bi)",
            format_brl(valor_total_bi, casas=2),
        )
        col2.metric(
            "Número total de transações (milhões)",
            format_brl(n_trans / 1e6, casas=2),
        )
        col3.metric(
            "Ticket médio geral (R$)",
            format_brl(ticket_medio_geral, casas=2),
        )

        st.markdown("### Tabela resumida por categoria")

        agrupamento = st.radio(
            "Agrupar por:",
            options=[
                "Pagadores",
                "Recebedores",
                "Pagador x Recebedor",
                "Sem agrupamento (somente total)",
            ],
            horizontal=True,
        )

        if agrupamento == "Pagadores":
            group_cols = ["pagador"]
        elif agrupamento == "Recebedores":
            group_cols = ["recebedor"]
        elif agrupamento == "Pagador x Recebedor":
            group_cols = ["pagador", "recebedor"]
        else:
            group_cols = []

        if group_cols:
            df_group = (
                df_filtrado.groupby(group_cols, as_index=False)
                .agg(
                    valor_total=("valor_total", "sum"),
                    n_transacoes=("n_transacoes", "sum"),
                )
            )
            df_group["ticket_medio"] = np.where(
                df_group["n_transacoes"] > 0,
                df_group["valor_total"] / df_group["n_transacoes"],
                np.nan,
            )

            # Ordenar por valor
            df_group = df_group.sort_values("valor_total", ascending=False)

            # Escala para milhões
            df_group_scaled, value_cols_scaled, _ = scale_for_chart(
                df_group, ["valor_total"]
            )
            df_group_scaled["n_transacoes (milhões)"] = (
                df_group_scaled["n_transacoes"] / 1e6
            )
            df_group_scaled.drop(columns=["n_transacoes"], inplace=True)

            with st.expander("Ver tabela detalhada por categoria", expanded=False):
                st.dataframe(
                    df_no_index(df_group_scaled),
                    use_container_width=True,
                )

            # Top 20 para gráfico de barras
            if agrupamento == "Pagadores":
                df_chart = df_group_scaled.head(20).set_index("pagador")
            elif agrupamento == "Recebedores":
                df_chart = df_group_scaled.head(20).set_index("recebedor")
            else:  # Pagador x Recebedor
                df_group_scaled["par"] = (
                    df_group_scaled["pagador"] + " → " + df_group_scaled["recebedor"]
                )
                df_chart = df_group_scaled.head(20).set_index("par")

            st.markdown("#### Top categorias por valor movimentado (R$ mi)")
            st.bar_chart(df_chart[value_cols_scaled[0]])
        else:
            st.write(
                "Agrupamento 'Sem agrupamento' mostra apenas os totais nas métricas acima."
            )
            with st.expander("Ver tabela base (linhas filtradas)", expanded=False):
                st.dataframe(
                    df_no_index(df_filtrado),
                    use_container_width=True,
                )

# ----------------------------------
# ABA 2 — Série Temporal / MoM
# ----------------------------------
with aba_mom:
    st.subheader("Série Temporal e Variação Mês a Mês (MoM)")

    with st.expander("Metodologia desta aba", expanded=False):
        st.markdown(
            """
            - Consolida o valor e nº de transações **por mês** (`data_ref`).  
            - Calcula a variação mês a mês (MoM) como:  
              `MoM = (valor_mês / valor_mês_anterior - 1) × 100`.  
            - Permite olhar:
              - série geral agregada,
              - top pagadores,
              - top recebedores.
            """
        )

    if df_filtrado.empty:
        st.warning("Nenhum dado com os filtros atuais. Ajuste os filtros na sidebar.")
    else:
        nivel = st.radio(
            "Nível de detalhe da série:",
            options=["Geral", "Top Pagadores", "Top Recebedores"],
            horizontal=True,
        )

        if nivel == "Geral":
            df_mom = (
                df_filtrado.groupby("data_ref", as_index=False)
                .agg(
                    valor_total=("valor_total", "sum"),
                    n_transacoes=("n_transacoes", "sum"),
                )
                .sort_values("data_ref")
            )
            df_mom["ticket_medio"] = np.where(
                df_mom["n_transacoes"] > 0,
                df_mom["valor_total"] / df_mom["n_transacoes"],
                np.nan,
            )
            df_mom["valor_mom_%"] = df_mom["valor_total"].pct_change() * 100
            df_mom["n_trans_mom_%"] = df_mom["n_transacoes"].pct_change() * 100

            # Escala para milhões
            df_mom_scaled, valor_cols_scaled, _ = scale_for_chart(
                df_mom, ["valor_total"]
            )
            df_mom_scaled["n_transacoes (milhões)"] = (
                df_mom_scaled["n_transacoes"] / 1e6
            )

            st.markdown("#### Série geral (valor e número de transações)")

            base = alt.Chart(df_mom_scaled).encode(
                x=alt.X("data_ref:T", title="Data")
            )

            linha_valor = base.mark_line().encode(
                y=alt.Y(
                    f"{valor_cols_scaled[0]}:Q",
                    axis=alt.Axis(title="Valor total (R$ mi)"),
                ),
                color=alt.value("#1f77b4"),
                tooltip=[
                    alt.Tooltip("data_ref:T", title="Data"),
                    alt.Tooltip(
                        f"{valor_cols_scaled[0]}:Q",
                        title="Valor (R$ mi)",
                        format=",.2f",
                    ),
                ],
            )

            linha_trans = base.mark_line(strokeDash=[4, 2]).encode(
                y=alt.Y(
                    "n_transacoes (milhões):Q",
                    axis=alt.Axis(
                        title="Nº de transações (milhões)",
                        orient="right",
                    ),
                ),
                color=alt.value("#ff7f0e"),
                tooltip=[
                    alt.Tooltip("data_ref:T", title="Data"),
                    alt.Tooltip(
                        "n_transacoes (milhões):Q",
                        title="Nº de transações (milhões)",
                        format=",.2f",
                    ),
                ],
            )

            chart_duplo = (
                alt.layer(linha_valor, linha_trans)
                .resolve_scale(y="independent")
                .properties(height=300)
            )

            st.altair_chart(chart_duplo, use_container_width=True)

            with st.expander("Ver tabela da série (com MoM)", expanded=False):
                st.dataframe(
                    df_no_index(df_mom_scaled),
                    use_container_width=True,
                )

        elif nivel == "Top Pagadores":
            # Top N pagadores por valor no período filtrado
            top_n = st.slider("Nº de pagadores no topo", 3, 15, 5)
            top_pag = (
                df_filtrado.groupby("pagador", as_index=False)["valor_total"]
                .sum()
                .sort_values("valor_total", ascending=False)
                .head(top_n)["pagador"]
                .tolist()
            )
            df_top = df_filtrado[df_filtrado["pagador"].isin(top_pag)]
            df_mom_pag = (
                df_top.groupby(["data_ref", "pagador"], as_index=False)["valor_total"]
                .sum()
                .sort_values(["data_ref", "valor_total"], ascending=True)
            )

            df_pivot = df_mom_pag.pivot(
                index="data_ref", columns="pagador", values="valor_total"
            )
            df_pivot_scaled, _, _ = scale_for_chart(
                df_pivot.reset_index(), df_pivot.columns
            )
            df_pivot_scaled = df_pivot_scaled.set_index("data_ref")

            st.markdown("#### Série de valor por top pagadores (R$ mi)")
            st.line_chart(df_pivot_scaled)

            with st.expander("Ver tabela detalhada", expanded=False):
                st.dataframe(
                    df_no_index(df_mom_pag),
                    use_container_width=True,
                )

        else:  # Top Recebedores
            top_n = st.slider("Nº de recebedores no topo", 3, 15, 5)
            top_rec = (
                df_filtrado.groupby("recebedor", as_index=False)["valor_total"]
                .sum()
                .sort_values("valor_total", ascending=False)
                .head(top_n)["recebedor"]
                .tolist()
            )
            df_top = df_filtrado[df_filtrado["recebedor"].isin(top_rec)]
            df_mom_rec = (
                df_top.groupby(["data_ref", "recebedor"], as_index=False)["valor_total"]
                .sum()
                .sort_values(["data_ref", "valor_total"], ascending=True)
            )
            df_pivot = df_mom_rec.pivot(
                index="data_ref", columns="recebedor", values="valor_total"
            )
            df_pivot_scaled, _, _ = scale_for_chart(
                df_pivot.reset_index(), df_pivot.columns
            )
            df_pivot_scaled = df_pivot_scaled.set_index("data_ref")

            st.markdown("#### Série de valor por top recebedores (R$ mi)")
            st.line_chart(df_pivot_scaled)

            with st.expander("Ver tabela detalhada", expanded=False):
                st.dataframe(
                    df_no_index(df_mom_rec),
                    use_container_width=True,
                )


# ----------------------------------
# ABA 3 — Matriz Pagador x Recebedor
# ----------------------------------
with aba_matriz:
    st.subheader("Matriz Pagador x Recebedor (heatmap simplificado)")

    with st.expander("Metodologia desta aba", expanded=False):
        st.markdown(
            """
            - Constrói uma matriz com **valor total** por par `pagador → recebedor`.  
            - Filtra para os **top N pagadores** e **top N recebedores** por valor para evitar poluição visual.  
            - O calor (cor) representa o valor em milhões de reais (R$ mi).
            """
        )

    if df_filtrado.empty:
        st.warning("Nenhum dado com os filtros atuais. Ajuste os filtros na sidebar.")
    else:
        top_n_pag = st.slider("Top pagadores (por valor)", 5, 30, 10)
        top_n_rec = st.slider("Top recebedores (por valor)", 5, 30, 10)

        valor_por_pag = (
            df_filtrado.groupby("pagador", as_index=False)["valor_total"]
            .sum()
            .sort_values("valor_total", ascending=False)
        )
        top_pagadores = valor_por_pag.head(top_n_pag)["pagador"].tolist()

        valor_por_rec = (
            df_filtrado.groupby("recebedor", as_index=False)["valor_total"]
            .sum()
            .sort_values("valor_total", ascending=False)
        )
        top_recebedores = valor_por_rec.head(top_n_rec)["recebedor"].tolist()

        df_heat = df_filtrado[
            df_filtrado["pagador"].isin(top_pagadores)
            & df_filtrado["recebedor"].isin(top_recebedores)
        ]

        df_heat = (
            df_heat.groupby(["pagador", "recebedor"], as_index=False)["valor_total"]
            .sum()
        )
        df_heat["valor_milhoes"] = df_heat["valor_total"] / 1e6

        chart = (
            alt.Chart(df_heat)
            .mark_rect()
            .encode(
                x=alt.X("recebedor:N", title="Recebedor", sort="-y"),
                y=alt.Y("pagador:N", title="Pagador", sort="-x"),
                color=alt.Color(
                    "valor_milhoes:Q",
                    title="Valor (R$ mi)",
                    scale=alt.Scale(scheme="blues"),
                ),
                tooltip=[
                    alt.Tooltip("pagador:N", title="Pagador"),
                    alt.Tooltip("recebedor:N", title="Recebedor"),
                    alt.Tooltip(
                        "valor_total:Q",
                        title="Valor total (R$)",
                        format=",.0f",
                    ),
                    alt.Tooltip(
                        "valor_milhoes:Q",
                        title="Valor (R$ mi)",
                        format=",.2f",
                    ),
                ],
            )
            .properties(height=500)
        )

        st.altair_chart(chart, use_container_width=True)

        with st.expander("Ver dados da matriz", expanded=False):
            st.dataframe(
                df_no_index(df_heat),
                use_container_width=True,
            )


# ----------------------------------
# ABA 4 — Crescimento & Penetração
# ----------------------------------
with aba_crescimento:
    st.subheader("Crescimento (CAGR) e Penetração por Setor")

    with st.expander("Metodologia desta aba", expanded=False):
        st.markdown(
            """
            - Para cada setor, calcula:
              - **Valor total** no período filtrado.
              - **Participação (%)** = valor_setor / valor_total_geral.
              - **CAGR (% a.a.)** com base no primeiro e último mês com movimento.  
            - Fórmula do CAGR:
              \n\n
              \\[
              \\text{CAGR} = \\left( \\frac{VF}{VI} \\right)^{1/N} - 1
              \\]
              onde `VF` = valor no último mês, `VI` = valor no primeiro mês, `N` = anos entre os dois pontos.
            """
        )

    if df_filtrado.empty:
        st.warning("Nenhum dado com os filtros atuais. Ajuste os filtros na sidebar.")
    else:
        nivel = st.radio(
            "Analisar por setor de:",
            options=["Pagadores", "Recebedores"],
            horizontal=True,
        )
        col_setor = "pagador" if nivel == "Pagadores" else "recebedor"

        df_cagr = compute_cagr_por_setor(df_filtrado, col_setor)
        if df_cagr.empty:
            st.info("Sem dados suficientes para cálculo de CAGR nesse recorte.")
        else:
            # Escala valor_total para milhões
            df_cagr_scaled, valor_cols_scaled, _ = scale_for_chart(
                df_cagr, ["valor_total"]
            )
            df_cagr_scaled = df_cagr_scaled.rename(
                columns={
                    col_setor: "setor",
                    "participacao_%": "participação (%)",
                    "cagr_%": "CAGR (% a.a.)",
                }
            )

            st.markdown("#### Visão geral por setor")
            with st.expander("Ver tabela de crescimento e penetração", expanded=False):
                st.dataframe(
                    df_no_index(
                        df_cagr_scaled.sort_values(
                            valor_cols_scaled[0], ascending=False
                        )
                    ),
                    use_container_width=True,
                )

            # Gráfico: participação x CAGR (scatter)
            df_plot = df_cagr_scaled.copy()
            df_plot = df_plot.dropna(subset=["participação (%)", "CAGR (% a.a.)"])
            if not df_plot.empty:
                df_plot["participação (%)"] = df_plot["participação (%)"].round(2)
                df_plot["CAGR (% a.a.)"] = df_plot["CAGR (% a.a.)"].round(2)

                chart = (
                    alt.Chart(df_plot)
                    .mark_circle(size=80)
                    .encode(
                        x=alt.X(
                            "participação (%):Q",
                            title="Participação no valor total (%)",
                        ),
                        y=alt.Y(
                            "CAGR (% a.a.):Q",
                            title="Crescimento anual composto (%)",
                        ),
                        tooltip=["setor", "participação (%)", "CAGR (% a.a.)"],
                    )
                )
                st.markdown("#### Participação vs Crescimento (CAGR)")
                st.altair_chart(chart, use_container_width=True)
            else:
                st.info("Todos os setores ficaram com CAGR ou participação inválidos (NaN) nesse recorte.")


# ----------------------------------
# ABA 5 — Ticket Médio por Setor
# ----------------------------------
with aba_ticket_setor:
    st.subheader("Ticket Médio por Setor ao Longo do Tempo")

    with st.expander("Metodologia desta aba", expanded=False):
        st.markdown(
            """
            - Consolida **valor_total** e **n_transações** por setor e mês.  
            - Calcula o **ticket médio mensal do setor** = `valor_total / n_transações`.  
            - Mostra a série para os setores com maior valor transacionado.
            """
        )

    if df_filtrado.empty:
        st.warning("Nenhum dado com os filtros atuais. Ajuste os filtros na sidebar.")
    else:
        nivel = st.radio(
            "Setores:",
            options=["Pagadores", "Recebedores"],
            horizontal=True,
        )
        col_setor = "pagador" if nivel == "Pagadores" else "recebedor"

        df_setor = build_setor_serie(df_filtrado, col_setor)

        # Top N setores por valor total no período
        top_n = st.slider("Nº de setores no topo (por valor)", 3, 20, 8)
        tot_setor = (
            df_setor.groupby(col_setor, as_index=False)["valor_total"]
            .sum()
            .sort_values("valor_total", ascending=False)
        )
        top_setores = tot_setor.head(top_n)[col_setor].tolist()

        df_top = df_setor[df_setor[col_setor].isin(top_setores)].copy()

        # Pivot para ticket
        df_pivot_ticket = df_top.pivot(
            index="data_ref", columns=col_setor, values="ticket_medio"
        )
        df_pivot_ticket = df_pivot_ticket.sort_index()

        st.markdown("#### Série mensal do ticket médio (R$)")
        st.line_chart(df_pivot_ticket)

        with st.expander(
            "Ver tabela detalhada (ticket médio por setor e mês)", expanded=False
        ):
            st.dataframe(
                df_no_index(df_top),
                use_container_width=True,
            )


# ----------------------------------
# ABA 6 — Concentração de Fluxos
# ----------------------------------
with aba_concentracao:
    st.subheader("Concentração de Fluxos e HHI")

    with st.expander("Metodologia desta aba", expanded=False):
        st.markdown(
            """
            - Calcula o valor total por setor e sua **participação (%)** no período filtrado.  
            - Para os `top N` setores, mostra quanto do volume total é concentrado neles.  
            - Índice de Herfindahl-Hirschman (HHI) é calculado como:  
              \n\n
              \\[
              \\text{HHI} = \\sum_i s_i^2
              \\]
              onde `s_i` é a participação de cada setor (em %).  
              Resulta em um número entre **0** e **10.000** (quando usamos %).
            """
        )

    if df_filtrado.empty:
        st.warning("Nenhum dado com os filtros atuais. Ajuste os filtros na sidebar.")
    else:
        nivel = st.radio(
            "Medir concentração por setor de:",
            options=["Pagadores", "Recebedores"],
            horizontal=True,
        )
        col_setor = "pagador" if nivel == "Pagadores" else "recebedor"

        top_n = st.slider(
            "Nº de setores no topo (para análise de concentração)", 3, 30, 10
        )

        df_tot = (
            df_filtrado.groupby(col_setor, as_index=False)["valor_total"]
            .sum()
            .sort_values("valor_total", ascending=False)
        )
        total_geral = df_tot["valor_total"].sum()
        df_tot["participacao"] = np.where(
            total_geral > 0, df_tot["valor_total"] / total_geral, np.nan
        )
        df_tot["participacao_%"] = df_tot["participacao"] * 100

        # HHI total
        hhi_total = ((df_tot["participacao_%"]) ** 2).sum()

        top_setores = df_tot.head(top_n)
        soma_top = top_setores["valor_total"].sum()
        share_top = soma_top / total_geral * 100 if total_geral > 0 else np.nan

        col1, col2 = st.columns(2)
        col1.metric(
            f"Participação dos top {top_n} setores",
            f"{share_top:.1f} %" if not np.isnan(share_top) else "—",
        )
        col2.metric(
            "HHI (0–10.000)",
            f"{hhi_total:.0f}",
        )

        # Gráfico de barras com top N + outros
        df_chart = top_setores.copy()
        outros_valor = total_geral - soma_top
        if outros_valor > 0:
            df_chart = pd.concat(
                [
                    df_chart,
                    pd.DataFrame(
                        [
                            {
                                col_setor: "Outros",
                                "valor_total": outros_valor,
                                "participacao": outros_valor / total_geral,
                                "participacao_%": outros_valor / total_geral * 100,
                            }
                        ]
                    ),
                ],
                ignore_index=True,
            )

        df_chart_scaled, _, _ = scale_for_chart(df_chart, ["valor_total"])

        st.markdown(
            f"#### Participação dos top {top_n} setores no valor total (R$ mi)"
        )
        st.bar_chart(
            df_chart_scaled.set_index(col_setor)["valor_total (R$ mi)"]
        )

        with st.expander(
            "Ver tabela completa de concentração por setor", expanded=False
        ):
            st.dataframe(
                df_no_index(df_tot),
                use_container_width=True,
            )


# ----------------------------------
# ABA 7 — Matriz de Transição (comparar períodos)
# ----------------------------------
with aba_transicao:
    st.subheader("Matriz de Transição Pagador × Recebedor (Comparação de Períodos)")

    with st.expander("Metodologia desta aba", expanded=False):
        st.markdown(
            """
            - Para dois **anos** escolhidos, monta a matriz `pagador → recebedor` em cada ano.  
            - Compara visualmente como os fluxos entre setores mudam entre os dois períodos.  
            - Os eixos usam o mesmo conjunto de top setores (no período filtrado geral).
            """
        )

    if df_filtrado.empty:
        st.warning("Nenhum dado com os filtros atuais. Ajuste os filtros na sidebar.")
    else:
        anos_disp = sorted(df_filtrado["ano"].unique().tolist())
        col_a, col_b = st.columns(2)

        idx_a = 0
        idx_b = len(anos_disp) - 1 if len(anos_disp) > 1 else 0

        ano_a = col_a.selectbox(
            "Ano A",
            anos_disp,
            index=idx_a,
            key="ano_a_transicao",
        )
        ano_b = col_b.selectbox(
            "Ano B",
            anos_disp,
            index=idx_b,
            key="ano_b_transicao",
        )

        if ano_a == ano_b:
            st.info("Escolha anos diferentes para comparar as matrizes.")
        else:
            top_n_pag = st.slider(
                "Top pagadores (por valor no período filtrado)", 5, 20, 10, key="trans_top_pag"
            )
            top_n_rec = st.slider(
                "Top recebedores (por valor no período filtrado)", 5, 20, 10, key="trans_top_rec"
            )

            valor_por_pag = (
                df_filtrado.groupby("pagador", as_index=False)["valor_total"]
                .sum()
                .sort_values("valor_total", ascending=False)
            )
            top_pagadores = valor_por_pag.head(top_n_pag)["pagador"].tolist()

            valor_por_rec = (
                df_filtrado.groupby("recebedor", as_index=False)["valor_total"]
                .sum()
                .sort_values("valor_total", ascending=False)
            )
            top_recebedores = valor_por_rec.head(top_n_rec)["recebedor"].tolist()

            def _build_heat(df_base, ano):
                df_ano = df_base[df_base["ano"] == ano]
                df_ano = df_ano[
                    df_ano["pagador"].isin(top_pagadores)
                    & df_ano["recebedor"].isin(top_recebedores)
                ]
                df_ano = (
                    df_ano.groupby(["pagador", "recebedor"], as_index=False)["valor_total"]
                    .sum()
                )
                df_ano["valor_milhoes"] = df_ano["valor_total"] / 1e6
                return df_ano

            df_heat_a = _build_heat(df_filtrado, ano_a)
            df_heat_b = _build_heat(df_filtrado, ano_b)

            c1, c2 = st.columns(2)
            chart_a = (
                alt.Chart(df_heat_a)
                .mark_rect()
                .encode(
                    x=alt.X("recebedor:N", title=f"Recebedor ({ano_a})"),
                    y=alt.Y("pagador:N", title="Pagador"),
                    color=alt.Color(
                        "valor_milhoes:Q",
                        title="Valor (R$ mi)",
                        scale=alt.Scale(scheme="blues"),
                    ),
                    tooltip=["pagador", "recebedor", "valor_milhoes"],
                )
                .properties(title=f"Matriz {ano_a}", height=400)
            )
            chart_b = (
                alt.Chart(df_heat_b)
                .mark_rect()
                .encode(
                    x=alt.X("recebedor:N", title=f"Recebedor ({ano_b})"),
                    y=alt.Y("pagador:N", title="Pagador"),
                    color=alt.Color(
                        "valor_milhoes:Q",
                        title="Valor (R$ mi)",
                        scale=alt.Scale(scheme="blues"),
                    ),
                    tooltip=["pagador", "recebedor", "valor_milhoes"],
                )
                .properties(title=f"Matriz {ano_b}", height=400)
            )

            c1.altair_chart(chart_a, use_container_width=True)
            c2.altair_chart(chart_b, use_container_width=True)

            with st.expander("Ver dados das duas matrizes", expanded=False):
                st.markdown(f"**Ano {ano_a}**")
                st.dataframe(df_no_index(df_heat_a), use_container_width=True)
                st.markdown(f"**Ano {ano_b}**")
                st.dataframe(df_no_index(df_heat_b), use_container_width=True)


# ----------------------------------
# ABA 8 — Valor × Nº Transações
# ----------------------------------
with aba_cross:
    st.subheader("Análises Cross: Valor vs Nº de Transações")

    with st.expander("Metodologia desta aba", expanded=False):
        st.markdown(
            """
            - Para cada setor:
              - Soma o **valor total** e o **nº de transações** no período filtrado.  
              - Calcula o **ticket médio** (`valor_total / n_transações`).  
            - Faz um gráfico de dispersão:
              - Eixo X: nº de transações (em milhões).  
              - Eixo Y: ticket médio (R$).  
            - Ajuda a identificar:
              - Setores com muitos PIX de valor baixo (micropagamentos).  
              - Setores com poucos PIX de alto valor.
            """
        )

    if df_filtrado.empty:
        st.warning("Nenhum dado com os filtros atuais. Ajuste os filtros na sidebar.")
    else:
        nivel = st.radio(
            "Analisar setor de:",
            options=["Pagadores", "Recebedores"],
            horizontal=True,
        )
        col_setor = "pagador" if nivel == "Pagadores" else "recebedor"

        df_cross = (
            df_filtrado.groupby(col_setor, as_index=False)
            .agg(
                valor_total=("valor_total", "sum"),
                n_transacoes=("n_transacoes", "sum"),
            )
            .sort_values("valor_total", ascending=False)
        )
        df_cross["ticket_medio"] = np.where(
            df_cross["n_transacoes"] > 0,
            df_cross["valor_total"] / df_cross["n_transacoes"],
            np.nan,
        )

        top_n = st.slider("Nº de setores para mostrar no gráfico", 5, 50, 25)
        df_top = df_cross.head(top_n).copy()
        df_top["n_trans_milhoes"] = df_top["n_transacoes"] / 1e6

        chart = (
            alt.Chart(df_top)
            .mark_circle(size=80)
            .encode(
                x=alt.X("n_trans_milhoes:Q", title="Nº de transações (milhões)"),
                y=alt.Y("ticket_medio:Q", title="Ticket médio (R$)"),
                tooltip=[
                    col_setor,
                    alt.Tooltip("valor_total:Q", title="Valor total (R$)", format=",.0f"),
                    alt.Tooltip("n_transacoes:Q", title="Nº de transações", format=",.0f"),
                    alt.Tooltip("ticket_medio:Q", title="Ticket médio (R$)", format=",.2f"),
                ],
            )
        )
        st.markdown("#### Dispersão valor × nº de transações")
        st.altair_chart(chart, use_container_width=True)

        with st.expander("Ver tabela agregada por setor", expanded=False):
            st.dataframe(df_no_index(df_cross), use_container_width=True)


# ----------------------------------
# ABA 9 — Sazonalidade
# ----------------------------------
with aba_sazonalidade:
    st.subheader("Mapeamento de Sazonalidade")

    with st.expander("Metodologia desta aba", expanded=False):
        st.markdown(
            """
            - Consolida o valor e nº de transações por **mês (1–12)** e ano.  
            - Permite:
              - ver o **perfil médio** de cada mês (média ao longo dos anos).  
              - escolher um mês específico (ex.: dezembro) e ver a série de ano a ano.
            """
        )

    if df_filtrado.empty:
        st.warning("Nenhum dado com os filtros atuais. Ajuste os filtros na sidebar.")
    else:
        df_mes = (
            df_filtrado.groupby(["ano", "mes"], as_index=False)
            .agg(
                valor_total=("valor_total", "sum"),
                n_transacoes=("n_transacoes", "sum"),
            )
            .sort_values(["ano", "mes"])
        )

        meses_nome = {
            1: "Jan",
            2: "Fev",
            3: "Mar",
            4: "Abr",
            5: "Mai",
            6: "Jun",
            7: "Jul",
            8: "Ago",
            9: "Set",
            10: "Out",
            11: "Nov",
            12: "Dez",
        }
        df_mes["mes_nome"] = df_mes["mes"].map(meses_nome)

        tipo = st.radio(
            "Tipo de análise de sazonalidade",
            options=["Perfil médio dos meses", "Mês específico ao longo dos anos"],
            horizontal=True,
        )

        if tipo == "Perfil médio dos meses":
            df_media_mes = (
                df_mes.groupby("mes", as_index=False)
                .agg(
                    valor_medio=("valor_total", "mean"),
                    n_trans_medio=("n_transacoes", "mean"),
                )
                .sort_values("mes")
            )
            df_media_mes["mes_nome"] = df_media_mes["mes"].map(meses_nome)

            df_media_scaled, valor_cols_scaled, _ = scale_for_chart(
                df_media_mes, ["valor_medio"]
            )
            df_media_scaled["n_trans_medio (milhões)"] = (
                df_media_scaled["n_trans_medio"] / 1e6
            )

            st.markdown("#### Perfil médio mensal (valor e nº de transações)")

            base = alt.Chart(df_media_scaled).encode(
                x=alt.X("mes_nome:N", title="Mês")
            )

            linha_valor = base.mark_line(point=True).encode(
                y=alt.Y(
                    f"{valor_cols_scaled[0]}:Q",
                    axis=alt.Axis(title="Valor médio (R$ mi)"),
                ),
                color=alt.value("#1f77b4"),
                tooltip=[
                    alt.Tooltip("mes_nome:N", title="Mês"),
                    alt.Tooltip(
                        f"{valor_cols_scaled[0]}:Q",
                        title="Valor médio (R$ mi)",
                        format=",.2f",
                    ),
                ],
            )

            linha_trans = base.mark_line(point=True, strokeDash=[4, 2]).encode(
                y=alt.Y(
                    "n_trans_medio (milhões):Q",
                    axis=alt.Axis(
                        title="Nº médio de transações (milhões)",
                        orient="right",
                    ),
                ),
                color=alt.value("#ff7f0e"),
                tooltip=[
                    alt.Tooltip("mes_nome:N", title="Mês"),
                    alt.Tooltip(
                        "n_trans_medio (milhões):Q",
                        title="Nº médio de transações (milhões)",
                        format=",.2f",
                    ),
                ],
            )

            chart_duplo = (
                alt.layer(linha_valor, linha_trans)
                .resolve_scale(y="independent")
                .properties(height=300)
            )

            st.altair_chart(chart_duplo, use_container_width=True)

            with st.expander("Ver tabela com médias por mês", expanded=False):
                st.dataframe(df_no_index(df_media_scaled), use_container_width=True)

        else:
            # Mês específico
            mes_sel = st.selectbox(
                "Escolha o mês",
                options=list(meses_nome.keys()),
                format_func=lambda m: meses_nome[m],
            )
            df_mes_escolhido = df_mes[df_mes["mes"] == mes_sel].copy()
            df_mes_escolhido_scaled, valor_cols_scaled, _ = scale_for_chart(
                df_mes_escolhido, ["valor_total"]
            )
            df_mes_escolhido_scaled["n_transacoes (milhões)"] = (
                df_mes_escolhido_scaled["n_transacoes"] / 1e6
            )

            st.markdown(
                f"#### Evolução do mês de {meses_nome[mes_sel]} ao longo dos anos"
            )

            base = alt.Chart(df_mes_escolhido_scaled).encode(
                x=alt.X("ano:O", title="Ano")
            )

            linha_valor = base.mark_line(point=True).encode(
                y=alt.Y(
                    f"{valor_cols_scaled[0]}:Q",
                    axis=alt.Axis(title="Valor (R$ mi)"),
                ),
                color=alt.value("#1f77b4"),
                tooltip=[
                    alt.Tooltip("ano:O", title="Ano"),
                    alt.Tooltip(
                        f"{valor_cols_scaled[0]}:Q",
                        title="Valor (R$ mi)",
                        format=",.2f",
                    ),
                ],
            )

            linha_trans = base.mark_line(point=True, strokeDash=[4, 2]).encode(
                y=alt.Y(
                    "n_transacoes (milhões):Q",
                    axis=alt.Axis(
                        title="Nº de transações (milhões)",
                        orient="right",
                    ),
                ),
                color=alt.value("#ff7f0e"),
                tooltip=[
                    alt.Tooltip("ano:O", title="Ano"),
                    alt.Tooltip(
                        "n_transacoes (milhões):Q",
                        title="Nº de transações (milhões)",
                        format=",.2f",
                    ),
                ],
            )

            chart_duplo = (
                alt.layer(linha_valor, linha_trans)
                .resolve_scale(y="independent")
                .properties(height=300)
            )

            st.altair_chart(chart_duplo, use_container_width=True)


            with st.expander(
                "Ver tabela ano a ano para o mês selecionado", expanded=False
            ):
                st.dataframe(
                    df_no_index(df_mes_escolhido_scaled),
                    use_container_width=True,
                )


# ----------------------------------
# ABA 10 — Índices Próprios
# ----------------------------------
with aba_indices:
    st.subheader("Criação de Índices Próprios de PIX")

    with st.expander("Metodologia desta aba", expanded=False):
        st.markdown(
            """
            - Você define um **conjunto de setores** (pagadores ou recebedores) que formarão um *índice*.  
            - Para cada mês:
              - soma o valor transacionado desses setores (índice);
              - soma o valor total de todos os setores (benchmark).  
            - Ambos são normalizados em **100** na primeira data do período filtrado:
              \n\n
              \\[
              I_t = 100 \\times \\frac{V_t}{V_0}
              \\]
        """
        )

    if df_filtrado.empty:
        st.warning("Nenhum dado com os filtros atuais. Ajuste os filtros na sidebar.")
    else:
        nivel = st.radio(
            "Construir índice a partir de setores de:",
            options=["Pagadores", "Recebedores"],
            horizontal=True,
        )
        col_setor = "pagador" if nivel == "Pagadores" else "recebedor"

        setores_disp = sorted(df_filtrado[col_setor].unique().tolist())
        setores_idx = st.multiselect(
            "Escolha os setores que compõem o índice",
            options=setores_disp,
            help="Ex.: setores ligados a varejo, serviços, etc.",
        )

        df_total = (
            df_filtrado.groupby("data_ref", as_index=False)["valor_total"]
            .sum()
            .sort_values("data_ref")
        )

        if not setores_idx:
            st.info("Selecione ao menos um setor para construir o índice.")
        else:
            df_idx = (
                df_filtrado[df_filtrado[col_setor].isin(setores_idx)]
                .groupby("data_ref", as_index=False)["valor_total"]
                .sum()
                .sort_values("data_ref")
            )

            # Alinhar datas
            df_merge = pd.merge(
                df_total,
                df_idx.rename(columns={"valor_total": "valor_indice"}),
                on="data_ref",
                how="left",
            )
            df_merge["valor_indice"] = df_merge["valor_indice"].fillna(0.0)

            # Base 100
            base_total = df_merge["valor_total"].iloc[0] if len(df_merge) > 0 else np.nan
            base_indice = (
                df_merge["valor_indice"].iloc[0] if len(df_merge) > 0 else np.nan
            )

            df_merge["indice_total"] = (
                df_merge["valor_total"] / base_total * 100 if base_total > 0 else np.nan
            )
            df_merge["indice_custom"] = (
                df_merge["valor_indice"] / base_indice * 100
                if base_indice > 0
                else np.nan
            )

            st.markdown(
                "#### Índice customizado vs total (base 100 na primeira data do período filtrado)"
            )
            st.line_chart(
                df_merge.set_index("data_ref")[["indice_total", "indice_custom"]]
            )

            st.markdown("#### Participação mensal do índice no total (%)")
            df_merge["participacao_%"] = np.where(
                df_merge["valor_total"] > 0,
                df_merge["valor_indice"] / df_merge["valor_total"] * 100,
                np.nan,
            )
            st.line_chart(df_merge.set_index("data_ref")[["participacao_%"]])

            with st.expander("Ver tabela com índices e participação", expanded=False):
                st.dataframe(
                    df_no_index(df_merge),
                    use_container_width=True,
                )


# ----------------------------------
# ABA 11 — Clusterização de Setores
# ----------------------------------
with aba_clusters:
    st.subheader("Clusterização de Setores (Perfil de Uso de PIX)")

    with st.expander("Metodologia desta aba", expanded=False):
        st.markdown(
            """
            - Para cada setor, calcula:
              - **Ticket médio** (R$).  
              - **Participação** no valor total (%).  
              - **Crescimento aproximado** (CAGR).  
              - **Volatilidade mensal** do valor (desvio padrão / média).  
            - Esses vetores são padronizados e agrupados via um K-means simples (implementado em NumPy).  
            - O resultado são **clusters** de setores com comportamento semelhante.
            """
        )

    if df_filtrado.empty:
        st.warning("Nenhum dado com os filtros atuais. Ajuste os filtros na sidebar.")
    else:
        nivel = st.radio(
            "Clusterizar setores de:",
            options=["Pagadores", "Recebedores"],
            horizontal=True,
        )
        col_setor = "pagador" if nivel == "Pagadores" else "recebedor"

        # Série mensal por setor
        df_setor = build_setor_serie(df_filtrado, col_setor)
        if df_setor.empty:
            st.info("Sem dados suficientes para clusterização nesse recorte.")
        else:
            # Ticket médio e valor total
            df_feat_tot = (
                df_setor.groupby(col_setor, as_index=False)
                .agg(
                    valor_total=("valor_total", "sum"),
                    n_transacoes=("n_transacoes", "sum"),
                )
            )
            df_feat_tot["ticket_medio"] = np.where(
                df_feat_tot["n_transacoes"] > 0,
                df_feat_tot["valor_total"] / df_feat_tot["n_transacoes"],
                np.nan,
            )
            total_geral = df_feat_tot["valor_total"].sum()
            df_feat_tot["participacao"] = np.where(
                total_geral > 0, df_feat_tot["valor_total"] / total_geral, np.nan
            )

            # CAGR
            df_cagr = compute_cagr_por_setor(df_filtrado, col_setor)
            df_feat = pd.merge(
                df_feat_tot,
                df_cagr[[col_setor, "cagr_%"]],
                on=col_setor,
                how="left",
            )

            # Volatilidade mensal (ajuste aqui: DataFrameGroupBy, não SeriesGroupBy)
            vol = (
                df_setor.groupby(col_setor, as_index=False)
                .agg(
                    media_mensal=("valor_total", "mean"),
                    desvio_mensal=("valor_total", "std"),
                )
            )
            vol["volatilidade"] = np.where(
                vol["media_mensal"] > 0,
                vol["desvio_mensal"] / vol["media_mensal"],
                np.nan,
            )
            df_feat = pd.merge(
                df_feat, vol[[col_setor, "volatilidade"]], on=col_setor, how="left"
            )

            # Montar matriz de features
            features_cols = ["ticket_medio", "participacao", "cagr_%", "volatilidade"]
            df_feat_clean = df_feat.dropna(subset=features_cols).copy()

            if df_feat_clean.shape[0] < 3:
                st.info("Poucos setores com dados completos para clusterização.")
            else:
                X = df_feat_clean[features_cols].to_numpy(dtype=float)

                # padronizar (z-score)
                mean = np.nanmean(X, axis=0)
                std = np.nanstd(X, axis=0)
                std[std == 0] = 1.0
                X_std = (X - mean) / std

                # K-means simples em numpy
                def kmeans_numpy(X, k=3, max_iter=50, random_state=0):
                    rng = np.random.default_rng(random_state)
                    n_samples = X.shape[0]
                    if k > n_samples:
                        k = n_samples
                    indices = rng.choice(n_samples, size=k, replace=False)
                    centroids = X[indices]

                    for _ in range(max_iter):
                        # atribuição
                        dist = ((X[:, None, :] - centroids[None, :, :]) ** 2).sum(axis=2)
                        labels = np.argmin(dist, axis=1)
                        new_centroids = []
                        for j in range(k):
                            if np.any(labels == j):
                                new_centroids.append(X[labels == j].mean(axis=0))
                            else:
                                new_centroids.append(centroids[j])
                        new_centroids = np.vstack(new_centroids)
                        if np.allclose(new_centroids, centroids):
                            break
                        centroids = new_centroids
                    return labels

                k = st.slider("Número de clusters (K)", 2, 8, 4)
                labels = kmeans_numpy(X_std, k=k, max_iter=60, random_state=42)
                df_feat_clean["cluster"] = labels

                st.markdown("#### Setores por cluster")
                with st.expander(
                    "Ver tabela detalhada dos clusters", expanded=False
                ):
                    st.dataframe(
                        df_no_index(
                            df_feat_clean[[col_setor, "cluster"] + features_cols]
                            .sort_values(["cluster", col_setor])
                        ),
                        use_container_width=True,
                    )

                # Gráfico 2D simples: participação x ticket médio
                df_plot = df_feat_clean.copy()
                df_plot["ticket_medio"] = df_plot["ticket_medio"]
                df_plot["participacao_%"] = df_plot["participacao"] * 100

                chart = (
                    alt.Chart(df_plot)
                    .mark_circle(size=80)
                    .encode(
                        x=alt.X(
                            "participacao_%:Q",
                            title="Participação no valor total (%)",
                        ),
                        y=alt.Y("ticket_medio:Q", title="Ticket médio (R$)"),
                        color=alt.Color("cluster:N", title="Cluster"),
                        tooltip=[
                            col_setor,
                            "cluster",
                            "ticket_medio",
                            "participacao_%",
                            "cagr_%",
                            "volatilidade",
                        ],
                    )
                )
                st.markdown(
                    "#### Clusters em função de participação vs ticket médio"
                )
                st.altair_chart(chart, use_container_width=True)


# ----------------------------------
# ABA 12 — Outliers / Quebras Estruturais
# ----------------------------------
with aba_outliers:
    st.subheader("Detecção de Outliers e Quebras Estruturais (MoM por Setor)")

    with st.expander("Metodologia desta aba", expanded=False):
        st.markdown(
            """
            - Para cada setor e mês, calcula a variação **MoM do valor total**:  
              `MoM_setor = (valor_mês / valor_mês_anterior - 1) × 100`.  
            - Destaca os casos onde `|MoM_setor|` é maior que um limiar configurável.  
            - Pode indicar:
              - mudança de comportamento,
              - efeito de política pública,
              - integração de sistemas, etc.
            """
        )

    if df_filtrado.empty:
        st.warning("Nenhum dado com os filtros atuais. Ajuste os filtros na sidebar.")
    else:
        nivel = st.radio(
            "Analisar outliers em setores de:",
            options=["Pagadores", "Recebedores"],
            horizontal=True,
        )
        col_setor = "pagador" if nivel == "Pagadores" else "recebedor"

        df_series = (
            df_filtrado.groupby([col_setor, "data_ref"], as_index=False)["valor_total"]
            .sum()
            .sort_values([col_setor, "data_ref"])
        )
        df_series["valor_mom_%"] = (
            df_series.groupby(col_setor)["valor_total"]
            .pct_change()
            .fillna(0)
            * 100
        )

        limiar = st.slider(
            "Mínimo de variação absoluta para ser considerado 'outlier' (MoM, em %)",
            10.0,
            500.0,
            80.0,
            step=10.0,
        )

        df_out = df_series[df_series["valor_mom_%"].abs() >= limiar].copy()
        df_out = df_out.sort_values("valor_mom_%", key=lambda s: -s.abs())

        st.markdown("#### Maiores variações (em magnitude)")
        with st.expander("Ver tabela de outliers", expanded=False):
            st.dataframe(
                df_no_index(df_out),
                use_container_width=True,
            )

        # Gráfico para o setor com maior outlier
        if not df_out.empty:
            setor_top = df_out.iloc[0][col_setor]
            st.markdown(f"#### Série de valor do setor com maior outlier: `{setor_top}`")

            df_setor_top = df_series[df_series[col_setor] == setor_top].copy()
            df_setor_top_scaled, valor_cols_scaled, _ = scale_for_chart(
                df_setor_top, ["valor_total"]
            )

            chart = (
                alt.Chart(df_setor_top_scaled)
                .mark_line(point=True)
                .encode(
                    x=alt.X("data_ref:T", title="Data"),
                    y=alt.Y(valor_cols_scaled[0], title="Valor (R$ mi)"),
                    tooltip=[
                        alt.Tooltip("data_ref:T", title="Data"),
                        alt.Tooltip(f"{valor_cols_scaled[0]}:Q", title="Valor (R$ mi)"),
                        alt.Tooltip("valor_mom_%:Q", title="Variação MoM (%)", format=".1f"),
                    ],
                )
            )
            st.altair_chart(chart, use_container_width=True)


# ----------------------------------
# ABA 13 — Net Flows por Setor
# ----------------------------------
with aba_netflows:
    st.subheader("Visões de Net Flows por Setor")

    with st.expander("Metodologia desta aba", expanded=False):
        st.markdown(
            """
            - Para cada setor (independentemente de ser pagador ou recebedor):  
              - **Valor enviado** = soma de `valor_total` onde é pagador.  
              - **Valor recebido** = soma de `valor_total` onde é recebedor.  
              - **Net flow** = `valor_enviado - valor_recebido`.  
            - Setor com net flow > 0: emissor líquido de PIX.  
            - Setor com net flow < 0: recebedor líquido de PIX.
            """
        )

    if df_filtrado.empty:
        st.warning("Nenhum dado com os filtros atuais. Ajuste os filtros na sidebar.")
    else:
        # Agregação enviada/recebida
        enviado = (
            df_filtrado.groupby("pagador", as_index=False)["valor_total"]
            .sum()
            .rename(columns={"pagador": "setor", "valor_total": "valor_enviado"})
        )
        recebido = (
            df_filtrado.groupby("recebedor", as_index=False)["valor_total"]
            .sum()
            .rename(columns={"recebedor": "setor", "valor_total": "valor_recebido"})
        )

        df_net = pd.merge(enviado, recebido, on="setor", how="outer").fillna(0.0)
        df_net["net_flow"] = df_net["valor_enviado"] - df_net["valor_recebido"]

        # Escala
        df_net_scaled, valor_cols_scaled, _ = scale_for_chart(
            df_net, ["valor_enviado", "valor_recebido", "net_flow"]
        )

        # Top positivos e negativos
        df_pos = df_net_scaled.sort_values("net_flow (R$ mi)", ascending=False).head(10)
        df_neg = df_net_scaled.sort_values("net_flow (R$ mi)", ascending=True).head(10)

        col1, col2 = st.columns(2)
        col1.markdown(
            "#### Top 10 setores com maior net flow **positivo** (pagadores líquidos)"
        )
        col1.bar_chart(df_pos.set_index("setor")["net_flow (R$ mi)"])

        col2.markdown(
            "#### Top 10 setores com maior net flow **negativo** (recebedores líquidos)"
        )
        col2.bar_chart(df_neg.set_index("setor")["net_flow (R$ mi)"])

        with st.expander("Ver tabela completa de net flows por setor", expanded=False):
            st.dataframe(
                df_no_index(
                    df_net_scaled.sort_values("net_flow (R$ mi)", ascending=False)
                ),
                use_container_width=True,
            )

        # Série temporal de net flow para um setor específico
        setor_sel = st.selectbox(
            "Escolha um setor para ver a série mensal de net flow",
            options=sorted(df_net["setor"].tolist()),
        )

        df_setor_env = (
            df_filtrado[df_filtrado["pagador"] == setor_sel]
            .groupby("data_ref", as_index=False)["valor_total"]
            .sum()
            .rename(columns={"valor_total": "valor_enviado"})
        )
        df_setor_rec = (
            df_filtrado[df_filtrado["recebedor"] == setor_sel]
            .groupby("data_ref", as_index=False)["valor_total"]
            .sum()
            .rename(columns={"valor_total": "valor_recebido"})
        )
        df_setor_nf = pd.merge(
            df_setor_env, df_setor_rec, on="data_ref", how="outer"
        ).fillna(0.0)
        df_setor_nf["net_flow"] = (
            df_setor_nf["valor_enviado"] - df_setor_nf["valor_recebido"]
        )

        df_setor_nf_scaled, valor_cols_scaled_nf, _ = scale_for_chart(
            df_setor_nf, ["net_flow"]
        )

        st.markdown(f"#### Série mensal de net flow de `{setor_sel}` (R$ mi)")
        st.line_chart(
            df_setor_nf_scaled.set_index("data_ref")[valor_cols_scaled_nf[0]]
        )

        with st.expander(
            "Ver tabela mensal de net flow para o setor selecionado", expanded=False
        ):
            st.dataframe(
                df_no_index(df_setor_nf_scaled),
                use_container_width=True,
            )
