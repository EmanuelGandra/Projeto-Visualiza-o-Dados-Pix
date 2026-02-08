import io
from datetime import datetime

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st


def try_read_table(uploaded):
	"""Tenta ler o arquivo enviado como CSV/TSV/Excel, com heurísticas simples."""
	# uploaded can be a BytesIO or UploadedFile
	try:
		# Try CSV with autodetect sep
		uploaded.seek(0)
		df = pd.read_csv(uploaded, sep=None, engine="python", encoding="utf-8")
		return df
	except Exception:
		try:
			uploaded.seek(0)
			# common alternative: semicolon
			df = pd.read_csv(uploaded, sep=";", engine="python", encoding="utf-8")
			return df
		except Exception:
			try:
				uploaded.seek(0)
				df = pd.read_excel(uploaded)
				return df
			except Exception as e:
				raise e


def guess_column(columns, hints):
	cols = [c for c in columns]
	low = [c.lower() for c in cols]
	for h in hints:
		for i, c in enumerate(low):
			if h in c:
				return cols[i]
	return None


def prepare_dataframe(df, date_col, amount_col):
	# Normalize column names access
	if date_col:
		df[date_col] = pd.to_datetime(df[date_col], errors="coerce", dayfirst=True)
	if amount_col:
		# try cleaning amount column (commas, currency symbols)
		df[amount_col] = (
			df[amount_col].astype(str)
			.str.replace(r"[^0-9,.-]", "", regex=True)
			.str.replace(",", ".")
		)
		df[amount_col] = pd.to_numeric(df[amount_col], errors="coerce")
	return df


def render_absolute_analysis(df, cols_map):
	date_col = cols_map.get("date")
	amount_col = cols_map.get("amount")
	category_col = cols_map.get("category")

	st.subheader("Resumo absoluto (dados filtrados)")
	# Sidebar filters are expected to already be applied; show KPIs
	col1, col2, col3, col4 = st.columns(4)
	total_rows = len(df)
	total_value = df[amount_col].sum() if amount_col and amount_col in df else np.nan
	avg_value = df[amount_col].mean() if amount_col and amount_col in df else np.nan
	median_value = df[amount_col].median() if amount_col and amount_col in df else np.nan

	col1.metric("Transações", f"{total_rows:,}")
	col2.metric("Valor total", f"{total_value:,.2f}")
	col3.metric("Valor médio", f"{avg_value:,.2f}")
	col4.metric("Mediana", f"{median_value:,.2f}")

	st.markdown("---")

	if category_col and category_col in df:
		st.markdown("**Top categorias (por valor total)**")
		top_cat = (
			df.dropna(subset=[amount_col, category_col])
			.groupby(category_col)[amount_col]
			.sum()
			.sort_values(ascending=False)
			.reset_index()
		)
		fig = px.bar(top_cat.head(20), x=category_col, y=amount_col, labels={amount_col: "Valor"})
		st.plotly_chart(fig, use_container_width=True)

	if amount_col and amount_col in df:
		st.markdown("**Distribuição de valores**")
		fig2 = px.histogram(df, x=amount_col, nbins=60, title="Histograma de valores")
		st.plotly_chart(fig2, use_container_width=True)

	st.markdown("**Tabela (amostra)**")
	st.dataframe(df.head(200))

	# Download filtered data
	csv = df.to_csv(index=False).encode("utf-8")
	st.download_button("Baixar dados filtrados (.csv)", csv, file_name="epaes_filtrados.csv")


def main():
	st.set_page_config(page_title="Visualização Pix (EPAE)", layout="wide")
	st.title("Visualização e Análise - Arquivo EPAE (PIX)")
	st.markdown(
		"Faça upload do seu arquivo EPAE (CSV/Excel). O app tenta inferir colunas e permite mapear manualmente."
	)

	uploaded = st.file_uploader("Envie o arquivo EPAE (CSV, XLSX, TXT)", type=["csv", "xls", "xlsx", "txt"])

	sample_df = None
	if uploaded is not None:
		# read into BytesIO for multiple attempts
		try:
			bio = io.BytesIO(uploaded.read())
			bio.seek(0)
			df = try_read_table(bio)
		except Exception as e:
			st.error(f"Falha ao ler o arquivo: {e}")
			return

		st.success(f"Arquivo lido com {len(df):,} linhas e {len(df.columns):,} colunas")

		# Column mapping with heuristics
		cols = list(df.columns)
		guessed_date = guess_column(cols, ["date", "data", "dt", "hora"])
		guessed_amount = guess_column(cols, ["valor", "amount", "montante", "value"])
		guessed_category = guess_column(cols, ["categoria", "cat", "tipo", "segmento"])

		st.sidebar.header("Mapeamento de colunas (EPAE)")
		date_col = st.sidebar.selectbox("Coluna de data", [None] + cols, index=cols.index(guessed_date) + 1 if guessed_date in cols else 0)
		amount_col = st.sidebar.selectbox("Coluna de valor", [None] + cols, index=cols.index(guessed_amount) + 1 if guessed_amount in cols else 0)
		category_col = st.sidebar.selectbox("Coluna de categoria", [None] + cols, index=cols.index(guessed_category) + 1 if guessed_category in cols else 0)
		payer_col = st.sidebar.selectbox("Coluna pagador (opcional)", [None] + cols)
		payee_col = st.sidebar.selectbox("Coluna recebedor (opcional)", [None] + cols)

		# Prepare data types
		df = prepare_dataframe(df, date_col, amount_col)

		# Filters
		st.sidebar.header("Filtros")
		if date_col and date_col in df:
			min_date = df[date_col].min()
			max_date = df[date_col].max()
			date_range = st.sidebar.date_input("Intervalo de datas", value=(min_date.date(), max_date.date()))
			# apply date filter
			if date_range and len(date_range) == 2:
				start_dt = datetime.combine(date_range[0], datetime.min.time())
				end_dt = datetime.combine(date_range[1], datetime.max.time())
				df = df[(df[date_col] >= start_dt) & (df[date_col] <= end_dt)]

		if amount_col and amount_col in df:
			min_v = float(np.nanmin(df[amount_col]))
			max_v = float(np.nanmax(df[amount_col]))
			min_val, max_val = st.sidebar.slider("Faixa de valor", min_value=min_v, max_value=max_v, value=(min_v, max_v))
			df = df[(df[amount_col] >= min_val) & (df[amount_col] <= max_val)]

		if category_col and category_col in df:
			cats = sorted(df[category_col].dropna().unique().tolist())
			chosen = st.sidebar.multiselect("Categorias", options=cats, default=cats)
			if chosen:
				df = df[df[category_col].isin(chosen)]

		if payer_col and payer_col in df:
			payers = df[payer_col].dropna().unique().tolist()
			chosenp = st.sidebar.multiselect("Pagadores (amostra)", options=sorted(payers)[:500], default=None)
			if chosenp:
				df = df[df[payer_col].isin(chosenp)]

		if payee_col and payee_col in df:
			payees = df[payee_col].dropna().unique().tolist()
			chosenr = st.sidebar.multiselect("Recebedores (amostra)", options=sorted(payees)[:500], default=None)
			if chosenr:
				df = df[df[payee_col].isin(chosenr)]

		# Main tabs
		tab1, tab2, tab3 = st.tabs(["Análises Absolutas", "Sugestões de Análises", "Sobre / Dicas"])

		cols_map = {"date": date_col, "amount": amount_col, "category": category_col, "payer": payer_col, "payee": payee_col}

		with tab1:
			render_absolute_analysis(df.copy(), cols_map)

		with tab2:
			st.header("Ideias e snippets para análises adicionais")
			st.markdown("Abaixo seguem sugestões de análises que você pode executar com `pandas` usando os dados lidos acima. Copie/cole para um notebook ou arquivo Python e ajuste os nomes de colunas conforme o seu mapeamento.")

			st.subheader("1) Série temporal mensal (MoM)")
			st.code(
				"""
# Agrupar por mês e calcular soma/contagem
df['month'] = df['DATA'].dt.to_period('M').dt.to_timestamp()
monthly = df.groupby('month')['VALOR'].sum().reset_index()
monthly['pct_change'] = monthly['VALOR'].pct_change()  # MoM
""",
				language="python",
			)

			st.subheader("2) Série dessazonalizada / média móvel")
			st.code(
				"""
monthly['rolling_3m'] = monthly['VALOR'].rolling(3, center=False).mean()
""",
				language="python",
			)

			st.subheader("3) Anomalias (z-score simples)")
			st.code(
				"""
from scipy import stats
df['zscore'] = stats.zscore(df['VALOR'].fillna(0))
anomalies = df[np.abs(df['zscore']) > 3]
""",
				language="python",
			)

			st.subheader("4) Detecção via IsolationForest (mais robusta)")
			st.code(
				"""
from sklearn.ensemble import IsolationForest
clf = IsolationForest(contamination=0.01, random_state=42)
df['is_outlier'] = clf.fit_predict(df[['VALOR']].fillna(0))
outliers = df[df['is_outlier'] == -1]
""",
				language="python",
			)

			st.subheader("5) Top recebedores / pagadores")
			st.code(
				"""
top_recebedores = df.groupby('RECEBEDOR')['VALOR'].sum().sort_values(ascending=False).head(20)
top_pagadores = df.groupby('PAGADOR')['VALOR'].sum().sort_values(ascending=False).head(20)
""",
				language="python",
			)

			st.subheader("6) Coortes ou segmentação por data de primeira transação")
			st.code(
				"""
# Exemplo simples: mês da primeira transação por pagador
first_tx = df.groupby('PAGADOR')['DATA'].min().dt.to_period('M').astype(str)
cohort = df.join(first_tx, on='PAGADOR', rsuffix='_cohort')
""",
				language="python",
			)

			st.subheader("7) Decomposição de série (statsmodels)")
			st.code(
				"""
from statsmodels.tsa.seasonal import seasonal_decompose
series = monthly.set_index('month')['VALOR']
res = seasonal_decompose(series, model='additive', period=12)
res.plot()
""",
				language="python",
			)

			st.markdown("---")
			st.markdown("Dica: use um notebook (Jupyter / Colab) para prototipar rapidamente. Abaixo há recomendações específicas na aba 'Sobre / Dicas'.")

		with tab3:
			st.header("Sobre o EPAE e dicas de uso")
			st.markdown("- Se o seu arquivo EPAE vier de um sistema específico, verifique os nomes de colunas e formatação de data/valor.")
			st.markdown("- Ajuste o mapeamento de colunas na `sidebar`. Se a data estiver com formato DD/MM/AAAA, a heurística tenta converter mas confirme antes.")
			st.markdown("- Sugestões de próximos passos: construir dashboards com MoM, YoY, segmentação por categoria e detecção de outliers para investigar estornos ou suspeitas de fraude.")

			st.subheader("Checklist antes de análises avançadas")
			st.markdown("- Normalizar valores (remover duplicatas, tratar NAs).\n- Padronizar categorias (limpeza de texto).\n- Registrar IDs de transação únicos para auditoria.")


if __name__ == "__main__":
	main()