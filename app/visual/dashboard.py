import pandas as pd
import plotly.express as px
import streamlit as st
import json

st.set_page_config(page_title="Dashboard Financeiro", layout="wide")

# Carrega o JSON de resposta
with open("data/response_1761244707834.json", "r", encoding="utf-8") as f:
    data = json.load(f)

# Converte para DataFrame
registros = []
for mes, lista in data["analise"].items():
    for item in lista:
        item["Mes"] = mes
        registros.append(item)

df = pd.DataFrame(registros)

st.title("💰 Análise de Gastos com ML")

# Total por categoria
cat_fig = px.pie(df, names="CategoriaSugerida", values="Valor", title="Distribuição por Categoria")
st.plotly_chart(cat_fig, use_container_width=True)

# Evolução mensal
mensal = df.groupby("Mes")["Valor"].sum().reset_index()
trend_fig = px.line(mensal, x="Mes", y="Valor", title="Evolução Mensal dos Gastos")
st.plotly_chart(trend_fig, use_container_width=True)

# Tabela completa
st.dataframe(df)
