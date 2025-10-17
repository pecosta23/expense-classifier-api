import re
import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer, util

model = SentenceTransformer('paraphrase-multilingual-MiniLM-L12-v2')

def validar_dataframe(df, nome="(Desconhecido)"):
    problema = False
    for col in df.columns:
        if df[col].dtype in [float, int, "float64", "inst64"]:
            if df[col].isnull().any():
                print(f"[!] Coluna '{col}' contém NaN em {nome}")
                problema = True
            if np.isinf(df[col]).any():
                print(f"[!] Coluna '{col}' contém inf em {nome}")
                problema = True
            if (df[col] > 1e308).any():
                print(f"[!] Coluna '{col}' contém valor muito grande (>1e308) em {nome}")
                problema = True
    if not problema:
        print(f"Nenhum problema numérico detectado em {nome}")


def limpar_parcela(texto):
    """
    Normaliza o texto
    """
    if isinstance(texto, str):
        match = re.match("r(\d+)\s*de\s*(\d+)", texto.strip())
        if match:
            return int(match.group(1)), int(match.group(2))
    return None, None

def analisa_descricao(descricao, categorias_existentes):
    """
    Compara a descricao com a categoria
    """
    if not categorias_existentes:
        return None
    
    desc_emb = model.encode(descricao, convert_to_tensor=True)
    cat_emb = model.encode(categorias_existentes, convert_to_tensor=True)
    scores = util.pytorch_cos_sim(desc_emb, cat_emb)
    idx_max = scores.argmax().item()
    return categorias_existentes[idx_max]

def processa_dataframe(df):
    df["Parcela Atual"], df["TotalParcelas"] = zip(*df["Parcela"].map(limpar_parcela))
    categorias = list(df["Categoria"].dropna().unique()) 

    sugestoes = []
    for desc in df["Descrição"]:
        sugestoes.append(analisa_descricao(str(desc), categorias))
    
    df["CategoriaSugerida"] = sugestoes

    df = df.replace([np.inf, -np.inf], np.nan)
    df = df.fillna("")

    for col in df.select_dtypes(include=[float]).columns:
        df[col] = df[col].apply(lambda x: float(x) if np.isfinite(x) else 0.0)

    return df.to_dict(orient="records")