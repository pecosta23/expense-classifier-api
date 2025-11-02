# app/services/analise_service.py
import os
import re
import numpy as np
import pandas as pd
from typing import List, Optional

from sentence_transformers import SentenceTransformer, util
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
import joblib

# -----------------------
# CONFIG
# -----------------------
DATA_CSV_PATH = "data/planejamento_consolidado.csv"   # onde estará o CSV consolidado
MODEL_DIR = "data"
MODEL_FILE = os.path.join(MODEL_DIR, "modelo_ml.pkl")
TRAIN_EMB_FILE = os.path.join(MODEL_DIR, "train_embs.npy")
TRAIN_DESC_FILE = os.path.join(MODEL_DIR, "train_descs.npy")
EMBEDDING_MODEL_NAME = "multi-qa-mpnet-base-dot-v1"  # modelo forte em português/pt-br razoavelmente
CONFIDENCE_THRESHOLD = 0.60  # se max prob < threshold, usa fallback por similaridade

# -----------------------
# Utilitários
# -----------------------
def limpar_parcela(texto: Optional[str]):
    if isinstance(texto, str):
        # aceita "1 de 3" (com espaços) — regex sem o r"..." bug
        match = re.match(r"(\d+)\s*de\s*(\d+)", texto.strip(), flags=re.IGNORECASE)
        if match:
            return int(match.group(1)), int(match.group(2))
    return None, None

def normalizar_categoria(cat: Optional[str]) -> Optional[str]:
    if pd.isna(cat):
        return None
    s = str(cat).strip()
    return s if s != "" else None

def normalizar_descricao(desc: Optional[str]) -> str:
    if pd.isna(desc):
        return ""
    return str(desc).strip()

# -----------------------
# Inicializa modelo de embeddings (será recarregado se necessário)
# -----------------------
_embedding_model = None

def get_embedding_model():
    global _embedding_model
    if _embedding_model is None:
        _embedding_model = SentenceTransformer(EMBEDDING_MODEL_NAME)
    return _embedding_model

# -----------------------
# Pipeline de treino / carga do modelo supervisionado
# -----------------------
def train_and_save_model(df: pd.DataFrame):
    """
    Treina um classificador sobre embeddings das descrições e salva:
      - classificador (joblib)
      - label encoder dentro do objeto salvo
      - vetorizações de treino (para fallback)
    """
    os.makedirs(MODEL_DIR, exist_ok=True)

    # Prepara dados: usa apenas linhas com Categoria preenchida e Descricao não vazia
    df_train = df.copy()
    df_train["Descricao"] = df_train["Descricao"].apply(normalizar_descricao)
    df_train["Categoria"] = df_train["Categoria"].apply(normalizar_categoria)
    df_train = df_train[(df_train["Descricao"] != "") & (df_train["Categoria"].notnull())]

    counts = df_train["Categoria"].value_counts()
    df_train = df_train[df_train["Categoria"].isin(counts[counts >= 2].index)]

    if df_train.shape[0] < 10:
        # Poucos dados de treino — não treina
        print("[train] Dados insuficientes para treinar (precisa de ao menos 10 linhas rotuladas).")
        return None

    # Labels e encoder
    le = LabelEncoder()
    y = le.fit_transform(df_train["Categoria"].astype(str).values)

    # Embeddings
    model = get_embedding_model()
    descs = df_train["Descricao"].tolist()
    print(f"[train] Gerando embeddings para {len(descs)} descrições...")
    X = model.encode(descs, convert_to_numpy=True, show_progress_bar=True)

    # Treina classificador simples (Logistic Regression)
    X_train, X_val, y_train, y_val, desc_train, desc_val = train_test_split(
        X, y, descs, test_size=0.2, random_state=42, stratify=y
    )

    clf = LogisticRegression(max_iter=1000)
    print("[train] Treinando classificador...")
    clf.fit(X_train, y_train)

    # Avaliação rápida
    y_pred = clf.predict(X_val)
    acc = accuracy_score(y_val, y_pred)
    print(f"[train] Acurácia (val): {acc:.3f}")

    # Salva: classifier + label encoder + meta (descrições de treino)
    save_dict = {
        "classifier": clf,
        "label_encoder": le,
        "embedding_model_name": EMBEDDING_MODEL_NAME
    }
    joblib.dump(save_dict, MODEL_FILE)
    # salva embeddings/descrições completas de treino para fallback
    np.save(TRAIN_EMB_FILE, X)          # embeddings completos de treino
    np.save(TRAIN_DESC_FILE, np.array(descs, dtype=object))

    print(f"[train] Modelo salvo em: {MODEL_FILE}")
    return save_dict

def load_model():
    """
    Carrega o modelo salvo (classifier + label_encoder). Se não existir, tenta treinar a partir do CSV.
    Retorna dict com keys: classifier, label_encoder
    """
    if os.path.exists(MODEL_FILE):
        m = joblib.load(MODEL_FILE)
        print("[model] Carregado modelo salvo.")
        # garante que o embedding model carregue com o mesmo nome
        get_embedding_model()
        return m
    else:
        # tenta treinar a partir do CSV consolidado
        if os.path.exists(DATA_CSV_PATH):
            print("[model] Modelo não encontrado. Tentando treinar com CSV consolidado...")
            df = pd.read_csv(DATA_CSV_PATH)
            return train_and_save_model(df)
        else:
            print("[model] Modelo não encontrado e CSV consolidado ausente.")
            return None

# Carrega (ou treina) na importação para ficar disponível depois
_model_bundle = load_model()

# -----------------------
# Funções de previsão híbrida
# -----------------------
def predict_with_model(descricao: str) -> Optional[str]:
    """
    Retorna a categoria prevista (string) para uma descrição.
    Usa o classificador salvo com predict_proba; se probabilidade < CONFIDENCE_THRESHOLD,
    faz fallback por similaridade (kNN com coseno) entre a descrição e as descrições rotuladas do treino.
    """
    desc = normalizar_descricao(descricao)
    if desc == "":
        return None

    # Se não há modelo treinado, tenta apenas similaridade com descrições rotuladas (se existirem)
    bundle = _model_bundle
    emb_model = get_embedding_model()
    desc_emb = emb_model.encode(desc, convert_to_numpy=True)

    if bundle is None:
        # fallback simples: se houver train embeddings/labels salvos, usa similaridade
        if os.path.exists(TRAIN_EMB_FILE) and os.path.exists(TRAIN_DESC_FILE):
            train_embs = np.load(TRAIN_EMB_FILE)
            train_descs = np.load(TRAIN_DESC_FILE, allow_pickle=True)
            sim = util.cos_sim(desc_emb, train_embs)[0].cpu().numpy()
            idx = int(np.argmax(sim))
            # assumimos que a categoria da linha idx pode ser recuperada do CSV
            df = pd.read_csv(DATA_CSV_PATH)
            df["Descricao"] = df["Descricao"].apply(normalizar_descricao)
            labeled = df[(df["Descricao"] == train_descs[idx]) & (df["Categoria"].notnull())]
            if not labeled.empty:
                return str(labeled["Categoria"].iloc[0])
        return None

    clf = bundle["classifier"]
    le = bundle["label_encoder"]

    # classifier predict_proba
    try:
        probs = clf.predict_proba(desc_emb.reshape(1, -1))
        max_prob = probs.max()
        pred_idx = int(probs.argmax(axis=1)[0])
        pred_label = le.inverse_transform([pred_idx])[0]
        if max_prob >= CONFIDENCE_THRESHOLD:
            return pred_label
        # fallback to similarity:
    except Exception as e:
        # Em alguns classificadores, predict_proba pode não estar disponível
        pred_label = None

    # ----- fallback por similaridade (kNN sobre embeddings de treino) -----
    if os.path.exists(TRAIN_EMB_FILE):
        train_embs = np.load(TRAIN_EMB_FILE)
        # computa similaridade coseno (usando util.cos_sim para performance)
        sim = util.cos_sim(desc_emb, train_embs)[0].cpu().numpy()
        idx = int(np.argmax(sim))
        # recupera a descricao de treino para idx e pega a categoria no CSV consolidado
        train_descs = np.load(TRAIN_DESC_FILE, allow_pickle=True)
        if idx < len(train_descs):
            selected_desc = train_descs[idx]
            # carrega CSV e procura a categoria associada (primeira ocorrência)
            df = pd.read_csv(DATA_CSV_PATH)
            df["Descricao"] = df["Descricao"].apply(normalizar_descricao)
            labeled = df[(df["Descricao"] == selected_desc) & (df["Categoria"].notnull())]
            if not labeled.empty:
                return str(labeled["Categoria"].iloc[0])

    return pred_label

# -----------------------
# Função pública esperada pelo resto do projeto
# -----------------------
def processa_dataframe(df: pd.DataFrame):
    """
    Recebe DataFrame com colunas: Data, Descricao, Valor, Parcela, Categoria, Observacoes
    Retorna lista (json-safe) de registros com CategoriaSugerida adicionada.
    """
    df = df.copy()
    # normalizações de coluna (garantia)
    # padroniza nomes (compatibilidade)
    if "Parcela" not in df.columns and "Parcela " in df.columns:
        df.rename(columns={"Parcela ": "Parcela"}, inplace=True)

    df["Parcela Atual"], df["TotalParcelas"] = zip(*df["Parcela"].map(limpar_parcela).tolist())

    # categorias existentes (do próprio mês) para usar no pipeline de embeddings (não essencial)
    df["CategoriaOrig"] = df.get("Categoria", "").apply(normalizar_categoria)

    # gera categoria sugerida
    sugeridas: List[Optional[str]] = []
    for desc in df["Descricao"].fillna("").astype(str):
        cat = predict_with_model(desc)
        # se None, tenta heurística simples: palavras-chave
        if cat is None or cat == "":
            lower = desc.lower()
            if "uber" in lower or "taxi" in lower:
                cat = "serviço"
            elif any(k in lower for k in ["mercado", "pão", "ifood", "pizza", "sorvete", "comida", "lanche"]):
                cat = "comida"
            elif any(k in lower for k in ["etanol", "combust", "posto", "gasolina"]):
                cat = "combustivel"
            else:
                cat = ""
        sugeridas.append(cat)

    df["CategoriaSugerida"] = sugeridas

    # limpeza final para JSON-safe
    df = df.replace([np.inf, -np.inf], np.nan)
    df = df.where(pd.notnull(df), "")

    # garante que floats são floats nativos
    for col in df.select_dtypes(include=[np.floating]).columns:
        df[col] = df[col].apply(lambda x: float(x) if np.isfinite(x) else 0.0)

    # garante tipos str para colunas texto
    for col in df.select_dtypes(include=[object]).columns:
        df[col] = df[col].astype(str)

    return df.to_dict(orient="records")

# -----------------------
# Script de utilidade (se quiser treinar manualmente)
# -----------------------
if __name__ == "__main__":
    # Treina se solicitado manualmente
    if os.path.exists(DATA_CSV_PATH):
        df_all = pd.read_csv(DATA_CSV_PATH)
        print("[cli] Iniciando treino manual a partir do CSV consolidado...")
        train_and_save_model(df_all)
    else:
        print("[cli] CSV consolidado não encontrado em:", DATA_CSV_PATH)