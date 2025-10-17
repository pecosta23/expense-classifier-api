import pandas as pd

def ler_planilha(path: str):
    xls = pd.ExcelFile(path)
    dados = {}

    for aba in xls.sheet_names:
        df = pd.read_excel(xls, aba)
        df.columns = df.columns.str.strip()
        dados[aba] = df
    
    return dados