from fastapi import APIRouter, UploadFile, File
from app.utils.excel_reader import ler_planilha
from app.services.analise_service import processa_dataframe
import pandas as pd
import tempfile

router = APIRouter(prefix="/gastos", tags=["Gastos"])

@router.post("/analisar")
async def analisar_planilha(file: UploadFile = File(...)):
    with tempfile.NamedTemporaryFile(delete=False, suffix=".xlsx") as tmp:
        tmp.write(await file.read())
        tmp_path = tmp.name
    
    planilhas = ler_planilha(tmp_path)
    resultados = {}

    for mes, df in planilhas.items():
        resultado = processa_dataframe(df)
        
        if isinstance(resultado, list):
            resultados[mes] = resultado
        else:
            resultado = resultado.replace([float('inf'), float['-inf']], None)
            resultado = resultado.where(pd.notnull(resultado), None)
            resultados[mes] = resultado.to_dict(orient="records")

    return {"analise": resultados}