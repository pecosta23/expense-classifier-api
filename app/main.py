from fastapi import FastAPI, UploadFile, File
from app.routes import gastos

app = FastAPI(title="Análise de Gastos com ML e IA")

app.include_router(gastos.router)

@app.get
def root():
    return{"message":"API de Gastos com Machine Learning e NLP it's alive"}
