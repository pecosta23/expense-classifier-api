from pydantic import BaseModel
from typing import Optional

class Gasto(BaseModel):
    data: str
    descricao: str
    valor: float
    parcela: Optional[str]
    categoria: Optional[str]
    observacoes: Optional[str]