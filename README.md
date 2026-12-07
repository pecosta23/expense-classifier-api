# Expense Classifier API

Upload a spreadsheet of expenses and get each line **categorized automatically**, plus a summary dashboard.

## How it classifies

1. Descriptions become embeddings with **sentence-transformers** (`multi-qa-mpnet-base-dot-v1`).
2. A **Logistic Regression** trained on already-labeled history predicts the category.
3. If the model's confidence is below **0.60**, it falls back to **cosine similarity** against the closest known description.
4. Installments such as "1 de 3" are parsed into number and total.

## API

| Method | Route | Description |
|---|---|---|
| POST | `/analisar` | multipart upload of an `.xlsx` file → categorized rows + totals |

## Run it

```bash
pip install -r requirements.txt
uvicorn app.main:app --reload
```

## Stack

FastAPI · pandas · openpyxl · sentence-transformers · scikit-learn
