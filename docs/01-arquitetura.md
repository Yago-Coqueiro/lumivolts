# 01. Arquitetura

## Pipeline

```
data/raw/ (PDFs ANEEL, CEMIG)
   │  src/data/extract.py
   ▼
data/interim/docs.jsonl        um registro por documento: id, fonte, título, texto
   │  src/data/chunk.py
   ▼
data/interim/chunks.jsonl      trechos com id do documento e posição
   │  src/data/make_qa.py
   ▼
data/processed/qa_train.jsonl  pares pergunta, resposta, chunk de origem
data/processed/qa_val.jsonl    validação local (separada por documento)
   │  src/train/sft.py
   ▼
outputs/<exp>/                 adaptador LoRA + config + métricas
   │  src/eval/run.py          (validação local, Token F1)
   │  src/infer/predict.py     (test.csv → submissions/<exp>.csv)
   ▼
Kaggle / Hugging Face
```

## Estrutura do repositório

```
.
├── CLAUDE.md
├── README.md                  instruções públicas de reprodução
├── configs/
│   ├── data.yaml
│   ├── eval.yaml
│   ├── infer.yaml
│   └── train/
│       └── qlora_base.yaml
├── data/                      fora do git (exceto .gitkeep)
│   ├── raw/                   somente leitura
│   ├── interim/
│   └── processed/
├── docs/
├── notebooks/                 exploração; nada de lógica que o pipeline usa
├── outputs/                   fora do git
├── submissions/               fora do git
├── src/
│   ├── data/                  extract, chunk, make_qa, split
│   ├── train/                 sft
│   ├── eval/                  token_f1, run
│   ├── infer/                 predict, prompts
│   └── utils/                 io, seed, logging
├── tests/                     testes rápidos (métrica, parser, formatos)
├── .env.example
└── .gitignore
```

## Contratos entre etapas

Formatos fixos para que cada pessoa trabalhe numa etapa sem quebrar a outra.

`chunks.jsonl`
```json
{"chunk_id": "aneel-ren-1000-c012", "doc_id": "aneel-ren-1000", "source": "ANEEL", "text": "..."}
```

`qa_*.jsonl`
```json
{"id": "qa-000123", "question": "...", "answer": "...", "chunk_id": "aneel-ren-1000-c012", "generator": "regra|llm:<nome>", "split": "train"}
```

`submission.csv`
```
id,answer
dev-0001,"..."
```

## Prompt

O prompt de sistema e o template vivem em `src/infer/prompts.py` e são **os mesmos** no treino e na inferência. Mudou um, mudou o outro.
