# <Nome da equipe>: Lumi-4B para perguntas sobre o setor elétrico

Fine-tuning do [`ceia-br/lumi-4b`](https://huggingface.co/ceia-br/lumi-4b) para responder perguntas sobre documentos da ANEEL e da CEMIG, na [competição de fine-tuning do grupo de NLP](https://www.kaggle.com/competitions/competicao-de-fine-tuning-de-nlp).

- Modelo publicado: <link do Hugging Face>
- Métrica: Token F1 médio por pergunta

## Reproduzir a inferência

```bash
git clone <repo> && cd <repo>
pip install -r requirements.txt      # requer GPU NVIDIA (kernels mamba-ssm)
python -m src.infer.predict --config configs/infer.yaml --input test.csv --out submission.csv
```

## Reproduzir o treino

```bash
python -m src.data.extract --config configs/data.yaml
python -m src.data.chunk   --config configs/data.yaml
python -m src.data.make_qa --config configs/qa.yaml escala
python -m src.data.make_qa --config configs/qa.yaml gerar    --gerador qwen3-8b --conjunto escala   # GPU, horas; retoma de onde parou
python -m src.data.make_qa --config configs/qa.yaml filtrar  --gerador qwen3-8b --conjunto escala
python -m src.data.make_qa --config configs/qa.yaml conferir --gerador qwen3-8b --conjunto escala   # GPU, horas; retoma de onde parou
python -m src.data.make_qa --config configs/qa.yaml split    --gerador qwen3-8b --conjunto escala
python -m src.train.sft    --config configs/train/<config-final>.yaml
```

## Documentação

Detalhes em [`docs/`](docs/): dados, avaliação, treino, experimentos e decisões.
