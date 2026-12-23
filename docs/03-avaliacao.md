# 03. Avaliação

## Token F1 (como o Kaggle descreve)

Para cada pergunta:

1. Normaliza maiúsculas, minúsculas e acentos.
2. Usa pontuação como separador.
3. Compara palavras e sequências numéricas.
4. Cada token repetido conta até o menor número de ocorrências entre resposta e gabarito.
5. Precisão = tokens enviados que batem / tokens enviados.
6. Revocação = tokens do gabarito que aparecem / tokens do gabarito.
7. F1 = média harmônica. Resposta vazia ou sem tokens vale 0.

A nota final é a média do F1 por pergunta.

## Implementação de referência

Fica em `src/eval/token_f1.py`, com testes em `tests/test_token_f1.py`.

A validação local roda com `python -m src.eval.run --config configs/eval.yaml [--adapter outputs/<exp>]`:
- usa a mesma geração do `src.infer.predict` (modelo, revisão, prompt e `max_new_tokens` de `configs/infer.yaml`);
- grava `outputs/eval/<adapter ou base>_<prompt>[_<val>]/` com `preds.jsonl` (F1 por pergunta) e `metrics.json`. Um adapter `epoca-N` ou `checkpoint-N` leva o experimento na frente (`exp-002-epoca-1_curto`), e `--val` com outro arquivo acrescenta o nome dele (`_qa_val_vistos`);
- o `metrics.json` traz Token F1, precisão, revocação, tokens por resposta, vazias, cortadas e o sha256 da `qa_val`;
- retoma pelo `preds.parcial.jsonl`;
- foi testada só em CPU com o modelo mini.

```python
import re
import unicodedata
from collections import Counter

def normalize(text: str) -> list[str]:
    text = unicodedata.normalize("NFKD", text.lower())
    text = "".join(c for c in text if not unicodedata.combining(c))
    return re.findall(r"[a-z0-9]+", text)

def token_f1(pred: str, gold: str) -> float:
    p, g = normalize(pred), normalize(gold)
    if not p or not g:
        return 0.0
    common = sum((Counter(p) & Counter(g)).values())
    if common == 0:
        return 0.0
    precision, recall = common / len(p), common / len(g)
    return 2 * precision * recall / (precision + recall)
```

**Pendente:** confirmar que bate com o Kaggle. Pontos de dúvida: como "1.234,5" é dividido e se há remoção de stopwords. Ajustar aqui quando confirmar.

## O que isso significa na prática

- Cada palavra a mais na resposta derruba a precisão. Responder só o essencial.
- Números contam como tokens: acertar o valor exato importa muito.
- Repetir a pergunta na resposta piora a nota.
- Vale medir na validação o efeito de `max_new_tokens` e de pós-processamento (cortar frases de abertura).

## Protocolo para comparar experimentos

1. Mesmas validações locais, versões registradas: `qa_val.jsonl` (documentos não vistos) e, para modelos treinados sem eles, `qa_val_vistos.jsonl` (pares fora do treino de documentos vistos, o mais perto do que o Kaggle pergunta). Na VM: `VAL=data/processed/qa_val_vistos.jsonl ADAPTER=... bash scripts/eval/val_vm.sh`.
2. Mesmo prompt e mesmos parâmetros de geração, a não ser que seja isso que está sendo testado.
3. Registrar: Token F1 médio, precisão média, revocação média, tamanho médio da resposta.
4. Só mandar para o Kaggle o que melhorou na validação local.
5. Para as 2 submissões finais, priorizar validação local sobre placar público.

## Baselines

| Modelo | Token F1 val | Kaggle público |
| --- | --- | --- |
| Lumi-4B sem treino, prompt simples | — | não enviado (47,1 tokens/resposta, 8 de 40 cortadas em 64) |
| Lumi-4B sem treino, prompt "responda curto" (EXP-000) | 0,1377 (ANEEL 0,174 · CEMIG 0,124) | 0,17510 |
| Lumi-4B + LoRA r=16, 2 épocas (EXP-001) | 0,2408 (ANEEL 0,299 · CEMIG 0,219) | **0,31003** |
| LoRA r=16, 3 épocas, sem os 423 vistos (EXP-002 época 3) | **0,2544** (ANEEL 0,318 · CEMIG 0,231); `qa_val_vistos` 0,2885 | não enviado |
| LoRA r=16, 3 épocas, todos os 4.695 pares (EXP-003) | não mede (tudo virou treino) | 0,29110 |
| LoRA r=16, época 4 de 5, sem os 423 vistos (EXP-006) | **0,2947** (ANEEL 0,347 · CEMIG 0,276); `qa_val_vistos` 0,3029 | não enviado |
