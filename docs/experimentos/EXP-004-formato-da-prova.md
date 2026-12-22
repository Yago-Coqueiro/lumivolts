# EXP-004: os fatos do EXP-002 no formato da prova

- **Data:** 2026-12-21
- **Autor:** Yago (execução na VM pelo Claude)
- **Status:** concluído

## Hipótese

O EXP-002 decorava a frase, não o fato: acertava 0,490 nas perguntas do treino iguais e 0,449 nas reescritas. A prova também escreve o nome do documento de outro jeito e manda só a pergunta. Treinar os mesmos fatos com três redações no formato da prova, só com a pergunta, deve subir a nota nas três validações do perfil oficial, mais nos fatos que estavam no treino (memória).

## O que mudou em relação ao melhor anterior (EXP-002)

- **Mesmos fatos** (4.107), agora com 3 perguntas cada (12.261), escritas com o nome que a prova usa e em várias posições (`src/data/variar.py`).
- **Só a pergunta**, sem instrução, como o avaliador oficial (`prompt: oficial`).
- **Fim duplo** `<|im_end|></s>`, que funciona com o avaliador que para em qualquer um dos dois.
- 4 épocas em vez de 3: cada fato é lido 12 vezes, contra 3 no EXP-002.
- Igual: LoRA bf16 r=16, α=32, lr 2e-4 cosseno, lote efetivo 8, os mesmos 71 módulos.
- No meio do treino, a partir do checkpoint do passo 1.650, o treino passou a usar os kernels da Mamba, com lote 8×1 agrupado por tamanho e sem checkpointing ([ADR-0007](../decisoes/0007-kernels-da-mamba.md)). A conta é a mesma: mesmo lote efetivo e o agendamento da taxa de aprendizado continuou do ponto em que estava.

## Como reproduzir

- Commit: `c68861b` (config final). Os passos 1 a 1.650 rodaram com a versão `bd18c04` da config (lote 2×4, PyTorch puro, checkpointing), com o treino igual entre os dois commits.
- Config: `configs/train/exp004_prova.yaml`
- Dados: `qa_train_prova.jsonl` (sha `4e06f48a`, 12.261 perguntas de 4.107 fatos), `qa_val_prova.jsonl` (`97d7a57b`, 469), `qa_val_vistos_prova.jsonl` (`2ebcf92c`, 423) e `memoria_prova.jsonl` (`7a10729e`, 300)
- Comando (na VM, pela fila):

```bash
AMBIENTE=kernels CONFIG=configs/train/exp004_prova.yaml bash scripts/train/sft_vm.sh
for v in qa_val_vistos_prova qa_val_prova memoria_prova; do
  CONFIG=configs/eval_oficial.yaml ADAPTER=outputs/exp-004/epoca-4 VAL=data/processed/$v.jsonl bash scripts/eval/val_vm.sh
done
python -m src.eval.comparar --val data/processed/qa_val_vistos_prova.jsonl \
  --preds exp002_e3=outputs/eval-oficial/exp-002-epoca-3_oficial_qa_val_vistos_prova/preds.jsonl \
          exp004_e4=outputs/eval-oficial/exp-004-epoca-4_oficial_qa_val_vistos_prova/preds.jsonl
```

- Pesos (fora do git): `outputs/exp-004/epoca-{1,2,3,4}` na VM, 66 MB cada; sha256 do `adapter_model.safetensors`: `3ccf7a69364e8f76` (época 1), `2f217aa80d4a773d` (2), `b9431d77d487feb6` (3), `89afe02f6f65b715` (4).

## Resultado

Perfil oficial (só a pergunta, até 2.048 tokens, parada em `<|im_end|>`), as duas rodadas na mesma VM.

| Validação | n | EXP-002 (época 3) | EXP-004 (época 4) | Diferença | Intervalo de 95% | Veredito |
| --- | --- | --- | --- | --- | --- | --- |
| `qa_val_vistos_prova` (documentos do treino, pares fora dele) | 423 | 0,2791 | **0,3413** | +0,062 | [+0,036, +0,090] | ganha |
| · ANEEL | 200 | 0,3393 | 0,4120 | +0,073 | [+0,033, +0,113] | ganha |
| · CEMIG | 223 | 0,2251 | 0,2780 | +0,053 | [+0,018, +0,091] | ganha |
| `qa_val_prova` (documentos fora do treino) | 469 | 0,2455 | **0,2954** | +0,050 | [+0,020, +0,074] | ganha |
| · ANEEL | 126 | 0,2997 | 0,3442 | +0,045 | [−0,005, +0,102] | empate |
| · CEMIG | 343 | 0,2255 | 0,2774 | +0,052 | [+0,016, +0,076] | ganha |
| `memoria_prova` (fatos do treino, redação que ficou de fora) | 300 | 0,4162 | **0,9660** | +0,550 | [+0,497, +0,598] | ganha |
| · ANEEL | 150 | 0,4252 | 0,9351 | +0,510 | [+0,442, +0,581] | ganha |
| · CEMIG | 150 | 0,4073 | 0,9970 | +0,590 | [+0,515, +0,649] | ganha |

Intervalo por bootstrap pareado (`src/eval/comparar.py`, 10.000 sorteios); "ganha" quando o intervalo inteiro fica acima de zero. As tabelas completas saem do comando em "Como reproduzir" e ficam em `reports/eval/` (fora do git).

| Como respondeu | EXP-002 vistos · novos | EXP-004 vistos · novos |
| --- | --- | --- |
| Tokens por resposta | 8,1 · 20,1 | 6,1 · 6,1 |
| Respostas cortadas no limite de 2.048 tokens | 2 · 8 | 0 · 0 |
| Segundos por pergunta | 1,29 · 2,45 | 0,82 · 0,75 |

Por época (perfil oficial):

| Época | 1 | 2 | 3 | 4 |
| --- | --- | --- | --- | --- |
| `qa_val_vistos_prova` | 0,2730 | 0,3372 | 0,3368 | **0,3413** |
| · ANEEL · CEMIG | 0,347 · 0,207 | 0,394 · 0,286 | 0,408 · 0,273 | 0,412 · 0,278 |
| `memoria_prova` | 0,4991 | 0,7799 | 0,9233 | **0,9660** |
| Perda de treino | 1,190 | 0,338 | 0,091 | 0,026 |

| Custo | Valor |
| --- | --- |
| Treino | 6.132 passos: 1.650 em 59 min (2,16 s por passo) e 4.482 em 52 min (0,70 s por passo, com os kernels); total ~1 h 51 min |
| Perda na `qa_val_prova` no fim de cada época | 1,86 · 2,32 · 2,59 · 2,78 |
| Kaggle público | não enviado; CSV pronto para o time (`submissions/exp-004-epoca-4_oficial.csv`, sha `ecbbf232`) |

## Análise

- **A hipótese se confirmou nas três validações.** Com os mesmos fatos, só mudando a forma das perguntas, o prompt e o fim, o F1 sobe 0,05 a 0,06 onde o fato não estava no treino e 0,55 onde estava.
- **O modelo guarda o fato quando o nome do documento muda.** Na `memoria_prova`, 0,966 contra 0,416. A redação que ficou de fora difere das de treino quase só no nome e na posição do documento (Token F1 mediano de 0,90 entre elas), que é justamente o que a prova faz ("REN ANEEL nº 1.170/2026"). Esse número não mede uma pergunta reescrita com outras palavras: isso é papel da `val_prova`, escrita por outro gerador.
- **O fim duplo resolveu a enrolação.** Nos documentos que não conhecia, o EXP-002 escrevia 20 tokens em média e 8 respostas foram até o limite de 2.048 tokens. O EXP-004 para sozinho: 6 tokens e nenhuma cortada. Resposta curta é precisão no Token F1, e a avaliação fica 3 vezes mais rápida.
- **A comparação é justa.** A fração de perguntas de validação com uma quase igual no treino (Token F1 ≥ 0,8) é parecida nos dois: 53% contra 46% nos vistos e 25% contra 20% nos novos.
- **O que falta é cobertura.** Quando o fato estava no treino, o modelo acerta quase tudo; quando não estava, fica em 0,30 a 0,34. Nos vistos, 46% das perguntas são números de tabela (tarifas, potências), com 48% de erro, um tipo raro nas 40 perguntas públicas. Gerar fatos dos documentos que a prova cobra (prioridade 1) é o passo certo.
- **Mais épocas guardam mais fatos e não estragam o resto.** A memória sobe até a 4ª época (0,50 · 0,78 · 0,92 · 0,97). Os vistos param de subir na 2ª (0,273 · 0,337 · 0,337 · 0,341), mas não pioram depois.
- **A perda de validação não escolhe época.** Ela sobe a cada época (1,86 → 2,78), enquanto o F1 sobe ou fica estável: nos documentos que não viu, o modelo erra com mais confiança, e isso pesa na perda sem mudar o acerto.

## Próximo passo

- EXP-005: a mesma receita com os fatos da prioridade 1 (Gemma, [ADR-0006](../decisoes/0006-gerador-de-fatos.md)) somados a estes, medido na `val_prova`.
- CSV do Kaggle com a época 4 (`submissions/exp-004-epoca-4_oficial.csv`, sha `ecbbf232`): 40 respostas, todas pararam sozinhas, 12,4 tokens em média. O time envia.
- O EXP-005 treina 4 épocas, pela curva da memória.
