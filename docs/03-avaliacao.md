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
- leva ~0,8 s por pergunta na VM (uma pergunta por vez, como na avaliação oficial).

### Perfil oficial

O avaliador da organização manda **só a pergunta**, aceita até 2.048 tokens e para no token de fim ([`00-competicao.md`](00-competicao.md#inferência-oficial)). `configs/eval_oficial.yaml` mede assim, e é esse número que decide a partir do EXP-004:

```bash
CONFIG=configs/eval_oficial.yaml ADAPTER=outputs/<exp>/epoca-N VAL=data/processed/qa_val_vistos_prova.jsonl bash scripts/eval/val_vm.sh
```

Os arquivos `qa_val_prova.jsonl` e `qa_val_vistos_prova.jsonl` são as duas validações com as perguntas reescritas no formato da prova ([`02-dados.md`](02-dados.md#redações)): mesmos fatos, mesmos gabaritos.

Cada validação responde a uma pergunta diferente:

| Arquivo (`data/processed/`) | O fato estava no treino? | O que mede |
| --- | --- | --- |
| `memoria_prova.jsonl` (300) | Sim, com uma redação que ficou de fora | **Memória:** o modelo guardou o fato? É a régua mais fácil: muda quase só o nome e a posição do documento ([abaixo](#memória-com-outras-palavras)) |
| `qa_val_vistos_prova.jsonl` (423) | Não, mas o documento sim | Quanto ele responde sobre o que não foi treinado |
| `qa_val_prova.jsonl` (469) | Nem o fato nem o documento | Quanto ele responde sem nunca ter visto o documento |
| `val_prova.jsonl` (MVP 6.5) | Pode estar ou não, como na prova | **A nota esperada:** cobertura × memória. É a que decide |

A `val_prova` sai dos documentos da prioridade 1 e é escrita pelo Qwen, enquanto o treino é escrito pelo Gemma ([ADR-0006](decisoes/0006-gerador-de-fatos.md)). O sorteio pede até 150 perguntas por fonte, uma por fato, depois da mesma conferência do treino. Em 21/12, o Qwen aprovou 159 fatos: 99 da ANEEL e 60 da CEMIG. Com `redacoes: 1`, ele escreveu as três redações numa string só, e `src.data.val_prova` fica com a primeira. Na conferência à mão saíram 5 perguntas, listadas em `excluir` na config:
- 2 emendadas sem "?";
- 2 que repetiam um fato do mesmo documento;
- 1 ambígua.

Ficaram **154 perguntas (95 da ANEEL e 59 da CEMIG), sha256 `8c44d6154a842982eb8a0f66373bf2463aa42d24ffda4b606af7c240a023a63b`**, o mesmo no Windows e na VM.

`python -m src.data.val_prova` grava o arquivo e duas folhas de 20 pares para o time conferir em `docs/val_prova/`. `src.data.montar` tira do treino toda pergunta do mesmo documento quase igual a uma dela.

**Versão 2 (proposta, [ADR-0008](decisoes/0008-nucleo-da-prova.md)):** `configs/val_prova_v2.yaml` acrescenta até 200 perguntas do núcleo da prova depois das 154, que ficam intactas. Falta gerar na VM.

### Cobertura: por que a pergunta foi errada?

`python -m src.data.cobertura --config configs/cobertura.yaml --preds <preds.jsonl>` (sem GPU) procura no treino o fato de cada pergunta da validação e separa os erros em **não coberta**, **esquecida** e **trocada** (a resposta é a de um documento parecido). Sem `--preds`, mostra só a cobertura, antes de gastar GPU com o treino. Dá duas médias: a ampla e a com os pesos dos tipos de documento da prova pública. Os limites da config ainda não foram calibrados; o `.jsonl` de saída mostra o par do treino que decidiu cada caso.

### A diferença é real ou sorte?

`src/eval/comparar.py` (sem GPU) compara modelos pergunta a pergunta e refaz a média 10 mil vezes, sorteando os documentos com reposição (bootstrap pareado). Se o intervalo de 95% inteiro fica acima de zero, o modelo novo **ganha**; se contém zero, é **empate**, e a diferença pode ser só o sorteio das perguntas.

```bash
python -m src.eval.comparar --val data/processed/qa_val_vistos.jsonl --preds e2=<preds da época 2> e3=<preds da época 3>
```

Nos resultados que já temos:

| De → para | Validação | Diferença | Intervalo de 95% | Veredito |
| --- | --- | --- | --- | --- |
| EXP-001 → EXP-002 (3 épocas) | `qa_val` | +0,0136 | [−0,0052, +0,0387] | empate |
| EXP-002, 2ª → 3ª época | `qa_val_vistos` | +0,0156 | [+0,0028, +0,0302] | ganha |
| EXP-002 → EXP-004 (formato da prova), perfil oficial | `qa_val_vistos_prova` | +0,0623 | [+0,0362, +0,0902] | ganha |
| EXP-002 → EXP-004 (formato da prova), perfil oficial | `qa_val_prova` | +0,0499 | [+0,0196, +0,0735] | ganha |
| EXP-005 → EXP-008 (LoRA r=32), perfil oficial | `val_prova` | +0,0052 | [−0,0279, +0,0384] | empate |

Com 400 perguntas, diferenças de 1 a 2 pontos ficam no limite do que dá para enxergar.

### A fórmula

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
4. Um modelo só avança se `comparar.py` disser **ganha** no perfil oficial. Só esse vai para o Kaggle.
5. As 40 perguntas públicas não escolhem modelo: com tão poucas, uma resposta a mais muda a nota em 2,5 pontos. E o Kaggle não entra na nota final.

## Baselines

| Modelo | Token F1 val | Kaggle público |
| --- | --- | --- |
| Lumi-4B sem treino, prompt simples | — | não enviado (47,1 tokens/resposta, 8 de 40 cortadas em 64) |
| Lumi-4B sem treino, prompt "responda curto" (EXP-000) | 0,1377 (ANEEL 0,174 · CEMIG 0,124) | 0,17510 |
| Lumi-4B + LoRA r=16, 2 épocas (EXP-001) | 0,2408 (ANEEL 0,299 · CEMIG 0,219) | 0,31003 |
| Lumi-4B + LoRA r=16, 3 épocas (EXP-002, época 3) | 0,2544 (ANEEL 0,318 · CEMIG 0,231); vistos 0,2885 | não enviado |
| Lumi-4B + LoRA r=16, 3 épocas, todos os 4.695 pares (EXP-003) | não mede (tudo virou treino) | 0,29110 |
| Lumi-4B + LoRA r=16, 5 épocas, formato antigo (EXP-006, época 4) | 0,2947 (ANEEL 0,347 · CEMIG 0,276); vistos 0,3029 | não enviado |
| Lumi-4B + LoRA r=16, formato da prova, 4 épocas (EXP-004, época 4), perfil oficial | 0,2954 (ANEEL 0,344 · CEMIG 0,277); vistos 0,3413. O EXP-002 no mesmo perfil: 0,2455 e 0,2791 | 0,23043 |
| Lumi-4B + LoRA r=16, + prioridade 1, 4 épocas (EXP-005, época 4), perfil oficial | `val_prova` 0,6546 (ANEEL 0,726 · CEMIG 0,540) | 0,35237 |
| O mesmo com LoRA r=32 (EXP-008, época 4), perfil oficial | `val_prova` 0,6598 (ANEEL 0,729 · CEMIG 0,549), empate | 0,28166 (enviado pelo Kauã em 25/12) |
| EXP-005 + textos de leitura (EXP-007, época 4), perfil oficial | `val_prova` 0,6588 (ANEEL 0,733 · CEMIG 0,540), empate | 0,29491 |
| EXP-005 + reforço (GRPO) com o Token F1 como recompensa (EXP-010), perfil oficial | `val_prova` 0,6589 (ANEEL 0,722 · CEMIG 0,557), empate | **0,43175** |
| EXP-005 + destilação com o trecho (EXP-011), perfil oficial | `val_prova` 0,6419 (ANEEL 0,694 · CEMIG 0,557), empate | 0,35303 |
| Receita do EXP-005 com 4 blocos MLP novos, 46 blocos (EXP-012, época 4), perfil oficial | `val_prova` 0,6898 (ANEEL 0,775 · CEMIG 0,553), ganha do EXP-005 (+0,035 [+0,003, +0,068]) | 0,40667 |
| EXP-012 + reforço (GRPO) do EXP-010 (EXP-014), perfil oficial | `val_prova` 0,6901 (ANEEL 0,779 · CEMIG 0,548); contra o EXP-010, +0,031 [−0,004, +0,067], empate | 0,39329 |
| EXP-012 + (EXP-010 − EXP-005), soma dos adapters sem treino (transplante da Etapa A, sem número), perfil oficial | `val_prova` 0,6873 (ANEEL 0,781 · CEMIG 0,536), empate | não enviado (CSV idêntico ao do EXP-012) |
| EXP-005 + 1,5 × (EXP-010 − EXP-005), soma dos adapters sem treino (EXP-015), perfil oficial | `val_prova` 0,6600 (ANEEL 0,723 · CEMIG 0,558), empate | 0,39892 |
| EXP-010 + reforço 2.0 com o gabarito no grupo, 4.996 perguntas (EXP-016), perfil oficial | `val_prova` 0,6526 (ANEEL 0,722 · CEMIG 0,541), empate | 0,34798 |

### Régua × Kaggle (24/12)

O EXP-007 mostrou que a `val_prova` e o Kaggle podem discordar numa mudança pequena:

| EXP-005 → EXP-007 | Diferença | Leitura |
| --- | --- | --- |
| `val_prova` (154) | +0,004 [−0,030, +0,036] | empate |
| Novos, `qa_val_prova` (469) | +0,027 [−0,001, +0,050] | empate, quase ganha |
| Kaggle público (~32) | −0,057 | queda |

- **Não é só acaso:** em 20.000 sorteios de 32 perguntas da `val_prova`, o EXP-007 fica 0,057 ou mais abaixo do EXP-005 em 3,0% das vezes (1,8% nos novos). Logo, as perguntas do Kaggle diferem das nossas de um jeito que importou nesta mudança.
- **Nas mudanças grandes, as duas concordam:** EXP-004 → EXP-005 deu +0,27 na `val_prova` e +0,12 no Kaggle.
- **Por que a régua fica acima** (0,65 contra 0,35): a `val_prova` sai dos fatos que um LLM escolheu nos mesmos documentos do treino; a prova pergunta também o que nenhum gerador escolheu.
- **A decidir pelo time:** como medir antes do próximo experimento de receita (régua nova calibrada pelos envios já feitos, e se o Kaggle passa a vetar uma mudança). A regra do item 5 do protocolo continua valendo até lá.

## O que limita o modelo hoje (diagnóstico do EXP-002, 21/12)

Quatro medidas com o mesmo adapter (EXP-002, 3ª época) separam as causas do erro:

| O que perguntei | n | Token F1 | O que isso mostra |
| --- | --- | --- | --- |
| Perguntas **do treino**, iguais | 300 | 0,490 | Nem o que ele viu 3 vezes está guardado: falta repetição |
| As mesmas perguntas, reescritas no formato da prova | 300 | 0,449 | Mudar só a redação custa 0,041 [0,016, 0,065]: ele decorou a frase, não o fato |
| Fatos que não estavam no treino, dos mesmos documentos | 423 | 0,289 | O que não foi treinado quase não é respondido: falta cobertura |
| Os mesmos 423, no perfil oficial | 423 | 0,285 | O prompt "responda curto" não faz falta (empate) |

E um risco de zerar a prova: com o avaliador parando **só** em `</s>`, em 20 perguntas o F1 foi 0,087, porque o modelo termina com `<|im_end|>` e segue repetindo a resposta até o limite. A correção está em [`04-treino.md`](04-treino.md#fim-da-resposta).

Daí a ordem do trabalho: mais fatos dos documentos certos, várias redações por fato e mais repetições. O teto da nota é cobertura × memória.

### Memória com outras palavras

A `memoria_prova` deu 0,966 no EXP-004, mas a prova pergunta com palavras que não são nossas. Em 22/12, separamos as perguntas das outras validações que pedem um fato treinado, escritas de forma independente, e comparamos as respostas já salvas:

| Medida no EXP-004 | Token F1 | Perguntas |
| --- | --- | --- |
| `memoria_prova` | 0,966 [0,947; 0,983] | 300 |
| Outras palavras, contra a resposta treinada | **0,687 [0,591; 0,776]** | 42 |
| Outras palavras, contra o gabarito da pergunta | 0,656 [0,565; 0,742] | 42 |

- **O erro típico é responder o fato de outro documento:** 16 dos 17 erros na `memoria_prova` e 21 dos 27 com outras palavras.
- **O que muda no plano:** nota ≈ cobertura × memória + (1 − cobertura) × 0,32. Com memória 0,69, nem 100% de cobertura chega ao topo do placar de 22/12 (0,716). Com 0,85, bastam 75%.
- **Limites:** a amostra é pequena, e quem marcou que as duas perguntas pedem o mesmo fato foi o Claude, só pelo enunciado. Outra pessoa deve conferir.

**Com o EXP-005 e o EXP-008 (23/12), a mesma queda, em amostra maior:**

| Pergunta feita ao modelo | n | EXP-005 (r=16) | EXP-008 (r=32) |
| --- | --- | --- | --- |
| Igual à do treino (`src/eval/memoria.py`: resposta reproduzida palavra por palavra) | 48.437 | 93,7% (ANEEL 88,1%, CEMIG 95,5%) | não medido |
| Redação que ficou de fora, quase igual à do treino (`memoria_exp005`) | 296 | 0,861 | 0,879 |
| Outras palavras, fato que estava no treino (`val_prova`, segundo o `cobertura.py`) | 97 | 0,726 | 0,743 |
| Outras palavras, fato que não estava no treino (`val_prova`) | 57 | 0,533 | 0,518 |

- **Quase todo fato está guardado; o que falha é chegar a ele com outra pergunta.** Dobrar o LoRA não mudou isso ([EXP-008](experimentos/EXP-008-lora-r32.md)).
- **Mais redações por fato ajudam a guardar:** na ANEEL, o EXP-005 reproduz 60% das respostas dos fatos com 1 redação no treino, 81% com 2 e 89% com 3.
- **Documento com muitos fatos confunde mais (indício):** com outras palavras, 0,78 [0,70; 0,87] nos que têm menos de 30 fatos no treino (49 perguntas) e 0,60 [0,48; 0,73] nos que têm 100 ou mais (29 perguntas).
