# 04. Treino

## Ambiente

- VM do CEIA, servidor "Notebook NLP – 1/3 de GPU": GB10 via MPS (26 GiB de VRAM), 4 vCPUs, 9,31 GB de RAM no contêiner (um OOM derruba o Jupyter do time). A memória da GPU **não** conta nesse limite. Detalhes e números em [ADR-0002](decisoes/0002-ambiente-de-treino.md) e [`infra/vm.md`](infra/vm.md).
- **Carregar o modelo só por `src/model/load.py` (pread).** `from_pretrained` e `safe_open` estouram a RAM na carga (+7,7 GB); o pread fica em 2,3 GB.
- PyTorch 2.14.1+cu130 (sm_121), transformers 5.27.1, `peft`, `trl`. Kernels Mamba (`mamba-ssm`, `causal-conv1d`) em fallback PyTorch: correto, mais lento.
- Versões fixas em `requirements-train.txt` (Mac: torch CPU para os testes; VM: o venv `~/venvs/lumi`).

## Método atual

- LoRA em bf16 (ADR-0002, aceito; substitui o QLoRA do ADR-0001 na parte do método).
- SFT com loss **só na resposta** (o prompt é mascarado).
- Thinking desligado no chat template; parada em `<|im_end|>` (id 11) além de `</s>`.
- A partir do EXP-004, o treino usa **só a pergunta**, sem prompt de sistema (`prompt: oficial`), porque é o que o avaliador manda.

## Fim da resposta

O Lumi tem dois sinais de fim: o tokenizer diz que é `<|im_end|>` (id 11), a config do modelo diz `</s>` (id 2). O regulamento fala só em "token de fim do texto (EOS)", então não sabemos qual o avaliador usa.

- O EXP-002 foi treinado só com `<|im_end|>`. Num avaliador que para em `</s>`, ele repete a resposta até o limite e o F1 cai de 0,29 para 0,09.
- Solução, desde o EXP-004: `train.fim: ["<|im_end|>", "</s>"]`. O modelo aprende a escrever os dois em sequência. Quem para no primeiro nunca vê o segundo, e os dois somem quando os tokens especiais são removidos.

## Velocidade

| Configuração (PyTorch puro, sem kernels) | s por passo de 8 | Exemplos/s | VRAM |
| --- | --- | --- | --- |
| `chunk_size` 256 (padrão do Lumi), lote 2×4 | 4,79 | 1,67 | 8,3 GB |
| **`chunk_size` 64, lote 2×4** | **2,89** | **2,77** | 8,2 GB |
| `chunk_size` 32, lote 2×4 | 2,99 | 2,68 | 8,2 GB |
| `chunk_size` 32, lote 8×1 | 3,28 | 2,44 | 9,5 GB |

- A Mamba processa o texto em blocos de `chunk_size` posições e completa o último bloco com vazio. Nossos exemplos têm ~100 tokens: com blocos de 256, mais da metade da conta é vazio.
- Bloco menor é a **mesma conta** em outra divisão. Conferido em 415 posições: o token escolhido é o mesmo em 99,3%, e o gradiente difere 2,7%, que é o arredondamento do bf16. `train.chunk_size: 64` só muda o treino; o modelo publicado mantém o valor original.
- Medir de novo: `scripts/train/velocidade.py`, que confere a equivalência antes de medir.
- Com os dados no formato da prova (mediana de 66 tokens), lote 8 sem gradient checkpointing usa 21,6 GB no PyTorch puro.

### Kernels da Mamba (desde o passo 1.650 do EXP-004, [ADR-0007](decisoes/0007-kernels-da-mamba.md))

| Configuração (`chunk_size` 64, mediana de 66 tokens) | s por passo de 8 | Exemplos/s | VRAM |
| --- | --- | --- | --- |
| PyTorch puro, lote 2×4, checkpointing | 2,16 (no EXP-004) | 3,7 | 8,3 GB |
| PyTorch puro, lote 8×1, checkpointing | 1,65 | 4,85 | 8,8 GB |
| Kernels, lote 8×1, checkpointing | 1,44 | 5,54 | 8,8 GB |
| **Kernels, lote 8×1, sem checkpointing, agrupado por tamanho** | **0,70 (no EXP-004)** | **11,5** | ~11 GB |

- Os kernels (`mamba-ssm` e `causal-conv1d`) vêm prontos do conda-forge para ARM e para o nosso PyTorch, no ambiente `lumi-k` (`scripts/vm/ambientes.sh`; `AMBIENTE=kernels` nos scripts da VM). Contra o PyTorch puro, o token escolhido é o mesmo em 99,4% a 99,7% das posições e o gradiente difere 4%.
- **Uma pergunta por linha.** Emendar duas perguntas na mesma linha daria mais 43%, mas a NemotronH do transformers 5.27 não isola os exemplos emendados: a perda de uma pergunta cai de 2,97 (sozinha) para 2,66 (depois de outra), e o token escolhido muda em 26% das posições. O modelo usaria a pergunta anterior como exemplo, coisa que a prova não dá. `train.linhas` fica em 1.
- `train.agrupar_por_tamanho: true` junta exemplos de tamanho parecido no mesmo lote, com menos preenchimento.

## Além do LoRA SFT (MVP 7.6)

Três técnicas do regulamento (itens 1.2 e 1.3), todas sobre o EXP-005 e julgadas no Kaggle ([ADR-0009](decisoes/0009-kaggle-decide.md)):

| Técnica | Código | Como funciona |
| --- | --- | --- |
| Reforço (GRPO) | `src/train/grpo.py` | 8 respostas sorteadas por pergunta; recompensa = Token F1; vantagem = recompensa − média do grupo; on-policy, sem KL. Treina o próprio adapter do EXP-005 |
| Destilação com o trecho | `src/train/destilar.py` | O EXP-005 com o trecho do documento (professor, congelado) ensina o EXP-005 só com a pergunta (aluno): KL nos tokens da resposta + 0,5 × CE |
| Blocos novos | `src/model/expandir.py`, `blocos_novos` no `sft.py` | 4 MLPs depois de 4 MLPs da base, cópia do anterior com o `down_proj` zerado (sem treino, responde igual ao base); treinados por inteiro em float32, o resto com LoRA |

- O sorteio usa `amostrar` (`src/infer/predict.py`): as G cópias do prompt têm o mesmo tamanho, então não há padding à esquerda, que a Mamba trata pior.
- A expansão é feita na carga (`carregar(..., expansao=[...])`), sem gravar outro checkpoint. O `expansao.json` na pasta do adapter faz o `predict` e o `src.eval.run` remontarem os 46 blocos.
- Na VM, qualquer um deles roda com `bash scripts/vm/py_vm.sh` (ambiente, vigia de memória e `TIMEOUT`).
- Pré-teste antes de gastar as horas: `scripts/eval/folga.py` mede a melhor de 8 sorteadas e a resposta com o trecho contra a gulosa.
- O `grpo.py` também parte de um adapter com blocos novos: os blocos ficam congelados e só o LoRA treina (EXP-014).

Resultado no Kaggle (o EXP-005 tinha 0,35237):

| Experimento | Técnica | GPU | Kaggle | Veredito |
| --- | --- | --- | --- | --- |
| [EXP-010](experimentos/EXP-010-grpo.md) | Reforço sobre o EXP-005 | 1 h 20 | **0,43175** | ganha; o melhor do MVP 7.6 |
| [EXP-011](experimentos/EXP-011-destilacao.md) | Destilação sobre o EXP-005 | ~2 h | 0,35303 | empate com o EXP-005; descartado |
| [EXP-012](experimentos/EXP-012-blocos-novos.md) | Blocos novos, receita do EXP-005 | ~6 h | 0,40667 | ganha do EXP-005; empate com o EXP-010 |
| [EXP-014](experimentos/EXP-014-grpo-blocos.md) | Reforço sobre o EXP-012 | 1 h 20 | 0,39329 | perde do EXP-010; descartado |
| — ([no registro do EXP-015](experimentos/EXP-015-reforco-esticado.md)) | Transplante sem treino: EXP-012 + (EXP-010 − EXP-005) | ~1 min | não enviado | CSV igual ao do EXP-012; descartado |
| [EXP-015](experimentos/EXP-015-reforco-esticado.md) | Reforço esticado sem treino: EXP-005 + 1,5 × (EXP-010 − EXP-005) | ~1 min | 0,39892 | perde do EXP-010; descartado |
| [EXP-016](experimentos/EXP-016-reforco-ouro.md) | Reforço 2.0 sobre o EXP-010: gabarito no grupo, 4.996 perguntas | 3 h 07 | 0,34798 | perde do EXP-010; descartado |

- O reforço ganha porque concentra a probabilidade numa resposta que o modelo já dá às vezes. A destilação ensina a forma da resposta do professor, não o fato que ele leu.
- Os blocos novos treinados por inteiro ajudam onde dobrar o LoRA não ajudou: na `val_prova`, o EXP-012 ganha do EXP-005 por +0,035.
- O reforço por cima dos blocos mudou só 6 de 40 respostas e não somou nada: o EXP-012 já parte de uma recompensa mais alta, e sobra menos espaço para o reforço.
- Somar adapters sem treinar (`src/model/somar.py`, soma exata dos LoRA, MVP 7.7) não rendeu: o delta do reforço é ~1,3% do LoRA do SFT e não vira nenhuma resposta do EXP-012; esticado 1,5 vez sobre o EXP-005, passa do ponto e perde ~1 pergunta do EXP-010.

## Configuração de partida

`configs/train/lora_bf16.yaml`, lida por `src/train/sft.py`. O prompt de treino é o mesmo da inferência (`infer_config` + `prompt`). A loss cobre só a resposta e o `<|im_end|>`: o prompt recebe rótulo -100. Para testar sem GPU existe o modelo mini (`src/model/mini.py`, um Llama aleatório criado na hora).

Valores de partida (resumo):

```yaml
model: ceia-br/lumi-4b
seed: 42
lora:
  r: 16
  alpha: 32
  dropout: 0.05
  target_modules: [q_proj, k_proj, v_proj, o_proj, in_proj, up_proj, down_proj]  # 05_carga.json, 16/12; sem out_proj: o peft 0.22 recusa no Mamba (20/12)
train:
  lr: 2.0e-4
  epochs: 2
  batch_size: 8          # efetivo, com gradient accumulation
  max_seq_len: 1024
  warmup_ratio: 0.03     # transformers 5: vai como float em warmup_steps
  scheduler: cosine
  gradient_checkpointing: true
  bf16: true
data:
  train: data/processed/qa_train.jsonl
  val: data/processed/qa_val.jsonl
```

`train.salvar_por_epoca: true` grava o adapter em `<output_dir>/epoca-N` no fim de cada época, para avaliar as épocas separadamente (os checkpoints de passo giram com `save_total_limit`). O EXP-002 (`configs/train/exp002_3ep.yaml`) usa isso com 3 épocas e `qa_train_menos_vistos`. `data.val: null` treina sem `eval_loss` (modelo final, `configs/train/exp003_final.yaml`, com `qa_tudo`). `scripts/train/sft_vm.sh` só aceita `LIMIT` com uma config `*_teste.yaml`, que tem `output_dir` próprio.

## O que os treinos já mostraram

| | EXP-001 | EXP-002 | EXP-004 |
| --- | --- | --- | --- |
| Pares × épocas | 4.226 × 2 | 3.803 × 3 | 12.261 × 4 (4.107 fatos, 3 redações) |
| Passos (lote efetivo 8) | 1.058 | 1.428 | 6.132 |
| Tempo na VM | 1 h 45 min | 2 h 20 min | 1 h 51 min |
| Segundos por passo, fora as avaliações | ~4,5 | 4,4 | 2,16 e, com os kernels, 0,70 |
| Token F1 na `qa_val` | 0,2408 | 0,2544 (3ª época) | — |
| Perfil oficial: `qa_val_prova` · vistos | — | 0,2455 · 0,2791 (3ª época) | 0,2954 · 0,3413 (4ª época) |

- No EXP-002, o F1 sobe até a 3ª época, a última.
- No EXP-004, a memória sobe até a 4ª época (0,50 · 0,78 · 0,92 · 0,97). Os vistos param de subir na 2ª, mas não pioram depois. Por isso o EXP-005 também treina 4 épocas.
- **LoRA r=32 empata com r=16** nos dados do EXP-005, com o mesmo tempo de treino e o dobro de parâmetros. Fica o r=16 ([EXP-008](experimentos/EXP-008-lora-r32.md)).
- **Não escolher a época pela loss de validação:** no EXP-002 ela tem o mínimo no passo 800 (1,718) e termina em 1,862, enquanto o F1 cresce. Avaliar o adapter de cada época com `src.eval.run`.

## Regras de uso da GPU

- Rodar primeiro com `--limit 50` para checar se o loss cai e se a saída faz sentido.
- Job com mais de ~15 min só depois de alguém do time aprovar a config.
- Logar em W&B ou num CSV em `outputs/<exp>/`.
- Salvar só o adaptador, não checkpoints intermediários completos.

## Problemas conhecidos

- `from_pretrained` (bf16 e 4-bit) morre no vigia de memória da VM na carga: usar `src/model/load.py`.
- Kernels Mamba sem build para aarch64/sm_121 no pip e sem gcc na VM: fallback PyTorch, ~4,4 s por passo de 8 exemplos.
- O Lumi não para sozinho sem `<|im_end|>` nos ids de parada (o `generation_config` só tem `</s>`).

## Defeito de carga do Lumi

O código que acompanha o Lumi (`modeling_nemotron_h.py`) sorteia de novo pesos que já vieram do arquivo, sem aviso, quando o Transformers 5.3.0, 5.5.0 ou 5.8.1 carrega com `trust_remote_code=True`. Nas 21 camadas Mamba, o `dt_bias` vira aleatório e o `out_proj` fica com 15,4% do valor. O `config.json` do Lumi declara justamente a 5.8.1.

- **Nosso treino não é afetado:** usamos a 5.27.1 com a classe nativa, e `src/model/load.py` confere os pesos por nome.
- **O modelo publicado seria**, se a organização usar uma dessas versões. Por isso `src/model/fundir.py` põe duas linhas em `_init_weights`: módulo já lido do arquivo não é reinicializado. O manifesto e o model card declaram a mudança.
- **Testado** com um modelo minúsculo de pesos aleatórios e o código do Lumi: com a guarda, carga certa na 4.57.6, 5.5.0, 5.8.1 e 5.27.1.
- **Efeito medido no Lumi inteiro (23/12, 6 min):** aplicando o mesmo estrago depois da carga, o EXP-004 cai de 0,971 para **0,000** em 60 perguntas da `memoria_prova`. Nenhuma resposta para sozinha e 47 saem vazias. Para repetir: `python scripts/eval/diag_carga.py defeito --config configs/eval_diag_carga.yaml --adapter <EXP-004, época 4> --limit 60`.
- **Falta** carregar o Lumi inteiro já corrigido na 5.8.1, com `trust_remote_code=True`, e conferir que responde igual. Entra na Etapa 7 A.
