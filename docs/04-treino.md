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

| | EXP-001 | EXP-002 |
| --- | --- | --- |
| Pares × épocas | 4.226 × 2 | 3.803 × 3 |
| Passos (lote efetivo 8) | 1.058 | 1.428 |
| Tempo na VM | 1 h 45 min | 2 h 20 min |
| Segundos por passo, fora as avaliações | ~4,5 | 4,4 |
| Token F1 na `qa_val` | 0,2408 | 0,2544 (3ª época) |

- O F1 sobe até a 3ª época; o melhor número de épocas ainda não apareceu.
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
