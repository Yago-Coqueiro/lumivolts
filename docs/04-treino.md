# 04. Treino

## Ambiente

- GPU: VM do CEIA com NVIDIA GB10 (aarch64, memória unificada). Limite do contêiner ≈ 10 GB de RAM; se a memória da GPU conta nesse limite está **a confirmar pelo relatório** do kit de validação. Detalhes em [`infra/vm.md`](infra/vm.md); onde treinar está em aberto no [ADR-0002](decisoes/0002-ambiente-de-treino.md).
- Dependências críticas: `transformers`, `peft`, `trl`, `bitsandbytes`, `mamba-ssm`, `causal-conv1d` (o Lumi é híbrido Mamba + atenção; esses kernels exigem GPU NVIDIA).
- Versões fixas em `pyproject.toml` / `requirements.txt`.

## Método atual

- QLoRA (base em 4-bit, adaptador em bf16).
- SFT com loss **só na resposta** (o prompt é mascarado).
- Thinking desligado no chat template.

## Configuração de partida

`configs/train/qlora_base.yaml`

```yaml
model: ceia-br/lumi-4b
seed: 42
lora:
  r: 16
  alpha: 32
  dropout: 0.05
  target_modules: <a confirmar pelo reports/vm/03_lumi.json: camadas de atenção e projeções do Mamba>
train:
  lr: 2.0e-4
  epochs: 2
  batch_size: 8          # efetivo, com gradient accumulation
  max_seq_len: 1024
  warmup_ratio: 0.03
  scheduler: cosine
  gradient_checkpointing: true
  bf16: true
data:
  train: data/processed/qa_train.jsonl
  val: data/processed/qa_val.jsonl
```

## Regras de uso da GPU

- Rodar primeiro com `--limit 50` para checar se o loss cai e se a saída faz sentido.
- Job com mais de ~15 min só depois de alguém do time aprovar a config.
- Logar em W&B ou num CSV em `outputs/<exp>/`.
- Salvar só o adaptador, não checkpoints intermediários completos.

## Problemas conhecidos

<anotar aqui: erros de kernel, OOM, incompatibilidades de versão e como resolveu>
