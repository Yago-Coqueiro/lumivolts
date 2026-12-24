# ADR-0007: treino com os kernels da Mamba, lote 8 sem checkpointing e uma pergunta por linha

- **Data:** 2026-12-21
- **Status:** aceita (medição e decisão do Yago com o Claude; complementa o ADR-0002)

## Contexto

O ADR-0002 deixou o treino na VM em PyTorch puro, porque no MVP 1.5 os kernels da Mamba (`mamba-ssm` e `causal-conv1d`) não instalaram por pip nem compilando. Sem eles, a NemotronH faz a parte Mamba com operações comuns do PyTorch. O `chunk_size` 64 já tinha dado 1,66× (`04-treino.md`), mas o plano precisa de mais repetições por fato e de mais dados, e cada hora de GPU conta.

O conda-forge tem os dois pacotes prontos para ARM (a GB10 da VM) e para o PyTorch 2.14.1. `scripts/vm/ambientes.sh` recria o ambiente `lumi-k` pacote a pacote, com URL e md5, e `AMBIENTE=kernels` faz os scripts da VM usarem esse Python.

Medido por `scripts/train/velocidade.py` com os dados do EXP-004 (mediana de 66 tokens), que confere a equivalência antes de medir:

| Caminho e lote | Exemplos/s | VRAM | Igual ao PyTorch puro? |
| --- | --- | --- | --- |
| PyTorch puro, 2×4, checkpointing (como o EXP-004 começou) | 3,3 | 8,3 GB | referência |
| PyTorch puro, 8×1, sem checkpointing (2 perguntas por linha) | 6,1 | 21,6 GB | sim |
| Kernels, 8×1, checkpointing | 5,5 | 8,8 GB | token escolhido igual em 99,4% a 99,7% das posições; gradiente 4% diferente |
| Kernels, 8×1, sem checkpointing (2 perguntas por linha) | 10,9 | 11,2 GB | idem |

Juntar duas perguntas numa linha (`train.linhas`) daria mais 43%. Mas a NemotronH do transformers 5.27 não aceita `seq_idx`, então a pergunta de trás enxerga a da frente. Em 16 exemplos, a perda caiu de 2,97 (sozinha) para 2,66 (emendada), e o token escolhido mudou em 26% das posições.

## Opções consideradas

1. **Continuar em PyTorch puro, lote 2×4.** A favor: nada muda. Contra: 3 vezes mais lento; os EXP-005 a 008 não cabem no prazo com as repetições que a literatura pede.
2. **PyTorch puro, lote 8 sem checkpointing.** A favor: sem ambiente novo. Contra: 21,6 GB de VRAM, perto do limite da nossa fatia da GPU, e só metade do ganho.
3. **Kernels, lote 8×1 sem checkpointing, uma pergunta por linha.** A favor: 3,1× no treino real, com 11 GB. Contra: um segundo ambiente para manter, e pequenas diferenças numéricas.
4. **Opção 3 emendando perguntas.** A favor: mais 43%. Contra: o modelo treinaria vendo outra pergunta e resposta antes, como exemplo, o que a prova não dá.

## Decisão

Opção 3. O EXP-004 trocou para ela no checkpoint do passo 1.650, com o mesmo lote efetivo (8) e o mesmo agendamento da taxa de aprendizado. Foi de 2,16 para 0,70 s por passo: os 4.482 passos que faltavam levaram 52 min (`train.json`: 3.118,5 s, com as avaliações e os checkpoints).

## Consequências

- `configs/train/exp004_prova.yaml` e os próximos: `batch_size: 8`, `grad_accum: 1`, `gradient_checkpointing: false`, `agrupar_por_tamanho: true`, rodados com `AMBIENTE=kernels`. O `train.json` de cada treino grava as versões e se os kernels estavam ativos.
- A avaliação local continua no PyTorch puro (`val_vm.sh` sem `AMBIENTE`), que é o caminho de quem roda o modelo sem os kernels instalados.
- `train.linhas` existe, mas fica em 1. Se uma versão do transformers passar a aceitar `seq_idx` na NemotronH, vale medir de novo com `velocidade.py`, que tem o teste de isolamento.
