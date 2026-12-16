# ADR-0002: Ambiente de treino

- **Data:** 2026-12-15
- **Status:** proposta

## Contexto

O [ADR-0001](0001-qlora-sft-respostas-curtas.md) propôs QLoRA sem saber em que máquina o treino roda. A VM do CEIA ([`docs/infra/vm.md`](../infra/vm.md)) tem uma NVIDIA GB10 com memória unificada, mas o contêiner tem `memory.max` ≈ 10 GB e não sabemos se a memória alocada na GPU conta nesse limite. A máquina é aarch64, sem nvcc, e não sabemos se há build do PyTorch, do bitsandbytes e dos kernels Mamba para ela (compute capability 12.1). O kit de validação do MVP 1.5 mede isso.

## Opções consideradas

1. **QLoRA na VM:** a favor: pesos em 4-bit ocupam cerca de 1/4 do bf16, o que pode caber num limite de ~10 GB; mantém o ADR-0001. Contra: depende de o bitsandbytes ter build para aarch64 + sm_121; cada passo fica mais lento por causa da dequantização; pequena perda possível de qualidade.
   - Escolhida se: o 4-bit gera (`4bit.status: ok`) e cabe com 3 GB de margem, e o bf16 deu "não" conclusivo (falhou de forma conclusiva, foi pulado pela regra de memória com `conta_no_cgroup: true`, ou gera mas não cabe com 4 GB de margem).
2. **LoRA bf16 na VM:** a favor: sem bitsandbytes, sem perda por quantização, menos peças para quebrar. Contra: 4B parâmetros × 2 bytes ≈ 8 GB só de pesos, mais ativações e estados do otimizador; só é viável se a memória da GPU não contar no cgroup.
   - Escolhida se: o bf16 gera (`bf16.status: ok`) e cabe com 4 GB de margem. Com a GPU no cgroup, isso é viável só se sobrar memória até o vigia; com a GPU fora dele, quase sempre.
3. **Treinar fora da VM** (onde, em aberto: Kaggle, Colab ou outra máquina do time): a favor: não depende das limitações da VM; em x86 + CUDA é mais provável haver wheels prontas de bitsandbytes e dos kernels Mamba. Contra: cotas e sessões limitadas (Kaggle, Colab), dados e adaptadores precisam ser transferidos, e o ambiente teria de ser validado de novo.
   - Escolhida se: algum torch instalou e todos reprovaram no teste de aceite por motivo do build (`conclusivo: true`); ou as duas precisões do Lumi deram "não" conclusivo; ou nenhuma cabe com a margem de treino. Aviso de arquitetura com o cálculo certo (`status: parcial`) não basta.

A regra aplicada no relatório é a de `decidir_veredito()` em `scripts/vm/make_report.py`, descrita na seção "Veredito" de `scripts/vm/CONTRATOS.md`. "Cabe" é:
- com a GPU no cgroup (`conta_no_cgroup: true`): `pico_cuda_gb + margem ≤ gb_utilizaveis` (estimado até 85% do `memory.max`, onde o vigia mata) e `pico_cgroup_gb + margem ≤ 0,85 × memory.max`;
- com a GPU fora do cgroup: `pico_cgroup_gb + 1,5 GB ≤ 0,85 × memory.max` (a RAM do processo continua contando).

A margem de treino é de 3 GB no QLoRA e 4 GB no LoRA bf16, e o LoRA bf16 vence quando os dois cabem. Qualquer evidência que falte ou seja passageira (o `02` sem resposta, falha por GPU ocupada, pip ou timeout) dá **inconclusivo**, com as etapas a refazer, e nunca vira "treinar fora".

Desempate: se `04_kernels.json` der `resultado: fallback` e a época estimada com a velocidade em PyTorch puro passar do tempo de GPU que o time tem, isso pesa a favor da opção 3, mesmo com a opção 1 ou 2 viável. A memória extra do treino (ativações, gradientes do adaptador) não é medida pelo kit; fica para o primeiro treino com `--limit`.

## Decisão

Pendente do relatório do kit de validação (MVP 1.5, Etapa D).

## Consequências

Quando aceita (Etapa E):

- `docs/04-treino.md`: seção "Ambiente" com os números medidos; "Método atual" com o método escolhido; dependências (bitsandbytes sai se for LoRA bf16); `target_modules` vindos do `03_lumi.json`; resultado dos kernels em "Problemas conhecidos".
- `configs/train/qlora_base.yaml`: QLoRA ganha o bloco de quantização 4-bit; LoRA bf16 vira uma config sem quantização (nome a definir); em ambos, `target_modules`, `batch_size` e `max_seq_len` ajustados à memória medida.
- Se a opção 2 for escolhida, o ADR-0001 passa a "substituída por ADR-0002" na parte do método.
- Se a opção 3 for escolhida, o ambiente externo ganha um doc em `docs/infra/` e é validado antes do primeiro treino (MVP 5).
