# ADR-0001: QLoRA com SFT em respostas curtas

- **Data:** 2026-12-13
- **Status:** substituída por ADR-0002 na parte do método (QLoRA → LoRA bf16); o resto (SFT, respostas curtas) segue proposta

## Contexto

A métrica é Token F1: cada token a mais na resposta reduz a precisão. A GPU é limitada e o modelo base (4B, híbrido Mamba + atenção) é obrigatório.

## Opções consideradas

1. **Fine-tuning completo:** mais capacidade, mas caro em memória e arriscado com GPU limitada.
2. **LoRA em bf16:** simples e estável, usa mais memória que QLoRA.
3. **QLoRA (4-bit) com SFT:** cabe em GPUs menores e permite iterar rápido; pequena perda possível de qualidade.

## Decisão

Começar com QLoRA + SFT, loss só na resposta, treinando com respostas curtas no estilo do gabarito. Reavaliar LoRA em bf16 se sobrar GPU e a validação indicar ganho.

## Consequências

- O foco do time vai para a qualidade e o estilo dos pares P&R.
- O adaptador é pequeno e fácil de publicar no Hugging Face.
