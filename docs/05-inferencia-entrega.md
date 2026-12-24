# 05. Inferência e entrega

## Inferência

- **Perfil oficial** (`configs/infer_oficial.yaml`): só a pergunta, até 2.048 tokens, greedy, thinking desligado. É o que a organização roda ([`00-competicao.md`](00-competicao.md#inferência-oficial)), e é com ele que o modelo é treinado desde o EXP-004.
- `configs/infer.yaml` guarda o prompt "responda curto" dos EXP-000 a EXP-003, para reproduzir aqueles números.
- Script: `src/infer/predict.py`; com `--adapter outputs/<exp>` carrega o LoRA por cima do Lumi e grava `submissions/<exp>_<prompt>.csv`, validado antes de enviar (todos os IDs, sem duplicados, sem respostas vazias).
- Retomada: o parcial tem uma assinatura ao lado (sha do adapter, prompt, `max_new_tokens`, revisão, parada). O predict recusa retomar respostas de outra rodada, para o CSV enviado ser sempre do adapter avaliado.
- **Sem pós-processamento.** Na avaliação oficial só valem os tokens que o modelo gera: o que precisar de conserto tem de ser aprendido no treino.

## Publicação no Hugging Face (MVP 7)

O regulamento pede o **modelo completo**, com o LoRA somado aos pesos. Publicar só o adaptador não vale.

1. Somar o LoRA ao Lumi em BF16 e salvar em safetensors.
2. Manter tokenizer, vocabulário e template de chat iguais aos oficiais.
3. Conferir que o modelo somado e o adaptador dão a mesma resposta.
4. Gerar o manifesto de arquitetura: 42 de 42 blocos, nenhum mudado.
5. Publicar com model card: base e revisão, dados, método, como carregar.
6. Baixar num ambiente limpo, seguindo só o model card, e rodar o teste oficial de compatibilidade.

O token do Hugging Face fica só no `.env`, com escrita apenas no repositório do modelo.

## Checklist de entrega

- [ ] Modelo público no HF carrega com o exemplo do model card, sem login.
- [ ] Teste oficial de compatibilidade aprovado.
- [ ] Manifesto de arquitetura publicado.
- [ ] Repositório público com README de reprodução, testado num ambiente limpo.
- [ ] Dados de treino e validação com link versionado.
- [ ] Versões das dependências fixas.
- [ ] Licenças de dados e modelos geradores em `docs/02-dados.md`.
- [ ] Formulário enviado, com os SHAs completos do GitHub e do Hugging Face.
