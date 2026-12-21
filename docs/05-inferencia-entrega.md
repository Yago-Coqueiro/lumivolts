# 05. Inferência e entrega

## Inferência

- Script: `src/infer/predict.py`; com `--adapter outputs/<exp>` carrega o LoRA por cima do Lumi e grava `submissions/<exp>_<prompt>.csv`.
- Retomada: o parcial tem uma assinatura ao lado (sha do adapter, prompt, `max_new_tokens`, revisão, parada); o predict recusa retomar respostas de outra rodada, para o CSV enviado ser sempre do adapter avaliado.
- Geração: greedy, thinking desligado, `max_new_tokens` da config.
- Mesmo prompt do treino (`src/infer/prompts.py`).
- Pós-processamento: <listar, ex.: remover frases de abertura, espaços extras>
- Saída: `submissions/<exp>.csv` validado antes de enviar (todos os IDs, sem duplicados, sem respostas vazias).

## Publicação no Hugging Face

- Repositório: <org>/<nome-do-modelo>, **público**.
- Conteúdo: <adaptador LoRA | modelo mesclado> + model card com como carregar e o prompt usado.
- Token do HF só no `.env`, nunca no código.

## Checklist de entrega

- [ ] Modelo público no HF carrega com o exemplo do model card.
- [ ] Repositório GitHub público com README de reprodução.
- [ ] Inferência testada do zero num ambiente limpo (Colab ou máquina nova), seguindo só o README.
- [ ] Versões das dependências fixas.
- [ ] Licenças de dados externos listadas em `docs/02-dados.md`.
- [ ] Links do HF e do GitHub enviados à organização.
- [ ] As 2 submissões finais escolhidas no Kaggle.
