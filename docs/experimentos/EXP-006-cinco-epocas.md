# EXP-006: o EXP-002 com 5 épocas

- **Data:** 2026-12-22
- **Autor:** Felipe Sene (orquestrado pelo Claude Code)
- **Status:** concluído

Nome: este experimento rodou na VM como "EXP-004" (config `exp004_5ep.yaml`, pasta `outputs/exp-004` em `~/nlp-desafio`). Os números 004 e 005 já eram do Yago (`origin/mvp-6-formato-da-prova`, pasta `~/lumi-yago`), e o README proíbe reaproveitar número; por isso o registro é EXP-006. Os arquivos na VM ficaram com o nome antigo.

## Hipótese

No EXP-002 a `qa_val` ainda subia da 2ª para a 3ª época (0,2405 → 0,2544). Com mais épocas o modelo deve guardar mais fatos, e a `qa_val_vistos` mede isso; a `qa_val` avisa se ele passa a decorar e piora no geral.

## O que mudou em relação ao melhor anterior (EXP-002)

- 5 épocas em vez de 3. O cosseno da taxa de aprendizado se estende pelas 5, então a época 3 daqui não é a época 3 do EXP-002: compara-se a melhor época de cada um.
- O resto igual: `qa_train_menos_vistos` (3.803 pares), LoRA bf16 r=16, α=32, lr 2e-4, lote efetivo 8, prompt "curto", greedy, `max_new_tokens` 64, adapter por época.

## Como reproduzir

- Commit: `0519544` (config); código igual ao do EXP-002
- Config: `configs/train/exp004_5ep.yaml` (sha `3dab4350`)
- Dados: `qa_train_menos_vistos` (sha `166f8bc3`), `qa_val` v1 (sha `d2100756`), `qa_val_vistos` (sha `6de17d29`)
- Comando (na VM, `reports/train/fila_exp004.sh`):

```bash
CONFIG=configs/train/exp004_5ep.yaml bash scripts/train/sft_vm.sh
for E in 3 4 5; do
  ADAPTER=outputs/exp-004/epoca-$E bash scripts/eval/val_vm.sh
  ADAPTER=outputs/exp-004/epoca-$E VAL=data/processed/qa_val_vistos.jsonl bash scripts/eval/val_vm.sh
done
```

- Pesos (fora do git): `outputs/exp-004/epoca-{1..5}` em `~/nlp-desafio` na VM; sha256 do `adapter_model.safetensors`: `0e060ed03b316aef` (época 1), `26ba90b6a665e399` (2), `533ed2ec6cfa5c2b` (3), `8af106de8b8c2ac1` (4), `d8035120796d175c` (5).

## Resultado

Token F1 por época (prompt "curto"; F1 = 0 é o número de respostas sem nenhuma palavra certa):

| Adapter | `qa_val` (469, docs não vistos) | ANEEL · CEMIG | F1 = 0 | `qa_val_vistos` (423, docs vistos) | ANEEL · CEMIG | F1 = 0 |
| --- | --- | --- | --- | --- | --- | --- |
| EXP-002 época 3 (referência) | 0,2544 | 0,318 · 0,231 | 166 | 0,2885 | 0,356 · 0,228 | 159 |
| Época 3 de 5 | 0,2651 | 0,333 · 0,240 | 151 | 0,2968 | 0,347 · 0,252 | 153 |
| **Época 4 de 5** | **0,2947** | 0,347 · 0,276 | 147 | 0,3029 | 0,358 · 0,254 | 162 |
| Época 5 de 5 | 0,2856 | 0,343 · 0,265 | 154 | **0,3076** | 0,355 · 0,265 | 163 |

Diferença para o EXP-002 época 3, por bootstrap pareado (10.000 sorteios, seed 42; "ganha" quando o intervalo de 95% inteiro fica acima de zero):

| Comparação | `qa_val` | `qa_val_vistos` |
| --- | --- | --- |
| Época 3 − EXP-002 | +0,011 [−0,009, +0,031] empate | +0,008 [−0,010, +0,027] empate |
| **Época 4 − EXP-002** | **+0,040 [+0,019, +0,062] ganha** | +0,014 [−0,004, +0,034] empate |
| Época 5 − EXP-002 | +0,031 [+0,011, +0,052] ganha | +0,019 [−0,001, +0,040] empate |

| Métrica (época 4) | EXP-002 época 3 | EXP-006 época 4 |
| --- | --- | --- |
| Token F1 `qa_val` | 0,2544 | **0,2947** |
| Precisão `qa_val` | 0,2732 | 0,3055 |
| Revocação `qa_val` | 0,2664 | 0,3098 |
| Tamanho médio da resposta (tokens) | 6,0 | 6,2 |
| Tempo de GPU (treino) | 2 h 21 min (1.428 passos) | 5 h 12 min (2.380 passos), com a GPU dividida com o gerador do Yago |
| Kaggle público | não enviado | não enviado |

Loss de validação (a `eval_loss` do treino, na `qa_val`): mínima de 1,72 no passo 900 (época 1,9), depois sobe até 2,36 no fim, enquanto o Token F1 sobe até a época 4.

## Análise

- **Na `qa_val` a curva sobe até a 4ª época e cai na 5ª.** A época 4 ganha do EXP-002 por +0,040, com o intervalo inteiro acima de zero; a 5ª ainda ganha, mas devolve 0,009. Na `qa_val_vistos` a 5ª fica um pouco acima (0,3076 contra 0,3029), mas nenhuma época sai do empate com o EXP-002. A escolhida é a 4ª, pela régua dos documentos não vistos.
- **O ganho é quase todo nos documentos não vistos**, e mais na CEMIG (0,231 → 0,276). Na `qa_val_vistos` a diferença fica dentro do ruído (+0,014 na 4ª, +0,019 na 5ª). Mais épocas parecem ensinar o jeito de responder (precisão e revocação sobem juntas, o tamanho fica em ~6 tokens) mais do que guardar o fato do documento.
- **A `eval_loss` não serve para escolher a época.** Ela piora a partir da 2ª época enquanto o Token F1 melhora até a 4ª: a perda mede a resposta inteira token a token e pune excesso de confiança, e a métrica só olha a resposta curta greedy. A escolha continua pelo Token F1 por época.
- **Isso interessa ao EXP-004 do Yago.** Lá, formato da prova e 4 épocas mudaram juntos, e o ganho nos novos foi +0,050 no perfil oficial. Aqui só as épocas, com o mesmo formato do EXP-002, deram +0,040 no perfil "curto". As réguas são diferentes, então os números não se somam nem se subtraem; para separar os dois efeitos, falta medir a época 4 deste EXP-006 no perfil oficial do Yago (`qa_val_prova` e `qa_val_vistos_prova`, ~10 min de GPU cada).
- **Acrescentado ao juntar as duas linhas (23/12),** com `src/eval/comparar.py`, que sorteia documentos em vez de perguntas:
  - A 5ª época empata com a 4ª: −0,009 [−0,020, +0,011] nos novos e +0,005 [−0,009, +0,019] nos vistos. Quatro épocas bastam.
  - O EXP-004 (formato da prova, perfil oficial) empata com a 4ª época daqui nos novos (+0,001 [−0,021, +0,018]) e **ganha** nos vistos (+0,038 [+0,016, +0,065]). A comparação mistura formato e perfil, então não isola a causa.

## Próximo passo

- Medir a época 4 no perfil oficial (`configs/eval_oficial.yaml` do Yago), para saber quanto do ganho do EXP-004 dele vem só das épocas.
- O modelo final (EXP-003) usou 3 épocas; uma versão com 4 épocas sobre `qa_tudo` é candidata para o MVP 8.
