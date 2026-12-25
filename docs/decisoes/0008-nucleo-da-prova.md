# ADR-0008: reforçar e medir o núcleo da prova

- **Data:** 2026-12-22
- **Status:** substituída pelo [ADR-0010](0010-segunda-passada-p1.md) (25/12): segunda passada na prioridade 1 inteira, sem a `val_prova` v2.

## Contexto

A nota é cobertura × memória ([`03-avaliacao.md`](../03-avaliacao.md)). A prioridade 1 ataca a cobertura. A memória ainda não está resolvida: o 0,966 do EXP-004 cai para 0,69 quando a pergunta vem com outras palavras ([medição](../03-avaliacao.md#memória-com-outras-palavras)). Por isso o núcleo vem **depois** da memória, a não ser que o EXP-005 mostre que ela já basta. Dentro da prioridade 1, porém, a prova pública se concentra em poucos lugares. Contagem feita só pelos enunciados do `test.csv`:

| Perguntas públicas | O que citam |
| --- | --- |
| 19 das 20 da ANEEL | 4 resoluções normativas (10 perguntas), 2 homologatórias (5) e 4 consultas públicas (4). A outra é de uma resolução autorizativa |
| 15 das 20 da CEMIG | 4 normas (ND-3.3, 5.30, 5.31 e 5.35), quase sempre pedindo escopo, definição, responsável ou remissão, e não valor de tabela |
| 5 das 20 da CEMIG | manual do APR Web (4) e plano de ocupação (1) |

Dois problemas:

1. **O gerador passa uma vez por esses trechos, como por qualquer outro.** Os 11 atos dos três tipos são 11 dos 137 da ANEEL na prioridade 1. As seções de abertura e definição são 137 dos 2.908 trechos das normas.
2. **A `val_prova` quase não mede esse núcleo.** Nos 40 pares publicados em `docs/val_prova/`, nenhum é de resolução normativa, homologatória, consulta pública ou ND-5.3x. É essa validação que decide os experimentos.

O limite desta leitura: são 40 perguntas. As 548 privadas não cabem em 17 documentos, então o núcleo é um reforço, e a cobertura ampla continua.

## Opções consideradas

1. **Não mudar nada.** A favor: a prioridade 1 já passa por esses trechos. Contra: a validação não diz se o modelo aprendeu o que a prova mais pergunta.
2. **Treinar só o núcleo.** A favor: é barato. Contra: aposta a nota privada numa amostra de 40 perguntas.
3. **Segunda passada no núcleo e validação maior, mantendo o resto.** A favor: ~1 h 40 min de GPU, sem mexer no que está rodando. Contra: mais uma etapa na fila, e a `val_prova` ganha uma versão 2.

## Decisão

Proposta: opção 3.

- **Conjunto `nucleo`** (Gemma, treino): 257 alvos. São os 11 atos, os 2 anexos técnicos da REN nº 1.169, as seções de escopo, definição e responsabilidade das normas e a visão geral de cada documento. O prompt mostra os fatos já aprovados naquele trecho e pede só os que faltam.
- **Títulos de tabela** das resoluções homologatórias como pares por construção: 21 fatos, sem modelo. A prova cita tabela pelo número ("Tabela 7 da Resolução Homologatória ANEEL nº 3.612/2026").
- **`val_prova` v2**: as 154 perguntas da v1, byte a byte, mais até 200 do núcleo escritas pelo Qwen. A margem de erro cai de ~±0,045 para ~±0,03. Pergunta quase igual a uma do `test.csv`, da v1 ou dos treinos do EXP-004 e do EXP-005 não entra.
- **Duas médias**, em `src/data/cobertura.py`: a ampla, em que cada pergunta vale igual, e a que dá a cada tipo de documento o peso que ele tem nas 40 públicas. O mesmo script diz se cada erro foi de cobertura, de memória ou troca com um documento parecido.

## Consequências

- O **EXP-005 não muda**: dados, config e pares por construção continuam os mesmos. O núcleo entra num experimento próprio (`configs/montar/nucleo.yaml`), para as causas não se misturarem, e só quando o EXP-005 mostrar F1 ≥ 0,85 nas perguntas cobertas ([`plano.md`](../plano.md), Etapa 7.5 B).
- Na fila da VM, só **depois** de `p1-aneel` e `p1-cemig` terminarem, porque o prompt depende dos fatos deles. Sem esses arquivos, o script para com erro:

```text
nucleo     | CONJUNTO=nucleo GERADOR=gemma TIMEOUT=7200 bash scripts/qa/fatos_vm.sh
val-nucleo | CONJUNTO=val-nucleo GERADOR=qwen TIMEOUT=7200 bash scripts/qa/fatos_vm.sh
```

- Portão antes de treinar: 50 fatos do `nucleo` conferidos por uma pessoa, com ≥ 85% corretos.
- O corte por seção não é exato. Em 20 trechos de normas sorteados, 4 não eram de abertura nem de definição (tabelas de engastamento sob o título "INTRODUÇÃO", porque a extração perdeu os títulos seguintes, e um desenho). Eles rendem fatos válidos, só que fora do foco.
- Os limites de `configs/cobertura.yaml` ainda não foram calibrados com os fatos reais, que estão na VM. Na primeira rodada, conferir ~30 linhas à mão.
- Tempo estimado com os ~14 s por alvo da prioridade 1: ~60 min para o `nucleo` e ~40 min para o `val-nucleo`.
