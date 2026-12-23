---
language:
- pt
base_model: {base}
base_model_relation: finetune
pipeline_tag: text-generation
license: other
license_name: mesma-do-modelo-base
license_link: https://huggingface.co/{base}
tags:
- setor-eletrico
- perguntas-e-respostas
- lora
---

# {nome}

Lumi-4B ajustado para responder, em português e sem consultar nada, perguntas sobre documentos do setor elétrico: atos da ANEEL e normas da CEMIG. Feito para a competição de fine-tuning do grupo de NLP do CEIA/UFG.

As respostas são curtas: um prazo, um valor, um nome, uma definição.

## Como usar

```bash
pip install torch=={torch} transformers=={transformers} accelerate==1.16.0
```

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

repo = "{repo}"
tok = AutoTokenizer.from_pretrained(repo)
model = AutoModelForCausalLM.from_pretrained(repo, dtype=torch.bfloat16, device_map="auto").eval()

pergunta = "Qual é o objetivo da ND-5.31 da Cemig?"
x = tok.apply_chat_template([{"role": "user", "content": pergunta}], add_generation_prompt=True, enable_thinking=False,
                            return_tensors="pt", return_dict=True).to(model.device)
saida = model.generate(**x, max_new_tokens=2048, do_sample=False)
print(tok.decode(saida[0, x["input_ids"].shape[1]:], skip_special_tokens=True).strip())
```

É a inferência oficial da competição: só a pergunta, sem instrução extra, thinking desligado, BF16 e a resposta mais provável em cada passo. Para prender a versão, passe `revision="<sha do commit>"` nas duas chamadas.

## Como foi treinado

| | |
| --- | --- |
| Modelo base | [`{base}`](https://huggingface.co/{base}), revisão `{revisao}` |
| Método | LoRA (r = {r}, alpha = {alpha}) em BF16 nas camadas de atenção, Mamba e MLP; a perda conta só na resposta |
| Dados | {dados} |
| Peso final | LoRA somado aos pesos: este repositório tem o modelo completo |
| Código | [`{codigo}`](https://github.com/{codigo}/tree/{commit}), commit `{commit}` |

## Modelos professores

O regulamento permite modelos professores no preparo dos dados, desde que declarados. Os modelos abaixo só escreveram e conferiram perguntas e respostas a partir dos documentos da competição. Nenhum deles participa da inferência, que é só deste modelo.

{professores}

## Arquitetura

Nenhuma mudança de arquitetura: os {blocos} blocos do Lumi estão aqui, com o mesmo tokenizer, vocabulário e template de conversa. {iguais} tensores são idênticos aos originais byte a byte e {ajustados} foram ajustados. Detalhes em `manifesto_arquitetura.json`.

O `modeling_nemotron_h.py` é o do Lumi com duas linhas a mais em `_init_weights`. Sem elas, versões como a 5.3.0, a 5.5.0 e a 5.8.1 do transformers, com `trust_remote_code=True`, sorteiam de novo parte dos pesos da Mamba ao carregar, sem avisar.

## Resultados

Token F1 médio por pergunta, na inferência oficial. As perguntas de validação não estão no treino.

{resultados}

## Limites

- Responde de memória e pode errar com confiança, principalmente números, datas e nomes de documentos fora do que foi treinado. Confira sempre no documento original.
- Cobre os documentos da ANEEL e da CEMIG entregues na competição. Normas posteriores ou de outras distribuidoras não estão aqui.
- As respostas curtas são de propósito. Para conversa geral, use o Lumi original.

## Licença

Os pesos derivam do Lumi-4B, que deriva do Nemotron 3 Nano 4B da NVIDIA, e seguem a licença deles. Os dados de treino foram gerados a partir dos documentos da competição pelos modelos professores listados acima, todos Apache-2.0.
