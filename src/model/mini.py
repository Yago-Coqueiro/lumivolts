"""Modelo mini para testes em CPU: Llama aleatório e minúsculo, tokenizer ChatML treinado na hora, sem download.

Serve para rodar `src.eval.run` e `src.train.sft` de ponta a ponta no Mac, sem GPU e sem o Lumi. Os pesos não
sabem nada: o teste confere o encanamento (template, carga por pread, parada, LoRA, máscara da loss), não a nota.

Uso:
  python -m src.model.mini --out outputs/mini
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

log = logging.getLogger("mini")

ESPECIAIS = ["<unk>", "<s>", "</s>", "<pad>", "<|im_start|>", "<|im_end|>"]
# ChatML como o do Lumi: aceita enable_thinking e ignora (o mini nunca pensa).
TEMPLATE = (
    "{% for m in messages %}<|im_start|>{{ m['role'] }}\n{{ m['content'] }}<|im_end|>\n{% endfor %}"
    "{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}"
)
TEXTO = [
    "Segundo o Despacho nº 3673/2026, qual é a tarifa TUSD para o Subgrupo B1? 460,32",
    "Segundo a ND 5.2, qual é a tensão secundária? 127/220 V",
    "A Resolução Normativa nº 1169/2026 entra em vigor na data de sua publicação.",
    "Qual é o prazo para protocolar o recurso? 10 (dez) dias",
    "ANEEL CEMIG distribuição energia elétrica consumidor potência kW kWh",
]


def criar_tokenizer(destino: Path) -> int:
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers
    from transformers import PreTrainedTokenizerFast

    tk = Tokenizer(models.BPE(unk_token="<unk>"))
    tk.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tk.decoder = decoders.ByteLevel()
    tk.train_from_iterator(
        TEXTO * 4,
        trainers.BpeTrainer(
            vocab_size=400,
            special_tokens=ESPECIAIS,
            initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        ),
    )
    fast = PreTrainedTokenizerFast(
        tokenizer_object=tk,
        unk_token="<unk>",
        bos_token="<s>",
        eos_token="</s>",
        pad_token="<pad>",
        additional_special_tokens=["<|im_start|>", "<|im_end|>"],
    )
    fast.chat_template = TEMPLATE
    fast.save_pretrained(destino)
    return len(fast)


def criar(destino: Path, seed: int = 42) -> Path:
    """Grava config.json, model.safetensors (um arquivo só) e o tokenizer em `destino`."""
    import torch
    from transformers import GenerationConfig, LlamaConfig, LlamaForCausalLM

    destino.mkdir(parents=True, exist_ok=True)
    vocab = criar_tokenizer(destino)
    torch.manual_seed(seed)
    cfg = LlamaConfig(
        vocab_size=vocab,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=2,
        max_position_embeddings=512,
        bos_token_id=1,
        eos_token_id=2,
        pad_token_id=3,
        tie_word_embeddings=False,
    )
    model = LlamaForCausalLM(cfg).to(torch.bfloat16)
    model.save_pretrained(destino, safe_serialization=True)
    GenerationConfig(bos_token_id=1, eos_token_id=2, pad_token_id=3).save_pretrained(
        destino
    )
    log.info(
        "modelo mini em %s (vocab %d, %d parâmetros)",
        destino,
        vocab,
        model.num_parameters(),
    )
    return destino


def criar_nemotron(destino: Path, padrao: str = "M-M*-M-", seed: int = 42) -> Path:
    """Como `criar`, mas com a arquitetura do Lumi (NemotronH: Mamba, MLP e atenção pelo padrão). Para os testes de
    blocos novos (src/model/expandir.py), que dependem dos nomes das camadas do Lumi."""
    import torch
    from transformers import GenerationConfig, NemotronHConfig, NemotronHForCausalLM

    destino.mkdir(parents=True, exist_ok=True)
    vocab = criar_tokenizer(destino)
    torch.manual_seed(seed)
    cfg = NemotronHConfig(vocab_size=vocab, hidden_size=32, intermediate_size=64, num_attention_heads=4,
                          num_key_value_heads=2, head_dim=8, mamba_num_heads=4, mamba_head_dim=16, n_groups=2,
                          ssm_state_size=8, conv_kernel=4, expand=2, chunk_size=8, hybrid_override_pattern=padrao,
                          bos_token_id=1, eos_token_id=2, pad_token_id=3, tie_word_embeddings=False)
    model = NemotronHForCausalLM(cfg).to(torch.bfloat16)
    with torch.no_grad():  # pesos aleatórios de verdade: o init zera alguns, e o teste de identidade não provaria nada
        for p in model.parameters():
            p.normal_(0, 0.2)
    model.save_pretrained(destino, safe_serialization=True)
    GenerationConfig(bos_token_id=1, eos_token_id=2, pad_token_id=3).save_pretrained(destino)
    return destino


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="[%(asctime)s] %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--out", default="outputs/mini")
    criar(Path(p.parse_args(argv).out))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
