"""Write an EAGLE-3 draft model the way vLLM loads it (`LlamaForCausalLMEagle3`)."""

from __future__ import annotations

import json
from pathlib import Path

import torch
from safetensors.torch import save_file

from qwen3_asr_draft.eagle3 import Eagle3
from qwen3_asr_draft.errors import InputError

# `midlayer.` is vLLM's name for the one decoder layer.
_NAMES = {
    "fc": "fc",
    "input_norm": "midlayer.input_layernorm",
    "hidden_norm": "midlayer.hidden_norm",
    "q": "midlayer.self_attn.q_proj",
    "k": "midlayer.self_attn.k_proj",
    "v": "midlayer.self_attn.v_proj",
    "o": "midlayer.self_attn.o_proj",
    "post_norm": "midlayer.post_attention_layernorm",
    "gate": "midlayer.mlp.gate_proj",
    "up": "midlayer.mlp.up_proj",
    "down": "midlayer.mlp.down_proj",
    "norm": "norm",
}


def export_vllm(folder: Path, words: torch.Tensor, out: Path) -> None:
    """Args:
    folder: The EAGLE-3 draft model.
    words: The token embedding of its Qwen3-ASR model, (vocabulary, width). vLLM wants the draft model to
        carry its own output matrix.
    out: Where to write config.json and model.safetensors.
    """
    draft = Eagle3.load(folder, dtype=torch.float16)
    c = draft.config
    if c.audio_aux != "keep":
        raise InputError(
            "vLLM cannot zero the states at the audio positions, so this control cannot run there"
        )
    vocabulary, width = words.shape
    if width != c.width:
        raise InputError(f"the draft model has width {c.width} and the Qwen3-ASR model {width}")
    words = words.detach().cpu().to(torch.bfloat16)
    state = draft.state_dict()
    weights = {f"{new}.weight": state[f"{old}.weight"].contiguous() for old, new in _NAMES.items()}
    if c.vocab:
        ids = state["vocab_ids"].cpu()
        weights["lm_head.weight"] = words[ids].contiguous()
        weights["d2t"] = (ids - torch.arange(len(ids))).contiguous()  # vLLM stores offsets
    else:
        weights["lm_head.weight"] = words.clone()
    # vLLM's fc_norm has weights: ones make it the RMSNorm without them.
    if c.fc_norm != "none":
        for i in range(len(c.aux)):
            weights[f"fc_norm.{i}.weight"] = (
                state[f"fcn.{i}.weight"].contiguous()
                if c.fc_norm == "learned"
                else torch.ones(c.width, dtype=torch.float16)
            )
    layers = list(c.aux)
    config = {
        "architectures": ["LlamaForCausalLMEagle3"],
        "model_type": "llama",
        "hidden_size": c.width,
        "intermediate_size": c.hidden,
        "num_attention_heads": c.heads,
        "num_key_value_heads": c.kv_heads,
        "head_dim": c.head_dim,
        "num_hidden_layers": 1,
        "hidden_act": "silu",
        "rms_norm_eps": c.eps,
        "rope_theta": c.rope_theta,
        "rope_scaling": None,
        "rope_parameters": {"rope_type": "default", "rope_theta": c.rope_theta},
        "max_position_embeddings": 65536,
        "attention_bias": False,
        "mlp_bias": False,
        "vocab_size": vocabulary,
        "draft_vocab_size": c.vocab or vocabulary,
        "target_hidden_size": c.width,
        "num_aux_hidden_states": len(layers),
        "eagle_aux_hidden_state_layer_ids": layers,
        "fc_norm": c.fc_norm != "none",
        "norm_before_fc": False,
        "norm_output": c.carry == "post",
        "tie_word_embeddings": False,
        "torch_dtype": "bfloat16",
        "eagle_config": {"eagle_aux_hidden_state_layer_ids": layers, "use_aux_hidden_state": True},
    }
    out.mkdir(parents=True, exist_ok=True)
    save_file(weights, out / "model.safetensors", metadata={"format": "pt"})
    (out / "config.json").write_text(json.dumps(config, indent=2) + "\n")
