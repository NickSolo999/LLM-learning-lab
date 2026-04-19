"""Helper functions for inspecting transformer weights and architecture."""

import logging

import torch
from transformers import GPT2LMHeadModel, GPT2Tokenizer


def count_parameters(model: torch.nn.Module) -> dict:
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return {
        "total": total,
        "trainable": trainable,
        "frozen": total - trainable,
        "total_millions": round(total / 1e6, 2),
        "trainable_millions": round(trainable / 1e6, 2),
    }


def get_layer_stats(model: torch.nn.Module) -> dict:
    stats = {}
    for name, param in model.named_parameters():
        data = param.data.float().cpu()
        stats[name] = {
            "mean": data.mean().item(),
            "std": data.std().item(),
            "min": data.min().item(),
            "max": data.max().item(),
            "shape": list(param.shape),
            "numel": param.numel(),
            "dtype": str(param.dtype),
        }
    return stats


def print_architecture(model: torch.nn.Module) -> None:
    print(model)

    if hasattr(model, "config"):
        config = model.config
        print("\nModel config:")
        for field in ("n_layer", "n_head", "n_embd", "vocab_size", "n_positions"):
            if hasattr(config, field):
                print(f"  {field}: {getattr(config, field)}")


def get_attention_weights(
    model: GPT2LMHeadModel,
    input_ids: torch.Tensor,
    device: torch.device | str = "cpu",
):
    model.eval()
    input_ids = input_ids.to(device)
    with torch.no_grad():
        outputs = model(input_ids, output_attentions=True)
    return outputs.attentions


def load_gpt2(model_name: str = "gpt2", device: str | None = None):
    if device is None:
        if torch.backends.mps.is_available():
            device = "mps"
        else:
            device = "cpu"

    logging.getLogger("huggingface_hub").setLevel(logging.ERROR)

    tokenizer = GPT2Tokenizer.from_pretrained(model_name)           # Load tokenizer
    model = GPT2LMHeadModel.from_pretrained(model_name, attn_implementation="eager")  # Load model (eager attention returns weights)
    model = model.to(device)                                        # Move model to device
    model.eval()                                                    # Set model to inference mode, layers like dropout should be disabled when you are inspecting or generating, not training.
  
    return model, tokenizer, torch.device(device)
