"""Training loop helpers for the notebook-first LLM learning lab."""

import matplotlib.pyplot as plt
import torch
from tqdm import tqdm


def get_device() -> torch.device:
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def make_optimizer(
    model: torch.nn.Module,
    lr: float = 5e-5,
    weight_decay: float = 0.01,
) -> torch.optim.AdamW:
    no_decay = {"bias", "LayerNorm.weight", "ln_1.weight", "ln_2.weight", "ln_f.weight"}
    param_groups = [
        {
            "params": [
                p for n, p in model.named_parameters()
                if p.requires_grad and not any(nd in n for nd in no_decay)
            ],
            "weight_decay": weight_decay,
        },
        {
            "params": [
                p for n, p in model.named_parameters()
                if p.requires_grad and any(nd in n for nd in no_decay)
            ],
            "weight_decay": 0.0,
        },
    ]
    return torch.optim.AdamW(param_groups, lr=lr)


def train_epoch(
    model: torch.nn.Module,
    dataloader,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
) -> float:
    model.train()
    total_loss = 0.0
    count = 0

    for batch in tqdm(dataloader, desc="Training", leave=False):
        input_ids = batch["input_ids"].to(device)
        labels = input_ids.clone() # Labels become the same as input_ids for causal language modeling, since the model is trying to predict the next token at each position.

        outputs = model(input_ids=input_ids, labels=labels) # run forward pass through model. Token embeddings - transformer - MLP - logits
        # If only input_ids were passed without labels, outputs would contain logits but not loss. By passing labels, the model computes the cross-entropy loss internally and returns it as outputs.loss.
        # When labels is passed to the model, they are shifted by one position internally to create the target for each token. For example, if input_ids is [A, B, C], the model will try to predict B given A, and C given B. The loss is computed as the average cross-entropy between the predicted logits and the true next tokens (B and C in this case).
        loss = outputs.loss # cross-entropy loss between predicted logits and true next token IDs (from labels)

        optimizer.zero_grad()   # Clear gradients from previous step to prevent accumulation. If we didn't do this, gradients would accumulate across batches, leading to incorrect updates.
        loss.backward()         # compute dL/dw for each weight (w), where L is the loss. Uses back propagation and the chain rule.
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0) # Clip gradients to prevent exploding gradients.
        optimizer.step()        # Update model parameters based on computed gradients. Model weights update after each batch.
                                # For basic gradient descent: w_new = w_old - lr * dL/dw, where lr is the learning rate.
                                # For AdamW, the learning rate is adaptable and includes momentum and weight decay, but the key point is that 

        # So the weights live inside model, and optimizer.step() updates them in place.

        total_loss += loss.item()
        count += 1

    return total_loss / max(count, 1)


def plot_losses(train_losses: list, title: str = "Training Loss") -> None:
    plt.figure(figsize=(8, 4))
    plt.plot(range(1, len(train_losses) + 1), train_losses, marker="o", linewidth=2)
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title(title)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.show()
