"""Phase 0 exit check: one tiny forward/backward/optimizer step on random data."""
import torch
from torch import nn

from src.utils import get_device, save_env_info, set_seed


def run_smoke(steps: int = 20) -> dict:
    set_seed()
    device = get_device()

    # KEY: this is the MLP baseline shape from the TRD: 3072 -> 256 -> 10 logits.
    model = nn.Sequential(
        nn.Flatten(), nn.Linear(3072, 256), nn.ReLU(), nn.Dropout(0.2), nn.Linear(256, 10)
    ).to(device)

    x = torch.randn(16, 3, 32, 32, device=device)  # fake batch of 16 RGB 32x32 images
    y = torch.randint(0, 10, (16,), device=device)  # KEY: targets are integer class ids (long)

    # KEY: CrossEntropyLoss takes RAW logits; it applies softmax internally.
    loss_fn = nn.CrossEntropyLoss()
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)

    model.train()
    losses, grads_finite = [], True
    for _ in range(steps):
        opt.zero_grad()              # KEY: clear old gradients, else they pile up
        logits = model(x)            # forward pass
        loss = loss_fn(logits, y)
        loss.backward()              # KEY: backpropagation computes the blame (gradients)
        grads_finite &= all(torch.isfinite(p.grad).all().item() for p in model.parameters())
        opt.step()                   # KEY: optimizer nudges weights using the gradients
        losses.append(loss.item())

    return {
        "logits_shape": tuple(logits.shape),
        "loss_first": losses[0],
        "loss_last": losses[-1],
        "grads_finite": bool(grads_finite),
    }


if __name__ == "__main__":
    result = run_smoke()
    print(result)
    print("env saved to:", save_env_info())
