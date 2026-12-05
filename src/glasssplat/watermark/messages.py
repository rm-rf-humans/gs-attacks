from __future__ import annotations

import torch

MESSAGE_BITS = 32


def random_message(seed: int, bits: int = MESSAGE_BITS) -> torch.Tensor:
    g = torch.Generator().manual_seed(10_000 + seed)
    return torch.randint(0, 2, (bits,), generator=g).float()


def random_messages(batch: int, bits: int = MESSAGE_BITS, device="cpu",
                    generator: torch.Generator | None = None) -> torch.Tensor:
    return torch.randint(0, 2, (batch, bits), generator=generator).float().to(device)


def to_str(m: torch.Tensor) -> str:
    return "".join(str(int(b)) for b in m.tolist())


def owner_message(decoder_dir, msg: int, bits: int = MESSAGE_BITS) -> torch.Tensor:
    from pathlib import Path
    f = Path(decoder_dir) / "messages.pt"
    if f.exists():
        pool = torch.load(f, weights_only=True)
        g = torch.Generator().manual_seed(10_000 + msg)
        return pool[torch.randint(len(pool), (1,), generator=g).item()].float()
    return random_message(msg, bits)


def run_message(run_dir, msg: int) -> torch.Tensor:
    from pathlib import Path
    f = Path(run_dir) / "message.pt"
    return torch.load(f, weights_only=True).float() if f.exists() else random_message(msg)
