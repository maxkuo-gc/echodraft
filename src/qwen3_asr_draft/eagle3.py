"""An EAGLE-3 draft model, the baseline EchoDraft is compared with.

Our own implementation of the description in arXiv 2503.01840, with the post-norm of arXiv 2605.09992.
It reads the states of three of Qwen's layers at every position of the sequence and runs one Llama-like
decoder layer with causal self-attention over them. The attribute names are the names in the weight file.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors.torch import load_file, save_file
from torch import nn

from qwen3_asr_draft.data import Eagle3Batch, Item, load_eagle3_batch
from qwen3_asr_draft.errors import InputError
from qwen3_asr_draft.model import CARRIES, Draft, DraftModel, is_eagle3, read_config, rope

FC_NORMS = ("none", "rms", "learned")
AUDIO_AUX = ("keep", "zero")
# Settings of experiments that this package does not have, with the only value it can run.
_ABSENT = {"arch": "eagle3", "memory": "none", "fixed": False}


@dataclass(frozen=True)
class Eagle3Config:
    """Args:
    width, heads, kv_heads, head_dim, hidden: Sizes of Qwen's decoder layers.
    aux: The layers whose outputs it reads. A layer counts as the number of layers it comes after.
    guesses: Tokens it guessed in a row during training.
    eps: The epsilon of the RMSNorms.
    vocab: 0 to pick among all of Qwen's tokens, otherwise among this many (`vocab_ids`).
    rope_theta: Keys and queries are rotated by their positions in Qwen's sequence, with this theta.
    init_std: The standard deviation the linear layers start with.
    audio_aux: "zero" replaces the states of Qwen's layers at the audio positions by zeros, so that only the
        audio encoder's output is left there, as a control.
    carry: "post" passes on to the next guess the output of the last RMSNorm (post-norm), "add" the state
        before it.
    fc_norm: The RMSNorm each layer's states go through before they are combined: one with a learned weight
        ("learned"), one without ("rms") or none.
    base_model: The Qwen3-ASR checkpoint it belongs to.
    """

    width: int = 1024
    heads: int = 16
    kv_heads: int = 8
    head_dim: int = 128
    hidden: int = 3072
    aux: tuple[int, ...] = (2, 14, 25)
    guesses: int = 5
    eps: float = 1e-6
    vocab: int = 0
    rope_theta: float = 1_000_000.0
    init_std: float = 0.02
    audio_aux: str = "keep"
    carry: str = "post"
    fc_norm: str = "learned"
    base_model: str = ""

    def __post_init__(self) -> None:
        for name, allowed in (("carry", CARRIES), ("fc_norm", FC_NORMS), ("audio_aux", AUDIO_AUX)):
            if (value := getattr(self, name)) not in allowed:
                raise InputError(f"unknown {name} {value!r}; this package has {', '.join(allowed)}")


class Eagle3(DraftModel):
    """One decoder layer. The first guess at a position starts from Qwen's states there, the next ones from
    the state of the guess before."""

    def __init__(self, config: Eagle3Config) -> None:
        super().__init__()
        self.config = c = config
        width, two = c.width, 2 * c.width
        self.fc = nn.Linear(len(c.aux) * width, width, bias=False)
        self.input_norm = nn.RMSNorm(width, eps=c.eps)
        self.hidden_norm = nn.RMSNorm(width, eps=c.eps)
        if c.fc_norm == "learned":
            self.fcn = nn.ModuleList(nn.RMSNorm(width, eps=c.eps) for _ in c.aux)
        self.q = nn.Linear(two, c.heads * c.head_dim, bias=False)
        self.k = nn.Linear(two, c.kv_heads * c.head_dim, bias=False)
        self.v = nn.Linear(two, c.kv_heads * c.head_dim, bias=False)
        self.o = nn.Linear(c.heads * c.head_dim, width, bias=False)
        self.post_norm = nn.RMSNorm(width, eps=c.eps)
        self.gate = nn.Linear(width, c.hidden, bias=False)
        self.up = nn.Linear(width, c.hidden, bias=False)
        self.down = nn.Linear(c.hidden, width, bias=False)
        self.norm = nn.RMSNorm(width, eps=c.eps)
        self._add_token_list()
        with torch.no_grad():  # as EAGLE-3 initializes its layers
            for module in self.modules():
                if isinstance(module, nn.Linear):
                    module.weight.normal_(0, c.init_std)

    def fuse(self, aux: torch.Tensor) -> torch.Tensor:
        """Qwen's states (..., layers, width) to the hidden state of the first guess, (..., width)."""
        if self.config.fc_norm == "learned":
            normed = [norm(aux[..., i, :].float()) for i, norm in enumerate(self.fcn)]
            joined = torch.cat(normed, dim=-1)
        else:
            if self.config.fc_norm == "rms":
                aux = aux.float()
                aux = aux * torch.rsqrt(aux.pow(2).mean(-1, keepdim=True) + self.config.eps)
            joined = aux.flatten(-2)
        out: torch.Tensor = self.fc(joined.to(self.fc.weight.dtype))
        return out

    def layer_input(self, embedded: torch.Tensor, hidden: torch.Tensor) -> torch.Tensor:
        return torch.cat([self.input_norm(embedded), self.hidden_norm(hidden)], dim=-1)

    def keys_values(self, x: torch.Tensor, pos: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """x (batch, positions, 2 width) to (batch, kv_heads, positions, head_dim), the keys rotated."""
        batch, n, _ = x.shape
        k = self.k(x).view(batch, n, self.config.kv_heads, -1).transpose(1, 2)
        v = self.v(x).view(batch, n, self.config.kv_heads, -1).transpose(1, 2)
        return rope(k, pos, self.config.rope_theta), v

    def query(self, x: torch.Tensor, pos: torch.Tensor) -> torch.Tensor:
        batch, n, _ = x.shape
        q = self.q(x).view(batch, n, self.config.heads, -1).transpose(1, 2)
        return rope(q, pos, self.config.rope_theta)

    def finish(self, seen: torch.Tensor, hidden: torch.Tensor) -> torch.Tensor:
        """The rest of the layer after attention; `seen` is (batch, heads, positions, head_dim)."""
        batch, _, n, _ = seen.shape
        x = hidden + self.o(seen.transpose(1, 2).reshape(batch, n, -1))
        h = self.post_norm(x)
        out: torch.Tensor = x + self.down(F.silu(self.gate(h)) * self.up(h))
        return out

    def forward(self, batch: Eagle3Batch, words: torch.Tensor) -> list[torch.Tensor]:
        """Training: all guesses at all answer positions at once, with the true tokens before them.

        A guess attends to the positions of the sequence up to the one it started from, and to the guesses
        made from that position before it, as decoding with a cache does.

        Returns:
            k tensors of (batch, answer positions, width). Multiply by `out_words` to get logits.
        """
        c, repeat = self.config, self.config.heads // self.config.kv_heads
        aux = batch.aux
        if c.audio_aux == "zero":
            aux = aux.masked_fill(batch.aux_audio[..., None, None], 0)
        hidden_all = self.fuse(aux)  # (batch, positions, width)
        embedded = F.embedding(batch.next_ids, words)
        embedded = embedded.masked_scatter(batch.next_audio[..., None], batch.audio.to(embedded.dtype))
        pos = torch.arange(aux.shape[1], device=aux.device).expand(aux.shape[0], -1)
        k0, v0 = self.keys_values(self.layer_input(embedded, hidden_all), pos)
        k0, v0 = k0.repeat_interleave(repeat, dim=1), v0.repeat_interleave(repeat, dim=1)
        at_window = batch.win[..., None].expand(-1, -1, c.width)
        hidden = torch.gather(hidden_all, 1, at_window)
        scale = c.head_dim**-0.5
        outputs: list[torch.Tensor] = []
        own_keys: list[torch.Tensor] = []
        own_values: list[torch.Tensor] = []
        for step in range(c.guesses):
            token = (
                torch.gather(embedded, 1, at_window)
                if step == 0
                else F.embedding(batch.step_ids[:, :, step], words)
            )
            x = self.layer_input(token, hidden)
            q = self.query(x, batch.win + step)
            if step:
                k, v = self.keys_values(x, batch.win + step)
                own_keys.append(k.repeat_interleave(repeat, dim=1))
                own_values.append(v.repeat_interleave(repeat, dim=1))
            # Each answer position sees only its own earlier guesses, so their scores are taken one by one.
            shared = (q @ k0.transpose(-1, -2)).float() * scale
            shared = shared.masked_fill(~batch.mask, float("-inf"))
            own = [(q * k).sum(-1, keepdim=True).float() * scale for k in own_keys]
            weights = torch.cat([shared, *own], dim=-1).softmax(-1).to(q.dtype)
            n = shared.shape[-1]
            seen = weights[..., :n] @ v0
            for i, value in enumerate(own_values):
                seen = seen + weights[..., n + i : n + i + 1] * value
            hidden = self.finish(seen, hidden)
            outputs.append(self.norm(hidden))
            hidden = outputs[-1] if c.carry == "post" else hidden
        return outputs

    def batch(self, items: Sequence[Item]) -> Eagle3Batch:
        return load_eagle3_batch(items, self.config.guesses)

    def predict(self, batch: Eagle3Batch, words: torch.Tensor) -> list[torch.Tensor]:
        outputs: list[torch.Tensor] = self(batch, words)
        return outputs

    def save(self, folder: Path) -> None:
        """Write model.safetensors in float16 (the token list stays as it is) and config.json."""
        folder.mkdir(parents=True, exist_ok=True)
        weights = {
            name: (tensor.half() if tensor.is_floating_point() else tensor).cpu().contiguous()
            for name, tensor in self.state_dict().items()
        }
        save_file(weights, folder / "model.safetensors", metadata={"format": "pt"})
        content = {"model_type": "qwen3-asr-eagle3", **asdict(self.config), "dtype": "float16"}
        (folder / "config.json").write_text(json.dumps(content, indent=2) + "\n")

    @classmethod
    def load(cls, folder: str | Path, device: str = "cpu", dtype: torch.dtype = torch.float32) -> Eagle3:
        folder = Path(folder)
        content = read_config(folder)
        content.pop("model_type", None)
        content.pop("dtype", None)
        for name, value in _ABSENT.items():
            if (found := content.pop(name, value)) != value:
                raise InputError(f"{folder} has {name} {found!r}, which this package does not support")
        if unknown := sorted(set(content) - set(Eagle3Config.__dataclass_fields__)):
            raise InputError(f"{folder} has settings this package does not know: {', '.join(unknown)}")
        # A config without these two is from before they existed, not one with today's defaults.
        content.setdefault("carry", "add")
        content.setdefault("fc_norm", "none")
        if content["fc_norm"] == "learn":
            content["fc_norm"] = "learned"
        content["aux"] = tuple(content["aux"])
        draft = cls(Eagle3Config(**content))
        weights = load_file(folder / "model.safetensors")
        draft.load_state_dict(weights)
        if draft.config.vocab:
            draft.set_vocab(weights["vocab_ids"])
        return draft.to(device, dtype).eval().requires_grad_(False)


def load_draft(folder: str | Path, device: str = "cpu", dtype: torch.dtype = torch.float32) -> DraftModel:
    """A draft model of either design, told apart by its config.json."""
    if is_eagle3(folder):
        return Eagle3.load(folder, device, dtype)
    return Draft.load(folder, device, dtype)
