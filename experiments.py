"""
Transformer with RoPE and RMSNorm
"""

from typing import Dict, List
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import matplotlib.pyplot as plt

# ====================== CONSTANTS ======================
PAD_TOKEN_ID: int = 0
VOCAB_SIZE: int = 50265
EMBED_DIM: int = 256
TRANSFORMER_DEPTH: int = 6
N_HEADS: int = 8
LR: float = 5e-4
EPOCHS: int = 2
BATCH_SIZE: int = 2

# ====================== DATAFRAME ======================
# ====================== OPTIMIZED COLLATE ======================
from torch.nn.utils.rnn import pad_sequence

def collate_fn(batch: List[Dict[str, torch.Tensor]]) -> Dict[str, torch.Tensor]:
    # Extract tensors directly (avoiding the .tolist() roundtrip to Python)
    input_ids = [item["input_ids"] for item in batch]

    # C-optimized padding
    padded_input_ids = pad_sequence(input_ids, batch_first=True, padding_value=PAD_TOKEN_ID)

    # Labels are usually just shifted input_ids, but for now we follow your logic
    padded_labels = padded_input_ids.clone()

    # Vectorized mask creation: (padded != PAD_TOKEN_ID)
    # No more [1] * len(seq) + [0] * padding_len loops!
    attention_mask = (padded_input_ids != PAD_TOKEN_ID).long()

    return {
        "input_ids": padded_input_ids,
        "labels": padded_labels,
        "attention_mask": attention_mask,
    }


class PolarsDataset(Dataset):
    def __init__(self, df):
        self.input_ids = df["input_ids"].to_list()
        self.attention_mask = df["attention_mask"].to_list()
        self.labels = df["labels"].to_list()

    def __len__(self):
        return len(self.input_ids)

    def __getitem__(self, idx):
        return {
            "input_ids": torch.tensor(self.input_ids[idx], dtype=torch.long),
            "attention_mask": torch.tensor(self.attention_mask[idx], dtype=torch.long),
            "labels": torch.tensor(self.labels[idx], dtype=torch.long),
        }


# ====================== RMSNorm ======================
class RMSNorm(nn.Module):
    """Root Mean Square Layer Normalization"""

    def __init__(self, dim: int, eps: float = 1e-8) -> None:
        super().__init__()
        self.eps = eps
        self.scale = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        norm = x.pow(2).mean(-1, keepdim=True).sqrt().clamp(min=self.eps)
        return x / norm * self.scale


def apply_rope(x: torch.Tensor) -> torch.Tensor:
    """
    Apply rotary positional embeddings to q/k.

    x: (B, T, n_heads, head_dim)
    Returns: same shape
    """
    B, T, H, D = x.shape
    assert D % 2 == 0, "head_dim must be even for RoPE"

    half_d = D // 2
    inv_freq = 1.0 / (10000 ** (torch.arange(0, half_d, device=x.device).float() / half_d))
    t = torch.arange(T, device=x.device).float()
    freqs = torch.einsum("i,j->ij", t, inv_freq)  # (T, D/2)

    sin = freqs.sin()[None, :, None, :]  # (1, T, 1, D/2)
    cos = freqs.cos()[None, :, None, :]  # (1, T, 1, D/2)

    x1, x2 = x[..., :half_d], x[..., half_d:]
    x_rotated = torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1)
    return x_rotated


# ====================== TRANSFORMER WITH RMSNorm & RoPE ======================
class ScratchTransformer(nn.Module):
    """Minimal Transformer with RMSNorm and RoPE."""

    def __init__(self, vocab_size: int = VOCAB_SIZE, dim: int = EMBED_DIM,
                 depth: int = TRANSFORMER_DEPTH, n_heads: int = N_HEADS) -> None:
        super().__init__()
        self.dim = dim
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.n_heads = n_heads
        self.embed = nn.Embedding(vocab_size, dim)

        self.layers = nn.ModuleList([
            nn.ModuleDict({
                "attn_q": nn.Linear(dim, dim, bias=False),
                "attn_k": nn.Linear(dim, dim, bias=False),
                "attn_v": nn.Linear(dim, dim, bias=False),
                "attn_out": nn.Linear(dim, dim, bias=False),
                "ff": nn.Sequential(
                    nn.Linear(dim, 4 * dim),
                    nn.GELU(),
                    nn.Linear(4 * dim, dim)
                ),
                "norm1": RMSNorm(dim),
                "norm2": RMSNorm(dim)
            })
            for _ in range(depth)
        ])
        self.head = nn.Linear(dim, vocab_size, bias=False)
        print(f"Model: {sum(p.numel() for p in self.parameters()):,} parameters")

    def forward(self, x, attention_mask=None, past_key_values=None):
        """
        Forward pass for ScratchTransformer.
        Returns:
            logits: [batch, seq_len, vocab_size]
            present_key_values: tuple of k,v for KV cache
        """
        # --- Embedding ---
        x = self.embed(x)  # input_ids -> embeddings
        batch_size, seq_len, _ = x.shape

        # --- Initialize KV cache list ---
        present_key_values = []

        for layer_idx, layer in enumerate(self.layers):
            # Layer Norm before attention
            x_norm = layer["norm1"](x)

            # QKV projection
            q = layer["attn_q"](x_norm)
            k = layer["attn_k"](x_norm)
            v = layer["attn_v"](x_norm)

            # Reshape for multi-head attention: [batch, heads, seq, head_dim]
            head_dim = self.dim // self.n_heads
            q = q.view(batch_size, seq_len, self.n_heads, head_dim).transpose(1, 2)
            k = k.view(batch_size, seq_len, self.n_heads, head_dim).transpose(1, 2)
            v = v.view(batch_size, seq_len, self.n_heads, head_dim).transpose(1, 2)

            # KV cache concatenation
            if past_key_values is not None:
                prev_k, prev_v = past_key_values[layer_idx]
                k = torch.cat([prev_k, k], dim=2)
                v = torch.cat([prev_v, v], dim=2)

            present_key_values.append((k, v))

            # Attention scores
            scale = 1.0 / (head_dim ** 0.5)
            attn_scores = torch.matmul(q, k.transpose(-1, -2)) * scale

            if attention_mask is not None:
                # [batch, 1, 1, seq_len] for broadcasting
                attn_scores = attn_scores.masked_fill(attention_mask[:, None, None, :] == 0, float("-inf"))

            attn_probs = torch.softmax(attn_scores, dim=-1)
            attn_out = torch.matmul(attn_probs, v)  # [batch, heads, seq_len, head_dim]

            # Merge heads
            attn_out = attn_out.transpose(1, 2).contiguous().view(batch_size, seq_len, self.dim)

            # Output projection
            x = x + layer["attn_out"](attn_out)

            # Feed Forward
            x_norm2 = layer["norm2"](x)
            x = x + layer["ff"](x_norm2)

        # Final linear head
        logits = self.head(x)  # [batch, seq_len, vocab_size]

        return logits, present_key_values
    @staticmethod
    def error(e):
        print("Caught worker error (ignored):", e)

    @torch.no_grad()
    def generate(self, prompt, tokenizer, max_new_tokens=50):
        self.model.eval()
        input_ids = tokenizer(prompt, return_tensors="pt")["input_ids"].to(self.device)

        past_key_values = None
        output_ids = input_ids

        for i in range(max_new_tokens):
            # The Magic: If we have a cache, only send the LAST token
            current_input = input_ids if i == 0 else output_ids[:, -1:]

            logits, past_key_values = self.model(current_input, past_key_values=past_key_values)

            next_token = logits[:, -1, :].argmax(dim=-1, keepdim=True)
            output_ids = torch.cat([output_ids, next_token], dim=1)

            if next_token.item() == tokenizer.eos_token_id:
                break

        return tokenizer.decode(output_ids[0], skip_special_tokens=True)

# ====================== TRAINER CLASS ======================
class TransformerTrainer:
    """Trainer class for the ScratchTransformer."""

    def __init__(self,dataset:PolarsDataset) -> None:
        """Initialize dataset, model, optimizer, and device."""
        self.device: torch.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"Training on: {self.device}")

        self.dataset = dataset
        self.dataloader = DataLoader(self.dataset, batch_size=BATCH_SIZE,
                                     shuffle=True, collate_fn=collate_fn)
        self.model = ScratchTransformer().to(self.device)
        self.optimizer = torch.optim.AdamW(self.model.parameters(), lr=LR)
        self.losses: List[float] = []

    def train(self):
        """Train the transformer on the dataset with detailed debugging."""
        self.model.train()
        for epoch in range(EPOCHS):
            total_loss = 0
            print(f"\n=== EPOCH {epoch + 1} ===")
            for batch_idx, batch in enumerate(self.dataloader):
                # Move tensors to device
                input_ids = batch["input_ids"].to(self.device)
                labels = batch["labels"].to(self.device)
                mask = batch["attention_mask"].to(self.device)

                self.optimizer.zero_grad()
                logits,_ = self.model(input_ids, mask)
                loss = F.cross_entropy(logits.view(-1, logits.size(-1)),
                                       labels.view(-1),
                                       ignore_index=PAD_TOKEN_ID)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                self.optimizer.step()
                # Accumulate loss
                self.losses.append(loss.item())
                total_loss += loss.item()
            print(f"EPOCH {epoch + 1} | Avg Loss: {total_loss / len(self.dataloader):.6f}")
        return self.model

    @torch.no_grad()
    def generate(self, prompt, tokenizer, max_new_tokens=50):
        """
        Greedy generation for the ScratchTransformer.
        """
        self.model.eval()

        # Encode prompt → input_ids
        input_ids = tokenizer(prompt, return_tensors="pt")["input_ids"].to(self.device)

        # Create initial attention mask
        attention_mask = torch.ones_like(input_ids).to(self.device)

        for _ in range(max_new_tokens):
            # Forward pass
            logits,_ = self.model(input_ids, attention_mask)

            # Take last token's logits and choose the argmax (greedy)
            next_token = logits[:, -1, :].argmax(dim=-1, keepdim=True)

            # Append token
            input_ids = torch.cat([input_ids, next_token], dim=1)

            # Update attention mask
            new_mask_token = torch.tensor([[1]], device=self.device)
            attention_mask = torch.cat([attention_mask, new_mask_token], dim=1)

            # Optional: stop if EOS token
            if next_token.item() == tokenizer.eos_token_id:
                break

        # Decode to text
        text = tokenizer.decode(input_ids[0], skip_special_tokens=True)
        return text

    def plot_loss(self) -> None:
        """Plot the training loss curve."""
        plt.figure(figsize=(10, 4))
        plt.plot(self.losses)
        plt.title("Training Loss - RMSNorm + RoPE")
        plt.xlabel("Step")
        plt.ylabel("Loss")
        plt.grid(True)
        plt.show()

