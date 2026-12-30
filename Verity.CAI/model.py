
import torch
import torch.nn as nn
import torch.nn.functional as F
from dataclasses import dataclass


@dataclass
class VerityConfig:
    vocab_size: int = 181
    block_size: int = 128
    n_embd: int = 128
    n_head: int = 4
    n_layer: int = 4
    dropout: float = 0.1


class CausalSelfAttention(nn.Module):
    def __init__(self, config):
        super().__init__()

        self.n_head = config.n_head
        self.head_dim = config.n_embd // config.n_head

        self.qkv = nn.Linear(config.n_embd, config.n_embd * 3)
        self.proj = nn.Linear(config.n_embd, config.n_embd)
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, x):
        batch, seq_len, channels = x.shape

        q, k, v = self.qkv(x).chunk(3, dim=-1)

        q = q.view(batch, seq_len, self.n_head, self.head_dim).transpose(1, 2)
        k = k.view(batch, seq_len, self.n_head, self.head_dim).transpose(1, 2)
        v = v.view(batch, seq_len, self.n_head, self.head_dim).transpose(1, 2)

        attention = F.scaled_dot_product_attention(
            q, k, v,
            dropout_p=self.dropout.p if self.training else 0.0,
            is_causal=True
        )

        attention = attention.transpose(1, 2).contiguous()
        attention = attention.view(batch, seq_len, channels)

        return self.dropout(self.proj(attention))


class FeedForward(nn.Module):
    def __init__(self, config):
        super().__init__()

        self.network = nn.Sequential(
            nn.Linear(config.n_embd, config.n_embd * 4),
            nn.GELU(),
            nn.Linear(config.n_embd * 4, config.n_embd),
            nn.Dropout(config.dropout)
        )

    def forward(self, x):
        return self.network(x)


class TransformerBlock(nn.Module):
    def __init__(self, config):
        super().__init__()

        self.ln1 = nn.LayerNorm(config.n_embd)
        self.ln2 = nn.LayerNorm(config.n_embd)

        self.attention = CausalSelfAttention(config)
        self.feed_forward = FeedForward(config)

    def forward(self, x):
        x = x + self.attention(self.ln1(x))
        x = x + self.feed_forward(self.ln2(x))
        return x


class VerityCAI(nn.Module):
    def __init__(self, config=None):
        super().__init__()

        self.config = config or VerityConfig()

        self.token_embedding = nn.Embedding(
            self.config.vocab_size,
            self.config.n_embd
        )

        self.position_embedding = nn.Embedding(
            self.config.block_size,
            self.config.n_embd
        )

        self.blocks = nn.Sequential(
            *[
                TransformerBlock(self.config)
                for _ in range(self.config.n_layer)
            ]
        )

        self.final_norm = nn.LayerNorm(self.config.n_embd)

        self.output = nn.Linear(
            self.config.n_embd,
            self.config.vocab_size,
            bias=False
        )

        self.output.weight = self.token_embedding.weight

        self.apply(self._init_weights)

    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)

        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(self, input_ids, targets=None):
        batch, seq_len = input_ids.shape

        if seq_len > self.config.block_size:
            raise ValueError("Sequence exceeds block_size")

        positions = torch.arange(
            seq_len,
            device=input_ids.device
        )

        x = self.token_embedding(input_ids)
        x = x + self.position_embedding(positions)

        x = self.blocks(x)
        x = self.final_norm(x)

        logits = self.output(x)

        loss = None

        if targets is not None:
            loss = F.cross_entropy(
                logits.reshape(-1, logits.size(-1)),
                targets.reshape(-1)
            )

        return logits, loss

    @torch.no_grad()
    def generate(self, input_ids, max_new_tokens=50):
        self.eval()

        for _ in range(max_new_tokens):
            context = input_ids[:, -self.config.block_size:]

            logits, _ = self(context)
            next_token_logits = logits[:, -1, :]

            probabilities = F.softmax(next_token_logits, dim=-1)

            next_token = torch.multinomial(probabilities, num_samples=1)

            input_ids = torch.cat((input_ids, next_token), dim=1)

        return input_ids


if __name__ == "__main__":
    config = VerityConfig()
    model = VerityCAI(config)

    parameters = sum(p.numel() for p in model.parameters())

    test_input = torch.randint(
        0, config.vocab_size, (1, 16)
    )

    logits, _ = model(test_input)

    print("VERITY.CAI - Neural Core")
    print("------------------------")
    print(f"Parameters: {parameters:,}")
    print(f"Input shape: {test_input.shape}")
    print(f"Output shape: {logits.shape}")
    print("Model initialized successfully.")
