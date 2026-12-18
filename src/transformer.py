import torch
import torch.nn as nn

def initialize_weight(x):
    """
    Initializes the weight of a layer using Xavier uniform for weights and zeros for bias
    """
    nn.init.xavier_uniform_(x.weight)
    if x.bias is not None:
        nn.init.constant_(x.bias, 0)


class FeedForwardNetwork(nn.Module):
    """
    Simple feed-forward network with two linear layers and a ReLU activation, or a GELU
    with ``ACTIVATION gelu``; neither holds a parameter nor draws, so the default is unchanged.
    """
    def __init__(self, hidden_size, filter_size, dropout_rate, activation="relu"):
        super().__init__()
        self.layer1 = nn.Linear(hidden_size, filter_size)
        self.activation = nn.GELU() if activation == "gelu" else nn.ReLU()
        self.dropout = nn.Dropout(dropout_rate)
        self.layer2 = nn.Linear(filter_size, hidden_size)
        initialize_weight(self.layer1)
        initialize_weight(self.layer2)

    def forward(self, x):
        x2 = self.layer1(x)
        x2 = self.activation(x2)
        x2 = self.dropout(x2)
        x2 = self.layer2(x2)
        return x2


class MultiHeadAttention(nn.Module):
    """
    Multi-head attention layer for transformers
    """
    def __init__(self, hidden_size, num_heads, dropout_rate):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = hidden_size // num_heads
        self.scale = self.head_dim ** -0.5
        self.wq = nn.Linear(hidden_size, hidden_size, bias=False)
        self.wk = nn.Linear(hidden_size, hidden_size, bias=False)
        self.wv = nn.Linear(hidden_size, hidden_size, bias=False)
        initialize_weight(self.wq)
        initialize_weight(self.wk)
        initialize_weight(self.wv)
        self.att_dropout = nn.Dropout(dropout_rate)
        self.out = nn.Linear(hidden_size, hidden_size, bias=False)
        initialize_weight(self.out)

    def forward(self, x, mask=None):
        B, T, _ = x.size()
        q = self.wq(x).view(B, T, self.num_heads, self.head_dim).transpose(1,2)
        k = self.wk(x).view(B, T, self.num_heads, self.head_dim).transpose(1,2)
        v = self.wv(x).view(B, T, self.num_heads, self.head_dim).transpose(1,2)
        # q,k: B, h, T, head_dim; v: same
        scores = (q @ k.transpose(-2,-1)) * self.scale  # B,h,T,T
        if mask is not None:
            scores = scores.masked_fill(mask.unsqueeze(1).unsqueeze(2), float('-inf'))
        attn = torch.softmax(scores, dim=-1)
        attn = self.att_dropout(attn)
        out = attn @ v  # B,h,T,head_dim
        out = out.transpose(1,2).contiguous().view(B, T, -1)
        return self.out(out)


class EncoderLayer(nn.Module):
    """
    Transformer encoder layer with self-attention and feed-forward
    """
    def __init__(self, hidden_size, filter_size, num_heads, dropout_rate, activation="relu"):
        super().__init__()
        self.norm1 = nn.LayerNorm(hidden_size)
        self.mha = MultiHeadAttention(hidden_size, num_heads, dropout_rate)
        self.dropout1 = nn.Dropout(dropout_rate)
        self.norm2 = nn.LayerNorm(hidden_size)
        self.ffn = FeedForwardNetwork(hidden_size, filter_size, dropout_rate, activation)
        self.dropout2 = nn.Dropout(dropout_rate)

    def forward(self, x, mask=None):
        x2 = self.norm1(x)
        attn = self.mha(x2, mask)
        x = x + self.dropout1(attn)
        x2 = self.norm2(x)
        ffn = self.ffn(x2)
        x = x + self.dropout2(ffn)
        return x


class TabularTransformerEncoder(nn.Module):
    """
    Complete transformer encoder for tabular data
    """
    def __init__(self, d_model=4, nhead=2, num_layers=2,
                 dim_feedforward=128, dropout=0.1, final_norm="none", activation="relu",
                 mode="full", decoder_layers=1):
        super().__init__()
        self.pre_norm = nn.LayerNorm(d_model)
        self.layers = nn.ModuleList([
            EncoderLayer(d_model, dim_feedforward, nhead, dropout, activation)
            for _ in range(num_layers)
        ])
        # ``ENCODER_FINAL_NORM`` (T03): a pre-norm stack usually ends with a LayerNorm before
        # whatever reads it. ``none``, every run before the choice, is an Identity: no parameter,
        # no draw, the same outputs; a LayerNorm draws nothing either.
        self.final_norm: nn.Module = nn.LayerNorm(d_model) if final_norm == "layer" else nn.Identity()
        # C15's A5 (null model): one sequence position no query may attend to, in every layer. None, the
        # default, masks nothing; it is not a parameter and draws nothing.
        self.blocked_key: int | None = None
        # ``ENCODER_MODE`` (T15). ``full``, the default, builds nothing more. ``mae`` adds the light
        # decoder, built last so the encoder's parameters draw exactly as they do under ``full``.
        self.mode = mode
        if mode == "mae":
            self.decoder_layers = nn.ModuleList([
                EncoderLayer(d_model, dim_feedforward, nhead, dropout, activation)
                for _ in range(decoder_layers)
            ])
        elif mode != "full":
            raise ValueError(f"Unknown encoder mode {mode!r}")

    def forward(self, x, src_key_padding_mask=None, unobserved=None):
        # x: B, T, d_model
        if self.mode == "mae":
            return self._masked_autoencoder(x, src_key_padding_mask, unobserved)
        mask = src_key_padding_mask  # True for pads
        if mask is None and self.blocked_key is not None:
            mask = torch.zeros(x.shape[0], x.shape[1], dtype=torch.bool, device=x.device)
            mask[:, self.blocked_key] = True
        x = self.pre_norm(x)
        for layer in self.layers:
            x = layer(x, mask)
        return self.final_norm(x)

    def _masked_autoencoder(self, x, src_key_padding_mask, unobserved):
        """``ENCODER_MODE mae``: ``unobserved`` (B, T) is True at every [MASK]/[NULL] token
        (``TabularEmbedder.unobserved``). The encoder layers attend over the other keys only; each
        hidden position then gets back its normed input token, and the decoder layers attend over all."""
        if unobserved is None:
            raise ValueError("ENCODER_MODE mae needs the unobserved tokens of its input")
        hidden = unobserved if src_key_padding_mask is None else unobserved | src_key_padding_mask
        # [CLS] is never hidden, so no row of the pipeline hides every key; a row that did would
        # turn softmax into NaN, so it attends over all its keys instead.
        hidden = hidden & ~hidden.all(dim=1, keepdim=True)
        shown = self.pre_norm(x)
        h = shown
        for layer in self.layers:
            h = layer(h, hidden)
        h = torch.where(unobserved.unsqueeze(-1), shown, h)
        for layer in self.decoder_layers:
            h = layer(h, src_key_padding_mask)
        return self.final_norm(h)

class QueryDecoder(nn.Module):
    """``DECODER_MODE null_query``: one learned [QUERY]_j per column reads the encoder's output through one
    cross-attention layer (pre-norm, residual, then a feed-forward, at the encoder's own sizes), never column j's
    own position nor a hidden ([MASK]) one. [CLS] sits at key 0 and is never hidden, so every query keeps a key."""

    _own: torch.Tensor

    def __init__(self, columns: int, like: EncoderLayer) -> None:
        super().__init__()
        size = int(like.norm1.normalized_shape[0])
        dropout = float(like.dropout1.p)
        self.queries = nn.Parameter(torch.randn(columns, size))
        self.norm_query = nn.LayerNorm(size)
        # The memory is normed here: under ``ENCODER_FINAL_NORM none`` the encoder hands its residual stream as is.
        self.norm_memory = nn.LayerNorm(size)
        self.attention = nn.MultiheadAttention(size, like.mha.num_heads, dropout=dropout, bias=False, batch_first=True)
        self.dropout1 = nn.Dropout(dropout)
        self.norm2 = nn.LayerNorm(size)
        activation = "gelu" if isinstance(like.ffn.activation, nn.GELU) else "relu"
        self.ffn = FeedForwardNetwork(size, like.ffn.layer1.out_features, dropout, activation)
        self.dropout2 = nn.Dropout(dropout)
        # True at (j, 1 + j): query j may not read its own column's position, the keys being [CLS] then the columns.
        self.register_buffer("_own", nn.functional.pad(torch.eye(columns, dtype=torch.bool), (1, 0)), persistent=False)

    def forward(self, memory: torch.Tensor, hidden: torch.Tensor) -> torch.Tensor:
        """(B, 1 + C, d) encoder output and (B, 1 + C) hidden keys to the (B, C, d) the heads read."""
        queries = self.queries.expand(memory.shape[0], -1, -1)
        keys = self.norm_memory(memory)
        read, _ = self.attention(
            self.norm_query(queries), keys, keys, key_padding_mask=hidden, attn_mask=self._own, need_weights=False
        )
        x: torch.Tensor = queries + self.dropout1(read)
        out: torch.Tensor = x + self.dropout2(self.ffn(self.norm2(x)))
        return out
