import copy
import math
from dataclasses import dataclass
from typing import cast

import numpy as np
import torch
import torch.nn as nn

from .embedder import EncodedTable, TabularEmbedder
from .transformer import CrossRowAttention, EncoderLayer, TabularTransformerEncoder

# Vocabulary entries that are never a legitimate imputation: the two masking tokens,
# plus the placeholder a missing cell stringifies to. ``as_category_strings`` in
# embedder.py collapses every pandas missing sentinel to "nan", so naming one is enough.
NON_CATEGORY_TOKENS = ("[MASK]", "[NULL]", "nan")
# The directions ``--decode_sw_weight``'s term projects the rows on, as many as ``sw_score`` uses.
SLICED_DIRECTIONS = 512
# ``NUMERICAL_HEAD hl_gauss``: the target's sigma over the width of the bin holding the value (Farebrother et al. 2024).
HL_SIGMA_RATIO = 0.75
# The training share left outside a continuous column's bins at each end; those values land in the end bins.
HL_SUPPORT_TAIL = 0.005
# ``ROW_ATTENTION axial_context``: query rows per evaluation pass. Exact, since rows never read each other.
# shortcut: fixed, make it a knob if 1024 x ROW_CONTEXT_SIZE x HEADS x (1 + C) scores do not fit.
ROW_CHUNK = 1024


def hl_gauss_support(values: np.ndarray, bins: int) -> dict[str, np.ndarray]:
    """``NUMERICAL_HEAD hl_gauss``'s bins per numerical column, from ``values`` (columns, rows), the scaled training
    values with NaN at the gaps. Every column is padded to ``bins``: ``edges`` (C, bins + 1) repeat the last edge,
    ``centres`` (C, bins) are what a bin decodes to, ``bins_used`` (C,) counts the real bins, ``smooth`` (C,) is False
    where the target is one-hot.

    A column with at most ``bins`` distinct values gets one bin per value, edges halfway between neighbours; its
    target is one-hot only with two values or fewer, where a Gaussian 0.75 bins wide would bias the expected value
    inwards (a sure 0 of a 0/1 column would decode to 0.32); with more, HL-Gauss keeps the order between values. Any
    other column gets ``bins`` equal-width bins between its 0.5% and 99.5% training quantiles (Farebrother et al.
    2024's uniform support; quantile bins of unequal widths shifted each smoothed target's mean, and one outlier no
    longer stretches the support). A bin decodes to the mean of the training values it holds, the tails included in
    the end bins (its midpoint if it holds none), which keeps a zero-inflated column's spike exact.
    """
    columns = values.shape[0]
    edges = np.zeros((columns, bins + 1), dtype=np.float32)
    centres = np.zeros((columns, bins), dtype=np.float32)
    used = np.zeros(columns, dtype=np.int64)
    smooth = np.zeros(columns, dtype=bool)
    for index, row in enumerate(values):
        observed = row[np.isfinite(row)].astype(np.float32)
        distinct = np.unique(observed)
        if distinct.size <= 1:  # a constant (or empty) column: one bin centred on its value
            value = float(distinct[0]) if distinct.size else 0.0
            column_edges = np.array([value - 0.5, value + 0.5], dtype=np.float32)
        elif distinct.size <= bins:
            gaps = np.diff(distinct)
            column_edges = np.concatenate(
                [distinct[:1] - gaps[0] / 2, (distinct[:-1] + distinct[1:]) / 2, distinct[-1:] + gaps[-1] / 2]
            ).astype(np.float32)
            smooth[index] = distinct.size > 2  # only a 0/1 column stays one-hot; integers keep their ordinal smoothing
        else:  # equal widths, so the Gaussian's sigma is the same everywhere and leaves the expected value unbiased
            low, high = np.quantile(observed, [HL_SUPPORT_TAIL, 1 - HL_SUPPORT_TAIL])
            if high <= low:  # a spike holding 99% of the column: span the whole range instead
                low, high = observed.min(), observed.max()
            column_edges = np.linspace(low, high, bins + 1).astype(np.float32)
            smooth[index] = True
        count = len(column_edges) - 1
        # a value on an inner edge belongs to the bin above it, as the target's holding bin reads it
        holding = np.searchsorted(column_edges[1:-1], observed, side="right")
        sums = np.bincount(holding, weights=observed, minlength=count)
        held = np.bincount(holding, minlength=count)
        midpoints = (column_edges[:-1] + column_edges[1:]) / 2
        edges[index, : count + 1] = column_edges
        edges[index, count + 1 :] = column_edges[-1]
        centres[index, :count] = np.where(held > 0, sums / np.maximum(held, 1), midpoints)
        centres[index, count:] = column_edges[-1]
        used[index] = count
    return {"edges": edges, "centres": centres, "bins_used": used, "smooth": smooth}


def _stack(columns: list, rows: int, dtype: torch.dtype, device) -> torch.Tensor:
    """Stack per-column tensors feature-major, keeping the shape when there are none."""
    if columns:
        return torch.stack(columns)
    return torch.zeros((0, rows), dtype=dtype, device=device)

def _contextual(embedder: TabularEmbedder, transformer: TabularTransformerEncoder, data) -> torch.Tensor:
    """The transformer over ``data``'s tokens; ``ENCODER_MODE mae`` is also told which tokens are hidden."""
    if transformer.mode == "full":
        return transformer(embedder(data))
    if not isinstance(data, EncodedTable):
        data = embedder.encode(data, embedder.cls_token.device)
    return transformer(embedder(data), unobserved=embedder.unobserved(data))


class TridentPretrainer(nn.Module):
    """
    Given a masked DataFrame, asks the Transformer to reconstruct,
    only at [MASK] positions, the same embedding vector that would exist
    if the column was not masked.

    The target is the embedding (detached) produced by the TabularEmbedder itself
    when it receives the original DF (without [MASK]).
    """
    def __init__(self, embedder: TabularEmbedder, transformer: TabularTransformerEncoder):
        super().__init__()
        self.embedder = embedder
        self.transformer = transformer
        self.d_model = embedder.dimensao
        self.eps = 1e-8   # to avoid division by zero in optional normalization

    def _as_encoded(self, data, device) -> EncodedTable:
        return data if isinstance(data, EncodedTable) else self.embedder.encode(data, device)

    def forward(self, masked, original):
        """
        masked / original : pd.DataFrame or EncodedTable
            The corrupted view and the clean view of the same rows.
        """
        device = next(self.parameters()).device
        masked = self._as_encoded(masked, device)
        original = self._as_encoded(original, device)

        # 1) "Corrupted" embeddings (Transformer input)
        emb_in = self.embedder(masked)                 # (B, L, d)
        # 2) "Pure" embeddings (target) — never backpropagated through, so the
        #    graph is not built for them at all
        with torch.no_grad():
            emb_target = self.embedder(original)       # (B, L, d)

        # 3) Pass through Transformer
        unobserved = self.embedder.unobserved(masked) if self.transformer.mode == "mae" else None
        encoded = self.transformer(emb_in, unobserved=unobserved)  # (B, L, d)

        # 4) Boolean mask of where [MASK] existed, resolved at encoding time
        #    → shape (B, L‑1)   (ignoring CLS at column 0)
        mask_tensor = masked.masked_positions

        # 5) Select only masked positions (flatten)
        enc_sel  = self._prediction(encoded[:, 1:, :][mask_tensor])  # (N_mask, d)
        tgt_sel  = self._target(emb_target[:, 1:, :][mask_tensor])   # (N_mask, d)
        #enc_sel = nn.functional.normalize(enc_sel, dim=-1)
        #tgt_sel = nn.functional.normalize(tgt_sel, dim=-1)
        if enc_sel.numel() == 0:          # no [MASK] in the batch
            return torch.tensor(0., device=device, requires_grad=True), {}

        # 6) Loss = MSE between vectors
        loss = nn.functional.mse_loss(enc_sel, tgt_sel)

        # The metric is returned as a detached tensor rather than a Python float so
        # that reading it does not force a device synchronisation on every batch.
        return loss, {"mse_embedding": loss.detach()}

    def _prediction(self, encoded: torch.Tensor) -> torch.Tensor:
        """What the transformer says at the masked cells, as the loss reads it."""
        return encoded

    def _target(self, clean: torch.Tensor) -> torch.Tensor:
        """The clean embeddings of the masked cells, as the loss reads them."""
        return clean


class NormalizedEmbeddingPretrainer(TridentPretrainer):
    """The embedding objective with a layer-normalised target and a predictor head (ADR 0011).

    Regressing raw embeddings lets the loss fall when the embeddings merely change scale,
    so a falling loss says nothing about what the encoder learned (critique F-13-1).
    Normalising each target cell over its dimensions fixes the scale, and the predictor
    keeps the transformer's own output out of the target's space, as masked-feature
    predictors such as data2vec do. The target stays detached.
    """

    def __init__(self, embedder: TabularEmbedder, transformer: TabularTransformerEncoder):
        super().__init__(embedder, transformer)
        self.predictor = nn.Sequential(
            nn.Linear(self.d_model, self.d_model),
            nn.GELU(),
            nn.Linear(self.d_model, self.d_model),
        )

    def _prediction(self, encoded: torch.Tensor) -> torch.Tensor:
        return self.predictor(encoded)

    def _target(self, clean: torch.Tensor) -> torch.Tensor:
        return nn.functional.layer_norm(clean, (self.d_model,))


class EmaTargetPretrainer(NormalizedEmbeddingPretrainer):
    """The normalised objective with an EMA teacher as the target (T13; data2vec, BYOL, SMART).

    The target of a masked cell is no longer its own input embedding but what a slowly moving
    copy of the encoder (embedder and transformer, decay ``EMA_DECAY``) says at that cell when it
    sees the clean row, layer-normalised. The student keeps the predictor head. The teacher is
    never trained by the optimiser: ``copy_teacher`` sets it to the student once, after weight
    initialisation, and ``update_teacher`` moves it after every optimiser step.
    """

    EMA_DECAY = 0.996  # SMART's decay (wiki ``references/smart-paper``)

    def __init__(self, embedder: TabularEmbedder, transformer: TabularTransformerEncoder):
        super().__init__(embedder, transformer)
        self.teacher_embedder = copy.deepcopy(embedder).requires_grad_(False)
        self.teacher_transformer = copy.deepcopy(transformer).requires_grad_(False)

    def _pairs(self) -> list[tuple[nn.Module, nn.Module]]:
        return [(self.teacher_embedder, self.embedder), (self.teacher_transformer, self.transformer)]

    @torch.no_grad()
    def copy_teacher(self) -> None:
        for teacher, student in self._pairs():
            teacher.load_state_dict(student.state_dict())

    @torch.no_grad()
    def update_teacher(self) -> None:
        for teacher, student in self._pairs():
            for t, s in zip(teacher.parameters(), student.parameters()):
                t.mul_(self.EMA_DECAY).add_(s.detach(), alpha=1.0 - self.EMA_DECAY)

    def forward(self, masked, original):
        device = next(self.parameters()).device
        masked = self._as_encoded(masked, device)
        original = self._as_encoded(original, device)
        encoded = _contextual(self.embedder, self.transformer, masked)
        with torch.no_grad():
            # The teacher runs in eval mode (no dropout) whatever the student's mode.
            was_training = self.teacher_transformer.training
            self.teacher_embedder.eval()
            self.teacher_transformer.eval()
            target = _contextual(self.teacher_embedder, self.teacher_transformer, original)
            self.teacher_embedder.train(was_training)
            self.teacher_transformer.train(was_training)
        mask_tensor = masked.masked_positions
        enc_sel = self._prediction(encoded[:, 1:, :][mask_tensor])
        tgt_sel = self._target(target[:, 1:, :][mask_tensor])
        if enc_sel.numel() == 0:
            return torch.tensor(0., device=device, requires_grad=True), {}
        loss = nn.functional.mse_loss(enc_sel, tgt_sel)
        return loss, {"mse_embedding": loss.detach()}


@dataclass(frozen=True)
class DecodedCells:
    """What the decoder would fill every cell of a batch with.

    ``categorical_ids`` are the column's own LabelEncoder ids, so a caller compares them
    with target ids and decodes them with ``inverse_transform`` without knowing that the
    heads score a narrower space than the vocabulary.
    """

    categorical_ids: torch.Tensor  # (n_categorical, batch) long
    numerical_values: torch.Tensor  # (n_numerical, batch) float, scaled space
    # How sure the head was of the category it chose, for a reader judging a preview.
    categorical_confidence: torch.Tensor  # (n_categorical, batch) float


class TridentDecoder(nn.Module):
    """Reconstructs actual cell values from the encoder's output at each column.

    One head per column, so no two columns share parameters. A categorical head scores
    only the column's real categories: ``[MASK]``, ``[NULL]`` and the missing-value
    placeholder live in the vocabulary but are never a legitimate answer, so they are
    excluded from the output space rather than merely discouraged.

    The excluded ids are looked up through the column's encoder, never assumed: classes
    are sorted, so the special tokens land at different positions in every column.
    """

    # Registered as buffers in __init__.
    _class_index: torch.Tensor
    _class_valid: torch.Tensor
    _vocabulary_start: torch.Tensor
    _local_of_all: torch.Tensor
    # Registered only when ``sw_weight > 0``.
    _sw_along: torch.Tensor
    _sw_slot: torch.Tensor
    # Registered only under ``numerical_head="hl_gauss"`` (``hl_gauss_support``), saved with the model.
    hl_edges: torch.Tensor
    hl_centres: torch.Tensor
    hl_bins_used: torch.Tensor
    hl_smooth: torch.Tensor
    # Built only under ``row_attention`` other than ``none``.
    row_attention: CrossRowAttention

    def __init__(
        self,
        embedder: TabularEmbedder,
        transformer: TabularTransformerEncoder,
        lambda_num: float = 1.0,
        batched_heads: bool = False,
        sw_weight: float = 0.0,
        huber_delta: float = 0.0,
        numerical_head: str = "mse",
        hl_bins: int = 64,
        hl_values: np.ndarray | None = None,
        row_attention: str = "none",
    ):
        super().__init__()
        self.embedder = embedder
        self.transformer = transformer
        self.lambda_num = lambda_num
        # ``ROW_ATTENTION``: ``none``, every run before it, reads each row alone. ``axial_context`` puts a
        # ``CrossRowAttention`` over training-fold rows between the first encoder layer and the rest (``_encode``),
        # built last so that everything before it draws exactly as under ``none``, which builds nothing more.
        # ``axial_context_ungated`` is the same layer without its two residual gates.
        if row_attention not in ("none", "axial_context", "axial_context_ungated"):
            raise ValueError(f"Unknown row attention {row_attention!r}")
        if row_attention != "none" and (transformer.mode != "full" or transformer.blocked_key is not None):
            raise ValueError("ROW_ATTENTION axial_context needs ENCODER_MODE full and no blocked key")
        self.row_mode = row_attention
        # ``NUMERICAL_HEAD hl_gauss``: each numerical head scores ``hl_bins`` bins fitted on ``hl_values``, the scaled
        # training values (columns, rows), and is trained by cross-entropy with an HL-Gauss target; it fills a cell
        # with the expected bin centre. ``mse``, every run before it, is the scalar head on the squared error.
        self.numerical_head = numerical_head
        if numerical_head == "hl_gauss":
            if hl_values is None:
                raise ValueError("NUMERICAL_HEAD hl_gauss needs the training values its bins are fitted on")
            if huber_delta > 0:
                raise ValueError("NUMERICAL_HEAD hl_gauss has no squared error for DECODE_HUBER_DELTA to replace")
            for name, array in hl_gauss_support(hl_values, hl_bins).items():
                self.register_buffer(f"hl_{name}", torch.from_numpy(array))
        elif numerical_head != "mse":
            raise ValueError(f"Unknown numerical head {numerical_head!r}")
        # ``--decode_sw_weight`` (imputation-protocol/73): the weight on a sliced Wasserstein term between the
        # batch's rows as filled and as true, in training only; 0, every run before it, adds nothing at all.
        self.sw_weight = sw_weight
        # ``--decode_huber_delta`` (imputation-protocol/99): above 0, the numerical term is twice the Huber loss at
        # this delta, which is the squared error inside it and linear beyond; 0, every run before it, is the MSE.
        self.huber_delta = huber_delta
        # Apply the per-column heads as a few batched operations instead of one small
        # kernel per column (``--decoder_heads batched``). The same parameters and the same
        # arithmetic, regrouped, so it differs from the per-column path in rounding only.
        self.batched_heads = batched_heads
        # ``FOLD_PREPROCESSING fold``: a held-out row's category outside the training vocabulary is
        # encoded as [MASK], whose head position is -1; such a target adds nothing to the loss (it still
        # counts in the mean's denominator). -100, PyTorch's default, everywhere else: no change.
        self._ignored = -1 if embedder.unseen_as_mask else -100

        self.categorical_heads = nn.ModuleDict()
        for column, key in zip(embedder.categorical_columns, embedder.categorical_keys):
            encoder = embedder.label_encoders[column]
            excluded = {
                int(index)
                for token, index in zip(encoder.classes_, range(len(encoder.classes_)))
                if token in NON_CATEGORY_TOKENS
            }
            valid_ids = torch.tensor(
                [index for index in range(len(encoder.classes_)) if index not in excluded],
                dtype=torch.long,
            )
            self.register_buffer(f"valid_ids_{key}", valid_ids, persistent=False)
            # Vocabulary id -> position in this head's output, and -1 for the excluded
            # tokens, which can never be a target because masking never hides a null.
            local_of = torch.full((len(encoder.classes_),), -1, dtype=torch.long)
            local_of[valid_ids] = torch.arange(len(valid_ids))
            self.register_buffer(f"local_of_{key}", local_of, persistent=False)
            self.categorical_heads[key] = nn.Linear(embedder.dimensao, len(valid_ids))

        # For the batched heads: every categorical head's rows laid end to end, so a cell of
        # column c reads its logits at ``_class_index[c]``, the slots past the column's own
        # classes masked out; and every column's vocabulary-to-head map laid end to end,
        # starting at ``_vocabulary_start[c]``. Derived from the heads, never saved.
        sizes = [len(getattr(self, f"valid_ids_{key}")) for key in embedder.categorical_keys]
        widest = max(sizes, default=0)
        class_index = torch.zeros((len(sizes), widest), dtype=torch.long)
        class_valid = torch.zeros((len(sizes), widest), dtype=torch.bool)
        start = 0
        for column, size in enumerate(sizes):
            class_index[column, :size] = torch.arange(start, start + size)
            class_valid[column, :size] = True
            start += size
        self.register_buffer("_class_index", class_index, persistent=False)
        self.register_buffer("_class_valid", class_valid, persistent=False)
        maps = [getattr(self, f"local_of_{key}") for key in embedder.categorical_keys]
        self.register_buffer(
            "_local_of_all",
            torch.cat(maps) if maps else torch.zeros(0, dtype=torch.long),
            persistent=False,
        )
        self.register_buffer(
            "_vocabulary_start",
            torch.tensor([0] + [len(m) for m in maps[:-1]], dtype=torch.long).cumsum(0)
            if maps
            else torch.zeros(0, dtype=torch.long),
            persistent=False,
        )
        if sw_weight > 0:
            self._register_sliced(embedder, class_index.shape[1])

        # The embedder's input MLP in reverse, one per column, so no two columns share
        # parameters. Output is a scalar in the same scaled space the embedder consumed,
        # or under ``hl_gauss`` one logit per bin, read by ``_numerical_output``.
        # ``hl_gauss`` scores its bins straight from the context, as a categorical head does: a HIDDEN_DIM-wide
        # bottleneck (16 by default) in front of 64 bins would cap what the distribution can express.
        self.numerical_heads = nn.ModuleDict(
            {
                key: nn.Linear(embedder.dimensao, hl_bins)
                if numerical_head == "hl_gauss"
                else nn.Sequential(
                    nn.Linear(embedder.dimensao, embedder.hidden_dim),
                    nn.ReLU(),
                    nn.Linear(embedder.hidden_dim, 1),
                )
                for key in embedder.numerical_keys
            }
        )
        if row_attention != "none":
            layer = cast(EncoderLayer, transformer.layers[0])
            self.row_attention = CrossRowAttention(
                embedder.dimensao, layer.mha.num_heads, layer.dropout1.p,
                "gelu" if isinstance(layer.ffn.activation, nn.GELU) else "relu",
                gated=row_attention == "axial_context",
            )
            # The evaluation bank (``set_row_context``) and its first-layer states, cached per weight state. Plain
            # attributes, never in ``state_dict``; ``train``/``eval`` and ``load_state_dict`` drop the cache.
            self._bank: EncodedTable | None = None
            self._bank_states: tuple[torch.Tensor, torch.Tensor] | None = None

    def set_row_context(self, bank: EncodedTable) -> None:
        """``axial_context``: the fixed rows every evaluation reads, drawn from the training fold only."""
        if self.row_mode == "none":
            raise ValueError("Only ROW_ATTENTION axial_context reads a row context")
        self._bank, self._bank_states = bank, None

    def train(self, mode: bool = True) -> "TridentDecoder":
        if self.row_mode != "none":
            self._bank_states = None
        return super().train(mode)

    def load_state_dict(self, state_dict, strict: bool = True, assign: bool = False):
        if self.row_mode != "none":
            self._bank_states = None
        return super().load_state_dict(state_dict, strict=strict, assign=assign)

    def _first_layer(self, encoded: EncodedTable) -> torch.Tensor:
        layer = self.transformer.layers[0]
        return cast(torch.Tensor, layer(self.transformer.pre_norm(self.embedder(encoded)), None))

    def _context_states(self, context: EncodedTable | None) -> tuple[torch.Tensor, torch.Tensor]:
        """The context rows after the first encoder layer, and (Bc, 1 + C) True where a row does not observe a
        position, read from the tokens shown (a [MASK] or [NULL]; never [CLS]). In training the caller must pass
        rows drawn outside the batch: the bank could hold the batch's own rows."""
        if context is not None:
            return self._first_layer(context), self.embedder.unobserved(context)
        if self.training:
            raise ValueError("ROW_ATTENTION axial_context trains with a context batch drawn outside the batch")
        if self._bank is None:
            raise ValueError("ROW_ATTENTION axial_context needs set_row_context before evaluating")
        if self._bank_states is None:
            with torch.no_grad():
                self._bank_states = (self._first_layer(self._bank), self.embedder.unobserved(self._bank))
        return self._bank_states

    def _register_sliced(self, embedder: TabularEmbedder, widest: int) -> None:
        """What the sliced term needs, fixed for the run and never saved: ``sw_score``'s row layout (decoding.py's
        ``_sliced_rows``: the numbers, then per categorical column one slot per vocabulary id, shifted by one past a
        slot for an id outside it), the layout slot of each head's class k, and 512 unit directions drawn from
        their own stream, seed 1 so a run selecting by ``sw_score`` (seed 0) is not read along its training's."""
        self._sw_sizes = [len(embedder.label_encoders[column].classes_) for column in embedder.categorical_columns]
        start = len(embedder.numerical_columns)
        slots = torch.zeros((len(self._sw_sizes), widest), dtype=torch.long)
        self._sw_block_start = []
        for column, (key, size) in enumerate(zip(embedder.categorical_keys, self._sw_sizes)):
            valid_ids = getattr(self, f"valid_ids_{key}")
            slots[column, : len(valid_ids)] = start + valid_ids + 1
            self._sw_block_start.append(start)
            start += size + 1
        self._sw_width = start
        drawn = np.random.default_rng(1).normal(size=(SLICED_DIRECTIONS, start))
        along = torch.tensor((drawn / np.linalg.norm(drawn, axis=1, keepdims=True)).T, dtype=torch.float32)
        self.register_buffer("_sw_along", along, persistent=False)
        self.register_buffer("_sw_slot", slots, persistent=False)

    def _sliced_term(self, targets, numerical, categorical) -> torch.Tensor:
        """sqrt(width) times the sliced 1-Wasserstein distance between the rows holding a hidden cell as the model
        fills them and as they truly are. ``numerical`` is (rows, column, predicted value) and ``categorical`` (rows,
        column, probabilities over the head's classes, zero past them) of every hidden cell. A real gap holds the
        same value on both sides. Every write lands on its own position, so the term is deterministic on CUDA."""
        num_rows, num_columns, num_values = numerical
        cat_rows, cat_columns, probabilities = categorical
        touched = torch.unique(torch.cat([num_rows, cat_rows]))
        parts = [torch.nan_to_num(targets.num_values[:, touched].T.float())]
        for column, size in enumerate(self._sw_sizes):
            ids = targets.cat_indices[column, touched]
            ids = torch.where((ids >= 0) & (ids < size), ids + 1, torch.zeros_like(ids))
            parts.append(nn.functional.one_hot(ids, size + 1).float() / math.sqrt(2.0))
        true = torch.cat(parts, dim=1)
        at_num, at_cat = torch.searchsorted(touched, num_rows), torch.searchsorted(touched, cat_rows)
        # each hidden category's one-hot cleared, then its probabilities written at its classes' slots
        ids = targets.cat_indices[cat_columns, cat_rows]
        block = torch.tensor(self._sw_block_start, dtype=torch.long, device=true.device)[cat_columns]
        sizes = torch.tensor(self._sw_sizes, dtype=torch.long, device=true.device)[cat_columns]
        true_slot = block + torch.where((ids >= 0) & (ids < sizes), ids + 1, torch.zeros_like(ids))
        filled = true.index_put((at_cat, true_slot), torch.zeros_like(true_slot, dtype=true.dtype))
        valid = self._class_valid[cat_columns]
        cell_rows = at_cat.unsqueeze(1).expand_as(valid)[valid]
        filled = filled.index_put(
            (torch.cat([at_num, cell_rows]), torch.cat([num_columns, self._sw_slot[cat_columns][valid]])),
            torch.cat([num_values.float(), probabilities[valid].float() / math.sqrt(2.0)]),
        )
        gaps = torch.sort(filled @ self._sw_along, dim=0).values - torch.sort(true @ self._sw_along, dim=0).values
        return math.sqrt(self._sw_width) * gaps.abs().mean()

    def _with_sliced(self, loss, metrics, targets, numerical, categorical) -> tuple[torch.Tensor, dict]:
        """The loss with the sliced term added; a kind with no hidden cell is passed as None."""
        none = targets.cat_indices.new_zeros(0)
        numerical = numerical or (none, none, targets.num_values.new_zeros(0))
        categorical = categorical or (none, none, targets.num_values.new_zeros((0, self._class_valid.shape[1])))
        term = self._sliced_term(targets, numerical, categorical)
        metrics["sliced"] = term.detach()
        return loss + self.sw_weight * term, metrics

    def _numerical_sums(self, predicted, expected, logits=None, columns=None) -> tuple[torch.Tensor, torch.Tensor]:
        """The hidden cells' summed squared error, which the ``mse`` metric reports whatever the loss, and the summed
        numerical loss: the same tensor at ``huber_delta`` 0, so every run before the flag computes exactly as it did.
        Under ``hl_gauss`` the loss is the cross-entropy of ``logits`` (cells, bins) with the cells' HL-Gauss targets,
        ``columns`` (cells,) naming each cell's numerical column."""
        squared = nn.functional.mse_loss(predicted, expected, reduction="sum")
        if logits is not None:
            valid = self._hl_valid(columns)
            log_probabilities = logits.log_softmax(-1).masked_fill(~valid, 0.0)  # a padded bin's -inf, times 0
            return squared, -(self._hl_target(expected, columns) * log_probabilities).sum()
        if self.huber_delta == 0:
            return squared, squared
        return squared, 2 * nn.functional.huber_loss(predicted, expected, reduction="sum", delta=self.huber_delta)

    def _hl_valid(self, columns: torch.Tensor) -> torch.Tensor:
        """(cells, bins): which of each cell's column's bins are real, not padding."""
        positions = torch.arange(self.hl_centres.shape[1], device=columns.device)
        return positions < self.hl_bins_used[columns].unsqueeze(-1)

    def _hl_target(self, expected: torch.Tensor, columns: torch.Tensor) -> torch.Tensor:
        """(cells, bins) HL-Gauss targets (Imani & White 2018): a Gaussian at each true value, sigma 0.75 times the
        width of the bin holding it, integrated over each bin and renormalised over the support; one-hot on a column
        of few distinct values. A value outside the training support (a held-out row's) counts as its nearest end."""
        edges = self.hl_edges[columns]  # (cells, bins + 1)
        lower, upper = edges[:, :-1], edges[:, 1:]
        valid = self._hl_valid(columns)
        top = edges.gather(1, self.hl_bins_used[columns].unsqueeze(1)).squeeze(1)
        value = torch.minimum(torch.maximum(expected, edges[:, 0]), top)
        holding = ((value.unsqueeze(-1) >= lower) & valid).sum(-1) - 1
        sigma = HL_SIGMA_RATIO * (upper - lower).gather(1, holding.unsqueeze(1))
        cdf = torch.special.ndtr((edges - value.unsqueeze(-1)) / sigma)
        mass = (cdf[:, 1:] - cdf[:, :-1]) * valid
        smooth = mass / mass.sum(-1, keepdim=True)
        one_hot = nn.functional.one_hot(holding, lower.shape[1]).to(smooth.dtype)
        return torch.where(self.hl_smooth[columns].unsqueeze(-1), smooth, one_hot)

    def _numerical_output(self, out: torch.Tensor, columns: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor | None]:
        """A numerical head's (cells, outputs) output as (the fill in the scaled space, the masked logits or None).
        Under ``hl_gauss`` the fill is the expected bin centre, so every reader of a prediction gets a number."""
        if self.numerical_head == "mse":
            return out.squeeze(-1), None
        logits = out.masked_fill(~self._hl_valid(columns), float("-inf"))
        return (logits.softmax(-1) * self.hl_centres[columns]).sum(-1), logits

    def _encode(self, data, row_context: EncodedTable | None = None) -> torch.Tensor:
        """Contextual output for every column token, dropping the [CLS] position.

        Under ``axial_context`` the rows of ``data`` read those of ``row_context`` (or the bank's, when it is None in
        eval) and never each other's: the only cross-row step takes its keys from the context alone.
        """
        if self.row_mode == "none":
            return _contextual(self.embedder, self.transformer, data)[:, 1:, :]
        encoded = self._as_encoded(data, self.embedder.cls_token.device)
        states, blocked = self._context_states(row_context)
        if row_context is None and not self.training and len(encoded) > ROW_CHUNK:
            return torch.cat([self._encode(encoded[start : start + ROW_CHUNK]) for start in range(0, len(encoded), ROW_CHUNK)])
        h = self.row_attention(self._first_layer(encoded), states, blocked)
        for layer in self.transformer.layers[1:]:
            h = layer(h, None)
        return cast(torch.Tensor, self.transformer.final_norm(h))[:, 1:, :]

    def forward(self, hidden, targets, row_context: EncodedTable | None = None) -> tuple[torch.Tensor, dict]:
        """Reconstruction loss over the cells hidden from the model.

        ``hidden`` is the corrupted view whose ``masked_positions`` say which cells were
        taken away; ``targets`` is the clean view holding their true values. A cell the
        model can already see carries no loss, so a batch with nothing hidden is free.
        """
        device = next(self.parameters()).device
        hidden = self._as_encoded(hidden, device)
        targets = self._as_encoded(targets, device)
        context = self._encode(hidden, row_context)
        mask = hidden.masked_positions  # (batch, n_columns), categorical then numerical
        # Which rows each column hides, from one nonzero over the batch and one host read of
        # the per-column counts. Indexing a column by those rows selects the same cells in
        # the same ascending order as indexing it by its boolean mask, which would stop to
        # synchronise with the device twice per column to size its result.
        rows, columns = mask.nonzero(as_tuple=True)
        hidden_per_column: list[int] = torch.bincount(columns, minlength=mask.shape[1]).tolist()
        if self.batched_heads and all(hidden_per_column):
            # A head with no hidden cell must get no gradient at all, as on the per-column
            # path, or AdamW would still decay and move it. So a batch that leaves a column
            # out (a short last batch, usually) takes the per-column path below.
            return self._batched_loss(context, mask, targets, device)
        rows_by_column = torch.split(rows[torch.argsort(columns, stable=True)], hidden_per_column)
        sliced = self.sw_weight > 0 and self.training
        filled: dict[str, list[torch.Tensor]] = (
            {name: [] for name in ("num_rows", "num_columns", "num_values", "cat_rows", "cat_columns", "probabilities")} if sliced else {}
        )

        categorical_loss = torch.zeros((), device=device)
        categorical_cells = 0
        for index, key in enumerate(self.embedder.categorical_keys):
            if hidden_per_column[index] == 0:
                continue
            hidden_rows = rows_by_column[index]
            logits = self.categorical_heads[key](context[hidden_rows, index, :])
            local_of = getattr(self, f"local_of_{key}")
            expected = local_of[targets.cat_indices[index][hidden_rows]]
            categorical_loss = categorical_loss + nn.functional.cross_entropy(
                logits, expected, reduction="sum", ignore_index=self._ignored
            )
            categorical_cells += hidden_per_column[index]
            if sliced:
                filled["cat_rows"].append(hidden_rows)
                filled["cat_columns"].append(torch.full_like(hidden_rows, index))
                widest = self._class_valid.shape[1]
                filled["probabilities"].append(nn.functional.pad(logits.softmax(-1), (0, widest - logits.shape[1])))

        numerical_loss = torch.zeros((), device=device)
        numerical_squared = torch.zeros((), device=device)
        numerical_cells = 0
        offset = len(self.embedder.categorical_keys)
        for index, key in enumerate(self.embedder.numerical_keys):
            if hidden_per_column[offset + index] == 0:
                continue
            hidden_rows = rows_by_column[offset + index]
            column = torch.full_like(hidden_rows, index)
            predicted, logits = self._numerical_output(
                self.numerical_heads[key](context[hidden_rows, offset + index, :]), column
            )
            expected = targets.num_values[index][hidden_rows]
            squared, column_loss = self._numerical_sums(predicted, expected, logits, column)
            numerical_squared = numerical_squared + squared
            numerical_loss = numerical_loss + column_loss
            numerical_cells += hidden_per_column[offset + index]
            if sliced:
                filled["num_rows"].append(hidden_rows)
                filled["num_columns"].append(column)
                filled["num_values"].append(predicted)

        if categorical_cells == 0 and numerical_cells == 0:
            return torch.zeros((), device=device, requires_grad=True), {}

        # Each kind is averaged over its own hidden cells, so a table dominated by one
        # kind cannot drown the other's term.
        loss = torch.zeros((), device=device)
        metrics: dict[str, torch.Tensor] = {}
        if categorical_cells:
            categorical_mean = categorical_loss / categorical_cells
            loss = loss + categorical_mean
            metrics["cross_entropy"] = categorical_mean.detach()
        if numerical_cells:
            loss = loss + self.lambda_num * (numerical_loss / numerical_cells)
            metrics["mse"] = (numerical_squared / numerical_cells).detach()
            if self.numerical_head == "hl_gauss":
                metrics["hl_cross_entropy"] = (numerical_loss / numerical_cells).detach()
        if sliced:
            flat = {name: torch.cat(parts) if parts else None for name, parts in filled.items()}
            return self._with_sliced(
                loss, metrics, targets,
                (flat["num_rows"], flat["num_columns"], flat["num_values"]) if numerical_cells else None,
                (flat["cat_rows"], flat["cat_columns"], flat["probabilities"]) if categorical_cells else None,
            )
        return loss, metrics

    def _batched_loss(self, context, mask, targets, device) -> tuple[torch.Tensor, dict]:
        """The per-column loss, with every head applied at once to the cells it is asked for.

        Each hidden cell reads its own column's weights by indexing the stacked heads, so a
        table with C columns costs a constant number of kernel launches instead of a few per
        column. Categorical logits past a column's own classes are -inf, which leaves the
        cross-entropy over its classes unchanged.
        """
        n_categorical = len(self.embedder.categorical_keys)
        categorical_loss = torch.zeros((), device=device)
        numerical_loss = numerical_squared = torch.zeros((), device=device)
        rows, columns = mask[:, :n_categorical].nonzero(as_tuple=True)
        # what the sliced term reads, only when it is on; None for a kind with no column
        sliced = self.sw_weight > 0 and self.training
        categorical = numerical = None
        categorical_cells = int(rows.numel())
        if categorical_cells:
            heads = [cast(nn.Linear, self.categorical_heads[key]) for key in self.embedder.categorical_keys]
            weight = torch.cat([head.weight for head in heads])  # (all classes, d)
            bias = torch.cat([head.bias for head in heads])
            slots = self._class_index[columns]  # (cells, widest)
            logits = torch.bmm(weight[slots], context[rows, columns, :].unsqueeze(-1)).squeeze(-1)
            logits = (logits + bias[slots]).masked_fill(~self._class_valid[columns], float("-inf"))
            vocabulary_ids = torch.stack(list(targets.cat_indices))[columns, rows]
            expected = self._local_of_all[self._vocabulary_start[columns] + vocabulary_ids]
            categorical_loss = nn.functional.cross_entropy(logits, expected, reduction="sum", ignore_index=self._ignored)
            if sliced:
                categorical = (rows, columns, logits.softmax(-1))  # a padded slot's -inf gives exactly 0
        rows, columns = mask[:, n_categorical:].nonzero(as_tuple=True)
        numerical_cells = int(rows.numel())
        if numerical_cells:
            cells = context[rows, n_categorical + columns, :].unsqueeze(-1)  # (cells, d, 1)
            bin_logits = None
            if self.numerical_head == "mse":
                mlps = [cast(nn.Sequential, self.numerical_heads[key]) for key in self.embedder.numerical_keys]
                first = [cast(nn.Linear, mlp[0]) for mlp in mlps]
                second = [cast(nn.Linear, mlp[2]) for mlp in mlps]
                first_weight = torch.stack([layer.weight for layer in first])  # (C, hidden, d)
                first_bias = torch.stack([layer.bias for layer in first])  # (C, hidden)
                hidden_units = torch.relu(
                    torch.bmm(first_weight[columns], cells).squeeze(-1) + first_bias[columns]
                )
                second_weight = torch.stack([layer.weight for layer in second]).squeeze(1)  # (C, hidden)
                second_bias = torch.stack([layer.bias for layer in second]).squeeze(-1)  # (C,)
                predicted = (hidden_units * second_weight[columns]).sum(-1) + second_bias[columns]
            else:
                heads = [cast(nn.Linear, self.numerical_heads[key]) for key in self.embedder.numerical_keys]
                bins_weight = torch.stack([layer.weight for layer in heads])  # (C, bins, d)
                bins_bias = torch.stack([layer.bias for layer in heads])  # (C, bins)
                out = torch.bmm(bins_weight[columns], cells).squeeze(-1) + bins_bias[columns]
                predicted, bin_logits = self._numerical_output(out, columns)
            expected_values = torch.stack(list(targets.num_values))[columns, rows]
            numerical_squared, numerical_loss = self._numerical_sums(predicted, expected_values, bin_logits, columns)
            if sliced:
                numerical = (rows, columns, predicted)

        if categorical_cells == 0 and numerical_cells == 0:
            return torch.zeros((), device=device, requires_grad=True), {}
        loss = torch.zeros((), device=device)
        metrics: dict[str, torch.Tensor] = {}
        if categorical_cells:
            categorical_mean = categorical_loss / categorical_cells
            loss = loss + categorical_mean
            metrics["cross_entropy"] = categorical_mean.detach()
        if numerical_cells:
            loss = loss + self.lambda_num * (numerical_loss / numerical_cells)
            metrics["mse"] = (numerical_squared / numerical_cells).detach()
            if self.numerical_head == "hl_gauss":
                metrics["hl_cross_entropy"] = (numerical_loss / numerical_cells).detach()
        if sliced:
            return self._with_sliced(loss, metrics, targets, numerical, categorical)
        return loss, metrics

    def _as_encoded(self, data, device) -> EncodedTable:
        return data if isinstance(data, EncodedTable) else self.embedder.encode(data, device)

    def predict(self, data, row_context: EncodedTable | None = None) -> DecodedCells:
        """Fill every cell of the batch, in the column's own vocabulary."""
        encoded = self._encode(data, row_context)
        categorical_ids = []
        categorical_confidence = []
        for index, key in enumerate(self.embedder.categorical_keys):
            logits = self.categorical_heads[key](encoded[:, index, :])
            valid_ids = getattr(self, f"valid_ids_{key}")
            chosen = logits.argmax(dim=-1)
            categorical_ids.append(valid_ids[chosen])
            categorical_confidence.append(
                logits.softmax(dim=-1).gather(1, chosen.unsqueeze(1)).squeeze(1)
            )
        offset = len(self.embedder.categorical_keys)
        every_row = torch.zeros(encoded.shape[0], dtype=torch.long, device=encoded.device)
        numerical_values = [
            self._numerical_output(self.numerical_heads[key](encoded[:, offset + index, :]), every_row + index)[0]
            for index, key in enumerate(self.embedder.numerical_keys)
        ]
        rows = encoded.shape[0]
        return DecodedCells(
            categorical_ids=_stack(categorical_ids, rows, torch.long, encoded.device),
            numerical_values=_stack(numerical_values, rows, torch.float32, encoded.device),
            categorical_confidence=_stack(
                categorical_confidence, rows, torch.float32, encoded.device
            ),
        )


class TridentModel(nn.Module):
    """
    Unified model for the classification task:
      1) Generates tabular embeddings (TabularEmbedder).
      2) Passes through Transformer encoders (TabularTransformerEncoder).
      3) Takes [CLS] and passes it through a linear layer for classification (nn.Linear).
    """
    def __init__(self, embedder, transformer, num_labels=2, class_weights=None):
        """
        Parameters
        ----------
        embedder : TabularEmbedder
            Responsible for generating embeddings (dimensao = d_model).
        transformer : TabularTransformerEncoder
            Bidirectional transformer encoder.
        num_labels : int
            Number of classes for classification. If 2 => binary.
        class_weights : torch.Tensor, optional
            Class weights for CrossEntropy, if you want to handle imbalance.
        """
        super().__init__()
        self.embedder = embedder
        self.transformer = transformer
        self.num_labels = num_labels
        
        self.classifier = nn.Sequential(
            nn.Linear(embedder.dimensao, embedder.dimensao // 2),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(embedder.dimensao // 2, num_labels),
        )
        
        # Store class weights if provided
        if class_weights is not None:
            self.register_buffer('class_weights', class_weights)
        else:
            self.class_weights = None
    
    def forward(self, data, labels=None):
        """
        data : pd.DataFrame or EncodedTable
            Input rows (possibly masked/null, but in fine-tuning usually without mask).
        labels : Tensor (optional), shape (batch_size,) with true classes, 
                 if we want to calculate CrossEntropy loss.

        Returns
        -------
        logits : torch.Tensor
            shape (batch_size, num_labels)
        loss (optional) : torch.Tensor
            If 'labels' is provided, also returns the CrossEntropyLoss.
        """
        encoded_output = _contextual(self.embedder, self.transformer, data)  # (batch_size, seq_len, d_model)
        
        # Extract [CLS], which is at encoded_output[:, 0, :]
        cls_representation = encoded_output[:, 0, :]  # (batch_size, d_model)
        
        # Final classification
        logits = self.classifier(cls_representation)  # (batch_size, num_labels)
        
        loss = None
        if labels is not None:
            # If we have class weights, apply them in CrossEntropy
            if self.class_weights is not None:
                criterion = nn.CrossEntropyLoss(weight=self.class_weights)
            else:
                criterion = nn.CrossEntropyLoss()
            loss = criterion(logits, labels)
            return logits, loss
        
        return logits 