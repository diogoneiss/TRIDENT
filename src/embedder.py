import re
from dataclasses import dataclass
from typing import cast

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.preprocessing import LabelEncoder

from .utils import split_numeric_and_special

# ``NUMERICAL_EMBEDDING periodic``: frequencies per column (Gorishniy et al. 2022, PLR).
PERIODIC_FREQUENCIES = 16


def _sanitize(column: str) -> str:
    """Reduce a column name to a valid ModuleDict/ParameterDict key."""
    return re.sub(r'[^a-zA-Z0-9_]', '_', column)


def as_category_strings(column) -> np.ndarray:
    """Stringify a categorical column with every kind of missing value collapsed to one.

    ``astype(str)`` renders pandas' missing sentinels differently: ``NaN`` becomes
    ``"nan"``, ``None`` becomes ``"None"``, ``NaT`` becomes ``"NaT"``. Left alone they
    would become distinct categories with distinct embeddings, so a frame built in code
    would disagree with the same frame read from a CSV. Reading a CSV only ever yields
    ``NaN``, so collapsing to ``"nan"`` keeps every existing run byte for byte while
    making the representation single-valued for both training tasks.
    """
    return column.where(column.notna(), np.nan).astype(str).to_numpy()


@dataclass(frozen=True)
class EncodedTable:
    """A whole DataFrame converted to tensors once, then sliced per batch.

    The per-column tensors are stored feature-major (n_columns, n_rows) so that a
    batch slice keeps each individual column contiguous, exactly like the per-batch
    tensors this replaces. ``masked_positions`` is row-major because the
    pre-training loss indexes it by row.
    """

    cat_indices: torch.Tensor       # (n_categorical, n_rows)  long
    num_values: torch.Tensor        # (n_numerical, n_rows)    float32
    mask_flags: torch.Tensor        # (n_numerical, n_rows)    bool
    null_flags: torch.Tensor        # (n_numerical, n_rows)    bool
    masked_positions: torch.Tensor  # (n_rows, n_categorical + n_numerical) bool
    # C15's A2 (``src/training/c15_inputs.py``): which numerical cells hold an imputer's fill, read by
    # the value MLP as a second input. None, the default, everywhere else.
    fill_flags: torch.Tensor | None = None  # (n_numerical, n_rows) bool

    def __len__(self) -> int:
        return self.masked_positions.shape[0]

    def __getitem__(self, index) -> "EncodedTable":
        """Select rows with a slice or an index tensor, keeping the layout."""
        return EncodedTable(
            cat_indices=self.cat_indices[:, index],
            num_values=self.num_values[:, index],
            mask_flags=self.mask_flags[:, index],
            null_flags=self.null_flags[:, index],
            masked_positions=self.masked_positions[index],
            fill_flags=None if self.fill_flags is None else self.fill_flags[:, index],
        )


class EpochMasker:
    """An epoch's fresh mask over a frame encoded once, without going back through pandas.

    The training loops re-roll their masks every epoch, and encoding the masked DataFrame
    each time was a quarter to a third of a pre-training epoch on tables with many categorical
    columns. The mask is drawn by the same ``draw_dynamic_mask`` ``preprocess_table`` calls,
    so the global random stream moves exactly as before, and applied to the tensors of the
    frame with its nulls as ``[NULL]``: a hidden categorical cell becomes its column's
    ``[MASK]`` id, a hidden numerical cell a zero with its mask flag. The result equals
    ``encode(preprocess_table(frame, p_base))`` tensor for tensor.
    """

    def __init__(
        self, embedder: "TabularEmbedder", frame, device, weights: np.ndarray | None = None,
        row_rates: tuple[float, float] | None = None,
    ) -> None:
        from .utils import preprocess_table

        # C15's A2: the frame holds fills plus one gap column per numerical column. The mask is drawn
        # over the feature columns with the real gaps as nulls, exactly as A1's would be, so
        # pre-training never hides a fill and its holes match A1's draw for draw.
        shape = embedder.gap_pattern(frame) if embedder.indicator_channel else frame
        self._null_values = shape.isnull().to_numpy()
        # Per-cell weights in frame order for ``draw_weighted_mask`` (E65); None draws uniformly,
        # through ``draw_dynamic_mask``, exactly as before.
        self._weights = weights
        # ``MASK_RULE row``: (min, max) of each row's hiding rate, drawn by ``draw_row_mask``; None
        # keeps the rules above. The two are exclusive (``Hyperparameters`` refuses row with propensity).
        if weights is not None and row_rates is not None:
            raise ValueError("MASK_RULE row does not support DECODE_MASK_WEIGHTING propensity")
        self._row_rates = row_rates
        self._base = embedder.encode(preprocess_table(frame.copy(), fine_tunning=True), device)
        columns = list(embedder.categorical_columns) + list(embedder.numerical_columns)
        self._order = np.array([shape.columns.get_loc(column) for column in columns], dtype=np.int64)
        self._n_categorical = len(embedder.categorical_columns)
        self._mask_ids = torch.tensor(
            [int(embedder.label_encoders[column].transform(["[MASK]"])[0]) for column in embedder.categorical_columns],
            dtype=torch.long,
            device=device,
        )
        self._device = device

    def draw(self, p_base: float) -> "EncodedTable":
        from .utils import draw_dynamic_mask, draw_row_mask, draw_weighted_mask

        if self._row_rates is not None:
            dynamic_mask = draw_row_mask(self._null_values, *self._row_rates)
        elif self._weights is None:
            dynamic_mask = draw_dynamic_mask(self._null_values, p_base)
        else:
            dynamic_mask = draw_weighted_mask(self._null_values, p_base, self._weights)
        return self.apply(dynamic_mask)

    def apply(self, dynamic_mask: np.ndarray) -> "EncodedTable":
        """The frame with these cells hidden, as ``draw`` hides the cells it draws.

        ``dynamic_mask`` is (rows, columns) in the frame's column order. T36's re-masking passes
        hide cells drawn from their own stream through here.
        """
        positions = torch.tensor(dynamic_mask[:, self._order], dtype=torch.bool, device=self._device)
        categorical = positions[:, : self._n_categorical].t()
        numerical = positions[:, self._n_categorical :].t()
        base = self._base
        return EncodedTable(
            cat_indices=torch.where(categorical, self._mask_ids.unsqueeze(1), base.cat_indices),
            num_values=torch.where(numerical, torch.zeros((), dtype=base.num_values.dtype, device=self._device), base.num_values),
            mask_flags=numerical,
            null_flags=base.null_flags,
            masked_positions=positions,
            fill_flags=base.fill_flags,
        )


class TabularEmbedder(nn.Module):
    """
    Class that encapsulates the creation of embeddings for tabular data:
      - Categorical columns: Uses nn.Embedding + LabelEncoder (with [MASK]/[NULL])
      - Numerical columns: MLP + special embeddings for [MASK] and [NULL]
      - [CLS] token + Positional Embedding
    """
    _lookup_offsets: torch.Tensor  # registered as a buffer in __init__

    def __init__(self, df, categorical_columns, numerical_columns,
                 dimensao=4, hidden_dim=32, batched_lookup=False, indicator_channel=False, unseen_as_mask=False,
                 numerical_embedding="linear", ple_bins=16):
        super().__init__()
        # ``FOLD_PREPROCESSING fold``: the vocabulary comes from a fold's training rows, so ``encode``
        # reads a category outside it as the column's [MASK]. Off, the default, an unseen category
        # raises in the LabelEncoder exactly as before.
        self.unseen_as_mask = unseen_as_mask
        # C15's A2: each numerical column's value MLP reads (value, filled) instead of the value alone.
        # Off, the default, builds and computes exactly what it did before.
        self.indicator_channel = indicator_channel
        # ``EMBEDDING_LOOKUP batched`` (T06): the categorical columns' tables are read with one
        # gather over their rows laid end to end, instead of one lookup a column. The same
        # parameters and the same forward values; the backward sums each row's gradient in a
        # different order, so it differs from the per-column path in rounding only.
        self.batched_lookup = batched_lookup

        self.categorical_columns = categorical_columns
        self.numerical_columns = numerical_columns
        self.dimensao = dimensao
        self.hidden_dim = hidden_dim

        # Store original column names and their sanitized versions for ModuleDict keys
        self.column_to_key = {}
        for col in self.numerical_columns:
            # Replace invalid characters with underscore for module names
            self.column_to_key[col] = _sanitize(col)

        # Sanitized keys resolved once, so forward() never runs a regex per batch.
        self.categorical_keys = [_sanitize(col) for col in self.categorical_columns]
        self.numerical_keys = [self.column_to_key[col] for col in self.numerical_columns]
        for kind, columns, keys in (
            ("categorical", self.categorical_columns, self.categorical_keys),
            ("numerical", self.numerical_columns, self.numerical_keys),
        ):
            if len(set(keys)) != len(keys):
                seen: dict[str, str] = {}
                for column, key in zip(columns, keys):
                    if key in seen:
                        raise ValueError(
                            f"{kind} columns {seen[key]!r} and {column!r} both reduce to the "
                            f"module key {key!r}; rename one of them so each column keeps its "
                            f"own parameters."
                        )
                    seen[key] = column

        # -----------------------
        # 1) LabelEncoders
        #    (including [MASK] and [NULL] in the vocabulary of each categorical column)
        # -----------------------
        self.label_encoders = {}
        for col in self.categorical_columns:
            le = LabelEncoder()

            # Collect original categories + special tokens
            orig_vals = np.unique(as_category_strings(df[col]))
            special_tokens = ["[MASK]", "[NULL]"]
            categories = np.unique(np.concatenate([orig_vals, special_tokens]))

            # Fit with everything (original values + [MASK], [NULL])
            le.fit(categories)
            self.label_encoders[col] = le

        # -----------------------
        # 2) Categorical Embeddings
        # -----------------------
        self.num_categories = {
            col: len(self.label_encoders[col].classes_)
            for col in self.categorical_columns
        }

        self.embedding_layers = nn.ModuleDict({
            key: nn.Embedding(self.num_categories[col], self.dimensao)
            for col, key in zip(self.categorical_columns, self.categorical_keys)
        })
        # Where each column's rows start in the tables laid end to end, for the batched lookup.
        # A buffer that is never saved and draws nothing, so the state dict and the seeded
        # initialisation stay as they were.
        sizes = [self.num_categories[col] for col in self.categorical_columns]
        self.register_buffer(
            "_lookup_offsets",
            torch.tensor([0] + sizes[:-1], dtype=torch.long).cumsum(0) if sizes else torch.zeros(0, dtype=torch.long),
            persistent=False,
        )

        # -----------------------
        # 3) MLP for Numerical columns
        # -----------------------
        # ``NUMERICAL_EMBEDDING`` (Gorishniy et al. 2022): ``linear``, the default, is the value MLP
        # below, built exactly as before. ``ple`` and ``periodic`` replace it with an encoding of the
        # value and one Linear per column to ``dimensao``; ``HIDDEN_DIM`` then sizes the decoder only.
        self.numerical_embedding = numerical_embedding
        if numerical_embedding != "linear" and indicator_channel:
            raise ValueError(f"NUMERICAL_EMBEDDING {numerical_embedding} does not support C15's indicator channel")
        if numerical_embedding == "linear":
            self.mlp_layers = nn.ModuleDict({
                self.column_to_key[col]: nn.Sequential(
                    nn.Linear(2 if indicator_channel else 1, hidden_dim),
                    nn.ReLU(),
                    nn.Linear(hidden_dim, dimensao)
                ) for col in self.numerical_columns
            })
        elif numerical_embedding == "ple":
            self._register_ple(df, ple_bins)
            self.numerical_projection = nn.ModuleDict(
                {key: nn.Linear(ple_bins, dimensao) for key in self.numerical_keys}
            )
        elif numerical_embedding == "periodic":
            # PLR-lite: trainable frequencies, N(0, 1); a Parameter, so the Xavier pass leaves them alone.
            # shortcut: k and sigma are fixed at the paper's small-model values; make them keys if a run needs them.
            self.periodic_frequencies = nn.Parameter(torch.randn(len(self.numerical_columns), PERIODIC_FREQUENCIES))
            self.numerical_projection = nn.ModuleDict(
                {key: nn.Linear(2 * PERIODIC_FREQUENCIES, dimensao) for key in self.numerical_keys}
            )
        else:
            raise ValueError(f"Unknown numerical embedding {numerical_embedding!r}")

        # -----------------------
        # 4) Special Embeddings for Numerical columns
        # -----------------------
        self.special_embeddings = nn.ParameterDict()
        for col in self.numerical_columns:
            safe_key = self.column_to_key[col]
            self.special_embeddings[f"{safe_key}_mask"] = nn.Parameter(torch.randn(dimensao))
            self.special_embeddings[f"{safe_key}_null"] = nn.Parameter(torch.randn(dimensao))

        # -----------------------
        # 5) [CLS] Token
        # -----------------------
        self.cls_token = nn.Parameter(torch.randn(dimensao))
        # Per device, the [NULL] and [MASK] ids of every categorical column, for ``gaps_as_mask``.
        self._gap_token_ids: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}

        # -----------------------
        # 6) Positional Embedding
        # -----------------------
        self.n_tokens = len(self.categorical_columns) + len(self.numerical_columns)
        self.pos_embedding_layer = nn.Embedding(self.n_tokens + 1, self.dimensao)

    def _register_ple(self, df, bins: int) -> None:
        """PLE's bin edges: per numerical column, ``bins + 1`` quantiles of the observed values of ``df``,
        the rows this embedder is built from (a fold's training rows under ``FOLD_PREPROCESSING fold``).

        Repeated quantiles (a discrete or constant column) collapse, so a column may use fewer bins; the
        rest are padding that encodes to 0. Saved with the model, since the weights mean nothing without them.
        """
        lower = np.zeros((len(self.numerical_columns), bins), dtype=np.float32)
        width = np.ones_like(lower)
        used = np.zeros(len(self.numerical_columns), dtype=np.int64)
        for index, column in enumerate(self.numerical_columns):
            values = pd.to_numeric(df[column], errors="coerce").to_numpy(dtype=float)
            values = values[np.isfinite(values)]
            # unique after the float32 cast, so no bin is empty in the dtype it is computed in
            edges = np.unique(np.quantile(values, np.linspace(0, 1, bins + 1)).astype(np.float32)) if values.size else np.zeros(1, np.float32)
            if len(edges) < 2:  # a constant (or empty) column: one bin of width 1 from its value
                edges = np.array([edges[0], edges[0] + 1], dtype=np.float32)
            lower[index, : len(edges) - 1] = edges[:-1]
            width[index, : len(edges) - 1] = np.diff(edges)
            used[index] = len(edges) - 1
        self.register_buffer("ple_lower", torch.from_numpy(lower))
        self.register_buffer("ple_width", torch.from_numpy(width))
        self.register_buffer("ple_bins_used", torch.from_numpy(used))

    def _encoded_numbers(self, values: torch.Tensor) -> torch.Tensor:
        """(C, B) values to (C, B, d) tokens through ``NUMERICAL_EMBEDDING`` ple or periodic."""
        x = values.unsqueeze(-1)  # (C, B, 1)
        if self.numerical_embedding == "ple":
            lower, width = cast(torch.Tensor, self.ple_lower), cast(torch.Tensor, self.ple_width)
            ratio = (x - lower.unsqueeze(1)) / width.unsqueeze(1)  # (C, B, bins)
            position = torch.arange(ratio.shape[-1], device=ratio.device)
            last = (cast(torch.Tensor, self.ple_bins_used) - 1).view(-1, 1, 1)
            # The paper's PLE: a bin wholly below the value reads 1, wholly above it 0, the one holding
            # it the fraction covered; the first bin extends below the lowest edge, the last above the highest.
            ratio = torch.where(position == 0, ratio, ratio.clamp_min(0))
            ratio = torch.where(position == last, ratio, ratio.clamp_max(1))
            features = ratio * (position <= last)
        else:
            angles = 2 * torch.pi * self.periodic_frequencies.unsqueeze(1) * x  # (C, B, k)
            features = torch.cat([torch.sin(angles), torch.cos(angles)], dim=-1)
        layers = [cast(nn.Linear, self.numerical_projection[key]) for key in self.numerical_keys]
        weight = torch.stack([layer.weight for layer in layers])  # (C, d, features)
        bias = torch.stack([layer.bias for layer in layers])  # (C, d)
        tokens = torch.baddbmm(bias.unsqueeze(1), features, weight.transpose(1, 2))
        return torch.relu(tokens) if self.numerical_embedding == "periodic" else tokens

    def _gap_ids(self, device) -> tuple[torch.Tensor, torch.Tensor]:
        """Per device, the (``[NULL]``, ``[MASK]``) ids of every categorical column, as (n_cat, 1) columns."""
        if str(device) not in self._gap_token_ids:
            null_token, mask_token = (
                torch.tensor(
                    [int(self.label_encoders[column].transform([token])[0]) for column in self.categorical_columns],
                    dtype=torch.long,
                    device=device,
                ).unsqueeze(1)
                for token in ("[NULL]", "[MASK]")
            )
            self._gap_token_ids[str(device)] = (null_token, mask_token)
        return self._gap_token_ids[str(device)]

    def unobserved(self, encoded: "EncodedTable") -> torch.Tensor:
        """(B, 1 + columns) True where ``forward`` puts a [MASK] or [NULL] token, [CLS] never; read from the
        tokens shown, not ``masked_positions``, which ``gaps_as_mask`` and scoring selections leave apart."""
        null_ids, mask_ids = self._gap_ids(encoded.cat_indices.device)
        categorical = (encoded.cat_indices == null_ids) | (encoded.cat_indices == mask_ids)
        numerical = encoded.mask_flags | encoded.null_flags
        cls = torch.zeros(1, numerical.shape[1], dtype=torch.bool, device=numerical.device)
        return torch.cat([cls, categorical, numerical]).t()

    def hidden_keys(self, encoded: "EncodedTable") -> torch.Tensor:
        """(B, 1 + columns) True where ``forward`` puts a [MASK] token, [CLS] never: the positions ``DECODER_MODE
        null_query`` lets no attention read. From the tokens shown, as ``unobserved``; a [NULL] stays a key."""
        _, mask_ids = self._gap_ids(encoded.cat_indices.device)
        categorical = encoded.cat_indices == mask_ids
        cls = torch.zeros(1, encoded.mask_flags.shape[1], dtype=torch.bool, device=encoded.mask_flags.device)
        return torch.cat([cls, categorical, encoded.mask_flags]).t()

    def gaps_as_mask(self, encoded: "EncodedTable") -> "EncodedTable":
        """The same table with every real gap shown as its column's ``[MASK]``.

        ADR 0004 shows a gap as ``[NULL]``; the decode stage may show it as ``[MASK]`` instead,
        the token the induced scoring presents every gap as, so that it trains on the row shape
        it is scored in (``DECODE_GAP_TOKEN``). Only what the model sees changes: a categorical
        gap takes the column's ``[MASK]`` id, a numerical one its mask flag. ``masked_positions``
        is left alone, because a gap has no truth and must never enter the loss.
        """
        null_ids, mask_ids = self._gap_ids(encoded.cat_indices.device)
        cat_indices = encoded.cat_indices
        if len(self.categorical_columns):
            cat_indices = torch.where(cat_indices == null_ids, mask_ids, cat_indices)
        return EncodedTable(
            cat_indices=cat_indices,
            num_values=encoded.num_values,
            mask_flags=encoded.mask_flags | encoded.null_flags,
            null_flags=torch.zeros_like(encoded.null_flags),
            masked_positions=encoded.masked_positions,
            fill_flags=encoded.fill_flags,
        )

    def holes_as_null(self, encoded: "EncodedTable") -> "EncodedTable":
        """C1's arm T: the same table with every pre-training hole shown as its column's ``[NULL]``.

        The mirror of ``gaps_as_mask``: a categorical hole takes the column's ``[NULL]`` id, a
        numerical one its null flag, and ``masked_positions`` is left alone, so the loss still
        reads exactly the holes (the hole record stays apart from the token shown).
        """
        null_ids, mask_ids = self._gap_ids(encoded.cat_indices.device)
        cat_indices = encoded.cat_indices
        if len(self.categorical_columns):
            cat_indices = torch.where(cat_indices == mask_ids, null_ids, cat_indices)
        return EncodedTable(
            cat_indices=cat_indices,
            num_values=encoded.num_values,
            mask_flags=torch.zeros_like(encoded.mask_flags),
            null_flags=encoded.null_flags | encoded.mask_flags,
            masked_positions=encoded.masked_positions,
            fill_flags=encoded.fill_flags,
        )

    def gap_pattern(self, df):
        """C15's A2: the feature columns with each filled cell back to NaN, the gap columns dropped."""
        from .training.c15_inputs import GAP_PREFIX

        features = df[[c for c in df.columns if not str(c).startswith(GAP_PREFIX)]].copy()
        for column in self.numerical_columns:
            features[column] = features[column].mask(df[GAP_PREFIX + column].astype(bool))
        return features

    def encode(self, df, device=None) -> EncodedTable:
        """
        Convert a whole DataFrame into the tensors ``forward`` consumes.

        Doing this once per frame instead of once per mini-batch is what makes the
        training loop tensor-native: the pandas work, the LabelEncoder lookups and
        the host-to-device copies all stop scaling with the number of batches.
        """
        if device is None:
            device = self.cls_token.device
        n_rows = len(df)

        # 1) Categorical columns -> one (n_categorical, n_rows) index matrix.
        if self.categorical_columns:
            cat_array = np.empty((len(self.categorical_columns), n_rows), dtype=np.int64)
            for index, col in enumerate(self.categorical_columns):
                values = as_category_strings(df[col])
                if self.unseen_as_mask:
                    values = np.where(np.isin(values, self.label_encoders[col].classes_), values, "[MASK]")
                cat_array[index] = self.label_encoders[col].transform(values)
            cat_indices = torch.tensor(cat_array, dtype=torch.long, device=device)
        else:
            cat_indices = torch.zeros((0, n_rows), dtype=torch.long, device=device)

        # 2) Numerical columns -> values plus [MASK]/[NULL] flags.
        numeric_values, mask_flags, null_flags = split_numeric_and_special(
            df, self.numerical_columns, device=device
        )

        # 3) [MASK] positions in categorical-then-numerical order, for the
        #    pre-training reconstruction loss.
        columns = list(self.categorical_columns) + list(self.numerical_columns)
        masked_array = np.zeros((n_rows, len(columns)), dtype=bool)
        for index, col in enumerate(columns):
            masked_array[:, index] = (df[col] == "[MASK]").to_numpy()

        fill_flags = None
        if self.indicator_channel:
            from .training.c15_inputs import GAP_PREFIX

            fill_flags = torch.tensor(
                np.stack([df[GAP_PREFIX + col].to_numpy(dtype=float) for col in self.numerical_columns]) > 0.5,
                dtype=torch.bool,
                device=device,
            )
        return EncodedTable(
            cat_indices=cat_indices,
            num_values=numeric_values.t(),
            mask_flags=mask_flags.t(),
            null_flags=null_flags.t(),
            masked_positions=torch.tensor(masked_array, dtype=torch.bool, device=device),
            fill_flags=fill_flags,
        )

    def forward(self, data):
        """
        For each row, generates the resulting embedding:
          1) Transforms each categorical column into indices and passes through nn.Embedding.
          2) For each numerical column:
               - If it's a real value, pass through MLP.
               - If it's [MASK], use the special "mask" embedding.
               - If it's [NULL], use the special "null" embedding.
          3) Stack the embeddings of all columns (categorical+numerical) into
             (batch_size, n_tokens, dimension) and insert [CLS] at the top.
          4) Add the positional embedding, returning shape
             (batch_size, n_tokens+1, dimension).

        ``data`` is either a pandas DataFrame or an already encoded ``EncodedTable``.
        """
        dev = self.cls_token.device
        encoded = data if isinstance(data, EncodedTable) else self.encode(data, dev)

        token_groups = []

        # =============== #
        # 1) EMBEDDINGS OF CATEGORICAL COLUMNS
        # =============== #
        if self.categorical_keys and self.batched_lookup:
            # (n_categorical, batch) ids shifted to each column's rows, read in one gather:
            # (batch, n_categorical, d), as the per-column stack below gives it.
            table = torch.cat([cast(nn.Embedding, self.embedding_layers[key]).weight for key in self.categorical_keys])
            ids = torch.stack(list(encoded.cat_indices)) + self._lookup_offsets[:, None]
            token_groups.append(nn.functional.embedding(ids.t(), table))
        elif self.categorical_keys:
            token_groups.append(
                torch.stack(
                    [
                        self.embedding_layers[key](encoded.cat_indices[index])
                        for index, key in enumerate(self.categorical_keys)
                    ],
                    dim=1,
                )
            )

        # =============== #
        # 2) EMBEDDINGS OF NUMERICAL COLUMNS
        # =============== #
        # Each numerical column owns a Linear(1 -> hidden) / ReLU / Linear(hidden -> d)
        # MLP. The parameters stay per column, but they are gathered and applied as one
        # batched operation, so a table with C numerical columns costs a constant number
        # of kernel launches instead of 2 * C of them.
        if self.numerical_keys and self.numerical_embedding != "linear":
            numerical = self._encoded_numbers(encoded.num_values)
        elif self.numerical_keys:
            mlps = [cast(nn.Sequential, self.mlp_layers[key]) for key in self.numerical_keys]
            first = [cast(nn.Linear, mlp[0]) for mlp in mlps]
            second = [cast(nn.Linear, mlp[2]) for mlp in mlps]
            first_bias = torch.stack([layer.bias for layer in first])
            second_weight = torch.stack([layer.weight for layer in second])
            second_bias = torch.stack([layer.bias for layer in second])

            # The first layer takes a single scalar per column, so it is a plain
            # broadcast multiply-add rather than a matrix product.
            values = encoded.num_values.unsqueeze(-1)                     # (C, B, 1)
            if self.indicator_channel:
                # C15's A2: a second scalar, 1 where the value is an imputer's fill.
                weights = torch.stack([layer.weight for layer in first])  # (C, hidden, 2)
                assert encoded.fill_flags is not None, "an A2 table must be encoded with its gap columns"
                flags = encoded.fill_flags.to(values.dtype).unsqueeze(-1)  # (C, B, 1)
                hidden = torch.relu(
                    values * weights[:, :, 0].unsqueeze(1) + flags * weights[:, :, 1].unsqueeze(1)
                    + first_bias.unsqueeze(1)
                )                                                         # (C, B, hidden)
            else:
                first_weight = torch.stack([layer.weight for layer in first]).squeeze(-1)
                hidden = torch.relu(
                    values * first_weight.unsqueeze(1) + first_bias.unsqueeze(1)
                )                                                         # (C, B, hidden)
            numerical = torch.baddbmm(
                second_bias.unsqueeze(1), hidden, second_weight.transpose(1, 2)
            )                                                             # (C, B, d)

        if self.numerical_keys:
            # Select the special embedding wherever the cell was [MASK] or [NULL],
            # otherwise the MLP output. The three cases are mutually exclusive, so
            # this is the same choice the old scatter-by-index version made, minus
            # the three device-to-host synchronisations it needed per column.
            mask_embeddings = torch.stack(
                [self.special_embeddings[f"{key}_mask"] for key in self.numerical_keys]
            )
            null_embeddings = torch.stack(
                [self.special_embeddings[f"{key}_null"] for key in self.numerical_keys]
            )
            numerical = torch.where(
                encoded.mask_flags.unsqueeze(-1),
                mask_embeddings.unsqueeze(1),
                torch.where(
                    encoded.null_flags.unsqueeze(-1),
                    null_embeddings.unsqueeze(1),
                    numerical,
                ),
            )
            token_groups.append(numerical.transpose(0, 1))                # (B, C, d)

        # =============== #
        # 3) INSERT [CLS] TOKEN
        # =============== #
        final_embeddings = (
            token_groups[0] if len(token_groups) == 1 else torch.cat(token_groups, dim=1)
        )
        batch_size = final_embeddings.shape[0]

        cls_token_expanded = self.cls_token.unsqueeze(0).unsqueeze(1).expand(batch_size, 1, self.dimensao)
        final_embeddings = torch.cat([cls_token_expanded, final_embeddings], dim=1)

        # =============== #
        # 4) ADD POSITIONAL EMBEDDING
        # =============== #
        # Every row uses positions 0..seq_len-1, so the table is sliced and
        # broadcast instead of gathered once per row.
        seq_len = final_embeddings.shape[1]
        pos_embeds = self.pos_embedding_layer.weight[:seq_len].unsqueeze(0)

        final_embeddings = final_embeddings + pos_embeds

        return final_embeddings
