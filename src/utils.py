import numpy as np
import torch
import random
from sklearn.model_selection import train_test_split

GLOBAL_SEED = 42

def set_global_seed(seed: int = GLOBAL_SEED):
    """
    Sets the global seed to ensure reproducibility
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        
def preprocess_table(data, null_token="[NULL]", p_base=0.15, fine_tunning=False):
    """
    Preprocesses the table to replace null values with the `[NULL]` token,
    applies dynamic masking with adjusted probability and ensures that:
        - At least one mask is randomly applied per row (if not in fine-tuning mode).
        - The dynamic mask doesn't overlap with null values (doesn't mask already null positions).

    Parameters
    ----------
    data : pd.DataFrame
        Original data table.
    null_token : str
        Token to replace null values (default = "[NULL]").
    p_base : float
        Base probability for dynamic masking.
    fine_tunning : bool
        Defines if it's pre-training or fine-tuning:
          - If False, we actually mask with probability p_base.
          - If True, we don't mask anything (only replace nulls with [NULL]).

    Returns
    -------
    masked_data : pd.DataFrame
        Resulting DataFrame containing `[NULL]` and `[MASK]` tokens.
    """
    # Create a boolean matrix indicating null values
    null_matrix = data.isnull()

    # Replace null values with the `[NULL]` token
    processed_data = data.mask(null_matrix, null_token)

    if not fine_tunning:
        dynamic_mask = draw_dynamic_mask(null_matrix.to_numpy(), p_base)
        # Apply the mask
        masked_data = processed_data.mask(dynamic_mask, "[MASK]")
        return masked_data
    else:
        # If we're in fine-tuning mode, we don't randomly mask
        # We just return with [NULL] in place of nulls
        return processed_data


def draw_dynamic_mask(null_values: np.ndarray, p_base: float) -> np.ndarray:
    """Which cells ``preprocess_table`` hides, drawn from the global numpy stream.

    ``null_values`` is the frame's (rows, columns) null matrix. Every seeded result depends on
    the draws below, so their count, order and arguments must not change; ``EpochMasker``
    (``src/embedder.py``) draws through here too, which is what keeps it exact.
    """
    # Calculate the proportion of null values per row
    prop_nulls = null_values.sum(axis=1) / null_values.shape[1]

    # Adjust the dynamic masking probability based on the proportion of nulls
    # Example: if a row has 30% nulls, then p_base * (1 - 0.3) => 70% of p_base
    p_dynamic = p_base * (1 - prop_nulls[:, None])

    # Generate a random matrix and apply the dynamic mask
    dynamic_mask = np.random.rand(*null_values.shape) < p_dynamic

    # Avoid masking values that are already null
    dynamic_mask[null_values] = False

    # Ensure each row has at least one masked value
    no_mask_rows = ~dynamic_mask.any(axis=1)
    # One conversion for the whole frame, rather than a pandas row lookup per affected
    # row: at p_base 0.05 on 45k rows that lookup was 94% of this loop's cost (backlog
    # P1). The np.random.choice calls below keep their count, order and arguments, so
    # the seeded draw sequence does not move and published results stand.
    for i in np.where(no_mask_rows)[0]:
        non_null_indices = np.where(~null_values[i])[0]
        if len(non_null_indices) > 0:
            random_index = np.random.choice(non_null_indices)
            dynamic_mask[i, random_index] = True
    # Already a boolean array; asarray only states the type, it neither copies nor draws.
    return np.asarray(dynamic_mask, dtype=bool)

def draw_weighted_mask(null_values: np.ndarray, p_base: float, weights: np.ndarray) -> np.ndarray:
    """``draw_dynamic_mask`` with each cell's probability multiplied by its weight (E65).

    The same draws in the same order: one uniform matrix, then one uniform choice per row left
    without a mask, as there. A cell's probability is clipped at 1. With every weight 1 the mask is
    ``draw_dynamic_mask``'s, draw for draw. ``weights`` is (rows, columns) like ``null_values``.
    """
    prop_nulls = null_values.sum(axis=1) / null_values.shape[1]
    p_dynamic = np.minimum(p_base * (1 - prop_nulls[:, None]) * weights, 1.0)
    dynamic_mask = np.random.rand(*null_values.shape) < p_dynamic
    dynamic_mask[null_values] = False
    no_mask_rows = ~dynamic_mask.any(axis=1)
    for i in np.where(no_mask_rows)[0]:
        non_null_indices = np.where(~null_values[i])[0]
        if len(non_null_indices) > 0:
            random_index = np.random.choice(non_null_indices)
            dynamic_mask[i, random_index] = True
    return np.asarray(dynamic_mask, dtype=bool)


def draw_row_mask(null_values: np.ndarray, rate_min: float, rate_max: float) -> np.ndarray:
    """``MASK_RULE row``: each row hides its observed cells at its own rate ~ U(rate_min, rate_max).

    From the global numpy stream, in this order: one rate per row, one uniform matrix, then one
    uniform choice per row with an observed cell and none hidden (it is hidden, as in
    ``draw_dynamic_mask``), then one per row with two or more observed cells and all hidden (it is
    shown again, so the row keeps some context). A missing cell is never hidden.
    """
    rows, columns = null_values.shape
    rates = np.asarray(np.random.uniform(rate_min, rate_max, size=rows))
    mask = (np.random.rand(rows, columns) < rates[:, None]) & ~null_values
    observed = (~null_values).sum(axis=1)
    for i in np.where((observed > 0) & ~mask.any(axis=1))[0]:
        mask[i, np.random.choice(np.where(~null_values[i])[0])] = True
    for i in np.where((observed >= 2) & (mask.sum(axis=1) == observed))[0]:
        mask[i, np.random.choice(np.where(~null_values[i])[0])] = False
    return np.asarray(mask, dtype=bool)


def split_numeric_and_special(df, numerical_columns, device='cuda'):
    """
    Separates real numerical values from special tokens `[MASK]` and `[NULL]`.

    Parameters
    ----------
    df : pd.DataFrame
        DataFrame that already contains [MASK] and [NULL] tokens in numerical columns.
    numerical_columns : list
        List of columns considered numerical.
    device : str
        'cuda' or 'cpu', depending on where the tensor will run.

    Returns
    -------
    numeric_values : torch.FloatTensor
        Tensor (n_rows, n_num_cols) with numerical values (0.0 where there are special tokens).
    mask_flags : torch.BoolTensor
        Tensor (n_rows, n_num_cols) with True where there's `[MASK]`.
    null_flags : torch.BoolTensor
        Tensor (n_rows, n_num_cols) with True where there's `[NULL]`.
    """
    n_rows = len(df)
    n_columns = len(numerical_columns)

    # Built column-major, then transposed, so every single-column slice of the
    # returned tensors stays contiguous.
    numeric_array = np.zeros((n_columns, n_rows), dtype=np.float64)
    mask_array = np.zeros((n_columns, n_rows), dtype=bool)
    null_array = np.zeros((n_columns, n_rows), dtype=bool)

    for index, col in enumerate(numerical_columns):
        col_data = df[col].to_numpy()  # Can be float or string "[MASK]" or "[NULL]"
        if col_data.dtype == object:
            is_mask = col_data == "[MASK]"
            is_null = col_data == "[NULL]"
            mask_array[index] = is_mask
            null_array[index] = is_null
            # astype() applies float() per element, so non-numeric junk still raises.
            numeric_array[index] = np.where(is_mask | is_null, 0.0, col_data).astype(np.float64)
        else:
            # No special tokens can be present in a purely numeric column.
            numeric_array[index] = col_data.astype(np.float64)

    # Convert to tensors and transpose to (n_rows, n_num_cols)
    numeric_values = torch.tensor(numeric_array, dtype=torch.float32, device=device).T
    mask_flags     = torch.tensor(mask_array,    dtype=torch.bool,   device=device).T
    null_flags     = torch.tensor(null_array,    dtype=torch.bool,   device=device).T

    return numeric_values, mask_flags, null_flags

def create_pretrain_datasets(df, categorical_columns, numerical_columns,
                            p_base=0.15, test_size=0.1, random_state=42):
    """
    Example function that:
      1) Splits train/val (e.g., 90/10)
      2) Generates masked DF (df_masked) and original DF (df_original).
      3) Returns (df_train_original, df_train_masked, df_val_original, df_val_masked).

    This allows us to perform pre-training, comparing df_masked and df_original.
    """
    df_train, df_val = train_test_split(df, test_size=test_size, random_state=random_state)
    df_train = df_train.reset_index(drop=True)
    df_val   = df_val.reset_index(drop=True)
    
    # Generate masked versions (with p_base=0.15)
    df_train_masked = preprocess_table(df_train.copy(), p_base=p_base, fine_tunning=False)
    df_val_masked   = preprocess_table(df_val.copy(),   p_base=p_base, fine_tunning=False)
    
    # df_train and df_val are the "original" versions
    return df_train, df_train_masked, df_val, df_val_masked 