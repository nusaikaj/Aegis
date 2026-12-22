"""Feature definitions and the shared preprocessing pipeline for Aegis.

Every model in the project uses the same preprocessor, so results are comparable:
one-hot encoding for the categorical features and log(1 + x) followed by
standardisation for the numeric features.
"""
import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

TARGETS = ["label", "attack_cat"]
CATEGORICAL = ["proto", "service", "state"]

# One feature from each pair with |Pearson r| > 0.98 in the cleaned training data
REDUNDANT = ["ct_ftp_cmd", "sloss", "dloss", "dwin"]

# Time-to-live features: a suspected testbed artefact (see the TTL ablation)
TTL = ["sttl", "dttl", "ct_state_ttl"]


def numeric_columns(df, drop_ttl=False):
    """Numeric model inputs: every column that is not categorical, a target, an id or redundant."""
    skip = set(CATEGORICAL + TARGETS + REDUNDANT + ["id", "in_train"])
    if drop_ttl:
        skip |= set(TTL)
    return [c for c in df.columns if c not in skip]


def make_preprocessor(num_cols, min_frequency=50):
    """One-hot encode categoricals (rare and unseen values -> 'infrequent'); log1p + scale numerics."""
    return ColumnTransformer([
        ("cat", OneHotEncoder(handle_unknown="infrequent_if_exist",
                              min_frequency=min_frequency, sparse_output=False), CATEGORICAL),
        ("num", Pipeline([("log", FunctionTransformer(np.log1p)),
                          ("scale", StandardScaler())]), num_cols),
    ])


def feature_names(fitted_preprocessor, num_cols):
    """Names of the transformed columns (FunctionTransformer has no names of its own)."""
    cat = list(fitted_preprocessor.named_transformers_["cat"].get_feature_names_out(CATEGORICAL))
    return cat + list(num_cols)
