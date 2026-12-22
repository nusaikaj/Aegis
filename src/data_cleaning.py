"""Data-quality audit and cleaning for UNSW-NB15.

Steps used in the project:
1. remove exact duplicate records,
2. resolve label conflicts (same features, different attack category) by majority label,
3. flag test records whose features also appear in training (train-test overlap),
4. recode the hidden missing value "-" in `service` as "none".
"""
import pandas as pd


def feature_columns(df):
    return [c for c in df.columns if c not in ("id", "label", "attack_cat", "in_train")]


def audit(train):
    """Return the counts reported in the data-quality section."""
    cols = feature_columns(train)
    dup = train.duplicated(subset=cols + ["attack_cat"], keep="first")
    conflicts = (train.groupby(cols)["attack_cat"].nunique() > 1).sum()
    return {
        "rows": len(train),
        "duplicates": int(dup.sum()),
        "duplicates_by_class": train.loc[dup, "attack_cat"].value_counts().to_dict(),
        "label_conflict_patterns": int(conflicts),
        "service_dash": int((train["service"] == "-").sum()),
    }


def deduplicate(train):
    """Keep one row per feature pattern, with the attack category it carries most often."""
    cols = feature_columns(train)
    counts = train.groupby(cols + ["attack_cat"]).size().reset_index(name="n")
    clean = (counts.sort_values("n", ascending=False)
                   .drop_duplicates(subset=cols)
                   .drop(columns="n")
                   .reset_index(drop=True))
    clean["label"] = (clean["attack_cat"] != "Normal").astype(int)
    return clean


def flag_overlap(train, test):
    """Boolean Series: True where a test row's features also appear in the training data."""
    cols = feature_columns(train)
    keys = set(map(tuple, train[cols].astype(str).values))
    return test[cols].astype(str).apply(tuple, axis=1).isin(keys)


def recode_service(df):
    df = df.copy()
    df["service"] = df["service"].replace("-", "none")
    return df


def clean_partitions(train, test):
    """Full cleaning: returns (train_clean, test_clean) with an `in_train` flag on the test set."""
    overlap = flag_overlap(train, test)
    train_clean = recode_service(deduplicate(train.drop(columns=["id"], errors="ignore")))
    test_clean = recode_service(test.drop(columns=["id"], errors="ignore"))
    test_clean["in_train"] = overlap.values
    return train_clean, test_clean
