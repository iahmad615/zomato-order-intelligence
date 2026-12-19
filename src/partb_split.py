
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split


BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data" / "processed"

RANDOM_STATE = 42


def load_partb_splits():
    """
    Use the official Part A train/test IDs.

    Validation is created only from Part A training data.
    The official Part A test set remains untouched.
    """

    clean = pd.read_csv(DATA_DIR / "clean_orders.csv")
    part_a_train = pd.read_csv(DATA_DIR / "train_orders.csv")
    part_a_test = pd.read_csv(DATA_DIR / "test_orders.csv")

    for name, frame in [
        ("clean_orders", clean),
        ("Part A train", part_a_train),
        ("Part A test", part_a_test),
    ]:
        if "order_id" not in frame.columns:
            raise ValueError(f"{name} is missing order_id.")

        if frame["order_id"].duplicated().any():
            raise ValueError(f"{name} contains duplicate order IDs.")

    train_ids = set(part_a_train["order_id"])
    test_ids = set(part_a_test["order_id"])
    clean_ids = set(clean["order_id"])

    if train_ids & test_ids:
        raise ValueError("Part A train/test IDs overlap.")

    if not (train_ids | test_ids).issubset(clean_ids):
        raise ValueError("Some official Part A IDs are missing from clean_orders.")

    if len(clean_ids - (train_ids | test_ids)) != 15:
        raise ValueError("Unexpected number of clean_orders IDs outside Part A.")

    # Keep only official Part A records.
    official_train = clean[
        clean["order_id"].isin(train_ids)
    ].copy()

    official_test = clean[
        clean["order_id"].isin(test_ids)
    ].copy()

    # Validation comes only from official Part A training records.
    train_df, val_df = train_test_split(
        official_train,
        test_size=0.25,
        random_state=RANDOM_STATE,
        stratify=official_train["cancelled"],
    )

    train_df = train_df.copy()
    val_df = val_df.copy()
    test_df = official_test.copy()

    # Defensive checks.
    train_set = set(train_df["order_id"])
    val_set = set(val_df["order_id"])
    test_set = set(test_df["order_id"])

    assert not (train_set & val_set)
    assert not (train_set & test_set)
    assert not (val_set & test_set)
    assert train_set | val_set == train_ids
    assert test_set == test_ids

    print("\n========== OFFICIAL PART B SPLIT ==========")
    print("Train:", len(train_df))
    print("Validation:", len(val_df))
    print("Test:", len(test_df))
    print("Train cancellations:", int(train_df["cancelled"].sum()))
    print("Validation cancellations:", int(val_df["cancelled"].sum()))
    print("Test cancellations:", int(test_df["cancelled"].sum()))
    print("Train/validation/test overlap: 0")
    print("Part A test IDs preserved: YES")
    print("Excluded non-Part-A records: 15")

    return train_df, val_df, test_df
