from pathlib import Path
import pandas as pd

DATA_DIR = Path(__file__).parent / "open"
TRAIN_DIR = DATA_DIR / "train"
TEST_DIR = DATA_DIR / "test"


def merge_folder(folder: Path) -> pd.DataFrame:
    files = sorted(folder.glob("*.csv"))
    print(f"  {folder.name}: {len(files)} files")
    dfs = []
    for f in files:
        df = pd.read_csv(f)
        df["id"] = f.stem
        dfs.append(df)
    merged = pd.concat(dfs, ignore_index=True)
    return merged[["id", "timestep_ms", "x", "y", "z"]]


print("[1/2] Merging train ...")
train_all = merge_folder(TRAIN_DIR)
train_out = DATA_DIR / "train_all.csv"
train_all.to_csv(train_out, index=False)
print(f"  saved: {train_out}  shape={train_all.shape}")

print("[2/2] Merging test ...")
test_all = merge_folder(TEST_DIR)
test_out = DATA_DIR / "test_all.csv"
test_all.to_csv(test_out, index=False)
print(f"  saved: {test_out}  shape={test_all.shape}")

print("\n── train_all preview ──")
print(train_all.head(13))
print(f"\nunique mosquito ids in train: {train_all['id'].nunique()}")
print(f"rows per id: {train_all.groupby('id').size().describe()}")
