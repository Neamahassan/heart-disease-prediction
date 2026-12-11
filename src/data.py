from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT / "data" / "heart.csv"

NUM_COLS = ["age", "trestbps", "chol", "thalach", "oldpeak", "ca"]
CAT_COLS = ["sex", "cp", "fbs", "restecg", "exang", "slope", "thal"]
FEATURES = NUM_COLS + CAT_COLS


def load_data(path: Path = DATA_PATH) -> pd.DataFrame:
    """بيرجع DataFrame فيه الأعمدة + عمود target (0 سليم / 1 مريض).
    لو الملف مش موجود بيحمّله من UCI ويحفظه في data/heart.csv."""
    if not path.exists():
        from ucimlrepo import fetch_ucirepo
        heart = fetch_ucirepo(id=45)  
        df = pd.concat([heart.data.features, heart.data.targets], axis=1)
        path.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(path, index=False)
    df = pd.read_csv(path)

    
    if "num" in df.columns:
        df["target"] = (df["num"] > 0).astype(int)
        df = df.drop(columns="num")
    
    missing = set(FEATURES + ["target"]) - set(df.columns)
    if missing:
        raise ValueError(f"أعمدة ناقصة في الداتا: {missing}")
    return df[FEATURES + ["target"]]
