import os
import argparse
import pandas as pd

FEATURES = ["sepal_length", "sepal_width", "petal_length", "petal_width"]

def make_current_from_extended(
    input_csv: str,
    out_current: str,
    classes: tuple[str, str],
    positive_class: str,
    n: int | None,
    random_state: int,
):
    df = pd.read_csv(input_csv)

    required = set(["species"] + FEATURES)
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"iris_extended missing columns: {sorted(missing)}")

    df = df[df["species"].isin(classes)].copy()
    df = df[["species"] + FEATURES].dropna().copy()
    df["target"] = (df["species"] == positive_class).astype(int)
    df = df[FEATURES + ["target"]]

    if n is not None:
        df = df.sample(n=min(n, len(df)), random_state=random_state).reset_index(drop=True)

    os.makedirs(os.path.dirname(out_current), exist_ok=True)
    df.to_csv(out_current, index=False)

    print("Saved current:", out_current)
    print("Current size:", len(df))
    print("Current target mean:", df["target"].mean())


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--input", default="data/iris_extended.csv")
    p.add_argument("--out-current", default="data/current.csv")
    p.add_argument("--classes", default="versicolor,virginica")
    p.add_argument("--positive-class", default="virginica")
    p.add_argument("--n", type=int, default=None, help="optional sample size")
    p.add_argument("--random-state", type=int, default=42)
    args = p.parse_args()

    classes = tuple([x.strip() for x in args.classes.split(",") if x.strip()])
    if len(classes) != 2:
        raise ValueError("classes must contain exactly 2 comma-separated class names")

    if args.positive_class not in classes:
        raise ValueError("positive_class must be one of classes")

    make_current_from_extended(
        input_csv=args.input,
        out_current=args.out_current,
        classes=classes,
        positive_class=args.positive_class,
        n=args.n,
        random_state=args.random_state
    )