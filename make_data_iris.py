import os
import argparse
import pandas as pd
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split

FEATURES = ["sepal_length", "sepal_width", "petal_length", "petal_width"]

def make_data_iris(
    out_train: str,
    out_current: str,
    test_size: float,
    random_state: int,
    classes: tuple[str, str],
    positive_class: str,
):
    iris = load_iris(as_frame=True)
    df = iris.frame.copy()

    # названия как в проекте
    df = df.rename(columns={
        "sepal length (cm)": "sepal_length",
        "sepal width (cm)": "sepal_width",
        "petal length (cm)": "petal_length",
        "petal width (cm)": "petal_width",
        "target": "species_id"
    })

    # species_id -> species name
    # 0=setosa, 1=versicolor, 2=virginica
    id_to_name = {i: name for i, name in enumerate(iris.target_names)}
    df["species"] = df["species_id"].map(id_to_name)

    # оставляем только нужные классы (по умолчанию versicolor/virginica)
    df = df[df["species"].isin(classes)].copy()

    # целевая переменная
    df["target"] = (df["species"] == positive_class).astype(int)

    df = df[FEATURES + ["target"]].dropna().copy()

    train_df, current_df = train_test_split(
        df,
        test_size=test_size,
        random_state=random_state,
        stratify=df["target"]
    )

    os.makedirs(os.path.dirname(out_train), exist_ok=True)
    train_df.to_csv(out_train, index=False)
    current_df.to_csv(out_current, index=False)

    print("Saved:", out_train, out_current)
    print("Train size:", len(train_df), "Current size:", len(current_df))
    print("Train target mean:", train_df["target"].mean(), "Current target mean:", current_df["target"].mean())


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out-train", default="data/train.csv")
    p.add_argument("--out-current", default="data/current.csv")
    p.add_argument("--test-size", type=float, default=0.3)
    p.add_argument("--random-state", type=int, default=42)
    p.add_argument("--classes", default="versicolor,virginica", help="comma-separated, exactly 2 classes")
    p.add_argument("--positive-class", default="virginica")
    args = p.parse_args()

    classes = tuple([x.strip() for x in args.classes.split(",") if x.strip()])
    if len(classes) != 2:
        raise ValueError("classes must contain exactly 2 comma-separated class names")

    if args.positive_class not in classes:
        raise ValueError("positive_class must be one of classes")

    make_data_iris(
        out_train=args.out_train,
        out_current=args.out_current,
        test_size=args.test_size,
        random_state=args.random_state,
        classes=classes,
        positive_class=args.positive_class
    )