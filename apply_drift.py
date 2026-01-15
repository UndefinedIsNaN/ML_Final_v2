import argparse
import pandas as pd
import numpy as np

FEATURES = ["sepal_length", "sepal_width", "petal_length", "petal_width"]

def apply_drift(
    path_in: str,
    path_out: str | None,
    shift_petal_length: float,
    scale_petal_width: float,
    noise_sepal_width: float,
    seed: int,
):
    df = pd.read_csv(path_in)
    for c in FEATURES + ["target"]:
        if c not in df.columns:
            raise ValueError(f"{path_in} must contain column '{c}'")

    rng = np.random.default_rng(seed)
    df2 = df.copy()

    # дрейф только по фичам (target НЕ трогаем)
    if shift_petal_length != 0:
        df2["petal_length"] = df2["petal_length"] + shift_petal_length

    if scale_petal_width != 1.0:
        df2["petal_width"] = df2["petal_width"] * scale_petal_width

    if noise_sepal_width != 0:
        df2["sepal_width"] = df2["sepal_width"] + rng.normal(0, noise_sepal_width, size=len(df2))

    out = path_out or path_in
    df2.to_csv(out, index=False)
    print("Drift applied:", path_in, "->", out)
    print("Params:", dict(
        shift_petal_length=shift_petal_length,
        scale_petal_width=scale_petal_width,
        noise_sepal_width=noise_sepal_width
    ))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--in", dest="path_in", default="data/current.csv")
    p.add_argument("--out", dest="path_out", default=None, help="if not set -> overwrite input")
    p.add_argument("--shift-petal-length", type=float, default=0.25)
    p.add_argument("--scale-petal-width", type=float, default=1.10)
    p.add_argument("--noise-sepal-width", type=float, default=0.03)
    p.add_argument("--seed", type=int, default=123)
    args = p.parse_args()

    apply_drift(
        path_in=args.path_in,
        path_out=args.path_out,
        shift_petal_length=args.shift_petal_length,
        scale_petal_width=args.scale_petal_width,
        noise_sepal_width=args.noise_sepal_width,
        seed=args.seed
    )