import argparse
import time
import uuid
import numpy as np
import pandas as pd
import requests


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--url", default="http://localhost:8000", help="Base URL of Flask service")
    p.add_argument("--csv", default="./data/current.csv", help="Path to current.csv")
    p.add_argument("--n", type=int, default=500, help="Number of requests")
    p.add_argument("--sleep", type=float, default=0.0, help="Sleep between requests (seconds)")
    p.add_argument("--shuffle", action="store_true", help="Shuffle rows before sending")
    p.add_argument("--user-id-start", type=int, default=1)
    args = p.parse_args()

    df = pd.read_csv(args.csv)
    if args.shuffle:
        df = df.sample(frac=1, random_state=42).reset_index(drop=True)

    if "target" not in df.columns:
        raise ValueError("current.csv must contain column 'target'")

    url = args.url.rstrip("/") + "/predict"
    n_rows = len(df)

    ok = 0
    fail = 0
    t0 = time.time()

    for i in range(args.n):
        row = df.iloc[i % n_rows].to_dict()
        y_true = int(row["target"])
        features = {k: row[k] for k in row.keys() if k != "target"}

        payload = {
            "request_id": str(uuid.uuid4()),
            "user_id": args.user_id_start + i,
            "y_true": y_true,
            "features": features,
        }

        try:
            r = requests.post(url, json=payload, timeout=10)
            r.raise_for_status()
            ok += 1
        except Exception as e:
            fail += 1

        if args.sleep > 0:
            time.sleep(args.sleep)

        if (i + 1) % 50 == 0:
            print(f"sent={i+1} ok={ok} fail={fail}")

    dt = time.time() - t0
    print(f"DONE: sent={args.n} ok={ok} fail={fail} time_sec={dt:.2f} rps={(ok/max(dt,1e-9)):.2f}")


if __name__ == "__main__":
    main()