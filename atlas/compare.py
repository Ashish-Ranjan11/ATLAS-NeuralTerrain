import csv
from pathlib import Path

for domain in ["vtec", "terrain"]:

    print(f"\n{'='*65}")
    print(f"{domain.upper()} BENCHMARK COMPARISON")
    print("="*65)

    rows = []

    paths = [
        Path(f"out/benchmarks/{domain}_seed42.csv"),
        Path(f"out/hybrid/{domain}_seed42.csv")
    ]

    for path in paths:
        if path.exists():
            with path.open() as f:
                rows.extend(csv.DictReader(f))

    for split in ["random", "region"]:

        print(f"\n{split.upper()} HOLDOUT")

        results = sorted(
            [
                r for r in rows
                if r["split"] == split
            ],
            key=lambda r: float(r["rmse"])
        )

        print(
            f"{'Rank':<6}"
            f"{'Model':<20}"
            f"{'RMSE':>12}"
            f"{'MAE':>12}"
            f"{'R2':>12}"
        )

        for i, r in enumerate(results, 1):

            print(
                f"{i:<6}"
                f"{r['model']:<20}"
                f"{float(r['rmse']):>12.4f}"
                f"{float(r['mae']):>12.4f}"
                f"{float(r['r2']):>12.4f}"
            )
