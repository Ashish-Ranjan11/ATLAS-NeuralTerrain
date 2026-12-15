from datetime import date, timedelta
from pathlib import Path
import hashlib
import json

import numpy as np

from atlas.ionex import read_ionex
from atlas.data_preparation import download

TRAIN_DATES = [
    date(2024, 1, 1) + timedelta(days=i)
    for i in range(7)
] + [
    date(2024, 4, 1) + timedelta(days=i)
    for i in range(3)
]

TEST_DATES = [
    date(2024, 1, 15),
    date(2024, 4, 15),
    date(2024, 5, 10),
    date(2024, 5, 11)
]

RAW = Path("data/raw/ionex")
OUT = Path("out/multiday")

RAW.mkdir(parents=True, exist_ok=True)
OUT.mkdir(parents=True, exist_ok=True)

records = []

for day in TRAIN_DATES + TEST_DATES:

    year = day.year
    doy = day.timetuple().tm_yday

    filename = (
        f"JPL0OPSFIN_{year}{doy:03d}"
        "0000_01D_02H_GIM.INX.gz"
    )

    url = (
        "https://sideshow.jpl.nasa.gov/"
        f"pub/iono_daily/IONEX_final/y{year}/"
        + filename
    )

    raw = RAW / filename

    print(f"Acquiring {day}...", flush=True)

    download(url, raw)

    data = read_ionex(raw)

    # Exclude the following day's midnight.
    selected = np.array([
        str(t)[:10] == str(day)
        and str(t)[11:16] in [
            "00:00", "06:00", "12:00", "18:00"
        ]
        for t in data["time_utc"]
    ])

    assert selected.sum() == 4, (
        f"Unexpected timestamps for {day}"
    )

    values = data["vtec"][selected]

    if not np.isfinite(values).all():
        raise ValueError(
            f"Missing reference values on {day}"
        )

    np.savez_compressed(
        OUT / f"{day}.npz",
        lat=data["lat"],
        lon=data["lon"],
        vtec=values,
        time_utc=data["time_utc"][selected],
        shell_height_km=data["shell_height_km"]
    )

    records.append({
        "date": str(day),
        "partition": (
            "train" if day in TRAIN_DATES
            else "test"
        ),
        "shape": list(values.shape),
        "samples": int(values.size),
        "source": url,
        "sha256": hashlib.sha256(
            raw.read_bytes()
        ).hexdigest()
    })

    print(
        f"Saved {day} | "
        f"shape={values.shape} | "
        f"mean={values.mean():.2f} TECU",
        flush=True
    )

(OUT / "manifest.json").write_text(
    json.dumps(records, indent=2)
)

print("\nMULTI-DAY DATASET READY")
print("Training days:", len(TRAIN_DATES))
print("Test days:", len(TEST_DATES))
print(
    "Total reference values:",
    sum(r["samples"] for r in records)
)
