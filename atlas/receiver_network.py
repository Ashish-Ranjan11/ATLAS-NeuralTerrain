import h5py
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

path = Path(
    "data/raw/gnss/site_20240511.002_753078.hdf5"
)

with h5py.File(path, "r") as f:
    data = f["Data/Table Layout"][:]

df = pd.DataFrame({
    "receiver": np.char.decode(
        data["gps_site"], "utf-8"
    ),
    "latitude_deg": data["gdlatr"],
    "longitude_deg": data["gdlonr"],
    "solar_zenith": data["szen"]
})

df = df.drop_duplicates("receiver")

df["longitude_deg"] = (
    (df["longitude_deg"] + 180) % 360 - 180
)

df.to_csv(
    "out/gnss/receivers_20240511.csv",
    index=False
)

plt.figure(figsize=(15, 8))

plt.scatter(
    df["longitude_deg"],
    df["latitude_deg"],
    s=3,
    alpha=0.6,
    c=df["latitude_deg"],
    cmap="viridis"
)

plt.xlim(-180, 180)
plt.ylim(-90, 90)
plt.xlabel("Longitude")
plt.ylabel("Latitude")
plt.title(
    "ATLAS | Historical GNSS Receiver Network"
)
plt.grid(alpha=0.2)
plt.tight_layout()

plt.savefig(
    "out/gnss/receiver_network.png",
    dpi=200
)

print("Receivers:", len(df))
print("Historical receiver catalogue saved.")
