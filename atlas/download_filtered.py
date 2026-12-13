from datetime import datetime, timezone
from pathlib import Path

import h5py
from madrigalWeb import madrigalWeb

db = madrigalWeb.MadrigalData(
    "https://cedar.openmadrigal.org"
)

experiments = db.getExperiments(
    8000,
    2024, 5, 11, 0, 0, 0,
    2024, 5, 11, 23, 59, 59
)

files = {}

for exp in experiments:
    for file in db.getExperimentFiles(exp.id):
        if int(file.kindat) == 3505:
            files[file.name] = file

if not files:
    raise RuntimeError("No LOS files found.")

files = list(files.values())

for i, file in enumerate(files):
    print(i, file.name)

index = int(input("Select file index: ")) if len(files) > 1 else 0
source = files[index].name

available = {
    p.mnemonic.lower()
    for p in db.getExperimentFileParameters(source)
}

required = [
    "ut1_unix", "gps_site", "sat_id",
    "gdlat", "glon", "tec",
    "elm", "pierce_alt"
]

missing = set(required) - available

if missing:
    raise RuntimeError(f"Missing parameters: {missing}")

optional = [
    "los_tec", "dlos_tec",
    "gdlatr", "gdlonr", "gnss_type"
]

parameters = required + [
    p for p in optional if p in available
]

epoch = int(datetime(
    2024, 5, 11, 12, 0, 0,
    tzinfo=timezone.utc
).timestamp())

filters = (
    f"filter=ut1_unix,{epoch},{epoch} "
    "filter=elm,30,90 "
    "filter=tec,0,300"
)

email = input("Enter your email: ").strip()

destination = Path(
    "data/raw/gnss/filtered_20240511.hdf5"
)

db.isprint(
    source,
    ",".join(parameters),
    filters,
    "Ashish Ranjan",
    email,
    "Sikkim Manipal Institute of Technology",
    outputFile=str(destination)
)

if not destination.exists() or not h5py.is_hdf5(destination):
    raise RuntimeError(
        "Server did not return a valid HDF5 file."
    )

with h5py.File(destination, "r") as f:
    table = f["Data"]["Table Layout"]
    print("Records acquired:", len(table))
    print("Fields:", table.dtype.names)

    if len(table) == 0:
        raise RuntimeError("No observations returned.")

print("Saved:", destination)
