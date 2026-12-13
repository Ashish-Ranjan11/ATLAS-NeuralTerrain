import argparse
from datetime import date
from pathlib import Path

import h5py
from madrigalWeb import madrigalWeb

SERVER = "https://cedar.openmadrigal.org"
RAW = Path("data/raw/gnss")

RAW.mkdir(parents=True, exist_ok=True)


def run(day, download):

    db = madrigalWeb.MadrigalData(SERVER)

    experiments = db.getExperiments(
        8000,
        day.year, day.month, day.day, 0, 0, 0,
        day.year, day.month, day.day, 23, 59, 59
    )

    candidates = {}

    for experiment in experiments:

        files = db.getExperimentFiles(
            experiment.id
        )

        for file in files:

            if int(file.kindat) == 3505:
                candidates[file.name] = file

    if not candidates:
        raise RuntimeError(
            "No LOS products returned. "
            "Check the Madrigal archive manually."
        )

    files = list(candidates.values())

    print("\nAvailable GNSS LOS files:\n")

    for i, file in enumerate(files):

        print(
            i, file.name,
            file.kindatdesc
        )

    if not download:
        return

    choice = (
        int(input("\nSelect file index: "))
        if len(files) > 1 else 0
    )

    file = files[choice]

    destination = RAW / (
        Path(file.name).stem + ".hdf5"
    )

    if destination.exists():

        if h5py.is_hdf5(destination):
            print("Already available:", destination)
            return

        raise RuntimeError(
            "Existing file is not valid HDF5."
        )

    email = input(
        "Enter your academic or personal email: "
    ).strip()

    if not email or "@" not in email:
        raise ValueError("Valid email required.")

    temporary = destination.with_suffix(".part")

    print("\nDownloading:", file.name, flush=True)

    db.downloadFile(
        file.name,
        str(temporary),
        "Ashish Ranjan",
        email,
        "Sikkim Manipal Institute of Technology",
        format="hdf5"
    )

    if not h5py.is_hdf5(temporary):
        raise RuntimeError(
            "Downloaded file is not valid HDF5."
        )

    temporary.replace(destination)

    print("Saved:", destination)


if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--date",
        type=date.fromisoformat,
        default=date(2024, 5, 11)
    )

    parser.add_argument(
        "--download",
        action="store_true"
    )

    args = parser.parse_args()

    run(args.date, args.download)
