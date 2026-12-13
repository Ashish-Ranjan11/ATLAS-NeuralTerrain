
import numpy as np

data = np.load("out/vtec.npz")

print("Available keys:", data.files)

vtec = data["vtec"]
lat = data["lat"]
lon = data["lon"]
time = data["time_utc"]

print("VTEC shape:", vtec.shape)
print("Latitude shape:", lat.shape)
print("Longitude shape:", lon.shape)
print("Time shape:", time.shape)
