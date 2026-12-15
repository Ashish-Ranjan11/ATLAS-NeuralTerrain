import json
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

ROOT = Path("out/gnss/global_reconstruction")

st.set_page_config(
    page_title="ATLAS | Ionospheric Research",
    layout="wide",
)

st.title("ATLAS")
st.caption(
    "Multiscale ionospheric reconstruction "
    "and observation coverage analysis"
)

LAYERS = {
    "Reconstructed VTEC": (
        "vtec", "Viridis", "TECU"
    ),
    "Calibrated Kriging": (
        "calibrated_kriging", "Viridis", "TECU"
    ),
    "Prediction interval width": (
        "interval_width", "Magma", "TECU"
    ),
    "Nearest observation distance": (
        "nearest_observation_km", "Cividis", "km"
    ),
    "Model disagreement": (
        "model_disagreement", "Inferno", "TECU"
    ),
    "Unsupported distance": (
        "outside_distance_support",
        "Greys", "Flag"
    ),
}

folders = sorted([
    path.parent
    for path in ROOT.glob("*/metadata.json")
    if (path.parent / "global_field.csv").is_file()
    and (path.parent / "observations.csv").is_file()
])

if not folders:
    st.error("No completed reconstruction maps found.")
    st.stop()


@st.cache_data
def load_snapshot(folder):

    folder = Path(folder)

    meta = json.loads(
        (folder / "metadata.json").read_text()
    )

    field = pd.read_csv(
        folder / "global_field.csv"
    )

    observations = pd.read_csv(
        folder / "observations.csv"
    )

    return meta, field, observations


def snapshot_label(folder):

    meta = json.loads(
        (folder / "metadata.json").read_text()
    )

    return (
        f"{meta['date']} | "
        f"{meta['hour_utc']:02d}:00 UTC | "
        f"{meta['context']:,} observations | "
        f"Seed {meta['seed']} | "
        f"{meta['nominal_coverage']:.0%} intervals"
    )


st.sidebar.header("Observation snapshot")

selected = st.sidebar.selectbox(
    "Dataset",
    folders,
    format_func=snapshot_label,
)

meta, field, observations = load_snapshot(
    str(selected)
)

layer = st.sidebar.radio(
    "Scientific layer",
    list(LAYERS),
)

overlay = st.sidebar.checkbox(
    "Show GNSS observations",
    value=False,
)

mask = st.sidebar.checkbox(
    "Hide predictions outside distance support",
    value=False,
)

column, palette, units = LAYERS[layer]

outside = (
    field["outside_distance_support"]
    .astype(str).str.lower().eq("true")
)

field["outside_distance_support"] = (
    outside.astype(int)
)

area_weights = np.cos(
    np.radians(field["latitude"])
)

unsupported_area = (
    np.average(outside, weights=area_weights)
    * 100
)

negative = field["vtec"] < 0

a, b, c, d = st.columns(4)

a.metric(
    "Context observations",
    f"{len(observations):,}"
)

b.metric(
    "Prediction locations",
    f"{len(field):,}"
)

c.metric(
    "Unsupported surface area",
    f"{unsupported_area:.1f}%"
)

d.metric(
    "Negative grid predictions",
    f"{negative.mean() * 100:.2f}%"
)

st.caption(
    "Surface area is estimated using "
    "latitude-weighted grid cells."
)

if outside.any():

    st.warning(
        "Some locations exceed the distance range "
        "represented in uncertainty calibration. "
        "Predictions in these regions are exploratory."
    )


def heatmap(data, key, colorscale, unit):

    grid = data.pivot(
        index="latitude",
        columns="longitude",
        values=key,
    ).sort_index().sort_index(axis=1)

    options = {}

    if key in ["vtec", "calibrated_kriging"]:

        values = field[
            ["vtec", "calibrated_kriging"]
        ].to_numpy()

        options["zmin"] = float(np.nanmin(values))
        options["zmax"] = float(np.nanmax(values))

    elif key == "outside_distance_support":

        options["zmin"] = 0
        options["zmax"] = 1

    figure = go.Figure(
        go.Heatmap(
            x=grid.columns,
            y=grid.index,
            z=grid.to_numpy(dtype=float),
            colorscale=colorscale,
            colorbar={"title": unit},
            hoverongaps=False,
            hovertemplate=(
                "Latitude: %{y:.2f}°<br>"
                "Longitude: %{x:.2f}°<br>"
                "Value: %{z:.3f} "
                + unit
                + "<extra></extra>"
            ),
            **options,
        )
    )

    if overlay:

        figure.add_trace(
            go.Scattergl(
                x=observations["longitude"],
                y=observations["latitude"],
                mode="markers",
                marker={
                    "size": 3,
                    "color": "white",
                    "opacity": 0.65,
                },
                name="GNSS observations",
                hoverinfo="skip",
            )
        )

    figure.update_layout(
        height=520,
        margin={
            "l": 20, "r": 20,
            "t": 35, "b": 20,
        },
        plot_bgcolor="#a0a0a0",
        xaxis={
            "title": "Longitude (degrees)",
            "range": [-180, 180],
            "dtick": 30,
        },
        yaxis={
            "title": "Latitude (degrees)",
            "range": [-90, 90],
            "dtick": 30,
            "scaleanchor": "x",
            "scaleratio": 1,
        },
    )

    return figure


display = field.copy()

if mask and column in [
    "vtec",
    "calibrated_kriging",
    "model_disagreement",
]:

    display.loc[outside, column] = np.nan

st.subheader(layer)

st.plotly_chart(
    heatmap(display, column, palette, units),
    use_container_width=True,
)

if column == "interval_width":

    st.caption(
        "Gray cells indicate unavailable intervals. "
        "Nominal coverage is empirical and is not "
        "guaranteed globally or during storms."
    )

st.divider()

st.subheader("Geographical location inspector")

left, right = st.columns(2)

with left:

    latitude = st.number_input(
        "Latitude",
        min_value=-90.0,
        max_value=90.0,
        value=28.6,
        step=0.1,
    )

with right:

    longitude = st.number_input(
        "Longitude",
        min_value=-180.0,
        max_value=180.0,
        value=77.2,
        step=0.1,
    )


def spherical_distance(lat1, lon1, lat2, lon2):

    a = np.radians(lat1)
    b = np.radians(lat2)

    delta = np.radians(lon2 - lon1)

    cosine = (
        np.sin(a) * np.sin(b)
        + np.cos(a) * np.cos(b)
        * np.cos(delta)
    )

    return 6371.0088 * np.arccos(
        np.clip(cosine, -1, 1)
    )


distance = spherical_distance(
    latitude,
    longitude,
    field["latitude"].to_numpy(),
    field["longitude"].to_numpy(),
)

point = field.iloc[int(np.argmin(distance))]

st.caption(
    f"Nearest grid cell: "
    f"{point['latitude']:.2f}°, "
    f"{point['longitude']:.2f}° | "
    f"{float(distance.min()):.1f} km "
    f"from requested coordinates"
)

a, b, c = st.columns(3)

a.metric(
    "Trend Residual",
    f"{point['vtec']:.3f} TECU"
)

b.metric(
    "Calibrated Kriging",
    f"{point['calibrated_kriging']:.3f} TECU"
)

c.metric(
    "Nearest GNSS observation",
    f"{point['nearest_observation_km']:.1f} km"
)

if bool(point["outside_distance_support"]):

    st.warning(
        "Outside calibrated distance range. "
        "Prediction interval unavailable."
    )

else:

    st.write(
        f"Nominal {meta['nominal_coverage']:.0%} "
        f"prediction interval: "
        f"{point['lower_interval']:.3f} – "
        f"{point['upper_interval']:.3f} TECU"
    )

if point["vtec"] < 0:

    st.warning(
        "Negative VTEC prediction: "
        "physically implausible output."
    )

st.divider()

st.subheader("Statistical model comparison")

left, right = st.columns(2)

for container, name, key in [
    (left, "Trend Residual", "vtec"),
    (right, "Calibrated Kriging", "calibrated_kriging"),
]:

    with container:

        st.markdown(f"**{name}**")

        comparison = field.copy()

        if mask:
            comparison.loc[outside, key] = np.nan

        figure = heatmap(
            comparison, key, "Viridis", "TECU"
        )

        figure.update_layout(height=340)

        st.plotly_chart(
            figure,
            use_container_width=True,
        )

st.caption(
    "Both maps use the same VTEC color scale. "
    "Differences are not measured prediction errors."
)

with st.expander("Scientific data and metadata"):

    st.json(meta)

    st.dataframe(
        field,
        use_container_width=True,
    )

    st.download_button(
        "Download reconstructed field",
        data=(selected / "global_field.csv").read_bytes(),
        file_name=f"{selected.name}_field.csv",
        mime="text/csv",
    )

    st.download_button(
        "Download observations",
        data=(selected / "observations.csv").read_bytes(),
        file_name=f"{selected.name}_observations.csv",
        mime="text/csv",
    )

    st.download_button(
        "Download experiment metadata",
        data=json.dumps(meta, indent=2),
        file_name=f"{selected.name}_metadata.json",
        mime="application/json",
    )

st.divider()

st.caption(
    "ATLAS — Experimental ionospheric research. "
    "Not an operational GNSS correction service."
)
