from datetime import datetime, timedelta
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import xarray as xr

from MapInterp.grid import LatLonGrid
from MapInterp.interpolator import Mapper, do_mapping
from MapInterp.mapping import GriddedProduct
from MapInterp.mapping_points import MappingPoint, MappingPoints
from MapInterp.oceandb_source import (
    NearestAlongTrackRequest,
    NearestIndexedAlongTrackSource,
)


class NearestSlaMapper(Mapper[float, GriddedProduct[tuple[int, ...]]]):
    def __init__(self, time_window: timedelta, n_jobs: int):
        super().__init__(n_jobs)
        self.time_window = time_window

    def request(self) -> NearestAlongTrackRequest:
        return NearestAlongTrackRequest(
            variables=["sla_filtered"],
            missions=None,
            time_window=self.time_window,
            n_points=3,  # Backend returns three ranked neighbors; use the first.
        )

    def map(self, mappingPoint: MappingPoint, data: xr.Dataset) -> float:
        values = data["sla_filtered"].to_numpy()
        return float(values[0]) if values.size else np.nan

    def finalize(
        self,
        points: MappingPoints[tuple[int, ...]],
        data: list[float | None],
    ) -> GriddedProduct[tuple[int, ...]]:
        return GriddedProduct(
            points,
            xr.Dataset(
                {
                    "sla": (
                        "point",
                        np.array(
                            [np.nan if value is None else value for value in data],
                            dtype=np.float64,
                        ),
                        {
                            "units": "m",
                            "standard_name": "sea_surface_height_above_sea_level",
                        },
                    ),
                },
                attrs={
                    "mapping_method": "spatial nearest neighbor",
                    "input_variable": "sla_filtered",
                    "time_window_half_width_days": self.time_window.days,
                },
            ),
        )


def load_sla(path: Path, lat_range: tuple[float, float], lon_range: tuple[float, float]) -> xr.DataArray:
    """Load one SLA map with accurate decoding of float32 CF time.

    :param path: NetCDF file containing one time and SLA in meters.
    :returns: Loaded SLA ordered by time, latitude, and longitude.
    :raises ValueError: If the file has multiple times or incompatible units.
    """
    with xr.open_dataset(path, decode_times=False) as stored:
        if stored.sizes.get("time") != 1:
            raise ValueError(f"{path}: expected exactly one time")
        if stored["sla"].attrs.get("units") != "m":
            raise ValueError(f"{path}: expected SLA units 'm'")

        # Avoid xarray 2024.6's float32 CF-time decoding precision loss.
        decoded = xr.decode_cf(
            stored[["sla"]].assign_coords(
                time=stored.time.astype("float32", keep_attrs=True)
            )
        )
        sla = decoded["sla"].transpose("time", "latitude", "longitude")
        sla = sla.isel(
            latitude=(
                (sla.latitude >= lat_range[0])
                & (sla.latitude <= lat_range[1])
            ),
            longitude=(
                (sla.longitude >= lon_range[0])
                & (sla.longitude <= lon_range[1])
            ),
        )
        if not sla.sizes["latitude"] or not sla.sizes["longitude"]:
            raise ValueError(f"{path}: selected region contains no grid cells")
        return sla.load()


def nn_mapping(l4_data: xr.DataArray, mapping_filename: Path) -> None:
    print("doing nn mapping")
    date = l4_data.time.to_numpy()[0].astype("datetime64[us]").item()

    grid = LatLonGrid(
        l4_data.latitude.to_numpy().astype(np.float64),
        l4_data.longitude.to_numpy().astype(np.float64),
        date,
    )
    mapped_data = do_mapping(
        NearestIndexedAlongTrackSource(n_jobs=4),
        NearestSlaMapper(timedelta(days=4), n_jobs=4),
        grid.to_mapping_points(),
    )
    print("done. saving")
    mapped_data.to_netcdf(mapping_filename, variables=["sla"])
    print("done")

def compare_graphs(l4_data: xr.DataArray, mapping_filename: Path, lat_range: tuple[float,float], lon_range: tuple[float,float]) -> None:
    mapped_data = load_sla(mapping_filename, lat_range, lon_range)
    # l4_data, mapped_data = xr.align(l4_data, mapped_data, join="exact")
    date = l4_data.time.to_numpy()[0].astype("datetime64[us]").item()

    l4_data = l4_data.isel(time=0, drop=True)
    mapped_data = mapped_data.isel(time=0, drop=True)

    # common = np.isfinite(l4_data) & np.isfinite(mapped_data)
    # if not bool(common.any()):
    #     raise ValueError("No overlapping finite SLA values to compare")
    #
    # l4_data = l4_data.where(common)
    # mapped_data = mapped_data.where(common)
    residual = mapped_data - l4_data

    max_sla = max(
        float(abs(l4_data).max()),
        float(abs(mapped_data).max()),
        0.0001,
    )
    residual_limit = max(float(abs(residual).max()), 0.0001)

    fig, axes = plt.subplots(
        1,
        3,
        figsize=(18, 5),
        sharex=True,
        sharey=True,
        constrained_layout=True,
    )
    panels = (
        (l4_data, "Copernicus L4 SLA", max_sla),
        (mapped_data, "MapInterp nearest-neighbor SLA", max_sla),
        (residual, "Residual: NN − L4", residual_limit),
    )
    for ax, (field, title, limit) in zip(axes, panels, strict=True):
        field.plot.pcolormesh(
            ax=ax,
            x="longitude",
            y="latitude",
            cmap="RdBu_r",
            vmin=-limit,
            vmax=limit,
            cbar_kwargs={"label": "m"},
        )
        ax.set(
            title=title,
            xlabel="Longitude (degrees east)",
            ylabel="Latitude (degrees north)",
        )

    fig.suptitle(f"{date:%Y-%m-%d %H:%M:%S} UTC — common valid cells")
    plt.show()

def main(l4_filename: Path, mapping_filename: Path) -> None:
    lat_range = (-40., -35.)
    lon_range = (20., 30.)
    print("loading l4 gridded data")
    l4_data = load_sla(l4_filename, lat_range, lon_range)
    print("done")
    if not mapping_filename.exists():
        nn_mapping(l4_data, mapping_filename)
    else:
        print("file already created, not recreating it.")
    compare_graphs(l4_data, mapping_filename, lat_range, lon_range)



if __name__ == "__main__":
    main(Path("./dt_global_allsat_phy_l4_20110401_20241016.nc"),
         Path("./mapping_NN_tmp.nc"))
