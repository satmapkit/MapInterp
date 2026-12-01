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
    RadiusAlongTrackRequest,
    RadiusIndexedAlongTrackSource,
)


class SlaMapper(Mapper[float, GriddedProduct[tuple[int, ...]]]):
    mapping_method: str

    def __init__(self, time_window: timedelta, n_jobs: int):
        super().__init__(n_jobs)
        self.time_window = time_window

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
                    "mapping_method": self.mapping_method,
                    "input_variable": "sla_filtered",
                    "time_window_half_width_days": self.time_window.days,
                },
            ),
        )


class NearestSlaMapper(SlaMapper):
    mapping_method = "spatial nearest neighbor"

    def request(self) -> NearestAlongTrackRequest:
        return NearestAlongTrackRequest(
            variables=["sla_filtered"],
            missions=None,
            time_window=self.time_window,
            n_points=3,
        )

    def map(self, mappingPoint: MappingPoint, data: xr.Dataset) -> float:
        values = data["sla_filtered"].to_numpy()
        return float(values[0]) if values.size else np.nan


class GaussianSlaMapper(SlaMapper):
    mapping_method = "Gaussian kernel"

    def __init__(self, time_window: timedelta, n_jobs: int, radius: float):
        super().__init__(time_window, n_jobs)
        if not np.isfinite(radius) or radius <= 0:
            raise ValueError("Gaussian radius must be finite and positive")
        self.radius = radius

    def request(self) -> RadiusAlongTrackRequest:
        return RadiusAlongTrackRequest(
            variables=["sla_filtered", "distance"],
            missions=None,
            time_window=self.time_window,
            radius=self.radius,
        )

    def map(self, mappingPoint: MappingPoint, data: xr.Dataset) -> float:
        values = data["sla_filtered"].to_numpy()
        distances = data["distance"].to_numpy()
        valid = np.isfinite(values) & np.isfinite(distances)
        if not np.any(valid):
            return np.nan
        weights = np.exp(-(distances[valid] / self.radius) ** 2)
        return float(np.sum(values[valid] * weights) / np.sum(weights))

    def finalize(
        self,
        points: MappingPoints[tuple[int, ...]],
        data: list[float | None],
    ) -> GriddedProduct[tuple[int, ...]]:
        product = super().finalize(points, data)
        product.values.attrs.update(
            radius_m=self.radius,
            kernel="exp(-(distance/radius_m)**2)",
        )
        return product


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


def map_sla(
    l4_data: xr.DataArray,
    mapping_filename: Path,
    mapper: SlaMapper,
    source: NearestIndexedAlongTrackSource | RadiusIndexedAlongTrackSource,
) -> None:
    print(f"doing {mapper.mapping_method} mapping")
    date = l4_data.time.to_numpy()[0].astype("datetime64[us]").item()

    grid = LatLonGrid(
        l4_data.latitude.to_numpy().astype(np.float64),
        l4_data.longitude.to_numpy().astype(np.float64),
        date,
    )
    mapped_data = do_mapping(
        source,
        mapper,
        grid.to_mapping_points(),
    )
    print("done. saving")
    mapped_data.to_netcdf(mapping_filename, variables=["sla"])
    print("done")

def compare_graphs(l4_data: xr.DataArray, mapping_filename: Path, gaussian_filename: Path, lat_range: tuple[float,float], lon_range: tuple[float,float]) -> None:
    mapped_data = load_sla(mapping_filename, lat_range, lon_range)
    gaussian_data = load_sla(gaussian_filename, lat_range, lon_range)
    date = l4_data.time.to_numpy()[0].astype("datetime64[us]").item()

    fields = xr.align(
        l4_data.isel(time=0, drop=True),
        mapped_data.isel(time=0, drop=True),
        gaussian_data.isel(time=0, drop=True),
        join="exact",
    )
    labels = ("L4", "NN", "Gaussian")
    residuals = [
        row - column
        for i, row in enumerate(fields)
        for j, column in enumerate(fields)
        if i != j
    ]

    max_sla = max(
        0.0001,
        *(float(abs(field).max().fillna(0)) for field in fields),
    )
    residual_limit = max(
        0.0001,
        *(float(abs(residual).max().fillna(0)) for residual in residuals),
    )

    fig, axes = plt.subplots(
        3,
        3,
        figsize=(18, 15),
        sharex=True,
        sharey=True,
        constrained_layout=True,
    )
    for row in range(3):
        for column in range(3):
            if row == column:
                field = fields[row]
                title = f"{labels[row]} SLA"
                limit = max_sla
            else:
                field = fields[row] - fields[column]
                title = f"{labels[row]} − {labels[column]}"
                limit = residual_limit
            ax = axes[row, column]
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

    fig.suptitle(
        f"{date:%Y-%m-%d %H:%M:%S} UTC — diagonal: SLA; off-diagonal: row − column"
    )
    plt.show()

def main(l4_filename: Path, mapping_filename: Path) -> None:
    lat_range = (-40., -35.)
    lon_range = (20., 30.)
    print("loading l4 gridded data")
    l4_data = load_sla(l4_filename, lat_range, lon_range)
    print("done")
    gaussian_filename = mapping_filename.with_name(
        f"{mapping_filename.stem}_gaussian.nc"
    )
    mappings = (
        (
            mapping_filename,
            NearestSlaMapper(timedelta(days=4), n_jobs=4),
            NearestIndexedAlongTrackSource(n_jobs=4),
        ),
        (
            gaussian_filename,
            GaussianSlaMapper(timedelta(days=4), n_jobs=4, radius=100_000),
            RadiusIndexedAlongTrackSource(n_jobs=4),
        ),
    )
    for filename, mapper, source in mappings:
        if not filename.exists():
            map_sla(l4_data, filename, mapper, source)
        else:
            print(f"{filename} already created, not recreating it.")
    compare_graphs(
        l4_data, mapping_filename, gaussian_filename, lat_range, lon_range
    )



if __name__ == "__main__":
    main(Path("./dt_global_allsat_phy_l4_20110401_20241016.nc"),
         Path("./mapping_NN_tmp.nc"))
