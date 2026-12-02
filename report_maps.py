import time
from datetime import date, datetime, timedelta

import cartopy.crs as ccrs
import cartopy.feature as cfeature
import cmocean
import matplotlib.pyplot as plt
import numpy as np
import xarray as xr

from MapInterp.grid import LatLonGrid
from MapInterp.interpolator import Mapper, do_mapping
from MapInterp.mapping import GriddedProduct
from MapInterp.mapping_points import MappingPoint, MappingPoints
from MapInterp.oceandb_source import (NearestAlongTrackRequest,
                                      NearestIndexedAlongTrackSource,
                                      RadiusAlongTrackRequest,
                                      RadiusIndexedAlongTrackSource)


class ScalarMapper(Mapper[float, GriddedProduct]):
    def __init__(self, jobs: int, var: str):
        super().__init__(jobs)
        self.var = var

    def finalize(
        self, points: MappingPoints[tuple[int, ...]], data: list[float | None]
    ) -> GriddedProduct:
        return GriddedProduct(
            points,
            xr.Dataset(
                data_vars={
                    self.var: (
                        "point",
                        np.array(
                            [np.nan if x is None else x for x in data], dtype=np.float64
                        ),
                    ),
                }
            ),
        )


class AvgMapper(ScalarMapper):

    def request(self) -> RadiusAlongTrackRequest:
        return RadiusAlongTrackRequest(
            variables=[self.var],
            missions=None,
            radius=100_000,
            time_window=timedelta(days=4),
        )

    def map(self, mappingPoint: MappingPoint, data: xr.Dataset) -> float:
        return np.sum(data[self.var]) / data[self.var].size


class GaussKernMapper(AvgMapper):
    def request(self) -> RadiusAlongTrackRequest:
        return RadiusAlongTrackRequest(
            variables=[self.var, "distance"],
            missions=None,
            radius=200_000,
            time_window=timedelta(days=4),
        )

    def map(self, mappingPoint: MappingPoint, data: xr.Dataset) -> float:
        weights = np.exp(-data["distance"] ** 2 / 100_000**2)
        weights /= np.sum(weights)
        return np.sum(data[self.var] * weights)


class NearestMapper(ScalarMapper):
    def __init__(self, point: int, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.point = point
    def request(self) -> NearestAlongTrackRequest:
        return NearestAlongTrackRequest(
            variables=[self.var],
            missions=None,
            time_window=timedelta(days=4),
            n_points=self.point+1,
        )

    def map(self, mappingPoint: MappingPoint, data: xr.Dataset) -> float:
        if len(data[self.var]) > 0:
            return float(data[self.var][-1])
        return np.nan


def main():
    source_radius = RadiusIndexedAlongTrackSource(n_jobs=1)
    source_nearest = NearestIndexedAlongTrackSource(n_jobs=1)

    # lat = np.arange(-40, 40, 1, dtype=np.float64)
    # lon = np.arange(-120, -40, 1, dtype=np.float64)
    lat = np.arange(-70, 70, 1/4, dtype=np.float64)
    lon = np.arange(-180, 180, 1/4, dtype=np.float64)
    # date = datetime(2020, 1, 13)
    date = datetime(1997, 11, 1)
    grid = LatLonGrid(lat, lon, date)

    n_interp = 1
    results = []

    for source, mapper, title in [
        (source_radius, GaussKernMapper(n_interp, "sla_filtered"), "gaussian kernel"),
        # (source_radius, AvgMapper(n_interp, "sla_filtered"), "naive average"),
        # (source_nearest, NearestMapper(0, n_interp, "sla_filtered"), "nearest neighbor"),
        # (source_nearest, NearestMapper(20, 4, "sla_filtered"), "20th nearest neighbor"),
        # (source_nearest, NearestMapper(40, 4, "sla_filtered"), "40th nearest neighbor"),
        # (source_nearest, NearestMapper(80, 4, "sla_filtered"), "80th nearest neighbor"),
    ]:

        print(f"mapping {title}...", end="")
        t1 = time.time()
        out = do_mapping(source, mapper, grid.to_mapping_points()).to_dataset(
            ["sla_filtered"]
        )
        sla = out["sla_filtered"].isel(time=0).to_numpy()
        elapsed = time.time() - t1
        results.append((title, elapsed, sla))
        print("done")

    sla_limit = (
        max(
            np.max(np.abs(sla), where=np.isfinite(sla), initial=0.0)
            for _, _, sla in results
        )
        or 0.0001
    )
    data_crs = ccrs.PlateCarree()
    projection = ccrs.EqualEarth(central_longitude=-160)
    # projection = ccrs.Mercator(central_longitude=float(lon.mean()))
    land = cfeature.LAND.with_scale("50m")

    for title, elapsed, sla in results:
        fig, ax = plt.subplots(
            figsize=(8, 7),
            subplot_kw={"projection": projection},
            constrained_layout=True,
        )
        mesh = ax.pcolormesh(
            grid.lons,
            grid.lats,
            sla,
            shading="auto",
            transform=data_crs,
            cmap=cmocean.cm.balance,
            vmin=-sla_limit,
            vmax=sla_limit,
        )
        ax.add_feature(
            land, facecolor="lightgray", edgecolor="0.45", linewidth=0.5, zorder=2
        )
        ax.gridlines(
            crs=data_crs,
            draw_labels={"bottom": "x", "left": "y", "geo": True},
            x_inline=False,
            y_inline=False,
            rotate_labels=False,
            linewidth=0.5,
            color="0.45",
            alpha=0.5,
            linestyle=":",
        )
        fig.colorbar(mesh, ax=ax, label="SLA (m)", shrink=0.85)
        ax.set_title(
            f"Along-track SLA for {date:%Y-%m-%d} ({title})"
            # f"Computed in {elapsed:.3g} s"
        )
    plt.show()


if __name__ == "__main__":
    main()
