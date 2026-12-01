import time
from datetime import datetime, timedelta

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
            radius=100_000,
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
    source_radius = RadiusIndexedAlongTrackSource(n_jobs=8)
    source_nearest = NearestIndexedAlongTrackSource(n_jobs=8)

    lat = np.arange(-40, 40, 1, dtype=np.float64)
    lon = np.arange(-180, -100, 1, dtype=np.float64)
    date = datetime(2020, 1, 13)
    grid = LatLonGrid(lat, lon, date)

    for source, mapper, title in [
        # (source_radius, GaussKernMapper(4, "sla_filtered"), "gaussian kernel"),
        # (source_radius, AvgMapper(4, "sla_filtered"), "naive average"),
        (source_nearest, NearestMapper(0, 4, "sla_filtered"), "nearest neighbor"),
        (source_nearest, NearestMapper(20, 4, "sla_filtered"), "20th nearest neighbor"),
        (source_nearest, NearestMapper(40, 4, "sla_filtered"), "40th nearest neighbor"),
        (source_nearest, NearestMapper(80, 4, "sla_filtered"), "80th nearest neighbor"),
    ]:

        print(f"mapping {title}...", end="")
        t1 = time.time()
        out = do_mapping(source, mapper, grid.to_mapping_points()).to_dataset(
            ["sla_filtered"]
        )
        sla = out["sla_filtered"].to_numpy().squeeze()
        t2 = time.time() - t1
        print("done")

        fig, ax = plt.subplots()
        mesh = ax.pcolormesh(
            grid.lons,
            grid.lats,
            sla,
            shading="auto",
            cmap="RdBu_r",
        )
        fig.colorbar(mesh, ax=ax, label="Mean value")
        ax.set(
            xlabel="Longitude (°)",
            ylabel="Latitude (°)",
            title=f"Along-track {date:%Y-%m-%d}, {title}. Computed in {t2:.3g} seconds",
        )
        fig.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()
