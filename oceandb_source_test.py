from datetime import timedelta, datetime
import matplotlib.pyplot as plt
import numpy as np
from dataclasses import dataclass
import xarray as xr

from MapInterp.oceandb_source import IndexedAlongTrackSource
from MapInterp.grid import LatLonGrid
from MapInterp.interpolator import do_mapping, Mapper
from MapInterp.mapping_points import MappingPoint, MappingPoints
from MapInterp.mapping import MappedProduct
from MapInterp.data_source import DataSourceRequest

@dataclass
class ScalarProduct(MappedProduct):
    values: np.ndarray

    def __str__(self) -> str:
        return str(self.values)

    def to_dataset(self) -> xr.Dataset:
        return xr.Dataset(
            data_vars={"values": ("point", self.values.ravel())},
            coords={
                "point": np.arange(self.values.size),
                "latitude": ("point", self.points.latitudes.ravel()),
                "longitude": ("point", self.points.longitudes.ravel()),
                "date_time": ("point", self.points.date_times.ravel()),
            },
        )

class AvgMapper(Mapper[float, ScalarProduct]):
    def __init__(self, jobs: int, var: str):
        super().__init__(jobs)
        self.var = var

    def request(self) -> DataSourceRequest:
        return DataSourceRequest(
            [self.var],
        )

    def map(self, mappingPoint: MappingPoint, data: xr.Dataset) -> float:
        return np.sum(data[self.var]) / data[self.var].size

    def finalize(
        self, points: MappingPoints[tuple[int, ...]], data: list[float | None]
    ) -> ScalarProduct:
        return ScalarProduct(
            points,
            np.array([np.nan if x is None else x for x in data], dtype=np.float64),
        )

class GaussKernMapper(AvgMapper):
    def request(self) -> DataSourceRequest:
        return DataSourceRequest(
            [self.var, "distance"],
        )

    def map(self, mappingPoint: MappingPoint, data: xr.Dataset) -> float:
        weights = np.exp(-data["distance"]**2 / 100_000**2)
        weights /= np.sum(weights)
        return np.sum(data[self.var] * weights)



def main():
    source = IndexedAlongTrackSource(
            radius=100_000,
            time_window=timedelta(days=4),
            n_jobs=8,
    )

    lat = np.arange(-40, 40, 1, dtype=np.float64)
    lon = np.arange(-180, -100, 1, dtype=np.float64)
    date = datetime(2020, 1, 13)
    grid = LatLonGrid(lat, lon, date)

    for mapper,title in [
            (GaussKernMapper(4, "sla_filtered"), "gaussian kernel"),
            (AvgMapper(4, "sla_filtered"), "naive average"),
                   ]:
        out = do_mapping(
            source,
            mapper,
            grid.to_mapping_points()
        )

        fig, ax = plt.subplots()
        mesh = ax.pcolormesh(
            grid.lons,
            grid.lats,
            out.values.reshape(grid.lats.shape),
            shading="auto",
            cmap="RdBu_r",
        )
        fig.colorbar(mesh, ax=ax, label="Mean value")
        ax.set(
            xlabel="Longitude (°)",
            ylabel="Latitude (°)",
            title=f"Along-track mean — {date:%Y-%m-%d}, {title}",
        )
        fig.tight_layout()
    plt.show()

if __name__ == "__main__":
    main()
