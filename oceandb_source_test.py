from datetime import timedelta, datetime
import matplotlib.pyplot as plt
import numpy as np
import xarray as xr

from MapInterp.oceandb_source import IndexedAlongTrackSource, RadiusAlongTrackRequest
from MapInterp.grid import LatLonGrid
from MapInterp.interpolator import do_mapping, Mapper
from MapInterp.mapping_points import MappingPoint, MappingPoints
from MapInterp.mapping import GriddedProduct

class AvgMapper(Mapper[float, GriddedProduct]):
    def __init__(self, jobs: int, var: str):
        super().__init__(jobs)
        self.var = var

    def request(self) -> RadiusAlongTrackRequest:
        return RadiusAlongTrackRequest(
            variables=[self.var],
            missions=None,
            radius=100_000,
            time_window=timedelta(days=4),
        )

    def map(self, mappingPoint: MappingPoint, data: xr.Dataset) -> float:
        return np.sum(data[self.var]) / data[self.var].size

    def finalize(
        self, points: MappingPoints[tuple[int, ...]], data: list[float | None]
    ) -> GriddedProduct:
        return GriddedProduct(
            points,
            xr.Dataset(data_vars={
                self.var: ("point", np.array([np.nan if x is None else x for x in data], dtype=np.float64)),
            })
        )

class GaussKernMapper(AvgMapper):
    def request(self) -> RadiusAlongTrackRequest:
        return RadiusAlongTrackRequest(
            variables=[self.var, "distance"],
            missions=None,
            radius=100_000,
            time_window=timedelta(days=4),
        )

    def map(self, mappingPoint: MappingPoint, data: xr.Dataset) -> float:
        weights = np.exp(-data["distance"]**2 / 100_000**2)
        weights /= np.sum(weights)
        return np.sum(data[self.var] * weights)



def main():
    source = IndexedAlongTrackSource(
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
        ).to_dataset(["sla_filtered"])
        sla = out["sla_filtered"].to_numpy().squeeze()
        print(sla.shape)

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
            title=f"Along-track {date:%Y-%m-%d}, {title}",
        )
        fig.tight_layout()
    plt.show()

if __name__ == "__main__":
    main()
