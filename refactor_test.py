from collections.abc import Iterable
from dataclasses import dataclass
from multiprocessing import Process
from multiprocessing.queues import JoinableQueue

import numpy as np
from numpy.typing import NDArray
import xarray as xr

from MapInterp.mapping_points import MappingPoint, MappingPoints
from MapInterp.interpolator import Mapper, do_mapping
from MapInterp.data_source import DataSource, DataSourceRequest
from MapInterp.mapping import MappedProduct


@dataclass
class ScalarProduct(MappedProduct):
    values: NDArray[np.float64]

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


class TestSource(DataSource[DataSourceRequest]):
    jobs: int

    def __init__(self, jobs: int) -> None:
        self.jobs = jobs

    def supports(self, request: DataSourceRequest) -> bool:
        allowed_vars = ["latitude", "longitude", "date_time", "test_var"]
        return all(var in allowed_vars for var in request.variables)

    def _fetch(self, point: MappingPoint, request: DataSourceRequest) -> xr.Dataset:
        lat = point.latitude + np.arange(-1, 1, 0.1)
        lon = point.longitude + np.arange(-1, 1, 0.1)
        lon_grid, lat_grid = np.meshgrid(lon, lat)
        date_grid = np.full(lon_grid.shape, point.date_time)

        lat_grid = lat_grid.reshape(-1)
        lon_grid = lon_grid.reshape(-1)
        date_grid = date_grid.reshape(-1)
        data = {
            "latitude": xr.DataArray(lat_grid),
            "longitude": xr.DataArray(lon_grid),
            "date_time": xr.DataArray(date_grid),
            "test_var": np.random.uniform(0.0, 1.0, lon_grid.shape),
        }

        return xr.Dataset(data_vars={var: data[var] for var in request.variables})

    def _produce(
        self,
        queue: JoinableQueue[tuple[int, xr.Dataset]],
        request: DataSourceRequest,
        points: MappingPoints[tuple[int, ...]],
        indices: Iterable[int],
    ) -> None:
        for i in indices:
            data = self._fetch(points.point(i), request)
            queue.put((i, data))

    def fetch_producers(
        self,
        queue: JoinableQueue[tuple[int, xr.Dataset]],
        request: DataSourceRequest,
        points: MappingPoints[tuple[int, ...]],
    ) -> list[Process]:
        return [
            Process(
                target=self._produce,
                args=(queue, request, points, range(i, len(points), self.jobs)),
            )
            for i in range(self.jobs)
        ]


class AvgMapper(Mapper[float, ScalarProduct]):
    def request(self) -> DataSourceRequest:
        return DataSourceRequest(
            ["test_var"],
        )

    def map(self, mappingPoint: MappingPoint, data: xr.Dataset) -> float:
        return float(np.sum(data["test_var"]) / np.size(data["test_var"]))

    def finalize(
        self, points: MappingPoints[tuple[int, ...]], data: list[float | None]
    ) -> ScalarProduct:
        return ScalarProduct(
            points,
            np.array([np.nan if x is None else x for x in data], dtype=np.float64),
        )


class LimitLatLonMapper(AvgMapper):
    def request(self) -> DataSourceRequest:
        return DataSourceRequest(
            ["latitude", "longitude", "test_var"],
        )

    def map(self, mappingPoint: MappingPoint, data: xr.Dataset) -> float:
        indices = np.where(
            (np.abs(data["latitude"] - mappingPoint.latitude) < 0.4)
            & (np.abs(data["longitude"] - mappingPoint.longitude) < 0.4)
        )[0]
        if not indices.size:
            return float("inf")
        return float(
            np.sum(data["test_var"][indices]) / np.size(data["test_var"][indices])
        )


def main() -> None:
    lat = np.arange(-45, -40, 1, dtype=np.float64)
    lon = np.arange(20, 25, 1, dtype=np.float64)
    lon_grid, lat_grid = np.meshgrid(lon, lat)
    date_grid = np.full(lon_grid.shape, np.datetime64("2020-01-01", "ns"))

    out = do_mapping(
        TestSource(4), AvgMapper(4), MappingPoints(lat_grid, lon_grid, date_grid)
    )
    assert out.values.shape == (lat_grid.size,)
    assert np.all(np.isfinite(out.values))
    assert np.all((out.values >= 0) & (out.values <= 1))

    print(out)

    out = do_mapping(
        TestSource(4),
        LimitLatLonMapper(4),
        MappingPoints(lat_grid, lon_grid, date_grid),
    )
    assert out.values.shape == (lat_grid.size,)
    assert np.all(np.isfinite(out.values))
    assert np.all((out.values >= 0) & (out.values <= 1))

    print(out)


if __name__ == "__main__":
    main()
