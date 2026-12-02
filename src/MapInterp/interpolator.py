from abc import ABC, abstractmethod
from multiprocessing import JoinableQueue, Manager, Process
from multiprocessing.managers import ListProxy

import numpy as np
import xarray as xr
from OceanDB.ocean_data.basins import BasinMask

from .data_source import DataSource, DataSourceRequest
from .mapping import MappedProduct
from .mapping_points import MappingPoint, MappingPoints


class Mapper[I, K: MappedProduct](ABC):
    jobs: int

    def __init__(self, jobs: int) -> None:
        self.jobs = jobs

    @abstractmethod
    def request(self) -> DataSourceRequest: ...

    @abstractmethod
    def map(self, mappingPoint: MappingPoint, data: xr.Dataset) -> I: ...

    def map_consumer(
        self,
        queue: JoinableQueue[tuple[int, xr.Dataset]],
        output: ListProxy[I | None],
        mappingPoints: MappingPoints,
    ) -> None:
        while True:
            item = queue.get()
            try:
                i, data = item
                point = mappingPoints.point(i)
                output[i] = self.map(point, data)
            finally:
                queue.task_done()

    def map_consumers(
        self,
        queue: JoinableQueue[tuple[int, xr.Dataset]],
        output: ListProxy[I | None],
        mappingPoints: MappingPoints,
    ) -> list[Process]:
        return [
            Process(
                target=self.map_consumer,
                args=(queue, output, mappingPoints),
                daemon=True,
            )
            for _ in range(self.jobs)
        ]

    @abstractmethod
    def finalize(
        self,
        points: MappingPoints,
        data: list[I | None],
    ) -> K:
        """Build the product in the original flat point order.

        Land and lake targets have a result of ``None``. Represent those
        entries as NaN in numeric output variables.
        """


def do_mapping[I, K: MappedProduct](
    source: DataSource,
    mapper: Mapper[I, K],
    points: MappingPoints,
) -> K:
    """Fetch observations and map only targets labeled ocean by the basin mask."""
    request = mapper.request()
    assert source.supports(request)

    ocean_indices = np.flatnonzero(
        BasinMask().loc_is_ocean(points.latitudes.ravel(), points.longitudes.ravel())
    )
    results: list[I | None] = [None] * len(points)
    if ocean_indices.size == 0:
        return mapper.finalize(points, results)

    ocean_points = points
    if ocean_indices.size < len(points):
        ocean_points = MappingPoints(
            points.latitudes.take(ocean_indices),
            points.longitudes.take(ocean_indices),
            points.date_times.take(ocean_indices),
        )

    queue: JoinableQueue[tuple[int, xr.Dataset]] = JoinableQueue()

    with Manager() as manager:
        output: ListProxy[I | None] = manager.list([None] * len(ocean_points))

        producers = source.fetch_producers(queue, request, ocean_points)
        consumers = mapper.map_consumers(queue, output, ocean_points)

        for process in consumers + producers:
            process.start()

        for process in producers:
            process.join()
        queue.join()

        for process in consumers:
            process.terminate()
        for process in consumers:
            process.join()

        for original_index, value in zip(ocean_indices, output[:], strict=True):
            results[original_index] = value

    return mapper.finalize(points, results)
