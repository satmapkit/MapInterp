from abc import ABC, abstractmethod
import xarray as xr
from multiprocessing import JoinableQueue, Manager, Process
from multiprocessing.managers import ListProxy

from .mapping import MappedProduct
from .interp_query_points import MappingPoint, MappingPoints
from .data_source import DataSource, DataSourceRequest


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
    ) -> K: ...


def do_mapping[I, K: MappedProduct](
    source: DataSource,
    mapper: Mapper[I, K],
    points: MappingPoints,
) -> K:
    request = mapper.request()
    assert source.supports(request)

    queue: JoinableQueue[tuple[int, xr.Dataset]] = JoinableQueue()

    with Manager() as manager:
        output: ListProxy[I | None] = manager.list([None for _ in range(len(points))])

        producers = source.fetch_producers(queue, request, points)
        consumers = mapper.map_consumers(queue, output, points)

        for process in consumers + producers:
            process.start()

        for process in producers:
            process.join()
        queue.join()

        for process in consumers:
            process.terminate()
        for process in consumers:
            process.join()

        return mapper.finalize(points, list(output))
