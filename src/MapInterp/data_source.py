from abc import ABC, abstractmethod
from dataclasses import dataclass
from multiprocessing import JoinableQueue, Process

import xarray as xr

from .mapping_points import MappingPoints


# data
@dataclass(frozen=True)
class DataSourceRequest(ABC):
    variables: list[str]


# processing
class DataSource[R: DataSourceRequest](ABC):
    @abstractmethod
    def supports(self, request: R) -> bool: ...

    @abstractmethod
    def fetch_producers(
        self,
        queue: JoinableQueue[tuple[int, xr.Dataset]],
        request: R,
        points: MappingPoints,
    ) -> list[Process]:
        """
        Fetch requested data surrounding points.

        Enqueues results as retrieved,
        bundled with index of corresponding mapping point.

        Returns list of processes produced.
        """
