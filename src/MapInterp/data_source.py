import xarray as xr
from abc import abstractmethod, ABC
from dataclasses import dataclass
from multiprocessing import JoinableQueue, Process

from .InterpQueryPoints import MappingPoints

# data
@dataclass(frozen=True)
class DataSourceRequest(ABC):
    variables: list[str]




# processing
class DataSource(ABC):
    @abstractmethod
    def supports(self, request: DataSourceRequest) -> bool: ...

    @abstractmethod
    def fetch_producers(
        self,
        queue: JoinableQueue[tuple[int, xr.Dataset]],
        request: DataSourceRequest,
        points: MappingPoints,
    ) -> list[Process]:
        """
        Fetch requested data surrounding points.

        Enqueues results as retrieved,
        bundled with index of corresponding mapping point.

        Returns list of processes produced.
        """


