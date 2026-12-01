"""MapInterp source for OceanDB's native indexed along-track stream."""

from __future__ import annotations

from abc import abstractmethod
from contextlib import closing
from dataclasses import dataclass
from datetime import datetime, timedelta
from multiprocessing import Process
from multiprocessing.queues import JoinableQueue
from typing import Generator

import numpy as np
import xarray as xr
from numpy.typing import NDArray
from OceanDB.along_track_missions import Mission
from OceanDB.data_access.indexed_along_track import (Dataset,
                                                     IndexedAlongTrackBackend)
from OceanDB.schemas.along_track_schema import (along_track_fields,
                                                along_track_schema)

from .data_source import DataSource, DataSourceRequest
from .mapping_points import MappingPoints


@dataclass(frozen=True)
class AlongTrackRequest(DataSourceRequest):
    time_window: timedelta
    missions: list[Mission] | None


@dataclass(frozen=True)
class RadiusAlongTrackRequest(AlongTrackRequest):
    radius: float


@dataclass(frozen=True)
class NearestAlongTrackRequest(AlongTrackRequest):
    n_points: int


@dataclass(frozen=True)
class IndexedAlongTrackSource[R: AlongTrackRequest](DataSource[R]):
    """Read nearby observations using a caller-owned indexed backend.

    :param n_jobs: Number of native query threads.
    """

    n_jobs: int = 4

    def supports(self, request: R) -> bool:
        """Return whether a nonempty request contains only along-track fields.

        :param request: Requested variables and query info.
        :returns: Whether every variable belongs to the along-track schema.
        """
        return bool(request.variables) and all(
            name in along_track_schema for name in request.variables
        )

    def produce(
        self,
        queue: JoinableQueue[tuple[int, xr.Dataset]],
        request: R,
        points: MappingPoints[tuple[int, ...]],
    ) -> None:
        """Queue scaled observations using the backend in the calling process.

        :param queue: Destination for indexed observation datasets.
        :param request: Upstream-validated along-track variables.
        :param points: Upstream-validated target coordinates and times.
        :raises ValueError: If a target time cannot become a Python datetime.
        """
        fields: list[along_track_fields] = [
            name for name in along_track_schema if name in request.variables
        ]
        latitudes = [float(value) for value in points.latitudes.flat]
        longitudes = [float(value) for value in points.longitudes.flat]
        dates: list[datetime] = []
        for value in points.date_times.flat:
            date = value.astype("datetime64[us]").item()
            if not isinstance(date, datetime):
                raise ValueError("Target times must be valid Python datetimes")
            dates.append(date)
        backend = IndexedAlongTrackBackend()
        backend.geographic_point_in_r_dt_stream
        with closing(
            self.stream(backend, fields, latitudes, longitudes, dates, request)
        ) as stream:
            for index, observations in stream:
                data_vars: dict[str, tuple[str, NDArray[np.generic]]] = {}
                for name in fields:
                    values = (
                        np.empty(0, dtype=along_track_schema[name].python_type)
                        if observations is None
                        else np.asarray(observations[name])
                    )
                    if name == "date_time":
                        values = values.astype("datetime64[ns]")
                    data_vars[name] = ("observation", values)
                queue.put((index, xr.Dataset(data_vars=data_vars)))

    @abstractmethod
    def stream(
        self,
        backend: IndexedAlongTrackBackend,
        fields: list[along_track_fields],
        latitudes: list[float],
        longitudes: list[float],
        dates: list[datetime],
        request: R,
    ) -> Generator[tuple[int, Dataset[along_track_fields] | None]]: ...

    def fetch_producers(
        self,
        queue: JoinableQueue[tuple[int, xr.Dataset]],
        request: DataSourceRequest,
        points: MappingPoints[tuple[int, ...]],
    ) -> list[Process]:
        return [Process(target=self.produce, args=(queue, request, points))]


class RadiusIndexedAlongTrackSource(IndexedAlongTrackSource[RadiusAlongTrackRequest]):

    def stream(self, backend, fields, latitudes, longitudes, dates, request):
        return backend.geographic_point_in_r_dt_stream(
            fields,
            latitudes,
            longitudes,
            dates,
            request.radius,
            request.time_window,
            request.missions,
            n_jobs=self.n_jobs,
        )


class NearestIndexedAlongTrackSource(IndexedAlongTrackSource[NearestAlongTrackRequest]):

    def stream(self, backend, fields, latitudes, longitudes, dates, request):
        return backend.geographic_nearest_neighbors_stream(
            fields,
            latitudes,
            longitudes,
            dates,
            request.time_window,
            request.missions,
            n_points = request.n_points,
            n_jobs=self.n_jobs,
        )
