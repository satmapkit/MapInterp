"""MapInterp source for OceanDB's native indexed along-track stream."""

from __future__ import annotations

from contextlib import closing
from dataclasses import dataclass
from datetime import datetime, timedelta
from multiprocessing import Process
from multiprocessing.queues import JoinableQueue

import numpy as np
import xarray as xr
from numpy.typing import NDArray
from OceanDB.along_track_missions import Mission
from OceanDB.data_access.indexed_along_track import IndexedAlongTrackBackend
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
class IndexedAlongTrackSource(DataSource[RadiusAlongTrackRequest]):
    """Read nearby observations using a caller-owned indexed backend.

    :param backend: Reusable backend; only one stream may be active at a time.
    :param radius: Inclusive spatial radius in meters.
    :param time_window: Inclusive temporal half-width around each target.
    :param n_jobs: Number of native query threads.
    :param missions: Mission filter, or ``None`` for all missions.
    """

    n_jobs: int = 4

    def supports(self, request: RadiusAlongTrackRequest) -> bool:
        """Return whether a nonempty request contains only along-track fields.

        :param request: Requested variables.
        :returns: Whether every variable belongs to the along-track schema.
        """
        return bool(request.variables) and all(
            name in along_track_schema for name in request.variables
        )

    def produce(
        self,
        queue: JoinableQueue[tuple[int, xr.Dataset]],
        request: RadiusAlongTrackRequest,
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
        with closing(
            backend.geographic_point_in_r_dt_stream(
                fields,
                latitudes,
                longitudes,
                dates,
                request.radius,
                request.time_window,
                request.missions,
                n_jobs=self.n_jobs,
            )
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

    def fetch_producers(
        self,
        queue: JoinableQueue[tuple[int, xr.Dataset]],
        request: DataSourceRequest,
        points: MappingPoints[tuple[int, ...]],
    ) -> list[Process]:
        return [Process(target=self.produce, args=(queue, request, points))]
