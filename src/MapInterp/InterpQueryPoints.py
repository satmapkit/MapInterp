import numpy as np
from typing import Any, Literal
from datetime import datetime
from dataclasses import dataclass
from abc import abstractmethod, ABC

from OceanDB.utils.projections import (
    spherical_transverse_mercator_to_latitude_longitude,
)

@dataclass(frozen=True)
class MappingPoints[S: tuple[int, ...]]:
    latitudes: np.ndarray[S, np.dtype[np.float64]]
    longitudes: np.ndarray[S, np.dtype[np.float64]]
    date_times: np.ndarray[S, np.dtype[np.datetime64]]

    def __len__(self) -> int:
        return self.latitudes.size

    def flatten(self) -> MappingPoints:
        raise NotImplementedError()

    def point(self, index: int) -> MappingPoint:
        """
        Returns the index-th point in the (flattened) set of points
        """
        return MappingPoint(
            latitude=self.latitudes.flat[index],
            longitude=self.longitudes.flat[index],
            date_time=self.date_times.flat[index],
        )


@dataclass(frozen=True)
class MappingPoint:
    latitude: np.float64
    longitude: np.float64
    date_time: np.datetime64


class InterpQueryPoints[S: tuple[int, ...]](ABC):
    """
    Base class for interpolated query points
    """

    @abstractmethod
    def to_mapping_points(self) -> MappingPoints[S]: ...


class TransverseMercatorPoints[S: tuple[int, ...]](InterpQueryPoints):
    def __init__(
        self,
        x: np.ndarray[S, np.dtype[np.float64]],
        y: np.ndarray[S, np.dtype[np.float64]],
        dates: list[datetime],
        lon0: float,
    ):
        """
        x: n by m array of query x location
        y: n by m array of query y location
        dates: n*m list of query datetime

        Each query point is uniquely identified by a latitude, longitude, and date.
        """
        if x.shape != y.shape or y.size != len(dates):
            raise ValueError("Inputs must be the same shape")
        self.x = x
        self.y = y
        self.dates = dates
        self.lon0 = lon0

    def to_mapping_points(self) -> MappingPoints[S]:

        lats, lons = spherical_transverse_mercator_to_latitude_longitude(self.x, self.y, self.lon0)
        return MappingPoints(
                latitudes=lats,
                longitudes=lons,
                date_times=np.array(self.dates)
            )
