from dataclasses import dataclass

import numpy as np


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
