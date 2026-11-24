from datetime import datetime
from typing import Any

import numpy as np
import numpy.typing as npt

from .interp_query_points import InterpQueryPoints
from .mapping_points import MappingPoints


class LatLonGrid(InterpQueryPoints):
    """
    Grid of interpolated query points
    """

    def __init__(
        self,
        x_dim: npt.NDArray[np.floating[Any]],
        y_dim: npt.NDArray[np.floating[Any]],
        date: datetime,
    ):
        """
        x: n-array of x axis values
        y: m-array of y axis values
        date: central date around which to search
        projection: which projection to use.
        projection_params: parameters for the projection of choice.
          - 'lon0' for transverse mercator
        """
        self.x_dim = x_dim
        self.y_dim = y_dim
        self.date = np.datetime64(date)

        self.lons, self.lats = np.meshgrid(y_dim, x_dim)

    def to_mapping_points(self):
        return MappingPoints(self.lats, self.lons, np.full(self.lats.shape, self.date))
