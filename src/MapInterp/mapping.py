import xarray as xr
from abc import abstractmethod, ABC
from dataclasses import dataclass

from .mapping_points import MappingPoints

@dataclass
class MappedProduct[S: tuple[int, ...]](ABC):
    """Mapped product at all desired points"""

    points: MappingPoints[S]

    @abstractmethod
    def to_dataset(self) -> xr.Dataset:
        return xr.Dataset(
            data_vars={
                "latitude": xr.DataArray(self.points.latitudes),
                "longitude": xr.DataArray(self.points.longitudes),
                "date_time": xr.DataArray(self.points.date_times),
            },
        )

