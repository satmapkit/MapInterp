from abc import ABC, abstractmethod
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import xarray as xr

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


@dataclass
class GriddedProduct[S: tuple[int, ...]](MappedProduct[S]):
    """Mapped variables stored on a flat ``point`` dimension in mapping-point order."""

    values: xr.Dataset

    def to_dataset(self, variables: Sequence[str] | None = None) -> xr.Dataset:
        """Build a single-time, rectilinear grid without changing variable metadata.

        :param variables: Data variables to include, or ``None`` for all variables.
        :returns: Variables with dimensions ``(time, latitude, longitude)``.
        :raises KeyError: If a requested name is not a payload data variable.
        :raises TypeError: If variable names are supplied as a single string.
        :raises ValueError: If the selection, grid, or selected values are invalid.
        """
        if isinstance(variables, str):
            raise TypeError("Supply variable names as a sequence, not a string")
        names = list(self.values.data_vars if variables is None else variables)
        if not names:
            raise ValueError("Select at least one data variable")

        lat = self.points.latitudes
        lon = self.points.longitudes
        time = self.points.date_times
        if (
            lat.ndim != 2
            or lat.size == 0
            or lon.shape != lat.shape
            or time.shape != lat.shape
        ):
            raise ValueError("Expected matching, nonempty 2-D coordinates and times")
        if not (np.all(lat == lat[:, :1]) and np.all(lon == lon[:1, :])):
            raise ValueError("Expected a rectilinear latitude/longitude grid")
        for axis in (lat[:, 0], lon[0, :]):
            steps = np.diff(axis)
            if not np.isfinite(axis).all() or not (
                np.all(steps > 0) or np.all(steps < 0)
            ):
                raise ValueError(
                    "Coordinate axes must be finite and strictly monotonic"
                )
        # shortcut: one map per export; add time stacking when exporting time series.
        if (
            not np.issubdtype(time.dtype, np.datetime64)
            or np.isnat(time).any()
            or not np.all(time == time.flat[0])
        ):
            raise ValueError("Expected one valid target time for the entire grid")

        data_vars: dict[str, xr.DataArray] = {}
        for name in names:
            if name not in self.values.data_vars:
                raise KeyError(f"{name!r} is not a payload data variable")
            if name in ("time", "latitude", "longitude"):
                raise ValueError(f"{name!r} is reserved for a grid coordinate")
            field = self.values[name]
            if field.dims != ("point",) or field.size != lat.size:
                raise ValueError(f"{name!r} must contain one value per mapping point")
            if field.dtype.kind not in "iuf":
                raise ValueError(f"{name!r} must contain real numeric values")
            data_vars[name] = xr.DataArray(
                field.data.reshape(1, *lat.shape),
                dims=("time", "latitude", "longitude"),
                attrs=field.attrs,
            )

        # we expect all times to be equal across the queries.
        # thus, we need only save a single time in the dataset.
        single_time =  time.ravel()[:1].astype("datetime64[ns]")

        dataset = xr.Dataset(
            data_vars=data_vars,
            coords={
                "time": ("time", single_time, {"standard_name": "time"}),
                "latitude": (
                    "latitude",
                    lat[:, 0],
                    {"standard_name": "latitude", "units": "degrees_north"},
                ),
                "longitude": (
                    "longitude",
                    lon[0, :],
                    {"standard_name": "longitude", "units": "degrees_east"},
                ),
            },
            attrs=self.values.attrs,
        )
        dataset.time.encoding.update(
            units="days since 1950-01-01 00:00:00",
            calendar="gregorian",
            dtype="float64",
        )
        return dataset

    def to_netcdf(self, path: str | Path, *, variables: Sequence[str]) -> None:
        """Export selected variables, refusing an existing destination.

        :param path: Destination NetCDF file.
        :param variables: Payload data variable names to export.
        :raises FileExistsError: If the destination already exists.
        :raises KeyError: If a requested name is not a payload data variable.
        :raises TypeError: If variable names are supplied as a single string.
        :raises ValueError: If the selection, grid, or selected values are invalid.
        """
        path = Path(path)
        if path.exists() or path.is_symlink():
            raise FileExistsError(path)
        self.to_dataset(variables).to_netcdf(path)
