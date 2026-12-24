from functools import partial

import dask.dataframe as dd

import geopandas

from .arrow import (
    GeoDatasetEngine,
    _get_partition_info,
    _update_meta_to_geodataframe,
)

try:
    # pyarrow is imported here, but is an optional dependency
    from dask.dataframe.io.parquet.arrow import (
        ArrowDatasetEngine as DaskArrowDatasetEngine,
    )
except ImportError:
    DaskArrowDatasetEngine = object


def _get_partition_info_parquet(part, fs):
    """
    Based on the part information gathered by dask, get the partition bounds
    if available.

    """
    from pyarrow.parquet import ParquetFile

    # read the metadata from the actual file (this is again file IO, but
    # we can't rely on the schema metadata, because this is only the
    # metadata of the first piece)
    pq_metadata = None
    if "piece" in part:
        path = part["piece"][0]
        if isinstance(path, str):
            with fs.open(path, "rb") as f:
                pq_metadata = ParquetFile(f).metadata
    if pq_metadata is None:
        return None, None

    return _get_partition_info(pq_metadata.metadata)


class GeoArrowEngine(GeoDatasetEngine, DaskArrowDatasetEngine):
    """
    Engine for reading geospatial Parquet datasets. Subclasses dask's
    ArrowEngine for Parquet, but overriding some methods to ensure we
    correctly read/write GeoDataFrames.

    """

    @classmethod
    def _update_meta(cls, meta, schema):
        """
        Convert meta to a GeoDataFrame and update with potential GEO metadata
        """
        return _update_meta_to_geodataframe(meta, schema.metadata)

    @classmethod
    def _create_dd_meta(cls, dataset_info):
        meta = super()._create_dd_meta(dataset_info)
        schema = dataset_info["schema"]
        if not schema.names and not schema.metadata:
            if len(list(dataset_info["ds"].get_fragments())) == 0:
                raise ValueError(
                    "No dataset parts discovered. Use dask.dataframe.read_parquet "
                    "to read it as an empty DataFrame"
                )
        meta = cls._update_meta(meta, schema)

        if dataset_info["kwargs"].get("gather_spatial_partitions", True):
            fs = dataset_info["fs"]
            parts, _, _ = cls._construct_collection_plan(dataset_info)
            info = [_get_partition_info_parquet(part, fs) for part in parts]
            regions = geopandas.GeoSeries([extent for extent, _ in info], crs=meta.crs)
            if regions.notna().all():
                # a bit hacky, but this allows us to get this passed through
                meta.attrs["spatial_partitions"] = regions
                meta.attrs["_dask_geopandas_point_columns"] = tuple(
                    col for _, col in info
                )

        return meta


to_parquet = partial(dd.to_parquet, engine=GeoArrowEngine)
to_parquet.__doc__ = dd.to_parquet.__doc__


def read_parquet(*args, **kwargs):
    from dask.dataframe import read_parquet

    result = read_parquet(*args, engine=GeoArrowEngine, **kwargs)
    # check if spatial partitioning information was stored
    spatial_partitions = result._meta.attrs.get("spatial_partitions", None)
    columns = result._meta.attrs.get("_dask_geopandas_point_columns")
    geometry = getattr(result._meta, "_geometry_column_name", None)
    points = None
    if columns is not None and geometry is not None and geometry in result.columns:
        points = (col == geometry for col in columns)

    result = dd.from_graph(
        result.dask,
        result._meta,
        result.divisions,
        result.__dask_keys__(),
        "read_parquet",
    )

    if isinstance(result._meta, geopandas.GeoDataFrame):
        result._set_partition_info(spatial_partitions, points)
    else:
        result.spatial_partitions = spatial_partitions
    return result


read_parquet.__doc__ = dd.read_parquet.__doc__
