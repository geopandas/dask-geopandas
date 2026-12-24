import geopandas
import shapely

import dask_geopandas

import pytest
from geopandas.testing import assert_geodataframe_equal


def test_sjoin_dask_geopandas(naturalearth_lowres, naturalearth_cities):
    df_points = geopandas.read_file(naturalearth_cities)
    ddf_points = dask_geopandas.from_geopandas(df_points, npartitions=4)

    df_polygons = geopandas.read_file(naturalearth_lowres)
    ddf_polygons = dask_geopandas.from_geopandas(df_polygons, npartitions=4)

    expected = geopandas.sjoin(df_points, df_polygons, predicate="within", how="inner")
    expected = expected.sort_index()

    # dask / geopandas
    result = dask_geopandas.sjoin(
        ddf_points, df_polygons, predicate="within", how="inner"
    )
    assert_geodataframe_equal(expected, result.compute().sort_index())

    # geopandas / dask
    result = dask_geopandas.sjoin(
        df_points, ddf_polygons, predicate="within", how="inner"
    )
    assert_geodataframe_equal(expected, result.compute().sort_index())

    # dask / dask
    result = dask_geopandas.sjoin(
        ddf_points, ddf_polygons, predicate="within", how="inner"
    )
    assert_geodataframe_equal(expected, result.compute().sort_index())

    # with spatial_partitions
    ddf_points.calculate_spatial_partitions()
    ddf_polygons.calculate_spatial_partitions()
    result = dask_geopandas.sjoin(
        ddf_points, ddf_polygons, predicate="within", how="inner"
    )
    assert isinstance(result.spatial_partitions, geopandas.GeoSeries)
    assert_geodataframe_equal(expected, result.compute().sort_index())

    # check warning
    with pytest.warns(FutureWarning, match="The `op` parameter is deprecated"):
        dask_geopandas.sjoin(df_points, ddf_polygons, op="within", how="inner")


def test_no_value_error():
    # https://github.com/geopandas/dask-geopandas/issues/303
    shape = shapely.geometry.box(-74.5, -74.0, 4.5, 5.0)
    df = dask_geopandas.from_geopandas(
        geopandas.GeoDataFrame(geometry=[shape]), npartitions=1
    ).spatial_shuffle()
    # no TypeError
    df.sjoin(df).compute()


@pytest.mark.parametrize(
    "predicate,geometry",
    [
        ("intersects", shapely.LineString([(0.5, 0), (4, 0)])),
        ("crosses", shapely.LineString([(0.5, 0), (4, 0)])),
        ("touches", shapely.LineString([(1, 0), (4, 0)])),
        ("overlaps", shapely.box(0.5, -0.5, 4, 0.5)),
        ("contains", shapely.box(-1, -2, 4, 2)),
        ("contains_properly", shapely.box(-1, -2, 4, 2)),
        ("covers", shapely.box(-1, -2, 4, 2)),
    ],
)
def test_sjoin_partition_covers_left_geometry(predicate, geometry):
    left = geopandas.GeoDataFrame(geometry=[geometry])
    right = geopandas.GeoDataFrame(geometry=[shapely.box(0, -1, 1, 1)])
    dleft = dask_geopandas.from_geopandas(left, npartitions=1)
    dright = dask_geopandas.from_geopandas(right, npartitions=1)
    dleft.calculate_spatial_partitions()
    dright.calculate_spatial_partitions()

    result = dleft.sjoin(dright, predicate=predicate)
    expected = left.sjoin(right, predicate=predicate)
    # This window is outside the right geometry but intersects the left one.
    assert len(expected.cx[3:4, -1:1]) == 1
    assert_geodataframe_equal(result.cx[3:4, -1:1].compute(), expected.cx[3:4, -1:1])


@pytest.mark.parametrize("source", ["memory", "parquet", "feather"])
def test_sjoin_mixed_point_partitions(source, tmp_path):
    left = geopandas.GeoDataFrame(
        {"feature": [0, 1, 4, 2, 3, 5]},
        geometry=[
            shapely.Point(0, 0),
            shapely.Point(10, 0),
            None,
            shapely.MultiPoint([(0, 0), (10, 0)]),
            None,
            None,
        ],
        crs="EPSG:4326",
    )
    if source == "memory":
        frame = dask_geopandas.from_geopandas(left, npartitions=2)
        frame.calculate_spatial_partitions()
    else:
        pytest.importorskip("pyarrow")
        for i in (0, 1):
            part = left.iloc[3 * i : 3 * i + 3]
            getattr(part, f"to_{source}")(tmp_path / f"part.{i}.{source}")
        frame = getattr(dask_geopandas, f"read_{source}")(tmp_path)

    region = geopandas.GeoDataFrame(geometry=[shapely.box(-1, -1, 1, 1)], crs=left.crs)
    right = dask_geopandas.from_geopandas(region, npartitions=1)
    right.calculate_spatial_partitions()
    joined = frame.sjoin(right)

    # The point-only partition can still be pruned at x=1; the other cannot.
    assert [extent.bounds[2] for extent in joined.spatial_partitions] == [1, 10]
    assert joined.cx[9:11, -1:1].compute().feature.tolist() == [2]
    assert sorted(joined.compute().feature) == sorted(left.sjoin(region).feature)


def test_sjoin_does_not_reuse_point_types_after_geometry_assignment():
    left = geopandas.GeoDataFrame(
        {"road": geopandas.GeoSeries([shapely.LineString([(0, 0), (10, 0)]), None])},
        geometry=[shapely.Point(0, 0), shapely.Point(10, 0)],
    )
    region = geopandas.GeoDataFrame(geometry=[shapely.box(-1, -1, 1, 1)])
    frame = dask_geopandas.from_geopandas(left, npartitions=1)
    right = dask_geopandas.from_geopandas(region, npartitions=1)
    frame.calculate_spatial_partitions()
    right.calculate_spatial_partitions()
    frame["geometry"] = frame["road"]

    joined = frame.sjoin(right)
    assert len(joined.cx[9:11, -1:1].compute()) == 1


@pytest.mark.parametrize("predicate", ["covers", "touches"])
def test_single_point_contact_keeps_tight_bounds(predicate):
    left = geopandas.GeoDataFrame(geometry=[shapely.Point(0, 0), shapely.Point(10, 0)])
    geom = shapely.Point(0, 0) if predicate == "covers" else shapely.box(0, -1, 1, 1)
    right = geopandas.GeoDataFrame(geometry=[geom])
    lframe = dask_geopandas.from_geopandas(left, npartitions=1)
    rframe = dask_geopandas.from_geopandas(right, npartitions=1)
    lframe.calculate_spatial_partitions()
    rframe.calculate_spatial_partitions()

    joined = lframe.sjoin(rframe, predicate=predicate)
    extent = lframe.spatial_partitions.iloc[0].intersection(
        rframe.spatial_partitions.iloc[0]
    )
    assert joined.spatial_partitions.iloc[0].equals(extent)
    assert_geodataframe_equal(joined.compute(), left.sjoin(right, predicate=predicate))
