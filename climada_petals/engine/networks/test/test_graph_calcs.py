"""
This file is part of CLIMADA.

Copyright (C) 2017 ETH Zurich, CLIMADA contributors listed in AUTHORS.

CLIMADA is free software: you can redistribute it and/or modify it under the
terms of the GNU General Public License as published by the Free
Software Foundation, version 3.

CLIMADA is distributed in the hope that it will be useful, but WITHOUT ANY
WARRANTY; without even the implied warranty of MERCHANTABILITY or FITNESS FOR A
PARTICULAR PURPOSE.  See the GNU General Public License for more details.

You should have received a copy of the GNU General Public License along
with CLIMADA. If not, see <https://www.gnu.org/licenses/>.

---

Tests for the GraphCalcs graph toolkit (graph_calcs)

Most tests use the toy networks defined in conftest.py, e.g. the chain

    people(0) -> road(1) -> road(2) -> road(3) -> healthcare(4)

optionally extended by a remote healthcare node 5 at (4, 50).
"""

import copy as cp

import geopandas as gpd
import igraph as ig
import numpy as np
import pandas as pd
import pytest
from shapely.geometry import Point

from climada.util.constants import ONE_LAT_KM
from climada_petals.engine.networks.graph_calcs import GraphCalcs


def make_enduser_dependencies(graph_calcs, dep_table):
    """Create the dependency edges of all enduser rows of ``dep_table``."""
    for _, row in dep_table[dep_table["type_I"] == "enduser"].iterrows():
        graph_calcs.calc_dependencies(
            source_attrs={"ci_type": row.source},
            target_attrs={"ci_type": row.target},
            via_attrs={"ci_type": "road"},
            link_attrs={"ci_type": f"dependency_{row.source}_{row.target}"},
            link_condition=row.link_condition,
            dist_thresh=row.link_thresh,
            dur_thresh=np.inf,
            k=1,
            bidir_link=False,  # dependencies are directed
        )


def people_attr(graph, attr):
    """Values of vertex attribute ``attr`` for all people vertices."""
    return graph.vs.select(ci_type="people")[attr]


def test_graph_calcs_init(network_with_ci_types):
    """Test GraphCalcs initialization"""
    gc = GraphCalcs(network=network_with_ci_types)

    assert gc.network is network_with_ci_types
    assert gc._graph is None
    # the graph is built on first access and is always directed
    assert gc.graph.is_directed()


def test_graph_calcs_build_graph(graph_calcs):
    """Test building graph from network"""
    graph = graph_calcs.build_graph()

    assert isinstance(graph, ig.Graph)
    assert graph.vcount() == 5
    assert graph.ecount() == 4


def test_graph_calcs_graph_property_lazy_load(graph_calcs):
    """Test that graph property lazy loads the graph"""
    assert graph_calcs._graph is None

    graph = graph_calcs.graph

    assert graph is not None
    assert isinstance(graph, ig.Graph)


def test_graph_calcs_reset_graph(graph_calcs):
    """Test invalidating cached graph"""
    _ = graph_calcs.graph  # Load graph
    assert graph_calcs._graph is not None

    graph_calcs.reset_graph()

    assert graph_calcs._graph is None


def test_filter_vertices_single_attr(graph_calcs_with_remote_node):
    """Test filtering vertices by single attribute"""
    graph_calcs_with_remote_node.build_graph()

    df_vs = GraphCalcs._filter_vertices(
        graph_calcs_with_remote_node.graph, {"ci_type": "healthcare"}
    )

    assert len(df_vs) == 2
    assert all(df_vs["ci_type"] == "healthcare")


def test_filter_vertices_multiple_attrs(graph_calcs_with_remote_node):
    """Test filtering vertices by multiple attributes"""
    graph_calcs_with_remote_node.build_graph()

    df_vs = GraphCalcs._filter_vertices(
        graph_calcs_with_remote_node.graph, {"ci_type": "healthcare", "func_tot": 1}
    )

    assert len(df_vs) == 2
    assert all(df_vs["ci_type"] == "healthcare")
    assert all(df_vs["func_tot"] == 1)


def test_filter_edges_by_ci_type(graph_calcs):
    """Test filtering edges by CI type"""
    graph_calcs.build_graph()

    df_es_match = GraphCalcs._filter_edges(graph_calcs.graph, {"ci_type": "road"})
    df_es_not = GraphCalcs._filter_edges(graph_calcs.graph, {"ci_type": "river"})

    assert len(df_es_match) == 4
    assert len(df_es_not) == 0


def test_get_subgraph2graph_vsdict(graph_calcs):
    """Test vertex mapping from subgraph to graph"""
    graph_calcs.build_graph()
    graph = graph_calcs.graph

    # Create a subgraph with all vertices
    subgraph = graph.induced_subgraph(range(graph.vcount()))
    subgraph.vs["_orig_id"] = [1, 0, 3, 2, 4]

    mapping = GraphCalcs._get_subgraph2graph_vsdict(graph, subgraph)

    assert isinstance(mapping, dict)
    assert mapping == {0: 1, 1: 0, 2: 3, 3: 2, 4: 4}


def test_get_subgraph2graph_esdict(graph_calcs):
    """Test edge mapping from subgraph to graph"""
    graph_calcs.build_graph()
    graph = graph_calcs.graph

    # Create a subgraph with all vertices
    subgraph = graph.induced_subgraph(range(graph.vcount()))
    subgraph.es["_orig_id"] = [1, 2, 0, 3]

    mapping = GraphCalcs._get_subgraph2graph_esdict(graph, subgraph)

    assert isinstance(mapping, dict)
    assert mapping == {0: 1, 1: 2, 2: 0, 3: 3}


def test_select_closest_k_basic():
    """Test selecting k nearest neighbors"""
    # Create source and target node GeoDataFrames
    gdf_vs_target = gpd.GeoDataFrame(
        {"id": [0, 1], "geometry": [Point(0, 0), Point(3, 3)]},
        geometry="geometry",
        crs="EPSG:4326",
    )
    gdf_vs_source = gpd.GeoDataFrame(
        {"id": [2, 3], "geometry": [Point(1, 1), Point(2, 2)]},
        geometry="geometry",
        crs="EPSG:4326",
    )

    v_ids_source, v_ids_target = GraphCalcs._select_closest_k(
        gdf_vs_source,
        gdf_vs_target,
        dist_thresh=np.inf,
        crs=gdf_vs_source.crs,
        bidir=False,
        k=1,
    )

    assert len(v_ids_source) > 0
    assert len(v_ids_source) == len(v_ids_target)
    np.testing.assert_array_equal(v_ids_target, [0, 1])
    np.testing.assert_array_equal(v_ids_source, [2, 3])


def test_select_closest_k_dist():
    """Test selecting k nearest neighbors with distance threshold"""
    # Create source and target node GeoDataFrames
    gdf_vs_target = gpd.GeoDataFrame(
        {"id": [0, 1], "geometry": [Point(0, 0), Point(6, 6)]},
        geometry="geometry",
        crs="EPSG:4326",
    )
    gdf_vs_source = gpd.GeoDataFrame(
        {"id": [2, 3], "geometry": [Point(1, 1), Point(2, 2)]},
        geometry="geometry",
        crs="EPSG:4326",
    )
    dist_th = 2 * (ONE_LAT_KM * 1000)
    v_ids_source, v_ids_target = GraphCalcs._select_closest_k(
        gdf_vs_source,
        gdf_vs_target,
        dist_thresh=dist_th,
        crs=gdf_vs_source.crs,
        bidir=False,
        k=1,
    )

    assert len(v_ids_source) > 0
    assert len(v_ids_source) == len(v_ids_target)
    np.testing.assert_array_equal(v_ids_target, [0])
    np.testing.assert_array_equal(v_ids_source, [2])


def test_select_closest_k_projected_crs():
    """Test _select_closest_k with projected CRS: threshold in metres, no conversion."""
    gdf_vs_target = gpd.GeoDataFrame(
        {"id": [0], "geometry": [Point(500000, 5000000)]},
        geometry="geometry",
        crs="EPSG:32632",
    )
    gdf_vs_source = gpd.GeoDataFrame(
        {"id": [1, 2], "geometry": [Point(500100, 5000000), Point(501000, 5000000)]},
        geometry="geometry",
        crs="EPSG:32632",
    )
    # 500 m threshold — source 1 at 100 m matches, source 2 at 1000 m does not
    v_ids_source, v_ids_target = GraphCalcs._select_closest_k(
        gdf_vs_source,
        gdf_vs_target,
        dist_thresh=500,
        crs=gdf_vs_source.crs,
        bidir=False,
        k=1,
    )
    assert len(v_ids_source) == 1
    np.testing.assert_array_equal(v_ids_source, [1])
    np.testing.assert_array_equal(v_ids_target, [0])


def test_select_closest_k_projected_crs_below_thresh():
    """Test _select_closest_k with projected CRS when threshold is too tight."""
    gdf_vs_target = gpd.GeoDataFrame(
        {"id": [0], "geometry": [Point(500000, 5000000)]},
        geometry="geometry",
        crs="EPSG:32632",
    )
    gdf_vs_source = gpd.GeoDataFrame(
        {"id": [1, 2], "geometry": [Point(500100, 5000000), Point(501000, 5000000)]},
        geometry="geometry",
        crs="EPSG:32632",
    )
    # 50 m threshold — closest source is 100 m away → no match
    v_ids_source, v_ids_target = GraphCalcs._select_closest_k(
        gdf_vs_source,
        gdf_vs_target,
        dist_thresh=50,
        crs=gdf_vs_source.crs,
        bidir=False,
        k=1,
    )
    assert len(v_ids_source) == 0
    assert len(v_ids_target) == 0


def test_select_closest_k_geographic_no_auto_convert():
    """Test _select_closest_k with geographic CRS and dist_auto_convert=False.

    When auto-conversion is disabled, the threshold is treated as degrees
    (the native unit of the geographic CRS).
    """
    gdf_vs_target = gpd.GeoDataFrame(
        {"id": [0, 1], "geometry": [Point(0, 0), Point(6, 6)]},
        geometry="geometry",
        crs="EPSG:4326",
    )
    gdf_vs_source = gpd.GeoDataFrame(
        {"id": [2, 3], "geometry": [Point(1, 1), Point(2, 2)]},
        geometry="geometry",
        crs="EPSG:4326",
    )
    # threshold = 2 degrees (no auto-conversion)
    # Target(0,0) → Source(1,1) at Euclidean ~1.41° < 2° → match
    # Target(6,6) → Source(2,2) at Euclidean ~5.66° > 2° → no match
    v_ids_source, v_ids_target = GraphCalcs._select_closest_k(
        gdf_vs_source,
        gdf_vs_target,
        dist_thresh=2,
        crs=gdf_vs_source.crs,
        bidir=False,
        k=1,
        dist_auto_convert=False,
    )
    assert len(v_ids_source) == 1
    np.testing.assert_array_equal(v_ids_source, [2])
    np.testing.assert_array_equal(v_ids_target, [0])


def test_funcstates_sum(graph_calcs):
    """Test summing functional states"""
    graph_calcs.build_graph()

    v_sum, e_sum = graph_calcs.funcstates_sum()

    assert isinstance(v_sum, (int, float))
    assert isinstance(e_sum, (int, float))
    assert v_sum == 5
    assert e_sum == 4


def test_funcstates_sum_with_failures(graph_calcs):
    """Test summing functional states with some failures"""
    graph_calcs.build_graph()

    # Set some vertices to failed state
    graph_calcs.graph.vs[1]["func_tot"] = 0
    graph_calcs.graph.es[0]["func_tot"] = 0

    v_sum, e_sum = graph_calcs.funcstates_sum()

    # Should reflect the failures
    assert v_sum == 4
    assert e_sum == 3


def test_create_subgraph_filter(graph_calcs_with_remote_node):
    """Test creating subgraph with filtered vertices"""
    graph_calcs_with_remote_node.build_graph()

    source_attrs = {"ci_type": "healthcare"}
    target_attrs = {"ci_type": "people"}
    via_attrs = {"ci_type": "road"}

    subgraph = graph_calcs_with_remote_node._create_subgraph(
        source_attrs, target_attrs, via_attrs
    )

    assert isinstance(subgraph, ig.Graph)
    assert (
        subgraph.vcount() == 6
    )  # 3 func road node + 1 people node + 2 healthcare nodes
    assert subgraph.ecount() == 5  # 5 edge func between func road nodes and healthcare
    assert (
        set(subgraph.vs["ci_type"]).difference({"healthcare", "road", "people"})
        == set()
    )
    assert set(subgraph.es["ci_type"]).difference({"road"}) == set()
    # the internal index is kept on the subgraph only, not on the graph
    graph = graph_calcs_with_remote_node.graph
    assert "_orig_id" in subgraph.vs.attributes()
    assert "_orig_id" not in graph.vs.attributes()
    assert "_orig_id" not in graph.es.attributes()


def test_create_subgraph_filter_source(graph_calcs_with_source_fail):
    """Test creating subgraph with filtered vertices"""
    graph_calcs_with_source_fail.build_graph()

    source_attrs = {"ci_type": "healthcare", "func_tot": 1}
    target_attrs = {"ci_type": "people"}
    via_attrs = {"ci_type": "road"}

    subgraph = graph_calcs_with_source_fail._create_subgraph(
        source_attrs, target_attrs, via_attrs
    )

    assert isinstance(subgraph, ig.Graph)
    assert subgraph.vcount() == 4  # 3 func road node + 1 people node
    assert subgraph.ecount() == 3  # 3 edge func between func road
    # assert set(subgraph.vs.select(ci_type='healthcare')['func_tot']) == set()
    assert set(subgraph.vs["ci_type"]).difference({"road", "people"}) == set()
    assert set(subgraph.es["ci_type"]).difference({"road"}) == set()


def test_create_subgraph_filter_via(graph_calcs_with_edge_ci_fail):
    """Test creating subgraph with filtered vertices"""
    graph_calcs_with_edge_ci_fail.build_graph()

    source_attrs = {"ci_type": "road"}
    target_attrs = {"ci_type": "healthcare"}
    via_attrs = {"ci_type": "road", "func_tot": 1}

    subgraph = graph_calcs_with_edge_ci_fail._create_subgraph(
        source_attrs, target_attrs, via_attrs
    )

    assert isinstance(subgraph, ig.Graph)
    assert subgraph.vcount() == 5  # 3 func road node + 2 healthcare nodes
    assert subgraph.ecount() == 3  # 3 edge func between func road nodes and healthcare
    assert set(subgraph.es.select(ci_type="road")["func_tot"]) == {1}
    assert set(subgraph.vs["ci_type"]).difference({"healthcare", "road"}) == set()
    assert set(subgraph.es["ci_type"]).difference({"road"}) == set()


def test_link_vertices_edgecond(graph_calcs):
    """Test linking vertices based on edge conditions"""
    graph_calcs.build_graph()
    initial_edge_count = graph_calcs.graph.ecount()

    # This should add edges based on condition
    graph_calcs.link_vertices_edgecond(
        target_attrs={"ci_type": "healthcare"},
        edge_attrs={"ci_type": "road"},
        link_attrs={"ci_type": "dependency_road_healthcare"},
    )
    dep_edges = graph_calcs.graph.es.select(ci_type="dependency_road_healthcare")
    # the only road edge incident to the hospital (4) comes from road node 3
    assert [(e.source, e.target) for e in dep_edges] == [(3, 4)]
    assert graph_calcs.graph.ecount() == initial_edge_count + 1


def test_link_vertices_edgecond_deduplicates_pairs(graph_calcs):
    """A pair connected by edges in both directions is linked only once."""
    graph_calcs.build_graph()
    # road link 0->1 exists; add the reverse 1->0
    graph_calcs.graph.add_edge(1, 0, ci_type="road", distance=157200.0)

    graph_calcs.link_vertices_edgecond(
        target_attrs={"ci_type": "people"},
        edge_attrs={"ci_type": "road"},
        link_attrs={"ci_type": "dependency_road_people"},
    )

    dep_edges = graph_calcs.graph.es.select(ci_type="dependency_road_people")
    assert [(e.source, e.target) for e in dep_edges] == [(1, 0)]


@pytest.mark.parametrize(
    "k, expected_pairs",
    [
        (1, [(2, 0)]),  # only the closest road node
        (2, [(2, 0), (1, 0)]),
        (None, [(2, 0), (1, 0)]),  # all connected road nodes, closest first
    ],
)
def test_link_vertices_edgecond_k(graph_calcs, k, expected_pairs):
    """At most k sources per target are linked, the closest ones first."""
    graph_calcs.build_graph()
    # people (0) are connected to road node 1 (157.2 km) and road node 2 (1 km)
    graph_calcs.graph.add_edge(2, 0, ci_type="road", distance=1000.0)

    graph_calcs.link_vertices_edgecond(
        target_attrs={"ci_type": "people"},
        edge_attrs={"ci_type": "road"},
        link_attrs={"ci_type": "dependency_road_people"},
        k=k,
    )

    dep_edges = graph_calcs.graph.es.select(ci_type="dependency_road_people")
    assert [(e.source, e.target) for e in dep_edges] == expected_pairs


def test_calc_dependencies_edgecond_uses_k(graph_calcs):
    """calc_dependencies passes the number of links (k) to the edge condition."""
    graph_calcs.build_graph()
    graph_calcs.graph.add_edge(2, 0, ci_type="road", distance=1000.0)

    graph_calcs.calc_dependencies(
        source_attrs={"ci_type": "road"},
        target_attrs={"ci_type": "people"},
        via_attrs={},
        link_attrs={"ci_type": "dependency_road_people"},
        link_condition="edgecond",
        dist_thresh=None,
        dur_thresh=np.inf,
        k=1,
        bidir_link=False,
    )

    dep_edges = graph_calcs.graph.es.select(ci_type="dependency_road_people")
    assert [(e.source, e.target) for e in dep_edges] == [(2, 0)]


def test_link_vertices_edgecond_empty_target(graph_calcs):
    """No edges created when target filter matches no vertices."""
    graph_calcs.build_graph()
    initial_edge_count = graph_calcs.graph.ecount()

    graph_calcs.link_vertices_edgecond(
        target_attrs={"ci_type": "nonexistent_type"},
        edge_attrs={"ci_type": "road"},
        link_attrs={"ci_type": "dep_road_none"},
    )

    assert graph_calcs.graph.ecount() == initial_edge_count
    assert "dep_road_none" not in graph_calcs.graph.es["ci_type"]


def test_link_clusters_no_clusters(graph_calcs):
    """Test link_clusters when network is already connected"""
    graph_calcs.build_graph()
    initial_edge_count = graph_calcs.graph.ecount()

    graph_calcs.link_clusters(
        dist_thresh=np.inf, link_attrs={"ci_type": "cluster_link"}
    )

    # Should not add edges if already connected

    assert "cluster_link" not in graph_calcs.graph.es["ci_type"]


def test_link_clusters_with_threshold_low(graph_calcs_with_remote_node_missing_edge):
    """No link is created if the clusters are further apart than dist_thresh."""
    gc = graph_calcs_with_remote_node_missing_edge
    gc.build_graph()
    initial_edge_count = gc.graph.ecount()

    gc.link_clusters(dist_thresh=1000, link_attrs={"ci_type": "cluster_link"})

    assert gc.graph.ecount() == initial_edge_count
    assert "cluster_link" not in gc.graph.es["ci_type"]
    assert len(gc.graph.connected_components(mode="weak")) == 2


def test_link_clusters_with_threshold_high(graph_calcs_with_remote_node_missing_edge):
    """Test link_clusters with distance threshold"""
    graph_calcs_with_remote_node_missing_edge.build_graph()
    initial_edge_count = graph_calcs_with_remote_node_missing_edge.graph.ecount()
    graph_calcs_with_remote_node_missing_edge.link_clusters(
        dist_thresh=np.inf,
        link_attrs={"ci_type": "cluster_link"},
    )

    # Verify method completes
    assert (
        graph_calcs_with_remote_node_missing_edge.graph.ecount()
        == initial_edge_count + 1
    )
    assert (
        len(
            graph_calcs_with_remote_node_missing_edge.graph.connected_components(
                mode="weak"
            )
        )
        == 1
    )
    assert (
        "cluster_link" in graph_calcs_with_remote_node_missing_edge.graph.es["ci_type"]
    )
    assert graph_calcs_with_remote_node_missing_edge.graph.es.select(
        ci_type="cluster_link"
    )["geometry"][0].bounds[0:2] == (4, 4)
    assert graph_calcs_with_remote_node_missing_edge.graph.es.select(
        ci_type="cluster_link"
    )["geometry"][0].bounds[2:4] == (4, 50)


def test_link_clusters_projected_crs_high_thresh(
    graph_calcs_projected_disconnected,
):
    """Test link_clusters with projected CRS and sufficient threshold.

    Node 3 at (501000, 5000000) is 800 m from node 2 at (500200, 5000000).
    A 1000 m threshold should link the clusters.
    """
    graph_calcs_projected_disconnected.build_graph()
    initial_edge_count = graph_calcs_projected_disconnected.graph.ecount()

    graph_calcs_projected_disconnected.link_clusters(
        dist_thresh=1000,
        link_attrs={"ci_type": "cluster_link"},
    )

    assert graph_calcs_projected_disconnected.graph.ecount() == initial_edge_count + 1
    assert "cluster_link" in graph_calcs_projected_disconnected.graph.es["ci_type"]
    new_edge = graph_calcs_projected_disconnected.graph.es.select(
        ci_type="cluster_link"
    )[0]


def test_link_clusters_projected_crs_low_thresh(
    graph_calcs_projected_disconnected,
):
    """Test link_clusters with projected CRS and insufficient threshold.

    Closest gap is 800 m; a 500 m threshold should not link.
    """
    graph_calcs_projected_disconnected.build_graph()
    initial_edge_count = graph_calcs_projected_disconnected.graph.ecount()

    graph_calcs_projected_disconnected.link_clusters(
        dist_thresh=500,
        link_attrs={"ci_type": "cluster_link"},
    )

    assert graph_calcs_projected_disconnected.graph.ecount() == initial_edge_count
    assert "cluster_link" not in graph_calcs_projected_disconnected.graph.es["ci_type"]


def test_link_clusters_geographic_no_auto_convert(
    graph_calcs_with_remote_node_missing_edge,
):
    """Test link_clusters with geographic CRS and dist_auto_convert=False.

    Remote node at (4, 50) is ~46 degrees from nearest connected node (4, 4).
    With auto-conversion disabled, threshold is in degrees.
    """
    graph_calcs_with_remote_node_missing_edge.build_graph()
    initial_edge_count = graph_calcs_with_remote_node_missing_edge.graph.ecount()

    # 50 degrees > 46 degrees → should link
    graph_calcs_with_remote_node_missing_edge.link_clusters(
        dist_thresh=50,
        dist_auto_convert=False,
        link_attrs={"ci_type": "cluster_link"},
    )

    assert (
        graph_calcs_with_remote_node_missing_edge.graph.ecount()
        == initial_edge_count + 1
    )
    assert (
        "cluster_link" in graph_calcs_with_remote_node_missing_edge.graph.es["ci_type"]
    )


def test_link_clusters_geographic_no_auto_convert_low_thresh(
    graph_calcs_with_remote_node_missing_edge,
):
    """Test link_clusters with geographic CRS and dist_auto_convert=False.

    10 degrees < 46 degrees → should not link.
    """
    graph_calcs_with_remote_node_missing_edge.build_graph()
    initial_edge_count = graph_calcs_with_remote_node_missing_edge.graph.ecount()

    graph_calcs_with_remote_node_missing_edge.link_clusters(
        dist_thresh=10,
        dist_auto_convert=False,
        link_attrs={"ci_type": "cluster_link"},
    )

    assert (
        graph_calcs_with_remote_node_missing_edge.graph.ecount() == initial_edge_count
    )
    assert (
        "cluster_link"
        not in graph_calcs_with_remote_node_missing_edge.graph.es["ci_type"]
    )


def test_link_vertices_closest_k_projected_crs(
    graph_calcs_projected_disconnected,
):
    """Test link_vertices_closest_k with projected CRS.

    People node at (500000, 5000000), closest road node at (500100, 5000000)
    = 100 m.  A 500 m threshold should link them.
    """
    graph_calcs_projected_disconnected.build_graph()
    initial_edge_count = graph_calcs_projected_disconnected.graph.ecount()

    graph_calcs_projected_disconnected.link_vertices_closest_k(
        source_attrs={"ci_type": "road"},
        target_attrs={"ci_type": "people"},
        link_attrs={"ci_type": "link_road_people"},
        dist_thresh=500,
        bidir=False,
        k=1,
    )

    assert graph_calcs_projected_disconnected.graph.ecount() == initial_edge_count + 1
    assert "link_road_people" in graph_calcs_projected_disconnected.graph.es["ci_type"]


def test_link_vertices_closest_k_projected_crs_low_thresh(
    graph_calcs_projected_disconnected,
):
    """Test link_vertices_closest_k with projected CRS and tight threshold.

    Closest road node is 100 m away; 50 m threshold should not link.
    """
    graph_calcs_projected_disconnected.build_graph()
    initial_edge_count = graph_calcs_projected_disconnected.graph.ecount()

    graph_calcs_projected_disconnected.link_vertices_closest_k(
        source_attrs={"ci_type": "road"},
        target_attrs={"ci_type": "people"},
        link_attrs={"ci_type": "link_road_people"},
        dist_thresh=50,
        bidir=False,
        k=1,
    )

    assert graph_calcs_projected_disconnected.graph.ecount() == initial_edge_count
    assert (
        "link_road_people" not in graph_calcs_projected_disconnected.graph.es["ci_type"]
    )


def test_link_vertices_closest_k_low_thresh(graph_calcs):
    """Test linking vertices by k-nearest neighbors"""
    graph_calcs.build_graph()
    initial_edge_count = graph_calcs.graph.ecount()

    graph_calcs.link_vertices_closest_k(
        source_attrs={"ci_type": "road"},
        target_attrs={"ci_type": "people"},
        link_attrs={"ci_type": "link_road_people"},
        dist_thresh=1000,
        bidir=False,
        k=1,
    )

    # Should not add any edge
    assert graph_calcs.graph.ecount() == initial_edge_count
    assert "link_road_people" not in graph_calcs.graph.es["ci_type"]


def test_link_vertices_closest_k_empty_source(graph_calcs):
    """No edges created when source filter matches no vertices."""
    graph_calcs.build_graph()
    initial_edge_count = graph_calcs.graph.ecount()

    graph_calcs.link_vertices_closest_k(
        source_attrs={"ci_type": "nonexistent_type"},
        target_attrs={"ci_type": "people"},
        link_attrs={"ci_type": "link_none_people"},
        dist_thresh=np.inf,
        bidir=False,
        k=1,
    )

    assert graph_calcs.graph.ecount() == initial_edge_count
    assert "link_none_people" not in graph_calcs.graph.es["ci_type"]


def test_link_vertices_closest_k_empty_target(graph_calcs):
    """No edges created when target filter matches no vertices."""
    graph_calcs.build_graph()
    initial_edge_count = graph_calcs.graph.ecount()

    graph_calcs.link_vertices_closest_k(
        source_attrs={"ci_type": "road"},
        target_attrs={"ci_type": "nonexistent_type"},
        link_attrs={"ci_type": "link_road_none"},
        dist_thresh=np.inf,
        bidir=False,
        k=1,
    )

    assert graph_calcs.graph.ecount() == initial_edge_count
    assert "link_road_none" not in graph_calcs.graph.es["ci_type"]


def test_link_vertices_closest_k_empty_both(graph_calcs):
    """No edges created when both source and target filters match nothing."""
    graph_calcs.build_graph()
    initial_edge_count = graph_calcs.graph.ecount()

    graph_calcs.link_vertices_closest_k(
        source_attrs={"ci_type": "fake_source"},
        target_attrs={"ci_type": "fake_target"},
        link_attrs={"ci_type": "link_fake"},
        dist_thresh=np.inf,
        bidir=False,
        k=1,
    )

    assert graph_calcs.graph.ecount() == initial_edge_count
    assert "link_fake" not in graph_calcs.graph.es["ci_type"]


def test_link_vertices_closest_k_high_thresh(graph_calcs):
    """Test linking vertices by k-nearest neighbors"""
    graph_calcs.build_graph()
    initial_edge_count = graph_calcs.graph.ecount()

    graph_calcs.link_vertices_closest_k(
        source_attrs={"ci_type": "road"},
        target_attrs={"ci_type": "people"},
        link_attrs={"ci_type": "link_road_people"},
        dist_thresh=np.inf,
        bidir=False,
        k=1,
    )

    # Should add at least one edge
    assert graph_calcs.graph.ecount() == initial_edge_count + 1
    assert "link_road_people" in graph_calcs.graph.es["ci_type"]


def test_link_vertices_closest_k_bidir(graph_calcs):
    """Test linking vertices by k-nearest neighbors"""
    graph_calcs.build_graph()
    initial_edge_count = graph_calcs.graph.ecount()

    graph_calcs.link_vertices_closest_k(
        source_attrs={"ci_type": "road"},
        target_attrs={"ci_type": "people"},
        link_attrs={"ci_type": "link_road_people"},
        dist_thresh=np.inf,
        bidir=True,
        k=1,
    )

    # Should add at least one edge
    assert graph_calcs.graph.ecount() == initial_edge_count + 2
    assert "link_road_people" in graph_calcs.graph.es["ci_type"]


def test_link_vertices_shortest_paths_single(graph_calcs):
    """Test linking via shortest paths with k=1"""
    graph_calcs.build_graph()
    initial_edge_count = graph_calcs.graph.ecount()

    graph_calcs.link_vertices_shortest_paths(
        source_attrs={"ci_type": "road"},
        target_attrs={"ci_type": "people"},
        via_attrs={"ci_type": "road"},
        link_attrs={"ci_type": "shortest_path_link"},
        dist_thresh=10e6,
        criterion="distance",
        k=1,
        bidir=False,
    )

    # Should add edges based on shortest paths
    assert graph_calcs.graph.ecount() == initial_edge_count + 1
    assert "shortest_path_link" in graph_calcs.graph.es["ci_type"]


def test_link_vertices_shortest_paths_multiple(graph_calcs):
    """Test linking via shortest paths with k>1"""
    graph_calcs.build_graph()
    initial_edge_count = graph_calcs.graph.ecount()

    graph_calcs.link_vertices_shortest_paths(
        source_attrs={"ci_type": "road"},
        target_attrs={"ci_type": "healthcare"},
        via_attrs={"ci_type": "road"},
        link_attrs={"ci_type": "multi_path_link"},
        dist_thresh=10e6,
        criterion="distance",
        k=2,
        bidir=False,
    )

    # the two road nodes closest to the hospital (4) along the road are 3 and 2
    new_edges = graph_calcs.graph.es.select(ci_type="multi_path_link")
    assert graph_calcs.graph.ecount() == initial_edge_count + 2
    assert {e.source for e in new_edges} == {2, 3}
    assert {e.target for e in new_edges} == {4}


def test_link_vertices_shortest_paths_k1_selects_closest(graph_calcs_with_remote_node):
    """k=1 selects only the single closest source per target."""
    graph_calcs_with_remote_node.build_graph()

    graph_calcs_with_remote_node.link_vertices_shortest_paths(
        source_attrs={"ci_type": "healthcare"},
        target_attrs={"ci_type": "people"},
        via_attrs={"ci_type": "road"},
        link_attrs={"ci_type": "dep_health_people"},
        dist_thresh=10e6,
        criterion="distance",
        k=1,
        bidir=False,
    )

    new_edges = [
        e
        for e in graph_calcs_with_remote_node.graph.es
        if e["ci_type"] == "dep_health_people"
    ]
    assert len(new_edges) == 1
    # closest healthcare (node 4, path ~628800 m) must be chosen
    # over the remote one (node 5, path ~7314400 m)
    assert {e.source for e in new_edges} == {4}
    assert {e.target for e in new_edges} == {0}
    assert all(e["distance"] < 10e6 for e in new_edges)


def test_link_vertices_shortest_paths_k2_selects_two(graph_calcs_with_remote_node):
    """k=2 selects up to 2 closest sources per target."""
    graph_calcs_with_remote_node.build_graph()

    graph_calcs_with_remote_node.link_vertices_shortest_paths(
        source_attrs={"ci_type": "healthcare"},
        target_attrs={"ci_type": "people"},
        via_attrs={"ci_type": "road"},
        link_attrs={"ci_type": "dep_health_people"},
        dist_thresh=10e6,
        criterion="distance",
        k=2,
        bidir=False,
    )

    new_edges = [
        e
        for e in graph_calcs_with_remote_node.graph.es
        if e["ci_type"] == "dep_health_people"
    ]
    assert len(new_edges) == 2
    assert {e.source for e in new_edges} == {4, 5}
    assert {e.target for e in new_edges} == {0}
    assert all(e["distance"] < 10e6 for e in new_edges)


def test_link_vertices_shortest_paths_k_respects_dist_thresh(
    graph_calcs_with_remote_node,
):
    """k=2 but dist_thresh excludes the farther source."""
    graph_calcs_with_remote_node.build_graph()

    graph_calcs_with_remote_node.link_vertices_shortest_paths(
        source_attrs={"ci_type": "healthcare"},
        target_attrs={"ci_type": "people"},
        via_attrs={"ci_type": "road"},
        link_attrs={"ci_type": "dep_health_people"},
        dist_thresh=1e6,  # excludes remote healthcare (~7.3 M m away)
        criterion="distance",
        k=2,
        bidir=False,
    )

    new_edges = [
        e
        for e in graph_calcs_with_remote_node.graph.es
        if e["ci_type"] == "dep_health_people"
    ]
    assert len(new_edges) == 1
    assert {e.source for e in new_edges} == {4}
    assert {e.target for e in new_edges} == {0}
    assert all(e["distance"] < 1e6 for e in new_edges)


def test_link_vertices_shortest_paths_k_exceeds_sources(
    graph_calcs_with_remote_node,
):
    """k larger than available sources links all sources within threshold."""
    graph_calcs_with_remote_node.build_graph()

    graph_calcs_with_remote_node.link_vertices_shortest_paths(
        source_attrs={"ci_type": "healthcare"},
        target_attrs={"ci_type": "people"},
        via_attrs={"ci_type": "road"},
        link_attrs={"ci_type": "dep_health_people"},
        dist_thresh=10e6,
        criterion="distance",
        k=10,  # much larger than the 2 available sources
        bidir=False,
    )

    new_edges = [
        e
        for e in graph_calcs_with_remote_node.graph.es
        if e["ci_type"] == "dep_health_people"
    ]
    assert len(new_edges) == 2  # capped at the 2 available healthcare nodes


def test_prefilter_geo_filters_far_targets(graph_calcs_with_remote_node):
    """Prefilter keeps only targets within geographic threshold of any source."""
    graph_calcs_with_remote_node.build_graph()

    df_vs = graph_calcs_with_remote_node.graph.get_vertex_dataframe()
    df_vs_source = GraphCalcs._filter_vertices(df_vs, {"ci_type": "road"})
    df_vs_target = GraphCalcs._filter_vertices(df_vs, {"ci_type": "healthcare"})

    # without crs: threshold in degrees. Near healthcare node (id=4) should be
    # kept, remote healthcare node (id=5, ~46 degrees away) filtered out.
    source_indices, target_indices = graph_calcs_with_remote_node._prefilter_geo(
        df_vs_source, df_vs_target, dist_thresh=9
    )

    np.testing.assert_array_equal(np.sort(source_indices), np.array([1, 2, 3]))
    np.testing.assert_array_equal(target_indices, np.array([4]))


def test_prefilter_geo_metres(graph_calcs_with_remote_node):
    """With the CRS, the threshold is in metres along the Earth's surface."""
    graph_calcs_with_remote_node.build_graph()
    df_vs = graph_calcs_with_remote_node.graph.get_vertex_dataframe()
    df_vs_source = GraphCalcs._filter_vertices(df_vs, {"ci_type": "road"})
    df_vs_target = GraphCalcs._filter_vertices(df_vs, {"ci_type": "healthcare"})

    # node 4 is ~157 km from road node 3, the remote node 5 ~5000 km away
    source_indices, target_indices = graph_calcs_with_remote_node._prefilter_geo(
        df_vs_source,
        df_vs_target,
        dist_thresh=1e6,
        crs=graph_calcs_with_remote_node.network.crs,
    )

    np.testing.assert_array_equal(np.sort(source_indices), np.array([1, 2, 3]))
    np.testing.assert_array_equal(target_indices, np.array([4]))


def test_prefilter_geo_metres_high_latitude(graph_calcs):
    """At 60 N, a target 1.5 km east of a source is within 2 km.

    With the former metre -> degree conversion (2000 m / 111 km = 0.018 degree)
    it was dropped: 1.5 km east is 0.027 degree of longitude at 60 N.
    """
    df_vs_source = pd.DataFrame({"geometry": [Point(0.027, 60)]}, index=[7])
    df_vs_target = pd.DataFrame({"geometry": [Point(0, 60)]}, index=[8])

    source_indices, target_indices = graph_calcs._prefilter_geo(
        df_vs_source, df_vs_target, dist_thresh=2000, crs="EPSG:4326"
    )

    np.testing.assert_array_equal(source_indices, [7])
    np.testing.assert_array_equal(target_indices, [8])


def test_link_vertices_shortest_paths_with_prefilter_geo_enabled(
    graph_calcs_with_remote_node,
):
    """Test link_vertices_shortest_paths with geographic prefiltering enabled.

    With prefilter_geo=True and dist_thresh=1e6, the remote healthcare node
    (id=5) should be filtered out before computing shortest paths, resulting
    in links only to the near healthcare node (id=4).
    """
    graph_calcs_with_remote_node.build_graph()
    initial_edge_count = graph_calcs_with_remote_node.graph.ecount()

    graph_calcs_with_remote_node.link_vertices_shortest_paths(
        source_attrs={"ci_type": "healthcare"},
        target_attrs={"ci_type": "people"},
        via_attrs={"ci_type": "road"},
        link_attrs={"ci_type": "sp_health_people_filter"},
        dist_thresh=1e6,  # excludes remote healthcare (~7.3M m away)
        criterion="distance",
        k=1,
        bidir=False,
        prefilter_geo=True,  # explicitly enable prefiltering
    )

    new_edges = [
        e
        for e in graph_calcs_with_remote_node.graph.es
        if e["ci_type"] == "sp_health_people_filter"
    ]
    # Should link only to the near healthcare node (id=4)
    assert len(new_edges) == 1
    assert new_edges[0]["distance"] < 1e6
    # Verify the target is people (0) and source is near healthcare (4)
    source_id = new_edges[0].source
    target_id = new_edges[0].target
    assert graph_calcs_with_remote_node.graph.vs[target_id]["ci_type"] == "people"
    assert graph_calcs_with_remote_node.graph.vs[source_id]["ci_type"] == "healthcare"
    assert source_id == 4  # near healthcare, not 5 (remote)


def test_link_vertices_shortest_paths_empty_source(graph_calcs):
    """No edges created when source filter matches no vertices."""
    graph_calcs.build_graph()
    initial_edge_count = graph_calcs.graph.ecount()

    graph_calcs.link_vertices_shortest_paths(
        source_attrs={"ci_type": "nonexistent_type"},
        target_attrs={"ci_type": "people"},
        via_attrs={"ci_type": "road"},
        link_attrs={"ci_type": "sp_none_people"},
        dist_thresh=10e6,
        criterion="distance",
        k=1,
        bidir=False,
    )

    assert graph_calcs.graph.ecount() == initial_edge_count
    assert "sp_none_people" not in graph_calcs.graph.es["ci_type"]


def test_link_vertices_shortest_paths_empty_target(graph_calcs):
    """No edges created when target filter matches no vertices."""
    graph_calcs.build_graph()
    initial_edge_count = graph_calcs.graph.ecount()

    graph_calcs.link_vertices_shortest_paths(
        source_attrs={"ci_type": "road"},
        target_attrs={"ci_type": "nonexistent_type"},
        via_attrs={"ci_type": "road"},
        link_attrs={"ci_type": "sp_road_none"},
        dist_thresh=10e6,
        criterion="distance",
        k=1,
        bidir=False,
    )

    assert graph_calcs.graph.ecount() == initial_edge_count
    assert "sp_road_none" not in graph_calcs.graph.es["ci_type"]


def test_link_vertices_shortest_paths_empty_via(graph_calcs):
    """No edges created when via filter yields an empty subgraph."""
    graph_calcs.build_graph()
    initial_edge_count = graph_calcs.graph.ecount()

    graph_calcs.link_vertices_shortest_paths(
        source_attrs={"ci_type": "road"},
        target_attrs={"ci_type": "people"},
        via_attrs={"ci_type": "nonexistent_type"},
        link_attrs={"ci_type": "sp_no_via"},
        dist_thresh=10e6,
        criterion="distance",
        k=1,
        bidir=False,
    )

    assert graph_calcs.graph.ecount() == initial_edge_count
    assert "sp_no_via" not in graph_calcs.graph.es["ci_type"]


def test_link_vertices_friction_surf_basic(graph_calcs, monkeypatch):
    """Test friction-surface linking creates edges when duration is below threshold."""
    graph_calcs.build_graph()
    graph_calcs.friction_surf = object()
    initial_edge_count = graph_calcs.graph.ecount()

    monkeypatch.setattr(
        GraphCalcs,
        "_calc_friction",
        staticmethod(lambda edge_geoms, friction_surf: np.zeros(len(edge_geoms))),
    )

    graph_calcs.link_vertices_friction_surf(
        source_attrs={"ci_type": "road"},
        target_attrs={"ci_type": "people"},
        link_attrs={"ci_type": "friction_link"},
        dur_thresh=10,
        dist_thresh=np.inf,
        k=1,
        bidir=False,
    )

    assert graph_calcs.graph.ecount() == initial_edge_count + 1
    assert "friction_link" in graph_calcs.graph.es["ci_type"]


def test_link_vertices_friction_surf_bidir(graph_calcs, monkeypatch):
    """Test friction-surface linking with bidir=True adds reverse links."""
    graph_calcs.build_graph()
    graph_calcs.friction_surf = object()
    initial_edge_count = graph_calcs.graph.ecount()

    monkeypatch.setattr(
        GraphCalcs,
        "_calc_friction",
        staticmethod(lambda edge_geoms, friction_surf: np.zeros(len(edge_geoms))),
    )

    graph_calcs.link_vertices_friction_surf(
        source_attrs={"ci_type": "road"},
        target_attrs={"ci_type": "people"},
        link_attrs={"ci_type": "friction_link"},
        dur_thresh=10,
        dist_thresh=np.inf,
        k=1,
        bidir=True,
    )

    assert graph_calcs.graph.ecount() == initial_edge_count + 2
    assert "friction_link" in graph_calcs.graph.es["ci_type"]


def test_link_vertices_friction_surf_duration_threshold(graph_calcs, monkeypatch):
    """No links are created when all friction values exceed duration threshold."""
    graph_calcs.build_graph()
    graph_calcs.friction_surf = object()
    initial_edge_count = graph_calcs.graph.ecount()

    monkeypatch.setattr(
        GraphCalcs,
        "_calc_friction",
        staticmethod(lambda edge_geoms, friction_surf: np.full(len(edge_geoms), 1e9)),
    )

    graph_calcs.link_vertices_friction_surf(
        source_attrs={"ci_type": "road"},
        target_attrs={"ci_type": "people"},
        link_attrs={"ci_type": "friction_link"},
        dur_thresh=10,
        dist_thresh=np.inf,
        k=1,
        bidir=False,
    )

    assert graph_calcs.graph.ecount() == initial_edge_count
    assert "friction_link" not in graph_calcs.graph.es["ci_type"]


def test_link_vertices_friction_surf_empty_source(graph_calcs, monkeypatch):
    """No edges created when source filter matches no vertices."""
    graph_calcs.build_graph()
    graph_calcs.friction_surf = object()
    initial_edge_count = graph_calcs.graph.ecount()

    monkeypatch.setattr(
        GraphCalcs,
        "_calc_friction",
        staticmethod(lambda edge_geoms, friction_surf: np.zeros(len(edge_geoms))),
    )

    graph_calcs.link_vertices_friction_surf(
        source_attrs={"ci_type": "nonexistent_type"},
        target_attrs={"ci_type": "people"},
        link_attrs={"ci_type": "friction_none_people"},
        dur_thresh=10,
        dist_thresh=np.inf,
        k=1,
        bidir=False,
    )

    assert graph_calcs.graph.ecount() == initial_edge_count
    assert "friction_none_people" not in graph_calcs.graph.es["ci_type"]


def test_link_vertices_friction_surf_empty_target(graph_calcs, monkeypatch):
    """No edges created when target filter matches no vertices."""
    graph_calcs.build_graph()
    graph_calcs.friction_surf = object()
    initial_edge_count = graph_calcs.graph.ecount()

    monkeypatch.setattr(
        GraphCalcs,
        "_calc_friction",
        staticmethod(lambda edge_geoms, friction_surf: np.zeros(len(edge_geoms))),
    )

    graph_calcs.link_vertices_friction_surf(
        source_attrs={"ci_type": "road"},
        target_attrs={"ci_type": "nonexistent_type"},
        link_attrs={"ci_type": "friction_road_none"},
        dur_thresh=10,
        dist_thresh=np.inf,
        k=1,
        bidir=False,
    )

    assert graph_calcs.graph.ecount() == initial_edge_count
    assert "friction_road_none" not in graph_calcs.graph.es["ci_type"]


def test_link_vertices_friction_surf_no_friction_surf_raises(graph_calcs):
    """AttributeError is raised when friction_surf is None."""
    graph_calcs.build_graph()
    assert graph_calcs.friction_surf is None

    with pytest.raises(AttributeError):
        graph_calcs.link_vertices_friction_surf(
            source_attrs={"ci_type": "road"},
            target_attrs={"ci_type": "people"},
            link_attrs={"ci_type": "friction_link"},
            dur_thresh=10,
            dist_thresh=np.inf,
            k=1,
            bidir=False,
        )


def test_edges_from_vlists(graph_calcs_with_remote_node):
    """Test adding edges from vertex lists"""
    graph_calcs_with_remote_node.build_graph()
    initial_edge_count = graph_calcs_with_remote_node.graph.ecount()

    # Add edges between specific vertices
    v_ids_source = [1, 2, 4]
    v_ids_target = [3, 4, 1]

    graph_calcs_with_remote_node._edges_from_vlists(
        v_ids_source, v_ids_target, link_attrs={"ci_type": "test_link"}
    )
    sources = [
        e.source
        for e in graph_calcs_with_remote_node.graph.es
        if e["ci_type"] == "test_link"
    ]
    targets = [
        e.target
        for e in graph_calcs_with_remote_node.graph.es
        if e["ci_type"] == "test_link"
    ]
    # Should have added 3 edges
    assert graph_calcs_with_remote_node.graph.ecount() == initial_edge_count + 3
    assert "test_link" in graph_calcs_with_remote_node.graph.es["ci_type"]
    assert len(sources) == 3
    assert len(targets) == 3
    # Verify correct source-target pairs
    for i in range(len(sources)):
        assert sources[i] == v_ids_source[i]
        assert targets[i] == v_ids_target[i]


def test_edges_from_vlists_with_distance(graph_calcs):
    """Test adding edges with pre-calculated distances"""
    graph_calcs.build_graph()

    v_ids_source = [1]
    v_ids_target = [2]

    graph_calcs._edges_from_vlists(
        v_ids_source,
        v_ids_target,
        link_attrs={"ci_type": "test_link", "distance": [1000.0]},
    )

    # Check that distance was preserved
    new_edge = graph_calcs.graph.es[graph_calcs.graph.ecount() - 1]
    assert new_edge["distance"] == 1000.0


def test_edges_from_vlists_functional_states(graph_calcs):
    """New links are functional if the graph has functional states; states the
    graph does not have (here func_internal, imp_dir) are not created."""
    graph_calcs.build_graph()
    assert "func_tot" in graph_calcs.graph.es.attributes()

    graph_calcs._edges_from_vlists([1], [2], link_attrs={"ci_type": "test_link"})

    new_edge = graph_calcs.graph.es[graph_calcs.graph.ecount() - 1]
    assert new_edge["func_tot"] == 1
    assert "func_internal" not in graph_calcs.graph.es.attributes()
    assert "imp_dir" not in graph_calcs.graph.es.attributes()


def test_edges_from_vlists_dependency_links_have_no_state(graph_calcs):
    """Dependency links are logical: no functional state."""
    graph_calcs.build_graph()

    graph_calcs._edges_from_vlists(
        [1], [0], link_attrs={"ci_type": "dependency_road_people"}
    )

    new_edge = graph_calcs.graph.es[graph_calcs.graph.ecount() - 1]
    assert new_edge["func_tot"] is None


def test_funcstates_sum_ignores_dependency_edges(graph_calcs):
    """Dependency edges are not summed, whatever their state."""
    graph_calcs.build_graph()
    n_edges = graph_calcs.graph.ecount()
    graph_calcs._edges_from_vlists(
        [1, 2], [0, 0], link_attrs={"ci_type": "dependency_road_people"}
    )
    graph_calcs.graph.es[n_edges + 1]["func_tot"] = 0

    sum_vs, sum_es = graph_calcs.funcstates_sum()

    assert sum_vs == graph_calcs.graph.vcount()
    assert sum_es == n_edges


def test_check_funcstates_warns(graph_calcs, nw_caplog):
    """A node and a road edge without func_tot are reported, the dependency
    link is not."""
    graph_calcs.build_graph()
    graph_calcs._edges_from_vlists(
        [1], [0], link_attrs={"ci_type": "dependency_road_people"}
    )
    graph_calcs.graph.vs[2]["func_tot"] = np.nan
    graph_calcs.graph.es[0]["func_tot"] = None

    assert graph_calcs.check_funcstates() == (1, 1)
    assert "1 nodes and 1 edges" in nw_caplog.text


def test_check_funcstates_complete(graph_calcs, nw_caplog):
    graph_calcs.build_graph()
    graph_calcs._edges_from_vlists(
        [1], [0], link_attrs={"ci_type": "dependency_road_people"}
    )

    assert graph_calcs.check_funcstates() == (0, 0)
    assert "have no functional state" not in nw_caplog.text


def test_calc_dependencies_distance_closest_functional_source(
    graph_calcs_with_remote_node,
):
    """Straight-line link ("distance") to the closest functional source: the
    remote healthcare node 5 at (4, 50) when node 4 fails."""
    gc = graph_calcs_with_remote_node
    gc.build_graph()
    gc.graph.vs[4]["func_tot"] = 0

    gc.calc_dependencies(
        source_attrs={"ci_type": "healthcare", "func_tot": 1},
        target_attrs={"ci_type": "people"},
        via_attrs={"ci_type": "road"},
        link_attrs={"ci_type": "dependency_healthcare_people"},
        link_condition="distance",
        dist_thresh=np.inf,
        dur_thresh=np.inf,
        k=1,
        bidir_link=False,
    )

    links = gc.graph.es.select(ci_type="dependency_healthcare_people")
    assert [(e.source, e.target) for e in links] == [(5, 0)]


def test_calc_dependencies_distance(graph_calcs):
    """Test calculating dependencies with distance criterion"""
    graph_calcs.build_graph()
    initial_edge_count = graph_calcs.graph.ecount()

    graph_calcs.calc_dependencies(
        source_attrs={"ci_type": "healthcare"},
        target_attrs={"ci_type": "people"},
        via_attrs={"ci_type": "road"},
        link_attrs={"ci_type": "dep_link"},
        link_condition="distance_via",
        dist_thresh=1e7,
        dur_thresh=np.inf,
        k=1,
        bidir_link=False,
    )

    assert "dep_link" in graph_calcs.graph.es["ci_type"]
    assert graph_calcs.graph.ecount() == initial_edge_count + 1


def test_calc_dependencies_edgecond(graph_calcs):
    """Test calculating dependencies with edge condition"""
    graph_calcs.build_graph()
    initial_edge_count = graph_calcs.graph.ecount()

    graph_calcs.calc_dependencies(
        source_attrs={"ci_type": "road"},
        target_attrs={"ci_type": "people"},
        via_attrs={},
        link_attrs={"ci_type": "edge_cond_link"},
        link_condition="edgecond",
        dist_thresh=None,
        dur_thresh=np.inf,
        k=1,
        bidir_link=False,
    )

    # Should add edges based on edge conditions
    assert graph_calcs.graph.ecount() == initial_edge_count + 1
    assert "edge_cond_link" in graph_calcs.graph.es["ci_type"]


@pytest.mark.parametrize(
    "link_attrs, expect_warning",
    [
        ({}, False),
        ({"ci_type": "dependency_road_people"}, False),
        ({"ci_type": "edge_cond_link"}, True),
    ],
)
def test_calc_dependencies_link_name(graph_calcs, nw_caplog, link_attrs, expect_warning):
    """The cascade only recognises ``dependency_{source}_{target}`` edges:
    this is the default name, and any other name triggers a warning"""
    graph_calcs.build_graph()
    expected_name = link_attrs.get("ci_type", "dependency_road_people")

    graph_calcs.calc_dependencies(
        source_attrs={"ci_type": "road"},
        target_attrs={"ci_type": "people"},
        via_attrs={},
        link_attrs=link_attrs,
        link_condition="edgecond",
        dist_thresh=None,
        dur_thresh=np.inf,
        k=1,
        bidir_link=False,
    )

    assert expected_name in graph_calcs.graph.es["ci_type"]
    assert ("will be ignored in the cascade" in nw_caplog.text) == expect_warning


def test_calc_dependencies_distance_via_fail(graph_calcs_with_edge_ci_fail):
    """Test calculating dependencies with distance criterion"""
    graph_calcs_with_edge_ci_fail.build_graph()
    initial_edge_count = graph_calcs_with_edge_ci_fail.graph.ecount()

    graph_calcs_with_edge_ci_fail.calc_dependencies(
        source_attrs={"ci_type": "healthcare"},
        target_attrs={"ci_type": "people"},
        via_attrs={"ci_type": "road", "func_tot": 1},
        link_attrs={"ci_type": "dep_link"},
        link_condition="distance_via",
        dist_thresh=1e7,
        dur_thresh=np.inf,
        k=1,
        bidir_link=False,
    )

    assert "dep_link" not in graph_calcs_with_edge_ci_fail.graph.es["ci_type"]
    assert graph_calcs_with_edge_ci_fail.graph.ecount() == initial_edge_count


def test_calc_dependencies_default_ci_type(graph_calcs):
    """Without a ci_type in link_attrs, links are named dependency_<source>_<target>."""
    graph_calcs.calc_dependencies(
        source_attrs={"ci_type": "road"},
        target_attrs={"ci_type": "healthcare"},
        via_attrs={},
        link_attrs={},
        link_condition="edgecond",
        dist_thresh=None,
        dur_thresh=np.inf,
        k=1,
        bidir_link=False,
    )

    assert "dependency_road_healthcare" in graph_calcs.graph.es["ci_type"]


def test_calc_dependencies_unknown_condition_raises(graph_calcs):
    """An unknown link condition raises NotImplementedError."""
    with pytest.raises(NotImplementedError):
        graph_calcs.calc_dependencies(
            source_attrs={"ci_type": "road"},
            target_attrs={"ci_type": "people"},
            via_attrs={"ci_type": "road"},
            link_attrs={"ci_type": "dep"},
            link_condition="teleportation",
            dist_thresh=np.inf,
            dur_thresh=np.inf,
            k=1,
            bidir_link=False,
        )


def test_calc_dependencies_duration_uses_friction_surface(graph_calcs, monkeypatch):
    """link_condition='duration' links via the friction surface."""
    graph_calcs.friction_surf = object()
    monkeypatch.setattr(
        GraphCalcs,
        "_calc_friction",
        staticmethod(lambda edge_geoms, friction_surf: np.zeros(len(edge_geoms))),
    )

    graph_calcs.calc_dependencies(
        source_attrs={"ci_type": "healthcare"},
        target_attrs={"ci_type": "people"},
        via_attrs={"ci_type": "road"},
        link_attrs={"ci_type": "dep_duration"},
        link_condition="duration",
        dist_thresh=np.inf,
        dur_thresh=60,
        k=1,
        bidir_link=False,
    )

    dep_edges = graph_calcs.graph.es.select(ci_type="dep_duration")
    assert [(e.source, e.target) for e in dep_edges] == [(4, 0)]


def test_check_access_basic_undisrupted(graph_calcs, dependency_table):
    """Test _check_access basic functionality"""
    graph_calcs.network.initialize_funcstates()
    graph_calcs.network.initialize_capacity(dependency_table)
    graph_calcs.network.initialize_supply(dependency_table)
    graph_calcs.build_graph()

    # _check_access is used for the "distance_via" rows only (healthcare -> people)
    for _, row in dependency_table.loc[
        dependency_table["link_condition"] == "distance_via"
    ].iterrows():
        graph_calcs.calc_dependencies(
            source_attrs={"ci_type": row.source},
            target_attrs={"ci_type": row.target},
            via_attrs={"ci_type": "road"},
            link_attrs={"ci_type": f"dependency_{row.source}_{row.target}"},
            link_condition=row["link_condition"],
            dist_thresh=row["link_thresh"],
            dur_thresh=np.inf,
            k=1,
            bidir_link=row["bidir_link"],
        )

        # Call _check_access
        graph_calcs._check_access(row, friction_surf=None, rerouting=False)

        # Verify access states are set on people nodes
        people_nodes = graph_calcs.graph.vs.select(ci_type="people")
        for node in people_nodes:
            assert f"access_state_{row.source}_{row.target}" in node.attributes()
            assert f"actual_supply_{row.source}_{row.target}" in node.attributes()
            assert (
                node[f"access_state_{row.source}_{row.target}"] == "access undisrupted"
            )


def test_check_access_with_rerouting_undisrupted(graph_calcs, dependency_table):
    """Test _check_access with rerouting enabled"""
    graph_calcs.network.initialize_funcstates()
    graph_calcs.network.initialize_capacity(dependency_table)
    graph_calcs.network.initialize_supply(dependency_table)
    graph_calcs.build_graph()

    for _, row in dependency_table.loc[
        dependency_table["target"] == "people"
    ].iterrows():
        graph_calcs.calc_dependencies(
            source_attrs={"ci_type": row.source},
            target_attrs={"ci_type": row.target},
            via_attrs={"ci_type": "road"},
            link_attrs={"ci_type": f"dependency_{row.source}_{row.target}"},
            link_condition=row["link_condition"],
            dist_thresh=row["link_thresh"],
            dur_thresh=np.inf,
            k=1,
            bidir_link=row["bidir_link"],
        )

        # Call _check_access
        graph_calcs._check_access(row, friction_surf=None, rerouting=True)

        # Verify access states are set on people nodes
        people_nodes = graph_calcs.graph.vs.select(ci_type="people")
        for node in people_nodes:
            assert f"access_state_{row.source}_{row.target}" in node.attributes()
            assert f"actual_supply_{row.source}_{row.target}" in node.attributes()
            assert (
                node[f"access_state_{row.source}_{row.target}"] == "access undisrupted"
            )


def test_check_access_with_rerouting_failed_source(
    graph_calcs_with_remote_node, dependency_table
):
    """Test _check_access with rerouting enabled"""
    graph_calcs_with_remote_node.network.initialize_funcstates()
    graph_calcs_with_remote_node.network.initialize_capacity(dependency_table)
    graph_calcs_with_remote_node.network.initialize_supply(dependency_table)
    graph_calcs_with_remote_node.build_graph()

    row = dependency_table.iloc[1]

    graph_calcs_with_remote_node.calc_dependencies(
        source_attrs={"ci_type": row.source},
        target_attrs={"ci_type": row.target},
        via_attrs={"ci_type": "road"},
        link_attrs={"ci_type": f"dependency_{row.source}_{row.target}"},
        link_condition=row["link_condition"],
        dist_thresh=row["link_thresh"],
        dur_thresh=np.inf,
        k=1,
        bidir_link=row["bidir_link"],
    )

    # fail ci to test rerouting
    healthcare = graph_calcs_with_remote_node.graph.vs.select(ci_type="healthcare")
    healthcare[0]["func_tot"] = 0

    # Call _check_access
    graph_calcs_with_remote_node._check_access(row, friction_surf=None, rerouting=True)
    # Verify access states are set on people nodes
    people_nodes = graph_calcs_with_remote_node.graph.vs.select(ci_type="people")
    for node in people_nodes:
        assert f"access_state_{row.source}_{row.target}" in node.attributes()
        assert f"actual_supply_{row.source}_{row.target}" in node.attributes()
        assert node[f"access_state_{row.source}_{row.target}"] == "access new source"
        assert node[f"actual_supply_{row.source}_{row.target}"] == 1


def test_check_access_with_rerouting_via_disrupted(
    graph_calcs_with_remote_node, dependency_table
):
    """Test _check_access with rerouting when via is failing"""
    graph_calcs_with_remote_node.network.initialize_funcstates()
    graph_calcs_with_remote_node.network.initialize_capacity(dependency_table)
    graph_calcs_with_remote_node.network.initialize_supply(dependency_table)
    graph_calcs_with_remote_node.build_graph()

    row = dependency_table.iloc[1]  # Use row 1 (healthcare->people enduser)

    graph_calcs_with_remote_node.calc_dependencies(
        source_attrs={"ci_type": row.source},
        target_attrs={"ci_type": row.target},
        via_attrs={"ci_type": "road"},
        link_attrs={"ci_type": f"dependency_{row.source}_{row.target}"},
        link_condition=row["link_condition"],
        dist_thresh=row["link_thresh"],
        dur_thresh=np.inf,
        k=1,
        bidir_link=row["bidir_link"],
    )

    # Fail road node 1 and road edge 0->1: people (0) are cut from the road
    graph_calcs_with_remote_node.graph.vs.select(ci_type="road")[0]["func_tot"] = 0
    graph_calcs_with_remote_node.graph.es.select(ci_type="road")[0]["func_tot"] = 0

    graph_calcs_with_remote_node._check_access(row, friction_surf=None, rerouting=True)

    # No alternative functional path exists, even with rerouting
    people_nodes = graph_calcs_with_remote_node.graph.vs.select(ci_type="people")
    for node in people_nodes:
        assert node[f"access_state_{row.source}_{row.target}"] == "access disrupted via"
        assert node[f"actual_supply_{row.source}_{row.target}"] == 0


def test_check_access_with_rerouting_new_source(
    graph_calcs_with_remote_node, dependency_table
):
    """With rerouting, people reroute to the remote hospital (5) if the road to
    the closest hospital (4) fails. The state stays 'access undisrupted' as
    the original hospital itself is still functional."""
    graph_calcs_with_remote_node.network.initialize_funcstates()
    graph_calcs_with_remote_node.network.initialize_capacity(dependency_table)
    graph_calcs_with_remote_node.network.initialize_supply(dependency_table)
    graph_calcs_with_remote_node.build_graph()

    row = dependency_table.iloc[1]  # Use row 1 (healthcare->people enduser)

    graph_calcs_with_remote_node.calc_dependencies(
        source_attrs={"ci_type": row.source},
        target_attrs={"ci_type": row.target},
        via_attrs={"ci_type": "road"},
        link_attrs={"ci_type": f"dependency_{row.source}_{row.target}"},
        link_condition=row["link_condition"],
        dist_thresh=row["link_thresh"],
        dur_thresh=np.inf,
        k=1,
        bidir_link=row["bidir_link"],
    )

    # Fail road node 3 and road edge 3->4: hospital 4 becomes unreachable
    graph_calcs_with_remote_node.graph.vs[3]["func_tot"] = 0
    graph_calcs_with_remote_node.graph.es[3]["func_tot"] = 0

    graph_calcs_with_remote_node._check_access(row, friction_surf=None, rerouting=True)

    dep_edges = graph_calcs_with_remote_node.graph.es.select(
        ci_type="dependency_healthcare_people"
    )
    assert [(e.source, e.target) for e in dep_edges] == [(5, 0)]
    people_nodes = graph_calcs_with_remote_node.graph.vs.select(ci_type="people")
    for node in people_nodes:
        assert node[f"access_state_{row.source}_{row.target}"] == "access undisrupted"
        assert node[f"actual_supply_{row.source}_{row.target}"] == 1


def test_check_access_without_rerouting_via_disrupted(
    graph_calcs_with_remote_node, dependency_table
):
    """Test _check_access with rerouting when via is failing"""
    graph_calcs_with_remote_node.network.initialize_funcstates()
    graph_calcs_with_remote_node.network.initialize_capacity(dependency_table)
    graph_calcs_with_remote_node.network.initialize_supply(dependency_table)
    graph_calcs_with_remote_node.build_graph()

    row = dependency_table.iloc[1]  # Use row 1 (healthcare->people enduser)

    graph_calcs_with_remote_node.calc_dependencies(
        source_attrs={"ci_type": row.source},
        target_attrs={"ci_type": row.target},
        via_attrs={"ci_type": "road"},
        link_attrs={"ci_type": f"dependency_{row.source}_{row.target}"},
        link_condition=row["link_condition"],
        dist_thresh=row["link_thresh"],
        dur_thresh=np.inf,
        k=1,
        bidir_link=row["bidir_link"],
    )

    # Fail a road node to test rerouting
    graph_calcs_with_remote_node.graph.vs[3]["func_tot"] = 0
    graph_calcs_with_remote_node.graph.es[3]["func_tot"] = 0

    # Call _check_access
    graph_calcs_with_remote_node._check_access(row, friction_surf=None, rerouting=False)
    # Verify access states are set on people nodes
    people_nodes = graph_calcs_with_remote_node.graph.vs.select(ci_type="people")
    for node in people_nodes:
        assert f"access_state_{row.source}_{row.target}" in node.attributes()
        assert f"actual_supply_{row.source}_{row.target}" in node.attributes()
        # Without rerouting enabled, access should be disrupted
        assert node[f"access_state_{row.source}_{row.target}"] == "access disrupted via"


def test_check_access_without_rerouting_failed_source(
    graph_calcs_with_remote_node, dependency_table
):
    """Test _check_access with rerouting enabled"""
    graph_calcs_with_remote_node.network.initialize_funcstates()
    graph_calcs_with_remote_node.network.initialize_capacity(dependency_table)
    graph_calcs_with_remote_node.network.initialize_supply(dependency_table)
    graph_calcs_with_remote_node.build_graph()

    row = dependency_table.iloc[1]

    graph_calcs_with_remote_node.calc_dependencies(
        source_attrs={"ci_type": row.source},
        target_attrs={"ci_type": row.target},
        via_attrs={"ci_type": "road"},
        link_attrs={"ci_type": f"dependency_{row.source}_{row.target}"},
        link_condition=row["link_condition"],
        dist_thresh=row["link_thresh"],
        dur_thresh=np.inf,
        k=1,
        bidir_link=row["bidir_link"],
    )

    # fail ci to test rerouting
    healthcare = graph_calcs_with_remote_node.graph.vs.select(ci_type="healthcare")
    healthcare[0]["func_tot"] = 0

    # Call _check_access
    graph_calcs_with_remote_node._check_access(row, friction_surf=None, rerouting=False)
    # Verify access states are set on people nodes
    people_nodes = graph_calcs_with_remote_node.graph.vs.select(ci_type="people")
    for node in people_nodes:
        assert f"access_state_{row.source}_{row.target}" in node.attributes()
        assert f"actual_supply_{row.source}_{row.target}" in node.attributes()
        assert (
            node[f"access_state_{row.source}_{row.target}"] == "access disrupted source"
        )
        assert node[f"actual_supply_{row.source}_{row.target}"] == 0


def test_check_access_no_rerouting_constraint_all_functional(graph_calcs):
    """Test _check_access with no rerouting, access constraints, all edges functional"""
    graph_calcs.network.initialize_funcstates()
    graph_calcs.build_graph()

    # Create initial dependencies
    graph_calcs.calc_dependencies(
        source_attrs={"ci_type": "healthcare"},
        target_attrs={"ci_type": "people"},
        via_attrs={"ci_type": "road"},
        link_attrs={"ci_type": "dependency_healthcare_people"},
        link_condition="distance_via",
        dist_thresh=10e6,
        dur_thresh=np.inf,
        k=1,
        bidir_link=False,
    )

    # Initialize supply
    for v in graph_calcs.graph.vs.select(ci_type="people"):
        v["access_state_healthcare_people"] = "no base access"
        v["actual_supply_healthcare_people"] = 0

    # Create dependency row
    row = pd.Series(
        {
            "source": "healthcare",
            "target": "people",
            "via_link": "road",
            "link_condition": "distance_via",
            "link_thresh": 10e6,
            "bidir_link": False,
            "n_links": 1,
        }
    )

    # Check access with no rerouting
    graph_calcs._check_access(row, friction_surf=None, rerouting=False)

    # All via edges are functional, so access should be undisrupted
    people_node = graph_calcs.graph.vs.select(ci_type="people")[0]
    assert people_node["access_state_healthcare_people"] == "access undisrupted"
    assert people_node["actual_supply_healthcare_people"] == 1


def test_check_access_no_rerouting_constraint_via_failed(graph_calcs):
    """Test _check_access with no rerouting, access constraints, failed via edge"""
    graph_calcs.network.initialize_funcstates()
    graph_calcs.build_graph()

    # Create initial dependencies
    graph_calcs.calc_dependencies(
        source_attrs={"ci_type": "healthcare"},
        target_attrs={"ci_type": "people"},
        via_attrs={"ci_type": "road"},
        link_attrs={"ci_type": "dependency_healthcare_people"},
        link_condition="distance_via",
        dist_thresh=10e6,
        dur_thresh=np.inf,
        k=1,
        bidir_link=False,
    )

    # Initialize supply
    for v in graph_calcs.graph.vs.select(ci_type="people"):
        v["access_state_healthcare_people"] = "no base access"
        v["actual_supply_healthcare_people"] = 0

    # Fail one via edge (break the path)
    graph_calcs.graph.es[1]["func_tot"] = 0

    # Create dependency row
    row = pd.Series(
        {
            "source": "healthcare",
            "target": "people",
            "via_link": "road",
            "link_condition": "distance_via",
            "link_thresh": 10e6,
            "bidir_link": False,
            "n_links": 1,
        }
    )

    # Check access with no rerouting
    graph_calcs._check_access(row, friction_surf=None, rerouting=False)

    # Via edge failed, so access should be disrupted
    people_node = graph_calcs.graph.vs.select(ci_type="people")[0]
    assert people_node["access_state_healthcare_people"] == "access disrupted via"
    assert people_node["actual_supply_healthcare_people"] == 0


def test_propagate_check_fail_people(graph_calcs):
    """Test propagate_check_fail setup"""
    graph_calcs.build_graph()

    # Initialize capacity for propagation
    graph_calcs.graph.vs["capacity_road_people"] = 0
    for v in graph_calcs.graph.vs.select(ci_type="road"):
        v["capacity_road_people"] = 1
        v["func_tot"] = 1  # Ensure roads are functional
    for v in graph_calcs.graph.vs.select(ci_type="people"):
        v["actual_supply_road_people"] = 0
        v["capacity_road_people"] = -1  # Need positive capacity to receive supply

    # add dependency edge for propagation
    graph_calcs.calc_dependencies(
        source_attrs={"ci_type": "road"},
        target_attrs={"ci_type": "people"},
        via_attrs={"ci_type": "road"},
        link_attrs={"ci_type": "dependency_road_people"},
        link_condition="distance_via",
        dist_thresh=10e6,
        dur_thresh=np.inf,
        k=1,
        bidir_link=False,
    )

    # Run propagation
    graph_calcs._propagate_check_fail(
        source="road", target="people", type_I="enduser", thresh_func=1
    )

    # Verify propagation completed
    assert "actual_supply_road_people" in graph_calcs.graph.vs.attributes()
    assert all(
        v["actual_supply_road_people"] == 1
        for v in graph_calcs.graph.vs.select(ci_type="people")
    )
    assert all(
        v["access_state_road_people"] == "access undisrupted"
        for v in graph_calcs.graph.vs.select(ci_type="people")
    )


def test_propagate_check_fail_ci(graph_calcs):
    """Test propagate_check_fail setup"""
    graph_calcs.build_graph()

    # Initialize capacity for propagation
    graph_calcs.graph.vs["capacity_road_healthcare"] = 0
    for v in graph_calcs.graph.vs.select(ci_type="road"):
        v["capacity_road_healthcare"] = 1
    for v in graph_calcs.graph.vs.select(ci_type="healthcare"):
        v["capacity_road_healthcare"] = -1

    # add dependency edge for propagation
    graph_calcs.calc_dependencies(
        source_attrs={"ci_type": "road"},
        target_attrs={"ci_type": "healthcare"},
        via_attrs={"ci_type": "road"},
        link_attrs={"ci_type": "dependency_road_healthcare"},
        link_condition="distance_via",
        dist_thresh=10e6,
        dur_thresh=np.inf,
        k=1,
        bidir_link=False,
    )

    # Run propagation
    graph_calcs._propagate_check_fail(
        source="road", target="healthcare", type_I="functional", thresh_func=1
    )

    # Verify propagation completed
    assert "func_tot" in graph_calcs.graph.vs.attributes()
    assert all(
        v["func_tot"] == 1 for v in graph_calcs.graph.vs.select(ci_type="healthcare")
    )
    # functional (CI-CI) propagation does not set access states
    assert "access_state_road_healthcare" not in graph_calcs.graph.vs.attributes()


def test_propagate_check_fail_fail_ci(graph_calcs):
    """Test propagate_check_fail setup"""
    graph_calcs.build_graph()

    # Initialize capacity for propagation
    graph_calcs.graph.vs["capacity_road_healthcare"] = 0
    for v in graph_calcs.graph.vs.select(ci_type="road"):
        v["func_tot"] = 0
        v["capacity_road_healthcare"] = 1
    for v in graph_calcs.graph.vs.select(ci_type="healthcare"):
        v["func_tot"] = 1
        v["capacity_road_healthcare"] = -1

    # add dependency edge for propagation
    graph_calcs.calc_dependencies(
        source_attrs={"ci_type": "road"},
        target_attrs={"ci_type": "healthcare"},
        via_attrs={"ci_type": "road"},
        link_attrs={"ci_type": "dependency_road_healthcare"},
        link_condition="distance_via",
        dist_thresh=10e6,
        dur_thresh=np.inf,
        k=1,
        bidir_link=False,
    )
    # Run propagation
    graph_calcs._propagate_check_fail(
        source="road", target="healthcare", type_I="functional", thresh_func=1
    )

    # Verify propagation completed
    assert "func_tot" in graph_calcs.graph.vs.attributes()
    assert all(
        v["func_tot"] == 0 for v in graph_calcs.graph.vs.select(ci_type="healthcare")
    )


def test_propagate_check_fail_fail_enduser(graph_calcs):
    """Test propagate_check_fail setup"""
    graph_calcs.build_graph()

    # Initialize capacity for propagation
    graph_calcs.graph.vs["capacity_healthcare_people"] = 0
    for v in graph_calcs.graph.vs.select(ci_type="healthcare"):
        v["func_tot"] = 0
        v["capacity_healthcare_people"] = 1
    for v in graph_calcs.graph.vs.select(ci_type="people"):
        v["actual_supply_healthcare_people"] = 1
        v["capacity_healthcare_people"] = -1

    # add dependency edge for propagation
    graph_calcs.calc_dependencies(
        source_attrs={"ci_type": "healthcare"},
        target_attrs={"ci_type": "people"},
        via_attrs={"ci_type": "road"},
        link_attrs={"ci_type": "dependency_healthcare_people"},
        link_condition="distance_via",
        dist_thresh=10e6,
        dur_thresh=np.inf,
        k=1,
        bidir_link=False,
    )

    # Run propagation
    graph_calcs._propagate_check_fail(
        source="healthcare", target="people", type_I="enduser", thresh_func=1
    )

    # Verify propagation completed
    assert "actual_supply_healthcare_people" in graph_calcs.graph.vs.attributes()
    assert all(
        v["actual_supply_healthcare_people"] == 0
        for v in graph_calcs.graph.vs.select(ci_type="people")
    )
    assert all(
        v["access_state_healthcare_people"] == "access disrupted"
        for v in graph_calcs.graph.vs.select(ci_type="people")
    )


def _init_road_healthcare_capacity(graph):
    """Capacities for the functional dependency road -> healthcare."""
    graph.vs["capacity_road_healthcare"] = 0
    graph.vs.select(ci_type="road")["capacity_road_healthcare"] = 1
    graph.vs.select(ci_type="healthcare")["capacity_road_healthcare"] = -1


def test_propagate_check_fail_needs_dependency_edges(graph_calcs, nw_caplog):
    """Without dependency edges, physical edges alone carry no capacity.

    The hospital (4) is connected to road node 3 by a road edge, but no
    dependency_road_healthcare edge exists: it receives nothing and fails.
    """
    graph_calcs.build_graph()
    _init_road_healthcare_capacity(graph_calcs.graph)

    graph_calcs._propagate_check_fail(
        source="road", target="healthcare", type_I="functional", thresh_func=1
    )

    assert graph_calcs.graph.vs[4]["func_tot"] == 0
    assert "No dependency_road_healthcare edges found" in nw_caplog.text


@pytest.mark.parametrize("physical_edge", [(2, 4), (4, 2)])
def test_propagate_check_fail_ignores_physical_edges(graph_calcs, physical_edge):
    """Only dependency edges carry capacity, whatever the direction in which
    other (physical) edges between source and target nodes are stored.

    The hospital (4) depends on road node 3, which fails. A physical road link
    to the functional road node 2 does not keep the hospital functional.
    """
    graph_calcs.build_graph()
    graph = graph_calcs.graph
    _init_road_healthcare_capacity(graph)
    graph_calcs.calc_dependencies(
        source_attrs={"ci_type": "road"},
        target_attrs={"ci_type": "healthcare"},
        via_attrs={},
        link_attrs={"ci_type": "dependency_road_healthcare"},
        link_condition="edgecond",
        dist_thresh=None,
        dur_thresh=np.inf,
        k=1,
        bidir_link=False,
    )
    dep_edges = graph.es.select(ci_type="dependency_road_healthcare")
    assert [(e.source, e.target) for e in dep_edges] == [(3, 4)]
    graph.add_edge(*physical_edge, ci_type="road", distance=1000.0, func_tot=1)
    graph.vs[3]["func_tot"] = 0

    graph_calcs._propagate_check_fail(
        source="road", target="healthcare", type_I="functional", thresh_func=1
    )

    assert graph.vs[4]["func_tot"] == 0
    # sources are never modified by the propagation
    assert graph.vs[2]["func_tot"] == 1


def test_update_internal_dependencies_roads(graph_calcs):
    """A failed road edge makes its road end nodes dysfunctional, and only those."""
    graph_calcs.build_graph()
    graph_calcs.graph.es[1]["func_tot"] = 0  # road edge 1->2

    graph_calcs.update_internal_dependencies(
        p_source="powerstation",
        p_sink="powerline",
        source_var="capacity",
        demand_var="demand",
    )

    # node 0 is people, 1-3 road, 4 healthcare: only road nodes 1 and 2 fail
    assert graph_calcs.graph.vs["func_tot"] == [1, 0, 0, 1, 1]


def test_update_functional_dependencies(graph_calcs):
    """Test updating functional dependencies"""
    graph_calcs.build_graph()

    # Create dependency dataframe
    df_dependencies = pd.DataFrame(
        {
            "source": ["road"],
            "target": ["healthcare"],
            "type_I": ["functional"],
            "type_II": ["logical"],
            "via_link": ["none"],
            "thresh_func": [1.0],
            "link_thresh": [np.inf],
            "bidir_link": [False],
        }
    )

    # Initialize capacities
    graph_calcs.graph.vs["capacity_road_healthcare"] = 0
    for v in graph_calcs.graph.vs.select(ci_type="road"):
        v["capacity_road_healthcare"] = 1
    for v in graph_calcs.graph.vs.select(ci_type="healthcare"):
        v["capacity_road_healthcare"] = -1

    # dependency edge road (3) -> healthcare (4) along which capacity is propagated
    graph_calcs.calc_dependencies(
        source_attrs={"ci_type": "road"},
        target_attrs={"ci_type": "healthcare"},
        via_attrs={},
        link_attrs={"ci_type": "dependency_road_healthcare"},
        link_condition="edgecond",
        dist_thresh=None,
        dur_thresh=np.inf,
        k=1,
        bidir_link=False,
    )

    graph_calcs.update_functional_dependencies(df_dependencies)
    assert all(
        v["func_tot"] == 1 for v in graph_calcs.graph.vs.select(ci_type="healthcare")
    )

    # repeat with road failure
    # set all road nodes as failed
    for v in graph_calcs.graph.vs.select(ci_type="road"):
        v["func_tot"] = 0
    graph_calcs.update_functional_dependencies(df_dependencies)
    assert all(
        v["func_tot"] == 0 for v in graph_calcs.graph.vs.select(ci_type="healthcare")
    )


def test_update_enduser_dependencies_routing(graph_calcs_with_source_fail):
    """With failed hospitals, routing keeps road access and cuts healthcare."""
    gc = graph_calcs_with_source_fail

    # Create end-user dependency dataframe
    df_dependencies = pd.DataFrame(
        {
            "source": ["road", "healthcare"],
            "target": ["people", "people"],
            "type_I": ["enduser", "enduser"],
            "via_link": ["none", "road"],
            "link_condition": ["edgecond", "distance_via"],
            "link_thresh": [10e6, 10e6],
            "bidir_link": [False, False],
            "thresh_func": [1.0, 1.0],
            "n_links": [1, 1],
        }
    )

    gc.network.initialize_capacity(df_dependencies)
    gc.network.initialize_supply(df_dependencies)
    make_enduser_dependencies(gc, df_dependencies)

    gc.update_enduser_dependencies(
        df_dependencies,
        friction_surf=None,
        rerouting=False,
        recheck_paths=True,
    )

    assert people_attr(gc.graph, "access_state_road_people") == ["access undisrupted"]
    assert people_attr(gc.graph, "actual_supply_road_people") == [1]
    assert people_attr(gc.graph, "access_state_healthcare_people") == [
        "access disrupted source"
    ]
    assert people_attr(gc.graph, "actual_supply_healthcare_people") == [0]


def test_update_enduser_dependencies_fixed_links_not_rerouted(graph_calcs):
    """With recheck_paths=True, a row with reroute=False keeps its link.
    People linked to road node 1 lose road access when node 1 fails, although
    road node 2 works (no rerouting)."""
    dep_table = pd.DataFrame(
        {
            "source": ["road"],
            "target": ["people"],
            "type_I": ["enduser"],
            "via_link": [None],
            "link_condition": ["distance"],
            "link_thresh": [10e6],
            "reroute": [False],
            "thresh_func": [1.0],
            "n_links": [1],
        }
    )
    graph_calcs.network.initialize_capacity(dep_table)
    graph_calcs.network.initialize_supply(dep_table)
    make_enduser_dependencies(graph_calcs, dep_table)
    links_before = [
        (e.source, e.target)
        for e in graph_calcs.graph.es.select(ci_type="dependency_road_people")
    ]
    assert links_before == [(1, 0)]
    graph_calcs.graph.vs[1]["func_tot"] = 0

    graph_calcs.update_enduser_dependencies(
        dep_table, friction_surf=None, recheck_paths=True
    )

    links_after = [
        (e.source, e.target)
        for e in graph_calcs.graph.es.select(ci_type="dependency_road_people")
    ]
    assert links_after == links_before
    assert people_attr(graph_calcs.graph, "actual_supply_road_people") == [0]


def test_update_enduser_dependencies_propagation(graph_calcs_with_source_fail):
    """Propagation cuts supply from failed hospitals to people who had it."""
    gc = graph_calcs_with_source_fail

    # Create end-user dependency dataframe
    df_dependencies = pd.DataFrame(
        {
            "source": ["road", "healthcare"],
            "target": ["people", "people"],
            "type_I": ["enduser", "enduser"],
            "via_link": ["none", "road"],
            "link_condition": ["edgecond", "distance_via"],
            "link_thresh": [10e6, 10e6],
            "bidir_link": [False, False],
            "thresh_func": [1.0, 1.0],
            "n_links": [1, 1],
        }
    )
    # keep the hospital failures of the fixture: no initialize_funcstates here
    gc.network.initialize_capacity(df_dependencies)
    gc.network.initialize_supply(df_dependencies)
    make_enduser_dependencies(gc, df_dependencies)
    # people had healthcare supply before the failure
    gc.graph.vs.select(ci_type="people")["actual_supply_healthcare_people"] = 1

    gc.update_enduser_dependencies(
        df_dependencies,
        friction_surf=None,
        rerouting=False,
        recheck_paths=False,
    )

    assert people_attr(gc.graph, "actual_supply_road_people") == [1]
    assert people_attr(gc.graph, "access_state_road_people") == ["access undisrupted"]
    assert people_attr(gc.graph, "actual_supply_healthcare_people") == [0]
    assert people_attr(gc.graph, "access_state_healthcare_people") == [
        "access disrupted"
    ]


def test_calc_dependencies_distance_straight_line(graph_calcs):
    """link_condition='distance' links the closest source in a straight line;
    the via network is not used (here all roads have failed)."""
    graph_calcs.network.initialize_funcstates()
    graph_calcs.build_graph()
    graph_calcs.graph.vs.select(ci_type="road")["func_tot"] = 0
    graph_calcs.graph.es.select(ci_type="road")["func_tot"] = 0

    graph_calcs.calc_dependencies(
        source_attrs={"ci_type": "healthcare"},
        target_attrs={"ci_type": "people"},
        via_attrs={"ci_type": "road", "func_tot": 1},
        link_attrs={"ci_type": "dependency_healthcare_people"},
        link_condition="distance",
        dist_thresh=10e6,
        dur_thresh=np.inf,
        k=1,
        bidir_link=False,
    )

    dep_edges = graph_calcs.graph.es.select(ci_type="dependency_healthcare_people")
    assert [(e.source, e.target) for e in dep_edges] == [(4, 0)]


@pytest.mark.parametrize("recheck_paths", [True, False])
def test_update_enduser_dependencies_keeps_links_without_via(
    graph_calcs, recheck_paths
):
    """Links not made along a via network ("distance", "duration", "edgecond")
    and not rerouted (reroute=False) are kept after a disruption: road
    failures are ignored, only the state of the source counts."""
    gc = graph_calcs
    df_dependencies = pd.DataFrame(
        {
            "source": ["healthcare"],
            "target": ["people"],
            "type_I": ["enduser"],
            "via_link": [None],
            "link_condition": ["distance"],
            "link_thresh": [10e6],
            "bidir_link": [False],
            "thresh_func": [1.0],
            "n_links": [1],
            "reroute": [False],
        }
    )
    gc.network.initialize_funcstates()
    gc.network.initialize_capacity(df_dependencies)
    gc.network.initialize_supply(df_dependencies)
    make_enduser_dependencies(gc, df_dependencies)

    def update():
        gc.update_enduser_dependencies(
            df_dependencies,
            friction_surf=None,
            rerouting=True,
            recheck_paths=recheck_paths,
        )

    # base state
    update()
    assert people_attr(gc.graph, "access_state_healthcare_people") == [
        "access undisrupted"
    ]

    # all roads fail: the link is kept
    gc.graph.vs.select(ci_type="road")["func_tot"] = 0
    gc.graph.es.select(ci_type="road")["func_tot"] = 0
    update()
    assert people_attr(gc.graph, "access_state_healthcare_people") == [
        "access undisrupted"
    ]
    assert people_attr(gc.graph, "actual_supply_healthcare_people") == [1]

    # the hospital fails: access is lost, no rerouting
    gc.graph.vs.select(ci_type="healthcare")["func_tot"] = 0
    update()
    assert people_attr(gc.graph, "access_state_healthcare_people") == [
        "access disrupted"
    ]
    assert people_attr(gc.graph, "actual_supply_healthcare_people") == [0]


@pytest.mark.parametrize(
    "reroute, rerouting, exp_state, exp_supply",
    [
        # the target switches to the other hospital
        (True, True, "access new source", 1),
        # the dependency keeps its link (e.g. power supply)
        (False, True, "access disrupted", 0),
        # rerouting switched off for the whole cascade
        (True, False, "access disrupted", 0),
    ],
)
def test_update_enduser_dependencies_reroute_without_via(
    graph_calcs_with_remote_node, reroute, rerouting, exp_state, exp_supply
):
    """With rerouting, targets of a "distance" (straight-line) dependency are
    linked to another functional source when theirs fails, unless the row has
    reroute=False or rerouting is switched off for the cascade."""
    gc = graph_calcs_with_remote_node
    df_dependencies = pd.DataFrame(
        {
            "source": ["healthcare"],
            "target": ["people"],
            "type_I": ["enduser"],
            "via_link": [None],
            "link_condition": ["distance"],
            "link_thresh": [10e6],
            "bidir_link": [False],
            "thresh_func": [1.0],
            "n_links": [1],
            "reroute": [reroute],
        }
    )
    gc.network.initialize_funcstates()
    gc.network.initialize_capacity(df_dependencies)
    gc.network.initialize_supply(df_dependencies)
    make_enduser_dependencies(gc, df_dependencies)

    def update():
        gc.update_enduser_dependencies(
            df_dependencies, friction_surf=None, rerouting=rerouting
        )

    update()  # base state
    dep_edges = gc.graph.es.select(ci_type="dependency_healthcare_people")
    (linked_hospital,) = [e.source for e in dep_edges]
    other_hospital = ({4, 5} - {linked_hospital}).pop()

    gc.graph.vs[linked_hospital]["func_tot"] = 0
    update()

    assert people_attr(gc.graph, "access_state_healthcare_people") == [exp_state]
    assert people_attr(gc.graph, "actual_supply_healthcare_people") == [exp_supply]
    sources = [
        e.source for e in gc.graph.es.select(ci_type="dependency_healthcare_people")
    ]
    if exp_state == "access new source":
        assert sources == [other_hospital]


def test_calc_dependencies_tags_link_condition(graph_calcs):
    """Dependency links carry the link condition that created them."""
    graph_calcs.network.initialize_funcstates()
    graph_calcs.build_graph()

    for link_condition in ("distance", "distance_via"):
        graph_calcs.calc_dependencies(
            source_attrs={"ci_type": "healthcare"},
            target_attrs={"ci_type": "people"},
            via_attrs={"ci_type": "road"},
            link_attrs={"ci_type": "dependency_healthcare_people"},
            link_condition=link_condition,
            dist_thresh=10e6,
            dur_thresh=np.inf,
            k=1,
            bidir_link=False,
        )

    dep_edges = graph_calcs.graph.es.select(ci_type="dependency_healthcare_people")
    assert [(e.source, e.target, e["link_condition"]) for e in dep_edges] == [
        (4, 0, "distance"),
        (4, 0, "distance_via"),
    ]
    # other edges are not tagged
    assert set(graph_calcs.graph.es.select(ci_type="road")["link_condition"]) == {
        None
    }


@pytest.mark.parametrize("n_links", [1, 2])
def test_propagate_check_fail_counts_source_once(graph_calcs, n_links):
    """A source linked to a target by several dependency edges (several link
    conditions) contributes its capacity once: 0.6 < thresh_func = 1."""
    graph_calcs.network.initialize_funcstates()
    graph_calcs.build_graph()
    for link_condition in ("distance", "distance_via")[:n_links]:
        graph_calcs.calc_dependencies(
            source_attrs={"ci_type": "healthcare"},
            target_attrs={"ci_type": "people"},
            via_attrs={"ci_type": "road"},
            link_attrs={"ci_type": "dependency_healthcare_people"},
            link_condition=link_condition,
            dist_thresh=10e6,
            dur_thresh=np.inf,
            k=1,
            bidir_link=False,
        )
    graph_calcs.graph.vs["capacity_healthcare_people"] = 0
    graph_calcs.graph.vs.select(ci_type="healthcare")["capacity_healthcare_people"] = 0.6
    graph_calcs.graph.vs.select(ci_type="people")["capacity_healthcare_people"] = -1
    graph_calcs.graph.vs["actual_supply_healthcare_people"] = 0
    graph_calcs.graph.vs["access_state_healthcare_people"] = "undefined"

    graph_calcs._propagate_check_fail(
        source="healthcare", target="people", type_I="enduser", thresh_func=1
    )

    assert people_attr(graph_calcs.graph, "actual_supply_healthcare_people") == [0]


def _two_method_table(reroute=False):
    """healthcare -> people along roads ("distance_via") or in a straight line
    ("distance"), one dependency modelled with two link conditions."""
    return pd.DataFrame(
        {
            "source": ["healthcare", "healthcare"],
            "target": ["people", "people"],
            "type_I": ["enduser", "enduser"],
            "via_link": ["road", None],
            "link_condition": ["distance_via", "distance"],
            "link_thresh": [10e6, 10e6],
            "bidir_link": [False, False],
            "thresh_func": [1.0, 1.0],
            "n_links": [1, 1],
            "reroute": [reroute, reroute],
        }
    )


@pytest.mark.parametrize("rerouting", [False, True])
def test_update_enduser_dependencies_several_link_conditions(graph_calcs, rerouting):
    """A target has access if any of the rows of its pair gives it access: a
    road failure cuts the road link but not the straight-line link; a failed
    hospital cuts both."""
    gc = graph_calcs
    df_dependencies = _two_method_table(reroute=True)
    gc.network.initialize_funcstates()
    gc.network.initialize_capacity(df_dependencies)
    gc.network.initialize_supply(df_dependencies)
    make_enduser_dependencies(gc, df_dependencies)

    def update():
        gc.update_enduser_dependencies(
            df_dependencies, friction_surf=None, rerouting=rerouting
        )

    def links():
        return sorted(
            (e.source, e.target, e["link_condition"])
            for e in gc.graph.es.select(ci_type="dependency_healthcare_people")
        )

    update()  # base state
    assert links() == [(4, 0, "distance"), (4, 0, "distance_via")]
    assert people_attr(gc.graph, "access_state_healthcare_people") == [
        "access undisrupted"
    ]

    # road edge 1->2 fails: only the road link is lost
    gc.graph.es[1]["func_tot"] = 0
    update()
    assert links() == [(4, 0, "distance")]
    assert people_attr(gc.graph, "access_state_healthcare_people") == [
        "access undisrupted"
    ]
    assert people_attr(gc.graph, "actual_supply_healthcare_people") == [1]

    # the hospital fails: no link left
    gc.graph.vs[4]["func_tot"] = 0
    update()
    assert links() == []
    assert people_attr(gc.graph, "access_state_healthcare_people") == [
        "access disrupted source"
    ]
    assert people_attr(gc.graph, "actual_supply_healthcare_people") == [0]


@pytest.mark.parametrize(
    "col, value, method",
    [
        ("thresh_func", 0.5, "update_enduser_dependencies"),
        ("type_I", "functional", "update_functional_dependencies"),
    ],
)
def test_update_dependencies_pair_rows_must_agree(graph_calcs, col, value, method):
    """Rows of the same pair with a different thresh_func or type_I raise,
    also when GraphCalcs is used directly."""
    df_dependencies = _two_method_table()
    df_dependencies.loc[1, col] = value
    graph_calcs.build_graph()

    kwargs = {"friction_surf": None} if method == "update_enduser_dependencies" else {}
    with pytest.raises(ValueError, match=f"different '{col}'"):
        getattr(graph_calcs, method)(df_dependencies, **kwargs)


def test_check_access_several_rows_untagged_links_raise(graph_calcs):
    """With several rows per pair, untagged links cannot be assigned to a row."""
    gc = graph_calcs
    df_dependencies = _two_method_table()
    gc.network.initialize_funcstates()
    gc.network.initialize_supply(df_dependencies)
    make_enduser_dependencies(gc, df_dependencies)
    gc.graph.es.select(ci_type="dependency_healthcare_people")["link_condition"] = None

    rows = [row for __, row in df_dependencies.iterrows()]
    with pytest.raises(ValueError, match="have no 'link_condition'"):
        gc._check_access(rows, friction_surf=None, rerouting=True)


def test_check_access_single_row_untagged_links(graph_calcs, dependency_table):
    """With a single row per pair, untagged links (e.g. from a network saved
    before links were tagged) are attributed to that row."""
    gc = graph_calcs
    gc.network.initialize_funcstates()
    gc.network.initialize_supply(dependency_table)
    make_enduser_dependencies(gc, dependency_table)
    gc.graph.es.select(ci_type="dependency_healthcare_people")["link_condition"] = None
    row = dependency_table.iloc[1]  # healthcare -> people, "distance_via"

    gc._check_access(row, friction_surf=None, rerouting=False)

    assert people_attr(gc.graph, "access_state_healthcare_people") == [
        "access undisrupted"
    ]


def test_get_former_access_info(graph_calcs):
    """Test _get_former_access_info helper function"""
    graph_calcs.network.initialize_funcstates()
    graph_calcs.build_graph()

    # Create dependencies
    graph_calcs.calc_dependencies(
        source_attrs={"ci_type": "healthcare"},
        target_attrs={"ci_type": "people"},
        via_attrs={"ci_type": "road"},
        link_attrs={"ci_type": "dependency_healthcare_people"},
        link_condition="distance_via",
        dist_thresh=10e6,
        dur_thresh=np.inf,
        k=1,
        bidir_link=False,
    )

    # Get former access info
    es_access_base, ppl_former_access, ppl_former_access_source_failed = (
        graph_calcs._get_former_access_info("dependency_healthcare_people")
    )

    assert len(es_access_base) == 1
    assert len(ppl_former_access) == 1
    assert len(ppl_former_access_source_failed) == 0  # No sources failed yet

    # Fail a source
    healthcare_nodes = graph_calcs.graph.vs.select(ci_type="healthcare")
    healthcare_nodes[0]["func_tot"] = 0

    # Get former access info again
    es_access_base, ppl_former_access, ppl_former_access_source_failed = (
        graph_calcs._get_former_access_info("dependency_healthcare_people")
    )

    assert len(ppl_former_access_source_failed) == 1


def test_recompute_dependencies_with_rerouting(graph_calcs):
    """Test _recompute_dependencies_with_rerouting helper function"""
    graph_calcs.network.initialize_funcstates()
    graph_calcs.build_graph()

    # Create initial dependencies
    graph_calcs.calc_dependencies(
        source_attrs={"ci_type": "healthcare"},
        target_attrs={"ci_type": "people"},
        via_attrs={"ci_type": "road"},
        link_attrs={"ci_type": "dependency_healthcare_people"},
        link_condition="distance_via",
        dist_thresh=10e6,
        dur_thresh=np.inf,
        k=1,
        bidir_link=False,
    )

    row = pd.Series(
        {
            "source": "healthcare",
            "target": "people",
            "via_link": "road",
            "link_condition": "distance_via",
            "link_thresh": 10e6,
            "bidir_link": False,
            "n_links": 1,
        }
    )

    # Recompute with rerouting
    ppl_new_access, ppl_access_all_via = (
        graph_calcs._recompute_dependencies_with_rerouting(
            row, "dependency_healthcare_people"
        )
    )

    assert len(ppl_new_access) == 1
    assert len(ppl_access_all_via) == 1


def test_recompute_dependencies_with_rerouting_fail_source(graph_calcs):
    """Test _recompute_dependencies_with_rerouting helper function with failed source"""
    graph_calcs.network.initialize_funcstates()
    graph_calcs.build_graph()

    # Create initial dependencies
    graph_calcs.calc_dependencies(
        source_attrs={"ci_type": "healthcare"},
        target_attrs={"ci_type": "people"},
        via_attrs={"ci_type": "road"},
        link_attrs={"ci_type": "dependency_healthcare_people"},
        link_condition="distance_via",
        dist_thresh=10e6,
        dur_thresh=np.inf,
        k=1,
        bidir_link=False,
    )

    row = pd.Series(
        {
            "source": "healthcare",
            "target": "people",
            "via_link": "road",
            "link_condition": "distance_via",
            "link_thresh": 10e6,
            "bidir_link": False,
            "n_links": 1,
        }
    )

    # Fail the healthcare source
    healthcare_nodes = graph_calcs.graph.vs.select(ci_type="healthcare")
    healthcare_nodes[0]["func_tot"] = 0

    # Recompute with rerouting
    ppl_new_access, ppl_access_all_via = (
        graph_calcs._recompute_dependencies_with_rerouting(
            row, "dependency_healthcare_people"
        )
    )

    assert len(ppl_new_access) == 0
    assert len(ppl_access_all_via) == 0


def test_recompute_dependencies_with_rerouting_fail_via(graph_calcs):
    """Test _recompute_dependencies_with_rerouting helper function with failed via link"""
    graph_calcs.network.initialize_funcstates()
    graph_calcs.build_graph()

    # Create initial dependencies
    graph_calcs.calc_dependencies(
        source_attrs={"ci_type": "healthcare"},
        target_attrs={"ci_type": "people"},
        via_attrs={"ci_type": "road"},
        link_attrs={"ci_type": "dependency_healthcare_people"},
        link_condition="distance_via",
        dist_thresh=10e6,
        dur_thresh=np.inf,
        k=1,
        bidir_link=False,
    )

    row = pd.Series(
        {
            "source": "healthcare",
            "target": "people",
            "via_link": "road",
            "link_condition": "distance_via",
            "link_thresh": 10e6,
            "bidir_link": False,
            "n_links": 1,
        }
    )

    # Fail the via link
    road_nodes = graph_calcs.graph.vs.select(ci_type="road")
    road_nodes[0]["func_tot"] = 0
    graph_calcs.graph.es.select(ci_type="road")[0]["func_tot"] = 0

    # Recompute with rerouting
    ppl_new_access, ppl_access_all_via = (
        graph_calcs._recompute_dependencies_with_rerouting(
            row, "dependency_healthcare_people"
        )
    )

    assert len(ppl_new_access) == 0
    assert len(ppl_access_all_via) == 1


def test_validate_dependency_paths(graph_calcs):
    """Test _validate_dependency_paths helper function"""
    graph_calcs.network.initialize_funcstates()
    graph_calcs.build_graph()

    row = pd.Series(
        {
            "source": "healthcare",
            "target": "people",
            "via_link": "road",
            "link_condition": "distance_via",
            "link_thresh": 10e6,
            "bidir_link": False,
            "n_links": 1,
        }
    )

    # Create dependencies
    graph_calcs.calc_dependencies(
        source_attrs={"ci_type": row["source"]},
        target_attrs={"ci_type": row["target"]},
        via_attrs={"ci_type": row["via_link"]},
        link_attrs={"ci_type": "dependency_" + row["source"] + "_" + row["target"]},
        link_condition=row["link_condition"],
        dist_thresh=row["link_thresh"],
        dur_thresh=np.inf,
        k=1,
        bidir_link=False,
    )

    es_check = list(graph_calcs.graph.es.select(ci_type="dependency_healthcare_people"))
    edge_pairs = [(edge.source, edge.target) for edge in es_check]

    # Create subgraph
    subgraph = graph_calcs._create_subgraph(
        source_attrs={"ci_type": row["source"], "func_tot": 1},
        target_attrs={"ci_type": row["target"]},
        via_attrs={"ci_type": row["via_link"], "func_tot": 1},
    )

    row = pd.Series({"link_thresh": 10e6})

    # Validate paths
    pairs_to_keep = graph_calcs._validate_dependency_paths(edge_pairs, row, subgraph)

    # All paths should be valid initially
    assert len(pairs_to_keep) == len(edge_pairs)


def test_validate_dependency_paths_edgefail(graph_calcs):
    """Test _validate_dependency_paths helper function"""
    graph_calcs.network.initialize_funcstates()
    graph_calcs.build_graph()

    row = pd.Series(
        {
            "source": "healthcare",
            "target": "people",
            "via_link": "road",
            "link_condition": "distance_via",
            "link_thresh": 10e6,
            "bidir_link": False,
            "n_links": 1,
        }
    )

    # Create dependencies
    graph_calcs.calc_dependencies(
        source_attrs={"ci_type": row["source"]},
        target_attrs={"ci_type": row["target"]},
        via_attrs={"ci_type": row["via_link"]},
        link_attrs={"ci_type": "dependency_" + row["source"] + "_" + row["target"]},
        link_condition=row["link_condition"],
        dist_thresh=row["link_thresh"],
        dur_thresh=np.inf,
        k=1,
        bidir_link=False,
    )

    es_check = list(graph_calcs.graph.es.select(ci_type="dependency_healthcare_people"))
    edge_pairs = [(edge.source, edge.target) for edge in es_check]

    # fail one road edge
    graph_calcs.graph.es.select(ci_type="road")[0]["func_tot"] = 0

    # Create subgraph
    subgraph = graph_calcs._create_subgraph(
        source_attrs={"ci_type": row["source"], "func_tot": 1},
        target_attrs={"ci_type": row["target"]},
        via_attrs={"ci_type": row["via_link"], "func_tot": 1},
    )

    row = pd.Series({"link_thresh": 10e6})

    # Validate paths
    pairs_to_keep = graph_calcs._validate_dependency_paths(edge_pairs, row, subgraph)

    # after only path is failed no remaining paths are left
    assert len(pairs_to_keep) == 0


def _healthcare_people_row(link_thresh=10e6):
    """Dependency row healthcare -> people via road."""
    return pd.Series(
        {
            "source": "healthcare",
            "target": "people",
            "via_link": "road",
            "link_condition": "distance_via",
            "link_thresh": link_thresh,
            "bidir_link": False,
            "n_links": 1,
        }
    )


def _validate_without_rerouting(gc, row, k=1, fail_nodes=(), fail_edges=()):
    """Create the base dependencies, fail components, then validate.

    Returns (ppl_new_access, ppl_access_all_via, remaining dependency pairs).
    """
    dependency_name = f"dependency_{row.source}_{row.target}"
    gc.network.initialize_funcstates()
    gc.build_graph()
    # base state: dependencies computed on the intact network
    gc.calc_dependencies(
        source_attrs={"ci_type": row.source},
        target_attrs={"ci_type": row.target},
        via_attrs={"ci_type": row.via_link},
        link_attrs={"ci_type": dependency_name},
        link_condition=row.link_condition,
        dist_thresh=10e6,
        dur_thresh=np.inf,
        k=k,
        bidir_link=False,
    )
    for v_id in fail_nodes:
        gc.graph.vs[v_id]["func_tot"] = 0
    for e_id in fail_edges:
        gc.graph.es[e_id]["func_tot"] = 0
    es_access_base = list(gc.graph.es.select(ci_type=dependency_name))

    ppl_new_access, ppl_access_all_via = gc._validate_dependencies_without_rerouting(
        row, dependency_name, es_access_base
    )

    remaining = [
        (e.source, e.target) for e in gc.graph.es.select(ci_type=dependency_name)
    ]
    return ppl_new_access, ppl_access_all_via, remaining


# Chain: people(0) - road(1) - road(2) - road(3) - healthcare(4); the base
# dependency is 4 -> 0 (path length 4 x 157.2 km). Road edge ids: 0: 0->1,
# 1: 1->2, 2: 2->3, 3: 3->4.
@pytest.mark.parametrize(
    "case, fail_nodes, fail_edges, link_thresh, exp_new, exp_all_via, exp_remaining",
    [
        # nothing fails: the dependency is kept
        ("intact", (), (), 10e6, [0], [0], [(4, 0)]),
        # failed hospital: the dependency is removed
        ("failed_source", (4,), (), 10e6, [], [], []),
        # failed road edge 1->2: path broken -> removed, but reachable "via"
        ("failed_via_edge", (), (1,), 10e6, [], [0], []),
        # failed road node 2 also breaks the path
        ("failed_via_node", (2,), (), 10e6, [], [0], []),
        # path (628.8 km) longer than the threshold: removed
        ("path_too_long", (), (), 5e5, [], [0], []),
    ],
)
def test_validate_dependencies_without_rerouting(
    graph_calcs,
    case,
    fail_nodes,
    fail_edges,
    link_thresh,
    exp_new,
    exp_all_via,
    exp_remaining,
):
    """Existing dependencies are kept only if the source works and a
    functional path within link_thresh remains."""
    row = _healthcare_people_row(link_thresh=link_thresh)

    ppl_new_access, ppl_access_all_via, remaining = _validate_without_rerouting(
        graph_calcs, row, fail_nodes=fail_nodes, fail_edges=fail_edges
    )

    assert ppl_new_access == exp_new
    assert ppl_access_all_via == exp_all_via
    assert remaining == exp_remaining


def test_validate_dependencies_without_rerouting_keeps_valid_sources(
    graph_calcs_with_remote_node,
):
    """With two sources, only the dependency whose path is broken is removed.

    People (0) depend on hospitals 4 and 5 (k=2). Road edge 3->4 fails, so
    hospital 4 is cut off while hospital 5 is still reachable via 0-1-2-5.
    """
    row = _healthcare_people_row()

    ppl_new_access, ppl_access_all_via, remaining = _validate_without_rerouting(
        graph_calcs_with_remote_node, row, k=2, fail_edges=(3,)
    )

    assert remaining == [(5, 0)]
    assert ppl_new_access == [0]
    assert ppl_access_all_via == [0, 0]  # one entry per functional source


def test_mark_access_states_and_supply(graph_calcs):
    """Test _mark_access_states_and_supply helper function"""
    graph_calcs.network.initialize_funcstates()
    graph_calcs.build_graph()

    # Create dependencies
    graph_calcs.calc_dependencies(
        source_attrs={"ci_type": "healthcare"},
        target_attrs={"ci_type": "people"},
        via_attrs={"ci_type": "road"},
        link_attrs={"ci_type": "dependency_healthcare_people"},
        link_condition="distance_via",
        dist_thresh=10e6,
        dur_thresh=np.inf,
        k=1,
        bidir_link=False,
    )

    # Initialize access states
    for v in graph_calcs.graph.vs.select(ci_type="people"):
        v["access_state_healthcare_people"] = "no base access"
        v["actual_supply_healthcare_people"] = 0

    es_access = list(
        graph_calcs.graph.es.select(ci_type="dependency_healthcare_people")
    )
    ppl_former_access = [edge.target for edge in es_access]
    ppl_former_access_source_failed = []
    ppl_access_all_via = ppl_former_access
    ppl_new_access = ppl_former_access

    row = pd.Series({"source": "healthcare", "target": "people"})

    # Mark access states
    graph_calcs._mark_access_states_and_supply(
        row,
        ppl_former_access,
        ppl_former_access_source_failed,
        ppl_access_all_via,
        ppl_new_access,
    )

    # Check that access states were set
    people_nodes = graph_calcs.graph.vs.select(ci_type="people")
    for node in people_nodes:
        assert "access_state_healthcare_people" in node.attributes()
        assert "actual_supply_healthcare_people" in node.attributes()
        assert node["access_state_healthcare_people"] == "access undisrupted"
        assert node["actual_supply_healthcare_people"] == 1


# ========================================================================
# Auto-Sync Feature Tests
# ========================================================================


def test_auto_sync_disabled_by_default(graph_calcs):
    """Test that auto_sync is disabled by default"""
    assert graph_calcs.auto_sync is False


def test_auto_sync_parameter_initialization(network_with_ci_types):
    """Test that auto_sync parameter can be set during initialization"""
    gc_manual = GraphCalcs(network=network_with_ci_types, auto_sync=False)
    gc_auto = GraphCalcs(network=network_with_ci_types, auto_sync=True)

    assert gc_manual.auto_sync is False
    assert gc_auto.auto_sync is True


def test_sync_method_updates_network(graph_calcs):
    """Test that sync() method updates the network with graph changes"""
    initial_network_edges = len(graph_calcs.network.edges)
    initial_graph_edges = graph_calcs.graph.ecount()

    # Add edges to graph
    graph_calcs.link_vertices_closest_k(
        source_attrs={"ci_type": "road"},
        target_attrs={"ci_type": "healthcare"},
        k=1,
        dist_thresh=np.inf,
        link_attrs={"ci_type": "test_link"},
    )

    # Graph should have new edges, but network not updated yet
    graph_edges_before_sync = graph_calcs.graph.ecount()
    network_edges_before_sync = len(graph_calcs.network.edges)

    assert graph_edges_before_sync > initial_graph_edges
    assert network_edges_before_sync == initial_network_edges  # Not synced yet
    assert graph_edges_before_sync != network_edges_before_sync  # Different!

    # Manual sync
    graph_calcs.sync()

    # Network should now be updated
    network_edges_after_sync = len(graph_calcs.network.edges)
    graph_edges_after_sync = graph_calcs.graph.ecount()

    assert network_edges_after_sync > initial_network_edges
    assert network_edges_after_sync == graph_edges_after_sync  # Now synced!

    # Verify test_link is present in network
    test_links = graph_calcs.network.edges[
        graph_calcs.network.edges["ci_type"] == "test_link"
    ]
    assert len(test_links) > 0

    # Verify counts match
    graph_test_link_count = len(graph_calcs.graph.es.select(ci_type="test_link"))
    assert len(test_links) == graph_test_link_count


def test_auto_sync_link_clusters(graph_calcs_with_remote_node_missing_edge):
    """Test auto_sync with link_clusters"""
    graph_calcs_with_remote_node_missing_edge.build_graph()
    initial_graph_edges = graph_calcs_with_remote_node_missing_edge.graph.ecount()

    # Create instance with auto_sync=True
    gc_auto = GraphCalcs(
        network=graph_calcs_with_remote_node_missing_edge.network, auto_sync=True
    )
    # Link clusters
    gc_auto.link_clusters(dist_thresh=np.inf, link_attrs={"ci_type": "cluster_link"})

    # Verify graph and network are synchronized
    graph_edges = gc_auto.graph.ecount()
    network_edges = len(gc_auto.network.edges)

    # Network should reflect graph state
    assert network_edges == graph_edges
    # exactly one cluster link connects the remote node
    cluster_edges = gc_auto.graph.es.select(ci_type="cluster_link")
    assert len(cluster_edges) == 1
    assert len(cluster_edges) == network_edges - initial_graph_edges


def test_auto_sync_link_vertices_closest_k(graph_calcs):
    """Test auto_sync with link_vertices_closest_k"""
    gc_auto = GraphCalcs(network=graph_calcs.network, auto_sync=True)
    initial_graph_edges = gc_auto.graph.ecount()  # Lazy loads graph automatically

    # Link vertices
    gc_auto.link_vertices_closest_k(
        source_attrs={"ci_type": "road"},
        target_attrs={"ci_type": "healthcare"},
        k=1,
        dist_thresh=np.inf,
        link_attrs={"ci_type": "test_link"},
    )

    # Network should be automatically synchronized
    # Count edges in both graph and network
    graph_edges = gc_auto.graph.ecount()
    network_edges = len(gc_auto.network.edges)

    # Verify sync: network should match graph
    assert network_edges == graph_edges
    # Verify new edges were added
    assert graph_edges > initial_graph_edges
    # Verify link is in network
    test_links = gc_auto.network.edges[gc_auto.network.edges["ci_type"] == "test_link"]
    assert len(test_links) > 0
    # Verify all test_link edges are present in both
    test_link_count = len(gc_auto.graph.es.select(ci_type="test_link"))
    assert len(test_links) == test_link_count


def test_auto_sync_link_vertices_edgecond(graph_calcs):
    """Test auto_sync with link_vertices_edgecond"""
    gc_auto = GraphCalcs(network=graph_calcs.network, auto_sync=True)
    # Graph is lazily loaded when accessed

    # Link vertices by edge condition
    gc_auto.link_vertices_edgecond(
        target_attrs={"ci_type": "healthcare"},
        edge_attrs={"ci_type": "road"},
        link_attrs={"ci_type": "test_edgecond_link"},
    )

    # Verify graph and network are synchronized
    graph_edges = gc_auto.graph.ecount()
    network_edges = len(gc_auto.network.edges)
    assert network_edges == graph_edges

    # Verify new edges were actually added
    edgecond_links = gc_auto.network.edges[
        gc_auto.network.edges["ci_type"] == "test_edgecond_link"
    ]
    assert len(edgecond_links) > 0

    # Verify all edgecond links in graph are in network
    graph_edgecond_count = len(gc_auto.graph.es.select(ci_type="test_edgecond_link"))
    assert len(edgecond_links) == graph_edgecond_count


def test_auto_sync_link_vertices_shortest_paths(graph_calcs):
    """Test auto_sync with link_vertices_shortest_paths"""
    gc_auto = GraphCalcs(network=graph_calcs.network, auto_sync=True)
    gc_auto.build_graph()

    # Link vertices via shortest paths
    gc_auto.link_vertices_shortest_paths(
        source_attrs={"ci_type": "road"},
        target_attrs={"ci_type": "healthcare"},
        via_attrs={"ci_type": "road"},
        link_attrs={"ci_type": "test_shortest_path"},
        dist_thresh=np.inf,
        k=1,
        bidir=False,
    )

    # Verify graph and network are synchronized
    graph_edges = gc_auto.graph.ecount()
    network_edges = len(gc_auto.network.edges)
    assert network_edges == graph_edges

    # Verify new edges were added
    shortest_path_edges = gc_auto.network.edges[
        gc_auto.network.edges["ci_type"] == "test_shortest_path"
    ]
    assert len(shortest_path_edges) > 0

    # Verify count matches between graph and network
    graph_sp_count = len(gc_auto.graph.es.select(ci_type="test_shortest_path"))
    assert len(shortest_path_edges) == graph_sp_count


def test_auto_sync_calc_dependencies(graph_calcs):
    """Test auto_sync with calc_dependencies"""
    gc_auto = GraphCalcs(network=graph_calcs.network, auto_sync=True)
    gc_auto.network.initialize_funcstates()
    initial_graph_edges = gc_auto.graph.ecount()  # Lazy loads graph automatically

    # Create dependencies between road and people via road
    gc_auto.calc_dependencies(
        source_attrs={"ci_type": "road"},
        target_attrs={"ci_type": "people"},
        via_attrs={"ci_type": "road"},
        link_attrs={"ci_type": "dependency_road_people"},
        link_condition="distance_via",
        dist_thresh=np.inf,
        dur_thresh=np.inf,
        k=1,
        bidir_link=False,
    )

    # Verify graph and network are synchronized
    graph_edges = gc_auto.graph.ecount()
    network_edges = len(gc_auto.network.edges)
    assert network_edges == graph_edges

    # Check that graph has dependency edges
    dep_edges = gc_auto.graph.es.select(ci_type="dependency_road_people")
    assert len(dep_edges) > 0

    # Verify network has same dependency edges
    network_dep_edges = gc_auto.network.edges[
        gc_auto.network.edges["ci_type"] == "dependency_road_people"
    ]
    assert len(network_dep_edges) == len(dep_edges)


def test_auto_sync_update_functional_dependencies(graph_calcs, dependency_table):
    """Test auto_sync with update_functional_dependencies"""
    gc_auto = GraphCalcs(network=graph_calcs.network, auto_sync=True)
    gc_auto.network.initialize_funcstates()
    gc_auto.network.initialize_capacity(dependency_table)
    # fail all road nodes: the hospital depending on them must fail too
    gc_auto.network.nodes.loc[
        gc_auto.network.nodes["ci_type"] == "road", "func_tot"
    ] = 0

    # dependency edge road (3) -> healthcare (4) along which capacity is propagated
    gc_auto.calc_dependencies(
        source_attrs={"ci_type": "road"},
        target_attrs={"ci_type": "healthcare"},
        via_attrs={},
        link_attrs={"ci_type": "dependency_road_healthcare"},
        link_condition="edgecond",
        dist_thresh=None,
        dur_thresh=np.inf,
        k=1,
        bidir_link=False,
    )

    # Set up initial state
    dep_df = dependency_table[dependency_table["type_I"] == "functional"]

    # Get initial functional state
    initial_graph_edges = gc_auto.graph.ecount()
    initial_network_edges = len(gc_auto.network.edges)

    # Update functional dependencies
    gc_auto.update_functional_dependencies(dep_df)

    # Verify graph and network are synchronized
    final_graph_edges = gc_auto.graph.ecount()
    final_network_edges = len(gc_auto.network.edges)
    assert final_network_edges == final_graph_edges

    # Verify both graph and network have same edges after sync
    assert (
        initial_graph_edges == final_graph_edges
    )  # No new edges added by functional update
    assert initial_network_edges == final_network_edges

    # the new functional states are synced to the network
    assert gc_auto.network.nodes["func_tot"].tolist() == gc_auto.graph.vs["func_tot"]
    hospital = gc_auto.network.nodes["ci_type"] == "healthcare"
    assert (gc_auto.network.nodes.loc[hospital, "func_tot"] == 0).all()


def test_auto_sync_update_enduser_dependencies_routing(
    graph_calcs_with_source_fail, dependency_table
):
    """Access states computed by update_enduser_dependencies are synced."""
    gc_auto = GraphCalcs(network=graph_calcs_with_source_fail.network, auto_sync=True)
    gc_auto.network.initialize_capacity(dependency_table)
    gc_auto.network.initialize_supply(dependency_table)
    make_enduser_dependencies(gc_auto, dependency_table)

    gc_auto.update_enduser_dependencies(
        dependency_table,
        friction_surf=None,
        recheck_paths=True,
        rerouting=True,
    )

    nodes = gc_auto.network.nodes
    people = nodes[nodes["ci_type"] == "people"]
    assert len(nodes) == gc_auto.graph.vcount()
    assert len(gc_auto.network.edges) == gc_auto.graph.ecount()
    assert people["access_state_road_people"].tolist() == ["access undisrupted"]
    assert people["access_state_healthcare_people"].tolist() == [
        "access disrupted source"
    ]
    assert people["actual_supply_healthcare_people"].tolist() == [0]


def test_auto_sync_vs_manual_sync_consistency(network_with_ci_types):
    """Test that auto_sync and manual sync produce the same results"""
    # Manual sync version
    network_manual = cp.deepcopy(network_with_ci_types)
    gc_manual = GraphCalcs(network=network_manual, auto_sync=False)
    # Graph is lazily loaded when first accessed
    gc_manual.link_vertices_closest_k(
        source_attrs={"ci_type": "road"},
        target_attrs={"ci_type": "healthcare"},
        k=1,
        dist_thresh=np.inf,
        link_attrs={"ci_type": "test_link"},
    )
    gc_manual.sync()

    # Auto sync version
    network_auto = cp.deepcopy(network_with_ci_types)
    gc_auto = GraphCalcs(network=network_auto, auto_sync=True)
    # Graph is lazily loaded when first accessed
    gc_auto.link_vertices_closest_k(
        source_attrs={"ci_type": "road"},
        target_attrs={"ci_type": "healthcare"},
        k=1,
        dist_thresh=np.inf,
        link_attrs={"ci_type": "test_link"},
    )

    # Both should have same number of edges
    assert len(gc_manual.network.edges) == len(gc_auto.network.edges)
    assert gc_manual.graph.ecount() == gc_auto.graph.ecount()

    # Both should have the same edge types
    manual_types = set(gc_manual.network.edges["ci_type"].values)
    auto_types = set(gc_auto.network.edges["ci_type"].values)
    assert manual_types == auto_types

    # Both should have same test_link count
    manual_test_links = len(
        gc_manual.network.edges[gc_manual.network.edges["ci_type"] == "test_link"]
    )
    auto_test_links = len(
        gc_auto.network.edges[gc_auto.network.edges["ci_type"] == "test_link"]
    )
    assert manual_test_links == auto_test_links
    assert manual_test_links > 0

    # Verify connectivity is identical
    for test_link in gc_manual.graph.es.select(ci_type="test_link"):
        source_idx = test_link.source
        target_idx = test_link.target
        source_id = gc_manual.graph.vs[source_idx]["id"]
        target_id = gc_manual.graph.vs[target_idx]["id"]

        # Find same link in auto version
        auto_source = gc_auto.graph.vs.select(id=source_id)[0].index
        auto_target = gc_auto.graph.vs.select(id=target_id)[0].index

        # Should have equivalent edge
        edge_exists = False
        for edge in gc_auto.graph.es.select(ci_type="test_link"):
            if edge.source == auto_source and edge.target == auto_target:
                edge_exists = True
                break
        assert edge_exists


def test_no_auto_sync_without_explicit_call(graph_calcs):
    """Test that without auto_sync, manual sync is required"""
    gc_manual = GraphCalcs(network=graph_calcs.network, auto_sync=False)
    initial_edges = len(gc_manual.network.edges)
    initial_graph_edges = gc_manual.graph.ecount()  # Lazy loads graph automatically

    # Add edges to graph
    gc_manual.link_vertices_closest_k(
        source_attrs={"ci_type": "road"},
        target_attrs={"ci_type": "healthcare"},
        k=1,
        dist_thresh=np.inf,
        link_attrs={"ci_type": "test_link"},
    )

    # Graph has new edges, but network hasn't been updated yet
    graph_edges_after = gc_manual.graph.ecount()
    network_edges_after = len(gc_manual.network.edges)

    assert graph_edges_after > initial_graph_edges
    assert network_edges_after == initial_edges  # Network still unchanged

    # Verify test_link exists in graph but not in network
    graph_test_links = gc_manual.graph.es.select(ci_type="test_link")
    assert len(graph_test_links) > 0
    network_test_links = gc_manual.network.edges[
        gc_manual.network.edges["ci_type"] == "test_link"
    ]
    assert len(network_test_links) == 0  # Not synced yet

    # Now manually sync
    gc_manual.sync()

    # Network should now be updated
    final_network_edges = len(gc_manual.network.edges)
    final_graph_edges = gc_manual.graph.ecount()
    assert final_network_edges > initial_edges
    assert final_network_edges == final_graph_edges  # Now synced

    # Verify test_link is now in network
    network_test_links_after = gc_manual.network.edges[
        gc_manual.network.edges["ci_type"] == "test_link"
    ]
    assert len(network_test_links_after) == len(graph_test_links)


# ========================================================================
# Known issues (expected to fail until fixed in graph_calcs)
# ========================================================================


def test_link_clusters_default_link_attrs(graph_calcs_with_remote_node_missing_edge):
    """link_clusters works with its default link_attrs."""
    gc = graph_calcs_with_remote_node_missing_edge

    gc.link_clusters(dist_thresh=np.inf)

    assert len(gc.graph.connected_components(mode="weak")) == 1
