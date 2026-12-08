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

"""

import logging
import numpy as np
import pandas as pd
import geopandas as gpd

import scipy
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree
from climada_petals.engine.networks.nw_base import (
    Network,
    CI_TYPE_COL,
    TOTAL_FUNC_STATE_COL,
    ENDUSER_TYPE,
    TYPE_I_COL,
)
from climada_petals.engine.networks.nw_utils import (
    ACCESS_DISRUPTED,
    ACCESS_DISRUPTED_SOURCE,
    ACCESS_DISRUPTED_VIA,
    ACCESS_NEW_SOURCE,
    ACCESS_NO_BASE,
    ACCESS_UNDISRUPTED,
    ADDED_COL,
    DEF_END_USER,
    FUNCSTATE_COLS,
    _ckdnearest,
    _dependency_name,
    _edge_lengths_metres,
    _search_coords_and_radius,
    make_edge_geometries,
)

from climada.entity.exposures.base import Exposures
from climada.entity.impact_funcs import ImpactFunc, ImpactFuncSet
from climada.engine import ImpactCalc
from climada.util import lines_polys_handler as u_lp

LOGGER = logging.getLogger(__name__)

# Columns and values of the dependency table. Defined here rather than in
# nw_calcs, which imports them: nw_calcs imports graph_calcs, so graph_calcs
# cannot import from nw_calcs. To be moved to a constants module.
FUNCTIONAL_TYPE = "functional"
LINK_CONDITION_COL = "link_condition"
VIA_LINK_COL = "via_link"
N_LINKS_COL = "n_links"
THRESH_FUNC_COL = "thresh_func"
LINK_THRESH_COL = "link_thresh"
"""Threshold of the link condition: maximum distance in meters for
``"distance"`` / ``"distance_via"``, maximum travel time in minutes for
``"duration"``; not used for ``"edgecond"``."""
REROUTE_COL = "reroute"
"""Optional column: whether the targets of an end-user dependency can switch to
another functional source after a disruption (default ``True``)."""

# Values of the link_condition column
LINK_DISTANCE = "distance"
LINK_DISTANCE_VIA = "distance_via"
LINK_DURATION = "duration"
LINK_EDGECOND = "edgecond"
LINK_CONDITIONS = (LINK_DISTANCE, LINK_DISTANCE_VIA, LINK_DURATION, LINK_EDGECOND)
"""Accepted values of the ``link_condition`` column."""

LINK_CONDITIONS_RECHECKED = (LINK_DISTANCE_VIA,)
"""Link conditions whose path along ``via_link`` is checked again after a
disruption (end-user dependencies, ``recheck_paths=True``). Links
made with the other conditions are kept; only the state of their source
counts."""


def _link_thresholds(row):
    """Distance and duration thresholds of a dependency row

    Converts the ``link_thresh`` column into the ``dist_thresh`` and
    ``dur_thresh`` arguments of ``GraphCalcs.calc_dependencies``.

    Parameters
    ----------
    row : pd.Series
        Dependency row with ``link_condition`` and ``link_thresh``.

    Returns
    -------
    tuple
        ``(dist_thresh, dur_thresh)``. For ``"duration"``, ``dist_thresh`` is
        ``np.inf`` (no straight-line pre-selection of candidate sources).
    """
    condition = row[LINK_CONDITION_COL]
    if condition in (LINK_DISTANCE, LINK_DISTANCE_VIA):
        return row[LINK_THRESH_COL], None
    if condition == LINK_DURATION:
        return np.inf, row[LINK_THRESH_COL]
    return None, None


def _dependency_groups(df_dependencies, type_I):
    """Rows of the dependency table grouped by source-target pair

    Parameters
    ----------
    df_dependencies : pd.DataFrame
        Dependency table.
    type_I : str
        Only rows with this ``type_I`` are used.

    Returns
    -------
    list of list of pd.Series
        One list of rows per source-target pair, in table order. A pair has
        several rows when its dependency is modelled with several link
        conditions.

    Raises
    ------
    ValueError
        If rows of the same pair differ in ``type_I`` or ``thresh_func``
        (checked on the whole table).
    """
    pairs = df_dependencies.groupby(["source", "target"], sort=False)
    for col in (TYPE_I_COL, THRESH_FUNC_COL):
        if col not in df_dependencies.columns:
            continue
        differs = (
            pairs[col]
            .transform(lambda values: values.nunique(dropna=False) > 1)
            .astype(bool)
        )
        if differs.any():
            names = sorted(
                {
                    f"{source} -> {target}"
                    for source, target in df_dependencies.loc[
                        differs, ["source", "target"]
                    ].itertuples(index=False)
                }
            )
            raise ValueError(
                f"Dependency rows {names} have the same source and target but a "
                f"different '{col}'. Rows of the same pair model one dependency "
                f"with several link conditions and must have the same '{col}'."
            )

    rows = df_dependencies[df_dependencies[TYPE_I_COL] == type_I]
    groups = {}
    for __, row in rows.iterrows():
        groups.setdefault((row.source, row.target), []).append(row)
    return list(groups.values())


def _reroute_row(row):
    """Value of the optional ``reroute`` column of a dependency row

    Missing column or empty value means ``True``.
    """
    value = row.get(REROUTE_COL, True)
    return True if pd.isna(value) else bool(value)


def _target_attrs(row):
    """Vertex filters of the targets of a dependency table row

    Targets are the vertices of ``ci_type == row["target"]``. If the optional
    column ``target_filter`` holds the name of a boolean node column (e.g.
    ``"electrified"``), only the targets where it is ``True`` are linked.

    Parameters
    ----------
    row : pd.Series
        Dependency table row.

    Returns
    -------
    dict
        Vertex attribute filters, e.g. ``{"ci_type": "people", "electrified": True}``.
    """
    attrs = {"ci_type": row["target"]}
    target_filter = row.get("target_filter")
    if isinstance(target_filter, str) and target_filter:
        attrs[target_filter] = True
    return attrs


class GraphCalcs:
    """Complete graph-based critical infrastructure (CI) network analysis toolkit

    Provides all graph operations for CI networks, including:
    - Network construction (linking, clustering)
    - Dependency setup (shortest paths, friction surface, edge conditions)
    - CI failure cascade propagation (failure propagation, access checking, supply updates)

    Users can call methods in any order for maximum flexibility. For common
    workflows, see NetworkCalcs as a convenience wrapper.

    Notes
    -----
    By default (auto_sync=False), the underlying Network object is not automatically
    updated when the graph is modified. Call sync() manually after batch operations:

        gc = GraphCalcs(network=network)
        gc.link_vertices_closest_k(...)
        gc.link_vertices_edgecond(...)
        gc.sync()  # Manual sync after multiple operations

    For standalone usage with frequent manual calls, enable auto_sync=True for
    automatic synchronization after each graph-modifying operation:

        gc = GraphCalcs(network=network, auto_sync=True)
        gc.link_vertices_closest_k(...)  # Auto-syncs internally
        gc.calc_dependencies(...)         # Auto-syncs internally
        # Network always in sync with graph

    Auto-sync adds minimal overhead but improves usability for interactive workflows.


    Examples
    --------
    Direct instantiation for custom workflows:

        from climada_petals.engine.networks.nw_base import Network
        from climada_petals.engine.networks.graph_calcs import GraphCalcs

        network = Network(edges=edges_gdf, nodes=nodes_gdf)
        gc = GraphCalcs(network=network)

        # Link vertices
        gc.link_vertices_closest_k(
            source_attrs={'ci_type': 'road'},
            target_attrs={'ci_type': 'people'},
            dist_thresh=5000,
            k=1,
            link_attrs={'ci_type': 'road_people'}
        )

        # Setup dependencies
        gc.calc_dependencies(
            source_attrs={'ci_type': 'road'},
            target_attrs={'ci_type': 'people'},
            via_attrs={'ci_type': 'road'},
            link_attrs={'ci_type': 'dependency_road_people'},
            link_condition='distance_via',
            dist_thresh=10000,
            dur_thresh=np.inf,
            k=1,
            bidir_link=False
        )

        # Update functional states and end-user access, using the
        # dependency table (one row per dependency, as for NetworkCalcs)
        gc.update_functional_dependencies(dep_table)
        gc.update_enduser_dependencies(dep_table, friction_surf=None, rerouting=True)
    """

    def __init__(self, network, friction_surf=None, auto_sync=False):
        """Create graph-calculation helper for a network

        Parameters
        ----------
        network : Network
            Network to perform graph calculations on.
        friction_surf : object, optional
            Friction surface used for duration-based linking. Default is ``None``.
        auto_sync : bool, optional
            If ``True``, automatically synchronize the network after each graph-modifying
            operation (linking, dependency creation, cascade updates). Useful for standalone
            usage where the network is always kept in sync with graph changes. If ``False``,
            manual sync() calls are required to update the network. Default is ``False``.

        Notes
        -----
        The graph is always directed: dependency edges are directed from the
        source (provider) to the target (user). Physical edges such as
        roads are treated as direction-free in routing and connectivity checks.

        When ``auto_sync=True``, each graph-modifying method will call ``sync()``
        automatically, ensuring the network GeoDataFrames are always up-to-date with
        graph modifications. This adds minor overhead but improves usability.

        The vertex and edge attribute ``_orig_id`` is reserved for internal use: it
        temporarily stores graph indices while subgraphs are built (see ``_create_subgraph``)
        and is removed afterwards. A column of that name in the network nodes or edges is
        overwritten and deleted.
        """
        self.network = network
        self._graph = None
        self.friction_surf = friction_surf
        self.auto_sync = auto_sync

    def build_graph(self):
        """Build and cache an igraph representation of the network

        Returns
        -------
        igraph.Graph
            Graph generated from the current network nodes and edges.

        """
        self._graph = self.network.to_graph(directed=True)
        return self._graph

    @property
    def graph(self):
        """Cached igraph representation of the network, built on first access"""
        if self._graph is None:
            return self.build_graph()
        return self._graph

    def reset_graph(self):
        """Clear all graph and cache state

        Notes
        -----
        Use when vertices are added/removed or the graph must be rebuilt.
        """
        self._graph = None

    def sync(self):
        """Synchronize network object with current graph state

        Updates the network's edges and nodes GeoDataFrames to reflect any
        changes made to the graph. Called automatically after each graph-modifying
        operation if ``auto_sync=True``.

        Useful for standalone usage or after batch operations to ensure the
        network reflects all graph modifications.
        """
        self.network = Network.from_graphs(self.graph, crs=self.network.crs)

    # =============================================================================
    # Making links
    # =============================================================================

    def link_clusters(
        self,
        dist_thresh=np.inf,
        graph_connectivity_mode="weak",
        link_attrs=None,
        dist_auto_convert=True,
    ):
        """Link connected components into a single graph

        For each component, the method connects the nearest node in that
        component to a node in another component, optionally up to a distance threshold.

        Parameters
        ----------
        dist_thresh : float, optional
            Maximum distance (in meters) to allow cluster linking. Default is ``np.inf``.
        graph_connectivity_mode : str, optional
            Connectivity mode for the graph. Default is ``"weak"``, which ignores edge directions.
        link_attrs : dict, optional
            Edge attributes to set for newly created links.
        dist_auto_convert : bool, optional
            If ``True`` (default), ``dist_thresh`` is in metres; for
            longitude/latitude coordinates (e.g. EPSG:4326), distances are
            measured along the Earth's surface, so the threshold is the same in
            every direction and at every latitude. If ``False``,
            ``dist_thresh`` is in the units of the coordinates (degrees for
            longitude/latitude, where an east-west degree is shorter than a
            north-south degree away from the equator).
        """

        gdf_vs = self.graph.get_vertex_dataframe()
        gdf_vs["membership"] = self.graph.connected_components(
            mode=graph_connectivity_mode
        ).membership

        v_ids_source = []
        v_ids_target = []

        crs = self.network.crs if dist_auto_convert else None

        members = np.unique(gdf_vs["membership"])
        if len(members) <= 1:
            LOGGER.info("Graph is already fully connected; no cluster linking needed.")
            return
        for i in range(len(members) - 1):  # last iteration is redundant
            gdf_a = gdf_vs[gdf_vs["membership"] == members[i]]
            gdf_b = gdf_vs[gdf_vs["membership"] != members[i]]
            if gdf_a.empty or gdf_b.empty:
                continue
            try:
                dists, ix_match = _ckdnearest(
                    gdf_a, gdf_b, dist_thresh=dist_thresh, crs=crs
                )
                min_dist = min(dists)
                source = gdf_a.iloc[np.where(dists == min_dist)[0]].index[0]
                target = gdf_b.loc[ix_match[np.where(dists == min_dist)[0]]].index[0]
                v_ids_source.append(source)
                v_ids_target.append(target)
            except (IndexError, KeyError):
                LOGGER.info(
                    "No valid link found within distance threshold. Minimum distance: %f",
                    min_dist,
                )
                continue

        if len(v_ids_source) > 0:
            self._edges_from_vlists(v_ids_source, v_ids_target, link_attrs)

        if self.auto_sync:
            self.sync()

    def link_vertices_closest_k(
        self, source_attrs, target_attrs, dist_thresh, k, link_attrs=None, bidir=False
    ):
        """Link each target to its closest ``k`` sources

        Parameters
        ----------
        source_attrs : dict
            Vertex attribute filters for source candidates.
        target_attrs : dict
            Vertex attribute filters for target candidates.
        dist_thresh : float
            Maximum distance (in meters) to allow links.
        k : int
            Number of nearest sources per target.
        link_attrs : dict, optional
            Edge attributes for created links. Default is ``None``.
        bidir : bool, optional
            If ``True``, add reverse links as well. Default is ``False``.
        """

        # select only those for which specified attrs apply
        df_vs_target = GraphCalcs._filter_vertices(self.graph, target_attrs)

        # select only those for which specified attrs apply
        df_vs_source = GraphCalcs._filter_vertices(self.graph, source_attrs)

        if not (df_vs_source.empty or df_vs_target.empty):
            v_ids_source, v_ids_target = self._select_closest_k(
                df_vs_source, df_vs_target, dist_thresh, k, self.network.crs, bidir
            )

            self._edges_from_vlists(v_ids_source, v_ids_target, link_attrs)
        else:
            LOGGER.info(
                "No vertices found matching source %s or target %s; no links created.",
                source_attrs,
                target_attrs,
            )

        if self.auto_sync:
            self.sync()

    def link_vertices_edgecond(
        self, target_attrs, edge_attrs, link_attrs, k=None, bidir=False
    ):
        """Link vertices based on existing edge conditions

        Creates dependency edges between vertices if an existing edge with
        specified attributes already connects them. The new links are directed
        from the vertex of type ``edge_attrs["ci_type"]`` to the target,
        whatever the direction of the existing edge. Each source-target pair
        is linked once, even if several existing edges connect them (e.g. a
        physical link stored in both directions).

        Parameters
        ----------
        target_attrs : dict
            Vertex attribute filters for targets.
        edge_attrs : dict
            Edge attributes that must be present on existing edges.
        link_attrs : dict
            Edge attributes for new dependency links.
        k : int, optional
            Maximum number of sources linked to each target, chosen by the
            shortest connecting edge (``distance``). Default is ``None``
            (all connected sources).
        bidir : bool, optional
            If ``True``, add reverse links as well. Default is ``False``.
        """
        df_vs_target = GraphCalcs._filter_vertices(self.graph, target_attrs)

        if df_vs_target.empty:
            LOGGER.info(
                "No vertices found matching target %s; no links created.", target_attrs
            )
            return

        vs_target = self.graph.vs[df_vs_target.index.values]

        pot_edges_ids = [
            self.graph.incident(v_target, mode="all") for v_target in vs_target
        ]
        # flatten nested list
        pot_edges_ids = [item for sublist in pot_edges_ids for item in sublist]

        pot_edges = [
            self.graph.es[item]
            for item in pot_edges_ids
            if all(
                self.graph.es[item][key] == value for key, value in edge_attrs.items()
            )
        ]

        # make sure source are indeed of edge_attrs type and targets of target_attrs type.
        # Collect, per target, the shortest connecting edge to each source.
        candidates = {}  # {target: {source: distance}}
        for edge in pot_edges:
            source_vx = self.graph.vs[edge.source]
            target_vx = self.graph.vs[edge.target]
            if source_vx[CI_TYPE_COL] == edge_attrs[CI_TYPE_COL]:
                source, target = edge.source, edge.target
            elif target_vx[CI_TYPE_COL] == edge_attrs[CI_TYPE_COL]:
                source, target = edge.target, edge.source
            else:
                raise ValueError("Edge does not connect correct ci_types!")
            dist = edge.attributes().get("distance")
            dist = np.inf if dist is None or pd.isna(dist) else dist
            source_dists = candidates.setdefault(target, {})
            source_dists[source] = min(dist, source_dists.get(source, np.inf))

        sources = []
        targets = []
        for target, source_dists in candidates.items():
            chosen = sorted(source_dists, key=source_dists.get)
            if k is not None:
                chosen = chosen[: int(k)]
            sources.extend(chosen)
            targets.extend([target] * len(chosen))

        self._edges_from_vlists(sources, targets, link_attrs)
        if bidir:
            self._edges_from_vlists(targets, sources, link_attrs)

        if self.auto_sync:
            self.sync()

    def _prefilter_geo(self, df_vs_source, df_vs_target, dist_thresh, crs=None):
        """Prefilter target vertices by straight-line distance to the sources

        A target can only be within ``dist_thresh`` of a source along the
        network if it is within ``dist_thresh`` in a straight line.

        Parameters
        ----------
        df_vs_source : pd.DataFrame
            Source vertex dataframe with a ``geometry`` column.
        df_vs_target : pd.DataFrame
            Target vertex dataframe with a ``geometry`` column.
        dist_thresh : float
            Maximum straight-line distance. If ``crs`` is given: in metres,
            measured along the Earth's surface for longitude/latitude
            coordinates. Otherwise: in the units of the coordinates.
        crs : pyproj.CRS, optional
            CRS of the coordinates. Default: None.

        Returns
        -------
        source_indices : np.ndarray
            Indices of all sources (not filtered); empty if no target is kept.
        target_indices : np.ndarray
            Indices of the targets within ``dist_thresh`` of at least one source.
        """
        source_coords, radius, _ = _search_coords_and_radius(
            df_vs_source.geometry.values, crs, dist_thresh
        )
        target_coords, _, _ = _search_coords_and_radius(
            df_vs_target.geometry.values, crs, dist_thresh
        )
        # number of sources within the radius of each target, without a
        # sources x targets distance matrix
        n_close = cKDTree(source_coords).query_ball_point(
            target_coords, r=radius, return_length=True
        )
        keep = np.asarray(n_close) > 0
        target_indices = df_vs_target.index.values[keep]
        if keep.any():
            source_indices = df_vs_source.index.values
        else:
            source_indices = np.array([], dtype=int)
        LOGGER.info(
            "Geographic pre-filter: %d/%d targets within %g %s of a source",
            keep.sum(),
            len(df_vs_target),
            dist_thresh,
            "m" if crs is not None else "(coordinate units)",
        )
        return source_indices, target_indices

    def link_vertices_shortest_paths(
        self,
        source_attrs,
        target_attrs,
        via_attrs,
        link_attrs,
        dist_thresh,
        k,
        criterion="distance",
        bidir=False,
        prefilter_geo=True,
    ):
        """Link targets to sources via shortest paths

        Computes shortest-path distances within a subgraph of allowed vertices
        and creates dependency links where distance constraints are satisfied.

        Parameters
        ----------
        source_attrs : dict
            Vertex attribute filters for source candidates.
        target_attrs : dict
            Vertex attribute filters for target candidates.
        via_attrs : dict
            Edge attribute filters for allowable paths.
        link_attrs : dict
            Edge attributes for created dependency links.
        dist_thresh : float
            Maximum path length to allow links, in the unit of ``criterion``
            (meters for ``"distance"``).
        k : int
            Number of links per target.
        criterion : str, optional
            Edge weight attribute used for shortest paths. Default is ``"distance"``.
        bidir : bool, optional
            If ``True``, add reverse links as well. Default is ``False``.
        prefilter_geo : bool, optional
            If ``True``, drop the targets farther than ``dist_thresh`` (straight
            line) from every source before computing the paths, to reduce
            computation time. Only applied with ``criterion="distance"``.
            Default is ``True``.
        """

        # subgraph containing only "allowed" elements
        subgraph = self._create_subgraph(source_attrs, target_attrs, via_attrs)

        if len(subgraph.vs) == 0 or len(subgraph.es) == 0:
            LOGGER.info(
                "No vertices or edges found matching source %s, target %s, or via %s attributes; no links created.",
                source_attrs,
                target_attrs,
                via_attrs,
            )
            return

        # mapping from subgraph to graph indices (create lookup array instead of dict for speed)
        subgraph_graph_vsdict = self._get_subgraph2graph_vsdict(self.graph, subgraph)

        # Vectorize the dictionary lookup
        subgraph_ids = np.array(sorted(subgraph_graph_vsdict.keys()))
        graph_ids = np.array([subgraph_graph_vsdict[k] for k in subgraph_ids])

        # select only those for which specified attrs apply
        df_vs = subgraph.get_vertex_dataframe()
        df_vs_target = GraphCalcs._filter_vertices(df_vs, target_attrs)
        df_vs_source = GraphCalcs._filter_vertices(df_vs, source_attrs)

        # Geographic pre-filtering: drop the targets farther than dist_thresh
        # (straight line, in metres) from every source before the expensive
        # igraph computation; only valid if the path weights are distances
        if (
            "geometry" in df_vs.columns
            and not df_vs_target.empty
            and not df_vs_source.empty
            and dist_thresh < np.inf
            and prefilter_geo
            and criterion == "distance"
        ):
            source_indices, target_indices = self._prefilter_geo(
                df_vs_source, df_vs_target, dist_thresh, crs=self.network.crs
            )
        else:
            source_indices = df_vs_source.index.values
            target_indices = df_vs_target.index.values

        if len(source_indices) == 0 or len(target_indices) == 0:
            LOGGER.info("No source-target pairs after filtering; no links created.")
            return

        path_dists = subgraph.distances(
            source=source_indices,
            target=target_indices,
            weights=criterion,
            mode="all",
        )
        path_dists = np.array(path_dists)  # dim: (#filtered_sources, #targets)

        if len(path_dists) > 0:
            # Use argpartition for O(n) partial sort instead of O(n log n) full sort
            # Only partition to find top-k, don't sort the full array
            k_actual = min(k, path_dists.shape[0])
            partition_indices = np.argpartition(path_dists, k_actual - 1, axis=0)[
                :k_actual, :
            ]

            # Get the actual distances for the k closest sources per target
            k_shortest_dists = path_dists[
                partition_indices, np.arange(path_dists.shape[1])
            ]
            valid_mask = k_shortest_dists <= dist_thresh

            ix_k, ix_target = np.where(valid_mask)
            ix_source = partition_indices[ix_k, ix_target]

            # Map filtered source indices back to subgraph indices
            # ix_source indexes into source_indices array
            source_subgraph_ids = source_indices[ix_source]
            target_subgraph_ids = target_indices[ix_target]

            v_ids_source = np.array(
                [subgraph_graph_vsdict[int(sid)] for sid in source_subgraph_ids]
            )
            v_ids_target = np.array(
                [subgraph_graph_vsdict[int(tid)] for tid in target_subgraph_ids]
            )

            link_attrs["distance"] = path_dists[(ix_source, ix_target)]

            self._edges_from_vlists(
                v_ids_source.tolist(), v_ids_target.tolist(), link_attrs
            )

            if bidir:
                self._edges_from_vlists(
                    v_ids_target.tolist(), v_ids_source.tolist(), link_attrs
                )

        if self.auto_sync:
            self.sync()

    def link_vertices_friction_surf(
        self,
        source_attrs,
        target_attrs,
        link_attrs,
        dur_thresh,
        k,
        dist_thresh=np.inf,
        bidir=False,
    ):
        """Link vertices using a friction surface duration constraint

        Parameters
        ----------
        source_attrs : dict
            Source vertex attributes for filtering.
        target_attrs : dict
            Target vertex attributes for filtering.
        link_attrs : dict
            Edge attributes for created links.
        dur_thresh : float
            Maximum travel duration (in minutes) to allow a link. The
            friction surface is expected in minutes per meter.
        k : int
            Number of nearest sources per target to consider.
        dist_thresh : float, optional
            Maximum geographic distance (meters) for candidate links. Default is np.inf.
        bidir : bool, optional
            If ``True``, add reverse links as well. Default is ``False``.
        """
        if self.friction_surf is None:
            raise AttributeError(
                "Friction surface is required for this linking method."
                " Please provide a friction surface when initializing GraphCalcs or NetworkCalcs."
            )

        gdf_vs_target = GraphCalcs._filter_vertices(self.graph, target_attrs)
        gdf_vs_source = GraphCalcs._filter_vertices(self.graph, source_attrs)

        if not (gdf_vs_source.empty or gdf_vs_target.empty):
            v_ids_source, v_ids_target = self._select_closest_k(
                gdf_vs_source, gdf_vs_target, dist_thresh, k, self.network.crs, bidir
            )

            edge_geoms = make_edge_geometries(
                self.graph.vs[v_ids_source]["geometry"],
                self.graph.vs[v_ids_target]["geometry"],
            )

            friction = self._calc_friction(edge_geoms, self.friction_surf)
            v_ids_source = np.array(v_ids_source)[friction < dur_thresh]
            v_ids_target = np.array(v_ids_target)[friction < dur_thresh]

            self._edges_from_vlists(
                v_ids_source.tolist(), v_ids_target.tolist(), link_attrs
            )
        else:
            LOGGER.info(
                "No vertices found matching source %s or target %s; no links created.",
                source_attrs[CI_TYPE_COL],
                target_attrs[CI_TYPE_COL],
            )

        if self.auto_sync:
            self.sync()

    # =============================================================================
    # Helper funcs for making links
    # =============================================================================
    @staticmethod
    def _filter_vertices(graph_or_df, attr_dict):
        """Filter vertices by attribute values

        Parameters
        ----------
        graph_or_df : igraph.Graph or pd.DataFrame
            Graph whose vertices to filter, or a pre-built vertex
            dataframe (from ``graph.get_vertex_dataframe()``).
        attr_dict : dict
            Attribute filters as ``{key: value}`` pairs.

        Returns
        -------
        pd.DataFrame
            Vertex dataframe subset matching all filters.
        """
        if isinstance(graph_or_df, pd.DataFrame):
            df_vs = graph_or_df
        else:
            df_vs = graph_or_df.get_vertex_dataframe()

        # Apply filters using numpy operations for speed
        mask = np.ones(len(df_vs), dtype=bool)
        for key, value in attr_dict.items():
            mask &= (df_vs[key] == value).values
        return df_vs[mask]

    @staticmethod
    def _filter_edges(graph, attr_dict):
        """Filter edges by attribute values

        Parameters
        ----------
        graph : igraph.Graph
            Graph to filter.
        attr_dict : dict
            Attribute filters as ``{key: value}`` pairs.

        Returns
        -------
        pd.DataFrame
            Edge dataframe subset matching all filters.
        """

        df_es = graph.get_edge_dataframe()
        for key, value in attr_dict.items():
            df_es = df_es[df_es[key] == value]
        return df_es

    def _edges_from_vlists(self, v_ids_source, v_ids_target, link_attrs=None):
        """Create edges between source and target vertex lists

        Adds edge geometries and distances if missing in ``link_attrs``, and
        marks the new edges with ``ADDED_COL = True`` (see ``nw_utils``). If the
        graph already has functional states (``func_internal``, ``func_tot``,
        ``imp_dir``), e.g. for physical links added after
        ``NetworkCalcs.initialize_base_state``, the new edges are functional
        (1, 1, 0). Only the state columns that already exist (on the vertices
        or the edges) are set: a column is never created for the new edges
        alone, since all other edges would get ``None`` in it.
        Dependency links (``ci_type`` ``dependency_*``) get no state: they are
        logical links, and the cascade only uses the state of their source.

        Parameters
        ----------
        v_ids_source : list
            Source vertex indices in the graph.
        v_ids_target : list
            Target vertex indices in the graph.
        link_attrs : dict, optional
            Edge attributes for new links.
        """

        # Early return if no edges to add
        if len(v_ids_source) == 0 or len(v_ids_target) == 0:
            return

        pairs = list(zip(v_ids_source, v_ids_target))

        # work on a copy: the dict of the caller is not modified
        link_attrs = dict(link_attrs) if link_attrs else {}
        # mark them: e.g. added road links do not count as road length
        link_attrs[ADDED_COL] = True
        link_attrs["geometry"] = make_edge_geometries(
            self.graph.vs[v_ids_source]["geometry"],
            self.graph.vs[v_ids_target]["geometry"],
        )

        # new physical links are functional if the graph has functional states
        # already; dependency links (also the temporary "new_dependency_*"
        # links of the rerouting) are logical and get no state
        ci_type = str(link_attrs.get("ci_type", ""))
        if not ci_type.startswith(("dependency_", "new_dependency_")):
            existing_attrs = set(self.graph.vs.attributes()) | set(
                self.graph.es.attributes()
            )
            for col, value in zip(FUNCSTATE_COLS, (1.0, 1.0, 0.0)):
                if col in existing_attrs and col not in link_attrs:
                    link_attrs[col] = value

        if "distance" not in link_attrs.keys():
            LOGGER.info("Adding edge distances for new links.")
            link_attrs["distance"] = list(
                _edge_lengths_metres(
                    gpd.GeoDataFrame(
                        geometry=link_attrs["geometry"], crs=self.network.crs
                    )
                )
            )

        self.graph.add_edges(pairs, attributes=link_attrs)

    @staticmethod
    def _select_closest_k(
        gdf_vs_source,
        gdf_vs_target,
        dist_thresh,
        k,
        crs,
        bidir=False,
        dist_auto_convert=True,
    ):
        """Select closest source vertices for each target

        Parameters
        ----------
        gdf_vs_source : pd.DataFrame
            Source vertex dataframe.
        gdf_vs_target : pd.DataFrame
            Target vertex dataframe.
        dist_thresh : float
            Maximum distance (in meters) for matches.
        k : int
            Number of closest sources per target.
        crs : pyproj.CRS
            Coordinate reference system for the data.
        bidir : bool, optional
            If ``True``, append reverse links. Default is ``False``.
        dist_auto_convert : bool, optional
            If ``True`` (default), ``dist_thresh`` is in metres and the closest
            sources are chosen by their distance in metres; for
            longitude/latitude coordinates (e.g. EPSG:4326), distances are
            measured along the Earth's surface. If ``False``, both use the
            units of the coordinates (degrees for longitude/latitude, where an
            east-west degree is shorter than a north-south degree away from the
            equator).

        Returns
        -------
        list, list
            Source and target vertex indices for links.
        """
        # index matches, in format (#target vs, k). nans for those without matches
        __, ix_matches = _ckdnearest(
            gdf_vs_target,
            gdf_vs_source,
            k=k,
            dist_thresh=dist_thresh,
            crs=crs if dist_auto_convert else None,
        )
        # broadcast target indices to same format
        ix_matches = ix_matches.flatten()
        v_ids_target = np.array(
            np.broadcast_to(
                np.array([gdf_vs_target.id]).T, (len(gdf_vs_target), k)
            ).flatten()
        )
        v_ids_target = v_ids_target[~np.isnan(ix_matches)]
        v_ids_source = np.array(gdf_vs_source.loc[ix_matches[~np.isnan(ix_matches)]].id)

        if bidir:
            v_ids_source_orig = v_ids_source.copy()
            v_ids_target_orig = v_ids_target.copy()
            v_ids_source = np.append(v_ids_source_orig, v_ids_target_orig)
            v_ids_target = np.append(v_ids_target_orig, v_ids_source_orig)

        return list(v_ids_source), list(v_ids_target)

    def _create_subgraph(self, source_attrs, target_attrs, via_attrs):
        """Create a subgraph with source, target, and via elements

        Parameters
        ----------
        source_attrs : dict
            Vertex attribute filters for source candidates.
        target_attrs : dict
            Vertex attribute filters for target candidates.
        via_attrs : dict
            Edge attribute filters for allowable paths.

        Returns
        -------
        igraph.Graph
            Induced subgraph containing only relevant vertices and via edges.

        See Also
        --------
        link_vertices_shortest_paths : Link using shortest paths in a subgraph
        """

        # Get vertex dataframe once and reuse for all filters
        df_vs = self.graph.get_vertex_dataframe()

        # select only those for which specified attrs apply
        df_vs_source = GraphCalcs._filter_vertices(df_vs, source_attrs)
        df_vs_target = GraphCalcs._filter_vertices(df_vs, target_attrs)
        df_vs_via = GraphCalcs._filter_vertices(df_vs, via_attrs)

        # Use efficient numpy operations instead of list concatenation
        vs_keep = np.unique(
            np.concatenate(
                (
                    df_vs_source.index.values,
                    df_vs_target.index.values,
                    df_vs_via.index.values,
                )
            )
        ).astype(int)

        # vs_keep has indexing of original graph, subgraph has new indexing. There
        # is no way of keeping track of the re-ordering, other than to have a named
        # attribute! "_orig_id" is internal: it is only kept on the subgraph and
        # removed from the graph, so that it does not end up in the network.
        self.graph.vs["_orig_id"] = range(len(self.graph.vs))
        self.graph.es["_orig_id"] = range(len(self.graph.es))
        subgraph = self.graph.induced_subgraph(vs_keep)
        del self.graph.vs["_orig_id"]
        del self.graph.es["_orig_id"]

        # delete remaining edges that have wrong attributes
        df_es_via = GraphCalcs._filter_edges(subgraph, via_attrs)

        correct_edges = df_es_via.index.values
        wrong_edges = set(range(len(subgraph.es))).difference(set(correct_edges))

        subgraph.delete_edges(wrong_edges)

        return subgraph

    @staticmethod
    def _get_subgraph2graph_vsdict(graph, subgraph):
        """Map subgraph vertex indices to original graph indices

        Parameters
        ----------
        graph : igraph.Graph
            Original graph (kept for backward compatibility, not used).
        subgraph : igraph.Graph
            Subgraph built with ``_create_subgraph``, whose vertices carry
            their index in the original graph as ``_orig_id``.

        Returns
        -------
        dict
            Mapping ``{subgraph_index: graph_index}``.
        """
        return dict(enumerate(subgraph.vs["_orig_id"]))

    @staticmethod
    def _get_subgraph2graph_esdict(graph, subgraph):
        """Map subgraph edge indices to original graph indices

        Parameters
        ----------
        graph : igraph.Graph
            Original graph (kept for backward compatibility, not used).
        subgraph : igraph.Graph
            Subgraph built with ``_create_subgraph``, whose edges carry
            their index in the original graph as ``_orig_id``.

        Returns
        -------
        dict
            Mapping ``{subgraph_index: graph_index}``.
        """
        return dict(enumerate(subgraph.es["_orig_id"]))

    @staticmethod
    def _calc_friction(edge_geoms, friction_surf):
        """Compute travel duration along edges using a friction surface

        Parameters
        ----------
        edge_geoms : list
            Edge geometries (LineString) to evaluate.
        friction_surf : object
            Friction surface hazard-like object used for impact calculation,
            with intensity in minutes per meter.

        Returns
        -------
        np.ndarray
            Travel duration (in minutes) per edge geometry.
        """

        # define mapping as impact function.
        impf_fric = ImpactFunc()
        impf_fric.id = 1
        impf_fric.haz_type = ""
        impf_fric.name = "friction surface mapping"
        impf_fric.intensity_unit = "min/m"
        impf_fric.intensity = np.linspace(
            friction_surf.intensity.data.min(),
            friction_surf.intensity.data.max(),
            num=500,
        )
        impf_fric.mdd = np.linspace(
            friction_surf.intensity.data.min(),
            friction_surf.intensity.data.max(),
            num=500,
        )
        impf_fric.paa = np.sort(np.linspace(1, 1, num=500))
        impf_fric.check()
        impf_set = ImpactFuncSet()
        impf_set.append(impf_fric)

        # perform impact calc for mapping.
        exp_links = Exposures(gpd.GeoDataFrame({"geometry": edge_geoms}))
        exp_links.gdf["impf_"] = 1
        # exp_links.gdf["geometry_orig"] = exp_links.gdf.geometry

        # step-by-step to avoid 0 duration sections
        exp_pnt = u_lp.exp_geom_to_pnt(
            exp_links,
            res=100,
            to_meters=True,
            disagg_met=u_lp.DisaggMethod.FIX,
            disagg_val=100,
        )

        impact_pnt = ImpactCalc(exp_pnt, impf_set, friction_surf).impact(save_mat=True)
        if impact_pnt.imp_mat.size < len(exp_pnt.gdf):
            imp_arry = np.array(impact_pnt.imp_mat.todense()).flatten()
            imp_arry[imp_arry == 0] = (
                exp_pnt.gdf.value[imp_arry == 0] * friction_surf.intensity.data.min()
            )
            impact_pnt.imp_mat = scipy.sparse.csr_matrix(imp_arry)

        friction = u_lp.impact_pnt_agg(impact_pnt, exp_pnt.gdf, u_lp.AggMethod.SUM)

        return friction.eai_exp

    def calc_dependencies(
        self,
        source_attrs,
        target_attrs,
        via_attrs,
        link_attrs,
        link_condition,
        dist_thresh,
        dur_thresh,
        k,
        bidir_link,
    ):
        """Create dependency links with the method given by the link condition

        Parameters
        ----------
        source_attrs : dict
            Source vertex filters.
        target_attrs : dict
            Target vertex filters.
        via_attrs : dict
            Via edge filters.
        link_attrs : dict
            Attributes assigned to new dependency edges. The attribute
            ``link_condition`` is set to ``link_condition``, so that links
            made with different methods for the same source and target can be
            told apart. If ``ci_type`` is not specified, it defaults to
            ``"dependency_{source}_{target}"``. The cascade only recognises
            dependency edges under this name: edges created with another
            ``ci_type`` are ignored by it (a warning is logged).
        link_condition : str
            Linking method, exactly one of:

            - ``"distance"``: the ``k`` closest sources in a straight line,
              within ``dist_thresh``; ``via_attrs`` is not used
            - ``"distance_via"``: shortest path along the via edges shorter
              than ``dist_thresh``
            - ``"duration"``: travel duration on the friction surface shorter
              than ``dur_thresh``
            - ``"edgecond"``: an existing edge connects source and target
        dist_thresh : float
            Maximum distance in meters. Straight-line distance for
            ``"distance"``; path length for ``"distance_via"``; straight-line
            pre-selection of candidates for ``"duration"``. Not used for
            ``"edgecond"``.
        dur_thresh : float
            Maximum travel duration in minutes. Only used for ``"duration"``.
        k : int
            Maximum number of sources linked to each target.
        bidir_link : bool
            Whether to add reverse links (target to source) as well. Must be
            ``False`` for dependencies used in the cascade, which are directed
            from source to target.

        Raises
        ------
        NotImplementedError
            If ``link_condition`` is not one of the values above.
        """
        dependency_name = _dependency_name(
            source_attrs[CI_TYPE_COL], target_attrs[CI_TYPE_COL]
        )
        if CI_TYPE_COL not in link_attrs:
            link_attrs[CI_TYPE_COL] = dependency_name
            LOGGER.info(
                "No ci_type specified for links; defaulting to %s",
                link_attrs[CI_TYPE_COL],
            )
        # "new_" + name is used internally for temporary edges during rerouting
        elif link_attrs[CI_TYPE_COL] not in (dependency_name, "new_" + dependency_name):
            LOGGER.warning(
                "Links are named %s instead of %s: they will be ignored in the"
                " cascade (capacity propagation, access checks and rerouting).",
                link_attrs[CI_TYPE_COL],
                dependency_name,
            )
        # tag the links with their method, so that dependencies modelled with
        # several methods (several rows per source-target pair) can be told apart
        link_attrs[LINK_CONDITION_COL] = link_condition
        if link_condition == LINK_DISTANCE:
            self.link_vertices_closest_k(
                source_attrs=source_attrs,
                target_attrs=target_attrs,
                dist_thresh=dist_thresh,
                k=k,
                link_attrs=link_attrs,
                bidir=bidir_link,
            )
        elif link_condition == LINK_DISTANCE_VIA:
            self.link_vertices_shortest_paths(
                source_attrs=source_attrs,
                target_attrs=target_attrs,
                via_attrs=via_attrs,
                link_attrs=link_attrs,
                dist_thresh=dist_thresh,
                k=k,
                bidir=bidir_link,
            )
        elif link_condition == LINK_DURATION:
            self.link_vertices_friction_surf(
                source_attrs=source_attrs,
                target_attrs=target_attrs,
                link_attrs=link_attrs,
                dist_thresh=dist_thresh,
                dur_thresh=dur_thresh,
                k=k,
                bidir=bidir_link,
            )
        elif link_condition == LINK_EDGECOND:
            self.link_vertices_edgecond(
                target_attrs=target_attrs,
                edge_attrs=source_attrs,
                link_attrs=link_attrs,
                k=k,
                bidir=bidir_link,
            )
        else:
            raise NotImplementedError

    # =============================================================================
    # Propagation functions
    # =============================================================================

    def _propagate_check_fail(self, source, target, type_I, thresh_func):
        """Propagate functional failures for a source-target dependency

        Each target receives the capacity of its functional sources along the
        dependency edges ``dependency_{source}_{target}`` (one hop, directed
        from source to target). Targets receiving less than ``thresh_func``
        fail (functional dependencies) or lose their supply (enduser
        dependencies). Other edges between source and target nodes, e.g.
        physical links, are ignored, so the result does not depend on the
        direction in which such edges are stored. A source linked to a target
        by several dependency edges (several link conditions for the same
        dependency) counts once.

        Parameters
        ----------
        source : str
            Source infrastructure type.
        target : str
            Target infrastructure type.
        type_I : str
            Type of dependency (enduser vs functional).
        thresh_func : float
            Supply threshold: minimum supply a target must receive, i.e. the
            sum of ``func_tot * capacity`` over the sources linked to it.

        Notes
        -----
        Updates ``func_tot`` or ``actual_supply`` on target nodes in-place.
        The dependency edges must have been created beforehand (see
        ``calc_dependencies``); targets without a dependency edge receive
        no capacity.
        """
        dependency_name = _dependency_name(source, target)
        ci_types = np.array(self.graph.vs[CI_TYPE_COL])
        target_graph_ids = np.where(ci_types == target)[0].tolist()

        # capacity provided by each vertex: func_tot * capacity
        func_capa = np.array(
            self.graph.vs[TOTAL_FUNC_STATE_COL], dtype=float
        ) * np.array(self.graph.vs[f"capacity_{source}_{target}"], dtype=float)

        # dependency edges directed from a source to a target vertex
        dep_edges = self.graph.es.select(ci_type=dependency_name)
        edge_sources = np.array([edge.source for edge in dep_edges], dtype=int)
        edge_targets = np.array([edge.target for edge in dep_edges], dtype=int)
        valid = (ci_types[edge_sources] == source) & (ci_types[edge_targets] == target)
        edge_sources, edge_targets = edge_sources[valid], edge_targets[valid]
        if len(edge_sources) > 0:
            # a source linked to the same target by several methods (several
            # dependency rows) counts once
            pairs = np.unique(np.stack([edge_sources, edge_targets], axis=1), axis=0)
            edge_sources, edge_targets = pairs[:, 0], pairs[:, 1]
        else:
            LOGGER.warning(
                "No %s edges found: no capacity is propagated from %s to %s. "
                "Make sure dependency edges have been created beforehand.",
                dependency_name,
                source,
                target,
            )

        # sum, per vertex, the capacity received along its dependency edges
        capa_rec = np.bincount(
            edge_targets, weights=func_capa[edge_sources], minlength=self.graph.vcount()
        )
        target_capa_suff = (capa_rec[target_graph_ids] >= thresh_func).astype(int)

        # Batch update graph attributes using vectorized operations
        supply_attr = f"actual_supply_{source}_{target}"
        access_attr = f"access_state_{source}_{target}"

        if type_I == ENDUSER_TYPE:
            # Read previous supply in batch
            prev_supply = np.array(
                self.graph.vs[target_graph_ids][supply_attr], dtype=float
            )

            # Write new supply in batch
            self.graph.vs[target_graph_ids][supply_attr] = target_capa_suff.tolist()

            # Determine access states vectorized:
            # - sufficient capacity now -> 'access undisrupted'
            # - insufficient now, but had supply before -> 'access disrupted'
            # - insufficient now, never had supply -> 'no base access'
            access_states = np.where(
                target_capa_suff >= 1,
                ACCESS_UNDISRUPTED,
                np.where(prev_supply >= thresh_func, ACCESS_DISRUPTED, ACCESS_NO_BASE),
            )
            self.graph.vs[target_graph_ids][access_attr] = access_states.tolist()
        else:
            # For functional dependencies: func_tot = min(capa_suff, orig_func)
            orig_func = np.array(
                self.graph.vs[target_graph_ids][TOTAL_FUNC_STATE_COL], dtype=float
            )
            new_func = np.minimum(target_capa_suff, orig_func)
            self.graph.vs[target_graph_ids][TOTAL_FUNC_STATE_COL] = new_func.tolist()

    def funcstates_sum(self):
        """Sum functional states across vertices and edges

        Dependency edges (``ci_type`` ``dependency_*``) are left out: they are
        logical links without a functional state. Missing states of other
        components (see ``check_funcstates``) are ignored, so that the sums
        used to detect the end of the cascade are always finite.

        Returns
        -------
        tuple
            ``(sum_vertices, sum_edges)`` of ``func_tot``.
        """
        func_es = self._func_tot(self.graph.es)[self._non_dependency_edges()]
        return (
            float(np.nansum(self._func_tot(self.graph.vs))),
            float(np.nansum(func_es)),
        )

    @staticmethod
    def _func_tot(seq):
        """``func_tot`` of a vertex or edge sequence as floats (NaN if missing)"""
        if "func_tot" not in seq.attributes():
            return np.full(len(seq), np.nan)
        return np.array(seq["func_tot"], dtype=float)

    def _non_dependency_edges(self):
        """Boolean mask of the edges that are not dependency edges"""
        if self.graph.ecount() == 0:
            return np.zeros(0, dtype=bool)
        ci_types = np.array(self.graph.es["ci_type"], dtype=str)
        return ~np.char.startswith(ci_types, "dependency_")

    def check_funcstates(self):
        """Warn about nodes and edges without a functional state

        Dependency edges are not checked (they have no state). Components
        without ``func_tot`` (missing or NaN) are ignored when the end of the
        cascade is detected, and never fail; this happens e.g. for links
        added after ``NetworkCalcs.initialize_base_state`` by user code that
        does not go through ``GraphCalcs``.

        Returns
        -------
        tuple
            ``(n_nodes, n_edges)`` without a functional state.
        """
        n_vs = int(np.isnan(self._func_tot(self.graph.vs)).sum())
        func_es = self._func_tot(self.graph.es)[self._non_dependency_edges()]
        n_es = int(np.isnan(func_es).sum())
        if n_vs or n_es:
            LOGGER.warning(
                "%i nodes and %i edges (dependency edges not counted) have no "
                "functional state (func_tot): they are ignored by the cascade. "
                "Call initialize_base_state after adding all physical links or"
                "add func_tot to new links manually.",
                n_vs,
                n_es,
            )
        return n_vs, n_es

    def update_internal_dependencies(self, p_source, p_sink, source_var, demand_var):
        """Update internal dependencies for networked CI types

        - Roads: the end nodes of a failed road edge fail.
        - Power: if the graph contains ``p_source`` and ``p_sink`` vertices,
          the capacity of the power line nodes is the supply / demand ratio of
          their power cluster (see ``powercap_from_clusters``).

        Parameters
        ----------
        p_source : str
            Power source type (e.g., ``"power_plant"``).
        p_sink : str
            Power sink type (e.g., ``"power_line"``).
        source_var : str
            Attribute name for source generation.
        demand_var : str
            Attribute name for demand consumption.
        """

        # specifically for roads: if edge is dysfunctional, render its target vertex dysfunctional
        if {"road"}.issubset(set(self.graph.vs[CI_TYPE_COL])):
            LOGGER.info("Updating roads")
            sources_targets_dys = [
                [edge.source, edge.target]
                for edge in self.graph.es.select(ci_type="road").select(func_tot_eq=0)
            ]
            sources_targets_dys = (
                np.array(sources_targets_dys).flatten().tolist()
            )  # flatten array
            self.graph.vs.select(sources_targets_dys).select(ci_type="road")[
                TOTAL_FUNC_STATE_COL
            ] = 0

        # specifically for power lines: supply / demand ratio of power clusters
        if {p_source, p_sink}.issubset(set(self.graph.vs["ci_type"])):
            LOGGER.info("Updating power clusters")
            self.powercap_from_clusters(
                p_source=p_source,
                p_sink=p_sink,
                demand_ci=DEF_END_USER,
                source_var=source_var,
                demand_var=demand_var,
            )

        if self.auto_sync:
            self.sync()

    def powercap_from_clusters(
        self,
        p_source="power_plant",
        p_sink="power_line",
        demand_ci=DEF_END_USER,
        source_var="el_generation",
        demand_var="el_consumption",
    ):
        """Set the capacity of power line nodes from their power cluster

        A power cluster is a connected part of the power network: ``p_sink``
        and ``p_source`` vertices joined by functional ``p_sink`` edges (power
        lines, including the links of the plants), edge directions ignored.
        For each cluster:

        - supply: sum of ``source_var * func_tot`` of its ``p_source`` vertices;
        - demand: sum of ``demand_var`` of the ``demand_ci`` vertices linked to
          its line nodes by ``dependency_{p_sink}_{demand_ci}`` edges (a
          vertex linked to several line nodes counts with an equal share at
          each);
        - ratio: ``min(1, supply / demand)``, 1 if the demand is 0.

        The ratio is written to every ``capacity_{p_sink}_*`` attribute of the
        cluster's line nodes, so that all dependants of power (end users and
        facilities) receive ``func_tot * ratio`` from their line node in
        ``_propagate_check_fail``.

        A failed line node does not split its cluster (only failed edges,
        ``func_tot < 1``, do); it delivers nothing itself since its ``func_tot``
        is 0. The clusters are found on the power network only: dependants linked
        to several clusters do not merge them.

        Parameters
        ----------
        p_source : str, optional
            Type of the power sources. Default is ``"power_plant"``.
        p_sink : str, optional
            Type of the power line nodes and edges. Default is ``"power_line"``.
        demand_ci : str, optional
            Type of the consumers. Default is ``DEF_END_USER`` (``"people"``).
        source_var : str, optional
            Vertex attribute with the generation of the sources. Default is
            ``"el_generation"``.
        demand_var : str, optional
            Vertex attribute with the demand of the consumers. Default is
            ``"el_consumption"``.

        Raises
        ------
        ValueError
            If ``source_var`` or ``demand_var`` is missing, or missing (NaN)
            for a source or for a consumer linked to the power network.
        """
        n_vs = self.graph.vcount()
        ci_types = np.array(self.graph.vs["ci_type"])
        is_power = np.isin(ci_types, [p_source, p_sink])
        sources = np.where(ci_types == p_source)[0]
        sinks = np.where(ci_types == p_sink)[0]

        for var, ci_type in ((source_var, p_source), (demand_var, demand_ci)):
            if var not in self.graph.vs.attributes():
                raise ValueError(
                    f"Power clusters need the node column '{var}' ({ci_type})."
                )

        # edges of the power network that work
        if self.graph.ecount() > 0:
            edge_list = np.array(self.graph.get_edgelist(), dtype=int)
            edge_src, edge_tgt = edge_list[:, 0], edge_list[:, 1]
            edge_types = np.array(self.graph.es["ci_type"], dtype=str)
        else:
            edge_src = edge_tgt = np.zeros(0, dtype=int)
            edge_types = np.zeros(0, dtype=str)
        # functional states are 0 or 1; an edge works only with func_tot 1, as
        # for the via edges and sources in the access checks. NaN: not failed
        # (reported by check_funcstates)
        failed = self._func_tot(self.graph.es) < 1
        keep = (
            (edge_types == p_sink) & ~failed & is_power[edge_src] & is_power[edge_tgt]
        )
        adjacency = scipy.sparse.coo_matrix(
            (np.ones(keep.sum()), (edge_src[keep], edge_tgt[keep])),
            shape=(n_vs, n_vs),
        )
        _, cluster = connected_components(adjacency, directed=False)

        # supply per cluster
        generation = np.array(self.graph.vs[sources.tolist()][source_var], dtype=float)
        if np.isnan(generation).any():
            raise ValueError(
                f"'{source_var}' is missing for {np.isnan(generation).sum()} "
                f"{p_source} nodes."
            )
        supply = np.bincount(
            cluster[sources],
            weights=generation * self._func_tot(self.graph.vs)[sources],
            minlength=n_vs,
        )

        # demand per cluster, through the dependency edges of the consumers
        dep = (
            (edge_types == _dependency_name(p_sink, demand_ci))
            & (ci_types[edge_src] == p_sink)
            & (ci_types[edge_tgt] == demand_ci)
        )
        dep_src, dep_tgt = edge_src[dep], edge_tgt[dep]
        consumption = np.array(self.graph.vs[demand_var], dtype=float)[dep_tgt]
        if np.isnan(consumption).any():
            n_missing = len(np.unique(dep_tgt[np.isnan(consumption)]))
            raise ValueError(
                f"'{demand_var}' is missing for {n_missing} {demand_ci} nodes "
                "linked to the power network."
            )
        n_links = np.bincount(dep_tgt, minlength=n_vs)[dep_tgt]
        demand = np.bincount(
            cluster[dep_src], weights=consumption / n_links, minlength=n_vs
        )

        with np.errstate(divide="ignore", invalid="ignore"):
            ratio = np.where(demand > 0, np.minimum(1, supply / demand), 1.0)

        capacity_vars = [
            var
            for var in self.graph.vs.attributes()
            if var.startswith(f"capacity_{p_sink}_")
        ]
        if not capacity_vars:
            LOGGER.debug("No capacity_%s_* attribute: nothing to update.", p_sink)
        for var in capacity_vars:
            self.graph.vs[sinks.tolist()][var] = ratio[cluster[sinks]].tolist()

    def update_functional_dependencies(self, df_dependencies):
        """Update functional CI-to-CI dependencies

        Parameters
        ----------
        df_dependencies : pd.DataFrame
            Dependency table. Only rows with ``type_I == 'functional'`` are used.
            Several rows for the same source and target (several link
            conditions) are handled together: the target receives the capacity
            of all its linked sources, each counted once.
        """

        for rows in _dependency_groups(df_dependencies, FUNCTIONAL_TYPE):
            row = rows[0]
            if any(
                r.get(LINK_CONDITION_COL) in LINK_CONDITIONS_RECHECKED for r in rows
            ):
                # TODO: Implement
                LOGGER.warning(
                    "Paths of functional dependencies are not checked again after "
                    "a disruption (%s -> %s): only the state of the sources counts.",
                    row.source,
                    row.target,
                )

            # one propagation per pair, over the links of all its rows
            self._propagate_check_fail(
                row.source, row.target, row.type_I, row.thresh_func
            )

        if self.auto_sync:
            self.sync()

    def update_enduser_dependencies(
        self,
        df_dependencies,
        friction_surf,
        recheck_paths=True,
        rerouting=True,
    ):
        """Update end-user dependencies for the cascade

        Each source-target pair is handled once, with all its rows:

        - Pairs with a ``"distance_via"`` row, or a row that can be rerouted
          (``reroute`` column ``True``, the default, and ``rerouting=True``),
          e.g. healthcare reached along roads: with ``recheck_paths=True``,
          the access is checked again (``_check_access``): paths along
          functional ``via_link`` edges, and end users who lost their source
          or their path are linked to another functional source they can
          reach.
        - Other pairs, e.g. power supply (``reroute=False``), and all pairs
          with ``recheck_paths=False``: the dependency links created by
          ``setup_dependencies`` are kept. Each end user receives
          ``func_tot * capacity`` from its linked sources and is supplied if
          this reaches ``thresh_func`` (``_propagate_check_fail``). To keep
          access as long as one of several sources works, link the end users
          to several sources (``n_links > 1``).

        Parameters
        ----------
        df_dependencies : pd.DataFrame
            Dependency table. Only rows with ``type_I == 'enduser'`` are used.
        friction_surf : object or None
            Friction surface used for routing when applicable.
        recheck_paths : bool, optional
            If ``True``, the paths of ``"distance_via"`` dependencies are
            checked again along functional via links, and targets of
            dependencies that can be rerouted (see ``rerouting``) are linked
            again to functional sources; the other dependencies keep their
            links and only propagate their sources' capacity. If ``False``,
            all dependencies keep their links and only propagate capacity (no
            path check, no rerouting). Default is
            ``True``.
        rerouting : bool, optional
            Whether targets can switch to another functional source
            (``recheck_paths=True`` only). Applies to the rows
            whose optional ``reroute`` column is ``True`` (the default); rows
            with ``reroute=False`` (e.g. power supply, wired to its line)
            keep their links. ``False`` keeps the links of all rows. Default
            is ``True``.

        Notes
        -----
        Rows with the same source and target (one dependency modelled with
        several link conditions) are handled together: a target has access if
        any of the rows gives it access. A pair is checked by routing if any
        of its rows is ``"distance_via"`` or can be rerouted; otherwise all
        its links are kept and capacity is propagated.

        Targets that are linked again get a supply of 1 or 0 depending on
        whether they reach a functional source; source capacities below 1
        only affect dependencies that keep their links.
        """

        for rows in _dependency_groups(df_dependencies, ENDUSER_TYPE):
            row = rows[0]
            recheck = any(
                r[LINK_CONDITION_COL] in LINK_CONDITIONS_RECHECKED for r in rows
            )
            reroute = rerouting and any(_reroute_row(r) for r in rows)
            if recheck_paths and (recheck or reroute):
                self._check_access(rows, friction_surf, rerouting=rerouting)
            else:
                if recheck:
                    LOGGER.info(
                        "recheck_paths=False: paths from %s to %s "
                        "are not checked again, only the state of the sources.",
                        row.source,
                        row.target,
                    )
                self._propagate_check_fail(
                    row.source, row.target, row.type_I, row.thresh_func
                )

        if self.auto_sync:
            self.sync()

    def _get_former_access_info(self, dependency_name):
        """Retrieve former (pre-cascade) access status for a dependency

        Parameters
        ----------
        dependency_name : str
            Name of dependency edges to check.

        Returns
        -------
        tuple
            ``(es_access_base, ppl_former_access, ppl_former_access_source_failed)``:
            the dependency edges, the targets that had a link, and the targets
            all of whose linked sources have failed.
        """
        es_access_base = self.graph.es.select(ci_type=dependency_name)
        ppl_former_access = [edge.target for edge in es_access_base]
        # a target keeps a working source if any of its sources is functional
        has_functional_source = {}
        for edge in es_access_base:
            functional = self.graph.vs[edge.source][TOTAL_FUNC_STATE_COL] >= 1
            has_functional_source[edge.target] = (
                has_functional_source.get(edge.target, False) or functional
            )
        ppl_former_access_source_failed = [
            target
            for target, functional in has_functional_source.items()
            if not functional
        ]
        return es_access_base, ppl_former_access, ppl_former_access_source_failed

    @staticmethod
    def _edge_link_condition(edge):
        """``link_condition`` of a dependency edge, or ``None`` if untagged"""
        value = edge.attributes().get(LINK_CONDITION_COL)
        if value is None or (isinstance(value, float) and np.isnan(value)):
            return None
        return value

    def _row_dependency_edges(self, row, dependency_name):
        """Dependency edges created by one row of the dependency table

        Edges are matched by their ``link_condition`` tag. Untagged edges
        (e.g. from a network saved before links were tagged) are attributed to
        the row as well; ``_check_access`` makes sure this only happens when
        the pair has a single row.

        Parameters
        ----------
        row : pd.Series
            Dependency row.
        dependency_name : str
            Name of the dependency edges of the row's source-target pair.

        Returns
        -------
        list of igraph.Edge
        """
        condition = row[LINK_CONDITION_COL]
        return [
            edge
            for edge in self.graph.es.select(ci_type=dependency_name)
            if self._edge_link_condition(edge) in (condition, None)
        ]

    def _recompute_dependencies_with_rerouting(self, row, dependency_name):
        """Recompute dependencies with rerouting allowed

        Parameters
        ----------
        row : pd.Series
            Dependency configuration row.
        dependency_name : str
            Name of dependency edges.

        Returns
        -------
        tuple
            ``(ppl_new_access, ppl_access_all_via)``: endusers with access after
            rerouting, and endusers that would have access if all via links
            were functional.
        """
        # Delete the row's existing links to recompute them from scratch (the
        # links of other rows of the same pair are kept)
        self.graph.delete_edges(
            [edge.index for edge in self._row_dependency_edges(row, dependency_name)]
        )

        recheck = row[LINK_CONDITION_COL] in LINK_CONDITIONS_RECHECKED
        dist_thresh, dur_thresh = _link_thresholds(row)
        self.calc_dependencies(
            source_attrs={CI_TYPE_COL: row["source"], TOTAL_FUNC_STATE_COL: 1},
            target_attrs=_target_attrs(row),
            # paths may only use functional via edges (only used by
            # "distance_via", the other link conditions ignore via_attrs)
            via_attrs={CI_TYPE_COL: row["via_link"], TOTAL_FUNC_STATE_COL: 1},
            link_attrs={CI_TYPE_COL: dependency_name},
            link_condition=row["link_condition"],
            dist_thresh=dist_thresh,
            dur_thresh=dur_thresh,
            k=row["n_links"],
            bidir_link=False,  # dependencies are directed
        )

        # Targets linked to a functional source by this row
        ppl_new_access = [
            edge.target for edge in self._row_dependency_edges(row, dependency_name)
        ]

        if not recheck:
            # no via network: nothing more to reach if via links were functional
            return ppl_new_access, ppl_new_access

        # Targets that could have access if all via links were functional:
        # same links, without requiring functional via edges
        self.calc_dependencies(
            source_attrs={CI_TYPE_COL: row["source"], TOTAL_FUNC_STATE_COL: 1},
            target_attrs=_target_attrs(row),
            via_attrs={CI_TYPE_COL: row["via_link"]},  # No func_tot requirement
            link_attrs={CI_TYPE_COL: "new_" + dependency_name},
            link_condition=row["link_condition"],
            dist_thresh=dist_thresh,
            dur_thresh=dur_thresh,
            k=row["n_links"],
            bidir_link=False,  # dependencies are directed
        )

        # People having access regardless of the state of the via link
        ppl_access_all_via = [
            edge.target
            for edge in self.graph.es.select(ci_type="new_" + dependency_name)
        ]
        # Delete temporary edges
        self.graph.delete_edges(ci_type="new_" + dependency_name)

        return ppl_new_access, ppl_access_all_via

    def _validate_dependency_paths(self, edge_pairs, row, subgraph):
        """Validate which dependency edges still have valid paths

        Parameters
        ----------
        edge_pairs : list of tuple
            ``(source, target)`` vertex index pairs to validate.
        row : pd.Series
            Dependency configuration row.
        subgraph : igraph.Graph
            Subgraph containing only source, target, and via vertices.

        Returns
        -------
        list of tuple
            ``(source, target)`` pairs that still have valid paths.
        """
        # map graph vertex ids to subgraph vertex ids for quick lookup
        # Map from original graph ids to subgraph ids
        subgraph_graph_vsdict = self._get_subgraph2graph_vsdict(self.graph, subgraph)
        graph_subgraph_vsdict = {
            int(v): int(k) for k, v in subgraph_graph_vsdict.items()
        }

        pairs_to_keep = []
        for source, target in edge_pairs:
            source_sub = graph_subgraph_vsdict.get(source)
            target_sub = graph_subgraph_vsdict.get(target)

            if source_sub is not None and target_sub is not None:
                try:
                    dist = subgraph.distances(
                        source=source_sub,
                        target=target_sub,
                        weights="distance",
                        mode="all",  # Treat as undirected for connectivity check
                    )
                    # If path exists and is within threshold, keep the edge
                    if dist[0][0] < row[LINK_THRESH_COL]:
                        pairs_to_keep.append((source, target))
                except (IndexError, ValueError):
                    # No path exists, edge should be removed
                    pass

        return pairs_to_keep

    def _validate_dependencies_without_rerouting(
        self, row, dependency_name, es_access_base
    ):
        """Validate dependencies without rerouting

        Parameters
        ----------
        row : pd.Series
            Dependency configuration row.
        dependency_name : str
            Name of dependency edges.
        es_access_base : list
            Dependency edges before the disruption.

        Returns
        -------
        tuple
            ``(ppl_new_access, ppl_access_all_via)``: endusers that keep their
            access, and endusers that would have access if all via links were
            functional.
        """

        # Extract all data from edge objects BEFORE any deletions,
        # because igraph invalidates all edge objects when edges are deleted.
        # Edges of functional sources (as (source, target, edge index)) and
        # edges of failed sources
        func_source_edges = []
        failed_edge_indices = []
        for edge in es_access_base:
            if self.graph.vs[edge.source][TOTAL_FUNC_STATE_COL] >= 1:
                func_source_edges.append((edge.source, edge.target, edge.index))
            else:
                failed_edge_indices.append(edge.index)

        # People having access regardless of the state of the via link
        ppl_access_all_via = [tgt for _, tgt, _ in func_source_edges]

        # Dependency edges from failed sources can't provide access
        edges_to_remove = list(failed_edge_indices)

        # Keep the edges whose source is functional and whose path along
        # functional via edges still exists
        recheck = row[LINK_CONDITION_COL] in LINK_CONDITIONS_RECHECKED
        if recheck and len(func_source_edges) > 0:
            subgraph = self._create_subgraph(
                source_attrs={CI_TYPE_COL: row["source"], TOTAL_FUNC_STATE_COL: 1},
                target_attrs=_target_attrs(row),
                via_attrs={CI_TYPE_COL: row["via_link"], TOTAL_FUNC_STATE_COL: 1},
            )
            pairs_to_keep = set(
                self._validate_dependency_paths(
                    [(src, tgt) for src, tgt, _ in func_source_edges], row, subgraph
                )
            )
            # remove by edge index: another row of the same pair may link the
            # same source and target with another edge, which must be kept
            edges_to_remove += [
                eid
                for src, tgt, eid in func_source_edges
                if (src, tgt) not in pairs_to_keep
            ]

        # delete all at once, as deleting edges changes the edge indices
        if edges_to_remove:
            self.graph.delete_edges(edges_to_remove)

        # Get updated list of access edges after validation
        ppl_new_access = [
            edge.target for edge in self._row_dependency_edges(row, dependency_name)
        ]

        return ppl_new_access, ppl_access_all_via

    def _mark_access_states_and_supply(
        self,
        row,
        ppl_former_access,
        ppl_former_access_source_failed,
        ppl_access_all_via,
        ppl_new_access,
    ):
        """Mark access states and supply for enduser nodes

        Parameters
        ----------
        row : pd.Series
            Dependency configuration row.
        ppl_former_access : list
            Enduser who had former access.
        ppl_former_access_source_failed : list
            Enduser whose former source failed.
        ppl_access_all_via : list
            Enduser who could have access if via links were functional.
        ppl_new_access : list
            Enduser who have current access.
        """
        # Convert to sets for O(1) membership checking
        ppl_former_access_source_failed_set = set(ppl_former_access_source_failed)
        ppl_new_access_set = set(ppl_new_access)

        # If init source was failed but ppl still have access, then they have access to a new source
        ppl_access_new_source = [
            ppl_node
            for ppl_node in ppl_new_access
            if ppl_node in ppl_former_access_source_failed_set
        ]
        if ppl_access_new_source:
            self.graph.vs[ppl_access_new_source][
                f"access_state_{row.source}_{row.target}"
            ] = ACCESS_NEW_SOURCE

        # If people have access only when no functional via is required, then access is disrupted via
        ppl_access_broken_via = [
            ppl_node
            for ppl_node in ppl_access_all_via
            if ppl_node not in ppl_new_access_set
        ]
        if ppl_access_broken_via:
            self.graph.vs[ppl_access_broken_via][
                f"access_state_{row.source}_{row.target}"
            ] = ACCESS_DISRUPTED_VIA

        # If endusers do not have access due to via constraints, then the access is disrupted at source
        ppl_access_broken_via_set = set(ppl_access_broken_via)
        ppl_no_reaccess = [
            ppl_node
            for ppl_node in ppl_former_access
            if (
                ppl_node not in ppl_new_access_set
                and ppl_node not in ppl_access_broken_via_set
            )
        ]
        if ppl_no_reaccess:
            self.graph.vs[ppl_no_reaccess][
                f"access_state_{row.source}_{row.target}"
            ] = ACCESS_DISRUPTED_SOURCE

        # Remaining accesses are undisrupted
        ppl_access_undisrupted = [
            ppl_node
            for ppl_node in ppl_new_access
            if ppl_node not in ppl_former_access_source_failed_set
        ]
        if ppl_access_undisrupted:
            self.graph.vs[ppl_access_undisrupted][
                f"access_state_{row.source}_{row.target}"
            ] = ACCESS_UNDISRUPTED

        # Add boolean array of actual supply
        # Endusers with access get supply=1 (includes undisrupted, all_via, and new_source)
        # Use set to avoid duplicates
        ppl_with_supply = list(
            set(ppl_access_undisrupted + ppl_access_all_via + ppl_access_new_source)
        )
        if ppl_with_supply:
            self.graph.vs[ppl_with_supply][
                f"actual_supply_{row.source}_{row.target}"
            ] = 1

        ppl_without_supply = ppl_no_reaccess + ppl_access_broken_via
        if ppl_without_supply:
            self.graph.vs[ppl_without_supply][
                f"actual_supply_{row.source}_{row.target}"
            ] = 0

        if self.auto_sync:
            self.sync()

    def _check_access(self, rows, friction_surf, rerouting=True):
        """Check and update access states for end-user dependencies

        Used for dependencies whose ``link_condition`` is in
        ``LINK_CONDITIONS_RECHECKED`` (``"distance_via"``), and for
        dependencies whose targets can switch to another source
        (``rerouting``). For ``"distance_via"``, the path from each target to
        its source along functional ``via_link`` edges is checked again. Rows
        that can be rerouted (``rerouting`` and their ``reroute`` column) are
        linked again to functional sources; the other rows keep the links to
        functional sources.

        Several rows for the same source and target (one dependency modelled
        with several link conditions) are checked together: each row updates
        its own links, and a target has access if any row gives it access.

        Parameters
        ----------
        rows : pd.Series or list of pd.Series
            Dependency row, or all rows of one source-target pair.
        friction_surf : object or None
            Friction surface for duration-based routing. Currently not used.
        rerouting : bool, optional
            Whether to allow rerouting to alternative sources, for the rows
            whose ``reroute`` column is not ``False``. Default is ``True``.

        Raises
        ------
        ValueError
            If a pair has several rows but some of its dependency links have
            no ``link_condition`` tag (links created before links were tagged:
            run ``setup_dependencies`` again).
        """
        if isinstance(rows, pd.Series):
            rows = [rows]
        row = rows[0]
        dependency_name = _dependency_name(row.source, row.target)

        if len(rows) > 1 and any(
            self._edge_link_condition(edge) is None
            for edge in self.graph.es.select(ci_type=dependency_name)
        ):
            raise ValueError(
                f"Some {dependency_name} links have no '{LINK_CONDITION_COL}' "
                "attribute, so they cannot be assigned to one of the dependency "
                "rows of this pair. Create the dependency links again "
                "(setup_dependencies)."
            )

        # Former access, over the links of all rows of the pair
        __, ppl_former_access, ppl_former_access_source_failed = (
            self._get_former_access_info(dependency_name)
        )

        # Each row updates its own links
        ppl_access_all_via = []
        for row_i in rows:
            if rerouting and _reroute_row(row_i):
                __, row_all_via = self._recompute_dependencies_with_rerouting(
                    row_i, dependency_name
                )
            else:
                __, row_all_via = self._validate_dependencies_without_rerouting(
                    row_i,
                    dependency_name,
                    self._row_dependency_edges(row_i, dependency_name),
                )
            ppl_access_all_via += row_all_via

        # A target has access if any row links it to a functional source
        ppl_new_access = [
            edge.target for edge in self.graph.es.select(ci_type=dependency_name)
        ]

        self._mark_access_states_and_supply(
            row,
            ppl_former_access,
            ppl_former_access_source_failed,
            ppl_access_all_via,
            ppl_new_access,
        )

        if self.auto_sync:
            self.sync()

    @DeprecationWarning
    def _recheck_access(
        self,
        source_ci,
        target_ci,
        via_ci,
        friction_surf,
        dist_thresh,
        dur_thresh,
        criterion="distance",
        link_name=None,
        bidir=False,
    ):
        """Recheck access for constrained links (deprecated)

        Parameters
        ----------
        source_ci : str
            Source infrastructure type.
        target_ci : str
            Target infrastructure type.
        via_ci : str
            Via-link infrastructure type.
        friction_surf : object
            Friction surface for duration-based checks.
        dist_thresh : float
            Distance threshold for path validity.
        dur_thresh : float
            Duration threshold for friction surface.
        criterion : str, optional
            Edge weight attribute for path search. Default is ``"distance"``.
        link_name : str, optional
            Edge type name. Default is ``None``.
        bidir : bool, optional
            Whether to add reverse links. Default is ``False``.
        """
        es_check = self.graph.es.select(ci_type=_dependency_name(source_ci, target_ci))

        bools_check = [
            self.graph.vs[edge.source][TOTAL_FUNC_STATE_COL] > 0 for edge in es_check
        ]

        es_check = [
            edge for edge, bool_check in zip(es_check, bools_check) if bool_check
        ]

        if len(es_check) > 0:

            edge_geoms = [edge["geometry"] for edge in es_check]
            v_ids_target = [edge.target for edge in es_check]
            v_ids_source = [edge.source for edge in es_check]
            v_ids_via = [vs.index for vs in self.graph.vs.select(ci_type=f"{via_ci}")]

            # first check friction
            friction = self._calc_friction(edge_geoms, friction_surf)
            bool_keep = friction < dur_thresh

            # then check shortest paths
            v_seq = self.graph.vs(
                list(np.unique([*v_ids_target, *v_ids_source, *v_ids_via]))
            )

            self.graph.vs["_orig_id"] = range(len(self.graph.vs))
            subgraph = self.graph.induced_subgraph(v_seq)
            del self.graph.vs["_orig_id"]
            # subgraph_graph_vsdict = self._get_subgraph2graph_vsdict(v_seq)
            subgraph_graph_vsdict = self._get_subgraph2graph_vsdict(
                self.graph, subgraph
            )

            graph_subgraph_vsdict = {
                int(v): int(k) for k, v in subgraph_graph_vsdict.items()
            }
            subgraph.delete_edges(subgraph.es.select(func_tot_lt=1))
            wrong_edges = set(subgraph.es[CI_TYPE_COL]).difference({via_ci})
            subgraph.delete_edges(subgraph.es.select(ci_type_in=wrong_edges))

            for ix, source, target, bool_f in zip(
                np.arange(len(bool_keep)), v_ids_source, v_ids_target, bool_keep
            ):
                if not bool_f:
                    dist = subgraph.distances(
                        source=graph_subgraph_vsdict[source],
                        target=graph_subgraph_vsdict[target],
                        weights="distance",
                    )
                    if dist[0][0] < dist_thresh:
                        bool_keep[ix] = True
                        es_check[ix]["distance"] = dist[0][0]
            self.graph.delete_edges(
                [edge.index for edge, bool_f in zip(es_check, bool_keep) if not bool_f]
            )
