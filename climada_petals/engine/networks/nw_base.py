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

Make network base classes and Graph base class (data containers)
"""

import logging
import warnings
import geopandas as gpd
import igraph as ig
import pandas as pd
import copy as cp
from zipfile import ZipFile, ZIP_DEFLATED
import io
from pathlib import Path
from climada.util.coordinates import equal_crs
from climada_petals.engine.networks.nw_plots import (
    access_plot,
    dep_plot,
    enduser_plot,
    infra_plot,
)
from climada_petals.engine.networks.nw_utils import (
    ACCESS_NO_BASE,
    ACCESS_UNDEFINED,
    FUNCSTATE_COLS,
)

LOGGER = logging.getLogger(__name__)

NAME_COL = "name"
VERTEX_ID_COL = "id"
EDGE_FROM_COL = "from_id"
EDGE_TO_COL = "to_id"
DEFAULT_CRS = "EPSG:4326"
INTERNAL_FUNC_STATE_COL = "func_internal"
TOTAL_FUNC_STATE_COL = "func_tot"
DIRECT_IMPACT_STATE_COL = "imp_dir"
CI_TYPE_COL = "ci_type"
DEP_SOURCE_COL = "source"
DEP_TARGET_COL = "target"
TYPE_I_COL = "type_I"
ENDUSER_TYPE = "enduser"

I_GRAPH_SOURCE = "source"
I_GRAPH_TARGET = "target"

ORIG_ID = "_orig_id"

# reserved column names: (gdf, column) -> what happens to an existing column
_RESERVED_COLUMNS = {
    ("nodes", NAME_COL): (
        "igraph uses it for vertex names, so it is dropped when the network is "
        "converted to a graph; rename it (e.g. to 'label') to keep it"
    ),
    ("nodes", ORIG_ID): "used internally by graph calculations, overwritten",
    ("edges", ORIG_ID): "used internally by graph calculations, overwritten",
    ("edges", I_GRAPH_SOURCE): (
        "igraph uses it for the edge's first vertex, so it collides with the "
        "vertex index when the network is rebuilt from a graph"
    ),
    ("edges", I_GRAPH_TARGET): (
        "igraph uses it for the edge's second vertex, so it collides with the "
        "vertex index when the network is rebuilt from a graph"
    ),
}


def _warn_reserved_columns(edges, nodes):
    """Warn about reserved column names in the edges or nodes (see Network)."""
    gdfs = {"edges": edges, "nodes": nodes}
    found = [
        f"'{col}' in {where} ({reason})"
        for (where, col), reason in _RESERVED_COLUMNS.items()
        if col in gdfs[where].columns
    ]
    if found:
        warnings.warn(
            "Reserved column names: " + "; ".join(found) + ".",
            UserWarning,
            stacklevel=3,
        )


def _set_missing_crs(gdf, crs):
    """Set ``crs`` on an empty GeoDataFrame without CRS (copy)."""
    if gdf.crs is not None:
        return gdf
    try:
        return gdf.set_crs(crs)
    except (AttributeError, ValueError):
        # empty frame without a geometry column: nothing to set the CRS on
        return gdf


class Network:
    """Class to store infrastructure and population networks

    A network holds point features (nodes, e.g. facilities or population
    centroids) and line features (edges, e.g. roads or power lines) as two
    GeoDataFrames. Each component should be identified with a ``ci_type`` column.

    Attributes
    ----------
    edges : gpd.GeoDataFrame
        Network edges with 'from_id', 'to_id', 'id', and 'geometry' columns.
    nodes : gpd.GeoDataFrame
        Network nodes with 'id' and 'geometry' columns.
    crs : pyproj.CRS
        Coordinate reference system of the nodes and edges.

    Notes
    -----
    Input data requirements:

    The graph calculations (``NetworkCalcs``,
    ``GraphCalcs``) expect:

    - nodes and edges: a ``geometry`` and a CRS, and a ``ci_type`` on every
      component (used for all selections, see below);
    - nodes: Point geometries, and ``id`` equal to the row position
      (0 to n-1);
    - edges: LineString geometries, ``from_id`` and ``to_id`` holding the
      ``id`` of the end nodes (so every edge end is a node), and
      ``distance``, the length in metres, used as routing weight.

    ``__init__`` only checks the CRS and adds ``id`` columns where they are
    missing: raw line data without topology can be loaded, but must be
    preprocessed before any graph calculation. For line data,
    ``nw_preps.simplified_network`` builds the nodes, ids, topology and
    distances from raw lines (MultiLineStrings included); simplify each
    infrastructure type separately and combine them with ``from_networks``,
    which renumbers the ids. For edges that already have a topology,
    ``nw_preps.reset_ids`` and ``nw_preps.add_distances`` set the ids and
    distances. Point data (e.g. facilities, population) need no
    preprocessing beyond Point geometries and ``ci_type``; represent
    polygons by a point, e.g. ``geometry.representative_point()``. For
    end users, the population used in the statistics and plots is read from
    the column ``counts`` by default (``nw_utils.POP_COL``).

    The following column names are reserved and should not be used for own
    data:

    - ``name`` in ``nodes``: igraph uses it as vertex name. An existing
      column is dropped when the network is converted to a graph, and
      replaced by the vertex ids when the network is rebuilt from the graph.
      Use another column name (e.g. ``label``) to keep facility names.
    - ``_orig_id`` in ``nodes`` and ``edges``: used internally in graph
      calculations (see ``GraphCalcs``). An existing column is overwritten
      and deleted.
    - ``source`` and ``target`` in ``edges``: igraph uses them for the
      vertex indices of an edge. Existing columns collide with these when
      the network is rebuilt from the graph.

    A ``UserWarning`` is issued when a network is created with any of these
    columns.

    The following columns are created or overwritten by the module. They can
    be read, but own values are not preserved:

    - ``id`` (``nodes`` and ``edges``), ``from_id`` and ``to_id`` (``edges``):
      node ids are set to the vertex index whenever the network is rebuilt
      from the graph.
    - ``ci_type``: type of each component, used for all selections.
      Dependency links get the type ``dependency_{source}_{target}``. The
      module relies on this name and reserves the prefix ``dependency_``:
      dependency links under another name are ignored by the cascade and
      treated like physical edges (e.g. reported without a functional
      state), and other edges named ``dependency_*`` are treated as
      dependency links.
    - ``geometry``: set on every link created by the module.
    - ``distance`` (``edges``): length in meters, used as routing weight. It
      is computed for new links only if absent, so an existing column must
      be in meters as well.
    - ``added`` (``edges``): True on the edges added by the module (cluster
      links, physical links, dependency edges), missing on the input edges.
      Added edges are not counted as infrastructure in the statistics.
    - ``func_internal``, ``func_tot``, ``imp_dir``: functional states and
      direct impacts, set by ``initialize_funcstates`` and updated by the
      impact calculation and the cascade.
    - ``capacity_{source}_{target}`` (``nodes``): set by
      ``initialize_capacity``.
    - ``access_state_{source}_{target}``, ``actual_supply_{source}_{target}``
      (``nodes``): set by ``initialize_supply`` and updated by the cascade.
    - ``link_condition`` (``edges``): method that created a dependency link
      (``"distance"``, ``"distance_via"``, ``"duration"`` or ``"edgecond"``),
      set by ``GraphCalcs.calc_dependencies``; empty for other edges.
    """

    # map methods
    plot_infra = infra_plot
    plot_enduser = enduser_plot
    plot_dep = dep_plot
    plot_access = access_plot

    def __init__(self, edges=None, nodes=None):
        """Initialize a network object from edges and nodes GeoDataFrames

        Creates a Network instance with optional edges (line features) and nodes (point features).
        If empty GeoDataFrames are provided, default structures with required columns are created.
        The method automatically adds 'id' columns if they don't exist.
        The input GeoDataFrames are not modified. An empty GeoDataFrame
        without CRS gets the CRS of the other one (EPSG:4326 if neither has
        one). A ``UserWarning`` is issued for reserved column names (see the
        class notes).

        Parameters
        ----------
        edges : gpd.GeoDataFrame, optional
            GeoDataFrame containing network edges (e.g., roads, power lines).
            Must have columns 'from_id', 'to_id', and 'geometry', and a CRS
            unless it is empty.
            Defaults to an empty GeoDataFrame with EPSG:4326 CRS or the CRS of the other GeoDataFrame.
        nodes : gpd.GeoDataFrame, optional
            GeoDataFrame containing network nodes (e.g., infrastructure facilities, people).
            Must have columns 'id' and 'geometry', and a CRS unless it is
            empty.
            Defaults to an empty GeoDataFrame with EPSG:4326 CRS or the CRS of the other GeoDataFrame.

        Raises
        ------
        ValueError
            If edges or nodes are not empty and have no CRS (the units of the
            coordinates, and so all distances, would be unknown), or if edges
            and nodes have different coordinate reference systems.

        Examples
        --------
        >>> # Create empty network
        >>> network = Network()

        >>> # Create network with data
        >>> edges_gdf = gpd.GeoDataFrame(...)
        >>> nodes_gdf = gpd.GeoDataFrame(...)
        >>> network = Network(edges=edges_gdf, nodes=nodes_gdf)
        """
        for label, gdf in (("edges", edges), ("nodes", nodes)):
            if gdf is not None and not gdf.empty and gdf.crs is None:
                raise ValueError(
                    f"{label} have no CRS. Set it explicitly, e.g. "
                    "gdf.set_crs('EPSG:4326')."
                )

        crss = [g.crs for g in (edges, nodes) if g is not None and g.crs is not None]
        if len(crss) == 2 and not equal_crs(*crss):
            raise ValueError(
                f"Edges and nodes must have the same CRS, got {crss[0]} and {crss[1]}"
            )

        crs = crss[0] if crss else DEFAULT_CRS
        if edges is None:
            edges = gpd.GeoDataFrame(
                columns=[EDGE_FROM_COL, EDGE_TO_COL, VERTEX_ID_COL, "geometry"],
                geometry="geometry",
                crs=crs,
            )
        else:
            edges = _set_missing_crs(edges, crs)

        if nodes is None:
            nodes = gpd.GeoDataFrame(
                columns=[VERTEX_ID_COL, "geometry"], geometry="geometry", crs=crs
            )
        else:
            nodes = _set_missing_crs(nodes, crs)

        if VERTEX_ID_COL not in edges.columns:
            edges = edges.assign(**{VERTEX_ID_COL: range(len(edges))})
        if VERTEX_ID_COL not in nodes.columns:
            nodes = nodes.assign(**{VERTEX_ID_COL: range(len(nodes))})

        _warn_reserved_columns(edges, nodes)

        self.edges = edges
        self.nodes = nodes

    @property
    def crs(self):
        return self.nodes.crs

    @classmethod
    def reproject(cls, network, crs):
        """Reproject the network to a new coordinate reference system

        Transforms both edges and nodes GeoDataFrames to the specified CRS.
        Returns a new Network instance with reprojected geometries while preserving all attributes.

        Parameters
        ----------
        network : Network
            Network instance to reproject. Both edges and nodes must have a valid CRS.
        crs : str or dict or pyproj.CRS
            Target coordinate reference system. Can be anything accepted by
            :py:meth:`geopandas.GeoDataFrame.to_crs`, such as an EPSG code
            (e.g., 'EPSG:3857'), a PROJ string, or a CRS object.

        Returns
        -------
        Network
            New Network instance with edges and nodes reprojected to the specified CRS.

        Examples
        --------
        >>> Network.reproject('EPSG:3857')  # Web Mercator
        >>> Network.reproject('EPSG:4326')  # WGS84

        See Also
        --------
        geopandas.GeoDataFrame.to_crs : Underlying reprojection method
        """

        nodes = cp.deepcopy(network.nodes)
        edges = cp.deepcopy(network.edges)
        return cls(edges=edges.to_crs(crs), nodes=nodes.to_crs(crs))

    @classmethod
    def from_networks(cls, networks):
        """Combine multiple Network objects into a single unified Network

        Concatenates edges and nodes from multiple networks, automatically adjusting
        vertex IDs to ensure uniqueness. The resulting network maintains all edges
        and nodes from input networks with renumbered identifiers.

        Parameters
        ----------
        networks : list of Network
            List of Network instances to combine. Each network's nodes and edges
            will be concatenated with adjusted IDs to prevent conflicts.

        Returns
        -------
        Network
            A new Network instance containing all edges and nodes from input networks
            with renumbered 'id', 'from_id', and 'to_id' fields.

        Notes
        -----
        All input networks must have the same CRS (defaults to EPSG:4326).
        Node IDs are renumbered sequentially across all networks.

        Examples
        --------
        >>> road_network = Network(edges=road_edges)
        >>> health_network = Network(nodes=health_nodes)
        >>> people_network = Network(nodes=people_nodes)
        >>> combined = Network.from_networks([road_network, health_network, people_network])
        """
        id_counter_nodes = 0
        edges = []
        nodes = []
        def_crs = networks[
            0
        ].crs  # arbitrary pick of the first network's CRS as default
        for net in networks:
            if not equal_crs(net.crs, def_crs):
                raise ValueError(
                    f"All networks must have the same CRS. Found {net.crs} and {def_crs}"
                )
            edge_gdf = net.edges.reset_index(drop=True)
            node_gdf = net.nodes.reset_index(drop=True)
            edge_gdf[EDGE_FROM_COL] = edge_gdf[EDGE_FROM_COL] + id_counter_nodes
            edge_gdf[EDGE_TO_COL] = edge_gdf[EDGE_TO_COL] + id_counter_nodes
            node_gdf[VERTEX_ID_COL] = range(
                id_counter_nodes, id_counter_nodes + len(node_gdf)
            )
            id_counter_nodes += len(node_gdf)
            edges.append(edge_gdf)
            nodes.append(node_gdf)
        edges = pd.concat(edges)
        nodes = pd.concat(nodes)
        edges[[EDGE_FROM_COL, EDGE_TO_COL]] = edges[
            [EDGE_FROM_COL, EDGE_TO_COL]
        ].astype(int)

        return cls(
            edges=edges.reset_index(drop=True), nodes=nodes.reset_index(drop=True)
        )

    def save_network_zip(self, path_save, savename):
        """Save network to a compressed zip archive with Feather format

        Exports both nodes and edges GeoDataFrames to Apache Feather format within
        a compressed zip archive. This format provides fast I/O and preserves all
        geographic and attribute data. The archive contains two files:
        ``<savename>_nodes.feather`` and ``<savename>_edges.feather``.

        Parameters
        ----------
        path_save : str or pathlib.Path
            Directory where the zip archive will be created. The directory
            is created if it doesn't exist.
        savename : str
            Base name for the archive and internal files (without extension).
            The final archive will be named ``<savename>.zip``.

        Returns
        -------
        pathlib.Path
            Path to the created zip archive.

        See Also
        --------
        load_network_zip : Load network from saved archive
        geopandas.GeoDataFrame.to_feather : Underlying serialization method

        Examples
        --------
        >>> network.save_network_zip('/path/to/save', 'my_network')
        PosixPath('/path/to/save/my_network.zip')
        """
        path_save = Path(path_save)
        path_save.mkdir(parents=True, exist_ok=True)
        zip_path = path_save / f"{savename}.zip"

        with ZipFile(zip_path, mode="w", compression=ZIP_DEFLATED) as zf:
            # Save nodes
            if not self.nodes.empty:
                buf_nodes = io.BytesIO()
                self.nodes.to_feather(buf_nodes)
                zf.writestr(f"{savename}_nodes.feather", buf_nodes.getvalue())

            # Save edges
            if not self.edges.empty:
                buf_edges = io.BytesIO()
                self.edges.to_feather(buf_edges)
                zf.writestr(f"{savename}_edges.feather", buf_edges.getvalue())

        return zip_path

    @classmethod
    def load_network_zip(cls, path_load, savename):
        """Load network from a compressed zip archive

        Reads a network previously saved with :py:meth:`save_network_zip` from
        a zip archive containing Feather files. Raise an error if the archive does
        not exists. If individual part files (edges, nodes) are not found in the archive,
        returns a Network with an empty GeoDataFrames for the missing parts.

        Parameters
        ----------
        path_load : str or pathlib.Path
            Directory containing the ``<savename>.zip`` archive.
        savename : str
            Base name used when the network was saved (without extension).

        Returns
        -------
        Network
            Network instance with loaded nodes and edges GeoDataFrames.
            If files are missing, the corresponding GeoDataFrames will be empty.

        See Also
        --------
        save_network_zip : Save network to archive
        geopandas.read_feather : Underlying deserialization method

        Examples
        --------
        >>> network = Network.load_network_zip('/path/to/archives', 'my_network')
        """
        path_load = Path(path_load)
        zip_path = path_load / f"{savename}.zip"

        nodes = None
        edges = None

        if not zip_path.exists():
            raise FileNotFoundError(f"Archive {zip_path} not found.")

        with ZipFile(zip_path, mode="r") as zf:
            nodes_name = f"{savename}_nodes.feather"
            edges_name = f"{savename}_edges.feather"

            if nodes_name in zf.namelist():
                with zf.open(nodes_name) as f:
                    nodes = gpd.read_feather(io.BytesIO(f.read()))
            else:
                LOGGER.info("Nodes file %s not found in archive", nodes_name)

            if edges_name in zf.namelist():
                with zf.open(edges_name) as f:
                    edges = gpd.read_feather(io.BytesIO(f.read()))
            else:
                LOGGER.info("Edges file %s not found in archive", edges_name)

        return cls(edges=edges, nodes=nodes)

    @classmethod
    def from_graphs(cls, graphs, crs):
        """Create network from an igraph.Graph object

        Creates a new Network instance from an igraph.Graph object. This is typically used after graph-based
        operations (e.g., adding edges, updating attributes) to reflect changes
        back to the Network structure.

        Parameters
        ----------
        graphs : igraph.Graph
            Graph object from which to extract updated edges and vertices.
            Must have 'geometry' attributes for both edges and vertices.
        crs : str or dict or pyproj.CRS
            Coordinate reference system to assign to the resulting GeoDataFrames.
            Can be anything accepted by :py:meth:`geopandas.GeoDataFrame.set_crs`,
            such as an EPSG code (e.g., 'EPSG:4326'), a PROJ string, or a CRS object.

        Returns
        -------
        Network
            New Network instance built from the vertices and edges of the graph.

        Notes
        -----
        This method:

        - Renames graph columns 'source'/'target' to 'from_id'/'to_id' for edges
        - Resets node index and renames 'vertex ID' to 'id'
        - Maintains specified CRS
        - Creates new Network instance with updated edges and nodes

        See Also
        --------
        to_graph : Convert Network to igraph.Graph
        """

        edges = gpd.GeoDataFrame(
            graphs.get_edge_dataframe().rename(
                {"source": EDGE_FROM_COL, "target": EDGE_TO_COL}, axis=1
            ),
            geometry="geometry",
            crs=crs,
        )
        nodes = graphs.get_vertex_dataframe()
        if VERTEX_ID_COL in nodes.columns:
            nodes.pop(VERTEX_ID_COL)
        nodes = gpd.GeoDataFrame(
            nodes.reset_index().rename({"vertex ID": VERTEX_ID_COL}, axis=1),
            geometry="geometry",
            crs=crs,
        )

        return cls(edges=edges, nodes=nodes)

    def to_graph(self, directed=True):
        """Convert Network to an igraph.Graph object

        Creates an igraph.Graph representation of the network suitable for
        graph-based analysis and operations. If edges exist, constructs the graph
        from the edge list; otherwise, creates a graph from vertices only.

        Parameters
        ----------
        directed : bool, optional
            Whether to create a directed graph. Defaults to True (directed).

        Returns
        -------
        igraph.Graph
            Graph object with all vertex and edge attributes preserved.
            Vertices have all columns from the nodes GeoDataFrame.
            Edges have all columns from the edges GeoDataFrame.

        Examples
        --------
        >>> graph = network.to_graph(directed=True)
        >>> graph.vcount()  # Number of vertices
        >>> graph.ecount()  # Number of edges

        See Also
        --------
        from_graphs : Create network from an igraph.Graph object
        igraph.Graph.DataFrame : Underlying graph construction method
        """

        if not self.edges.empty:
            graph = self._from_es(
                gdf_edges=self.edges, gdf_nodes=self.nodes, directed=directed
            )
        else:
            graph = self._from_vs(gdf_nodes=self.nodes, directed=directed)
        return graph

    @staticmethod
    def _remove_namecol(gdf_nodes):
        """Remove 'name' column from GeoDataFrame to avoid igraph conflicts

        The igraph library uses 'name' as a reserved attribute for vertices.
        This helper removes any existing 'name' column before graph construction
        to prevent conflicts.

        Parameters
        ----------
        gdf_nodes : gpd.GeoDataFrame
            GeoDataFrame potentially containing a 'name' column

        Returns
        -------
        gpd.GeoDataFrame
            GeoDataFrame with 'name' column removed if it existed
        """
        if NAME_COL in gdf_nodes.columns:
            gdf_nodes = gdf_nodes.drop(NAME_COL, axis=1)
        return gdf_nodes

    # column order expected by igraph; used by _from_es / _from_vs (the
    # copies in nw_preps were removed)
    @staticmethod
    def _ecols_to_graphorder(gdf_edges):
        """Order edge columns as igraph expects them for building a graph

        Parameters
        ----------
        gdf_edges : gpd.GeoDataFrame
            Edge data with 'from_id' and 'to_id' columns.

        Returns
        -------
        gpd.GeoDataFrame
            Edge data with 'from_id' and 'to_id' as the first two columns.
        """
        return gdf_edges.reindex(
            [EDGE_FROM_COL, EDGE_TO_COL]
            + [x for x in list(gdf_edges) if x not in [EDGE_FROM_COL, EDGE_TO_COL]],
            axis=1,
        )

    @staticmethod
    def _vcols_to_graphorder(gdf_nodes):
        """Order node columns as igraph expects them for building a graph

        Parameters
        ----------
        gdf_nodes : gpd.GeoDataFrame
            Node data with an 'id' column.

        Returns
        -------
        gpd.GeoDataFrame
            Node data with 'id' as the first column.
        """
        return gdf_nodes.reindex(
            [VERTEX_ID_COL] + [x for x in list(gdf_nodes) if x not in [VERTEX_ID_COL]],
            axis=1,
        )

    def _from_es(self, gdf_edges, gdf_nodes, directed=True):
        """Construct igraph.Graph from edges and nodes

        Parameters
        ----------
        gdf_edges : gpd.GeoDataFrame
            Edge data with 'from_id', 'to_id', and other attributes
        gdf_nodes : gpd.GeoDataFrame
            Node data with an 'id' column matching the 'from_id' and 'to_id'
            of the edges.
        directed : bool, optional
            Whether to create a directed graph. Defaults to True (directed).

        Returns
        -------
        igraph.Graph
            Graph constructed from edge list
        """
        gdf_edges = self._ecols_to_graphorder(gdf_edges)
        gdf_nodes = self._remove_namecol(gdf_nodes)
        gdf_nodes = self._vcols_to_graphorder(gdf_nodes)
        return ig.Graph.DataFrame(gdf_edges, vertices=gdf_nodes, directed=directed)

    def _from_vs(self, gdf_nodes, directed=True):
        """Construct igraph.Graph from vertices only (no edges)

        Creates a graph with isolated vertices when no edge information is available.

        Parameters
        ----------
        gdf_nodes : gpd.GeoDataFrame
            Node data with all vertex attributes
        directed : bool, optional
            Whether to create a directed graph. Defaults to True (directed).

        Returns
        -------
        igraph.Graph
            Graph with n vertices and 0 edges, where n = len(gdf_nodes)
        """
        gdf_nodes = self._remove_namecol(gdf_nodes)
        gdf_nodes = self._vcols_to_graphorder(gdf_nodes)
        vertex_attrs = gdf_nodes.to_dict("list")
        return ig.Graph(n=len(gdf_nodes), vertex_attrs=vertex_attrs, directed=directed)

    def initialize_funcstates(self):
        """Initialize functional state attributes for network components

        Sets initial functionality and impact attributes for all edges and nodes.
        This should be called before running cascade simulations or impact assessments.

        The method creates the following attributes:

        - ``func_internal``: Internal functionality state (1 = fully functional)
        - ``func_tot``: Total functionality state (1 = fully functional)
        - ``imp_dir``: Direct impact from hazards (0 = no impact)

        Notes
        -----
        Both edges and nodes are initialized to fully functional (value = 1).
        Direct impacts are initialized to zero.

        Examples
        --------
        >>> network.initialize_funcstates()
        >>> network.nodes['func_tot']  # All values are 1
        >>> network.edges['imp_dir']   # All values are 0
        """
        func_internal, func_tot, imp_dir = FUNCSTATE_COLS
        for gdf in (self.edges, self.nodes):
            gdf[[func_internal, func_tot]] = 1.0
            gdf[imp_dir] = 0.0

    def initialize_capacity(self, dep_table):
        """Initialize capacity attributes for dependency relationships

        Creates capacity attributes for each source-target dependency pair defined
        in the dependency table. Capacity values indicate whether a node provides (+1),
        consumes (-1), or is neutral (0) with respect to a particular resource or service.

        Parameters
        ----------
        dep_table : pd.DataFrame
            Dependency table with at least 'source' and 'target' columns.
            Each row defines a dependency relationship between infrastructure types.

        Notes
        -----
        For each dependency, creates a column ``capacity_{source}_{target}`` where:

        - Source nodes (providers) have capacity = 1
        - Target nodes (consumers) have capacity = -1
        - Other nodes have capacity = 0

        Examples
        --------
        >>> dep_table = pd.DataFrame({
        ...     'source': ['road', 'healthcare'],
        ...     'target': ['people', 'people']
        ... })
        >>> network.initialize_capacity(dep_table)
        >>> network.nodes['capacity_road_people']  # 1 for roads, -1 for people, 0 otherwise

        See Also
        --------
        initialize_supply : Initialize supply attributes for enduser dependencies
        """
        for __, row in dep_table.iterrows():
            source = row[DEP_SOURCE_COL]
            target = row[DEP_TARGET_COL]
            self.nodes[f"capacity_{source}_{target}"] = 0
            self.nodes.loc[
                self.nodes[CI_TYPE_COL] == f"{source}", f"capacity_{source}_{target}"
            ] = 1
            self.nodes.loc[
                self.nodes[CI_TYPE_COL] == f"{target}", f"capacity_{source}_{target}"
            ] = -1

    def initialize_supply(self, dep_table):
        """Initialize supply and access state attributes for enduser dependencies

        Creates supply and access state tracking attributes for dependencies where
        the target is an enduser (typically 'people'). These attributes track whether
        endusers have access to services and what their supply level is.

        Parameters
        ----------
        dep_table : pd.DataFrame
            Dependency table with at least 'source', 'target', and 'type_I' columns.
            Only rows where ``type_I == 'enduser'`` are processed.

        Notes
        -----
        For each enduser dependency, creates two attributes:

        - ``access_state_{source}_{target}``: Access state ("undefined" initially,
          "no base access" for the target nodes)
        - ``actual_supply_{source}_{target}``: Current supply level (0 initially)

        See Also
        --------
        initialize_capacity : Initialize capacity attributes
        initialize_funcstates : Initialize functional state attributes

        Examples
        --------
        >>> dep_table = pd.DataFrame({
        ...     'source': ['healthcare', 'road'],
        ...     'target': ['people', 'people'],
        ...     'type_I': ['enduser', 'enduser']
        ... })
        >>> network.initialize_supply(dep_table)
        >>> network.nodes['access_state_healthcare_people']  # "no base access" for people
        >>> network.nodes['actual_supply_road_people']  # 0 for all nodes
        """
        for __, row in dep_table.loc[dep_table[TYPE_I_COL] == ENDUSER_TYPE].iterrows():
            self.nodes[f"access_state_{row[DEP_SOURCE_COL]}_{row[DEP_TARGET_COL]}"] = (
                "undefined"
            )
            self.nodes[f"actual_supply_{row[DEP_SOURCE_COL]}_{row[DEP_TARGET_COL]}"] = (
                0.0
            )
            self.nodes.loc[
                self.nodes[CI_TYPE_COL] == row[DEP_TARGET_COL],
                f"access_state_{row[DEP_SOURCE_COL]}_{row[DEP_TARGET_COL]}",
            ] = "no base access"
