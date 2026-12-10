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

from climada_petals.engine.networks.nw_base import (
    Network,
    CI_TYPE_COL,
    DEP_SOURCE_COL,
    DEP_TARGET_COL,
    TYPE_I_COL,
    ENDUSER_TYPE,
)
from climada_petals.engine.networks.graph_calcs import (
    GraphCalcs,
    FUNCTIONAL_TYPE,
    LINK_CONDITION_COL,
    VIA_LINK_COL,
    N_LINKS_COL,
    THRESH_FUNC_COL,
    LINK_THRESH_COL,
    REROUTE_COL,
    LINK_CONDITIONS,
    LINK_DISTANCE_VIA,
    LINK_EDGECOND,
    _link_thresholds,
    _target_attrs,
)
from climada_petals.engine.networks.nw_utils import _dependency_name

LOGGER = logging.getLogger(__name__)

DEP_TABLE_REQUIRED_COLS = (
    DEP_SOURCE_COL,
    DEP_TARGET_COL,
    TYPE_I_COL,
    LINK_CONDITION_COL,
    N_LINKS_COL,
    THRESH_FUNC_COL,
    LINK_THRESH_COL,
    VIA_LINK_COL,
)
"""Columns the dependency table must have (values may be empty where unused)."""

LINK_CONDITIONS_WITH_VIA = (LINK_DISTANCE_VIA,)
"""Link conditions that measure the path along ``via_link``, which is then required."""

LINK_CONDITIONS_WITHOUT_THRESH = (LINK_EDGECOND,)
"""Link conditions that do not use ``link_thresh``; all others require it."""


def _check_dep_table(dep_table):
    """Check that a dependency table can be used by ``NetworkCalcs``

    Parameters
    ----------
    dep_table : pd.DataFrame
        Dependency table, one row per source-target dependency.

    Raises
    ------
    ValueError
        If a required column is missing (see ``DEP_TABLE_REQUIRED_COLS``),
        ``type_I`` is not ``"functional"`` or ``"enduser"``,
        ``link_condition`` is not one of ``LINK_CONDITIONS``, a
        ``"distance_via"`` row has no ``via_link``, ``link_thresh`` is not a
        positive number for a link condition that uses it, ``n_links`` is not a positive
        integer, the optional ``reroute`` column holds something else than
        ``True``, ``False`` or an empty value, two rows have the same source,
        target and ``link_condition``, or rows of the same source-target pair
        differ in ``type_I`` or ``thresh_func``. The message names the rows
        concerned.

    Notes
    -----
    A warning is logged for rows with a ``via_link`` whose
    ``link_condition`` does not use it (e.g. ``"distance"``, the straight-line
    distance, where ``"distance_via"`` may have been meant), and for
    ``"edgecond"`` rows with a ``link_thresh``.

    Several rows for the same source and target model one dependency with
    several link conditions (e.g. reachable along roads or on a friction
    surface): a target has access if any of the rows gives it access.

    - Different per row: ``link_condition`` (required), and freely
      ``link_thresh`` (e.g. meters for ``"distance_via"``, minutes for
      ``"duration"``), ``via_link``, ``n_links`` and ``reroute``.
    - The same in all rows of a pair: ``type_I`` and ``thresh_func``, which
      describe what the target needs, not how it is linked.
    """
    missing = [col for col in DEP_TABLE_REQUIRED_COLS if col not in dep_table.columns]
    if missing:
        hint = ""
        if LINK_THRESH_COL in missing and {"thresh_dist", "thresh_dur"} & set(
            dep_table.columns
        ):
            hint = (
                f" The columns 'thresh_dist' and 'thresh_dur' were replaced by "
                f"'{LINK_THRESH_COL}'."
            )
        raise ValueError(
            f"The dependency table is missing the column(s) {missing}. Add them, "
            "with empty values (None) where a row does not use them." + hint
        )

    def _rows(mask):
        return ", ".join(
            f"{idx} ({row[DEP_SOURCE_COL]} -> {row[DEP_TARGET_COL]})"
            for idx, row in dep_table[mask].iterrows()
        )

    bad_type = ~dep_table[TYPE_I_COL].isin([FUNCTIONAL_TYPE, ENDUSER_TYPE])
    if bad_type.any():
        raise ValueError(
            f"Rows {_rows(bad_type)} of the dependency table: '{TYPE_I_COL}' must "
            f"be '{FUNCTIONAL_TYPE}' or '{ENDUSER_TYPE}'."
        )

    bad_cond = ~dep_table[LINK_CONDITION_COL].isin(LINK_CONDITIONS)
    if bad_cond.any():
        raise ValueError(
            f"Rows {_rows(bad_cond)} of the dependency table: '{LINK_CONDITION_COL}' "
            f"must be one of {list(LINK_CONDITIONS)}."
        )

    no_via = (
        dep_table[LINK_CONDITION_COL].isin(LINK_CONDITIONS_WITH_VIA)
        & dep_table[VIA_LINK_COL].isna()
    )
    if no_via.any():
        raise ValueError(
            f"Rows {_rows(no_via)} of the dependency table: '{VIA_LINK_COL}' is "
            f"required for the link condition(s) {list(LINK_CONDITIONS_WITH_VIA)}; "
            "without it, no links would be created."
        )

    unused_via = (
        ~dep_table[LINK_CONDITION_COL].isin(LINK_CONDITIONS_WITH_VIA)
        & dep_table[VIA_LINK_COL].notna()
    )
    if unused_via.any():
        LOGGER.warning(
            "Rows %s of the dependency table: '%s' is only used with %s and is "
            "ignored here. Use '%s' to measure the distance along the via "
            "network and check the path again after a disruption.",
            _rows(unused_via),
            VIA_LINK_COL,
            list(LINK_CONDITIONS_WITH_VIA),
            LINK_DISTANCE_VIA,
        )

    if REROUTE_COL in dep_table.columns:
        bad_reroute = ~dep_table[REROUTE_COL].map(
            lambda value: pd.isna(value) or isinstance(value, (bool, np.bool_))
        )
        if bad_reroute.any():
            raise ValueError(
                f"Rows {_rows(bad_reroute)} of the dependency table: "
                f"'{REROUTE_COL}' must be True, False or empty (True)."
            )

    needs_thresh = ~dep_table[LINK_CONDITION_COL].isin(LINK_CONDITIONS_WITHOUT_THRESH)
    thresh = pd.to_numeric(dep_table[LINK_THRESH_COL], errors="coerce")
    bad_thresh = needs_thresh & ~(thresh > 0)
    if bad_thresh.any():
        raise ValueError(
            f"Rows {_rows(bad_thresh)} of the dependency table: '{LINK_THRESH_COL}' "
            "must be a positive number (meters for 'distance' and "
            "'distance_via', minutes for 'duration')."
        )
    unused_thresh = ~needs_thresh & dep_table[LINK_THRESH_COL].notna()
    if unused_thresh.any():
        LOGGER.warning(
            "Rows %s of the dependency table: '%s' is not used with %s and is "
            "ignored.",
            _rows(unused_thresh),
            LINK_THRESH_COL,
            list(LINK_CONDITIONS_WITHOUT_THRESH),
        )

    n_links = pd.to_numeric(dep_table[N_LINKS_COL], errors="coerce")
    bad_n = ~((n_links >= 1) & (n_links % 1 == 0))
    if bad_n.any():
        raise ValueError(
            f"Rows {_rows(bad_n)} of the dependency table: '{N_LINKS_COL}' must "
            "be a positive integer."
        )

    duplicated = dep_table.duplicated(
        subset=[DEP_SOURCE_COL, DEP_TARGET_COL, LINK_CONDITION_COL], keep=False
    )
    if duplicated.any():
        raise ValueError(
            f"Rows {_rows(duplicated)} of the dependency table have the same source, "
            f"target and '{LINK_CONDITION_COL}'. A source-target pair can have "
            "several rows only with different link conditions."
        )

    # rows of the same pair describe one dependency: they must agree on what
    # the target needs
    pairs = dep_table.groupby([DEP_SOURCE_COL, DEP_TARGET_COL], sort=False)
    for col in (TYPE_I_COL, THRESH_FUNC_COL):
        differs = (
            pairs[col]
            .transform(lambda values: values.nunique(dropna=False) > 1)
            .astype(bool)
        )
        if differs.any():
            raise ValueError(
                f"Rows {_rows(differs)} of the dependency table have the same source "
                f"and target but a different '{col}'. Rows of the same pair model "
                "one dependency with several link conditions and must have the "
                f"same '{col}'."
            )


class NetworkCalcs:
    """Wrapper for network preparation and cascade execution

    High-level convenience wrapper for common CI network workflows.
    Uses GraphCalcs internally for all graph operations. For advanced users
    seeking flexibility, GraphCalcs can be used directly to compose custom
    cascades and dependency setups.
    """

    def __init__(self, network, dep_table=None, friction_surf=None):
        """Create a network calculator

        Parameters
        ----------
        network : Network
            Network on which links, dependencies and cascades are computed.
        dep_table : pd.DataFrame, optional
            Dependency table with one row per source-target dependency. Required
            by ``initialize_base_state``, ``setup_dependencies`` and ``cascade``.
            Default is ``None``.
        friction_surf : object, optional
            Friction surface used for duration-based linking. Default is ``None``.
        """
        self.dep_table = dep_table
        self._graph_calc = GraphCalcs(network=network, friction_surf=friction_surf)

    @property
    def network(self):
        """Current network (stored by the internal ``GraphCalcs``)"""
        return self._graph_calc.network

    @network.setter
    def network(self, new_network):
        """Replace the network; the cached graph is rebuilt on next access"""
        self._graph_calc.network = new_network
        self._graph_calc.reset_graph()

    @property
    def graph(self):
        """Return cached igraph representation"""
        return self._graph_calc.graph

    def merge_clusters(
        self, ci_type, max_iter, dist_thresh=30000, graph_connectivity_mode="weak"
    ):
        """Iteratively merge disconnected clusters

        In each iteration, every cluster (connected component) is linked to its
        closest other cluster within ``dist_thresh``. Iterations stop when the
        network forms a single cluster or after ``max_iter`` iterations, so the
        network can remain disconnected if clusters are further apart than
        ``dist_thresh``. The network is updated in place.

        Parameters
        ----------
        ci_type : str
            Edge type assigned to new links.
        max_iter : int
            Maximum number of merge iterations.
        dist_thresh : float, optional
            Maximum distance (meters) for cluster linking. Default is ``30000``.
        graph_connectivity_mode : str, optional
            Connectivity mode used to identify clusters (``"weak"`` or
            ``"strong"``). Default is ``"weak"``, which ignores edge directions.
        """
        iter_count = 0
        n_clusters = len(self.graph.connected_components(mode=graph_connectivity_mode))
        LOGGER.info("Number of clusters in the network before merging: %i", n_clusters)
        # dist_thresh = cntry_shape.area / nclusters
        while (n_clusters > 1) and (iter_count < max_iter):
            self._graph_calc.link_clusters(
                dist_thresh=dist_thresh,
                graph_connectivity_mode=graph_connectivity_mode,
                link_attrs={CI_TYPE_COL: ci_type},
            )
            iter_count += 1
            self.network = Network.from_graphs(self.graph, crs=self.network.crs)
            n_clusters = len(
                self.graph.connected_components(mode=graph_connectivity_mode)
            )
        LOGGER.info("Number of clusters in the network after merging: %i", n_clusters)

    def add_physical_links(self, physical_dependencies):
        """Add physical links based on a physical dependency table

        Each target is linked to its ``n_links`` closest sources (within
        ``thresh_dist``, straight-line distance in meters) with a link of type
        ``link``. Physical links represent infrastructure without a direction
        (routing and connectivity ignore the edge direction), so a single link
        per pair is created.

        Parameters
        ----------
        physical_dependencies : pd.DataFrame
            Table with the columns ``source``, ``target``, ``link``,
            ``thresh_dist`` and ``n_links``.

        Raises
        ------
        ValueError
            If the table has a ``bidir_link`` column with a true value: links
            in both directions are no longer supported, as a second, reversed
            copy of a link changes no result but is counted twice in impacts
            and statistics.
        """
        if "bidir_link" in physical_dependencies.columns and (
            physical_dependencies["bidir_link"].fillna(False).astype(bool).any()
        ):
            raise ValueError(
                "Physical links are created once per pair: 'bidir_link=True' is "
                "not supported. Routing and connectivity ignore the direction of "
                "physical links, and a reversed copy would be counted twice in "
                "impacts and statistics. Remove the 'bidir_link' column."
            )

        # create "missing physical structures" - needed for real world flows
        # syntax: each target is connected to max k sources given constraints

        for i, row in physical_dependencies.iterrows():
            self._graph_calc.link_vertices_closest_k(
                source_attrs={CI_TYPE_COL: row["source"]},
                target_attrs={CI_TYPE_COL: row["target"]},
                link_attrs={CI_TYPE_COL: row["link"]},
                dist_thresh=row["thresh_dist"],
                bidir=False,
                k=row["n_links"],
            )

        # update network (the cached graph is reset by the network setter)
        self.network = Network.from_graphs(self.graph, crs=self.network.crs)

    def initialize_base_state(self):
        """Initialize functional, capacity, and supply base state

        Sets all nodes and edges to fully functional, and creates the capacity,
        supply and access state attributes of the dependencies in the dependency
        table.

        Raises
        ------
        ValueError
            If no dependency table was provided, or it is not valid (see
            ``_check_dep_table``).

        Notes
        -----
        The method should be called after all physical links have been added (``merge_clusters``,
        ``add_physical_links``), so that these also receive a functional state, and
        before ``setup_dependencies``.

        See Also
        --------
        Network.initialize_funcstates, Network.initialize_capacity,
        Network.initialize_supply
        """

        # base state
        # do it after build up of physical dependencies so that created edge also receive
        # functionality states

        if self.dep_table is None:
            raise ValueError(
                "Cannot initialize base state without a dependency table. Please provide a dependency table at initialization."
            )
        _check_dep_table(self.dep_table)
        self.network.initialize_funcstates()
        self.network.initialize_capacity(self.dep_table)
        self.network.initialize_supply(self.dep_table)

    def setup_dependencies(self):
        """Create the dependency links of the dependency table

        For each row of the dependency table, targets are linked to their sources
        with edges of type ``dependency_{source}_{target}``, directed from source
        to target, following the row's ``link_condition`` (``"distance"``,
        ``"distance_via"``, ``"duration"`` or ``"edgecond"``), thresholds and
        ``n_links``. The optional column ``target_filter`` names a boolean node
        column: only the targets where it is ``True`` are linked (e.g.
        ``"electrified"`` for the power supply of people). The network is
        updated in place.

        Raises
        ------
        ValueError
            If no dependency table was provided, it is not valid (see
            ``_check_dep_table``), or a ``target_filter`` is not a node column.

        See Also
        --------
        GraphCalcs.calc_dependencies
        """

        if self.dep_table is None:
            raise ValueError(
                "Cannot setup dependencies without a dependency table. Please provide a dependency table at initialization."
            )
        _check_dep_table(self.dep_table)

        for _, row in self.dep_table.iterrows():
            target_attrs = _target_attrs(row)
            missing = set(target_attrs).difference(self.network.nodes.columns)
            if missing:
                raise ValueError(
                    f"target_filter {sorted(missing)} of the dependency "
                    f"{row['source']} -> {row['target']} is not a node column."
                )

        for i, row in self.dep_table.iterrows():
            dependency_name = _dependency_name(row["source"], row["target"])
            dist_thresh, dur_thresh = _link_thresholds(row)
            self._graph_calc.calc_dependencies(
                source_attrs={CI_TYPE_COL: row["source"]},
                target_attrs=_target_attrs(row),
                via_attrs={CI_TYPE_COL: row["via_link"]},
                link_attrs={CI_TYPE_COL: dependency_name},
                link_condition=row["link_condition"],
                dist_thresh=dist_thresh,
                dur_thresh=dur_thresh,
                k=row["n_links"],
                bidir_link=False,  # dependencies are directed from source to target
            )

        # update network (the cached graph is reset by the network setter)
        self.network = Network.from_graphs(self.graph, crs=self.network.crs)

    def cascade(
        self,
        p_source="power_plant",
        p_sink="power_line",
        source_var="el_generation",
        demand_var="el_consumption",
        friction_surf=None,
        rerouting=True,
        recheck_paths=True,
    ):
        """Perform cascade failure propagation on the network

        Iteratively updates the functional states of network components until
        convergence, then updates end-user dependencies. The cascade models how
        failures propagate through the network based on internal and functional
        dependencies. The network is updated in place.

        Parameters
        ----------
        p_source : str, optional
            Type of power source nodes. Default is ``"power_plant"``.
        p_sink : str, optional
            Type of power line nodes and edges. Default is ``"power_line"``.
        source_var : str, optional
            Node column with the generation of the sources. Default is
            ``"el_generation"``.
        demand_var : str, optional
            Node column with the demand of the end users. Default is
            ``"el_consumption"``.
        friction_surf : object, optional
            Friction surface for duration-based access checks. Default is ``None``.
        rerouting : bool, optional
            If ``True`` (and ``recheck_paths`` is on), end-users whose source or
            path failed can be linked to another functional source, for the dependencies whose optional
            ``reroute`` column is ``True`` (the default). Dependencies with
            ``reroute=False`` (e.g. power supply) keep their links. Default is
            ``True``.
        recheck_paths : bool, optional
            If ``True``, the paths of ``"distance_via"`` end-user dependencies
            are checked again along functional via links, and end-users are
            rerouted as described for ``rerouting``; the other dependencies
            keep their links and only the state of their sources counts. If
            ``False``, all dependencies keep their links (no path check, no
            rerouting). Default is ``True``.

        Raises
        ------
        ValueError
            If no dependency table was provided, or it is not valid (see
            ``_check_dep_table``).

        Notes
        -----
        - Components without a functional state are reported with a warning
          (``GraphCalcs.check_funcstates``); dependency edges have none.
        - Internal and functional dependencies are updated until the functional
          states no longer change. Internal: the end nodes of failed roads
          fail; if the network contains ``p_source`` and ``p_sink`` nodes, the
          capacity of the power line nodes is the supply / demand ratio of
          their power cluster (``GraphCalcs.powercap_from_clusters``).
        - End-user dependencies are updated once, after convergence.
        - The network is then rebuilt from the graph, so that edges created or
          removed during the cascade are reflected, and the cached graph is reset.
        """

        if self.dep_table is None:
            raise ValueError(
                "Cannot propagate cascade failure without a dependency table. Please provide a dependency table at initialization."
            )
        _check_dep_table(self.dep_table)

        self._graph_calc.check_funcstates()

        delta = -1
        cycles = 0
        while delta != 0:
            LOGGER.info("Updating functional states. Current delta: %i", delta)
            func_states_vs, func_states_es = self._graph_calc.funcstates_sum()
            self._graph_calc.update_internal_dependencies(
                p_source=p_source,
                p_sink=p_sink,
                source_var=source_var,
                demand_var=demand_var,
            )

            self._graph_calc.update_functional_dependencies(self.dep_table)
            func_states_vs2, func_states_es2 = self._graph_calc.funcstates_sum()
            delta = max(
                abs(func_states_vs - func_states_vs2),
                abs(func_states_es - func_states_es2),
            )
            cycles += 1

        LOGGER.info(
            "Ended functional state update." + " Proceeding to end-user update."
        )
        self._graph_calc.update_enduser_dependencies(
            self.dep_table,
            friction_surf,
            rerouting=rerouting,
            recheck_paths=recheck_paths,
        )

        # update network (the cached graph is reset by the network setter)
        self.network = Network.from_graphs(self.graph, crs=self.network.crs)
