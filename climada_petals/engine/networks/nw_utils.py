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

Utility functions of the network module.
"""

import geopandas as gpd
import numpy as np
import pandas as pd
import shapely
from scipy.spatial import cKDTree


def make_edge_geometries(vs_geoms_from, vs_geoms_to):
    """Create straight LineString geometries between pairs of node geometries.

    Parameters
    ----------
    vs_geoms_from : list of shapely.Point
        Origin point geometries.
    vs_geoms_to : list of shapely.Point
        Destination point geometries.

    Returns
    -------
    list of shapely.LineString
        Straight-line geometries connecting each from-to pair.
    """
    return [
        shapely.geometry.LineString([geom_from, geom_to])
        for geom_from, geom_to in zip(vs_geoms_from, vs_geoms_to)
    ]


def _ckdnearest(vs_assign, gdf_base, k=1, dist_thresh=np.inf):
    """Find the k nearest neighbours using a cKDTree.

    See https://gis.stackexchange.com/a/301935.

    Parameters
    ----------
    vs_assign : gpd.GeoDataFrame or pandas.Series
        GeoDataFrame or single row with point geometries to assign.
    gdf_base : gpd.GeoDataFrame
        GeoDataFrame of candidate destination points.
    k : int, optional
        Number of nearest neighbours to find. Default: 1.
    dist_thresh : float, optional
        Maximum distance for valid matches. Default: np.inf.

    Returns
    -------
    dist : np.ndarray
        Distances to the k nearest neighbours.
    vld_ind_formatted : np.ndarray
        Indices into ``gdf_base`` of valid nearest neighbours. Invalid
        matches (beyond ``dist_thresh``) are set to NaN.
    """
    # TODO: this mixed input options (1 vertex vs gdf) is not nicely solved
    if isinstance(vs_assign, (gpd.GeoDataFrame, pd.DataFrame)):
        n_assign = np.array(list(vs_assign.geometry.apply(lambda x: (x.x, x.y))))
    else:
        n_assign = np.array([(vs_assign.geometry.x, vs_assign.geometry.y)])
    n_base = np.array(list(gdf_base.geometry.apply(lambda x: (x.x, x.y))))
    btree = cKDTree(n_base)
    dist, idx = btree.query(n_assign, k=k, distance_upper_bound=dist_thresh)

    vld_ind = gdf_base.iloc[idx[dist < np.inf]].index.values
    vld_ind_formatted = np.empty(dist.shape)
    vld_ind_formatted[:] = np.nan
    vld_ind_formatted[np.where(dist < np.inf)] = vld_ind
    return dist, vld_ind_formatted
