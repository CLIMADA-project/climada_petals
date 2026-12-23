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

Functions for downloading GloFAS river discharge data from the Copernicus Climate Data
Store (CDS).
"""

from pathlib import Path
import multiprocessing as mp
from copy import deepcopy
from collections.abc import Iterable, Mapping
from typing import Any, Union, List, Optional
import itertools as it
from datetime import datetime
import logging
import hashlib
import functools as ft

from cdsapi import Client
import requests
from ruamel.yaml import YAML
from ruamel.yaml.compat import StringIO
import pandas as pd
import numpy as np

from climada.util.constants import SYSTEM_DIR

LOGGER = logging.getLogger(__name__)

CDS_DOWNLOAD_DIR = Path(SYSTEM_DIR, "cds-download")

DEFAULT_REQUESTS = {
    "historical": {
        "variable": ["average_river_discharge_in_the_last_24_hours"],
        "product_type": ["consolidated"],
        "system_version": ["version_4_0"],
        "hydrological_model": ["lisflood"],
        "data_format": "grib",
        "download_format": "unarchived",
        "timespan": "time_mean",
        "year": ["1979"],
        "month": [f"{month:02}" for month in range(1, 13)],
        "day": [f"{day:02}" for day in range(1, 32)],
    },
    "forecast": {
        "variable": ["average_river_discharge_in_the_last_24_hours"],
        "product_type": ["ensemble_perturbed_forecasts"],
        # One version per request. GloFAS v4.0 forecasts: 'version_4_0' up to
        # 2026-12-08, 'version_4_0_legacy' from 2026-12-09. GloFAS v5.0: 'version_5_0'
        "system_version": ["version_4_0"],
        "forcing": ["ecmwf_ifs"],
        "timespan": "time_mean",
        "data_format": "grib",
        "download_format": "unarchived",
        "year": ["2025"],
        "month": ["08"],
        "day": ["01"],
        "leadtime_hour": (np.arange(1, 31) * 24).astype(str).tolist(),
    },
    "reforecast": {
        "variable": ["average_river_discharge_in_the_last_24_hours"],
        "product_type": ["ensemble_perturbed_reforecast"],
        "system_version": ["version_4_0"],
        "timespan": "time_mean",
        "data_format": "grib",
        "download_format": "unarchived",
        # Reference date: when the reforecast was run. The default year depends on
        # 'system_version', see REFORECAST_REFERENCE_YEARS
        "year": ["2025"],
        "month": ["01"],
        "day": ["01"],
        # Hindcast date: the past date that was forecast (same calendar day, 1 to 20
        # years before the reference date)
        "hyear": ["2024"],
        "hmonth": ["01"],
        "hday": ["01"],
        "leadtime_hour": (np.arange(1, 31) * 24).astype(str).tolist(),
    },
}
"""Default request keyword arguments to be updated by the user requests"""

REFORECAST_REFERENCE_YEARS = {"version_4_0": "2025", "version_5_0": "2026"}
"""Default reference year of reforecast requests per GloFAS ``system_version``, used
if the request sets no ``year``; the latest reference year on the CDS is used
(as of December 2026).
A hindcast date can be in the reforecasts of several reference years. These are
separate runs whose values may diverge."""

CLIENT_KW_DEFAULT = {"quiet": False, "debug": False, "timeout": 240, "sleep_max": 480}
"""Default keyword argument for the API client"""


def datetime_index_to_request(
    index: pd.DatetimeIndex, product: str
) -> dict[str, list[str]]:
    """Create a request-compatible dict from a series

    For reforecasts, ``index`` holds hindcast dates ('hyear', 'hmonth', 'hday'). Their
    reference dates are on the same calendar days, so 'month' and 'day' are set to the
    same values. The reference 'year' is not set: it comes from the request kwargs.
    """
    request = {
        "year": list(map(str, index.year.unique())),
        "month": list(map(lambda x: f"{x:02d}", index.month.unique())),
        "day": list(map(lambda x: f"{x:02d}", index.day.unique())),
    }
    if product == "reforecast":
        request = {"h" + key: value for key, value in request.items()}
        # Copies, so that the stored YAML request has no aliases
        request.update(month=list(request["hmonth"]), day=list(request["hday"]))
    return request


def request_to_md5(request: Mapping[Any, Any]) -> str:
    """Hash a string with the MD5 algorithm"""
    yaml = YAML()
    stream = StringIO()
    yaml.dump(request, stream)
    return hashlib.md5(stream.getvalue().encode("utf-8")).hexdigest()


def cleanup_download_dir(
    download_dir: Union[Path, str] = CDS_DOWNLOAD_DIR, dry_run: bool = False
):
    """Delete the contents of the download directory"""
    for filename in Path(download_dir).glob("*"):
        LOGGER.debug("Removing file: %s", filename)
        if not dry_run:
            filename.unlink()
    if dry_run:
        LOGGER.debug("Dry run. No files removed")


def purge_path_list(path_list: list[Path | None]) -> list[Path]:
    """Purge any None entries from the list"""
    return [item for item in path_list if item is not None]


def glofas_request_single(
    product: str,
    request: Mapping[str, str | list[str]],
    outpath: Union[Path, str],
    use_cache: bool = True,
    client_kw: Optional[Mapping[str, Any]] = None,
    *,
    allow_failure: bool = False,
) -> Path | None:
    """Perform a single request for data from the Copernicus data store

    This will skip the download if a file was found at the target location with the same
    request. The request will be stored as YAML file alongside the target file and used
    for comparison. This behavior can be adjusted with the ``use_cache`` parameter.

    Parameters
    ----------
    product : str
        The string identifier of the product in the Copernicus data store
    request : dict
        The download request as dictionary
    outpath : str or Path
        The file path to store the download into (including extension)
    use_cache : bool (optional)
        Skip downloading if the target file exists and the accompanying request file
        contains the same request
    client_kw : dict (optional)
        Dictionary with keyword arguments for the ``cdsapi.Client`` used for downloading
    """
    # Define output file
    outpath = Path(outpath)
    request_hash = request_to_md5(request)
    outfile = outpath / (
        datetime.today().strftime("%y%m%d-%H%M%S") + f"-{request_hash}"
    )
    extension = ".grib" if request["data_format"] in ("grib", "grib2") else ".nc"
    outfile = outfile.with_suffix(extension)

    # Check if request was issued before
    if use_cache:
        for filename in outpath.glob(f"*{extension}"):
            if request_hash == filename.stem.split("-")[-1]:
                LOGGER.info(
                    "Skipping request for file '%s' because it already exists", outfile
                )
                return filename.resolve()

    # Set up client and retrieve data
    LOGGER.info("Downloading file: %s", outfile)
    client_kw_default = deepcopy(CLIENT_KW_DEFAULT)
    if client_kw is not None:
        client_kw_default.update(client_kw)
    client = Client(**client_kw_default)
    try:
        client.retrieve(product, request, outfile)
    except requests.exceptions.HTTPError as e:
        if not allow_failure:
            raise
        LOGGER.info("Error occurred while retrieving data:\n%s", e)
        return None

    # Dump request
    yaml = YAML()
    yaml.dump(request, outfile.with_suffix(".yml"))

    # Return file path
    return outfile.resolve()


def glofas_request_multiple(
    product: str,
    requests: Iterable[Mapping[str, str | list[str]]],
    outdir: Union[Path, str],
    num_proc: int,
    use_cache: bool,
    allow_failure: bool,
    client_kw: Optional[Mapping[str, Any]] = None,
) -> List[Path | None]:
    """Execute multiple requests to the Copernicus data store in parallel"""
    func = ft.partial(glofas_request_single, allow_failure=allow_failure)
    with mp.Pool(num_proc) as pool:
        return pool.starmap(
            func,
            zip(
                it.repeat(product),
                requests,
                it.repeat(outdir),
                it.repeat(use_cache),
                it.repeat(client_kw),
            ),
        )


def glofas_request(
    product: str,
    output_dir: Union[Path, str],
    *,
    num_proc: int = 1,
    use_cache: bool = True,
    allow_failure: bool = False,
    client_kw: Optional[Mapping[str, Any]] = None,
    request_kw: Optional[Mapping[str, str | list[str]]] = None,
    requests: Optional[List[Mapping[str, str | list[str]]]] = None,
) -> List[Path]:
    """Request download of GloFAS data products from the Copernicus Data Store (CDS)

    Uses the Copernicus Data Store API (cdsapi) Python module.

    Notes
    -----
    Downloading data from the CDS requires authentication via a user key which is granted
    to each user upon registration. Do the following **before calling this function**:

    - Create an account at the Copernicus Data Store website:
      https://cds.climate.copernicus.eu/
    - Follow the instructions to install the CDS API key:
      https://cds.climate.copernicus.eu/api-how-to#install-the-cds-api-key

    Parameters
    ----------
    product : str
        The indentifier for the CMS product to download.

        - ``historical``: Historical reanalysis discharge data.
        - ``forecast``: Ensemble forecast discharge data.
        - ``reforecast``: Ensemble reforecast discharge data.

    output_dir : Path
        Output directory for the downloaded data
    num_proc : int
        Number of processes used for parallel requests
    use_cache : bool (optional)
        Skip downloading if the target file exists and the accompanying request file
        contains the same request
    allow_failure : bool (optional)
        Do not raise an exception for failed downloads but simply skip failed requests
        in the returned list of downloaded files. Use this to skip missing reforecast
        data.
    client_kw : dict (optional)
        Dictionary with keyword arguments for the ``cdsapi.Client`` used for downloading
    request_kw : dict(str: str), optional
        Dictionary to update the default request for the given product. If ``None``, the
        default request is issued.
    requests : list, optional
        A list of dictionaries for multiple requests. These will be used to update the
        default request after ``request_kw`` was applied. If ``None``, only one request
        will be issued.

    Returns
    -------
    list of Path
        Paths of the downloaded files

    See Also
    --------
    :py:const:`~climada_petals.hazard.rf_glofas.cds_glofas_downloader.DEFAULT_REQUESTS`
    """
    # Check if product exists
    glofas_product = f"cems-glofas-{product}"
    try:
        default_request = deepcopy(DEFAULT_REQUESTS[product])
    except KeyError as err:
        raise NotImplementedError(
            f"product = {product}. Choose from {list(DEFAULT_REQUESTS.keys())}"
        ) from err

    # Update with request_kw
    if request_kw is not None:
        default_request.update(**request_kw)

    # Default reference year of the GloFAS version
    if product == "reforecast" and "year" not in (request_kw or {}):
        version = default_request["system_version"]
        version = version[0] if isinstance(version, list) else version
        if version in REFORECAST_REFERENCE_YEARS:
            default_request["year"] = [REFORECAST_REFERENCE_YEARS[version]]

    # Reference dates of reforecasts are on the same calendar days as the hindcast
    # dates, unless 'month' and 'day' are set in request_kw
    if product == "reforecast":
        for key in ("month", "day"):
            if key not in (request_kw or {}):
                default_request[key] = deepcopy(default_request["h" + key])

    def sanitize_request_lists(request):
        """Turn each item into a list if the default request item is a list"""
        default = deepcopy(DEFAULT_REQUESTS[product])
        request_sane = deepcopy(request)
        for key, default_value in default.items():
            if isinstance(default_value, list) and not isinstance(request[key], list):
                request_sane[key] = [request[key]]
        return request_sane

    # Single request
    if requests is None:
        return purge_path_list(
            [
                glofas_request_single(
                    glofas_product,
                    sanitize_request_lists(default_request),
                    output_dir,
                    use_cache,
                    client_kw,
                    allow_failure=allow_failure,
                )
            ]
        )

    # Request list
    requests = [
        sanitize_request_lists(deepcopy(default_request) | dict(req))
        for req in requests
    ]

    # Single request
    if len(requests) == 1:
        path_list = [
            glofas_request_single(
                glofas_product,
                requests[0],
                output_dir,
                use_cache,
                client_kw,
                allow_failure=allow_failure,
            )
        ]

    # Execute request
    else:
        path_list = glofas_request_multiple(
            glofas_product,
            requests,
            output_dir,
            num_proc,
            use_cache,
            allow_failure,
            client_kw,
        )

    # Remove any None in the list (occurs when failure is allowed)
    return purge_path_list(path_list)
