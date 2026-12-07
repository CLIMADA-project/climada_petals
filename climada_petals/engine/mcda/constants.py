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

"""

NO_MEASURE_DEFAULT_NAME = "no_measure"

OPTIONS_DEFAULT_COLNAME = "measure"
DATE_DEFAULT_COLNAME = "date"
PRESENT_DATE_DEFAULT_COLNAME = "present"
FUTURE_DATE_DEFAULT_COLNAME = "future"
CRITERION_DEFAULT_COLNAME = "performance measure"

DEFAULT_CATEGORY_WEIGHT = 0.0
DEFAULT_CRITERION_BASE_WEIGHT = 0.0
DEFAULT_ITEM_WEIGHT = 0.0
IMPORTANCE_MATCH = {
    "none": 0.0,
    "very low": 0.2,
    "low": 0.4,
    "moderate": 0.5,
    "high": 0.6,
    "very high": 0.8,
    "highest": 1.0,
}

DEFAULT_CAT_INFLUENCE = 0.5
