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
from climada_petals.engine.mcda.normalizers import VectorNormalizer

import logging
from collections.abc import Sequence
from typing import Union

import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler, Normalizer

from .category import (
    CategorySpace,
    CriteriaCategory,
)
from .constants import (
    CRITERION_DEFAULT_COLNAME,
    DATE_DEFAULT_COLNAME,
    FUTURE_DATE_DEFAULT_COLNAME,
    NO_MEASURE_DEFAULT_NAME,
    OPTIONS_DEFAULT_COLNAME,
    PRESENT_DATE_DEFAULT_COLNAME,
    DEFAULT_CAT_INFLUENCE,
)
from .criterion import Criterion
from .mcda_methods import MCDAApproach, APPROACHES

LOGGER = logging.getLogger(__name__)


class CriteriaSelected:
    def __init__(self, criteria: Sequence[Criterion]) -> None:
        self.criteria = criteria
        self._category_space = criteria[0].category_space


class CriteriaSet:
    def __init__(
        self,
        criteria: list[Criterion],
    ) -> None:
        self.criteria = criteria
        self._category_space: CategorySpace = criteria[0].category_space
        self._lambda = DEFAULT_CAT_INFLUENCE

    ############################### Display and representation ######################################

    def display(self):
        lines = []

        total_weights = self.effective_weights(non_zero_only=False)

        active = [c for c in self.criteria if total_weights[c.name] > 0]
        inactive = [c for c in self.criteria if total_weights[c.name] == 0]

        # Header
        lines.append(
            f"CriteriaSet  {len(active)} active criteria  |  {len(self.category_space.categories)} categories"
        )
        if inactive:
            lines.append(f"             {len(inactive)} inactive criteria (weight = 0)")
        lines.append("=" * 60)

        # Category weights section
        lines.append("\nCategories by category type")
        lines.append("-" * 60)
        cat_types = self.category_space.category_types
        for cat_type in sorted(t for t in cat_types if t is not None):
            cats = self.category_space.select_categories_by_type(cat_type)
            lines.append(f"  [{cat_type}]")
            for cat in sorted(cats, key=lambda c: c.name):
                bar = _weight_bar(cat.effective_weight)
                lines.append(f"    {cat.name:<30}  {bar}  {cat.effective_weight:.3f}")

        # Criteria weights section
        lines.append("\nCriteria")
        lines.append("-" * 60)
        if len(active) == 0:
            lines.append(
                "No active criteria (all weights are 0).\n"
                "Reminder: a criterion's category-derived weight is the geometric\n"
                "mean of its categories' effective weights, so it is zero if ANY\n"
                "one of its associated categories has zero weight.\n"
            )
        if len(active) > 0:
            bar_width = min(50, len(active))
            max_len = max(len(crit.name) for crit in active)
            #total_sum = sum(total_weights[c.name] for c in active)
            lines.append(f"\nCriteria name{' ' * (max_len)}Weights (lambda = {self.category_influence})")
            lines.append("-" * 13 + " " * (max_len) + "-" * 20)
            total_weights = self.effective_weights()
            for crit in sorted(active, key=lambda c: -total_weights[c.name]):
                effective = total_weights[crit.name]
                crit_w = crit.weight * (1 - self.category_influence)
                cat_w = effective - crit_w
                bar = _weight_bar(effective, width=bar_width)
                lines.append(
                    f"  {crit.name:<{max_len+4}}  "
                    f"base={crit_w:.5f}  cat={cat_w:.5f}  "
                    f"effective={effective:.5f}   "
                    f"{bar}"
                )

            lines.append("")
        print("\n".join(lines))

    ################################ Constructors ######################################

    @classmethod
    def from_risk_metrics(
        cls,
        risk_metrics: pd.DataFrame,
        category_types: list[str],
        criteria_cols: list[str],
        options_colname: str = OPTIONS_DEFAULT_COLNAME,
        excluded_value_cols=None,
        criteria_min: list[str] | None = None,
    ) -> "CriteriaSet":
        criteria_min = [] if criteria_min is None else criteria_min
        if excluded_value_cols:
            risk_metrics = risk_metrics[
                [col for col in risk_metrics.columns if col not in excluded_value_cols]
            ].copy()
        else:
            excluded_value_cols = []
        if (
            DATE_DEFAULT_COLNAME in risk_metrics.columns
            and DATE_DEFAULT_COLNAME not in category_types
        ) and risk_metrics[DATE_DEFAULT_COLNAME].nunique() > 1:
            LOGGER.info(
                f"'{DATE_DEFAULT_COLNAME}' column with more than one value found"
                f" in risk metric dataframe. Will apply default treatment:"
                f" will define a category '{PRESENT_DATE_DEFAULT_COLNAME}'"
                f" for earliest date and '{FUTURE_DATE_DEFAULT_COLNAME}'"
                " for latest one. You can make every date a category"
                f" by explicitly including the '{DATE_DEFAULT_COLNAME}'"
                " column in the category_types."
            )
            max_date = risk_metrics[DATE_DEFAULT_COLNAME].max()
            min_date = risk_metrics[DATE_DEFAULT_COLNAME].min()
            risk_metrics = risk_metrics.loc[
                risk_metrics[DATE_DEFAULT_COLNAME].isin([min_date, max_date])
            ]
            risk_metrics[DATE_DEFAULT_COLNAME] = risk_metrics[DATE_DEFAULT_COLNAME].map(
                {
                    min_date: PRESENT_DATE_DEFAULT_COLNAME,
                    max_date: FUTURE_DATE_DEFAULT_COLNAME,
                }
            )
            category_types.append(DATE_DEFAULT_COLNAME)

        cols_not_used = [
            col
            for col in risk_metrics.columns
            if col
            not in category_types
            + criteria_cols
            + [options_colname]
            + excluded_value_cols
        ]
        for col in cols_not_used:
            if risk_metrics[col].nunique() > 1:
                raise ValueError(
                    f"Column {col} is not defined as a category type or a criteria"
                    " nor is excluded. As it has more that one unique value, "
                    "I don't know how to handle it. Either add it to excluded_value_cols"
                    " if it is a criterion values column you do not want or conversely"
                    "to criteria_cols. If it is an identifier column either add it to"
                    " category_type or subselect the dataframe to have a unique value."
                )

        risk_metrics = risk_metrics[
            category_types + criteria_cols + [options_colname]
        ].copy()
        risk_metrics = risk_metrics.loc[
            risk_metrics[OPTIONS_DEFAULT_COLNAME] != NO_MEASURE_DEFAULT_NAME
        ]
        risk_metrics = risk_metrics.melt(
            id_vars=category_types + [options_colname],
            value_vars=criteria_cols,
            var_name=CRITERION_DEFAULT_COLNAME,
        )
        groups = risk_metrics.set_index(options_colname).groupby(
            category_types + [CRITERION_DEFAULT_COLNAME], as_index=False, observed=False
        )["value"]
        for gr in category_types:
            LOGGER.info(
                f"Categories found in type '{gr}': {risk_metrics[gr].astype(str).unique()}"
            )

        LOGGER.info(f"Total number of possible criteria: {len(groups)}")

        cat_space = CategorySpace()
        crits = []
        for group_name, group in groups:
            cats = [
                (str(col), str(val))
                for col, val in zip(
                    category_types + [CRITERION_DEFAULT_COLNAME], group_name
                )
            ]
            for cat in cats:
                if cat[1] not in cat_space:
                    LOGGER.debug(f"Adding category {cat}.")
                    cat_space.add_category(name=cat[1], category_type=cat[0])
            crit_fullname = f"{'-'.join(['_'.join(c) for c in cats])}"
            crits.append(
                Criterion(
                    crit_fullname,
                    categories=[cat[1] for cat in cats],
                    data=group,
                    space=cat_space,
                    obj_maximize=(all(c not in crit_fullname for c in criteria_min)),
                )
            )

        return cls(criteria=crits)

    ############################### Accessors ######################################
    @property
    def category_influence(self) -> float:
        return self._lambda

    @category_influence.setter
    def category_influence(self, /, value:float) -> None:
        if not isinstance(value, float):
            raise TypeError("Categoery influence should be a float in [0,1].")
        if value > 1. or value < 0.:
            raise ValueError("Categoery influence should be a float in [0,1].")

        self._lambda = value


    @property
    def category_space(self) -> CategorySpace:
        return self._category_space

    @property
    def category_types(self):
        return self._category_space.category_types

    @property
    def criteria(self) -> list[Criterion]:
        return self._criteria

    def get_criterion(self, name):
        for crit in self.criteria:
            if crit.name == name:
                return crit

    @property
    def criteria_names(self):
        return [crit.name for crit in self.criteria]

    @property
    def criteria_matrix(self):
        return pd.concat([crit.data for crit in self.criteria], axis=1)

    @property
    def criteria_types(self):
        return pd.Series(
            np.array([1 if crit.obj_maximize else -1 for crit in self.criteria]),
            index=self.criteria_names,
        )

    @property
    def criteria_weights(self):
        return {crit.name: crit.weight for crit in self.criteria}

    @property
    def criteria_effective_weights(self):
        return {crit.name: crit.effective_weight() for crit in self.criteria}

    @property
    def categories_weight_profile(self):
        return self.category_space.categories_weights

    @property
    def categories_effective_weights(self):
        return self._category_route_weights()

    def weights_profile(
        self, non_zero_only=True
    ) -> tuple[dict[str, float], dict[str, float]]:
        crit_weights, cat_weights = (
            self.criteria_weights,
            self.categories_weight_profile,
        )
        if non_zero_only:
            crit_weights = {
                crit: weight for crit, weight in crit_weights.items() if weight > 0
            }
            cat_weights = {
                cat: weight for cat, weight in cat_weights.items() if weight > 0
            }

        return crit_weights, cat_weights

    @property
    def selected_criteria(self):
        return list(self.effective_weights().keys())

    def effective_weights(
        self,
        non_zero_only: bool = True,
    ) -> pd.Series:
        """Compute weighted combination of base weight and category-derived weight.

        Parameters
        ----------
        categories_influence : float
            Weight given to category-derived score. Must sum to 1 with
            ``base_weight_influence``.
        base_weight_influence : float
            Weight given to the criterion's base weight.
        non_zero_only : bool
            If True (default), only criteria with non-zero total weight are returned.

        Returns
        -------
        pd.Series
            Mapping of criterion name to total weight.
        """
        base_weight_influence = 1 - self.category_influence

        weights = {
            crit.name: crit.weight * base_weight_influence
            + crit.category_effective_weight * self.category_influence
            for crit in self.criteria
        }

        if non_zero_only:
            return pd.Series({k: v for k, v in weights.items() if v > 0})

        return pd.Series(weights)

    @property
    def has_anchors(self) -> bool:
        """True if any active criterion has a user-defined bound."""
        return any(
            self.criteria[n].best_value is not None
            or self.criteria[n].worst_value is not None
            for n in self.active_criteria_matrix.columns
        )

    def get_criteria_by_category(
        self,
        categories: Union[
            "CriteriaCategory", str, list[Union["CriteriaCategory", str]]
        ],
    ) -> list["Criterion"]:
        """
        Retrieves all Criterion objects that are linked to any of the
        given categories or any of their subcategories.

        :param categories: A single CriteriaCategory/string or a list of them
                           to filter by.
        :return: A list of matching Criterion objects.
        """

        # Handle the case where a single string is passed (not a list)
        if not isinstance(categories, list):
            categories = [categories]

        matching_criteria = [
            criterion
            for criterion in self.criteria
            # Check if the criterion matches ANY category in the filter list
            if any(
                # We rely on the criterion's method which uses the recursive
                # is_descendant_of logic.
                criterion.has_category(cat)
                for cat in categories
            )
        ]

        return matching_criteria

    def _cell_of(self, criterion):
        """Tuple of the criterion's category names, one per class."""
        by_type = {cat.category_type: cat.name for cat in criterion.categories}
        return tuple(by_type[c.category_type] for c in criterion.categories)

    def _category_route_weights(self):
        """
        Category-route weights ``g_j`` with blocks defined by class signature.

        Returns
        -------
        dict of str to float
            Criterion name to ``g_j``; sums to 1 over all criteria.
        """
        blocks = {}
        for j in self.criteria:
            by_type = {c.category_type: c.name for c in j.categories}
            sig = tuple(sorted(by_type))
            blocks.setdefault(sig, {})[j.name] = tuple(by_type[t] for t in sig)

        g = {}
        for sig, members in blocks.items():
            if len(set(members.values())) < len(members):
                raise ValueError(f"More than one criterion in a cell for {sig}.")
            W = {n: self.category_space.cell_budget(c, sig) for n, c in members.items()}
            w_plus = sum(W.values())
            for n, w in W.items():
                g[n] = ( w / w_plus ) / len(blocks)  if w_plus > 0 else 0.0
        return g

    @property
    def active_criteria_matrix(self) -> pd.DataFrame:
        """Criteria matrix sub-selected for criteria with non-zero total weight.

        Returns
        -------
        pd.DataFrame
            Columns are active criterion names, index is options.
        """
        active_names = self.selected_criteria
        return self.criteria_matrix[active_names]

    def reference_matrix(self, matrix: pd.DataFrame, is_cost: pd.Series) -> pd.DataFrame:
        """
        Reference points in raw units and raw orientation.

        ``best`` is the maximum for benefit criteria and the minimum for cost
        criteria; ``worst`` is the opposite. Bounds given on a criterion
        override the observed values; a missing bound is filled from the data.

        Parameters
        ----------
        matrix : pandas.DataFrame
            Active criteria matrix, raw orientation (no negation).
        is_cost : pandas.Series of bool
            True for criteria to minimize, indexed by criterion.

        Returns
        -------
        pandas.DataFrame
            Rows ``"worst"`` and ``"best"``, one column per criterion.

        Raises
        ------
        ValueError
            If ``best`` is not better than ``worst`` for any criterion with
            an explicit bound.
        """
        lo, hi = matrix.min(), matrix.max()
        ref = pd.DataFrame(
            {
                "best": hi.where(~is_cost, lo),
                "worst": lo.where(~is_cost, hi),
            }
        ).T
        ref = ref.astype(float)

        bad = []
        for name in matrix.columns:
            crit = self.get_criterion(name)
            if crit.best_value is None and crit.worst_value is None:
                continue
            if crit.best_value is not None:
                ref.loc["best", name] = crit.best_value
            if crit.worst_value is not None:
                ref.loc["worst", name] = crit.worst_value
            sign = -1.0 if is_cost[name] else 1.0
            if sign * (ref.loc["best", name] - ref.loc["worst", name]) < 0:
                bad.append(name)
        if bad:
            raise ValueError(f"best must be better than or equal to worst for: {bad}")
        return ref

    def prepared_matrix(self, approach, scaler=None):
        """
        Scaled and oriented criteria matrix with reference points.

        Parameters
        ----------
        approach : Approach
            Approach whose scaler and cost treatment are used.
        scaler : sklearn-compatible transformer, optional
            Overrides ``approach.default_scaler``.

        Returns
        -------
        x_norm, ref_norm : pandas.DataFrame
            Oriented matrix and reference rows (``worst``, ``best``).
        """
        scaler = scaler or approach.default_scaler()
        matrix = self.active_criteria_matrix.copy()          # raw orientation, no negation
        is_cost = self.criteria_types.loc[matrix.columns] == -1

        ref = self.reference_matrix(matrix, is_cost)         # raw units; best = lowest for costs
        scaler.fit(ref)
        x_norm = pd.DataFrame(scaler.transform(matrix), index=matrix.index, columns=matrix.columns)
        ref_norm = pd.DataFrame(scaler.transform(ref), index=ref.index, columns=ref.columns)
        return approach.orient(x_norm, ref_norm, is_cost)

    def score_matrix(
        self,
        approach: MCDAApproach | str = "saw",
        scaler=None,
    ) -> pd.Series:
        """Score options using a MCDA approach.

        Parameters
        ----------
        approach : MCDAApproach or str
            Scoring method. One of ``MCDAApproach.SAW`` or ``MCDAApproach.TOPSIS``.
            Strings ``"saw"`` and ``"topsis"`` are also accepted.
        scaler : sklearn-compatible transformer, optional
            Scaler passed to ``normalized_criteria_matrix``.
            Defaults to ``MinMaxScaler()``.

        Returns
        -------
        pd.Series
            Scores indexed by option, sorted descending.
        """
        approach = APPROACHES[approach] if isinstance(approach, str) else approach
        x_norm, ref_norm = self.prepared_matrix(approach, scaler)
        w = self.effective_weights()
        w = w / w.sum()
        scores = approach.fn(x_norm.values, w.values,
                             ideal_best=ref_norm.loc["best"].values,
                             ideal_worst=ref_norm.loc["worst"].values)
        return pd.Series(scores, index=x_norm.index, name=approach.name).sort_values(ascending=False)

    ############################### Setters and co ######################################

    @criteria.setter
    def criteria(self, value, /):
        self._check_consistency(value)
        self._criteria = [crit for crit in value]

    def add_criteria(self, criteria: Criterion | list[Criterion]):
        if not isinstance(criteria, list):
            criteria = [criteria]

        # TODO: Warn duplicates
        # Overwrite?
        criteria = [c for c in criteria if c.name not in self.criteria_names]
        self.criteria = self.criteria + criteria

    def set_criterion_weight(self, name: str, weight) -> None:
        """Set the base weight of a single criterion.

        Parameters
        ----------
        name : str
            Criterion name.
        weight : float or str
            New weight value.
        """
        crit = self.get_criterion(name)
        if crit is None:
            raise KeyError(f"Criterion '{name}' not found.")
        crit.weight = weight

    def reset_criteria_weights(self) -> None:
        for crit in self.criteria:
            crit.weight = 0

    def reset_category_weights(self) -> None:
        self.category_space.reset_weights()

    def all_equal_category_weights(self) -> None:
        self.category_space.reset_weights(weight=1.0)

    def update_category_weights(self, weights: dict[str, float], reset=False) -> None:
        """Set the weight of a single category.

        Parameters
        ----------
        name : str
            Category name.
        weight : float or str
            New weight value.
        """
        if reset:
            self.reset_category_weights()

        for name, weight in weights.items():
            self.category_space.set_weight(name, weight)

    def update_weight_profile(
        self,
        criteria_weights: dict[str, float] | None = None,
        category_weights: dict[str, float] | None = None,
        reset_crit_weights: bool = False,
        reset_cat_weights: bool = False,
    ) -> None:
        """Update base weights of criteria and/or categories in one call.

        Mirrors the structure returned by ``weights_profile``. Either
        argument can be omitted to leave that side unchanged.

        Parameters
        ----------
        criteria_weights : dict[str, float], optional
            Mapping of criterion name to new base weight.
        category_weights : dict[str, float], optional
            Mapping of category name to new weight.
        """
        if reset_crit_weights:
            self.reset_criteria_weights()

        if reset_cat_weights:
            self.reset_category_weights()

        if criteria_weights is not None:
            for name, weight in criteria_weights.items():
                self.set_criterion_weight(name, weight)

        if category_weights is not None:
            self.update_category_weights(category_weights)

    ############################### Utils ######################################

    @staticmethod
    def _check_consistency(criteria):
        if not isinstance(criteria, list):
            raise TypeError("Criteria must be a list of Criterion.")

        if not all(isinstance(criterion, Criterion) for criterion in criteria):
            raise ValueError("Criteria must be a list of Criterion.")

        first_index = criteria[0].data.index.sort_values()
        mismatched_indices_info = []

        # Iterate through the criteria starting from the second element (index 1)
        for i, criterion in enumerate(criteria[1:]):
            current_index = criterion.data.index.sort_values()

            if not first_index.equals(current_index):
                # Find the specific differences (elements in one index but not the other)
                diff_1 = first_index.difference(current_index)
                diff_2 = current_index.difference(first_index)

                mismatched_indices_info.append(
                    f"Criterion {i + 1} (Name: {criterion.name if hasattr(criterion, 'name') else 'N/A'}) "
                    f"has an index mismatch with Criterion 0."
                    f"\n  -> Unique to Criterion 0: {list(diff_1)}"
                    f"\n  -> Unique to Criterion {i + 1}: {list(diff_2)}"
                )

        if mismatched_indices_info:
            infos = "\n".join(mismatched_indices_info)
            raise ValueError(
                "All criteria must have the same index (options) to be combined."
                f"\n\nDetails of Mismatches:\n\n{infos}"
            )

        if not all(criteria[0].space is criterion.space for criterion in criteria):
            raise ValueError("Criteria must share the same space of categories.")

    ############################### Just for fun ######################################

    @staticmethod
    def make_me_a_coffee() -> None:
        """Print an ASCII art coffee cup."""
        print(
            r"""
                      (
                        )     (
                 ___...(-------)-....___
             .-""       )    (          ""-.
       .-'``'|-._             )         _.-|
      /  .--.|   `""---...........---""`   |
     /  /    |                             |
     |  |    |                             |
      \  \   |                             |
       `\ `\ |       COFFEE                |
         `\ `|                             |
         _/ /\                             /
        (__/  \                           /
     _..---""` \                         /`""---.._
  .-'           \                       /          '-.
 :               `-.__             __.-'              :
 :                  ) ""---...---"" (                 :
  '._               `"--...___...--"`              _.'
    \""--..__                              __..--""/
     '._     \"""----.....______.....----\"""     _.'
        `""--..,,_____            _____,,..--""`
                      `\"""----\"""`

            Joan G. Stark (Spunk)
            """
        )

    @staticmethod
    def make_me_a_tea() -> None:
        """Print an ASCII art tea cup."""
        print(
            r"""
                      (
                        )     (
                 ___...(-------)-....___
             .-""       )    (          ""-.
       .-'``'|-._             )         _.-|
      /  .--.|   `""---...........---""`   |
     /  /    |                             |
     |  |    |                             |
      \  \   |                             |
       `\ `\ |           TEA               |
         `\ `|                             |
         _/ /\                             /
        (__/  \                           /
     _..---""` \                         /`""---.._
  .-'           \                       /          '-.
 :               `-.__             __.-'              :
 :                  ) ""---...---"" (                 :
  '._               `"--...___...--"`              _.'
    \""--..__                              __..--""/
     '._     \"""----.....______.....----\"""     _.'
        `""--..,,_____            _____,,..--""`
                      `\"""----\"""`

            Joan G. Stark (Spunk)
            """
        )

    @staticmethod
    def make_world_peace() -> None:
        """Print something witty instead of solving world peace."""
        print(
            "World peace requires consensus on weights nobody agrees on —\n"
            "try `update_weight_profile()` first, it's more tractable."
        )


def _weight_bar(weight: float, width: int = 8) -> str:
    """ASCII progress bar for a weight in [0, 1].

    Parameters
    ----------
    weight : float
        Value in [0, 1].
    width : int
        Total bar characters.

    Returns
    -------
    str
        e.g. ``[██░░░░░░]``
    """
    filled = round(weight * width)
    return "[" + "█" * filled + "░" * (width - filled) + "]"
