"""Results for explicit fitting without selection or validation workloads."""

from dataclasses import dataclass, field
from typing import Any

import pandas as pd


@dataclass
class FullFitResult:
    """One explicit production fit, including required preparation and delivery.

    ``seconds`` excludes processor construction, evaluation masks/OOF, quality
    scoring, serialization and plotting. Model-required internal work remains.
    """

    frame: pd.DataFrame
    seconds: float
    method: str
    implementation: str
    audit: dict[str, Any]
    stages: dict[str, pd.DataFrame] = field(default_factory=dict)
