#!/usr/bin/env python3
"""Run the stochastic comparison batch with the moderate stochastic profile."""

from __future__ import annotations

import sys
import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.run_slo_violation_batch_stochastic import main


if __name__ == "__main__":
    os.environ.setdefault(
        "LOCUST_BATCH_PROFILE_MODULE",
        "locustfile_slo_violation_stochastic_moderate",
    )
    os.environ.setdefault("LOCUST_BATCH_OUTPUT_LABEL", "stochastic-moderate")
    os.environ.setdefault("LOCUST_BATCH_SEED_BASE", "44000")
    main()
