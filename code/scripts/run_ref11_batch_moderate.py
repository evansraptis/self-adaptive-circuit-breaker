#!/usr/bin/env python3
"""Run the ref-11 batch with the moderate stochastic profile."""

from __future__ import annotations

import os
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.run_ref11_batch import main


if __name__ == "__main__":
    os.environ.setdefault(
        "LOCUST_REF11_PROFILE_MODULE",
        "locustfile_slo_violation_stochastic_moderate",
    )
    os.environ.setdefault("LOCUST_REF11_OUTPUT_LABEL", "ref11-moderate")
    os.environ.setdefault("LOCUST_REF11_SEED_BASE", "46000")
    main()
