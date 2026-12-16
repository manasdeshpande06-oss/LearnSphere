"""Shared pytest configuration keeping existing test fixtures isolated and fast."""

import os

# Disable automatic sample PDF embedding on /api/auth/demo during default offline tests;
# dedicated Phase 4 tests explicitly test DEMO_SEED_SAMPLE=true.
os.environ.setdefault("DEMO_SEED_SAMPLE", "false")

