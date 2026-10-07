PYTHON ?= .venv/bin/python

.PHONY: test validate

# Fast deterministic/analytic regression tests; no external datasets required.
test:
	$(PYTHON) -m validation.run fast

# Fresh source snapshot, fast tests, then expensive synthetic CPU array checks.
validate:
	VPOP_LOCAL_PYTHON=$(PYTHON) bash hpc/submit-regression.sh
