# Build contexts contain source snapshots only, never synthetic or observed data.
# Override PAYLOAD/CONTEXT for another prepared campaign snapshot.
PAYLOAD ?= ../../../output/sbi-pilot/delta-benchmark/payload
CONTEXT ?= ../../../output/sbi-pilot/container-context
IMAGE ?= pdac-sbi:pilot

.PHONY: context docker check
context:
	python3 prepare_context.py $(PAYLOAD) $(CONTEXT)

docker:
	docker buildx build --platform linux/amd64 --load -t $(IMAGE) $(CONTEXT)

check:
	docker run --rm $(IMAGE) --check

# Delta (from the prepared context, within a CPU allocation):
#   apptainer build --fakeroot pdac-sbi.sif Apptainer.def
#   apptainer run pdac-sbi.sif --check
# Or submit build_delta.sbatch with absolute context and image paths.
# After validation, use delta_container.sbatch with a fresh campaign output root.
