# syntax=docker/dockerfile:1
# Build an amd64 image for Delta. Context comes from prepare_context.py.
FROM ghcr.io/astral-sh/uv:0.13.4@sha256:9f130421e930bfbdc563c00740466603f8723158e90297d07957c2294640262b AS uv
FROM python:3.12.11-slim-bookworm@sha256:519591d6871b7bc437060736b9f7456b8731f1499a57e22e6c285135ae657bf7 AS base
COPY pilot/provision.sh /opt/pilot/provision.sh
RUN sh /opt/pilot/provision.sh runtime
COPY --from=uv /uv /usr/local/bin/uv
ENV UV_LINK_MODE=copy UV_PYTHON_DOWNLOADS=never \
    PATH=/opt/venv/bin:$PATH PYTHONPATH=/opt/src/qsp-hpc-tools \
    PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 \
    OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1

FROM base AS build
COPY requirements.lock /opt/requirements.lock
COPY sources/ /opt/src/
COPY source-manifest.json /opt/source-manifest.json
COPY pilot/ /opt/pilot/
ARG BUILD_JOBS=4
RUN BUILD_JOBS="$BUILD_JOBS" sh /opt/pilot/provision.sh build

FROM base AS runtime
COPY --from=build /opt/venv /opt/venv
COPY --from=build /opt/src /opt/src
COPY --from=build /opt/pilot /opt/pilot
COPY --from=build /opt/source-manifest.json /opt/binary.sha256 /opt/build-packages.txt /opt/requirements.lock /opt/
RUN python /opt/pilot/container_worker.py --check
WORKDIR /tmp
ENTRYPOINT ["python", "/opt/pilot/container_worker.py"]
