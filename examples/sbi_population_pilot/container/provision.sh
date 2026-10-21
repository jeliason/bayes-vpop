#!/bin/sh
# Shared by Docker and Apptainer, so their native/Python build paths agree.
set -eu
export DEBIAN_FRONTEND=noninteractive
case "${1:?Pass runtime or build}" in
runtime)
    snapshot=20261020T000000Z
    rm -f /etc/apt/sources.list.d/debian.sources
    printf 'deb [check-valid-until=no] https://snapshot.debian.org/archive/debian/%s/ bookworm main\ndeb [check-valid-until=no] https://snapshot.debian.org/archive/debian-security/%s/ bookworm-security main\n' "$snapshot" "$snapshot" > /etc/apt/sources.list
    apt-get update
    apt-get install -y --no-install-recommends libboost-serialization1.74.0 libstdc++6 libgomp1
    rm -rf /var/lib/apt/lists/*
    ;;
build)
    apt-get update
    apt-get install -y --no-install-recommends build-essential cmake git libboost-serialization-dev
    rm -rf /var/lib/apt/lists/*
    uv venv --python /usr/local/bin/python /opt/venv
    uv pip sync --python /opt/venv/bin/python --require-hashes /opt/requirements.lock
    /opt/venv/bin/python /opt/pilot/container_worker.py --verify-sources
    git init /opt/deps/sundials
    git -C /opt/deps/sundials remote add origin https://github.com/LLNL/sundials.git
    git -C /opt/deps/sundials fetch --depth 1 origin ddf5daba8397ea89287a0fec6f1b3bc3fe6c548b
    git -C /opt/deps/sundials checkout --detach FETCH_HEAD
    git init /opt/deps/yaml-cpp
    git -C /opt/deps/yaml-cpp remote add origin https://github.com/jbeder/yaml-cpp.git
    git -C /opt/deps/yaml-cpp fetch --depth 1 origin f7320141120f720aecc4c32be25586e7da9eb978
    git -C /opt/deps/yaml-cpp checkout --detach FETCH_HEAD
    cmake -S /opt/src/qspio-pdac/cpp/sim -B /opt/src/qspio-pdac/cpp/sim/build \
        -DCMAKE_BUILD_TYPE=Release -DUSE_KLU=OFF \
        -DQSP_SIM_CORE_PREFIX=/opt/src/qsp-codegen/cpp/cmake \
        -DFETCHCONTENT_SOURCE_DIR_SUNDIALS=/opt/deps/sundials \
        -DFETCHCONTENT_SOURCE_DIR_YAML-CPP=/opt/deps/yaml-cpp
    cmake --build /opt/src/qspio-pdac/cpp/sim/build --target qsp_sim -j "${BUILD_JOBS:-4}"
    cp /opt/src/qspio-pdac/cpp/sim/build/qsp_sim /opt/qsp_sim
    rm -rf /opt/src/qspio-pdac/cpp/sim/build /opt/deps
    mkdir /opt/src/qspio-pdac/cpp/sim/build
    mv /opt/qsp_sim /opt/src/qspio-pdac/cpp/sim/build/qsp_sim
    sha256sum /opt/src/qspio-pdac/cpp/sim/build/qsp_sim > /opt/binary.sha256
    dpkg-query -W > /opt/build-packages.txt
    ;;
*) exit 2 ;;
esac
