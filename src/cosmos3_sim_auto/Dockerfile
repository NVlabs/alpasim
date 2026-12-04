# syntax=docker/dockerfile:1
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 NVIDIA Corporation

ARG CUDA_IMAGE=nvidia/cuda:13.2.1-cudnn-devel-ubuntu24.04
FROM ${CUDA_IMAGE}

ARG COSMOS_CUDA_GROUP=cu130
ARG FLASHDREAMS_CUDA_GROUP=cuda13
ENV COSMOS_FRAMEWORK_REV=0822f1d1f79f0e75a249ddddcb77c929932e881e \
    FLASHDREAMS_REV=0a24875d741ad4ef446ac5ed0ada4e76b402e7db \
    UV_PYTHON_INSTALL_DIR=/opt/uv-python \
    UV_LINK_MODE=copy \
    NVIDIA_DRIVER_CAPABILITIES=compute,utility,video

RUN apt-get update && apt-get install -y --no-install-recommends \
    ca-certificates curl ffmpeg gcc g++ git git-lfs libgl1 libglib2.0-0 \
    ninja-build \
    && rm -rf /var/lib/apt/lists/*
COPY --from=ghcr.io/astral-sh/uv:0.11.29 /uv /usr/local/bin/uv

# Each upstream checkout supplies its own lockfile and CUDA dependency group.
WORKDIR /opt/flashdreams-source
RUN --mount=type=cache,target=/root/.cache/uv \
    git init -q && git fetch --depth=1 https://github.com/NVIDIA/flashdreams.git "$FLASHDREAMS_REV" \
    && GIT_LFS_SKIP_SMUDGE=1 git checkout -q --detach FETCH_HEAD \
    && UV_PROJECT_ENVIRONMENT=/opt/ludus uv sync --frozen --no-editable --python 3.12 \
        --no-default-groups --package flashdreams-omnidreams --package flashdreams --group "$FLASHDREAMS_CUDA_GROUP"

WORKDIR /opt/cosmos-source
COPY src/cosmos3_sim_auto/cosmos-framework-block-preview.patch /tmp/block-preview.patch
RUN --mount=type=cache,target=/root/.cache/uv \
    git init -q && git fetch --depth=1 https://github.com/NVIDIA/cosmos-framework.git "$COSMOS_FRAMEWORK_REV" \
    && GIT_LFS_SKIP_SMUDGE=1 git checkout -q --detach FETCH_HEAD \
    && git apply --check /tmp/block-preview.patch && git apply /tmp/block-preview.patch \
    && UV_PROJECT_ENVIRONMENT=/opt/cosmos uv sync --frozen --no-editable --python 3.13 \
        --no-default-groups --group "$COSMOS_CUDA_GROUP"

# Compile the same wire schema as AlpaSim into the Cosmos environment. The
# AlpaSim workspace wheel also includes tools with a narrower Python range.
COPY src/grpc/alpasim_grpc/v0/common.proto \
     src/grpc/alpasim_grpc/v0/sensorsim.proto \
     src/grpc/alpasim_grpc/v0/video_model.proto /tmp/wire/alpasim_grpc/v0/
RUN --mount=type=cache,target=/root/.cache/uv \
    uv pip install --python /opt/cosmos/bin/python \
        grpcio==1.78.0 grpcio-tools==1.78.0 protobuf==6.33.5 \
    && mkdir -p /opt/wire \
    && /opt/cosmos/bin/python -m grpc_tools.protoc -I/tmp/wire \
        --python_out=/opt/wire --grpc_python_out=/opt/wire /tmp/wire/alpasim_grpc/v0/*.proto

# Cosmos resolves auxiliary checkpoint assets through its own locked HF CLI.
RUN --mount=type=cache,target=/root/.cache/uv \
    UV_PROJECT_ENVIRONMENT=/opt/hf-cli uv sync --locked --no-default-groups \
        --project /opt/cosmos/lib/python3.13/site-packages/cosmos_framework/utils/hf_cli \
        --python /opt/cosmos/bin/python

WORKDIR /opt/alpasim
COPY src/cosmos3_sim_auto/*.py ./cosmos3_sim_auto/
ENV PYTHONPATH=/opt/alpasim:/opt/wire \
    IMAGINAIRE_HF_CLI_ENVIRONMENT=/opt/hf-cli \
    PYTHONUNBUFFERED=1 \
    UV_NO_SYNC=1
RUN COSMOS_TRAINING=0 COSMOS_INTERNAL=0 /opt/cosmos/bin/python -m cosmos3_sim_auto.server --help \
    && /opt/ludus/bin/python -m cosmos3_sim_auto.ludus_server --help

ENTRYPOINT ["/opt/cosmos/bin/python", "-m", "cosmos3_sim_auto.launch"]
