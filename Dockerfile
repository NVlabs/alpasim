# Build command (run from repo root):
#   docker build -t alpasim-base .
#
# For private dependencies (requires ~/.netrc with credentials):
#   docker build --secret id=netrc,src=$HOME/.netrc -t alpasim-base .
#
# Automatically detects architecture:
#   x86_64  -> nvidia/cuda base
#   aarch64 -> NGC PyTorch base (only CUDA-enabled PyTorch source on ARM)

FROM nvidia/cuda:12.4.1-cudnn-devel-ubuntu22.04 AS base-amd64
FROM nvcr.io/nvidia/pytorch:25.08-py3 AS base-arm64
FROM nvcr.io/nvidia/k8s/dcgm-exporter:4.4.1-4.6.0-ubuntu22.04@sha256:b7a4241c608253aa829041cc3575ea57082491251a4a626bcdddc68eaf9a3101 AS dcgm-exporter
ARG TARGETARCH
FROM base-${TARGETARCH}

# The CUDA base image ships compute,utility. Use all so the GPU's JPEG
# engine is exposed; without it nvJPEG decodes half a level dark.
ENV NVIDIA_DRIVER_CAPABILITIES=all

COPY --from=ghcr.io/astral-sh/uv:0.13.0 /uv /uvx /bin/
COPY --from=dcgm-exporter /usr/bin/dcgm-exporter /usr/bin/dcgm-exporter
COPY --from=dcgm-exporter /etc/dcgm-exporter /etc/dcgm-exporter
RUN printf '%s\n' \
    'DCGM_FI_DEV_FB_TOTAL, gauge, Total framebuffer memory (in MiB).' \
    >> /etc/dcgm-exporter/default-counters.csv

ARG DEBIAN_FRONTEND=noninteractive
ARG TARGETARCH
# The aarch64 base (NGC PyTorch, Ubuntu 24.04) has no CUDA apt repository, which provides DCGM.
RUN if [ "$TARGETARCH" = arm64 ]; then \
        curl -fsSL -o /tmp/cuda-keyring.deb \
            https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2404/sbsa/cuda-keyring_1.1-1_all.deb \
        && dpkg -i /tmp/cuda-keyring.deb \
        && rm /tmp/cuda-keyring.deb; \
    fi
RUN apt-get update && apt-get install -y \
    git \
    ffmpeg \
    curl \
    build-essential \
    libgl1 \
    prometheus \
    prometheus-node-exporter \
    prometheus-process-exporter \
    datacenter-gpu-manager-4-cuda12 \
    && dcgm_lib="$(find /usr/lib /lib -name libdcgm.so.4 -print -quit)" \
    && ln -sf "$dcgm_lib" "$(dirname "$dcgm_lib")/libdcgm.so" \
    && ldconfig \
    && rm -rf /var/lib/apt/lists/*

# Install Rust toolchain (required for utils_rs maturin build)
RUN curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y
ENV PATH="/root/.cargo/bin:${PATH}"

COPY . /repo

# Configure uv
ENV UV_LINK_MODE=copy
# Expose the same canonical workspace interpreter to downstream images.
ENV UV_PROJECT_ENVIRONMENT=/repo/.venv
ENV PATH="/repo/.venv/bin:${PATH}"

# Compile protos
WORKDIR /repo/src/grpc
RUN --mount=type=secret,id=netrc,target=/root/.netrc \
    --mount=type=cache,target=/root/.cache/uv \
    sh -c 'if [ -f /root/.netrc ]; then export NETRC=/root/.netrc; fi && uv sync --frozen'
RUN uv run compile-protos --no-sync

WORKDIR /repo

RUN --mount=type=secret,id=netrc,target=/root/.netrc \
    --mount=type=cache,target=/root/.cache/uv \
    sh -c 'if [ -f /root/.netrc ]; then export NETRC=/root/.netrc; fi && uv sync --frozen --extra all --extra recipes --extra transfuser'
RUN uv run --no-sync python third_party/alpamayo-transformers5/apply_patches.py

# casadi's aarch64 wheel bundles OpenBLAS 0.3.21 built without NO_WARMUP. Its warm-up allocator
# assumes 4 KiB pages: on 64 KiB-page kernels (Lambda GB300) it unmaps the start of its own GEMM
# buffer whenever CPU contention at load makes the warm-up benchmark pick a nonzero offset, and
# MUMPS inside IPOPT then segfaults. Rebuild the same OpenBLAS with casadi's flags plus NO_WARMUP;
# controller outputs are bitwise identical.
ARG CASADI_OPENBLAS_VERSION=0.3.21
RUN if [ "$TARGETARCH" = arm64 ]; then \
        set -e; \
        casadi_dir="$(uv run --no-sync python -c 'import casadi, os; print(os.path.dirname(casadi.__file__))')"; \
        grep -aq "OpenBLAS ${CASADI_OPENBLAS_VERSION} " "$casadi_dir/libcasadi-tp-openblas.so.0"; \
        apt-get update && apt-get install -y --no-install-recommends gfortran cmake && rm -rf /var/lib/apt/lists/*; \
        curl -fsSL "https://github.com/OpenMathLib/OpenBLAS/archive/refs/tags/v${CASADI_OPENBLAS_VERSION}.tar.gz" | tar xz -C /tmp; \
        cmake -S "/tmp/OpenBLAS-${CASADI_OPENBLAS_VERSION}" -B /tmp/openblas-build \
            -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=ON -DBUILD_TESTING=OFF \
            -DTARGET=ARMV8 -DDYNAMIC_ARCH=OFF -DUSE_THREAD=OFF -DUSE_OPENMP=OFF \
            -DBUILD_SINGLE=ON -DBUILD_DOUBLE=ON -DBUILD_COMPLEX=ON -DBUILD_COMPLEX16=ON \
            -DNO_WARMUP=1; \
        cmake --build /tmp/openblas-build -j"$(nproc)"; \
        lib="$(readlink -f /tmp/openblas-build/lib/libopenblas.so)"; \
        uvx patchelf --set-soname libcasadi-tp-openblas.so.0 \
            --replace-needed libgfortran.so.5 "$(basename "$casadi_dir"/libgfortran-*.so.5*)" \
            --set-rpath '$ORIGIN' "$lib"; \
        for f in "$casadi_dir"/libcasadi-tp-openblas.so*; do cp "$lib" "$f"; done; \
        rm -rf "/tmp/OpenBLAS-${CASADI_OPENBLAS_VERSION}" /tmp/openblas-build; \
    fi

ARG PYTORCH_VERSION=2.8.0+cu128
ARG TORCH_CLUSTER_VERSION=1.6.3
ARG TORCH_SCATTER_VERSION=2.1.2
ARG TORCH_SPARSE_VERSION=0.6.18

# Install PyG compiled extensions (torch-cluster, torch-scatter, torch-sparse)
# from pre-built wheels matching the installed torch + CUDA versions. PyG publishes
# no aarch64 wheels, so aarch64 images have no transfuser driver and no CATK traffic
# model (trafficsim=catk).
RUN if [ "$TARGETARCH" = amd64 ]; then \
        PYG_WHEEL_URL="https://data.pyg.org/whl/torch-${PYTORCH_VERSION}.html" && \
        uv pip install \
            "torch-cluster==${TORCH_CLUSTER_VERSION}" \
            "torch-scatter==${TORCH_SCATTER_VERSION}" \
            "torch-sparse==${TORCH_SPARSE_VERSION}" \
            -f "$PYG_WHEEL_URL"; \
    fi

ENV UV_CACHE_DIR=/tmp/uv-cache
ENV UV_NO_SYNC=1
