# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 NVIDIA Corporation

"""Stateful session/timeline orchestration built on top of ``grpc.pipeline``.

``updates`` merges trajectory updates and imports no torch; ``factory`` and
``history`` build and resample CATK env data.
"""
