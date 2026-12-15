# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 NVIDIA Corporation

"""The model SDK sends actuator output without synthesizing waypoint plans."""

import threading
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from alpasim_driver.main import EgoDriverService, Session
from alpasim_driver.models import ActuationCommand, ActuationPrediction
from alpasim_grpc.v0 import common_pb2 as common
from alpasim_grpc.v0.egodriver_pb2 import DriveRequest, DriveSessionRequest
from alpasim_utils.vehicle_parameters import SingleTrackBicycleModelParameters


@pytest.mark.parametrize("has_dynamics", [False, True])
def test_sdk_actuation_prediction_exposes_dynamics_and_skips_trajectory_conversion(
    has_dynamics,
):
    request = DriveSessionRequest(session_uuid="s")
    request.rollout_spec.vehicle.available_cameras.add(logical_id="front")
    if has_dynamics:
        calibration = SingleTrackBicycleModelParameters(wheelbase=3.0)
        request.rollout_spec.vehicle.vehicle_model_params.CopyFrom(
            calibration.to_grpc()
        )
    cfg = SimpleNamespace(
        inference=SimpleNamespace(use_cameras=["front"]), rectification=None
    )
    session = Session.create(request, cfg, context_length=1)
    session.poses = [
        common.PoseAtTime(timestamp_us=90, pose=common.Pose(quat=common.Quat(w=1)))
    ]
    prediction = ActuationPrediction(
        [
            ActuationCommand(
                time_offset_us=offset_us,
                acceleration_mps2=2,
                front_steering_angle_rad=0.1,
            )
            for offset_us in (0, 25, 100)
        ]
    )
    service = EgoDriverService.__new__(EgoDriverService)
    service._sessions = {"s": session}
    service._check_frames_ready = lambda _: True
    service._worker_lifecycle_lock = threading.Lock()
    service._worker_stop = threading.Event()
    service._get_speed_and_acceleration = lambda _: (5, 0)
    service._prepare_camera_images = lambda _: {}
    service._model = SimpleNamespace(predict_batch=Mock(return_value=[prediction]))

    def process(job):
        job.result.set_result(service._run_batch([job])[0])

    service._job_queue = SimpleNamespace(put_nowait=process)
    service._convert_prediction_to_alpasim_trajectory = Mock(
        side_effect=AssertionError("Must bypass trajectory conversion")
    )
    query = DriveRequest(session_uuid="s", time_now_us=100, time_query_us=200)
    response = service.drive(query, None)
    assert response.WhichOneof("command") == "actuation_commands"
    assert response.actuation_commands == common.ActuationCommands(
        commands=[
            common.ActuationCommand(
                timestamp_us=t, acceleration_mps2=2, front_steering_angle_rad=0.1
            )
            for t in (100, 125, 200)
        ]
    )
    inputs = service._model.predict_batch.call_args.args[0][0]
    if has_dynamics:
        assert inputs.vehicle_model_params == calibration
    else:
        assert inputs.vehicle_model_params is None
    service._convert_prediction_to_alpasim_trajectory.assert_not_called()

    query.time_query_us = 201
    with pytest.raises(ValueError, match="do not cover requested interval"):
        service.drive(query, None)
