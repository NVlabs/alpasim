# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 NVIDIA Corporation

"""Actuation crosses the policy, delay, RPC, and vehicle-model boundaries."""

import math
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import AsyncMock

import numpy as np
import pytest
from alpasim_controller.mpc_controller import ControllerConfig
from alpasim_controller.server import VDCSimService
from alpasim_grpc.v0 import common_pb2 as common
from alpasim_grpc.v0 import controller_pb2_grpc
from alpasim_grpc.v0 import egodriver_pb2 as driver
from alpasim_grpc.v0 import egodriver_pb2_grpc
from alpasim_grpc.v0.controller_pb2 import VDCSessionRequest
from alpasim_grpc.v0.logging_pb2 import LogEntry
from alpasim_runtime.delay_buffer import DelayBuffer
from alpasim_runtime.events.base import EventQueue
from alpasim_runtime.events.controller import ControllerEvent
from alpasim_runtime.events.physics import PhysicsEvent, PhysicsTarget
from alpasim_runtime.events.policy import PolicyEvent
from alpasim_runtime.events.state import StepContext
from alpasim_runtime.events.step import StepEvent
from alpasim_runtime.replay_services.asl_reader import ASLReader
from alpasim_runtime.replay_services.controller_replay_service import (
    ControllerReplayService,
)
from alpasim_runtime.services.controller_service import ControllerService
from alpasim_runtime.services.driver_service import DriverService
from alpasim_runtime.services.session_configs import (
    ControllerSessionConfig,
    DriverSessionConfig,
)
from alpasim_utils.geometry import Trajectory
from alpasim_utils.logs import LogWriter
from alpasim_utils.scenario import AABB
from alpasim_utils.vehicle_parameters import SingleTrackBicycleModelParameters

import grpc


def commands(start=0, end=1_000_000, acceleration=2.0):
    return common.ActuationCommands(
        commands=[
            common.ActuationCommand(
                timestamp_us=t,
                acceleration_mps2=acceleration,
                front_steering_angle_rad=0.1,
            )
            for t in [start, end]
        ]
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "with_calibration,delay_us", [(False, 0), (True, 0), (True, 50_000)]
)
async def test_closed_loop_actuation_changes_lane_and_stops_without_mpc(
    tmp_path, rollout_state, service_bundle, monkeypatch, with_calibration, delay_us
):
    """Follow a lane 1.5 m to the left, reach cruising speed, then brake to a stop."""
    start_us = int(rollout_state.ego_trajectory.timestamps_us[-1])
    step_us = 100_000
    brake_us = start_us + 5_000_000
    end_us = brake_us + 4_000_000
    steps = range(start_us, end_us, step_us)
    lane_y = 1.5

    class ActuationDriver(egodriver_pb2_grpc.EgodriverServiceServicer):
        vehicle = None

        def start_session(self, request, context):
            self.vehicle = request.rollout_spec.vehicle
            self.issued_commands = {}
            return common.SessionRequestStatus()

        def submit_egomotion_observation(self, request, context):
            self.pose = request.trajectory.poses[-1]
            self.speed = request.dynamic_states[-1].linear_velocity.x
            return common.Empty()

        def close_session(self, request, context):
            return common.Empty()

        def drive(self, request, context):
            now = request.time_now_us
            assert self.pose.timestamp_us == now
            pose = self.pose.pose
            yaw = 2 * math.atan2(pose.quat.z, pose.quat.w)
            steering = np.clip(0.35 * (lane_y - pose.vec.y) - yaw, -0.4, 0.4)
            response = driver.DriveResponse()
            for offset_us in (0, 170_000, 1_000_000):
                target_speed = 4.0 if now + offset_us < brake_us else 0.0
                response.actuation_commands.commands.add(
                    timestamp_us=now + offset_us,
                    front_steering_angle_rad=steering,
                    acceleration_mps2=np.clip(2 * (target_speed - self.speed), -3, 2),
                )
            self.issued_commands[now] = response.actuation_commands
            return response

    def no_mpc(*args, **kwargs):
        pytest.fail("An actuation policy must not create or call MPC")

    monkeypatch.setattr("alpasim_controller.system.mpc_controllers.create", no_mpc)
    fake_driver = ActuationDriver()
    backend = VDCSimService(str(tmp_path), ControllerConfig())
    server = grpc.aio.server(ThreadPoolExecutor(max_workers=2))
    egodriver_pb2_grpc.add_EgodriverServiceServicer_to_server(fake_driver, server)
    controller_pb2_grpc.add_VDCServiceServicer_to_server(backend, server)
    port = server.add_insecure_port("127.0.0.1:0")
    await server.start()
    client = ControllerService(f"127.0.0.1:{port}")
    policy = DriverService(f"127.0.0.1:{port}")
    broadcaster = AsyncMock()
    try:
        vehicle_model_parameters = (
            SingleTrackBicycleModelParameters(wheelbase=3.2)
            if with_calibration
            else None
        )
        async with client.rollout_session(
            "s",
            broadcaster,
            ControllerSessionConfig(vehicle_model_parameters=vehicle_model_parameters),
        ):
            config = DriverSessionConfig(
                sensorsim_cameras=[],
                ego_aabb=AABB(4.5, 2.0, 1.5),
                rig_to_ego_aabb=rollout_state.ego_trajectory.last_pose,
                scene_key="test",
                vehicle_model_parameters=vehicle_model_parameters,
            )
            async with policy.rollout_session("s", broadcaster, config):
                assert (
                    fake_driver.vehicle.HasField("vehicle_model_params")
                    == with_calibration
                )
                if with_calibration:
                    assert (
                        fake_driver.vehicle.vehicle_model_params
                        == vehicle_model_parameters.to_grpc()
                    )
                service_bundle.controller = client
                service_bundle.driver = policy
                rollout_state.unbound.planner_delay_us = delay_us
                service_bundle.planner_delay_buffer = DelayBuffer(delay_us)
                rollout_state.unbound.force_gt_duration_us = 0
                rollout_state.unbound.force_gt_period = range(0)
                rollout_state.unbound.pose_reporting_interval_us = 20_000
                queue = EventQueue()
                for now in steps:
                    await PolicyEvent(
                        now, step_us, service_bundle, [], None, False, False
                    ).run(rollout_state, queue)
                    await ControllerEvent(now, step_us, service_bundle).run(
                        rollout_state, queue
                    )
                    await PhysicsEvent(
                        now, step_us, service_bundle, PhysicsTarget.EGO
                    ).run(rollout_state, queue)
                    await StepEvent(now, step_us, service_bundle).run(
                        rollout_state, queue
                    )

                actual = rollout_state.ego_trajectory
                np.testing.assert_array_equal(
                    actual.timestamps_us[actual.timestamps_us > start_us],
                    np.arange(start_us + 20_000, end_us + 1, 20_000),
                )
                cruise = actual.interpolate_pose(brake_us)
                assert cruise.vec3[0] > 12
                assert cruise.vec3[1] == pytest.approx(lane_y, abs=0.25)
                cruise_speed = actual.dynamics[
                    actual.timestamps_us == brake_us, 0
                ].item()
                assert cruise_speed == pytest.approx(4, abs=0.5)
                assert actual.last_pose.vec3[1] == pytest.approx(lane_y, abs=0.25)
                assert abs(actual.dynamics[-1, 0]) < 0.2
                entries = [
                    call.args[0] for call in broadcaster.broadcast.await_args_list
                ]
                recorded = next(
                    e.controller_session_request
                    for e in entries
                    if e.HasField("controller_session_request")
                )
                assert recorded.HasField("vehicle_model_params") == with_calibration
                assert (
                    recorded.vehicle_model_params
                    == fake_driver.vehicle.vehicle_model_params
                )
                requests = [
                    e.controller_request
                    for e in entries
                    if e.HasField("controller_request")
                ]
                responses = [
                    e.controller_return
                    for e in entries
                    if e.HasField("controller_return")
                ]
                assert len(requests) == len(responses) == len(steps)
                for request, response in zip(requests, responses, strict=True):
                    assert request.WhichOneof("command") == "actuation_commands"
                    now = request.state.timestamp_us
                    issued_us = max(start_us, now - step_us) if delay_us else now
                    assert (
                        request.actuation_commands
                        == fake_driver.issued_commands[issued_us]
                    )
                    assert (
                        response.HasField("solver_stats")
                        and response.solver_stats.solve_count == 0
                    )
    finally:
        await server.stop(None)


@pytest.mark.asyncio
@pytest.mark.parametrize("delay_us", [50_000, 100_000])
async def test_delayed_actuation_keeps_timestamps_and_values(
    rollout_state, service_bundle, mock_controller, delay_us
):
    rollout_state.unbound.force_gt_duration_us = 0
    rollout_state.unbound.planner_delay_us = delay_us
    service_bundle.planner_delay_buffer = DelayBuffer(delay_us)
    earlier = commands(start=100_000, end=300_000, acceleration=1)
    newer = commands(start=200_000, end=300_000, acceleration=3)
    for now, command in [(100_000, earlier), (200_000, newer)]:
        rollout_state.step_context = StepContext(
            step_start_us=now, target_time_us=now + 100_000, driver_command=command
        )
        await ControllerEvent(now, 100_000, service_bundle)._run_controller(
            rollout_state
        )
    assert (
        mock_controller.run_controller_and_vehicle.call_args.kwargs["command"]
        == earlier
    )


@pytest.mark.asyncio
async def test_delayed_actuation_fails_on_first_uncovered_step(
    rollout_state, service_bundle, mock_controller
):
    rollout_state.unbound.force_gt_duration_us = 0
    rollout_state.unbound.planner_delay_us = 50_000
    service_bundle.planner_delay_buffer = DelayBuffer(50_000)
    rollout_state.step_context = StepContext(
        step_start_us=100_000,
        target_time_us=200_000,
        driver_command=commands(start=100_000, end=250_000),
    )
    await ControllerEvent(100_000, 100_000, service_bundle)._run_controller(
        rollout_state
    )
    rollout_state.step_context = StepContext(
        step_start_us=200_000,
        target_time_us=300_000,
        driver_command=commands(start=200_000, end=400_000),
    )
    with pytest.raises(ValueError, match=r"\[100000, 250000\].*\[200000, 300000\]"):
        await ControllerEvent(200_000, 100_000, service_bundle)._run_controller(
            rollout_state
        )
    mock_controller.run_controller_and_vehicle.assert_awaited_once()


@pytest.mark.asyncio
async def test_force_gt_uses_recorded_reference_even_for_actuation_policy(
    rollout_state, service_bundle, mock_controller
):
    rollout_state.step_context = StepContext(
        step_start_us=200_000,
        target_time_us=300_000,
        force_gt=True,
        driver_command=commands(),
    )
    await ControllerEvent(200_000, 100_000, service_bundle)._run_controller(
        rollout_state
    )
    sent = mock_controller.run_controller_and_vehicle.call_args.kwargs
    assert sent["force_gt"]
    assert isinstance(sent["command"], Trajectory)


@pytest.mark.asyncio
async def test_controller_rejects_invalid_dynamics_at_startup(tmp_path):
    server = grpc.aio.server(ThreadPoolExecutor(max_workers=1))
    controller_pb2_grpc.add_VDCServiceServicer_to_server(
        VDCSimService(
            str(tmp_path),
            ControllerConfig(),
        ),
        server,
    )
    port = server.add_insecure_port("127.0.0.1:0")
    await server.start()
    try:
        async with grpc.aio.insecure_channel(f"127.0.0.1:{port}") as channel:
            stub = controller_pb2_grpc.VDCServiceStub(channel)
            request = VDCSessionRequest(session_uuid="s")
            request.vehicle_model_params.SetInParent()
            with pytest.raises(grpc.aio.AioRpcError) as error:
                await stub.start_session(request)
            assert error.value.code() == grpc.StatusCode.INVALID_ARGUMENT
            request.vehicle_model_params.CopyFrom(
                SingleTrackBicycleModelParameters().to_grpc()
            )
            request.vehicle_model_params.single_track_bicycle.mass_kg = -1
            with pytest.raises(grpc.aio.AioRpcError) as error:
                await stub.start_session(request)
            assert error.value.code() == grpc.StatusCode.INVALID_ARGUMENT
            request.vehicle_model_params.single_track_bicycle.mass_kg = 1500
            await stub.start_session(request)
            await stub.start_session(VDCSessionRequest(session_uuid="default"))
    finally:
        await server.stop(None)


@pytest.mark.asyncio
@pytest.mark.parametrize("has_controller_record", [False, True])
async def test_actuation_log_replays_session_parameters_without_consuming_driver_start(
    tmp_path, has_controller_record
):
    startup = driver.DriveSessionRequest(session_uuid="original")
    startup.rollout_spec.vehicle.vehicle_model_params.single_track_bicycle.wheelbase_m = (
        3.1
    )
    control = VDCSessionRequest(
        session_uuid="original",
        vehicle_model_params=SingleTrackBicycleModelParameters().to_grpc(),
    )
    path = tmp_path / "rollout.asl"
    async with LogWriter(str(path)) as writer:
        if has_controller_record:
            await writer.on_message(LogEntry(controller_session_request=control))
        await writer.on_message(LogEntry(driver_session_request=startup))
        await writer.on_message(
            LogEntry(
                driver_request=driver.DriveRequest(
                    session_uuid="original", time_now_us=100_000, time_query_us=200_000
                )
            )
        )
        await writer.on_message(
            LogEntry(driver_return=driver.DriveResponse(actuation_commands=commands()))
        )
    reader = ASLReader(str(path))
    await reader.load_exchanges()
    replay = ControllerReplayService(reader)
    control.session_uuid = "replayed"
    response = replay.start_session(control, None)
    if has_controller_record:
        assert (
            reader.get_exchange_summary()["controller.start_session"]["consumed"] == 1
        )
    assert isinstance(response, common.SessionRequestStatus)
    assert reader.get_exchange_summary()["driver.start_session"]["consumed"] == 0
    assert (
        reader.get_exchanges("driver", "drive")[0][1].actuation_commands == commands()
    )
