# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 NVIDIA Corporation

"""Command selection and trajectory wire compatibility."""

import pytest
from alpasim_grpc.v0 import common_pb2, controller_pb2, egodriver_pb2
from google.protobuf import descriptor_pb2, descriptor_pool, message_factory


@pytest.mark.parametrize(
    "message_type,trajectory_field,field_number",
    [
        (egodriver_pb2.DriveResponse, "trajectory", 2),
        (controller_pb2.RunControllerAndVehicleModelRequest, "planned_trajectory_in_rig", 3),
    ],
)
def test_legacy_trajectory_is_wire_compatible_and_commands_are_exclusive(
    message_type, trajectory_field, field_number
):
    pool = descriptor_pool.DescriptorPool()
    pool.AddSerializedFile(common_pb2.DESCRIPTOR.serialized_pb)
    descriptor = descriptor_pb2.FileDescriptorProto(
        name="legacy.proto", package="legacy", syntax="proto3",
        dependency=[common_pb2.DESCRIPTOR.name],
    )
    legacy = descriptor.message_type.add(name="Request")
    legacy.field.add(
        name=trajectory_field, number=field_number,
        type=descriptor_pb2.FieldDescriptorProto.TYPE_MESSAGE,
        type_name=".common.Trajectory",
    )
    pool.Add(descriptor)
    legacy_type = message_factory.GetMessageClass(pool.FindMessageTypeByName("legacy.Request"))
    old = legacy_type()
    getattr(old, trajectory_field).poses.add(timestamp_us=123)
    current = message_type.FromString(old.SerializeToString())
    assert current.WhichOneof("command") == trajectory_field
    assert getattr(current, trajectory_field).poses[0].timestamp_us == 123
    assert legacy_type.FromString(current.SerializeToString()) == old

    current.actuation_commands.commands.add(timestamp_us=123, acceleration_mps2=1)
    assert current.WhichOneof("command") == "actuation_commands"
    assert not current.HasField(trajectory_field)
    getattr(current, trajectory_field).CopyFrom(common_pb2.Trajectory())
    assert current.WhichOneof("command") == trajectory_field
    assert not current.HasField("actuation_commands")


def test_optional_vehicle_model_is_shared_with_driver():
    request = controller_pb2.VDCSessionRequest(session_uuid="s")
    assert not request.HasField("vehicle_model_params")
    request.vehicle_model_params.single_track_bicycle.wheelbase_m = 3.1
    vehicle = egodriver_pb2.DriveSessionRequest().rollout_spec.vehicle
    vehicle.vehicle_model_params.CopyFrom(request.vehicle_model_params)
    assert vehicle.vehicle_model_params.WhichOneof("model") == "single_track_bicycle"
