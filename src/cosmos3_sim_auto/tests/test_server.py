# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 NVIDIA Corporation

"""Focused tests for feeding controls to a paused Cosmos sampler."""

from contextlib import nullcontext
from math import cos, radians, sin
from socket import AF_INET6, SOCK_STREAM, socket
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from alpasim_grpc.v0 import common_pb2, sensorsim_pb2
from alpasim_grpc.v0 import video_model_pb2 as video

import grpc
from cosmos3_sim_auto import server
from cosmos3_sim_auto.forecast_controls import forecast_control_request


def test_port_conflict_fails_before_loading_checkpoint(monkeypatch, tmp_path):
    """Reject an occupied TCP port before initializing the model runtime."""
    startup = Mock()
    monkeypatch.setattr(server, "init_script", startup)
    with socket(AF_INET6, SOCK_STREAM) as occupied:
        occupied.bind(("::", 0))
        occupied.listen()
        monkeypatch.setattr(
            "sys.argv",
            [
                "server",
                "--port",
                str(occupied.getsockname()[1]),
                "--control-endpoint",
                "unix:/tmp/ludus",
                "--checkpoint",
                str(tmp_path),
                "--output-dir",
                str(tmp_path),
                "--resolution",
                "480p",
                "--cadence",
                "native",
            ],
        )
        with pytest.raises(RuntimeError, match="Failed to bind"):
            server.main()

    startup.assert_not_called()


def test_controls_enter_the_sampler_in_camera_order_and_in_time(monkeypatch):
    """Advance the same sampler with two different control blocks and close its cache."""
    names = ["camera_front_wide_120fov", "camera_front_tele_30fov"]
    request = video.SessionRequest(
        camera_specs=[sensorsim_pb2.CameraSpec(logical_id=name) for name in names],
        initial_frames=[video.Image(data=b"s"), video.Image(data=b"t")],
        rig_to_camera=[common_pb2.Pose(), common_pb2.Pose()],
    )
    received = []
    closed = []

    def pixels(frames, _size):
        """Use small synthetic pixels to make view, time and input blocks observable."""
        return torch.tensor(
            [[float(frame.data[0]) / 255 for frame in view] for view in frames]
        )[:, None, :, None, None]

    def sample(_model, *, data, **_kwargs):
        """Inspect the live control slice at each resumed sampling step."""
        control, target = data.x0_tokens_vision
        control = control.view(2, 7)
        target = target.view(2, 7)
        assert target[:, 0].tolist() == pytest.approx([ord("s") / 255, ord("t") / 255])
        assert torch.count_nonzero(target[:, 1:]) == 0
        try:
            for start, end in [(0, 1), (1, 4), (4, 7)]:
                values = control[:, start:end].clone()
                received.append(values)
                yield {"vision": values.view(1, 1, -1, 1, 1)}
        finally:
            closed.append(True)

    def decode(_model, latent):
        """Return a one-frame prime and four RGB frames per generated latent."""
        count = latent.shape[2]
        rgb = latent if count == 1 else latent.repeat_interleave(4, dim=2)
        return rgb.expand(-1, 3, -1, 1, 1)

    monkeypatch.setattr(server, "_pixels", pixels)
    monkeypatch.setattr(server, "iter_rolling_transfer_ar", sample)
    monkeypatch.setattr(server, "_decode_rgb", decode)
    tokenizer = SimpleNamespace(
        use_cached_encoder=nullcontext,
        use_cached_decoder=nullcontext,
        temporal_compression_factor=4,
    )
    model = SimpleNamespace(
        config=SimpleNamespace(teacher_forcing_frames_per_chunk=3),
        tokenizer_vision_gen=tokenizer,
        tokenize_text=lambda *args, **kwargs: torch.tensor([[1, 2]]),
        encode=lambda block: block[:, :, ::4],
    )
    session = server.Cosmos3SimAutoSession(model, request, (1, 1), 7)

    try:
        for left, right, count in [(10, 11, 1), (20, 30, 12), (40, 50, 12)]:
            outputs = session.render(
                [
                    [video.Image(data=bytes([left + i])) for i in range(count)],
                    [video.Image(data=bytes([right + i])) for i in range(count)],
                ]
            )
            assert [len(view) for view in outputs] == [count, count]
            for view_steps, first in zip(received[-1], (left, right), strict=True):
                assert view_steps.tolist() == pytest.approx(
                    [(first + i) / 255 for i in range(0, count, 4)]
                )
        assert len(received) == 3
    finally:
        session.close()
    assert closed == [True]


def _pose(
    timestamp_us: int, x_local: float, yaw_deg: float = 0
) -> common_pb2.PoseAtTime:
    """Build a straight-line pose with optional local-frame yaw."""
    half_yaw = radians(yaw_deg) / 2
    return common_pb2.PoseAtTime(
        timestamp_us=timestamp_us,
        pose=common_pb2.Pose(
            vec=common_pb2.Vec3(x=x_local),
            quat=common_pb2.Quat(z=sin(half_yaw), w=cos(half_yaw)),
        ),
    )


def test_forecast_extends_only_actors_present_at_the_executed_boundary():
    """Use recent motion, ignore future samples and retain a new actor's pose."""
    request = video.VideoChunkRequest(
        session_id=video.SessionId(session_id="rollout"),
        rig_trajectory=common_pb2.Trajectory(
            poses=[_pose(100, 2, 0), _pose(200, 3, 10), _pose(300, 5, 20)]
        ),
    )
    for x_local, timestamps in [
        (10, [200, 300, 400]),
        (20, [300]),
        (30, [200]),
        (40, [400]),
    ]:
        actor = request.dynamic_state.actors.add(
            class_id=video.CAR, bbox_dims=common_pb2.AABB(size_x=4)
        )
        for i, timestamp_us in enumerate(timestamps):
            actor.trajectory.poses.append(
                _pose(timestamp_us, x_local + (i if i < 2 else 50))
            )

    forecast = forecast_control_request(request, 2)

    assert forecast.session_id == request.session_id
    rig = forecast.rig_trajectory.poses
    assert [pose.timestamp_us for pose in rig] == [400, 500]
    assert [pose.pose.vec.x for pose in rig] == pytest.approx([7, 9])
    assert [pose.pose.quat.z for pose in rig] == pytest.approx(
        [sin(radians(15)), sin(radians(20))]
    )
    actors = forecast.dynamic_state.actors
    assert [[p.pose.vec.x for p in actor.trajectory.poses] for actor in actors] == [
        [12, 13],
        [20, 20],
    ]
    assert [actor.bbox_dims.size_x for actor in actors] == [4, 4]


def test_requery_rasterizes_the_forecast_and_commits_anchored_latents(monkeypatch):
    """Deliver three RGBs per call and commit anchored state on the fourth call."""
    camera = "camera_front_wide_120fov"
    rasterized = []
    sampled_controls = []
    committed = []
    latent_windows = iter(
        ([10, 20, 30], [30, 40, 50], [60, 60, 60], [80, 80, 80], [90, 90, 90])
    )
    encoder = SimpleNamespace(_enc_cache=[])
    decoder = SimpleNamespace(_dec_cache=[0])

    def rasterize(request, timeout):
        """Encode the local pose x value into each control image byte."""
        assert timeout > 0
        positions = [int(p.pose.vec.x) for p in request.rig_trajectory.poses]
        rasterized.append(positions)
        return video.VideoChunkReturn(
            camera_outputs=[
                video.CameraOutput(
                    camera_logical_id=camera,
                    hdmap_condition_frames=[
                        video.Image(data=bytes([position])) for position in positions
                    ],
                )
            ]
        )

    def pixels(frames, size):
        """Decode synthetic rasterization outputs into one-pixel RGBs."""
        assert size == (1, 1)
        return torch.tensor([[float(f.data[0]) for f in view] for view in frames])[
            :, None, :, None, None
        ]

    def encode(pixels):
        """Write synthetic controls to the causal encoder's cache."""
        encoder._enc_cache = [*encoder._enc_cache, pixels.flatten().tolist()]
        return pixels[:, :, ::4]

    def sample(model, *, allow_vision_preview, **kwargs):
        """Expose a tentative latent block and record what commits to history."""
        assert allow_vision_preview
        yield {"vision": torch.zeros(1, 1, 1, 1, 1)}
        for _ in range(2):
            while True:
                sampled_controls.append(encoder._enc_cache[-1])
                preview = torch.tensor(next(latent_windows), dtype=torch.float32).view(
                    1, 1, 3, 1, 1
                )
                commit = yield {"vision": preview}
                if commit:
                    committed.append(preview.flatten().tolist())
                    yield {"vision": preview}
                    break

    def decode(model, latent):
        """Expand each generated latent to four frames and mutate the decoder list."""
        count = latent.shape[2]
        decoder._dec_cache[0] += 1
        rgb = latent if count == 1 else latent.repeat_interleave(4, dim=2)
        return rgb.expand(-1, 3, -1, 1, 1) / 255

    def image(frame):
        """Keep a single output byte to make the delivered RGB value observable."""
        return video.Image(data=bytes([frame[0, 0, 0]]))

    monkeypatch.setattr(server, "_pixels", pixels)
    monkeypatch.setattr(server, "_jpeg", image)
    monkeypatch.setattr(server, "iter_rolling_transfer_ar", sample)
    monkeypatch.setattr(server, "_decode_rgb", decode)
    model = SimpleNamespace(
        config=SimpleNamespace(teacher_forcing_frames_per_chunk=3),
        tokenizer_vision_gen=SimpleNamespace(
            temporal_compression_factor=4,
            model=SimpleNamespace(model=encoder),
            active_decoder=decoder,
            use_cached_encoder=nullcontext,
            use_cached_decoder=nullcontext,
        ),
        encode=encode,
        tokenize_text=lambda *args, **kwargs: torch.tensor([[1, 2]]),
    )
    controls = SimpleNamespace(
        render_video_chunk=rasterize,
        start_session=lambda request, timeout: video.SessionId(session_id="rollout"),
        close_session=lambda request, timeout: common_pb2.Empty(),
    )
    service = server.Cosmos3SimAutoService(
        model, controls, (1, 1), 7, requery_100ms=True
    )
    context = SimpleNamespace(is_active=lambda: True)
    session_id = service.start_session(
        video.SessionRequest(
            camera_specs=[sensorsim_pb2.CameraSpec(logical_id=camera)],
            initial_frames=[video.Image(data=b"\0")],
            rig_to_camera=[common_pb2.Pose()],
        ),
        context,
    )

    try:
        delivered = []
        for query in (
            [0],
            [1, 2, 3],
            [6, 7, 8],
            [11, 12, 13],
            [16, 17, 18],
            [21, 22, 23],
        ):
            response = service.render_video_chunk(
                video.VideoChunkRequest(
                    session_id=session_id,
                    rig_trajectory=common_pb2.Trajectory(
                        poses=[_pose(i * 100, i) for i in query]
                    ),
                ),
                context,
            )
            delivered.append([f.data[0] for f in response.camera_outputs[0].rgb_frames])
    finally:
        service.close_session(
            video.SessionCloseRequest(session_id=session_id.session_id), context
        )

    assert [len(call) for call in rasterized] == [1, 9, 3, 6, 3, 3, 3, 3, 9, 3]
    assert sampled_controls == [
        list(range(1, 13)),
        [1, 2, 3, *range(6, 15)],
        [1, 2, 3, 6, 7, 8, *range(11, 17)],
        [1, 2, 3, 6, 7, 8, 11, 12, 13, 16, 17, 18],
        list(range(21, 33)),
    ]
    assert delivered == [
        [0],
        [10, 10, 10],
        [20, 40, 40],
        [50, 50, 60],
        [70, 70, 70],
        [90, 90, 90],
    ]
    assert committed == [[20, 50, 70]]
    assert decoder._dec_cache == [2]
    assert len(encoder._enc_cache) == 3


class _RemoteCloseError(grpc.RpcError):
    def code(self):
        """Report a transient transport failure."""
        return grpc.StatusCode.UNAVAILABLE

    def details(self):
        """Describe the simulated control-service failure."""
        return "Ludus is temporarily unavailable"


def test_failed_remote_close_can_be_retried():
    """Block rendering after a failed close, then release it on retry."""
    controls = Mock()
    controls.close_session.side_effect = [_RemoteCloseError(), common_pb2.Empty()]
    controls.start_session.return_value = video.SessionId(session_id="rollout")
    model = Mock()
    model.config.teacher_forcing_frames_per_chunk = 3
    model.tokenizer_vision_gen.temporal_compression_factor = 4
    service = server.Cosmos3SimAutoService(model, controls, (1, 1), 7)
    context = Mock()
    context.abort.side_effect = RuntimeError
    service.start_session(
        video.SessionRequest(
            camera_specs=[
                sensorsim_pb2.CameraSpec(logical_id="camera_front_wide_120fov")
            ],
            initial_frames=[video.Image()],
            rig_to_camera=[common_pb2.Pose()],
        ),
        context,
    )
    close_request = video.SessionCloseRequest(session_id="rollout")

    with pytest.raises(RuntimeError):
        service.close_session(close_request, context)
    assert context.abort.call_args.args[0] == grpc.StatusCode.UNAVAILABLE
    with pytest.raises(RuntimeError):
        service.render_video_chunk(
            video.VideoChunkRequest(session_id=video.SessionId(session_id="rollout")),
            context,
        )
    assert context.abort.call_args.args[0] == grpc.StatusCode.FAILED_PRECONDITION
    controls.render_video_chunk.assert_not_called()

    service.close_session(close_request, context)
    service.close_session(close_request, context)
    assert controls.close_session.call_count == 2
    assert not service.sessions
