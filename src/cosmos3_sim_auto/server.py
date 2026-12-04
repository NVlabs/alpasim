# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 NVIDIA Corporation

"""Serve Cosmos Sim-Auto over AlpaSim's video-model RPCs."""

from __future__ import annotations

import argparse
import logging
from collections.abc import Generator, Sequence
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, closing
from io import BytesIO
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from alpasim_grpc.v0 import common_pb2
from alpasim_grpc.v0 import video_model_pb2 as video
from alpasim_grpc.v0 import video_model_pb2_grpc
from cosmos_framework.data.generator.multiview.camera_attributes import (
    CAMERA_VIEW_MAPPING,
)
from cosmos_framework.data.generator.sequence_packing import SequencePlan
from cosmos_framework.inference.args import OmniSetupOverrides
from cosmos_framework.inference.common.init import init_script
from cosmos_framework.inference.multiview_causal import (
    _causal_rgb_system_prompt,
    _decode_rgb,
    _prepare_ar_vision_chunk_for_decode,
)
from cosmos_framework.model.generator.omni_mot_causal_model import OmniMoTCausalModel
from cosmos_framework.model.generator.utils.data_and_condition import (
    GenerationDataClean,
)
from cosmos_framework.model.generator.utils.rolling_kv.rolling_transfer_ar import (
    iter_rolling_transfer_ar,
)
from PIL import Image

import grpc
from cosmos3_sim_auto.forecast_controls import forecast_control_request

logger = logging.getLogger(__name__)


def _pixels(
    frames: Sequence[Sequence[video.Image]], size: tuple[int, int]
) -> torch.Tensor:
    """Decode per-view images to [V,3,T,H,W] pixels in [-1, 1]."""
    views = []
    for view in frames:
        pixels = []
        for frame in view:
            if frame.format not in (video.JPEG, video.PNG):
                raise ValueError(
                    f"Expected JPEG or PNG, got image format {frame.format}"
                )
            with Image.open(BytesIO(frame.data)) as image:
                pixels.append(
                    np.asarray(
                        image.convert("RGB").resize(size, Image.Resampling.BILINEAR)
                    )
                )
        views.append(np.stack(pixels))
    return (
        torch.from_numpy(np.stack(views)).permute(0, 4, 1, 2, 3).cuda().float() / 127.5
        - 1
    )


def _jpeg(frame: np.ndarray) -> video.Image:
    """Encode one uint8 HWC RGB frame."""
    buffer = BytesIO()
    Image.fromarray(frame).save(buffer, format="JPEG", quality=90)
    return video.Image(data=buffer.getvalue(), format=video.JPEG)


class Cosmos3SimAutoSession:
    """Own the rolling transformer and VAE caches for one rollout."""

    def __init__(
        self,
        model: OmniMoTCausalModel,
        request: video.SessionRequest,
        size: tuple[int, int],
        max_latents: int,
        requery_100ms: bool = False,
    ) -> None:
        """Keep the recorded camera seed and initialize per-rollout model state.

        Args:
            model: Loaded causal Sim-Auto checkpoint.
            request: Camera calibration, seed images and sampling options.
            size: Model input width and height in pixels.
            max_latents: Total latent capacity per camera for the rollout.
            requery_100ms: Preview three-frame windows within each native block.
        """
        self.model = model
        self.request = request
        self.size = size
        self.max_latents = max_latents
        self.names = [camera.logical_id for camera in request.camera_specs]
        if not self.names or len(set(self.names)) != len(self.names):
            raise ValueError("Expected unique camera logical IDs")
        if len(self.names) != len(request.initial_frames) or len(self.names) != len(
            request.rig_to_camera
        ):
            raise ValueError("Every camera needs an initial image and extrinsics")
        self.camera_ids = [CAMERA_VIEW_MAPPING[name] for name in self.names]
        self.active_controls: torch.Tensor | None = None
        self.preview_latents: torch.Tensor | None = None
        self.requery_100ms = requery_100ms
        self.native_frames = (
            model.tokenizer_vision_gen.temporal_compression_factor
            * model.config.teacher_forcing_frames_per_chunk
        )
        if requery_100ms and self.native_frames != 12:
            raise ValueError("100 ms re-query requires twelve-frame native blocks")
        self.cache = ExitStack()
        self.latent_cursor = 0
        self.sampler: Generator[dict[str, torch.Tensor], bool | None, None] | None = (
            None
        )
        self.control: torch.Tensor | None = None
        self.closing = False

    def close(self) -> None:
        """Release the sampler and both causal VAE caches."""
        self.closing = True
        self.cache.close()
        self.sampler = None
        self.control = None
        self.active_controls = None
        self.preview_latents = None

    def _start(self, pixels: torch.Tensor) -> None:
        """Prime a native stream with the recorded image and the first control."""
        model = self.model
        seed_pixels = _pixels(
            [[frame] for frame in self.request.initial_frames], self.size
        )
        encoded = model.encode(seed_pixels)
        views, channels, _, height, width = encoded.shape
        self.cache.enter_context(model.tokenizer_vision_gen.use_cached_encoder())
        self.cache.enter_context(model.tokenizer_vision_gen.use_cached_decoder())
        self.control = encoded.new_zeros(
            (1, channels, views * self.max_latents, height, width)
        )
        target = torch.zeros_like(self.control)
        target[:, :, :: self.max_latents] = encoded[:, :, 0].permute(1, 0, 2, 3)

        ids = torch.tensor(self.camera_ids, device=encoded.device)
        data = GenerationDataClean(
            batch_size=1,
            is_image_batch=False,
            x0_tokens_vision=[self.control, target],
            fps_vision=torch.tensor([30.0], device=encoded.device),
            num_vision_items_per_sample=[2],
            num_views_per_vision_item=[views, views],
            vision_view_ids=[ids, ids],
            control_weights=[[1.0]],
        )
        plan = SequencePlan(
            has_text=True,
            has_vision=True,
            condition_frame_indexes_vision=[0],
            share_vision_temporal_positions=True,
            text_view_ids=list(range(views)),
        )
        caption = (
            self.request.text_prompt.positive
            or "A forward-facing vehicle camera records a drive."
        )
        captions = [caption] * views
        system_prompt = _causal_rgb_system_prompt(captions)
        tokens = [
            model.tokenize_text(text, system_prompt=system_prompt)[0].tolist()
            for text in captions
        ]
        self._encode_controls(pixels[:, :, :1])
        self.sampler = self.cache.enter_context(
            closing(
                iter_rolling_transfer_ar(
                    model,
                    plans=[plan],
                    data=data,
                    conditional_text=tokens,
                    unconditional_text=None,
                    guidance=1.0,
                    seed=int(self.request.random_seed) or 1,
                    num_steps=4,
                    shift=5.0,
                    sampler_mode="distilled",
                    allow_vision_preview=self.requery_100ms,
                )
            )
        )

    def _encode_controls(self, pixels: torch.Tensor) -> None:
        """Write only the incoming controls into the camera-major latent buffer."""
        encoded = self.model.encode(pixels)
        assert self.control is not None
        views, channels, steps, height, width = encoded.shape
        start = self.latent_cursor
        end = start + steps
        capacity = self.control.shape[2] // views
        if end > capacity:
            raise ValueError(f"Rollout exceeds the configured {capacity} latent frames")
        storage = self.control.view(channels, views, capacity, height, width)
        storage[:, :, start:end] = encoded.permute(1, 0, 2, 3, 4)
        self.latent_cursor = end

    def forecast_frame_count(self, incoming: int) -> int:
        """Determine the forecast tail for the next request.

        Args:
            incoming: Number of executed controls in the incoming request.

        Returns:
            The number of missing frames in the active block, or zero for native
            sampling, the initial request or a complete block.

        Raises:
            ValueError: A 100 ms request has the wrong executed frame count.
        """
        if not self.requery_100ms:
            return 0
        expected = 1 if self.sampler is None else 3
        if incoming != expected:
            raise ValueError(
                f"100 ms re-query expected {expected} controls, got {incoming}"
            )
        if self.sampler is None:
            return 0
        active = 0 if self.active_controls is None else self.active_controls.shape[2]
        return self.native_frames - active - incoming

    @torch.no_grad()
    def render(
        self,
        frames: Sequence[Sequence[video.Image]],
        forecast_frames: Sequence[Sequence[video.Image]] | None = None,
    ) -> list[list[video.Image]]:
        """Decode the RGB observations corresponding to the executed controls.

        Args:
            frames: Rasterized executed controls for each camera, ordered by time.
            forecast_frames: Rasterized motion forecast for the rest of the block,
                provided for incomplete 100 ms blocks.

        Returns:
            Per-camera JPEGs for the executed controls in this request.
        """
        if len(frames) != len(self.names):
            raise ValueError("Expected controls for every configured camera")
        count = len(frames[0])
        if count == 0 or any(len(view) != count for view in frames):
            raise ValueError("Each view needs the same nonempty control block")
        forecast_count = self.forecast_frame_count(count)
        expected_lengths = [forecast_count] * len(frames) if forecast_count else []
        forecast_lengths = [len(view) for view in forecast_frames or ()]
        if forecast_lengths != expected_lengths:
            raise ValueError(f"Expected {forecast_count} forecast controls per camera")
        pixels = _pixels(frames, self.size)
        if self.requery_100ms and self.sampler is not None:
            forecast = _pixels(forecast_frames, self.size) if forecast_frames else None
            decoded = self._requery(pixels, forecast)
        else:
            decoded = self._render_block(pixels)
        rgb = decoded.mul(255).round().byte().permute(0, 2, 3, 4, 1).cpu().numpy()
        return [[_jpeg(frame) for frame in view] for view in rgb]

    def _requery(
        self, pixels: torch.Tensor, forecast: torch.Tensor | None
    ) -> torch.Tensor:
        """Redraw the active block while anchoring latents behind its delivery boundary."""
        assert self.sampler is not None
        offset = 0 if self.active_controls is None else self.active_controls.shape[2]
        active = (
            pixels
            if self.active_controls is None
            else torch.cat((self.active_controls, pixels), dim=2)
        )
        count = active.shape[2]
        control = active if forecast is None else torch.cat((active, forecast), dim=2)
        tokenizer = self.model.tokenizer_vision_gen
        encoder, decoder = tokenizer.model.model, tokenizer.active_decoder
        enc_cache, dec_cache, cursor = (
            encoder._enc_cache,
            decoder._dec_cache,
            self.latent_cursor,
        )
        if forecast is not None:
            # Streaming encode replaces its list. Decode mutates its list entries.
            decoder._dec_cache = list(dec_cache)
        try:
            self._encode_controls(control)
            preview = self.sampler.send(False) if offset else next(self.sampler)
            latent = _prepare_ar_vision_chunk_for_decode(
                preview["vision"], sample_n_views=len(self.names)
            )
            if offset:
                assert self.preview_latents is not None
                latent = latent.clone()
                full, partial = divmod(offset, tokenizer.temporal_compression_factor)
                latent[:, :, :full].copy_(self.preview_latents[:, :, :full])
                if partial:
                    latent[:, :, full].lerp_(self.preview_latents[:, :, full], 0.5)
                # The sampler commits the clean, anchored latents to transformer history.
                packed = preview["vision"][0]
                packed.copy_(latent.permute(1, 0, 2, 3, 4).reshape_as(packed))
            rgb = _decode_rgb(self.model, latent)
            if rgb.shape[2] != self.native_frames or not torch.isfinite(rgb).all():
                raise RuntimeError("Invalid RGB returned by the active block")
            if forecast is None:
                self.sampler.send(True)
                self.preview_latents = None
            else:
                self.preview_latents = latent.clone()
        finally:
            if forecast is not None:
                encoder._enc_cache, decoder._dec_cache = enc_cache, dec_cache
                self.latent_cursor = cursor
        self.active_controls = active if forecast is not None else None
        return rgb[:, :, offset:count]

    def _render_block(self, pixels: torch.Tensor) -> torch.Tensor:
        """Decode the requested native blocks, including any clean history prefix."""
        count = pixels.shape[2]
        first = self.sampler is None
        generated_count = count - int(first)
        num_chunks, remainder = divmod(generated_count, self.native_frames)
        if remainder:
            raise ValueError(
                f"Control block of {count} frames does not align with the model's latent chunks"
            )

        outputs = []
        if first:
            self._start(pixels)
        if generated_count:
            self._encode_controls(pixels[:, :, int(first) :])
        assert self.sampler is not None
        for _ in range(num_chunks + int(first)):
            latent = _prepare_ar_vision_chunk_for_decode(
                next(self.sampler)["vision"], sample_n_views=len(self.names)
            )
            decoded = _decode_rgb(self.model, latent)
            if not torch.isfinite(decoded).all():
                raise FloatingPointError("Cosmos decoded nonfinite RGB")
            outputs.append(decoded)
        decoded = torch.cat(outputs, dim=2)
        if decoded.shape[2] != count:
            raise RuntimeError(
                f"Cosmos returned {decoded.shape[2]} frames for {count} controls"
            )
        return decoded


class Cosmos3SimAutoService(video_model_pb2_grpc.WorldModelServiceServicer):
    """Connect a calibrated WSM renderer and the Sim-Auto session to AlpaSim."""

    def __init__(
        self,
        model: OmniMoTCausalModel,
        controls: video_model_pb2_grpc.WorldModelServiceStub,
        size: tuple[int, int],
        max_latents: int,
        requery_100ms: bool = False,
    ) -> None:
        """Share one loaded model across sequential rollout sessions.

        Args:
            model: Loaded causal Sim-Auto checkpoint.
            controls: Connection to the Ludus control service.
            size: Model input width and height in pixels.
            max_latents: Total latent capacity per camera for the rollout.
            requery_100ms: Enable the three-frame request cadence.
        """
        self.model = model
        self.controls = controls
        self.size = size
        self.max_latents = max_latents
        self.requery_100ms = requery_100ms
        self.sessions: dict[str, Cosmos3SimAutoSession] = {}

    def get_version(
        self, request: common_pb2.Empty, context: grpc.ServicerContext
    ) -> common_pb2.VersionId:
        """Identify Sim-Auto and report the shared video-model wire version.

        Args:
            request: Empty version query.
            context: gRPC call context.

        Returns:
            Sim-Auto's identifier and the Ludus API version.
        """
        controls_version: common_pb2.VersionId = self.controls.get_version(
            request, timeout=10
        )
        return common_pb2.VersionId(
            version_id="cosmos3-nano-sim-auto",
            grpc_api_version=controls_version.grpc_api_version,
        )

    def start_session(
        self, request: video.SessionRequest, context: grpc.ServicerContext
    ) -> video.SessionId:
        """Create matching sessions in Ludus and Sim-Auto.

        Args:
            request: Map, camera calibration, seed frames and sampling options.
            context: gRPC call context for validation and cancellation.

        Returns:
            The shared rollout handle.
        """
        for session_id, session in tuple(self.sessions.items()):
            if session.closing:
                try:
                    self._release(session_id)
                except grpc.RpcError as error:
                    context.abort(error.code(), error.details())
        if self.sessions:
            context.abort(
                grpc.StatusCode.RESOURCE_EXHAUSTED, "Renderer already owns a rollout"
            )
        try:
            session = Cosmos3SimAutoSession(
                self.model,
                request,
                self.size,
                self.max_latents,
                requery_100ms=self.requery_100ms,
            )
        except (KeyError, ValueError) as error:
            context.abort(grpc.StatusCode.INVALID_ARGUMENT, str(error))
        try:
            session_id: video.SessionId = self.controls.start_session(
                request, timeout=120
            )
        except grpc.RpcError as error:
            context.abort(error.code(), error.details())
        self.sessions[session_id.session_id] = session
        if not context.is_active():
            try:
                self._release(session_id.session_id)
            except Exception:
                logger.exception("Cleanup failed for session %s", session_id.session_id)
            context.abort(grpc.StatusCode.CANCELLED, "Start-session call ended")
        return session_id

    def render_video_chunk(
        self, request: video.VideoChunkRequest, context: grpc.ServicerContext
    ) -> video.VideoChunkReturn:
        """Rasterize controls and return RGB at the requested executed timestamps.

        Args:
            request: The rollout handle and executed trajectories.
            context: gRPC call context for input and renderer errors.

        Returns:
            Per-camera RGB, plus executed control images when requested for debug.
        """
        session_id = request.session_id.session_id
        session = self.sessions.get(session_id)
        if session is None:
            context.abort(grpc.StatusCode.NOT_FOUND, "Unknown renderer session")
        if session.closing:
            context.abort(
                grpc.StatusCode.FAILED_PRECONDITION, "Renderer session is closing"
            )
        try:
            start = perf_counter()
            count = len(request.rig_trajectory.poses)
            debug = session.request.debug_options
            forecast_count = (
                0
                if debug.skip_video_generation
                else session.forecast_frame_count(count)
            )
            forecast_frames = (
                self._rasterize(
                    forecast_control_request(request, forecast_count), session.names
                )
                if forecast_count
                else None
            )
            frames = self._rasterize(request, session.names)
            control_end = perf_counter()
            rgb = (
                [()] * len(frames)
                if debug.skip_video_generation
                else session.render(frames, forecast_frames)
            )
            logger.info(
                "Sim-Auto chunk session=%s frames=%d control_ms=%.1f generation_ms=%.1f",
                session_id,
                count,
                1000 * (control_end - start),
                1000 * (perf_counter() - control_end),
            )
            return video.VideoChunkReturn(
                camera_outputs=[
                    video.CameraOutput(
                        camera_logical_id=name,
                        rgb_frames=images,
                        hdmap_condition_frames=(
                            control
                            if debug.return_hdmap_frames or debug.skip_video_generation
                            else ()
                        ),
                    )
                    for name, images, control in zip(
                        session.names, rgb, frames, strict=True
                    )
                ]
            )
        except Exception as error:
            logger.exception("Sim-Auto chunk failed for session %s", session_id)
            try:
                self._release(session_id)
            except Exception:
                logger.exception("Cleanup failed for session %s", session_id)
            if isinstance(error, grpc.RpcError):
                context.abort(error.code(), error.details())
            context.abort(grpc.StatusCode.INTERNAL, str(error))

    def _rasterize(
        self, request: video.VideoChunkRequest, camera_names: Sequence[str]
    ) -> list[Sequence[video.Image]]:
        """Return one rasterized control for each requested pose and camera."""
        controls: video.VideoChunkReturn = self.controls.render_video_chunk(
            request, timeout=120
        )
        by_camera = {
            camera.camera_logical_id: camera.hdmap_condition_frames
            for camera in controls.camera_outputs
        }
        frames = [by_camera[name] for name in camera_names]
        count = len(request.rig_trajectory.poses)
        if any(len(view) != count for view in frames):
            raise ValueError(f"Expected exactly {count} WSM frames per camera")
        return frames

    def _release(self, session_id: str) -> None:
        """Release both services' resources and retain the handle for a retry."""
        session = self.sessions.get(session_id)
        if session is None:
            return
        session.close()
        self.controls.close_session(
            video.SessionCloseRequest(session_id=session_id), timeout=30
        )
        del self.sessions[session_id]

    def close_session(
        self, request: video.SessionCloseRequest, context: grpc.ServicerContext
    ) -> common_pb2.Empty:
        """Release the Sim-Auto caches and Ludus map for a rollout.

        Args:
            request: Handle of the rollout to close.
            context: gRPC call context for Ludus errors.

        Returns:
            An acknowledgement, including when the rollout was already closed.
        """
        try:
            self._release(request.session_id)
        except grpc.RpcError as error:
            context.abort(error.code(), error.details())
        return common_pb2.Empty()


def main() -> None:
    """Load the pinned release and serve one active rollout per GPU."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--control-endpoint", required=True)
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--resolution", choices=("480p", "720p"), required=True)
    parser.add_argument("--cadence", choices=("native", "requery"), required=True)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    size = (832, 480) if args.resolution == "480p" else (1280, 720)
    rpc_options = (
        ("grpc.max_send_message_length", 128 << 20),
        ("grpc.max_receive_message_length", 128 << 20),
    )
    with (
        grpc.insecure_channel(args.control_endpoint, options=rpc_options) as channel,
        ThreadPoolExecutor(max_workers=1) as executor,
    ):
        server = grpc.server(executor, options=rpc_options)
        server.add_insecure_port(f"[::]:{args.port}")
        grpc.channel_ready_future(channel).result(timeout=120)
        init_script()
        setup = OmniSetupOverrides(
            checkpoint_path=str(args.checkpoint),
            output_dir=args.output_dir,
            cp_size=1,
            cfgp_size=1,
            dp_shard_size=1,
            dp_replicate_size=1,
            # The renderer supplies raw camera observations to the driving policy.
            guardrails=False,
            use_torch_compile=False,
            use_cuda_graphs=False,
            diffusion_cache=False,
        ).build_setup()
        model: OmniMoTCausalModel = setup.get_inference_cls().create(setup).model.eval()
        if (
            not model.config.rolling_kv_cache_chunks
            or not model.config.fixed_step_sampler_config
        ):
            raise ValueError("Use a distilled Sim-Auto checkpoint with rolling history")
        service = Cosmos3SimAutoService(
            model,
            video_model_pb2_grpc.WorldModelServiceStub(channel),
            size,
            max_latents=180,
            requery_100ms=args.cadence == "requery",
        )
        video_model_pb2_grpc.add_WorldModelServiceServicer_to_server(service, server)
        server.start()
        logger.info(
            "Sim-Auto ready on port %s, WSM renderer at %s",
            args.port,
            args.control_endpoint,
        )
        server.wait_for_termination()


if __name__ == "__main__":
    main()
