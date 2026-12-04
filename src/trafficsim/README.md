# alpasim-trafficsim

Traffic gRPC service for AlpaSim. The runtime starts a session with logged ego
and agent trajectories, then calls `simulate` to get closed-loop contender
trajectory updates. `model` selects the traffic model: `catk` (default) runs
the CATK world model on the USDZ scene, `track_idm` runs the track-based
intelligent driver model on the CPU.

## Service Flow

- `start_session` loads the requested USDZ scene, builds CATK env data, and
  seeds `SessionState.closed_loop_trajectories` from logged trajectories.
- Requests at or before `handover_time_us` use logged replay.
- Requests after handover resample the latest closed-loop history into a CATK
  input window, condition CATK on ego future poses, run world-model inference,
  and return contender updates at the requested timestamp plus available
  forecast points.
- CATK must produce predictions after handover. If inference cannot produce
  actions, `simulate` returns `FAILED_PRECONDITION` rather than fabricating a
  static fallback.

## Track-based IDM

With `model: track_idm` every non-ego object keeps its logged path and only its
speed changes: undisturbed agents replay the log pose for pose; vehicles and
riders brake under the intelligent driver model when their 1.5 s plan would
overlap another object's plan (the ego is predicted at constant velocity) and
re-converge onto the log afterwards along a quintic anchored to an end time.
Agents off their reference also keep a time headway: their plan may not reach
where a partner was `track_idm.headway_s` earlier. Two replaying objects whose
logged boxes already touch (articulated vehicles, tight queues) are not a
conflict. The service needs no scene data, map or model weights; the wizard
group `trafficsim=track_idm` runs it as one CPU container. Requests at or before
`handover_time_us` replay the log; later requests must advance by exactly one
`track_idm.time_step_us` from the previous query (the handover, if none was served), which the wizard sets from the runtime control
timestep.

## Layout

```text
alpasim_trafficsim/
  grpc/
    catk_trafficsim.py     # Hydra entrypoint and gRPC server bootstrap
    factory.py             # Traffic model switch: the servicer of the configured model
    servicer.py            # TrafficService request routing and session registry
    catk_servicer.py       # CATK session: USDZ scene, map preprocessing, inference
    track_idm_servicer.py  # Track-based IDM session (no scene data)
    catk_predictor.py      # CATK inference and prediction post-processing
    session/               # SessionState construction and trajectory history
    pipeline/              # Env-data transforms and response building
  track_idm/               # Track geometry, convergence profile, IDM, conflicts
  catk/
    scene_adapter.py       # USDZ scene to CATK env data
    map_adapter.py         # Vector map conversion
    model_adapter.py       # CATK world-model wrapper
    env_data_adapter.py    # Env data to SMART tensors
    smart/                 # SMART model implementation
  config/server.yaml
```

## Run

For local development, start the CATK server from a Hydra YAML config:

```bash
uv run catk_trafficsim_server \
  --config-path=/path/to/config-dir \
  --config-name=trafficsim-config.yaml \
  server.port=6003
```

The wizard writes `trafficsim-config.yaml` for docker-compose runs. Static
settings, including model paths, live in that file; the service port is passed as
a launch-time override. The server loads each clip on first use from the USDZ path
that the runtime sends with the session request (`x-nre-scene-url` metadata).

The track-based IDM server needs neither scenes nor weights:

```bash
uv run catk_trafficsim_server model=track_idm server.port=6003
```
