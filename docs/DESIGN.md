# Alpasim design

Alpasim is an AV simulator focused on three principles:

1. Sensor fidelity
1. Horizontal scalability
1. Hackability for research

Real-time and very precise physics are non-goals.

For these reasons we implement Alpasim as a collection of microservices (enabling scalability) which
are implemented in Python (accessible to researchers) and communicate via gRPC.

Core services include a renderer service, neural traffic simulator (coming soon), a
[physics simulation module](/src/physics) (ground constraints for egovehicle and non-ego actors), a
[controller/vehicle model](/src/controller), and a [runtime](/src/runtime) which drives the
simulation loop by issuing calls to the respective services and produces logs. The default renderer
uses the [Neural Rendering Engine (NRE)](https://www.nvidia.com/en-us/glossary/3d-reconstruction/),
and the same `renderer` endpoint supports [OmniDreams and Cosmos3 Sim-Auto](VIDEO_MODEL.md).
An [eval module](/src/eval) runs outside of the main simulation loop and consumes the logs to
compute metrics for autonomous driving.

The simulator interfaces with [a driver](/src/driver) - the egovehicle policy network, which is the
main target of the simulation and returns trajectories or timed actuator commands to complete the feedback loop. The services
communicate with a gRPC protocol defined in the [gRPC API](/src/grpc/).

![Alpasim architecture diagram](/docs/assets/images/alpasim-architecture.png)

## Scene data model

A **clip** is input data spanning a period of time, identified by `clip_id`.

A **DataSource** describes the data used to construct a scene. `ClipDataSource`
identifies a clip and pins its USDZ artifact UUID.

A **scene** is a `DataSource` and a recording-relative `policy_start_us`. An
integer selects the policy handoff timestamp. `AUTO` asks the runtime for the
earliest valid handoff after its required ground-truth period.

A **scene key** is `<source-id>@t0=<policy-start>`. It is derived from the scene
and used for lookup, deduplication, paths, and labels.

A **scene suite** is an ordered list of scenes selected together.

A **rollout** is one simulation execution of a scene.

## Data flow of the simulation

The diagram illustrates the logical flow of the simulation instance

- **Wizard** sets up the simulation configuration and (often) launches the microservices
- **Runtime** keeps track of the world state
- The world state is fed as bounding boxes to **trafficsim**, which actuates non-ego actors
  (pedestrians, vehicles, etc)
- The world state is also used by the **renderer** to produce camera frames for the ego vehicle
- Sensor readings are used by the **driver** to make decisions about actuating the ego vehicle
- The command (planned path or timed actuator setpoints) is fed to the **controller**, which models the vehicle
  controller and dynamics, providing (uncorrected) egomotion
- Both the actuation of the ego vehicle and actors is passed to **physics** which applies
  constraints such that the vehicles stay on the ground
- The resulting updated state is passed to the **runtime** which logs it and repeats the loop
- The logs persist after simulation and can be used to compute metrics with the **eval** module

The software implementation places the runtime at the center, as a node for all communications. The
remaining services can be replicated according to their computational requirements (in general
`ego policy > renderer > controller sim > traffic sim > physics sim`). This design facilitates
synchronized logging and lets the runtime double as a load balancer between the replicas of
remaining services but it also means that the runtime is about as IO intense as all other services
_combined_.

The runtime needs to be aware of the addresses of all other microservices. In one-shot execution it
acts primarily as a gRPC client that orchestrates a batch of rollouts. In daemon mode it also
exposes its own gRPC server for on-demand simulation requests while continuing to act as the central
client to the other services. The remaining microservices are server daemons and make no requests of
their own. The containers can be run in any way the user wishes (on arbitrary multiple machines) as
long as the runtime is aware of the addresses and the filesystem mounts contain the necessary files.
This repository focuses on configuration for running them all jointly on a single machine via
`docker compose` or with `slurm`.

## Driver commands

A driver answers each `drive` request with one of two commands:

- a **trajectory** in the rig frame, which the controller tracks with its MPC, or
- **actuation commands**: timed samples of front road-wheel angle (positive left)
  and longitudinal acceleration at the center of gravity (positive forward).

The controller interpolates actuation samples at absolute simulation timestamps and
applies them directly to the vehicle model. Actuator lags still apply. With planner
delay, a previous response can remain in use across controller steps. If its samples
run out before the selected step ends, the runtime raises an error. See the
[driver README](/src/driver/README.md) for the model interface.

## Vehicle and controller session configuration

The rig, or a vehicle override such as
[`vehicle=custom`](/src/wizard/configs/vehicle/custom.yaml), can supply
`vehicle_model_parameters` (single-track bicycle calibration). The controller uses these
parameters for both MPC prediction and vehicle simulation. The runtime also sends them
to the driver so it can compute commands for the same vehicle model.
When none are supplied the controller uses the `default_vehicle` from its launch YAML and
the driver receives none.

## Links to source code

The microservices/components can be found here:

- [controller](/src/controller): a simple vehicle controller + model
- [driver](/src/driver): a service that runs driving policies
- [eval](/src/eval): an evaluation framework that processes data
- [physics](/src/physics): ground-mesh interaction modeling
- [runtime](/src/runtime): the simulation runtime
- trafficsim (coming soon)

See the repository layout under `src/` for module organization.
