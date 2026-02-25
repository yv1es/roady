<h1 align="center">roady</h1>

<p align="center"><img src="media/hero.gif" width="800" alt="ego car overtaking mixed-speed traffic at 130 km/h and taking an exit"></p>

**roady** is a small autonomous highway driving stack and the traffic simulator to stress it. A behaviour layer picks lanes and gaps, **RRT\*** grows a tree of **Dubins** curves through a time-aware corridor to find lane changes that stay clear of forecast traffic, a **Stanley** controller steers along the chosen path, and a **ray-based adaptive cruise control** keeps the gap and brakes for predicted cut-ins. The simulator runs a kinematic bicycle ego among IDM/MOBIL traffic on curved multi-lane roads with on-ramps, lane drops and broken-down vehicles. Everything is plain NumPy/SciPy and renders to video with matplotlib.

## Install

```bash
git clone https://github.com/yv1es/roady && cd roady && pixi install
```

## Quick start

```bash
pixi run demo     # simulate all scenarios, print outcomes, write stills to out/
pixi run render   # 1080p highlight clip per scenario in out/, GIFs and stills in media/
pixi run test
```

`pixi run render exit_weave --overlays clean` renders a single scenario without planner overlays; `--full` renders whole runs instead of highlight clips, and `--headline` adds the scenario title.

## Scenarios

| | scenario | outcome |
|---|---|---|
| <img src="media/overtake_exit.gif" width="420"> | **Sporty overtakes, jam and exit.** Five lanes of dense traffic, slower than the ego, and nobody yields at speed. The `SPORTY` style (120 km/h set speed, tight gaps, longer planning horizon) overtakes only on the left: it eases off to let a faster car go by, moves into the gap behind it, passes the slow truck and returns right once the lane is clear. Then it does the same with a second slow car. A sudden slowdown brings everything down to a crawl, and the ego works right through it toward the exit, with the lane changes spread out rather than bunched at the end. Every ego decision comes from the stack's general rules; only the surrounding traffic is staged. The clip plays faster in the quiet stretches. | 7 lane changes, 27 km/h at the slowest in the jam, closest approach 1.40 m, exit in 43.8 s |
| <img src="media/exit_weave.gif" width="420"> | **Weave to the exit.** Start in the fast lane 300 m before the exit taper and cross four lanes of dense traffic. | 4 lane changes, 24.4 s |
| <img src="media/ramp_merge.gif" width="420"> | **Short on-ramp.** Merge into a packed right lane before the acceleration lane runs out. | merged, 38.3 s to 650 m |
| <img src="media/lane_closure.gif" width="420"> | **Breakdown and lane drop.** A stopped truck blocks the centre lane while the left lane ends; traffic zips into one lane. | 5 lane changes |
| <img src="media/curvy_overtake.gif" width="420"> | **Curvy highway.** S-bends down to 190 m radius at 110 km/h, slaloming through rolling roadblocks. | 5 lane changes, 102 km/h mean |

Overlays: the RRT\* tree (blue) grows and fades with every replan, Dubins goal candidates are dashed amber, the committed maneuver is pink, the Stanley front axle and cross-track error are red, ACC rays are green and turn red when a collision is forecast, and the gap the ego is aiming for is shaded green.

## How it works

- **Behaviour** (`agent.py`): a `DrivingStyle` (`CALM` or `SPORTY`) sets the overtake threshold, lane-change cooldown, ACC headway, planner margins and foresight (planning horizon, easing off for slowdowns ahead, early exit positioning, overtakes tied to a specific slower vehicle, left-side overtaking with a return to the right, gaps judged by where they will be in a moment, spaced lane changes on the way to an exit, no undoing a lane change without a new reason). Three states, `keep lane`, `seek gap` and `change lane`. Lane choice is driven by the route (exit), dead ends, stopped vehicles and the speed reachable in each lane. While seeking, the ego adjusts its speed to line up with the most reachable gap and replans every 0.3 s; a committed maneuver is re-checked every step with a looser margin and replanned or aborted if it closes.
- **RRT\*** (`rrt_star.py`, `dubins.py`): samples poses in road coordinates, connects them with shortest Dubins curves whose radius follows the speed, rewires for shorter paths and checks every pose against the corridor and a constant-velocity forecast of all vehicles at its arrival time along a speed profile.
- **Stanley** (`stanley.py`): heading plus cross-track term on the front axle, curvature feedforward, PD loop on the steering rate.
- **ACC** (`cruise_control.py`): three rays from the bumper bend along the tracked path to find the leader; time-headway speed law, kinematic braking floor and a rollout that brakes for forecast collisions.
- **Simulator** (`road.py`, `traffic.py`, `sim.py`): roads from a curvature profile with lanes as lateral offset profiles (ramps, tapers, exits), IDM car following, MOBIL lane changes with per-driver politeness and optional courtesy yielding (also limited to a crawl, for zipper merges), mixed speeds and vehicle types, scripted sudden slowdowns, traffic spawned out of view around the ego.

```
roady/
  agent.py  rrt_star.py  dubins.py  stanley.py  cruise_control.py  prediction.py
  road.py  traffic.py  vehicle.py  sim.py  scenarios.py  render.py  cli.py
```

Began as a course project and extended.
