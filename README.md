# Tilt-compensating altitude law for drones with body-fixed cameras

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25579010.svg)](https://doi.org/10.5281/zenodo.25579010)

Code and data for the study *"Choosing the height to keep the view: a tilt-compensating altitude law for multirotor
formations with body-fixed cameras"* (manuscript in preparation).

Five drones surround a moving target. Each one carries a camera fixed to its body, which tilts whenever the drone
accelerates or resists wind, and the target moves up or down in the image. The law gives the relative height that cancels
that shift, from the force that the position controller already commands. It needs no wind sensor and can be added to any
horizontal controller.

**All the results come from simulation.** No flight tests have been made.

The repository contains:

* the height law (`tilt_altitude` in `controllers/enclosing3d.py`) and a tilt-aware predictive visibility filter for
  drones that must fly nose-first (same file);
* a separation layer on measured positions (`controllers/safety.py`), shared by all the methods and based on the barrier
  certificates of Wang, Ames and Egerstedt, IEEE T-RO, 2017;
* our implementation of the leader-follower method of Santjoko et al., arXiv:2605.17533, 2026
  (`controllers/lf_cbf.py`). It was written from the paper, with the adaptations listed in the file. It is not the authors' code;
* a fast simulator and the study of 100 random flights;
* Webots controllers and scenarios with DJI Mavic 2 Pro models, and the logs of the 99 flights of the paper;
* the supplementary video and the script that composes it.

## Layout

| Folder | Content |
|---|---|
| `controllers/` | Guidance, separation layer, flight controller, and the Webots controllers `scn_target`, `scn_follower` and `scn_logger` (wind and ground-truth measurements) |
| `planner/` | `scenarios_r.py` (scenarios and worlds), `quadsim.py` (fast simulator), `montecarlo.py` (studies M1-M4), `tune.py` (gains of the leader-follower method), `validation.py` (fast simulator against Webots), `identify.py` (attitude response), `figures.py` (figures and LaTeX tables), `summary.py` |
| `results/` | `M1.json` (100 random flights), `M2.json` (speed and wind), `M3.json` (camera), `M4.json` (noise and gains), `tune.json`, `validation.json` |
| `logs/` | Webots flights: `scn_R_<flight>_<method>.csv` (10 Hz) and `.json` (summary) |
| `protos/` | `make_proto.py`, which builds the drone model used in Webots |
| `media/`, `video/` | Supplementary video (720p) and `make_video.py` |

Flights: `V<k>W<w>` is the ellipse at a peak speed of 0.8*k* m/s in wind of *w* m/s, `M<j>` is random path *j*, `S` the S-shaped
path and `C` the corridor. Methods: `yaw` (free yaw, fixed height), `yawP` (free yaw, proposed height), `lf` (leader-follower
method in the body frame), `lfyawP` (its horizontal part with the proposed height), `planar` (filter, fixed height), `prop`
(tilt-aware filter, proposed height), `rigid` and `rigidP` (rigid nose-first formation), `_nolayer` (without separation layer).

## Requirements

* Python 3.10 or later with `pip install -r requirements.txt`.
* Webots R2027a for the physics-based flights, and ffmpeg for the video.

## Usage

Run these two commands first. They write `protos/Mavic2ProR.proto`, `scenarios/` and `worlds/`, which are not stored here:

```bash
python protos/make_proto.py       # downloads the official drone model and raises its motor torque limit
python planner/scenarios_r.py
```

```bash
python planner/figures.py         # figures and tables from results/ and logs/, written to paper/
python planner/montecarlo.py M1   # repeats the 100 random flights (J=<n> sets the number of processes)
./run_scn.sh R_V4W4_yaw R_V4W4_yawP     # flies scenarios in Webots (Git Bash on Windows, or Linux) and overwrites their logs
```

Set `WEBOTS` to the path of the Webots executable if the script does not find it.

To rebuild the video, record the frames with `FORMATION_FDT=0.08 ./run_scn.sh -f <absolute folder> <scenarios>` (without
`FORMATION_FDT` for `R_S_*` and `R_C_*`) and run `video/make_video.py`.

## Things to know

* **Motor torque.** The standard Webots model limits the rotors to about 50 rad/s², and drones overturned with noise. The model
  used here multiplies the torque limit by 20 for all the drones and methods. Nothing else changes.
* **The separation layer reduces the risk of collision but does not remove it.** With 1.5 m configured, the smallest separation
  in the 100 random flights was 1.26 m.
* The target position is a noisy estimate sent by radio, not a measurement from the images.
* Comments in the code are in Spanish.

## Related work

The planar filter for ground robots that this work extends is in
[fov-enclosing-cbf](https://github.com/jpanzolaa/fov-enclosing-cbf).

## Citation

Please cite the archived release: doi:[10.5281/zenodo.25579010](https://doi.org/10.5281/zenodo.25579010) (see `CITATION.cff`).

## License

MIT, see `LICENSE`. The Webots drone model is downloaded from Cyberbotics and keeps its own license.
