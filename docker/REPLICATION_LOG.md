---
venue: IROS
year: 2025
repo: LicAiBeerLab__auto-robotics-design
url: https://github.com/LicAiBeerLab/auto-robotics-design
commit: 9319df4
paper: Computational Design of Closed Linkages For Robotic Limbs
languages: Python, Jupyter Notebook
ros: none
upstream_docker: Dockerfile broken (copies environment_jmoves.yml and meshcat-0.3.2.tar.gz, not in the repo)
replication_files: docker/Dockerfile.demo, docker/run_demo.py, docker/run_notebook.sh, docker/reduce_notebook.py, docker/summarize_history.py
base_image: condaforge/miniforge3:25.3.0-3
gpu_required: "no"
data: synthetic (the repo's own foot trajectories, generated in code; no dataset involved)
demo: reduced AGE-MOEA-II optimisation (16 pop x 5 gen) of 2 preset closed-linkage leg topologies and the 2 apps/opt.py generator topologies with the repo's inertial six-trajectory configuration; plus the README notebook run headless with papermill
run_command: docker build -f docker/Dockerfile.demo -t osrr/licaibeerlab__auto-robotics-design:demo . && docker run --rm --cpus=3 -e NVIDIA_VISIBLE_DEVICES=void osrr/licaibeerlab__auto-robotics-design:demo
result: partial
result_detail: "demo PASS twice: 4/4 topologies give a feasible Pareto front (preset 0: 16 designs, 38/80 feasible evals; preset 2: 9, 29/80; generator 0: 16, 48/80, best 30.44/4.33 vs central 29.60/2.02; generator 1: 6, 28/80); optimization.ipynb runs headless (reduced); paper closed access, no numbers compared; generator path needs a range fix, first_optimization_setup.ipynb crashes upstream"
fixes: own Dockerfile (upstream one references missing files); pinned mid-2025 versions (pinocchio 3.7.0, pymoo 0.6.1.5, odio_urdf commit 8039543); shim current_mutation_ranges/get_central_graph onto GraphManager2L for MultiCriteriaProblem; subtract mutation origin+shift from MutableGraphManager ranges (origin appears to be added twice; not confirmed as a bug); catch LinAlgError for degenerate central design; inline matplotlib backend for notebooks
image_size: 1.68 GB
build_minutes: 3
work_minutes: 75
date: "2026-12-20"
---

## Summary

The library builds leg mechanisms (closed planar linkages) from joint-point graphs, turns them into Pinocchio models with
loop constraints, computes kinetostatic criteria along six foot trajectories, and optimises the link geometry of each
topology with pymoo AGE-MOEA-II. The upstream Dockerfile cannot be built, so `docker/Dockerfile.demo` installs the
`environment.yml` dependencies with mid-2025 versions. The demo runs a reduced optimisation (population 16,
5 generations, against the authors' 64 x 50 in `apps/first_optimization_setup.ipynb`) on four topologies. Every
topology ends with a feasible Pareto front, so the demo prints `[demo] RESULT: PASS`, and two runs agree to 4 decimals.
To get there, two upstream API mismatches had to be worked around in the demo script, and one of the two notebooks
crashes on the unmodified code. The paper is closed access (IEEE, no arXiv copy found) and the repo has no reference
results, so no number could be compared with the paper. Result: **partial**.

## Repository

- HEAD `9319df4` (2025-08-11, "remove freeze ver trimesh"); single squashed commit, no submodules, no LFS.
- Pure Python (`auto_robot_design/`, about 6.8k lines) plus `apps/optimization.ipynb` (README example),
  `apps/first_optimization_setup.ipynb` and `apps/opt.py`.
- No neural networks and no GPU code. Everything runs on the CPU.
- Upstream `Dockerfile`: Ubuntu 22.04, Miniconda, `COPY environment_jmoves.yml`, `pip install ./jmoves_env/meshcat-0.3.2.tar.gz`.
  Neither file is in the repository.

## Steps

1. **Paper.** The paper was searched by title, DOI 10.1109/IROS60139.2025.11246971 and author names. OpenAlex lists it as
   closed access (IROS 2025, pp. 12382-12388), and no arXiv or author copy was found. So no table could be chosen as a
   target. The authors' own experiment is the notebook `apps/first_optimization_setup.ipynb`: presets 0, 2, 6, 8 with
   `inertial_config_two_link_six_trajectories`, AGE-MOEA-II, 64 population x 50 generations, 8 processes.
2. **Pass criterion, written in `docker/run_demo.py`'s docstring before the first run**, for each topology:
   (1) the optimisation finishes with a finite front; (2) at least one design on the front reaches all six trajectories
   (every objective < 0, i.e. every reward > 0); (3) if the central design is feasible, the best value on the front for
   each reward is at least the central design's value. This criterion is about the mechanism, not about agreement
   with the paper.
3. **Upstream Dockerfile**: fails at step 21 with
   `"/environment_jmoves.yml": not found`. It is kept unchanged.
4. **`docker/Dockerfile.demo`**: `condaforge/miniforge3:25.3.0-3`. Installed with mamba: Python 3.10, numpy 2.2,
   scipy 1.15, matplotlib 3.10, pinocchio 3.7.0. Then the pip part of `environment.yml`, pinned to mid-2025 releases:
   pymoo 0.6.1.5, numba 0.61.2, trimesh 4.7.1, manifold3d 3.1.1, meshcat 0.3.2, networkx 3.4.2, pyparsing 3.1.4,
   odio_urdf at commit 8039543, plus papermill and nbconvert. The image ends with non-root `USER jovyan`.
   `MAKEFLAGS=-j3` is set, but nothing is compiled. Every container ran with `--cpus=3 -e NVIDIA_VISIBLE_DEVICES=void`.
   The first build took about 3 min.
5. **First demo attempt** (presets, as in `first_optimization_setup.ipynb`):
   `AttributeError: 'GraphManager2L' object has no attribute 'current_mutation_ranges'` (`problems.py:139`). In HEAD,
   `MultiCriteriaProblem` was rewritten for the newer `MutableGraphManager`, and the preset manager `GraphManager2L`
   names its ranges `mutation_ranges`. `ProblemSaver.save_nonmutable` also calls `get_central_graph`, which
   `GraphManager2L` lacks. Fix in the demo only: `gm.current_mutation_ranges = gm.mutation_ranges`, plus a
   `get_central_graph` lambda.
6. **Generator topologies (`apps/opt.py`)**, loaded with `runpy` without the `__main__` block. All evaluations returned
   F = 0.12 = 6 trajectories x 200 points x 1e-4, meaning not a single trajectory point was reached. A debug script
   printed the central graph. `b_0_jp_1` is at z = -0.4 and the end effector at z = -0.8, although
   `opt.py` declares them at -0.2±0.1 and -0.4±0.1. Our reading of the code:
   `MutableGraphManager.get_mutation_ranges()` (`graph_manager.py:144-173`) returns origin + bounds (+ shift), and
   `get_graph()` (`graph_manager.py:205-334`) adds `mutation_origin` and `shift` to the parameter again. So each joint
   ends up twice as far from its origin as declared. Fix in the demo only (`DEMO_RANGE_FIX=1`, the default):
   origin + shift is subtracted from each range. The unpatched behaviour is still available with `DEMO_RANGE_FIX=0`.
   Debug check: with the same IK on presets -1, 0, 2, the closed-loop IK reaches 200/200, 196/200 and
   62/200 points, so the IK itself works with this pinocchio version.
7. **Generator topology 1, central design**: the CJ_1 percentage connection at 0 % puts two joints at the same point,
   and the URDF builder fails with `LinAlgError: SVD did not converge` (`builder.py:478`). The demo counts such a
   design as infeasible. No design built during the optimisation hit this.
8. **Full demo**: two identical default runs (run 1 and run 2), each about 9 min on 3 CPUs, 1.1-2.4 s
   per evaluation. They differ only in the 4th decimal of three values (closed-loop IK numerics), for example the preset
   2 central design F 0.0358 vs 0.0356.
9. **Control run without the range fix** (generator topologies only): 0/80 feasible for both topologies,
   `[demo] RESULT: FAIL`.
10. **Notebooks with papermill** (`docker/run_notebook.sh`, a reduced copy: 8 population x 2 generations, 1 process).
    - `apps/optimization.ipynb` (the README example) runs to completion, unmodified apart from sizes
      (executed notebook kept). Topology 0 gave 8/16 feasible evaluations, best rewards
      9.32 / 1.70; topology 1 gave 12/16, best 9.09 / 1.43. This notebook uses its own builder (MIT Cheetah parameters)
      and the "Open_Loop" IK, and it finds feasible designs even with the doubled ranges.
      Its rewards are on a different scale from `opt.py`'s configuration and are not comparable with the demo.
    - `apps/first_optimization_setup.ipynb` fails twice. First, with `MPLBACKEND=Agg`, at
      `plt.show("trajectories.png")` (`_Backend.show() takes 1 positional argument`). The script now uses the inline
      backend for notebooks. With that, it fails at the optimisation cell with the same
      `'GraphManager2L' object has no attribute 'current_mutation_ranges'` as in step 5
      (executed notebook kept). This is an upstream bug: the notebook does not run on the
      current HEAD.

## Result

Output of run 1 (run 2 is identical to 4 decimals):

```
[demo] presets [0, 2], generator topologies [0, 1] (range fix: True); population 16, generations 5, seed 2
[demo] preset 0: central design F = [0.0004, 0.0004] (1.1 s per evaluation)
[demo] preset 0: 80 evaluations in 132 s, 38 feasible; front size 16, feasible on front 16
[demo] preset 2: central design F = [0.0358, 0.0358] (1.3 s per evaluation)
[demo] preset 2: 80 evaluations in 147 s, 29 feasible; front size 9, feasible on front 9
[demo] generator 0: central design F = [-29.598, -2.0156] (2.4 s per evaluation)
[demo] generator 0: 80 evaluations in 130 s, 48 feasible; front size 16, feasible on front 16
[demo]   acceleration_capability: best on front 30.4414 vs central design 29.5980
[demo]   heavy_lifting: best on front 4.3326 vs central design 2.0156
[demo]   check front >= central on every reward: ok
[demo]   design could not be built (SVD did not converge); counted as infeasible
[demo] generator 1: 80 evaluations in 98 s, 28 feasible; front size 6, feasible on front 6
[demo] RESULT: PASS (preset 0: ok, preset 2: ok, generator 0: ok, generator 1: ok)
```

Extent of each front (rewards; higher is better), from run 1:

| Topology | Front size | acceleration_capability range | heavy_lifting range | Paper |
| --- | --- | --- | --- | --- |
| preset 0 (3n2p, connections 0-2) | 16 | 18.16 – 26.48 | 3.30 – 6.71 | not available (closed access) |
| preset 2 (6n4p symmetric) | 9 | 24.58 – 28.31 | 2.42 – 3.68 | not available |
| generator 0 (`apps/opt.py`) | 16 | 24.60 – 30.44 | 1.57 – 4.33 | not available |
| generator 1 (`apps/opt.py`) | 6 | 21.25 – 26.19 | 2.45 – 4.93 | not available |

Every front shows the expected trade-off between the two criteria. For presets 0 and 2 the central design is infeasible (constraint error F = 0.0004 and 0.0358; 1e-4 per unreached
point, so about 4 and up to 358 of the 1,200 trajectory points are missed). The optimiser moves the designs into the
feasible region within 5 generations.

## How to reproduce

```
git clone -b osrr-replication https://github.com/OpenSourceRoboticsRepos/LicAiBeerLab__auto-robotics-design.git
cd LicAiBeerLab__auto-robotics-design
docker build -f docker/Dockerfile.demo -t osrr/licaibeerlab__auto-robotics-design:demo .
docker run --rm --cpus=3 -e NVIDIA_VISIBLE_DEVICES=void osrr/licaibeerlab__auto-robotics-design:demo
# authors' sizes for one preset (slow: about 3200 evaluations x 1-2 s):
docker run --rm --cpus=3 -e NVIDIA_VISIBLE_DEVICES=void -e DEMO_PRESETS=0 -e DEMO_GENERATOR= \
  -e DEMO_POP=64 -e DEMO_GEN=50 osrr/licaibeerlab__auto-robotics-design:demo
# control without the range fix:
docker run --rm --cpus=3 -e NVIDIA_VISIBLE_DEVICES=void -e DEMO_PRESETS= -e DEMO_RANGE_FIX=0 \
  osrr/licaibeerlab__auto-robotics-design:demo
# README notebook, headless (executed notebook kept in <out>):
docker run --rm --cpus=3 -e NVIDIA_VISIBLE_DEVICES=void -e NB_OUT=/out -v <out>:/out \
  osrr/licaibeerlab__auto-robotics-design:demo bash docker/run_notebook.sh
```

## Limitations / notes

- **No comparison with the paper.** The paper is closed access, the repository has no stored results, and no number from
  it could be checked. The demo shows that the method works (a feasible, improving Pareto front), not that it reproduces
  the paper's results.
- **Reduced size.** The population was 16 and the demo ran 5 generations, against 64 x 50 in the authors' notebook;
  presets 6 and 8 from that notebook were not run.
  The full size is available through `DEMO_POP`/`DEMO_GEN`, but it was not run here: about 3200 evaluations x 1-2 s per
  topology on 3 CPUs, roughly 1.5 h.
- **Upstream issues worked around in `docker/run_demo.py`, not in upstream files.** (a) `GraphManager2L` lacks
  `current_mutation_ranges` and `get_central_graph`, so `apps/first_optimization_setup.ipynb` crashes on HEAD.
  (b) `MutableGraphManager` appears to add the mutation origin (and shift) twice. With `opt.py`'s closed-loop configuration this
  gave 0 feasible designs in our reduced control run (80 evaluations per topology). Is the doubling intended, with the bounds in `apps/opt.py` meant as offsets from a doubled
  origin? Not confirmed: the README notebook still finds feasible designs with the doubled ranges, using open-loop IK.
  (c) A degenerate design (two coincident joints) makes the URDF builder raise `LinAlgError`, and a pymoo run would
  abort if one were sampled.
- The two runs agree to 4 decimals but are not bit-identical: three values differ in the 4th decimal.
- The trajectories are synthetic, as in the paper's framework; no external data is needed.
- Evidence kept by the replicators (not in this branch): build logs, the two demo runs, the control run without the
  range fix, the notebook runs and executed notebooks, and two debug scripts.

## Reviewer note (2026-12-20)

Checked: both default demo runs print `[demo] RESULT: PASS` for all four topologies; the control run without the range fix prints `RESULT: FAIL (generator 0: FAILED, generator 1: FAILED)`. `auto_robot_design/optimization/problems.py:139-141` reads `graph_manager.current_mutation_ranges`, which `GraphManager2L` (`auto_robot_design/generator/topologies/graph_manager_2l.py`, sets only `mutation_ranges`) does not define; the branch-generator `GraphManager` does.

The result stays `partial`: no paper numbers were compared (closed access), the optimisation ran at 16 × 5 instead of 64 × 50, and the generator-path PASS depends on our own range fix. Whether the doubled ranges are a bug or intended is not established (optimization.ipynb finds feasible designs without the fix), so the fix is a workaround in our demo, not a confirmed upstream defect, and must be presented as a question.
