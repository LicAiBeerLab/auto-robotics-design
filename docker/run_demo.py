"""Headless demo: multi-criteria optimisation of closed-linkage leg topologies.

Two sources of topologies are optimised, both with the configuration
inertial_config_two_link_six_trajectories (acceleration capability on three
step trajectories, heavy lifting on three vertical trajectories, all six
trajectories as a reachability constraint) and pymoo AGE-MOEA-II, with a
reduced population and number of generations:

* "preset": the nine hand-made topologies of
  auto_robot_design/generator/topologies/bounds_preset.py, as used by
  apps/first_optimization_setup.ipynb (which optimises presets 0, 2, 6, 8).
  GraphManager2L names its ranges "mutation_ranges" while MultiCriteriaProblem
  reads "current_mutation_ranges" (and ProblemSaver calls get_central_graph,
  which GraphManager2L lacks); the demo adds both to the preset manager.
* "generator": the topologies produced by the Generator2DRotational defined in
  apps/opt.py / apps/optimization.ipynb, wrapped in a MutableGraphManager.
  MutableGraphManager.get_mutation_ranges() returns ranges that already include
  each mutation's origin (and shift), and get_graph() adds origin and shift
  again, so every joint is placed twice as far from the origin as intended
  (the 0.4 m leg becomes 0.8 m and cannot reach the trajectories). With
  DEMO_RANGE_FIX=1 (default) the demo subtracts origin and shift from the
  ranges so that the coordinates fall inside the bounds written in apps/opt.py.

Pass criterion (fixed before the first run), for every topology:
  1. the optimisation finishes and returns a front of finite objective values;
  2. at least one design on the front reaches all six trajectories
     (every objective < 0, i.e. every reward > 0);
  3. if the central (initial) design is feasible, the best front value of
     each reward is at least the central design's value.

Environment variables: DEMO_PRESETS (default "0 2"), DEMO_GENERATOR (default
"0 1"), DEMO_POP (16), DEMO_GEN (5), DEMO_SEED (2), DEMO_RANGE_FIX (1),
DEMO_OUT (default: a new temporary folder).
"""
import os
import runpy
import sys
import tempfile
import time

import numpy as np
import pinocchio as pin
from pymoo.algorithms.moo.age2 import AGEMOEA2

from auto_robot_design.generator.branch_generator.graph_manager import MutableGraphManager
from auto_robot_design.generator.topologies.bounds_preset import get_preset_by_index_with_bounds
from auto_robot_design.optimization.optimizer import PymooOptimizer
from auto_robot_design.optimization.problems import MultiCriteriaProblem
from auto_robot_design.optimization.saver import ProblemSaver
from auto_robot_design.utils.configs import inertial_config_two_link_six_trajectories

REWARD_NAMES = ["acceleration_capability", "heavy_lifting"]
APPS_OPT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "apps", "opt.py")
AXES = {"x": "mutation_x", "y": "mutation_y", "z": "mutation_z"}


def evaluate_one(problem, x):
    """Evaluate one design; a design the model builder cannot build counts as infeasible."""
    out = {}
    try:
        problem._evaluate(np.asarray(x, dtype=float), out)
    except np.linalg.LinAlgError as err:
        print(f"[demo]   design could not be built ({err}); counted as infeasible")
        return np.full(problem.n_obj, np.inf)
    return np.asarray(out["F"], dtype=float)


def preset_manager(idx):
    gm = get_preset_by_index_with_bounds(idx)
    gm.current_mutation_ranges = gm.mutation_ranges
    gm.get_central_graph = lambda: gm.get_graph(gm.generate_central_from_mutation_range())
    return gm


def generator_topologies():
    """Run apps/opt.py without its __main__ block and return its generator's topologies."""
    namespace = runpy.run_path(APPS_OPT, run_name="apps_opt")
    return namespace["generator"].topologies


def generator_manager(topology, range_fix):
    gm = MutableGraphManager(topology)
    gm.build_graph()
    gm.get_mutation_ranges()
    gm.find_active_joints()
    if range_fix:
        jp2mutation = {}
        for branch_idx, joints in gm.joint_points.items():
            for jp_idx, jp in enumerate(joints):
                jp2mutation[jp] = gm.mutations[branch_idx][jp_idx]
        for (jp, axis), (low, high) in list(gm.current_mutation_ranges.items()):
            coord = getattr(jp2mutation[jp], AXES[axis])
            offset = coord.mutation_origin + (coord.shift or 0.0)
            gm.current_mutation_ranges[(jp, axis)] = (low - offset, high - offset)
    return gm


def run_one(label, gm, pop, gen, seed):
    builder, _crag, soft_constrain, reward_manager = inertial_config_two_link_six_trajectories()
    problem = MultiCriteriaProblem(gm, builder, reward_manager, soft_constrain,
                                   Actuator=builder.actuator["default"])
    print(f"[demo] {label}: {problem.n_var} design variables, {problem.n_obj} objectives")

    x_central = [(lo + hi) / 2 for lo, hi in gm.current_mutation_ranges.values()]
    t0 = time.time()
    f_central = evaluate_one(problem, x_central)
    print(f"[demo] {label}: central design F = {np.round(f_central, 4).tolist()} "
          f"({time.time() - t0:.1f} s per evaluation)")

    saver = ProblemSaver(problem, label.replace(" ", "_"), False)
    saver.save_nonmutable()
    pin.seed(1)
    algorithm = AGEMOEA2(pop_size=pop, save_history=True)
    optimizer = PymooOptimizer(problem, algorithm, saver)
    t0 = time.time()
    res = optimizer.run(True, seed=seed, termination=("n_gen", gen), verbose=True)
    elapsed = time.time() - t0

    hist_f = np.asarray(optimizer.history["F"], dtype=float)
    n_feasible_evals = int(np.sum(np.all(hist_f < 0, axis=1)))
    front = np.atleast_2d(np.asarray(res.F, dtype=float))
    feasible = front[np.all(front < 0, axis=1)]
    print(f"[demo] {label}: {len(hist_f)} evaluations in {elapsed:.0f} s, {n_feasible_evals} feasible; "
          f"front size {len(front)}, feasible on front {len(feasible)}")
    for row in front:
        print("[demo]   front design rewards: " + ", ".join(
            f"{n}={-v:.4f}" for n, v in zip(REWARD_NAMES, row)))

    checks = [("finite front", bool(len(front) > 0 and np.all(np.isfinite(front)))),
              ("feasible design on front", bool(len(feasible) > 0))]
    central_feasible = bool(np.all(f_central < 0))
    if central_feasible and len(feasible) > 0:
        best = feasible.min(axis=0)
        for name, b, c in zip(REWARD_NAMES, best, f_central):
            print(f"[demo]   {name}: best on front {-b:.4f} vs central design {-c:.4f}")
        checks.append(("front >= central on every reward", bool(np.all(best <= f_central + 1e-12))))
    else:
        print(f"[demo]   central design feasible: {central_feasible} (criterion 3 not applicable)")
    for name, ok in checks:
        print(f"[demo]   check {name}: {'ok' if ok else 'FAILED'}")
    np.savetxt(os.path.join(saver.path, "front_F.txt"), front)
    np.savetxt(os.path.join(saver.path, "front_X.txt"), np.atleast_2d(res.X))
    return all(ok for _, ok in checks)


def main():
    presets = [int(t) for t in os.environ.get("DEMO_PRESETS", "0 2").split()]
    generated = [int(t) for t in os.environ.get("DEMO_GENERATOR", "0 1").split()]
    pop = int(os.environ.get("DEMO_POP", "16"))
    gen = int(os.environ.get("DEMO_GEN", "5"))
    seed = int(os.environ.get("DEMO_SEED", "2"))
    range_fix = os.environ.get("DEMO_RANGE_FIX", "1") != "0"
    out_dir = os.environ.get("DEMO_OUT") or tempfile.mkdtemp(prefix="auto_robot_design_")
    os.makedirs(out_dir, exist_ok=True)
    os.chdir(out_dir)  # ProblemSaver writes under ./results
    print(f"[demo] presets {presets}, generator topologies {generated} (range fix: {range_fix}); "
          f"population {pop}, generations {gen}, seed {seed}; output {out_dir}")

    results = {}
    for idx in presets:
        label = f"preset {idx}"
        results[label] = run_one(label, preset_manager(idx), pop, gen, seed)
    if generated:
        topologies = generator_topologies()
        print(f"[demo] generator from apps/opt.py produced {len(topologies)} topologies")
        for idx in generated:
            label = f"generator {idx}"
            results[label] = run_one(label, generator_manager(topologies[idx], range_fix), pop, gen, seed)
    summary = ", ".join(f"{k}: {'ok' if v else 'FAILED'}" for k, v in results.items())
    passed = all(results.values())
    print(f"[demo] RESULT: {'PASS' if passed else 'FAIL'} ({summary})")
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
