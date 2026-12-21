# coil-flask

Inverse coil design treated as planning: find a wire path that produces a prescribed magnetic field vector at one point A.

The project starts from the idea of FLASK (Duong et al., arXiv 2603.16059), fast sampling-based kinodynamic planning through differential flatness, and asks whether the Biot-Savart "coil system" (state: wire position and accumulated field) can be planned the same way. The short answer after four phases: the system is flat, the flat output is impractical for planning, a partially flat "tau gauge" is practical, and a planner built on it is fast and exact but does not beat a plain gradient spline optimiser on reach.

- `theory.md` is the note: derivations, what is proven, what was measured.
- `PROGRESS.md` is the full record, milestone by milestone, including negative results and approaches that failed.
- `src/coilflat/` is the library. `experiments/` holds one script per milestone, with saved results in `experiments/results/` and figures in `experiments/figures/`.
- `viz/index.html` with `viz/data.json` is an interactive results page (open it through a local web server, for example `python3 -m http.server` in `viz/`).

## Setup

```
python3 -m pip install -r requirements.txt
python3 -m pytest tests -q        # 57 tests, about 40 s
```

No installation step: scripts add `src/` to the path themselves. Units have K = 1 (field of a wire element = r x dr / R^3).

## The idea in two formulas

In a chart (an axis through A and a side of it) write tau = z^2 / R^3 and P = (q, p) = (x/z, y/z). Any smooth P(tau) is a wire, R = 1 / (tau (1 + |P|^2)), and its field is

```
b_x =  K ( integral of p dtau - [tau p] )
b_y = -K ( integral of q dtau - [tau q] )
b_z =  K   integral of tau (q p' - p q') dtau
```

So b_y is linear in q, and with q fixed b_x and b_z are linear in p: a stretch of wire with an exact prescribed field comes from two linear solves (`coilflat.steer`). One chart cannot hold a wire whose tau turns back, so designs are chains of pieces in different charts joined with continuous position and tangent (`coilflat.chain`, `coilflat.junction`), made exact by multiple shooting (`coilflat.multishoot`).

## Library

| Module | What it does |
| --- | --- |
| `core.py`, `series.py` | The original flat output (the field curve) and Taylor arithmetic for it |
| `leaf.py`, `planner.py` | The tau gauge; a piece as a C^1 piecewise-cubic P(tau); single-chart tree planner |
| `charts.py`, `junction.py`, `chain.py` | Charts, junctions between charts, the chained tree planner with steering edges |
| `axial.py`, `steer.py` | The axial field as an exact bilinear form; linear steering |
| `multishoot.py` | Multiple shooting: closing a coil, restoring a design, shortening |
| `clearance.py`, `fair.py` | Clearance tests; the common requirements used to compare methods |
| `certify.py` | Certified limits and clearance by interval bounds; a lead with a real bend |
| `convert.py` | A world-space curve cut into tau-gauge pieces |

## Headline results and how to reproduce them

The benchmark: 120 target field vectors, a wire leaving a circular loop at a fixed junction, limits on distance from A (0.5 to 8) and curvature (at most 10), clearance 0.10 to itself, the loop and the lead, 20 s per target. Planners are time-limited, so counts vary by a target or two between runs and machines. Most scripts take the number of worker processes as their first argument (each script's docstring gives its usage) and write `experiments/results/<name>.json`.

| Result | Number | Command |
| --- | --- | --- |
| Chained planner with steering edges, common requirements | 95 of 120, median 0.17 s | `python3 experiments/q2_steer.py 10` |
| The same planner without steering | 54 of 120, median 3.5 s | `python3 experiments/q2_steer.py 10 shoot` |
| Gradient spline optimisation, common requirements | 120 of 120 | `python3 experiments/p3_fair.py 10 120 gradient` |
| Linear steering: exact field in 0.8 ms; within limits 98% to 69% (free end), 19% to 1% (fixed end state) | | `python3 experiments/q1_steer.py` |
| Wire length when both methods are shortened the same way (83 common targets) | chained 1.63, gradient 1.86 (1.79 with more effort) | `python3 experiments/q3_length.py 10` |
| Certified checks; a lead with a real bend | certified designs: chained 73, gradient 85 of 120 | `python3 experiments/q4_certify.py 10` |
| With 4 to 32 forbidden balls (40 targets) | gradient 40 at every level; chained 30, 33, 25, 23 | `python3 experiments/q5_clutter.py 10` |
| Hybrid (gradient search, then conversion to planner pieces) | 66 of 120 | `python3 experiments/q6_hybrid.py 10` |
| Closed coils found by search | 34 of 40 | `python3 experiments/p6_closed.py 40 30 10` |

Figures and the data for the results page: `python3 experiments/viz.py all`.

## What to take from it

- Proven: flatness of the coil system on its regular set; the tau-gauge parameterisation; the axial identity; no chart holds more than a quarter turn of a circle about A.
- The tau-gauge planner is exact by construction and fast where it works, and its wires are somewhat shorter (about 10% under equal shortening). It solves fewer targets than gradient spline optimisation in every comparison made, including with obstacles.
- The radial lead used through most of the project leaves the wire at a kink. With a real bend the field changes by more than the target for most planner designs; see `PROGRESS.md`, Q4, before relying on any reach number.
- Scope: one field vector at one point. Several field points were not attempted.

Results are numerical experiments in normalised units, not a validated engineering tool.
