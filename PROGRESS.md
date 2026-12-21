# Progress

Working state for resolving the open questions in theory.md Section 11.
Claims are labelled **proven**, **checked** (numerically, on what), or **conjectured**.

Run tests: `python3 -m pytest tests -q -s`

## Status

| Milestone | Topic | Status |
| --- | --- | --- |
| M0 | Foundation library | done |
| M1 | Flatness proof, converse direction (Q1a) | done |
| M2 | Validity rate of polynomial connections | done (negative result) |
| M3 | Alternative flat outputs (Q1b) | done |
| M4 | Connections valid by construction (Q3) | done |
| M5 | Invariant cost (Q4) | done |
| M6 | Chart gluing (Q2) | done |
| M7 | Self-intersection (Q5) | done |

## Choices made

- **Units.** The library defaults to K = 1, so b is in units of mu0/4pi. Physical field per ampere is `K_SI * b`. Reason: keeps field-curve curvature and torsion at ordinary magnitudes.
- **Derivatives by Taylor-series arithmetic** (`src/coilflat/series.py`), not hand-written formulas. The flat map applied to a truncated series of b gives r, r', r'' exactly, in both directions.
- **BVP implemented as Hermite interpolation**, which is the same polynomial as FLASK Eq. (25) with R = I; the Gramian form is kept only as a cross-check.

## M0 Foundation — done

Code: `src/coilflat/core.py`, `series.py`, `testwires.py`. Tests: `tests/test_core.py` (7 pass).

What exists: flat map field → wire (`wire_jet_from_field`) and wire → field (`field_jet_from_wire`); Biot–Savart quadrature and exact straight-segment field; closed-form BVP at any order with cost; sampled validity checks (`check_path`, `Limits`); wire length along a flat path.

Results, all **checked** on random trigonometric wires (3 harmonics, 1.7–4 units from A):

- Round trip wire → (b', b'', b''') → wire with exact jets, 1433 points on 25 wires where the field curve is regular: worst relative error 1.1e-12 in r, 5.0e-10 in r', 1.0e-7 in r''.
- Torsion of the field curve is positive and equals |r − A| at every one of those points (rtol 1e-9).
- Round trip through Biot–Savart quadrature and spectral differentiation (no use of the b' formula's derivatives), 40 wires: worst relative error 2.5e-9 in r.
- The accumulation law b' agrees with physics: quadrature of b' matches the summed exact fields of a polyline, with the difference quartering when the segment count doubles.
- Length formula theory.md (3.5): matches |r'| to 1e-6 (limited by a finite difference in the test).
- BVP: Hermite and Gramian forms agree at orders 4, 5, 6; closed-form cost equals the integral of |w|^2.

Findings worth carrying forward:

- **The map is ill-conditioned for wire derivatives.** The r'' error above is conditioning, not a bug: a 1e-15 relative perturbation of the field jets moves r'' by about 3e-7 at an ordinary regular point. Bend-radius checks on reconstructed wires are therefore sensitive to the high derivatives of b. Relevant to M2 and M4.
- Near the singular set the error grows fast: where the regularity measure |b' × b''| / (|b'| |b''|) is below 0.01, r is recovered only to 2e-7 and r'' is meaningless.

## M1 Flatness proof — done

Code: `experiments/m1_converse.py`; test `test_converse_flatness`. Written up as Proposition 1 in theory.md Section 3.4.

- **Proven**: for C^4 b with b' x b'' != 0 and positive torsion, and either sign eps, the wire r = A + eps K tau B satisfies the coil dynamics. Together with the forward derivation, regular solutions correspond one-to-one to pairs (b, eps). The proof is three polynomial identities; each expands to zero in sympy.
- **Checked** against direct Biot-Savart integration: 10 perturbed-helix field curves (not derived from wires), both branches, relative error 5.7e-16.
- **Proven, new**: the construction gives sign(D) b', so a field curve with negative torsion reconstructs a wire that produces -b. Negative torsion is the mirrored design, not a breakdown.

Note for later: a first attempt to have sympy simplify the full expression in one go did not finish in two minutes. Split identities are the workable route for symbolic checks here.

## M2 Validity rate — done (negative result)

Code: `experiments/m2_validity.py` (about 2 min), `experiments/m2b_free_field.py`. 300 pairs per cell, random trigonometric wires 1.7–4 units from A, paths sampled at 200 points. All results **checked numerically** on this wire family only.

Tiers: T1 = torsion > 0 and regularity > 0.02; T2 = T1 and 0.5 <= |r−A| <= 8; T3 = T2 and wire curvature <= 10.

**A. Both endpoints on the same valid wire, T = parameter gap.** Fraction valid T1 / T2 / T3:

| gap | r = 4 | r = 5 | r = 6 |
| --- | --- | --- | --- |
| 0.1 | 1.00 / 1.00 / 0.99 | 1.00 / 1.00 / 1.00 | 1.00 / 1.00 / 1.00 |
| 0.4 | 1.00 / 0.99 / 0.54 | 1.00 / 0.99 / 0.96 | 1.00 / 1.00 / 0.99 |
| 0.8 | 0.97 / 0.95 / 0.11 | 0.98 / 0.96 / 0.53 | 0.99 / 0.97 / 0.87 |
| 1.6 | 0.68 / 0.53 / 0.01 | 0.76 / 0.65 / 0.02 | 0.79 / 0.73 / 0.13 |

The polynomial tracks the true wire (median deviation 1e-11 at gap 0.05, r = 6; 4e-3 at gap 0.8). Higher order is better here.

**B. Unrelated endpoint jets** (different wires, random or velocity-aligned field displacement, best of 5 durations): T1 about 0.16–0.28, T2 and T3 at most 0.003, at every order and separation. Caveat: the two endpoint wire positions are typically several units apart, so many of these connections are physically unreasonable to begin with.

**C. Target on a slightly perturbed copy of the same wire** (every coefficient moved by relative delta). T2 fractions at r = 5, shown as gap 0.2 / gap 0.4:

| delta | endpoint shift | field value fixed | field value free |
| --- | --- | --- | --- |
| 0.003 | 0.010 | 0.20 / 0.55 | 0.66 / 0.97 |
| 0.01 | 0.035 | 0.05 / 0.25 | 0.27 / 0.71 |
| 0.03 | 0.10 | 0.01 / 0.04 | 0.06 / 0.31 |
| 0.1 | 0.35 | 0.00 / 0.01 | 0.01 / 0.06 |

T3 (bend radius) is at most 0.07 in every cell of C, including delta = 0.003.

**Conclusions.**

- Polynomial connection works only between flat states that are nearly consistent with a single wire. A target displaced by 1% of the wire's distance from A already fails most of the time; unrelated states essentially always fail.
- Mechanism (argued, consistent with the numbers): a mismatch e in a low-order component of the flat state over duration T must be absorbed by derivative corrections of order e / T^j, and the wire depends on the third derivative of b for position and up to the fifth for curvature. Steering cost relative to the same-wire connection grows by 2 to 4 orders of magnitude at delta = 0.03, and by roughly a factor 100 per unit of order r. Longer T tolerates more mismatch, as observed (gap 0.4 beats 0.2).
- Leaving the intermediate field value free (closed-form minimum-cost choice) roughly triples the valid fraction. It should be the default: the field value matters only at the goal.
- In case C higher order hurts (r = 4 beats 5 beats 6), the opposite of case A.
- Bend radius is the binding constraint and is almost never met away from the same-wire case.
- Limits of this measurement: one wire family; durations not optimised in C; endpoint jets were not reparameterised to suit T; thresholds are arbitrary.

**Consequence for the plan.** Uniform sampling of full flat states, as FLASK does, is not viable here: the valid neighbourhood of a node is a thin tube in a 12 to 18 dimensional space. Changes:

- M3 gains priority: a flat output needing fewer derivatives attacks the cause directly.
- M4 is widened beyond torsion positivity to "connections valid by construction": (a) validity as a function of steering-cost ratio, to size the cost ball; (b) targets generated from geometry (propose a wire-space continuation, convert to a consistent jet) instead of sampled jets; (c) free field value and reparameterised endpoint jets as standard.
- Risk to raise with the user if M3 and M4 do not recover a usable connection rate: the flat map would then serve for exact reconstruction and for hitting the field target on the final connection, while search happens in wire space. That would be a change of approach and is the user's decision; not proposing it yet.

## M3 Alternative flat outputs — done

Code: `experiments/m3_outputs.py`; test `test_m3_outputs`. Notation: A at the origin, rho = (x, y, z), R = |rho|, M(rho) u = K rho x u / R^3 so that b' = M rho'.

**Structure of the system.**

- **Proven (symbolic)**: growth vector (3, 6). The brackets of the input fields are [g_i, g_j] = eps_ijk (0, H e_k), with H the Hessian of K/R, and det H = 2K^3/R^9 is never zero. The system is controllable everywhere off A, in one bracket step.
- **Proven (symbolic)**: symmetries are translations of b (3 parameters), rotations about A acting on r and b together (3), and scaling r -> lambda r, b -> b / lambda (1).
- **Proven (short argument)**: an output invariant under a one-parameter symmetry group is not flat, because two different trajectories then share the same output. In particular a flat output must depend on all three components of b.

**Candidates.**

| Output | Flat? | Derivatives for wire position | Why |
| --- | --- | --- | --- |
| b | yes (Proposition 1) | 3 | reference |
| (n, c.b), c a fixed axis | no | 1 | invariant under translating b across c; R = K c.(n x n') / (c.b)' holds (checked, 2.6e-14) but the other two field components need a quadrature |
| any output built from R, \|b\|, n.b and other rotation invariants | no | – | invariant under rotations |
| any output invariant under the scaling, e.g. R b | no | – | invariant under scaling |
| b − Psi(r) with the first derivative confined to one direction a(r), and that direction field integrable | does not exist | – | would need H grad g = 0 for a non-constant g; H is invertible |
| leaf output, below | no, one quadrature short | 1 | invariant under translating b along the axis |

**The leaf output (new).** Fix an axis e (taken as z). Define

    y1 = z^2 / R^3
    y2 = b_x + K y z / R^3
    y3 = b_y − K x z / R^3

- **Proven (symbolic identities)**: y2' = K (y/z) y1' and y3' = −K (x/z) y1'. So the first derivative of the output gives the wire direction, y/z = y2'/(K y1') and x/z = −y3'/(K y1'), and then R = cos^2(theta) / y1. The wire position needs one derivative, not three.
- **Checked against Biot-Savart**: 20 arbitrary polynomial outputs, wire rebuilt from y and y' only, field computed from the exact fields of a fine polyline; b_x and b_y match the prediction to 4e-7 relative, with the error quartering on refinement (pure discretisation error).
- Where it comes from: the surfaces z^2/R^3 = const (the shape of dipole field lines, revolved) are exactly those on which the two transverse field components are path-independent. Derivation: the transverse field component b_c is path-independent on a surface with normal nu exactly when e_c . H nu = 0; asking this for both transverse components forces H nu parallel to e, which gives nu parallel to e − (3/2)(n.e) n, and that plane field integrates to z^2/R^3 = const. On such a surface the potentials of b_x and b_y are −K y z/R^3 and K x z/R^3.
- What it does not give: the axial component b_z, which is the integral of K (x y' − y x') / R^3 along the wire. Singular where y1' = 0 (wire moving within a leaf) and at z = 0.

**Lower bound (argued, not proven).** For outputs that are functions of the state: if the output's first derivative spans all three directions the output is not flat; if it spans a plane (as b does) each further derivative yields at most one new scalar equation, so at least three derivatives are needed and b is optimal in that class; if it spans a line, two equations arrive at first order. A fully flat output of the last kind would need Psi with rank(D Psi − M) = 1 and a non-integrable direction field. Whether one exists is **open**; the governing condition is H w = (w . curl w) a together with H = [grad a_c x w] + a (curl w)^T. Outputs depending on derivatives of the input were not examined.

**Answer to question 1b.** No fully flat output with fewer derivatives was found, and none exists in the classes ruled out above. But the leaf output is a better planning space than b on the evidence so far: two of three field components exact by construction, wire position at first order, tangent at second, curvature at third (against third, fourth, fifth for b). The price is one scalar goal, the axial field, met by search instead of by construction.

**Consequence for the plan.** M4 now starts by repeating the M2 measurement in the leaf output space (orders 2 to 4). If connections there are valid at useful rates, the planner is built on the leaf output, with the axial field as a one-dimensional goal test, and the original torsion-certificate work becomes secondary. This stays within the project's approach (a partially flat output in place of a fully flat one), so no decision is needed from the user; it will be reported.

## M4 Connections valid by construction — done

Code: `src/coilflat/leaf.py`; `experiments/m4_leaf_validity.py`, `m4b_bend_baseline.py`, `m4c_tau_gauge.py`; tests `test_leaf_roundtrip`, `test_tau_gauge`. Same wire family, limits and sample counts as M2 (300 pairs per cell). All results **checked numerically** on that family.

**Result 1: the leaf map is well conditioned.** Round trip wire -> output -> wire on 1403 points: relative error 7e-16 in r, 4e-15 in r', 9e-14 in r''. (The field-curve map gave 1e-12, 5e-10, 1e-7.)

**Result 2: the leaf output with y1 as the path parameter ("tau gauge").** Let tau = z^2/R^3 and P = (q, p) = (x/z, y/z). Then

    wire:   R = 1 / (tau (1 + p^2 + q^2)),  direction (q, p, 1) / sqrt(1 + p^2 + q^2)
    field:  b_x + K y z/R^3 =  K * integral of p dtau  + const
            b_y − K x z/R^3 = −K * integral of q dtau  + const

- **Proven** (it is the M3 identities reparameterised): any smooth P(tau) on tau > 0 is a wire on the z > 0 side. There is no torsion or regularity condition left to violate; the only remaining constraints are the physical ones (distance bounds, bend radius, obstacles). This is the "valid by construction" family that question 3 asked for.
- The flat state of order r is (Y, P, P', ..., P^(r−2)) with Y = integral of P dtau: a chain of integrators in tau, two components. Wire position depends on (tau, P) with no derivative at all; tangent needs P', curvature P''.
- tau is a geometric quantity, so there is no free duration and no parameterisation gauge.
- **Checked against Biot-Savart**: 20 random connections, transverse field from the exact fields of a fine polyline against K [Y] minus the boundary terms: 5e-6 relative, quartering on refinement.

**Result 3: validity rates.** Fraction of connections meeting distance bounds and bend limit, target on a perturbed copy of the wire (case C), gap 0.2:

| delta (endpoint shift) | field curve b, r = 5, field free | tau gauge, r = 2, field fixed | tau gauge, r = 2, field free | tau gauge, r = 3, field free |
| --- | --- | --- | --- | --- |
| 0.003 (0.01) | 0.00 | 0.47 | 0.98 | 0.90 |
| 0.03 (0.10) | 0.00 | 0.16 | 0.97 | 0.58 |
| 0.3 (0.96) | 0.00 | 0.24 | 0.94 | 0.22 |

Distance bounds alone, with the field free, pass 97–100% at orders 2 and 3 and 88–99% at order 4, across all perturbation sizes. On the same wire (case A) the tau gauge passes distance 0.88–1.00 and distance plus bend 0.58–0.97.

Reading the table:

- Order 2 with the field free means P is interpolated linearly in tau. It gives a continuous wire with tangent kinks at the nodes; order 3 gives a tangent-continuous wire.
- Fixing the transverse field of a short connection costs a lot (0.94 -> 0.24 at the largest shift). The field value should be left free on interior connections and imposed only on the last one, or spread over several.
- In the earlier, ungauged leaf space (`m4_leaf_validity.py`) the chart and distance tiers already passed 0.6–1.0 but bend passed only 0.0–0.7, and mostly below 0.4; the gauge choice accounts for most of the bend improvement.
- Baseline (`m4b_bend_baseline.py`): a cubic Hermite curve drawn directly in wire space between the same endpoints passes 0.93–0.98 at small shifts and 0.05–0.33 at the largest. The tau-gauge order-2 connection is comparable at small shifts and better at large ones, though it does not match tangents, so the comparison is not like for like.

**What was not done.** The Bernstein-coefficient certificate and the Bezier control-polygon test for positive torsion of polynomial field curves, as originally planned for M4, were not implemented. They address validity in the field-curve space, which M2 showed to be impractical and which the tau gauge makes unnecessary. A Bernstein-type certificate remains relevant for the distance and bend limits in the tau gauge (they are rational in polynomial P); left for whoever builds the planner.

**Limits.** One wire family; z > 0 half-space only; tau must be monotone along a connected piece of wire, so a wire that turns back across the leaves needs a junction (M6); the axial field component is still a quadrature.

**Answer to question 3.** Yes, but not in the field-curve space: in the tau gauge of the leaf output every smooth path is a valid wire by construction.

**Consequence for the plan.** M5, M6 and M7 are carried out in the tau gauge. For M5 the parameterisation question dissolves (tau is geometric), leaving the choice of cost, the length bound, and the literature check.

## M5 Invariant cost — done

Code: `experiments/m5_cost.py`; test `test_m5_length_bound`.

**Length bound.**

- **Proven**: L >= (R_min^2 / K) |delta b|, where R_min is the smallest distance from A along the wire. Proof: |db| = K |rho x d rho| / R^3 <= K |dl| / R^2 <= K |dl| / R_min^2, and |delta b| <= integral of |db|.
- Tight: equality holds for a circular arc centred on A at radius R_min, including multi-turn loops.
- **Checked**: 2000 random wire segments, ratio L K / (R_min^2 |delta b|) has minimum 1.002 and median 5.3; circular arc gives 1.000000.
- Use: with R_min the lower distance limit of the winding volume, (R_min^2 / K) |B_d / I − b| is an admissible estimate of the copper still needed. Combined with the straight-line distance to a required terminal, the estimate is the larger of the two.

**Which cost to use on connections.** In the tau gauge wire length is an ordinary integral over tau of a function of (tau, P, P'), evaluated by quadrature on the closed-form path.

- **Checked**: on same-wire connections of order 4 the path length matches the true wire length to a median relative error of 2.5e-9. In about 1–3% of connections (by order) the polynomial strays and the length is off by more than 1%; these are connections over spans where tau is nearly stationary.
- **Checked**: rank agreement with wire length over valid connections from one start to 40 targets, median over 40 starts. Steering cost (integral of the squared pseudo-control): Spearman 0.60 at order 2, 0.35 at order 3. Straight-line distance between the endpoints: 0.999 and 0.96.
- The steering cost is a poor proxy for copper. Wire length itself is cheap to compute and has no parameterisation ambiguity, so it should be the edge cost; straight-line distance is a good cheap ordering for choosing which node to connect from.
- In this sample, choosing the target with the lowest steering cost lost under 1% in length per unit distance against the best choice; the weak correlation did not translate into a large loss here.

**Free duration.** The planned comparison of optimised against fixed duration was not run. In the tau gauge there is no free duration: the path parameter is a geometric quantity fixed by the endpoints. The corresponding free quantity is the transverse field value at interior nodes, measured in M4 (leaving it free raises validity from 16–47% to 94–98%). In the field-curve space the comparison would be moot after M2.

**Literature on optimality without optimal steering.** Three searches, abstracts and summaries only; the full texts were not read, and the statements about how they apply here are my reading.

- Li, Littlefield, Bekris, "Asymptotically Optimal Sampling-based Kinodynamic Planning", IJRR 2016, arXiv:1407.2896. SST and SST* give asymptotic near-optimality and optimality using forward propagation only, with no steering function.
- Hauser and Zhou, "Asymptotically Optimal Planning by Feasible Kinodynamic Planning in State-Cost Space", IEEE T-RO 2016, arXiv:1505.04098. A meta-algorithm (AO-x) that turns any feasible kinodynamic planner into an asymptotically optimal one by adding accumulated cost as a state coordinate; needs no steering function or boundary-value solver. A refined analysis is arXiv:1909.05569.
- Schmerling, Janson, Pavone, "Optimal Sampling-Based Motion Planning under Differential Constraints: the Driftless Case", ICRA 2015, arXiv:1403.2483. Asymptotic optimality of DPRM and DFMT for driftless control-affine systems. Whether it tolerates approximate local connections could not be confirmed from the search results.

How they apply (my reading): the coil system is driftless and control-affine, and wire length is the integral of |u|, so the Schmerling et al. setting is the closest theoretical match. It would need the optimal local connections, which are the shortest-wire curves between two states of the coil system and are not known. With the polynomial connections used here, which are not length-optimal, the route to an optimality guarantee is the state-cost construction of Hauser and Zhou: plan in the tau-gauge state augmented with accumulated wire length. FLASK's own optimality result does not transfer, since it is for the steering cost.

**Answer to question 4.** Yes. Wire length is itself parameterisation-invariant and computable on closed-form connections, so it replaces the steering cost as the edge cost; in the tau gauge the parameterisation issue disappears altogether. The proven bound gives the admissible estimate. An optimality guarantee for copper is not proven; the candidate route is named above.

## M6 Chart gluing — done

Code: `experiments/m6_gluing.py`; test `test_m6_gluing`.

**Design built.** One circular turn of radius 2 about A in the x-z plane (a planar arc through A: outside the field-curve chart, and crossing z = 0 where the tau gauge ends), joined at 40 degrees from the axis to a tau-gauge segment, finished with a radial lead. Target: a full field vector at A.

| Edge type | Field | How it is obtained |
| --- | --- | --- |
| circular arc about A | K * angle / radius along the plane normal | exact closed form |
| tau-gauge segment, P(tau) a C^1 cubic spline through 25 knots | transverse (b_x, b_y) | exact: linear in the knots, so a closed-form smooth correction of the interior knots sets it |
| same | axial b_z | quadrature; matched by bisection on one scalar, the winding of the base curve |
| radial lead | zero | exact |

**Result, checked against Biot-Savart on a polyline of the whole wire.**

- Target (−0.08, −3.4716, 0.10) in units of K: found after 7 sampled candidates. Total field error 6.6e-7 and 1.7e-7 at 4000 and 8000 points per edge, 1.6e-10 after extrapolation; that is discretisation error of the check, not of the design.
- Segment field from the closed forms and from Biot-Savart agree: (−0.08, −0.33, 0.10).
- Lead contributes 6e-18. Loop matches its closed form to 1.6e-7 (polyline error).
- Segment length 2.41, distance from A between 1.21 and 2.00, maximum curvature 9.03 against a limit of 10. The M5 bound gives 0.52 for this field, so the segment is about 4.6 times the lower bound.
- Batch of 12 random segment-field targets in the box b_x in [−0.2, 0.2], b_y in [−0.5, −0.15], b_z in [−0.2, 0.2], at most 25 candidates each: 10 solved, after 1 to 18 candidates (median 4); worst total field error 4e-10. Two not solved within 25.

**The junction hypothesis.** Confirmed in this instance (checked numerically, one design). At the junction the wire is continuous (gap 8e-16) and tangent-continuous (angle 0.0 degrees), and the curvature jumps from 0.5 on the loop to 4.0 on the segment. Seen from the segment side, the field curve is regular there: regularity measure 0.96, and its torsion equals the distance from A (2.0) as Proposition 1 requires. Seen from the loop side the field curve is a straight line. So a curvature jump at a tangent-continuous junction is what lets a three-dimensional piece start at a regular state next to a planar piece. With continuous curvature the field curve's curvature would have to pass through zero at the junction.

**Negative results on the way, kept because they shape how a planner must work.**

1. A single order-3 connection carrying the whole transverse field never met the bend limit: over 60 sampled end states the best curvature was 13 and the median 464 (limit 10). The field demanded exceeded what that length of wire can produce.
2. A spline through naive knot spirals (|P| interpolated linearly, azimuth linear in knot index) had curvature 27 to 400 before any correction. Straight lines in P are not gentle wires; the base curve must leave the junction with the loop's own slope and change smoothly.
3. Knots sampled uniformly along a wire-space guide whose tau levels off (curvature 5 to 45): where tau stops advancing, dP/dtau blows up. Knots should be uniform in tau.
4. Target (0.10, 0.15, 0.08) for the segment, whose b_y opposes the sense in which the segment naturally continues the loop: not solved in 300 candidates. Corrections of 0.5 to 2 in P were needed. A segment of this length cannot reverse its natural field; a planner needs more wire (more edges) for such targets, which this demonstration does not attempt.

**What was not built.** A tree planner over many edges; edges on the z < 0 side (the formulas are sign-agnostic but untested there); general planar arcs with varying radius (only the circular arc was used). The demonstration is a single segment found by sampling three numbers plus one bisection.

**Answer to question 2.** Yes, in the sense tested: different charts are used as different edge types, joined with continuous tangent and a curvature jump, and their fields add. One design was built and verified end to end. Crossing the singular set within one chart remains impossible; gluing replaces it.

## M7 Self-intersection — done

Code: `experiments/m7_selfint.py` (40-target run: `python3 experiments/m7_selfint.py 40`, about 7 minutes); test `test_m7_layering`.

**Layering facts.**

- **Proven**: a piece of wire along which tau is strictly monotone cannot meet itself, since distinct points on it have distinct tau.
- **Proven**: |grad tau| <= 2 / (sqrt(3) R^2). With tau = cos^2(theta)/R, |grad tau|^2 = cos^2(theta) (1 + 3 sin^2(theta)) / R^4, whose maximum over theta is (4/3)/R^4.
- **Proven** from it: two points closer than D, both at distance at least R0 from A, differ in tau by at most G D with G = 2 / (sqrt(3) (R0 − D/2)^2). So clearance between tau-gauge wire only needs testing inside a tau window of width G D.
- **Checked**: 200,000 random point pairs closer than D in the shell 0.5 <= R <= 3: largest |d tau| / (G |dx|) is 0.77.

**Experiment.** Problem set: the M6 task for 40 random field targets, clearance D = 0.10, arc length 3D exempt around shared points. The same 109 candidates (each already meeting the field target and the distance and bend limits) were given to three acceptance tests.

| Test | What it does | Candidates accepted | Targets solved | Total check time |
| --- | --- | --- | --- | --- |
| none | M6 as is | 109 | 32 of 40 | – |
| full | all-pairs clearance on the finished wire (the lazy method's check) | 34 | 20 | 3.30 s |
| window | same, segment-segment pairs restricted to the tau window | 34 | 20 | 2.58 s |
| rule | pointwise tests only: closed-form distance to the loop and to the lead, and a winding-rate limit | 26 | 16 | 0.019 s |

- The windowed test gave the same verdict as the full test on all 109 candidates, with 2.35 million segment-segment pair tests against 20.96 million (9 times fewer). Its total time fell less (the loop and lead tests dominate and were not windowed).
- The pointwise rule never accepted a candidate the full test rejected (0 of 109). It rejected 8 of the 34 the full test accepted: it is sufficient, not necessary, and cost 4 of 20 solvable targets. It was about 170 times cheaper.
- Why candidates failed the full test: segment too close to the loop 71 times, lead too close to the loop 17, lead too close to the segment 3, segment too close to itself 0. In this problem the conflict is between edge types, not within the tau-gauge segment.
- Clearance costs solutions: 32 targets solvable without it, 20 with it, under the same budget of 25 sampled end states.

**Negative result.** The first pointwise rule, "keep the segment inside the ball R <= loop radius − D", accepted nothing: a segment leaving the loop tangentially stays near the loop's radius for longer than the exempt arc. Replaced by the exact distance from a point to the loop circle, which is also a function of the point alone.

**What was not done.** The workplan asked for ancestor checks with rechecking at splices. No tree planner exists in this project, so there are no splices to recheck; the windowed test is the nearest analogue and is what was measured. The statements below about bidirectional search and rewiring are consequences of the layering facts, not experiments.

**Answer to question 5.** Largely yes, for wire planned in the tau gauge.

- Within the tau gauge, tau is a layering coordinate: pieces with disjoint tau ranges cannot intersect, and clearance is a test over a bounded tau window. Splicing two such pieces, as bidirectional search and rewiring do, therefore needs rechecking only where their tau ranges come within G D of each other, not along their whole history. (Proven as stated; not exercised in a planner.)
- Against fixed edge types with closed-form distance (the loop, a radial lead), clearance is a pointwise state constraint, which fits FLASK's fixed occupied region.
- Still history-dependent: pieces in different charts planned at the same time (two tau-gauge segments about different axes, or on opposite sides), and any lead whose position depends on where the wire ends.

## All milestones done

Summary of answers to theory.md Section 11:

1. Flat on the regular set: proven (Proposition 1). No fully flat output with fewer derivatives found; the field curve is optimal in its class (argued). A partially flat output needing one derivative exists (new).
2. Charts glue as edge types with tangent-continuous junctions and a curvature jump: one design built and verified.
3. Valid by construction: yes in the tau gauge of the partially flat output; not achieved, and no longer needed, in the field-curve space.
4. Use wire length as the edge cost; length bound proven and tight. Optimality guarantee open.
5. Self-intersection: layering in tau makes it local; pointwise for fixed closed-form edges.

Open after this work: existence of a fully flat output with fewer than three derivatives; a proof for the lower-bound argument; a multi-edge tree planner in the tau gauge (none was built: every design here is one segment); an optimality guarantee for copper; behaviour on the z < 0 side and with several axes; everything beyond free space.

---

# Phase 2: a planner in the tau gauge

Phase 1 entries above are left as written. Run tests: `python3 -m pytest tests -q`.

## Phase 2 status

| Milestone | Topic | Status |
| --- | --- | --- |
| N0 | theory.md Sections 4 and 6 rewritten for the tau gauge | done |
| N1 | Tree planner; solve the Phase 1 failure case | done |
| N2 | Reach and cost on 100+ targets | done (31% solved; reach-limited) |
| N3 | Baselines: segment propagation, gradient shape optimisation | done (baselines win: 118 and 120 of 120 against 37) |
| N4 | Coverage: z < 0, second axis, a closed coil | done (representation complete; no reach gain) |
| N5 | Clearance inside the planner | done (exact against all-pairs; 23 clear designs against 9) |
| N6 | Copper optimality by the state-cost construction | done (did not converge) |
| N7 | Robustness: second wire family, thresholds, certificates | done (order-2 rate robust, order-3 not; bend sampling gap fixed) |
| N8 | Fully flat output with fewer derivatives (two iterations) | done (numerical evidence against; no proof) |

## N0 theory.md rewrite — done

- Section 4 is now "Planning in the tau gauge": state and linear dynamics, edge types and junction rule, the planning problem (transverse exact, axial as goal test), extension rules taken from the Phase 1 measurements, validity checking.
- Section 5 is the field-curve formulation as a negative result, condensed from the old Sections 4 and 5.
- Section 6 restates which FLASK guarantees carry over. Nothing there is proven for the coil problem; each item is marked as holding, failing or open.
- The status paragraph at the top and the closing section were updated to match. The previous version of the file is at `/tmp/claude-1010/s/630379312885/scratchpad/theory.before_phase2.md` (temporary location).

One new observation, written into Section 6 and labelled there: with the axial field dropped from the state, the system (r, b_x, b_y) is differentially flat in FLASK's sense with the leaf output as flat output (one derivative for the state, two for the input). This follows from the M3 identities; it is the precise sense in which the transverse problem inherits FLASK's framework. Not a new computation.

No code changed; the 14 tests were not affected.

## N1 Tree planner — done

Code: `src/coilflat/planner.py`, `experiments/n1_planner.py`; tests `tests/test_planner.py` (3 tests; suite now 17, all passing).

**What the planner is.**

- Nodes: (tau, P, P') with accumulated Y, axial field, length, wire position and the branch's field so far.
- Extension: closed-form propagation with a constant pseudo-control P'' over a step in tau (P quadratic on the edge), six controls tried per step, best valid one kept. Three kinds of step: aimed at the target field (30%), aimed at a random field in the box reached so far (40%), and a state-space RRT step extending the node nearest in straight-line distance (30%).
- The tree grows under tighter limits than the final ones (distance floor times 1.3, bend limit times 0.5), and a node is closed after three failed expansions.
- Goal: when a node's field is within 0.15 of the target and within 0.3 times its tau span, the branch is finalised: a minimum-norm correction over four smooth modes per component, vanishing with zero slope at both ends, found by Gauss-Newton. The transverse part of that correction is linear; the axial part is not. The result must meet the full limits.
- Restarts: trees of 1500 nodes until the time budget is spent.
- The tree grows tau edges only. The circular loop and the radial lead are fixed edges before and after the branch, as in M6. There is no rewiring or splicing.

**Result on the Phase 1 failure case** (segment field (0.10, 0.15, 0.08) after the loop; M6 failed on it in 300 candidates). All **checked** by Biot-Savart on a polyline of the whole wire at 4000 and 8000 points per edge.

| Seed | Outcome (20 s budget) | Time | Trees | Length | Max curvature | Distance from A | Field error, extrapolated |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | not solved | 20 s | 3 | – | – | – | – |
| 1 | solved | 11.3 s | 2 | 1.99 | 6.35 | 0.69–2.00 | 1.8e-13 |
| 4 | solved | 1.2 s | 1 | 3.06 | 6.37 | 0.79–2.17 | 1.8e-13 |
| 5 | solved | 10.1 s | 2 | 1.94 | 9.12 | 0.72–2.00 | 1.8e-13 |
| 6 | not solved | 20 s | 4 | – | – | – | – |

- 3 of 5 seeds solved within 20 s. Raw polyline errors are about 6e-7 and 1.6e-7 at the two resolutions, quartering as expected.
- Junction with the loop: gap 8e-16, tangent angle 0.0 degrees in every solved case.
- The proven length bound gives about 0.1 for this field, so these wires are roughly 20 times the bound. The bound is weak here because the segment must first undo its natural field.
- A target near the segment's natural field, (−0.08, −0.33, 0.10), is solved in well under a second (test `test_planner_solves_natural_target`).

**What failed on the way, in order.** Each is a finding about planning in this space.

1. Position-step extension (move P by a random step, secant slope): 11% of edges valid, then 1–5% in a controlled check. Cause: wire curvature is about 0.25 |P''| near the junction, and a 30% change of slope over a step of 0.03 in tau already gives curvature 17. Steps must be sampled in P'', not in P. With constant-P'' propagation 47% of edges are valid.
2. Greedy steps toward the target field alone stalled at field distance 0.12. The nodes nearest the target in field space sat at the distance floor with no valid children and were chosen again and again. Closing nodes after failed expansions and adding random-field steps fixed the stall.
3. Finalising branches that had only just reached the target region failed every time: such branches were short (tau span 0.3–0.55), already at curvature 8–9 and at the distance floor, and the correction drove curvature into the hundreds or thousands. Growing the tree under tighter limits than the final ones left the slack the correction needs.
4. A single-parameter twist search for the axial field plus a one-profile transverse correction succeeded on 1 seed of 4. The multi-mode minimum-norm correction, combined with item 3, is what made the planner usable.
5. One large tree was less reliable than several small ones: successes came within 1–5 s or not at all, hence restarts.

**Limits of what is shown.** One start geometry; five seeds on the hard target; success is stochastic (3 of 5 at 20 s). No optimisation of length. Checks are sampled. N2 measures reach properly.

## N2 Reach and cost — done

Code: `experiments/n2_reach.py` (120 targets, 20 s each, 6 processes, 324 s wall), `experiments/n2b_reach_analysis.py` (about 4 minutes). Outcomes and solved designs are stored in `experiments/results/n2_reach.json` for N3. All numbers **checked numerically** on this one task: a segment leaving the M6 loop at its junction, targets with magnitude uniform in [0.05, 0.6] and direction uniform on the sphere, one run per target.

**Headline.** 37 of 120 targets solved (31%).

| Target magnitude | Solved | Median length / bound |
| --- | --- | --- |
| 0.05–0.15 | 12 of 23 | 21.8 |
| 0.15–0.30 | 12 of 36 | 11.9 |
| 0.30–0.45 | 9 of 32 | 7.3 |
| 0.45–0.60 | 4 of 29 | 9.7 |

| Target's y component (a segment continuing the loop makes −y) | Solved |
| --- | --- |
| below −0.1 | 11 of 31 |
| within 0.1 of zero | 21 of 53 |
| above 0.1 | 5 of 36 |

- When solved: median 3.2 s (90th percentile 17.2 s), median 774 nodes and 13 finalisation attempts. Timing was taken with six processes running at once.
- Every solved design verified by Biot-Savart on the whole wire: worst error 7.4e-7 at the finer resolution, 8.0e-10 extrapolated.
- Solved designs: median maximum curvature 7.6 (limit 10); smallest distance from A across all of them 0.65 (limit 0.5).
- Wire length over the proven bound: median 13.5, from 1.7 to 51.7. The planner does not optimise length, and the bound ignores the need to get from the junction to where field can be made.

**Why targets fail.** Exploration trees with no goal (5 trees, 20,000 nodes) show which segment fields one branch from this junction reaches:

| Direction (within 20 degrees) | Nodes | Largest magnitude reached |
| --- | --- | --- |
| +z, −z (axial) | 381, 607 | 2.21, 2.08 |
| −y (the loop's own sense) | 2912 | 1.09 |
| +x, −x | 229, 142 | 0.62, 0.62 |
| +y (against the loop's sense) | 79 | 0.25 |

- The reachable set is strongly lopsided. Against the loop's sense it extends to about 0.25, under half the largest target magnitude asked for. Axial field is cheap (winding about the axis); the transverse field opposing the start is expensive.
- Success tracks distance to the reached set: 55% when the nearest explored field is within 15% of the target's magnitude, 36% for 15–30%, 8% for 30–60%.
- Split of the 83 failures by that measure: 68 have no explored field within 15% of their magnitude; 15 lie inside the explored set and still failed, 10 of those after finalisation attempts.
- The measure is rough. 19 targets classed as out of reach were solved, because exploration under-samples the set and the finalisation moves the field by up to 0.15. So "68 out of reach" overstates it; what is solid is the direction table and the trend.
- Among targets inside the explored set, success falls with magnitude: 4/4, 5/7, 6/11, 3/11 across the four magnitude bands. Larger fields need longer branches, and the finalisation gate (field distance at most 0.3 times the tau span) and the single correction step then bind.
- By the planner's own counters: 38 failures never made a finalisation attempt; 45 made attempts and none met the limits.

**Conclusions.**

- The limit is reach of a single tau-gauge branch from a fixed start, not accuracy or speed. One branch has monotone tau, lives on one side of one axis, and starts with the loop's tangent.
- The fixes are structural and belong to N4: the other side (z < 0), a second axis, and junctions that let the wire turn back, so that a field opposing the start can be made by a piece travelling the other way.
- Within reach, the weak point is finalisation of long branches.

**Not measured.** Several seeds per target (so the 31% mixes target difficulty with run-to-run luck; N1 saw 3 of 5 seeds succeed on one hard target); longer budgets; other start geometries.

## N3 Baselines — done (the baselines win)

Code: `experiments/n3_baselines.py`; results in `experiments/results/n3_A.json`, `n3_B.json`. Same 120 targets, loop, junction, distance and bend limits, and 20 s budget as N2. All **checked numerically** on this one task.

**A. Straight-segment propagation.** A tree of straight segments (length 0.1–0.3) with exact fields, searching all three components; the same step mix, node closing, growth margins and restarts as the tau planner; a final minimum-norm correction over smooth displacement modes makes the field exact.

**B. Gradient shape optimisation.** A clamped cubic B-spline leaving the junction tangentially (5–8 free control points); L-BFGS with numerical gradients on field mismatch plus penalties for the limits and a small length term; random initial shapes; the same exact correction at the end.

| | Tau-gauge tree (N2) | A: segments | B: gradient spline |
| --- | --- | --- | --- |
| Solved, of 120 | 37 | 118 | 120 |
| Time to solve, median | 3.2 s | 0.10 s | 4.4 s |
| Time to solve, 90th percentile | 17.2 s | 3.5 s | 6.9 s |
| Wire length, median over own solved | 2.10 | 3.04 | 2.63 |
| Wire length, median on the 37 solved by all three | 2.10 | 2.11 | 2.66 |
| Length over the proven bound, median | 13.5 | 3.8 | 7.2 |
| Maximum curvature, median | 7.6 | 5.1 | 5.1 |
| Field error after the final correction, worst | 8e-10 | 1e-10 | 9e-11 |

Solved by magnitude band (0.05–0.15, 0.15–0.30, 0.30–0.45, 0.45–0.60): tau 12/23, 12/36, 9/32, 4/29; A 23, 34, 32, 29; B all.

**Reading it honestly.**

- No target was solved by the tau planner and missed by a baseline. Every target was solved by at least one baseline.
- B is the like-for-like competitor: its output is a smooth curve, as the tau planner's is. It solved everything, usually from its first initial shape (median 1 start).
- A is fastest by far but its output is a polyline of about 10 vertices with a kink at each; its bend limit is turn angle per unit length, which is not the same thing as curvature of a smooth wire. As a search method it shows that reaching the field is easy when the path is unconstrained.
- Where the tau planner is ahead: on the 37 targets all three solved, its wire is shorter than B's on 23 and its median length is 2.10 against 2.66. Against A it is level (shorter on 17 of 37). That is a modest advantage on the subset it can reach.
- Length-over-bound medians are not comparable across columns as they stand: each is over a different set of targets, and the tau planner's set is skewed to small targets, where the bound is weakest.
- Why the baselines reach more: neither is confined to one side of one axis with a monotone path coordinate. The reach analysis of N2 said the tau planner's failures were mostly reach; this comparison confirms that the reach limit is the planner's representation, not the physics.
- The feature the tau gauge was chosen for, two field components exact by construction, did not matter here: a three-component Gauss-Newton correction over a few smooth modes made the baselines exact to 1e-10 as well.

**A defect found in passing.** One tau-planner design accepted in N2 has maximum curvature 11.0 against the limit of 10 when sampled at 40 points per interval; the planner checks at 24. Sampled checks miss violations between samples. Carried to N7.

**Consequence.** On the evidence so far the leaf-output planner is dominated on reach and speed by a standard gradient method, with a small length advantage where it works. Whether to keep it as the main line is the user's decision (dropping the leaf-output approach is reserved to them). Until told otherwise the workplan continues: N4 is the direct test of whether more charts and junctions close the reach gap. If they do not, the honest position will be that the tau gauge is a correct and well-conditioned parameterisation with a nice theory, and a worse planner than optimising the wire directly.

## Standing instruction from the user (2026-12-20): visualisation and inspectable artifacts

The user asked that visualisation tools be built and artifacts produced that they can inspect as the work goes. From now on every milestone ends by refreshing them.

- Tool: `experiments/viz.py`. `python3 experiments/viz.py all` writes `viz/data.json` (results, wire geometry of solved designs, milestone tables) and PNG figures in `experiments/figures/` (`reach.png`, `solved_by_magnitude.png`, `design_gallery.png`).
- Interactive page: `viz/index.html` reads `viz/data.json`. It has summary tiles, a scatter of which targets each method solves, a bar chart by magnitude, a 3-D viewer of each target's wire designs (drag to rotate), milestone status and a full table.
- Artifact: "Coil planner lab", private to the user, slug `db6a2732-4889-4582-87bd-d82e5d940a99`. Refresh by republishing `viz/index.html` and `viz/data.json` to that slug after each `viz.py export` (last version published: see the latest publish result; read the current one with get_artifact before republishing).
- New experiments must store enough to draw their designs (polyline points or branch knots) in their result files; `experiments/n3_baselines.py` and `experiments/n4_multichart.py` now do.

## N4 Coverage — done

Code: `src/coilflat/charts.py` (any axis, either side), direction-aware `TauBranch` and `plan_tree` in `src/coilflat/planner.py`, `experiments/n4_multichart.py`. The 17 existing tests pass with the changes.

**Part 1, charts: done. The reach gap did not close.**

- A chart is M = sigma Q: a rotation taking the chart axis to z, times an optional point reflection through A. Point reflection leaves the field unchanged, so the wire maps back with M and the field with Q alone. Branches may now run with tau decreasing; fields and length are for the direction of travel.
- **Checked**: on solved designs the chart's closed-form field, rotated to world coordinates, matches Biot-Savart of the world-space wire to 3e-13; worst junction gap over the batch 1.3e-15; the wire leaves along the loop's tangent (worst angle 0.16 degrees, measured from the first polyline segment).
- Multi-chart run on the 120 N2 targets (same budget, 6 processes, 359 s): axis along the target field (tilted towards the junction so the junction lies on the chart's side), plus the original z chart, cycled over restarts.

| | Single chart (N2) | Chart per target (N4) |
| --- | --- | --- |
| Solved, of 120 | 37 | 28 |
| Median time to solve | 3.2 s | 10.9 s |
| Median length | 2.10 | 2.84 |
| Solved by this and not the other | 17 | 8 |
| Solved by either | 45 | |

- By the target's y component (below −0.1, near zero, above 0.1): single chart 11, 21, 5; chart per target 5, 19, 4, of 31, 53, 36.
- Which chart solved, by position in the candidate list (axis along the target with tilt 0, 0.4, 0.8, 1.5; the z chart; two tilted charts along the opposite sense): 0, 1, 8, 8, 10, 1. The axis-along-target idea itself (the first two) solved one target. The motivating guess, that making the target axial puts it where reach is largest, was wrong in practice.
- Worst field error over the 28 solved: 6.9e-7 raw, 3.1e-10 extrapolated. Maximum curvature across them 10.0.
- Why it did not help (argued from the counters, not isolated by experiment): the start point and tangent are fixed by the loop, so changing the chart changes only how the same start is described; in charts where the junction sits near the chart's equator the root has large |P| or a slow tau rate and the tree dead-ends; and cycling charts divides the 20 s among them (median 4 trees per target).
- Net: 45 of 120 solved by one variant or the other, against 118 and 120 for the baselines. More charts for a single branch do not close the gap. What remains untested is chaining branches through junctions, which is also what the closed coil needs.

**Part 2, closed coil: done.**

Code: `experiments/n4_closed_coil.py`; result file `experiments/results/n4_closed_coil.json`; tests in `tests/test_charts.py` (3 tests; suite now 20, all passing). Figure `experiments/figures/closed_coil.png`; shown in the artifact.

**Construction.** A reference closed curve around the z axis on a cone of half-angle 50 degrees, distance from A varying between 1.2 and 2.0 (non-planar), is re-expressed as four tau-gauge pieces: B1 and B2 in the z-axis chart (tau increasing on one, decreasing on the other) and two caps C1 and C2, each in its own chart, covering the places where the z chart's tau turns back. Knots are taken from the reference with exact tangents, uniform in each piece's own tau. This is a construction by interpolation, not a design found by search.

**Why other charts are needed (proven, elementary).** Where tau of a chart turns back along the wire, d tau/ds = 0 and so dP/dtau is infinite: the turn cannot be represented in that chart at all. It has to be made in a chart whose own tau is monotone there.

**Results, checked by Biot-Savart on the closed polyline at 200 and 400 points per knot interval.**

| | Reference curve | Glued, four pieces |
| --- | --- | --- |
| Length | 7.9053 | 7.9052 |
| Maximum curvature | 0.807 | 0.875, 0.849, 0.890, 0.808 by piece |

- Field from the per-chart closed forms, rotated to world and summed, against Biot-Savart: difference 1.2e-14 (raw polyline error 4.6e-8 and 1.1e-8, quartering).
- Junctions: position gaps 3e-16 to 1.4e-15; tangent angles 0.0 degrees; curvature steps across the four junctions 0.808 to 0.834, 0.841 to 0.808, 0.848 to 0.798, 0.808 to 0.848.
- So gluing itself costs essentially nothing here: no extra length, and curvature within 10% of the reference.

**The cost is in choosing the cap charts.** The first attempt took each cap's axis as "outward direction plus 0.9 times the direction of travel". It satisfied every check (tau monotone at the knots, junction gaps 1e-15, field matching Biot-Savart to 3e-10) and produced a wire with maximum curvature 515 on one cap and 7.5% more length. A search over 600 random axes for the one with the most even tau rate over the cap fixed it completely. A chart being valid is not the same as a chart being usable; the evenness of d tau/ds along the piece is what matters.

**Moving the closed coil's field onto a target.** A minimum-norm mode correction spread over all four pieces, each in its own chart, vanishing with zero slope at every junction:

| Field offset asked | Length | Maximum curvature | Field error (extrapolated) | Largest coefficient |
| --- | --- | --- | --- | --- |
| 0.013 | 7.912 | 0.98 | 1e-14 | 0.04 |
| 0.027 | 7.930 | 1.27 | 2e-14 | 0.08 |
| 0.054 | 8.004 | 5.15 | 2e-14 | 0.15 |
| 0.108 | 8.408 | 49.0 (over the limit) | 1e-13 | 0.30 |

- Junctions stay closed and tangent-continuous in every case (gaps about 1e-15).
- The coil's own field has magnitude 2.39, so the largest offset met within the bend limit is about 2% of it. Correcting B1 alone failed even for 0.05: it needed a coefficient of 1.5.
- Reason (argued): the transverse field in a chart is K times the integral of P over tau, and this coil stays close to one leaf (tau spans only 0.22 to 0.32 on B1 and B2), so a change of field needs a large change of P. The mode correction moves P at fixed tau knots and cannot change a piece's tau range. Scaling the coil, the obvious way to change its field, is exactly what it cannot do.

**N4 conclusions.**

- Coverage is complete as a representation: any axis, either side, either direction of travel, and closed wires through junctions between charts, all verified against Biot-Savart.
- As a planner it did not gain reach (part 1), and as a design tool its closed-form correction is weak for wires that stay near one leaf (part 2).
- Chart choice matters far more than expected and needs a quality measure (evenness of the tau rate), not just validity.

**Not done.** A planner that chains branches through junctions by search; the closed coil was interpolated from a given curve. The z < 0 side was exercised in tests (`test_branch_in_any_chart_matches_biot_savart`) but not in a planned design.

## N5 Clearance in the planner — done

Code: `src/coilflat/clearance.py`, hooks in `src/coilflat/planner.py`, `experiments/n5_clearance.py`; results in `experiments/results/n5_clearance.json`; test `test_clearance_tests_agree_with_all_pairs` (suite now 21, all passing). Clearance 0.10, arc length 0.30 exempt around shared points, as in M7. All **checked numerically** on the N2 task.

**What the planner now does.**

- On every new edge: closed-form distance from six sample points to the loop (a state constraint), and pair tests against the same branch's earlier edges inside the tau window only, walking up the ancestors until the window is passed.
- On every finalised branch: the same two tests on the corrected wire, plus closed-form distance from the branch and from the loop to the radial lead. The correction moves the wire, so the edge-level tests alone are not enough.
- No rewiring or splicing exists in the planner, so that part of the milestone has nothing to test.

**(a) The designs N2 produced without clearance.** Of 37, the all-pairs ground truth accepts 9. Reasons for the 28 rejections (a design can have more than one): segment too close to the loop 18, lead too close to the segment 12, lead too close to the loop 4, segment too close to itself 0. The planner's cheap test gives the same verdict on all 37: no false accepts, no false rejects, 184 thousand pair tests against 446 thousand, 0.032 s against 0.274 s.

**(b) The 120 targets with clearance inside the tree** (same budget; 359 s wall).

| | Without clearance (N2) | With clearance (N5) |
| --- | --- | --- |
| Solved, of 120 | 37 | 23 |
| Of those, passing the all-pairs clearance check | 9 | 23 |
| Median time to solve | 3.2 s | 5.2 s |
| Median length | 2.10 | 1.75 |
| Median maximum curvature | 7.6 | 7.8 |

- Every one of the 23 accepted designs passes the all-pairs check: 0 false accepts.
- Fields verified by Biot-Savart: worst 7.4e-7 raw, 1.0e-9 extrapolated.
- Solved in both runs 15, only with clearance 8, only without 22. The 8 are run-to-run variation (the random stream differs once edges are rejected), not an effect of clearance.
- Edge-level rejections: 106,838 of 4.56 million edges tried (2.3%). Finalised branches rejected for clearance: 573. So most of the pruning happens at the end, on the corrected wire and the lead, not during growth.
- Pair tests inside the tree: 106 million over the whole batch.

**Reading it.**

- Clearance is cheap to enforce and exact against the ground truth on everything tested. As a method this part works.
- It raised the number of designs that are actually clear from 9 to 23 on the same budget, although the nominal solved count fell from 37 to 23. The N2 figure overstated what was usable.
- The lead is the awkward piece. It depends on where the branch ends, so it cannot be a state constraint, and 16 of the 28 unusable N2 designs failed on it. A planner that chose the lead's direction, or ended the branch pointing outward, would do better; not attempted.
- Agreement was measured on designs from this planner and this task only. The baselines of N3 were not given a clearance requirement, so the comparison in N3 stands as a no-clearance comparison.

## N6 Copper optimality — done (negative result)

Code: `max_length` and `coast` options in `src/coilflat/planner.py`; `experiments/n6_copper.py`; results in `experiments/results/n6_copper.json` and `n6_baselines.json`; figure `experiments/figures/copper_lengths.png`. The 21 tests pass with the planner changes. All **checked numerically** on the problems below; every final design verified by Biot-Savart (errors 4e-13 to 1e-10 extrapolated).

**Method.** State-cost construction: each node carries its accumulated length; a node is pruned when that length plus the proven lower bound on the copper still needed exceeds the current bound; a finalised branch longer than the bound is rejected. Solve, set the bound to 0.98 of the length found, repeat. 25 s per round, 120 s in total.

**Problems.** Start at the M6 junction, travelling along the loop (radius 2). Target: the field that continuing the circle through 0.2 or 0.4 rad would make. The circular arc, length 0.4 or 0.8, is a known good design. With the distance floor at 0.5 the true optimum may be shorter than the arc (the wire may move inward); with the floor at 1.6 it lies between 0.64 and 1.0 times the arc.

**Results.** Wire lengths by run; "a then b" means the bound was tightened once.

| Target | Tau-gauge tree, floor 0.5 | same, with coasting controls | Tau-gauge tree, floor 1.6 (either option) | Straight-segment tree, floor 0.5 | Gradient spline, floor 0.5 |
| --- | --- | --- | --- | --- | --- |
| 0.2 rad arc (length 0.40) | 0.896; 0.837 then 0.743 | 1.022 then 0.983; 1.396 | not solved, 4 of 4 runs | 0.400, 0.397, 0.400, 0.397 | 2.81, 5.06, 0.95, 1.22 |
| 0.4 rad arc (length 0.80) | 1.847; not solved | 0.879 then 0.851; not solved | 1.658 once; not solved, 3 of 4 | 0.815, 0.786, 0.791, 0.818 | 2.91, 3.61, 1.02, 1.27 |

On four N2 targets (standard limits, only the bound known): one not solved; lengths 2.303 then 2.198, 1.968, 1.521, against bounds of 0.05 to 0.07.

**Reading it.**

- The construction did not converge. No run tightened the bound more than once; improvements were 2% to 11%; the best result was 1.06 times the arc on one run and 1.86 times on the other problem. Several runs never found a first solution.
- The cause is the base planner, not the construction: each round must find a new solution from scratch, and the planner's success rate on these problems is too low (about one solution per 5 to 25 s) for a shrinking bound to make progress in the budget. The construction's guarantee assumes a base planner that finds a solution with positive probability under any feasible bound; in practice that probability is what limits it.
- The tau-gauge tree failed to find the obvious design, continuing the circle, even with the floor set near the circle. Adding "keep the previous control" and "zero control" options did not change that reliably (one better run, one worse).
- The straight-segment tree landed on the arc length directly in all eight runs (0.397 to 0.400, and 0.786 to 0.818), with no length optimisation at all: aiming each step at the target field is enough when the field wanted is the one the wire makes by carrying on. Three of those runs are slightly shorter than the arc, which is allowed with the floor at 0.5.
- The gradient spline optimiser gave long wires here (0.95 to 5.06): its length weight was never tuned, so this says nothing about what it could do.

**Answer.** On problems with a known good design, the tau-gauge planner under a shrinking length bound does not approach it in the budget tested. An optimality guarantee for copper remains unproven and, for this planner, practically out of reach. The proven bound of M5 stands; what is missing is a planner good enough to get near it.

## N7 Robustness — done

Code: `experiments/n7_robustness.py`; results `experiments/results/n7_robustness_1.json` and `_2.json`; figure `experiments/figures/robustness_validity.png`; test `test_distance_certificate_is_sound` (suite now 22, all passing). All **checked numerically**.

**(1) Validity rates on a second wire family and other thresholds.** M4 case C again: start on a wire, target on a perturbed copy of it a parameter gap of 0.2 further on, field value free, 200 pairs per cell. Second family: helices of polynomially varying radius and pitch about a tilted axis. Fraction within the distance and bend limits:

| Family | Limits (floor, bend) | Linear P (order 2), by perturbation 0.01 / 0.03 / 0.3 | Tangent-continuous (order 3) |
| --- | --- | --- | --- |
| trigonometric | 0.5, 10 (M4 setting) | 0.98 / 0.95 / 0.95 | 0.81 / 0.59 / 0.26 |
| trigonometric | 0.25, 10 | 0.97 / 0.97 / 0.97 | 0.84 / 0.56 / 0.27 |
| trigonometric | 1.0, 10 | 0.97 / 0.95 / 0.94 | 0.81 / 0.54 / 0.27 |
| trigonometric | 0.5, 5 | 0.93 / 0.95 / 0.89 | 0.72 / 0.43 / 0.09 |
| trigonometric | 0.5, 20 | 0.98 / 0.99 / 0.97 | 0.85 / 0.64 / 0.42 |
| helix | 0.5, 10 | 1.00 / 1.00 / 1.00 | 0.68 / 0.28 / 0.17 |
| helix | 0.25, 10 | 1.00 / 1.00 / 0.99 | 0.66 / 0.28 / 0.16 |
| helix | 1.0, 10 | 1.00 / 1.00 / 0.99 | 0.68 / 0.28 / 0.16 |
| helix | 0.5, 5 | 1.00 / 1.00 / 0.99 | 0.41 / 0.11 / 0.05 |
| helix | 0.5, 20 | 1.00 / 1.00 / 1.00 | 0.77 / 0.43 / 0.30 |

- The M4 numbers reproduce on the original family (M4 had 0.96 to 0.98 for order 2 and 0.81, 0.58, 0.22 for order 3 at gap 0.2).
- The order-2 result is robust: 0.89 to 1.00 in every cell, both families, all five threshold settings.
- The order-3 result is not: it ranges from 0.05 to 0.85, is lower on the helix family (0.28 against 0.59 at the middle perturbation), and depends strongly on the bend limit. The distance floor has almost no effect in either family.
- So the Phase 1 headline, "94 to 98% of connections are valid", holds only for connections with tangent kinks. For tangent-continuous wire the honest figure is "somewhere between a few percent and 85%, depending on the wires and the bend limit". The planner of N1 builds tangent-continuous wire.
- The perturbation is scaled differently in the two families (median displacement of the target 0.11 against 0.07 at "0.03"), so the columns are comparable in trend, not in exact size.

**(2) Sampling gap.** 60 designs the planner accepted (N2 and N5), re-sampled.

| Samples per knot interval | Designs within the bend limit at that density | Of those, over the limit at 1000 samples | Largest factor by which curvature was underestimated |
| --- | --- | --- | --- |
| 12 | 60 | 6 | 1.86 |
| 24 (what the planner used) | 60 | 6 | 1.37 |
| 40 | 58 | 4 | 1.20 |
| 200 | 54 | 0 | 1.03 |

- 6 of 60 accepted designs (10%) exceed the bend limit of 10; the worst has curvature 13.27.
- The distance floor shows no gap at all: the minimum distance at 24 samples equals the minimum at 1000 on every design.
- Fix applied: the check of a finished branch now samples 200 points per interval (`FINAL_SAMPLES` in `src/coilflat/planner.py`). The batches of N2, N4 and N5 were not rerun, so about one in ten of their "solved" designs is slightly over the bend limit. The fields of those designs are still verified; it is the bend limit they miss.

**(3) Sampling-free certificate.**

- Distance: on each knot interval P is a cubic, so tau (1 + |P|^2) is a degree-7 polynomial and its Bernstein coefficients bound it; 1/max and 1/min of the coefficients bound the distance from A. **Proven** to be a valid bound (Bernstein coefficients enclose a polynomial on its interval); **checked**: sound on all 60 designs and on 20 random branches. It is tight: the certified lower bound equals the true minimum to three digits on every design, because the extremes sit at knots, and it certifies the floor on 60 of 60 with no subdivision. Cost 0.17 ms per design, the same as sampling at 12 points.
- Bend: no cheap certificate. Curvature squared is a ratio of polynomials in tau, kappa^2 = |A x B|^2 tau^2 g^3 / |A|^6 with g = 1 + |P|^2 and A, B polynomial vectors built from P and its derivatives; for cubic P the inequality kappa <= kappa_max becomes the non-negativity of a polynomial of degree about 74. Its Bernstein coefficients are computable in principle but involve binomials up to 1e21 and would need many subdivisions to be tight. Not implemented; dense sampling of finished branches is used instead. This is a degree count, not a measured cost.

**Answer.** The distance check can be replaced by a certificate at no extra cost. The bend check cannot, cheaply; it needs dense sampling, and the density the planner had been using was too low.

## N8 Fully flat output with fewer derivatives — done (evidence against, no proof)

Code: `experiments/n8_flat_search.py`; results `experiments/results/n8_flat_search.json`; figure `experiments/figures/flat_search.png`.

**The question, restated.** A translation-equivariant output y = b − Psi(r) whose first derivative is confined to one direction exists exactly when there is a map Psi with rank(M − D Psi) <= 1 on an open set, where b' = M rho'. (Proven equivalence: if the rank is at most 1 then M − D Psi = a w^T; conversely the three forms F_c . d rho − a_c w . d rho are then closed, so Psi exists locally.) M3 ruled out the case where the plane field ker w is integrable.

**Reduction (derived this iteration; algebra not machine-checked).**

- Contracting the condition with w gives H w = (w . curl w) a, with H the Hessian of K/R. Since H is invertible, a is determined by w. Rescaling w and a oppositely changes nothing, so the unknown is a plane field: two functions.
- What remains is six second-order equations for those two functions. The system is heavily overdetermined; a generic right-hand side has no solution, and the question is whether this particular H is special.
- A further condition was missed in M3. Even if such a Psi existed, y and y' give only the direction of a(rho), two equations for the three unknowns of the wire position, because all three outputs contain b. The missing coordinate obeys a first-order differential equation along the path unless the fibres of rho -> a/|a| lie inside ker w. So a fully flat output of this kind needs that extra condition as well. (Argued; not checked numerically.)

**Numerical search.** Psi is a polynomial of total degree d on a ball of radius 0.25 around (0.6, 0.3, 1.0); the RMS of all 2x2 minors of M − D Psi over 500 points is minimised by Levenberg-Marquardt with an analytic Jacobian, best of three starts. The same code runs two controls where a solution is known to exist.

| Degree | Open problem (three rows) | Control: two rows (leaf output exists) | Control: planted non-integrable solution |
| --- | --- | --- | --- |
| 2 | 2.05e-2 | 7.1e-3 | 5.5e-3 |
| 3 | 1.61e-2 | 1.3e-3 | 2.5e-3 |
| 4 | 1.45e-2 | 2.7e-4 | 4.8e-4 |
| 5 | 1.38e-2 | 5.6e-5 | 3.1e-4 |
| 6 | 1.32e-2 | 1.1e-5 | 2.1e-4 |
| 7 | 1.24e-2 | 2.0e-6 | 2.0e-4 |

Ratio of second to first singular value of M − D Psi on fresh points at degree 7: open problem 0.072, leaf control 4e-5, planted control 5e-5.

**Reading it (checked numerically; not a proof).**

- The leaf control converges geometrically, about a factor five per degree. The open problem moves from 2.05e-2 to 1.24e-2 over five degrees and its matrix stays far from rank 1 (second singular value 7% of the first).
- The planted control is the weaker of the two: its residual levels off near 2e-4 from degree 5, which looks like the optimiser stalling in a harder landscape, not an obstruction (its singular-value ratio keeps falling, to 5e-5). It still ends sixty times below the open problem, and its solution is of exactly the non-integrable kind in question, so the search can find such solutions when they exist.
- Evidence so far: no Psi of this kind exists near that point. By the scaling and rotation symmetry of M, non-existence near one point would mean non-existence near every point.

**Limits.** One ball, one radius, polynomial trial maps only, three starts per degree. A local search can miss a solution. Nothing here is a proof.

**Iteration 2.** Code: `experiments/n8b_scaling.py`; results `experiments/results/n8b_scaling.json`.

- Identity used in the reduction, checked by finite differences on the planted example where a and w are known: [curl of the rows of M] w = (w . curl w) a holds to relative error 1.2e-10. **Checked.**
- Minimum residual against ball radius, degree 4, five starts, two centres:

| Centre | Problem | Residual at radius 0.40 / 0.20 / 0.10 | Fitted power of the radius | Singular-value ratio at radius 0.10 |
| --- | --- | --- | --- | --- |
| (0.6, 0.3, 1.0) | control, two rows | 3.0e-3 / 8.8e-5 / 2.8e-6 | 5.03 | 2.0e-4 |
| (0.6, 0.3, 1.0) | open problem | 4.3e-2 / 9.1e-3 / 2.2e-3 | 2.13 | 3.1e-2 |
| (−0.9, 0.5, 0.4) | control, two rows | 7.7e-3 / 2.0e-4 / 6.2e-6 | 5.14 | 1.6e-4 |
| (−0.9, 0.5, 0.4) | open problem | 5.8e-2 / 1.1e-2 / 2.7e-3 | 2.19 | 2.2e-2 |

- The control behaves as a degree-4 fit to a smooth solution should (power about 5). The open problem's residual falls only as the square of the radius, which is the rate obtained for free by making M − D Psi small at the centre; its singular-value ratio does not fall with the radius at all (2 to 3% at every radius below 0.2). The same picture at both centres.

**Closing statement for N8.**

- Established: the equivalence between the output and the rank condition (proven); the reduction to H = [grad a_c x w] + a (curl w)^T, six second-order equations for a plane field (derived; its key identity checked numerically); numerical evidence at two locations, five radii and degrees up to 7 that no solution exists, with two controls showing the search finds solutions of this kind when they exist.
- Not established: a proof. A local search over polynomial trial maps cannot exclude a solution.
- What exactly remains: (1) a compatibility analysis of that overdetermined system, showing that prolonging it to some finite order produces a contradiction for this H, or exhibiting a solution; (2) outputs that are functions of the state but not of the form b − Psi(r); (3) outputs that depend on derivatives of the input. Also unproven is the lower-bound argument of M3 for outputs whose first derivative spans a plane.
- Not found: any fully flat output with fewer than three derivatives.

## Phase 2: all milestones done

What Phase 2 established, refuted, and left open. Visual record: artifact "Coil planner lab" and `experiments/figures/`.

**Established.**

- A tree planner in the tau gauge exists, with exact-field finalisation, restarts, charts for any axis and side, clearance tests and a length bound (`src/coilflat/planner.py`, `charts.py`, `clearance.py`); 22 tests pass.
- Every design reported was verified by Biot-Savart on a polyline of the whole wire with a refinement check.
- The representation is complete and exact: charts, both directions of travel, a closed coil from four pieces in three charts with junction gaps of 1e-15 and no extra length.
- Clearance by closed-form distances and tau-window pair tests is exact against an all-pairs check on everything tested, and raised the number of usable designs from 9 to 23.
- A sampling-free certificate for the distance bounds, sound and tight, at the cost of sampling.

**Refuted or negative.**

- The planner is not competitive: 37 of 120 targets against 118 (straight-segment tree) and 120 (gradient spline optimisation), slower than the first and no more reliable than the second on any target.
- Choosing the chart per target did not extend reach (28 of 120; 45 by either variant).
- Exactness of two field components by construction gave no measurable advantage over a three-component Gauss-Newton correction.
- Repeated planning under a shrinking length bound did not approach a known good design; the straight-segment tree found it directly.
- The Phase 1 validity headline (94 to 98%) holds only for wire with tangent kinks; for tangent-continuous wire it is 5 to 85%.
- Sampled bend checks at the density first used let one design in ten through over the limit. Fixed for new runs; the N2, N4 and N5 batches were not rerun.
- The closed-form field correction is weak for wires that stay near one leaf: on the closed coil it reached about 2% of the coil's own field within the bend limit.

**Not done.**

- A planner that chains branches through junctions by search. Every multi-chart design here was either a single branch or interpolated from a given curve.
- Rewiring and splicing, so the corresponding clearance tests were never exercised.
- Clearance or length requirements for the baselines; the N3 comparison is without either.
- A proof for N8, and the bend-limit certificate.

**For the user to decide.**

1. Whether to keep the leaf-output planner as the main line. The evidence says it is a correct and well-conditioned description with a clean theory, and a worse planner than optimising the wire directly. The one untested way to extend its reach is search over chained branches.
2. Whether to go beyond one field vector at one point in free space (several points, several coils, magnetic materials). Nothing in Phase 2 touched that.

## Decision by the user (2026-12-20)

Keep the leaf-output planner as the main line for now. The Phase 2 evidence against it as a planner stands as recorded; the decision is to continue with it regardless, "for now".

Scope (one field vector at one point in free space) was not changed.

The one untested way to extend the planner's reach is search over branches chained through junctions (see "Not done" above). That is the natural next piece of work under this decision; it has not been started.

---

# Phase 3: chained branches

Phases 1 and 2 above are left as written. Run tests: `python3 -m pytest tests -q`. Visual record: `python3 experiments/viz.py all`, then republish `viz/index.html` and `viz/data.json` to the artifact "Coil planner lab" (slug `db6a2732-4889-4582-87bd-d82e5d940a99`; read its current version first).

## Phase 3 status

| Milestone | Topic | Status |
| --- | --- | --- |
| P0 | Junction primitive | done |
| P1 | Chained tree planner; Phase 1 failure case on 8 of 10 seeds | done (9 of 10; 4 of 10 with switching off) |
| P2 | Reach on the 120 targets; checkpoint | done (71 of 120; checkpoint passed) |
| P3 | Fair baselines | done (gradient 120, chained 52, segments 4) |
| P4 | Clearance across charts | done (exact; 56 against 52) |
| P5 | The lead | done (negative: 48 and 22 against 56) |
| P6 | Closed coils by search | done (34 of 40 closed; multiple shooting needed) |
| P7 | Length | done (open 1.87 to 1.51, closed 1.29 to 0.82 times the circle) |

## P0 Junction primitive — done

Code: `src/coilflat/junction.py`, `experiments/p0_junction.py`; results `experiments/results/p0_junction.json`; tests `tests/test_junction.py` (3 tests; suite now 25, all passing); figure `experiments/figures/junction_primitive.png`.

**The primitive.** At a branch end the wire has a world position and unit tangent. `choose_chart` draws 48 random axes and scores each by how evenly its tau advances along a fan of five probe continuations (straight on, and bending either way in two directions, over 0.4 of the distance from A). The root the chosen chart assigns to the end state starts the continuation, so position and tangent are continuous by construction (**checked** to 1e-10). `matched_control` gives the first P'' that continues the old branch's curvature.

**Measurement.** 300 branch ends: random nodes (depth at least 2) of goal-free exploration trees in the z chart from the M6 junction. From each, random continuations are grown under the planner's growth limits (distance at least 0.65, curvature at most 5). All **checked numerically** on these ends.

| Continuation | A first step within limits | A four-step continuation | Turned back across the old chart's tau |
| --- | --- | --- | --- |
| Chart chosen by score | 214 (71%) | 123 (41%) | 118 (39%) |
| Any valid chart | 167 (56%) | 92 (31%) | 73 (24%) |
| No junction, same chart | 126 (42%) | 23 (8%) | 0 (impossible) |

By the end's distance from A (four-step continuation):

| Distance from A | Ends | Scored chart | Any valid chart | Same chart |
| --- | --- | --- | --- | --- |
| below 0.8 | 149 | 1% | 3% | 0% |
| 0.8 to 1.2 | 76 | 72% | 41% | 0% |
| above 1.2 | 75 | 88% | 75% | 31% |

- Choosing a chart costs 5.2 ms.
- Curvature step across the junction: median 0.68 with a random first control; 0.004 (90th percentile 0.011) with the matched control, which was usable within the limits on 220 of 300 ends.
- Turning back, which no single chart can do, was achieved from 39% of all ends and from 70 to 84% of ends that are not near the distance floor.
- The score matters: against a merely valid chart it gives 41% against 31% overall, and 72% against 41% in the middle band.

**Failure cases, characterised.**

- Half the ends (149 of 300) sit within 0.8 of A, close to the growth floor of 0.65, and essentially none of them can be continued by any method. These are dead ends of the tree, not failures of the junction: the exploration trees drift inward, where field is cheap.
- Away from the floor the scored chart fails on 12 to 28% of ends. Not broken down further.
- The continuation steps here use step and control scales relative to the new chart's own tau; that scaling was chosen, not tuned, and the single-chart reference (8%) is lower than the planner's own edge-validity rate, so the absolute numbers are pessimistic. The comparison between rows is what is meaningful.
- The example drawn in the figure is a short stub; it shows the junction, not a convincing turn. Better pictures will come from P1 designs.

**Consequences for P1.** Switch chart at nodes that are not near the distance floor; use the scored choice; offer the matched control as one of the first controls after a switch; scale steps and controls by the chart's own tau.

## P1 Chained tree planner — done

Code: `src/coilflat/chain.py`, `experiments/p1_chain.py`; results `experiments/results/p1_chain.json`; tests `tests/test_chain.py` (3 tests; suite now 28, all passing); figure `experiments/figures/chained_designs.png`; viewer section "Chained designs" in the artifact.

**What the planner is.**

- A node is a tau-gauge state in some chart. An extension propagates in the node's chart with a constant P'' over a step in tau, with step and control sizes scaled by the chart's own tau. With probability 0.15, at a node at least 0.8 from A, the extension first changes chart through `junction.choose_chart` (32 candidates), adding a zero-length junction node, and offers the curvature-matched control among the first controls. At most four pieces.
- Fields, length and positions are kept in world coordinates.
- Steps: 30% aimed at the target field, 40% at a random field within twice max(|target|, 0.15) of the target, 30% at a random world point. The tree grows under tighter limits than the final ones and inside distance 3 from A; nodes close after three failed expansions; restarts with trees of 1500 nodes.
- Finalisation by shooting: the controls of every edge of the branch are changed by the minimum-norm amount (scaled by each edge's natural size) that puts the world field on the target; each later piece is rebuilt from the end state of the one before, so junctions stay continuous. The end of the wire is free. The result is checked against the full limits at 200 samples per knot interval.

**Result on the Phase 1 failure case** (segment field (0.10, 0.15, 0.08) after the loop), 10 seeds, 20 s each, ten processes at once. All **checked** by Biot-Savart on a polyline of loop, chain and lead in world coordinates at 400 and 800 points per knot interval.

| | Chained | Same planner, switching off |
| --- | --- | --- |
| Solved, of 10 seeds | 9 | 4 |
| Median time to solve | 6.8 s | 7.2 s |
| Median length | 1.92 | 1.99 |
| Pieces in solved designs | 2 to 4 | 1 |
| Worst field error, raw / extrapolated | 2.6e-7 / 4.3e-12 | 2.6e-7 / 3.0e-13 |
| Largest curvature (limit 10) | 9.03 | 6.42 |
| Smallest distance from A (limit 0.5) | 0.59 | 0.57 |

- Done criterion (8 of 10) met: 9 of 10.
- Junctions in the solved designs: position gaps at most 2e-15, tangent angles at most 1.2e-6 degrees, curvature steps up to 7.3.
- The single-branch planner of Phase 2 had 3 of 5 on this target.

**How the reach was extended, looking at the designs.** Not by large turns. In most solved designs the first piece in the z chart is long, and the later pieces are short and close to A, added near the end. One design (seed 7) instead went outward to distance 5.9 and is 6.8 long. Chaining helps here mainly by giving the wire somewhere to go when the first chart runs out, not by the sweeping reversal that motivated it. Whether it produces real turns on other targets is for P2 to show.

**What failed on the way.**

1. First version: no progress at all on two of three seeds, and a tree that wandered out to distance 8 with wires 12 long. Random field aims were drawn from the box of fields reached so far, which with chart switching grows without limit. Fixed by drawing aims within a ball around the target and keeping the tree within distance 3.
2. With that fixed, switching raised the largest field reached against the loop's sense from 0.20 to 1.48 and put hundreds of nodes in the goal region, but only 3 of 10 seeds were solved, the same as without switching: up to 245 finalisation attempts per run all failed.
3. Cause: the mode correction of Phase 2 spread over pieces drove short pieces (length 0.06 to 0.2) to curvatures of 200 to 600. All 40 attempts examined failed on the bend limit.
4. Weighting the correction by piece length did not rescue it: 0 to 2 of 80 stored attempts succeeded under any of five weightings (equal, length, length squared, length cubed, longest piece only). The mode correction lacks capacity for these chains whatever the weighting.
5. Shooting on the controls of every edge fixed it: 3 of 3 trial seeds solved, each on its first attempt, then 9 of 10.

**Notes.**

- Shooting also helps the single-chart case (4 of 10 here against 3 of 10 with modes in the same harness), so some of the gain over Phase 2 is the finaliser and some is the chaining. The switching-off column isolates the chaining: 9 against 4.
- Timing is with ten processes at once.
- The finaliser moves the end of the wire. That is fine for an open segment with a radial lead and will not do for a closed coil (P6).

## P2 Reach — done; checkpoint passed

Code: `experiments/p2_reach.py`; results `experiments/results/p2_chain.json`, `p2_noswitch.json`; figures `experiments/figures/reach.png`, `solved_by_magnitude.png`, `chained_designs.png`; both variants added as methods in the artifact. Same 120 targets, loop, limits and 20 s budget as N2; one run per target; six processes. All **checked numerically**; every solved design verified by Biot-Savart on the whole wire in world coordinates at two resolutions, and against the bend limit at 200 samples per knot interval.

| | Solved of 120 | Median time | Median length |
| --- | --- | --- | --- |
| Phase 2 single branch | 37 | 3.2 s | 2.10 |
| Phase 2 chart per target | 28 | 10.9 s | 2.84 |
| Phase 2, either of the two | 45 | | |
| New planner, switching off | 60 | 2.1 s | 1.90 |
| New planner, chained | 71 | 2.2 s | 1.82 |
| Straight-segment tree (N3) | 118 | 0.10 s | 3.04 |
| Gradient spline optimisation (N3) | 120 | 4.4 s | 2.63 |

**Checkpoint.** Chaining solves 71, clearly more than the 45 solved by either Phase 2 variant; 33 targets are solved by it and by neither of those, 7 the other way. The workplan continues to P3.

**Where the gain comes from. Most of it is not chaining.**

- 37 to 60 comes from the rebuilt planner with switching off: the shooting finaliser, step and control sizes scaled to the chart's tau, and field aims focused near the target. That is 23 targets.
- 60 to 71 comes from chaining: 11 targets net (14 solved only with switching, 3 only without).
- Chaining's gain is concentrated exactly where it was expected. By the target's y component (the loop makes −y):

| Target y component | Switching off | Chained |
| --- | --- | --- |
| below −0.1 (with the loop) | 20 of 31 | 23 of 31 |
| within 0.1 of zero | 38 of 53 | 37 of 53 |
| above 0.1 (against the loop) | 2 of 36 | 11 of 36 |

- By magnitude (0.05–0.15, 0.15–0.30, 0.30–0.45, 0.45–0.60): chained 22/23, 23/36, 17/32, 9/29; switching off 23/23, 19/36, 12/32, 6/29.

**What the chained designs look like.** Of 71 solved, 17 use one piece, 25 two, 15 three, 14 four. In multi-piece designs the first piece carries a median 57% of the length. For targets against the loop the planner typically leaves the first chart early and does most of the work in the second: these are real changes of course, unlike the P1 designs where later pieces were short stubs.

**Quality of solved designs.** Worst field error 3.0e-7 raw, 8.0e-11 extrapolated. Junction gaps at most 2e-15, tangent angles at most 1.5e-6 degrees. Largest curvature 9.88 (limit 10), smallest distance from A 0.52 (limit 0.5), largest 2.95.

**Against the baselines.** Still well short on reach: 71 against 118 and 120. On length the planner is ahead: on the 71 targets all three solve, median length 1.82 against 2.31 (segment tree) and 2.66 (gradient spline). That comparison is not yet fair in either direction: the baselines have no clearance requirement, the segment tree's bend limit is turn angle per unit length, and neither baseline's length was tuned. P3 addresses that.

**Why the remaining 49 fail.** 46 of them never produced a finalisation attempt: the tree did not get a node into the goal region within 20 s (median best field distance 58% of the target's magnitude). They are the large targets (20 of 29 above 0.45 fail) and those against the loop (25 of 36 fail). So the limit is still reach within the budget, now by search effort and not by representation alone; whether more time or better guidance closes it was not tested.

**Not measured.** Several seeds per target; longer budgets; the same comparison with clearance on.

## P3 Fair baselines — done

Code: `src/coilflat/fair.py` (the common test), `experiments/p3_fair.py`; results `experiments/results/p3_chain.json`, `p3_segments.json`, `p3_gradient.json`; figure `experiments/figures/fair_comparison.png`; table in the artifact. The 28 tests pass. Same 120 targets and 20 s budget; six processes. All **checked numerically**.

**Common requirements.** Every method returns a smooth wire. A dense world-space sampling of it must pass `fair_check`: distance from A between 0.5 and 8; curvature at most 10, measured on the sampling; clearance 0.10 from the wire to itself (pairs more than 0.30 apart along the wire), to the loop (beyond 0.30 from the junction), and from the radial lead to the wire and to the loop. A design that fails is rejected and the method keeps searching.

| | Solved before (own requirements) | Solved under common requirements | Median time | Median length |
| --- | --- | --- | --- | --- |
| Chained planner | 71 | 52 | 5.4 s | 1.83 |
| Straight-segment tree | 118 | 4 | 12.4 s | 4.84 |
| Gradient spline optimisation | 120 | 120 | 4.8 s | 2.53 |

**Reading it.**

- The gradient spline optimisation is unaffected: 120 of 120, and no slower. It is the method to beat and the planner does not beat it on reach: no target is solved by the chained planner and missed by it; 68 the other way.
- The chained planner loses 19 targets to the clearance requirement. Its candidates were rejected 1137 times for passing too close to the loop, 333 times for the lead passing too close to the wire, 27 times for the lead and the loop. It never failed the bend or distance tests, which it already enforces. So its problem under fair requirements is clearance against the loop, which the tree does not see while growing. That is what P4 and P5 are for.
- Length: on the 52 targets both solve, the chained planner's wire is shorter on 42, median 1.83 against 2.69. This advantage survives equal requirements.
- By direction, the chained planner solves 17 of 31 with the loop, 26 of 53 near neutral, 9 of 36 against; the gradient method solves all. By magnitude: 14/23, 17/36, 16/32, 5/29.
- Chained designs: field error at most 3.0e-7 raw, 8.5e-11 extrapolated; 14 one-piece, 17 two, 8 three, 13 four.

**The straight-segment tree does not carry over to smooth wires. How much it was adjusted, in order:**

1. As in N3 but with the smooth curve through its vertices and its mode correction: every candidate failed the bend test; the correction took the smooth wire's curvature to 40–60.
2. Correction by moving every vertex independently: 30–120.
3. Correction by changing the direction of every segment, so a change carries along the wire (the analogue of the planner's shooting): the correction stopped adding curvature (12–13 after against 12 before), but the smooth curve through the tree's polyline was itself over the limit.
4. Tighter growth margins (0.3, 0.2, 0.12 of the bend limit in place of 0.5): fewer candidates, still over.
5. Equal segment lengths in place of 0.1 to 0.3, since a turn allowed by the average of two adjacent lengths has to be made within the short one by a smooth wire. Smooth curvature came down to 2–4 before correction, but corrections of the size the tree needs then failed to converge.

The batch used the best setting found in six-target trials (margin 0.3, length 0.15): 4 of 120, with 2676 candidates rejected on bend and 2477 for the loop clearance. Its N3 result of 118 depended on the output being a polyline with a kink at each vertex and the bend limit being turn angle per unit length. This is my implementation and my tuning, on a method not designed for smooth output; the number is not a ceiling for segment-based search. A version that propagated curvature-bounded arcs instead of straight segments would be the proper comparison and was not built.

**Conclusion.** Under equal requirements the ranking on reach is gradient spline optimisation 120, chained planner 52, segment tree 4. The planner's remaining advantages are wire length and that its fields and limits hold by construction; its weakness is that clearance against other edges is found out only at the end.

## P4 Clearance across charts — done

Code: `ChainClearance` and in-tree hooks in `src/coilflat/chain.py`; `fair_reasons` in `src/coilflat/fair.py`; `experiments/p4_clearance.py`; results `experiments/results/p4_clearance.json`; test `test_chain_clearance_agrees_with_all_pairs` (suite now 29, all passing); row added to `experiments/figures/fair_comparison.png` and the artifact's table. All **checked numerically**.

**What was added.** While the tree grows, each new edge is tested at six world points: closed-form distance to the loop; and distance to every earlier edge of its own branch, with pairs in the same chart pruned by the tau window and pairs in different charts all tested in world coordinates. The tree keeps 1.3 times the required clearance. The finished wire is still judged by the common test of P3, since shooting moves it and the lead is not known until the end.

**(a) Agreement of the cheap test with the all-pairs test** on 339 finished designs (every output of the shooting step on 36 targets, 297 of them with more than one piece):

- Same verdict on all 339, and on all 297 multi-piece designs. No false accepts, no false rejects.
- Pair tests 3.86 million against 7.64 million; time 0.39 s against 0.46 s. The saving is small: across charts every pair has to be tested, and most pairs in a chained design are across charts. The window's ninefold saving of Phase 1 does not carry over to chains.

**(b) The 120 targets under the common requirements, clearance in the tree.**

| | Clearance only at the end (P3) | Clearance in the tree (P4) |
| --- | --- | --- |
| Solved, of 120 | 52 | 56 |
| Median time | 5.4 s | 3.8 s |
| Median length | 1.83 | 1.87 |
| Finished candidates rejected: too close to the loop | 1137 | 382 |
| Finished candidates rejected: lead too close to the wire | 333 | 383 |
| Finished candidates rejected: lead too close to the loop | 27 | 12 |

- Fields verified: worst 2.9e-7 raw, 9.4e-11 extrapolated. Pieces in solved designs: 6 one, 28 two, 11 three, 11 four.
- In the tree, 242,894 of 2.56 million edges tried were rejected for clearance (9.5%), with 122 million pair tests over the batch.
- The gain in solved targets is small and within run-to-run variation: 36 solved in both runs, 20 only now, 16 only in P3.
- Rejections for the loop fell by two thirds but did not vanish: the shooting step moves the wire after the tree has checked it, and a margin of 1.3 does not always cover that.
- With the loop mostly handled, the lead is now the largest single cause of rejected finished designs (383). That is P5.

**Conclusion.** The cross-chart test is exact against the all-pairs check and cheap enough to run inside the tree, but it buys little reach by itself: 56 against 52, with the gradient spline optimisation at 120.

## P5 The lead — done (negative result)

Code: `lead_clear`, `end_radial_component` and the options `lead_precheck`, `lead_min_radial` in `src/coilflat/chain.py`; `experiments/p5_lead.py`; results `experiments/results/p5_lead.json`; rows added to `experiments/figures/fair_comparison.png` and the artifact's table. The 29 tests pass. All **checked numerically** on the 120 targets under the common requirements of P3, with P4's clearance in the tree.

**Choice made.** The lead stays radial. A lead leaving along the wire's end tangent would be smoother, but a non-radial lead adds a field that depends on where it is cut off, which would change the task for this method alone; the common requirements assume a radial lead. So the planner can only choose where and how the wire ends.

| Variant | Solved of 120 | Median time | Finished candidates rejected for the lead | Nodes skipped by the lead test |
| --- | --- | --- | --- | --- |
| P4: no lead awareness | 56 | 3.8 s | 395 | – |
| Precheck: skip nodes whose radial lead would not clear | 48 | 4.0 s | 31 | 8,265 |
| Outward: precheck, and the wire must not end heading inward | 22 | 9.6 s | 0 | 16,034 |

- The precheck does what it was built to do: finished designs rejected for the lead fall from 395 to 31. But it solves fewer targets, 48 against 56 (45 in both, 3 only with it, 11 only without).
- Requiring the wire to end heading outward is much worse: 22.
- Fields verified in both runs (worst 2.8e-7 raw, 9.4e-11 extrapolated).

**Why it does not help.** The lead constraint is binding, not a matter of picking among plentiful candidates. Nodes that reach the goal region in field space mostly end close to A, heading inward, having wound in to where field is cheap; from there a radial lead runs back out past the wire or the loop. Skipping those nodes removes most of the candidates (8,265 skipped) and the search does not find replacements within 20 s. Without the precheck, the shooting step sometimes moves a marginal end enough to pass, which is why the unaware variant solves more. The explanation is argued from the counters; the geometry of the skipped nodes was not examined.

**Conclusion.** Lead awareness by filtering does not increase usable designs; the best configuration under the common requirements remains P4's, with 56 of 120. Both options are left off by default. A real fix would have to make the search produce ends from which a lead can leave, for example by carrying the lead's clearance as a cost while growing, or by planning the last piece backwards from an outward exit. Neither was tried.

## P6 Closed coils by search — done (34 of 40)

Code: `experiments/p6_closed.py` (`make_task`, `build_chain`, `shoot_multi`, `verify`; the failed `shoot_closed` is kept for the record); tests `tests/test_closed.py` (2 new, 31 pass); results `experiments/results/p6_closed.json`; figure `experiments/figures/closed_search.png`; new section "Closed coils found by search" in the artifact.

**Task (my choice).** A field vector B at A with |B| between 3 and 5 in a random direction. The wire starts at a given point and tangent and must return to them, producing B exactly, within the limits (distance from A in [0.5, 8], curvature at most 10). The start lies on the circle about A whose own field has magnitude |B| (radius 2 pi K / |B|), with its tangent tilted 5 to 15 degrees out of the circle's plane, and the target is offset from the circle's field by 0.2 to 0.7, so the circle is not a solution. 40 tasks, 30 s each, 10 processes.

**How many charts a closed coil needs (proven for a circle centred on A).** On a circle of radius a about A, any chart has z = a cos(theta) cos(beta) for some fixed tilt beta, so tau = z^2 / a^3 is monotone only over a quarter turn. No chart holds more than a quarter of such a circle; at least four pieces are needed. The search uses 9 to 15.

**Method.**
1. Chain builder: a randomised greedy search with backtracking. Each step tries eight constant-P'' edges in the current chart and keeps the one that advances most in azimuth about the axis of B while staying near the start's distance and height. When no step is valid it changes chart through the P0 junction primitive. Near the end of the turn the score changes to distance from the start. It is steered by where a solution is expected (round the axis, near the start's radius); it is not a general planner for closed wires.
2. Closing step, multiple shooting: every piece has its own start state (world position and tangent) and its own edge controls. Conditions: each piece ends where the next begins, the last ends at the start, and the fields add to B (6 per piece + 3). Curvature, distance and slope beyond soft limits (7, [0.65, 6], 2.2), sampled 8 times per edge, are penalties in the same Levenberg-Marquardt problem; they vanish inside the limits, so a solution inside them meets the conditions exactly. A change in one piece only touches that piece, so the Jacobian costs one piece evaluation per column.
3. Hard limits at 200 samples per knot interval; field by Biot-Savart on the closed polyline at 200 and 400 points per interval.

**Failed approaches, in order (all checked numerically on task seed 0).**
- Closing by single shooting on the edge controls (9 conditions, minimum-norm Gauss-Newton with step halving): 0 of 13 chains closed. The accepted step fractions were 0.001 to 0.03; the linear step is hundreds of times too long because a change early in the chain is carried through ten junctions.
- The same with Levenberg-Marquardt damping: 0 of 6 in 20 s each (residual fell from about 1.5 to 0.3 at best).
- Switching chart less often (only when no step is valid, instead of whenever |P| > 1) did not help the closing step: still 10 to 13 pieces.
- Multiple shooting without penalties: converged on 7 of 8 chains in 1 to 3 s, but every result broke the limits (curvature 10 to 370 against 10; one distance 0.28).
- Multiple shooting with penalties: 8 of 8 closed within the limits, 1 to 2 s each.
- First batch run solved only 11 of 40: every worker started its own linear-algebra thread pool and iterations ran about 15 times slower. Fixed by one thread per worker (26 of 40). Stopping a closing attempt after 5 s instead of 20 s, so more chains are tried, gave 34 of 40.

**Result (checked numerically, 40 tasks).**

| | |
| --- | --- |
| Solved | 34 of 40 |
| Time, solved | median 6.7 s (1.5 to 29.6) |
| Pieces | median 11.5 (9 to 15), so 8 to 14 junctions |
| Max curvature | median 7.9, worst 9.85 (limit 10) |
| Distance from A | 0.65 to 4.13 |
| Length against the circle with the same field strength | median 1.29, range 1.05 to 1.61 |
| Length against the proven bound | median 3.6 times |
| Field error | raw at most 2.2e-6, extrapolated at most 2.2e-9 |
| Closing gap, position | at most 5.9e-10; tangent at most 1.2e-6 degrees |
| Worst junction gap | 5.7e-10 |
| Smallest distance between parts of the wire more than 0.30 apart along it | 0.26 (requirement 0.10) |
| Chain as built, before closing (median) | field off by 1.3, end 0.60 from the start, tangent off by 0.50 |

- Closing attempts: 34 closed, 43 ran out of time, 1 closed but broke a hard limit between penalty samples. The 6 unsolved tasks tried 2 to 4 chains each.
- The coils are found, not interpolated: the chain builder leaves a gap of about 0.6 and a field error of about 1.3, and the closing step moves every piece.

**What this does and does not show.** A closed coil with a prescribed field can be produced by search in the tau gauge plus a closing solve, at 85% on tasks near a circle. The work is done by the closing solve; the search supplies a starting chain and the charts. The tasks are easy in one respect: the target is within 0.2 to 0.7 of a circle's field and the builder is told to go round that circle. Targets far from any single-turn coil were not tried. The wires are 5 to 61% longer than the circle and visibly wavy (figure), which is P7's subject.

**Useful by-product.** `shoot_multi` is a better finaliser for chains than the single shooting of P1 (`chain.shoot`): it is well conditioned through many junctions and carries the limits. It was not retrofitted to the open planner; P7 will use its structure for shortening, since a length term fits the same least-squares problem.

## P7 Length — done

Code: `src/coilflat/multishoot.py` (`Problem`, `shorten`; the multiple shooting of P6 moved into the library and extended); `experiments/p7_length.py`; tests `tests/test_multishoot.py` (3 new, 34 pass); results `experiments/results/p7_length.json`; figure `experiments/figures/length.png`; new section "Shortening finished designs" in the artifact. All results **checked numerically** on the sets named; every shortened design re-verified by Biot-Savart at two resolutions and against the limits at 200 samples per knot interval.

**Method (my choice: smoothing by optimisation, not shortcutting).** A shortcut between two points of a finished wire changes the field, so it would need a correction afterwards anyway. Instead the multiple-shooting problem of P6 gets one more residual, the total length. Each round runs 6 Levenberg-Marquardt iterations with the length term (conditions then hold only approximately), followed by a solve without it that restores field, junctions and ends exactly. A round is kept only if the result is shorter, meets the hard limits and passes the caller's acceptance test (for open designs: the common requirements of P3, `fair_check`). After a rejected round the length weight is halved. Up to 12 rounds or 40 s.

**Failed on the way.**
- First version kept each piece's extent in tau fixed. Long chains shortened (closed coils 1.29 to 0.91 times the circle, open designs 1.87 to 1.59), but short single-piece wires did not move at all: an arc design stayed at 0.449 against a known 0.400. Cause: a piece with one edge has two controls against three field conditions, and no way to end earlier. Scaling the length weight by wire length made no difference (it was not a weighting problem).
- Fix: each piece's extent is an unknown (all its tau steps scaled together) and pieces with fewer than three edges have their edges halved first, which leaves the wire unchanged. Numbers below are with the fix.

**Results.**

| Set | Shortened | Length before (median) | Length after (median) | Reference |
| --- | --- | --- | --- | --- |
| Closed coils of P6, as a multiple of the circle with the same field strength | 34 of 34 | 1.29 (1.05 to 1.61) | 0.82 (0.61 to 1.29) | circle = 1; 29 of 34 end below it |
| Open designs under the common requirements (P4 configuration) | 56 of 56 | 1.87 | 1.51 | gradient spline optimisation on the same 56 targets: 2.54 |
| Arc 0.2 rad, floor 0.5 (4 seeds) | 4 of 4 | 0.400 to 0.449 | 0.393 to 0.394 | arc 0.400 |
| Arc 0.4 rad, floor 0.5 (4 seeds) | 4 of 4 | 0.808 to 0.873 | 0.737 to 0.765 | arc 0.800 |
| Arcs, floor 1.6 (8 runs) | 0 planned | – | – | the chained planner did not solve them in 20 s |

- Closed coils: median gain 35%, about 36 s each. Curvature rises towards the limit (median 9.3, worst 9.99); distance from A 0.60 to 2.53; field error at most 1.4e-9 extrapolated, 2.2e-6 raw; closing gap at most 5.1e-10; smallest self-distance 0.24. They beat the circle by moving closer to A (the circle sits at radius 1.2 to 2.2, the floor is 0.5), so the circle is a reference, not an optimum.
- Open designs: median gain 21% (0 to 66%; 4 designs did not improve), median 7 s. All 56 still pass the common requirements; field error at most 9.4e-10 extrapolated. Shorter than the gradient method's wire on 50 of the 56 targets (41 before shortening). The gradient method carries only a small length term and was not tuned for length, and it solves all 120 targets against 56; this compares length only where both succeed.
- Arcs: the shortened wires agree to 0.3% across seeds for 0.2 rad and land 1.5% below the arc, by dipping to radius 1.955 inside the loop radius 2.0, which the floor of 0.5 allows. The straight-segment tree reached 0.397 to 0.400 and 0.786 to 0.818 on the same problems; Phase 2's single-branch planner with a shrinking bound reached 0.74 to 1.40 and 0.85 to 1.85.
- Against the proven lower bound R_min^2 |b| / K: closed coils 12.8 times the bound before and 8.6 after; open designs 31.7 before and 23.0 after. The bound is far from tight here: it assumes all the wire sits at the distance floor with the best orientation, while these wires start at radius 2. On the arc problems with the floor at the loop radius, where the bound is within 2%, the planner produced nothing to compare.

**What this shows.** Finished chained designs can be shortened substantially with every requirement kept, and where a good design is known (the arcs with floor 0.5) the result is at or slightly below it and consistent across seeds. It does not show optimality: the solve is local, starts from whatever the search produced, and the only tight reference available (floor 1.6) was not reached by the planner.

## Phase 3 summary

**Established (checked numerically unless marked).**
- Chaining branches through junctions extends the leaf planner's reach: 71 of 120 targets against 37 for Phase 2, 9 of 10 seeds on the Phase 1 failure case (P1, P2). Most of the gain comes from the rebuilt planner with shooting; chaining adds 11 targets, mainly against the loop's own field.
- A junction chart chosen by evenness of tau continues a branch 71% of the time and turns back 39% (P0); the cross-chart clearance test is exact against all pairs (P4).
- Closed coils with a prescribed field are found by search plus a closing solve on 34 of 40 near-circle tasks (P6). No chart holds more than a quarter turn of a circle about A (**proven**).
- Multiple shooting (each piece with its own start state) is the finaliser that works through many junctions; single shooting does not (P6). With a length term it shortens designs by 21% (open) and 35% (closed) with all requirements kept (P7).
- Chained designs are shorter than the gradient method's on the targets both solve (50 of 56 after shortening).

**Refuted or negative.**
- Under one common set of requirements the chained planner solves 52 to 56 of 120 against 120 for gradient spline optimisation (P3, P4). Chaining does not close the reach gap.
- The mode correction of Phase 2 does not work as a finaliser for chains (P1).
- The straight-segment baseline's Phase 2 score depended on its output being a polyline: 4 of 120 under the common requirements (P3).
- Clearance inside the tree buys little (56 against 52), and lead awareness by filtering makes things worse (48 and 22 against 56) (P4, P5).
- The arc problems with the distance floor at the loop radius are not solved by the chained planner (P7), as they mostly were not in Phase 2.

**Open, not attempted.** Closed coils for targets far from a single turn; a lead-aware search (cost while growing, or planning the last piece backwards); `shoot_multi` as the open planner's finaliser in place of `chain.shoot`; shortening the gradient baseline's wires with the same care.

**Needs the user's decision.** Reach under equal requirements is still about half the gradient method's, and Phase 3 exhausted the route named for extending it. Whether to keep the leaf planner as the main line, or to use it where it is strong (short wires on the targets it solves, closed coils, exact fields) alongside the gradient method, is the user's call.


# Phase 4: answering the outside review (post_thrust_1.md)

The review's claims are treated as conjectures until reproduced here.

## Phase 4 status

| Milestone | Topic | Status |
| --- | --- | --- |
| Q0 | The axial identity | done (proven; exact form agrees to 7e-15) |
| Q1 | Linear steering | done (free end: as reliable as shooting, 6 times faster; fixed end: unusable) |
| Q2 | Steering in the planner; checkpoint | done (95 of 120 against 54; closing by steering fails) |
| Q3 | A length-optimised gradient baseline | done (gap falls from 40% to about 10%; chained shorter on 48 to 59 of 83) |
| Q4 | Certified geometry and a valid lead | done (limits certified on all planned designs; a real bend in the lead changes reach to 73 and 85 of 120) |
| Q5 | Clutter | done (negative: gradient 40 of 40 at every level; chained 30, 33, 25, 23) |
| Q6 | Hybrid | done (66 of 120; longer wire than both parents; planner-form designs on 18 targets the planner misses) |
| Q7 | Reproducibility | done (fresh clone in a new environment: 57 tests pass) |

## Q0 The axial identity — done

Code: `src/coilflat/axial.py` (`axial_matrix`, `axial_exact`, `axial_gradient`); tests `tests/test_axial.py` (5 new, 39 pass); stated in `theory.md` as eq. (3.8).

**Proven.** In chart coordinates x = q z, y = p z, so x y' - y x' = z^2 (q p' - p q'); with tau = z^2 / R^3 the axial field is b_z = K * integral of tau (q p' - p q') dtau along the wire. The derivation uses no property of the parameter, so it holds for tau increasing or decreasing along the wire (the integral is oriented), and on both sides of a chart because the piece is always at z > 0 in chart coordinates and the chart's own map carries the field to world coordinates. Integrating by parts: b_z / K = [tau q p] - integral of p (q + 2 tau q') dtau.

**Proven.** For a C^1 piecewise-cubic P(tau), b_z = K Q^T A Pv, where Q and Pv are the knot values and slopes of q and p and A is antisymmetric and depends on the knots only. A is assembled from two exact 4-by-4 matrices of Hermite basis integrals. The gradient in all knot values and slopes is K A Pv and K A^T Q.

**Checked numerically.**
- Against the existing 8-point quadrature (`TauBranch.axial_and_length`) on 2000 random branches of 2 to 7 knots, half with tau decreasing: largest difference 7.3e-15. The review reported 1.2e-14 on 200 branches; reproduced.
- Against Biot-Savart on world polylines (400 and 800 points per interval, extrapolated) in 6 random charts, three on each side: agreement below 1e-7 for the whole field vector.
- Gradient against finite differences; linearity in p for fixed q; antisymmetry of A to 1e-14.
- Cost: 39 microseconds per branch against 176 for the quadrature. The gain is structure, not accuracy: the review is right that the quadrature was already exact for this integrand.

**For Q1 (proven).** With q fixed, b_x and b_z are linear functionals of p with interior weights 1 and -(q + 2 tau q'), plus end terms. They are independent unless q + 2 tau q' is constant, that is unless q = c0 + c1 tau^(-1/2). In particular q identically zero (or any constant q) leaves only end terms and one interior functional: a piece with constant q can set b_x through the interior of p but b_z only through the ends.

## Q1 Linear steering — done (usable with a free end; not with a fixed end state)

Code: `src/coilflat/steer.py` (`connect`, `smooth_matrix`, `transverse_row`, `solve_constrained`); `experiments/q1_steer.py`; tests `tests/test_steer.py` (5 new, 44 pass); results `experiments/results/q1_steer.json`; figure `experiments/figures/steering.png`; new table in the artifact.

**The primitive.** Unknowns: knot values and slopes of q and p on knots between the start tau and a chosen end tau. b_x = K c.Pv, b_y = -K c.Q, b_z = K Q^T A Pv, where c is the row for "integral minus end terms" of (3.7). The end terms are tau times the end value of P, so they are linear too, and a free end needs no iteration (this answers the worry in the Q0 plan). Stage 1 finds q from b_y and its end conditions; stage 2 finds p from b_x, b_z and its end conditions; each minimises the integral of the second derivative squared (optionally weighted by tau^4). Optional further rounds alternate q and p.

**Proven.** The solve is exact whenever the conditions are independent. The alternating rounds keep all three components exact and cannot raise the smoothness measure (each is a minimisation over one block with the other fixed and the constraint kept).

**Failed on the way.** The first solver put the conditions and the quadratic into one KKT system and solved it by least squares. Residuals up to 0.2 appeared: the quadratic's entries are many orders larger than the conditions' and the least-squares cutoff discarded the conditions. Replaced by a null-space method (particular solution plus minimisation on the null space of the conditions); residuals are now at most 4e-14.

**Characterisation (checked numerically).** 300 random "truth" pieces (2 to 4 constant-P'' edges from the loop junction after 0 to 2 lead-in edges, within the growth limits; half run backwards so tau decreases). Each gives a start state, a tau span and a field it is known to produce (median size 0.51). The connection is asked for that field plus an offset in a random direction, with the end free or fixed to the truth piece's end state. "Within limits" means distance in [0.5, 8] and curvature at most 10 at 200 samples per knot interval. Fields checked by Biot-Savart at two resolutions on the first 40 pieces: at most 3e-14 off (2e-13 for the extent scan).

| Offset asked of the field | 0 | 0.02 | 0.05 | 0.1 | 0.2 | Time |
| --- | --- | --- | --- | --- | --- | --- |
| Free end, two solves, 8 knots | 98% | 93% | 86% | 79% | 69% | 0.8 ms |
| Free end, best of 7 extents in tau | 100% | 97% | 92% | 85% | 75% | 13 ms |
| Free end, shooting on the truth piece's controls (`chain.shoot`) | 100% | 93% | 87% | 72% | 61% | 4.5 ms |
| Fixed end state, two solves, 8 knots | 100% | 19% | 9% | 5% | 1% | 0.8 ms |

- Free end: as reliable as shooting for small changes and more reliable for large ones, at a sixth of the time; where both succeed the wire lengths agree (median ratio 0.995). Scanning the end tau, a free choice, adds 6 to 8 points. Over all 1500 free-end problems the scan succeeds on 117 where shooting fails, and shooting on 10 where the scan fails.
- Fixed end state: unusable beyond a negligible change of field. All failures are the bend limit (median curvature 169). With both end states fixed over a given span, the field can only be changed through the interior, and that takes large excursions. This agrees with Phase 1 (16 to 47% for a prescribed transverse field on a short connection) and is worse because all three components are prescribed.
- What decides success with a free end: the span and the size of the change relative to the piece's own field. Success is 48% when the tau ratio across the piece is below 1.5, 88% for 1.5 to 2.2, 98% above. It is 97 to 99% for changes below 15% of the piece's field and 34% above 40%. Failures are bends (median curvature 40).
- Rank: the conditions on p were never exactly dependent on random problems (smallest singular-value ratio 0.012 with a free end). Near-dependence predicts failure: 6% success when the ratio is below 0.05 against 83% above. The dependent case is the one proven in Q0: for constant q, b_z = -q b_x and p has no independent control of the axial field (tested).
- Knots and variants: 4 or 8 knots give the same rates. The tau^4 weight is slightly worse (65% against 69% at the largest offset). Alternating rounds change nothing: the same success in every one of 3000 cases, curvature changed by 1e-12 in the median. The two-stage answer is already at the alternating fixed point to that accuracy.

**Verdict on the review's proposal.** Correct and useful as far as it claims: steering to an exact field is two linear solves and needs no iteration. Its fourth step (end position and tangent as further linear conditions) is true as algebra and useless in practice: the result almost never meets the bend limit. The limits remain the binding constraint, as the review itself warned.

## Q2 Steering in the planner — done (95 of 120 against 54; checkpoint: reach changed)

Code: `steer_finish` and the options `steer`, `steer_radius`, `steer_extents`, `steer_knots`, `max_steers`, `shoot_fallback` in `src/coilflat/chain.py`; `experiments/q2_steer.py`, `experiments/q2_closed.py`; one new test (45 pass); results `experiments/results/q2_steer.json`, `q2_closed.json`; rows added to `experiments/figures/fair_comparison.png`, designs added to the artifact's chained-design viewer.

**What was added.** A finishing edge: from a tree node, a stretch of wire in the node's chart, found by linear steering, whose field is exactly what the design still lacks. Seven extents in tau are tried per node; those within the final limits (200 samples per knot interval, |P| at most 2.5) are tried shortest first against the common requirements (`fair_check`: limits, clearance to wire and loop, lead clearance), and the first that passes is the design. It is tried from the root before any tree is grown, then from every new node whose accumulated field is within 0.3 of the target. Choosing among extents is also how the wire's end is chosen so that the lead clears. Default is off, so earlier results are unchanged.

**Result (checked numerically): the 120 targets, common requirements, clearance in the tree, 20 s each, same seeds.**

| Variant | Solved | Finished by | Median time | Median length | Worst field error (raw; extrapolated) |
| --- | --- | --- | --- | --- | --- |
| Shooting only (P4 configuration, rerun) | 54 | shooting 54 | 3.5 s | 1.91 | 2.9e-7; 9.4e-11 |
| Steering edges and shooting | 95 | steering from the root 34, steering from a tree node 56, shooting 5 | 0.17 s | 1.95 | 2.9e-7; 8.3e-13 |
| Steering edges only | 94 | steering from the root 34, from a tree node 60 | 0.16 s | 1.94 | 2.9e-7; 3.2e-13 |
| Gradient spline optimisation (P3) | 120 | – | 4.8 s | 2.54 | – |

- The rerun of P4 gives 54 where P3/P4 recorded 52 and 56: run-to-run variation is about 2 targets. The gain of 41 is far outside it. Steering solves 42 targets shooting does not; shooting solves 1 that steering does not.
- 34 targets need no search at all: one steering solve from the loop junction, about 20 ms. 70 of the 95 designs are a single piece.
- On the 53 targets both variants solve, median time falls from 3.4 s to 0.10 s and median length from 1.87 to 1.80.
- By field magnitude: 22 of 23 below 0.15, 35 of 36 from 0.15 to 0.3, 38 of 61 from 0.3 to 0.6 (shooting: 14, 19, 21). All 25 unsolved targets are in the largest band. Targets opposing the loop: 37 of 54 against 19.
- Still shorter than the gradient method's wire on 65 of the 95 targets (unshortened; Q3 tests whether that survives a length-optimised baseline).
- The requirements still reject most candidates: 1,583 steering connections met the limits, 1,426 were rejected by the common requirements (wire too close to the loop 937, lead too close to the wire 518, lead too close to the loop 40). The planner succeeds by producing candidates cheaply (88,000 solves, under 1 ms each) and taking the first that passes, not by avoiding the lead problem. P5's question is answered in that sense only.

**Closing a coil by steering: negative, as Q1 predicted (checked numerically).** `experiments/q2_closed.py`: on 82 chains built by the P6 search for the 40 closed-coil tasks, the last chart could hold a closing stretch on 61. Of 107 fixed-end connections to the start state with the missing field, all were exact and none met the limits (smallest curvature 49, median 3.7e5, limit 10). Closure stays with multiple shooting; the closed-coil count is unchanged at 34 of 40.

**Not done.** Steering was not used to replace `chain.shoot` on a finished candidate (the "finaliser" use): the finishing edge makes that step unnecessary, and with shooting removed the count is the same (94 against 95). Steering edges inside the tree (as ordinary extensions toward random field aims) were not tried.

**Checkpoint.** Direct steering changed reach: 95 of 120 under the common requirements against 54, at a twentieth of the time. The review's observation is the largest single improvement to the planner since Phase 2. The gradient method still solves all 120; the remaining 25 are all large fields (0.3 to 0.6).

## Q3 A length-optimised gradient baseline — done (most of the copper saving was unequal effort; about a tenth remains)

Code: `experiments/q3_length.py` (`shorten_spline`, `fit_spline`, `verify_spline`; `gradient_one`, `chained_one`, `arc_one`); tests `tests/test_q3.py` (2 new, 47 pass); results `experiments/results/q3_length.json`; figure `experiments/figures/length_fair.png`; new table in the artifact.

**What the baseline was given.** The procedure of P7, in the gradient method's own representation. The accepted design is refitted as a clamped cubic B-spline in world coordinates (10 control points, more if the refit does not pass the requirements) and its field restored exactly. Then rounds of: 6 Levenberg-Marquardt iterations on field conditions, limit penalties (the same soft limits: curvature 8, distance 0.6) and a length term; an exact restore without the length term; keep the round only if the wire is shorter and passes `fair_check`. Same weights, round structure, stopping rule and 40 s cap as `multishoot.shorten`. The chained side is the Q2 planner (steering edges) followed by `multishoot.shorten`. Both: plan up to 20 s, shorten up to 40 s, all 120 targets.

A second run favours the baseline: 60 rounds instead of 12, a stopping threshold of 1e-5 instead of 1e-3 and no practical floor on the length weight ("longer effort").

**Result (checked numerically, 120 targets; fields by Biot-Savart at two resolutions).**

| | Gradient, same settings | Gradient, longer effort | Chained with steering |
| --- | --- | --- | --- |
| Planned / shortened | 120 / 113 | 120 / 113 | 95 / 89 |
| Median length before, all shortened | 2.48 | 2.48 | 1.95 |
| Median length after, all shortened | 1.95 | 1.84 | 1.63 |
| On the 83 targets both solve: before | 2.37 | 2.37 | 1.95 |
| On the 83: after | 1.86 | 1.79 | 1.63 |
| On the 83: chained shorter | 59 | 48 | – |
| On the 83: shorter by more than 5% | chained 50, gradient 18 | chained 46, gradient 21 | – |
| Median ratio chained / gradient, after | 0.87 | 0.90 | – |
| Shortening time, median | 1.4 s | 4.8 s | 2.1 s |
| Worst field error, extrapolated | 4.6e-8 | 4.6e-8 | 9.3e-10 |

- Not shortened: 7 gradient designs could not be refitted as a spline that passes the requirements; 5 chained designs failed the requirements after the rebuild inside `shorten` and 1 could not be restored. These keep their unshortened wires and are left out of the "after" medians.
- All shortened wires still pass the common requirements. One longer-effort gradient wire has curvature 10.25 when sampled at 1600 points although it passes at the 400 points `fair_check` uses: a sampling miss of the kind Q4 is about.
- The gradient wires' field is restored on an extrapolated 400/800-sample polyline and verified on 800/1600; the 4.6e-8 is that discretisation, not a failure to converge.

**Arc problems, floor 0.5 (4 seeds each).** Gradient, shortened: 1.40, 2.01, 2.77 for the 0.2 rad arc (arc length 0.400; one seed could not be refitted) and 1.71, 2.19, 5.23 for 0.4 rad (0.800; one not refitted). Chained, shortened (P7): 0.393 to 0.394 and 0.737 to 0.765. Local shortening does not undo the loops the gradient method's random starts put in; it shortens within the shape it is given.

**Answer to the review's question.** The saving reported in P7 (median 1.51 against 2.54, 40%) was mostly unequal effort. Under the same shortening the chained wires are 13% shorter in the median ratio, 10% when the baseline is given more effort, and the chained wire is the shorter one on 48 to 59 of 83 targets, not 50 of 56. What remains is not a property of length optimisation in one representation or the other: both are local and both stop near the curvature limit. It comes from where each method starts. Steering produces a direct wire; the gradient method starts from random multi-bend shapes and keeps their overall form. That reading is supported by the arc problems and is otherwise an interpretation (conjectured); it was not tested by, for example, starting the gradient method from the chained design.

## Q4 Certified geometry and a valid lead — done

Code: `src/coilflat/certify.py` (interval arithmetic, `cubic_enclosures`, `TauSpans`, `WorldSpans`, `certify_limits`, `subarcs`, `certify_clearance`, `fillet_lead`); option `end_field` in `multishoot.Problem`; `experiments/q4_certify.py`; tests `tests/test_certify.py` (6 new, 53 pass); results `experiments/results/q4_certify.json`; figure `experiments/figures/certified.png`; new table and bent-lead designs in the artifact.

**Certified limits (proven, in exact arithmetic).** A wire is a list of cubic spans: P(tau) in the tau gauge, or the wire itself for a world-space B-spline. On a sub-interval the cubic and its first two derivatives are enclosed by their Bernstein coefficients (convex hull property), and distance from A, speed and curvature are enclosed by interval arithmetic on the wire formulas. If the enclosure is inside the limits the whole sub-interval is; if a point value is outside, the wire fails; otherwise the sub-interval is halved (up to 16 times). Floating-point rounding is not controlled; decisions carry a relative margin of 1e-9. Curvature is discontinuous at knots of a tau-gauge piece (C^1 only); each span is bounded on its own side.

**Certified clearance (proven, in exact arithmetic).** The wire is cut into sub-arcs with upper and lower bounds on their lengths from the speed enclosure. Every point of a sub-arc is within half its length bound of its midpoint, so two sub-arcs are at least |m_i - m_j| - (L_i + L_j)/2 apart. A pair is exempt only if certainly within 0.30 of each other along the wire (upper bounds); a violation is declared only for actual points certainly beyond 0.30 (lower bounds); anything else that cannot be certified is "not decided", after refining to 320 sub-arcs per span.

**Failed on the way.** The first clearance check declared a violation when a whole sub-arc was within D and its upper-bound arc position was beyond the exempt stretch. That is not a definite violation, and it reported 4 to 5 failures among chained designs that are in fact borderline at the exemption boundary. Replaced by the point-based rule above; the earlier run is not reported.

**The lead (my choice of model).** From the wire's end a circular arc of radius 0.125 (curvature 8) in the plane through A containing the end point and tangent, turning until its tangent is radial and outward, then straight along the radius. The straight part is exactly radial, so it adds no field whatever its length; the arc does, and its field is added to the field condition. Wire and bend are solved together (Newton on the multiple-shooting problem, or on the spline's control points, with the bend's field a function of the wire's end state). An earlier fixed-point iteration (solve the wire, recompute the bend, repeat) mostly failed to converge in 12 rounds.

**Results (checked numerically; 120 targets; chained = Q2 planner with steering, gradient = P3 design refitted as a spline).**

| | Chained | Gradient |
| --- | --- | --- |
| Designs | 94 | 113 (7 of 120 could not be refitted as a spline that passes) |
| As planned: certified / not decided / violation | 89 / 5 / 0 | 109 / 4 / 0 |
| Shortened: certified / not decided / violation | 84 / 4 / 0 (of 88) | 102 / 6 / 5 (of 113) |
| Field of the bend, relative to the target (median) | 1.34 | 0.17 |
| Bend field over a tenth of the target; over the target | 90; 63 (of 94) | 75; 4 (of 113) |
| Re-solved with the bend: converged | 83 | 107 |
| Re-solved: certified / not decided / violation | 73 / 2 / 8 | 85 / 0 / 22 |
| Re-solved: worst total field error (raw; extrapolated) | 3.3e-7; 9.1e-10 | 1.1e-6; 4.5e-8 |
| Certified check, median time | 17 ms | 6 ms |

- **Sampled limits held for planned designs.** No planned design of either method violates distance or curvature anywhere (0 of 207). Sampling at 200 points per knot interval (chained) was enough.
- **One real sampling miss.** 5 of 113 shortened gradient wires exceed the curvature limit between samples: the 400-point check used in Q3 reads exactly 8.0 on each, the certificate finds a point above 10. The shortened spline concentrates bending between its sample points; shortened chained wires show none (0 of 88). Q3's gradient lengths are therefore slightly optimistic for those 5.
- **Clearance: no definite violation among planned or shortened designs.** 4 to 6 per set are not decided, all at the boundary of the exempt stretch near the junction or the lead, where the sampled rule and a pointwise guarantee differ.
- **The bend matters, most for the chained planner.** Its wires tend to end heading inward (median bend angle 2.14 rad against 1.33), so the bend is long and close to A. A design made with the kinked lead and built with a real bend would miss its target by more than the target on 63 of 94 chained designs. For the gradient method the typical error is 17% of the target.
- **With the bend included, valid designs: chained 73 of 120, gradient 85 of 120.** All re-solved wires meet the limits; the failures are clearance (wire to loop 4 and 18, lead to loop 4 and 4), because the re-solve moves the wire and has no clearance term, and 11 and 6 that did not converge. Neither method was re-planned with the bend in the loop; these are lower bounds on what each could do.

**What changes.** (1) The reach numbers of Q2 and P3 (95 and 120) are for a lead with a kink. With a physically valid bend and certified checks they are 73 and 85 by re-solving, and the planners themselves need the bend in their field condition. (2) Sampled checks were sound for planned designs but not for wires pushed against the curvature limit by a spline optimiser. (3) The certified checks cost milliseconds and can replace the sampled ones.

**Not done.** Planning with the bend's field inside the search (steering to target minus bend, clearance in the re-solve); certificates with controlled rounding; a certificate for the polyline wires of the straight-segment baseline (they are not smooth curves).

## Q5 Clutter — done (negative for the sampling planner: the gradient method solves everything)

Code: `experiments/q5_clutter.py` (`make_env`, `balls_ok`, `chained_one`, `gradient_one`); tests `tests/test_q5.py` (2 new, 55 pass); results `experiments/results/q5_clutter.json`; figure `experiments/figures/clutter.png`; new table in the artifact. No change to `src/`: the planner's clearance already takes obstacles as distance functions.

**Scope.** Free space with forbidden balls; still one field vector at one point. The lead is the kinked radial lead and checks are sampled (the common requirements of P3), so results compare with Q2 and P3; Q4 showed that model flatters both methods.

**Environments (my choice).** 40 of the 120 targets (every third). Four levels: 4, 8, 16, 32 balls, radius 0.3 to 0.6, centres 0.5 to 2.3 from A in random directions, none within 0.2 of the first 0.4 of the junction's tangent line. One fixed layout per (level, target). Wire and radial lead must stay 0.10 from every ball. At 32 balls roughly a quarter of the working volume is forbidden.

**Obstacle handling.** Chained planner with steering: tree edges that come within the growth margin of a ball are rejected, and every finished design is checked. Gradient method: a quadratic penalty on penetration (with a margin of 1.5 D) in its objective, the same final check, restarts as before. Each method was also run with the final check only.

**Result (checked numerically; fields verified as in Q2 and P3; smallest clearance to a ball 0.101).**

| Solved of 40 (median time; median length) | No balls | 4 | 8 | 16 | 32 |
| --- | --- | --- | --- | --- | --- |
| Chained, balls avoided in the tree | 33 | 30 (0.3 s; 2.02) | 33 (0.4 s; 2.26) | 25 (0.4 s; 1.93) | 23 (4.4 s; 5.23) |
| Chained, final check only | 33 | 31 | 27 | 22 | 19 |
| Gradient, penetration penalty | 40 | 40 (1.7 s; 2.44) | 40 (2.1 s; 3.05) | 40 (1.9 s; 3.05) | 40 (1.6 s; 3.10) |
| Gradient, final check only | 40 | 40 | 40 | 39 | 39 |

- The gradient method solves every problem at every level. The chained planner never solves a problem the gradient method does not: 0 at each level, against 10, 7, 15 and 17 the other way.
- The chained planner loses reach with clutter (33 to 23) and at 32 balls its wires are long: median 5.23 against 3.03 for the gradient method on the 23 problems both solve (at lower levels the chained wires are shorter: 2.02 against 2.41, 2.26 against 2.72, 1.93 against 2.84). In the example drawn in the figure it leaves the cluttered region altogether (length 11.6) where the gradient wire curls up in a free pocket near the junction (1.86).
- Avoiding balls in the tree helps the chained planner a little (23 against 19 at 32 balls). The penalty barely matters for the gradient method (40 against 39): with the final check alone it needs about 4 restarts instead of 1.
- Where the chained planner's candidates fail at 32 balls: wire too close to the loop 2073, wire in a ball 1064, lead too close to the wire 560, lead too close to the loop 225, lead through a ball 11. The loop and the lead remain larger obstacles than the balls.

**Answer to the review's suggestion.** In this family of environments sampling does not pay. The balls are convex and scattered; they do not form the narrow passages or dead ends that trap a local optimiser, and the task has no goal position, only a field to make, so there is always a free pocket in which a spline can be bent to the field. The gradient method with random restarts is itself a sampling method over starts. The suggestion may still hold for environments with real traps (walls with gaps, enclosures) or with a required exit; those were not tried.

## Q6 Hybrid — done (works on 66 of 120; dominated by both parents on length; extends planner-form designs to 18 more targets)

Code: `src/coilflat/convert.py` (`curve_to_pieces`); `experiments/q6_hybrid.py`; tests `tests/test_convert.py` (2 new, 57 pass); results `experiments/results/q6_hybrid.json`; figure `experiments/figures/hybrid.png`; new table in the artifact. An experiment, not a change to the main line.

**Pipeline.** (1) Gradient spline optimisation finds a wire in world coordinates (P3), refitted as a smooth spline. (2) The curve is cut into tau-gauge pieces: at each cut, among about 30 candidate charts (axes through the curve's own points ahead, and random ones), take the one that holds the longest stretch with z > 0, |P| at most 2 and tau advancing at a healthy rate; fit 24 constant-P'' edges to the stretch. (3) Multiple shooting (`multishoot.Problem.solve`) makes junctions continuous and the field exact. (4) `multishoot.shorten` under the common requirements. The review's "analytical steering" has no role here: conversion needs pieces that follow a given curve between given states, which Q1 showed steering cannot do; the fit plus multiple shooting does that job.

**Failed fits, in order (checked on 6 gradient designs).**
1. Hermite interpolation of knot values and slopes at 6 knots: pieces 0.4 to 2 from the curve; restore failed on 5 of 6.
2. Least squares on positions with constant P'' per edge (10 edges): within 0.03 of the curve, but curvature 17 to 56 where the curve has 3 to 8; restore converged to wires over the bend limit.
3. Each edge's P'' taken from the curve's own slopes (24 edges): bending reproduced, but stretches that ran up to where the chart's tau turns back gave |P| of 1e12. Requiring tau merely to be monotone is not enough.
4. Cutting a stretch where tau's step falls below a quarter of its median step, and rejecting charts whose tau is nearly stationary at the start: all 6 convert, restore in 4 iterations, length unchanged to 1%.

**Result, free space (checked numerically; 120 targets; fields by Biot-Savart at two resolutions, worst 2.5e-7 raw, 2.0e-9 extrapolated).**

| Stage | Targets remaining |
| --- | --- |
| Gradient method finds a wire | 120 |
| Refitted as a smooth spline that passes the requirements | 113 |
| Cut into tau-gauge pieces (1 to 3 pieces, median 2) | 113 |
| Field and junctions restored within the limits | 69 |
| Passes the common requirements | 66 |

- The loss is at the restore: of 44 failures, 33 ran out of 20 s, 9 converged to a wire outside the limits, 2 stalled. Fit error is small (median 0.009 from the curve), so this is the multiple-shooting problem with about 50 edges being slow or tight, not a bad conversion.
- Length, on the 46 targets all three solve: hybrid 2.01, gradient wire shortened directly as a spline (Q3) 1.90, chained planner shortened 1.63. Against the spline the hybrid is shorter by more than 5% on 15 targets and longer on 34 (of 66); against the chained planner 7 and 32 (of 46). Median length along the pipeline: 2.46 as found, 2.54 converted, 2.13 shortened.
- Time: gradient 1.4 s, conversion and restore 1.3 s, shortening 34 s (median).
- What it adds: planner-form (tau-gauge) designs for 18 of the 25 targets the chained planner with steering does not solve. Chained planner or hybrid together: 113 of 120.

**Result, clutter (Q5 environments, 40 targets each).** 16 balls: hybrid 23 (chained planner 25, gradient 40), 7 of them not solved by the chained planner. 32 balls: hybrid 14 (chained 23, gradient 40), 7 not solved by the chained planner. The same loss at the restore (24 and 16 of 36 and 37 converted).

**Verdict.** The review's hybrid can be built and it runs, but as measured it is dominated: the gradient method alone has more reach (120 against 66) and, shortened in its own representation, shorter wire; the chained planner has shorter wire still where it works. Shortening in the tau gauge is not better than shortening the spline: both are local and start from the same shape. Its use is narrow: when a design is wanted in planner form (exact field by construction, certified checks on cubic P) for a target the planner cannot reach. Improving the restore (fewer edges, the bend and clearance inside it) was not attempted.

## Q7 Reproducibility — done

Added `README.md` (what the project is, the two formulas it rests on, the library map, each headline number with the command that reproduces it, and the caveats), `requirements.txt` (numpy, scipy, sympy, matplotlib, pytest), and `.github/workflows/tests.yml` (tests on push and pull request, Python 3.12, single-threaded linear algebra).

**Checked.** A fresh clone of the repository into an empty directory, a new virtual environment, `pip install -r requirements.txt` (which resolved to numpy 2.5.5 and scipy 1.18.1, newer than the development machine's 2.4.4 and 1.17.1), then `python -m pytest tests -q`: 57 passed in 34 s. So the tests do not depend on untracked files or on the exact library versions used so far.

**Not checked.** Whether the workflow runs green on GitHub: the command-line client is not logged in on this machine, so the run could not be inspected. The experiments are time-limited and their counts vary by a target or two between runs and machines; the README says so.

## Phase 4 summary

**Established (checked numerically unless marked).**
- The axial field in the tau gauge is K times the integral of tau (q p' - p q') dtau (**proven**), an exact bilinear form in the knot data of a cubic piece. The review's identity and its numerical check are reproduced (Q0).
- A stretch of wire with an exact prescribed field follows from two linear solves in under a millisecond. With its far end free it meets the limits about as often as iterative shooting (Q1).
- Used as a finishing edge, steering raises the planner's reach under the common requirements from 54 to 95 of 120 targets and cuts the median time from 3.5 s to 0.17 s. 34 targets need one solve and no search (Q2).
- Limits and clearance can be certified between samples in milliseconds by interval bounds (**proven** in exact arithmetic; rounding not controlled). Sampled checks were sound on planned designs (Q4).
- Under equal shortening the planner's wires are about 10% shorter than the gradient method's on targets both solve (Q3).

**Refuted or negative.**
- The review's fourth step, end position and tangent as further linear conditions: true as algebra, useless in practice. With the end state fixed the connection almost never meets the bend limit, and closing a coil by steering fails on all 107 attempts (Q1, Q2).
- The 40% copper saving reported in Phase 3 was mostly unequal effort (Q3).
- The radial lead with a kink hides a large effect. With a real bend, its field exceeds the target on 63 of 94 planner designs; solved in, certified designs are 73 (planner) and 85 (gradient) of 120, and 5 of 113 shortened gradient splines break the bend limit between samples (Q4).
- Sampling does not pay with scattered obstacles: the gradient method solves all 40 targets at every level, the planner 23 to 33, and never one the gradient method misses (Q5).
- The hybrid pipeline is dominated by both parents on length and by the gradient method on reach (66 of 120); it only extends planner-form designs to 18 more targets (Q6).
- The gradient method still solves every target in every comparison where the lead is the kinked one.

**Open, not attempted.** The bend's field and clearance inside either method's search; steering edges as ordinary tree extensions; environments with real traps or a required exit; a faster restore for the hybrid; certificates with controlled rounding; starting the gradient method from the planner's design to test where the remaining length gap comes from.

**Needs the user's decision.**
1. The main line. Phase 4 made the tau-gauge planner fast and exact, but on reach it is behind a plain gradient optimiser in every setting tried, and the review's proposed uses for it (clutter, hybrid) did not show an advantage. Keeping it as the main line is still the standing decision; the evidence for revisiting it is now stronger than at the end of Phase 3.
2. Several field points (the review's fifth item) is outside the agreed scope and was not started.
3. Whether to commit `post_thrust_1.md`, which `theory.md` and `PROGRESS.md` cite by name; it has been left out of the repository.

# Phase 5: answering the second outside review (post_thrust_2.md)

The review was written against commit `4b5668c`. Its claims are treated as conjectures until reproduced here.

## Phase 5 status

| Milestone | Topic | Status |
| --- | --- | --- |
| R0 | Reproduce the review | done (crash reproduced and fixed; sequential column confirmed exactly, also under certified checks) |
| R1 | Joint steering | done (review's figures reproduced exactly under certified checks: fixed end 34.0% against 18.7% at 0.02; still 1.7% at 0.20) |
| R2 | What limits fixed-end steering | done (mostly the smoothness measure and the chart; with both changed, fixed-end steering certifies 93, 89, 79, 66% against 34, 16, 6, 2%) |
| R3 | Joint steering in the planner; checkpoint | done (reach 113 to 116 of 120 against 96, certified 108 to 111 against 90; 103 from the root with no search; coils closed by steering alone on 25 of 40; tree steering edges do not pay) |
| R4 | The lead inside the plan | done (radial end: certified 103 planner, 116 gradient, against 73 and 85; prescribed terminal: 12 against 107) |
| R5 | Routing benchmarks | done (negative for search: fixed terminal 61 of 80 gradient against 1 planner; free exit 18 against 5 of 40 at levels 1-2; nobody solves the free exit at levels 3-4) |
| R6 | Steering as initialiser | done (free space: the length advantage is the start, the gradient shortener reaches 1.76 from the planner's design against 1.70 and 2.03; no help with the radial end or routing) |
| R7 | Record | done (theory.md and README updated; fresh clone in a new environment: 69 tests pass) |

## R0 Reproduce the review — done

Code: `src/coilflat/steer.py` (`solve_constrained`, `connect`), `tests/test_steer.py` (1 new, 58 pass), `experiments/r0_bench.py`, results `experiments/results/r0_bench.json`.

**The crash (reproduced, cause found, fixed).** `steer.connect(np.linspace(0.2, 0.6, 8), P0=[0, 0], dP0=[0, 0], field=[0.1, 0, 0.1])` raised `LinAlgError: SVD did not converge`, as the review says. Cause: with a zero start state and b_y = 0 the smoothest q is identically zero, so the axial row K A^T Q handed to the p solve is the zero vector; `solve_constrained` normalises each row by its norm, which gave NaN. The review's reading (q = 0 leaves p no hold on b_z) is correct. Fix: a zero row is left out and the conditioning ratio is returned as 0; `connect` now returns `info["ok"]` and `info["reason"]`, and on this case reports "no hold on the axial field" with the transverse field still exact. This is a failure of the two-stage order, not of the problem: a non-zero q would give p a hold. R1 addresses that.

**The sequential column of the review's table (confirmed exactly, checked numerically on the 300 Q1 pieces).** `experiments/r0_bench.py` regenerates the Q1 problem set (same generator and seed) as a reusable benchmark: eight uniform knots, start state and field prescribed, end state fixed or free.

| End | Check | 0 | 0.02 | 0.05 | 0.10 | 0.20 |
| --- | --- | --- | --- | --- | --- | --- |
| fixed | % within limits | 99.7 | 18.7 | 9.0 | 5.0 | 1.3 |
| fixed | median peak curvature | 1.2 | 30.1 | 80.8 | 215.8 | 635.2 |
| free | % within limits | 98.3 | 92.7 | 86.3 | 79.0 | 69.0 |
| free | median peak curvature | 1.2 | 1.3 | 1.4 | 1.7 | 3.1 |

These are the review's figures and Q1's own committed figures; there is no difference. Median 0.83 ms, worst field residual 3e-14. The certified check (`certify_limits`) agrees with the 200-per-interval sampled check on all 3000 connections, with none undecided, so the review's use of sampled checks did not distort this column.

**A correction to Q1 (proven).** Q1 reported "alternating x6" as a variant and found it no better. It could not be: after the p solve, the current q already satisfies the axial condition that the next q solve adds, and it was the minimiser without that condition, so it is still the minimiser with it. Alternating q and p solves after the first two is a no-op; the committed Q1 rows for the alternating variants equal the two-stage rows to all digits. The two-stage solution is a fixed point of alternation but not a joint minimiser, which is what the review's proposal targets.

**Not verified.** The review's statement that the tests pass on GitHub Actions (the `gh` tool is not logged in here); locally 58 pass.

## R1 Joint steering — done

Code: `src/coilflat/steer.py` (`min_norm_on_quadric`, `_reduce`, `connect_joint`), tests in `tests/test_steer.py` (3 new, 61 pass), `experiments/r1_joint.py`, results `experiments/results/r1_joint.json`, figure `experiments/figures/joint_steering.png`.

**The reduced problem (proven).** Let H be the smoothness matrix, C_q Q = d_q the linear conditions on q (start state, optional end state, b_y = -K c.Q) and C_p Pv = d_p those on p (start, optional end, b_x = K c.Pv). Write Q = Q0 + U a, Pv = P0 + V b with Q0, P0 the minimum-H solutions and U, V bases of the null spaces with U^T H U = I, V^T H V = I. Because the start value and slope are fixed, H is positive definite on both null spaces, and Q0 is H-orthogonal to U, so the cost is Q0^T H Q0 + P0^T H P0 + |a|^2 + |b|^2. The axial condition b_z = K Q^T A Pv becomes, with w = (a, b),

w^T S w + l.w = delta, S = (1/2) [[0, M], [M^T, 0]], M = U^T A V, l = (U^T A P0, V^T A^T Q0), delta = b_z / K - Q0^T A P0.

- **Existence.** The eigenvalues of S are plus and minus half the singular values of M, and zeros. So S is indefinite whenever M is not zero, and the quadric then contains points for every delta: a solution always exists. If M = 0 the condition is linear and solvable unless l = 0 too.
- **Stationary points.** They are w(mu) = (mu/2)(I - mu S)^-1 l with phi(mu) = delta, where in the eigenbasis of S (eigenvalues s_i, g = E^T l) phi(mu) = sum g_i^2 (mu/2)(1 - mu s_i/2) / (1 - mu s_i)^2. Cleared of denominators this is a polynomial of degree at most 2k+1 in mu, k the number of distinct non-zero eigenvalues, so there are at most 2k+1 stationary points in the regular case.
- **The global minimiser.** phi'(mu) = sum g_i^2 / (2 (1 - mu s_i)^3), which is positive on the interval between 1/s_min and 1/s_max, where I - mu S is positive definite. So phi is strictly increasing there, from minus to plus infinity when l has a component on both extreme eigenvectors, and the root in that interval is unique. A stationary point with I - mu S positive semidefinite is the global minimiser (the Lagrangian is then convex and agrees with |w|^2 on the constraint).
- **Degenerate case.** If l has no component on the extreme eigenvectors of one sign, phi has a finite limit at that end. For delta beyond it, mu sits at the end and the remainder is made up along an extreme eigenvector, t = plus or minus sqrt(remainder / s_ext): two minimisers of equal cost (more if the eigenvalue is repeated).

**Implementation.** One symmetric eigendecomposition of size dim(a) + dim(b) (22 for a fixed end on eight knots) and a bracketed root search (Brent) on phi. Checked numerically: on 25 random quadrics of dimension 2 to 8 no start of SLSQP (30 each) finds a smaller norm; the degenerate case and the empty case are tested on constructed examples. On the benchmark all 3000 joint solves were the regular case.

**The crash case.** `connect_joint` on the review's case returns an exact wire (residual 8e-17, Biot-Savart checked): q is no longer committed to zero. Confirms the review.

**Benchmark (checked numerically; 300 pieces, eight knots, certified checks, which agree with sampled checks on all 6000 connections).**

| End | Solver | 0 | 0.02 | 0.05 | 0.10 | 0.20 | ms |
| --- | --- | --- | --- | --- | --- | --- | --- |
| fixed | two-stage | 99.7 | 18.7 | 9.0 | 5.0 | 1.3 | 0.83 |
| fixed | joint | 100.0 | 34.0 | 16.0 | 6.3 | 1.7 | 1.18 |
| free | two-stage | 98.3 | 92.7 | 86.3 | 79.0 | 69.0 | 0.83 |
| free | joint | 100.0 | 95.3 | 89.0 | 82.7 | 75.3 | 1.18 |

Median peak curvature, fixed end: two-stage 30.1, 80.8, 215.8, 635.2; joint 15.5, 28.4, 37.4, 79.0 (limit 10). These are the review's figures to every printed digit, so its prototype and this implementation agree; time here is 1.18 ms against its 1.00 ms. Worst field residual 3e-14; direct Biot-Savart on 400 joint connections agrees to 5e-13.

- The joint cost is never above the two-stage cost (as it must be). Median ratio, fixed end: 0.39, 0.43, 0.58, 0.77 by offset; free end: 0.99 to 0.88.
- Fixed end, connections within limits for one solver only (two-stage only, joint only): 0.02: (3, 49); 0.05: (0, 21); 0.10: (2, 6); 0.20: (1, 2). The joint solve almost contains the two-stage one.
- New here: with the far end free the joint solve is also better, by 3 to 6 points, and it fixes the 5 failures at zero offset.

**Verdict on the review's claim.** Confirmed as stated, including its caveat: the joint solve halves the failure at small field changes and cuts peak curvature by 2 to 8 times, but fixed-end steering still fails on 66% of connections at a change of 0.02 and on 98% at 0.20, and the median peak curvature stays above the limit at every non-zero offset. Whether what remains is the smoothness measure or infeasible problems is R2.

## R2 What limits fixed-end steering — done

Code: `src/coilflat/steer.py` (`smooth_matrix(weight=)`, `geometric_weight`, `connect_reweighted`), `experiments/r2_limits.py` (`reference`, `variants`), test in `tests/test_steer.py` (1 new, 62 pass), results `experiments/results/r2_reference.json`, `r2_variants.json`, figure `experiments/figures/joint_steering.png`.

**A. Reference (checked numerically, 300 fixed-end problems at each offset).** A slow general optimiser looks for any C^1 cubic curve on 16 knots in the same chart and tau interval that meets both end states, the field and the limits: linear conditions removed exactly, nonlinear least squares on the limit violations and the axial condition, Newton steps to make the axial condition exact, then the certified check. Starts: the joint solution and the reference solution at the previous offset; up to 250 function evaluations each; median 0.26 to 1.2 s. It finds a certified curve on

| Offset | 0 | 0.02 | 0.05 | 0.10 | 0.20 |
| --- | --- | --- | --- | --- | --- |
| reference finds a curve (of 300) | 300 | 266 | 244 | 229 | 191 |

"Not found" is not a proof that none exists, and the reference is not exhaustive: the reweighted solver below, in the same chart, certifies 9, 6, 6 and 1 connections that the reference missed.

**B. Variants that keep "linear conditions plus one quadratic" (fixed end, certified, % of 300).**

| Variant | 0.02 | 0.05 | 0.10 | 0.20 | ms |
| --- | --- | --- | --- | --- | --- |
| two-stage (Phase 4) | 18.7 | 9.0 | 5.0 | 1.3 | 0.8 |
| joint, 8 knots | 34.0 | 16.0 | 6.3 | 1.7 | 1.2 |
| joint, 16 knots | 33.3 | 16.0 | 6.7 | 1.3 | 1.9 |
| joint, knots spaced geometrically in tau | 33.7 | 16.0 | 6.7 | 1.3 | 1.2 |
| joint, tau^2 weight | 27.0 | 10.0 | 2.7 | 1.7 | 1.2 |
| joint, tau^4 weight | 21.0 | 7.7 | 2.0 | 0.3 | 1.2 |
| joint, tau^-2 weight | 37.0 | 15.7 | 7.7 | 2.0 | 1.2 |
| geometric weight, 1 round, 8 knots | 61.0 | 35.7 | 15.0 | 7.3 | 2.7 |
| geometric weight, 3 rounds, 8 knots | 70.0 | 41.7 | 17.7 | 7.3 | 5.7 |
| geometric weight, 3 rounds, 16 knots | 73.3 | 42.7 | 19.0 | 6.0 | 8.7 |
| geometric and peak weight, 6 rounds, 16 knots | 80.0 | 54.7 | 28.0 | 10.3 | 15 |
| the same, any of the 6 rounds | 82.3 | 57.7 | 33.7 | 13.0 | 24 |
| joint, 8 knots, best of up to 13 charts | 70.3 | 52.3 | 40.3 | 26.7 | 17 |
| geometric and peak weight, any round, best of up to 13 charts | 92.7 | 89.0 | 79.3 | 66.0 | 30 |

- *Geometric weight.* The smoothness measure becomes the integral of w(tau) |P''|^2 dtau with w = R^2 / |dX/dtau|^3 taken from the previous solution; this is the leading term of the integral of curvature squared along the wire when P'' dominates the wire's second derivative (conjectured as an approximation; its effect is what is measured). The peak variant multiplies w by 1 + (kappa / 10)^2 from the previous solution. Each round is one joint solve, so field and end states are exact after every round (tested).
- *Charts.* The same world end states and world field are posed in up to 12 further charts (axes scattered about the mean direction of the two ends; a chart is used only if both ends lie on its side with tau moving the same way). Median 9 usable charts; 43% of the certified answers of the best variant are in a chart other than the original. Field checked by direct Biot-Savart in world coordinates at two resolutions on 446 certified connections: worst error 7e-13.
- *No effect or harmful.* More knots, knot placement, and weights that are a power of tau. The tau^4 weight, which Phase 4 used for steering edges, is the worst choice for a fixed end.
- *Not applicable (proven).* The end tau cannot be a free choice when the end state is fixed: tau is a function of position. Splitting a connection in two inside one chart adds nothing beyond more knots, because a C^1 cubic already has a free state at every interior knot; a split is only different when the two halves use different charts, which is not tried here (the chart variants above use one chart per connection).

**Attribution (checked numerically).** A connection is "known solvable" if any method here certified a wire for it. Counts of 300:

| Offset | 0.02 | 0.05 | 0.10 | 0.20 |
| --- | --- | --- | --- | --- |
| known solvable | 284 | 275 | 257 | 224 |
| two-stage solves | 56 | 27 | 15 | 4 |
| gained by the joint solver | +46 | +21 | +4 | +1 |
| gained by the weight (same chart, any round) | +145 | +125 | +82 | +34 |
| gained by the choice of chart | +31 | +94 | +137 | +159 |
| solvable but still missed | 6 | 8 | 19 | 26 |
| no wire known | 16 | 25 | 43 | 76 |

So of the two-stage solver's fixed-end failures, the solver order explains a small part (the review's point, confirmed), the smoothness measure the largest part at small field changes, and the single fixed chart the largest part at large ones. At most 5 to 25% of the benchmark connections may be infeasible. Phase 4's conclusion "end position and tangent as linear conditions: true as algebra, useless in practice" is **withdrawn**: it was a statement about the tau-uniform smoothness measure in one chart, not about fixed-end steering.

**Cost.** The best variant takes 30 ms median against 1.2 ms for one joint solve and about 400 ms for the reference optimiser.

## R3 Joint steering in the planner — done

Code: `src/coilflat/steer.py` (`connect_best`, `candidate_charts`, `connect_world`), `src/coilflat/chain.py` (`ChainParams.steer_mode`, `p_steer_edge`, `steer_edge_kind`; `steer_edge`, `edge_clear`), `experiments/r3_planner.py`, `experiments/r3_closed.py`, tests in `tests/test_steer.py` (2 new, 64 pass), results `experiments/results/r3_planner.json`, `r3_closed.json`, figure `experiments/figures/planner_steering.png`.

**The primitive.** `connect_best`: one joint solve, then up to 4 curvature-and-peak-weighted rounds, returning the first solution within the limits. `connect_world`: the same between two world states with a world field, over up to 12 charts. On the R2 benchmark (300 problems, certified) `connect_world` gives 92, 86, 77, 57% at offsets 0.02 to 0.20 in 26 to 76 ms, close to R2's best variant.

**A. Finishing edge (checked numerically; 120 targets, common requirements, 20 s, 10 single-threaded workers; every design then put through the certified check with the kinked lead).**

| Steering edge | Solved | Certified | From the root, no search | Median time, solved | Mean time, all | Median length |
| --- | --- | --- | --- | --- | --- | --- |
| two-stage (Phase 4; rerun here) | 96 | 90 | 34 | 0.18 s | 5.7 s | 1.94 |
| joint | 107 | 101 | 62 | 0.02 s | 3.0 s | 2.12 |
| joint with weighted rounds | 113 | 108 | 103 | 0.06 s | 1.4 s | 2.19 |
| the same, plus free-end steering edges in the tree | 116 | 108 | 103 | 0.05 s | 1.1 s | 2.13 |
| the same, plus steering onto sampled states in the tree | 116 | 111 | 103 | 0.05 s | 0.9 s | 2.12 |

- Phase 4's figure of 95 reproduces as 96. The union over all variants is 118 solved and 118 certified; the gradient method solves 120.
- With weighted rounds, 103 of 120 targets are solved by a single steering connection from the supply loop's junction: no tree, no search. Worst field error by direct Biot-Savart (two resolutions, extrapolated) 4e-13.
- Designs that the sampled common requirements accept but the certificate does not: 5 to 8 per variant. All pass the certified limits; the clearance certificate is "undecided" on most and a definite failure on targets 22 and 33 (the sampled `fair_check` missed a near approach). So the certified count is the honest one.
- Wires are slightly longer (median 2.1 to 2.2 against 1.94): the first acceptable connection is taken, and the newly solved targets are the harder ones. No shortening was run here.

**B. Steering as an ordinary tree extension (negative).** Two kinds were tried on half of the field-aimed expansions:
- *Onto a sampled state*: a sampled constant-P'' edge is re-solved by fixed-end steering onto the same end state with its field moved toward the aim. First version (field moved by up to 0.08): 0 of 987 succeeded; the tree's edges are short (tau ratio about 1.1), and a field change as large as the edge's own field needs curvature in the thousands. Second version (field moved by at most 30% of the edge's own field): 1 of 3577 kept.
- *Free end*: a steering edge of random extent whose field step (up to 0.15) points at the aim: 66 of 2181 kept. Of 66 attempts diagnosed on one target, 47 failed the tree's bend margin (half the limit), and most of the rest failed the tree's clearance test; with the margin relaxed to 0.8 of the limit the kept share stayed under 3%.
- The differences among the last three rows (113, 116, 116) come from 3 to 13 targets finished from the tree and from the changed random stream; they are not evidence that tree steering edges help. With 103 targets solved from the root, the tree hardly matters on this benchmark.

**C. Closing a coil.**
- *Tail replacement, as in Q2 (still negative, now explained).* Same 40 tasks and 82 chains; the tail of the searched chain is replaced by `connect_world` to the start state: 0 of 181 connections within the limits. The connections ask for a median of 3.7 times the field that a wire as long as the remaining gap can produce at that distance (K L / R^2). Q2's 0 of 107 was the same infeasible question, not a failure of steering; a searched chain that is not yet closed has no reason to be one short connection away from closing.
- *Ring (new, checked numerically).* Twelve `connect_world` connections through waypoint states on the nominal circle, each asked for its arc's own field plus a share of what the target adds, the last taking the remainder: **25 of 40** coils closed, 23 at the first attempt, median 0.84 s, certified limits on every piece, closure exact by construction, worst field error 6e-12, least self-distance 0.24. P6's search with multiple shooting closes 34 of 40 in a median 6.7 s; the ring closes 3 of the 6 that P6 misses.
- *Quality.* The ring's coils are long: median 1.88 times the circle against 1.28 for P6 (1.88 against 1.28 on the 22 tasks both close). Each segment takes the first connection within the limits, and those wander (see the figure). They are valid starting points for shortening, not finished designs.
- *What failed on the way.* With six segments (60 degrees each) nothing closed: charts centred between the two ends of an arc about A see tau rise and fall, and the usable side charts put one end at the chart's edge (tau ratio 40), where the solve returns curvature in the tens of thousands. `candidate_charts` now also proposes axes beyond either end, and the ring uses twelve segments. The 15 failures are mostly at the first segment, which starts from the tilted start tangent.

**Checkpoint.** Joint steering changed reach: 96 to 113-116 solved and 90 to 108-111 certified of 120, with 103 solved by one connection and no search, and the mean time per target down from 5.7 s to about 1 s. It changed closing: from 0 to 25 of 40 by steering alone, though with long wires and fewer than multiple shooting's 34. Steering edges inside the tree did not help.

## R4 The lead inside the plan — done

Code: `src/coilflat/steer.py` (end conditions on the slope alone in `connect_joint`), `src/coilflat/chain.py` (`ChainParams.finish` = "radial" or "terminal", `steer_finish_world`, `terminal_shoot`), `experiments/q3_length.py` (`TERMINAL` hook), `experiments/p6_closed.py` (`shoot_multi` with a separate end state), `experiments/r4_lead.py`; tests in `tests/test_steer.py` (2 new, 66 pass); results `experiments/results/r4_lead.json`; figure `experiments/figures/lead_planned.png`.

**The terminal set.**
- (**Proven.**) Let the wire end at x with unit tangent t, and let a bend of radius rho (at least 1 / kappa_max) in the plane through A, x and t turn the tangent to the outward radial direction, followed by the straight radial lead. The straight lead gives no field at A. The bend lies in a plane through A, so its field is along that plane's normal and equals K times the integral of d(angle about A) / r along the arc. It vanishes exactly when the bend has zero angle, i.e. when t = x / |x|.
- So the set of end states from which a valid lead follows is all (x, t) for which that arc exists and clears, with bend field F_bend(x, t); Q4 planned to arbitrary end states and solved F_bend in afterwards. Its zero-field subset is T0 = {t = x / |x|}: the wire ends pointing radially outward and the lead continues it with no bend. Curvature is bounded there (the lead is straight); only the curvature jumps, which the requirements allow.
- (**Proven.**) In a chart, x = z (q, p, 1) with z = 1 / (tau (1 + |P|^2)^1.5), so P' = 0 gives dx/dtau = z' (q, p, 1): a radial tangent, outward when tau falls along the wire. Ending in T0 is therefore **two linear conditions** on the last piece (q' = 0 and p' = 0 at its end, in a chart where tau falls), with the end position free. They go into the joint solve like any other linear condition.
- Choice made: plan into T0, not into the larger set. It removes the bend's field (median 1.34 times the target in Q4) from the problem and keeps the solve linear plus one quadratic. The cost is that the wire must turn outward itself.

**Methods, equal conditions.** Both plan from scratch with the end condition inside the method, 20 s per target, the common requirements (`fair_check`, which includes the radial lead's clearance) on every candidate; then certified limits and clearance with the lead (`certify_design(..., lead="bend")`, the bend having zero angle) and direct Biot-Savart on loop + wire + lead at two resolutions.
- *Chained planner*: the finishing piece is a steering solve with end slope zero, from the node's world state, in up to 10 charts in which tau falls there, seven extents each, joint with weighted rounds (`finish="radial"`). Shooting is off, since it cannot end in the set.
- *Gradient method*: the last two control points of its spline are kept on one ray from A while L-BFGS runs (a projection inside its curve evaluation: an exact radial end tangent, not a penalty), and the final exact solve carries the end condition as equations beside the field. It gets up to 20 s more for that final solve; its median total is under 1.5 s.

**Results (checked numerically, 120 targets).**

| Task | Method | Found | Certified | Median time | Median length |
| --- | --- | --- | --- | --- | --- |
| radial end, anywhere | chained planner | 108 | 103 | 0.18 s | 3.68 |
| radial end, anywhere | gradient | 120 | 116 | 0.84 s | 2.48 |
| prescribed terminal | chained planner | 13 | 12 | 11.2 s | 14.7 |
| prescribed terminal | gradient | 118 | 107 | 1.39 s | 8.08 |

- Against Q4 (bend solved in afterwards): certified designs with a valid lead rise from 73 to 103 for the planner and from 85 to 116 for the gradient method. Planning the lead in, as the review asked, is worth about 30 targets to each method, and the reason is the same for both: with a radial end there is no bend field to fight.
- Radial end: 92 of the planner's 108 are a single steering piece from the junction. Worst whole-wire field error 4e-12 (planner), 3e-8 (gradient); end tangent radial to 1e-6 degrees. Both certify 101 common targets; 2 only the planner, 15 only the gradient method; union 118. On the 101 common targets the planner's wires are longer: median 3.57 against 2.48. Phase 4's 10% length advantage does not carry over: a single piece that must turn radially outward with monotone tau takes a long way round. No shortening was run on either.
- Found but not certified: planner 5 (three undecided on clearance; targets 26 and 98 a definite failure of the certified limits that the 200-per-interval sampled check passed), gradient 4 (clearance).
- **Prescribed terminal (negative for the planner).** The wire must end at a point at distance 2.6 from A, in a direction drawn per target, leaving radially. The gradient method handles it by fixing its last control point: 107 certified. The planner certifies 12, in a median 11 s, with wires of median length 13.7 against 5.8 on the 11 common targets. Four designs were tried, the first three on 20 targets:
  1. one `connect_world` from a tree node to the terminal: 1 of 20. One connection cannot span the distance, and nodes are only tried when their field is already close.
  2. a route of `connect_world` segments through waypoints toward the terminal, field shared among them: 1 of 20.
  3. the same along a smooth world-space guide (Hermite spans cut into segments of at most 26 degrees), with guides screened by how little their own field misses the target, then with a first free-end steering piece absorbing the difference: 0 of 20. Diagnosis: guide segments are asked for more field than their length gives (K L / R^2) unless the guide's own field is right, and even when it is, segments cut from a world-space curve are poor tau-gauge problems (few usable charts, small tau rates). This is Q6's conversion problem again.
  4. tree growth aimed at the terminal, then steering or P6's multiple shooting onto the terminal state: 3 of 20, 13 of 120 in the full run (12 by shooting). This is the version reported.
- So ending in a set (T0) suits the planner, because the set is linear in its coordinates; ending at a point does not, because a point far from the start needs several pieces and the planner has no good way to route them. This bears directly on R5, whose tasks have fixed terminals.

## R5 Routing benchmarks — done

Code: `src/coilflat/routing.py` (environments, obstacle distances), `src/coilflat/certify.py` (`certify_obstacles`), `src/coilflat/chain.py` (`ChainParams.finish_gate`), `experiments/r5_routing.py`; tests `tests/test_routing.py` (3 new, 69 pass); results `experiments/results/r5_routing.json`; figure `experiments/figures/routing.png`.

**The family (fixed in `routing.py` before the comparison was run).** The supply loop and the junction sit inside a spherical shell, 2.25 <= |x| <= 2.45, which the wire may cross only through conical holes; the lead is radial, so the wire must end outside. Hole axes are drawn per task from a fixed seed.

| Level | Environment |
| --- | --- |
| 1 | three holes of half-angle 22 degrees (radius about 0.9 at the shell) |
| 2 | three holes of half-angle 13 degrees (radius about 0.5, of which 0.1 is clearance) |
| 3 | one 13 degree hole, 90 to 150 degrees round from the junction |
| 4 | level 3 plus a wall of twelve balls (three radial posts) across the direct way from the junction to the hole, so the wire must pass it on one side or the other |

Two kinds of end: *exit* (end anywhere at |x| >= 2.65 with a radial outward tangent) and *terminal* (end at distance 2.75 on the axis of a designated hole, tangent radial). 20 targets (every sixth of the 120) times 4 levels times 2 kinds = 160 tasks. Requirements: the common ones, plus clearance 0.10 of wire and lead from shell and wall.

*Honest note on "before running".* A smoke test on 2 targets per level was run to check the pipeline before the full run. The environments were not changed after it.

**Certified obstacle clearance (proven, given the distance bound).** Each obstacle is a function that never exceeds the true distance to the solid and is zero exactly inside it (shell: the larger of the distance to the radial band and the distance to the wall of the hole's cone; balls: exact). A sub-arc of length at most L lies within L/2 of its midpoint, so distance(midpoint) - L/2 >= D certifies it; sub-arcs are refined until all pass, and a midpoint inside a solid is a definite failure. The lower bound and the zero set are tested against brute force on 180 points.

**Methods (30 s per task, 10 single-threaded workers; neither is told where the holes are, except through the obstacle functions and the terminal).**
- *Chained planner*: tree edges entering an obstacle (with the growth margin) are rejected; finishing by steering. Exit: the radial finish of R4, tried only from nodes whose outward ray is free (without this gate each failed attempt costs up to 0.3 s). Terminal: R4's version (tree aimed at the terminal, steering then multiple shooting onto it).
- *Gradient method*: L-BFGS restarts (median 13 per task) with a penalty on penetration depth of wire and lead (a signed distance, so that the penalty has a gradient inside an obstacle), the end condition as a hard constraint on the last control points as in R4, a penalty for ending inside; then the exact solve, for which it gets up to 20 s more.
- Tuning effort: both were written once and run; neither was tuned on this benchmark.

**Results (checked numerically; certified = certified limits, clearance and obstacle clearance, end condition met, whole-wire Biot-Savart error under 1e-6).**

| End | Level | Planner certified | Gradient certified | Solved by either | Median length (planner / gradient) |
| --- | --- | --- | --- | --- | --- |
| exit | 1 | 3 of 20 | 8 of 20 | 10 | 5.8 / 6.6 |
| exit | 2 | 2 of 20 | 10 of 20 | 10 | 10.4 / 6.1 |
| exit | 3 | 0 | 0 | 0 | |
| exit | 4 | 0 | 0 | 0 | |
| terminal | 1 | 0 of 20 | 17 of 20 | 17 | – / 7.2 |
| terminal | 2 | 1 of 20 | 19 of 20 | 19 | 4.4 / 6.9 |
| terminal | 3 | 0 of 20 | 14 of 20 | 14 | – / 9.1 |
| terminal | 4 | 0 of 20 | 11 of 20 | 11 | – / 9.5 |

- Fixed terminal: gradient 61 of 80, planner 1. The gradient method passes the single far hole and the wall once its last control point is pinned beyond the hole. Its restarts cope with the side choice at level 4 (11 of 20).
- Free exit, levels 1 and 2: gradient 18 of 40, planner 5; the planner solves 2 tasks the gradient method misses. On the 4 tasks both certify, planner length 7.1 against 4.2.
- Free exit, levels 3 and 4: no method solves any of the 40 tasks. They are not evidence either way; they say that without a terminal neither uninformed method finds one narrow hole on the far side in 30 s. (The gradient method solves the same environments when the terminal tells it where the hole is.)
- Gradient designs found but not certified: 15 (13 on wire clearance: 8 undecided, 5 definite; 1 limits; 1 obstacle margin undecided). Planner: none. Worst certified whole-wire field error 5e-7; least certified obstacle margin 0.100.
- Why the planner fails here: its unsolved tasks produced only 5 rejected candidates in total. It almost never reaches a finishing attempt: the tree does not bring a node under a hole with the field already close to the target, and (R4) it has no good way to end at a point.

**Answer to the milestone's question.** On this family search does not pay. The topology (which hole, which side of the wall) is handled by the gradient method's random restarts, and the planner's weakness at reaching a prescribed place outweighs any benefit of sampling. This agrees with Q5 (scattered balls) and extends it to environments with real passages. It is a statement about this planner and this family, 20 targets per cell.

## R6 Steering as initialiser — done

Code: `experiments/r6_init.py` (parts A, B, C), `experiments/r5_routing.py` (`_run_from_starts`); results `experiments/results/r6_init.json`; figure `experiments/figures/initialiser.png`. No new library code, so no new tests (69 pass).

**A. Free space, kinked lead, the 120 targets (the setting of Q3; checked numerically).** The R3 planner (joint steering with weighted rounds) plans 113 targets, 103 of them by one steering solve. Each design goes to the planner's own shortener (`multishoot.shorten`, 40 s) and, as a point curve, to the gradient method's equal-effort shortener (`q3.shorten_spline`, 40 s, same requirements). The gradient shortener accepts the planner's design as a start on 109 of 113 (4 could not be reproduced as a spline that passes). Compared with the gradient method shortened from its own start (Q3's stored run, same code and limits) on the 89 targets where all exist:

| Design | Median length |
| --- | --- |
| planner, as planned | 2.19 |
| planner, own shortener | 1.70 |
| gradient shortener from the planner's design | 1.76 |
| gradient shortener from its own start | 2.03 |

- From the planner's design the gradient shortener ends shorter than from its own start on 57 of 89 targets (median ratio 0.89) and shorter than the planner's own shortened wire on 43 of 89 (median ratio 1.00).
- Restricted to the 81 targets whose plan is a single steering solve: 1.71, 1.71 and 1.99.
- Taking the better of the gradient method's two starts per target: median 1.65, below the planner's 1.70 (the planner is shorter on 35 of 89).
- **Conclusion.** The review's conjecture is confirmed: the planner's remaining length advantage (Q3: about 10%) is a property of where the optimisation starts, not of the tau-gauge representation. Given the same start, a spline optimiser reaches the same length. What the planner contributes here is a field-exact, short starting wire in milliseconds. Certified after shortening: 84 (planner) and 80 (gradient from the planner's design) of the 89.

**B. Radial end, every second target (60).** All four designs exist on 34 targets.

| Design | Median length | Certified of 34 |
| --- | --- | --- |
| planner, as planned | 3.93 | 32 |
| planner, own shortener | 2.82 | 30 |
| gradient shortener from the planner's design | 3.21 | 33 |
| gradient, own radial design | 2.52 | 33 |
| gradient shortener from its own start | 2.37 | 34 |

Here the planner's design is the worse start: its single radial piece goes a long way round (R4), and the shortener only recovers part of it (3.21 against 2.37). The planner's own shortener does better (2.82) but stays above the gradient method.

**C. Routing (R5's 160 tasks).** The gradient method's loop was started from up to six steering designs per task (free-space radial finishes from different seeds, which know nothing of the obstacles; two spline sizes each, so up to 12 optimiser runs against a median of 13 random starts), same 30 s, same penalties, same certification.

| End | Level | Random starts | Steering starts | New with steering starts |
| --- | --- | --- | --- | --- |
| exit | 1 | 8 | 0 | 0 |
| exit | 2 | 10 | 3 | 0 |
| exit | 3 | 0 | 0 | 0 |
| exit | 4 | 0 | 0 | 0 |
| terminal | 1 | 17 | 8 | 2 |
| terminal | 2 | 19 | 10 | 1 |
| terminal | 3 | 14 | 7 | 2 |
| terminal | 4 | 11 | 5 | 1 |

Steering starts certify 33 tasks against 79 from random starts; they add 6 tasks, so either kind of start certifies 85. A steering design is exact in the field but placed without regard to the holes, and all six starts for a task are similar; random starts are more varied, and variety is what routing needs. Steering starts do not let the gradient method solve the free-exit tasks at levels 3 and 4 that nobody solves.

**Answer.** A steering start helps the gradient method where the difficulty is the field and the length (free space: 11% shorter, and it then matches the planner). It does not help where the difficulty is the place the wire must reach (radial end, routing).

## R7 Record — done

- `theory.md`: four "Phase 5 update" paragraphs after the Phase 4 ones: joint steering (the reduced quadratic problem, existence, the unique global minimiser, the degenerate case); what fixed-end steering needs (weight and chart) and its effect in the planner; the terminal set of the lead (zero bend field exactly for a radial end; two linear conditions in a chart); where the planner stands (routing, initialisation).
- `README.md`: test count, library table (`steer.py`, `certify.py`, new `routing.py`), a Phase 5 table with one command per headline number (R0 to R6), and a rewritten "What to take from it".
- Fresh clone: cloned into a scratch directory, new virtual environment from `requirements.txt` (numpy 2.5.5, scipy 1.18.1): 69 tests pass in 56 s.
- Not verified: the test workflow's run on GitHub (the `gh` tool is not logged in here). The review reported it passing at `4b5668c`.

## Phase 5 summary

**Established (checked numerically unless marked).**
- The review's joint-steering proposal is correct and its prototype figures reproduce exactly under certified checks (R0, R1). The reduced problem, "least norm on one quadric", always has a solution when the reduced axial matrix is non-zero, and its global minimiser is unique in the regular case (**proven**); it costs 1.2 ms.
- Fixed-end steering is limited by the smoothness measure and by the single chart, not by infeasibility: a reference optimiser finds a wire for 89% to 64% of the benchmark connections, and joint solves with a curvature-weighted measure over several charts certify 93% to 66% in 30 ms (R2).
- With that steering as its finishing edge the planner solves 113 to 116 of the 120 free-space targets (108 to 111 certified) against 96 (90), 103 of them by one solve from the junction and no search; mean time per target falls from 5.7 s to about 1 s (R3).
- A coil can be closed by steering alone: 25 of 40 tasks by twelve connections through waypoints on the nominal circle, in under a second each, with long wires (R3).
- A wire ending radially outward needs no bend into the lead and the lead adds no field (**proven**); in a chart this is two linear conditions (**proven**). Planned in, certified designs with a valid lead are 103 (planner) and 116 (gradient) of 120, against 73 and 85 (R4).
- Certified clearance extends to fixed obstacles given by a lower bound on distance (**proven** given the bound) (R5).
- The planner's shorter wires in free space come from its start: the gradient shortener started from the planner's design reaches 1.76 against the planner's 1.70 and 2.03 from its own start (R6).

**Refuted, withdrawn or negative.**
- Phase 4's "fixed-end steering is useless in practice" is withdrawn; it described one smoothness measure in one chart (R2). Phase 4's "alternating solves" variant was a no-op (**proven**), so Q1 never tested more than the two-stage solve (R0).
- Phase 4's 0 of 107 for closing a coil by replacing the tail was an infeasible question (the connections ask for 3.7 times the field a wire that short can give), not a failure of steering; with the better primitive it is still 0 of 181 (R3).
- Steering edges as ordinary tree extensions do not pay: under 3% are kept (R3).
- The planner cannot end a wire at a prescribed terminal: 12 of 120 against 107 for the gradient method, after four designs (R4).
- Search does not pay on the routing family: fixed terminal 1 of 80 against 61; free exit 5 against 18 of 80; the 40 hardest free-exit tasks are solved by nobody (R5).
- Steering designs as the gradient method's starts do not help with the radial end (3.21 against 2.37) or with routing (33 certified against 79 from random starts, 6 new) (R6).
- "The representation gives shorter wires" is refuted for free space: it is the start (R6).
- In every comparison of reach in Phase 5 the gradient method is ahead of the planner.

**Open, not attempted.** A two-chart split inside one steering connection; a bidirectional planner (pieces grown back from the terminal) for prescribed terminals; the larger terminal set with a non-zero bend inside the search; shortening after the radial finish; informed sampling of holes for either method; certificates with controlled rounding; verifying the GitHub workflow run.

**Needs the user's decision.**
1. The main line. The standing decision keeps the tau-gauge planner as the main line. Phase 5's evidence: the tau gauge yields a millisecond, field-exact steering solve with linear end conditions, and that is where its measured value lies (103 of 120 targets with no search; the gradient method's best start in free space). As a planner that must reach a place or route through passages it is far behind gradient optimisation, and search added nothing in any environment tried. The review's suggestion, and what the evidence supports, is to make steering the main line as an initialiser and local solver for constrained optimisation, with sampling-based planning set aside. That is a change of main line and is yours to make.
2. Several field points (the review's fifth item) remains outside the agreed scope and was not started.
