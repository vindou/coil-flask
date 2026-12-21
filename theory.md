# Coil routing as kinodynamic planning in a flat space

**Working theory note.** This note applies the FLASK framework (Duong, Ramsey, Kingston, Thomason, Kavraki, *Ultrafast Sampling-based Kinodynamic Planning via Differential Flatness*, [arXiv:2603.16059](https://arxiv.org/abs/2603.16059)) to inverse coil design: finding a wire path that produces a prescribed magnetic field at a point.

Status of the claims below:

- Statements about FLASK itself (Section 1, and where quoted in Sections 4 to 6) restate the paper.
- The coil system and its flatness map (Sections 2, 3) are derived here from the Biot–Savart law. They are not an established result in the literature. Both directions of the map are now proven on the regular set (Proposition 1, Section 3.4) and checked numerically against direct Biot–Savart integration. The wire-length formula (3.5) is checked numerically only.
- Whether FLASK's guarantees carry over (Section 6) is argued, not proven.
- **The planning space changed.** Sections 1 to 3.4 present the accumulated field as flat output, which is correct but impractical for planning (Section 5). Planning now uses the partially flat output of Section 3.5; Sections 4 and 6 are written for it.

## 1. The idea in brief

FLASK addresses the bottleneck of sampling-based kinodynamic planning: connecting two sampled states under nonlinear dynamics requires either solving a two-point boundary value problem (BVP) or propagating random controls, which makes the tree wander. For a differentially flat system the state and input are algebraic functions of a flat output $\mathbf y$ and its derivatives,

$$
\mathbf x=\boldsymbol\alpha(\mathbf y,\dot{\mathbf y},\ldots,\mathbf y^{(l)}),\qquad
\mathbf u=\boldsymbol\beta(\mathbf y,\dot{\mathbf y},\ldots,\mathbf y^{(m)}),
$$

so the planner can work in the flat space instead. There the dynamics are a chain of integrators, the BVP has a closed-form polynomial solution, and that polynomial maps back to an exactly feasible trajectory that can be validity-checked at many sample points in parallel.

The coil problem has the same structure, with one change of roles. Trace the wire with a virtual point and track the magnetic field it has accumulated so far. The claim of this note is that **the accumulated field is a flat output of that system**: the wire position is an algebraic function of the accumulated-field curve and its first three derivatives. Consequences:

- The design target, the field at the point, becomes an endpoint condition on the flat output. A closed-form BVP solution meets it exactly, with no search.
- The wire geometry is reconstructed algebraically, with no Biot–Savart integration and no iteration over candidate geometries.
- Everything else (winding volume, obstacles, bend radius) becomes a validity check on the reconstructed wire, which is the role collision checking plays in FLASK.

| FLASK | Coil routing |
| --- | --- |
| Time $t$ | Curve parameter $s$ (not physical time) |
| State $\mathbf x$ | Wire position and accumulated field, $(\mathbf r,\mathbf b)$ |
| Control $\mathbf u$ | Wire extension direction $\mathbf r'$ |
| Dynamics $\dot{\mathbf x}=\mathbf f(\mathbf x,\mathbf u)$ | Biot–Savart accumulation |
| Flat output $\mathbf y$ | Accumulated field $\mathbf b$ |
| Goal region $\mathcal G$ | $\mathbf b(1)\approx\mathbf B_d/I$ |
| Obstacles $\mathcal X_{obs}$ | Forbidden winding volume, flatness singularities |
| State and control limits | Bend radius, clearance |
| Local-path cost | Steering cost in flat space; copper length is the design cost |

In FLASK's robot examples the flat output is the configuration, where the obstacles live, and the dynamics are what flatness removes. Here the flat output is the field, where the goal lives, and the obstacles are seen only through $\boldsymbol\alpha$.

## 2. The coil system

### 2.1 Design problem

Take a filamentary wire in free space under the magnetoquasistatic approximation, with centerline $\mathbf r(s):[0,1]\to\mathbb R^3$ and current $I$. The field at a point $A$ is

$$
\mathbf B(A)=\frac{\mu_0 I}{4\pi}\int_0^1
\frac{\mathbf r'(s)\times(A-\mathbf r(s))}{\|A-\mathbf r(s)\|^3}\,ds .
$$

The inverse problem is to find $\mathbf r$ such that $\mathbf B(A)=\mathbf B_d$, subject to

- winding volume: $\mathbf r(s)\in\Omega_{\mathrm{allowed}}$,
- bend radius: $\kappa_{\mathbf r}(s)\le\kappa_{\max}$,
- terminal placement or closure, clearance, and no self-intersection,

while minimizing wire length $\int_0^1\|\mathbf r'\|\,ds$.

### 2.2 As a control system

Let $K=\mu_0/4\pi$ and define the accumulated field per unit current,

$$
\mathbf b(s)=K\int_0^s
\frac{\mathbf r'(\xi)\times(A-\mathbf r(\xi))}{\|A-\mathbf r(\xi)\|^3}\,d\xi .
$$

Then $(\mathbf r,\mathbf b)$ evolves as

$$
\mathbf r'=\mathbf u,\qquad
\mathbf b'=K\,\frac{\mathbf u\times(A-\mathbf r)}{\|A-\mathbf r\|^3},
\qquad
\mathbf x=\begin{bmatrix}\mathbf r\\ \mathbf b\end{bmatrix}\in\mathbb R^6,\quad \mathbf u\in\mathbb R^3 .
$$

This is FLASK's Problem 1 with start $\mathbf b(0)=\mathbf 0$ and goal region $\mathcal G=\{\mathbf x:\|\mathbf b-\mathbf B_d/I\|\le\epsilon\}$.

Two properties matter later:

- **The system is driftless**, $\mathbf x'=G(\mathbf x)\mathbf u$. Reparameterizing $s$ changes nothing physical, so only the shape of the curves matters. There is no meaningful duration.
- **It is underactuated**: three inputs, six states, and $\mathbf b'\cdot(A-\mathbf r)=0$ always. A wire element produces no field along the line joining it to $A$.

## 3. Flatness of the coil system

### 3.1 Derivation

Put $A$ at the origin and write $\mathbf r=R\,\mathbf n$ with $\|\mathbf n\|=1$, $R>0$. Since $\mathbf r\times\mathbf r'=R^2\,\mathbf n\times\mathbf n'$,

$$
\mathbf b'=\frac{K}{R}\,\mathbf n\times\mathbf n'. \tag{3.1}
$$

**Direction.** From (3.1), $\mathbf b'\cdot\mathbf n=0$ and $\mathbf b'\cdot\mathbf n'=0$. Differentiating the first and using the second gives $\mathbf b''\cdot\mathbf n=0$. So $\mathbf n$ is orthogonal to both $\mathbf b'$ and $\mathbf b''$. Explicitly,

$$
\mathbf b'\times\mathbf b''=\frac{K^2}{R^2}\,\big(\mathbf n\cdot(\mathbf n'\times\mathbf n'')\big)\,\mathbf n, \tag{3.2}
$$

so

$$
\mathbf n=\varepsilon\,\frac{\mathbf b'\times\mathbf b''}{\|\mathbf b'\times\mathbf b''\|},
\qquad \varepsilon=\operatorname{sign}\big(\mathbf n\cdot(\mathbf n'\times\mathbf n'')\big)\in\{+1,-1\}.
$$

**Distance.** The right-hand side above is $\varepsilon$ times the Frenet binormal $\mathbf B_{\mathbf b}$ of the curve $\mathbf b(s)$. Applying the Frenet equations to $\mathbf n=\varepsilon\mathbf B_{\mathbf b}$ gives $\mathbf n\times\mathbf n'=\tau_{\mathbf b}\,\mathbf b'$, where $\tau_{\mathbf b}$ is the torsion of the accumulated-field curve. Substituting into (3.1),

$$
R=K\,\tau_{\mathbf b},\qquad
\tau_{\mathbf b}=\frac{\mathbf b'\cdot(\mathbf b''\times\mathbf b''')}{\|\mathbf b'\times\mathbf b''\|^2}. \tag{3.3}
$$

**Flatness map.** Combining the two,

$$
\boxed{\;\mathbf r=A+\varepsilon\,K\,\tau_{\mathbf b}\,\mathbf B_{\mathbf b}
=A+\varepsilon\,K\,
\frac{\mathbf b'\cdot(\mathbf b''\times\mathbf b''')}{\|\mathbf b'\times\mathbf b''\|^{3}}\;
\mathbf b'\times\mathbf b''\;} \tag{3.4}
$$

and $\mathbf u=\mathbf r'$ follows by differentiating once. In FLASK's notation:

$$
\mathbf y=\mathbf b,\qquad
\mathbf x=\boldsymbol\alpha(\mathbf y,\mathbf y',\mathbf y'',\mathbf y''')\ (l=3),\qquad
\mathbf u=\boldsymbol\beta(\mathbf y',\ldots,\mathbf y'''')\ (m=4).
$$

The flat output has dimension 3, equal to the number of inputs, as flatness requires.

### 3.2 What the map says

- **The wire is a geometric transform of the field curve.** Torsion and binormal do not depend on parameterization, so (3.4) depends only on the shape of $\mathbf b(\cdot)$. The wire sits along the binormal of the accumulated-field curve, at a distance proportional to its torsion.
- **Admissible field curves have positive torsion.** Since $R>0$, (3.3) forces $\tau_{\mathbf b}>0$. This is a constraint in the flat space that has no counterpart in FLASK's robot examples.
- **The sign $\varepsilon$ is a two-fold symmetry.** The wires $\mathbf r$ and $2A-\mathbf r$ (point reflection through $A$) accumulate the same field. $\varepsilon$ is constant along any regular piece of the curve and selects one of the two.
- **Wire length has a closed form.** With $\sigma$ the arc length of the field curve,
  $$
  \frac{d\mathbf r}{d\sigma}=\varepsilon K\big(\tau_\sigma\,\mathbf B_{\mathbf b}-\tau^2\,\mathbf N_{\mathbf b}\big),
  \qquad
  L=K\int\sqrt{\tau_\sigma^{2}+\tau^{4}}\;d\sigma . \tag{3.5}
  $$
  The term $\tau_\sigma$ is radial motion of the wire, which costs copper and produces no field. Copper is used most efficiently where $\tau_\sigma=0$, that is, where the wire stays at constant distance from $A$.
- **Copper lower bound, proven.** Since $\|d\mathbf b\|\le K\,\|d\mathbf l\|/R^2$, any wire that stays at distance at least $R_{\min}$ from $A$ satisfies $L\ge(R_{\min}^2/K)\,\|\Delta\mathbf b\|$. Equality holds for circular arcs about $A$ at radius $R_{\min}$. This is an admissible estimate of the copper still needed to reach a field target. Checked on 2000 random wire segments (minimum ratio 1.002).

### 3.3 Singular set

The map (3.4) is defined only where $\mathbf b'\times\mathbf b''\neq\mathbf 0$. By (3.2) it fails exactly when $\mathbf n\cdot(\mathbf n'\times\mathbf n'')=0$:

| Condition | Wire geometry | Effect |
| --- | --- | --- |
| $\mathbf n'=\mathbf 0$ | Wire runs radially toward or away from $A$ | $\mathbf b'=\mathbf 0$; the segment is invisible in the flat space |
| $\mathbf n$ follows a great circle | Wire lies locally in a plane through $A$ | $\mathbf b'$ keeps a fixed direction; $R$ is not determined |
| $\tau_{\mathbf b}\to0$ or $\infty$ | Wire reaches $A$ or goes to infinity | Excluded by the winding volume anyway |

The second row is the important one. It contains every planar coil whose plane passes through $A$, including the circular loop centered on $A$. These classical designs are not degenerate cases at the edge of the chart; they are entirely outside it. They are covered instead by the planar chart of Section 7.

Crossing the singular set is where $\varepsilon$ can flip. A design that needs to cross it cannot be represented as one regular flat trajectory.

### 3.4 Proposition 1: flatness on the regular set

**Statement.** Let $\mathbf b:I\to\mathbb R^3$ be $C^4$ with $\mathbf b'\times\mathbf b''\neq\mathbf 0$ and $\tau_{\mathbf b}>0$ on $I$, and let $\varepsilon\in\{+1,-1\}$. Then the curve $\mathbf r=A+\varepsilon K\tau_{\mathbf b}\mathbf B_{\mathbf b}$ of (3.4) never meets $A$, and $(\mathbf r,\mathbf b)$ with $\mathbf u=\mathbf r'$ satisfies the coil dynamics of Section 2.2. Conversely, by Section 3.1, every solution with $\mathbf n\cdot(\mathbf n'\times\mathbf n'')\neq0$ has this form, with $\varepsilon$ the sign of that quantity. So on the regular set, solutions correspond one-to-one to pairs $(\mathbf b,\varepsilon)$.

**Proof of the new direction.** Write $\mathbf c=\mathbf b'\times\mathbf b''$, $q=\mathbf c\cdot\mathbf c$, $D=\mathbf b'''\cdot\mathbf c$, so that $\tau_{\mathbf b}=D/q$ and $\boldsymbol\rho=\mathbf r-A=\varepsilon K f\,\mathbf c$ with $f=D\,q^{-3/2}$. Three identities:

1. $\boldsymbol\rho\times\boldsymbol\rho'=K^2f^2\,\mathbf c\times\mathbf c'$, because the term in $f'$ is parallel to $\mathbf c$.
2. $\mathbf c\times\mathbf c'=(\mathbf b'\times\mathbf b'')\times(\mathbf b'\times\mathbf b''')=D\,\mathbf b'$.
3. $\|\boldsymbol\rho\|^2=K^2f^2q$.

Therefore

$$
K\,\frac{\boldsymbol\rho\times\boldsymbol\rho'}{\|\boldsymbol\rho\|^3}
=\frac{D}{|f|\,q^{3/2}}\,\mathbf b'=\operatorname{sign}(D)\,\mathbf b' ,
$$

which equals $\mathbf b'$ exactly when $\tau_{\mathbf b}>0$. $\qquad\blacksquare$

**Remark.** For $\tau_{\mathbf b}<0$ the same construction gives a wire whose field curve is $-\mathbf b$. Negative torsion is therefore not a failure of the map: it is the image of the mirrored design.

**Evidence.** The three identities expand to zero symbolically. Wires reconstructed from 10 field curves that were not derived from any wire (perturbed helices, both signs of $\varepsilon$), integrated by Biot–Savart quadrature, reproduce $\mathbf b$ to relative error $6\times10^{-16}$ (`experiments/m1_converse.py`).

### 3.5 Structure, symmetries and other outputs

Results of a search for outputs needing fewer derivatives than $\mathbf b$ (`experiments/m3_outputs.py`; details in `PROGRESS.md`, M3). Notation: $A$ at the origin, $\boldsymbol\rho=(x,y,z)$, $R=\|\boldsymbol\rho\|$.

- **Growth vector (3, 6), proven.** The Lie brackets of the three input fields are $[\mathbf g_i,\mathbf g_j]=\epsilon_{ijk}\,(\mathbf 0,\ H\mathbf e_k)$, where $H$ is the Hessian of $K/R$ and $\det H=2K^3/R^9\neq0$. The system is controllable everywhere off $A$ in a single bracket step.
- **Symmetries, proven.** Translations of $\mathbf b$; rotations about $A$ acting on $\mathbf r$ and $\mathbf b$ together; and the scaling $\mathbf r\to\lambda\mathbf r$, $\mathbf b\to\mathbf b/\lambda$.
- **Necessary condition, proven.** An output invariant under any one-parameter symmetry is not flat, since distinct trajectories then share one output. A flat output must therefore involve all three components of $\mathbf b$. This rules out the three-dimensional lift of the planar chart, $(\mathbf n,\ \mathbf c\cdot\mathbf b)$.
- **Lower bound, argued.** Among outputs that are functions of the state and whose first derivative spans a plane, as that of $\mathbf b$ does, at least three derivatives are needed. $\mathbf b$ is optimal in that class.

**A partially flat output with one derivative.** Fix an axis, here $z$, and define

$$
y_1=\frac{z^2}{R^3},\qquad
y_2=b_x+K\,\frac{yz}{R^3},\qquad
y_3=b_y-K\,\frac{xz}{R^3}. \tag{3.6}
$$

Then, as symbolic identities,

$$
y_2'=K\,\frac{y}{z}\,y_1',\qquad y_3'=-K\,\frac{x}{z}\,y_1',
$$

so the wire direction follows from the first derivative of the output and $R=\cos^2\theta/y_1$. The wire position needs one derivative of $\mathbf y$, its tangent two and its curvature three, against three, four and five for $\mathbf b$. The two field components transverse to the axis are recovered algebraically, so they can still be imposed as endpoint conditions.

The axial component is not recovered: $b_z=\int K\,(xy'-yx')/R^3\,ds$ remains a quadrature, and (3.6) is invariant under translating $b_z$, so by the necessary condition above it is not a flat output. It is singular where $y_1'=0$ and at $z=0$.

Checked against Biot–Savart: for 20 arbitrary polynomial outputs, the wire rebuilt from $\mathbf y$ and $\mathbf y'$ alone produces transverse field components matching (3.6) to $4\times10^{-7}$, with the residual being pure discretisation error.

Whether a fully flat output with fewer than three derivatives exists is not settled, but the evidence is against it. Within outputs of the form $\mathbf y=\mathbf b-\Psi(\mathbf r)$, one would need a map $\Psi$ with $\operatorname{rank}(M-D\Psi)\le1$ on an open set, where $\mathbf b'=M\boldsymbol\rho'$. Writing $M-D\Psi=\mathbf a\,\mathbf w^{\top}$, this is equivalent to

$$
H=\big[\nabla a_c\times\mathbf w\big]_c+\mathbf a\,(\nabla\times\mathbf w)^{\top},
\qquad\text{which implies}\qquad H\mathbf w=(\mathbf w\cdot\nabla\times\mathbf w)\,\mathbf a ,
$$

six second-order equations for the two functions that fix the plane field $\ker\mathbf w$. A numerical search for $\Psi$ (polynomials up to degree 7, two locations, five ball sizes) never brings $M-D\Psi$ closer to rank 1 than a second singular value of 2 to 7% of the first, and its residual shrinks with the ball radius only at the trivial rate (power 2.1 to 2.2), while the same search on two control problems with known solutions converges (power 5.0 to 5.1; singular-value ratio down to $4\times10^{-5}$). This is numerical evidence, not a proof. Outputs that are not of the form $\mathbf b-\Psi(\mathbf r)$, or that depend on derivatives of the input, were not examined. Details: `PROGRESS.md`, N8.

**The same output with $y_1$ as the path parameter.** Write $\tau=z^2/R^3$ and $P=(q,p)=(x/z,\,y/z)$. Because $y_2'=Kp\,y_1'$ and $y_3'=-Kq\,y_1'$, taking $\tau$ as the parameter gives

$$
R=\frac{1}{\tau\,(1+p^2+q^2)},\qquad
\mathbf n=\frac{(q,\,p,\,1)}{\sqrt{1+p^2+q^2}},\qquad
b_x+K\frac{yz}{R^3}=K\!\int p\,d\tau,\qquad
b_y-K\frac{xz}{R^3}=-K\!\int q\,d\tau . \tag{3.7}
$$

**The axial component is a polynomial integral too.** Since $x=qz$ and $y=pz$, $xy'-yx'=z^2(qp'-pq')$, and $z^2/R^3=\tau$, so

$$
b_z=K\!\int \tau\,(q\,p'-p\,q')\,d\tau
=K\big[\tau qp\big]-K\!\int p\,(q+2\tau q')\,d\tau , \tag{3.8}
$$

the integral taken along the wire, whichever way $\tau$ runs. This is proven (it is an identity in chart coordinates, so it holds on either side of any chart; the chart's map takes the field back to world coordinates). For piecewise-cubic $P$ it is a bilinear form $b_z=K\,Q^{\mathsf T}A\,P_v$ in the knot values and slopes of $q$ and $p$, with $A$ antisymmetric and depending on the knots only (`src/coilflat/axial.py`; agreement with quadrature to $7\times10^{-15}$ on 2000 random branches). Consequences: with $q$ fixed, $b_x$ and $b_z$ are both linear in $p$, and $b_y$ does not involve $p$ at all. The two functionals of $p$ have interior weights $1$ and $-(q+2\tau q')$, so they are independent unless $q=c_0+c_1\tau^{-1/2}$. The observation that this makes local steering a pair of linear solves is due to an outside review (`post_thrust_1.md`); its use is the subject of `PROGRESS.md`, Phase 4.

Every smooth $P(\tau)$ on $\tau>0$ is a wire on the $z>0$ side. No torsion or regularity condition remains; only the physical limits do. The planning state is $(Y,P,P',\ldots)$ with $Y=\int P\,d\tau$, a chain of integrators in the geometric variable $\tau$, so there is no free duration. The wire position needs no derivative of $P$, the tangent one, the curvature two.

Measured on the test wires of `PROGRESS.md` M2 and M4: connections to a target displaced by up to 30% of the wire scale meet the distance and bend limits 94–98% of the time (linear $P$, transverse field left free), where the field-curve space gave 0%. Requiring the transverse field of a single short connection to take a prescribed value lowers this to 16–47%. The restriction is that $\tau$ must be monotone along a connected piece of wire.

## 4. Planning in the tau gauge

This section replaces the original proposal to plan in the space of the accumulated field $\mathbf b$. That formulation is kept as a negative result in Section 5. The planning space used from here on is the parameterisation (3.7).

What exists as code at the time of writing: the maps, the edge types below, and single-segment designs (`experiments/m6_gluing.py`). A multi-edge tree planner is Phase 2 work and its results are recorded in `PROGRESS.md`.

### 4.1 State and linear dynamics

Fix an axis through $A$ (taken as $z$) and a side $\sigma=\operatorname{sign}z$. Along a piece of wire on which $\tau=z^2/R^3$ is strictly monotone, use $\tau$ as the path parameter and describe the wire by its gnomonic direction $P(\tau)=(q,p)=(x/z,\,y/z)$:

$$
\mathbf r=\frac{\sigma\,(q,\,p,\,1)}{\tau\,(1+p^2+q^2)^{3/2}} .
$$

Let $Y(\tau)=\int P\,d\tau$. The planning state of order $r$ and its pseudo-control are

$$
\boldsymbol\zeta=(Y,\,P,\,P',\ldots,P^{(r-2)})\in\mathbb R^{2r},\qquad \mathbf w=P^{(r-1)}=Y^{(r)},\qquad
\frac{d\boldsymbol\zeta}{d\tau}=\mathbf A\boldsymbol\zeta+\mathbf B\mathbf w,
$$

the chain of integrators of FLASK Section V-A with two components and $\tau$ in the role of time.

| Order $r$ | $\dim\boldsymbol\zeta$ | $P$ is | Wire |
| --- | --- | --- | --- |
| 2 | 4 | continuous | continuous, tangent kinks at nodes |
| 3 | 6 | $C^1$ | tangent-continuous, curvature jumps at nodes |
| 4 | 8 | $C^2$ | curvature-continuous |

The wire position needs no derivative of $P$, the tangent one, the curvature two. Compare 12 to 18 state dimensions and three to five derivatives in the field-curve space.

Each node also carries three accumulated scalars that are not part of the linear state: the two transverse field components, which follow from $Y$ and the position by (3.7); the axial field $\beta=\int K\,(xy'-yx')/R^3\,d\tau$; and the wire length.

The side $\sigma=-1$ uses the same formulas. It has not been exercised numerically.

### 4.2 Edge types

| Edge | Geometry | Field contribution |
| --- | --- | --- |
| tau edge | polynomial or $C^1$ spline $P(\tau)$ on a monotone $\tau$ interval | transverse: closed form (3.7), linear in $P$; axial: quadrature |
| circular arc about $A$ | radius $a$, angle $\Delta\varphi$, plane normal $\mathbf m$ | $K\,\Delta\varphi/a\;\mathbf m$, exact |
| planar arc through $A$ | planar chart, Section 7 | $K\int d\theta/R$ along the plane normal |
| radial segment | along a ray from $A$ | zero, exact |

**Junction rule.** Position and tangent are continuous; curvature may jump; field contributions add. A curvature jump is what allows a three-dimensional piece to begin at a regular state next to a planar piece (checked on one design, `PROGRESS.md` M6).

A tau edge cannot turn back across the leaves $\tau=\text{const}$. A wire that must, such as a closed coil, needs a junction to another edge.

### 4.3 The planning problem

Given a start (a point and tangent on an existing edge, or a free start), find a sequence of edges such that

- the total field equals $\mathbf B_d/I$;
- every point satisfies the distance bounds, the bend limit, the winding volume and the clearance;
- wire length is small.

The three field components are treated differently:

- **Transverse, exact by construction.** By (3.7) the two components across the axis are affine in the knot values of $P$. Any candidate can be corrected in closed form to make them exact.
- **Axial, a goal test.** $\beta$ is an integral along the wire. The planner either accepts nodes with $|\beta-\beta_d|\le\epsilon$ or closes the gap with a one-dimensional search over a free parameter of the last edge.

The axis is a free choice. Choosing it so that the least constrained component of the target is axial is sensible but untested.

### 4.4 Extending the tree

Rules drawn from the Phase 1 measurements (`PROGRESS.md` M4 to M6). Each is a measured finding on one family of test wires, not a theorem.

- **Leave the transverse field free on interior edges.** The value of $Y$ at an interior node is not a requirement. Choosing it to minimise the steering cost is a closed-form linear solve and raised the valid fraction of order-2 connections from 16–47% to 94–98%.
- **Impose the field late and spread it.** A single short edge made to carry the whole transverse field never met the bend limit. The correction is applied over many knots with a profile that vanishes smoothly at both ends.
- **Keep knots uniform in $\tau$.** Where $\tau$ stops advancing along a guide curve, $dP/d\tau$ blows up.
- **Leave a junction with its own slope.** $P'$ at the first knot is fixed by the tangent of the edge being left.
- **Choose the node to extend by straight-line distance; cost edges by wire length.** Straight-line distance ranks wire length almost perfectly (rank correlation 0.96–0.999); the steering cost does not (0.35–0.60).
- **Estimate remaining copper by the proven bound** $L\ge(R_{\min}^2/K)\,\|\Delta\mathbf b\|$ of Section 3.2. It is admissible.
- **A short segment cannot reverse its natural field.** Targets opposing the field that a segment produces by continuing the previous edge need more wire, hence more edges.

### 4.5 Validity checking

For sample values of $\tau$ on an edge:

1. Evaluate $P$, $P'$, $P''$ from the closed-form path.
2. Map to $\mathbf r$, $\mathbf r'$, $\mathbf r''$ by series arithmetic. This map is well conditioned: round-trip errors are $7\times10^{-16}$, $4\times10^{-15}$ and $9\times10^{-14}$.
3. Test distance bounds, bend radius and the winding volume.
4. Test clearance: closed-form point-to-edge distance against circular arcs and radial segments; against other tau-gauge wire, pair tests only inside the $\tau$ window of open question 5.

There is no chart condition to test. Every smooth $P(\tau)$ with $\tau>0$ is a wire.

Checks are by sampling, as in FLASK, so a violation between samples can be missed.

## 5. The field-curve formulation: a negative result

The original proposal planned directly in the space of the accumulated field: flat state $\mathbf z=(\mathbf b,\mathbf b',\ldots,\mathbf b^{(r-1)})$ with $r$ from 4 to 6 (12 to 18 dimensions), polynomial connections of degree $2r-1$ from the FLASK closed-form BVP, and the wire recovered by (3.4). The appeal was that the full field target is an endpoint condition.

It is correct as mathematics (Proposition 1) and does not work as a planning space.

- **Polynomial connections are valid only between nearly consistent states.** On random smooth test wires, two states taken from the same wire connect validly almost always over short spans. A target displaced by 1% of the wire's distance from $A$ fails most of the time, unrelated states essentially always fail, and with the bend limit included no more than 7% of connections to a displaced target pass. Sampling full flat states uniformly, as FLASK does, is therefore not viable. Details: `PROGRESS.md` M2.
- **The cause is the derivative order.** The wire position needs $\mathbf b'''$ and the curvature $\mathbf b^{(5)}$. A small mismatch in a low-order component over a short span must be absorbed by large swings in the high derivatives.
- **The map is ill conditioned for wire derivatives.** A rounding-level perturbation of the field jets moves $\mathbf r''$ by about $3\times10^{-7}$.
- **The admissible set is awkward.** A connection must keep $\tau_{\mathbf b}>0$ and stay off the singular set of Section 3.3 throughout, and the free flat space may be disconnected.
- **Planar coils through $A$ and radial leads are outside the chart**, so even a working planner here would need the edge types of Section 4.2.
- **The parameter has no meaning.** Rescaling $s$ leaves the wire unchanged, so the steering cost $\int\|\mathbf w\|^2+\rho T$ is not a design cost and the flat state carries a redundant direction.

What survives from it: Proposition 1, the length formula (3.5), the bound of Section 3.2, and the use of (3.4) to test whether a junction is regular.

## 6. Do the FLASK guarantees transfer?

FLASK proves probabilistic exhaustivity (its Theorem 1): any trajectory with $\delta$-clearance from the occupied region is approximated arbitrarily well, with probability tending to 1, by a piecewise-polynomial trajectory on the planning graph. The result transfers to the original state space when the map from flat state to state is Lipschitz, and asymptotic optimality of the base planner follows for the steering cost.

Nothing in this section is proven for the coil problem. Each item is marked as holding, failing, or open.

**The reduced system is flat.** Drop the axial field from the state: $(\mathbf r,b_x,b_y)$ with input $\mathbf r'$. The output (3.6) recovers this state from $\mathbf y$ and $\mathbf y'$ and the input from $\mathbf y''$, and any smooth $\mathbf y$ with $y_1>0$, $y_1'\neq0$ is a solution. So the transverse problem is a differentially flat system in FLASK's sense, with $l=1$ and $m=2$. The identities are proven symbolically and checked against Biot–Savart (Section 3.5).

**Assumptions of FLASK Theorem 1, for the reduced system in a general parameter.**

| Requirement | Status |
| --- | --- |
| State recovered from the flat state alone ($r>l$) | holds for $r\ge2$ |
| Linear controllable flat dynamics, unconstrained pseudo-control | holds |
| Flat-state-to-state map Lipschitz | holds on a compact region with $y_1$ and $\|y_1'\|$ bounded away from zero; fails at $y_1'=0$ |
| Fixed occupied region | holds for distance, bend and winding-volume limits and for clearance against fixed edges; fails for clearance against the wire's own earlier pieces |

On those terms exhaustivity for the transverse problem is expected to carry over. This is argued, not proven.

**What does not carry over.**

- **The tau gauge is not FLASK's setting.** Section 4 fixes the parameter to $\tau$, so a connection has a horizon determined by its endpoints and no free duration, while FLASK's theorem is stated for the minimum-time connection. The general-parameter form satisfies the assumptions but performed worse in practice (bend limit met 0–70% of the time against 94–98%). Whether exhaustivity holds in the tau gauge is open.
- **The axial field is outside the theorem.** It is an integral of the path, not a function of the flat state. It is continuous in the path, so a sequence of connections converging to a reference wire converges in axial field too, and a goal test with tolerance $\epsilon>0$ should inherit completeness. Hitting it exactly needs the one-dimensional search. Argued, not proven.
- **One chart is not everything.** A tau edge has monotone $\tau$ and lives on one side of one axis. Completeness can only be relative to designs that are finite sequences of the edge types of Section 4.2.
- **Own-wire clearance is history-dependent**, though only within a $\tau$ window (open question 5).
- **Optimality is for the wrong cost.** FLASK's result concerns the steering cost. For copper the candidate route is to carry accumulated length as a state and replan under a shrinking bound (Hauser and Zhou's state-cost construction; `PROGRESS.md` M5). No guarantee is claimed.

## 7. Planar chart

The planar case is both the first experiment and the chart that covers the main singular family of Section 3.3.

Let the wire lie in a plane through $A$, in polar coordinates $(R,\theta)$ about $A$. The field at $A$ is normal to the plane and

$$
b_z'=K\,\frac{\theta'}{R}
\quad\Longrightarrow\quad
R=K\,\frac{\theta'}{b_z'} .
$$

The reduced system has state $(R,\theta,b_z)$ and two inputs $(R',\theta')$. Its flat output is

$$
\mathbf y=(\theta,\;b_z),\qquad l=1,\quad m=2 .
$$

The admissibility condition is $\theta'\,b_z'>0$, the planar counterpart of $\tau_{\mathbf b}>0$. The only singularity is $b_z'=0$, a radial segment.

**Check against a known case.** An Archimedean spiral from $R_0$ to $R_1$ over $N$ turns gives

$$
b_z=K\,\frac{2\pi N}{R_1-R_0}\,\ln\frac{R_1}{R_0}.
$$

For $R_0=25$ mm, $R_1=70$ mm, $N=3$, $I=5$ A this is $0.216$ mT with $0.897$ m of wire.

## 8. Extensions beyond one field vector at one point

- **Several target points.** Flatness makes the field at one point a boundary condition. The field at any other point $A_j$ is still an integral along the reconstructed wire. It can be computed by quadrature on the same samples used for validity checking, but it becomes a goal test that the planner must search for, not something the BVP satisfies. Whether the multi-point system has a flat output of its own is open; with three inputs it can have only three.
- **Time-varying field vectors.** One stationary coil gives $\mathbf B(A,t)=I(t)\,\mathbf b(1)$: a fixed direction with variable magnitude. An arbitrary vector $\mathbf B(A,t)$ needs three independently driven coils, $\mathbf B(A,t)=G\,\mathbf I(t)$ with $G=[\mathbf b_1\ \mathbf b_2\ \mathbf b_3]$ full rank. Each column is one planning problem with its own target, and the conditioning of $G$ is a joint design objective.
- **Magnetic materials.** Stator iron, saturation and rotor interaction break the free-space Biot–Savart model and with it the derivation of Section 3. The flat-space planner could still propose geometries that a finite-element model then evaluates.

## 9. Baselines and related work

- **Straight-segment propagation.** Extend the wire by straight segments, each with a closed-form field contribution, and search for the field target. This is the propagation approach FLASK argues against: it needs no flatness but must find the goal by search. It is the natural baseline for measuring what the closed-form BVP buys.
- **Target-field methods** (MRI gradient coils): solve for a surface current density producing a desired field, then extract windings from it.
- **Stellarator coil optimization**: gradient-based optimization of three-dimensional curves under field-error, length, curvature and clearance terms.
- **Shape optimization of coils**: optimize spline control points using electromagnetic shape derivatives.

The last three are local, gradient-based methods on a fixed parameterization. The proposal here differs in being a global, sampling-based search in which the field target is satisfied by construction.

**Measured comparison (Phase 2).** On 120 random field targets for a segment leaving a circular loop, with the same distance and bend limits and 20 s per target: the tau-gauge tree planner of Section 4 solved 37, a tree of straight segments with exact fields solved 118, and a gradient-based optimisation of a spline wire solved all 120. No target was solved by the tau-gauge planner and missed by a baseline. On the 37 targets all three solved, the tau-gauge wire was shorter than the spline optimiser's on 23 (median length 2.10 against 2.66) and level with the segment tree's. The tau-gauge planner's failures are a limit of its representation, one side of one axis with a monotone path coordinate, not of the physics. Having two field components exact by construction gave no measurable advantage, since a three-component Gauss–Newton correction made the baselines exact as well. Details: `PROGRESS.md`, N2 and N3.

## 10. Plan

| Stage | Question |
| --- | --- |
| 1 | Planar chart: route to a scalar field target with obstacles in the plane. Confirm the pipeline end to end. |
| 2 | Verify (3.4) and (3.5) numerically by round trip: wire → field curve → reconstructed wire. |
| 3 | Three-dimensional, free space: measure how often a polynomial BVP between valid flat states stays valid ($\tau_{\mathbf b}>0$, away from the singular set). |
| 4 | Three-dimensional with a restricted winding volume and bend radius. Compare with straight-segment propagation and with gradient-based shape optimization. |
| 5 | Self-intersection, leads, closed coils. |
| 6 | Several target points; several coils. |
| 7 | Motor windings with magnetic materials and manufacturing constraints. |

Stage 3 decides whether the approach is practical. If valid connections are rare, the fallback is the planar chart plus propagation, or a search for a better-behaved flat output.

## 11. Open questions

1. ~~Is the system flat in the formal sense on the regular set?~~ Yes: Proposition 1. $\mathbf b$ is optimal within its class, and a partially flat output (3.6) needs only one derivative at the cost of one quadrature (Section 3.5). A fully flat output with fewer than three derivatives: numerical evidence against, no proof (Section 3.5).
2. ~~Can charts be glued across the singular set, so that planar loops and three-dimensional segments appear in one design?~~ Yes, by treating charts as edge types joined with continuous tangent and a curvature jump. A circular turn about $A$, a segment in the parameterisation (3.7) and a radial lead were combined to hit a full field vector, verified by Biot–Savart to $2\times10^{-10}$; 10 of 12 random targets near the segment's natural field were solved. At the junction the three-dimensional side is a regular state of the field-curve chart, as hypothesised. Targets that oppose the segment's natural field were not reached with a single segment (`PROGRESS.md`, M6).
3. ~~Can the positive-torsion condition be built into the local path, so that polynomials are valid by construction?~~ Answered by changing space: in the parameterisation (3.7) every smooth path is a valid wire. In the field-curve space the question is unresolved and no longer needed.
4. ~~Is there a steering cost that is invariant to parameterization and bounds copper length?~~ Use wire length itself as the edge cost; it is invariant and computable on closed-form connections. Proven bound: $L\ge(R_{\min}^2/K)\,\|\Delta\mathbf b\|$, tight for circular arcs about $A$. An optimality guarantee for copper is still open (`PROGRESS.md`, M5).
5. ~~Can self-intersection be handled without giving up bidirectional search and rewiring?~~ Largely, for wire planned in the parameterisation (3.7). Proven: a piece with monotone $\tau$ cannot meet itself, and since $\|\nabla\tau\|\le 2/(\sqrt3R^2)$, clearance $D$ between such pieces needs testing only inside a $\tau$ window of width $2D/(\sqrt3(R_0-D/2)^2)$. Splices therefore need rechecking only where $\tau$ ranges nearly overlap. Measured on 109 candidate designs: the windowed test agrees with the all-pairs test every time with 9 times fewer pair tests; a purely pointwise rule never accepts a bad design but rejects 8 of 34 good ones. Not exercised in a tree planner, which this work did not build (`PROGRESS.md`, M7).

**Phase 3 update on reach.** A rebuilt planner that chains branches in different charts through junctions (position and tangent continuous) and corrects the field by adjusting the controls of every edge solves 71 of the same 120 targets, against 37 for the Phase 2 planner. Most of that gain (to 60) comes from the rebuilt single-chart planner; chaining adds the rest, concentrated on targets opposing the loop's own field (11 of 36 against 2 of 36). Where all methods solve a target its wires are shorter than both baselines' (median 1.82 against 2.31 and 2.66), in a comparison that is not yet under equal requirements. The baselines still solve 118 and 120 under their own requirements. Under one common set of requirements (smooth wire, bend limit as true curvature, clearance 0.10 to itself, the loop and the lead) the counts are 120 for the gradient spline optimisation, 52 for the chained planner and 4 for the straight-segment tree, whose earlier result depended on its output being a polyline; the chained planner's wires remain shorter than the gradient method's on 42 of the 52 targets both solve. Details: `PROGRESS.md`, P0 to P3.

**Phase 3 update on closed coils and length.** A closed wire needs several charts: on a circle about A every chart's tau is monotone over at most a quarter turn (z = a cos(theta) cos(beta), tau = z^2 / a^3), so at least four pieces are required. Closed coils with a prescribed field were found by search on 34 of 40 tasks near a single turn, with 9 to 15 pieces. The step that makes this work is multiple shooting: each piece has its own start state, and junction continuity, closure and the field are conditions of one least-squares problem, with the limits as penalties that vanish inside them. Single shooting on the edge controls fails through ten junctions. The same problem with a length term shortens finished designs with all requirements kept: open designs by a median 21% (then shorter than the gradient method's wire on 50 of the 56 targets both solve), closed coils by 35%. On the circular-arc problems with the distance floor at 0.5 the shortened wires agree across seeds and lie 1.5% below the arc. None of this is a statement of optimality, and reach under equal requirements is unchanged (56 of 120 against 120). Details: `PROGRESS.md`, P4 to P7.

**Phase 4 update: steering by linear solves.** By (3.7) and (3.8), a connection from a given state over a given extent in $\tau$ with a prescribed field is found by two linear solves ($q$ from $b_y$, then $p$ from $b_x$ and $b_z$), exactly and in under a millisecond. With the far end free the result meets the limits about as often as iterative shooting; with the far end's state fixed as well it almost never does, so this is a steering step for the last stretch of a wire, not a two-point connection. Used as a finishing edge in the chained planner it raises the count under the common requirements from 54 to 95 of the 120 targets, with a median time of 0.17 s; 34 targets need a single solve from the loop junction and no search. The gradient method still solves all 120. Details: `PROGRESS.md`, Q0 to Q2.

**Phase 4 update: certified checks and the lead.** Distance, curvature and clearance can be certified over whole intervals at a cost of milliseconds: a tau-gauge piece is a cubic in $\tau$, so $P$ and its derivatives are enclosed by Bernstein coefficients and the wire formulas by interval arithmetic, with subdivision where the enclosure does not decide. On planned designs the sampled checks used so far were sound; on spline wires pushed against the curvature limit by an optimiser they missed 5 of 113. The radial lead of Sections 4 and 7 leaves the wire at a kink. Replacing the kink by a circular bend within the curvature limit adds a field at $A$ that is typically larger than the target for the chained planner's designs (their wires end heading inward) and about a sixth of it for the gradient method's. Solving wire and bend together gives certified designs on 73 and 85 of the 120 targets respectively; neither method has yet been run with the bend inside its search. Details: `PROGRESS.md`, Q4.

**Phase 5 update: joint steering.** The two-stage solve fixes $q$ before it looks at the axial field, and alternating further solves changes nothing (the current $q$ already satisfies the condition the next solve adds). The two coordinates can be solved together. Let $H$ be the smoothness matrix, and let the linear conditions on $q$ (start state, any end conditions, $b_y$) and on $p$ (start, end, $b_x$) have minimum-$H$ solutions $Q_0$, $P_0$ and null-space bases $U$, $V$ with $U^\top H U = I$, $V^\top H V = I$. Then $Q = Q_0 + U a$, $P = P_0 + V b$ costs $Q_0^\top H Q_0 + P_0^\top H P_0 + |a|^2 + |b|^2$, and the axial condition (3.8) is one quadratic equation in $w = (a, b)$:

$$ w^\top S w + \ell^\top w = \delta, \qquad S = \tfrac12 \begin{pmatrix} 0 & M \\ M^\top & 0 \end{pmatrix},\quad M = U^\top A V,\quad \ell = \begin{pmatrix} U^\top A P_0 \\ V^\top A^\top Q_0 \end{pmatrix},\quad \delta = b_z / K - Q_0^\top A P_0 . $$

The eigenvalues of $S$ are $\pm$ half the singular values of $M$ and zeros, so $S$ is indefinite whenever $M \neq 0$ and the equation has solutions for every $\delta$ (proven). Stationary points of $|w|^2$ on it are $w(\mu) = \tfrac{\mu}{2}(I - \mu S)^{-1}\ell$ with $\varphi(\mu) = \delta$, where in the eigenbasis of $S$ (eigenvalues $s_i$, $g = E^\top \ell$)

$$ \varphi(\mu) = \sum_i g_i^2\, \frac{(\mu/2)(1 - \mu s_i / 2)}{(1 - \mu s_i)^2}, \qquad \varphi'(\mu) = \sum_i \frac{g_i^2}{2 (1 - \mu s_i)^3}. $$

On the interval between $1/s_{\min}$ and $1/s_{\max}$ the matrix $I - \mu S$ is positive definite and $\varphi$ increases strictly, so the root there is unique and is the global minimiser (proven). If $\ell$ has no component on the extreme eigenvectors of one sign, $\varphi$ stays finite at that end; for $\delta$ beyond its limit $\mu$ sits at the end and the remainder is made up along an extreme eigenvector, with two minimisers of equal cost (the degenerate case). One symmetric eigendecomposition and a bracketed root search solve it in about 1.2 ms. On the fixed-end benchmark the joint solve nearly doubles the share of connections within the limits (34% against 19% at the smallest field change) and cuts peak curvature two to eight times, but most connections still fail. Details: `PROGRESS.md`, R0 and R1.

**Phase 5 update: what fixed-end steering needs.** A slow reference optimiser finds a wire within the limits for 89% to 64% of the same fixed-end connections, so the failures are not infeasible problems. Two changes that keep the structure above recover most of them. First, the smoothness measure: $\int w(\tau) |P''|^2 d\tau$ with $w = R^2 / |dX/d\tau|^3$ taken from the previous solution, which approximates the integral of the wire's curvature squared, raised further where the previous solution bends hard. Second, the chart: the same world end states and field posed in other charts. Together they certify 93% to 66% of the connections in about 30 ms, each round being one joint solve with field and end states exact. More knots, other knot placements and weights that are powers of $\tau$ do not help. In the chained planner this steering as the finishing edge raises the count under the common requirements to 113 to 116 of 120 (108 to 111 certified), 103 of them by one solve from the junction with no search. Steering edges inside the tree did not help, and steering to a point far from the start does not work as one connection. Details: `PROGRESS.md`, R2 and R3.

**Phase 5 update: the terminal set of the lead.** A bend of radius at least $1/\kappa_{\max}$ from the wire's end into the radial lead lies in a plane through $A$; its field is normal to that plane and equals $K \int d\theta / r$ along the arc ($\theta$ the angle about $A$), and the straight radial lead adds nothing. So the bend's field vanishes exactly when the wire's last tangent is radial and outward (proven). In a chart, $x = z\,(q, p, 1)$ with $z = 1/(\tau (1 + |P|^2)^{3/2})$, so $P' = 0$ gives a radial tangent, outward when $\tau$ falls along the wire (proven): ending in this set is two linear conditions on the last piece, with the end position free, and they enter the joint solve like any other. Planned this way, wire and lead are certified together on 103 of the 120 targets for the chained planner and 116 for the gradient method (which gets the same condition as a constraint on its last control points), against 73 and 85 when a bend was corrected for afterwards. Ending at a prescribed point is a different matter: 12 against 107. Details: `PROGRESS.md`, R4.

**Phase 5 update: where the planner stands.** In routing tasks (a shell with holes, a wall, fixed terminals) the gradient method with a penetration penalty and random restarts certifies 61 of 80 fixed-terminal tasks against 1 for the planner, and 18 against 5 of the free-exit tasks that anyone solves. The planner's shorter wires in free space are a property of its start: the gradient method's shortener, started from the planner's design, reaches the same length (median 1.76 against 1.70, and 2.03 from its own start). What the tau gauge gives, on the evidence so far, is a field-exact wire with linear end conditions in about a millisecond, which is a good start for optimisation in free space; it has not given a planner that competes on reach, on reaching a place, or on routing. Details: `PROGRESS.md`, R5 and R6.

### Where the note stands after Phase 2

Phase 1 changed the planning space. Planning in the space of the accumulated field $\mathbf b$ is correct as mathematics (Proposition 1) and impractical (Section 5). The parameterisation (3.7) keeps two field components exact, needs no derivative for the wire position, and makes every smooth path a valid wire.

Phase 2 built a planner in (3.7) and tested it against ordinary methods. The results, all recorded with numbers in `PROGRESS.md`:

- **The planner works but is dominated.** On 120 random field targets it solved 37; a tree of straight segments solved 118 and a gradient-based spline optimisation solved all 120 (Section 9). Where it does solve a target its wire is somewhat shorter than the spline optimiser's.
- **The limit is the representation.** One branch has a monotone $\tau$, lives on one side of one axis and starts with a fixed tangent. Giving each target its own chart did not help (28 solved; 45 by either variant).
- **The representation itself is complete and exact.** Any axis, either side, either direction of travel, and closed wires through junctions between charts all verify against Biot–Savart to $10^{-13}$ or better. Chart choice matters: a valid but badly chosen chart gave curvature 515 where a good one gave 0.85.
- **Clearance is cheap and exact** in this representation: the windowed and closed-form tests agreed with an all-pairs check on every design tested.
- **Copper optimality was not reached.** Planning under a shrinking length bound did not converge; the straight-segment tree found the known good design directly.
- **One Phase 1 headline needed qualifying.** The 94 to 98% validity of connections holds for wire with tangent kinks. For tangent-continuous wire it is 5 to 85%, depending on the wire family and the bend limit.
- **Sampled bend checks were too coarse**: one accepted design in ten exceeded the bend limit when sampled finely. The distance bounds have a sampling-free certificate at no extra cost; the bend limit does not have a cheap one.

What this note now claims, and no more: (3.6) and (3.7) are a correct, well-conditioned and partially flat description of the coil system with a clean theory. As a planner for one field vector at one point in free space it is not competitive with optimising the wire directly.

Still open:

- A proof, either way, for a fully flat output with fewer than three derivatives.
- A planner that chains branches through junctions by search. None was built; it is the one untested way the representation's reach might be extended.
- An optimality guarantee for copper length.
- Everything beyond one field vector at one point in free space.
