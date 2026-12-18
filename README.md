# Multipolar SC-Triggered Jahn–Teller Model

> **A renormalized mean-field (RISB + RPA) simulation of superconductivity-triggered B₁g Jahn–Teller distortion in a D₄h charge-transfer insulator with strong spin–orbit coupling and collinear antiferromagnetic order.**

This repository implements the self-consistent theory described in *"Multipolar superconductivity and Jahn–Teller activation in strongly correlated systems"* (Ecsenyi Szilárd, 2026). The core claim is that in a class of strongly spin–orbit-coupled, charge-transfer Mott insulators, a **B₁g lattice (Jahn–Teller) distortion is symmetry-forbidden in the antiferromagnetic normal state and is unlocked only by Cooper-pair condensation** — the causal arrow runs from superconductivity to the structural instability, not the other way around.

The code carries this mechanism through a **general, symmetry-classified pairing basis** on fixed orbital templates: a library of 66 lattice-harmonic form factors (on-site, inter-sublattice bonds and same-sublattice bonds; even and odd in $`k`$), each combined with the four $`2\times2`$ Kramers-matrix components (the singlet $`I`$ and the triplets $`x,y,z`$) of each of the **six orbital pair blocks** of the three Kramers doublets — the inter-doublet blocks Γ₆–Γ₇ₐ, Γ₆–Γ₇ᵦ, Γ₇ₐ–Γ₇ᵦ and the intra-doublet blocks Γ₆–Γ₆, Γ₇ₐ–Γ₇ₐ, Γ₇ᵦ–Γ₇ᵦ — i.e. $`6\times4\times66=1584`$ self-consistent complex gap amplitudes. The pairing problem is resolved into the eight $`(p,m_x,m_y)`$ pair-symmetry sectors ($`p`$ the parity of the form factor under $`\mathbf k\to-\mathbf k`$, $`m_x`$, $`m_y`$ the two mirrors acting on the complete pair matrices); the Cooper vertex, the Cooper metric and the sector problems treat all orbital pair blocks **jointly**, so nothing depends on how a degenerate doublet pair is split. Around this sit:

- a single-site **rotationally invariant slave-boson (RISB)** renormalisation of the $`d`$-only Kanamori lattice model, built once in the `ModelParams` constructor, that supplies the quasi-particle bands and levels, the Cooper-pair legs and the local static vertices of the embedding (spin, B₁g and on-site pair);
- an exact multi-orbital **$`d`$–$`p`$–$`d`$ cluster diagonalization** (Kanamori Hund's coupling, explicit ligand) for the inter-site exchange, from which the $`d`$-only superexchange that the RISB vertex already carries is subtracted;
- a static **RPA Cooper interaction** of twelve spin channels and the JT channel, with a classical Moriya mass in the spin channels;
- a **four-site plaquette ED** for the local irreducible JT vertex and the beyond-mean-field energy;
- a lattice coordinate $`Q`$ that is **profiled out** of the total free energy inside a local trust window and moved only once the inner $`(\Delta,\Xi,M)`$ problem at the current $`Q`$ has converged (nested update).

---

## Table of Contents

- [Physical Hypothesis](#physical-hypothesis)
- [Theoretical Framework](#theoretical-framework) — three detail pages: [Part 1 (§1–§9)](docs/theory-1-local-physics.md), [Part 2 (§10–§17)](docs/theory-2-q-vertex-kernel.md), [Part 3 (§18–§23)](docs/theory-3-free-energy-tc.md)
- [Model Architecture](#model-architecture)
- [Key Algorithms](#key-algorithms)
- [Parameters](#parameters) — constants tables: [docs/constants.md](docs/constants.md)
- [Installation & Usage](#installation--usage)
- [Output & Diagnostics](#output--diagnostics)
- [Known Limitations](#known-limitations)
- [References](#references)

---

## Physical Hypothesis

In the textbook picture, the Jahn–Teller (JT) effect and superconductivity (SC) work against each other: a JT lattice distortion lifts orbital degeneracy at the Fermi level by localizing electrons into small polarons, which competes with the coherent, delocalized electron pairs needed for Cooper pairing. This model inverts that relationship for a specific class of materials.

**The central claim:** in a D₄h, charge-transfer-insulating, strongly correlated system where spin–orbit coupling (SOC) is *not* a perturbation — it reorganizes the local Hilbert space into well-separated Kramers doublets (Γ₆, Γ₇) — a collinear antiferromagnetic (AFM) ground state stabilizes *only* dipolar (rank-1) multipolar order. Concretely:

- The Γ₆ ground-state doublet carries **no electric quadrupole moment**: a pure Γ₆ (or Γ₇) manifold has $`\langle\Gamma_6\vert Q^{(2)}_{B_{1g}}\vert \Gamma_6\rangle = 0`$ exactly, by group theory alone.
- Consequently the B₁g Jahn–Teller distortion is **symmetry-forbidden** in the AFM normal state: $`\Gamma_{JT} \not\subset \Gamma_{\mathrm{AFM}} \otimes \Gamma_{\mathrm{AFM}}`$. Here $`\Gamma_{\mathrm{AFM}}`$ is the ground-state multiplet ($`\Gamma_6`$) classified in $`\bar D_{4h}`$, the group of the single-ion Hamiltonian; at the level of the lattice, the closure of the dynamical spin–quadrupole channel $`\chi_{SQ}`$ in the normal state rests on the antitranslation $`\Theta=\mathcal T\tau_{AB}`$ together with the inversion (§2), not on the $`D_{4h}`$ labels.
- Cooper-pair condensation, provided the pairing channel is genuinely **interorbital** (Γ₆↔Γ₇, not Γ₆↔Γ₆ or Γ₇↔Γ₇), builds up a Bogoliubov coherence between the two doublets.
- Only in this paired subspace does rank-2 multipolar order become accessible: $`\Gamma_{JT} \subset \Gamma_{\mathrm{pair}} \otimes \Gamma_{\mathrm{pair}}`$.
- The B₁g JT distortion therefore emerges as an **induced response of the condensate**, not as a primary instability — superconductivity comes first, the lattice distortion follows.

The three-fold splitting of the $`t_{2g}`$ shell under SOC actually produces **two** $`\Gamma_7`$-like doublets once the crystal field is included ($`\Gamma_7 \to \Gamma_{7a}\oplus\Gamma_{7b}`$, see §1). Both are JT-active by the same $`\Gamma_6\otimes\Gamma_7\supset B_{1g}`$ selection rule (§2). $`\Gamma_{7a}`$ — identified in `_get_G6_G7a_G7b` as the doublet with the larger direct $`\langle\Gamma_6\vert B_{1g,\mathrm{op}}\vert \Gamma_7\rangle`$ matrix element (§1; an `RMFT-WARN` line reports when the $`\vert\mu_z\vert`$ criterion disagrees) — is generically the dominant sector. The code treats both cross-doublet sectors self-consistently and on equal footing: every harmonic of the basis carries amplitudes in the Γ₆–Γ₇ₐ and Γ₆–Γ₇ᵦ blocks (four Kramers components each), alongside the Γ₇ₐ–Γ₇ᵦ block and the three intra-doublet blocks, and the Γ₆–Γ₇ₐ and Γ₆–Γ₇ᵦ particle–hole B₁g transition densities each feed their own B₁g Weiss field back into the Hamiltonian. All blocks enter the 24×24 BdG Hamiltonian, the Cooper vertex, the condensation energy and the gap equation identically in structure; they differ only in the RISB quasi-particle weights, levels and exchange each doublet carries.

### Material class and the three viability conditions

The theory targets systems with:

- D₄h point-group symmetry **and** a global inversion center (square-lattice materials: cuprates, pnictides, selected layered transition-metal oxides). The D₄h label refers to the lattice and to the single-ion crystal field; the AFM-ordered state itself has the magnetic point group 4/mm′m′ (for $`M\parallel z`$), reduced to m′m′m by a static B₁g field, and the AFM order alone does not lower D₄h to D₂h (§3). Inversion symmetry is what allows the Cooper pair to have a well-defined parity; if it is broken locally, Rashba/Dresselhaus terms mix singlet and triplet and the clean tensor-product selection rule below no longer applies unambiguously.
- Strong electron correlation with a charge-transfer (ZSA-type) insulating parent state.
- Strong SOC that reorganizes the $`t_{2g}`$ manifold into $`\Gamma_6 \oplus \Gamma_{7a} \oplus \Gamma_{7b}`$ Kramers doublets (typical of 4d/5d transition-metal ions, though the framework is agnostic to the microscopic origin of the SOC scale).
- Superexchange-stabilized collinear AFM order in the parent compound, including a finite intra-atomic Hund's coupling in the virtual $`d^2`$ superexchange intermediate state (§4). The Néel axis is **not an input**: `Renormalisation` takes the spin axis with the largest Stoner number of $`(J+I)\chi_{\mathrm{frozen}}`$ at $`(\pi,\pi)`$ (`'z'` by convention when the three agree within `_NEEL_AXIS_TIE_RTOL`; for an in-plane moment `'x'`, unless a static B₁g strain makes `'y'` lead). The paper's symmetry theorems are derived for `'z'`; at the current `__main__` parameters the model picks `'x'` (see [Known Limitations](#known-limitations)).
- Finite hole doping ($`\delta`$ > 0), which restores the itinerancy needed for coherent Cooper pairing.

Three conditions must hold simultaneously for the mechanism to operate:

1. **Charge-transfer insulating character** — the ZSA charge-transfer gap and the on-site interaction (primary inputs, §4) are large enough that genuine Mott physics is in play.
2. **Non-Mott-localized coherence** — the Cooper pairs must actually be mobile; this requires $`\delta`$ > 0 so that the RISB quasi-particle weights $`z`$ (their mean `g_t`) do not collapse. A gapped state with `g_t` < `_G_T_COHERENCE_MIN` or a nodal coherence length $`\xi/a`$ < 1 is flagged `mott_suspect` and its gap is zeroed.
3. **Moderate AFM order** — AFM correlations must be present (they are what forbids the JT channel in the normal state) but not so strong that spin fluctuations kill superconductivity outright. Stoner criterion: the largest real eigenvalue of $`(J_q+I_q)\,\chi^0`$ over the twelve spin channels of the RPA (nine intra-doublet pseudospin channels $`\tau_a\otimes P_{\Gamma_c}`$ and three inter-doublet spin components, §14) stays below 1. The SC-state closure treats a Stoner factor $`\ge1`$ as unstable (`_RPA_STONER_LIMIT`); the normal-state pairing kernel rescales $`\chi^0`$ globally to a Stoner factor of at most `_RPA_STONER_CAP` = 0.99 and flags this as `regularised`.

### Why the pairing must be interorbital, and why turning on Δ alone is not enough

A tempting but incorrect picture is that the condensate simply mixes $`\vert \Gamma_6\rangle`$ and $`\vert \Gamma_{7}\rangle`$ into a coherent superposition $`\alpha\vert \Gamma_6\rangle+\beta\vert \Gamma_{7}\rangle`$, giving a quadrupole moment linear in the mixing amplitude $`\beta\propto\Delta`$. This cannot be right: it would make $`\langle B_{1g,\mathrm{op}}\rangle`$ depend on the arbitrary global $`U(1)`$ phase of $`\Delta`$, violating gauge invariance. The correct microscopic statement is that the condensate modifies the **normal** (charge-conserving) density matrix through the Bogoliubov coherence factors: $`\langle c^{\dagger}_{6\sigma}c_{7\sigma'}\rangle`$ picks up a $`v^{*}v \sim \vert \Delta\vert ^2`$ contribution, which is explicitly gauge-invariant and appears at *quadratic*, not linear, order in $`\Delta`$.

For this to happen at all, the pairing must directly connect $`\Gamma_6`$ and a $`\Gamma_7`$ doublet — a purely intraorbital singlet (Γ₆–Γ₆ or Γ₇–Γ₇) generates no $`\Gamma_6`$–$`\Gamma_7`$ Bogoliubov mixing and leaves the JT channel closed even in the superconducting state. The code does **not** build this restriction into the basis: all six orbital pair blocks, the intra-doublet ones included, are free amplitudes of the gap equation, and the self-consistent solution decides which of them carry weight. The selection rule acts through the particle–hole transition densities below.

There is a further, more subtle point concerning the **band-pair structure** of the quadrupole. $`B_{1g,\mathrm{op}}`$ in the numerical SOC eigenbasis is **spin-conserving** in the $`S_z`$-labelled Kramers basis of the reference parameter regime ($`\Gamma_6{\uparrow}\leftrightarrow\Gamma_{7}{\uparrow}`$; it is a pure orbital operator, so it conserves the true $`S_z`$, and for $`\Delta_{\mathrm{tetra}}/\lambda_{\mathrm{SOC}}`$ < $`1/2`$ the $`S_z`$-up partner of $`\Gamma_6`$ is the $`\vert L_z\vert=1`$-dominated state), while the singlet pairing operator only connects opposite pseudospin sectors. A pure-$`\Delta`$ argument therefore does not by itself switch on a quadrupole: what enters the $`B_{1g}`$ channel is the **particle–hole transition density** between $`\Gamma_6`$ and the $`\Gamma_7`$ doublets, evaluated from the BdG state. This quantity is **not** required to vanish at $`Q=0`$: at the current `__main__` parameters, in the normal state at $`Q=0`$ and $`\Delta=0`$, its largest entry is the `d` harmonic of the Γ₆–Γ₇ₐ transition, $`\vert\Xi\vert\approx0.1`$. In the code this coherence is the complex vector `Quad67` ($`\Xi`$; $`2\times66=132`$ entries: one per harmonic for the Γ₆–Γ₇ₐ and for the Γ₆–Γ₇ᵦ transition, layout `[7a | 7b]`, §2), evaluated from the BdG eigenstates by `RMFT_Solver._trw_quadrupole` (`_compute_B1g_quadrupole`; the bond harmonics use the quasi-particle operator $`R^\dagger B_{1g}R`$, the on-site ones the bare operator). Being a particle–hole quantity it is $`U(1)`$-invariant and needs no gauge reference (the pair correlators that source the gap equation are a separate object, `_compute_pair_correlator`, §21). It is fed back into the transverse Weiss field (TRW) of the bulk BdG Hamiltonian (§9), with the σd-partner form factor on the Hamiltonian side (channels without a partner — the on-site `s` among them — contribute no transverse field), and the plaquette cluster responds to the same field; the closure of $`\Xi`$ includes the cluster term (`_xi_cluster_shift`), so the loop is genuinely self-consistent rather than a one-way "SC turns on JT."

### The JT distortion as a thermodynamic order parameter, not a dynamical mode

$`Q`$ is treated as a **macroscopic, thermodynamic order parameter** — physically the amplitude of a flat (dispersionless) optical Einstein phonon — rather than a fluctuating dynamical degree of freedom. Differentiating the free energy with respect to $`Q`$ gives the equilibrium condition and the softening criterion

```math
\lambda_{JT}^{\mathrm{norm}} = \frac{g_{JT}^{2}\,\chi_{QQ}}{K_{\mathrm{el}}} \qquad (<1\text{ stable},\ =1\text{ onset},\ >1\text{ spontaneous JT}),
```

where $`\chi_{QQ}=-g_{JT}^{-2}\,\partial^2\Omega_{\mathrm{el}}/\partial Q^2`$ is the $`g_{JT}^{2}`$-normalised electronic JT susceptibility (§13) and $`K_{\mathrm{el}}`$ the lattice stiffness seen by the static $`Q`$ (`ModelParams.K_elastic`): the bare `K_lattice` reduced by the RISB relaxation of the local B₁g response that the frozen quasi-particle bands do not produce, $`K_{\mathrm{el}}=K_{\mathrm{lattice}}-(b/\chi_{\mathrm{frozen}})^2(\chi_{\mathrm{relaxed}}-\chi_{\mathrm{frozen}})`$, with $`b`$ the projection of the mechanical vertex on the local B₁g channel. In the quadratic (Landau) approximation $`K_{\mathrm{eff}}=K_{\mathrm{el}}-g_{JT}^{2}\chi_{QQ}=K_{\mathrm{el}}\,(1-\lambda_{JT}^{\mathrm{norm}})`$: the onset $`\lambda_{JT}^{\mathrm{norm}}=1`$ is the point where $`K_{\mathrm{eff}}`$ vanishes (it is *not* $`\chi_{QQ}/K_{\mathrm{eff}}`$, which would diverge there). The bare phonon energy $`\hbar\omega_0`$ and the phonon-mediated $`g^2/K`$ keep the bare `K_lattice`.

In the SCF solver this equilibrium is not reached by iterating a damped Newton step on $`Q`$: $`Q`$ is **profiled out** as a slave variable, $`Q^*=\arg\min_Q F_{\mathrm{tot}}(Q)`$ (`QProfile`, `solve_Q_slave`, §12) with

```math
F_{\mathrm{tot}}(Q)=F_{\mathrm{can}}\big(Q;\mu(Q)\big)+\Delta F_{\mathrm{cl}}(Q)-\Delta F_{\mathrm{cl}}(0)-(Q-Q_c)\,c_1 ,
```

the canonical bulk free energy at fixed $`(M,\Delta,\Xi)`$ and frozen vertex cache, the exact beyond-mean-field plaquette energy (§19) and the vertex term $`c_1=\mathrm{Re}\,A^\dagger(\partial V/\partial Q)A`$ (the cache is built at $`Q_c`$; without $`c_1`$ the force would miss $`\partial V/\partial Q`$). It is evaluated on a small grid inside a **local trust window around the current $`Q`$** and polished by a bracketed force root. The window is deliberate: the two $`\pm Q`$ wells of the B₁g profile are $`Z_2`$ partners that differ only by a few $`\mu`$eV, and a global scan would flip between them from iteration to iteration; the local profile is branch-continuous, so the sign of $`Q`$ is selected by the seed and by the dynamics, and a first-order jump is a property of the converged branches (compared in §17 and §23), not of the profile search. The frozen-$`\Delta`$ profile is the *reduced* profile only at the fixed point of the inner problem, so the update is **nested**: $`Q`$ is relaxed toward $`Q^*`$ with its own adaptive weight only once the inner $`(\Delta,\Xi,M)`$ problem at the current $`Q`$ has converged, and it is kept out of the Anderson history of the other order parameters.

A natural question is whether the free energy contains a **linear** coupling between the lattice and the condensate. For a condensate in a **single irreducible representation** (a pure s-type or a pure d-type amplitude) the bilinear $`\Delta^{*}\Delta`$ is $`A_{1g}`$ and gives no force linear in $`Q`$. For a **mixed $`s+d`$ source**, however, the $`U(1)`$-invariant bilinear $`Q\,\mathrm{Re}(\Delta_s^{*}\Delta_d)`$ is symmetry-allowed, because $`A_{1g}\otimes B_{1g}=B_{1g}`$: different pairing channels need not share one point-group label, and their cross term transforms as $`B_{1g}`$; it is odd in the relative sign of the two components. There is therefore no general D₄h cancellation, and the code imposes none: it is left to the free energy itself, and the $`Q`$ profile finds a finite $`Q^*`$ whenever such a term is present. A finite static crystal field `Delta_B1g_static` ≠ 0 (D₂h) adds a further, explicit linear response (§3), and so does an in-plane Néel axis, where $`M_x^2-M_y^2`$ is a B₁g quantity. Consequently, SC-triggered JT is **not** necessarily a pure threshold phenomenon: where the self-consistent gap is a single-irrep state, the condensate softens the effective stiffness until the lattice snaps into a finite distortion; where it carries a mixed $`s+d`$ component, the same softening is accompanied by a linear drive that selects the sign of $`Q^*`$.

While $`Q`$ itself is a static mean field, its *coupling* to the electronic condensate is not treated as instantaneous in the pairing kernel. The JT line of the Cooper interaction is $`V_{JT,\mathrm{corr}}=V_{\mathrm{irr}}+g_{JT}^2/K`$; its phonon part $`g_{JT}^2/K`$ is multiplied by the retardation factor $`r`$ of `_phonon_retardation` — the Einstein propagator $`D(i\nu)=D(0)\,\omega_0^2/(\omega_0^2+\nu^2)`$ reduced to a static coupling at the lowest fermionic frequency with the band cut-off of the static kernel, so that $`r\,g^2/K`$ in the instantaneous kernel gives the retarded eigenvalue (the BCS cut-off $`\omega_0`$ instead of the bandwidth) — while the electronic irreducible vertex $`V_{\mathrm{irr}}`$ is not retarded. The bare phonon energy is $`\hbar\omega_0=\sqrt{c_{\mathrm{ph}}K_{\mathrm{lattice}}/M_{\mathrm{eff}}}`$ (`ModelParams.omega0`, $`c_{\mathrm{ph}}=`$ `_JT_PHONON_EV2_CONST`). $`Q`$'s own equation of motion remains a thermodynamic equilibrium condition, not a dynamical one.

### First-order character

Numerically, this transition is expected to be **first-order**, not a simple second-order spin-fluctuation instability: spin fluctuations alone are not sufficient to drive the lattice unstable, and the system tips into the $`B_{1g}`$-distorted configuration only cooperatively, together with the superconducting condensate. This is reflected in the solver's SCF-dynamics classifier (see "SCF Loop" under [Key Algorithms](#key-algorithms)), in the `__main__`'s free-energy comparison of four parallel runs — `ref`, `normal`, `SC_Q0` and `N_Q0` (normal state with $`Q`$ pinned to 0) — together with the curvature-based `JT=` classification (see [Installation & Usage](#installation--usage)), and in the thermodynamic, first-order-aware $`T_c`$ estimate of §23. A first-order transition into the SC+JT state is a nonlinear effect: the linearised gap equation (the eigenvalue $`\Lambda`$ of §21/§23) cannot see it, so $`\Lambda<1`$ alone does not exclude it.

---

## Theoretical Framework

The derivation is long and formula-heavy, so it is split over three pages (GitHub renders a single page with well over a thousand formulas unreliably). Section numbers **§N are global**: every “§N” in this README and in the pages below refers to the numbering listed here.

> **Note.** The detail pages predate parts of the current code — the RISB quasi-particle renormalisation in place of the Gutzwiller factors (§5), the 1584-amplitude fixed-orbital pair basis of six orbital pair blocks (§8, §21) and the $`(p,m_x,m_y)`$ pair sectors (§15), and the nested $`Q`$ update (§12). Where a page and this README disagree, the source code and this README are current.

- **[Part 1 — local physics, symmetry and the BdG Hamiltonian (§1–§9)](docs/theory-1-local-physics.md)**
  - §1 Local Hilbert Space: SOC + Crystal-Field Diagonalization
  - §2 Symmetry Protection of the JT Channel
  - §3 The B₁g Operator and the D₄h/D₂h Crossover
  - §4 Multi-Orbital Cluster Superexchange and the Weiss Field
  - §5 Gutzwiller Renormalization and the Mott Guard
  - §6 B₁g Jahn–Teller Distortion, Orbital-Selective Hopping, and Further-Neighbor Terms
  - §7 The Eg,2 Phonon Channel
  - §8 The Pairing Basis: a Symmetry-Classified Harmonic Library, All Three Pairing Blocks
  - §9 The 24×24 BdG Hamiltonian (Doubled Unit Cell, Full 3-Doublet, 198-Amplitude Pairing)
- **[Part 2 — observables, the Q coordinate, the RPA vertex and the pairing kernel (§10–§17)](docs/theory-2-q-vertex-kernel.md)**
  - §10 Observables via `VectorizedBdG`
  - §11 Rigidity K_eff: ∂²F/∂Q² of the Total Free Energy
  - §12 Profiling Out Q: `solve_Q_slave`
  - §13 χ_QQ from Thermodynamic Finite Differences
  - §14 Channel-Resolved RPA Vertex: [Γ₆, Γ₇ₐ, Γ₇ᵦ, JT] in One Closure (nine spin⊗doublet channels + JT = 10×10)
  - §15 FS-Resolved Pairing Kernel: Orbital-Character-Weighted, Exactly G-Covariant
  - §16 Normal-State JT Stability and the Post-Convergence Hessian Mode Classification
  - §17 SC-JT Coexistence: What the Code Actually Evaluates
- **[Part 3 — free energy, cluster ED, gap equations and Tc (§18–§23)](docs/theory-3-free-energy-tc.md)**
  - §18 Variational Free Energy and the Role of the Cluster
  - §19 Four-Site Plaquette Cluster: Beyond-Mean-Field Stiffness, Q-Energy and Exact Vertex Extraction
  - §20 Chemical Potential: Newton with Analytic ∂n/∂μ
  - §21 Gap Equations: the 198-Amplitude Fixed Point, Complex Phases, and the Irrep Kernel
  - §22 Incommensurate AFM Nesting Check and Gap-Symmetry Consistency (Diagnostics Only)
  - §23 Temperature-Dependent Tc Estimates

(The page titles are quoted as they stand. The current code has twelve spin channels plus JT in the RPA closure (13×13), 1584 gap amplitudes in six orbital pair blocks, and no incommensurate nesting scan.)

---

## Model Architecture

```
Pairing basis (module level)
    ├── _Irrep (frozen dataclass), _HARMONIC_LIBRARY, _PAIR_CHANNELS          66 form factors: (D4h irrep of φ alone, bond kind 'onsite' | 'nn_AB' | 'nnn_diag' | 'nnn_axis', parity, φ(kx,ky), scale)
    ├── _IRREP_NAMES / _IRREP_D4H / _IRREP_KIND / _IRREP_PARITY / _IRREP_FF, _PSI_D4H (D4h label of φ·B1g), _irrep_character (measured (t, mx, my) character)
    ├── _PARTNER_PAIRS, _SIGMA_D_PAIRS, _EU_PARTNER_PAIRS                       σd partners (es↔d, es3↔d3, …) and the x/y partners of the Eu harmonics
    ├── _PAIR_BRANCH_NAMES ('G6-G7a', 'G6-G7b', 'G7a-G7b', 'G6-G6', 'G7a-G7a', 'G7b-G7b'), _PAIR_BLOCK_DOUBLETS, _PAIR_COMPONENT_NAMES ('I', 'x', 'y', 'z')
    ├── _N_IRREP = 66, _N_GAP_BRANCHES = 6, _N_PAIR_COMPONENTS = 4, _N_DELTA = 6·4·66 = 1584, _N_QUAD67 = 2·66 = 132 (layout [7a | 7b]: _IDX_7A_ARR, _IDX_7B_ARR)
    │                                                                        Delta_vec index = branch·264 + component·66 + harmonic (_PAIR_BASIS_NAMES, _PAIR_BASIS_HARMONIC, _delta_branch_view)
    ├── _PAIR_KRAMERS_MATRICES, _pairing_templates_cached                      the fixed 12×12 templates T_i of every (block, component, harmonic); D_i(k) = φ_h(k) T_i Θ_AF
    ├── _PAIR_SECTORS, _SECTOR_D4H, _MIRRORS, _THETA_AF, _pair_sector_label    the eight (p, mx, my) pair-symmetry sectors and their D4h content
    └── helpers: _pairing_basis_matrix, _is_onsite / _is_nn_bond / _is_nnn_bond, _bond_irrep_scales, _trw_form_factor, _onsite_pair_channels,
                 _make_7b_eg_pair_basis (the two Γ6–Γ7b pair matrices P0, P1), _q_active_weight, _fmt_amplitude_line

Single-ion physics and superexchange cluster ED (module level)
    ├── _t2g_soc_cf_operators, _get_G6_G7a_G7b / _basis, _sk_pd_t2g          SOC + CF Hamiltonian, Kramers doublets, Slater–Koster p–d matrix elements
    ├── _multiorbital_2hole_hamiltonian, _apply_hop, _multiorbital_site_of     the 153-state d1–p–d2 two-hole cluster (ligand path t_pd, direct T_dd, U_dd, J_H, U_pp)
    ├── _kanamori_pairs, _kanamori_tensor                                      rotation-invariant Kanamori interaction (U' = U − 2J)
    └── _intra_doublet_kappa, _axis_kappa, _spin_exchange_matrix, _cross_doublet_kappas   exchange tensors and scalar Weiss κ from the 36-state d1d1 effective Hamiltonian

RISB quasi-particle renormalisation (module level)
    ├── _RisbNormalState                     normal-state RISB of an arbitrary local Hamiltonian (c = R f, H_qp = R†εR + λ); embedding solved by ED in the N = 6 sector of 12 modes (924 states)
    ├── risb_normal_state                    interaction continuation V → f·V, f: 0 → 1, at fixed filling, local point group and time reversal imposed
    ├── _RisbModulatedState                  the saddle point modulated as u0 + (u − u0) cos(q·r) (k mesh folded into cosets k + nq; q commensurate with the mesh)
    ├── _risb_linear_response                central-difference linear response of a saddle point: Jacobian, relaxation du/dh = −F_u⁺ ∂F/∂h (gauge zero modes below
    │                                        _RISB_GAUGE_RCOND cut), relaxed and frozen response, solve residual, gauge-mode count, condition number
    ├── risb_static_response                 χ_relaxed / χ_frozen of the 12 spin channels (+ the local B1g operator at q = 0) at q = 0, (π, π) or any commensurate q
    ├── _RisbNambuEmbedding, _nambu_quasiparticle, risb_pair_response   Nambu RISB linearised at the normal saddle point: on-site pair response S_relaxed / S_frozen
    ├── _vertex_directions, _risb_local_vertex   generalized directions c_i = χ_r/χ_f and the local vertex I = χ_f^{-1/2}(1 − C⁻¹)χ_f^{-1/2}, C = χ_f^{-1/2}χ_rχ_f^{-1/2}
    └── Renormalisation                      the frozen renormalisation of a ModelParams (see Key Algorithms): R, h_qp, z per doublet, g_t, pair legs A, spin_vertex (I0, Iπ),
                                             spin_vertex_q, b1g_vertex, b1g_chi, b1g_mech, onsite_pair_vertex (I_pp), stoner_neel, stoner_axes, neel_axis, vertex_ratios,
                                             qp(), onsite_pair_matrix(), scale_pair_vertex() (A V A† + I_pp), rotated(), summary()

ModelParams  (dataclass; __post_init__ = _build_model() + _set_renorm(Renormalisation(self)))
    ├── Primary inputs:  t_pd, t_prime_ratio, t_dprime_ratio, U_dd, U_risb, J_H_risb, lambda_soc, Delta_tetra, g_JT, K_lattice, g_Eg2, K_lattice_Eg2,
    │                    Delta_B1g_static, hybrid_scale, Upp_ratio_bare, J_H_ratio, Delta_CT, M_eff, kT, tol, target_doping      (all required, no defaults)
    │                    optional: V_ddpi (default 0), rho_dddelta_over_pi (default −0.25)
    ├── Derived scalars: Delta_CF, g7split (bare single-ion; the QP values are renorm.Delta_CF, renorm.g7split), t0, t_prime, t_dprime, U_pp, J_H,
    │                    J2_over_J1, J3_over_J1, Z_afm_eff, N_k, thermal_fs_nat_size, kappa_Q_max, hop_w_par, hop_w_diag
    ├── Derived arrays:  h_loc_bare, U_ord, local_sym_ops, kramers_Y, sz_op, S_ops / S_ops_inter / Tau_ops, spin_exchange_ops (12) and spin_exchange_gram,
    │                    M_ops / S_axis_op (Néel axis, set by _set_renorm), B1g_op, B1g_offdiag, Eg2_op, pair7b_basis, trw_irrep_scale (66),
    │                    hop_Wpi_x/_y, hop_Tdd_x/_y, kappa_doublets(_x/_y), kappa_cross, J_dd_bonds, k_points, k_weights, shift_table, renorm
    └── Methods:         qp_dispersion, with_static_B1g_field, _cluster_h36, _cluster_kappa_parts, _kappa_Q, _kappa_tensors_Q, exchange_tensors_rpa,
                         exchange_weiss_tensor, _moment_projection, _lattice_exchange, local_moment_vertex, _exchange_J_q, exchange_channels,
                         omega0, K_elastic, effective_hopping_anisotropic, hopping_scale, wave_function_weight

QProfile        F_tot(Q) and its Q force at frozen (M, Δ, Ξ) and vertex cache (free_energy, force, cluster_correction, mu_n)
_SolveState     mutable SCF-run state passed into compute_gap_eq_vectorized: V_irrep_ema, _ema_kick_pending, ema_gap

RMFT_Solver
    ├── Initialization: __init__ (g_JT_bare, _K_bare, Phi_irrep_k (N_k × 66), Phi_trw), _rebuild_orbital_operators (Nambu lifts: B1g_24, Eg2_24,
    │                   Tau_nambu_channels, S_inter_nambu, …), _get_vbdg, _get_chi0_norm_cache, _reset_transient_state, _shallow_clone, _clone_solver_at_T
    ├── Local H / μ:    build_local_hamiltonian_for_bdg, _find_mu_for_density, _mu_n_at (memoised μ at fixed density), _compute_orbital_densities, _trw_quadrupole
    ├── JT / Q:         _calc_dHdQ (full explicit dH/dQ, 24×24), solve_Q_slave, _vertex_Q_derivative, _vertex_force_term, _xi_cluster_shift, _eval_B1g_and_kweights_at_Q,
    │                   _diamagnetic_QQ_term
    ├── RPA / spin:     _rpa_closure (12 spin channels + JT, 13×13), _transverse_stability_grid, _cluster_M_hessian_at_zero, _moriya_gamma_tau_from_landau
    ├── Pairing kernel: _cooper_interaction_q (C(q) = U + U χ_RPA U on the full q grid), _get_fs_points, _fs_pair_orbits, _fs_pair_basis, _pair_kernel_rows,
    │                   _library_pair_vertex (whole-zone library vertex), _solve_pair_sector, _fs_signed_pair_amplitudes, _mirror_rep, _pair_symmetry,
    │                   gap_irrep_parts, compute_pairing_kernel_and_build_cache, scf_gap_diagnostics, _vertex_matrix_at_Q, _make_vertex_params, preflight_report
    ├── Free energy:    _trw_dc_energy, _compute_bdg_free_energy, _hs_energy, _variational_free_energy (F_var), _canonical_free_energy (regularised SCF functional),
    │                   compute_dF_dM_and_hessian, _dFc_reference
    ├── Cluster ED:     compute_cluster_free_energy, _build_H_cluster, _cluster_fs_projection, _cluster_trw_matrices, _cluster_F, _dF_cluster,
    │                   _bdg_b1g_per_sublattice, _embed1, _embed2, _embed_two_site_operator
    ├── SCF machinery:  _default_state, _polish_M_newton, refine_M_state, _gap_map_seed, _scf_kick, _classify_scf_dynamics, _classify_q_dynamics,
    │                   _anderson_mix, _blend_update_candidates, _relative_phase_change, _project_kick_from_hessian
    ├── Main solve:     solve_self_consistent
    ├── Post-hoc:       compute_hessian, compute_full_relaxed_stiffness, compute_full_relaxed_stiffness_of
    └── Tc / gap:       _bcs_ratio_2D, compute_Tc_linearized_normal (Tc₂), compute_Tc_thermodynamic (Tc₃)

VectorizedBdG   (batched-LAPACK wrapper bound to one RMFT_Solver)
    ├── _build_H_stack                          the (N_k, 24, 24) BdG stack from a 1584-component Delta_vec and a 132-component Quad67
    ├── compute_channel_staggered_magnetizations   BdG staggered moments of the _N_MOM = 4 static order parameters
    ├── gap_map_raw                             the frozen-vertex gap map Δ → V·A(Δ) (Arnoldi analysis of the kick)
    ├── compute_gap_eq_vectorized               the nonlinear gap map of the SCF (vertex rebuild, EMA, preconditioner, seed guiding, jump limiter)
    └── lambda_channel_decomposition            sector eigenvalues and channel content (SECTOR log lines)

Module-level drivers
    compute_and_log_hessian_diagnostics(results, solvers)   HESS-DIAG / FULL-RELAX / HESS-WARN / FREE-ENERGY report for ref / normal / SC_Q0
    _hessian_reliability, _branch_stability_state           verdicts on a converged state and on a Tc-scan branch
    _sc_gap_amplitude, _run_parallel, plot_ground_state_comparison(results, labels=None)
```

Further module-level numerical helpers: the Hermitian block solvers `_hermitian_blocks`, `_eigh_blocks`, `_eigvalsh_blocks` and `_eigh_robust` (the plaquette Hamiltonian is diagonalized block by block when the sparsity graph of its non-negligible elements splits); `_fd_grad_hessian` (the single finite-difference gradient/Hessian core of the $`M`$-, $`(M,Q,\vert\Delta\vert)`$- and full-relaxation derivatives); `_newton_step_psd`, `_stationarity_step`, `_mixed_amplitude_stability`, `_lm_damping` and `_lm_newton_step`; `_moment_gauge_projector` and `_stiffen_gauge` (the moment combinations in $`\ker J`$ are gauge coordinates and are projected out of the Hessians); `_q_fd_step`, `_bracket_and_brentq`; `_gram_factors` (rank-revealing Hermitian Gram decomposition); the Cooper-metric builders `_fixed_orbital_cooper_gram` and `_full_bz_pair_cooper_gram`; the gap-map helpers `_leading_attractive_eig`, `_coupled_blocks` and `_repulsive_preconditioner`; the condensation-energy helpers `_sector_basis_transforms`, `_sector_stiff_fraction`, `_sector_condensation_energy`, `_condensation_energy` and `_econd_consistency`; the Moriya helpers `_moriya_damp_matrix`, `_gram_sqrt`, `_moriya_K` and `_moriya_scr_closure`; the band-frame helpers `_normal_band_frames_from_bdg`, `_degenerate_links`, `_links_to_mask`, `_degenerate_band_groups`, `_kramers_frame`, `_multiplet_pair_spin_basis`, `_project_cooper_templates`, `_project_one_body_operators`, `_pair_self_coupling` and `_fs_gap_norms`; `_cooper_pair_susceptibility`, `_pair_component_balanced_selection`, `_lehmann_kernel`, `_fermi_function`, `_get_nambu_spinors`, `_build_H_AB_block`, `_phonon_retardation`, `_uniform_bz_weights_2d`, `_grid_sym_permutation`, `_check_fs_closure`, `_m2_weighted_J`, `_local_symmetrize`, `_slater_populations`, `_risb_hermitian_gauge` and the RISB matrix helpers `_risb_herm_from_vec`, `_risb_vec_from_herm`, `_risb_sqrt_delta` and `_risb_divided_difference`.

---

## Key Algorithms

### Quasi-Particle Renormalisation (`Renormalisation`)

The renormalisation is built **once**, inside the `ModelParams` constructor (`_set_renorm(Renormalisation(self))`), and is frozen for every solver built from those parameters. It is a single-site RISB solution of the $`d`$-only Kanamori lattice model (`U_risb`, `J_H_risb`) on the `_RISB_NK`² = 16² mesh at the target doping and `kT`; the embedding is solved by exact diagonalization at zero temperature, the lattice at finite `kT`. The interaction is switched on by a continuation $`V\to fV`$, $`f:0\to1`$ in `_RISB_STEPS` steps (halved on failure down to `_RISB_MIN_STEP_DIV`; an unconverged $`R,\lambda`$ is never returned). The renormalisation enters the model only at the following places:

| Quantity | Replaced by | Where |
|---|---|---|
| hopping | $`T_\delta(Q)\to R^\dagger T_\delta(Q)R`$ (NN, orbital-selective); $`t',t''\to t'\,R^\dagger R`$ | `_build_H_stack`, `_calc_dHdQ` |
| local levels | $`h_{\mathrm{qp}}=\lambda-\lambda_{\Gamma_6}`$ (correlation-renormalised $`\Delta_{CF}`$, $`\Delta_{77}`$, symmetry-allowed Γ₆–Γ₇ᵦ mixing) | `build_local_hamiltonian_for_bdg` |
| Cooper vertex | $`V\to AVA^\dagger+I_{pp}`$: pair legs $`A_{ij}=\langle T_i,R^\dagger T_jR^*\rangle/\Vert T_i\Vert^2`$ per harmonic, on-site pair vertex $`I_{pp}`$ | `compute_pairing_kernel_and_build_cache` |
| exchange | $`J(q)\to J(q)+I(q)`$, $`I`$ the 12×12 local spin vertex of the embedding | `_rpa_closure`, `_cooper_interaction_q`, Weiss field, `_exchange_J_q` |
| local B₁g | $`U_{QQ}\to U_{QQ}+I_{QQ}`$ on the local B₁g channel; $`K_{\mathrm{lattice}}\to K_{\mathrm{el}}`$ | `_rpa_closure`, `ModelParams.K_elastic` |

The local vertices come from the static linear response of the RISB saddle point (`risb_static_response`, `risb_pair_response`, both through `_risb_linear_response`): $`\chi_{\mathrm{frozen}}`$ is the bubble of the quasi-particles (the object the BdG/RPA code uses), $`\chi_{\mathrm{relaxed}}`$ the response with $`R,\lambda,\mu`$ relaxed. Along the generalized directions of the pair $`(\chi_{\mathrm{relaxed}},\chi_{\mathrm{frozen}})`$ the ratio $`c_i=\chi_{r,i}/\chi_{f,i}`$ gives the dimensionless vertex $`g_i=1-1/c_i`$ and $`I_i=g_i/\chi_{f,i}`$, so that $`\chi_f/(1-I\chi_f)=\chi_r`$ exactly; channels with $`\chi_{\mathrm{frozen}}`$ below `_VERTEX_CHI_RTOL` of its largest eigenvalue get no vertex. The spin vertex is computed at $`q=0`$ and $`q=(\pi,\pi)`$ and interpolated as $`I(q)=\tfrac12(I_0+I_\pi)+\tfrac12(I_0-I_\pi)\gamma(q)`$, $`\gamma=(\cos q_x+\cos q_y)/2`$ (`spin_vertex_q`; any other commensurate $`q`$ can be computed with `_RisbModulatedState` for checks). The on-site pair vertex $`I_{pp}`$ comes from the Nambu embedding, whose even-parity window has a margin of `_RISB_NU_MARGIN_KT`·kT. The ratios $`c_i`$ of all four vertices are stored (`vertex_ratios`) and logged in the `RENORM` summary. A relaxed on-site pair response with $`c_i\le0`$, or a field drive outside the range of the Nambu Jacobian, is a local pairing instability where the second-order pair vertex does not exist: the constructor raises `RuntimeError`. A $`c_i\le0`$ in the $`q=0`$ spin or B₁g channels, or an attractive direction of $`I_{pp}`$, is reported by a `RENORM-WARN` line.

The exchange $`J`$ is the $`d`$–$`p`$–$`d`$ cluster exchange minus the Mott–Hubbard superexchange of the $`d`$-only lattice model, which $`I`$ already carries: the $`d`$-only twin cluster (`ModelParams._clu_dd`: no ligand, the lattice NN hopping as a direct term) is taken at the RISB interaction (`U_risb`, `J_H_risb`) and subtracted from every spin channel, so that $`J+I`$ keeps the $`d`$–$`p`$–$`d`$ exchange of the cluster as its perturbative content whatever the screening of the RISB interaction. $`J`$ itself keeps the charge-transfer part of the cluster plus the screening term $`J_{dd}(U_{dd},J_H)-J_{dd}(U_{\mathrm{RISB}},J_{H,\mathrm{RISB}})`$; a `DERIVED` log line prints this decomposition at $`Q=0`$. The B₁g cross terms keep the full cluster value (the RISB has no inter-site B₁g vertex).

### SCF Loop (`solve_self_consistent`)

A fixed point over the four static moments $`M=(M_{\Gamma_6},M_{\Gamma_{7a}},M_{\Gamma_{7b}},M_{S_{\mathrm{int}}})`$ (`_MOM_NAMES`: the three intra-doublet and the inter-doublet spin along the Néel axis), the 1584 gap amplitudes `Delta_vec`, the transition densities $`\Xi=`$ `Quad67`, $`\mu`$ and the lattice coordinate $`Q`$. The signature is `solve_self_consistent(seed_complex_phase, initial_M=None, initial_Q=None, initial_Delta=None, initial_Quad67=None, initial_mu=None, Q_Eg2=0.0, force_delta_zero=False, force_Q_zero=False, max_iter=_MAX_ITER, verbose=False)`; the target doping is the `ModelParams` field `target_doping`. The `initial_*` arguments warm-start a run (the temperature scans use them; `__main__` passes none). With `force_delta_zero=True` the gap vector is held at zero — the normal state, in which $`M`$, $`\mu`$, $`Q`$ and $`\Xi`$ are still iterated and no Cooper vertex is built; with `force_Q_zero` $`Q`$ is pinned to 0. After the seeding stage (`_scf_kick`, below) the iteration starts at $`Q=`$ `_Q_SEED_THR` ($`3\times10^{-4}`$ Å, unless a larger `initial_Q` is given; $`Q=0`$ with `force_Q_zero`) and, per iteration:

1. **Transition densities.** $`\Xi`$ is re-evaluated from the current BdG eigensystem (`_trw_quadrupole`) plus the cluster closure `_xi_cluster_shift` (zero at $`Q=0`$); its change is part of the residual.
2. **Vertex parameters** (`_make_vertex_params`): the plaquette ED (`compute_cluster_free_energy`: the irreducible JT vertex $`V_{JT,\mathrm{corr}}`$, $`\Delta K_{\mathrm{cluster}}`$, $`Q_{\mathrm{fluct}}`$), the regularised canonical free energy $`F_{\mathrm{can}}`$, the vertex cap $`V_{\mathrm{cap}}`$ and the classical Moriya mass $`\Gamma_\tau`$ (`_moriya_gamma_tau_from_landau`). Then the SC-state RPA closure at $`q=(\pi,\pi)`$ (`_rpa_closure`, determinant and Stoner factor; $`q=0`$ is evaluated for the log only) and the instability indicator $`\Lambda_{\mathrm{inst}}`$, an EMA (weight `_EMA_NEW_WEIGHT`) of `lambda_lin_max` of the cached vertex, clipped to $`[0,10]`$.
3. **Gap sector** (SC branch only): `compute_gap_eq_vectorized` rebuilds the vertex cache if it is stale (see *Vertex Cache Invalidation*), applies the gap map $`\Delta\to\Delta+P\,(VA(\Delta)-\Delta)`$ with the preconditioner $`P`$ of the non-attractive modes (`_repulsive_preconditioner`: same fixed points, no divergent mixing along the stiff $`I_{pp}`$ modes), guides the gap toward the leading-sector seed when `lambda_lin_max` ≥ 1 (and re-seeds a vanishing gap only then) and caps the jump; the result is blended with the current gap by `_blend_update_candidates`.
4. **Profile out $`Q`$** (unless `force_Q_zero`): $`Q_{\mathrm{out}}=Q^*`$ from `solve_Q_slave` (§12). **Nested rule:** the step is taken only if the inner residual of the previous iteration — the maximum of the $`M`$ Newton step, the change of $`\vert\Delta_i\vert`$, the gauge-invariant phase change and the change of $`\Xi`$ — is below `tol`; otherwise $`Q`$ is **held** and the raw $`Q_{\mathrm{out}}`$ is only logged. $`Q_{\mathrm{mixed}}=Q+\alpha_Q(Q_{\mathrm{out}}-Q)`$ with the adaptive $`\alpha_Q\le`$ `_ALPHA_Q` $`=0.5`$, $`\vert Q\vert`$ hard-capped at `_Q_CAP` (0.5 Å; a `JT-WARN` flags a $`Q`$ pinned there, which most likely means that the normal state is itself B₁g-unstable for the chosen `K_lattice`). Every change of $`Q`$, and every saddle-escape kick, resets the inner residual, so the inner problem has to converge again at the new $`Q`$ before the next $`Q`$ step.
5. **Anderson on the gap moduli**: one Anderson(5) step on all 1584 moduli (scaled by $`t_0`$); the phases are kept from the blended vector. Neither $`Q`$ nor $`M`$ is in any Anderson vector.
6. **Newton step for $`M`$** (four moments): the finite-difference gradient/Hessian of $`F_{\mathrm{bulk}}(M,Q)+\Delta F_{\mathrm{cl}}(M,Q,\Delta,\Xi)-\Delta F_{\mathrm{cl}}(0,0,0,0)`$ (`compute_dF_dM_and_hessian`), Levenberg–Marquardt-damped through the softest eigenvalue (with a near-critical damping that shrinks as $`\vert\Delta\vert`$ grows), trust-region-limited by a stiffness cut $`\propto J_{\mathrm{eff}}/t_{\mathrm{eff}}`$ and a curvature factor, with per-channel step floors. $`M`$ is fixed by the stationarity of the total free energy; the BdG fixed point $`M_{\mathrm{BdG}}`$ of the staggered-moment observable only stabilises early iterations (its weight vanishes as the Newton step converges), and its leftover defect is reported, not mixed in.
7. $`\mu`$ is re-solved exactly (Newton with backtracking, Brent fallback) at the freshly mixed $`(M,Q_{\mathrm{mixed}},\Delta,\Xi)`$.
8. **Adaptive mixing rate** (every 5th iteration from iteration 5): $`\alpha_{\mathrm{base}}=\mathrm{clip}\big(\alpha_0/(1+0.5\Lambda_{\mathrm{inst}}),\ \alpha_0/6,\ \alpha_0\big)`$ with $`\alpha_0=`$ `_MIXING`; a diverging residual halves $`\alpha`$ and clears the Anderson history, stagnation clears it after two hits (and mildly boosts $`\alpha`$ while $`\Lambda_{\mathrm{inst}}`$ < 0.3), converging steps apply a mild SC+JT boost/decay; the **limit-cycle detector** (below) damps $`\alpha`$. A $`Q`$ displacement larger than `_Q_THR_REL` caps $`\alpha`$ at `_SCF_ALPHA_QMOVE_CAP`·$`\alpha_0`$. An AFM instability of the SC state (negative smallest eigenvalue of the $`M`$ Hessian or a negative transverse RPA mass at $`(\pi,\pi)`$) applies an exponential penalty to $`\alpha`$ and boosts $`\Lambda_{\mathrm{inst}}`$; near the QCP ($`\vert\det\vert`$ < `_RPA_DET_WARN`, Stoner ≥ `_RPA_STONER_WARN`, or a B₁g diagonal of $`V`$ beyond `_V_CUT`) $`\alpha`$ is capped at $`\alpha_0/(1+\Lambda)`$; a freeze counter triggers an $`\alpha`$-recovery boost. A sign flip of $`Q`$ clears the Anderson history, the $`V`$ EMA state and the $`\chi_0`$ cache. The signed-$`Q`$ zig-zag guard (`Q-CYCLE`) halves $`\alpha_Q`$ and the $`Q`$ window and damps $`\alpha`$; both recover after `_Q_CYCLE_WINDOW` calm iterations.
9. **Saddle-escape kick** (SC branch, iteration > 3, every 8th iteration, only while $`\sum_i\vert\Delta_i\vert`$ < 5·`tol`): `compute_hessian` is evaluated; a negative smallest eigenvalue triggers a step along its eigenvector, scaled by `_KICK_BASE_FRACTION`, the curvature and $`1/(1+\Lambda_{\mathrm{inst}})`$, applied only if the soft mode has a significant gap component (`frac_D` > `_KICK_MIN_DELTA_FRAC` = 0.25). $`M`$, $`Q`$ and the gap amplitudes are modified (the gap kick keeps the per-channel ratios and phases); the Anderson history and the vertex cache are cleared and the EMA is marked stale. In `pure-SC` or `SC-triggered-JT` mode, when $`M_{\Gamma_6}`$ exceeds twice a normal-state estimate (`refine_M_state` at $`Q=0`$, $`\Delta=0`$), all moments are pulled back toward it uniformly instead.

Convergence requires $`\max\big(\vert\Delta M\vert_{\mathrm{Newton}},\ \vert Q_{\mathrm{out}}-Q\vert,\ \max_i\big\vert\vert\Delta_i\vert_{\mathrm{out}}-\vert\Delta_i\vert\big\vert,\ \text{relative phase change},\ \Vert\Delta\Xi\Vert_\infty\big)`$ < `tol` (over all 1584 amplitudes, with $`\Delta_{\mathrm{out}}`$ the raw output of the gap map; the $`Q`$ term is the residual of the $`Q`$ profile; the phase term is gauge-invariant, `_relative_phase_change`), density error < 10·`tol`, at least `_MIN_ITER` iterations, no AFM instability of the SC state, no kick on the same iteration, **no held $`Q`$ step** (a held step has no $`Q`$ residual, so the iteration is never declared converged while $`Q`$ is held, except with `force_Q_zero`) and an EMA-smoothed vertex diagonal that has relaxed onto the raw one (`ema_gap` ≤ `_EMA_CONV_TOL`). An inner problem that does not converge leaves $`Q`$ where it is and the run unconverged (reported); it never moves $`Q`$ from an unrelaxed state.

After the loop (convergence or `_MAX_ITER` = 500 iterations): the final vertex and the FS gap diagnostics of the SC branch (`scf_gap_diagnostics`), the `E_COND-CHECK` line (verbose runs with a gap), the FS-resolved $`\partial\lambda/\partial Q`$ — total and per pair sector — and the gap-symmetry label (converged runs with a gap), the Mott/BEC filter of a gapped state (it zeroes $`\Delta`$ and clears `converged`), the final $`M`$ stationarity and longitudinal stability test of the total free energy and, for a converged run, the transverse RPA stability on a $`q`$ grid (`_transverse_stability_grid`); `past_qcp` is set if either fails, and `converged` is reported only for a stationary, stable state (`scf_iteration_converged` keeps the raw flag). The reported energy is the **variational** free energy: `F_bdg` $`=F_{\mathrm{var}}+\Delta F_{\mathrm{cl}}-\Delta F_{\mathrm{cl,ref}}`$, with $`F_{\mathrm{var}}=\Omega_{\mathrm{BdG}}-E_{\mathrm{cond,reg}}+E_{\mathrm{HS}}+\mu N`$ (`_variational_free_energy`; $`E_{\mathrm{HS}}=2\mathrm{Re}(\Delta^\dagger A)-A^\dagger VA`$ is the signed Hubbard–Stratonovich energy, stationary exactly on the gap equation in attractive and repulsive sectors alike). The regularised SCF functional is returned separately (`F_bdg_regularised`, `F_reg_minus_var`). The result dictionary holds the state (`M`, `Q`, `mu`, `n_kspace`, `Delta_vec`, `Quad67`, `V_JT_corr`, `target_doping`, `J_eff`, `history` with `M`, `Q`, `Delta_total`, `F_cluster`, `mixing`), the energies, the convergence and stability flags (`converged`, `scf_iteration_converged`, `past_qcp`, `mott_suspect`, `M_stationary`, `M_hessian_min`, `stoner_final`, `det_afm_final`, `ansatz_unstable`, `scf_dynamics_regime`, `kappa_reliable`), the gap summary (`Delta_s`, `Delta_d` — the A₁g and B₁g irrep parts of the gap, `gap_irrep_parts` —, `dlam_dQ_fs`, `lambda_lin_max`, `lambda_lin_max_FS`, `lambda_lin_max_all`, the coherence lengths `xi_nodal`, `xi_antinodal`, `xi_Gamma6`, `xi_Gamma7`, `valid_BdG`, `orbital_selective`) and `vertex_cache`. `K_full` is attached afterwards by `__main__`. There are **no automatic restarts**.

### Pairing Kernel (`compute_pairing_kernel_and_build_cache`)

The kernel is always built on the normal state ($`\Delta=0`$) of the current $`(M,Q,\Xi,\mu)`$:

1. **Fermi-surface sample** (`_get_fs_points`): a thermal shell (weights $`f(1-f)/kT`$ averaged over the orbit group, × $`dA/(2\pi)^2`$, renormalised to the thermal weight of the whole shell), capped at `_FS_NAT_MAX` = 2000 points and taken by whole orbits, so that the sample is closed under $`\mathbf k\to-\mathbf k`$, $`k_x\to-k_x`$, $`k_y\to-k_y`$ (and $`k_x\leftrightarrow k_y`$ when the normal-state spectrum is C₄-symmetric). It lives in the diamond $`\vert k_x\vert+\vert k_y\vert\le\pi`$, a fundamental domain of $`T_Q:\mathbf k\to\mathbf k+(\pi,\pi)`$, with the boundary at weight ½ per point. Unresolved neighbouring Kramers doublets are represented by complete multiplet frames.
2. **Cooper interaction** (`_cooper_interaction_q`): $`C(q)=U+U\chi_{\mathrm{RPA}}U`$ on the full $`q`$ grid, $`13\times13`$ (twelve spin channels with $`J(q)+I(q)`$ and the Moriya-damped $`\chi^0`$, and the JT vertex on $`q+(\pi,\pi)`$ with the retarded phonon line); the on-site part $`\tfrac12(I_0+I_\pi)`$ of the local spin vertex is removed from the first-order term because $`I_{pp}`$ replaces it in the Cooper channel; a raw Stoner factor above `_RPA_STONER_CAP` rescales $`\chi^0`$ globally (`regularised`); $`\Vert C(q)\Vert_2\le2V_{\mathrm{cap}}`$.
3. **Library vertex** (`_library_pair_vertex`): the Cooper vertex of the fixed-orbital pair library on the **whole zone**, without Fermi-surface deconvolution, $`V=G^+\,\mathcal V\,G^+`$ per pair sector (Gram $`G`$ and vertex $`\mathcal V`$ of the library functions $`D_i(k)=\varphi_h(k)T_i\Theta_{AF}`$, evaluated in real space). Then the quasi-particle legs and the on-site pair vertex: `V_irrep` $`=AVA^\dagger+I_{pp}`$ (`Renormalisation.scale_pair_vertex`), all orbital pair blocks jointly.
4. **Sector problems** (`_solve_pair_sector`, `_fs_pair_basis`): every $`(p,m_x,m_y)`$ sector is solved on the complete pair spaces of the FS rows (Pauli keeps the even pair components of a row for $`p=+1`$ and the odd ones for $`p=-1`$); the FS Gram $`S`$ gives the sector eigenvalue $`\lambda_\sigma=\lambda_{\max}(S^{1/2}VS^{1/2})`$, the leading mode and the library coverage of the leading eigen-subspace (`unresolved_weight`, `uncovered_sector`, `lambda_lin_max_all`). `lambda_lin_max` is the largest sector eigenvalue; near-degenerate sectors (≥ `_SECTOR_NEAR_FRAC` of it) seed the gap together (`frac_seed`, `frac_seed_signed`). The exact σd split of the $`(+,+,+)`$ sector into A₁g and B₁g is resolved only in a C₄-covariant normal state (Néel axis `'z'`, $`Q=0`$, no static B₁g field).
5. **Linearised gap map** $`J=VN`$ with the full-zone Cooper metric $`N`$ (`_full_bz_pair_cooper_gram`: every ordered pair of complete signed-energy multiplet subspaces at $`k`$ and $`-k`$, all orbital pair blocks jointly, the same metric as $`T_{c2}`$): its extreme eigenvalues are stored as `gap_map_spectrum` = [largest, smallest] — the largest one is $`\Lambda`$ —, and `_repulsive_preconditioner` builds the preconditioner of its non-attractive modes. Block-diagonal structure is used only where it is exact (`_coupled_blocks`, tolerance `_PAIR_BLOCK_TOL`).

### Vectorized BdG, Buffer Reuse, and the χ₀(q) Permutation Trick

`VectorizedBdG._build_H_stack` assembles the entire $`(N_k,24,24)`$ Hamiltonian stack — Nambu basis `[Part_A, Part_B, Hole_A, Hole_B]`, each in the full `[6↑, 6↓, 7ₐ↑, 7ₐ↓, 7ᵦ↑, 7ᵦ↓]` basis, no downfolding — with vectorized NumPy operations and diagonalizes it in a single `np.linalg.eigh` call, reusing a pre-allocated `out=` buffer. The gap is a fixed orbital-space tensor, independent of the normal-state eigensolver gauge: the inter-sublattice (`nn_AB`) channels enter the A–B pairing block, the on-site and same-sublattice bond channels the A–A / B–B blocks; even-in-$`k`$ channels use the antisymmetric, odd ones the symmetric full-index structure, and the odd parts enter the hole block with the opposite sign of the particle block.

The $`q`$-loop of the RPA closure never re-diagonalizes: the uniform $`k`$-grid (`endpoint=False`) is built in `ModelParams._build_model` so that for any $`q=(n_x,n_y)\cdot2\pi/N_K`$ ($`N_K=`$ `_NK` = 64) the $`k+q`$ grid is exactly a cyclic permutation of the $`k`$-grid. A precomputed `shift_table[nx, ny]` (shape `(_NK, _NK, N_k)`, `int32`) turns "shift by $`q`$" into a free index reorder,

```python
V_kQ, E_kQ = V_k_all[shift_idx], E_k_all[shift_idx]     # index reorder — no extra LAPACK call
```

reusing the *same* eigensystem for every $`q`$-point. `_get_chi0_norm_cache` memoizes the normal-state ($`\Delta=0`$) spectrum $`(E_k,V_k)`$ on the **exact** arguments $`(M,Q,\mu,k_BT,\Xi)`$ — deliberately without tolerance, because a tolerance larger than the $`Q`$ stencil step would hand a finite-difference centre point a stale spectrum.

### Vertex Cache Invalidation

`compute_gap_eq_vectorized` rebuilds the vertex cache when $`\max_c\vert\Delta M_c\vert`$ exceeds `_M_THR_REL` · $`\sqrt{\vert\det_{\mathrm{afm,sc}}\vert}`$ (a threshold that tightens toward the QCP, where the vertex is most sensitive), when $`Q`$ moves by more than the absolute threshold `_Q_THR_REL` (in Å), when the cached AFM determinant sign disagrees with the live one (a proxy for having crossed the QCP), when $`V_{JT,\mathrm{corr}}`$ has drifted by more than $`10^{-2}`$ relative, or when $`\Xi`$ has moved by more than 2 % of its largest entry (the normal state the vertex is built on moves with it). A saddle-escape kick discards the cache outright; a sign flip of $`Q`$ clears the Anderson history, the EMA state and the $`\chi_0`$ cache. The vertex itself is always built from the $`\Delta=0`$ normal state (Baym–Kadanoff-type closure, §14). The cache stores, among others, `M`, `Q`, `Quad67`, `V_JT_corr`, `det_afm_current`, the FS sample (`fs_pts`, `vF_arr`, `fs_idx`, `fs_weights`), `V_irrep`, `V_onsite`, `S_irrep`, `B_irrep`, `gap_preconditioner`, `gap_map_spectrum`, the sector data (`sector_lambda`, `sector_lambda_full`, `sector_C`, `sector_vraw`, `sector_resolved`, `sector_sd_lambda`, `leading_sector`, …), `lambda_lin_max`, `frac_seed_signed`, `pair_kernel_rpa` (`stoner_raw`, `chi0_scale`, `regularised`, `r_ph`, …) and `chi_QQ_q0` / `chi_QQ_afm`.

The diagonal of `V_irrep` for odd-parity channels passes through a sign-flip EMA (`_SolveState`): a sign change toward attraction is blended in with a weight that depends on the distance from the QCP, and the convergence test waits until the smoothed diagonal has relaxed onto the raw one.

### Limit-Cycle Detection

Independent of the adaptive-$`\alpha`$ rules, a dedicated oscillation check monitors the total $`\sum_i\vert\Delta_i\vert`$ over all 1584 amplitudes on a rolling window of `_CYCLE_WINDOW` = 20 iterations; when the relative standard deviation exceeds `_CYCLE_THRESHOLD` = 0.25, the mixing rate is cut by `_CYCLE_DAMP_FAC` = 0.45 (floored at $`\alpha_0/16`$) and the Anderson history reset. The regime is classified by the max/min ratio over the window (`limit_cycle` if < 2; otherwise `first_order_jump` or `hysteretic`) and reported as `scf_dynamics_regime`; it is a diagnostic label and a mixing-rate control, not a restart. The same classifier is applied to the history of $`\vert Q\vert`$ (`scf_dynamics_regime = 'Q-<regime>'`); the signed-$`Q`$ zig-zag guard (`Q-CYCLE`, step 8 above) is a third, independent check.

### Initial-Condition Seeding (`_scf_kick`)

`_scf_kick(seed_complex_phase, initial_M, initial_Q, initial_Delta, initial_Quad67, initial_mu, Q_Eg2, force_delta_zero, verbose)` starts from the given values or the canonical normal state (`_default_state`) and first converges $`M`$ and $`\mu`$ at fixed $`(Q,\Delta,\Xi)`$ with `refine_M_state` (BdG fixed point with Anderson acceleration at damping 0.45, at most `_MAX_ITER_FOR_REFINE_M` iterations, then the saddle-free Newton polish `_polish_M_newton` of $`F_{\mathrm{bulk}}+\Delta F_{\mathrm{cl}}`$ in all moment coordinates; `REFINE-M` and `M-POLISH` log lines). For the normal branch (`force_delta_zero`) it returns there, without a pairing kernel. Otherwise it builds the vertex parameters and the pairing kernel and analyses the frozen-vertex gap map (`_gap_map_seed`, through `VectorizedBdG.gap_map_raw`): the leading mode of the real-linearised map by Arnoldi iteration (the map is not normal; a strongly repulsive mode such as the on-site $`I_{pp}`$ channel shows up as a large negative eigenvalue and is not an instability) and the amplitude at which the gain along that mode crosses 1 (status `root`, `amplifying` or `stable`). The 1584-component seed is that mode and amplitude; without a map result it is the sector seed `frac_seed_signed` at a BCS-like amplitude for $`\Lambda\ge1`$, or `_DELTA_ABS_FLOOR` otherwise, always clipped to `_KICK_DELTA_MAX_FRAC` · $`t_{\mathrm{eff}}`$. An early `compute_hessian` at the seed either steps $`M`$ along a negative-curvature eigenvector (`_project_kick_from_hessian`, scaled by `_EARLY_KICK_BASE` plus the linear-eigenvalue excess) or shrinks $`M`$ by a Stoner-proximity heuristic (`_KICK_REDUCTION_AMP`, `_KICK_M_EXCESS_CTR`, `_KICK_JCHI_EXCESS_CTR`). `seed_complex_phase` (a dictionary `{harmonic: phase}`) sets the phase of the named harmonics in every orbital pair block and Kramers component; a `<harmonic>_Eg` key phases the Γ₆–Γ₇ᵦ components along the $`C_4`$-partner pair matrix $`P_1`$ independently. One damped pass of the gap map (damping $`\min(1,2/(1+\rho))`$ with the local gain $`\rho`$; `GAP-MAP` log line) and the re-evaluated $`\Xi`$ and $`\mu`$ complete the seed. `solve_self_consistent` sets the starting mixing rate from the returned `lambda_lin_max`: $`\alpha=\max(\alpha_{\mathrm{kick}},\ \alpha_0/(1+s_{\mathrm{kick}}\log(1+\lambda_{\mathrm{lin,max}})))`$ with $`\alpha_{\mathrm{kick}}=`$ `_KICK_MIXING_FLOOR` and $`s_{\mathrm{kick}}=`$ `_KICK_MIXING_SCALE`. The Anderson solver (`_anderson_mix`) is scale-normalized and Tikhonov-regularized (`_ANDERSON_TIKHONOV`), with a condition-number guard, a residual-acceptance test against simple mixing, a trust-region cap (`_ANDERSON_TRUST` × the simple step) and a blend weight between `_ANDERSON_W_LO` and `_ANDERSON_W_HI`.

### Thread-Safety and Clone Protocol

`__main__` runs its four SCF tasks as four independently constructed `RMFT_Solver` instances, each from a deep copy of `params`, in a thread pool (`_run_parallel`; LAPACK releases the GIL). The module does **not** pin the BLAS thread count: set `OMP_NUM_THREADS=1` (and `OPENBLAS_NUM_THREADS`, `MKL_NUM_THREADS` as appropriate) in the environment before starting Python, or the four workers will oversubscribe the cores. The clone protocol remains available for code that changes parameters mid-run: `_shallow_clone` copies the solver and its `ModelParams` so that the clone's parameters can be mutated independently; `_clone_solver_at_T` (used by $`T_{c3}`$) sets `kT` on such a clone and resets the transient caches (`_reset_transient_state`: BdG wrapper, normal-state spectrum cache, FS sample cache, Moriya–Landau cache, cluster reference energy, memoised $`\mu`$ solves, pair-symmetry data); $`T_{c2}`$ sets `kT` temporarily on the solver itself and restores it afterwards. The renormalisation is **not** rebuilt at another temperature: both scans reuse the RISB solution of `params.kT`, and $`T_{c2}`$ logs a `RENORM-WARN` when its grid leaves ± `_RENORM_KT_RTOL` (25 %) of that temperature. A static B₁g field is added with `ModelParams.with_static_B1g_field(value)`, which carries the same frozen RISB solution into the reordered Γ basis. Each solver owns its own `VectorizedBdG` and `_H_stack` buffer.

### Finite-Difference ∂F/∂M and ∂²F/∂M²

The Newton step for $`M`$ (SCF Loop step 6) needs the free-energy gradient and curvature with respect to the four static moments. `compute_dF_dM_and_hessian` obtains them by **finite differences** of $`F_{\mathrm{bulk}}+\Delta F_{\mathrm{cl}}(M,Q,\Delta,\Xi)-\Delta F_{\mathrm{cl}}(0,0,0,0)`$ through the shared `_fd_grad_hessian` core, with $`\mu`$ refit at every probe, so that the curvature is that of the fixed-density problem. Moment combinations in the kernel of the exchange matrix enter no Hamiltonian and no energy; `_moment_gauge_projector` / `_stiffen_gauge` remove this exactly flat (gauge) direction, which would otherwise appear as a spurious saddle. The same core serves `compute_hessian` (a 6×6 Hessian in the `_N_MOM` + 2 coordinates $`(M,Q,\vert\Delta\vert)`$, $`\vert\Delta\vert`$ the total amplitude of all 1584 channels at their converged relative phases; with `probe_all_delta=True` it adds a per-channel curvature probe and the mixed $`(\mathrm{Re},\mathrm{Im})`$ Hessian of at most `_HESS_FULL_MAX_CH` = 6 dominant amplitudes with the global $`U(1)`$ mode projected out) and `compute_full_relaxed_stiffness` (§11: joint stationarity and stability of the total functional in $`(Q,M,\Delta,\Xi)`$ at fixed density, with the vertex expanded to second order in $`Q`$ and the signed exact HS energy; its Thouless test of the $`(\Delta,\Xi)`$ map checks the largest-real-part eigenvalues, the spectral radius and the reality of the leading eigenvalue).

---

## Parameters

All energies in **eV**, lengths in **Å**. Defaults below are the values set in the current `__main__` block, verified directly against the source.

### Primary Inputs (`ModelParams`)

| Parameter | Symbol | Default | Description |
|---|---|---|---|
| `t_pd` | $`t_{pd}`$ | 0.455 eV | $`p`$–$`d`$ hybridization integral; the single primary hopping input ($`t_0=t_{pd}^2/\Delta_{CT}`$ is derived) |
| `t_prime_ratio` | — | −0.169 | 2nd-neighbor (diagonal) hopping ratio; $`t'=`$ this $`\times\,t_0`$ |
| `t_dprime_ratio` | — | 0.036 | 3rd-neighbor (axial) hopping ratio; $`t''=`$ this $`\times\,t_0`$ |
| `U_dd` | $`U_{dd}`$ | 2.500 eV | Kanamori $`U`$ of the $`d`$ shell in the explicit $`d`$–$`p`$–$`d`$ two-hole exchange cluster (ligand holes explicit, with $`U_{pp}`$ and $`J_H`$) |
| `U_risb` | $`U_{\mathrm{RISB}}`$ | 2.200 eV | Kanamori $`U`$ of the $`d`$-only RISB lattice model: the screened (downfolded, e.g. static cRPA) $`d`$-shell interaction, an input of the low-energy model, not a function of `U_dd`; the $`d`$-only twin cluster subtracted from the exchange uses the same value |
| `J_H_risb` | $`J_{H,\mathrm{RISB}}`$ | 0.375 eV | Hund's $`J`$ of the $`d`$-only RISB lattice model (same origin as `U_risb`) |
| `lambda_soc` | $`\lambda_{SOC}`$ | 0.039 eV | Atomic SOC constant on the $`t_{2g}`$ shell; sets the Γ₆–Γ₇ splitting together with `Delta_tetra` |
| `Delta_tetra` | $`\Delta_{\mathrm{tetra}}`$ | −0.018 eV | Axial (tetragonal) crystal field, $`\Delta_{\mathrm{tetra}}\cdot L_z^2`$; negative = $`z`$-axis compression |
| `g_JT` | $`g_{JT}`$ | 0.270 eV/Å | B₁g electron–phonon (JT) coupling |
| `K_lattice` | $`K`$ | 5.000 eV/Å² | Bare B₁g phonon spring constant; the static $`Q`$ sees `K_elastic` (RISB-dressed), $`K_{\mathrm{eff}}`$ is computed at runtime (§11). For an SC-triggered JT it has to lie in a window: stiff enough that the normal state stays stable at $`Q=0`$ ($`K_{\mathrm{eff}}^{N}(0)>0`$) and soft enough that the condensate drives $`K_{\mathrm{eff}}^{SC}(0)<0`$; the `JT=` line of `__main__` reports which of the two holds |
| `g_Eg2` | $`g_{Eg2}`$ | 0.050 eV/Å | Eg,2-channel electron–phonon coupling (§7) |
| `K_lattice_Eg2` | $`K_{Eg2}`$ | 13.000 eV/Å² | Bare Eg,2 phonon spring constant |
| `Delta_CT` | $`\Delta_{CT}`$ | 1.850 eV | Charge-transfer gap |
| `Delta_B1g_static` | $`\Delta_{\mathrm{ip}}`$ | 0 eV | Static in-plane crystal field, $`(L_x^2-L_y^2)`$; drives the D₄h→D₂h crossover (§1, §3) and adds an explicit $`B_{1g}`$ field, so $`Q`$ acquires a linear response even for a single-irrep condensate. The `__main__` reference run keeps it at exactly 0; the `STATIC-FIELD` test re-solves $`Q`$ at $`5\times10^{-4}`$ eV (§17) |
| `hybrid_scale` | — | 5.000 | Ligand covalency: scales $`t_{pd}^2`$ in the $`d`$ content β of the Wannier orbital (`wave_function_weight`, §6) |
| `Upp_ratio_bare` | — | 0.600 | Bare (unhybridized) $`U_{pp}/U_{dd}`$ ratio entering the internally computed $`U_{pp}`$ (§4) |
| `J_H_ratio` | — | 0.15 | Kanamori Hund's coupling of the $`d`$–$`p`$–$`d`$ exchange cluster as a fraction of $`U_{dd}`$, $`J_H=r_J\,U_{dd}`$ (§4) |
| `M_eff` | — | 20.0 amu | Normal-mode reduced mass of the B₁g phonon; sets the bare phonon energy $`\hbar\omega_0=\sqrt{c_{\mathrm{ph}}K_{\mathrm{lattice}}/M_{\mathrm{eff}}}`$ (`ModelParams.omega0`, reported by `PREFLIGHT`) and with it the retardation factor of the phonon-mediated Cooper vertex (§14). For this octahedral B₁g-type distortion the metal ion sits close to a symmetry-imposed node, so the mode is usually ligand-dominated |
| `kT` | $`k_BT`$ | 0.019 eV | Temperature ($`\approx`$ 220 K); also the temperature of the RISB renormalisation |
| `tol` | — | $`10^{-4}`$ | SCF convergence threshold |
| `target_doping` | $`\delta`$ | 0.130 | Hole doping; density $`n=1-\delta`$ of the BdG model and of the RISB renormalisation |
| `V_ddpi` | $`V_{dd\pi}`$ | 0 eV (field default; not passed by `__main__`) | Optional. **Signed** direct $`d`$–$`d`$ π hopping matrix element of a straight NN bond ($`xz`$, $`xy`$ on an $`x`$-bond; $`yz`$, $`xy`$ on a $`y`$-bond). Its sign relative to the ligand-mediated path ($`-V_{pd\pi}^2/\Delta_{CT}`$) sets the interference; 0 = no direct hopping. $`Q`$-independent (the JT mode moves the ligands, not the metal ions; §6) |
| `rho_dddelta_over_pi` | $`V_{dd\delta}/V_{dd\pi}`$ | −0.25 (field default; not passed by `__main__`) | Optional. Ratio of the direct δ to the direct π hopping (Harrison's canonical value); no effect while `V_ddpi` = 0 |

There is no `M_axis` input: the Néel axis is decided by `Renormalisation` (`renorm.neel_axis`, see [Physical Hypothesis](#physical-hypothesis)). The square-lattice coordination number is the module constant `_Z = 4`; the plaquette cluster uses `_Z_EFF = 2` external neighbours. The multiplier of the transverse-Weiss-field weight of every **non-NN** bond class (NNN, 3NN) is the module constant `_TRW_FAR_SCALE` (1 = the $`(t_\delta/t)^2`$ estimate, 0 = far-bond TRW off, > 1 = stress test, §9).

### Derived Quantities (from `__post_init__`)

| Quantity | Origin | Description |
|---|---|---|
| `Delta_CF`, `g7split` | SOC+CF diagonalization | Bare single-ion Γ₇ₐ–Γ₆ gap and Γ₇ᵦ–Γ₇ₐ splitting. The quasi-particle values that the BdG uses are `renorm.Delta_CF`, `renorm.g7split` (from $`h_{\mathrm{qp}}`$) |
| `h_loc_bare`, `U_ord` | SOC+CF diagonalization | Single-ion levels in the ordered Γ basis and the basis transformation |
| `local_sym_ops`, `kramers_Y` | local point group | C₄ and $`m_x`$ (only C₂ and $`m_x`$ when a static B₁g field breaks C₄) and time reversal $`\Theta=Y K`$, imposed on the RISB $`R`$ and $`\lambda`$ |
| `sz_op`, `S_ops`, `S_ops_inter`, `Tau_ops` | doublet projection of $`S_x,S_y,S_z`$ | Exact $`S_z`$ per Kramers partner; doublet-projected spin (block-diagonal), inter-doublet spin and pseudospin $`\tau=\sigma/2`$ per doublet |
| `spin_exchange_ops`, `spin_exchange_gram` | the operators above | The twelve RPA spin channels ($`\tau_{x,y,z}`$ per doublet, inter-doublet $`S_{x,y,z}`$) and their Gram matrix |
| `M_ops`, `S_axis_op` | `_set_renorm` | The four static order-parameter operators and the doublet-projected spin along the Néel axis |
| `B1g_op`, `B1g_offdiag`, `Eg2_op` | §3, §7 | Local B₁g and Eg,2 operators in the Γ basis |
| `pair7b_basis` | `_make_7b_eg_pair_basis` | The two Γ₆–Γ₇ᵦ pair matrices: the singlet $`P_0`$ and its $`C_4`$ partner $`P_1`$ (used by the `_Eg` seed phases) |
| `kappa_doublets`, `kappa_doublets_x/_y`, `kappa_cross`, `J_dd_bonds` | cluster ED, §4 | Scalar Weiss κ per doublet along the Néel axis (mean of the $`x`$ and $`y`$ bond; NaN where the scalar κ is not defined), cross-doublet B₁g coefficients, and the removed $`d`$-only bond tensors at $`Q=0`$ (diagnostics). The $`Q`$ dependence of the exchange is a cubic spline over $`\vert Q\vert\le`$ `_KAPPA_Q_GRID_MAX` = 0.04 Å on `_KAPPA_Q_GRID_N` = 9 points of the cluster-ED difference ($`d`$–$`p`$–$`d`$ minus $`d`$-only twin; cross terms undiminished), continued beyond the grid by the local power law of the spline edge |
| `kappa_Q_max` | cluster ED | Largest $`\vert Q\vert`$ for which the 36-state $`d^1d^1`$ reference spaces of both clusters stay isolated (checked up to `_KAPPA_Q_ISO_WARN` = 0.15 Å; `RMFT-WARN` otherwise) |
| `hop_w_par`, `hop_w_diag`, `hop_Wpi_x/_y`, `hop_Tdd_x/_y` | Slater–Koster on the straight 180° TM–O–TM bond (§6) | Orbital weights of the ligand-mediated NN hopping and the 6×6 hopping operators: the π part $`W_\pi`$ (distance law $`d^{-7}`$, `_HOP_PI_DIST_EXP`, modulated by $`Q`$) and the direct $`d`$–$`d`$ part $`T_{dd}`$ ($`Q`$-independent); $`W_y=SW_xS^\dagger`$ is the exact $`C_4`$ image |
| `t0`, `t_prime`, `t_dprime` | $`t_{pd}^2/\Delta_{CT}`$ and the `*_ratio` inputs | Effective nearest/2nd/3rd-neighbor $`dd`$ hopping |
| `U_pp`, `J_H` | `Upp_ratio_bare`, `J_H_ratio` (§4) | Ligand hole–hole repulsion and absolute Hund's coupling of the exchange cluster |
| `J2_over_J1`, `J3_over_J1`, `Z_afm_eff` | $`(t'/t)^2`$, $`(t''/t)^2`$, $`Z(1-J_2/J_1-J_3/J_1)`$ | Further-neighbor exchange ratios and frustration-reduced AFM coordination (§6) |
| `trw_irrep_scale` (66) | `_bond_irrep_scales` | Bond-class weight of the transverse Weiss field of every harmonic (§9): weight of the form factor's Fourier support in each bond class (normalized to $`\sum\vert c_\delta\vert^2=1`$) times the class weights $`(0,1,J_2/J_1\,f,J_3/J_1\,f,0)`$, $`f=`$ `_TRW_FAR_SCALE`; zero for A₁g/B₁g harmonics without a σd partner and for every A₂g/B₂g harmonic |
| `thermal_fs_nat_size` | `_FS_NAT_MAX` = 2000 | Cap on the Fermi-surface sample; not temperature-scaled |
| `k_points`, `k_weights`, `N_k`, `shift_table` | $`N_k=`$ `_NK`² = 64² uniform grid | $`k`$-space infrastructure, including the cyclic shift table of the $`q`$ sums |
| `renorm` | `Renormalisation(self)` | The frozen RISB renormalisation (see [Key Algorithms](#key-algorithms)) |

The Nambu lifts of the local operators (`B1g_24`, `Eg2_24`, `Tau_nambu_channels`, `S_inter_nambu`, …) are built on the `RMFT_Solver` instance by `_rebuild_orbital_operators`; the form-factor matrix `Phi_irrep_k` ($`N_k\times66`$), the TRW form factors `Phi_trw` and the bare coupling `g_JT_bare` are set in `RMFT_Solver.__init__`.

### Module-Level Constants

The constants (grid and iteration budget, pairing basis, RISB, Newton/trust-region steps, saddle-escape, chemical potential, FS sampling, pairing kernel, RPA/QCP guards, limit-cycle and Anderson mixing, gap update, superexchange, $`T_c`$ estimation, thresholds) are listed on their own page, **[docs/constants.md](docs/constants.md)**, which may lag behind the code. The source file is the single source of truth for every value; a few that this README refers to: `_NK` = 64, `_RISB_NK` = 16, `_RISB_STEPS` = 8, `_RISB_GAUGE_RCOND` = 1e-6, `_RISB_NU_MARGIN_KT` = 1.0, `_VERTEX_CHI_RTOL` = 1e-3, `_NEEL_AXIS_TIE_RTOL` = 2e-3, `_RENORM_KT_RTOL` = 0.25, `_PAIR_BLOCK_TOL` = 1e-9, `_FS_NAT_MAX` = 2000, `_MAX_ITER` = 500, `_MIN_ITER` = 4, `_MIXING` = 0.19, `_ALPHA_Q` = 0.5, `_Q_CAP` = 0.5 Å, `_Q_WINDOW_NPTS` = 7, `_RPA_STONER_CAP` = 0.99, `_G_T_COHERENCE_MIN` = 0.10.

---

## Installation & Usage

### Requirements

```bash
pip install numpy scipy matplotlib
```

### Running

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 python Quantum_AFM-multipolar_Jahn-Teller.py
```

The module is CPU-heavy: per SCF iteration the plaquette ED diagonalizes the 1296-dimensional ($`6^4`$) cluster Hamiltonian for every $`Q`$-stencil point and susceptibility reference (block by block when it is block diagonal), the exact $`Q`$ profile (§12) repeats the cluster ED and a $`\mu`$ solve at every window, root and curvature point, and every vertex rebuild projects the whole-zone library vertex and the full-zone Cooper metric on the 1584-amplitude basis. On the production $`64\times64`$ grid (`_NK = 64`) a single SCF run is a very long computation (days), which is why no automatic restarts are performed. The four comparison runs execute concurrently.

On startup, the current `__main__` block does the following, in order:

1. **Parameter setup.** `ModelParams(...)` is constructed with the values listed in [Parameters](#parameters). `__post_init__` runs `_build_model` (SOC+CF diagonalization and the Γ₆/Γ₇ₐ/Γ₇ᵦ identification, the operators and the local symmetry group, the $`d`$–$`p`$–$`d`$ and $`d`$-only cluster EDs on the $`Q`$ grid and the exchange spline, hopping operators, $`k`$ grids) and then builds the RISB renormalisation. The `RENORM` lines report its summary ($`z`$ per doublet, Stoner factors with $`J`$ and $`J+I`$, Néel axis, QP level splittings, pair legs, on-site pair vertex, embedding sectors, the local vertex ratios); `RENORM-WARN` flags a non-converged continuation. The `INIT` and `DERIVED` lines report the inputs, $`U_{pp}`$, both Hund's couplings, $`t_0`$, the bare and QP $`\Delta_{CF}`$ and Γ₇ₐ–Γ₇ᵦ splitting (flagged if below $`2kT`$), the exchange decomposition at $`Q=0`$, the **J-chain** of the leading exchange — $`\bar\kappa_{\Gamma_6}`$ → lattice exchange $`J_q(\pi,\pi)`$ (Γ₆Γ₆, $`S_{\mathrm{int}}S_{\mathrm{int}}`$, cross) → plus the local RISB spin vertex $`I(\pi,\pi)`$ (single-site, not an exchange) → $`J_q+I`$ — and whether the QP Γ₇ᵦ level lies inside the estimated Γ₆/Γ₇ₐ bandwidth.
2. **Four-way self-consistent comparison, run in parallel.** Four `RMFT_Solver` instances are built from deep copies of `params` and run concurrently (`_run_parallel`); all four call `solve_self_consistent` with `seed_complex_phase = {'s': 0.0, 'd': 0.0}`:
   - **`ref`** — the full self-consistent solve, SC (all 1584 amplitudes) and $`Q`$ both free (the model's actual prediction); the only run with verbose logging.
   - **`normal`** — the normal state: `force_delta_zero=True`, $`Q`$ free; $`M`$, $`\mu`$, $`\Xi`$ and $`Q`$ are iterated exactly as in `ref` with $`\Delta\equiv0`$.
   - **`SC_Q0`** — SC free but $`Q`$ pinned to zero (`force_Q_zero=True`); superconductivity without the JT relaxation.
   - **`N_Q0`** — the normal state with $`Q`$ pinned to zero: the $`Q=0`$ reference whose relaxed curvature $`K_N(0)`$ enters the `JT=` classification.

   The `NORMAL-SCF` lines summarise both normal runs. If either of them is not converged or not stable, the SC comparison, the relaxed curvatures and $`T_c`$ are not evaluated (they all need $`K_N`$ and $`F_N`$): only the plot is produced. The same happens if an SC branch failed.

   This is the direct numerical test of the central hypothesis: if the theory is right, `F_bdg` should order `ref < normal` (condensation lowers the free energy) and `ref < SC_Q0` (JT relaxation lowers it further), and `Q` should relax back toward 0 in `normal` *without being forced there* (`Delta_B1g_static` = 0 in `__main__`).
3. **Post-SCF diagnostics.** The `REF-SCF` summary (converged flag, raw iteration-convergence flag, Mott-suspect, past-QCP, final AFM determinant, $`M`$, $`Q`$, $`\mu`$, `Delta_s`, `Delta_d`, the **Q-active weight** of the gap — the L1 fraction in nearest-neighbour harmonics, `_q_active_weight` — and `lambda_lin_max`); the curvature-based **`JT=`** classification from the relaxed stiffness $`K_{\mathrm{full}}(Q=0)`$ (`compute_full_relaxed_stiffness_of`) of `N_Q0` and `SC_Q0` (the stiffnesses of all four runs are evaluated in a 4-worker pool and attached as `K_full`), together with the energy gains $`\Delta F(0\to Q^*)`$ of the normal and SC $`Q`$ profiles (`QProfile.free_energy`) and a consistency flag — `N-UNSTABLE` ($`K_N(0)\le0`$), `N-Q-PROFILE-1ST` ($`K_N(0)>0`$, but the free-$`Q`$ normal branch sits at $`\vert Q_N\vert>10^{-3}`$ Å with an energy gain $`>10^{-5}`$ eV: a first-order distortion of the normal state that the curvature at $`Q=0`$ cannot see), `SC-TRIGGERED` ($`K>0`$ in the normal state, $`<0`$ in the SC state), `SOFTENED` (relative softening ≥ `_JT_SOFT_THR`), `BLOCKED`, or `INDETERMINATE` when either relaxed curvature is not well defined (the frozen curvatures are then shown, with a `JT-WARN`).
4. **`STATIC-FIELD` test** (§17): a solver with `params.with_static_B1g_field(5e-4)` re-solves $`Q`$ from $`\pm Q`$ starts at the reference state, and the verdict compares the result with the field-free $`Q^*`$ (`spontaneous`, `likely spontaneous` (window-limited), `enhanced by the static field`, `field-driven`, `inconclusive` or `no distortion`).
5. **Hessian / free-energy report** `compute_and_log_hessian_diagnostics(results, solvers=solvers)` (`HESS-DIAG`, `FULL-RELAX`, `HESS-WARN`, `FREE-ENERGY`; §16, §17), and the coherence-length summary.
6. **Three $`T_c`$ estimates** (§23): $`T_{c1}`$ (Allen–Dynes-type, $`\omega_{SF}=J_{nn}`$, only for a converged, coherent, non-Mott SC state); $`T_{c2}`$ (`compute_Tc_linearized_normal`: linearized gap equation with the sector-resolved $`\Lambda(T)`$ in the `TC-SECTOR` lines); $`T_{c3}`$ (`compute_Tc_thermodynamic`: warm-started heating scan with $`T_{\min}=10^{-4}`$ eV, $`T_{\max}=0.25`$ eV, 12 scan points and 8 bisections) with its spectral-gap record — compared with the 230 K target (`_TC_TARGET_K`).
7. **One diagnostic plot**: `plot_ground_state_comparison(results)`, saved as `ground_state_comparison.png` (see [Output & Diagnostics](#output--diagnostics)).

---

## Output & Diagnostics

All output is a structured, thread-safe log stream (`_scf_log`, tagged by stage — `INIT` / `DERIVED`, `RISB` and `RENORM` / `RENORM-WARN` (the quasi-particle renormalisation), `PREFLIGHT` (the pre-run regime and state report of `preflight_report`), `REFINE-M`, `M-POLISH`, `GAP-MAP`, `REF-SCF`, `NORMAL-SCF`, `PARALLEL`, `SCF-PROG` / `SCF-STAB` / `SCF-TRW` / `SCF-RPA` (the per-iteration blocks), `Q-SLAVE`, `Q-CYCLE`, `LIMIT-CYCLE`, `SADDLE-ESC`, `SCF` (α-recovery), `SCF-RES`, `SCF-TRANSVERSE`, `E_COND-CHECK`, `PAIR-DIAG`, `GAP-DIAG`, `SECTOR`, `RPA-KERNEL-WARN`, `MORIYA` / `MORIYA-WARN`, `BAND-WARN`, `JT-WARN`, `RMFT-WARN`, `HESS-DIAG`, `FULL-RELAX`, `HESS-WARN`, `FREE-ENERGY`, `TC-PRELIM`, `TC-SECTOR`, `TC-THERMO`, `TC-WARN`, `TC-LIN-WARN`, `PLOT`) rather than a GUI; the graphical output is the one `matplotlib` figure described below.

### Iteration Log

Each logged SCF step (verbose run) is split into up to four lines:

```
[SCF-PROG]    iter/max  conv=...  M=[...]  Q=... Å  mu=...  J_eff=... eV  F_can=... eV  Γ_τ=... meV  α=...  ...s/it
[SCF-STAB]    Q_fluct=...  F_cluster=... eV  K_cluster=...  |Δ|₂=...  Δ: top-4 amplitudes (of 1584)
[SCF-TRW]     Quad67_a: top-4 amplitudes (Γ6–Γ7a)   Quad67_b: top-4 amplitudes (Γ6–Γ7b)
[SCF-RPA]     Stoner: FM=...  SDW=...  χSQ_sc(q=π,π)=...  χSQ_sc(q=0)=...  V_JT_corr*χQQ(q): (0,0)=...  (π,π)=...  V_diag: top-4 signed diagonal of V_irrep  lead=(sector)
```

preceded by a `Q-SLAVE` line with the $`Q`$ window and its depth, whether the minimum is interior or at the window edge, the mirror difference $`F(-Q)-F(+Q)`$ relative to the window depth (`≈`: the $`\pm Q`$ branches agree to within 10 % of the window depth, a $`Z_2`$-symmetric profile whose sign of $`Q^*`$ is spontaneous; `✓`: they are split by more than the window depth, which requires a linear $`Q\,\mathrm{Re}(\Delta_{es}\Delta_d^*)`$ coupling or an asymmetry of $`\Delta`$, $`\Xi`$ or the cache), the weight of $`\Delta`$ on non-attractive modes and, when the step is held, the reason (`Q HELD: the inner (Δ, Ξ, M) problem at this Q is not converged yet …`). The `PAIR-DIAG`, `GAP-DIAG` and `SECTOR` blocks (printed by the seeding pass and at iteration 10 of the verbose run) report the size of the gap basis, $`\lambda_{\mathrm{pair}}`$, the B₁g sector eigenvalue with its spin / JT / cross decomposition, the JT-only eigenvalue, an uncovered strongest sector, the Kramers-component content of every orbital pair block, and the sector table of `lambda_channel_decomposition` (eigenvalues, channel content, library coverage). The `PREFLIGHT` report (`_make_vertex_params(..., verbose=True)`) prints the target $`T_c`$ and one regime flag per ratio ($`\hbar\omega_0/\Delta_{CF}`$, $`U_{dd}/t_0`$, $`J_{A1g}/t_0`$, the adiabaticity $`\hbar\omega_0/t_{\mathrm{eff}}`$, $`\Delta_{CF}/t_{\mathrm{eff}}`$, the Γ₇ splitting against $`2k_BT`$, $`\Delta_{B_{1g}}/\Delta_{CF}`$, $`k_BT_c^{\mathrm{target}}/t_{\mathrm{eff}}`$; QP values), the renormalisation summary and the state content (density, B₁g weight, Wannier β, the doublet content at the Fermi level); the `MORIYA` lines report the classical Moriya closure (soft-mode energies, Landau quartic coefficient, fluctuation amplitudes, Stoner factor with $`\Gamma_\tau`$).

At convergence, `SCF-RES` lines report $`\partial\lambda_\sigma/\partial Q`$ per pair sector, $`\partial\lambda/\partial Q`$(FS) with the hot-spot fraction, `lambda_lin_max` with $`\lambda`$ per D₄h label, the gap-symmetry label with the linear-vs-SCF consistency, the gap per harmonic and the unresolved weight; then the SCF-dynamics regime and the `⚠ ANSATZ UNSTABLE` flag, $`\chi_{SQ}^{SC}(\pi,\pi)`$ with its strength label and the BdG-closure defect $`\max\vert M_{\mathrm{BdG}}-M\vert`$; the Mott-suspect notice, the `AFM-UNSTABLE` verdict and the difference between the variational and the regularised energy. `SCF-TRANSVERSE` reports the smallest transverse RPA mass. `E_COND-CHECK` compares the regularised condensation energy with the signed HS energy and reports the weight of $`\Delta`$ on repulsive modes; it is a diagnostic of the reported energy only — the regularisation never sets a force: the gap map is exact (the preconditioner keeps its fixed points), the regularised $`E_{\mathrm{cond}}`$ does not depend on $`Q`$ at a fixed vertex cache, and the $`Q`$ force takes the vertex derivative from the signed HS energy.

### Free-Energy Ground-State Check

Logged by `compute_and_log_hessian_diagnostics` right after the parallel SCF tasks (it covers `ref`, `normal` and `SC_Q0`): the `HESS-DIAG` table lists, for each scenario, `F_bdg`, the smallest eigenvalue of the $`(M,Q,\vert\Delta\vert)`$ Hessian, the smallest eigenvalue of the mixed $`(\mathrm{Re},\mathrm{Im})`$ amplitude block, the largest predicted Newton step and the reliability status from `_hessian_reliability(res, hess, frozen, k_full, require_full_relax)`: accepted only if the run converged and is not past the QCP, the Hessian restricted to the free coordinates is positive with a Newton step below tolerance, the per-channel and mixed amplitude curvatures are positive when $`\Delta`$ is free, and the full-relaxation check is well defined with a positive joint $`(Q,M,\Delta,\Xi)`$ block. The coordinates a scenario holds fixed ($`Q`$ in `SC_Q0`, $`\Delta`$ in `normal`) are exempt from every curvature and gradient test. The `FULL-RELAX` lines report the frozen and relaxed stiffness per scenario; `HESS-WARN` flags a failed check. The `FREE-ENERGY` block prints $`F_{\mathrm{ref}}`$, $`F_{\mathrm{normal}}`$ and $`F_{\mathrm{SC,Q0}}`$ with $`\Delta E`$ in meV relative to `ref` and the verdict — SC+JT has the lowest free energy of the three and all stability checks passed (`✓`, with a `PARTIAL stability coverage` note when the full-relaxation check covered only part of the space), `SC+JT is NOT the lowest energy state ✗`, or `comparison NOT trustworthy` if any of the three results is unreliable.

### Ground-State Comparison Plot

`plot_ground_state_comparison(results, labels=None)` saves a **2×2** figure to `ground_state_comparison.png`: (top-left) `F_cluster` per SCF iteration for every scenario, with its converged `F_bdg` as a dotted reference line, unreliable trajectories dashed with the reason in the legend; (top-right) a bar chart of the final `F_bdg` values, titled with the lowest scenario (unreliable bars hatched in red); (bottom-left) $`M[\Gamma_6]`$ versus iteration; (bottom-right) $`\vert Q\vert`$ versus iteration, the visual check that `normal`'s $`Q`$ relaxes back toward 0 on its own while `ref` settles at a finite value. `N_Q0` is drawn as an additional trace under its own key; missing scenarios are skipped.

---

## Known Limitations

| Approximation | Impact |
|---|---|
| Single-site, static RISB | The quasi-particle renormalisation and the local vertices are those of one site: no non-local correlations (the $`d`$-wave physics of cuprate-like systems comes largely from them). The embedding is solved at zero temperature while the lattice is at `kT`; below roughly half the default `kT` the Nambu embedding of the main parameters becomes locally pair-unstable and the constructor stops. The renormalisation is frozen: the Tc scans reuse it at other temperatures ($`T_{c2}`$ warns beyond `_RENORM_KT_RTOL`) |
| RISB vertex strength vs exact diagonalization | `test_afm_vertex_ed_benchmark` (periodic 2×2 cluster of the $`d`$-only model) places the exact effective AFM vertex between $`I`$ (too strong; at the `__main__` parameters Stoner(π,π) 1.05 vs exact 0.65) and $`I`$ with the classical Moriya mass (too weak, 0.19); the relaxed local B₁g response (and $`I_{QQ}`$) overestimates the exact one (23.1 vs 9.8, the frozen response 11.6 is close). No exact benchmark exists for the pair channel |
| $`I(q)`$ from two momenta | The local spin vertex is computed at $`q=0`$ and $`(\pi,\pi)`$ and interpolated with $`\gamma(q)`$. At the `__main__` parameters the interpolation misses $`\Vert I\Vert`$ by 8–27 % at intermediate $`q`$ (and the x/y anisotropy at $`(\pi,0)`$ vs $`(0,\pi)`$), which changes the leading eigenvalue $`\Lambda`$ of the joint gap map by 2.5 % (`test_risb_vertex_q_interpolation`) |
| On-site pair vertex depends on the ν window | The even-parity window of the Nambu embedding is not fixed by the method; doubling its margin moves the weakly suppressed pair directions (e.g. $`g`$ from −4 to −6) while the strongly repulsive ones stay (`test_risb_vertex_directions` flag) |
| Local instabilities of the embedding | A $`c_i\le0`$ in the uniform spin or B₁g channels (the paramagnetic saddle point is unstable to a uniform order outside the staggered-$`M`$ ansatz) is only warned; a strongly growing $`c_i`$ of a uniform channel (e.g. a nearly free Γ₆ moment when the doublet structure is tuned) inflates the interpolated $`I(q)`$ and the pairing kernel, which is then not trustworthy |
| $`J+I`$ split of the exchange | $`J`$ is the $`d`$–$`p`$–$`d`$ cluster exchange minus the $`d`$-only twin at the RISB interaction; the split is perturbative and should be calibrated by an embedding or cluster ED of the full model |
| Superexchange cluster is a 3-site chain with independent ligand modes | `_multiorbital_2hole_hamiltonian` (§4) models the ligand as three independent per-$`L_z`$ modes rather than a single fully hybridized ligand orbital; this preserves $`J_z`$ through the SOC mixing but is itself an approximation; the intra-doublet κ is floored through `_S_EFF_FLOOR` in the spin-switch regime |
| No Pauli exclusion between plaquette sites | The four-site cluster's external bonds are closed with a mean-field Weiss embedding rather than genuine Pauli-respecting hopping to the rest of the lattice; mild overestimate of AFM correlations |
| No charge-transfer fluctuations $`\langle n_An_B\rangle`$ | Negligible when the mean-field exchange scale is large compared to the hopping |
| Phonon quasi-static | $`Q`$'s own equation of motion is a thermodynamic equilibrium condition, and zero-point lattice fluctuations are neglected. The phonon line of the Cooper vertex carries a one-point static reduction of the Einstein propagator (`_phonon_retardation`), not a full Matsubara treatment, and the mass renormalisation $`Z=1+\lambda_{ph}`$ is left out |
| No thermal/quantum fluctuation correction to the lattice stiffness | $`Q`$ is the minimizer of the mean-field total free energy (§12), so thermal fluctuations of $`Q`$ itself are not renormalized (the spin channels keep their classical Moriya mass $`\Gamma_\tau`$) |
| Hybrid functional | $`F_{\mathrm{tot}}=F_{\mathrm{bulk}}+\Delta F_{\mathrm{cl}}`$ combines a mean-field bulk with an exact plaquette; the SCF iterates the regularised functional, while branch comparisons, `F_bdg`, $`T_{c3}`$ and the full-relaxation check use the variational $`F_{\mathrm{var}}`$. The cluster's local bubble, its TRW form factors and the vertex of the gap equation are frozen at the normal state; $`\Xi=\langle\hat O\rangle`$ closes the bulk stationarity only, the cluster part enters through `_xi_cluster_shift` |
| Basis completeness is checked, not guaranteed | The 66-harmonic library covers the eight pair sectors only up to its truncation order; a sector the library does not resolve (`unresolved_weight`, `uncovered_sector`) signals a basis gap, and `lambda_lin_max_all` can exceed `lambda_lin_max` when an uncovered sector is the more unstable one |
| Linear kernel vs nonlinear outcome | The leading linear sector need not be the symmetry the nonlinear BdG selects (near-degenerate sectors are seeded together, and a mismatch is reported in the `gap_symmetry` label). No automatic re-seeding is performed; restarting from another seed is left to the user |
| Resolution mismatch between the RPA and cluster-ED layers | The RPA resolves twelve spin channels plus the JT channel; the plaquette cluster carries the Weiss fields of the moments, the exact intra-plaquette exchange, the one-site JT term and the TRW field, but hands back a single scalar irreducible JT vertex `V_JT_corr` and a single beyond-mean-field stiffness $`\Delta K_{\mathrm{cluster}}`$ |
| No spatial fluctuations; commensurate order only | Cannot describe a pseudogap, stripe order or phase separation; the BdG Hamiltonian is fixed at commensurate $`(\pi,\pi)`$ ordering and there is no incommensurate check |
| RPA static ($`\omega=0`$) | Dynamical vertex corrections beyond the phonon retardation factor are absent; the spin channels have no retardation treatment |
| Cluster mean-field reference | The cluster's mean-field scheme uses all $`Z`$ = 4 bonds of NN exchange, whereas the bulk longitudinal Weiss field uses $`Z_{\mathrm{afm,eff}}=Z(1-J_2/J_1-J_3/J_1)`$; NNN / 3NN exchange stays in the bulk |
| $`Q`$ profile is a local window search with an expensive objective | The profile is minimized only inside a trust window of half-width $`s_Q(0.006+0.5\vert Q_{\mathrm{prev}}\vert)`$ Å on `_Q_WINDOW_NPTS` = 7 points (§12): a distant, deeper basin is reached only by the dynamics, and a minimum on the window edge returns the edge value (`edge`). The sign of $`Q^*`$ is meaningful only if the $`\pm Q`$ splitting exceeds the window depth. Every probe costs a cluster ED and a $`\mu`$ solve; the Eg,2 amplitude is held at 0 |
| Nested $`Q`$ update costs iterations | $`Q`$ moves only after the inner problem has converged at the current $`Q`$, so every $`Q`$ step needs at least one fully converged inner iteration; a run whose inner problem never converges keeps $`Q`$ fixed and is reported unconverged |
| Néel axis and the paper's theorems | The decoupling theorems for B₂g and $`E_g`$ and the premise that AFM order alone cannot induce a B₁g strain are derived for exact $`\sigma_h`$, the real ($`\Theta`$-invariant) branch of the condensates and a Néel axis along $`z`$. The model chooses the axis itself; at the current `__main__` parameters it picks the in-plane `'x'`, where C₄ is broken, $`M_x^2-M_y^2`$ couples linearly to $`Q_{B_{1g}}`$, and the σd split of the pair sectors is not resolved. A static $`\sigma_h`$-odd distortion or a chiral 7a–7b relative phase of $`\pm\pi/2`$ (linear in $`Q_{Eg2}`$) are further regimes in which these statements must be re-derived |
| Only the B₁g tensor of the Γ₆–Γ₇ cross-exchange block is kept | `_cross_doublet_kappas` returns the coefficient of $`B_{1g,\mathrm{op}}(i)\,B_{1g,\mathrm{op}}(j)`$ only; the B₂g and $`E_g`$ tensors of the block are not in the Hamiltonian. A term linear in the B₁g coordinate $`Q`$ needs a B₁g partner, so they could enter only at $`\mathcal O(Q^2)`$, as a correction to $`K_{\mathrm{eff}}`$ |
| Eg,2 channel not self-consistent | `Q_Eg2` is a fixed input (default 0); the Eg,2 phonon is wired into the Hamiltonian, but its rigidity and its cross-rigidity with the B₁g channel are not computed, and there is no Eg,2 stability diagnostic |
| Pair-sector decomposition | Sectors are the $`(p,m_x,m_y)`$ characters of the complete pair matrices, not irreps of the full magnetic group: a sector can contain several D₄h irreps (e.g. A₁g and B₁g in $`(+,+,+)`$), and the σd split is reported only in a C₄-covariant normal state (`sd_exact`; otherwise `NaN`). The FS sample holds one representative of each pair $`k\leftrightarrow k+(\pi,\pi)`$ and adds the $`T_Q`$ images explicitly |
| Sign-flip EMA on the pairing diagonal | Suppresses numerical oscillation in the odd-parity diagonal of $`V`$ for channels that change sign, but may slow the genuine response near a doping-driven crossover between channels |
| Cluster-ED vertex is a $`q=0,\omega=0`$ local estimate | `V_JT_corr` from the four-site plaquette (§19) stands in for a genuinely $`k`$-dependent, dynamical vertex; together with the $`K`$ stencils and the exact $`Q`$ profile the cluster evaluation is a dominant cost of an SCF iteration |
| Cluster JT double counting uses a local bubble | The bulk already holds the JT coupling $`\beta g_{JT}QB_{1g}`$ as its own site-local B₁g bubble; the cluster replaces it by its exact local response, $`-\tfrac12g_{JT}^2Q^2(\beta^2\chi_{ED}-\chi_{\mathrm{loc}})`$, with $`\chi_{\mathrm{loc}}`$ the normal-state bubble at $`Q=0`$ (exact to $`\mathcal O(Q^2)`$) and the Wannier $`d`$ content β $`k`$-independent. The TRW form factors of the cluster are thermal-FS averages of the normal state |
| Wannier $`d`$ content | β is the Brillouin-zone average of a two-level $`p`$–$`d`$ weight; its $`k`$-dependent rest is an inter-site operator that is not carried (rms 0.03 $`T_Q`$-even, 0.06 $`T_Q`$-odd at `hybrid_scale` = 5) |
| κ(Q) grid and Fermi-surface cap | The exchange spline spans $`\vert Q\vert\le`$ `_KAPPA_Q_GRID_MAX` = 0.04 Å; isolation of the $`d^1d^1`$ reference spaces is checked up to `_KAPPA_Q_ISO_WARN` = 0.15 Å, and a $`\vert Q\vert`$ beyond `kappa_Q_max` clears `kappa_reliable`. The FS sample is capped at `_FS_NAT_MAX` = 2000 points |
| Stability verdict needs the full relaxation | A branch is accepted only by `_hessian_reliability` in its free subspace together with a well-defined full-relaxation check; when that check covers only part of the space, the verdict is a minimum within the probed subspace (`PARTIAL stability coverage`), and a $`T_c`$ result carries `stability_unverified` when a branch check did not run |
| Tc diagnostics | $`2\Delta_{\mathrm{ref}}/k_BT_c`$ uses the thresholds of the weak-coupling s-wave value (a pure d-wave state lands in the very-strong band). $`T_{c2}`$ runs a full normal-state SCF ($`Q`$ free) at each of the `_TC_LIN_N_T` = 22 geometric grid points from `_TC_LIN_T_LO_FRAC` = 0.5 to `_TC_LIN_T_HI_FRAC` = 6 times `kT` (plus `kT` and the 230 K target) with the renormalisation frozen; a crossing is not quoted (`rpa-regularised`) if an endpoint uses the Stoner-capped kernel, and a complex leading mode is reported as `complex`. $`T_{c3}`$ is a warm-started heating scan with bisection; a crossing is formed only between valid points, invalid points widen the reported bracket, and a spinodal (first-order) termination is reported rather than extrapolated |
| TRW bond weights are a hopping-counting estimate | The weight of the transverse Weiss field of a longer-range harmonic follows $`(t_\delta/t)^2`$ (§9); the field on a form factor is sourced by its σd partner's transition density (`_PARTNER_PAIRS`: `es`↔`d`, `es3`↔`d3`, `es5`↔`d5`, `es7`↔`d7`, `es9`↔`d9`, `es2`↔`d2`, `es4`↔`d4`, `es6`↔`d6`; `_trw_form_factor`), and `_trw_dc_energy` is its double-counting counterpart. A₁g/B₁g harmonics without a partner (the on-site `s`, `cc`, …) and every A₂g/B₂g harmonic carry no transverse field; the $`E_u`$ harmonics use their own form factor on both sides |
| No automatic restarts | A single SCF run can take very long; the user decides whether to restart from a different seed |

---

## References

- Ecsenyi, S. (2026). *Multipolar superconductivity and Jahn–Teller activation in strongly correlated systems: a self-consistent theoretical framework* (preprint).
- Rotationally invariant slave bosons: Kotliar, G. & Ruckenstein, A.E. (1986). *Phys. Rev. Lett.* 57, 1362; Lechermann, F., Georges, A., Kotliar, G. & Parcollet, O. (2007). *Phys. Rev. B* 76, 155102; Isidori, A. & Capone, M. (2009). *Phys. Rev. B* 80, 115120 (superconducting RISB); Lanatà, N., Yao, Y., Wang, C.-Z., Ho, K.-M. & Kotliar, G. (2015). *Phys. Rev. X* 5, 011008.
- Anderson mixing: Pulay, P. (1980). *Chem. Phys. Lett.* 73, 393.
- ZSA classification: Zaanen, J., Sawatzky, G.A. & Allen, J.W. (1985). *Phys. Rev. Lett.* 55, 418.
- Kanamori multi-orbital interaction: Kanamori, J. (1963). *Prog. Theor. Phys.* 30, 275.
- Quasi-degenerate perturbation theory / effective Hamiltonians: Löwdin, P.-O. (1951). *J. Chem. Phys.* 19, 1396; des Cloizeaux, J. (1960). *Nucl. Phys.* 20, 321; Bloch, C. (1958). *Nucl. Phys.* 6, 329.
- Slater–Koster hopping: Slater, J.C. & Koster, G.F. (1954). *Phys. Rev.* 94, 1498.
- BdG formalism: de Gennes, P.G. (1966). *Superconductivity of Metals and Alloys.*
- Jahn–Teller effect: Bersuker, I.B. (2006). *The Jahn–Teller Effect.* Cambridge University Press.
- RPA spin fluctuations: Scalapino, D.J. (1995). *Phys. Rep.* 250, 329.
- Allen–Dynes strong-coupling formula: Allen, P.B. & Dynes, R.C. (1975). *Phys. Rev. B* 12, 905; basis: McMillan, W.L. (1968). *Phys. Rev.* 167, 331.
- Ginzburg–Landau theory: Ginzburg, V.L. & Landau, L.D. (1950). *Zh. Eksp. Teor. Fiz.* 20, 1064.
- Cluster-DMFT-style irreducible-vertex extraction ($`\chi_0^{-1}-\chi^{-1}`$): Maier, T. et al. (2005). *Rev. Mod. Phys.* 77, 1027.
- Moriya spin fluctuations and self-consistent renormalization: Moriya, T. (1985). *Spin Fluctuations in Itinerant Electron Magnetism.* Springer.
- Gibbs–Bogoliubov variational principle (the variational free energy $`F_{\mathrm{var}}`$): Feynman, R.P. (1972). *Statistical Mechanics.* Benjamin.

---

*For questions or contributions, open an issue or pull request.*
