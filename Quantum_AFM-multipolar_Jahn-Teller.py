import os as _os
for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    _os.environ.setdefault(_var, "1")

import numpy as np
import itertools
from concurrent.futures import ThreadPoolExecutor, as_completed
from scipy.linalg import eigh as _scipy_eigh, null_space as _null_space, block_diag as _block_diag
from scipy.interpolate import CubicSpline
from scipy.optimize import brentq
from scipy.sparse import coo_matrix, csr_matrix, kron as _sparse_kron
from scipy.sparse.csgraph import connected_components
from dataclasses import dataclass, replace
from typing import Tuple, Dict, List, Optional, Callable, Any
import warnings
import copy
import gc
import time as _time
import math
import threading as _threading
import matplotlib.pyplot as plt

# ── Pairing-channel data type ─────────────────────────────────────────────────
@dataclass(frozen=True)
class _Irrep:
    name:   str
    d4h:    str                # D4h irrep label ('A1g', 'B1g', 'Eu', ...)
    kind:   str                # 'onsite' | 'nn_AB' | 'nnn_diag' | 'nnn_axis'
    parity: int                # φ(-k) = parity · φ(k)   (+1 even, −1 odd)
    ff:     object             # callable(kx, ky) -> ndarray
    scale:  float


# ── Pairing harmonics and channel metadata ───────────────────────────────────
# The library is the definition of the basis. the first field is the D4h irrep of the form factor φ_i(k) ALONE
#   kind  : 'onsite'   -> same-sublattice (A–A / B–B), k-independent, T_Q-even
#           'nn_AB'    -> inter-sublattice (A–B / B–A): bonds with ODD |δx|+|δy|   <=> T_Q-ODD
#           'nnn_diag' -> same-sublattice, bonds (±n,±n), even |δx|+|δy|           <=> T_Q-EVEN
#           'nnn_axis' -> same-sublattice, bonds (±n,0), (0,±n), even |δx|+|δy|   <=> T_Q-EVEN
_HARMONIC_LIBRARY = {
    # ── Γ₁ = (+, +, +) : D4h A1g / B1g (nnn / onsite) ────────────────────────
    's':   ('A1g', 'onsite',   +1, lambda kx, ky: np.ones_like(kx),                                                1.0),
    'es2': ('A1g', 'nnn_axis', +1, lambda kx, ky: np.cos(2.0 * kx) + np.cos(2.0 * ky),                             2.0),
    'cc':  ('A1g', 'nnn_diag', +1, lambda kx, ky: np.cos(kx) * np.cos(ky),                                         1.0),
    'cc2': ('A1g', 'nnn_diag', +1, lambda kx, ky: np.cos(2.0 * kx) * np.cos(2.0 * ky),                             1.0),
    'es4': ('A1g', 'nnn_axis', +1, lambda kx, ky: np.cos(4.0 * kx) + np.cos(4.0 * ky),                             2.0),
    'cc3': ('A1g', 'nnn_diag', +1, lambda kx, ky: np.cos(3.0 * kx) * np.cos(3.0 * ky),                             1.0),
    'cc4': ('A1g', 'nnn_diag', +1, lambda kx, ky: np.cos(4.0 * kx) * np.cos(4.0 * ky),                             1.0),
    'es6': ('A1g', 'nnn_axis', +1, lambda kx, ky: np.cos(6.0 * kx) + np.cos(6.0 * ky),                             2.0),
    'd2':  ('B1g', 'nnn_axis', +1, lambda kx, ky: np.cos(2.0 * kx) - np.cos(2.0 * ky),                             2.0),
    'd4':  ('B1g', 'nnn_axis', +1, lambda kx, ky: np.cos(4.0 * kx) - np.cos(4.0 * ky),                             2.0),
    'd6':  ('B1g', 'nnn_axis', +1, lambda kx, ky: np.cos(6.0 * kx) - np.cos(6.0 * ky),                             2.0),
    'd8':  ('B1g', 'nnn_axis', +1, lambda kx, ky: np.cos(8.0 * kx) - np.cos(8.0 * ky),                             2.0),

    # ── Γ₂ = (-, +, +) : D4h A1g / B1g (nn_AB)  ────────────────────────────
    'es':  ('A1g', 'nn_AB',    +1, lambda kx, ky: np.cos(kx) + np.cos(ky),                                         2.0),
    'es3': ('A1g', 'nn_AB',    +1, lambda kx, ky: np.cos(kx) * np.cos(2.0 * ky) + np.cos(2.0 * kx) * np.cos(ky),   2.0),
    'es5': ('A1g', 'nn_AB',    +1, lambda kx, ky: np.cos(5.0 * kx) + np.cos(5.0 * ky),                             2.0),
    'es7': ('A1g', 'nn_AB',    +1, lambda kx, ky: np.cos(7.0 * kx) + np.cos(7.0 * ky),                             2.0),
    'es9': ('A1g', 'nn_AB',    +1, lambda kx, ky: np.cos(9.0 * kx) + np.cos(9.0 * ky),                             2.0),
    'd':   ('B1g', 'nn_AB',    +1, lambda kx, ky: np.cos(kx) - np.cos(ky),                                         2.0),
    'd3':  ('B1g', 'nn_AB',    +1, lambda kx, ky: np.cos(kx) * np.cos(2.0 * ky) - np.cos(2.0 * kx) * np.cos(ky),   2.0),
    'd5':  ('B1g', 'nn_AB',    +1, lambda kx, ky: np.cos(5.0 * kx) - np.cos(5.0 * ky),                             2.0),
    'd7':  ('B1g', 'nn_AB',    +1, lambda kx, ky: np.cos(7.0 * kx) - np.cos(7.0 * ky),                             2.0),
    'd9':  ('B1g', 'nn_AB',    +1, lambda kx, ky: np.cos(9.0 * kx) - np.cos(9.0 * ky),                             2.0),
    'd11': ('B1g', 'nn_AB',    +1, lambda kx, ky: np.cos(11.0 * kx) - np.cos(11.0 * ky),                           2.0),

    # ── Γ₃ = (+, +, -) : D4h Eu (y-partner, T_Q-even) ─────────────────────────
    'py2': ('Eu',  'nnn_axis', -1, lambda kx, ky: np.sin(2.0 * ky),                                                1.0),
    'py3': ('Eu',  'nnn_diag', -1, lambda kx, ky: np.cos(kx) * np.sin(ky),                                         1.0),
    'py9': ('Eu',  'nnn_axis', -1, lambda kx, ky: np.sin(4.0 * ky),                                                1.0),
    'pyA': ('Eu',  'nnn_diag', -1, lambda kx, ky: np.cos(2.0 * kx) * np.sin(2.0 * ky),                             1.0),
    'pyB': ('Eu',  'nnn_diag', -1, lambda kx, ky: np.cos(3.0 * kx) * np.sin(ky),                                   1.0),
    'pyC': ('Eu',  'nnn_axis', -1, lambda kx, ky: np.sin(6.0 * ky),                                                1.0),

    # ── Γ₄ = (-, +, -) : D4h Eu (y-partner, T_Q-odd) ──────────────────────────
    'py':  ('Eu',  'nn_AB',    -1, lambda kx, ky: np.sin(ky),                                                      1.0),
    'py4': ('Eu',  'nn_AB',    -1, lambda kx, ky: np.cos(2.0 * kx) * np.sin(ky),                                   1.0),
    'py5': ('Eu',  'nn_AB',    -1, lambda kx, ky: np.sin(3.0 * ky),                                                1.0),
    'py6': ('Eu',  'nn_AB',    -1, lambda kx, ky: np.sin(5.0 * ky),                                                1.0),
    'py7': ('Eu',  'nn_AB',    -1, lambda kx, ky: np.cos(4.0 * kx) * np.sin(ky),                                   1.0),
    'py8': ('Eu',  'nn_AB',    -1, lambda kx, ky: np.cos(2.0 * kx) * np.sin(3.0 * ky),                             1.0),

    # ── Γ₅ = (+, -, -) : D4h B2g (diagonal) + A2g (mixed, T_Q-even) ─────────
    'g':    ('B2g', 'nnn_diag', +1, lambda kx, ky: np.sin(kx) * np.sin(ky),                                         1.0),
    'g2':   ('B2g', 'nnn_diag', +1, lambda kx, ky: np.sin(2.0 * kx) * np.sin(2.0 * ky),                             1.0),
    'g3':   ('B2g', 'nnn_diag', +1, lambda kx, ky: np.sin(3.0 * kx) * np.sin(3.0 * ky),                             1.0),
    'g4':   ('B2g', 'nnn_diag', +1, lambda kx, ky: np.sin(4.0 * kx) * np.sin(4.0 * ky),                             1.0),
    'g5':   ('B2g', 'nnn_diag', +1, lambda kx, ky: np.sin(5.0 * kx) * np.sin(5.0 * ky),                             1.0),
    'g6':   ('B2g', 'nnn_diag', +1, lambda kx, ky: np.sin(6.0 * kx) * np.sin(6.0 * ky),                             1.0),
    'g7':   ('B2g', 'nnn_diag', +1, lambda kx, ky: np.sin(7.0 * kx) * np.sin(7.0 * ky),                             1.0),
    'gA2e2': ('A2g', 'nnn_diag', +1, lambda kx, ky: np.sin(kx) * np.sin(ky) * (np.cos(2.0 * kx) - np.cos(2.0 * ky)), 1.0),
    'gA2e4': ('A2g', 'nnn_diag', +1, lambda kx, ky: np.sin(kx) * np.sin(ky) * (np.cos(4.0 * kx) - np.cos(4.0 * ky)), 1.0),

    # ── Γ₆ = (-, -, -) : D4h A2g / B2g (nn_AB, T_Q-odd) ──────────────────────
    'gA2': ('A2g', 'nn_AB',    +1, lambda kx, ky: np.sin(kx) * np.sin(ky) * (np.cos(kx) - np.cos(ky)),             1.0),
    'gA3': ('A2g', 'nn_AB',    +1, lambda kx, ky: np.sin(kx) * np.sin(ky) * (np.cos(3.0 * kx) - np.cos(3.0 * ky)), 1.0),
    'gA4': ('A2g', 'nn_AB',    +1, lambda kx, ky: np.sin(kx) * np.sin(ky) * (np.cos(5.0 * kx) - np.cos(5.0 * ky)), 1.0),
    'gA5': ('A2g', 'nn_AB',    +1, lambda kx, ky: np.sin(kx) * np.sin(ky) * (np.cos(7.0 * kx) - np.cos(7.0 * ky)), 1.0),
    'gA6': ('A2g', 'nn_AB',    +1, lambda kx, ky: np.sin(kx) * np.sin(ky) * (np.cos(9.0 * kx) - np.cos(9.0 * ky)), 1.0),
    'gB2': ('B2g', 'nn_AB',    +1, lambda kx, ky: np.sin(kx) * np.sin(ky) * (np.cos(kx) + np.cos(ky)),             1.0),
    'gB3': ('B2g', 'nn_AB',    +1, lambda kx, ky: np.sin(kx) * np.sin(ky) * (np.cos(3.0 * kx) + np.cos(3.0 * ky)), 1.0),
    'gB4': ('B2g', 'nn_AB',    +1, lambda kx, ky: np.sin(kx) * np.sin(ky) * (np.cos(5.0 * kx) + np.cos(5.0 * ky)), 1.0),
    'gB5': ('B2g', 'nn_AB',    +1, lambda kx, ky: np.sin(kx) * np.sin(ky) * (np.cos(7.0 * kx) + np.cos(7.0 * ky)), 1.0),
    'gB6': ('B2g', 'nn_AB',    +1, lambda kx, ky: np.sin(kx) * np.sin(ky) * (np.cos(9.0 * kx) + np.cos(9.0 * ky)), 1.0),

    # ── Γ₇ = (+, -, +) : D4h Eu (x-partner, T_Q-even) ─────────────────────────
    'px2': ('Eu',  'nnn_axis', -1, lambda kx, ky: np.sin(2.0 * kx),                                                1.0),
    'px3': ('Eu',  'nnn_diag', -1, lambda kx, ky: np.sin(kx) * np.cos(ky),                                         1.0),
    'px9': ('Eu',  'nnn_axis', -1, lambda kx, ky: np.sin(4.0 * kx),                                                1.0),
    'pxA': ('Eu',  'nnn_diag', -1, lambda kx, ky: np.sin(2.0 * kx) * np.cos(2.0 * ky),                             1.0),
    'pxB': ('Eu',  'nnn_diag', -1, lambda kx, ky: np.sin(kx) * np.cos(3.0 * ky),                                   1.0),
    'pxC': ('Eu',  'nnn_axis', -1, lambda kx, ky: np.sin(6.0 * kx),                                                1.0),

    # ── Γ₈ = (-, -, +) : D4h Eu (x-partner, T_Q-odd) ──────────────────────────
    'px':  ('Eu',  'nn_AB',    -1, lambda kx, ky: np.sin(kx),                                                      1.0),
    'px4': ('Eu',  'nn_AB',    -1, lambda kx, ky: np.sin(kx) * np.cos(2.0 * ky),                                   1.0),
    'px5': ('Eu',  'nn_AB',    -1, lambda kx, ky: np.sin(3.0 * kx),                                                1.0),
    'px6': ('Eu',  'nn_AB',    -1, lambda kx, ky: np.sin(5.0 * kx),                                                1.0),
    'px7': ('Eu',  'nn_AB',    -1, lambda kx, ky: np.sin(kx) * np.cos(4.0 * ky),                                   1.0),
    'px8': ('Eu',  'nn_AB',    -1, lambda kx, ky: np.sin(3.0 * kx) * np.cos(2.0 * ky),                             1.0),
}

_PARTNER_PAIRS = {'es': 'd', 'd': 'es', 'es3': 'd3', 'd3': 'es3',
                    'es5': 'd5', 'd5': 'es5', 'es7': 'd7', 'd7': 'es7',
                    'es9': 'd9', 'd9': 'es9',
                    'es2': 'd2', 'd2': 'es2', 'es4': 'd4', 'd4': 'es4',
                    'es6': 'd6', 'd6': 'es6'}
_SIGMA_D_PAIRS = (('es', 'd'), ('es3', 'd3'), ('es5', 'd5'), ('es7', 'd7'), ('es9', 'd9'), ('es2', 'd2'), ('es4', 'd4'), ('es6', 'd6'))
# Every library entry is an active pairing channel — uniform treatment, no filter.
_PAIR_CHANNELS = tuple(_Irrep(_name, *_HARMONIC_LIBRARY[_name]) for _name in _HARMONIC_LIBRARY)
_IRREP_NAMES   = tuple(c.name      for c in _PAIR_CHANNELS)
_IRREP_D4H     = {c.name: c.d4h    for c in _PAIR_CHANNELS}
_IRREP_KIND    = {c.name: c.kind   for c in _PAIR_CHANNELS}
_IRREP_PARITY  = {c.name: c.parity for c in _PAIR_CHANNELS}
_IRREP_FF      = {c.name: c.ff     for c in _PAIR_CHANNELS}
# canonical positions WITHIN the irrep basis: the index space of V_irrep, S_irrep, v_raw, frac. Distinct from the Delta_vec/Quad67 position constants below.
_IR_S, _IR_ES, _IR_D, _IR_PX, _IR_PY = (_IRREP_NAMES.index(_n) for _n in ('s', 'es', 'd', 'px', 'py'))

# The Eu library consists of explicit x/y components.  Each pair below is related by the diagonal mirror kx <-> ky and is one two-dimensional Eu representation
_EU_PARTNER_PAIRS = {name: ('px' if name.startswith('py') else 'py') + name[2:] for name in _IRREP_NAMES if _IRREP_D4H[name] == 'Eu'}
_D4H_B1G_PRODUCT = {'A1g': 'B1g', 'A2g': 'B2g', 'B1g': 'A1g', 'B2g': 'A2g', 'Eu': 'Eu'}
_PSI_D4H = {name: _D4H_B1G_PRODUCT[label] for name, label in _IRREP_D4H.items()}
_MOM_NAMES   = ('M_G6', 'M_G7a', 'M_G7b', 'M_Sint')   # static staggered order parameters M: the three intradoublet S^{M_axis} moments (Γ6, Γ7a, Γ7b) + the interdoublet S^{M_axis} moment
_HESS_NAMES  = _MOM_NAMES + ('Q', 'Delta')            # coordinates of the (M, Q, |Δ|) Hessian

# ── Orbital / BdG basis size ─────────────────────────────────────────────────────────────
_BAND_DEGENERACY_TOL   : float = 1e-6   # eV: signed-energy separation defining an unresolved multiplet
_PAIR_BRANCH_NAMES     : tuple = ('G6-G7a', 'G6-G7b', 'G7a-G7b', 'G6-G6', 'G7a-G7a', 'G7b-G7b')
_PAIR_COMPONENT_NAMES  : tuple = ('I', 'x', 'y', 'z')
_PAIR_BASIS_NAMES      : tuple = tuple(f'{branch}:{component}:{harmonic}' for branch in _PAIR_BRANCH_NAMES for component in _PAIR_COMPONENT_NAMES for harmonic in _IRREP_NAMES)
_N_IRREP               : int   = len(_IRREP_NAMES)
_N_PAIR_COMPONENTS     : int   = len(_PAIR_COMPONENT_NAMES)
_IDX_7A_ARR            : np.ndarray = np.arange(_N_IRREP, dtype=int)
_IDX_7B_ARR            : np.ndarray = _N_IRREP + np.arange(_N_IRREP, dtype=int)
_PAIR_BASIS_HARMONIC   : tuple = tuple(i for _branch in _PAIR_BRANCH_NAMES for _component in _PAIR_COMPONENT_NAMES for i in range(_N_IRREP))
_PAIR_BRANCH_HARMONIC  : tuple = tuple(i for _component in _PAIR_COMPONENT_NAMES for i in range(_N_IRREP))
_N_ORB                 : int   = 6                                                   # orbital flavors [Γ6↑,Γ6↓,Γ7a↑,Γ7a↓,Γ7b↑,Γ7b↓]: full 3-Kramers-doublet CF+SOC manifold, no downfolding.
_N_BDG                 : int   = 4 * _N_ORB                                          # 24: BdG dimension = 2 sublattices (A,B) × particle/hole × N_ORB.
_CHANNEL_ORB_IDX       : tuple = ((0, 1), (2, 3), (4, 5))                            # orbital indices per channel in the 6-dim basis
_N_PAIR_SECTORS        : int   = 3                                                   # Physical local Kramers doublets (Γ6, Γ7a, Γ7b)
_PAIR_BLOCK_DOUBLETS   : tuple = ((0, 1), (0, 2), (1, 2), (0, 0), (1, 1), (2, 2))    # orbital pair blocks as (left, right) local Kramers doublets, 0=Γ6 1=Γ7a 2=Γ7b: the three inter-doublet blocks Γ6–Γ7a, Γ6–Γ7b, Γ7a–Γ7b and the three intra-doublet blocks Γ6–Γ6, Γ7a–Γ7a, Γ7b–Γ7b
_N_GAP_BRANCHES        : int   = len(_PAIR_BLOCK_DOUBLETS)                           # independent orbital pair blocks (each with its own 2x2 Kramers-matrix space and 66 harmonics)
_N_BAND_GAP            : int   = _N_ORB                                              # normal-state signed Kramers doublets; not gap coordinates
_N_BRANCH_IRREP        : int   = _N_PAIR_COMPONENTS * _N_IRREP
_N_DELTA               : int   = _N_GAP_BRANCHES * _N_BRANCH_IRREP
_N_QUAD67              : int   = 2 * _N_IRREP

# ── Cluster (local irreducible vertex) ───────────────────────────────────────────────────                                             
_SPIN_AXES             : tuple = ('x', 'y', 'z')
_N_SPIN_CHANNELS       : int   = len(_SPIN_AXES) * _N_PAIR_SECTORS
_N_RPA_SPIN_CHANNELS   : int   = _N_SPIN_CHANNELS + len(_SPIN_AXES)                   # 9 intradoublet + 3 interdoublet spin channels
_N_MOM                 : int   = len(_MOM_NAMES)                                     # static order parameters: 3 intradoublet S^{M_axis} + 1 interdoublet S^{M_axis} (the collinear component of the 3 interdoublet RPA spin channels)
_I_M_INT               : int   = _N_MOM - 1                                          # index of the interdoublet moment inside M
_I_Q                   : int   = _N_MOM                                              # Q and |Δ| follow the moments in the (M, Q, |Δ|) Hessian coordinates
_I_D                   : int   = _N_MOM + 1
_CLUSTER_SIZE          : int   = 4                                                   # 2x2 plaquette
_N_CLUSTER             : int   = _N_ORB ** _CLUSTER_SIZE
_CLUSTER_BETA_NODES    : int   = 3                                                   # Gauss nodes of the thermal-FS distribution of β_k(Q) in the cluster JT coupling (1 = the average β̄)

# ── Real-space bond content of a pairing form factor φ(k) = Σ_δ c_δ e^{i k·δ} ────────────
_Z                     : int   = 4                                                   # metal's coordination number in 2D square lattice
_BOND_GRID             : int   = 32                                                  # exact for bonds with |δ_x|, |δ_y| < 16 (Nyquist ≥ the library's max harmonic order 11 + margin); FFT import-time only
_SIGN_M                : tuple = (+1.0, -1.0, +1.0, -1.0)
_BONDS                 : tuple = ((0, 1, +1.0), (1, 2, -1.0), (2, 3, +1.0), (3, 0, -1.0))
_Z_EFF                 : int   = _Z - 2.0 * len(_BONDS) / _CLUSTER_SIZE              # intra-cluster NN bonds per site (2 for the 2x2 plaquette) must be subtracted to get external NN neighbours per site
_CLUSTER_EXACT         : tuple = (True,  _Z_EFF)                                     # beyond-MF cluster scheme, (include_exchange, Z_val): exact intra-plaquette bond exchange + _Z_EFF external bonds at MF (stands in for the bulk Weiss field)
_CLUSTER_MF            : tuple = (False, _Z)                                         # the same cluster without intra-plaquette exchange, all _Z bonds at MF: what the bulk BdG already contains

# ── Pairing-kernel construction mode ─────────────────────────────────────────────────────
_SECTOR_NEAR_FRAC      : float = 0.25               # covered sectors with λ_top ≥ this fraction of the leading covered λ_top are "near-degenerate": their eigenvector shapes also seed the kick (frac_seed)
_V_REPULSIVE_FLOOR_FRAC: float = 1e-4               # eigenvalues of the (FS-weighted) pairing matrix below this fraction of its largest one count as 'not attractive'
_FLOOR_REF_MIN_REL     : float = 0.1                # safeguard of the Q-independent floor reference of _sector_basis_transforms: ref >= _FLOOR_REF_MIN_REL * max|a| of the g-INDEPENDENT (unscaled) spectrum. A sector weaker than 10 % of the strongest unscaled mode is 'numerically weak'; it is floored as if it were at 10 % (stiffness <= 1/(_V_REPULSIVE_FLOOR_FRAC*0.1*A0) instead of 1/_MATH_EPS = 1e9). g-independent => keeps the floor exactly Q-independent also in this regime
_EMA_CONV_TOL          : float = 0.02               # no convergence while max_i|V_ema,i − V_raw,i| / max|V_raw| of the AFM-odd channels exceeds this (0 = guard off)
_GRAM_RCOND            : float = 1e-12              # relative numerical floor of Gram-matrix eigenvalues
_OFFSHELL_FS_SUPPORT_MIN: float = 1e-4              # minimum relative FS visibility in the full-BZ Cooper metric; weaker modes are not safely extrapolable
_BDY_TOL               : float = 1e-9               # |(|kx|+|ky|) − π| below this: the point lies on the T_Q-paired diamond boundary
_CLUSTER_BLOCK_TOL     : float = 1e-13              # |H_ij| ≤ this·max|H| counts as 'no coupling' when the blocks are detected
_HESS_DELTA_EPS_MIN    : float = 1e-5               # floor of the |Δ| finite-difference step (F is even in Δ, the stencil may straddle Δ = 0)
_HESS_INACTIVE_EPS     : float = 4e-4               # finite-difference step for gap amplitudes that are exactly zero in compute_hessian
_HESS_NEG_TOL          : float = -1e-6              # a Hessian eigenvalue / channel curvature below this is a NEGATIVE curvature (saddle); one threshold for the 5×5 block, the per-channel diagonal and the mixed amplitude block
_HESS_FULL_MAX_CH      : int   = 6                  # at most this many dominant active gap amplitudes enter the FULL mixed (Re, Im) Hessian of compute_hessian (cost grows like (2K)² F-evaluations)
_HESS_FULL_WEIGHT      : float = 0.999              # … the dominant channels are taken until they hold this fraction of Σ|Δ_i|² (the remainder is reported as 'omitted_weight')
_HESS_STEP_FRAC        : float = 0.02               # stationarity: the Newton step predicted from the finite-difference gradient must stay below max(_HESS_STEP_TOL_FACTOR·tol_SCF, this·|x_i|) in every free variable
_HESS_STEP_TOL_FACTOR  : float = 3.0
_FULL_RELAX_N_DELTA    : int   = 2                  # number of largest |Δ| gap channels (Re, Im) relaxed in the check
_FULL_RELAX_N_XI       : int   = 2                  # number of most relevant Ξ (Quad67) channels (Re, Im) relaxed in the check
_FULL_RELAX_FLAT_REL   : float = 1e-8               # H_yy eigenvalues below this·max|λ| are flat modes (dropped, never inverted)
_FULL_RELAX_FLAT_TOL   : float = 0.05               # the largest Schur term the dropped flat modes could still carry must stay below this fraction of |H_QQ| (else Q couples to a null mode: relaxed K undefined)
_FULL_RELAX_F_NOISE    : float = 1e-10              # eV; assumed absolute noise of ONE total-free-energy evaluation (μ re-fit at _MU_DENSITY_TOL, eigensolver, cluster ED). Sets the finite-difference step floor h ≥ sqrt(4·F_noise/H_noise) and the flat-mode cut-off of the relaxed-stiffness check: a Hessian element carries the noise 4·F_noise/(h_i h_j)
_FULL_RELAX_H_NOISE    : float = 0.05               # target noise of one finite-difference Hessian element (same units as K); with _FULL_RELAX_F_NOISE it fixes the step floor of the M, Δ, Ξ stencils
_FULL_RELAX_XI_MIN     : float = 1e-6               # a Ξ channel enters the relaxed set only if |Ξ| + |⟨Ô⟩ − Ξ| exceeds this; below it the channel is numerically zero by symmetry and its Hessian row is pure noise
_SECTOR_DEGENERACY_RTOL: float = 1e-8               # eigenvalues of a sector kernel within this relative distance of the top one form its degenerate top subspace (σd pairs such as A2u/B2u). eigh returns an arbitrary basis inside it, so resolved / C / frac / vraw are taken on the whole subspace, not on one basis vector
_SECTOR_COVERED_MIN    : float = 0.5                # minimum full-FS eigenmode coverage by the fixed-orbital pair library

# ── NOT free parameters ───────────────────────────────────────────────────────────────────
_EV_TO_K               : float = 11604.518121       # 1 eV in Kelvin
_GW_G_J_PREFACTOR      : float = 4.0                # g_J = 4/(1+δ)²  Gutzwiller exchange renormalization prefactor (slave-boson / Kotliar-Ruckenstein derivation, half-filling limit)
_GW_G_T_NUMERATOR      : float = 2.0                # g_t = 2δ/(1+δ)  Gutzwiller hopping prefactor numerator coefficient
_JT_PHONON_EV2_CONST   : float = 0.0041801          # force-constant-to-phonon-energy conversion (derived from hbar, eV, Ang, amu)
_SK_PDS_OVER_PDP       : float = -2.1691            # V_pdσ/V_pdπ (Harrison 1980: η_pdσ/η_pdπ = −2.95/1.36). It does NOT enter the t2g hopping of a straight 180° bond; it is only used by the SK helper for tilted / buckled bonds
_HOP_PI_DIST_EXP       : float = 7.0                # π-via-O hopping t_eff = V_pdπ²/Δ_CT ∝ (d^-3.5)² = d^-7 (Harrison); the same power law defines H, ∂H/∂Q and J(Q): t_x,y = t0·(d0/(d0∓Q))^n with d ln t/dQ = n/d0 and n = 7 (3.5 Å⁻¹)
_KAPPA_Q_GRID_MAX      : float = 0.04               # Å: |Q| range of the cluster re-diagonalisation grid of κ(Q) (the d1d1 reference space stays isolated inside it, checked once per ModelParams; the Q = 0 curvature κ'' is identical for 0.03–0.12 Å); beyond it κ continues with the local power law of the grid edge (≤ 0.9 % off the 0.12 Å grid up to |Q| = 0.10 Å)
_KAPPA_Q_ISO_WARN      : float = 0.15               # Å: besides the κ(Q) grid, the 36-state d1d1 reference space is checked for isolation at ±this |Q| (the visited window; κ between the grid edge and here is extrapolated)
_KAPPA_Q_GRID_N        : int   = 9                  # grid points (odd: contains Q = 0)
_BOND_LENGTH_D0        : float = 2.0                # Å — equilibrium TM-ligand bond length (Harrison)

# ── Fermi surface sampling and k-grid ─────────────────────────────────────────────────────
_NK                   : int   = 60                  # k-grid points per direction (even required for commensurate q_AFM=(π,π))
_HALF_NK              : int   = _NK // 2
_FS_SAMPLING          : float = 4.4                 # integration window around the Fermi level
_FS_THERMAL_THRESHOLD : float = 0.0025              # 1% of peak value of f(E)*(1-f(E)) = 1/4, used as baseline for thermal FS weight
_CHI_LOC_BIN_KT       : float = 0.125               # energy-bin width (in kT) of the k-averaged local spectral function behind the local B1g bubble of the double-counting term
_FS_NAT_MAX           : int   = 2000                # cap on the Fermi-surface sample (pair tables scale as N_fs²: about 3.1 GB at 1859 points). The complete thermal shell is retained below the cap; with t_eff = g_t·t0 ≈ 44 meV, the six normal bands span the full zone at kT ≥ 5 meV
_FS_ORBIT_TIE_RTOL    : float = 1e-9                # relative score difference below which two FS orbits are TIED (degenerate by a symmetry of the spectrum) and enter / leave the sample together
_VERTEX_DIAG_MIN_FS   : int   = 10                  # minimum FS points required for V_mat structure diagnostics; below this std/mean statistics are unreliable.
_NODAL_REGION_PCTL    : int   = 25                  # lower and upper 25% percentile for node gap estimation
_BZ_NORM              : float = (2.0 * np.pi) ** 2  # BZ area in reduced coordinates (a=1, ħ=1): area = (2π)², FS arc-length integration measure is dl/((2π)²·vF)
_FS_CACHE_TOL         : float = 1e-3                # parameter-change threshold for FS-points cache invalidation

# ── Tc diagnostics ──────────────────────────────────────────────────────────────────────────
_BCS_RATIO_STRONG     : float = 3.8                 # 2Δ/kTc > this → strong coupling (weak-coupling isotropic s-wave BCS: 2π/e^γ = 3.528)
_BCS_RATIO_EXOTIC     : float = 6.0                 # 2Δ/kTc > this → exotic / non-phononic
_GAP_NODAL_ANISO      : float = 0.25                # min/max spectral FS gap below this → gap has (near-)nodes (diagnostic label only)
_GAP_REF_TOP_FRAC     : float = 0.10                # Δ_ref = FS-weighted mean of the largest this-fraction of the spectral FS gap (robust FS maximum)
_GAP_N_SUB            : int   = 60                  # FS points (farthest-point sampled: uniform coverage of the FS contour) on which the spectral gap is searched; one line search per point
_GAP_WIN              : float = 0.030               # eV: minimum line-search half-window along the FS normal (converted to k through |v_F|, capped at _GAP_WIN_KMAX); widened to 3·max|Δ_vec|
_GAP_SCENTER_MAX      : float = 2.0                 # rad: cap of the first-order shift s0 = −ξ/|v_F| from a sample point to the normal-state FS crossing
_GAP_WIN_KMAX         : float = 2.0                 # rad: cap of that line-search half-window
_GAP_VF_MIN           : float = 1.0e-5              # eV·(rad⁻¹): FS points with |v_F| below this have no usable normal direction and are EXCLUDED from the gap statistics
_GAP_NLINE            : int   = 1201                # points of the line search per FS point
_GAP_BFS_TOL          : float = 1.0e-4              # eV: FS points with min|E| below this count as gapless (Bogoliubov Fermi surface)
_ODD_VTX_TOL          : float = 1e-9                # relative tolerance of the p-channel (odd-parity) vertex validation
_SWAP_DEFECT_TOL      : float = 1e-6                # |K − P K Pᵀ| / max|K| above this: the σd split is variational only, not an exact irrep decomposition (Q ≠ 0 / static B1g breaks the symmetry)
_MAD_DENOM            : float = 1.13                # Allen–Dynes strong-coupling corrections give denom≈1.45 for λ~1 spin-fluctuation spectra; Millis–Monien–Pines quote denom≈1.13 for the SF model.
_MAD_NUM              : float = 1.04                # exponent prefactor (weak-coupling limit, spectrum-independent)
_GL_MIN_PTS           : int   = 2                   # minimum stable SC points required for GL fit
_GL_MAX_PTS           : int   = 4                   # upper window of recent stable points used in GL regression
_GL_DELTA_MIN         : float = 2e-3                # |Δ| floor for GL fit points (below this: numerically unreliable)
_GL_SPINODAL_JUMP     : float = 0.15                # Δ_spinodal/Δ_0 below this → GL extrapolation reliable
_THRESHOLD_RATIO      : float = 0.02                # 2% difference threshold for first-order classification
_TC_LIN_COMPLEX_TOL   : float = 0.1                 # a gap-equation eigenvalue λ with |Im λ| / |λ| above this is complex (TRS-broken mode: not a static instability, never read as Λ); it is flagged only once its real part also exceeds this (in units of the Λ = 1 level: rounding-noise eigenvalues of a rank-deficient B·R do not count)
_TC_TARGET_K          : float = 230
_TC_LIN_T_LO_FRAC     : float = 0.5                 # default T_grid of compute_Tc_linearized_normal: geometric from this × the solver's kT ...
_TC_LIN_T_HI_FRAC     : float = 6.0                 # ... to this × kT (≈ 0.11 eV at kT = 19 meV, i.e. well past the 230 K target), always containing kT itself and kT(_TC_TARGET_K)
_TC_LIN_N_T           : int   = 22                  # grid points (step ≈ 13 % at the defaults: the Λ = 1 crossing is interpolated linearly in T inside its bracket)

# ── Lindhard / χ₀ kernel ─────────────────────────────────────────────────────────────────
_NAMBU_MBZ_NORMFACTOR : float = 0.125               # Normalization: 0.5 × (two sublattices A/B) 0.5 (Nambu particle-hole doubling) × 0.5 (hermitisation of chi[a,b]↔chi[b,a])
_MATH_EPS             : float = 1e-9                # general protection against division by zero
_FD_MASK_DF           : float = 1e-12               # |Δf| mask threshold in χ₀ Lehmann sums
_FD_MASK_DE           : float = 1e-6                # |ΔE| mask threshold in χ₀ Lehmann sums
_ETA_T_FRAC           : float = 0.10                # normal-state η = _ETA_T_FRAC · kT  (thermal broadening)
_ETA_DELTA_FRAC       : float = 0.02                # anomalous η += _ETA_DELTA_FRAC · |Δ|  (gap-scale broadening)
_ETA_GRID_FLOOR       : float = 0.001               # η ≥ _ETA_GRID_FLOOR · t0  (k-grid aliasing floor; ~bandwidth/N_k²)

# ── RPA / Moriya spin-fluctuation damping ─────────────────────────────────────────────────
_POLISH_MAX_ITER      : int   = 6                   # saddle-free Newton iterations of that polish
_POLISH_GRAD_TOL      : float = 2e-4                # eV: stop when max|∂F_phys/∂M_d| is below this
_POLISH_MAX_STEP      : float = 0.05                # max-norm trust radius of a polish step (physical M units)
_MORIYA_SOFT_MIN_G6   : float = 0.15                # minimum |Γ6 component| of the soft Hessian mode for it to be used as the Landau ray (else the pure Γ6 ray is kept)
_MORIYA_LANDAU_M_STEP : float = 0.06                # UPPER bound of the finite-difference probe step for the Landau coefficients in physical M units
_MORIYA_LANDAU_M_STEP_MIN : float = 0.0025          # lower bound; the quartic is accepted only after a two-step noise/sensitivity check
_MORIYA_B_REL_TOL     : float = 0.35                # maximum relative change of b_M between h and h/2
_MORIYA_B_NOISE_SIGMA : float = 3.0                 # b_M must exceed this many propagated FD-noise standard deviations
_MORIYA_LW_KT_FRAC    : float = 0.25                # the outermost stencil point (±2h) may carry a Weiss field of at most this fraction of kT: beyond it the local multiplets saturate and the stencil measures the saturating cluster term, not the Landau quartic (set to inf to restore the fixed step)
_MORIYA_Q_N           : int   = 8                   # q mesh per direction for the SCR BZ average when the k mesh exceeds 16×16; includes Γ and (π,π)
_RPA_BW_FACTOR        : float = 8.0                 # 2D t-t'-t'' BW = 8t exactly when |t'/t|<0.5 and t''/t<(1−t'/t)/2 (t' and t'' cancel at (0,0) and (π,π) corners).
_TRANSVERSE_Q_N       : int   = 2                   # small uniform q mesh for the transverse stability check
_RPA_STONER_LIMIT     : float = 1.0                 # SC-state RPA rejection threshold; formal pole at 1
_RPA_STONER_CAP       : float = 0.99                # global normal-state pairing-kernel cap used only to continue a nonlinear SC seed
_RPA_STONER_WARN      : float = 0.9                 # diagnostic warning threshold only; the mathematical RPA pole is at Stoner = 1
_RPA_V_CAP_ALPHA      : float = 2.2                 # Perturbative RPA breaks down when V_pair ~ O(bandwidth); V_cap = α·max(8·max(|tx|,|ty|), J_eff). 2.2× headroom above the BEC-BCS crossover energy while preventing runaway at the AFM QCP   
_RPA_DET_WARN         : float = 0.11                # QCP proximity warning threshold for diagnostics and SCF adaptive mixing.
_RPA_QCP_PENALTY      : float = 0.40                # α reduction per unit |det_afm|<0 past QCP (used in SCF near-critical detection, BO near_qcp flag).
_DET_AFM_FLOOR        : float = 0.5                 # default det_afm when vertex cache is absent (normal state, no QCP)
_DET_SIGN_FLIP_SCALE  : float = 0.05                # |det_afm| scale for V_d sign-flip EMA suppression (determines the sigmoid midpoint)
_EMA_SIGN_FLIP_W_MIN  : float = 0.20                # minimum w_factor on V_d sign flip; preserves adaptation even at det≈0
_EMA_SIGN_FLIP_SLOPE  : float = 6.0                 # sigmoid steepness in sign-flip EMA: w=w_min+(1-w_min)/[1+exp(-k·(|det|/floor-0.5))]
_V_PREV_SIGN_FLOOR    : float = 1e-6                # |V_d_prev| below this → treat as zero, skip sign-flip check
_DET_DEPTH_CAP        : float = 5.0                 # max det_depth in jump-cap exponential suppression
_DET_JUMP_HALF_SCALE  : float = 0.5                 # exp(−this·det_depth) decay rate for gap jump cap past QCP
_JUMP_CAP_FLOOR       : float = 1.05                # minimum effective_jump_cap (prevents total freeze past QCP)
_QQ_DELTA_THRESH      : float = 1e-8                # |Δ| threshold below which χ_SQ enforced zero
_TRW_FAR_SCALE        : float = 1.0                 # multiplies the TRW weight of every NON-NN bond class (NNN, 3NN): 1 = the (t_δ/t)² estimate, 0 = far-bond TRW switched off, >1 = stress test

# ── JT / SC-triggered Jahn–Teller ─────────────────────────────────────────────────────────
_JT_ACT_THR           : float = 0.04                # The threshold of Γ₆–Γ₇ mixing induced by SC condensate
_JT_SOFT_THR          : float = 0.04                # relative softening (K^N − K^SC)/|K^N| (thermodynamic Q-curvatures) of the B1g mode by the condensate that the REF-SCF label calls 'SOFTENED' (separate from _JT_ACT_THR, the SCF step-size switch)
_DQ_FS_VERTEX         : float = 0.03                # Å — MINIMUM finite-difference step for ∂λ/∂Q on FS; adaptiv mode: h = max(_DQ_FS_VERTEX, _DQ_FS_VERTEX_FRAC*|Q|).
_DQ_FS_VERTEX_FRAC    : float = 0.05                # Å/Å — adaptive step fraction: h = max(_DQ_FS_VERTEX, this*|Q|); near QCP where |Q|->0, falls back to minimum; large Q -> 5% gives noise protection.
_JT_FD_H2_BASE        : float = 3e-8                # Q-derivative finite-difference step, h(Q) = sqrt(_JT_FD_H2_BASE + _JT_FD_H2_QCOEF·Q²)
_JT_FD_H2_QCOEF       : float = 6e-7                # quadratic coefficient of the Q-dependent FD step (see above)

# ── Saddle‑escape / Kick ──────────────────────────────────────────────────────────────────
_MODE_FRAC_DOMINANT   : float = 0.48                # fX > this → mode dominated by X (pure-SC, pure-JT, pure-AFM)
_KICK_MIN_DELTA_FRAC  : float = 0.25                # minimum Δ contribution required for a saddle-escape kick (pure-SC or mixed Δ–Q mode).
_MODE_PULL_FRAC       : float = 0.30                # fraction of (M − M_phys_est) used as kick pull in pure-SC/SC-JT mode
_KICK_BASE_FRACTION   : float = 0.05                # "Trust Region" box specifies the step size as a percentage
_KICK_M_EXCESS_CTR    : float = 0.70                # M-excess onset for kick reduction
_KICK_JCHI_EXCESS_CTR : float = 0.70                # J·χ_SS-excess onset for kick reduction
_KICK_REDUCTION_AMP   : float = 3.88                # amplitude of M-kick reduction: M_kick × (1 − this × excess)
_Q_SEED_THR           : float = 3e-4                # initial |Q| (sign +) when initial_Q is smaller: only a starting point, the Q update (solve_Q_slave window) takes over; the PDF's 1e-4 / 1e-2 (pure JT mode) are not implemented
_KICK_M_CLIP_ABS      : float = 0.9                 # absolute bound on each signed channel magnetisation
_GAPMAP_EPS           : float = 1e-6                # eV: probe amplitude (max-norm) of the linearised gap-map matvec
_GAPMAP_NCV           : int   = 20                  # Arnoldi subspace size
_GAPMAP_MAXITER       : int   = 200                 # Arnoldi restarts
_GAPMAP_GRID          : int   = 14                  # log-grid points for the amplitude bracketing rho(a)=max|G(a v)|/a
_KICK_DELTA_MAX_FRAC  : float = 0.4                 # maximum allowed seed gap as a fraction of the effective hopping scale t_eff.
_KICK_MIXING_FLOOR    : float = 0.004               # minimum mixing weight in the kick; prevents α from collapsing to zero when λ_plus is huge.
_KICK_MIXING_SCALE    : float = 4.0                 # damping scale for λ_plus in α = _MIXING / (1 + scale·log1p(λ_plus)).
_EARLY_KICK_BASE      : float = 0.01                # base step fraction in the coupled space
_MAX_ITER_FOR_REFINE_M: float = 130

# ── SCF iteration / mixing adaptive control ────────────────────────────────────────────────
_MAX_ITER             : int   = 500
_MIN_ITER             : int   = 4
_MIXING               : float = 0.19                # base weight of the newly computed residual in the solution update; lower values improve stability at the cost of slower convergence.
_ALPHA_HF             : float = 0.85                # Newton vs BdG fixpoint blend for M update (0=fixpoint, 1=Newton)
_ALPHA_Q              : float = 0.5                 # relax it with THIS weight (and keep it out of the Anderson least-squares) instead of the Δ/M weight alpha~0.03, which would need >100 iterations to reach Q_out.
_ALPHA_Q_MIN          : float = 0.10                # floor of the Q relaxation weight while Q oscillates (halved at every detected oscillation, restored when Q has been calm for a window)
_Q_TRUST_ABS          : float = 0.006               # Å: half-width of the window around the CURRENT Q in which solve_Q_slave looks for the new Q (the V_irrep cache is frozen at Q_in, so the profile is trustworthy only near Q_in)
_Q_CAP                : float = 0.5                 # Å: hard clip of |Q|.  NOTE for the d^-7 hopping law: t_x/t0 = (d0/(d0−Q))^7 = 7.5 at the cap (t_y/t0 = 0.21) — a Q sitting at the cap is an artefact (B1g-unstable normal state / K_lattice too soft), see the JT-WARN below
_Q_TRUST_REL          : float = 0.50                # … plus this fraction of |Q_in| (the vertex itself varies on the scale of |Q|: λ_FS falls ≈25 % between Q=0.016 and 0.026 Å)
_Q_TRUST_MIN_SCALE    : float = 0.05                # lower bound of the oscillation-adaptive scale of the window half-width
_Q_WINDOW_NPTS        : int   = 7                   # profile evaluations inside the window (spacing = half-width/2); the force root is refined inside the bracket of the grid minimum
_Q_FLAT_EV            : float = 1e-9                # eV: a window profile flatter than this is numerical noise → Q stays where it is
_Q_CYCLE_WINDOW       : int   = 7                   # signed-Q iterates inspected by the oscillation detector (catches period-2 and period-3 cycles)
_Q_CYCLE_ZIGZAG       : float = 0.5                 # fraction of consecutive Q increments that reverse direction above which Q is declared oscillating
_Q_CYCLE_AMP_MIN      : float = 5e-4                # Å: Q increments below this are noise, not an oscillation
_Q_THR_REL            : float = 2e-5                # Å (ABSOLUTE since the d^-7 law; was a fraction of lambda_hop): a Q change below this skips the vertex rebuild
_Q_HOLD_NULL_FRAC     : float = 5e-4                # Q is held when this fraction of the FS-weighted gap norm lies in non-attractive modes of the current vertex (a_m ≤ floor, with stiffness 1/floor in E_cond); 0 = never hold
_Q_HOLD_DELTA_REL     : float = 0.25                # ... or whose gap-equation residual max|Δ_out − Δ| exceeds this fraction of max|Δ| (0 = never hold): the frozen-Δ Q profile is the reduced profile only at a (nearly) stationary Δ (envelope theorem).  Benign iterations: 15–19 %; after a vertex rebuild: 37–56 %
_Q_HOLD_MAX_ITER      : int   = 40                  # a hold (either criterion) is dropped after this many CONSECUTIVE held iterations and stays dropped until neither criterion has been met once (a Δ that never gets close to the fixed point must not freeze Q for a whole run); 0 = no cap
_M_THR_REL            : float = 0.01                # absolute M change threshold
_EMA_NEW_WEIGHT       : float = 0.12                # EMA weight for V_d, Λ_inst
_SCF_DIVERGE_RATIO    : float = 1.05                # max_diff > prev × this → SCF classified as diverging
_SCF_STAGNATE_RATIO   : float = 0.95                # max_diff > prev × this (and not diverging) → SCF stagnating
_SCF_ALPHA_DECAY      : float = 0.95                # α *= this when SC+JT active and converging (mild damping)
_SCF_ALPHA_QMOVE_CAP  : float = 0.30                # while Q is still moving (|Q_mixed−Q| > _Q_THR_REL) α is capped at _MIXING × this (0.30 → α ≤ 0.045); the cap is released once Q has settled.  NOTE: the threshold is tiny (2e-5 Å), so the cap is active during practically the whole Q approach → this, not _SCF_ALPHA_DECAY (a one-off ×0.95 in one branch), is what limits α
_SCF_ALPHA_RECOVER    : float = 1.60                # α *= this on freeze-recovery (restores mobility after stagnation)
_SCF_FREEZE_THR       : int   = 10                  # α_freeze_count ≥ this triggers freeze-recovery boost
_SCF_ALPHA_FREEZE_LO  : float = 0.15                # α < _MIXING × this → too frozen, trigger recovery
_SCF_ALPHA_FREEZE_HI  : float = 0.60                # α recovery ceiling: min(α×_RECOVER, _MIXING×this)
_SCF_ALPHA_CONVG_BOOST: float = 1.09                # α boosted (× this) when SC+JT active and converging (mild)
_SCF_ALPHA_CONVG_CAP  : float = 0.75                # α ceiling (× _MIXING) during SC+JT active converging branch

# ── M, Q, Δ Newton solver step control ──────────────────────────────────────────────────────
_M_STEP_FLOOR_REL     : float = 0.005               # _step_floor = max(_M_STEP_FLOOR_REL × |M|, _M_STEP_FLOOR_ABS)
_M_STEP_FLOOR_ABS     : float = 0.002               # absolute minimum M step (eV·site) regardless of |M|
_M_J_EFF_FLOOR_FRAC   : float = 0.20                # j_eff_floor = max(|J_eff|, this × t_eff, ε) — QCP guard preventing ΔM∝1/J_eff→∞
_MU_LM                : float = 3.0                 # Levenberg–Marquardt floor for M Newton step, larger → smaller γ_M → more conservative M update.
_TR_M_STEP_MAX        : float = 0.1                 # Upper bound on |ΔM| (eV). Reduced when J_eff/t_eff is large (stiff landscape) or near QCP (flat curvature).
_TR_M_STEP_MIN_FLOOR  : float = 1e-3                # absolute minimum step — prevents total freeze near M→0

# ── Anderson mixing ──────────────────────────────────────────────────────────────────────────
_ANDERSON_TIKHONOV    : float = 1e-8                # Tikhonov β / diag_max in Anderson normal equations
_ANDERSON_TRUST       : float = 2.4                 # trust-region step-size limit (multiples of simple step)
_ANDERSON_W_LO        : float = 0.3                 # lower blend weight between Anderson and simple mixing
_ANDERSON_W_HI        : float = 0.8                 # upper blend weight

# ── Limit-cycle detector ─────────────────────────────────────────────────────────────────────
_CYCLE_WINDOW         : int   = 20                  # iteration window to detect oscillation
_CYCLE_THRESHOLD      : float = 0.25                # std/mean of |Δ| above this → oscillatory regime
_CYCLE_DAMP_FAC       : float = 0.45                # alpha reduction factor when oscillation detected

# ── Orbital-character / coherence-length thresholds ──────────────────────────────────────────
_XI_NODAL_MIN         : float = 2.0                 # ξ/a > this required for coherent nodal quasiparticles (BCS side)
_ORBITAL_SEL_FRAC     : float = 0.15                # |ξ_Γ₆ − ξ_Γ₇|/ξ > this → system classified as orbitally selective

# ── Thermodynamics / μ-solver ────────────────────────────────────────────────────────────────
_FERMI_ARG_CLIP       : float = 100.0               # clip argument of exp() in Fermi function
_DEN_DERIV_FLOOR      : float = 1e-12               # ∂n/∂μ floor in Newton μ-finder
_BRENTQ_TOL           : float = 1e-9                # brentq μ-bracketing tolerance
_MU_NEWTON_MAXIT      : int   = 20                  # Newton/backtrack iteration budget before the guaranteed Brent finish
_MU_DENSITY_TOL       : float = 1e-8                # |n(μ)−target_n| convergence tolerance
_MU_SC_DERIV_THRESH   : float = 1e-4                # eV; |Δ_s|+|Δ_d| above which the analytic dn/dμ (exact only for pure-particle/hole BdG branches, i.e. Δ=0) is replaced by a centred numeric derivative
_MU_BACKTRACK_MAX     : int   = 6                   # max step-halvings per Newton iteration before declaring the direction unreliable
_MU_BACKTRACK_FLOOR   : float = 0.05                # minimum backtracking damping factor η before giving up on the current Newton direction

# ── Gap (Δ) update ───────────────────────────────────────────────────────────────────────────
_KERNEL_BLEND_DECAY   : float = 3.0                 # kernel-direction steering is a SEEDING device: its weight is multiplied by exp(−|D_fp|/(DECAY·seed_val)); 0 = constant weight (fixed point ≠ gap-equation solution)
_ALPHA_MIX_2X2        : float = 0.6                 # blend weight of 2×2 eigenvector direction vs fixed-point gap update, 0 = pure fixed-point; 1 = pure 2×2 eigenvector
_BCS_SEED_FRACTION    : float = 0.1                 # BCS seed magnitude as fraction of t_eff
_DELTA_JUMP_CAP       : float = 5.0                 # max |Δ_new| / |Δ_current| ratio per iteration
_DELTA_ABS_FLOOR      : float = 1e-4                # eV — absolute |Δ| below which the jump limiter is bypassed (seed-gap free-growth phase). floor is ~0.7–2% of t0
_KERNEL_DIR_MIN_FRAC  : float = 0.5                 # when the fixed-point gap amplitude is below this fraction of the 2×2 kernel eigenvector amplitude, the 2×2 eigenvector direction is allowed to dominate the mixing

# ── Physical thresholds (SC viability / Mott) ────────────────────────────────────────────────
_G_T_COHERENCE_MIN    : float = 0.10                # g_t floor for coherent ZRS band (δ<0.053 → incoherent FS). Used in: _scf_kick, Mott filter, _score, __main__ doping floor.
_V_CUT                : float = 20.0                # pairing vertex near-divergence detector threshold
_MBZ_DEGEN_FRAC       : float = 2e-3                # energy-based tie-break scale to what extent the JT member disrupts the degeneration
_WIGNER_ECKART_DIV_FLOOR: float = 1e-6              # denominator floor in the Wigner–Eckart factor κ_c/(4 s_eff²)
_S_EFF_FLOOR          : float = 0.15                # Numerical regularisation of the physical spin projection; not a physical lower bound.
_B1G_BLOCK_MIN_FRAC   : float = 0.02                # min share of ‖B1g_op‖_F² (=4) a Γ6↔Γ7 block must carry to resolve its B1g⊗B1g exchange channel: J_B1g ∝ 1/‖M‖² and its Weiss field J_B1g·B_offdiag ∝ 1/‖M‖ (≈2× amplified at 5 %) diverge for selection-rule-suppressed blocks (Γ6↔Γ7b)

# ── Pairing-kernel basis ──────────────────────────────────────────────────────────────────────
# The FS projection uses the signed, Kramers-sewn pair basis psi_i(k)=z_i(k) phi_i(k).
_SYM_THRESH           : float = 1e-8                # symmetry-breaking floor for Δ_B1g_static / |Q| classification
_C4_SPECTRAL_TOL      : float = 1e-8                # eV: C4 is an exact symmetry of the normal-state BdG spectrum if max_{k,n}|E_n(k) − E_n(R·k)| is below this

_I6 = np.eye(_N_ORB, dtype=complex)
_SIGMA_X = np.array([[0, 1], [1, 0]], dtype=complex)
_SIGMA_Y = np.array([[0, -1j], [1j, 0]], dtype=complex)
_SIGMA_Z = np.array([[1, 0], [0, -1]], dtype=complex)
_S_FULL = {
    'x': np.kron(np.eye(3, dtype=complex), 0.5 * _SIGMA_X),
    'y': np.kron(np.eye(3, dtype=complex), 0.5 * _SIGMA_Y),
    'z': np.kron(np.eye(3, dtype=complex), 0.5 * _SIGMA_Z),
}
_ORBITAL_VECTORS = {
    'xz': np.array([-1.0, 0.0,  1.0], dtype=complex) / np.sqrt(2.0),
    'yz': np.array([-1j,  0.0, -1j ], dtype=complex) / np.sqrt(2.0),
    'xy': np.array([ 0.0, 1.0,  0.0], dtype=complex),
}
# ── Time reversal on the t2g ⊗ spin space ─────────────────────────────────────────────────────
_U_ORB = np.column_stack(list(_ORBITAL_VECTORS.values()))
_U_THETA_T2G = np.kron(_U_ORB @ _U_ORB.T, 1j * _SIGMA_Y)

# ── Full singlet/triplet Cooper basis and pair-symmetry sectors ────────────────────────────────
# B_alpha = sigma_alpha i sigma_y; alpha=0 is the pseudospin singlet and alpha=x,y,z are the three triplet d-vector components.
_PAULI4 = np.array([np.eye(2), _SIGMA_X, _SIGMA_Y, _SIGMA_Z], dtype=complex)
_PAIR_KRAMERS_MATRICES = np.einsum('aij,jk->aik', _PAULI4, np.array([[0.0, 1.0], [-1.0, 0.0]], dtype=complex))
_K_FROM_Z = np.einsum('xda,ybc->xyabdc', _PAULI4, _PAULI4).reshape(16, 16)
_THETA_AF = np.kron(_SIGMA_X.real, np.kron(np.eye(3), np.array([[0.0, -1.0], [1.0, 0.0]])))
_MIRRORS = {
    'mx': (np.diag([-1.0, 1.0]), np.diag([-1.0, 1.0, -1.0]), (0.0, 1.0, 0.0)),
    'my': (np.diag([1.0, -1.0]), np.diag([1.0, -1.0, -1.0]), (1.0, 0.0, 0.0)),
    'swap': (np.array([[0.0, 1.0], [1.0, 0.0]]),
             np.array([[0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]]),
             (math.sqrt(0.5), math.sqrt(0.5), 0.0)),
}
# p is the full pair parity under k -> -k (singlet +1, triplet -1). Sigma_d only splits a block when mx == my; the mixed-mirror labels below are components of Eg
_PAIR_SECTORS = ((1, 1, 1), (1, -1, -1),
                 (-1, 1, 1), (-1, -1, -1),
                 (-1, 1, -1), (-1, -1, 1),
                 (1, -1, 1), (1, 1, -1))
_SECTOR_D4H = {
    (1, 1, 1): ('A1g', 'B1g'),
    (1, -1, -1): ('B2g', 'A2g'),
    (-1, 1, 1): ('A2u', 'B2u'),
    (-1, -1, -1): ('B1u', 'A1u'),
    (-1, 1, -1): ('Eu', 'Eu'),
    (-1, -1, 1): ('Eu', 'Eu'),
    (1, -1, 1): ('Eg', 'Eg'),
    (1, 1, -1): ('Eg', 'Eg'),
}

_log_lock = _threading.Lock()

def _irrep_character(ff, n_probe: int = 9, seed: int = 7) -> tuple:
    """(t, mx, my) character of a form factor under G, MEASURED numerically from φ(g·k)/φ(k) at generic points (no hand-assigned labels that could be wrong)."""
    rng = np.random.default_rng(seed)
    kx = rng.uniform(-np.pi, np.pi, n_probe)
    ky = rng.uniform(-np.pi, np.pi, n_probe)
    base = np.asarray(ff(kx, ky), dtype=float)
    ok = np.abs(base) > 1e-6
    if not np.any(ok):
        raise ValueError("form factor vanishes at every probe point")
    out = []
    for gen in ((-1, 1, 1), (1, -1, 1), (1, 1, -1)):
        gx, gy = _g_apply(gen, kx, ky)
        ratio = np.asarray(ff(gx, gy), dtype=float)[ok] / base[ok]
        if not (np.all(np.abs(ratio - 1.0) < 1e-9) or np.all(np.abs(ratio + 1.0) < 1e-9)):
            raise ValueError("form factor is not a 1-D character of {E, T_Q} x D2h")
        out.append(int(np.sign(ratio[0])))
    return tuple(out)

def _g_apply(op: tuple, kx, ky):
    """Exact continuous-momentum action g·k = (mx·kx + s, my·ky + s), s = π for the T_Q-containing elements (no lattice rounding)."""
    t, mx, my = op
    sh = np.pi if t == -1 else 0.0
    return mx * kx + sh, my * ky + sh

def _as_moment_vector(M) -> np.ndarray:
    """Static order-parameter vector of length _N_MOM. A legacy intradoublet-only seed (length _N_PAIR_SECTORS) gets a zero interdoublet component."""
    M = np.array(M, dtype=float).reshape(-1)
    if M.size == _N_PAIR_SECTORS:
        M = np.append(M, 0.0)
    if M.size != _N_MOM:
        raise ValueError(f"M must have {_N_MOM} components {_MOM_NAMES}, got {M.size}")
    return M

def _scf_log(tag: str, msg: str, verbose: bool = True) -> None:
    """Thread-safe logger.  tag is left-padded to 18 chars so columns stay aligned."""
    if not verbose:
        return
    with _log_lock:
        print(f"[{tag:<18s}] {msg}", flush=True)

def _delta_branch_view(Delta_vec: np.ndarray) -> np.ndarray:
    """View the common gap vector as (inter-doublet branch, Kramers component, harmonic)."""
    return np.asarray(Delta_vec, dtype=complex).reshape(_N_GAP_BRANCHES, _N_PAIR_COMPONENTS, _N_IRREP)

def _delta_pack(branch_component_harmonic: np.ndarray) -> np.ndarray:
    """Flatten (branch, Kramers component, harmonic) in the unique fixed-orbital layout."""
    a = np.asarray(branch_component_harmonic, dtype=complex)
    return a.reshape(-1)

def _delta_flat_indices_for_branch(cols: np.ndarray, branch: int) -> np.ndarray:
    """Map branch-local (Kramers component, harmonic) coordinates to the flat gap vector."""
    cols = np.asarray(cols, dtype=int)
    return int(branch) * _N_BRANCH_IRREP + cols

def _delta_branch_norms(Delta_vec: np.ndarray) -> np.ndarray:
    """Root-sum-square over the four Kramers-matrix components: (2, N_irrep)."""
    return np.sqrt(np.sum(np.abs(_delta_branch_view(Delta_vec))**2, axis=1))

def _pair_sector_label(key: tuple) -> str:
    return f"(p{key[0]:+d},mx{key[1]:+d},my{key[2]:+d}) {'/'.join(dict.fromkeys(_SECTOR_D4H[key]))}"

def _bond_irrep_scales(irrep_names, irrep_ff, w_cls, irrep_d4h) -> np.ndarray:
    """Bond-class weighted Weiss-field scale per irrep, Σ_class w_class·(t_class/t)².

    A1g / B1g scale is set to 0 when either
      (a) φ̃ = Σ_δ η_δ c_δ e^{ik·δ} ≡ 0 (only diagonal / on-site bonds: no B1g function
          on that shell, e.g. cc, cc2, cc3, cc4, s), or
      (b) the channel has no σd partner in _PARTNER_PAIRS, so the actual TRW
          block built from it is 0 and a non-zero scale would be inconsistent.
    Weights are normalised to Σ|c_δ|² = 1, so an NN-only channel has scale 1."""
    n = _BOND_GRID
    k = 2.0 * np.pi * np.arange(n) / n
    KX, KY = np.meshgrid(k, k, indexing='ij')
    _m = np.arange(n)
    _m = np.where(_m > n // 2, _m - n, _m)
    DX, DY = np.meshgrid(_m, _m, indexing='ij')
    eta = np.sign(DX ** 2 - DY ** 2)
    ax = np.minimum(np.arange(n), n - np.arange(n))
    AX, AY = np.meshgrid(ax, ax, indexing='ij')
    lo, hi = np.minimum(AX, AY), np.maximum(AX, AY)
    cls = np.select(
        [(lo == 0) & (hi == 0), (lo == 0) & (hi == 1),
         (lo == 1) & (hi == 1), (lo == 0) & (hi == 2)],
        [0, 1, 2, 3], default=4,
    )
    scales = np.zeros(len(irrep_names), dtype=float)
    for i, name in enumerate(irrep_names):
        c = np.fft.fft2(np.broadcast_to(
            np.asarray(irrep_ff[name](KX, KY), dtype=float), KX.shape)) / n ** 2
        w = np.abs(c) ** 2
        w[w < 1e-20 * float(w.max())] = 0.0
        w_norm = w / max(float(w.sum()), 1e-300)
        s = float(np.array([w_norm[cls == t].sum() for t in range(5)]) @ w_cls)
        if irrep_d4h is not None and irrep_d4h[name] in ('A1g', 'B1g'):
            has_b1g_support = float(np.sum(np.abs(eta * c) ** 2)) > 1e-20 * max(float(w.sum()), 1e-300)
            has_partner = name in _PARTNER_PAIRS
            if not (has_b1g_support and has_partner):
                s = 0.0
        elif irrep_d4h is not None and irrep_d4h[name] in ('B2g', 'A2g'):
            s = 0.0
        scales[i] = s
    return scales

def _t2g_soc_cf_operators(lambda_soc: float, Delta_tetra: float, Delta_inplane: float = 0.0):
    """Build the 6-dim (3 t2g orbitals × 2 spin) SOC + crystal-field Hamiltonian and the operators needed to analyse it."""
    Lz = np.diag([1.0, 0.0, -1.0])
    Lp = np.array([[0, np.sqrt(2), 0], [0, 0, np.sqrt(2)], [0, 0, 0]], dtype=complex)
    Lm = Lp.T.conj()
    Lx = (Lp + Lm) / 2.0
    Ly = (Lp - Lm) / 2.0j
    I2 = np.eye(2, dtype=complex)
    
    H_SOC =  0.5 * lambda_soc * (np.kron(Lx, _SIGMA_X) + np.kron(Ly, _SIGMA_Y) + np.kron(Lz, _SIGMA_Z))
    # orbital operators embedded in the 6-dim spin space (⊗I2) — e.g. for the B1g operator Lx²−Ly².
    Lx_t2g = np.kron(Lx, I2)
    Ly_t2g = np.kron(Ly, I2)
    Lz_t2g = np.kron(Lz, I2)
    H_CF = (Delta_tetra * (Lz_t2g @ Lz_t2g) + Delta_inplane * (Lx_t2g @ Lx_t2g - Ly_t2g @ Ly_t2g))
    # L·S operator (Γ6 vs Γ7 identification via ⟨L·S⟩)
    LS_op = 0.5 * (np.kron(Lx, _SIGMA_X) + np.kron(Ly, _SIGMA_Y) + np.kron(Lz, _SIGMA_Z))
    return H_SOC + H_CF, Lx_t2g, Ly_t2g, Lz_t2g, LS_op

def _make_7b_eg_pair_basis(U_ord: np.ndarray, Lz_t2g: np.ndarray, check_c4: bool = True):
    """
    Construct the complete two-component Eg pairing basis in the Γ6-Γ7b Kramers-pair matrix space.
    P0 is the existing Γ6-Γ7b pairing matrix. P1 is obtained by applying the physical C4 rotation and removing the component parallel to P0.
    """
    P0 = np.array([[0.0, 1.0], [-1.0, 0.0]], dtype=complex)
    Jz = Lz_t2g + _S_FULL['z']

    # R = exp(-i*pi*Jz/2), evaluated spectrally.
    j_eval, j_vec = np.linalg.eigh(Jz)
    R_full = (j_vec * np.exp(-0.5j * np.pi * j_eval)) @ j_vec.conj().T

    # Rotation in the ordered Γ6 + Γ7a + Γ7b basis.
    R6 = U_ord.conj().T @ R_full @ U_ord

    R6_6 = R6[0:2, 0:2]
    R6_7b = R6[4:6, 4:6]

    # Pair matrix transformation: P -> R_Γ6 P R_Γ7b^T
    P0_rot = R6_6 @ P0 @ R6_7b.T
    alpha = (np.vdot(P0, P0_rot) / np.vdot(P0, P0))

    P1 = P0_rot - alpha * P0
    norm0 = np.linalg.norm(P0)
    norm1 = np.linalg.norm(P1)

    if norm1 < 1e-12:
        raise RuntimeError("The C4-rotated 7b pairing matrix is not linearly independent of the existing P0 matrix.")

    P1 *= norm0 / norm1
    # Remove numerical non-orthogonality once more.
    P1 -= ( np.vdot(P0, P1) / np.vdot(P0, P0)) * P0
    P1 *= norm0 / np.linalg.norm(P1)

    if check_c4:
        # For a C4-symmetric SOC+CF basis, R6 must not mix the three Kramers doublets.
        blocks = ((0, 2), (2, 4), (4, 6))
        offdiag = 0.0
        for i, (i0, i1) in enumerate(blocks):
            for j, (j0, j1) in enumerate(blocks):
                if i == j:
                    continue
                offdiag = max(offdiag,float(np.linalg.norm(R6[i0:i1, j0:j1])))

        if offdiag > 1e-8:
            raise RuntimeError("C4 does not preserve the individual " f"Kramers-doublet blocks: {offdiag:.3e}")

        basis = np.column_stack([P0.reshape(-1), P1.reshape(-1)])

        def _closure_residual(P):
            target = (R6_6 @ P @ R6_7b.T).reshape(-1)
            coeff, *_ = np.linalg.lstsq(basis, target, rcond=None)
            residual = np.linalg.norm(target - basis @ coeff)
            return float(residual / max(np.linalg.norm(target), 1e-30))

        r0 = _closure_residual(P0)
        r1 = _closure_residual(P1)
        if max(r0, r1) > 1e-9:
            raise RuntimeError("The generated Γ6-Γ7b pairing basis is not closed under C4: r0={r0:.3e}, r1={r1:.3e}")
    return (P0, P1)

# ── Slater–Koster structure of the effective t2g hopping through a bridging O 2p shell ───────────────────────────────────────────────────────────────────
# Orbital order of every 3-vector / 3×3 matrix here: (xz, yz, xy) = the order of _ORBITAL_VECTORS;  the O 2p orbitals are (p_x, p_y, p_z).
# In the t2g sector of a STRAIGHT bond every p–d path is π (the σ integral belongs to e_g and enters t2g only for tilted / buckled bonds), and for a bond along x only two of the three t2g orbitals have an O partner:
#     xz –(π)– p_z ,   xy –(π)– p_y ,   yz : no partner (δ-type)           →   y-bond: the C4 image (xz ↔ yz).
def _sk_pd_t2g(l: float, m: float, n: float, V_pds: float, V_pdp: float) -> np.ndarray:
    """E[i, a] = <p_i|H|d_a> (Slater–Koster 1954, Table I) for i = (x, y, z), a = (xz, yz, xy); (l, m, n) = direction cosines of the TM–O bond."""
    r3 = math.sqrt(3.0)
    E = np.zeros((3, 3))
    E[0, 0] = r3 * l * l * n * V_pds + n * (1.0 - 2.0 * l * l) * V_pdp      # p_x – d_zx
    E[0, 1] = r3 * l * m * n * V_pds - 2.0 * l * m * n * V_pdp              # p_x – d_yz
    E[0, 2] = r3 * l * l * m * V_pds + m * (1.0 - 2.0 * l * l) * V_pdp      # p_x – d_xy
    E[1, 0] = r3 * l * m * n * V_pds - 2.0 * l * m * n * V_pdp              # p_y – d_zx
    E[1, 1] = r3 * m * m * n * V_pds + n * (1.0 - 2.0 * m * m) * V_pdp      # p_y – d_yz
    E[1, 2] = r3 * m * m * l * V_pds + l * (1.0 - 2.0 * m * m) * V_pdp      # p_y – d_xy
    E[2, 0] = r3 * n * n * l * V_pds + l * (1.0 - 2.0 * n * n) * V_pdp      # p_z – d_zx
    E[2, 1] = r3 * n * n * m * V_pds + m * (1.0 - 2.0 * n * n) * V_pdp      # p_z – d_yz
    E[2, 2] = r3 * l * m * n * V_pds - 2.0 * l * m * n * V_pdp              # p_z – d_xy
    return E

def _fermi_function(ev: np.ndarray, kT: float) -> np.ndarray:
    arg = np.clip(ev / kT, -_FERMI_ARG_CLIP, _FERMI_ARG_CLIP)
    return 1.0 / (1.0 + np.exp(arg))

def _get_nambu_spinors(ec: np.ndarray):
    """
    Slice BdG eigenvector array into Nambu spinors per sublattice.
    Layout (matches _build_H_stack), full 6-level manifold — no downfolding:
        rows  0– 5 : particle A (Γ₆↑, Γ₆↓, Γ₇ₐ↑, Γ₇ₐ↓, Γ₇ᵦ↑, Γ₇ᵦ↓)
        rows  6–11 : particle B
        rows 12–17 : hole A
        rows 18–23 : hole B
    Returns uA, uB, vA, vB — each (N_k, _N_ORB, _N_BDG).
    """
    return ec[:, 0:_N_ORB, :], ec[:, _N_ORB:2*_N_ORB, :], ec[:, 2*_N_ORB:3*_N_ORB, :], ec[:, 3*_N_ORB:_N_BDG, :]

def _trw_form_factor(name: str, i_irr: int, Phi_k: np.ndarray) -> np.ndarray:
    """Form factor of the TRW operator Quad67_i · φ̃_i(k) · B1g_offdiag (term side only).

    A1g / B1g with a partner in _PARTNER_PAIRS → the σd partner (the J_B1g(Q) oddness must be compensated by the opposite σd parity of φ̃).
    A1g / B1g without a partner → 0: no matching term in _trw_dc_energy, and no B1g channel to soften on that bond shell.
    B2g / A2g / Eu → own form factor (covariant by construction)."""
    if _IRREP_D4H[name] in ('A1g', 'B1g'):
        if name in _PARTNER_PAIRS:
            return Phi_k[:, _IRREP_NAMES.index(_PARTNER_PAIRS[name])]
        return np.zeros_like(Phi_k[:, i_irr])
    return Phi_k[:, i_irr]

def _compute_pair_correlator(k_weights: np.ndarray, Phi_irrep_k: np.ndarray, ev: np.ndarray, ec: np.ndarray, kT: float, Delta_vec: np.ndarray, g_Delta_s: float, g_Delta_ad: float, g_Delta_bd: float, pair7b_basis: tuple, band_frames: Tuple[np.ndarray, np.ndarray, np.ndarray, dict], g_t: float = 1.0, return_parts: bool = False):
    """Anomalous source projected onto the fixed orbital inter-doublet pair basis.

    The same 12x12 templates define Delta(k), the full-BZ Cooper Gram and this
    derivative.  No normal-band frame or band label occurs in the gap coordinates.
    The optional intra/inter split is diagnostic only: a same-index combined
    signed-energy multiplet on the two Cooper legs is called intramultiplet.
    """
    frame_k, frame_m, _xi, info = band_frames
    f_all = _fermi_function(ev, kT)
    Ffull = -(ec[:, :2*_N_ORB, :] * f_all[:, None, :]) @ ec[:, 2*_N_ORB:, :].conj().transpose(0, 2, 1)
    templates = _pairing_templates(pair7b_basis)
    out_total = np.zeros((_N_GAP_BRANCHES, _N_PAIR_COMPONENTS, _N_IRREP), dtype=complex)
    out_intra = np.zeros_like(out_total)
    out_inter = np.zeros_like(out_total)
    g_blocks = [_gutzwiller_irrep_vector(g_Delta_s, _block_bond_gutzwiller(b, g_Delta_s, g_Delta_ad, g_Delta_bd), g_t) for b in range(_N_GAP_BRANCHES)]

    links_k = np.asarray(info['degenerate_link_k'], dtype=bool)
    links_m = np.asarray(info['degenerate_link_minus_k'], dtype=bool)
    groups_k = _degenerate_band_groups(links_k)
    groups_m = _degenerate_band_groups(links_m)
    A_intra = np.zeros_like(Ffull)
    for k in range(len(Ffull)):
        for Gp in groups_k[k]:
            for Gq in groups_m[k]:
                if Gp != Gq:
                    continue
                ids_p = np.asarray(Gp, dtype=int)
                ids_q = np.asarray(Gq, dtype=int)
                Up = frame_k[k][:, ids_p, :].reshape(2*_N_ORB, -1)
                Vq = frame_m[k][:, ids_q, :].reshape(2*_N_ORB, -1)
                P = Up @ Up.conj().T
                R = Vq.conj() @ Vq.T
                A_intra[k] += P @ Ffull[k] @ R
    A_inter = Ffull - A_intra

    for branch in range(_N_GAP_BRANCHES):
        gvec = g_blocks[branch]
        proj_total = np.einsum('kij,chij->kch', Ffull, templates[branch].conj(), optimize=True)
        proj_intra = np.einsum('kij,chij->kch', A_intra, templates[branch].conj(), optimize=True)
        proj_inter = np.einsum('kij,chij->kch', A_inter, templates[branch].conj(), optimize=True)
        wkphi = np.asarray(k_weights, dtype=float)[:, None] * np.asarray(Phi_irrep_k, dtype=float)
        pref = gvec / 8.0
        out_total[branch] = np.einsum('kh,kch,h->ch', wkphi, proj_total, pref, optimize=True)
        out_intra[branch] = np.einsum('kh,kch,h->ch', wkphi, proj_intra, pref, optimize=True)
        out_inter[branch] = np.einsum('kh,kch,h->ch', wkphi, proj_inter, pref, optimize=True)

    total_flat = _delta_pack(out_total)
    if not return_parts:
        return total_flat
    return {'total': total_flat, 'intraband': _delta_pack(out_intra), 'interband': _delta_pack(out_inter)}

def _interband_splitting_report(anom_parts: dict, D_out: np.ndarray, xi_normal: Optional[np.ndarray], kT: float) -> Dict[str, object]:
    """Branch-wise intramultiplet source share and normal-state level splittings."""
    def _frac(parts):
        a = np.asarray(parts, dtype=complex).reshape(_N_GAP_BRANCHES, _N_PAIR_COMPONENTS, _N_IRREP)
        d = np.asarray(D_out, dtype=complex).reshape(_N_GAP_BRANCHES, _N_PAIR_COMPONENTS, _N_IRREP)
        w = np.abs(d) ** 2
        num = np.sum(w * np.real(a * np.conj(d)), axis=(1, 2))
        den = np.sum(w * np.real(
            np.asarray(anom_parts['total']).reshape(_N_GAP_BRANCHES, _N_PAIR_COMPONENTS, _N_IRREP) * np.conj(d)), axis=(1, 2))
        return num, den
    num_i, den = _frac(anom_parts['intraband'])
    num_t, _ = _frac(anom_parts['total'])
    with np.errstate(invalid='ignore', divide='ignore'):
        frac_b = np.where(np.abs(den) > 1e-300, num_i / den, 0.0)
        frac_b = np.clip(np.nan_to_num(frac_b), 0.0, 1.0)
    split_med, split_p10 = np.nan, np.nan
    if xi_normal is not None:
        xi = np.asarray(xi_normal)
        if xi.shape[1] > 1:
            d_split = np.full(xi.shape[0], np.inf)
            for n in range(xi.shape[1]):
                for m in range(xi.shape[1]):
                    if m != n:
                        d_split = np.minimum(d_split, np.abs(xi[:, n] - xi[:, m]))
            finite = d_split[np.isfinite(d_split)]
            if finite.size:
                split_med, split_p10 = float(np.median(finite)), float(np.percentile(finite, 10))
    num_tot = float(np.sum(num_t))
    return {'intraband_frac': frac_b,
            'interband_frac': (float(np.clip(1.0 - float(np.sum(num_i)) / num_tot, 0.0, 1.0)) if abs(num_tot) > 1e-300 else float('nan')),
            'split_median': split_med, 'split_p10': split_p10,
            'total_weight': float(np.sum(np.abs(D_out) ** 2))}

def _degenerate_links(pair_energy: np.ndarray) -> np.ndarray:
    """links[k, ib] = True  <=>  signed doublet energies ib and ib+1 are unresolved at row k.

    A per-band boolean mask is NOT enough to recover multiplets: with doublets
    (0,1) degenerate and (2,3) degenerate but (1,2) split, the mask is True on
    bands 0..3 and a contiguous-run grouping would merge two physically distinct
    multiplets (with a different energy) into one.  The group boundaries live
    on the LINKS between neighbouring bands, so those are what is stored.
    """
    return np.abs(np.diff(pair_energy, axis=1)) < _BAND_DEGENERACY_TOL

def _links_to_mask(links: np.ndarray) -> np.ndarray:
    """Per-band mask (True = band belongs to some multiplet of size > 1) from the neighbour links."""
    links = np.asarray(links, dtype=bool)
    mask = np.zeros((links.shape[0], links.shape[1] + 1), dtype=bool)
    mask[:, :-1] |= links
    mask[:, 1:] |= links
    return mask

def _normal_band_frames_from_bdg(H_bdg: np.ndarray, verbose: bool = False) -> Tuple[np.ndarray, np.ndarray, np.ndarray, dict]:
    """Return signed-energy-ordered normal Kramers frames U_n(k), U_n(-k), xi_n(k).

    H_bdg must be assembled with Delta=0.  Its particle block is h(k), and
    its hole block is -h^T(-k).  The band label n is the ascending *signed*
    eigenvalue rank of h(k), grouped into Kramers pairs.  It is deliberately
    NOT the positive-BdG-energy rank (|xi|), which can exchange electron-like
    and hole-like sheets as k crosses a Fermi surface.

    Within an isolated Kramers pair the frame is gauge-dependent, but its
    rank-2 projector and every complete Kramers contraction are U(2)-invariant.
    Exact degeneracy between different Kramers pairs is treated as a larger
    degenerate subspace. The separate k and -k neighbour-link arrays in `info`
    identify those multiplets; consumers that need a frame must use the full
    2g-dimensional projector rather than selecting one arbitrary rank-2 plane.
    """
    H = np.asarray(H_bdg)
    h_k = H[:, :2*_N_ORB, :2*_N_ORB]
    h_m = -H[:, 2*_N_ORB:, 2*_N_ORB:].transpose(0, 2, 1)
    h_m = 0.5 * (h_m + h_m.conj().transpose(0, 2, 1))

    e_k, v_k = np.linalg.eigh(h_k)
    e_m, v_m = np.linalg.eigh(h_m)
    n_k = len(H)

    pair_k_all = e_k.reshape(n_k, _N_BAND_GAP, 2)
    pair_m_all = e_m.reshape(n_k, _N_BAND_GAP, 2)
    pair_k = pair_k_all.mean(axis=2)
    pair_m = pair_m_all.mean(axis=2)
    frame_k = v_k.reshape(n_k, 2*_N_ORB, _N_BAND_GAP, 2)
    frame_m = v_m.reshape(n_k, 2*_N_ORB, _N_BAND_GAP, 2)
    xi_k = pair_k
    xi_m = pair_m

    # A two-column frame is meaningful only if its Kramers pair is isolated from the neighbouring signed-energy pair.
    # The neighbour LINKS (not only the per-band mask) are kept: they alone fix where one multiplet ends and the next begins.
    link_k = _degenerate_links(pair_k)
    link_m = _degenerate_links(pair_m)
    deg_k = _links_to_mask(link_k)
    deg_m = _links_to_mask(link_m)
    degenerate_pair_mask = deg_k | deg_m

    split_k = float(np.max(np.abs(pair_k_all[:, :, 0] - pair_k_all[:, :, 1])))
    split_m = float(np.max(np.abs(pair_m_all[:, :, 0] - pair_m_all[:, :, 1])))
    # Compare signed band energies.  |xi_n| degeneracy of electron- and hole-like sheets is NOT a degeneracy of their normal-state projectors.
    pair_gap_k = np.min(np.abs(np.diff(np.sort(pair_k, axis=1), axis=1))) if _N_BAND_GAP > 1 else np.inf
    pair_gap_m = np.min(np.abs(np.diff(np.sort(pair_m, axis=1), axis=1))) if _N_BAND_GAP > 1 else np.inf
    pair_gap = float(min(pair_gap_k, pair_gap_m))
    mismatch = float(np.max(np.abs(xi_k - xi_m)))
    info = {'max_kramers_split': max(split_k, split_m),
            'min_signed_band_gap': pair_gap,
            'max_k_minus_minus_k_energy_mismatch': mismatch,
            'degenerate_pair_mask': degenerate_pair_mask,
            'degenerate_pair_mask_k': deg_k.copy(),
            'degenerate_pair_mask_minus_k': deg_m.copy(),
            'degenerate_link_k': link_k.copy(),
            'degenerate_link_minus_k': link_m.copy(),
            'xi_minus_k': xi_m.copy()}
    if verbose:
        if info['max_kramers_split'] > 2e-6:
            _scf_log('BAND-WARN', f"normal-state pair grouping: max within-doublet splitting={info['max_kramers_split']:.2e} eV; Kramers grouping may cross a non-Kramers pair")
        if pair_gap < _BAND_DEGENERACY_TOL:
            _scf_log('BAND-WARN', f"two distinct Kramers doublets approach the same SIGNED energy (min |xi_n-xi_m|={pair_gap:.2e} eV); use a combined degenerate projector there")
        if mismatch > 2e-5:
            _scf_log('BAND-WARN', f"k / -k signed-band mismatch={mismatch:.2e} eV; check normal-state inversion / AFM sewing symmetry")
    return frame_k, frame_m, xi_k, info

def _pairing_templates(pair7b_basis: tuple = None) -> np.ndarray:
    """Fixed 12x12 templates: (orbital pair block, Kramers matrix, harmonic).

    Orbital pair blocks (see _PAIR_BLOCK_DOUBLETS): the inter-doublet blocks
    Gamma6-Gamma7a, Gamma6-Gamma7b, Gamma7a-Gamma7b and the intra-doublet blocks
    Gamma6-Gamma6, Gamma7a-Gamma7a, Gamma7b-Gamma7b.  The C4-generated Eg partner of
    the old code is already contained in the four-dimensional 2x2 Kramers-matrix
    space of each block and is not a separate branch.

    For an inter-doublet block every (Kramers matrix, harmonic parity) combination
    is allowed: the antisymmetrisation F -+ F^T also fills the transposed orbital
    block.  For an intra-doublet block (left == right) the Pauli principle restricts
    the Kramers matrix: only the singlet I survives for p=+1 and only the triplets
    x,y,z for p=-1; the other combinations vanish identically.  These null templates
    stay in the (fixed-layout) gap vector but belong to no pair sector, carry no
    Cooper weight and are never populated.
    """
    templates = np.zeros((_N_GAP_BRANCHES, _N_PAIR_COMPONENTS, _N_IRREP, 2*_N_ORB, 2*_N_ORB), dtype=complex)
    orbital_pairs = _PAIR_BLOCK_DOUBLETS
    for branch, (left, right) in enumerate(orbital_pairs):
        for comp in range(_N_PAIR_COMPONENTS):
            B = _PAIR_KRAMERS_MATRICES[comp]
            for h, name in enumerate(_IRREP_NAMES):
                F = np.zeros((2*_N_ORB, 2*_N_ORB), dtype=complex)
                kind = _IRREP_KIND[name]
                if kind in ('onsite', 'nnn_diag', 'nnn_axis'):
                    for off in (0, _N_ORB):
                        F[off+2*left:off+2*left+2, off+2*right:off+2*right+2] = B
                elif kind == 'nn_AB':
                    F[2*left:2*left+2, _N_ORB+2*right:_N_ORB+2*right+2] = B
                    F[_N_ORB+2*left:_N_ORB+2*left+2, 2*right:2*right+2] = B
                else:
                    raise ValueError(f'Unsupported pair harmonic kind {kind!r}')
                templates[branch, comp, h] = F + F.T if _IRREP_PARITY[name] < 0 else F - F.T
    return templates

def _afm_covariance_residual(build_H, kpts: np.ndarray, Q: np.ndarray = None) -> Dict[str, float]:
    """Check  H(k + Q_AFM) = U_{T_Q} H(k) U_{T_Q}^dagger  for the BdG Hamiltonian.

    `build_H(kpts)` must return the full 24x24 BdG Hamiltonian at the given momenta.
    The identity is a property of the Hamiltonian, so it is tested in the normal state
    (Delta = 0) and without the staggered quadrupole source, which breaks the
    translation by construction.
    """
    Q = np.array([np.pi, np.pi]) if Q is None else np.asarray(Q, dtype=float)
    kq = np.column_stack(((kpts[:, 0] + Q[0]) % (2.0 * np.pi),
                          (kpts[:, 1] + Q[1]) % (2.0 * np.pi)))

    # Particle block: orbital sewing U; hole block: its conjugate (hole momenta negated). In the full BZ, the (pi,pi) shift maps A<->B with a relative
    # sign, so the sewing is diag(+1_A, -1_B): A-A/B-B blocks even, A-B odd under T_Q — matching the pairing-channel parity table (nn_AB odd; on-site, NNN even).
    U = np.zeros((2 * _N_ORB, 2 * _N_ORB), dtype=complex)
    U[:_N_ORB, :_N_ORB] = np.eye(_N_ORB)
    U[_N_ORB:, _N_ORB:] = -np.eye(_N_ORB)
    U_bdg = np.zeros((_N_BDG, _N_BDG), dtype=complex)
    U_bdg[:2 * _N_ORB, :2 * _N_ORB] = U
    U_bdg[2 * _N_ORB:, 2 * _N_ORB:] = U.conj()

    H0 = np.asarray(build_H(kpts))
    H1 = np.asarray(build_H(kq))
    res = H1 - U_bdg @ H0 @ U_bdg.conj().T
    scale = max(float(np.max(np.abs(H0))), _MATH_EPS)
    return {'max_abs_residual': float(np.max(np.abs(res))),
            'max_rel_residual': float(np.max(np.abs(res))) / scale,
            'n_k': int(len(kpts))}

def _degenerate_band_groups(links: np.ndarray) -> List[Tuple[Tuple[int, ...], ...]]:
    """Band-index groups for every k, from the neighbour LINKS (shape (n_k, n_band-1)).

    The rank-2 projector of a Kramers doublet that is degenerate with a neighbour is NOT
    gauge invariant: eigh may return any basis of the four-dimensional subspace, so the
    individual projectors (and the individual band amplitudes attached to them) are
    ill-defined there.  Only the projector of the whole cluster is.  A group is a maximal
    run of bands joined by consecutive True links; a band without any True link is a
    singleton.  Two degenerate pairs separated by a False link (e.g. doublets (0,1) and
    (2,3) on the magnetic zone boundary, link(1,2) = False) are two groups, never one.
    """
    if links.ndim != 2 or links.shape[1] != _N_BAND_GAP - 1:
        raise ValueError(
            f'_degenerate_band_groups needs neighbour links of shape (n_k, {_N_BAND_GAP - 1}); got {links.shape}. '
            'A per-band mask cannot separate adjacent multiplets: pass info[\'degenerate_link_k\'] / _degenerate_links(...)')
    n_k = links.shape[0]
    out: List[Tuple[Tuple[int, ...], ...]] = []
    singletons = tuple((b,) for b in range(_N_BAND_GAP))
    for k in range(n_k):
        lk = links[k]
        if not lk.any():
            out.append(singletons)
            continue
        groups: List[Tuple[int, ...]] = []
        start = 0
        for b in range(_N_BAND_GAP - 1):
            if not lk[b]:
                groups.append(tuple(range(start, b + 1)))
                start = b + 1
        groups.append(tuple(range(start, _N_BAND_GAP)))
        out.append(tuple(groups))
    return out

def _project_cooper_templates(frame_k: np.ndarray, templates: np.ndarray, frame_minus_k: np.ndarray) -> np.ndarray:
    """Project orbital pair templates between complete k and -k subspace frames.
    The frame width is unrestricted: an isolated Kramers doublet has width 2,
    while a combined g-doublet multiplet has width 2g.
    """
    return np.einsum('...pa,cpq,...qb->...cab', np.asarray(frame_k).conj(),
        np.asarray(templates), np.asarray(frame_minus_k).conj(), optimize=True)

def _project_one_body_operators(frame: np.ndarray, operators: np.ndarray) -> np.ndarray:
    """Project a stack of one-body operators onto a frame of arbitrary width."""
    return np.einsum('...pa,cpq->...caq', np.asarray(frame).conj(),  np.asarray(operators), optimize=True)

def _multiplet_pair_spin_basis(frame: np.ndarray, tau_candidates: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build a four-channel pair basis in a complete 2g-dimensional multiplet.

    The first channel is the time-reversal sewing (singlet-like) matrix.  Up to
    three traceless Hermitian matrices are obtained by projecting physical
    AFM-odd vertices into the multiplet.  For g>1 this is a selected four-channel
    closure, not the full antisymmetric (6 for d=4) / symmetric (10 for d=4) two-particle matrix space.
    """
    d = int(frame.shape[1])
    eye = np.eye(d, dtype=complex)
    spin = []
    for tau in tau_candidates:
        op = frame.conj().T @ tau @ frame
        op = 0.5 * (op + op.conj().T)
        op -= np.trace(op) * eye / d
        for prev in spin:
            op -= prev * (np.trace(prev.conj().T @ op).real / d)
        norm = np.sqrt(max(float(np.trace(op.conj().T @ op).real) / d, 0.0))
        if norm > 1e-12:
            spin.append(op / norm)
            if len(spin) == 3:
                break

    sigma = np.stack((eye, *spin))
    sewing = -frame.conj().T @ _THETA_AF @ frame.conj()
    pair_basis = np.stack((sewing, *(op @ sewing for op in spin)))
    left_basis = np.stack((eye, *(-sewing.conj().T @ op.T @ sewing for op in spin)))
    return sigma, pair_basis, left_basis

def _cooper_pair_susceptibility(xi_k: np.ndarray, xi_minus_q: np.ndarray, kT: float) -> np.ndarray:
    """Static Cooper bubble for a pair (n,k)+(m,-k).

        L_nm(k) = [1-f(xi_n(k))-f(xi_m(-k))]/[xi_n(k)+xi_m(-k)].

    The continuous limit at a vanishing denominator is -f'(xi), written as
    the average of f(1-f)/T at the two endpoints.  For n=m and xi(-k)=xi(k)
    this reduces to tanh(xi/2T)/(2xi), including the 1/(4T) limit at xi=0.
    """
    a = np.asarray(xi_k, dtype=float)
    b = np.asarray(xi_minus_q, dtype=float)
    if a.shape != b.shape:
        raise ValueError('the two Cooper-leg energy arrays must have the same shape')
    fa = _fermi_function(a, kT)
    fb = _fermi_function(b, kT)
    den = a + b
    num = 1.0 - fa - fb
    tol = max(1e-12, 1e-8 * float(kT))
    out = np.empty_like(den)
    regular = np.abs(den) > tol
    out[regular] = num[regular] / den[regular]
    out[~regular] = 0.5 * (fa[~regular] * (1.0 - fa[~regular])
                            + fb[~regular] * (1.0 - fb[~regular])) / float(kT)
    # The exact expression is non-negative; suppress only round-off-level negative values at nearly cancelling energies.
    return np.maximum(out, 0.0)

def _pair_component_balanced_selection(Delta_vec: np.ndarray, n_max: int) -> np.ndarray:
    """Round-robin selection across all orbital pair blocks and four Kramers components."""
    amp = np.abs(np.asarray(Delta_vec, dtype=complex))
    active = np.flatnonzero(amp > _MATH_EPS)
    if active.size == 0 or n_max <= 0:
        return np.zeros(0, dtype=int)
    n_bucket = _N_GAP_BRANCHES * _N_PAIR_COMPONENTS
    order = active[np.argsort(-amp[active])]
    buckets: Dict[int, List[int]] = {b: [] for b in range(n_bucket)}
    for i in order:
        branch = int(i) // _N_BRANCH_IRREP
        comp = (int(i) % _N_BRANCH_IRREP) // _N_IRREP
        buckets[branch * _N_PAIR_COMPONENTS + comp].append(int(i))
    selected, pos = [], {b: 0 for b in range(n_bucket)}
    while len(selected) < n_max:
        added = False
        for b in range(n_bucket):
            if len(selected) >= n_max:
                break
            if pos[b] < len(buckets[b]):
                selected.append(buckets[b][pos[b]])
                pos[b] += 1
                added = True
        if not added:
            break
    return np.sort(np.asarray(selected, dtype=int))

def _compute_B1g_quadrupole(k_weights, Phi_irrep_k, ev, ec, kT, B1g_op):
    """
    Particle-hole B1g transition densities.

    On-site / NNN: staggered sublattice combination (A-B)/2
    NN:            inter-sublattice bond correlator O_AB + O_BA
    """
    uA, uB, vA, vB = _get_nambu_spinors(ec)
    f_n  = _fermi_function(ev, kT)
    fbar = 1.0 - f_n

    B67_7a = np.asarray(B1g_op[0:2, 2:4], dtype=complex)
    B67_7b = np.asarray(B1g_op[0:2, 4:6], dtype=complex)

    def _diag(B_67, u7_A, v7_A, u7_B, v7_B):
        uA_ph = np.einsum('kan,ab,kbn->kn', uA[:, 0:2, :].conj(), B_67, u7_A)
        vA_ph = np.einsum('kan,ab,kbn->kn', vA[:, 0:2, :],      B_67.conj(), v7_A.conj())
        uB_ph = np.einsum('kan,ab,kbn->kn', uB[:, 0:2, :].conj(), B_67, u7_B)
        vB_ph = np.einsum('kan,ab,kbn->kn', vB[:, 0:2, :],      B_67.conj(), v7_B.conj())
        return uA_ph * f_n + vA_ph * fbar, uB_ph * f_n + vB_ph * fbar

    def _bond(B_67, u7_A, v7_A, u7_B, v7_B):
        uAB = np.einsum('kan,ab,kbn->kn', uA[:, 0:2, :].conj(), B_67, u7_B)
        uBA = np.einsum('kan,ab,kbn->kn', uB[:, 0:2, :].conj(), B_67, u7_A)
        vAB = np.einsum('kan,ab,kbn->kn', vA[:, 0:2, :],      B_67.conj(), v7_B.conj())
        vBA = np.einsum('kan,ab,kbn->kn', vB[:, 0:2, :],      B_67.conj(), v7_A.conj())
        return (uAB + uBA) * f_n + (vAB + vBA) * fbar

    Quad67 = np.zeros(_N_QUAD67, dtype=complex)

    u7A_a, v7A_a = uA[:, 2:4, :], vA[:, 2:4, :]
    u7B_a, v7B_a = uB[:, 2:4, :], vB[:, 2:4, :]
    u7A_b, v7A_b = uA[:, 4:6, :], vA[:, 4:6, :]
    u7B_b, v7B_b = uB[:, 4:6, :], vB[:, 4:6, :]

    for i_irr, name in enumerate(_IRREP_NAMES):
        if _is_nn_bond(name):
            bond_a = _bond(B67_7a, u7A_a, v7A_a, u7B_a, v7B_a)
            bond_b = _bond(B67_7b, u7A_b, v7A_b, u7B_b, v7B_b)
            raw_a = np.einsum('k,k,kn->', k_weights, Phi_irrep_k[:, i_irr], bond_a)
            raw_b = np.einsum('k,k,kn->', k_weights, Phi_irrep_k[:, i_irr], bond_b)
            Quad67[_IDX_7A_ARR[i_irr]] = raw_a / 4.0
            Quad67[_IDX_7B_ARR[i_irr]] = raw_b / 4.0
        elif _is_onsite(name) or _is_nnn_bond(name):
            aA, aB = _diag(B67_7a, u7A_a, v7A_a, u7B_a, v7B_a)
            bA, bB = _diag(B67_7b, u7A_b, v7A_b, u7B_b, v7B_b)
            raw_A_a = np.einsum('k,k,kn->', k_weights, Phi_irrep_k[:, i_irr], aA)
            raw_B_a = np.einsum('k,k,kn->', k_weights, Phi_irrep_k[:, i_irr], aB)
            raw_A_b = np.einsum('k,k,kn->', k_weights, Phi_irrep_k[:, i_irr], bA)
            raw_B_b = np.einsum('k,k,kn->', k_weights, Phi_irrep_k[:, i_irr], bB)
            Quad67[_IDX_7A_ARR[i_irr]] = (raw_A_a - raw_B_a) / 4.0
            Quad67[_IDX_7B_ARR[i_irr]] = (raw_A_b - raw_B_b) / 4.0
    return Quad67

def _uniform_bz_weights_2d(nx: int, ny: int) -> np.ndarray:
    """
    BZ integration weights for a 2D periodic endpoint=False k-grid →  dk = 2π/n.

    Convention: Σ_k w_k = 1  (normalised BZ average, not physical (2π)² measure).
    All callers use  Σ_k w_k f(k)  to compute a BZ average <f>_BZ directly.

    The correct rule for a PERIODIC function on an endpoint=False uniform grid is
    the UNIFORM (rectangular) rule, which converges exponentially for smooth
    periodic functions (Poisson summation / aliasing argument).

    Why NOT composite Simpson?
        Composite Simpson is designed for CLOSED intervals [a, b]. On a periodic
        BZ the pattern assigns different weights to the boundary points, breaking
        translational invariance and introducing a boundary-bias O((dk)²) per cell edge.
    """
    if nx <= 0 or ny <= 0:
        raise ValueError(f"Grid sizes must be positive: got {nx}, {ny}")
    n_total = nx * ny
    return np.full(n_total, 1.0 / n_total)

def _lehmann_kernel(f_k: np.ndarray, f_kQ: np.ndarray, E_k: np.ndarray, E_kQ: np.ndarray, eta: float, kT: float) -> np.ndarray:
    """
    Continuous (ω→0) Lehmann-weight particle-hole kernel, shared by every
    bubble in this file:
        |ΔE| ≫ η  →  Δf·ΔE / ΔE²   (standard particle-hole bubble)
        |ΔE| ≪ η  →  -f'           (Fermi-surface term, Taylor limit)
    f_k, E_k have shape (..., N_k, n_bands); f_kQ, E_kQ match them at k+q.
    Leading batch dimensions are preserved. Returns (..., N_k, n_bands, n_bands) before k-weighting.
    """
    df = f_k[..., :, None] - f_kQ[..., None, :]
    dE = E_kQ[..., None, :] - E_k[..., :, None]

    df_dE_k  = -f_k * (1.0 - f_k) / kT
    df_dE_kQ = -f_kQ * (1.0 - f_kQ) / kT
    df_dE_avg = 0.5 * (df_dE_k[..., :, None] + df_dE_kQ[..., None, :])

    df_safe = np.where(np.abs(df) > _FD_MASK_DF, df, 0.0)
    de_safe = np.where(np.abs(dE.real) > _FD_MASK_DE, dE.real, 0.0)
    return (df_safe * de_safe + (-df_dE_avg) * eta**2) / (de_safe**2 + eta**2)

def _apply_hop(bits, i, j):
    """Return (new_bits, sign) for h_i^† h_j, or None if forbidden."""
    if not ((bits >> j) & 1):       # source must be occupied
        return None
    if (bits >> i) & 1:             # target must be empty (Pauli)
        return None

    # Fermion sign from removing j ...
    sign = 1
    sign *= (-1) ** bin(bits & ((1 << j) - 1)).count("1")
    bits_after_ann = bits ^ (1 << j)
    sign *= (-1) ** bin(bits_after_ann & ((1 << i) - 1)).count("1")
    return bits_after_ann | (1 << i), sign

def _multiorbital_site_of(sp):
    """Map a spin-orbital index (0..17) of Single-particle Hamiltonian for the SOC/CF-aware d1-p-d2 superexchange cluster to (site, channel m, spin s)."""
    if sp < 6:
        return 'd1', sp // 2, sp % 2
    if sp < 12:
        return 'p', (sp - 6) // 2, (sp - 6) % 2
    return 'd2', (sp - 12) // 2, (sp - 12) % 2

def _kanamori_pairs(U: float, J: float) -> np.ndarray:
    """Full rotation-invariant Kanamori interaction (U' = U − 2J) of one t2g site on the 15 sorted spin-orbital pairs of the (Lz⊗spin) basis,
    built in the real (xz, yz, xy) basis (density-density + spin-flip + pair-hopping) and rotated with _U_ORB. Multiplets (E−U)/J: −3 (×9), −1 (×5), +2 (×1)."""
    u = np.zeros((3,) * 4)                                      # u[a,b,c,d] = ⟨ab|V|cd⟩ in real orbitals
    for a in range(3):
        u[a, a, a, a] = U
        for b in set(range(3)) - {a}:
            u[a, b, a, b], u[a, b, b, a], u[a, a, b, b] = U - 2.0 * J, J, J
    ul = np.einsum('ma,nb,pc,qd,abcd->mnpq', _U_ORB, _U_ORB, _U_ORB.conj(), _U_ORB.conj(), u)
    V = np.einsum('mnpq,ik,jl->minjpkql', ul, np.eye(2), np.eye(2)).reshape(6, 6, 6, 6)
    pr = list(itertools.combinations(range(6), 2))
    return np.array([[V[a, b, c, d] - V[a, b, d, c] for (c, d) in pr] for (a, b) in pr])

def _multiorbital_2hole_hamiltonian(t_pd, Delta_CT, H_soc_cf, U_dd, U_pp, J_H, T=None, W=None, T_dd=None):
    """
    2-hole Hamiltonian on the C(18,2)=153 Fock states of a d1–p–d2 cluster (t2g ⊗ spin per d site).
    Layout: d1 = 0..5, p = 6..11, d2 = 12..17; local index 2·m + s, m = 0,1,2 ↔ Lz = +1,0,−1, s = ↑,↓.

    T : (T1, T2) 6×6 d↔p hopping blocks. Default t_pd·1: three independent ligand modes, one per d spin-orbital (orbital-isotropic, preserves Jz).
        An explicit T is orbital-selective, so it dresses the d levels by −T T†/Δ_CT (≈ 0.12 eV ≫ λ_SOC): the bare d levels get +T T†/Δ_CT, i.e. H_soc_cf is the dressed single-ion
        crystal field (the Γ6/Γ7 doublets the cluster projects on stay its eigenstates; without this the reference space is not isolated).
    T_dd : 6×6 direct d1 ↔ d2 hopping Hamiltonian block (signed matrix element ⟨d2|H|d1⟩, Lz⊗spin basis), added to the ligand-mediated path in the same one-particle H. Default: none.
    W : 15×15 two-hole interaction of a d site. Default: density-density Kanamori in the Lz basis (U_dd; U_dd−3J_H / U_dd−2J_H for
        different orbitals with equal / opposite spin), spin-flip and pair-hopping omitted.  Ligand: same-mode density-density U_pp only.
    Returns (H, basis): 153×153 complex Hermitian, list of sorted index pairs.
    """
    H1 = np.zeros((3*_N_ORB, 3*_N_ORB), dtype=complex)
    H1[0:_N_ORB,   0:_N_ORB] = H_soc_cf
    H1[2*_N_ORB:3*_N_ORB, 2*_N_ORB:3*_N_ORB] = H_soc_cf
    H1[_N_ORB:2*_N_ORB, _N_ORB:2*_N_ORB] = Delta_CT * _I6
    explicit_T = T is not None
    T = (t_pd * _I6, t_pd * _I6) if T is None else T
    for blk, o in zip(T, (0, 2*_N_ORB)):
        H1[o:o + _N_ORB, _N_ORB:2*_N_ORB] = blk
        H1[_N_ORB:2*_N_ORB, o:o + _N_ORB] = blk.conj().T
        if explicit_T:
            H1[o:o + _N_ORB, o:o + _N_ORB] += blk @ blk.conj().T / Delta_CT
    if T_dd is not None:
        H1[2*_N_ORB:3*_N_ORB, 0:_N_ORB] = T_dd
        H1[0:_N_ORB, 2*_N_ORB:3*_N_ORB] = np.asarray(T_dd).conj().T
    H1 = 0.5 * (H1 + H1.conj().T)

    basis = list(itertools.combinations(range(3*_N_ORB), 2))
    idx_of = {st: i for i, st in enumerate(basis)}
    dim = len(basis)
    H = np.zeros((dim, dim), dtype=complex)

    for idx, (p_, q_) in enumerate(basis):
        bits = (1 << p_) | (1 << q_)
        H[idx, idx] += H1[p_, p_].real + H1[q_, q_].real

        site_p, m_p, s_p = _multiorbital_site_of(p_)
        site_q, m_q, s_q = _multiorbital_site_of(q_)
        if site_p == site_q:
            if site_p == 'p':
                if m_p == m_q:
                    H[idx, idx] += U_pp
            elif W is None:
                if m_p == m_q:
                    H[idx, idx] += U_dd                                  # same orbital → Pauli forces opposite spin
                else:
                    H[idx, idx] += (U_dd - 3.0 * J_H) if s_p == s_q else (U_dd - 2.0 * J_H)

        for source in (p_, q_):
            for target in range(3*_N_ORB):
                if target == source:
                    continue
                hij = H1[target, source]
                if abs(hij) < 1e-13:
                    continue
                res = _apply_hop(bits, target, source)
                if res is None:
                    continue
                new_bits, sign = res
                new_sp = tuple(sorted(i for i in range(3*_N_ORB) if (new_bits >> i) & 1))
                H[idx, idx_of[new_sp]] += hij * sign

    if W is not None:
        pr = list(itertools.combinations(range(_N_ORB), 2))
        for o in (0, 2*_N_ORB):
            for a, (pa, qa) in enumerate(pr):
                for b, (pb, qb) in enumerate(pr):
                    H[idx_of[(pa + o, qa + o)], idx_of[(pb + o, qb + o)]] += W[a, b]

    H = 0.5 * (H + H.conj().T)
    return H, basis

def _intra_doublet_kappa(H36, pairs, S_axis_full):
    """
    Return (physical-axis κ, full pseudospin c_ab) for each Kramers doublet.

    The d1d1 block is projected onto the Kramers-doublet subspace via the
    Bloch–des Cloizeaux effective Hamiltonian and expanded as
    H4 = Σ_ab c_ab σ_a⊗σ_b. The effective Kramers pseudospin is τ_a = σ_a/2,
    so the Heisenberg coupling acting on τ is J̃_ab = 4 c_ab. This is the
    non-singular object to carry into the exact plaquette and the pairing RPA.

    Separately, the collinear AFM Weiss field is parameterised by the physical selected-axis
    spin S_axis = s_eff n·σ. Its scalar coupling is κ_axis = 4 nᵀ c n / (4 s_eff²), obtained
    from the Wigner–Eckart relation. This avoids trying to invert a projected physical-spin
    tensor: e.g. a Γ7 Ising doublet can have rank-one projected S_x,y,z while its Kramers
    pseudospin still has all three Pauli components.
    """
    paulis = (_SIGMA_X, _SIGMA_Y, _SIGMA_Z)
    kappa_axis = np.zeros(len(pairs), dtype=float)
    c_tensors = np.zeros((len(pairs), 3, 3), dtype=float)
    for i, (name, D) in enumerate(pairs):
        U = np.column_stack((D['up'], D['dn']))
        W4 = np.column_stack([np.kron(U[:, a], U[:, b]) for a in range(2) for b in range(2)])
        H4 = W4.conj().T @ H36 @ W4
        c_tensor = np.array([
            [np.real(np.trace(np.kron(sa, sb) @ H4)) / 4.0 for sb in paulis]
            for sa in paulis
        ], dtype=float)
        # Inversion-symmetric two-site exchange has a reciprocal tensor.
        asym = np.linalg.norm(c_tensor - c_tensor.T)
        scale = max(float(np.linalg.norm(c_tensor)), 1e-12)
        if asym > 1e-7 * scale:
            _scf_log("RMFT-WARN", f"κ[{name}]: antisymmetric exchange part ||c-cᵀ||/||c||={asym/scale:.2e}; the present real-cosine bond kernel retains the symmetric part only.")
        c_tensor = 0.5 * (c_tensor + c_tensor.T)
        c_tensors[i] = c_tensor

        S_proj = U.conj().T @ S_axis_full @ U
        s_vec = np.array([0.5 * np.real(np.trace(sig @ S_proj)) for sig in paulis])
        s_eff = float(np.linalg.norm(s_vec))
        if s_eff < 1e-10:
            _scf_log("RMFT-WARN", f"kappa_superexchange_doublets[{name}]: vanishing physical spin projection along selected axis; κ_axis=0.")
            continue
        n = s_vec / s_eff
        kappa_axis[i] = 4.0 * float(n @ c_tensor @ n) / max(4.0 * max(s_eff, _S_EFF_FLOOR) ** 2, _WIGNER_ECKART_DIV_FLOOR)
        if s_eff < _S_EFF_FLOOR:
            _scf_log("RMFT-WARN", f"kappa_superexchange_doublets[{name}]: s_eff={s_eff:.4f} below floor {_S_EFF_FLOOR:.2f}; selected-axis Weiss κ is capped to avoid Wigner–Eckart divergence.")
    return kappa_axis, c_tensors

def _spin_exchange_matrix(H36: np.ndarray, operators: np.ndarray, gram_inv: np.ndarray) -> np.ndarray:
    H4 = np.asarray(H36).reshape(_N_ORB, _N_ORB, _N_ORB, _N_ORB)
    h = np.einsum('aik,bjl,klij->ab', operators, operators, H4, optimize=True).real
    J = gram_inv @ h @ gram_inv
    return 0.5 * (J + J.T)

def _cross_doublet_kappas(H36, G6, pairs, B1g_t2g):
    """
    Cross-doublet coefficient J_B1g of the Γ6↔Γ7a / Γ6↔Γ7b channels; the model multiplies it by B1g_op(i)·B1g_op(j).
    On the 8 states {|Γ6 a⟩₁|Γ7 b⟩₂} ∪ {|Γ7 a⟩₁|Γ6 b⟩₂} of the 36-state H_eff that product is M⊗M† with M = U6† B1g_t2g U7 (2×2, no fermionic sign), so
        J_B1g = Re Tr[(M⊗M†)† H_block] / ‖M‖_F⁴ ,   H_block = H36[Γ6Γ7 ← Γ7Γ6].
    Returns 0 for a Γ6↔Γ7 block below _B1G_BLOCK_MIN_FRAC·‖B1g_op‖_F² (selection rule).
    """
    U6 = np.column_stack((G6['up'], G6['dn']))
    B_norm2 = float(np.linalg.norm(B1g_t2g, 'fro') ** 2)
    kappas = np.zeros(len(pairs))
    for i, (D, _) in enumerate(pairs):
        U7 = np.column_stack((D['up'], D['dn']))
        M = U6.conj().T @ B1g_t2g @ U7
        T = np.kron(M, M.conj().T)
        t2 = float(np.real(np.vdot(T, T)))
        if np.linalg.norm(M, 'fro') ** 2 < max(_B1G_BLOCK_MIN_FRAC * B_norm2, _WIGNER_ECKART_DIV_FLOOR) or t2 <= 0.0:
            continue
        Wa = np.column_stack([np.kron(U6[:, a], U7[:, b]) for a in range(2) for b in range(2)])
        Wb = np.column_stack([np.kron(U7[:, a], U6[:, b]) for a in range(2) for b in range(2)])
        kappas[i] = float(np.real(np.vdot(T, Wa.conj().T @ H36 @ Wb))) / t2
    return kappas

def _build_H_AB_block(kx: np.ndarray, ky: np.ndarray, Tx_op: np.ndarray, Ty_op: np.ndarray, g_t: float) -> np.ndarray:
    """
    Vectorized, orbital-selective inter-sublattice hopping block:
        H_AB(k) = -2·g_t·[cos(kx)·Tx_op + cos(ky)·Ty_op]      shape (N_k, 6, 6)
    """
    cos_kx = np.cos(kx)[:, None, None]
    cos_ky = np.cos(ky)[:, None, None]
    return (-2.0 * g_t * (cos_kx * Tx_op[None, :, :] + cos_ky * Ty_op[None, :, :])).astype(complex)

def compute_and_log_hessian_diagnostics(target_doping: float, g_t: float, g_J: float, results: Dict[str, Optional[dict]], solvers: Dict[str, 'RMFT_Solver']):
    """
    Unified post-SCF Hessian diagnostics for ALL scenarios (ref / normal / SC_Q0).
    Per scenario (parallel):
      1. F_can — bulk-only mean-field F at the probe point
      2. Hessian (always, expensive) — beyond-MF F_bdg (authoritative), eigenvalues, and bulk-only F_bulk (for the cross-check).
      3. Inline reliability (_hessian_reliability): convergence, QCP status, positive curvature in the Hessian restricted to non-frozen coordinates,
         active-channel and mixed-amplitude stability, and stationarity in all free variables. Frozen coordinates are excluded from both curvature and gradient tests.
    """
    scenario_present = [n for n, r in results.items() if r is not None]
    if not scenario_present:
        return results

    # Coordinates fixed by scenario definition; excluded from constrained stability tests.
    _FROZEN = {'SC_Q0': ('Q',), 'normal': ('Delta',)}
    _ALL = ('ref', 'normal', 'SC_Q0')

    def _compute_one(name: str) -> Tuple[str, dict]:
        solver = solvers[name]
        res    = results[name]
        M         = np.asarray(res['M'], dtype=float)
        Q         = float(res['Q'])
        Delta_vec = np.asarray(res['Delta_vec'], dtype=complex)
        Quad67    = np.asarray(res['Quad67'], dtype=complex)
        mu        = float(res['mu'])
        V_JT_corr = float(res['V_JT_corr'])
        vertex_cache = res['vertex_cache']

        _, F_cluster, _, _, F_can = solver._make_vertex_params(target_doping, M, Q, Delta_vec, Quad67, mu, g_t, g_J, vertex_cache=vertex_cache)

        hess = {'F_bdg': float('nan'), 'F_bulk': float('nan'), 'eigenvalues': None, 'lambda_min': float('nan')}
        try:
            _probe_delta = (np.linalg.norm(Delta_vec) > _QQ_DELTA_THRESH)
            _hk = solver.compute_hessian(target_doping, M, Q, Delta_vec, Quad67, mu, g_t, g_J, V_JT_corr, 0.0, vertex_cache=vertex_cache, probe_all_delta=_probe_delta)
            hess = dict(_hk)
            for _key in ('F_bdg', 'F_bulk', 'lambda_min'):
                hess[_key] = float(_hk[_key])
        except Exception as e:
            hess['error'] = str(e)
        return name, {'F_can': F_can, 'hessian_result': hess, 'K_full': res.get('K_full')}

    with ThreadPoolExecutor(max_workers=min(3, len(scenario_present))) as pool:
        futures = {pool.submit(_compute_one, n): n for n in scenario_present}
        for fut in as_completed(futures):
            name = futures[fut]
            try:
                _, out = fut.result()
                results[name]['F_bulk']         = out['hessian_result']['F_bulk']
                results[name]['hessian_result'] = out['hessian_result']
                results[name]['F_can']          = out['F_can']
                results[name]['K_full']         = out['K_full']
            except Exception as e:
                results[name]['F_bulk']         = float('nan')
                results[name]['hessian_result'] = {'eigenvalues': None, 'error': str(e)}
                results[name]['F_can']          = float('nan')

    for name in scenario_present:
        ok, why = _hessian_reliability(results[name], results[name]['hessian_result'], frozen=_FROZEN.get(name, ()), k_full=results[name].get('K_full'), require_full_relax=True)
        results[name]['hess_ok']  = ok
        results[name]['hess_why'] = why

    _scf_log("HESS-DIAG", f"  {'scenario':<10s} {'F_bdg [eV]':>13s} {'lambda(full)':>12s} {'lambda(mixed)':>13s} {'|step|_max':>11s} {'status':>25s}")
    _scf_log("HESS-DIAG", "  " + "-" * 90)
    for name in scenario_present:
        r = results[name]
        _hr = r['hessian_result']
        eigs = _hr.get('eigenvalues')

        lmin = float(eigs[0]) if eigs is not None else float('nan')
        _lmix = float(_hr.get('full_amp_min_eig', float('nan')))
        _st_x = _hr.get('newton_step_x')
        _stmax = float(max(np.max(np.abs(_st_x)) if _st_x is not None else 0.0, _hr.get('full_amp_newton_step_max', 0.0)))
        status = ("✓ ok (partial)" if (r['hess_ok'] and (r.get('K_full') or {}).get('partial', True)) else "✓ ok") if r['hess_ok'] else f"✗ {r['hess_why']}"
        _scf_log("HESS-DIAG", f"  {name:<10s} {r['F_bdg']:>+13.6f} {lmin:>+12.4f} {_lmix:>+13.4e} {_stmax:>11.2e} {status:>25s}" )
        if 'full_amp_channels' in _hr:
            _scf_log("HESS-DIAG", f"  mixed (Re,Im) block over {len(_hr['full_amp_channels'])} channel(s) {_hr['full_amp_channels']}, omitted weight {_hr.get('full_amp_omitted_weight', 0.0):.1e}, gauge-mode curvature {_hr.get('full_amp_gauge_curvature', float('nan')):+.1e}")

    for name in scenario_present:                  # full-relaxation check: independent of the verdict below, it tests whether the SCF state is a true minimum of the full functional
        _kf = results[name].get('K_full')
        if _kf is None:
            continue
        if 'error' in _kf:
            _scf_log("HESS-WARN", f" {name}: full-relaxation check failed: {_kf['error']}")
            continue
        _scf_log("FULL-RELAX", f" {name:<8s}  (full-FD {_kf['K_frozen_full']:+.4f})  K_full_relaxed={_kf['K_full_relaxed']:+.4f} [{'well-defined' if _kf['well_defined'] else 'ALGEBRAIC — SCF state is not a true minimum of the full functional: ' + _kf['reason']}]  y: Δ{_kf['delta_channels']} Ξ{_kf['xi_channels']}")
        if 'Q' in _FROZEN.get(name, ()):
            _lam_relax = _kf['min_eig_yy']
            _relax_label = "relaxed (M,Δ,Ξ)"
        else:
            _lam_relax = _kf['min_eig_full']
            _relax_label = "joint (Q,M,Δ,Ξ)"

        _scf_log("FULL-RELAX", f" {_relax_label} Hessian lambda_min = {_lam_relax:+.3e} [{'PARTIAL check: ' if _kf.get('partial', True) else ''}{_kf.get('coverage', '')}]")
        _nm = list(_kf.get('grad_names', []))
        _gt, _gb, _gc = (np.asarray(_kf.get(k, []), dtype=float) for k in ('grad_total', 'grad_bulk', 'grad_cluster'))
        _ix = [i for i, n in enumerate(_nm) if 'Ξ' in n]
        if _ix:
            _j = max(_ix, key=lambda i: abs(_gt[i]))
            _scf_log("FULL-RELAX", f" Ξ closure: max|∂F_bulk/∂Ξ| = {np.max(np.abs(_gb[_ix])):.2e}   max|∂F_tot/∂Ξ| = {np.max(np.abs(_gt[_ix])):.2e} eV   (largest: {_nm[_j]}: bulk {_gb[_j]:+.2e}, cluster {_gc[_j]:+.2e}, total {_gt[_j]:+.2e})"
                f" [closing Ξ = ⟨Ô⟩ is stationarity of the BULK functional only]")

    # F_bulk ↔ F_can cross-check: both bulk-only via different code paths,
    _pairs = [(results[n].get('F_bulk'), results[n].get('F_can')) for n in scenario_present]
    _pairs = [(a, b) for a, b in _pairs if np.isfinite(a) and np.isfinite(b)]
    if _pairs:
        _dmax = max(abs(a - b) for a, b in _pairs)
        if _dmax > 1e-4:
            _scf_log("HESS-DIAG", f"  ⚠ |F_bulk(Hess) − F_can(cluster)| = {_dmax:.2e} eV  (should be ~0)")

    # --- Free-energy comparison (beyond-MF) + Q ratio ---
    if all(n in scenario_present for n in _ALL):
        en  = {n: results[n]['F_bdg']   for n in _ALL}
        rel = {n: results[n]['hess_ok'] for n in _ALL}

        _scf_log("FREE-ENERGY",
            f"  F_ref    = {en['ref']:+.6f} eV  {'✓' if rel['ref'] else '⚠ ' + results['ref']['hess_why']}")
        _scf_log("FREE-ENERGY",
            f"  F_normal = {en['normal']:+.6f} eV  "
            f"(ΔE = {(en['normal']-en['ref'])*1e3:+8.3f} meV)  {'✓' if rel['normal'] else '⚠ ' + results['normal']['hess_why']}")
        _scf_log("FREE-ENERGY",
            f"  F_SC_Q0  = {en['SC_Q0']:+.6f} eV  "
            f"(ΔE = {(en['SC_Q0']-en['ref'])*1e3:+8.3f} meV)  {'✓' if rel['SC_Q0'] else '⚠ ' + results['SC_Q0']['hess_why']}")
        _partial_any = any((results[n].get('K_full') or {}).get('partial', True) for n in _ALL)
        if not all(rel.values()):
            _scf_log("FREE-ENERGY", "  → comparison NOT trustworthy")
        elif en['ref'] < en['normal'] and en['ref'] < en['SC_Q0']:
            _scf_log("FREE-ENERGY", "  → SC+JT has the lowest free energy of the three compared states, and all scenario-constrained stability checks passed ✓"
                                    + ("  [PARTIAL stability coverage: " + "; ".join(f"{n}: {(results[n].get('K_full') or {}).get('coverage', 'full-relaxation check not run')}" for n in _ALL) + " — a minimum within the probed subspace, not a proof of stability or of a global ground state]" if _partial_any else ""))
        else:
            _scf_log("FREE-ENERGY", "  → SC+JT is NOT the lowest energy state ✗")
    return results

def _grid_sym_permutation(fs_pts: np.ndarray, op: str, fs_band_idx: np.ndarray) -> Tuple[np.ndarray, bool]:
    """
    Index permutation of a symmetry image of the FS sample.
    The symmetry operation acts on the full-BZ _NK x _NK momentum grid.

    Supported operations:
        'swap' : (kx, ky) -> ( ky, kx)
        'inv'  : (kx, ky) -> (-kx,-ky)
        'mx'   : (kx, ky) -> (-kx, ky)
        'my'   : (kx, ky) -> ( kx,-ky)

    For a band-resolved FS sample, fs_band_idx is part of the state key.
    This prevents different positive-energy Kramers doublets at the same momentum from being incorrectly identified as the same state.        
    """
    n_fs = len(fs_pts)
    step = 2.0 * np.pi / _NK
    ix = np.round((fs_pts[:, 0] + np.pi) / step).astype(np.int64) % _NK
    iy = np.round((fs_pts[:, 1] + np.pi) / step).astype(np.int64) % _NK

    # --- Apply the symmetry operation on the discrete grid ---
    if op == 'swap':
        jx, jy = iy, ix

    elif op == 'inv':
        jx = (-ix) % _NK
        jy = (-iy) % _NK
    elif op == 'mx':
        jx = (-ix) % _NK
        jy = iy
    else:  # op == 'my'
        jx = ix
        jy = (-iy) % _NK
    keys = ix * _NK + iy
    target_keys = jx * _NK + jy

    # Include the Kramers-doublet index in the state key
    band = fs_band_idx.astype(np.int64)
    if np.any((band < 0) | (band >= _N_ORB)):
        raise ValueError(f"fs_band_idx entries must be in [0, {_N_ORB - 1}]")
    # A state is uniquely identified by (kx-grid, ky-grid, band).
    keys = keys * _N_ORB + band
    target_keys = target_keys * _N_ORB + band

    # Reject ambiguous duplicate state keys
    if np.unique(keys).size != n_fs:
        return np.full(n_fs, -1, dtype=np.int64), False

    order = np.argsort(keys, kind='stable')
    sorted_keys = keys[order]
    pos = np.searchsorted(sorted_keys, target_keys)

    found = np.zeros(n_fs, dtype=bool)
    valid_rows = np.flatnonzero(pos < n_fs)
    found[valid_rows] = (sorted_keys[pos[valid_rows]] == target_keys[valid_rows])

    perm = np.full(n_fs, -1, dtype=np.int64)
    found_rows = np.flatnonzero(found)
    perm[found_rows] = order[pos[found_rows]]   #  is the row index of the symmetry image of row i. Missing or ambiguous images are marked by -1.

    # An incomplete image set is not a closed permutation.
    if not np.all(found):
        return perm, False

    # All entries are valid here because every transformed state was found. True only if every image exists in the sample and the resulting mapping is an exact involutive permutation.
    involution_ok = np.array_equal(perm[perm], np.arange(n_fs, dtype=np.int64))
    return perm, bool(involution_ok)

def _check_fs_closure(fs_pts: np.ndarray, fs_weights: np.ndarray, fs_band_idx: np.ndarray) -> Tuple[bool, np.ndarray, bool, bool, bool, bool, float, float]:
    """
    Closure of the FS sample (assumptions behind the odd-parity projections and the T_Q image terms of the sector kernel):
        closed_inv / closed_mx / closed_my : the sample is closed under k→−k / kx→−kx / ky→−ky;
        weight_sym  : weights are symmetric under k→−k AND the sample is a T_Q fundamental domain: no interior point has its T_Q image in the sample, every boundary point
                      (|kx|+|ky| = π) has it, with the same weight;
        weight_asym : largest relative violation of that weight symmetry (inf if the T_Q pairing itself fails).
    The interior must NOT be T_Q-closed: the sector kernel adds the images V(k_i − T_Q k_j) explicitly, a T_Q-closed interior would count every state twice.
    """
    if not np.all(np.isfinite(fs_band_idx)):
        raise ValueError("fs_band_idx contains non-finite values")
    if np.any((fs_band_idx < 0) | (fs_band_idx >= _N_ORB)):
        raise ValueError(f"fs_band_idx entries must be in [0, {_N_ORB - 1}]")
    
    perm_inv, closed_inv = _grid_sym_permutation(fs_pts, 'inv', fs_band_idx)
    _,        closed_mx  = _grid_sym_permutation(fs_pts, 'mx', fs_band_idx)
    _,        closed_my  = _grid_sym_permutation(fs_pts, 'my', fs_band_idx)
    perm_sw,  closed_sw  = _grid_sym_permutation(fs_pts, 'swap', fs_band_idx)
    step = 2.0 * np.pi / _NK

    # Convert the k coordinates to full-BZ grid indices.
    ix = np.round((fs_pts[:, 0] + np.pi) / step).astype(np.int64) % _NK
    iy = np.round((fs_pts[:, 1] + np.pi) / step).astype(np.int64) % _NK

    # T_Q = (π, π): shift both grid coordinates by N_K/2.
    tk = (((ix + _HALF_NK) % _NK) * _NK + (iy + _HALF_NK) % _NK) * _N_ORB + fs_band_idx
    keys = (ix * _NK + iy) * _N_ORB + fs_band_idx

    # Sort the sampled state keys to allow exact partner lookup.
    order = np.argsort(keys, kind='stable')
    sk = keys[order]
    # Locate each T_Q-transformed state key.
    pos = np.searchsorted(sk, tk)

    # Avoid out-of-range indexing for missing partners.
    pos_safe = np.minimum(pos, len(sk) - 1)
    found = (pos < len(sk)) & (sk[pos_safe] == tk)
    tq = np.where(found, order[pos_safe], -1).astype(np.int64)

    # Mask of the points on the diamond boundary |kx|+|ky| = π: T_Q maps this set onto itself in pairs (no fixed point); each partner carries weight ½.
    bdy = np.abs(np.abs(fs_pts[:, 0]) + np.abs(fs_pts[:, 1]) - np.pi) < _BDY_TOL
    tq_ok = bool(not np.any((tq >= 0) != bdy))
    if (not tq_ok) or (not closed_inv):
        weight_asym = float('inf')
    else:
        weight_asym = max(
            float(np.max(np.abs(fs_weights - fs_weights[perm_inv]))),
            float(np.max(np.abs(fs_weights[bdy] - fs_weights[tq[bdy]]))) if np.any(bdy) else 0.0
        )

    fs_boundary_frac = np.sum(fs_weights[bdy]) / max(float(np.sum(fs_weights)), 1e-300)
    return tq_ok, perm_sw, bool(closed_sw), bool(closed_inv), bool(closed_mx), bool(closed_my), float(weight_asym), float(fs_boundary_frac)

def _sc_gap_amplitude(res: dict) -> np.ndarray:
    if isinstance(res, dict):
        Delta_vec = res.get('Delta_vec')
        if Delta_vec is not None:
            return np.asarray(Delta_vec, dtype=complex)
    return np.zeros(_N_DELTA, dtype=complex)

def _moment_gauge_projector(J: np.ndarray, rel: float = 1e-3) -> np.ndarray:
    """Projector onto range(J) in the static-moment space.  Every Weiss field is h = J·M and the double counting is ½MᵀJM, so a moment combination in ker(J)
    enters no Hamiltonian and no energy: it is a redundant (gauge) coordinate along which F is exactly flat.  With the interdoublet moment included, J has such a
    null direction (|λ_J| ≲ 1e-3·max), and without this projection the Hessian shows a spurious λ_min ≈ −3e-4 eV ('saddle') that no tolerance is meant to absorb."""
    Js = 0.5 * (np.asarray(J, dtype=float) + np.asarray(J, dtype=float).T)
    w, V = np.linalg.eigh(Js)
    keep = np.abs(w) > rel * max(float(np.max(np.abs(w))), 1e-300)
    U = V[:, keep]
    return U @ U.T

def _stiffen_gauge(H: np.ndarray, P: np.ndarray) -> np.ndarray:
    """Hessian with the gauge block replaced by a stiff positive curvature (the first len(P) coordinates are the moments; further coordinates are untouched)."""
    H = np.asarray(H, dtype=float)
    n = P.shape[0]
    Hm = 0.5 * (H[:n, :n] + H[:n, :n].T)
    ref = max(float(np.max(np.abs(np.linalg.eigvalsh(Hm)))), 1e-6)
    out = H.copy()
    out[:n, :n] = P @ Hm @ P + ref * (np.eye(n) - P)
    if H.shape[0] > n:
        out[:n, n:] = P @ H[:n, n:]
        out[n:, :n] = H[n:, :n] @ P
    return 0.5 * (out + out.T)

def _fd_grad_hessian(F, x0: np.ndarray, eps: np.ndarray, F0: float = None, need_grad: bool = True) -> Tuple[float, Optional[np.ndarray], np.ndarray]:
    """
    Generic central finite-difference gradient and Hessian of a scalar function F: R^n -> R at x0,
    with independent per-component step sizes `eps`.

    Diagonal:      H[i,i] = (F(x0+e_i) - 2F0 + F(x0-e_i)) / eps_i^2                  (3-point stencil)
    Off-diagonal:  H[i,j] = (F(++) - F(+-) - F(-+) + F(--)) / (4 eps_i eps_j)        (4-point cross stencil)
    Gradient:      grad[i] = (F(x0+e_i) - F(x0-e_i)) / (2 eps_i)                     (shares the diagonal's Fp/Fm, no extra F-evals)

    This is the single numerical core shared by compute_dF_dM_and_hessian (n=_N_MOM, M-moments) and compute_hessian (n=_N_MOM+2, M+Q+|Δ|).
    Each caller only differs in how it builds the closure F(x) and in what it does with (grad, Hess) afterwards — the stencil arithmetic is shared.

    need_grad=False skips writing the gradient but costs no extra F-evaluations either way.
    """
    x0 = np.asarray(x0, dtype=float)
    n = x0.shape[0]
    if F0 is None:
        F0 = F(x0)
    grad = np.zeros(n, dtype=float) if need_grad else None
    Hess = np.zeros((n, n), dtype=float)

    for i in range(n):
        xp, xm = x0.copy(), x0.copy()
        xp[i] += eps[i]; xm[i] -= eps[i]
        Fp, Fm = F(xp), F(xm)
        if need_grad:
            grad[i] = (Fp - Fm) / (2.0 * eps[i])
        Hess[i, i] = (Fp - 2.0 * F0 + Fm) / eps[i]**2

    for i in range(n):
        for j in range(i + 1, n):
            xpp, xmm, xpm, xmp = x0.copy(), x0.copy(), x0.copy(), x0.copy()
            xpp[i] += eps[i]; xpp[j] += eps[j]
            xmm[i] -= eps[i]; xmm[j] -= eps[j]
            xpm[i] += eps[i]; xpm[j] -= eps[j]
            xmp[i] -= eps[i]; xmp[j] += eps[j]
            val = (F(xpp) - F(xpm) - F(xmp) + F(xmm)) / (4.0 * eps[i] * eps[j])
            Hess[i, j] = Hess[j, i] = val
    return F0, grad, Hess

def _newton_step_psd(H: np.ndarray, g: np.ndarray, rel_floor: float = 1e-9, abs_floor: float = 0.0) -> np.ndarray:
    """Newton step −H⁺g inside the strictly positive-curvature subspace of the symmetric H. Modes with λ ≤ rel_floor·max|λ| (zero modes, saddle directions) are excluded:
    along them there is no minimum to step to (a negative curvature is reported by the caller as a saddle)."""
    H = 0.5 * (np.asarray(H, dtype=float) + np.asarray(H, dtype=float).T)
    w, V = np.linalg.eigh(H)
    keep = w > max(rel_floor * max(float(np.max(np.abs(w))), 1e-300), abs_floor)
    if not np.any(keep):
        return np.zeros_like(g, dtype=float)
    return -(V[:, keep] * (1.0 / w[keep])) @ (V[:, keep].T @ np.asarray(g, dtype=float))

def _mixed_amplitude_stability(H: np.ndarray, g: np.ndarray, gauge: Optional[np.ndarray], step_tol: float) -> dict:
    """
    Stability data of the FULL mixed second-derivative matrix H (and gradient g) of F in the real coordinates x = (Re Δ_i, Im Δ_i) of the selected active gap amplitudes.

    A positive diagonal (per-channel) curvature does not make H positive: for F = x² + y² + 4xy both diagonal curvatures are +2 while eig(H) = (−2, 6), the anti-phase direction is unstable.
    The global U(1) phase rotation (direction `gauge` = d(e^{iθ}Δ)/dθ) is an exact zero mode of the gauge-invariant F and is projected out, H and g are restricted to its orthogonal complement.
    Returns the eigenvalues of the reduced H, its minimum, the gauge-mode curvature (≈ 0 if the selection is complete), the gradient norm and the Newton step predicted inside the positive-curvature subspace (stationarity: max|step| ≤ step_tol).
    """
    H = 0.5 * (np.asarray(H, dtype=float) + np.asarray(H, dtype=float).T)
    g = np.asarray(g, dtype=float)
    n = H.shape[0]
    gnorm = float(np.linalg.norm(gauge)) if gauge is not None else 0.0
    if gauge is not None and gnorm > 1e-300 and n > 1:
        gh = np.asarray(gauge, dtype=float) / gnorm
        Z = _null_space(gh[None, :])
        gauge_curv, gauge_grad = float(gh @ H @ gh), float(gh @ g)
    else:
        Z, gauge_curv, gauge_grad = np.eye(n), float('nan'), float('nan')
    Hz = Z.T @ H @ Z
    gz = Z.T @ g
    w = np.linalg.eigvalsh(0.5 * (Hz + Hz.T))
    step = Z @ _newton_step_psd(Hz, gz)
    return {
        'eigenvalues':     w,
        'min_eig':         float(w[0]),
        'gauge_curvature': gauge_curv,
        'gauge_gradient':  gauge_grad,
        'grad_norm':       float(np.linalg.norm(gz)),
        'newton_step_max': float(np.max(np.abs(step))) if step.size else 0.0,
        'step_tol':        float(step_tol),
        'stationary':      bool(float(np.max(np.abs(step))) <= step_tol) if step.size else True,
    }

def _branch_stability_state(stability: Optional[dict]) -> str:
    """Tc-scan branch stability ({'sc': {..., 'ok'}, 'normal': {...}}): 'unstable' if any check returned ok = False, 'verified' only if BOTH branches ran and returned True, else 'unverified' (unknown stability is never read as ok)."""
    oks = [(stability or {}).get(k, {}).get('ok') for k in ('sc', 'normal')]
    return 'unstable' if any(o is False for o in oks) else 'verified' if all(o is True for o in oks) else 'unverified'

def _hessian_reliability(res: dict, hess: dict, frozen: tuple = (), k_full: Optional[dict] = None, require_full_relax: bool = False) -> Tuple[bool, str]:
    """Verdict on a converged state in its FREE subspace (`frozen` ⊂ _HESS_NAMES: coordinates the scenario holds fixed, exempt from every curvature and gradient test; keys not computed are not tested).
    Accepted only if: the SCF converged and is not past the AFM QCP; the (M_d, Q, |Δ|) Hessian (M_d: the _N_MOM static moments) restricted to the free coordinates is positive and its Newton step is below tolerance in every free
    coordinate; with Δ free, the per-channel and mixed (Re, Im) amplitude curvatures are positive; and, given `k_full` (mandatory with `require_full_relax`), the full-relaxation check is well defined and
    its joint (Q, M, Δ, Ξ) block (relaxed block if Q is frozen) is positive."""
    if res.get('past_qcp') and (res.get('converged') or res.get('scf_iteration_converged')):
        return False, f"past QCP (det={res.get('det_afm_final', float('nan')):+.4f})"
    if not res.get('converged'):
        return False, "not converged"
    if hess.get('error'):
        return False, "Hessian failed"
    H_x = hess.get('hessian_x')
    if H_x is None:
        return False, "Hessian matrix missing"
    if bad := set(frozen) - set(_HESS_NAMES):
        return False, f"unknown frozen coordinate(s): {sorted(bad)}"
    free = [i for i, n in enumerate(_HESS_NAMES) if n not in frozen]
    Hf = np.asarray(H_x, dtype=float)[np.ix_(free, free)]
    Hf = 0.5 * (Hf + Hf.T)
    if free and np.linalg.eigvalsh(Hf)[0] < _HESS_NEG_TOL:
        return False, "saddle ((M, Q, |Δ|) Hessian in free subspace)"
    if 'Delta' not in frozen:
        for key, label in (('min_active_channel_curvature', 'per-channel'), ('full_amp_min_eig', 'mixed amplitude/phase')):
            if hess.get(key) is not None and float(hess[key]) < _HESS_NEG_TOL:
                return False, f"saddle ({label}: λ_min = {float(hess[key]):+.2e})"
    tol_x = hess.get('step_tol_x')
    if free and tol_x is not None:
        if hess.get('grad_x') is not None:
            step = _newton_step_psd(Hf, np.asarray(hess['grad_x'], dtype=float)[free])
        elif not frozen and hess.get('newton_step_x') is not None:
            step = np.asarray(hess['newton_step_x'], dtype=float)
        else:
            return False, "Newton-step data missing"
        for st, i in zip(step, free):
            if _HESS_NAMES[i] == 'Delta' and hess.get('delta_probe_off'):
                continue
            if abs(st) > float(tol_x[i]):
                return False, f"not stationary ({_HESS_NAMES[i]}: predicted Newton step {st:+.2e} > {float(tol_x[i]):.2e})"
    elif free and frozen:
        return False, "constrained Newton-step data missing"
    if 'Delta' not in frozen and float(hess.get('full_amp_newton_step_max', 0.0)) > float(hess.get('full_amp_step_tol', float('inf'))):
        return False, f"not stationary (amplitude block: predicted Newton step {hess['full_amp_newton_step_max']:.2e} > {hess['full_amp_step_tol']:.2e})"
    if k_full is None:
        return (not require_full_relax), ("full-relaxation check missing (stability not established)" if require_full_relax else "ok")
    if 'error' in k_full:
        return False, f"full-relaxation check failed: {k_full['error']}"
    if not k_full.get('well_defined', False):
        return False, f"full relaxation: {k_full.get('reason', 'not well-defined')}"
    if 'Q' not in frozen and float(k_full.get('min_eig_full', 0.0)) < _HESS_NEG_TOL:
        return False, f"saddle (joint Q–M–Δ–Ξ block: λ_min = {float(k_full['min_eig_full']):+.2e})"
    return True, f"ok [partial: {k_full.get('coverage', '')}]" if k_full.get('partial', True) else "ok"

def _hermitian_blocks(H: np.ndarray) -> Optional[list]:
    """
    Index sets of the diagonal blocks of a Hermitian matrix = connected components of the graph of its non-negligible elements (|H_ij| > _CLUSTER_BLOCK_TOL·max|H|); None if it is a single block.
    The 2×2-plaquette cluster Hamiltonian is NOT irreducible: every term of it (Weiss fields, JT, TRW, S^z-type bond exchange, B1g bond exchange) conserves a two-valued label of each site
    (τ_i = ±: {Γ6↑, Γ7a↑, Γ7b↓} vs {Γ6↓, Γ7a↓, Γ7b↑}, the sets the B1g operator connects), i.e. 2⁴ = 16 independent blocks of 3⁴ = 81 states instead of one 1296×1296 matrix.
    The blocks are DETECTED numerically, not assumed: with another Néel axis or a spin-flip term the graph stays connected and the caller diagonalises the full matrix.
    """
    amax = float(np.max(np.abs(H)))
    if not amax > 0.0:
        return None
    n_comp, labels = connected_components(coo_matrix(np.abs(H) > _CLUSTER_BLOCK_TOL * amax), directed=False)
    if n_comp <= 1:
        return None
    order = np.argsort(labels, kind='stable')
    return np.split(order, np.cumsum(np.bincount(labels))[:-1])

def _eigh_robust(A: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """np.linalg.eigh with the LAPACK-driver fallbacks (evr, ev) used for the cluster Hamiltonian."""
    try:
        return np.linalg.eigh(A)
    except np.linalg.LinAlgError:
        try:
            return _scipy_eigh(A, driver='evr')
        except np.linalg.LinAlgError:
            return _scipy_eigh(A, driver='ev')

def _eigvalsh_blocks(H: np.ndarray) -> np.ndarray:
    """Eigenvalues (ascending) of a Hermitian H, block by block when it is block diagonal."""
    blocks = _hermitian_blocks(H)
    if blocks is None:
        return np.linalg.eigvalsh(H)
    out = np.empty(H.shape[0], dtype=float)
    k = 0
    for b in blocks:
        out[k:k + b.size] = np.linalg.eigvalsh(H[np.ix_(b, b)]) if b.size > 1 else np.real(H[b[0], b[0]])
        k += b.size
    out.sort()
    return out

def _eigh_blocks(H: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """(eigenvalues ascending, eigenvectors as columns) of a Hermitian H, block by block when it is block diagonal; the block eigenvectors are embedded in the full space."""
    blocks = _hermitian_blocks(H)
    if blocks is None:
        return _eigh_robust(H)
    n = H.shape[0]
    evals = np.empty(n, dtype=float)
    evecs = np.zeros((n, n), dtype=H.dtype)
    k = 0
    for b in blocks:
        if b.size > 1:
            w, V = _eigh_robust(H[np.ix_(b, b)])
        else:
            w, V = np.real(H[b[0], b[0]]).reshape(1), np.ones((1, 1), dtype=H.dtype)
        evals[k:k + b.size] = w
        evecs[np.ix_(b, np.arange(k, k + b.size))] = V
        k += b.size
    order = np.argsort(evals, kind='stable')
    return evals[order], evecs[:, order]

def _lm_newton_step(H: np.ndarray, grad: np.ndarray, mu_lm: float) -> np.ndarray:
    """Levenberg–Marquardt Newton step −(H + μ_LM·1)⁻¹ g (−g/μ_LM if the damped matrix is singular)."""
    try:
        return -np.linalg.solve(H + mu_lm * np.eye(len(grad)), grad)
    except np.linalg.LinAlgError:
        return -grad / max(mu_lm, 1e-6)

def _lm_damping(lam_min: float, mu_base: float, scale: float, near_critical_mu: float = None) -> float:
    """
    Levenberg-Marquardt damping parameter μ_LM from the softest curvature eigenvalue λ_min of a Hessian, shared by the Q / M-channels / Δ_s,Δ_d Newton steps.

        λ_min ≫ 0  (deep stable minimum)      -> μ small          -> fast, lightly-damped Newton step
        λ_min ≈ 0  (flat / near a QCP)         -> μ = near_critical_mu or mu_base -> cautious step
        λ_min ≪ 0  (saddle / unstable)         -> μ = |λ_min| + mu_base -> guarantees a PD damped Hessian

    `scale` is the physical curvature scale that makes λ_min/scale dimensionless in the stable branch. `near_critical_mu` lets a caller override the flat-λ_min branch
    (the M-channel step reduces μ as |Δ| grows, to unfreeze once SC-AFM coupling turns on; Q and Δ use a plain mu_base there)
    """
    if lam_min > _MATH_EPS:
        return max(mu_base / (1.0 + lam_min / scale), mu_base * 0.1)
    elif lam_min < -_MATH_EPS:
        return abs(lam_min) + mu_base
    else:
        return mu_base if near_critical_mu is None else near_critical_mu

def _q_fd_step(Q: float) -> Tuple[float, float]:
    """Canonical central finite-difference step size for every derivative taken with respect to the B1g distortion Q."""
    h2 = _JT_FD_H2_BASE + _JT_FD_H2_QCOEF * Q**2
    return math.sqrt(h2), h2

def _mbz_deduplication(k_all: np.ndarray, Emin: np.ndarray, kT: float, k_weights: np.ndarray) -> np.ndarray:
    # For collinear AFM with Q_AFM=(π,π), k and k+Q_AFM are the same physical state. Keeping both corrupts K_dd because φ_d(k+Q) = -φ_d(k) → negative cross-term.
    ix_all = np.round((k_all[:, 0] + np.pi) * _NK / (2.0 * np.pi)).astype(int) % _NK
    iy_all = np.round((k_all[:, 1] + np.pi) * _NK / (2.0 * np.pi)).astype(int) % _NK
    code_all = (ix_all * _NK + iy_all).astype(np.int64)
    partner_code = (((ix_all + _HALF_NK) % _NK) * _NK + (iy_all + _HALF_NK) % _NK).astype(np.int64)

    order = np.argsort(code_all)
    code_sorted = code_all[order]
    pos = np.clip(np.searchsorted(code_sorted, partner_code), 0, len(code_sorted) - 1)
    partner_idx = order[pos]
    partner_idx = np.where(code_all[partner_idx] == partner_code, partner_idx, np.arange(len(code_all)))
    # At Q=0 (and near it) Emin[k] and Emin[partner_idx[k]] are degenerate to float precision
    dE_partner = Emin - Emin[partner_idx]
    combinatorial_mask = code_all < partner_code
    mbz_mask_k = np.where(np.abs(dE_partner) < _MBZ_DEGEN_FRAC * kT, combinatorial_mask, dE_partner < 0.0)
    # MBZ weight: zero the redundant half, then restore normalization; the MBZ is exactly half the full BZ, so doubling the surviving half preserves the integral.
    w_mbz = 2.0 * k_weights * mbz_mask_k.astype(float)
    return w_mbz[:, None, None]

def _pairing_basis_matrix(kx: np.ndarray, ky: np.ndarray) -> np.ndarray:
    """(len(kx), _N_IRREP) matrix stacking every basis form factor at each k-point, in _IRREP_NAMES order."""
    return np.stack([_IRREP_FF[name](kx, ky) for name in _IRREP_NAMES], axis=1)

def _is_onsite(name: str) -> bool:
    return _IRREP_KIND[name] == 'onsite'

def _is_nn_bond(name: str) -> bool:
    """Inter-sublattice (A–B / B–A) bond channel <=> T_Q-ODD form factor. These carry the B1g transverse Weiss field (TRW) in the inter-sublattice (A–B) block."""
    return _IRREP_KIND[name] == 'nn_AB'

def _is_nnn_bond(name: str) -> bool:
    """Diagonal (1,1) / axial (2,0) bond: even lattice parity, so it connects sites of the SAME sublattice (A–A / B–B block).
    The same-sublattice NNN / 3NN bonds also carry a TRW, but with a smaller amplitude (κ_nnn ≈ (t'/t)²·κ_NN) and in the A–A / B–B diagonal blocks"""
    return _IRREP_KIND[name] in ('nnn_diag', 'nnn_axis')

def _gutzwiller_irrep_vector(g_Delta_s: float, g_Delta_bond: float, g_Delta_nnn: float) -> np.ndarray:
    """
    Per-irrep Gutzwiller renormalisation, canonical _IRREP_NAMES order, for ONE Gamma6-Gamma7 channel group. The on-site 's' channel gets its own
    g_Delta_s; every NN-bond irrep (es, d, px, py) shares g_Delta_bond, since Gutzwiller / no-double-occupancy renormalisation depends on the pair's
    real-space range (on-site vs. nearest-neighbour bond), not on which symmetry channel a given bond amplitude belongs to -- exactly how the
    original 2-channel code already reused a single g_Delta_ad/g_Delta_bd for its one bond channel (d-wave).
    """
    g = np.empty(_N_IRREP, dtype=float)
    for i, name in enumerate(_IRREP_NAMES):
        if _is_onsite(name):
            g[i] = g_Delta_s
        elif _is_nnn_bond(name):
            g[i] = g_Delta_nnn
        else:
            g[i] = g_Delta_bond
    return g

def _block_bond_gutzwiller(branch: int, g_Delta_s: float, g_Delta_ad: float, g_Delta_bd: float) -> float:
    """Bond-type Gutzwiller factor of orbital pair block `branch`."""
    z = np.array([
        np.sqrt(g_Delta_s),
        g_Delta_ad / np.sqrt(g_Delta_s),
        g_Delta_bd / np.sqrt(g_Delta_s),
    ])
    left, right = _PAIR_BLOCK_DOUBLETS[branch]
    return float(z[left] * z[right])

def _block_gutzwiller_branch_vectors(g_Delta_s: float, g_Delta_ad: float, g_Delta_bd: float, g_t: float) -> np.ndarray:
    """(N_branch, N_branch_irrep): the block vectors tiled over the four Kramers-matrix components."""
    return np.stack([np.tile(_gutzwiller_irrep_vector(g_Delta_s, _block_bond_gutzwiller(b, g_Delta_s, g_Delta_ad, g_Delta_bd), g_t), _N_PAIR_COMPONENTS)
                     for b in range(_N_GAP_BRANCHES)])

def _moriya_damp_matrix(chi: np.ndarray, operator_gram: np.ndarray, Gamma: float, n_spin: Optional[int] = None) -> np.ndarray:
    """Apply a scalar Moriya mass in an orthonormal spin-operator basis.

    `chi` may contain only the spin block or the joint (spin,Q) block.  The
    operator Gram matrix fixes the metric of the 12 spin-transition channels;
    the Q coordinate, when present, is left in its own physical normalization.
    The Woodbury form updates spin–Q cross-correlations and χ_QQ consistently.
    """
    out = np.asarray(chi, dtype=float)
    out = 0.5 * (out + out.T)
    gram = np.asarray(operator_gram, dtype=float)
    n = gram.shape[0] if n_spin is None else int(n_spin)
    if gram.shape != (n, n) or out.shape[0] not in (n, n + 1) or out.shape[0] != out.shape[1]:
        raise ValueError('Moriya damping received incompatible susceptibility/Gram dimensions')
    if Gamma <= 0.0:
        return out

    ge, gv = np.linalg.eigh(0.5 * (gram + gram.T))
    gmax = max(float(np.max(ge, initial=0.0)), 1.0)
    keep = ge > 1e-12 * gmax
    if int(np.sum(keep)) != n:
        raise RuntimeError(
            f'RPA spin-operator Gram matrix is rank deficient ({int(np.sum(keep))}/{n}); '
            'cannot define a basis-independent Moriya damping'
        )
    g_sqrt = (gv * np.sqrt(ge)) @ gv.T
    g_inv_sqrt = (gv * (1.0 / np.sqrt(ge))) @ gv.T

    # Transform all spin rows/columns to the orthonormal operator basis.
    T = np.eye(out.shape[0], dtype=float)
    Ti = np.eye(out.shape[0], dtype=float)
    T[:n, :n] = g_inv_sqrt
    Ti[:n, :n] = g_sqrt
    chi_o = T @ out @ T.T
    chi_o = 0.5 * (chi_o + chi_o.T)

    # χ -> χ - χP(Γ⁻¹I + PᵀχP)⁻¹Pᵀχ.  For a spin-only block this is
    # exactly χ(1+Γχ)⁻¹; for (spin,Q), it also dresses χ_spin,Q and χ_QQ.
    chi_ss = chi_o[:n, :n]
    resolvent = np.eye(n, dtype=float) / float(Gamma) + chi_ss
    cross = chi_o[:, :n]
    try:
        correction = cross @ np.linalg.solve(resolvent, cross.T)
    except np.linalg.LinAlgError:
        correction = cross @ np.linalg.pinv(resolvent, rcond=1e-12) @ cross.T
    chi_damped_o = 0.5 * ((chi_o - correction) + (chi_o - correction).T)
    chi_damped = Ti @ chi_damped_o @ Ti.T
    return 0.5 * (chi_damped + chi_damped.T)

def _m2_weighted_J(J_q: np.ndarray, M: np.ndarray) -> float:
    J = np.asarray(J_q, dtype=float)
    m = np.asarray(M, dtype=float)
    if J.ndim == 2:
        den = float(m @ m)
        if den < 1e-24:
            return float(np.max(np.linalg.eigvalsh(0.5 * (J + J.T))))
        return float(m @ (0.5 * (J + J.T)) @ m / den)
    w = m ** 2
    if (not np.all(np.isfinite(w))) or float(np.max(np.abs(m))) < 1e-12:
        w = np.zeros_like(m)
        w[0] = 1.0
    return float(np.average(J, weights=w))

def _sector_basis_transforms(D: np.ndarray, g_t: float, g_Delta_s: float, g_Delta_d: float, V_JT_corr: float, vertex_cache: Optional[dict], branch: int = 0) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    FS-weighted eigenbasis and a stable repulsive-mode floor for one branch.

    Pairing modes are grouped by their (p,mx,my) pair character.  The p=+1
    sectors provide the p-even reference scale; triplet p=-1 modes use the
    same Q-independent floor rather than acquiring enormous stiffness when
    their channel support is weak.
    """
    g_ir = _gutzwiller_irrep_vector(g_Delta_s, g_Delta_d, g_t)
    g_vec = np.tile(g_ir, _N_PAIR_COMPONENTS)
    n = len(g_vec)

    if vertex_cache is None:
        V0 = float(V_JT_corr) * np.eye(n)
        V = V0 * np.sqrt(g_vec[:, None] * g_vec[None, :])
        S = np.eye(n)
        sector_of_channel = np.zeros(n, dtype=int)
    else:
        V_by_branch = vertex_cache.get('V_irrep_branch')
        S_by_branch = vertex_cache.get('S_irrep_branch')
        if V_by_branch is None or S_by_branch is None:
            V0 = np.asarray(vertex_cache['V_irrep'], dtype=complex)
            S = np.asarray(vertex_cache['S_irrep'], dtype=complex)
        else:
            V0 = np.asarray(V_by_branch[int(branch)], dtype=complex)
            S = np.asarray(S_by_branch[int(branch)], dtype=complex)
        V = V0 * np.sqrt(g_vec[:, None] * g_vec[None, :])
        sector_map = vertex_cache.get('branch_channel_sector')
        if sector_map is not None:
            sector_of_channel = np.asarray(sector_map, dtype=int)[int(branch)].copy()
        else:
            sector_of_channel = np.zeros(n, dtype=int)

    V = 0.5 * (np.asarray(V, dtype=complex) + np.asarray(V, dtype=complex).conj().T)
    V0 = 0.5 * (np.asarray(V0, dtype=complex) + np.asarray(V0, dtype=complex).conj().T)
    S = 0.5 * (np.asarray(S, dtype=complex) + np.asarray(S, dtype=complex).conj().T)
    if V.shape != (n, n) or S.shape != (n, n):
        raise ValueError(f'branch-{branch} pairing matrices must be {(n, n)}')

    s_diag = np.diag(S)
    mean_diag = max(float(np.mean(np.asarray(s_diag).real)), 1e-300)
    S_norm = S / mean_diag
    s, Us = np.linalg.eigh(S_norm)
    r = np.sqrt(np.maximum(s, _GRAM_RCOND * max(float(s[-1]), 1e-300)))
    T = (Us * r) @ Us.conj().T
    A = T @ V @ T
    A0 = T @ V0 @ T
    a, U = np.linalg.eigh(0.5 * (A + A.conj().T))

    # A missing sector label is kept in its own fallback block.
    if np.any(sector_of_channel < 0):
        sector_of_channel[sector_of_channel < 0] = len(_PAIR_SECTORS)
    block_of_mode = sector_of_channel[np.argmax(np.abs(U), axis=0)]
    amax_of_block = {
        int(block): float(np.max(np.abs(a[block_of_mode == block])))
        for block in np.unique(block_of_mode)
    }
    a_all = max(float(np.max(np.abs(a))), _MATH_EPS)
    even_amax = [amax_of_block[i] for i, key in enumerate(_PAIR_SECTORS) if key[0] > 0 and i in amax_of_block]
    A_even = max(even_amax) if even_amax else a_all
    A0 = max(float(np.max(np.abs(np.linalg.eigvalsh(0.5 * (A0 + A0.conj().T))))), _MATH_EPS)

    floor_per_mode = np.empty(n, dtype=float)
    for block, block_amax in amax_of_block.items():
        floor_per_mode[block_of_mode == block] = max(
            _V_REPULSIVE_FLOOR_FRAC * max(block_amax, A_even, _FLOOR_REF_MIN_REL * A0),
            _MATH_EPS)
    c2 = np.abs(U.conj().T @ (T @ np.asarray(D, dtype=complex))) ** 2
    return a, c2, floor_per_mode

def _sector_stiff_fraction(D: np.ndarray, g_t: float, g_Delta_s: float, g_Delta_d: float, V_JT_corr: float, vertex_cache: Optional[dict], branch: int = 0) -> Tuple[float, float]:
    """
    (weight of D on the non-attractive modes a <= floor, total weight of D) in the FS-weighted eigenbasis.
    The ratio is the fraction of |D|^2 that the repulsive/near-zero penalty 1/max(|a|, floor) of _sector_condensation_energy charges — 
    the part of the gap the vertex cannot support and the SCF  should not populate.
    """
    a, c2, floor = _sector_basis_transforms(D, g_t, g_Delta_s, g_Delta_d, V_JT_corr, vertex_cache, branch)
    return float(np.sum(c2[a <= floor])), float(np.sum(c2))

def _sector_condensation_energy(D: np.ndarray, g_t: float, g_Delta_s: float, g_Delta_d: float, V_JT_corr: float, vertex_cache: Optional[dict], branch: int) -> float:
    """
    Condensation-energy density Re[D^dag V^{-1} D] in the FS-weighted metric:
        E_cond = sum_m c2_m * stiff_m,   c2_m = |U^T T D|_m^2,   A = T V T = U diag(a) U^T.

    Per-mode stiffness (strictly positive => E_cond >= 0):
        attractive (a > floor):             1/a
        repulsive / near-zero (a <= floor): 1/max(|a|, floor)

    The attractive branch is the exact D^dag V^{-1} D, so the gap-equation fixed point is stationary along it.
    The repulsive stiffness only damps D in modes the vertex does not support
    """
    a, c2, floor = _sector_basis_transforms(D, g_t, g_Delta_s, g_Delta_d, V_JT_corr, vertex_cache, branch)
    stiff = 1.0 / np.where(a > floor, a, np.maximum(np.abs(a), floor))
    return float(np.sum(c2 * stiff))

def _condensation_energy(Delta_vec: np.ndarray, g_t: float, g_Delta_s: float, g_Delta_ad: float, g_Delta_bd: float, V_JT_corr: float, vertex_cache: Optional[dict]) -> float:
    """Branch-resolved Hubbard–Stratonovich energy in the fixed orbital pair basis."""
    D = _delta_branch_view(Delta_vec)
    return float(sum(_sector_condensation_energy(D[b].reshape(-1), g_t, g_Delta_s, _block_bond_gutzwiller(b, g_Delta_s, g_Delta_ad, g_Delta_bd),
                                                 V_JT_corr, vertex_cache, b) for b in range(_N_GAP_BRANCHES)))

def _econd_consistency(Delta_vec: np.ndarray, g_t: float, g_Delta_s: float, g_Delta_ad: float, g_Delta_bd: float, V_JT_corr: float, vertex_cache: Optional[dict]) -> Dict[str, float]:
    """
    How much does the positive damping of the repulsive modes change E_cond and its gradient at the given Δ?
        w_rep          : weight of Δ on the non-attractive modes (FS-weighted), relative to its total weight
        grad_ratio     : ‖spurious gradient along the repulsive modes‖ / ‖physical gradient along the attractive modes‖  (2√c2_m·(1/|a_m| − 1/a_m) vs 2√c2_m/a_m)
    If w_rep ≈ 0 the SCF fixed point is a stationary point of F_can in the exact sense; otherwise the regularised E_cond puts a spurious force on Δ (and, through g_i(Q), on Q).
    """
    out = {'E_reg': 0.0, 'E_exact': 0.0, 'w_rep': 0.0, 'grad_ratio': 0.0}
    w_rep = w_tot = g2_sp = g2_ph = 0.0
    Dbranches = _delta_branch_view(Delta_vec)
    for _branch, _gd in ((b, _block_bond_gutzwiller(b, g_Delta_s, g_Delta_ad, g_Delta_bd)) for b in range(_N_GAP_BRANCHES)):
        D = Dbranches[_branch].reshape(-1)
        out['E_reg']   += _sector_condensation_energy(D, g_t, g_Delta_s, _gd, V_JT_corr, vertex_cache, _branch)

        a, c2, floor = _sector_basis_transforms(D, g_t, g_Delta_s, _gd, V_JT_corr, vertex_cache, _branch)
        rep = a <= floor
        live = np.abs(a) > floor
        stiff = np.where(live, 1.0 / np.where(live, a, 1.0), 1.0 / floor)
        # The exact Hubbard–Stratonovich term Re[D† V⁻¹ D] in the FS-weighted eigenbasis: stiffness 1/a for EVERY mode with |a| > floor (repulsive modes included, 1/a < 0); only numerically null modes (|a| ≤ floor) keep the positive damping 1/floor.
        # This is the functional whose stationary points are exactly the solutions of the gap equation D = V·F(D), but it is a saddle along the repulsive modes — hence NOT used for the SCF Newton steps.
        out['E_exact'] += float(np.sum(c2 * stiff))

        w_rep += float(np.sum(c2[rep]))
        w_tot += float(np.sum(c2))
        g2_sp += float(np.sum(c2[rep & live] * (1.0 / np.abs(a[rep & live]) - 1.0 / a[rep & live]) ** 2))
        g2_ph += float(np.sum(c2[~rep] / a[~rep] ** 2))

    out['w_rep'] = w_rep / max(w_tot, 1e-300)
    out['grad_ratio'] = float(np.sqrt(g2_sp / max(g2_ph, 1e-300)))
    return out

def _q_active_weight(Delta_vec: np.ndarray) -> float:
    """L1 fraction in NN (Q-dependent Gutzwiller) channels, summed over the fixed orbital pair basis."""
    q_active = _gutzwiller_irrep_vector(0.0, 1.0, 0.0) > 0.5
    amps = np.abs(_delta_branch_view(Delta_vec))
    active = float(np.sum(amps[:, :, q_active]))
    total = float(np.sum(amps))
    return active / total if total > 1e-30 else 0.0

def _gram_factors(S, rcond=_GRAM_RCOND):
    """Rank-revealing Hermitian Gram decomposition."""
    S = 0.5 * (S + S.conj().T)
    eig, U = np.linalg.eigh(S)
    scale = max(float(eig[-1]), 1e-300)
    keep = eig > rcond * scale
    if not np.any(keep) or eig.size == 0:
        Z = np.zeros_like(S)
        return Z, Z.copy(), Z.copy(), 0, float('inf')
    Uk, sk = U[:, keep], eig[keep]
    S_pinv = (Uk / sk) @ Uk.conj().T
    S_inv_sqrt = (Uk / np.sqrt(sk)) @ Uk.conj().T
    S_sqrt = (Uk * np.sqrt(sk)) @ Uk.conj().T
    return S_pinv, S_inv_sqrt, S_sqrt, int(keep.sum()), float(sk[-1] / sk[0])

def _fixed_orbital_cooper_gram(frame_k: np.ndarray, frame_m: np.ndarray, xi_k: np.ndarray, xi_minus: np.ndarray, degenerate_link_k: np.ndarray, degenerate_link_minus_k: np.ndarray, templates: np.ndarray, Phi_irrep_k: np.ndarray, k_weights: np.ndarray, kT: float) -> Tuple[np.ndarray, float]:
    """Full-BZ Cooper Gram in the fixed orbital pair basis, including complete multiplets.

    The established interaction architecture keeps the distinct orbital-pair blocks
    (_PAIR_BLOCK_DOUBLETS) separate; the returned leading axis indexes those
    (4 Kramers matrices x 66 harmonics)-dimensional blocks.
    """
    core_keys = tuple(dict.fromkeys((_IRREP_KIND[n], _IRREP_PARITY[n]) for n in _IRREP_NAMES))
    core_index = np.asarray([core_keys.index((_IRREP_KIND[n], _IRREP_PARITY[n])) for n in _IRREP_NAMES], dtype=int)
    core_templates = np.empty((_N_GAP_BRANCHES, _N_PAIR_COMPONENTS, len(core_keys), 2*_N_ORB, 2*_N_ORB), dtype=complex)
    for branch in range(_N_GAP_BRANCHES):
        for comp in range(_N_PAIR_COMPONENTS):
            for ci, key in enumerate(core_keys):
                h = next(i for i, name in enumerate(_IRREP_NAMES) if (_IRREP_KIND[name], _IRREP_PARITY[name]) == key)
                core_templates[branch, comp, ci] = templates[branch, comp, h]
    link_k = np.asarray(degenerate_link_k, dtype=bool)
    link_m = np.asarray(degenerate_link_minus_k, dtype=bool)
    phi = np.asarray(Phi_irrep_k, dtype=float)
    w_all = np.asarray(k_weights, dtype=float)
    R = np.zeros((_N_GAP_BRANCHES, _N_BRANCH_IRREP, _N_BRANCH_IRREP), dtype=complex)
    flagged = np.any(link_k | link_m, axis=1)

    # (1) Rows without any unresolved multiplet: every group is a single Kramers doublet.  Vectorised over all such rows (identical algebra to the
    #     row-by-row loop below):   core_k = U_p(k)^dag T U_q*(-k),   R_b += sum_k (w_k L_pq(k)/8) C_k^dag C_k,   C = phi_h(k) * core.
    iso_rows = np.flatnonzero(~flagged & (w_all > 0.0))
    if iso_rows.size:
        n_iso = int(iso_rows.size)
        Uk, Vm, phi_i, w_i = frame_k[iso_rows], frame_m[iso_rows], phi[iso_rows], w_all[iso_rows]
        for branch in range(_N_GAP_BRANCHES):
            for p in range(_N_BAND_GAP):
                Tu = np.einsum('kpa,crpq->kcraq', Uk[:, :, p, :].conj(), core_templates[branch], optimize=True)
                for q in range(_N_BAND_GAP):
                    L = _cooper_pair_susceptibility(xi_k[iso_rows, p], xi_minus[iso_rows, q], kT)
                    scale = np.sqrt(np.maximum(w_i * L / 8.0, 0.0))
                    if not np.any(scale > 0.0):
                        continue
                    core = np.einsum('kcraq,kqb->kcrab', Tu, Vm[:, :, q, :].conj(), optimize=True)
                    C = (core[:, :, core_index] * phi_i[:, None, :, None, None]).reshape(n_iso, _N_BRANCH_IRREP, 4) * scale[:, None, None]
                    Cm = C.transpose(1, 0, 2).reshape(_N_BRANCH_IRREP, n_iso * 4)
                    R[branch] += Cm.conj() @ Cm.T

    # (2) Rows with unresolved multiplets: complete 2g-dimensional projectors at k and -k, energies averaged inside a group (< _BAND_DEGENERACY_TOL).
    flag_rows = np.flatnonzero(flagged & (w_all > 0.0))
    if flag_rows.size:
        groups_k = _degenerate_band_groups(link_k[flag_rows])
        groups_m = _degenerate_band_groups(link_m[flag_rows])
        for local, k in enumerate(flag_rows):
            wk = float(w_all[k])
            for Gp in groups_k[local]:
                ids_p = np.asarray(Gp, dtype=int)
                Up = frame_k[k][:, ids_p, :].reshape(2*_N_ORB, -1)
                ep = float(np.mean(xi_k[k, ids_p]))
                for Gq in groups_m[local]:
                    ids_q = np.asarray(Gq, dtype=int)
                    Vq = frame_m[k][:, ids_q, :].reshape(2*_N_ORB, -1)
                    eq = float(np.mean(xi_minus[k, ids_q]))
                    bubble = float(_cooper_pair_susceptibility(np.asarray([ep]), np.asarray([eq]), kT)[0])
                    if bubble <= 0.0:
                        continue
                    scale = math.sqrt(wk * bubble / 8.0)
                    for branch in range(_N_GAP_BRANCHES):
                        core = _project_cooper_templates(Up, core_templates[branch].reshape(-1, 2*_N_ORB, 2*_N_ORB), Vq).reshape(_N_PAIR_COMPONENTS, len(core_keys), Up.shape[1], Vq.shape[1])
                        C = (core[:, core_index] * phi[k][None, :, None, None]).reshape(_N_BRANCH_IRREP, -1) * scale
                        R[branch] += C.conj() @ C.T
    defect = float(max(np.linalg.norm(block - block.conj().T) / max(np.linalg.norm(block), 1e-30) for block in R))
    return 0.5 * (R + R.conj().transpose(0, 2, 1)), defect

def _full_bz_pair_cooper_gram(frame_k: np.ndarray, frame_m: np.ndarray, xi_k: np.ndarray, xi_minus: np.ndarray, degenerate_link_k: np.ndarray, degenerate_link_minus_k: np.ndarray, templates: np.ndarray, Phi_irrep_k: np.ndarray, k_weights: np.ndarray, kT: float) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Full-BZ Cooper metric on the common fixed-orbital gap basis.

    Every ordered pair of complete signed-energy multiplet subspaces at k and -k enters;
    no isolated rank-2 seed, gauge choice or unresolved-pair weight is discarded.
    """
    N_full, defect = _fixed_orbital_cooper_gram(frame_k, frame_m, xi_k, xi_minus, degenerate_link_k, degenerate_link_minus_k, templates, Phi_irrep_k, k_weights, float(kT))
    if defect > 2e-6:
        raise RuntimeError(f'Fixed-orbital full-BZ Cooper Gram is not Hermitian: relative defect={defect:.3e}')
    rank_by_branch, cond_by_branch, trace_by_branch = [], [], []
    min_eig = float('inf')
    for branch in range(_N_GAP_BRANCHES):
        block = 0.5 * (N_full[branch] + N_full[branch].conj().T)
        ev, U = np.linalg.eigh(block)
        if np.any(ev < 0.0):
            block = (U * np.maximum(ev, 0.0)) @ U.conj().T
            N_full[branch] = 0.5 * (block + block.conj().T)
            ev = np.maximum(ev, 0.0)
        keep = ev > _GRAM_RCOND * max(float(ev[-1]), 1e-300)
        rank_by_branch.append(int(np.sum(keep)))
        cond_by_branch.append(float(ev[-1] / ev[keep][0]) if np.any(keep) else float('inf'))
        trace_by_branch.append(float(np.trace(N_full[branch]).real))
        min_eig = min(min_eig, float(ev[0]))
    return N_full, {'rank_by_branch': tuple(rank_by_branch), 'cond_by_branch': tuple(cond_by_branch),
                    'trace_by_branch': tuple(trace_by_branch), 'minimum_eigenvalue': (0.0 if not np.isfinite(min_eig) else min_eig),
                    'max_response_hermiticity_defect': float(defect), 'max_metric_imaginary_ratio': float(max((float(np.max(np.abs(x.imag), initial=0.0)) / max(float(np.max(np.abs(x.real), initial=0.0)), 1e-300) for x in N_full), default=0.0)),
                    'degenerate_pair_rows': int(np.sum(np.any(degenerate_link_k | degenerate_link_minus_k, axis=1))),
                    'degenerate_cooper_weight_fraction': 0.0, 'multiplet_support_measure_zero': True}

def _physical_metric_vertex(S: np.ndarray, W: np.ndarray, N: np.ndarray, rcond: float = _GRAM_RCOND) -> np.ndarray:
    """Hermitian FS vertex regularised in the full-zone fixed-orbital Cooper metric."""
    S = 0.5 * (np.asarray(S, dtype=complex) + np.asarray(S, dtype=complex).conj().T)
    W = 0.5 * (np.asarray(W, dtype=complex) + np.asarray(W, dtype=complex).conj().T)
    N = 0.5 * (np.asarray(N, dtype=complex) + np.asarray(N, dtype=complex).conj().T)
    ne, NU = np.linalg.eigh(N)
    nmax = max(float(ne[-1]), 1e-300)
    n_keep = ne > rcond * nmax
    if not np.any(n_keep):
        return np.zeros((len(S), len(S)), dtype=complex)
    Uk, nk = NU[:, n_keep], ne[n_keep]
    N_inv_sqrt = (Uk / np.sqrt(nk)) @ Uk.conj().T
    N_inv_sqrt = 0.5 * (N_inv_sqrt + N_inv_sqrt.conj().T)
    S_white = N_inv_sqrt @ S @ N_inv_sqrt
    S_white = 0.5 * (S_white + S_white.conj().T)
    se, SU = np.linalg.eigh(S_white)
    smax = max(float(se[-1]), 1e-300)
    s_keep = se > max(float(rcond), float(_OFFSHELL_FS_SUPPORT_MIN)) * smax
    sk = se[s_keep]
    Y = N_inv_sqrt @ SU[:, s_keep]
    W_white = Y.conj().T @ W @ Y
    W_white /= sk[:, None] * sk[None, :]
    V = Y @ W_white @ Y.conj().T
    V = 0.5 * (V + V.conj().T)
    return V

def _basis(d):
    """Columns [up, dn] of a Kramers doublet as a 6×2 matrix."""
    return np.column_stack((d['up'], d['dn']))

def _get_G6_G7a_G7b(evals_soc, evecs_soc, LS_op, B1g_t2g):
    doublets = []

    for idx in (0, 2, 4):
        U = evecs_soc[:, idx:idx + 2]
        sz_vals, sz_vecs = np.linalg.eigh(U.conj().T @ _S_FULL['z'] @ U)
        if sz_vals[1] < 0:
            sz_vals, sz_vecs = sz_vals[::-1], sz_vecs[:, ::-1]
        states = U @ sz_vecs          # columns [dn, up] in physical Sz basis
        # T-adapted gauge: eigh returns every eigenvector with an arbitrary phase. Define |dn⟩ := Θ|up⟩ exactly, so that the pair operator
        #   c†_{a↑} c†_{b↓} − c†_{a↓} c†_{b↑} is a true pseudospin singlet with the same time-reversal convention for all orbitals.
        _partner = _U_THETA_T2G @ states[:, 1].conj()

        if abs(np.vdot(states[:, 0], _partner)) < 1.0 - 1e-8:
            raise RuntimeError("Θ|up⟩ is not the Sz-down state of the doublet: the time-reversal matrix does not match the t2g operators")

        states = np.column_stack((_partner, states[:, 1]))  # [dn := Θ|up⟩, up]
        v0 = evecs_soc[:, idx]
        doublets.append({
            'idx':    idx,
            'energy': float(evals_soc[idx]),
            'ls_val': float(np.real(v0.conj() @ LS_op @ v0)),
            'up':     states[:, 1],
            'dn':     states[:, 0],
            'sz_up':  float(np.real(sz_vals[1])),
            'sz_dn':  float(np.real(sz_vals[0])),
        })

    # Sort Γ6 / Γ7 according to the spin-orbit expectation value.
    doublets.sort(key=lambda d: d['ls_val'])
    G6, G7_candidates = doublets[0], doublets[1:]

    # Γ7a / Γ7b are defined by the direct Γ6–Γ7 B1g coupling.
    # Γ7b is retained explicitly because its finite matrix elements contribute to the virtual high-energy sums.
    U6 = _basis(G6)
    for d in G7_candidates:
        d['b1g_to_G6'] = float(np.linalg.norm(U6.conj().T @ B1g_t2g @ _basis(d)))
    G7_candidates.sort(key=lambda d: -d['b1g_to_G6'])
    G7a, G7b = G7_candidates
    return G6, G7a, G7b

def _fmt_amplitude_line(vec: np.ndarray, names: tuple, top_n: int = 4, active_thr: float = 1e-6, zero_thr: float = 1e-9, signed: bool = False) -> str:
    v = np.asarray(vec)
    if v.size == 0:
        return "<empty>"
    a = np.abs(v)
    idx = np.argsort(a)[::-1][:top_n]
    top = ", ".join((f"{names[i]}={np.real(v[i]):+.4f}" if signed else f"{names[i]}={a[i]:.4e}") for i in idx if a[i] > zero_thr)
    nact = int(np.sum(a > active_thr))
    parts = []
    parts.append(f"top{top_n}=[{top}]")
    parts.append(f"nact={nact}/{a.size}")
    return "  ".join(parts)

def _bracket_and_brentq(f: Callable[[float], float], center: float, half_width: float, n_expand: int=10, expand: float=2.0, additive: bool=False):
    """
    Bracket-expand around `center` until f changes sign, then brentq.
    Multiplicative expansion factor if additive=False, or additive increment per step if additive=True.
    Guaranteed-convergence fallback: expand a bracket around mu_center until the sign of density_error flips (n(μ) is monotonic in μ at fixed M,Q,Δ), then Brent.
    """
    lo, hi = center - half_width, center + half_width
    f_lo, f_hi = f(lo), f(hi)
    for _ in range(n_expand):
        if f_lo * f_hi <= 0.0:
            return brentq(f, lo, hi, xtol=_BRENTQ_TOL)
        if additive:
            lo -= expand
            hi += expand
        else:
            lo = center + (lo - center) * expand
            hi = center + (hi - center) * expand
        f_lo, f_hi = f(lo), f(hi)
    return None

def _leading_attractive_eig(w: np.ndarray) -> Tuple[int, float, bool]:
    """(index, Λ, complex) for the eigenvalues w of the linearised gap map. The static instability is λ = +1 (not |λ| = 1): Λ is the largest POSITIVE, numerically REAL eigenvalue, 0 if there is none (index = argmax Re then).
    complex: the eigenvalue of largest real part is not numerically real and its real part exceeds both Λ and _TC_LIN_COMPLEX_TOL, so Λ is not that mode and no Λ = 1 crossing may be read from it."""
    top = int(np.argmax(w.real))
    real_pos = np.flatnonzero((w.real > 0.0) & (np.abs(w.imag) <= _TC_LIN_COMPLEX_TOL * np.abs(w)))
    idx, lam = (int(real_pos[np.argmax(w.real[real_pos])]), float(w.real[real_pos].max())) if real_pos.size else (top, 0.0)
    return idx, lam, bool(w.real[top] > max(lam, _TC_LIN_COMPLEX_TOL))


@dataclass
class ModelParams:
    t_pd:             float      # eV    pd hybridisation integral
    t_prime_ratio:    float      # —     2nd-neighbor (diagonal, (1,1)-type) hopping ratio
    t_dprime_ratio:   float      # —     3rd-neighbor (axial, (2,0)-type) hopping ratio
    U_dd:             float      # —     Coulomb repulsion in d orbit, typ charge-transfer 10·t0
    lambda_soc:       float      # eV    atomic SOC λ t2g shell; determines Γ₆–Γ₇ splitting
    Delta_tetra:      float      # eV    tetragonal axial CF Δ_tet·Lz²; negative = z-compression;  Partial cancellation with SOC tunes Γ₆–Γ₇ gap independently of λ
    g_JT:             float      # eV/Å  Jahn–Teller electron–phonon coupling (B1g channel: Q·(Lx²-Ly²))  increasing g_JT beyond the SC-triggered window is risky, because spontaneous JT (G3[2,2] < 0) always precedes the RPA cross-channel divergence.
    K_lattice:        float      # eV/Å² bare lattice spring constant, B1g channel (phonon stiffness, no exchange);  K_lattice must satisfy: K_spont = g²/Δ_CF < K < g²/(0.05·π·t0) for SC-JT window (λ_JT > 0.05).
    g_Eg2:            float      # eV/Å  Jahn-Teller electron-phonon coupling, Eg,2 channel (Q_Eg2·(LyLz+LzLy));  Eg,2 is local (no hopping-renormalisation term, unlike B1g's t(Q) anisotropy).         
    K_lattice_Eg2:    float      # eV/Å² bare lattice spring constant, Eg,2 channel (independent stiffness from K_lattice)
    Delta_B1g_static: float      # eV    static B1g (x²-y²) crystal-field splitting, Δ_ip·(Lx²-Ly²); splits Γ₇→Γ₇a+Γ₇b.
    hybrid_scale:     float      #       above 4.0 assumes stronger covalency (the charge carriers would typically reside less than ~80% on the metal ion)
    Upp_ratio_bare:   float      #       the bare (without hybridization) U_pp / U_dd ratio varies between 0.2 and 2.0 for 3d-5d transition metals due to the spatial extent of the ligand orbital
    J_H_ratio:        float      #       Kanamori Hund's coupling for the virtual d^2 superexchange intermediate state
    Delta_CT:         float      # eV    charge-transfer gap (ZSA scale); sets scale for CT-insulator crossover
    M_eff:            float      # amu   it is a normal-mode reduced mass, weighted by how much each atom actually moves in that specific eigenmode), but for the B1g-type octahedral distortions this model targets, the metal ion is close to a symmetry-imposed node, so the mode is usually dominated by ligand motion
    kT:               float      # eV    emperature — keep kT < Tc to allow gap to open
    M_axis:           str        #       direction of the staggered (Néel) moment: 'x' | 'y' | 'z' (x, y ∥ the two Cu–O bond directions). The AFM Weiss field and the M observable use the doublet-projected spin S_axis.
    tol:              float
    V_ddpi:           float = 0.0   # eV    SIGNED direct d–d π hopping Hamiltonian matrix element of a straight NN bond (xz, xy on x; yz, xy on y). Its sign relative to the ligand-mediated path (−V_pdπ²/Δ_CT) sets the interference. 0 = no direct hopping.
    rho_dddelta_over_pi: float = 0.0  #  —   V_ddδ / V_ddπ (Harrison: −1/4); 0 = no ddδ

    def __post_init__(self):
        if self.M_axis not in ('x', 'y', 'z'):
            raise ValueError(f"M_axis must be 'x', 'y' or 'z', got {self.M_axis!r}")

        # ── 1. SOC + CF Hamiltonian and t2g operators ──────────────────────────
        H_soc_cf, Lx_t2g, Ly_t2g, Lz_t2g, LS_op = _t2g_soc_cf_operators(self.lambda_soc, self.Delta_tetra, self.Delta_B1g_static)
        evals_soc, evecs_soc = np.linalg.eigh(H_soc_cf)

        B1g_t2g  = Lx_t2g @ Lx_t2g - Ly_t2g @ Ly_t2g
        Eg2_t2g  = Ly_t2g @ Lz_t2g + Lz_t2g @ Ly_t2g
        mu_z_t2g = Lz_t2g + 2.0 * _S_FULL['z']

        # ── 2. Orbital vectors and their projectors in the spin⊗orbital basis ──
        I2 = np.eye(2, dtype=complex)
        P_orb = {name: np.kron(np.outer(u, u.conj()), I2) for name, u in _ORBITAL_VECTORS.items()}

        # ── 3. Kramers doublets: identify, order, warn ─────────────────────────
        G6, G7a, G7b = _get_G6_G7a_G7b(evals_soc, evecs_soc, LS_op, B1g_t2g)

        # Diagnostic cross-check vs. the |μz| criterion; disagreement flags the mixed CF/SOC regime.
        mu7 = [np.linalg.norm(_basis(d).conj().T @ mu_z_t2g @ _basis(d)) for d in (G7a, G7b)]
        if mu7[0] < mu7[1]:
            _scf_log("RMFT-WARN",
                f"⚠ Γ7a (B1g-coupling-sorted) has smaller |μz| than Γ7b: the two criteria disagree "
                f"(Δ_tetra/λ_SOC={self.Delta_tetra / max(self.lambda_soc, 1e-12):.2f}). "
                f"|Sz|: {abs(G7a['sz_up']):.4f} vs {abs(G7b['sz_up']):.4f}  "
                f"μz: {mu7[0]:.4f} vs {mu7[1]:.4f}  "
                f"B1g-to-Γ6: {G7a['b1g_to_G6']:.4f} vs {G7b['b1g_to_G6']:.4f}"
            )
        
        # ── 4. Ordered 6×6 basis: rotation + rotated operators ────────────────────
        doublets = (G6, G7a, G7b)
        # z-polarised ordered doublet basis Γ6⊕Γ7a⊕Γ7b in the t2g⊗spin space (T-adapted gauge: |↓⟩ = Θ|↑⟩)
        U_ord = np.column_stack([d[s] for d in doublets for s in ('up', 'dn')])
        self.U_ord = U_ord.copy()
        self.pair7b_basis = _make_7b_eg_pair_basis(U_ord, Lz_t2g, check_c4=( abs(self.Delta_B1g_static) < 1e-12 ))
        evals_ord = evals_soc[[d['idx'] + k for d in doublets for k in (0, 1)]]

        self.sz_op = np.array([d[s] for d in doublets for s in ('sz_up', 'sz_dn')], dtype=float)

        # ── 5. Doublet-projected spin operators S_x, S_y, S_z in the ordered Γ6⊕Γ7a⊕Γ7b basis ───
        # The static AFM ansatz carries _N_MOM physical moments along M_axis: the three intradoublet
        # moments (Γ6, Γ7a, Γ7b) AND the interdoublet spin S^{M_axis}. Their full _N_MOM×_N_MOM
        # exchange matrix is obtained by projecting the 12-channel RPA tensor onto these physical-spin
        # operators (exchange_weiss_tensor). The interdoublet moment must be a static order parameter
        # because the RPA softens in a direction that mixes τ^{M_axis}(Γ6) with S^{M_axis}_inter —
        # a direction the intradoublet moments alone cannot represent. The remaining interdoublet
        # components (transverse to M_axis) stay dynamic RPA/cluster channels.
        self.S_ops, self.S_ops_full = {}, {}
        for _ax, _Sf in _S_FULL.items():
            _S6 = U_ord.conj().T @ _Sf @ U_ord
            self.S_ops_full[_ax] = 0.5 * (_S6 + _S6.conj().T)
            _blk = np.zeros((_N_ORB, _N_ORB), dtype=complex)
            for _idx in _CHANNEL_ORB_IDX:
                _blk[np.ix_(_idx, _idx)] = _S6[np.ix_(_idx, _idx)]
            self.S_ops[_ax] = 0.5 * (_blk + _blk.conj().T)
        if not np.allclose(self.S_ops['z'], np.diag(self.sz_op), atol=1e-10):
            raise RuntimeError("block-diagonal projected S_z must equal diag(sz_op)")
        
        self.S_ops['z'] = np.diag(self.sz_op).astype(complex)   # use the EXACT diagonal (the numerical projection carries ~1e-16 round-off): M_axis='z' then reproduces the previous numerics bit for bit
        self.S_axis_op = self.S_ops[self.M_axis]            # physical selected-axis spin: Weiss field and M observable
        self.Tau_ops = {}
        for _ax, _sigma in zip(_SPIN_AXES, (_SIGMA_X, _SIGMA_Y, _SIGMA_Z)):
            _tau = np.zeros((_N_ORB, _N_ORB), dtype=complex)
            for _idx in _CHANNEL_ORB_IDX:
                _tau[np.ix_(_idx, _idx)] = 0.5 * _sigma
            self.Tau_ops[_ax] = _tau

        self.S_ops_inter = {}
        for _ax in _SPIN_AXES:
            _s_inter = self.S_ops_full[_ax].copy()
            for _idx in _CHANNEL_ORB_IDX:
                _s_inter[np.ix_(_idx, _idx)] = 0.0
            self.S_ops_inter[_ax] = _s_inter
        _tau_exchange_ops = []
        for _ax in _SPIN_AXES:
            for _idx in _CHANNEL_ORB_IDX:
                _op = np.zeros((_N_ORB, _N_ORB), dtype=complex)
                _op[np.ix_(_idx, _idx)] = self.Tau_ops[_ax][np.ix_(_idx, _idx)]
                _tau_exchange_ops.append(_op)
        # Static order-parameter operators O_d (d = Γ6, Γ7a, Γ7b: the S_axis block of that doublet; d = _I_M_INT: the interdoublet S^{M_axis}).
        # ⟨O_d⟩_stag = M_d and the Weiss field is Σ_d h_d O_d with h = J_weiss·M — the single definition shared by the Hamiltonian, the Nambu vertices and the exchange projection.
        self.M_ops = np.zeros((_N_MOM, _N_ORB, _N_ORB), dtype=complex)
        for _c, _idx in enumerate(_CHANNEL_ORB_IDX):
            self.M_ops[_c][np.ix_(_idx, _idx)] = self.S_axis_op[np.ix_(_idx, _idx)]
        self.M_ops[_I_M_INT] = self.S_ops_inter[self.M_axis]
        self.spin_exchange_ops = np.concatenate((np.stack(_tau_exchange_ops), np.stack([self.S_ops_inter[ax] for ax in _SPIN_AXES])))
        self.spin_exchange_ops_ed = np.stack([U_ord @ _op @ U_ord.conj().T for _op in self.spin_exchange_ops])
        _spin_gram = np.einsum('aij,bji->ab', self.spin_exchange_ops, self.spin_exchange_ops).real
        self.spin_exchange_gram = 0.5 * (_spin_gram + _spin_gram.T)
        self.spin_exchange_gram_inv = np.linalg.pinv(self.spin_exchange_gram, rcond=1e-12)

        if any(d['sz_up'] * d['sz_dn'] >= 0 for d in doublets):
            _scf_log("RMFT-WARN",
                "⚠ Sz diagonalisation returned same-sign partners: "
                + "  ".join(f"{name}: {d['sz_up']:+.4f},{d['sz_dn']:+.4f}"
                            for name, d in zip(('Γ6', 'Γ7a', 'Γ7b'), doublets))
                + ". Possible near-degenerate subspace."
            )

        self.Delta_CF = float(evals_ord[2] - evals_ord[0])   # Γ7a − Γ6 gap (JT-active)
        self.g7split  = float(evals_ord[4] - evals_ord[2])   # Γ7b − Γ7a splitting

        # B1g = Lx² − Ly² (JT-active); off-diagonal part separated out for convenience.
        self.B1g_op      = np.asarray(np.real(U_ord.conj().T @ B1g_t2g @ U_ord), dtype=float)
        self.B1g_offdiag = self.B1g_op - np.diag(np.diag(self.B1g_op))

        # Eg,2 = Ly Lz + Lz Ly (symmetrised); enforce exact Hermiticity against roundoff.
        eg2 = U_ord.conj().T @ Eg2_t2g @ U_ord
        self.Eg2_op = 0.5 * (eg2 + eg2.conj().T)

        # Orbital-selective hopping building blocks in the ordered subspace.
        orb_in_basis = {name: np.asarray(np.real(U_ord.conj().T @ P @ U_ord), dtype=float) for name, P in P_orb.items()}

        # Completeness: P_xz + P_yz + P_xy = 1 on the orbital triplet ⇒ sum = I6.
        _sum_A = orb_in_basis['xz'] + orb_in_basis['yz'] + orb_in_basis['xy']
        if not np.allclose(_sum_A, np.eye(6), atol=1e-8):
            _scf_log("RMFT-WARN", f"⚠ A_xz+A_yz+A_xy deviates from I6 (max|Δ|={np.max(np.abs(_sum_A - np.eye(6))):.2e})")

        # ── 6. Model parameters and the 2-hole Hamiltonian ─────────────────────
        self.t0       = self.t_pd ** 2 / self.Delta_CT
        self.t_prime  = self.t_prime_ratio  * self.t0      # t'/t, t''/t (and J2/J1 = (t'/t)², J3/J1) are relative to the ligand-mediated NN hopping t0 = t_pd²/Δ_CT, not to a direct-dd-modified NN hopping
        self.t_dprime = self.t_dprime_ratio * self.t0
        # FS k-points used in the vertex q-loop; resolves the d-wave node and B1g anti-nodal hot spots.
        self.thermal_fs_nat_size = _FS_NAT_MAX

        self.J2_over_J1 = self.t_prime_ratio  ** 2
        self.J3_over_J1 = self.t_dprime_ratio ** 2
        # Weight of the B1g transverse Weiss field (TRW) of every pairing channel relative to the NN-bond value J_B1g  The B1g⊗B1g exchange on a bond δ is ∝ (t_δ/t)² (the same bridge counting as J2/J1, J3/J1 above): NN 1, diagonal NNN (1,1) → (t'/t)², axial 3NN (2,0) → (t''/t)², bonds that carry no hopping in this model. The weight of a channel is the squared-amplitude average over the bond classes of its form factor.
        _w_cls = np.array([0.0, 1.0, self.J2_over_J1 * _TRW_FAR_SCALE, self.J3_over_J1 * _TRW_FAR_SCALE, 0.0])      # on-site | NN | NNN | 3NN | longer
        self.trw_irrep_scale = _bond_irrep_scales(_IRREP_NAMES, _IRREP_FF, _w_cls, _IRREP_D4H)
        self.Z_afm_eff  = _Z * (1.0 - self.J2_over_J1 - self.J3_over_J1)  # A1g multiplier from J2/J3 frustration for the longitudinal AFM Weiss field

        # Ligand coordination + weak-hybridisation limit for U_pp.
        z_O  = _Z / 2.0
        self.U_pp = (self.Upp_ratio_bare * self.U_dd) / (
            1.0 + z_O * self.t_pd ** 2 / (self.Delta_CT * (self.Delta_CT + self.U_dd)))
        self.J_H  = self.J_H_ratio * self.U_dd

        # ── 7. 2-hole cluster ED per bond direction, κ(Q) on a Q grid ────
        self._clu = dict(H_soc_cf=H_soc_cf, pairs=[('G6', G6), ('G7a', G7a), ('G7b', G7b)], G6=G6, B1g=B1g_t2g, W=_kanamori_pairs(self.U_dd, self.J_H), V36=None, iso_log=[])
        _Qg = np.linspace(-_KAPPA_Q_GRID_MAX, _KAPPA_Q_GRID_MAX, _KAPPA_Q_GRID_N)
        self._kappa_spline = CubicSpline(_Qg, np.array([self._cluster_kappas(q) for q in _Qg]))
        for _q in (-_KAPPA_Q_ISO_WARN, _KAPPA_Q_ISO_WARN):
            self._cluster_kappas(_q)
        _iso_bad = [b for b in self._clu['iso_log'] if b[2] < 0.5 or b[3] > 0.5 * b[2]]
        self.kappa_Q_max = min((abs(b[0]) for b in _iso_bad), default=_KAPPA_Q_ISO_WARN)
        if _iso_bad:
            _scf_log("RMFT-WARN", f"κ(Q): the 36-state d1d1 reference space is not isolated from |Q| = {self.kappa_Q_max:.2f} Å on (checked up to {_KAPPA_Q_ISO_WARN} Å; min P-weight of the selected states {min(b[2] for b in _iso_bad):.2f}, max rejected {max(b[3] for b in _iso_bad):.2f}); quasi-degenerate projection unreliable there.")
        self._clu['iso_log'] = None
        _k0 = self._kappa_Q(0.0)
        self.kappa_doublets_x, self.kappa_doublets_y = _k0[:3].copy(), _k0[3:6].copy()
        self.kappa_doublets = 0.5 * (self.kappa_doublets_x + self.kappa_doublets_y)
        self.c_tensors_x = _k0[6:33].reshape(_N_PAIR_SECTORS, 3, 3).copy()
        self.c_tensors_y = _k0[33:60].reshape(_N_PAIR_SECTORS, 3, 3).copy()
        self.kappa_tensors_x = 4.0 * self.c_tensors_x
        self.kappa_tensors_y = 4.0 * self.c_tensors_y
        self.kappa_cross = 0.5 * (_k0[60:62] + _k0[62:64])

        # ── 8. Orbital structure of the NN hopping: Slater–Koster, straight 180° TM–O–TM bond ────
        # Along an x-bond, only xz (via p_z) and xy (via p_y) have O-mediated π paths; yz is δ-type and has no O partner. The y-bond follows by C4 rotation (xz ↔ yz). Thus V_pdσ drops out entirely in the straight t2g geometry and there is no σ/π ratio to tune.
        # Effective hopping through one bridging O: T = −E(r1)ᵀ E(r2)  with r1 = (1, 0, 0), r2 = −r1 and orbital order (xz, yz, xy). Normalisation: w_par = 1, setting t0 = V_pdπ² / Δ_CT.
        # The resulting x-bond weights are (w_xz, w_yz, w_xy) = (1, 0, 1). SOC-mixed Γ6/Γ7 doublets can nevertheless hop along x through their xz and xy orbital components, including yz admixture.
        self.hop_w_par = 1.0
        weights = np.diag(-(_sk_pd_t2g(1.0, 0.0, 0.0, _SK_PDS_OVER_PDP, 1.0).T @ _sk_pd_t2g(-1.0, 0.0, 0.0, _SK_PDS_OVER_PDP, 1.0)))
        self.hop_w_diag = weights[2] / weights[0]

        # ── 9. Ligand-mediated π hopping  ─────────────────────
        # (t ∝ d^-7 under the B1g bond-length modulation) and direct d–d hopping are kept apart: the orbital weights are Q-INDEPENDENT (the bond stays straight, the direction cosines do not change),
        # and the direct dd hopping is Q-independent too (the JT mode moves the oxygens, the metal ions stay). W_y = S W_x S⁺ with S: P_xz ↔ P_yz is the exact C4 image, which makes (T_x(Q), T_y(Q)) B1g-covariant under Q → −Q.
        self.hop_Wpi_x = self.hop_w_par * orb_in_basis['xz'] + self.hop_w_diag * orb_in_basis['xy']
        self.hop_Wpi_y = self.hop_w_par * orb_in_basis['yz'] + self.hop_w_diag * orb_in_basis['xy']
        # Direct dd part, same signed V_ddπ, V_ddδ as in the cluster. The cluster's ligand path is the Schur element ⟨d2|H_eff|d1⟩ = +t0·W (odd p parity: V_pd(−r) = −V_pd(r)), the bulk writes it as Tx = +t0·W in
        # H_AB = −2 g_t [cos kx Tx + cos ky Ty] — a global sign of the NN hopping, immaterial on the bipartite lattice (the sublattice-B fermion gauge is reversed). The direct path must carry the SAME global sign: Tx_dd = +V_dd·P, so both paths add exactly as in the cluster.
        _V_dd = (self.V_ddpi, self.rho_dddelta_over_pi * self.V_ddpi)
        self.hop_Tdd_x = _V_dd[0] * (orb_in_basis['xz'] + orb_in_basis['xy']) + _V_dd[1] * orb_in_basis['yz']
        self.hop_Tdd_y = _V_dd[0] * (orb_in_basis['yz'] + orb_in_basis['xy']) + _V_dd[1] * orb_in_basis['xz']

        # ── 10. k-grid and cyclic-shift table for k+q on the 2π/_NK grid ────────
        assert _NK % 2 == 0, f"_NK={_NK} must be even for commensurate q_AFM=(π,π)"

        k_scf = np.linspace(-np.pi, np.pi, _NK, endpoint=False)
        KX_scf, KY_scf = np.meshgrid(k_scf, k_scf)
        self.k_points  = np.column_stack((KX_scf.ravel(), KY_scf.ravel()))
        self.N_k       = len(self.k_points)
        self.k_weights = _uniform_bz_weights_2d(_NK, _NK)

        # E(k+q)[i] = E(k)[shift_table[nx, ny, i]] for q = (nx, ny) · 2π/_NK.
        flat   = np.arange(self.N_k)
        kx_idx = flat %  _NK
        ky_idx = flat // _NK
        nx     = np.arange(_NK)[:, None, None]   # (_NK, 1, 1)
        ny     = np.arange(_NK)[None, :, None]   # (1, _NK, 1)
        self.shift_table = (
            ((ky_idx[None, None, :] + ny) % _NK) * _NK
        + ((kx_idx[None, None, :] + nx) % _NK)
        ).astype(np.int32)
    
    def get_gutzwiller_factors(self, target_doping: float) -> Tuple[float, float]:
        """
        g_t       = 2δ/(1+δ)         kinetic energy; → 0 at half-filling (Mott insulator)
        g_J       = 4/(1+δ)²         exchange enhancement; → 4 at half-filling (J = 4t²/U)

        For the d-channel: the B₁g pairing channel arises from virtual Γ₆↔Γ₇ transitions via  the superexchange tensor J_B1g ∝ (t_x² − t_y²)·η·τ_x  (≈ 2n·Q/d0 = 14·Q/d0 for the d^-7 hopping law).
        The renormalisation interpolates between Γ₇ decoupled (Δ_CF→∞ → g_Delta_ad → g_t) and Γ₆–Γ₇ degenerate (Δ_CF→0 → g_Delta_ad → g_J) 
        """
        abs_delta = max(abs(target_doping), 1e-6)
        g_t       = (_GW_G_T_NUMERATOR * abs_delta) / (1.0 + abs_delta)
        g_J       = _GW_G_J_PREFACTOR / ((1.0 + abs_delta) ** 2)
        return g_t, g_J
    
    def _cluster_kappas(self, Q: float) -> np.ndarray:
        """Flattened Weiss κ, three intradoublet c tensors, B1g cross terms, then the x/y 12×12 spin-transition tensors."""
        def _refvec(u_local, u_offset, v_local, v_offset):
            u = np.zeros(n_sp, dtype=complex); u[u_offset:u_offset + 6] = u_local
            v = np.zeros(n_sp, dtype=complex); v[v_offset:v_offset + 6] = v_local
            vec = np.array([u[i] * v[j] - u[j] * v[i] for (i, j) in basis], dtype=complex)
            return vec / np.linalg.norm(vec)

        c, out = self._clu, {}
        for ax in ('x', 'y'):
            sgn = 1.0 if ax == 'x' else -1.0
            bond_length = _BOND_LENGTH_D0 - sgn * float(Q)
            if bond_length <= 0.0:
                raise ValueError(f"unphysical {ax}-bond length {bond_length:.6g} Å at Q={Q}")
            
            # (d1, d2) ← O 2p hopping blocks (6×6) of a straight TM–O–TM bond: Slater–Koster π paths along the TM1→O unit vector (V_pdσ drops out for t2g).
            t = self.t_pd * (_BOND_LENGTH_D0 / bond_length) ** (0.5 * _HOP_PI_DIST_EXP)
            lmn = (1.0, 0.0, 0.0) if ax == 'x' else (0.0, 1.0, 0.0)
            E = [_sk_pd_t2g(s * lmn[0], s * lmn[1], s * lmn[2], _SK_PDS_OVER_PDP * t, t) for s in (1.0, -1.0)]
            T1, T2 = tuple(np.kron(_U_ORB @ e.T, np.eye(2)) for e in E)
            # Direct d–d t2g hopping block (signed, 6×6): real order (xz, yz, xy) = (ddπ, ddδ, ddπ) on x, (ddδ, ddπ, ddπ) on y; ddσ vanishes for t2g.
            V_dddelta = self.rho_dddelta_over_pi * self.V_ddpi
            d = [self.V_ddpi, V_dddelta, self.V_ddpi] if ax == 'x' else [V_dddelta, self.V_ddpi, self.V_ddpi]
            T_dd = np.kron(_U_ORB @ np.diag(d).astype(complex) @ _U_ORB.conj().T, np.eye(2, dtype=complex))
            # Build and diagonalise the 153-state two-hole TM–O–TM cluster for one bond.
            H, basis = _multiorbital_2hole_hamiltonian(t, self.Delta_CT, c['H_soc_cf'], self.U_dd, self.U_pp, self.J_H, T=(T1, T2), W=c['W'], T_dd=T_dd)
            if c['V36'] is None:
                # 36-state d1d1 reference |a>_d1 |b>_d2 spanning the complete six-state metal space on each site: antisymmetrized 2-hole Slater determinants with Kramers vectors embedded at site offsets (0 for d1, 12 for d2); Q-invariant (V V†) under any rotation within either metal space.
                eye = np.eye(_N_ORB, dtype=complex)
                n_sp = max(max(st) for st in basis) + 1
                V = np.column_stack([_refvec(eye[a], 0, eye[b], 12) for a in range(_N_ORB) for b in range(_N_ORB)])
                if not np.allclose(V.conj().T @ V, np.eye(_N_ORB ** 2), atol=1e-11):
                    raise RuntimeError("The d1-d1 reference basis is not orthonormal.")
                c['V36'] = V
            evals, evecs = np.linalg.eigh(H)
            # 36-state d1d1 energy-independent Bloch–des Cloizeaux H_eff for one bond direction; Phi = U @ Vh is the Löwdin/polar orthonormalisation of the SVD C = U diag(s) Vh.
            A = evecs.conj().T @ c['V36']
            weights = np.sum(np.abs(A) ** 2, axis=1)
            selected = np.argsort(weights)[::-1][:c['V36'].shape[1]]
            if c['iso_log'] is not None:
                rejected = np.ones(len(weights), dtype=bool)
                rejected[selected] = False
                c['iso_log'].append((float(Q), ax, float(np.min(weights[selected])), float(np.max(weights[rejected], initial=0.0))))
            C = A[selected, :].conj().T
            U, singular_values, Vh = np.linalg.svd(C, full_matrices=False)

            if (not np.all(np.isfinite(singular_values)) or singular_values[-1] < 1e-10):
                raise RuntimeError(f"The d1d1[{ax}] Bloch–des Cloizeaux projection is numerically rank-deficient at Q={Q:+.5f} Å.")
            
            Phi = U @ Vh
            H_eff = (Phi * evals[selected]) @ Phi.conj().T
            H36 = 0.5 * (H_eff + H_eff.conj().T)
            out[ax] = (
                *_intra_doublet_kappa(H36, c['pairs'], _S_FULL[self.M_axis]),
                _cross_doublet_kappas(H36, c['G6'], [(c['pairs'][1][1], '7a'), (c['pairs'][2][1], '7b')], c['B1g']),
                _spin_exchange_matrix(H36, self.spin_exchange_ops_ed, self.spin_exchange_gram_inv),
            )
        return np.concatenate((out['x'][0], out['y'][0], out['x'][1].ravel(), out['y'][1].ravel(), out['x'][2], out['y'][2], out['x'][3].ravel(), out['y'][3].ravel()))

    def _kappa_Q(self, Q: float) -> np.ndarray:
        """Tensor-valued c(Q), with direction-specific continuation outside the ED grid.

        Scalar physical-axis Weiss κ values use their original component-wise
        local power law. Each c_ab tensor instead uses the derivative of its
        Frobenius norm, applying one scale to the complete tensor (stable when
        an off-diagonal element is small or changes sign). Cross-doublet B1g
        scalars keep their original bond-wise continuation.
        """
        Qe = float(np.clip(Q, -_KAPPA_Q_GRID_MAX, _KAPPA_Q_GRID_MAX))
        k = np.asarray(self._kappa_spline(Qe), dtype=float)
        if Qe == Q:
            return k

        kp = np.asarray(self._kappa_spline(Qe, 1), dtype=float)
        out = k.copy()
        # Physical-axis Weiss scalars κx (0:3), κy (3:6).
        for bond_idx, side in enumerate((+1.0, -1.0)):
            d_edge = _BOND_LENGTH_D0 - side * Qe
            d_target = _BOND_LENGTH_D0 - side * Q
            scale_base = d_edge / d_target
            for c in range(_N_PAIR_SECTORS):
                i = bond_idx * _N_PAIR_SECTORS + c
                exponent = 0.0 if abs(k[i]) <= 1e-12 else float(np.clip(side * d_edge * kp[i] / k[i], 0.0, 4.0 * _HOP_PI_DIST_EXP))
                out[i] *= scale_base ** exponent

        # c tensors: x starts at 6, y at 33; each doublet contributes 9 entries.
        for bond_idx, side in enumerate((+1.0, -1.0)):
            d_edge = _BOND_LENGTH_D0 - side * Qe
            d_target = _BOND_LENGTH_D0 - side * Q
            scale_base = d_edge / d_target
            for c in range(_N_PAIR_SECTORS):
                lo = 6 + bond_idx * 27 + c * 9
                hi = lo + 9
                C = k[lo:hi].reshape(3, 3)
                dC = kp[lo:hi].reshape(3, 3)
                norm2 = float(np.vdot(C, C).real)
                exponent = 0.0 if norm2 <= 1e-24 else float(np.clip(side * d_edge * float(np.vdot(C, dC).real) / norm2, 0.0, 4.0 * _HOP_PI_DIST_EXP))
                out[lo:hi] *= scale_base ** exponent

        # Cross-doublet B1g coefficients: x (60:62), y (62:64).
        side_vec = np.array([+1.0, +1.0, -1.0, -1.0])
        for j, side in enumerate(side_vec):
            i = 60 + j
            if abs(k[i]) <= 1e-12:
                exponent = 0.0
            else:
                d_edge = _BOND_LENGTH_D0 - side * Qe
                exponent = float(np.clip(side * d_edge * kp[i] / k[i], 0.0, 4.0 * _HOP_PI_DIST_EXP))
            out[i] *= ((_BOND_LENGTH_D0 - side * Qe) / (_BOND_LENGTH_D0 - side * Q)) ** exponent

        for bond_idx, side in enumerate((+1.0, -1.0)):
            lo = 64 + bond_idx * _N_RPA_SPIN_CHANNELS**2
            hi = lo + _N_RPA_SPIN_CHANNELS**2
            C = k[lo:hi].reshape(_N_RPA_SPIN_CHANNELS, _N_RPA_SPIN_CHANNELS)
            dC = kp[lo:hi].reshape(_N_RPA_SPIN_CHANNELS, _N_RPA_SPIN_CHANNELS)
            norm2 = float(np.vdot(C, C).real)
            exponent = 0.0 if norm2 <= 1e-24 else float(np.clip(side * (_BOND_LENGTH_D0 - side * Qe) * np.vdot(C, dC).real / norm2, 0.0, 4.0 * _HOP_PI_DIST_EXP))
            out[lo:hi] *= ((_BOND_LENGTH_D0 - side * Qe) / (_BOND_LENGTH_D0 - side * Q)) ** exponent
        return out

    def exchange_tensors_rpa(self, Q: float, g_J: float) -> Tuple[np.ndarray, np.ndarray]:
        """Full 12×12 exchange in the (τx,y,z per doublet, Sx,y,z interdoublet) basis."""
        k = self._kappa_Q(Q)
        n2 = _N_RPA_SPIN_CHANNELS**2
        return g_J * k[64:64+n2].reshape(_N_RPA_SPIN_CHANNELS, _N_RPA_SPIN_CHANNELS), g_J * k[64+n2:64+2*n2].reshape(_N_RPA_SPIN_CHANNELS, _N_RPA_SPIN_CHANNELS)

    def exchange_weiss_tensor(self, Q: float, g_J: float, axis: Optional[str] = None) -> np.ndarray:
        """_N_MOM×_N_MOM exchange tensor of the static moments M (Γ6, Γ7a, Γ7b intradoublet S^{axis}, interdoublet S^{axis}): the 12-channel RPA tensor projected onto the physical-spin operators (B = their expansion in the 12 exchange operators)."""
        axis = self.M_axis if axis is None else str(axis)
        Jx, Jy = self.exchange_tensors_rpa(Q, g_J)
        B = np.zeros((_N_RPA_SPIN_CHANNELS, _N_MOM), dtype=float)
        for c, idx in enumerate(_CHANNEL_ORB_IDX):
            block = self.S_ops[axis][np.ix_(idx, idx)]
            for a, sigma in enumerate((_SIGMA_X, _SIGMA_Y, _SIGMA_Z)):
                B[3 * a + c, c] = float(np.real(np.trace(sigma @ block)))
        B[_N_SPIN_CHANNELS + _SPIN_AXES.index(axis), _I_M_INT] = 1.0     # S_inter^{axis} IS one of the 12 exchange operators
        G = self.spin_exchange_gram
        GS = B.T @ G @ B
        GS_inv = np.linalg.pinv(GS, rcond=1e-12)
        Jphys = GS_inv @ (B.T @ G @ (0.5 * (Jx + Jy)) @ G @ B) @ GS_inv
        return 0.5 * (Jphys + Jphys.T)

    def exchange_channels(self, Q: float, g_J: float) -> Tuple[np.ndarray, np.ndarray]:
        """Diagonal compatibility view of the full physical-spin Weiss tensor, plus the two B1g cross-doublet couplings.
        """
        J_weiss = self.exchange_weiss_tensor(Q, g_J, self.M_axis)
        k = self._kappa_Q(Q)
        J_B1g_scalar = 0.5 * g_J * (k[60:62] - k[62:64])
        return np.repeat(np.diag(J_weiss)[:_N_PAIR_SECTORS], 2), J_B1g_scalar

    def _exchange_J_q(self, Q: float, g_J: float, qx: float, qy: float) -> np.ndarray:
        """
        Momentum-dependent full 3×3 physical-spin exchange matrix.  The same
        NN + 2nd-NN + 3rd-NN shell factor multiplies the projected single-bond
        Weiss tensor:

            J(q) = J_bond · [ −2·(cos qx + cos qy) − 4·(J2/J1)·cos qx·cos qy − 2·(J3/J1)·(cos 2qx + cos 2qy) ]

        with J2/J1 = (t'/t)², J3/J1 = (t''/t)². Special points:

            q = (π,π):  J(q) = Z_afm_eff · J_bond
                        (AFM peak; Z_afm_eff = Z·(1 − t'²/t² − t''²/t²))
            q = (0,0):  J(q) = −(4 + 4·J2/J1 + 4·J3/J1) · J_bond
                        (ferro/uniform channel is exchange-SUPPRESSED)
        """
        # The same shell factor multiplies the complete physical-spin tensor.
        J_A1g = self.exchange_weiss_tensor(Q, g_J, self.M_axis)
        cqx  = np.cos(qx)
        cqy  = np.cos(qy)
        shell_nn  = -2.0 * (cqx + cqy)
        shell_2nn = -4.0 * cqx * cqy
        shell_3nn = -2.0 * (np.cos(2.0 * qx) + np.cos(2.0 * qy))
        scale = shell_nn + self.J2_over_J1 * shell_2nn + self.J3_over_J1 * shell_3nn
        return np.asarray(J_A1g, dtype=float) * scale

    def effective_hopping_anisotropic(self, Q: float) -> Tuple[float, float]:
        """
        B₁g JT distortion breaks x-y symmetry: tx ≠ ty
        Convention: Q > 0 → x-bond SHORTENS, y-bond LENGTHENS
        """
        tx = self.t0 * (_BOND_LENGTH_D0 / (_BOND_LENGTH_D0 - Q)) ** _HOP_PI_DIST_EXP
        ty = self.t0 * (_BOND_LENGTH_D0 / (_BOND_LENGTH_D0 + Q)) ** _HOP_PI_DIST_EXP
        return tx, ty

    def hopping_scale(self, Q: float) -> float:
        """RMS over x/y of the spectral norm (relative to W_π) of the full NN hopping the BdG uses, T = t(Q)·W_π + T_dd (ligand + direct d–d path); equals sqrt((t_x² + t_y²)/2) for V_ddπ = 0."""
        tx, ty = self.effective_hopping_anisotropic(Q)
        nx = np.linalg.norm(tx * self.hop_Wpi_x + self.hop_Tdd_x, 2) / np.linalg.norm(self.hop_Wpi_x, 2)
        ny = np.linalg.norm(ty * self.hop_Wpi_y + self.hop_Tdd_y, 2) / np.linalg.norm(self.hop_Wpi_y, 2)
        return float(np.sqrt(0.5 * (nx ** 2 + ny ** 2)))

    def wave_function_weight(self, tx_b: float, ty_b: float, kx: float, ky: float) -> np.ndarray:
        """Downfolding factor from the multiband (metal dd + ligand pp) system to the Γ₆–Γ₇ subspace, measuring quasiparticle localization on the central ion versus the ligands; scaling from 2nd order perturbation theory"""
        t_avg = 0.5 * (tx_b + ty_b)
        dt    = 0.5 * (tx_b - ty_b)
        k_sigmoid = 10.0
        x0 = 0.5
        
        def beta_sq_at(kx_v, ky_v):
            Ag_part  = np.cos(kx_v) + np.cos(ky_v)
            B1g_part = np.cos(kx_v) - np.cos(ky_v)
            x = 1.0 - self.hybrid_scale * (t_avg * Ag_part + dt * B1g_part) / self.Delta_CT
            return 1.0 / (1.0 + np.exp(-k_sigmoid * (x - x0)))
        
        # T_Q-symmetrization
        return 0.5 * (beta_sq_at(kx, ky) + beta_sq_at(kx + np.pi, ky + np.pi))


@dataclass
class _SolveState:
    """
    Mutable SCF-run-local state passed explicitly into compute_gap_eq_vectorized.
    """
    V_irrep_ema: Optional[np.ndarray] = None   # branch-resolved sign-flip EMA state for diag(V_irrep_branch)
    _ema_kick_pending: bool  = False           # True for one iter after a kick: doubles blend weight so EMA adapts faster
    ema_gap: float           = 0.0             # relative lag of the signed psi-basis diagonal interaction entries

class RMFT_Solver:

    def __init__(self, params: ModelParams):
        self.p = params

        self.kT          = max(params.kT, _MATH_EPS)
        self.sz_op       = params.sz_op
        self.k_points    = params.k_points
        self.N_k         = params.N_k
        self.k_weights   = params.k_weights
        self.shift_table = params.shift_table           # (nk, nk, N_k) int32 — cyclic shift index
        self.g_JT_bare   = params.g_JT                  # keeping it strictly bare avoids double-counting local-correlation

        # Orbital operators derived from the SOC+CF eigenbasis.
        self._rebuild_orbital_operators()
        # Full extended-basis form factors (every channel of _IRREP_NAMES) on the same grid;
        self.Phi_irrep_k = _pairing_basis_matrix(self.k_points[:, 0], self.k_points[:, 1])
        self.Phi_trw = np.stack([float(self.p.trw_irrep_scale[i]) * _trw_form_factor(n, i, self.Phi_irrep_k) for i, n in enumerate(_IRREP_NAMES)], axis=1)
        
        self._reset_transient_state()
        self._K_bare: float = params.K_lattice  # immutable bare lattice spring constant (eV/Å²)
        self.thermal_fs_nat_size = params.thermal_fs_nat_size

    def _rebuild_orbital_operators(self) -> None:
        """
        Rebuild all SOC+CF-basis-dependent operators.
        Call after mutating lambda_soc, Delta_tetra, or Delta_B1g_static (after __post_init__).
        """
        z6 = np.zeros((_N_ORB, _N_ORB), dtype=complex)
        # B₁g phonon operator in the full Γ₆⊕Γ₇a⊕Γ₇b subspace (no downfolding)
        self.B1g_op = self.p.B1g_op
        self.B1g_offdiag = self.p.B1g_offdiag

        # 24×24 Nambu extension of B1g_op for per-site ⟨B1g⟩ evaluation.
        # Layout: [Part_A, Part_B, Hole_A, Hole_B]; hole block carries −B1g_op^T.
        _B1g_c = self.B1g_op.astype(complex)
        _B1g_h = (-self.B1g_op.T).astype(complex)
        self.B1g_24 = np.block([
            [_B1g_c, z6,      z6,      z6     ],
            [z6,     _B1g_c,  z6,      z6     ],
            [z6,     z6,      _B1g_h,  z6     ],
            [z6,     z6,      z6,      _B1g_h ],
        ])

        # Eg,2 phonon operator in the full Γ₆⊕Γ₇a⊕Γ₇b subspace (M=T∘C2x-even, symmetry-unprotected channel)
        self.Eg2_op = self.p.Eg2_op

        # 24×24 Nambu extension of Eg2_op, mirroring B1g_24 exactly.
        _Eg2_c = self.Eg2_op.astype(complex)
        _Eg2_h = (-self.Eg2_op.T).astype(complex)
        self.Eg2_24 = np.block([
            [_Eg2_c, z6,      z6,      z6     ],
            [z6,     _Eg2_c,  z6,      z6     ],
            [z6,     z6,      _Eg2_h,  z6     ],
            [z6,     z6,      z6,      _Eg2_h ],
        ])

        # Physical projected spins remain the operators for the collinear AFM Weiss field and magnetisation observable (selected M_axis only).
        self.Sx_op, self.Sy_op, self.Sz_op = (np.asarray(self.p.S_ops[a], dtype=complex) for a in _SPIN_AXES)
        self.S_axis_op = np.asarray(self.p.S_axis_op, dtype=complex)
        self._axis_is_z = (self.p.M_axis == 'z')

        def _nambu_blocks(a, b, c, d):
            out = np.zeros((_N_BDG, _N_BDG), dtype=complex)
            out[0:_N_ORB, 0:_N_ORB] = a
            out[_N_ORB:2*_N_ORB, _N_ORB:2*_N_ORB] = b
            out[2*_N_ORB:3*_N_ORB, 2*_N_ORB:3*_N_ORB] = c
            out[3*_N_ORB:_N_BDG, 3*_N_ORB:_N_BDG] = d
            return out

        # Nine intradoublet pseudospin and three interdoublet physical-spin vertices.
        self.Tau_nambu_channels = {}
        for ax in _SPIN_AXES:
            uniform_ch = []
            for idx in _CHANNEL_ORB_IDX:
                Tau_c = np.zeros((_N_ORB, _N_ORB), dtype=complex)
                Tau_c[np.ix_(idx, idx)] = self.p.Tau_ops[ax][np.ix_(idx, idx)]
                uniform_ch.append(_nambu_blocks(Tau_c, Tau_c, -Tau_c.T, -Tau_c.T))
            self.Tau_nambu_channels[ax] = uniform_ch
        self.Taux_nambu_channels = self.Tau_nambu_channels['x']
        self.Tauy_nambu_channels = self.Tau_nambu_channels['y']
        self.Tauz_nambu_channels = self.Tau_nambu_channels['z']
        self.S_inter_nambu = {ax: _nambu_blocks(self.p.S_ops_inter[ax], self.p.S_ops_inter[ax], -self.p.S_ops_inter[ax].T, -self.p.S_ops_inter[ax].T) for ax in _SPIN_AXES}

        # Staggered Nambu vertices of the _N_MOM static order parameters (the observables of M); deliberately NOT used for the Heisenberg pseudospin RPA.
        self.M_stag_nambu_channels = [_nambu_blocks(O, -O, -O.T, O.T) for O in self.p.M_ops]
        # Intradoublet part only (diagnostics: uniform vertex and the total staggered S^{M_axis} of the incommensurability scan).
        self.Sz_nambu_channels_axis = [_nambu_blocks(O, O, -O.T, -O.T) for O in self.p.M_ops[:_N_PAIR_SECTORS]]
        self.Sz_stag_nambu_channels = self.M_stag_nambu_channels[:_N_PAIR_SECTORS]
        self._S_stag_nambu_total = sum(self.Sz_stag_nambu_channels)
        self._chi_MA_buf = None  # chunked band-basis vertex buffer

    def _get_vbdg(self) -> 'VectorizedBdG':
        if self._vbdg is None:
            self._vbdg = VectorizedBdG(self)
        return self._vbdg

    def _get_chi0_norm_cache(self, M: np.ndarray, Q: float, Quad67: np.ndarray, mu: float, g_t: float, g_J: float, vbdg: 'VectorizedBdG') -> Tuple[np.ndarray, np.ndarray]:
        """
        Normal-state (Δ=0) BdG spectrum (E_k, V_k) on k_points, cached on the EXACT arguments (M, Q, μ, g_t, g_J, kT, Ξ): within one SCF iteration they are constant across the q-loop.
        No tolerance: the g_Δ factors and E_cond of the free energy are read from this spectrum, and a tolerance larger than the Q-stencil step (h ≈ 1.7e-4 Å) hands a finite-difference centre point a stale spectrum (δF/h² ~ O(10²) eV/Å²).
        """
        _Quad67 = np.asarray(Quad67, dtype=complex)    # the Δ=0 state of the CURRENT Ξ (Ξ ≠ 0 in the normal state: H_TRW stays in the spectrum)
        _key = (np.asarray(M, dtype=float).tobytes(), float(Q), float(mu), float(g_t), float(g_J), float(self.kT), _Quad67.tobytes())
        if self._chi0_norm_cache is not None and self._chi0_norm_cache[2] == _key:
            return self._chi0_norm_cache[0], self._chi0_norm_cache[1]
        E_k, V_k = np.linalg.eigh(vbdg._build_H_stack(self.k_points, M, Q, np.zeros(_N_DELTA, dtype=complex), _Quad67, mu, g_t, g_J, out=vbdg._H_stack))
        self._chi0_norm_cache = (E_k, V_k, _key)
        return E_k, V_k

    def _compute_orbital_densities(self, ev, ec):
        """Calculates orbital (Γ6↑, Γ6↓, Γ7a↑, Γ7a↓, Γ7b↑, Γ7b↓) densities from the BdG spectrum."""
        f = _fermi_function(ev, self.kT)
        fbar = 1.0 - f
        uA, uB, vA, vB = _get_nambu_spinors(ec)
        occ_A = np.abs(uA)**2 * f[:, None, :] + np.abs(vA)**2 * fbar[:, None, :]
        occ_B = np.abs(uB)**2 * f[:, None, :] + np.abs(vB)**2 * fbar[:, None, :]
        occ_total = occ_A + occ_B
        dens = np.einsum('k,kin->i', self.k_weights, occ_total, optimize=True) / 4.0
        return dens

    def _normal_spectrum_at_density(self, target_doping: float, Q: float, g_t: float, ev: np.ndarray, ec: np.ndarray) -> np.ndarray:
        """
        Rigidly shift the levels of a cached NORMAL-state (Δ = 0, current Quad67) BdG spectrum so that its density equals 1-target_doping.

        At Δ = 0 the particle and hole blocks decouple and μ enters H only through −μ·τ_z: the eigenvectors do not depend on μ, and every level moves as
            E_n(μ') = E_n(μ) − (μ' − μ)·⟨τ_z⟩_n          (⟨τ_z⟩_n = +1 particle-like, −1 hole-like)
        so the normal-state μ of a given density follows from the cached decomposition without any new diagonalisation (only the occupation sums are re-evaluated).
        The Gutzwiller pair factors are NORMAL-state occupations; the SC-state μ differs from the normal-state μ by O(Δ²/W) — several meV in a gapped state, which
        moves g_Δad / g_Δbd by 5–10 % — and would leak a spurious Δ-dependence of g_Δ into F_can that the gap equation, which holds g_Δ fixed, does not have.
        """
        sig = (np.sum(np.abs(ec[:, 0:2 * _N_ORB, :]) ** 2, axis=1) - np.sum(np.abs(ec[:, 2 * _N_ORB:_N_BDG, :]) ** 2, axis=1))     # (N_k, _N_BDG): ⟨τ_z⟩ of every eigenstate

        def _err(s: float) -> float:
            return float(np.sum(self._compute_orbital_densities(ev - s * sig, ec))) + target_doping - 1
        
        w = _RPA_BW_FACTOR * g_t * self.p.hopping_scale(Q)
        s_star = _bracket_and_brentq(_err, center=0.0, half_width=w, expand=2.0, additive=False)
        if s_star is None:
            return ev
        return ev - s_star * sig

    def estimate_gutzwiller_factors_occupation_based(self, target_doping: float, M: np.ndarray, Q: float, Quad67: np.ndarray, mu: float, g_t: float, g_J: float) -> Tuple[float, float, float]:
        """
        Physical per-orbital occupations <c^dag_alpha c_alpha> for alpha = (Γ₆↑, Γ₆↓, Γ₇ₐ↑, Γ₇ₐ↓, Γ₇ᵦ↑, Γ₇ᵦ↓),
        evaluated on sublattice A of the normal-state (Δ=0) BdG Hamiltonian at (M, Q, mu, g_t, g_J).

        - g_t and g_J are fixed by the macroscopic hole doping x, following the exact large-U single-band Gutzwiller limit.
        - The Luttinger/hole-counting constraint x = 1 − Σ_α n_α now sums over ALL SIX states (Γ6, Γ7a, AND Γ7b)
        - The orbital character weight is updated dynamically from the occupations and used to interpolate the d-wave pairing vertex (g_Δd).
        """
        Quad67 = np.asarray(Quad67, dtype=complex)
        ev, ec = self._get_chi0_norm_cache(M, Q, Quad67, mu, g_t, g_J, self._get_vbdg())
        ev = self._normal_spectrum_at_density(target_doping, Q, g_t, ev, ec)
        dens = self._compute_orbital_densities(ev, ec)
        n6  = dens[0] + dens[1]
        n7a = dens[2] + dens[3]
        n7b = dens[4] + dens[5]

        # dynamic p_7 weight from orbital coherence
        n_total = max(n6 + n7a + n7b, 1e-6)
        # pairing vertices (robust interpolation)
        g_Delta_s = g_t
        g_Delta_ad = g_t + (g_J - g_t) * np.clip(2.0 * n7a / n_total, 0.0, 1.0)
        g_Delta_bd = g_t + (g_J - g_t) * np.clip(2.0 * n7b / n_total, 0.0, 1.0)
        return g_Delta_s, g_Delta_ad, g_Delta_bd

    def _reset_transient_state(self) -> None:
        """
        Reset all mutable per-solve caches on a solver clone.

        Must be called after copy.copy(solver) to guarantee that:
          - _vbdg          : gets a fresh VectorizedBdG with this clone's k-grids
          - _K_bare        : NOT cleared (immutable per __init__ contract)
        """
        self._vbdg            = None   # re-created on first _get_vbdg()
        self._chi0_norm_cache = None   # normal-state χ₀ eigenvector cache
        self._fs_cache_dict   = None   # unified FS sample cache (fs_pts, vF) keyed by (params, n_fs)
        self._moriya_landau_cache = {} # temperature-, coupling- and exchange-dependent Moriya damping cache.
        self._dFc_ref_cache = {}
        self._pair_sym = None

    def _shallow_clone(self) -> 'RMFT_Solver':
        """Shallow-copy self and self.p (params), so the clone's ModelParams can be mutated independently of the original solver, without touching anything else."""
        s = copy.copy(self)
        s.p = copy.copy(self.p)
        return s

    def _clone_solver_at_T(self, T: float) -> 'RMFT_Solver':
        """
        Performs a shallow copy of self and self.p, then resets all mutable per-solve caches.
        The immutable bare stiffness _K_bare is carried over unchanged.

        Return a fully independent solver clone with kT = T.
        """
        s = self._shallow_clone()
        s.kT = T
        s._K_bare = self._K_bare
        s._reset_transient_state()
        return s

    def build_local_hamiltonian_for_bdg(self, sign_M: float, M: np.ndarray, J_weiss: np.ndarray, mu: float, Z: float) -> np.ndarray:
        """
        Local 6×6 BdG Hamiltonian for one sublattice, basis [6↑, 6↓, 7ₐ↑, 7ₐ↓, 7ᵦ↑, 7ᵦ↓] — full 3 Kramers-doublet manifold, no downfolding. sign_M = ±1 for sublattices A/B (staggered AFM).

        Terms:
          1. Chemical potential −μ (all six states — Γ7b is a genuine dynamical band, not a frozen core level,
             so its occupation responds to μ exactly like Γ6/Γ7a; this is what lets Γ6/Γ7a bands rise to, or past, Γ7b's level without any special-casing).
          2. Crystal field splitting: Δ_CF on Γ₇ₐ, Δ_CF+g7split on Γ₇ᵦ.
          3. Physical-spin Weiss field from the full _N_MOM×_N_MOM moment-space exchange
             tensor: h_c = Σ_d J_cd M_d.  Each intradoublet channel couples to its own
             physical S_axis block, the last one to the interdoublet S^{M_axis}, while
             off-diagonal J_cd transfers the static Weiss field between them.
        """
        H = np.zeros((_N_ORB, _N_ORB), dtype=complex)

        np.fill_diagonal(H, -mu)
        H[2, 2] += self.p.Delta_CF
        H[3, 3] += self.p.Delta_CF
        H[4, 4] += self.p.Delta_CF + self.p.g7split
        H[5, 5] += self.p.Delta_CF + self.p.g7split

        J_in = np.asarray(J_weiss, dtype=float)
        M_in = np.asarray(M, dtype=float)
        if J_in.shape == (_N_MOM, _N_MOM):
            # Full moment-space Weiss field: h_c = Σ_d J_cd M_d.
            if M_in.shape != (_N_MOM,):
                raise ValueError(f'M must have {_N_MOM} components {_MOM_NAMES}, got shape {M_in.shape}')
            h_channel = J_in @ M_in
        else:
            # Backward-compatible diagonal input for external callers (intradoublet channels only).
            J_diag = J_in.reshape(-1)[0::2]
            if J_diag.size != _N_PAIR_SECTORS:
                raise ValueError(f'Weiss coupling must be a {_N_MOM}×{_N_MOM} matrix or six repeated diagonal entries')
            h_channel = np.zeros(_N_MOM, dtype=float)
            h_channel[:_N_PAIR_SECTORS] = J_diag * M_in[:_N_PAIR_SECTORS]
        H_weiss = np.einsum('d,dij->ij', h_channel, self.p.M_ops)
        H -= sign_M * Z * H_weiss
        return H

    def _calc_dHdQ(self, M: np.ndarray, Q: float, Quad67: np.ndarray, mu: float, g_t: float, g_J: float) -> np.ndarray:
        """
        Bare explicit Q-vertex
            dH/dQ = (∂H/∂Q)_{M, μ, Quad67 fixed}
        for the 24×24 BdG Hamiltonian, with block-symmetric TRW weights.

        Explicit Q-dependent channels differentiated here:
            1. Local JT:                  ∂/∂Q [β_k(Q) · g_JT · Q · B1g_op]
            2. Inter-sublattice hopping:  ∂H_AB/∂Q
            3. AFM Weiss:                 ∂/∂Q [Z_afm · J_A1g(Q)] · M · sz_op
            4. On-site TRW (s):           zero
            5. NN-bond TRW (es,d,px,py):  ∂/∂Q [J_B1g(Q)] · φ_i^(k) · Quad67_i · B1g_offdiag
            6. NNN / 3NN TRW (g, ...):    ∂/∂Q [J_B1g^{(i)}(Q)] · φ_i(k) · Quad67_i · B1g_offdiag

        Hole-block parity handling:
            Hole blocks are −h(−k)^*.  The EVEN-in-k parts (JT, AFM, s, es, d, g-type even NNN) keep their sign under k → −k, the ODD parts (px, py and any odd-parity NNN such as px2, py2, px3, py3) flip sign.
            The TRW contributions are therefore SPLIT into even/odd and added to the hole blocks separately, instead of being routed through the simple −conj() of the particle block.
        """
        kx, ky = self.k_points[:, 0], self.k_points[:, 1]

        # --- β_k(Q) and its 5-point Q-derivative ---
        def _beta_at(Qv: float) -> np.ndarray:
            tx_v, ty_v = self.p.effective_hopping_anisotropic(Qv)
            return np.asarray(self.p.wave_function_weight(tx_v, ty_v, kx, ky), dtype=float)

        # Internal finite-difference step
        eps_beta, _ = _q_fd_step(Q)
        beta_k = _beta_at(Q)
        beta_p1, beta_m1 = _beta_at(Q + eps_beta), _beta_at(Q - eps_beta)
        beta_p2, beta_m2 = _beta_at(Q + 2.0 * eps_beta), _beta_at(Q - 2.0 * eps_beta)
        dbeta_dQ = (beta_m2 - 8.0 * beta_m1 + 8.0 * beta_p1 - beta_p2) / (12.0 * eps_beta)

        J_A1g_p1 = self.p.exchange_weiss_tensor(Q + eps_beta, g_J, self.p.M_axis)
        J_A1g_m1 = self.p.exchange_weiss_tensor(Q - eps_beta, g_J, self.p.M_axis)
        J_A1g_p2 = self.p.exchange_weiss_tensor(Q + 2.0 * eps_beta, g_J, self.p.M_axis)
        J_A1g_m2 = self.p.exchange_weiss_tensor(Q - 2.0 * eps_beta, g_J, self.p.M_axis)
        _, J_B1g_p1 = self.p.exchange_channels(Q + eps_beta, g_J)
        _, J_B1g_m1 = self.p.exchange_channels(Q - eps_beta, g_J)
        _, J_B1g_p2 = self.p.exchange_channels(Q + 2.0 * eps_beta, g_J)
        _, J_B1g_m2 = self.p.exchange_channels(Q - 2.0 * eps_beta, g_J)

        dJ_7a_dQ = (J_B1g_m2[0] - 8.0 * J_B1g_m1[0] + 8.0 * J_B1g_p1[0] - J_B1g_p2[0]) / (12.0 * eps_beta)
        dJ_7b_dQ = (J_B1g_m2[1] - 8.0 * J_B1g_m1[1] + 8.0 * J_B1g_p1[1] - J_B1g_p2[1]) / (12.0 * eps_beta)

        # --- 1. Local JT: d/dQ [β_k(Q) · g_JT · Q · B1g_op] ---
        gJT_B1g = (self.g_JT_bare * self.B1g_op).astype(complex)
        dH_JT_k = (beta_k[:, None, None] * gJT_B1g[None, :, :]
                + dbeta_dQ[:, None, None] * (Q * gJT_B1g)[None, :, :])

        # --- 2. Hopping: analytic ∂T/∂Q ---
        dTx_op = self.p.hop_Wpi_x * self.p.t0 * _HOP_PI_DIST_EXP / _BOND_LENGTH_D0 * (_BOND_LENGTH_D0 / (_BOND_LENGTH_D0 - Q)) ** (_HOP_PI_DIST_EXP + 1.0)
        dTy_op = -self.p.hop_Wpi_y * self.p.t0 * _HOP_PI_DIST_EXP / _BOND_LENGTH_D0 * (_BOND_LENGTH_D0 / (_BOND_LENGTH_D0 + Q)) ** (_HOP_PI_DIST_EXP + 1.0)

        dH_AB_hop_dQ = _build_H_AB_block(kx, ky, dTx_op, dTy_op, g_t)

        # --- 3. AFM Weiss: d/dQ [Z_afm · J_A1g(Q)] · M · sz_op (via 5-point FD on J_A1g) ---
        def _Hloc(sign: float, JA1g) -> np.ndarray:
            return self.build_local_hamiltonian_for_bdg(sign, M, JA1g, mu, self.p.Z_afm_eff)

        def _dHloc_dQ(sign: float) -> np.ndarray:
            return (_Hloc(sign, J_A1g_m2)
                    - 8.0 * _Hloc(sign, J_A1g_m1)
                    + 8.0 * _Hloc(sign, J_A1g_p1)
                    - _Hloc(sign, J_A1g_p2)) / (12.0 * eps_beta)

        dH_A_dQ = _dHloc_dQ(+1.0)
        dH_B_dQ = _dHloc_dQ(-1.0)

        # --- 4. TRW: block-symmetric (0↔1) and (0↔2) weight matrix on 6×6 ---
        # The Γ6↔Γ7a entry pairs with J_B1g_7a, the Γ6↔Γ7b entry with J_B1g_7b. np.kron(w_blocks, ones(2,2)) replicates each scalar weight across the full 2×2 Kramers block, so the final B1g_offdiag product inherits the 2×2 inner structure from B1g_offdiag *and* the block weight from w_blocks
        def _trw_weight(w_7a: float, w_7b: float) -> np.ndarray:
            w_blocks = np.zeros((3, 3), dtype=complex)
            w_blocks[0, 1], w_blocks[1, 0] = w_7a, np.conj(w_7a)      # Hermitian partner blocks
            w_blocks[0, 2], w_blocks[2, 0] = w_7b, np.conj(w_7b)
            return np.kron(w_blocks, np.ones((2, 2), dtype=complex))

        # --- 5. Inter-sublattice (NN) TRW: ∂/∂Q [J_B1g^{(i)}(Q)] · φ_i(k) · Quad67_i · B1g_offdiag ---
        # Split even (es, d) / odd (px, py): even part survives k → −k, odd part flips sign. The hole block below must treat them separately
        dH_TRW_AB_even = np.zeros((self.N_k, _N_ORB, _N_ORB), dtype=complex)
        dH_TRW_AB_odd  = np.zeros((self.N_k, _N_ORB, _N_ORB), dtype=complex)
        for i_irr, _name in enumerate(_IRREP_NAMES):
            if not _is_nn_bond(_name):          # on-site: local term above; g / px2 / py2: same-sublattice blocks below
                continue
            _s_trw = float(self.p.trw_irrep_scale[i_irr])            # same bond-class weight as in _build_H_stack
            Quad67a_bond = _s_trw * Quad67[_IDX_7A_ARR[i_irr]]
            Quad67b_bond = _s_trw * Quad67[_IDX_7B_ARR[i_irr]]
            trw_dQ_bond = self.B1g_offdiag * _trw_weight(Quad67a_bond * dJ_7a_dQ, Quad67b_bond * dJ_7b_dQ)
            # σd-partner form factor for A1g/B1g channels, own form factor otherwise
            _c = _trw_form_factor(_name, i_irr, self.Phi_irrep_k)[:, None, None] * trw_dQ_bond[None, :, :]
            if _IRREP_PARITY[_name] > 0:
                dH_TRW_AB_even += _c
            else:
                dH_TRW_AB_odd  += _c

        # --- 6. Same-sublattice (NNN / 3NN) TRW ---
        # Split even / odd: some NNN channels are k-odd (px2, py2, px3, py3 have parity −1), and their hole-block sign must follow the k → −k rule.
        dH_TRW_nnn_even = np.zeros((self.N_k, _N_ORB, _N_ORB), dtype=complex)
        dH_TRW_nnn_odd  = np.zeros((self.N_k, _N_ORB, _N_ORB), dtype=complex)
        for i_irr, _name in enumerate(_IRREP_NAMES):
            if not _is_nnn_bond(_name):
                continue
            _s_trw = float(self.p.trw_irrep_scale[i_irr])
            Quad67a_nnn = _s_trw * Quad67[_IDX_7A_ARR[i_irr]]
            Quad67b_nnn = _s_trw * Quad67[_IDX_7B_ARR[i_irr]]
            if Quad67a_nnn == 0 and Quad67b_nnn == 0:
                continue
            trw_dQ_nnn = self.B1g_offdiag * _trw_weight(Quad67a_nnn * dJ_7a_dQ, Quad67b_nnn * dJ_7b_dQ)
            _phi_nnn = _trw_form_factor(_name, i_irr, self.Phi_irrep_k)  
            if _IRREP_PARITY[_name] > 0:
                dH_TRW_nnn_even += _phi_nnn[:, None, None] * trw_dQ_nnn[None, :, :]
            else:
                dH_TRW_nnn_odd  += _phi_nnn[:, None, None] * trw_dQ_nnn[None, :, :]

        # --- Assemble 24×24 BdG derivative ---
        dH_AB_even = dH_AB_hop_dQ + dH_TRW_AB_even
        dH_AB_odd  = dH_TRW_AB_odd
        dH_AB_dQ   = dH_AB_even + dH_AB_odd
        dH_AB_dQ_T = dH_AB_dQ.transpose(0, 2, 1)

        dHdQ = np.zeros((self.N_k, _N_BDG, _N_BDG), dtype=complex)

        # Particle inter-sublattice hopping
        dHdQ[:, 0:_N_ORB, _N_ORB:2*_N_ORB]  += dH_AB_dQ
        dHdQ[:, _N_ORB:2*_N_ORB, 0:_N_ORB]  += np.conj(dH_AB_dQ_T)

        # Particle-diagonal blocks: split even/odd (only dH_TRW_nnn_odd is k-odd)
        dH_diag_A_even = dH_JT_k + dH_A_dQ[None, :, :] - dH_TRW_nnn_even
        dH_diag_A_odd  = -dH_TRW_nnn_odd
        dH_diag_B_even = dH_JT_k + dH_B_dQ[None, :, :] + dH_TRW_nnn_even
        dH_diag_B_odd  = +dH_TRW_nnn_odd

        dHdQ[:, 0:_N_ORB, 0:_N_ORB] = dH_diag_A_even + dH_diag_A_odd
        dHdQ[:, _N_ORB:2*_N_ORB, _N_ORB:2*_N_ORB] = dH_diag_B_even + dH_diag_B_odd

        # Hole-diagonal blocks: −conj(even) + conj(odd)
        dHdQ[:, 2*_N_ORB:3*_N_ORB, 2*_N_ORB:3*_N_ORB] = -np.conj(dH_diag_A_even) + np.conj(dH_diag_A_odd)
        dHdQ[:, 3*_N_ORB:_N_BDG, 3*_N_ORB:_N_BDG] = -np.conj(dH_diag_B_even) + np.conj(dH_diag_B_odd)

        # Hole inter-sublattice blocks: even part via −conj, odd part via +conj
        dHdQ[:, 2*_N_ORB:3*_N_ORB, 3*_N_ORB:_N_BDG] += -np.conj(dH_AB_even) + np.conj(dH_AB_odd)
        dHdQ[:, 3*_N_ORB:_N_BDG, 2*_N_ORB:3*_N_ORB] += -dH_AB_even.transpose(0, 2, 1) + dH_AB_odd.transpose(0, 2, 1)

        # Hermitian symmetrization (numerical cleanup)
        dHdQ = 0.5 * (dHdQ + dHdQ.conj().transpose(0, 2, 1))
        return dHdQ

    def _eval_B1g_and_kweights_at_Q(self, target_doping: float, M: np.ndarray, Q_val: float, Delta_vec: np.ndarray, Quad67: np.ndarray, mu_guess: float, g_t: float, g_J: float) -> Tuple[float, np.ndarray]:
        """Scalar <B1g> and its k-resolved (beta^2(k)-weighted, /4) array at fixed (M, Q, Δ, Quad67); mu is re-solved at fixed density."""
        vbdg = self._get_vbdg()
        mu_v, n_v = self._find_mu_for_density(target_doping, M, Q_val, Delta_vec, Quad67, mu_guess, g_t, g_J)
        txb, tyb = self.p.effective_hopping_anisotropic(Q_val)
        ev, ec = np.linalg.eigh(vbdg._build_H_stack(self.k_points, M, Q_val, Delta_vec, Quad67, mu_v, g_t, g_J, out=vbdg._H_stack))
        f_n = _fermi_function(ev, self.kT)
        diag_qp = np.einsum('kan,ab,kbn->kn', ec.conj(), self.B1g_24, ec).real
        beta = self.p.wave_function_weight(txb, tyb, self.k_points[:, 0], self.k_points[:, 1])
        B1g_k = np.einsum('kn,kn->k', diag_qp, f_n) * beta / 4.0
        return float(np.dot(self.k_weights, B1g_k)), B1g_k

    def Eg2_expectation(self, E_k_cache: tuple) -> float:
        """Per-site ⟨Eg2_op⟩ in the BdG ground state."""
        ev, ec = E_k_cache
        f_n = _fermi_function(ev, self.kT)
        diag_qp = np.einsum('kan, ab, kbn -> kn', ec.conj(), self.Eg2_24, ec).real
        exp_k = np.einsum('kn,kn->k', diag_qp, f_n)
        return float(np.dot(self.k_weights, exp_k)) / 4.0

    def _chi_QQ_matrix_elements(self, M: np.ndarray, Q: float, Delta_vec: np.ndarray, Quad67: np.ndarray, mu: float, g_t: float, g_J: float, Q_Eg2: float = 0.0, return_matrix: bool = False):
        """
        Bare JT orbital susceptibility: χ_QQ = −∂²Ω/∂Q² at the state (M, Q, Δ_vec, Quad67, μ).

        State-dependent.  Pass (Δ=0, Quad67=0, Q=0) with the normal-state self-consistent (M, μ) for the normal-state quantity used
        in the spontaneous-JT criterion; pass the SC-state values for χ_QQ(SC).  The two differ and must not be interchanged.

        return_matrix=True: full 2×2 matrix {χ_QQ[B1g,B1g], χ_QQ[B1g,Eg2]; χ_QQ[Eg2,B1g], χ_QQ[Eg2,Eg2]} via mixed finite differences of the same grand potential Ω(Q, Q_Eg2).
        """
        eps2 = _JT_FD_H2_BASE + _JT_FD_H2_QCOEF * Q**2
        dQ   = np.sqrt(eps2)
        vbdg = self._get_vbdg()

        def omega(Qval, Qeg2val):
            ev = np.linalg.eigvalsh(
                vbdg._build_H_stack(self.k_points, M, Qval, Delta_vec, Quad67, mu, g_t, g_J, vbdg._H_stack, Qeg2val)
                )
            arg = np.clip(np.abs(ev) / self.kT, 0.0, _FERMI_ARG_CLIP)
            Omega_kn = np.minimum(0.0, ev) - self.kT * np.log1p(np.exp(-arg))
            return np.sum(self.k_weights[:, None] * Omega_kn)
        
        Ωp = omega(Q + dQ, Q_Eg2)
        Ω0 = omega(Q, Q_Eg2)
        Ωm = omega(Q - dQ, Q_Eg2)
        
        # −∂²Ω/∂Q²: positive for a stable metal (χ_QQ > 0 convention used in G3[2,2]); division by 4.0 due to 2 (sublattice) * 2 (particle-hole) Nambu doubling
        chi_QQ = -(Ωp - 2.0 * Ω0 + Ωm) / (4.0 * eps2)
        chi_QQ_n = chi_QQ / self.g_JT_bare**2

        if not return_matrix:
            return chi_QQ_n
        
        eps2_e = _JT_FD_H2_BASE + _JT_FD_H2_QCOEF * Q_Eg2**2
        dQe = np.sqrt(eps2_e)
        Ωep = omega(Q, Q_Eg2 + dQe)
        Ωem = omega(Q, Q_Eg2 - dQe)
        chi_QQ_eg2 = -(Ωep - 2.0 * Ω0 + Ωem) / (4.0 * eps2_e)

        # Mixed partial via 4-point cross stencil: d²Ω/dQdQ_Eg2 ≈ [Ω(+,+)-Ω(+,-)-Ω(-,+)+Ω(-,-)] / (4 dQ dQe)
        Ω_pp = omega(Q + dQ, Q_Eg2 + dQe)
        Ω_pm = omega(Q + dQ, Q_Eg2 - dQe)
        Ω_mp = omega(Q - dQ, Q_Eg2 + dQe)
        Ω_mm = omega(Q - dQ, Q_Eg2 - dQe)
        d2Omega_cross = (Ω_pp - Ω_pm - Ω_mp + Ω_mm) / (4.0 * dQ * dQe)
        chi_QQ_cross = -d2Omega_cross / 4.0
        
        g_Eg2_2  = max(self.p.g_Eg2**2, _MATH_EPS)
        g_cross  = max(self.g_JT_bare * self.p.g_Eg2, _MATH_EPS)
        chi = np.array([[chi_QQ / self.g_JT_bare**2,      chi_QQ_cross / g_cross],
                        [chi_QQ_cross / g_cross, chi_QQ_eg2 / g_Eg2_2]], dtype=float)
        return chi

    def _diamagnetic_QQ_term(self, M: np.ndarray, Q: float, Quad67: np.ndarray, mu: float, g_t: float, g_J: float, f_k: np.ndarray, V_k_all: np.ndarray) -> float:
        """
        Full explicit-Hamiltonian contact contribution to χ_QQ at fixed M, μ, g_t, g_J and Quad67.
        The complete second derivative includes JT, hopping, AFM and TRW contributions.
        """
        # The outer stencil stays accurate down to a roundoff floor roughly 2-3 orders of magnitude below this step.
        h_QQ = np.sqrt(_JT_FD_H2_BASE + _JT_FD_H2_QCOEF * Q**2)

        dHdQ_m2 = self._calc_dHdQ(M, Q - 2.0 * h_QQ, Quad67, mu, g_t, g_J)
        dHdQ_m1 = self._calc_dHdQ(M, Q - h_QQ, Quad67, mu, g_t, g_J)
        dHdQ_p1 = self._calc_dHdQ(M, Q + h_QQ, Quad67, mu, g_t, g_J)
        dHdQ_p2 = self._calc_dHdQ(M, Q + 2.0 * h_QQ, Quad67, mu, g_t, g_J)

        # 5-point derivative of the complete first-derivative vertex.
        d2HdQ2 = (dHdQ_m2 - 8.0 * dHdQ_m1 + 8.0 * dHdQ_p1 - dHdQ_p2) / (12.0 * h_QQ)

        # Remove numerical anti-Hermitian noise.
        d2HdQ2 = 0.5 * (d2HdQ2 + d2HdQ2.conj().swapaxes(1, 2))
        H_QQ_diag = np.einsum('kin,kij,kjn->kn', V_k_all.conj(), d2HdQ2, V_k_all, optimize=True)

        H_QQ_expect = np.sum(self.k_weights[:, None] * f_k * H_QQ_diag.real)
        return H_QQ_expect / 4.0  # 2 (sublattice) × 2 (particle-hole) Nambu doubling

    def _rpa_closure(self, M: np.ndarray, Q: float, Delta_vec: np.ndarray, Quad67: np.ndarray, mu: float, g_t: float, g_J: float, q: np.ndarray, Gamma_tau: float, V_JT_corr: float, E_k_cache: tuple, apply_diamagnetic_QQ: bool = False, dHdQ_precomputed: np.ndarray = None, diamagnetic_QQ_precomputed: float = None, mechanical: bool = True) -> dict:
        E_k_all, V_k_all = E_k_cache
        eta = max(_ETA_DELTA_FRAC * float(np.sum(np.abs(Delta_vec))), _ETA_GRID_FLOOR * self.p.t0)
        dk = 2.0 * np.pi / _NK
        nx, ny = (int(round(q[i] / dk)) % _NK for i in range(2))
        shift_idx = self.shift_table[nx, ny]
        V_kQ, E_kQ = V_k_all[shift_idx], E_k_all[shift_idx]
        f_k, f_kQ = _fermi_function(E_k_all, self.kT), _fermi_function(E_kQ, self.kT)
        kernel = _lehmann_kernel(f_k, f_kQ, E_k_all, E_kQ, eta, self.kT) * self.k_weights[:, None, None]

        if mechanical:
            dHdQ = dHdQ_precomputed if dHdQ_precomputed is not None else self._calc_dHdQ(M, Q, Quad67, mu, g_t, g_J)
        else:
            dH_Q = (self.g_JT_bare * self.B1g_24).astype(complex)
            dHdQ = np.broadcast_to(dH_Q[None], (len(E_k_all), _N_BDG, _N_BDG))
        if apply_diamagnetic_QQ and not mechanical:
            raise ValueError("The diamagnetic QQ term requires the full mechanical Q vertex.")
        dHdQ_q = 0.5 * (dHdQ + dHdQ[shift_idx])

        n_k = len(E_k_all)
        chunk_size = min(128, n_k)
        n_vertex = _N_RPA_SPIN_CHANNELS + 1
        buf = self._chi_MA_buf
        if buf is None or buf.shape != (n_vertex, chunk_size, _N_BDG, _N_BDG):
            buf = self._chi_MA_buf = np.empty((n_vertex, chunk_size, _N_BDG, _N_BDG), dtype=complex)
        G = np.zeros((n_vertex, n_vertex), dtype=complex)
        spin_ops = [self.Tau_nambu_channels[ax][c] for ax in _SPIN_AXES for c in range(_N_PAIR_SECTORS)]
        spin_ops.extend(self.S_inter_nambu[ax] for ax in _SPIN_AXES)

        for lo in range(0, n_k, chunk_size):
            hi = min(lo + chunk_size, n_k)
            sl = slice(lo, hi)
            nc = hi - lo
            for row, O in enumerate(spin_ops):
                buf[row, :nc] = np.einsum('kan,ab,kbm->knm', V_k_all[sl].conj(), O, V_kQ[sl], optimize=True)
            buf[_N_RPA_SPIN_CHANNELS, :nc] = np.einsum('kan,kab,kbm->knm', V_k_all[sl].conj(), dHdQ_q[sl], V_kQ[sl], optimize=True)
            X = buf[:, :nc].reshape(n_vertex, -1)
            G += ((X * kernel[sl].reshape(1, -1)) @ X.conj().T) / 4.0

        chi0 = 0.5 * (G.real + G.real.T)
        if apply_diamagnetic_QQ:
            dia_QQ = self._diamagnetic_QQ_term(M, Q, Quad67, mu, g_t, g_J, f_k, V_k_all) if diamagnetic_QQ_precomputed is None else float(diamagnetic_QQ_precomputed)
            chi0[_N_RPA_SPIN_CHANNELS, _N_RPA_SPIN_CHANNELS] -= dia_QQ

        chi0_spin_bare = chi0[:_N_RPA_SPIN_CHANNELS, :_N_RPA_SPIN_CHANNELS].copy()
        chi0[:_N_RPA_SPIN_CHANNELS, _N_RPA_SPIN_CHANNELS] /= self.g_JT_bare
        chi0[_N_RPA_SPIN_CHANNELS, :_N_RPA_SPIN_CHANNELS] /= self.g_JT_bare
        chi0[_N_RPA_SPIN_CHANNELS, _N_RPA_SPIN_CHANNELS] /= self.g_JT_bare**2

        # Moriya damping is applied in the operator-orthonormalized basis and dresses the spin–Q cross response consistently.
        chi0 = _moriya_damp_matrix(chi0, self.p.spin_exchange_gram, Gamma_tau, _N_RPA_SPIN_CHANNELS)
        ev, evc = np.linalg.eigh(chi0)
        if ev[0] < 0.0:
            chi0 = (evc * np.maximum(ev, 0.0)) @ evc.T
            chi0 = 0.5 * (chi0 + chi0.T)

        Jx, Jy = self.p.exchange_tensors_rpa(Q, g_J)
        cqx, cqy = np.cos(q[:2])
        far = -4.0 * self.p.J2_over_J1 * cqx * cqy - 2.0 * self.p.J3_over_J1 * (np.cos(2.0*q[0]) + np.cos(2.0*q[1]))
        J_q = -2.0 * (Jx * cqx + Jy * cqy) + 0.5 * far * (Jx + Jy)
        J_q = 0.5 * (J_q + J_q.T)

        U = np.zeros((_N_RPA_SPIN_CHANNELS + 1, _N_RPA_SPIN_CHANNELS + 1), dtype=float)
        U[:_N_RPA_SPIN_CHANNELS, :_N_RPA_SPIN_CHANNELS] = J_q
        U[_N_RPA_SPIN_CHANNELS, _N_RPA_SPIN_CHANNELS] = float(V_JT_corr)
        w_chi, v_chi = np.linalg.eigh(chi0)
        sqrt_chi = (v_chi * np.sqrt(np.maximum(w_chi, 0.0))) @ v_chi.T
        K = np.eye(n_vertex) - sqrt_chi @ U @ sqrt_chi
        K = 0.5 * (K + K.T)

        paulis = (_SIGMA_X, _SIGMA_Y, _SIGMA_Z)
        S_coeff = np.zeros((3, _N_SPIN_CHANNELS), dtype=float)
        for ia, ax in enumerate(_SPIN_AXES):
            for c, cidx in enumerate(_CHANNEL_ORB_IDX):
                block = self.p.S_ops[ax][np.ix_(cidx, cidx)]
                for a, sigma in enumerate(paulis):
                    S_coeff[ia, a * _N_PAIR_SECTORS + c] = float(np.real(np.trace(sigma @ block)))
        C_spin = np.zeros((3, _N_RPA_SPIN_CHANNELS), dtype=float)
        C_spin[:, :_N_SPIN_CHANNELS] = S_coeff
        C_spin[:, _N_SPIN_CHANNELS:] = np.eye(3)
        transverse_axes = [i for i, ax in enumerate(_SPIN_AXES) if ax != self.p.M_axis]
        B_trans = C_spin[transverse_axes] @ sqrt_chi[:_N_RPA_SPIN_CHANNELS]
        _, sing, vh = np.linalg.svd(B_trans, full_matrices=True)
        rank = int(np.sum(sing > max(float(sing[0]) if sing.size else 0.0, _MATH_EPS) * 1e-10))
        T, L = vh[:rank], vh[rank:]
        K_trans = T @ K @ T.T
        if L.size:
            K_trans -= T @ K @ L.T @ np.linalg.pinv(L @ K @ L.T, rcond=1e-10) @ L @ K @ T.T
        transverse_mass = float(np.min(np.linalg.eigvalsh(0.5 * (K_trans + K_trans.T))))

        chi_spin = chi0[:_N_RPA_SPIN_CHANNELS, :_N_RPA_SPIN_CHANNELS]
        M_rpa = np.eye(n_vertex) - chi0 @ U
        stoner = max(float(np.max(np.linalg.eigvals(J_q @ chi_spin).real)),
                     float(np.max(np.linalg.eigvals(chi0 @ U).real)))
        det = float(np.linalg.det(M_rpa))
        det_floor = max(_MATH_EPS, 1e-4 * float(np.linalg.norm(M_rpa)))
        det_safe = (math.copysign(det_floor, det) if det != 0.0 else det_floor) if abs(det) < det_floor else det
        unstable = not np.isfinite(stoner) or stoner >= _RPA_STONER_LIMIT
        if unstable:
            nan3 = np.full((3, 3), np.nan, dtype=float)
            return {
                'chi_SS': float('nan'), 'chi_SQ': float('nan'), 'chi_QQ': float('nan'),
                'chi_SS_tensor': nan3, 'chi_pm': complex(np.nan, np.nan),
                'det': det_safe, 'stoner': float(stoner), 'transverse_mass': transverse_mass,
                'chi0_spin_bare': chi0_spin_bare, 'J_q': J_q,
                'valid': False, 'unstable': True,
                'near_qcp': bool(stoner >= _RPA_STONER_WARN),
            }

        chi_rpa = np.linalg.solve(M_rpa, chi0)
        chi_rpa = 0.5 * (chi_rpa + chi_rpa.T)
        chi_spin = chi_rpa[:_N_RPA_SPIN_CHANNELS, :_N_RPA_SPIN_CHANNELS]
        chi_SQ = chi_rpa[:_N_RPA_SPIN_CHANNELS, _N_RPA_SPIN_CHANNELS]
        chi_SS_tensor = C_spin @ chi_spin @ C_spin.T
        chi_SS_tensor = 0.5 * (chi_SS_tensor + chi_SS_tensor.T)
        axis_idx = _SPIN_AXES.index(self.p.M_axis)
        chi_SS_axis = float(chi_SS_tensor[axis_idx, axis_idx])
        chi_SQ_axis = float(C_spin[axis_idx] @ chi_SQ)
        chi_pm = complex(np.array([1.0, 1j, 0.0]) @ chi_SS_tensor @ np.array([1.0, -1j, 0.0]))

        return {
            'chi_SS': chi_SS_axis,
            'chi_SQ': chi_SQ_axis,
            'chi_QQ': float(chi_rpa[_N_RPA_SPIN_CHANNELS, _N_RPA_SPIN_CHANNELS]),
            'chi_SS_tensor': chi_SS_tensor,
            'chi_pm': chi_pm,
            'det': det_safe,
            'stoner': float(stoner),
            'transverse_mass': transverse_mass,
            'chi0_spin_bare': chi0_spin_bare,
            'J_q': J_q,
            'valid': True, 'unstable': False,
            'near_qcp': bool(stoner >= _RPA_STONER_WARN),
        }

    def _transverse_stability_grid(self, M: np.ndarray, Q: float, Delta_vec: np.ndarray, Quad67: np.ndarray, mu: float, g_t: float, g_J: float, Gamma_tau: float, V_JT_corr: float, E_k_cache: tuple, dHdQ: np.ndarray, n_q: int = _TRANSVERSE_Q_N) -> dict:
        q_idx = np.unique(np.rint(np.arange(n_q) * _NK / n_q).astype(int)) % _NK
        dk = 2.0 * np.pi / _NK
        axes = [i for i, ax in enumerate(_SPIN_AXES) if ax != self.p.M_axis]
        mass_min, mass_q, chi_max, chi_q = float('inf'), np.zeros(2), 0.0, np.zeros(2)
        mass_grid = np.empty((len(q_idx), len(q_idx)), dtype=float)
        chi_valid = False
        f_k = _fermi_function(E_k_cache[0], self.kT)
        dia_QQ = self._diamagnetic_QQ_term(M, Q, Quad67, mu, g_t, g_J, f_k, E_k_cache[1])
        for i, ix in enumerate(q_idx):
            for j, iy in enumerate(q_idx):
                q = np.array([ix * dk, iy * dk])
                rp = self._rpa_closure(M, Q, Delta_vec, Quad67, mu, g_t, g_J, q, Gamma_tau, V_JT_corr, E_k_cache, apply_diamagnetic_QQ=True, dHdQ_precomputed=dHdQ, diamagnetic_QQ_precomputed=dia_QQ)
                mass = float(rp.get('transverse_mass', float('nan')))
                mass_grid[i, j] = mass
                if np.isfinite(mass) and mass < mass_min:
                    mass_min, mass_q = mass, q.copy()
                if rp.get('valid', True) and np.all(np.isfinite(rp['chi_SS_tensor'])):
                    chi_t = rp['chi_SS_tensor'][np.ix_(axes, axes)]
                    chi_t_max = float(np.max(np.linalg.eigvalsh(0.5 * (chi_t + chi_t.T))))
                    chi_valid = True
                    if chi_t_max > chi_max:
                        chi_max, chi_q = chi_t_max, q.copy()
        finite_mass = bool(np.all(np.isfinite(mass_grid)))
        return {'stable': bool(finite_mass and mass_min >= _HESS_NEG_TOL), 'valid': chi_valid, 'mass_grid': mass_grid, 'q_grid': q_idx * dk, 'mass_min': float(mass_min), 'q_min': mass_q, 'chi_perp_max': float(chi_max), 'q_chi_max': chi_q, 'n_q': int(len(q_idx) ** 2)}

    def _cluster_M_hessian_at_zero(self, mu: float, g_t: float, g_J: float) -> np.ndarray:
        M0 = np.zeros(_N_MOM, dtype=float)
        X0 = np.zeros(_N_QUAD67, dtype=complex)
        J = self.p.exchange_weiss_tensor(0.0, g_J, self.p.M_axis)
        nodes, _, trw = self._cluster_fs_quadrature(M0, 0.0, X0, mu, g_t, g_J, n_beta=1)
        H = self._build_H_cluster(M0, 0.0, _Z_EFF, X0, mu, g_t, g_J, float(nodes[0]), trw, True)
        evals, evecs = _eigh_blocks(H)
        E = np.asarray(evals, dtype=float) - float(evals[0])
        beta = 1.0 / self.kT
        p = np.exp(np.clip(-beta * E, -700.0, 0.0))
        p /= max(float(p.sum()), _MATH_EPS)
        ids = np.flatnonzero(p > 1e-14)
        Vlo = evecs[:, ids]
        eta = max(_ETA_T_FRAC * self.kT, _ETA_GRID_FLOOR * self.p.t0)
        dE = E[None, :] - E[ids, None]
        dp = p[ids, None] - p[None, :]
        kernel = np.empty_like(dE)
        mask = np.abs(dE) > eta
        kernel[mask] = dp[mask] / dE[mask]
        kernel[~mask] = beta * 0.5 * (p[ids, None] + p[None, :])[~mask]
        factor = np.where(p > 1e-14, 1.0, 2.0)[None, :]
        eye = csr_matrix(np.eye(_N_ORB, dtype=complex))
        ops_eig = []
        for op in self.p.M_ops:
            O = csr_matrix((_N_ORB**_CLUSTER_SIZE, _N_ORB**_CLUSTER_SIZE), dtype=complex)
            for site, sign in enumerate(_SIGN_M):
                factors = [eye] * _CLUSTER_SIZE
                factors[site] = csr_matrix(op)
                term = _sparse_kron(_sparse_kron(_sparse_kron(factors[0], factors[1], format='csr'), factors[2], format='csr'), factors[3], format='csr')
                O += 0.5 * sign * term
            Oe = Vlo.conj().T @ (O @ evecs)
            avg = float(np.sum(p[ids] * Oe[np.arange(ids.size), ids].real))
            Oe[:, ids] -= avg * np.eye(ids.size)
            ops_eig.append(Oe)
        chi_exact = np.empty((_N_MOM, _N_MOM), dtype=float)
        for a in range(_N_MOM):
            for b in range(a, _N_MOM):
                value = float(np.sum(kernel * factor * ops_eig[a] * ops_eig[b].conj()).real)
                chi_exact[a, b] = chi_exact[b, a] = value

        h0 = self.build_local_hamiltonian_for_bdg(+1.0, M0, J, mu, _Z)
        e0, u0 = np.linalg.eigh(h0)
        ep = e0 - float(e0[0])
        pp = np.exp(np.clip(-beta * ep, -700.0, 0.0))
        pp /= max(float(pp.sum()), _MATH_EPS)
        de = ep[None, :] - ep[:, None]
        dp0 = pp[:, None] - pp[None, :]
        k0 = np.empty_like(de)
        m0 = np.abs(de) > eta
        k0[m0] = dp0[m0] / de[m0]
        k0[~m0] = beta * 0.5 * (pp[:, None] + pp[None, :])[~m0]
        Oloc = [u0.conj().T @ op @ u0 for op in self.p.M_ops]
        chi_mf = np.empty((_N_MOM, _N_MOM), dtype=float)
        for a in range(_N_MOM):
            for b in range(a, _N_MOM):
                value = float(np.sum(k0 * Oloc[a] * Oloc[b].conj()).real)
                chi_mf[a, b] = chi_mf[b, a] = value

        H_exact = _Z_EFF * J - _Z_EFF**2 * (J.T @ chi_exact @ J)
        H_mf = _Z * J - _Z**2 * (J.T @ chi_mf @ J)
        return 0.5 * ((H_exact - H_mf) + (H_exact - H_mf).T)

    def _moriya_gamma_tau_from_landau(self, target_doping: float, mu: float, g_t: float, g_J: float) -> float:
        """Classical SCR closure only when the M=0 state has a resolved positive quadratic and quartic stiffness."""
        cache = self.__dict__.setdefault('_moriya_scr_cache', {})
        key = (round(float(target_doping), 8), round(float(g_t), 9), round(float(g_J), 9), round(float(self.kT), 10))
        if key in cache:
            self._moriya_scr_info = cache[key]
            return float(cache[key]['Gamma_tau'])

        Q0 = 0.0
        M0 = np.zeros(_N_MOM, dtype=float)
        D0 = np.zeros(_N_DELTA, dtype=complex)
        X0 = np.zeros(_N_QUAD67, dtype=complex)
        mu0, _ = self._find_mu_for_density(target_doping, M0, Q0, D0, X0, mu, g_t, g_J)
        dFc_ref = self._dFc_reference(target_doping, mu0, g_t, g_J)
        eps_M = np.full(_N_MOM, 3e-3, dtype=float)      # F_bulk noise ~1e-9 eV (μ re-fit): a 1e-4 step puts ~0.07 eV² of noise on the off-diagonal Hessian; 3e-3 is still ≪ kT/(Weiss splitting per unit M)
        def F_bulk(Mc: np.ndarray) -> float:
            mu_m, n_m = self._find_mu_for_density(target_doping, Mc, Q0, D0, X0, mu0, g_t, g_J)
            return self._canonical_free_energy(target_doping, Mc, Q0, D0, X0, mu_m, g_t, g_J, 0.0, 0.0, mu_n=(mu_m, n_m))
        _, _, H_bulk = _fd_grad_hessian(F_bulk, M0, eps_M, need_grad=True)
        H_cluster = self._cluster_M_hessian_at_zero(mu0, g_t, g_J)
        _P_g = _moment_gauge_projector(self.p._exchange_J_q(Q0, g_J, np.pi, np.pi))
        H_bulk, H_cluster = _stiffen_gauge(H_bulk, _P_g), _stiffen_gauge(H_cluster, _P_g)
        H0 = H_bulk + H_cluster
        H0 = 0.5 * (H0 + H0.T)
        _w, _V = np.linalg.eigh(H0)
        soft_eig = float(_w[0])
        ray_has_g6 = bool(abs(_V[0, 0]) >= _MORIYA_SOFT_MIN_G6)
        n_ray = (_V[:, 0] / _V[0, 0]) if ray_has_g6 else _V[:, 0] / np.linalg.norm(_V[:, 0])
        ray_kind = 'Γ6-normalized soft Hessian mode' if ray_has_g6 else 'soft mode with weak Γ6 component'
        a_hessian = float(n_ray @ H0 @ n_ray)
        a_bulk_hessian = float(n_ray @ H_bulk @ n_ray)
        a_cluster_hessian = float(n_ray @ H_cluster @ n_ray)
        if not ray_has_g6 or a_hessian <= 0.0:
            status = 'disabled_soft_mode_not_G6' if not ray_has_g6 else 'disabled_negative_quadratic'
            info = {'a_landau': a_hessian, 'a_bulk': a_bulk_hessian, 'a_cluster': a_cluster_hessian,
                    'a_hessian': a_hessian, 'a_rel_change': float('nan'),
                    'b_landau': float('nan'), 'b_bulk': float('nan'), 'b_cluster': float('nan'),
                    'b_coarse': float('nan'), 'b_noise': float('nan'), 'b_rel_change': float('nan'), 'b_reliable': False, 'c2': float('nan'),
                    'landau_step': float('nan'), 'landau_step_coarse': float('nan'), 'landau_ray': n_ray.copy(),
                    'landau_ray_kind': ray_kind, 'soft_hessian_eig': soft_eig, 'chi_bz': float('nan'),
                    'chi_afm': float('nan'), 'chi_ratio': float('nan'), 'Gamma_tau': 0.0, 'n_q': 0, 'scr_status': status}
            _scf_log('MORIYA-WARN', f"M=0 is not a suitable Γ6 paramagnetic SCR reference (soft Hessian eig={soft_eig:+.3e}, a_M={a_hessian:+.4e}, ray={ray_kind}); Γτ=0")
            cache[key] = info
            self._moriya_scr_info = info
            return 0.0

        _parts_cache = {}
        def F_parts(Mval: float) -> Tuple[float, float]:
            key_m = round(float(Mval), 14)
            if key_m in _parts_cache:
                return _parts_cache[key_m]
            Mc = M0 + Mval * n_ray
            mu_m, n_m = self._find_mu_for_density(target_doping, Mc, Q0, D0, X0, mu0, g_t, g_J)
            F_bulk = self._canonical_free_energy(target_doping, Mc, Q0, D0, X0, mu_m, g_t, g_J, 0.0, 0.0, mu_n=(mu_m, n_m))
            F_cluster = self._dF_cluster(Mc, Q0, D0, X0, mu_m, g_t, g_J)[0] - dFc_ref
            _parts_cache[key_m] = (float(F_bulk), float(F_cluster))
            return _parts_cache[key_m]

        Jpp = self.p._exchange_J_q(Q0, g_J, np.pi, np.pi)
        _s_amp = np.array([np.max(np.abs(np.linalg.eigvalsh(O))) for O in self.p.M_ops])
        h_per_M = float(np.max(np.abs(Jpp @ n_ray) * _s_amp))
        h_coarse = float(np.clip(_MORIYA_LW_KT_FRAC * self.kT / (2.0 * max(h_per_M, _MATH_EPS)),
                                 2.0 * _MORIYA_LANDAU_M_STEP_MIN, _MORIYA_LANDAU_M_STEP))
        h_fine = 0.5 * h_coarse

        def landau_at_step(h: float, part: int) -> Tuple[float, float]:
            vals = [F_parts(x * h)[part] for x in (-2.0, -1.0, 0.0, 1.0, 2.0)]
            Fm2, Fm1, F0, Fp1, Fp2 = vals
            a = (-Fm2 + 16.0 * Fm1 - 30.0 * F0 + 16.0 * Fp1 - Fp2) / (12.0 * h**2)
            b = (Fm2 - 4.0 * Fm1 + 6.0 * F0 - 4.0 * Fp1 + Fp2) / (6.0 * h**4)
            return float(a), float(b)

        (a_bulk, b_bulk), (a_cluster, b_cluster) = (landau_at_step(h_fine, part) for part in (0, 1))
        (_, b_bulk_coarse), (_, b_cluster_coarse) = (landau_at_step(h_coarse, part) for part in (0, 1))
        a_landau, b_landau = a_bulk + a_cluster, b_bulk + b_cluster
        a_rel_change = abs(a_landau - a_hessian) / max(abs(a_landau), abs(a_hessian), _MATH_EPS)
        b_coarse = b_bulk_coarse + b_cluster_coarse
        b_noise = math.sqrt(140.0) * _FULL_RELAX_F_NOISE / (6.0 * h_fine**4)
        b_rel_change = abs(b_landau - b_coarse) / max(abs(b_landau), b_noise, _MATH_EPS)
        b_reliable = bool(np.isfinite(b_landau) and b_landau > _MORIYA_B_NOISE_SIGMA * b_noise
                          and b_coarse > 0.0 and b_rel_change <= _MORIYA_B_REL_TOL)
        a_reliable = bool(a_landau > 0.0 and a_rel_change <= _MORIYA_B_REL_TOL)
        M_ray_op = np.einsum('d,dij->ij', n_ray, self.p.M_ops, optimize=True)
        c2 = (2.0 * np.max(np.abs(np.linalg.eigvalsh(M_ray_op))))**2
        coeff = c2**2 * b_landau * self.kT
        if not a_reliable or not b_reliable or coeff <= 0.0:
            status = 'disabled_negative_quadratic' if not a_reliable else 'disabled_unreliable_quartic'
            info = {'a_landau': float(a_landau), 'a_bulk': float(a_bulk), 'a_cluster': float(a_cluster),
                    'a_hessian': float(a_hessian), 'a_rel_change': float(a_rel_change),
                    'b_landau': float(b_landau), 'b_bulk': float(b_bulk), 'b_cluster': float(b_cluster),
                    'b_coarse': float(b_coarse), 'b_noise': float(b_noise), 'b_rel_change': float(b_rel_change), 'b_reliable': bool(b_reliable), 'c2': float(c2),
                    'landau_step': h_fine, 'landau_step_coarse': h_coarse, 'landau_ray': n_ray.copy(),
                    'landau_ray_kind': ray_kind, 'soft_hessian_eig': soft_eig, 'chi_bz': float('nan'),
                    'chi_afm': float('nan'), 'chi_ratio': float('nan'), 'Gamma_tau': 0.0, 'n_q': 0, 'scr_status': status}
            _scf_log('MORIYA-WARN', f"SCR disabled: a_M={a_landau:+.4e} (Hessian={a_hessian:+.4e}, Δa/a={a_rel_change:.2f}), b_M={b_landau:+.4e} (coarse={b_coarse:+.4e}, σ_b≈{b_noise:.2e}, Δb/b={b_rel_change:.2f})")
            cache[key] = info
            self._moriya_scr_info = info
            return 0.0

        vbdg = self._get_vbdg()
        E_k_cache = self._get_chi0_norm_cache(M0, Q0, X0, mu0, g_t, g_J, vbdg)
        n_q = _NK if _NK <= 16 else min(_MORIYA_Q_N, _NK)
        q_idx = np.unique(np.rint(np.arange(n_q) * _NK / n_q).astype(int)) % _NK
        dk = 2.0 * np.pi / _NK
        q_data = []
        for ix in q_idx:
            for iy in q_idx:
                q = np.array([ix * dk, iy * dk])
                rp = self._rpa_closure(M0, Q0, D0, X0, mu0, g_t, g_J, q, 0.0, 0.0, E_k_cache, mechanical=False)
                w, U = np.linalg.eigh(rp['chi0_spin_bare'])
                q_data.append((int(ix), int(iy), np.maximum(w, 0.0), U, rp['J_q']))

        axis_idx = _SPIN_AXES.index(self.p.M_axis)
        B_mom = np.zeros((_N_RPA_SPIN_CHANNELS, _N_MOM), dtype=float)
        for c, cidx in enumerate(_CHANNEL_ORB_IDX):
            block = self.p.M_ops[c][np.ix_(cidx, cidx)]
            for a, sigma in enumerate((_SIGMA_X, _SIGMA_Y, _SIGMA_Z)):
                B_mom[3 * a + c, c] = float(np.real(np.trace(sigma @ block)))
        B_mom[_N_SPIN_CHANNELS + axis_idx, _I_M_INT] = 1.0
        ray_vertex = B_mom @ n_ray
        eye = np.eye(_N_RPA_SPIN_CHANNELS)

        def chi_bz(Gamma: float) -> Tuple[float, float]:
            values, chi_afm = [], 0.0
            for ix, iy, w, U, Jq in q_data:
                chi0_bare = (U * w) @ U.T
                chi0 = _moriya_damp_matrix(chi0_bare, self.p.spin_exchange_gram, Gamma, _N_RPA_SPIN_CHANNELS)
                stoner = float(np.max(np.linalg.eigvals(Jq @ chi0).real))
                if (not np.isfinite(stoner)) or stoner >= _RPA_STONER_LIMIT:
                    return float('inf'), float('inf')
                chi_rpa = np.linalg.solve(eye - chi0 @ Jq, chi0)
                chi_rpa = 0.5 * (chi_rpa + chi_rpa.T)
                value = float(ray_vertex @ chi_rpa @ ray_vertex)
                values.append(value)
                if ix == _NK // 2 and iy == _NK // 2:
                    chi_afm = value
            return float(np.mean(values)), float(chi_afm)

        M_ray_op = np.einsum('d,dij->ij', n_ray, self.p.M_ops, optimize=True)
        c2 = (2.0 * np.max(np.abs(np.linalg.eigvalsh(M_ray_op))))**2
        coeff = c2**2 * b_landau * self.kT
        chi0_bz, _ = chi_bz(0.0)

        def _scr_residual(gamma: float) -> float:
            chi_mean, _ = chi_bz(float(gamma))
            if not np.isfinite(chi_mean):
                return -1e300
            return float(gamma - coeff * chi_mean)

        g_hi = max(1e-10, coeff * (chi0_bz if np.isfinite(chi0_bz) else 1.0), 1e-8)
        for _ in range(80):
            f_hi = _scr_residual(g_hi)
            if np.isfinite(f_hi) and f_hi > 0.0:
                break
            g_hi *= 2.0
        else:
            f_hi = -1e300
        Gamma_tau, scr_status = 0.0, 'no_finite_stable_branch'
        if np.isfinite(f_hi) and f_hi > 0.0:
            grid = np.geomspace(max(g_hi * 1e-12, 1e-12), g_hi, 240)
            f_grid = np.asarray([_scr_residual(float(g)) for g in grid])
            brackets = [(float(grid[i]), float(grid[i + 1])) for i in range(len(grid) - 1)
                        if np.isfinite(f_grid[i]) and np.isfinite(f_grid[i + 1]) and f_grid[i] <= 0.0 <= f_grid[i + 1]]
            roots = [float(brentq(_scr_residual, lo, hi, xtol=1e-12, rtol=1e-9)) for lo, hi in brackets]
            roots = [g for g in roots if abs(_scr_residual(g)) <= 1e-6 * max(g, 1e-9)]
            if roots:
                Gamma_tau, scr_status = roots[0], 'self_consistent_stable_root'
            else:
                scr_status = 'no_stable_bracket'

        chi_bz_final, chi_afm = chi_bz(Gamma_tau)
        info = {'a_landau': float(a_landau), 'a_bulk': float(a_bulk), 'a_cluster': float(a_cluster),
                'b_landau': float(b_landau), 'b_bulk': float(b_bulk), 'b_cluster': float(b_cluster),
                'a_hessian': float(a_hessian), 'a_rel_change': float(a_rel_change),
                'b_coarse': float(b_coarse), 'b_noise': float(b_noise), 'b_rel_change': float(b_rel_change), 'b_reliable': b_reliable, 'c2': float(c2),
                'landau_step': h_fine, 'landau_step_coarse': h_coarse, 'landau_ray': n_ray.copy(), 'landau_ray_kind': ray_kind,
                'soft_hessian_eig': soft_eig, 'chi_bz': chi_bz_final, 'chi_afm': chi_afm,
                'chi_ratio': chi_bz_final / max(chi_afm, _MATH_EPS) if np.isfinite(chi_bz_final) and np.isfinite(chi_afm) else float('nan'),
                'Gamma_tau': float(Gamma_tau), 'n_q': len(q_data), 'scr_status': scr_status}
        cache[key] = info
        self._moriya_scr_info = info
        return float(Gamma_tau)

    def preflight_report(self, target_doping: float, M: np.ndarray, Q: float, Delta_vec: np.ndarray, Quad67: np.ndarray, mu: float, mu0: float, tx_bare: float, ty_bare: float, g_t: float, g_J: float, J_eff: float, Gamma_tau: float, F_cluster: dict, E_k_cache: tuple, vertex_cache: dict):
        params = self.p
        omega0_bare = math.sqrt(max(_JT_PHONON_EV2_CONST * self._K_bare / self.p.M_eff, 0.0))
        g_Delta_s, g_Delta_ad, g_Delta_bd = self.estimate_gutzwiller_factors_occupation_based(target_doping, M, Q, Quad67, mu, g_t, g_J)
        t_eff  = g_t * self.p.hopping_scale(Q)
        J_over_t0 = params.exchange_channels(0.0, g_J)[0][0] / params.t0
        dCF_over_teff   = params.Delta_CF / max(t_eff, _MATH_EPS)
        U_over_t0       = params.U_dd / max(params.t0, _MATH_EPS)
        omega_over_teff = omega0_bare / max(t_eff, _MATH_EPS)
        omega_over_dCF  = omega0_bare / max(params.Delta_CF, _MATH_EPS)
        dB1g_over_dCF   = abs(params.Delta_B1g_static) / max(params.Delta_CF, _MATH_EPS)
        kTc_over_teff   = _TC_TARGET_K / _EV_TO_K / max(t_eff, _MATH_EPS)
        g7split_over_kT = abs(params.g7split) / max(params.kT, _MATH_EPS)
        _omega_suppressed = (omega0_bare * 1e3) < 0.5

        def _flag(ok, good, bad):
            return ("✓ " + good) if ok else ("⚠ " + bad)

        _scf_log("PREFLIGHT",
            f"T_c^target={_TC_TARGET_K:.0f} K (kTc/t_eff={kTc_over_teff:.2f})")

        _scf_log("PREFLIGHT", "  " + _flag(
            omega_over_dCF < 1.0,
            f"ω₀/Δ_CF={omega_over_dCF:.2f} < 1 — phonon below doublet gap (no Γ6↔Γ7 scattering by the phonon)",
            f"ω₀/Δ_CF={omega_over_dCF:.2f} ≥ 1 — phonon can scatter between doublets"))
        _scf_log("PREFLIGHT", "  " + _flag(
            5.0 <= U_over_t0 <= 20.0,
            f"U_dd/t0={U_over_t0:.1f} ∈ [5, 20] — intermediate charge-transfer",
            f"U_dd/t0={U_over_t0:.1f} outside [5, 20] — {'weak coupling, no Mott' if U_over_t0 < 5.0 else 'large-U slave-boson regime (g_t, g_J exact); itinerant coherence reduced'}"))
        _scf_log("PREFLIGHT", "  " + _flag(
            J_over_t0 < 1.0,
            f"J_A1g/t0={J_over_t0:.2f} < 1 — itinerant BdG valid (cuprate range)",
            f"J_A1g/t0={J_over_t0:.2f} ≥ 1 — strong superexchange (needed by SC-triggered JT); itinerant BdG marginal"))
        _scf_log("PREFLIGHT", "  " + _flag(
            (not _omega_suppressed) and omega_over_teff < 0.5,
            f"ω₀/t_eff={omega_over_teff:.2f} < 0.5 — adiabatic (static Q valid)",
            (f"ω₀≈{omega0_bare*1e3:.2f} meV — RPA phonon instability (χ_QQ has absorbed K_lattice); static-Q at spontaneous-JT edge"
            if _omega_suppressed else
            f"ω₀/t_eff={omega_over_teff:.2f} ≥ 0.5 — quantum phonon, static Q invalid (decrease K_lattice or increase M_eff)")))
        _scf_log("PREFLIGHT", "  " + _flag(
            dCF_over_teff < 2.0,
            f"Δ_CF/t_eff={dCF_over_teff:.2f} < 2 — Γ7a inside the coherent band",
            f"Δ_CF/t_eff={dCF_over_teff:.2f} ≥ 2 — Γ7a near band edge, JT channel weakened"))
        _scf_log("PREFLIGHT", "  " + _flag(
            g7split_over_kT > 2.0,
            f"Γ7split/kT={g7split_over_kT:.1f} > 2 — Γ7a/Γ7b resolved",
            f"Γ7split/kT={g7split_over_kT:.1f} ≤ 2 — Γ7a/Γ7b near-degenerate, JT partner ambiguous"))
        _scf_log("PREFLIGHT", "  " + _flag(
            dB1g_over_dCF < 0.1,
            f"Δ_B1g/Δ_CF={dB1g_over_dCF:.2e} < 0.1 — D4h good approximation",
            f"Δ_B1g/Δ_CF={dB1g_over_dCF:.2e} ≥ 0.1 — static B1g breaks D4h, mechanism modified"))
        _scf_log("PREFLIGHT", "  " + _flag(
            kTc_over_teff < 0.5,
            f"kTc/t_eff={kTc_over_teff:.2f} < 0.5 — Tc below coherence scale",
            f"kTc/t_eff={kTc_over_teff:.2f} ≥ 0.5 — target Tc above mean-field BdG scale: MF Tc is a lower bound, λ_lin_max is the real indicator"))
        
        scr = self._moriya_scr_info
        _scf_log("MORIYA", f"  c²={scr.get('c2', float('nan')):.5f}; a_M={scr['a_landau']:+.4e}; b_M={scr['b_landau']:+.4e} (h={scr.get('landau_step', float('nan')):.4f}, Δb/b={scr.get('b_rel_change', float('nan')):.2f}, σ_b={scr.get('b_noise', float('nan')):.2e}); ray={scr.get('landau_ray_kind', '?')}; SCR={scr.get('scr_status', '?')}; Γ_τ={Gamma_tau*1e3:.2f} meV")

        total_n   = np.sum(self._compute_orbital_densities(*E_k_cache))
        beta_all  = self.p.wave_function_weight(tx_bare, ty_bare, self.k_points[:, 0], self.k_points[:, 1])
        b1g_ratio = float(np.linalg.norm(self.B1g_offdiag)) / max(float(np.linalg.norm(np.diag(self.B1g_op))), _MATH_EPS)
        b1g_weight = float(b1g_ratio / (1.0 + b1g_ratio))
        _w_fs = np.einsum('k,kc->c', vertex_cache['fs_weights'], vertex_cache['fs_doublet_weights'])
        _w_fs = _w_fs / max(_w_fs.sum(), _MATH_EPS)
        _delta_B1g = self._eval_B1g_and_kweights_at_Q(target_doping, M, Q, Delta_vec, Quad67, mu, g_t, g_J)[0] \
                    - self._eval_B1g_and_kweights_at_Q(target_doping, M, Q, np.zeros(_N_DELTA, dtype=complex), Quad67, mu0, g_t, g_J)[0]
        _doublet_tag = ('mixed local-doublet composition' if 0.5 < _w_fs[0] <= 0.85
                        else 'Γ6-dominated local-doublet composition' if _w_fs[0] > 0.85
                        else 'Γ7-dominated local-doublet composition')
        _scf_log("PREFLIGHT",
            f"coupling: g_t={g_t:.4f}  g_J={g_J:.4f}  g_Δs={g_Delta_s:.4f}  g_Δad={g_Delta_ad:.4f}  g_Δbd={g_Delta_bd:.4f}")
        _scf_log("PREFLIGHT",
            f"state: δ={target_doping:.4f}  n={total_n:.6f} (target {1.0 - target_doping:.6f})  "
            f"b1g_weight={b1g_weight:.4f} [{'SC-triggered only' if b1g_weight > 0.90 else 'partial D2h mixing'}]  "
            f"frac_low={float(np.mean(beta_all < 0.25)):.4f}  δB1g(Δ)={_delta_B1g:+.4f}")
        _scf_log("PREFLIGHT",
            f"state: E_F doublet Γ6={_w_fs[0]:.2f} Γ7a={_w_fs[1]:.2f} Γ7b={_w_fs[2]:.2f}  [{_doublet_tag}]")

        # ── 4. ⟨B1g⟩ cluster-vs-BdG benchmark (single line) ───────────────
        _B1g_exp = self._eval_B1g_and_kweights_at_Q(target_doping, M, Q, np.zeros(_N_DELTA, dtype=complex), Quad67, mu0, g_t, g_J)[0]
        b_mean = F_cluster['b_mean']
        bA_bdg, bB_bdg = self._bdg_b1g_per_sublattice(*E_k_cache)
        bA_cl = 0.5 * (b_mean[0] + b_mean[2])
        bB_cl = 0.5 * (b_mean[1] + b_mean[3])
        _relA = abs(bA_cl - bA_bdg) / max(abs(bA_cl), abs(bA_bdg), 1e-6)
        _relB = abs(bB_cl - bB_bdg) / max(abs(bB_cl), abs(bB_bdg), 1e-6)
        _scf_log("PREFLIGHT",
            f"⟨B1g⟩: cluster/BdG={np.mean(b_mean)/max(_B1g_exp, _MATH_EPS):.4f}  "
            f"A={bA_cl:+.4f}/{bA_bdg:+.4f} (Δ={_relA:.1%})  B={bB_cl:+.4f}/{bB_bdg:+.4f} (Δ={_relB:.1%})")

        # ── 5. h_afm chain + κ_B1g perturbativity ─────────────────────────
        _s_ax_amp = np.array([np.max(np.abs(np.linalg.eigvalsh(self.S_axis_op[2*_c:2*_c+2, 2*_c:2*_c+2]))) for _c in range(_N_PAIR_SECTORS)])
        h_afm_M0  = float((self.p._exchange_J_q(Q, g_J, np.pi, np.pi) @ np.asarray(M, dtype=float))[0] * _s_ax_amp[0])
        h_Sint_M0 = float((self.p._exchange_J_q(Q, g_J, np.pi, np.pi) @ np.asarray(M, dtype=float))[_I_M_INT] * np.max(np.abs(np.linalg.eigvalsh(self.p.M_ops[_I_M_INT]))))      # Weiss field on the interdoublet S^{M_axis}
        _h_over_halfBW = h_afm_M0 / (_Z * t_eff)
        _h_over_dCF    = h_afm_M0 / abs(self.p.Delta_CF)
        _kappa_over_dCF = max(abs(self.p.kappa_cross[0]), abs(self.p.kappa_cross[1])) / abs(self.p.Delta_CF)
        _scf_log("PREFLIGHT",
            f"h_afm={h_afm_M0*1e3:.1f} meV  h_Sint={h_Sint_M0*1e3:.1f} meV  h_afm/(Z·t_eff)={_h_over_halfBW:.2f} [{'metallic AFM' if _h_over_halfBW < 1.0 else 'marginal/insulating'}]  "
            f"h_afm/Δ_CF={_h_over_dCF:.2f} [{'not marginal' if _h_over_dCF < 0.6 else 'level-crossing proximity'}]  "
            f"κ_B1g/Δ_CF={_kappa_over_dCF:.3f} [{'perturbative' if _kappa_over_dCF < 0.4 else 'Löwdin estimate biased'}]")
        
        _regime = 'subcritical' if vertex_cache['lambda_lin_max'] < 0.7 else ('critical' if vertex_cache['lambda_lin_max'] <= 1.4 else 'supercritical')
        K_full = self.compute_full_relaxed_stiffness(target_doping, M, Q, Delta_vec, Quad67, mu, g_t, g_J, F_cluster['V_JT_corr'], 0.0, vertex_cache=vertex_cache)
        _scf_log("PREFLIGHT",
            f"state: M₀={np.array2string(M, precision=4)}  |Δ|₂={float(np.linalg.norm(np.abs(Delta_vec))):.4e}  "
            f"λ_pair(gΔ)={vertex_cache['lambda_lin_max']:.3f}  λ_pair(uniform g)={vertex_cache['lambda_lin_max_uniform_g']:.3f}  λ_FS(unweighted)={vertex_cache['lambda_lin_max_FS']:.3f} [{_regime}]"
            + ("  ⚠ λ_pair is >3× its uniform-g value: the supercriticality comes from the class-dependent Cooper-leg g (onsite/NNN vs NN) acting on FS-degenerate harmonics" if vertex_cache['lambda_lin_max'] > 3.0 * max(vertex_cache['lambda_lin_max_uniform_g'], 1e-12) else ""))
        _scf_log("PREFLIGHT",
            f"K_frozen_full {K_full['K_frozen_full']:+.4f}  K_full_relaxed={K_full['K_full_relaxed']:+.4f}  K_schur_Delta={K_full['K_schur_Delta']:+.4f}  K_schur_Xi={K_full['K_schur_Xi']:+.4f}  "
            f"[{'well-defined' if K_full['well_defined'] else 'ALGEBRAIC (preflight state need not be converged): ' + K_full['reason']}]")
        if _omega_suppressed and K_full['K_full_relaxed'] > 0.0:
            _scf_log("PREFLIGHT", f"  ⚠ RPA says spontaneous JT (ω₀→0) but cluster-ED says stable (K_full_relaxed={K_full['K_full_relaxed']:+.3f}) — Q verdict is method-dependent")

    def _mirror_rep(self, name: str) -> np.ndarray:
        """12x12 particle-space representation of mx, my or sigma_d."""
        _, P3, axis = _MIRRORS[name]
        n = np.asarray(axis, dtype=float)
        spin = -1j * np.tensordot(n, _PAULI4[1:], axes=1)
        U6 = self.p.U_ord.conj().T @ np.kron(
            _U_ORB @ P3 @ _U_ORB.conj().T, spin) @ self.p.U_ord
        a = np.eye(3)[('x', 'y', 'z').index(self.p.M_axis)]
        flips = float(np.dot(2.0 * np.dot(a, n) * n - a, a)) < 0.0
        return np.kron(_SIGMA_X if flips else np.eye(2), U6)

    def _pair_symmetry(self) -> Dict[str, Any]:
        """Characters of the complete fixed-orbital pair matrices."""
        cached = getattr(self, '_pair_sym', None)
        if cached is not None:
            return cached
        templates = _pairing_templates(self.p.pair7b_basis)
        X = templates.reshape(_N_GAP_BRANCHES * _N_BRANCH_IRREP, 2 * _N_ORB, 2 * _N_ORB)
        harm = np.tile(np.arange(_N_IRREP, dtype=int), _N_GAP_BRANCHES * _N_PAIR_COMPONENTS)
        parity = np.asarray([_IRREP_PARITY[_IRREP_NAMES[h]] for h in harm], dtype=int)
        chars = np.empty((len(harm), 3), dtype=int)
        chars[:, 0] = parity
        U_m = {name: self._mirror_rep(name) for name in ('mx', 'my', 'swap')}
        phi_char_by_h = {h: _irrep_character(_IRREP_FF[_IRREP_NAMES[h]]) for h in range(_N_IRREP)}
        for i, h in enumerate(harm):
            name = _IRREP_NAMES[int(h)]
            T = X[i]
            tnorm = max(float(np.linalg.norm(T)), 1e-300)
            if float(np.linalg.norm(T)) < 1e-12:
                # Pauli-forbidden template of an intra-doublet block: no mirror character, belongs to no pair sector
                chars[i, 1:] = 0
                continue
            if not np.allclose(T.T, -parity[i] * T, atol=1e-10, rtol=0.0):
                raise RuntimeError(f'{name}: pair template violates Delta(k)=-Delta^T(-k)')
            phi_char = phi_char_by_h[int(h)]
            for col, mirror_name in enumerate(('mx', 'my'), start=1):
                image = U_m[mirror_name] @ T @ U_m[mirror_name].T
                overlap = np.vdot(T, image) / max(np.vdot(T, T), 1e-300)
                eta_internal = 1 if overlap.real >= 0.0 else -1
                residual = np.linalg.norm(image - eta_internal * T) / tnorm
                if abs(overlap.imag) > 1e-8 or residual > 1e-8:
                    branch = i // _N_BRANCH_IRREP
                    comp = (i % _N_BRANCH_IRREP) // _N_IRREP
                    raise RuntimeError(f'pair template {name} (branch {branch}, Kramers component {comp}) is not an eigenstate of {mirror_name}; residual={residual:.3e}')
                chars[i, col] = int(phi_char[col] * eta_internal)

        rng = np.random.default_rng(23)
        probes = rng.uniform(-np.pi, np.pi, (32, 2))
        phi = _pairing_basis_matrix(probes[:, 0], probes[:, 1])
        phi_swap = _pairing_basis_matrix(probes[:, 1], probes[:, 0])
        D = (phi[:, harm].T[:, :, None, None] * X[:, None, :, :]).reshape(len(harm), -1).T
        X_swap = np.einsum('ab,ibc,dc->iad', U_m['swap'], X, U_m['swap'], optimize=True)
        B = (phi_swap[:, harm].T[:, :, None, None] * X_swap[:, None, :, :]).reshape(len(harm), -1).T
        A = D
        sd, *_ = np.linalg.lstsq(A, B, rcond=1e-11)
        sd_residual = float(np.linalg.norm(A @ sd - B) / max(np.linalg.norm(B), 1e-300))
        if sd_residual > 1e-8:
            sd = None

        cols = [np.flatnonzero(np.all(chars == np.asarray(key), axis=1)) for key in _PAIR_SECTORS]
        branch_cols = []
        for branch in range(_N_GAP_BRANCHES):
            local_char = chars[branch * _N_BRANCH_IRREP:(branch + 1) * _N_BRANCH_IRREP]
            branch_cols.append({key: np.flatnonzero(np.all(local_char == np.asarray(key), axis=1)).astype(int)
                                for key in _PAIR_SECTORS})
        channel_sector = np.full((_N_GAP_BRANCHES, _N_BRANCH_IRREP), -1, dtype=int)
        for branch in range(_N_GAP_BRANCHES):
            for si, key in enumerate(_PAIR_SECTORS):
                channel_sector[branch, branch_cols[branch][key]] = si
        cls = np.unique(chars, axis=0, return_inverse=True)[1]
        self._pair_sym = {
            'templates': templates, 'X': X, 'harm': harm, 'parity': parity,
            'chars': chars, 'cols': cols, 'branch_cols': branch_cols, 'branch_channel_sector': channel_sector,
            'class': np.asarray(cls, dtype=int), 'sd': sd, 'sd_residual': sd_residual,
        }
        return self._pair_sym

    def _fs_pair_orbits(self, fs_pts: np.ndarray, fs_band_idx: np.ndarray, fs_weights: np.ndarray) -> Dict[str, Any]:
        """Half-FS sample and its mirror orbits modulo k -> -k."""
        n = len(fs_pts)
        perm = {}
        for op in ('inv', 'mx', 'my', 'swap'):
            perm[op], ok = _grid_sym_permutation(fs_pts, op, fs_band_idx)
            if not ok:
                if op != 'swap':
                    raise RuntimeError(f'Fermi-surface sample is not closed under {op!r}')
                perm[op] = None

        inv = perm['inv']
        H = np.flatnonzero(np.arange(n) <= inv)
        W = np.asarray(fs_weights[H], dtype=float) * np.where(inv[H] == H, 0.5, 1.0)
        pos = np.full(n, -1, dtype=int)
        pos[H] = np.arange(len(H))
        flip = pos < 0
        half_of = np.where(flip, pos[inv], pos)
        group = (np.arange(n), perm['mx'], perm['my'], perm['mx'][perm['my']])
        img = np.stack([half_of[g[H]] for g in group])
        sign = np.stack([flip[g[H]] for g in group]).astype(int)
        rho = img.min(axis=0)
        reps, rep_of = np.unique(rho, return_inverse=True)
        g_x = np.argmax(img[:, rho] == np.arange(len(H))[None, :], axis=0)
        if not np.allclose(W, W[rho], rtol=1e-8, atol=1e-14):
            raise RuntimeError('Fermi-surface weights are not invariant on the mirror orbits')
        swap = None

        if perm['swap'] is not None and np.allclose(fs_weights, fs_weights[perm['swap']], rtol=1e-8, atol=1e-14):
            j = perm['swap'][H[reps]]
            swap = (half_of[j], flip[j].astype(int))
        return {
            'H': H, 'W': W, 'fixed': inv[H] == H, 'img': img,
            's': sign, 'reps': reps, 'rep_of': np.asarray(rep_of).ravel(),
            'size': np.bincount(np.asarray(rep_of).ravel()),
            'g_x': g_x, 's_x': sign[g_x, rho], 'swap': swap,
            'perm_inv': perm['inv'], 'perm_mx': perm['mx'], 'perm_my': perm['my'],
        }

    def _fs_pair_basis(self, h_x: np.ndarray, bands_x: np.ndarray, orb: Dict[str, Any]):
        """Build complete 2g-dimensional normal-state frames for every FS row.

        Degenerate groups are made from neighbour LINKS.  Every row belonging
        to one group receives the same full subspace frame.
        """
        r = np.asarray(orb['reps'], dtype=int)
        bands_rep = np.asarray(bands_x, dtype=int)[r]
        if len(r) == 0:
            W = np.zeros((0, 2 * _N_ORB, 2 * _N_ORB), dtype=complex)
            empty = np.zeros((0, 4, 2 * _N_ORB, 2 * _N_ORB), dtype=complex)
            return W, [np.eye(2 * _N_ORB, dtype=complex)], {'sigma': empty.copy(), 'pair': empty.copy(), 'left': empty.copy(), 'size': np.zeros(0, dtype=int)}

        E, V = np.linalg.eigh(np.asarray(h_x)[r])
        pair_e = E.reshape(len(r), _N_BAND_GAP, 2).mean(axis=2)
        links = _degenerate_links(pair_e)
        groups = _degenerate_band_groups(links)

        W_rep = np.zeros((len(r), 2 * _N_ORB, 2 * _N_ORB), dtype=complex)
        group_size_rep = np.empty(len(r), dtype=int)
        for ir, b in enumerate(bands_rep):
            group = next(group for group in groups[ir] if int(b) in group)
            ids = np.asarray([2 * ib + j for ib in group for j in (0, 1)], dtype=int)
            d = int(len(ids))
            W_rep[ir, :, :d] = V[ir][:, ids]
            group_size_rep[ir] = d

        Umx, Umy = self._mirror_rep('mx'), self._mirror_rep('my')
        G = [np.eye(2 * _N_ORB, dtype=complex), Umx, Umy, Umx @ Umy]
        W = np.stack(G)[orb['g_x']] @ W_rep[orb['rep_of']]
        group_sizes = group_size_rep[orb['rep_of']]
        residuals = []
        for i, d in enumerate(group_sizes):
            Wi = W[i, :, :int(d)]
            residuals.append(float(np.max(np.abs(h_x[i] @ Wi - Wi @ (Wi.conj().T @ h_x[i] @ Wi)), initial=0.0)))
        resid = max(residuals, default=0.0)
        if resid > 1e-7:
            raise RuntimeError(f'mirror-transported Kramers frames are not invariant subspaces of H(k): residual={resid:.3e} eV')

        tau_candidates = np.stack([self.Tau_nambu_channels[ax][c][:2 * _N_ORB, :2 * _N_ORB] for ax in _SPIN_AXES for c in range(_N_PAIR_SECTORS)] + [self.S_inter_nambu[ax][:2 * _N_ORB, :2 * _N_ORB] for ax in _SPIN_AXES])
        sublattice_swap = np.kron(_SIGMA_X.real, np.eye(_N_ORB))
        tau_candidates = np.concatenate((tau_candidates, np.einsum('ij,ajk->aik', sublattice_swap, tau_candidates, optimize=True)))
        sigma = np.zeros((len(W), 4, 2 * _N_ORB, 2 * _N_ORB), dtype=complex)
        pair = np.zeros_like(sigma)
        left = np.zeros_like(sigma)
        for i, d in enumerate(group_sizes):
            sigma_i, pair_i, left_i = _multiplet_pair_spin_basis(W[i, :, :int(d)], tau_candidates)
            sigma[i, :, :int(d), :int(d)] = sigma_i
            pair[i, :, :int(d), :int(d)] = pair_i
            left[i, :, :int(d), :int(d)] = left_i
        pair_data = {'sigma': sigma, 'pair': pair, 'left': left, 'size': group_sizes}
        return W, G, pair_data

    def _pair_kernel_rows(self, h: np.ndarray, dH: np.ndarray, Q: float, g_J: float, Gamma_tau: float, V_JT_corr: float, group_frames: np.ndarray, pair_data: Dict[str, Any], grid_x: np.ndarray, orb: Dict[str, Any], V_cap: float) -> Tuple[np.ndarray, Dict[str, Any]]:
        """RPA-dressed Cooper vertex with full-frame equal-share projection of unresolved multiplets."""
        group_frames = np.asarray(group_frames, dtype=complex)
        group_sizes = np.asarray(pair_data['size'], dtype=int)
        dH_x = dH[grid_x]
        q_idx = np.stack(np.meshgrid(np.arange(_HALF_NK + 1), np.arange(_HALF_NK + 1), indexing='ij'), axis=-1).reshape(-1, 2)

        # --- raw (12 spin + umklapp Q) susceptibility for pairing ---
        n_k = len(h)
        E, V = np.linalg.eigh(h)
        f = _fermi_function(E, self.kT)
        tz = np.repeat([1.0, -1.0], _N_ORB)
        Vh = V.conj().swapaxes(1, 2)
        P = (Vh @ dH) * tz
        R1 = Vh * tz
        R2 = dH @ V
        Tspin = np.stack([self.Tau_nambu_channels[ax][c][:2 * _N_ORB, :2 * _N_ORB] for ax in _SPIN_AXES for c in range(_N_PAIR_SECTORS)] + [self.S_inter_nambu[ax][:2 * _N_ORB, :2 * _N_ORB] for ax in _SPIN_AXES])
        Lspin = np.einsum('kmi,aij->kamj', Vh, Tspin, optimize=True)
        flat = np.arange(n_k, dtype=np.int64)
        inv = ((-(flat // _NK)) % _NK) * _NK + ((-flat) % _NK)
        shQ = self.shift_table[_HALF_NK, _HALF_NK]
        chi0 = np.empty((len(q_idx), _N_RPA_SPIN_CHANNELS + 1, _N_RPA_SPIN_CHANNELS + 1), dtype=float)
        for iq, (nx, ny) in enumerate(q_idx):
            kq = self.shift_table[nx, ny]
            reps, counts = np.unique(np.stack((flat, inv[kq], shQ, shQ[inv[kq]])).min(axis=0), return_counts=True)
            pidx = kq[reps]
            X = np.empty((_N_RPA_SPIN_CHANNELS + 1, len(reps), 2 * _N_ORB, 2 * _N_ORB), dtype=complex)
            X[:_N_RPA_SPIN_CHANNELS] = np.einsum('kamj,kjn->akmn', Lspin[reps], V[pidx], optimize=True)
            X[_N_RPA_SPIN_CHANNELS] = 0.5 * (P[reps] @ V[pidx] + R1[reps] @ R2[pidx]) / self.g_JT_bare
            w = np.maximum(_lehmann_kernel(f[reps], f[pidx], E[reps], E[pidx], _ETA_GRID_FLOOR * self.p.t0, self.kT), 0.0)
            w *= (0.5 * float(self.k_weights[0]) * counts)[:, None, None]
            Y = (X * np.sqrt(w)).reshape(_N_RPA_SPIN_CHANNELS + 1, -1)
            chi0[iq] = Y.real @ Y.real.T + Y.imag @ Y.imag.T
        chi0 = 0.5 * (chi0 + chi0.swapaxes(1, 2))

        # --- full projected spin exchange matrix at q ---
        Jx, Jy = self.p.exchange_tensors_rpa(Q, g_J)
        q = q_idx * (2.0 * np.pi / _NK)
        cx, cy = np.cos(q[:, 0]), np.cos(q[:, 1])
        far = (-4.0 * self.p.J2_over_J1 * cx * cy
            - 2.0 * self.p.J3_over_J1 * (np.cos(2.0 * q[:, 0]) + np.cos(2.0 * q[:, 1])))
        J = (-2.0 * (cx[:, None, None] * Jx[None] + cy[:, None, None] * Jy[None])
            + 0.5 * far[:, None, None] * (Jx + Jy)[None])
        J = 0.5 * (J + J.swapaxes(1, 2))

        # --- batched RPA dressing (12 spin + Q_umklapp) ---
        # C(q)=U+U chi_RPA U; the first U (instantaneous/direct exchange) is essential.
        chi0 = np.stack([
            _moriya_damp_matrix(chi_row, self.p.spin_exchange_gram, Gamma_tau, _N_RPA_SPIN_CHANNELS)
            for chi_row in chi0
        ], axis=0)
        chi0 = 0.5 * (chi0 + chi0.swapaxes(1, 2))

        w_all, v_all = np.linalg.eigh(chi0)
        neg = np.flatnonzero(w_all[:, 0] < 0.0)
        if neg.size:
            projected = (v_all[neg] * np.maximum(w_all[neg], 0.0)[:, None, :]) @ v_all[neg].swapaxes(1, 2)
            chi0[neg] = 0.5 * (projected + projected.swapaxes(1, 2))

        U_rpa = np.zeros_like(chi0)
        U_rpa[:, :_N_RPA_SPIN_CHANNELS, :_N_RPA_SPIN_CHANNELS] = J
        U_rpa[:, _N_RPA_SPIN_CHANNELS, _N_RPA_SPIN_CHANNELS] = V_JT_corr
        stoner_q = np.maximum(
            np.max(np.linalg.eigvals(J @ chi0[:, :_N_RPA_SPIN_CHANNELS, :_N_RPA_SPIN_CHANNELS]).real, axis=1),
            np.max(np.linalg.eigvals(chi0 @ U_rpa).real, axis=1))
        iq_max = int(np.argmax(np.where(np.isfinite(stoner_q), stoner_q, np.inf)))
        stoner = float(stoner_q[iq_max])
        q_max = q_idx[iq_max] * (2.0 * np.pi / _NK)
        chi_scale = min(1.0, _RPA_STONER_CAP / max(stoner, _MATH_EPS))
        if chi_scale < 1.0:
            chi0 *= chi_scale
            stoner_q = stoner_q * chi_scale
            stoner_cap = float(np.max(stoner_q))
            _scf_log('RPA-KERNEL-WARN', f"normal-state pairing kernel regularised: raw Stoner={stoner:.4f} at q={q_max.tolist()}, global χ₀ scale={chi_scale:.4f}, capped Stoner={stoner_cap:.4f}; the Δ-dressed SC-state RPA is checked separately")
        pair_rpa_info = {'stoner_raw': float(stoner), 'chi0_scale': float(chi_scale), 'q_max': q_max.copy(), 'regularised': bool(chi_scale < 1.0)}

        M = np.eye(_N_RPA_SPIN_CHANNELS + 1)[None, :, :] - chi0 @ U_rpa
        det = np.linalg.det(M)
        det_floor = np.maximum(_MATH_EPS, 1e-4 * np.linalg.norm(M, axis=(1, 2)))
        det_safe = np.where(np.abs(det) < det_floor, np.where(det < 0.0, -det_floor, det_floor), det)

        # SVD-based adjugate: stable at near-singular Stoner momenta (det floor)
        u, sing, vt = np.linalg.svd(M)
        one = np.ones((len(sing), 1))
        others = (np.cumprod(np.hstack((one, sing[:, :-1])), axis=1)
                * np.cumprod(np.hstack((one, sing[:, :0:-1])), axis=1)[:, ::-1])
        adj = ((np.linalg.det(u) * np.linalg.det(vt))[:, None, None]
            * ((vt.swapaxes(1, 2) * others[:, None, :]) @ u.swapaxes(1, 2)))
        chiR = adj @ chi0 / det_safe[:, None, None]

        C_half = U_rpa + U_rpa @ chiR @ U_rpa
        C_half = 0.5 * (C_half + C_half.swapaxes(1, 2))
        C_half = C_half.reshape(_HALF_NK + 1, _HALF_NK + 1, _N_RPA_SPIN_CHANNELS + 1, _N_RPA_SPIN_CHANNELS + 1)
        fold = np.minimum(np.arange(_NK), _NK - np.arange(_NK))

        # Full-grid C(q)=U+U chi_RPA U with the Q vertex on q+(pi,pi).
        C = C_half[fold[:, None], fold[None, :]].copy()
        sx = np.concatenate((np.repeat([-1.0, 1.0, -1.0], _N_PAIR_SECTORS), [-1.0, 1.0, -1.0], [-1.0 if self.p.M_axis in ('x', 'z') else 1.0]))
        sy = np.concatenate((np.repeat([1.0, -1.0, -1.0], _N_PAIR_SECTORS), [1.0, -1.0, -1.0], [-1.0 if self.p.M_axis in ('y', 'z') else 1.0]))
        C[_HALF_NK + 1:] *= np.outer(sx, sx)
        C[:, _HALF_NK + 1:] *= np.outer(sy, sy)

        reps = orb['reps']
        n_rep, n_x = len(reps), len(group_frames)
        Tspin = np.stack([self.Tau_nambu_channels[ax][c][:2 * _N_ORB, :2 * _N_ORB] for ax in _SPIN_AXES for c in range(_N_PAIR_SECTORS)] + [self.S_inter_nambu[ax][:2 * _N_ORB, :2 * _N_ORB] for ax in _SPIN_AXES])
        # The vectorised 2x2 specialization is used only when both legs are isolated.
        U_fast = group_frames[:, :, :2].copy()
        U_fast[group_sizes > 2] = 0.0
        Uh = U_fast[reps].conj().swapaxes(1, 2)
        Ls = _project_one_body_operators(U_fast[reps], Tspin)
        L_spin = np.stack([Ls, Ls * tz], axis=1)
        LQ = Uh @ dH_x[reps]
        L_Q1 = np.stack([LQ * tz, LQ], axis=1)
        L_Q2 = np.stack([Uh * tz, Uh], axis=1)
        Ux = U_fast.transpose(1, 0, 2).reshape(2 * _N_ORB, -1)
        dUx = (dH_x @ U_fast).transpose(1, 0, 2).reshape(2 * _N_ORB, -1)
        ix, iy = grid_x % _NK, grid_x // _NK
        idx10 = np.asarray([0] + [4 * a + b for a in (1, 2, 3) for b in (1, 2, 3)], dtype=int)
        T10 = _K_FROM_Z[idx10]
        acc = np.zeros((3, n_rep, n_x, 10), dtype=complex)
        chunk = max(1, 24000 // max(n_x, 1))

        for lo in range(0, n_rep, chunk):
            sl = slice(lo, min(lo + chunk, n_rep))
            nc = sl.stop - lo
            MM = np.empty((nc, 2, _N_RPA_SPIN_CHANNELS + 1, 2, n_x, 2), dtype=complex)
            MM[:, :, :_N_RPA_SPIN_CHANNELS] = (L_spin[sl].reshape(-1, 2 * _N_ORB) @ Ux
            ).reshape(nc, 2, _N_RPA_SPIN_CHANNELS, 2, n_x, 2)
            MM[:, :, _N_RPA_SPIN_CHANNELS] = 0.5 * (
                (L_Q1[sl].reshape(-1, 2 * _N_ORB) @ Ux)
                + (L_Q2[sl].reshape(-1, 2 * _N_ORB) @ dUx)
            ).reshape(nc, 2, 2, n_x, 2) / self.g_JT_bare
            MM = MM.transpose(0, 4, 1, 2, 3, 5).reshape(nc, n_x, 2, _N_RPA_SPIN_CHANNELS + 1, 4)
            r_ix, r_iy = ix[reps[sl]][:, None], iy[reps[sl]][:, None]

            for n in (0, 1):
                Mn, Mc = MM[:, :, n], MM[:, :, n].conj()
                for sign in (1, -1):
                    Cq = C[(sign * ix[None, :] - r_ix + n * _HALF_NK) % _NK,
                        (sign * iy[None, :] - r_iy + n * _HALF_NK) % _NK]
                    Z = Mn.swapaxes(2, 3) @ (Cq @ Mc)
                    Z_spin = Mn[:, :, :_N_RPA_SPIN_CHANNELS].swapaxes(2, 3) @ (Cq[:, :, :_N_RPA_SPIN_CHANNELS, :_N_RPA_SPIN_CHANNELS] @ Mc[:, :, :_N_RPA_SPIN_CHANNELS])
                    Z_QQ = Cq[:, :, _N_RPA_SPIN_CHANNELS, _N_RPA_SPIN_CHANNELS, None, None] * (Mn[:, :, _N_RPA_SPIN_CHANNELS, :, None] * Mc[:, :, _N_RPA_SPIN_CHANNELS, None, :])

                    scale = np.minimum(1.0, 2.0 * V_cap / np.maximum(np.linalg.norm(Z, axis=(2, 3)), 1e-300))[:, :, None]
                    for part, Zp in enumerate((Z_spin, Z_QQ, Z - Z_spin - Z_QQ)):
                        # n=0 direct (normal), n=1 AFM-umklapp; retain the original Cooper-pair 1/2.
                        K = (0.5 if n == 1 else -0.5) * scale * (Zp.reshape(nc, n_x, 16) @ T10.T)
                        acc[part, sl, :, 0] += K[:, :, 0]
                        acc[part, sl, :, 1:] += sign * K[:, :, 1:]

        # Express the isolated-pair specialization in the same local triplet bases as the multiplet rows.
        O_half = np.broadcast_to(np.eye(3), (n_x, 3, 3)).copy()
        for row in np.flatnonzero(group_sizes == 2):
            sig = pair_data['sigma'][row, 1:, :2, :2]
            O_half[row] = np.asarray([
                [np.trace(sig[a].conj().T @ _PAULI4[b + 1]).real / 2.0 for b in range(3)]
                for a in range(3)
            ])
        triplet = acc[..., 1:].reshape(3, n_rep, n_x, 3, 3)
        triplet = np.einsum('rac,prxcd,xbd->prxab', O_half[reps], triplet, O_half, optimize=True)
        acc[..., 1:] = triplet.reshape(3, n_rep, n_x, 9)

        # A pair touching an unresolved multiplet is projected from the complete 2g-dimensional frames.
        deg_rep = np.flatnonzero(group_sizes[reps] > 2)
        deg_x = np.flatnonzero(group_sizes > 2)
        pairs = [(int(ir), int(ixx)) for ir in deg_rep for ixx in range(n_x)]
        pairs.extend((int(ir), int(ixx)) for ir in range(n_rep)
                     for ixx in deg_x if group_sizes[reps[ir]] == 2)
        for ir, ixx in pairs:
            row_r = int(reps[ir])
            dr, dx = int(group_sizes[row_r]), int(group_sizes[ixx])
            gr, gx = dr // 2, dx // 2
            Wr = group_frames[row_r, :, :dr]
            Wx = group_frames[ixx, :, :dx]
            Uh_full = Wr.conj().T
            Ls_full = np.einsum('ai,cij->caj', Uh_full, Tspin, optimize=True)
            LQ_full = Uh_full @ dH_x[row_r]
            dUx_full = dH_x[ixx] @ Wx
            Arow = pair_data['left'][row_r, :, :dr, :dr]
            Sx = pair_data['sigma'][ixx, :, :dx, :dx]
            rix, riy = int(ix[row_r]), int(iy[row_r])
            xix, xiy = int(ix[ixx]), int(iy[ixx])

            for n in (0, 1):
                Lsn = Ls_full if n == 0 else Ls_full * tz[None, None, :]
                Mspin = np.einsum('caj,jb->cab', Lsn, Wx, optimize=True)
                if n == 0:
                    MQ = 0.5 * ((LQ_full * tz[None, :]) @ Wx
                                + (Uh_full * tz[None, :]) @ dUx_full) / self.g_JT_bare
                else:
                    MQ = 0.5 * (LQ_full @ Wx + Uh_full @ dUx_full) / self.g_JT_bare
                Mfull = np.empty((_N_RPA_SPIN_CHANNELS + 1, dr, dx), dtype=complex)
                Mfull[:_N_RPA_SPIN_CHANNELS] = Mspin
                Mfull[_N_RPA_SPIN_CHANNELS] = MQ
                Mflat = Mfull.reshape(_N_RPA_SPIN_CHANNELS + 1, dr * dx)
                Mspin_flat = Mspin.reshape(_N_RPA_SPIN_CHANNELS, dr * dx)
                mq = MQ.reshape(-1)

                for sign in (1, -1):
                    qx = (sign * xix - rix + n * _HALF_NK) % _NK
                    qy = (sign * xiy - riy + n * _HALF_NK) % _NK
                    Cq = C[qx, qy]
                    Z = Mflat.T @ (Cq @ Mflat.conj())
                    Zspin = Mspin_flat.T @ (Cq[:_N_RPA_SPIN_CHANNELS, :_N_RPA_SPIN_CHANNELS] @ Mspin_flat.conj())
                    Zqq = Cq[_N_RPA_SPIN_CHANNELS, _N_RPA_SPIN_CHANNELS] * np.outer(mq, mq.conj())
                    scale = min(1.0, 2.0 * V_cap / max(float(np.linalg.norm(Z)) / np.sqrt(gr * gx), 1e-300))
                    for part, Zp in enumerate((Zspin, Zqq, Z - Zspin - Zqq)):
                        K4 = ((0.5 if n == 1 else -0.5) * scale
                              * np.einsum('aki,bjl,ijkl->ab', Arow, Sx, Zp.reshape(dr, dx, dr, dx), optimize=True)
                              / float(gr * gx))
                        K10 = K4.reshape(16)[idx10]
                        acc[part, ir, ixx, 0] += K10[0]
                        acc[part, ir, ixx, 1:] += sign * K10[1:]

        imag = float(np.max(np.abs(acc.imag), initial=0.0))
        scale = max(float(np.max(np.abs(acc.real), initial=0.0)), 1e-300)
        if imag > 1e-7 * scale:
            raise RuntimeError(f'band-basis pairing vertex is not real in the Kramers gauge (imag/real={imag/scale:.3e})')
        return acc.real, pair_rpa_info

    def _solve_pair_sector(self, key: tuple, acc: np.ndarray, group_frames: np.ndarray, pair_data: Dict[str, Any], G: List[np.ndarray], orb: Dict[str, Any], g_ch: np.ndarray, Ngram: np.ndarray, sd_exact: bool, g_union: Optional[np.ndarray] = None) -> Dict[str, Any]:
        """Solve one (p,mx,my) sector using the common four-component pair basis.

        Every FS row uses the full active 2g-dimensional multiplet frame.  The
        singlet/triplet closure remains four-dimensional; for g>1 it is a
        selected, equally normalised channel subspace, not the complete pp basis.
        """
        p, mx, my = key
        reps, rep_of, W, orbit_size = orb['reps'], orb['rep_of'], orb['W'], orb['size']
        n_rep, n_x = len(reps), len(W)
        chi = np.array([1.0, mx, my, mx * my])
        phi = chi[orb['g_x']] * np.where(orb['s_x'] == 1, p, 1)
        sigma_basis = pair_data['sigma']
        group_sizes = np.asarray(pair_data['size'], dtype=int)

        def triplet_rotation(S, row_left, row_right):
            d = int(group_sizes[row_left])
            left = sigma_basis[row_left, 1:, :d, :d]
            right = sigma_basis[row_right, 1:, :d, :d]
            return np.einsum('aij,jk,bkl,li->ab', left, S, right, S.conj().T, optimize=True).real / float(d)

        Rx = np.zeros((n_x, 4, 4), dtype=float)
        Rx[:, 0, 0] = 1.0
        for x in range(n_x):
            d = int(group_sizes[x])
            Rx[x, 1:, 1:] = np.einsum(
                'aij,bji->ab', sigma_basis[x, 1:, :d, :d],
                sigma_basis[reps[rep_of[x]], 1:, :d, :d], optimize=True).real / float(d)
        Kp = np.zeros((3, n_rep, n_x, 4, 4), dtype=float)
        Kp[..., 0, 0] = acc[:, :, :, 0]
        Kp[..., 1:, 1:] = acc[..., 1:].reshape(3, n_rep, n_x, 3, 3)

        Pproj = np.zeros((n_rep, 4, 4), dtype=float)
        count = np.zeros(n_rep, dtype=float)
        for ig, Ug in enumerate(G):
            st = np.flatnonzero(orb['img'][ig, reps] == reps)
            if not st.size:
                continue
            sgn = chi[ig] * np.where(orb['s'][ig, reps[st]] == 1, p, 1)
            for local, ir in enumerate(st):
                row = int(reps[ir])
                Wr = group_frames[row, :, :int(group_sizes[row])]
                Srep = Wr.conj().T @ (Ug @ Wr)
                R4 = np.eye(4)
                R4[1:, 1:] = triplet_rotation(Srep, row, row)
                Pproj[ir] += sgn[local] * R4
                count[ir] += 1.0
        Pproj /= np.maximum(count[:, None, None], 1.0)
        if p < 0:
            Pproj[orb['fixed'][reps]] = 0.0

        # Fermionic antisymmetry for an intramultiplet Cooper pair: even k parity -> pseudospin singlet; odd k parity -> triplet.
        allowed = np.array([1.0, 0.0, 0.0, 0.0]) if p > 0 else np.array([0.0, 1.0, 1.0, 1.0])
        Pproj *= allowed[None, :, None] * allowed[None, None, :]
        pe, pv = np.linalg.eigh(0.5 * (Pproj + Pproj.swapaxes(1, 2)))
        rr, kk = np.nonzero(pe > 0.5)
        Zbasis = np.zeros((n_rep * 4, len(rr)), dtype=float)
        for a in range(4):
            Zbasis[rr * 4 + a, np.arange(len(rr))] = pv[rr, a, kk]

        incidence = np.zeros((n_x, n_rep), dtype=float)
        incidence[np.arange(n_x), rep_of] = phi

        def _reduce(Kpart):
            Kx = np.einsum('rxac,xcb->rxab', Kpart, Rx, optimize=True)
            return np.tensordot(Kx, incidence, axes=([1], [0])).transpose(0, 1, 3, 2).reshape(n_rep * 4, n_rep * 4)

        A = _reduce(Kp.sum(axis=0))
        wr = orbit_size * W[reps]
        Lw = np.repeat(np.sqrt(wr), 4)
        Rw = np.repeat(np.sqrt(W[reps] / orbit_size), 4)
        H = Zbasis.T @ ((Lw[:, None] * A * Rw[None, :]) @ Zbasis)
        H = 0.5 * (H + H.T)
        out = {'lambda': np.nan, 'lambda2': np.nan,
               'sd': np.full(2, np.nan), 'sd_defect': np.nan, 'C': np.zeros(3),
               'live': np.zeros(g_ch.shape[2], dtype=bool),
               'jt_lambda': 0.0, 'sd_jt': np.full(2, np.nan),
               'resolved': 0.0, 'resolved_all': np.nan, 'deg': 0,
               'V': np.zeros((0, 0), dtype=complex), 'S': np.zeros((0, 0), dtype=complex),
               'vraw': np.zeros(0, dtype=complex), 'frac': np.zeros(0), 'rank': 0, 'cond': float('inf')}
        if not H.size:
            return out

        eig, vec = np.linalg.eigh(H)
        out['lambda'] = float(eig[-1])
        out['lambda2'] = float(eig[-2]) if eig.size > 1 else np.nan
        top = eig >= eig[-1] - _SECTOR_DEGENERACY_RTOL * max(abs(float(eig[-1])), 1e-12)
        Vtop = vec[:, top]
        d_top = int(Vtop.shape[1])
        out['deg'] = d_top
        positive_weight = wr > 1e-300

        def _rep_amplitude(v):
            raw = (Zbasis @ v).reshape(n_rep, 4)
            amp = np.zeros_like(raw)
            amp[positive_weight] = raw[positive_weight] / np.sqrt(wr[positive_weight])[:, None]
            return amp

        def _local_amplitude(amp):
            return phi[:, None] * np.einsum('xab,xb->xa', Rx, amp[rep_of])

        g_top = np.stack([_rep_amplitude(Vtop[:, i]) for i in range(d_top)])
        psi_top = [_local_amplitude(g_top[i]) for i in range(d_top)]
        C_top = np.asarray([[float(np.sum(wr[:, None] * g_top[i] * np.einsum('rxab,x,xb->ra', Kp[j], W, psi_top[i], optimize=True)))
                             for j in range(3)] for i in range(d_top)])
        out['C'] = C_top.mean(axis=0)

        if sd_exact and mx == my and orb['swap'] is not None:
            y, sy = orb['swap']
            Usd = self._mirror_rep('swap')
            Rsd = np.empty((n_rep, 4, 4), dtype=float)
            for ir, row in enumerate(reps):
                dr = int(group_sizes[row])
                dy = int(group_sizes[int(y[ir])])
                Wr = group_frames[row, :, :dr]
                Wy = group_frames[int(y[ir]), :, :dy]
                Ssd = Wr.conj().T @ (Usd @ Wy)
                Rsd[ir] = np.eye(4)
                Rsd[ir, 1:, 1:] = triplet_rotation(Ssd, int(row), int(y[ir]))
            rho = rep_of[y]
            fac = np.sqrt(wr / wr[rho]) * np.where(sy == 1, p, 1) * phi[y]
            Rsd = np.einsum('rab,rbc->rac', Rsd, Rx[y], optimize=True)
            Tsd = np.zeros((n_rep, 4, n_rep, 4), dtype=float)
            Tsd[np.arange(n_rep), :, rho, :] = fac[:, None, None] * Rsd
            Tsd = Zbasis.T @ Tsd.reshape(n_rep * 4, n_rep * 4) @ Zbasis
            out['sd_defect'] = float(max(np.max(np.abs(Tsd @ Tsd - np.eye(len(Tsd)))),
                np.max(np.abs(Tsd @ H - H @ Tsd)) / max(float(np.max(np.abs(H))), 1e-300)))
            tw, tv = np.linalg.eigh(0.5 * (Tsd + Tsd.T))
            for i, sel in enumerate((tw > 0.0, tw < 0.0)):
                if np.any(sel):
                    out['sd'][i] = float(np.linalg.eigvalsh(tv[:, sel].T @ H @ tv[:, sel])[-1])

        Ajt = _reduce(Kp[1])
        Hjt = Zbasis.T @ ((Lw[:, None] * Ajt * Rw[None, :]) @ Zbasis)
        Hjt = 0.5 * (Hjt + Hjt.T)
        if Hjt.size:
            out['jt_lambda'] = float(np.linalg.eigvalsh(Hjt)[-1])
            if sd_exact and mx == my and orb['swap'] is not None:
                for i_sd, mask_sd in enumerate((tw > 0.0, tw < 0.0)):
                    if np.any(mask_sd):
                        out['sd_jt'][i_sd] = float(np.linalg.eigvalsh(tv[:, mask_sd].T @ Hjt @ tv[:, mask_sd])[-1])

        if g_union is not None:
            gu = np.asarray(g_union, dtype=complex)
            live_u = 2.0 * np.einsum('x,xaj,xaj->j', W, gu.conj(), gu, optimize=True).real > 1e-12 * 2.0 * float(W.sum())
            out['resolved_all'] = 0.0
            if np.any(live_u):
                gu = gu[:, :, live_u]
                Su = 2.0 * np.einsum('x,xai,xaj->ij', W, gu.conj(), gu, optimize=True)
                cu = 2.0 * np.einsum('r,rai,dra->id', wr, gu[reps].conj(), g_top, optimize=True)
                out['resolved_all'] = float(np.clip(np.trace(cu.conj().T @ (_gram_factors(Su)[0] @ cu)).real / (2.0 * d_top), 0.0, 1.0))

        norm = 2.0 * np.einsum('x,xaj,xaj->j', W, g_ch.conj(), g_ch, optimize=True).real
        live = norm > 1e-12 * 2.0 * float(W.sum())
        out['live'] = live
        if not np.any(live):
            return out
        g = g_ch[:, :, live]
        S = 2.0 * np.einsum('x,xai,xaj->ij', W, g.conj(), g, optimize=True)
        gr = g[reps]
        Kg = np.einsum('prxab,x,xbj->praj', Kp, W, g, optimize=True)
        B = 2.0 * np.einsum('r,rai,praj->pij', wr, gr.conj(), Kg, optimize=True)
        B = 0.5 * (B + B.conj().swapaxes(1, 2))
        CP = 2.0 * np.einsum('r,rai,dra->id', wr, gr.conj(), g_top, optimize=True)
        Nlive = np.asarray(Ngram, dtype=complex)[np.ix_(live, live)]
        V = _physical_metric_vertex(S, B.sum(axis=0), Nlive)
        Splus, _, _, rank, _ = _gram_factors(S)
        SP = Splus @ CP
        Acov = 0.5 * CP.conj().T @ SP
        Acov = 0.5 * (Acov + Acov.conj().T)
        resolved = float(np.clip(np.trace(Acov).real / d_top, 0.0, 1.0))

        # The leading Acov eigenspace can itself be degenerate.
        a_eval, a_vec = np.linalg.eigh(Acov)
        a_top = float(a_eval[-1])
        a_keep = a_eval >= a_top - _SECTOR_DEGENERACY_RTOL * max(abs(a_top), 1e-12)
        P_top = a_vec[:, a_keep] @ a_vec[:, a_keep].conj().T
        P_library = SP @ P_top @ SP.conj().T
        pivot = int(np.argmax(np.maximum(np.diag(P_library).real, 0.0)))
        pivot_norm = math.sqrt(max(float(P_library[pivot, pivot].real), 0.0))
        if pivot_norm > 1e-14:
            vraw = P_library[:, pivot] / pivot_norm
        else:
            vraw = np.zeros(SP.shape[0], dtype=complex)
        sq = np.sqrt(np.maximum(np.diag(S).real, 0.0))
        frac = np.sqrt(np.sum(np.abs(sq[:, None] * SP) ** 2, axis=1))
        frac /= max(float(frac.sum()), 1e-300)
        out.update({'S': S, 'V': V, 'vraw': vraw, 'frac': frac, 'resolved': resolved,
                    'rank': int(rank)})
        return out

    def _fs_signed_pair_amplitudes(self, fs_pts: np.ndarray, fs_idx: np.ndarray, fs_band_idx: np.ndarray, fs_weights: np.ndarray, h_fs: np.ndarray) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any], np.ndarray, List[np.ndarray], Dict[str, Any], Dict[str, Any]]:
        """Project fixed orbital pair templates onto complete FS multiplet frames.

        The four projected components are an equal-share closure in a 2g-frame;
        they are not the complete two-particle pp space for g>1.
        """
        n_fs = len(fs_pts)
        psym = self._pair_symmetry()
        orb = self._fs_pair_orbits(fs_pts, fs_band_idx, fs_weights)
        H = orb['H']
        group_frames, G, pair_data = self._fs_pair_basis(h_fs[H], fs_band_idx[H], orb)
        g_template = np.empty((len(H), 4, len(psym['X'])), dtype=complex)
        for x in range(len(H)):
            d = int(pair_data['size'][x])
            frame = group_frames[x, :, :d]
            projected = _project_cooper_templates(frame, psym['X'], frame)
            g_template[x] = np.einsum('aij,uij->au', pair_data['pair'][x, :, :d, :d].conj(), projected, optimize=True) / float(d)
        Phi_fs = _pairing_basis_matrix(fs_pts[:, 0], fs_pts[:, 1])
        g_template *= Phi_fs[H][:, None, psym['harm']]

        n_half = len(H)
        g_half_branch = np.zeros((_N_GAP_BRANCHES, n_half, 4, _N_BRANCH_IRREP), dtype=complex)
        g_fs = np.zeros((n_fs, 4, _N_DELTA), dtype=complex)
        partner = np.asarray(orb['perm_inv'][H], dtype=int)
        for branch in range(_N_GAP_BRANCHES):
            sl = slice(branch * _N_BRANCH_IRREP, (branch + 1) * _N_BRANCH_IRREP)
            flat_cols = branch * _N_BRANCH_IRREP + np.arange(_N_BRANCH_IRREP, dtype=int)
            p_char = psym['parity'][sl].astype(float)
            vals = g_template[:, :, sl]
            g_half_branch[branch] = vals
            g_fs[np.ix_(H, np.arange(4), flat_cols)] = vals
            g_fs[np.ix_(partner, np.arange(4), flat_cols)] = vals * p_char[None, None, :]
        return g_fs, g_half_branch, orb, group_frames, G, pair_data, psym

    def _make_vertex_params(self, target_doping: float, M: np.ndarray, Q: float, Delta_vec: np.ndarray, Quad67: np.ndarray, mu: float, g_t: float, g_J: float, Q_Eg2: float = 0.0, E_k_cache: tuple = None, vertex_cache: Optional[dict] = None, verbose: bool = False) -> Tuple[float, dict, float, float, float]:

        vbdg = self._get_vbdg()
        mu0, n_kspace0 = self._find_mu_for_density(target_doping, M, Q, np.zeros(_N_DELTA, dtype=complex), Quad67, mu, g_t, g_J)
        tx_bare, ty_bare = self.p.effective_hopping_anisotropic(Q)

        if isinstance(vertex_cache, dict) and 'g_fs' in vertex_cache:
            fs_weights = np.asarray(vertex_cache['fs_weights'], dtype=float)
            g_fs = np.asarray(vertex_cache['g_fs'], dtype=complex)
        else:
            fs_pts, _, fs_idx, fs_band_idx, fs_weights = self._get_fs_points(M, Q, Quad67, mu0, g_t, g_J, store_cache=False, verbose=verbose)
            if len(fs_pts):
                H_fs = vbdg._build_H_stack(fs_pts, M, Q, np.zeros(_N_DELTA, dtype=complex), Quad67, mu0, g_t, g_J, Q_Eg2=Q_Eg2)
                h_fs = H_fs[:, :2 * _N_ORB, :2 * _N_ORB]
                g_fs, *_ = self._fs_signed_pair_amplitudes(fs_pts, fs_idx, fs_band_idx, fs_weights, h_fs)
            else:
                g_fs = np.zeros((0, 4, _N_DELTA), dtype=complex)

        # The physical gap on a band-resolved FS row is a four-component Kramers pair matrix. A vanishing singlet trace is harmless: a triplet component can carry the full norm (notably 7b / 7b_Eg odd channels).
        active = fs_weights > 0.0
        if np.any(active):
            pair_gap = np.einsum('kai,i->ka', g_fs[active], np.asarray(Delta_vec, dtype=complex), optimize=True)
            Delta_retard = float(np.max(np.sum(np.abs(pair_gap) ** 2, axis=1), initial=0.0))
        else:
            Delta_retard = 0.0

        K_denom = self._K_bare + Delta_retard * self.p.M_eff / _JT_PHONON_EV2_CONST
        F_cluster = self.compute_cluster_free_energy(target_doping, M, Q, Delta_vec, Quad67, mu0, g_t, g_J, K_denom, Q_Eg2, vertex_cache)
        V_JT_corr = F_cluster['V_JT_corr']
        mu_state, n_state = self._find_mu_for_density(target_doping, M, Q, Delta_vec, Quad67, mu0, g_t, g_J)
        F_can = self._canonical_free_energy(target_doping, M, Q, Delta_vec, Quad67, mu_state, g_t, g_J, V_JT_corr, Q_Eg2, vertex_cache, mu_n=(mu_state, n_state))
        J_eff = _m2_weighted_J(self.p._exchange_J_q(Q, g_J, np.pi, np.pi), M)
        V_cap = _RPA_V_CAP_ALPHA * max(_RPA_BW_FACTOR * g_t * self.p.hopping_scale(Q), J_eff)
        Gamma_tau = self._moriya_gamma_tau_from_landau(target_doping, mu0, g_t, g_J)
        if verbose:
            self.preflight_report(target_doping, M, Q, Delta_vec, Quad67, mu, mu0, tx_bare, ty_bare, g_t, g_J, J_eff, Gamma_tau, F_cluster, E_k_cache, vertex_cache)
        return Gamma_tau, F_cluster, V_JT_corr, V_cap, F_can

    def compute_pairing_kernel_and_build_cache(self, target_doping: float, M: np.ndarray, Q: float, Quad67: np.ndarray, mu: float, g_t: float, g_J: float, Gamma_tau: float, V_JT_corr: float, V_cap: float, det_afm_sc: float = 0.0) -> Dict:
        """Build the RPA-FS kernel in the fixed orbital pair basis.

        The common gap vector has 1584 fixed-orbital coordinates: six independent
        orbital pair blocks (G6-G7a, G6-G7b, G7a-G7b, G6-G6, G7a-G7a, G7b-G7b) × four Kramers-matrix components × 66
        harmonics. RPA and Cooper metrics retain the model's block-diagonal
        interaction structure between the orbital-pair blocks. Pair symmetry is resolved by
        (p,mx,my), with the exact sigma_d action retained where C4 is unbroken.
        """
        zD = np.zeros(_N_DELTA, dtype=complex)
        zQ = np.zeros(_N_QUAD67, dtype=complex)
        mu, _ = self._find_mu_for_density(target_doping, M, Q, zD, zQ, mu, g_t, g_J)
        fs_pts, vF_arr, fs_idx, fs_band_idx, fs_weights = self._get_fs_points(M, Q, Quad67, mu, g_t, g_J, store_cache=True)
        if np.any((fs_band_idx < 0) | (fs_band_idx >= _N_BAND_GAP)):
            raise IndexError('FS normal-band index is outside the signed-energy band range')

        (_, perm_sw, closed_sw, *_) = _check_fs_closure(fs_pts, fs_weights, fs_band_idx)
        fs_closed_swap = bool(
            closed_sw and float(np.max(np.abs(fs_weights - fs_weights[perm_sw])))
            <= _ODD_VTX_TOL * max(float(np.max(fs_weights)), 1e-300))

        vbdg = self._get_vbdg()
        H0 = vbdg._build_H_stack(self.k_points, M, Q, zD, Quad67, mu, g_t, g_J,  out=vbdg._H_stack).copy()

        # Regression guard for the full-BZ AFM folding covariance. 
        cov_count = min(12, len(self.k_points))
        cov_rows = np.unique(np.linspace(0, len(self.k_points) - 1, cov_count).round().astype(int))
        cov_kpts = np.asarray(self.k_points[cov_rows], dtype=float)
        zero_quad_cov = np.zeros_like(zQ)
        def _build_covariance_H(kpts):
            return vbdg._build_H_stack(kpts, M, Q, zD, zero_quad_cov, mu, g_t, g_J).copy()
        afm_covariance = _afm_covariance_residual(_build_covariance_H, cov_kpts)
        if afm_covariance['max_rel_residual'] > 1e-9:
            raise RuntimeError('Normal-state AFM folding covariance failed: 'f"relative residual={afm_covariance['max_rel_residual']:.3e}")
        self._last_afm_covariance = afm_covariance

        h = H0[:, :2 * _N_ORB, :2 * _N_ORB].copy()
        dH_full = self._calc_dHdQ(M, Q, Quad67, mu, g_t, g_J)
        dH = dH_full[:, :2 * _N_ORB, :2 * _N_ORB].copy()

        # Full-BZ signed Kramers frames are required by the off-shell Cooper metric.
        frame_k, frame_m, xi_normal, band_info = _normal_band_frames_from_bdg(H0)
        psym = self._pair_symmetry()
        templates = np.asarray(psym['templates'], dtype=complex)
        N_offshell_branch, _ = _full_bz_pair_cooper_gram(
            frame_k, frame_m, xi_normal,
            np.asarray(band_info['xi_minus_k'], dtype=float),
            np.asarray(band_info['degenerate_link_k'], dtype=bool),
            np.asarray(band_info['degenerate_link_minus_k'], dtype=bool),
            templates, self.Phi_irrep_k, self.k_weights, float(self.kT))

        # Keep the complete 2x2 projected Kramers pair matrices. In particular, a zero singlet component does not kill a pure-triplet odd channel.
        g_fs, g_half_branch, orb, group_frames, mirror_frames, pair_data, psym = self._fs_signed_pair_amplitudes(fs_pts, fs_idx, fs_band_idx, fs_weights, h[fs_idx])

        # C(q)=U+U chi_RPA U; the final operator is the JT vertex at q+Q.
        H_half = np.asarray(orb['H'], dtype=int)
        acc, pair_kernel_rpa = self._pair_kernel_rows(h, dH, Q, g_J, Gamma_tau, V_JT_corr, group_frames, pair_data, fs_idx[H_half], orb, V_cap)

        n_sector = len(_PAIR_SECTORS)

        # Gauge-invariant normal-state orbital weights: sum the complete projector of every signed-energy multiplet, then divide by its dimension.
        _groups_k = _degenerate_band_groups(np.asarray(band_info['degenerate_link_k'], dtype=bool))
        prob = np.empty((len(fs_idx), 2 * _N_ORB), dtype=float)
        for i, (krow, band) in enumerate(zip(fs_idx, fs_band_idx)):
            group = next(group for group in _groups_k[int(krow)] if int(band) in group)
            U_group = frame_k[int(krow)][:, np.asarray(group, dtype=int), :].reshape(2 * _N_ORB, -1)
            prob[i] = np.sum(np.abs(U_group) ** 2, axis=1) / float(2 * len(group))
        w_orb = np.stack([
            prob[:, [o + _N_ORB * sub for sub in range(2) for o in idx]].sum(axis=1)
            for idx in _CHANNEL_ORB_IDX
        ], axis=1)
        fs_doublet_weights = w_orb / np.maximum(w_orb.sum(axis=1, keepdims=True), _MATH_EPS)

        # Count unresolved points on the full thermal MBZ shell.
        _k_all = np.asarray(self.k_points)
        _diamond = np.abs(_k_all[:, 0]) + np.abs(_k_all[:, 1])
        _mbz = _diamond < np.pi + _BDY_TOL
        _bdy_weight = np.where(np.abs(_diamond - np.pi) < _BDY_TOL, 0.5, 1.0)
        _f_band = _fermi_function(xi_normal, self.kT)
        _thermal = _f_band * (1.0 - _f_band) / self.kT
        _shell = (_thermal > (_FS_THERMAL_THRESHOLD / self.kT)) & _mbz[:, None]
        _deg_shell = np.asarray(band_info['degenerate_pair_mask'], dtype=bool) & _shell
        deg_rows = int(np.sum(_deg_shell))
        _shell_weight = _bdy_weight[:, None] * _thermal * _shell
        _deg_weight = _bdy_weight[:, None] * _thermal * _deg_shell

        # Exact diagonal-mirror splitting is meaningful only in the C4-covariant normal state.  The (+,+,+) sector is A1g (sigma_d even) / B1g (odd).
        sd_exact = bool(
            orb['swap'] is not None and psym['sd'] is not None and fs_closed_swap
            and self.p.M_axis == 'z' and abs(Q) < _SYM_THRESH
            and abs(self.p.Delta_B1g_static) < _SYM_THRESH)

        V_irrep_branch = np.zeros((_N_GAP_BRANCHES, _N_BRANCH_IRREP, _N_BRANCH_IRREP), dtype=complex)
        S_irrep_branch = np.zeros_like(V_irrep_branch)
        sector_lambda_branch = np.full((_N_GAP_BRANCHES, n_sector), np.nan)
        sector_lambda_ug_branch = np.full((_N_GAP_BRANCHES, n_sector), np.nan)   # same K_eff with ONE uniform Cooper-leg factor (max block g): isolates the effect of the class-dependent g
        sector_lambda2_branch = np.full_like(sector_lambda_branch, np.nan)
        sector_lambda_full_branch = np.full_like(sector_lambda_branch, np.nan)
        sector_vraw_branch = np.zeros((_N_GAP_BRANCHES, n_sector, _N_BRANCH_IRREP), dtype=complex)
        sector_frac_branch = np.zeros((_N_GAP_BRANCHES, n_sector, _N_BRANCH_IRREP), dtype=float)
        sector_resolved_branch = np.zeros((_N_GAP_BRANCHES, n_sector), dtype=float)
        sector_C_branch = np.zeros((_N_GAP_BRANCHES, n_sector, 3), dtype=float)
        sector_jt_lambda_branch = np.full((_N_GAP_BRANCHES, n_sector), np.nan)
        sector_sd_lambda_branch = np.full((_N_GAP_BRANCHES, n_sector, 2), np.nan)
        sector_sd_jt_branch = np.full_like(sector_sd_lambda_branch, np.nan)
        sector_sd_defect_branch = np.full((_N_GAP_BRANCHES, n_sector), np.nan)
        sector_deg_branch = np.zeros((_N_GAP_BRANCHES, n_sector), dtype=int)
        sector_gram_rank_branch = np.zeros((_N_GAP_BRANCHES, n_sector), dtype=int)
        sector_resolved_all = np.full(n_sector, np.nan)
        # channel amplitudes of all independent orbital pair blocks per sector: the library coverage of a sector is the span of the union of all orbital pair blocks
        g_union_by_sector = [np.concatenate([g_half_branch[b][:, :, np.asarray(psym['branch_cols'][b][key], dtype=int)]
                                             for b in range(_N_GAP_BRANCHES)], axis=2) for key in _PAIR_SECTORS]
        g_Delta_s, g_Delta_ad, g_Delta_bd = self.estimate_gutzwiller_factors_occupation_based(target_doping, M, Q, Quad67, mu, g_t, g_J)
        g_pair_branch = _block_gutzwiller_branch_vectors(g_Delta_s, g_Delta_ad, g_Delta_bd, g_t)

        for branch in range(_N_GAP_BRANCHES):
            for si, key in enumerate(_PAIR_SECTORS):
                cols = np.asarray(psym['branch_cols'][branch][key], dtype=int)
                g_ch = g_half_branch[branch][:, :, cols]
                Ngram = N_offshell_branch[branch][np.ix_(cols, cols)]
                result = self._solve_pair_sector(key, acc, group_frames, pair_data, mirror_frames, orb, g_ch, Ngram, sd_exact,
                                                 g_union=g_union_by_sector[si] if branch == 0 else None)
                sector_deg_branch[branch, si] = result['deg']
                sector_gram_rank_branch[branch, si] = result['rank']
                if branch == 0:
                    sector_resolved_all[si] = result['resolved_all']

                sector_lambda_full_branch[branch, si] = result['lambda']
                sector_resolved_branch[branch, si] = result['resolved']
                sector_C_branch[branch, si] = result['C']
                sector_jt_lambda_branch[branch, si] = result['jt_lambda']
                sector_sd_lambda_branch[branch, si] = result['sd']
                sector_sd_jt_branch[branch, si] = result['sd_jt']
                sector_sd_defect_branch[branch, si] = result['sd_defect']

                live_cols = cols[np.asarray(result['live'], dtype=bool)]
                if live_cols.size:
                    ix = np.ix_(live_cols, live_cols)
                    V_irrep_branch[branch][ix] = result['V']
                    S_irrep_branch[branch][ix] = result['S']
                    g_live = g_pair_branch[branch, live_cols]
                    V_eff = result['V'] * np.sqrt(np.outer(g_live, g_live))
                    se, su = np.linalg.eigh(0.5 * (result['S'] + result['S'].conj().T))
                    keep = se > _GRAM_RCOND * max(float(se[-1]), _MATH_EPS)
                    S_sqrt = (su[:, keep] * np.sqrt(se[keep])) @ su[:, keep].conj().T
                    S_inv_sqrt = (su[:, keep] / np.sqrt(se[keep])) @ su[:, keep].conj().T
                    K_eff = S_sqrt @ V_eff @ S_sqrt
                    K_eff = 0.5 * (K_eff + K_eff.conj().T)
                    ew, ev = np.linalg.eigh(K_eff)
                    K_ug = S_sqrt @ (result['V'] * float(np.max(g_live))) @ S_sqrt
                    sector_lambda_ug_branch[branch, si] = float(np.linalg.eigvalsh(0.5 * (K_ug + K_ug.conj().T))[-1])
                    sector_lambda_branch[branch, si] = float(ew[-1])
                    sector_lambda2_branch[branch, si] = float(ew[-2]) if ew.size > 1 else np.nan
                    mode = S_inv_sqrt @ ev[:, -1]
                    mode /= max(float(np.abs(mode).sum()), 1e-300)
                    sector_vraw_branch[branch, si, live_cols] = mode
                    sector_frac_branch[branch, si, live_cols] = np.abs(mode)
                else:
                    pass

        # Every pair-symmetry block is kept separate.  Triplet (p=-1) blocks are valid even when their singlet trace vanishes identically.
        valid_by_branch = []
        lambda_by_branch = np.full(_N_GAP_BRANCHES, -np.inf, dtype=float)
        lead_sector_by_branch = np.full(_N_GAP_BRANCHES, -1, dtype=int)
        for branch in range(_N_GAP_BRANCHES):
            valid = [si for si in range(n_sector)
                     if sector_gram_rank_branch[branch, si] > 0
                     and np.isfinite(sector_lambda_branch[branch, si])]
            valid_by_branch.append(valid)
            if valid:
                si = max(valid, key=lambda j: sector_lambda_branch[branch, j])
                lead_sector_by_branch[branch] = int(si)
                lambda_by_branch[branch] = float(sector_lambda_branch[branch, si])

        leading_branch = int(np.argmax(lambda_by_branch))
        si_lead = int(lead_sector_by_branch[leading_branch])
        lambda_lin_max = float(lambda_by_branch[leading_branch])
        
        sector_lambda_full = np.full(n_sector, np.nan)
        for si in range(n_sector):
            finite = sector_lambda_full_branch[:, si][np.isfinite(sector_lambda_full_branch[:, si])]
            if finite.size:
                sector_lambda_full[si] = float(finite.max())
        sector_uncovered = np.isfinite(sector_lambda_full) & ~(sector_resolved_all >= _SECTOR_COVERED_MIN)
        lambda_uncovered_max, uncovered_sector = 0.0, None
        covered_fs = sector_lambda_full[sector_resolved_all >= _SECTOR_COVERED_MIN]
        lambda_lin_max_FS = float(np.max(covered_fs)) if covered_fs.size else 0.0
        if np.any(sector_uncovered):
            si_unc = int(np.flatnonzero(sector_uncovered)[np.argmax(sector_lambda_full[sector_uncovered])])
            lambda_uncovered_max, uncovered_sector = float(sector_lambda_full[si_unc]), _PAIR_SECTORS[si_unc]
        leading_sector = _PAIR_SECTORS[si_lead]

        # Near-degenerate sectors seed each independent pair branch in its own (band,harmonic) basis, without combining orthogonal triplet components.
        seed_w_branch = np.zeros((_N_GAP_BRANCHES, n_sector), dtype=float)
        frac_seed_branch = np.zeros((_N_GAP_BRANCHES, _N_BRANCH_IRREP), dtype=float)
        frac_seed_signed_branch = np.zeros((_N_GAP_BRANCHES, _N_BRANCH_IRREP), dtype=complex)
        for branch in range(_N_GAP_BRANCHES):
            lam_b = float(lambda_by_branch[branch])
            if not np.isfinite(lam_b):
                continue
            for si in valid_by_branch[branch]:
                lam_si = float(sector_lambda_branch[branch, si])
                if lam_b > 0.0 and lam_si > 0.0 and lam_si >= _SECTOR_NEAR_FRAC * lam_b:
                    seed_w_branch[branch, si] = lam_si / lam_b
            frac_b = np.sum(
                seed_w_branch[branch, :, None] * sector_frac_branch[branch], axis=0)
            frac_norm = float(frac_b.sum())
            if frac_norm > 0.0:
                frac_seed_branch[branch] = frac_b / frac_norm
            if np.any(seed_w_branch[branch] > 0.0):
                v_signed = np.zeros(_N_BRANCH_IRREP, dtype=complex)
                for si in np.flatnonzero(seed_w_branch[branch]):
                    v_sector = sector_vraw_branch[branch, si]
                    if not np.any(v_sector):
                        continue
                    imax = int(np.argmax(np.abs(v_sector)))
                    phase_align = np.conj(v_sector[imax]) / max(abs(v_sector[imax]), 1e-300)
                    v_signed += seed_w_branch[branch, si] * phase_align * v_sector
                v_signed /= max(float(np.abs(v_signed).sum()), 1e-12)
                frac_seed_signed_branch[branch] = v_signed

        frac_seed = frac_seed_branch[leading_branch].copy()
        V_irrep = V_irrep_branch[leading_branch].copy()
        S_irrep = S_irrep_branch[leading_branch].copy()
        sector_lambda = sector_lambda_branch[leading_branch].copy()
        sector_vraw = sector_vraw_branch[leading_branch].copy()
        sector_resolved = sector_resolved_branch[leading_branch].copy()

        # B1g is sigma_d-odd inside the (+,+,+) pair sector; A1g is even.
        b1g_sector = _PAIR_SECTORS.index((1, 1, 1))
        lambda_JT_B1g_full = float(sector_sd_jt_branch[leading_branch, b1g_sector, 1])

        E_k_cache = self._get_chi0_norm_cache(M, Q, Quad67, mu, g_t, g_J, vbdg)
        rp_q0 = self._rpa_closure(M, Q, zD, Quad67, mu, g_t, g_J, np.zeros(2), Gamma_tau, V_JT_corr, E_k_cache, apply_diamagnetic_QQ=True)
        rp_afm = self._rpa_closure(M, Q, zD, Quad67, mu, g_t, g_J, np.array([np.pi, np.pi]), Gamma_tau, V_JT_corr, E_k_cache, apply_diamagnetic_QQ=True)

        return {
            'M': np.asarray(M, dtype=float).copy(),
            'Q': float(Q),
            'Quad67': np.asarray(Quad67, dtype=complex).copy(),
            'vF_arr': vF_arr,
            'fs_idx': np.asarray(fs_idx, dtype=int),
            'fs_weights': np.asarray(fs_weights, dtype=float),
            'fs_doublet_weights': fs_doublet_weights,
            'g_fs': g_fs,
            'V_irrep': V_irrep,
            'V_irrep_branch': V_irrep_branch,
            'S_irrep': S_irrep,
            'S_irrep_branch': S_irrep_branch,
            'sym_lin': _PAIR_BASIS_NAMES[leading_branch * _N_BRANCH_IRREP + int(np.argmax(np.abs(sector_vraw[si_lead])))],
            'sym_lin_harmonic': _IRREP_NAMES[int(_PAIR_BASIS_HARMONIC[leading_branch * _N_BRANCH_IRREP + int(np.argmax(np.abs(sector_vraw[si_lead])))])],
            'frac_seed': frac_seed,
            'frac_seed_signed_branch': frac_seed_signed_branch,
            'unresolved_weight': float(1.0 - sector_resolved[si_lead]),
            'lambda_lin_max': lambda_lin_max,
            'lambda_lin_max_FS': float(lambda_lin_max_FS),
            'lambda_lin_max_uniform_g': (float(np.nanmax(sector_lambda_ug_branch)) if np.any(np.isfinite(sector_lambda_ug_branch)) else float('nan')),
            'sector_lambda_full': sector_lambda_full,
            'sector_lambda_full_branch': sector_lambda_full_branch,
            'lambda_uncovered_max': float(lambda_uncovered_max),
            'pair_kernel_rpa': pair_kernel_rpa,
            'uncovered_sector': uncovered_sector,
            'lambda_uncovered_exceeds': bool(lambda_uncovered_max > lambda_lin_max_FS),
            'sector_resolved_all': sector_resolved_all,
            'sector_deg_branch': sector_deg_branch,
            'lambda_lin_max_by_branch': np.where(np.isfinite(lambda_by_branch), lambda_by_branch, 0.0),
            'V_JT_corr': float(V_JT_corr),
            'sector_lambda': sector_lambda,
            'sector_lambda_branch': sector_lambda_branch,
            'sector_lambda2_branch': sector_lambda2_branch,
            'sector_C_branch': sector_C_branch,
            'sector_frac_branch': sector_frac_branch,
            'sector_vraw_branch': sector_vraw_branch,
            'sector_resolved_branch': sector_resolved_branch,
            'sector_sd_lambda_branch': sector_sd_lambda_branch,
            'sector_sd_defect_branch': sector_sd_defect_branch,
            'sector_member_cols_branch': psym['branch_cols'],
            'branch_channel_sector': psym['branch_channel_sector'],
            'lambda_JT_B1g_full': float(lambda_JT_B1g_full),
            'leading_sector': leading_sector,
            'leading_branch': leading_branch,
            'leading_sector_by_branch': lead_sector_by_branch,
            'V_self_diag': acc.sum(axis=0)[np.arange(len(orb['reps'])), orb['reps'], 0].copy(),
            'xi_normal': xi_normal.copy(),
            'deg_rows': deg_rows,
            'deg_weight_frac': float(np.sum(_deg_weight) / max(float(np.sum(_shell_weight)), 1e-300)) if deg_rows else 0.0,
            'sd_exact': bool(sd_exact),
            'det_afm_current': float(det_afm_sc),
            'chi_QQ_q0': float(rp_q0['chi_QQ']),
            'chi_QQ_afm': float(rp_afm['chi_QQ']),
        }

    def scf_gap_diagnostics(self, Delta_vec: np.ndarray, g_Delta_s: float, g_Delta_ad: float, g_Delta_bd: float, g_t: float,  E_k_cache: tuple, vertex_cache: dict) -> Dict:
        """Evaluate the full matrix-valued gap on the signed-band FS sample."""
        fs_weights = np.asarray(vertex_cache['fs_weights'], dtype=float)
        active = fs_weights > 0.0
        vF_arr = np.asarray(vertex_cache['vF_arr'])[active]
        fs_idx = np.asarray(vertex_cache['fs_idx'], dtype=int)[active]
        ev, ec = E_k_cache

        Dband = _delta_branch_view(Delta_vec)
        Delta_d = float(np.sqrt(np.sum(np.abs(Dband[:, :, _IR_D]) ** 2)))
        vF_mag = np.linalg.norm(vF_arr, axis=1)

        # D4h labels are assigned from the complete pair-function sector and
        # its measured sigma_d matrix, never from the bare harmonic alone.
        d4h_labels = ('A1g', 'A2g', 'B1g', 'B2g', 'A1u', 'A2u', 'B1u', 'B2u', 'Eg', 'Eu')
        lambda_by_d4h = {label: 0.0 for label in d4h_labels}
        lam_all = np.asarray(vertex_cache['sector_lambda_branch'], dtype=float)
        sd_all = np.asarray(vertex_cache.get('sector_sd_lambda_branch', np.full((_N_GAP_BRANCHES, len(_PAIR_SECTORS), 2), np.nan)), dtype=float)
        defect_all = np.asarray(vertex_cache.get('sector_sd_defect_branch', np.full((_N_GAP_BRANCHES, len(_PAIR_SECTORS)), np.inf)), dtype=float)

        sd_valid = bool(vertex_cache.get('sd_exact', False))
        for branch in range(_N_GAP_BRANCHES):
            for si, key in enumerate(_PAIR_SECTORS):
                lam = float(lam_all[branch, si])
                if not np.isfinite(lam):
                    continue
                labels = _SECTOR_D4H[key]
                if key[1] == key[2] and sd_valid and defect_all[branch, si] <= _SWAP_DEFECT_TOL and np.all(np.isfinite(sd_all[branch, si])):
                    candidates = zip(labels, sd_all[branch, si])
                else:
                    candidates = ((labels[0], lam),)
                for label, value in candidates:
                    if label in lambda_by_d4h:
                        lambda_by_d4h[label] = max(lambda_by_d4h[label], float(value))

        # The gap on a FS row is a four-component Kramers-pair matrix. Take its Hilbert-Schmidt norm; no singlet-only scalar trace is assumed.
        gap_k = None
        if np.any(active):
            g_fs = np.asarray(vertex_cache['g_fs'], dtype=complex)[active]
            pair_gap = np.einsum('kai,i->ka', g_fs, np.asarray(Delta_vec, dtype=complex), optimize=True)
            gap_k = np.sqrt(np.sum(np.abs(pair_gap) ** 2, axis=1))
            Delta_0 = float(np.max(gap_k, initial=0.0))
        else:
            Delta_0 = 0.0

        if Delta_0 > 1e-8 and len(vF_mag):
            vF_avg = float(np.mean(vF_mag))
            shape_abs = gap_k
            _aniso_ok = (float(shape_abs.max()) > _MATH_EPS
                         and float(shape_abs.min()) < 0.9 * float(shape_abs.max()))
            if _aniso_ok:
                nodal_mask = shape_abs < np.percentile(shape_abs, _NODAL_REGION_PCTL)
                antinodal_mask = shape_abs > np.percentile(shape_abs, 100 - _NODAL_REGION_PCTL)
                if nodal_mask.sum() >= _VERTEX_DIAG_MIN_FS:
                    vF_nodal = float(np.mean(vF_mag[nodal_mask]))
                    Delta_nodal = max(
                        float(np.percentile(shape_abs[nodal_mask], _NODAL_REGION_PCTL)),
                        _MATH_EPS)
                    xi_nodal = vF_nodal / (np.pi * Delta_nodal)
                else:
                    xi_nodal = vF_avg / (np.pi * max(abs(Delta_d) * 0.2, _MATH_EPS))
                if antinodal_mask.sum() >= _VERTEX_DIAG_MIN_FS:
                    vF_antinodal = float(np.mean(vF_mag[antinodal_mask]))
                    xi_antinodal = vF_antinodal / (np.pi * Delta_0)
                else:
                    xi_antinodal = vF_avg / (np.pi * Delta_0)
            else:
                xi_nodal = vF_avg / (np.pi * Delta_0)
                xi_antinodal = xi_nodal

            if len(fs_idx) >= _VERTEX_DIAG_MIN_FS:
                window = _FS_SAMPLING * self.kT
                w6_arr, w7_arr = [], []
                for i in range(len(fs_idx)):
                    ev_k = ev[fs_idx[i]]
                    ec_k = ec[fs_idx[i]]
                    weights = np.exp(-ev_k ** 2 / (2.0 * window ** 2))
                    wsum = float(np.sum(weights))
                    if wsum < 1e-30:
                        weights = np.ones_like(weights)
                        wsum = float(len(weights))
                    weights /= wsum
                    w6 = float(np.sum(weights * np.sum(np.abs(ec_k[0:2, :]) ** 2, axis=0)))
                    w7 = float(np.sum(weights * np.sum(np.abs(ec_k[2:6, :]) ** 2, axis=0)))
                    norm = max(w6 + w7, 1e-12)
                    w6_arr.append(w6 / norm)
                    w7_arr.append(w7 / norm)
                vF_G6 = float(np.average(vF_mag, weights=np.asarray(w6_arr) + 1e-12))
                vF_G7 = float(np.average(vF_mag, weights=np.asarray(w7_arr) + 1e-12))
                xi_Gamma6 = vF_G6 / (np.pi * Delta_0)
                xi_Gamma7 = vF_G7 / (np.pi * Delta_0)
                orbital_selective = abs(xi_Gamma6 - xi_Gamma7) / max(xi_nodal, 1e-12) > _ORBITAL_SEL_FRAC
            else:
                xi_Gamma6 = xi_Gamma7 = xi_nodal
                orbital_selective = False
            valid_BdG = xi_nodal > _XI_NODAL_MIN
        else:
            vF_avg = 0.0
            xi_Gamma6 = xi_Gamma7 = xi_nodal = xi_antinodal = 0.0
            valid_BdG = False
            orbital_selective = False

        result = dict(vertex_cache)
        result.update({
            'lambda_by_d4h': lambda_by_d4h,
            'gap_fs': gap_k,
            'xi_Gamma6': xi_Gamma6,
            'xi_Gamma7': xi_Gamma7,
            'xi_nodal': xi_nodal,
            'xi_antinodal': xi_antinodal if Delta_0 > 1e-8 else 0.0,
            'valid_BdG': valid_BdG,
            'orbital_selective': orbital_selective,
        })
        return result
    def _find_mu_for_density(self, target_doping: float, M: float, Q: float, Delta_vec: np.ndarray, Quad67: np.ndarray, mu_guess: float, g_t: float, g_J: float) -> Tuple[float, float]:
        """
        Find the chemical potential μ such that the BdG electron density satisfies n(μ) = 1 − target_doping.
        The Gutzwiller factors and the exchange prefactor are functions of the total density, so the fixpoint values are determined analytically.

        The cheap estimator: ∂n/∂μ ≈ Σₖ,ₙ wₖ f(Eₙ)[1−f(Eₙ)]/kT  is the standard BCS approximation. It effectively replaces the exact Hellmann–Feynman slope,
          ∂Eₙ/∂μ = ⟨n|∂H/∂μ|n⟩ = −(Pₙ−Hₙ),  Pₙ+Hₙ=1,
        by −1, assuming purely particle-like BdG states (Pₙ=1). This is exact only for Δ=0, where eigenstates are pure particle or hole branches.
        For finite Δₛ or Δ_d, Bogoliubov mixing gives Pₙ≠1, so ∂Eₙ/∂μ = 1−2Pₙ ≠ −1, and dn/dμ acquires additional eigenvector (Sternheimer-type) contributions omitted by the shortcut.
        Thus, once superconductivity is present, the analytic slope is only approximate: although μ enters H only through the diagonal −μτ_z term, the density's μ-dependence also reflects the evolving u/v coherence factors.
        A plain Newton step can overshoot when the DOS—and hence ∂n/∂μ—changes rapidly (e.g. near a Van Hove singularity). Instead, each step is backtracked (halved) until |n(μ)−target_n| decreases.
        If backtracking fails, the routine switches to a numerical derivative; if convergence is still not achieved within the iteration budget, it falls back to a guaranteed bracketed Brent solve rather than returning an unconverged μ.
        """
        target_n = 1.0 - target_doping
        vbdg = self._get_vbdg()
        _use_numeric_deriv = np.sum(np.abs(Delta_vec)) > _MU_SC_DERIV_THRESH
        w = _RPA_BW_FACTOR * g_t * self.p.hopping_scale(Q)

        def _diag_and_density(mu_val: float) -> Tuple[np.ndarray, np.ndarray, float]:
            ev, ec = np.linalg.eigh(
                vbdg._build_H_stack(self.k_points, M, Q, Delta_vec, Quad67, mu_val, g_t, g_J, out=vbdg._H_stack)
            )
            dens = self._compute_orbital_densities(ev, ec)
            n_total = np.sum(dens)
            return ev, ec, n_total

        def _analytic_dn_dmu(ev: np.ndarray, ec: np.ndarray) -> float:
            # ∂n/∂μ ≈ Σ_k (f(1-f)/kT) * (|u_A|²+|u_B|²+|v_A|²+|v_B|²) / 4 — exact only when every BdG branch is pure particle/hole (Δ=0); see docstring.
            f = _fermi_function(ev, self.kT)
            fb = 1.0 - f
            uA, uB, vA, vB = _get_nambu_spinors(ec)
            df_dE = f * fb / self.kT
            w_A = np.sum(np.abs(uA)**2 + np.abs(vA)**2, axis=1)
            w_B = np.sum(np.abs(uB)**2 + np.abs(vB)**2, axis=1)
            return float(np.einsum('k,kn,kn->', self.k_weights, df_dE, w_A + w_B)) / 4.0

        def _numeric_dn_dmu(mu_val: float) -> float:
            # Centred finite difference of the FULL n(μ) (coherence factors included): captures both the (1−2P_n) Hellmann–Feynman correction and the eigenvector response that the analytic estimator misses. Costs two extra diagonalisations.
            h = max(1e-5, 1e-4 * self.p.t0)
            _, _, n_p = _diag_and_density(mu_val + h)
            _, _, n_m = _diag_and_density(mu_val - h)
            return (n_p - n_m) / (2.0 * h)

        def density_error(mu_val: float) -> float:
            _, _, n = _diag_and_density(mu_val)
            return n - target_n

        mu = mu_guess
        n_at_mu = target_n
        err = 0.0

        for _ in range(_MU_NEWTON_MAXIT):
            ev, ec, n = _diag_and_density(mu)
            err = n - target_n
            n_at_mu = n

            if abs(err) < _MU_DENSITY_TOL:
                return mu, n_at_mu
            deriv = _numeric_dn_dmu(mu) if _use_numeric_deriv else _analytic_dn_dmu(ev, ec)

            if abs(deriv) < _DEN_DERIV_FLOOR:
                mu_root = _bracket_and_brentq(density_error, center=mu, half_width=w, expand=w, additive=True)
                if mu_root is not None:
                    return mu_root, density_error(mu_root) + target_n
                continue   # genuinely degenerate derivative; let the next pass re-evaluate
            raw_step = float(np.clip(err / deriv, -self.p.t0, self.p.t0))

            # Backtracking/damped Newton: protects against Van Hove-induced overshoot
            eta = 1.0
            mu_trial = mu - eta * raw_step
            err_trial = density_error(mu_trial)
            _bt = 0
            while abs(err_trial) >= abs(err) and eta > _MU_BACKTRACK_FLOOR and _bt < _MU_BACKTRACK_MAX:
                eta *= 0.5
                mu_trial = mu - eta * raw_step
                err_trial = density_error(mu_trial)
                _bt += 1

            if abs(err_trial) >= abs(err):
                # Backtracking exhausted with no improvement: the local derivative estimate (analytic or numeric) is unreliable here
                # — escalate to the numeric derivative and retry from the same μ rather than accepting a non-improving step.
                _use_numeric_deriv = True
                continue

            mu = mu_trial
            n_at_mu = err_trial + target_n

        if abs(n_at_mu - target_n) >= _MU_DENSITY_TOL:
            mu_root = _bracket_and_brentq(density_error, center=mu, half_width=w, expand=w, additive=True)
            if mu_root is not None:
                mu = mu_root
                n_at_mu = density_error(mu) + target_n
            else:
                _M_repr = np.array2string(np.atleast_1d(M), precision=4) if np.ndim(M) > 0 else f"{M:.4f}"
                warnings.warn(
                    f"_find_mu_for_density: failed to bracket the density root after {_MU_NEWTON_MAXIT} Newton iterations (M={_M_repr}, Q={Q:.4f}, "
                    f"|Δ|={np.sum(np.abs(Delta_vec)):.4f}); returning best estimate μ={mu:.6f} with |n−target|={abs(n_at_mu-target_n):.2e}.",
                    RuntimeWarning,
                )
        return mu, n_at_mu

    def _mu_cache(self, target_doping: float, M: np.ndarray, Delta_vec: np.ndarray, Quad67: np.ndarray, mu_guess: float, g_t: float, g_J: float) -> Callable[[float], Tuple[float, float]]:
        """Q ↦ (μ, n) at fixed density for a frozen (M, Δ, Quad67), memoised on Q: one μ solve per Q for every consumer of a Q profile / Q stencil."""
        cache: Dict[float, Tuple[float, float]] = {}

        def mu_at(Qv: float) -> Tuple[float, float]:
            k = round(float(Qv), 10)
            if k not in cache:
                cache[k] = self._find_mu_for_density(target_doping, M, Qv, Delta_vec, Quad67, mu_guess, g_t, g_J)
            return cache[k]
        return mu_at

    def _trw_dc_energy(self, Q: float, g_J: float, Quad67: np.ndarray) -> float:
        """
        Double-counting constant of the transverse Weiss field H_TRW — the variational partner of the one-body term built in _build_H_stack.

        One-body term (per σd pair (a, b) and branch c ∈ {7a, 7b}, κ = s_irrep · J_B1g,c(Q)):
            H_TRW = κ [ Ξ_a · Ô_b + Ξ_b · Ô_a + h.c. ],     Ô_i = Σ_k φ_i(k) c†_Γ6 B1g_67 c_Γ7c     (a transition operator, NOT Hermitian),     Ξ_i = ⟨Ô_i⟩ = Quad67[i]   (_compute_B1g_quadrupole),
        i.e. the source Ξ_a enters un-conjugated and multiplies the σd-partner operator Ô_b. This is the mean-field decoupling Ô_aÔ_b ≈ ⟨Ô_a⟩Ô_b + Ô_a⟨Ô_b⟩ − ⟨Ô_a⟩⟨Ô_b⟩ of the pair-flip interaction κ(Ô_aÔ_b + h.c.),
        so the constant that removes the double counting is
            E_dc = −κ (Ξ_aΞ_b + c.c.) = −2 κ Re(Ξ_a Ξ_b)           for inter-sublattice (nn_AB) pairs, whose one-body term enters the A–B block with a + sign,
            E_dc = +2 κ Re(Ξ_a Ξ_b)                                  for same-sublattice (nnn) pairs: the one-body term enters the A block with −, the B block with +, while the staggered source Quad67 = (⟨Ô_A⟩ − ⟨Ô_B⟩)/4 → opposite sign of the derivative.
        Each σd pair is counted ONCE. Channels without a σd partner carry no TRW term (_trw_form_factor → 0 for A1g/B1g, the own-form-factor B2g/A2g/Eu channels have s_irrep = 0 or a vanishing source) and therefore no constant.
        This is an internally consistent mean-field closure of THIS pair-flip form; it is not a derivation from a B_i B_j Hartree/Fock decoupling of a Hermitian density-density interaction.
        """
        _, J_B = self.p.exchange_channels(Q, g_J)
        e = 0.0
        for a, b in _SIGMA_D_PAIRS:
            ia, ib = _IRREP_NAMES.index(a), _IRREP_NAMES.index(b)
            _a_trw = _PARTNER_PAIRS.get(a, a)
            ia_trw = _IRREP_NAMES.index(_a_trw)
            _sgn = 1.0 if _is_nn_bond(a) else -1.0        # nn_AB pairs: −2κRe(Ξ_aΞ_b);  same-sublattice (nnn) pairs: +2κRe(Ξ_aΞ_b)
            for idxs, c in ((_IDX_7A_ARR, 0), (_IDX_7B_ARR, 1)):
                e -= _sgn * 2.0 * self.p.trw_irrep_scale[ia_trw] * J_B[c] * np.real(Quad67[idxs[ia]] * Quad67[idxs[ib]])
        return e

    def _compute_bdg_free_energy(self, M: np.ndarray, Q: float, Delta_vec: np.ndarray, Quad67: np.ndarray, mu: float, g_t: float, g_J: float, g_Delta_s: float, g_Delta_ad: float, g_Delta_bd: float, V_JT_corr: float, Q_Eg2: float = 0.0, K_eff_for_free_energy: float = 0.0, K_eff_Eg2_for_free_energy: float = 0.0, vertex_cache: dict = None, return_cond: bool = False):
        """
        Generalized free energy with CHANNEL-PER-SIZE (Γ6, Γ7a, Γ7b) order parameters.
        The grand potential per site is computed from the k-space BdG spectrum:

            Ω = (1/4) Σ_{k,n} w_k [E_n f_n − T S(f_n)] + (1/4)·Tr[H_particle]
                + E_cond + (K_spring/2) Q² + (Z_afm_eff/2) Σ_c J_c M_c²
                + E_dc_TRW(Q, Quad67)                                   ← double-counting constant of the transverse Weiss (TRW) pair-flip closure

        Condensation energy: Γ7a and Γ7b share the on-site s-wave vertex V_s, but their NN-bond vertices (es, d, px, py) differ due to their distinct
        orbital character and Gutzwiller renormalisation factors. The condensation energy is the sum of independent orbital-pair-block contributions

            E_cond = E_sector(Δ_7a; V_a) + E_sector(Δ_7b; V_b),     V_{a,b} = V_irrep ∘ √(g_i g_j)   (the SAME matrix the gap equation uses: Δ_i = Σ_j V_ij √(g_i/g_j) anom_correlator,j)

        evaluated by _sector_condensation_energy in the FS-weighted eigenbasis of V (A = T V T = U diag(a) Uᵀ, T = S^{1/2}):
            attractive modes (a > floor):  stiffness 1/a   — exactly Δ†V⁻¹Δ, so the gap-equation fixed point is stationary along them;
            repulsive / null modes:        stiffness 1/max(|a|, floor) > 0 — a damping that keeps F_can convex there (the exact HS term would be 1/a < 0, a saddle, which destabilises the Newton steps).
        There is NO projection onto the attractive subspace (and no Tikhonov term) any more: the gap equation itself contains the full, signed V.  At a converged state the two forms differ only by the weight of Δ
        on the repulsive modes — quantified by _econd_consistency (E_cond_exact − E_cond).  The Γ7a↔Γ7b cross term is omitted consistently with the block-diagonal pairing structure of the BdG Hamiltonian.

        Sign convention: V > 0: attractive → positive term; finite Δ incurs an energy cost.
        """
        vbdg = self._get_vbdg()

        ev_all, ec_all = np.linalg.eigh(
            vbdg._build_H_stack(self.k_points, M, Q, Delta_vec, Quad67, mu, g_t, g_J, out=vbdg._H_stack, Q_Eg2=Q_Eg2)
        )
        
        J_mf_q = self.p._exchange_J_q(Q, g_J, np.pi, np.pi)
        E_mf_correction = 0.5 * float(np.asarray(M, dtype=float) @ J_mf_q @ np.asarray(M, dtype=float))

        E_TRW_dc = self._trw_dc_energy(Q, g_J, Quad67)

        _arg = np.clip(np.abs(ev_all) / self.kT, 0.0, _FERMI_ARG_CLIP)
        Omega_kn = np.minimum(0.0, ev_all) - self.kT * np.log1p(np.exp(-_arg))
        Omega_cell = np.einsum('k,kn->', self.k_weights, Omega_kn)
        Omega_trace = np.einsum('k,k->', self.k_weights, np.real(np.trace(vbdg._H_stack[:, 0:12, 0:12], axis1=1, axis2=2)))

        elastic_energy = 0.5 * K_eff_for_free_energy * Q**2
        if Q_Eg2 != 0.0 or K_eff_Eg2_for_free_energy != 0.0:
            elastic_energy += 0.5 * K_eff_Eg2_for_free_energy * Q_Eg2**2
        
        condensation = _condensation_energy(Delta_vec, g_t, g_Delta_s, g_Delta_ad, g_Delta_bd, V_JT_corr, vertex_cache)
        F_total = 0.25 * (Omega_cell+Omega_trace) + elastic_energy + condensation + E_mf_correction + E_TRW_dc
        return (F_total, float(condensation)) if return_cond else F_total

    def _canonical_free_energy(self, target_doping: float, M: np.ndarray, Q: float, Delta_vec: np.ndarray, Quad67: np.ndarray, mu_guess: float, g_t: float, g_J: float, V_JT_corr: float, Q_Eg2: float, vertex_cache: dict = None, return_cond: bool = False, mu_n: Optional[Tuple[float, float]] = None):
        """
        Canonical-ensemble (fixed particle number) free energy F = Ω + μN at a probed point (M, Q, Delta_vec):
        refits μ at the Q-consistent Fermi-velocity scale, evaluates the BdG grand potential at the refit point, and Legendre-transforms it.
        return_cond=True returns (F, E_cond) — the condensation-energy part of the SAME evaluation (used to split the Q stiffness into its parts).
        mu_n=(μ, n): the already solved μ of THIS point (e.g. from _mu_cache); skips the μ solve.
        """
        mu_opt, n_opt = mu_n if mu_n is not None else self._find_mu_for_density(target_doping, M, Q, Delta_vec, Quad67, mu_guess, g_t, g_J)
        g_Delta_s, g_Delta_ad, g_Delta_bd = self.estimate_gutzwiller_factors_occupation_based(target_doping, M, Q, Quad67, mu_opt, g_t, g_J)
        Omega = self._compute_bdg_free_energy(M, Q, Delta_vec, Quad67, mu_opt, g_t, g_J, g_Delta_s, g_Delta_ad, g_Delta_bd, V_JT_corr, Q_Eg2, self.p.K_lattice, self.p.K_lattice_Eg2, vertex_cache, return_cond)
        if return_cond:
            return Omega[0] + mu_opt * n_opt, Omega[1]
        return Omega + mu_opt * n_opt

    def compute_dF_dM_and_hessian(self, target_doping: float, M: np.ndarray, Q: float, Delta_vec: np.ndarray, Quad67: np.ndarray, mu: float, g_t: float, g_J: float, V_JT_corr: float, Q_Eg2: float, vertex_cache: dict = None) -> Tuple[np.ndarray, np.ndarray]:
        """_N_MOM-component gradient (∂F/∂M_Γ6, ∂F/∂M_Γ7a, ∂F/∂M_Γ7b, ∂F/∂M_Sint) and _N_MOM×_N_MOM Hessian of the canonical free energy  F(M, Q) = F_bulk(M, Q) + [ΔF_cluster(M, Q, Δ, Ξ) − ΔF_cluster(0, 0, 0, 0)] w.r.t. the staggered moments M_d (three intradoublet + the interdoublet S^{M_axis})."""
        eps = np.maximum(1e-3, np.abs(M) * 1e-3)      # ≥1e-3: F noise ~1e-9 eV (μ re-fit) gives ~0.03 eV² Hessian noise at a 1e-4 step
        _dFc_ref = self._dFc_reference(target_doping, mu, g_t, g_J)

        def F_eval(Mc: np.ndarray) -> float:
            """Total canonical free energy at fixed density (μ is profiled out internally)."""
            _mu_i, _n_i = self._find_mu_for_density(target_doping, Mc, Q, Delta_vec, Quad67, mu, g_t, g_J)
            F_bulk = self._canonical_free_energy(target_doping, Mc, Q, Delta_vec, Quad67, _mu_i, g_t, g_J, V_JT_corr, Q_Eg2, vertex_cache, mu_n=(_mu_i, _n_i))
            dFc = self._dF_cluster(Mc, Q, Delta_vec, Quad67, _mu_i, g_t, g_J)[0]
            return F_bulk + (dFc - _dFc_ref)

        _, grad, Hess = _fd_grad_hessian(F_eval, M, eps)
        _P_gauge = _moment_gauge_projector(self.p._exchange_J_q(Q, g_J, np.pi, np.pi))
        return _P_gauge @ np.asarray(grad, dtype=float), _stiffen_gauge(Hess, _P_gauge)

    def _build_H_cluster(self, M_vec, Q_val, Z_val, Quad67, mu_v, g_t, g_J, beta_cluster, trw_cluster, include_exchange, include_JT: bool = True):
        """
        Cluster BdG Hamiltonian on the 2x2 plaquette. All inputs explicit — no closures.
        The bulk transverse Weiss term Quad67·J_B1g(Q)·B1g_offdiag, one-site, identical in EVERY scheme. It is an external
        field from the bulk, so it carries no double-counting constant of its own; the cluster only responds to it.
        """
        _Spin_ops = self.p.spin_exchange_ops
        J_A1g_diag = self.p.exchange_weiss_tensor(Q_val, g_J, self.p.M_axis)
        _, J_B1g_scalar = self.p.exchange_channels(Q_val, g_J)

        H_JT = (float(include_JT) * beta_cluster * self.g_JT_bare * Q_val * self.p.B1g_op).astype(complex)
        H_trw_nn, H_trw_nnn = self._cluster_trw_matrices(J_B1g_scalar, Quad67, trw_cluster)
        
        H = np.zeros((_N_CLUSTER, _N_CLUSTER), dtype=complex)
        for site, sign in enumerate(_SIGN_M):
            Hs = self.build_local_hamiltonian_for_bdg(sign, M_vec, J_A1g_diag, mu_v, Z_val)
            if H_trw_nn is not None and H_JT is not None and H_trw_nnn is not None:
                Hs = Hs + H_JT + H_trw_nn - sign * H_trw_nnn
            H += self._embed1(0.5 * (Hs + Hs.conj().T), site)

        if include_exchange:
            _Jx_tensor, _Jy_tensor = self.p.exchange_tensors_rpa(Q_val, g_J)

            _B67_ops = []
            for _sl in (slice(2, 4), slice(4, 6)):
                _B67 = np.zeros((_N_ORB, _N_ORB), dtype=complex)
                _B67[0:2, _sl] = (self.p.B1g_op[0:2, _sl])
                _B67[_sl, 0:2] = (self.p.B1g_op[_sl, 0:2])
                _B67 = 0.5 * (_B67 + _B67.conj().T)
                _B67_ops.append(_B67)

            for i, j, eta in _BONDS:
                # Full 12-channel spin-transition exchange on the actual x or y bond.
                _J_bond = _Jx_tensor if eta > 0 else _Jy_tensor
                _H_pair = np.zeros(( _N_ORB**2, _N_ORB**2), dtype=complex)
                for _a in range(_N_RPA_SPIN_CHANNELS):
                    for _b in range(_N_RPA_SPIN_CHANNELS):
                        if _J_bond[_a, _b] != 0.0:
                            _H_pair += _J_bond[_a, _b] * np.kron(_Spin_ops[_a], _Spin_ops[_b])
                _J_ex = self._embed_two_site_operator(_H_pair, i, j)
                # Transverse B1g cross-doublet exchange
                _J_B1g_ex = sum(float(J_B1g_scalar[_c]) * self._embed2(_B67_ops[_c], i, _B67_ops[_c], j) for _c in range(2))
                H += _J_ex + eta * _J_B1g_ex
        return 0.5 * (H + H.conj().T)

    def _cluster_fs_quadrature(self, M_vec: np.ndarray, Q: float, Quad67: np.ndarray, mu_v: float, g_t: float, g_J: float, n_beta: int = _CLUSTER_BETA_NODES) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Thermal-FS projection of the k-dependent bulk couplings onto the k-less cluster. Weights −∂f/∂E of the normal-state (Δ = 0, current Quad67) spectrum at (M, Q, μ_v), ONE diagonalisation for both:

            nodes, weights = Gauss quadrature (n_beta nodes) of the thermal-FS distribution of β_k(Q): the cluster JT coupling β·g_JT·Q·B1g is evaluated at every node and the energies averaged, so that the response carries ⟨β²⟩ (the bulk's coupling is β_k·g_JT·Q·B1g(k)) instead of ⟨β⟩²; n_beta = 1 is the mean β̄ = ⟨β_k(Q)⟩
            trw_cluster  = ⟨s_i·φ̃_i(k)⟩  (vector, _N_IRREP)  effective TRW form factor of every irrep: the bulk TRW term Quad67_i·s_i·φ̃_i(k)·B1g_offdiag with k replaced by its thermal-FS average

        Symmetry: the normal-state spectrum is T_Q-symmetric (E(k) = E(k + (π,π)) in the two-sublattice cell), so the weights are too; a T_Q-ODD form factor (every NN-bond irrep es, d, px, py: φ(k + (π,π)) = −φ(k)) averages to zero and carries NO cluster field, while the T_Q-EVEN same-sublattice (NNN / 3NN) irreps survive.
        """
        tx_b, ty_b = self.p.effective_hopping_anisotropic(Q)
        beta_k = np.asarray(self.p.wave_function_weight(tx_b, ty_b, self.k_points[:, 0], self.k_points[:, 1]), dtype=float)
        ev_n, _ = np.linalg.eigh(self._get_vbdg()._build_H_stack(self.k_points, M_vec, Q, np.zeros(_N_DELTA, dtype=complex), Quad67, mu_v, g_t, g_J))
        f_n = _fermi_function(ev_n, self.kT)
        w_fermi = np.sum(f_n * (1.0 - f_n) / self.kT, axis=1)
        denom = float(np.sum(self.k_weights * w_fermi))
        w_k = self.k_weights * w_fermi / denom if denom >= _MATH_EPS else np.full(beta_k.size, 1.0 / beta_k.size)

        # Gauss quadrature of the normalized thermal-FS-weighted discrete measure.
        x, w = beta_k.ravel(), w_k.ravel()
        ok = np.isfinite(x) & np.isfinite(w) & (w > 0.0)
        x, w = x[ok], w[ok] / w[ok].sum()

        tol = 1e-12 * max(1.0, np.max(np.abs(x)))
        n = max(1, min(n_beta, x.size))
        a, b = np.empty(n), np.empty(max(0, n - 1))
        q_prev, q_curr = np.zeros_like(x), np.sqrt(w)
        beta_prev = 0.0

        for j in range(n):
            v = x * q_curr - beta_prev * q_prev
            alpha = float(q_curr @ v)
            v -= alpha * q_curr
            a[j] = alpha
            if j + 1 == n:
                break

            bj = float(np.linalg.norm(v))
            if bj <= tol:
                a, b = a[:j + 1], b[:j]
                break

            b[j] = bj
            q_prev, q_curr = q_curr, v / bj
            beta_prev = bj

        J = np.diag(a) + np.diag(b, 1) + np.diag(b, -1)
        nodes, U = np.linalg.eigh(J)

        return nodes, U[0] ** 2, w_k @ self.Phi_trw

    def _cluster_trw_matrices(self, J_B1g_scalar, Quad67: np.ndarray, trw_cluster: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        The bulk TRW term as a one-site 6×6 operator pair (TRW_weight with Quad67_{a,b}·J_B1g_scalar[0,1], Hadamard-multiplied by B1g_offdiag),
        with the k-dependent form factor replaced by its thermal-FS average `trw_cluster`; amplitudes are summed first (the weights are real, so Σ_i w_i·W(Quad67_i) = W(Σ_i w_i·Quad67_i) exactly).
          uniform   (NN-bond irreps, inter-sublattice block of the bulk)      : added to every site
          staggered (same-sublattice NNN / 3NN irreps, A–A / B–B blocks)       : −sign_M·H on site (A: −, B: +), as in H_part_0/1_base of `_build_H_stack`
        On-site channels carry no TRW. J_B1g_scalar = exchange_channels(Q, g_J)[1] (the one `_build_H_cluster` already holds) is odd in Q, so the term vanishes at Q = 0 (up to Δ_B1g_static).
        g_t does not enter: the TRW is exchange-borne (J_B1g(Q, g_J)), the hopping g_t only multiplies the kinetic blocks. The strain is Q_val itself (it is inside J_B1g_scalar).
        """
        amp = {True: [0.0 + 0.0j, 0.0 + 0.0j], False: [0.0 + 0.0j, 0.0 + 0.0j]}      # key: is_nn_bond
        for i_irr, _name in enumerate(_IRREP_NAMES):
            w = float(trw_cluster[i_irr])
            if w == 0.0 or not (_is_nn_bond(_name) or _is_nnn_bond(_name)):
                continue
            amp[_is_nn_bond(_name)][0] += w * Quad67[_IDX_7A_ARR[i_irr]]
            amp[_is_nn_bond(_name)][1] += w * Quad67[_IDX_7B_ARR[i_irr]]
        mats = []

        for is_nn in (True, False):
            a, b = amp[is_nn]
            W = np.zeros((_N_ORB, _N_ORB), dtype=complex)
            W[0:2, 2:4] = a * J_B1g_scalar[0]
            W[2:4, 0:2] = np.conj(a) * J_B1g_scalar[0]
            W[0:2, 4:6] = b * J_B1g_scalar[1]
            W[4:6, 0:2] = np.conj(b) * J_B1g_scalar[1]
            mats.append(self.B1g_offdiag * W)
        return mats[0], mats[1]

    def _cluster_F(self, M: np.ndarray, Q_val: float, Quad67: np.ndarray, mu_v: float, g_t: float, g_J: float, beta_cluster: float, trw_cluster: np.ndarray, scheme: Tuple[bool, float], include_JT: bool = True, need_evecs: bool = False) -> Tuple[float, np.ndarray, Optional[np.ndarray]]:
        """F = E0 − kT·ln Σ_n e^{−(E_n−E0)/kT} + F_dc of ONE cluster scheme (include_exchange, Z_val) — the single home of this formula."""
        include_exchange, Z_val = scheme
        H = self._build_H_cluster(M, Q_val, Z_val, Quad67, mu_v, g_t, g_J, beta_cluster, trw_cluster, include_exchange, include_JT)
        
        evals, evecs = _eigh_blocks(H) if need_evecs else (_eigvalsh_blocks(H), None)
        E0 = float(evals[0])
        w = np.exp(np.clip(-(evals - E0) / self.kT, -700.0, 0.0))

        # _build_H_cluster` puts the selected-axis Weiss field Z·J̄_c·M_c·sign·S_axis,c on every channel; J̄_c is the x/y mean because the homogeneous AFM ansatz has one x and one y external bond per site.
        # The intra-plaquette term is separate and uses the full direction-resolved J_{αβ,c}^{x/y} tensor. The double-counting term therefore compensates only the Weiss field.
        J_weiss = self.p.exchange_weiss_tensor(Q_val, g_J, self.p.M_axis)
        # Double counting is the same full quadratic form that generated the cluster Weiss field.
        F_per_site = (E0 - self.kT * np.log(max(float(w.sum()), _MATH_EPS))) / _CLUSTER_SIZE + 0.5 * Z_val * float(M @ J_weiss @ M)
        return F_per_site, evals, evecs

    def _dF_cluster(self, M_vec: np.ndarray, Q: float, Delta_vec: np.ndarray, Quad67: np.ndarray, mu_v: float, g_t: float, g_J: float, need_evecs: bool = False):
        """
        Beyond-MF cluster correction at (M_vec, Q), per site:  ΔF_cluster = F_cluster^exact(g_JT) − F_cluster^MF(g_JT = 0) + ½ g_JT² Q² χ_loc.
        exact: _Z_EFF = 2 external bonds at MF + 2 intra-plaquette bonds exact; MF: all _Z = 4 bonds at MF. Total functional (fixed density n = 1 − δ, μ of every probe point refit by the BULK density constraint):
            F_tot(M, Q, Δ, Ξ) = F_bulk + [ΔF_cluster(M, Q, Ξ) − ΔF_cluster(0, 0, 0)],   ΔF_cluster(0, 0, 0) = `_dFc_reference`.
        Subtracted at the SAME mean-field closure: Weiss field (with +½ Z J_c M_c² per channel), TRW field (Ξ comes from the bulk, the cluster only responds) and hopping; NNN / 3NN exchange stays in the bulk.
        JT term: the bulk already holds the coupling β_k g_JT Q B1g(k) as its own site-local B1g bubble −½ g_JT² Q² χ_loc (`_bdg_local_B1g_chi`, β_k inside), so the subtracted reference is that bubble, not the cluster-MF
        response: the cluster replaces the bulk's local bubble by its exact one, −½ g_JT² Q² (⟨β²⟩ χ_ED − χ_loc), while the bulk's non-local response stays (F_exact is averaged over the Gauss nodes of the thermal-FS β_k distribution. At Q = 0 the JT term vanishes (ΔF = exact − MF).
        Frozen dependences (approximations, not identities): χ_loc is the normal-state (Δ = Ξ = 0) bubble at Q = 0, exact to O(Q²) only (its SC modification stays in F_bulk: that is the SC-triggered JT physics); the cluster's
        β_k distribution and TRW form factors are thermal-FS averages of the normal state; the cluster has no Δ and no ∂ΔF_cluster/∂μ term (finite differences re-solve μ per probe point and contain it, analytic forces do not); gap equation and
        E_cond use the frozen Δ = 0 vertex (Baym–Kadanoff-type closure); Ξ = ⟨Ô⟩ closes ∂F_bulk/∂Ξ = 0 only, so ∂F_tot/∂Ξ = ∂F_bulk/∂Ξ + ∂ΔF_cluster/∂Ξ ≠ 0 in general (split returned by compute_full_relaxed_stiffness).
        F_tot is thus a HYBRID functional: free-energy comparisons and Tc are diagnostics of it, and stability verdicts are taken on F_tot itself, never on a single SCF closure.
        """
        nodes, weights, trw_cluster = self._cluster_fs_quadrature(M_vec, Q, Quad67, mu_v, g_t, g_J, n_beta=(1 if Q == 0.0 else _CLUSTER_BETA_NODES))      # Q = 0: the JT term vanishes, one node suffices
        _B1g2_op = (self.p.B1g_op @ self.p.B1g_op) if need_evecs else None
        F_exact, b_mean, b2_mean = 0.0, np.zeros(4), np.zeros(4)
        for beta_cluster, wt in zip(nodes, weights):
            F_j, evals_j, evecs_j = self._cluster_F(M_vec, Q, Quad67, mu_v, g_t, g_J, beta_cluster, trw_cluster, _CLUSTER_EXACT, True, need_evecs)
            F_exact += float(wt) * F_j
            if need_evecs:
                # Per-site thermal <B1g> and <B1g^2> of one cluster: contract the site-projected B1g op against vecs ((6⁴, n_states) eigenvector matrix), trace with vecs*, weight by the Boltzmann p.
                vecs = evecs_j.reshape(_N_ORB, _N_ORB, _N_ORB, _N_ORB, evecs_j.shape[1])
                p = np.exp(np.clip(-(evals_j - evals_j[0]) / self.kT, -700.0, 0.0)); p /= max(float(p.sum()), _MATH_EPS)
                b_mean += float(wt) * np.array([p @ np.einsum('ijkln,ijkln->n', vecs.conj(), np.moveaxis(np.tensordot(self.p.B1g_op, vecs, axes=([1], [s])), 0, s)).real for s in range(4)])
                b2_mean += float(wt) * np.array([p @ np.einsum('ijkln,ijkln->n', vecs.conj(), np.moveaxis(np.tensordot(_B1g2_op, vecs, axes=([1], [s])), 0, s)).real for s in range(4)])
        
        dFc = F_exact - self._cluster_F(M_vec, Q, Quad67, mu_v, g_t, g_J, 0.0, trw_cluster, _CLUSTER_MF, False, False)[0]      # JT off in the MF reference: it does not depend on β
        if Q != 0.0:
            # Site-local static B1g bubble χ_loc (1/eV per site, Ω(Q) = −½ g_JT² Q² χ) of the NORMAL-state bulk BdG at (M, Q=0, μ) with k-dependent JT form factor β_k: χ_loc = ¼ Σ_{b,b'} K(ε_b, ε_b') Tr[B Ā_b B Ā_b'], Ā_b = Σ_{k,n∈b} w_k β_k P_kn restricted to the same sublattice (coherent q=0 bubble, the k=k' constraint of the two Green functions removed so the two vertices carry β_k·β_k'; inter-site blocks dropped, β_k at Q=0).
            # This is the bulk local bubble the cluster-MF reference replaces in the double counting (a cluster reproduces local multiplet physics, not itinerant bands; normal state because the cluster carries no Δ). Cached per (M, μ, g_t, g_J, kT).
            _key = (np.asarray(M_vec, dtype=float).tobytes(), float(mu_v), float(g_t), float(g_J), float(self.kT))
            _cache = self.__dict__.setdefault('_chi_loc_cache', {})
            if _key in _cache:
                chi_loc = _cache[_key]
            else:
                E, V = np.linalg.eigh(self._get_vbdg()._build_H_stack(self.k_points, M_vec, 0.0, np.zeros(_N_DELTA, dtype=complex), np.zeros(_N_QUAD67, dtype=complex), mu_v, g_t, g_J))
                n_k = len(E)
                bw = _CHI_LOC_BIN_KT * self.kT
                beta = np.asarray(self.p.wave_function_weight(*self.p.effective_hopping_anisotropic(0.0), self.k_points[:, 0], self.k_points[:, 1]), dtype=float)   # β_k(Q = 0)
                idx = ((E - E.min()) / bw).astype(int)
                n_b = int(idx.max()) + 1
                _sub = np.repeat([0, 1, 0, 1], 6)                                    # sublattice of each Nambu row: [Part_A, Part_B, Hole_A, Hole_B]
                _site = (_sub[:, None] == _sub[None, :])
                A = np.zeros((n_b, _N_BDG * _N_BDG), dtype=complex)
                w_b = np.zeros(n_b)
                e_b = np.zeros(n_b)
                step = max(1, 2_000_000 // (_N_BDG ** 3))

                for k0 in range(0, n_k, step):
                    sl = slice(k0, min(k0 + step, n_k))
                    P = np.einsum('kan,kbn->knab', V[sl], V[sl].conj()) * _site
                    ib = idx[sl].ravel()
                    wk = np.repeat(self.k_weights[sl], _N_BDG)
                    onehot = csr_matrix((wk, (ib, np.arange(len(ib)))), shape=(n_b, len(ib)))
                    A += csr_matrix((wk * np.repeat(beta[sl], _N_BDG), (ib, np.arange(len(ib)))), shape=(n_b, len(ib))) @ P.reshape(len(ib), -1)
                    w_b += onehot @ np.ones(len(ib))
                    e_b += onehot @ E[sl].ravel()
                
                keep = w_b > 0.0
                A, e_b = A[keep], e_b[keep] / w_b[keep]
                C = np.einsum('ab,nbc->nac', self.B1g_24, A.reshape(-1, _N_BDG, _N_BDG))
                T = (C.reshape(len(e_b), -1) @ np.swapaxes(C, 1, 2).reshape(len(e_b), -1).T).real           # Tr[C_b C_b']
                f = _fermi_function(e_b, self.kT)[None, :]
                K = _lehmann_kernel(f, f, e_b[None, :], e_b[None, :], _ETA_GRID_FLOOR * self.p.t0, self.kT)[0]
                chi_loc = _cache[_key] = float(np.sum(K * T)) / 4.0
            dFc += 0.5 * (self.g_JT_bare * Q) ** 2 * chi_loc
        return float(dFc), float(F_exact), (b_mean if need_evecs else None), (float(np.sqrt(max(0.0, np.mean(b2_mean - b_mean ** 2)))) if need_evecs else None)

    def compute_cluster_free_energy(self, target_doping: float, M: np.ndarray, Q: float, Delta_vec: np.ndarray, Quad67: np.ndarray, mu: float, g_t: float, g_J: float, K_denom: float, Q_Eg2: float = 0.0, vertex_cache: Optional[dict] = None) -> Dict:
        """
        Cluster exact diagonalization on a 2×2 plaquette; JT uses the thermal-FS Gauss quadrature of β_k, TRW its thermal-FS average; every scheme (exact, MF, bare) carries the same TRW field from the bulk Quad67.

        Returns SIX distinct quantities:
        V_JT_corr      : particle-hole irreducible B1g vertex
        Delta_K_cluster: beyond-MF stiffness correction
        Q_fluct        : RMS ⟨B1g⟩ fluctuation (grows when kT ≳ cluster B1g level spacing)
        b_mean         : per-site ⟨B1g⟩

            Γ_ED = χ0_ED^{-1} - χ_ED^{-1},

        projected onto the staggered (spin) / uniform (B1g) subspace AFTER the inversion (projection and inversion do not commute).
        Geometry (checkerboard, open plaquette):
            0 --x-- 1
            |       |
            y       y
            |       |
            3 --x-- 2

        Sites 0,2 = sublattice A (sign_M=+1); sites 1,3 = sublattice B (sign_M=-1).
        Bonds: (0,1) x, (1,2) y, (2,3) x, (3,0) y — each carries η=+1 (x) or η=−1 (y) in the B1g channel; the A1g (magnetic) channel is direction-independent.
        Every site has exactly 2 intra-cluster NN bonds and 2 external neighbours (_Z_EFF = Z − n_intra = 4 − 2 = 2).
        """
        # Q-dependent μ (bulk, fixed density)
        _mu_state_at        = self._mu_cache(target_doping, M, Delta_vec, Quad67, mu, g_t, g_J)
        _mu_state_at_normal = self._mu_cache(target_doping, M, np.zeros(_N_DELTA, dtype=complex), np.zeros(_N_QUAD67, dtype=complex), mu, g_t, g_J)

        def _site_channel_susceptibility_tensor(include_exchange: bool, Z_val: float, Q_ref: float = 0.0) -> np.ndarray:
            M_vec_zero = np.zeros(_N_MOM, dtype=float)
            mu_v = _mu_state_at_normal(Q_ref)[0]
            beta_nodes, _, trw_cluster = self._cluster_fs_quadrature(M_vec_zero, Q_ref, np.zeros(_N_QUAD67, dtype=complex), mu_v, g_t, g_J, n_beta=1)
            H = self._build_H_cluster(M_vec_zero, Q_ref, Z_val, np.zeros(_N_QUAD67, dtype=complex), mu_v, g_t, g_J, float(beta_nodes[0]), trw_cluster, include_exchange)
            evals, evecs = _eigh_blocks(H)
            
            eta = max(_ETA_T_FRAC * self.kT, _ETA_GRID_FLOOR * self.p.t0)
            beta = 1.0 / self.kT
            E = np.asarray(evals, dtype=float) - float(evals[0])
            p = np.exp(np.clip(-beta * E, -700.0, 0.0))
            p /= max(float(p.sum()), _MATH_EPS)
            
            # Site-averaged local operators in eigenbasis, with disconnected part removed.
            O_eig = []
            for channel in range(2):
                op_local = self.S_axis_op if channel == 0 else self.p.B1g_op      # S_axis_op == diag(sz_op) for M_axis='z'
                for site in range(4):
                    op_e = evecs.conj().T @ (self._embed1(op_local, site) @ evecs)
                    op_avg = float(np.sum(p * np.diag(op_e).real))
                    O_eig.append(op_e - op_avg * np.eye(len(E)))

            dE = E[None, :] - E[:, None]
            dp = p[:, None] - p[None, :]
            dE2 = dE.real**2

            # Static Lehmann kernel: (p_n-p_m)/(E_m-E_n), with beta*p_n at degeneracy.
            kernel = np.empty_like(dE2)
            mask = dE2 > eta**2
            kernel[mask] = dp[mask] / dE[mask]
            kernel[~mask] = beta * 0.5 * (p[:, None] + p[None, :])[~mask]

            chi_tensor = np.zeros((8, 8), dtype=float)
            for k in range(8):
                for l in range(k, 8):
                    val = np.sum(kernel * O_eig[k] * O_eig[l].conj()).real
                    chi_tensor[k, l] = val
                    if k != l:
                        chi_tensor[l, k] = val
            return 0.5 * (chi_tensor + chi_tensor.T)

        def _stable_inverse(A: np.ndarray) -> np.ndarray:
            """Stable symmetric inverse in the full site x channel space. Only numerically null eigenvalues are regularised; the physical susceptibility eigenvalues are not projected away."""
            A = 0.5 * (np.asarray(A, dtype=float) + np.asarray(A, dtype=float).T)
            w, U = np.linalg.eigh(A)
            floor = 1e-12 * max(float(np.max(np.abs(w))), 1.0)
            w_inv = np.where(np.abs(w) >= floor, 1.0 / w, 0.0)
            return 0.5 * ((U * w_inv) @ U.T + ((U * w_inv) @ U.T).T)

        def _project_vertex_to_staggered(Gamma_ED: np.ndarray) -> np.ndarray:
            """
            Project the full 8x8 irreducible vertex onto:
            - staggered spin channel:  0.5 * (1, -1, 1, -1)
            - uniform B1g channel:     0.5 * (1,  1, 1,  1)
            """
            P = np.zeros((8, 2), dtype=float)
            P[0:4, 0] = 0.5 * np.array([1.0, -1.0, 1.0, -1.0])
            P[4:8, 1] = 0.5
            return 0.5 * P.T @ (Gamma_ED + Gamma_ED.T) @ P

        # Calculates the cluster free energy and its second derivative with respect to Q (stiffness / K) using a 5-point stencil
        h_Q, _ = _q_fd_step(Q)
        out = [self._dF_cluster(M, Q + i * h_Q, Delta_vec, Quad67, _mu_state_at(Q + i * h_Q)[0], g_t, g_J, i == 0) for i in (-2, -1, 0, 1, 2)]
        Delta_K_cluster = np.dot([-1, 16, -30, 16, -1], np.asarray([x[0] for x in out])) / (12.0 * h_Q**2)

        center_result = out[2]

        # Irreducible Vertex Extraction (Normal State Reference)
        chi0_tensor     = _site_channel_susceptibility_tensor(include_exchange=False, Z_val=_Z_EFF, Q_ref=0.0)
        chi_full_tensor = _site_channel_susceptibility_tensor(include_exchange=True,  Z_val=_Z_EFF, Q_ref=0.0)
        Gamma_ED        = _stable_inverse(chi0_tensor) - _stable_inverse(chi_full_tensor)

        # Only now project onto the uniform q=0 [spin, B1g] channel subspace.
        V_irr = _project_vertex_to_staggered(Gamma_ED)
        V_JT_corr = V_irr[1, 1] + self.g_JT_bare **2 / K_denom if K_denom > 0.0 else V_irr[1, 1]

        # Per-site B1g expectation values and fluctuation amplitude
        b_mean, Q_fluct = center_result[2], center_result[3]

        # Projected susceptibilities are retained only for diagnostics.
        P = np.zeros((8, 2), dtype=float)
        P[0:4, 0] = 0.5 * np.array([1.0, -1.0, 1.0, -1.0])
        P[4:8, 1] = 0.5
        chi0_loc = 0.5 * ((P.T @ chi0_tensor @ P) + (P.T @ chi0_tensor @ P).T)
        chi_loc_full = 0.5 * ((P.T @ chi_full_tensor @ P) + (P.T @ chi_full_tensor @ P).T)

        return {
            'b_mean':          b_mean,
            'Q_fluct':         Q_fluct,
            'V_JT_corr':       V_JT_corr,
            'V_irr_QQ':        float(V_irr[1, 1]),         # purely electronic irreducible B1g vertex from the plaquette ED
            'chi0_loc':        chi0_loc,
            'chi_loc_full':    chi_loc_full,
            'Delta_K_cluster': Delta_K_cluster,
            'F_per_site':      center_result[1],
        }

    def _bdg_b1g_per_sublattice(self, ev: np.ndarray, ec: np.ndarray) -> Tuple[float, float]:
        """Mean-field BdG <B1g> per sublattice at the given (already-diagonalized) spectrum."""
        fn = _fermi_function(ev, self.kT)
        fbar = 1.0 - fn
        uA, uB, vA, vB = _get_nambu_spinors(ec)

        def _sandwich(u: np.ndarray) -> np.ndarray:
            return np.real(np.einsum('kan,ab,kbn->kn', u.conj(), self.B1g_op, u))

        bA_per_k = np.sum(_sandwich(uA) * fn + _sandwich(vA) * fbar, axis=1)
        bB_per_k = np.sum(_sandwich(uB) * fn + _sandwich(vB) * fbar, axis=1)
        bA_bdg = float(np.dot(self.k_weights, bA_per_k)) / 2.0
        bB_bdg = float(np.dot(self.k_weights, bB_per_k)) / 2.0
        return bA_bdg, bB_bdg

    def _default_state(self, target_doping: float) -> Tuple[np.ndarray, float, np.ndarray, np.ndarray, float]:
        """This helper only supplies the canonical normal-state start."""
        return (np.full(_N_MOM, 0.01, dtype=float), 0.0, np.zeros(_N_DELTA, dtype=complex), np.zeros(_N_QUAD67, dtype=complex), -2.0 * self.p.t0 * np.tanh(target_doping / 0.1))

    def _polish_M_newton(self, target_doping: float, M: np.ndarray, Q: float, Delta_vec: np.ndarray, Quad67: np.ndarray, mu: float, g_t: float, g_J: float, V_JT_corr: float = 0.0, Q_Eg2: float = 0.0, vertex_cache: dict = None, verbose: bool = False) -> Tuple[np.ndarray, Dict[str, Any]]:
        """Saddle-free Newton polish of the full canonical F_bulk + ΔF_cluster in all static moment coordinates."""
        M = np.asarray(M, dtype=float).copy()
        dFc_ref = self._dFc_reference(target_doping, mu, g_t, g_J)

        def F(Mc: np.ndarray) -> float:
            mu_i, n_i = self._find_mu_for_density(target_doping, Mc, Q, Delta_vec, Quad67, mu, g_t, g_J)
            F_bulk = self._canonical_free_energy(target_doping, Mc, Q, Delta_vec, Quad67, mu_i, g_t, g_J, V_JT_corr, Q_Eg2, vertex_cache, mu_n=(mu_i, n_i))
            return float(F_bulk + self._dF_cluster(Mc, Q, Delta_vec, Quad67, mu_i, g_t, g_J)[0] - dFc_ref)

        F_cur = F(M)
        grad, H = self.compute_dF_dM_and_hessian(target_doping, M, Q, Delta_vec, Quad67, mu, g_t, g_J, V_JT_corr, Q_Eg2, vertex_cache)
        info = {'grad_before': float(np.max(np.abs(grad))), 'iterations': 0, 'F_before': F_cur, 'status': 'max-iter'}
        for it in range(_POLISH_MAX_ITER):
            w, V = np.linalg.eigh(0.5 * (H + H.T))
            eig_min = float(w[0])
            if float(np.max(np.abs(grad))) < _POLISH_GRAD_TOL:
                info['status'] = 'stationary-minimum' if eig_min >= _HESS_NEG_TOL else 'stationary-saddle'
                break
            floor = max(1e-3 * float(np.max(np.abs(w))), 1e-6)
            step = -V @ ((V.T @ grad) / np.maximum(np.abs(w), floor))
            smax = float(np.max(np.abs(step)))
            if smax > _POLISH_MAX_STEP:
                step *= _POLISH_MAX_STEP / smax
            accepted = False
            scale = 1.0
            for _ in range(10):
                M_try = np.clip(M + scale * step, -1.0, 1.0)
                actual_step = M_try - M
                slope = float(grad @ actual_step)
                F_try = F(M_try)
                if slope < 0.0 and F_try <= F_cur + 1e-4 * slope:
                    accepted = True
                    break
                scale *= 0.5
            if not accepted:
                info['status'] = 'line-search-failed'
                break
            M, F_cur = M_try, F_try
            grad, H = self.compute_dF_dM_and_hessian(target_doping, M, Q, Delta_vec, Quad67, mu, g_t, g_J, V_JT_corr, Q_Eg2, vertex_cache)
            info['iterations'] = it + 1
        w = np.linalg.eigvalsh(0.5 * (H + H.T))
        info.update({'grad_after': float(np.max(np.abs(grad))), 'F_after': F_cur, 'hessian_min': float(w[0]),
                     'stationary': bool(np.max(np.abs(grad)) < _POLISH_GRAD_TOL),
                     'local_minimum': bool(w[0] >= _HESS_NEG_TOL)})
        if info['status'] == 'max-iter' and info['stationary']:
            info['status'] = 'stationary-minimum' if info['local_minimum'] else 'stationary-saddle'
        _scf_log('M-POLISH', f"F_phys: |∇F| {info['grad_before']:.2e} → {info['grad_after']:.2e}  F {info['F_before']:+.6f} → {F_cur:+.6f}  λmin(H)={info['hessian_min']:+.3e}  iterations={info['iterations']}  [{info['status']}]  M={np.array2string(M, precision=5)}", verbose)
        return M, info

    def refine_M_state(self, target_doping: float, M: np.ndarray, Q: float, Delta_vec: np.ndarray, Quad67: np.ndarray, mu: float, force_delta_zero: bool = False, damping: float = 0.45, anderson_m: int = 5, verbose: bool = False, V_JT_corr: float = 0.0, Q_Eg2: float = 0.0, vertex_cache: dict = None) -> Tuple[np.ndarray, np.ndarray, np.ndarray, float, float, float, float, float, float, float]:
        """
        Converge the channel-resolved staggered magnetization M and the chemical potential mu self-consistently at fixed (Q, Delta_s, Delta_d).
        anderson_m : Anderson history depth.  5 is the standard choice.
        """
        # --- The state (M, Q, Delta_vec, Quad67, mu) is a mandatory input; force_delta_zero resets Delta ---
        if force_delta_zero:
            Delta_vec = np.zeros(_N_DELTA, dtype=complex)

        g_t, g_J = self.p.get_gutzwiller_factors(target_doping)
        n_kspace = 1.0 - target_doping
        vbdg = self._get_vbdg()
        M_out = M.copy()

        x_hist: list = []
        f_hist: list = []
        
        for it in range(_MAX_ITER_FOR_REFINE_M):
            M_in = M.copy()
            mu, n_kspace = self._find_mu_for_density(target_doping, M_in, Q, Delta_vec, Quad67, mu, g_t, g_J)
            ev, ec = np.linalg.eigh(vbdg._build_H_stack(self.k_points, M_in, Q, Delta_vec, Quad67, mu, g_t, g_J, out=vbdg._H_stack))
            Quad67 = _compute_B1g_quadrupole(self.k_weights, self.Phi_irrep_k, ev, ec, self.kT, self.B1g_op)

            M_out = vbdg.compute_channel_staggered_magnetizations(Q, Delta_vec, mu, ev, ec)
            # Time reversal maps the whole staggered vector M -> -M.  Align only this global Z2 gauge to the previous iterate;
            if float(np.dot(M_in, M_out)) < 0.0:
                M_out = -M_out
            x_hist.append(M_in.copy())
            f_hist.append(M_out.copy())
            
            if len(x_hist) > anderson_m + 1:
                x_hist.pop(0)
                f_hist.pop(0)
                M_new = self._anderson_mix(x_hist, f_hist, m=anderson_m, alpha=damping)
            else:
                M_new = (1.0 - damping) * M_in + damping * M_out

            if not np.all(np.isfinite(M_new)):
                M_new = (1.0 - damping) * M_in + damping * M_out
            M = np.clip(M_new, -1.0, 1.0)
        
        M_out = M_out.copy()
        M_out[np.abs(M_out) < 1e-12] = 0.0
        M_out, _ = self._polish_M_newton(target_doping, M_out, Q, Delta_vec, Quad67, mu, g_t, g_J, V_JT_corr, Q_Eg2, vertex_cache, verbose)
        M_out[np.abs(M_out) < 1e-12] = 0.0
        mu, n_kspace = self._find_mu_for_density(target_doping, M_out, Q, Delta_vec, Quad67, mu, g_t, g_J)
        ev_p, ec_p = np.linalg.eigh(vbdg._build_H_stack(self.k_points, M_out, Q, Delta_vec, Quad67, mu, g_t, g_J, out=vbdg._H_stack))

        g_Delta_s, g_Delta_ad, g_Delta_bd = self.estimate_gutzwiller_factors_occupation_based(target_doping, M_out, Q, Quad67, mu, g_t, g_J)
        Quad67 = _compute_B1g_quadrupole(self.k_weights, self.Phi_irrep_k, ev_p, ec_p, self.kT, self.B1g_op)

        if verbose:
            M_bdg_check = vbdg.compute_channel_staggered_magnetizations(Q, Delta_vec, mu, ev_p, ec_p)
            final_resid = float(np.linalg.norm(M_out - M_bdg_check))
            dens_err = abs(n_kspace - (1.0 - target_doping))
            _scf_log("REFINE-M",
                    f"|M-M_BdG|={final_resid:.3e}  "
                    f"|Δn|={dens_err:.3e}  "
                    f"M_out={np.array2string(M_out, precision=6)}")
        return (M_out, Delta_vec, Quad67, n_kspace, mu, g_t, g_J, g_Delta_s, g_Delta_ad, g_Delta_bd)

    def _gap_map_seed(self, M: np.ndarray, Q: float, Quad67: np.ndarray, mu: float, t_eff: float, g_t: float, g_J: float, g_Delta_s: float, g_Delta_ad: float, g_Delta_bd: float, vertex_cache: dict, lambda_lin_max: float, verbose: bool = False) -> Optional[Dict[str, Any]]:
        """Leading mode (Arnoldi) and amplitude fixed point of the frozen-vertex gap map G.

        1. Direction: dominant eigenpair of the real-linearised map dG(0) (probe amplitude _GAPMAP_EPS) via scipy eigs on a LinearOperator
           over (Re Δ, Im Δ).  The map is not normal, so Arnoldi is used instead of power iteration.  λ_map = |eigenvalue| is logged next to λ_lin_max.
        2. Amplitude: rho(a) = max|G(a v)| / a on a log grid up to _KICK_DELTA_MAX_FRAC·t_eff (rho is not monotone), then Brent on the first
           crossing rho=1 from above.  No crossing with rho>1 everywhere: 'amplifying' (no fixed point on the physical scale; seed at the amplitude
           of smallest rho and warn); rho<1 everywhere: 'stable' (Δ=0 is attracting, no seed from this analysis).
        The vertex is frozen (Γ_τ, V_JT, V_cap, Q, Ξ fixed), so the root is approximate; the vertex is rebuilt afterwards by the caller.
        """
        from scipy.sparse.linalg import LinearOperator, eigs, ArpackNoConvergence
        vbdg = self._get_vbdg()
        N = _N_DELTA
        frames = _normal_band_frames_from_bdg(vbdg._build_H_stack(self.k_points, M, Q, np.zeros(N, dtype=complex), Quad67, mu, g_t, g_J))
        n_eval = [0]
        def G(d):
            n_eval[0] += 1
            return vbdg.gap_map_raw(M, Q, d, Quad67, mu, g_t, g_J, g_Delta_s, g_Delta_ad, g_Delta_bd, vertex_cache, frames)
        def matvec(x):
            x = np.asarray(x, dtype=float).ravel()
            y = G(_GAPMAP_EPS * (x[:N] + 1j * x[N:])) / _GAPMAP_EPS
            return np.concatenate((y.real, y.imag))
        op = LinearOperator((2 * N, 2 * N), matvec=matvec, dtype=float)
        seed0 = np.asarray(vertex_cache['frac_seed_signed_branch'], dtype=complex).reshape(-1)
        rng = np.random.default_rng(12345)
        v0 = np.concatenate((seed0.real, seed0.imag)) + 1e-2 * max(float(np.max(np.abs(seed0))), 1e-12) * rng.standard_normal(2 * N)
        try:
            w, V = eigs(op, k=2, which='LM', ncv=min(_GAPMAP_NCV, 2 * N - 2), tol=1e-3, maxiter=_GAPMAP_MAXITER, v0=v0)
        except ArpackNoConvergence as exc:
            w, V = exc.eigenvalues, exc.eigenvectors
        if len(w) == 0:
            _scf_log('GAP-MAP', 'Arnoldi found no eigenpair; keeping the FS-kernel seed', verbose)
            return None
        k = int(np.argmax(np.abs(w)))
        lam_map = float(abs(w[k]))
        x = np.real(V[:, k])
        d = x[:N] + 1j * x[N:]
        i0 = int(np.argmax(np.abs(d)))
        d = d * (np.conj(d[i0]) / abs(d[i0])) / abs(d[i0])          # max-norm 1, largest component real positive

        a_hi = _KICK_DELTA_MAX_FRAC * t_eff
        a_lo = max(1e-6 * t_eff, 1e-8)
        grid = np.geomspace(a_lo, a_hi, _GAPMAP_GRID)
        rho = np.array([float(np.max(np.abs(G(a * d)))) / a for a in grid])
        status, amp = 'amplifying', float(grid[int(np.argmin(rho))])
        if np.all(rho < 1.0):
            status = 'stable'
        else:
            for j in range(len(grid) - 1):
                if rho[j] > 1.0 >= rho[j + 1]:
                    f = lambda la: float(np.max(np.abs(G(math.exp(la) * d)))) / math.exp(la) - 1.0
                    amp = math.exp(brentq(f, math.log(grid[j]), math.log(grid[j + 1]), xtol=1e-4, rtol=1e-4, maxiter=40))
                    status = 'root'
                    break
        if status == 'amplifying':
            _scf_log('GAP-MAP', f"⚠ gap map still amplifying at {_KICK_DELTA_MAX_FRAC:.2f} t_eff (rho={rho[-1]:.3f}): no fixed point on the physical scale; seeding at the smallest-rho amplitude {amp:.3e} eV", verbose)
        _scf_log('GAP-MAP', f"λ_map={lam_map:.4f} (λ_lin_max(FS+g)={lambda_lin_max:.4f}{'  ⚠ λ_map ≫ λ_lin_max' if lam_map > 2.0 * max(lambda_lin_max, 1e-12) else ''})  "
                            f"status={status}  amplitude a*={amp:.4e} eV = {amp / max(t_eff, 1e-12):.3f} t_eff  rho(grid)=[{rho[0]:.2f} … {rho.max():.2f} … {rho[-1]:.2f}]  map evaluations={n_eval[0]}", verbose)
        return {'lam_map': lam_map, 'v': d, 'amp': float(amp), 'status': status, 'rho_grid': rho, 'a_grid': grid, 'n_eval': n_eval[0]}

    def _scf_kick(self, target_doping: float, seed_complex_phase: Dict[str, float], initial_M: Optional[np.ndarray] = None, initial_Q: float = 0.0, initial_Delta: Optional[np.ndarray] = None, initial_Quad67: Optional[np.ndarray] = None, initial_mu: Optional[float] = None, Q_Eg2: float = 0.0, force_delta_zero: bool = False, verbose: bool = False) -> Dict:

        vbdg = self._get_vbdg()
        # The start state: the explicit initial values, or the canonical normal state.
        _dM, _dQ, _dD, _dQuad, _dmu = self._default_state(target_doping)
        initial_M = _dM if initial_M is None else _as_moment_vector(initial_M)
        initial_Delta = _dD if initial_Delta is None else initial_Delta
        initial_Quad67 = _dQuad if initial_Quad67 is None else initial_Quad67
        initial_mu = _dmu if initial_mu is None else initial_mu
        M_kick, Delta_vec_kick, Quad67_kick, n_kspace, mu, g_t, g_J, g_Delta_s, g_Delta_ad, g_Delta_bd = self.refine_M_state(target_doping, initial_M, initial_Q, initial_Delta, initial_Quad67, initial_mu, force_delta_zero, damping=0.45, verbose=verbose)

        # --- Anisotropic hopping ---
        t_eff = g_t * self.p.hopping_scale(initial_Q)
        
        Gamma_tau, F_cluster, V_JT_corr, V_cap, _ = self._make_vertex_params(target_doping, M_kick, initial_Q, Delta_vec_kick, Quad67_kick, mu, g_t, g_J)
        M_polish_info = {'status': 'skipped-nonzero-gap'}
        if float(np.sum(np.abs(Delta_vec_kick))) <= _QQ_DELTA_THRESH:
            M_before = M_kick.copy()
            M_kick, M_polish_info = self._polish_M_newton(target_doping, M_kick, initial_Q, Delta_vec_kick, Quad67_kick, mu, g_t, g_J, V_JT_corr, Q_Eg2, None, verbose)
            if float(np.max(np.abs(M_kick - M_before))) > 1e-10:
                mu, n_kspace = self._find_mu_for_density(target_doping, M_kick, initial_Q, Delta_vec_kick, Quad67_kick, mu, g_t, g_J)
                ev_m, ec_m = np.linalg.eigh(vbdg._build_H_stack(self.k_points, M_kick, initial_Q, Delta_vec_kick, Quad67_kick, mu, g_t, g_J, out=vbdg._H_stack))
                Quad67_kick = _compute_B1g_quadrupole(self.k_weights, self.Phi_irrep_k, ev_m, ec_m, self.kT, self.B1g_op)
                mu, n_kspace = self._find_mu_for_density(target_doping, M_kick, initial_Q, Delta_vec_kick, Quad67_kick, mu, g_t, g_J)
                ev_m, ec_m = np.linalg.eigh(vbdg._build_H_stack(self.k_points, M_kick, initial_Q, Delta_vec_kick, Quad67_kick, mu, g_t, g_J, out=vbdg._H_stack))
                Gamma_tau, F_cluster, V_JT_corr, V_cap, _ = self._make_vertex_params(target_doping, M_kick, initial_Q, Delta_vec_kick, Quad67_kick, mu, g_t, g_J, Q_Eg2, (ev_m, ec_m))

        # --- Linearised BdG+RPA eigenproblem ---
        vertex_cache = self.compute_pairing_kernel_and_build_cache(target_doping, M_kick, initial_Q, Quad67_kick, mu, g_t, g_J, Gamma_tau, V_JT_corr, V_cap)

        lambda_lin_max = float(vertex_cache['lambda_lin_max'])
        lambda_excess = max(0.0, lambda_lin_max - 1.0) / max(lambda_lin_max, 1e-12)
        _gm = None

        if not force_delta_zero:
            # --- Early Hessian in the seed neighborhood ---
            _frac_branch = np.asarray(vertex_cache['frac_seed_signed_branch'], dtype=complex).reshape(
                _N_GAP_BRANCHES, _N_PAIR_COMPONENTS, _N_IRREP)
            frac = _delta_pack(_frac_branch)
            _amp_override = None
            try:
                _gm = self._gap_map_seed(M_kick, initial_Q, Quad67_kick, mu, t_eff, g_t, g_J, g_Delta_s, g_Delta_ad, g_Delta_bd, vertex_cache, lambda_lin_max, verbose)
            except Exception as _exc:
                _scf_log('GAP-MAP', f'gap-map analysis failed ({_exc!r}); keeping the FS-kernel seed', verbose)
                _gm = None
            if _gm is not None and _gm['status'] in ('root', 'amplifying'):
                frac, _amp_override = _gm['v'], _gm['amp']
            hk_early = self.compute_hessian(target_doping, M_kick, initial_Q, Delta_vec_kick, Quad67_kick, mu, g_t, g_J, V_JT_corr, Q_Eg2, vertex_cache)
            lambda_min = hk_early['lambda_min']

            ev_n, ec_n = np.linalg.eigh(vbdg._build_H_stack(self.k_points, M_kick, initial_Q, Delta_vec_kick, Quad67_kick, mu, g_t, g_J, out=vbdg._H_stack))
            # --- Delta seeding ---
            if lambda_min < 0.0:
                # physical_dir basis: [M_Γ6, M_Γ7a, M_Γ7b, M_Sint, Q, Δ] = _MOM_NAMES + (Q, Δ)
                step = self._project_kick_from_hessian(hk_early, (_EARLY_KICK_BASE + lambda_excess) * min(1.0, abs(lambda_min)), sign_ref=initial_Q)
                M_kick = np.clip(M_kick + step[:_N_MOM], -_KICK_M_CLIP_ABS, _KICK_M_CLIP_ABS)
                new_Delta_total = complex(_amp_override) if _amp_override is not None else complex(np.clip(t_eff * 0.5 / np.sinh(1.0 / max(lambda_lin_max, 0.1)), _DELTA_ABS_FLOOR, _KICK_DELTA_MAX_FRAC * t_eff))
                
                _abs_D = np.abs(Delta_vec_kick)
                _phase = np.divide(Delta_vec_kick, _abs_D, out=np.ones(_N_DELTA, dtype=complex), where=_abs_D > _MATH_EPS)
                Delta_vec_kick = new_Delta_total * frac * _phase
            else:
                _rpa_afm_seed = self._rpa_closure(M_kick, initial_Q, Delta_vec_kick, Quad67_kick, mu, g_t, g_J, np.array([np.pi, np.pi]), Gamma_tau, V_JT_corr, (ev_n, ec_n), apply_diamagnetic_QQ=True)
                reduction = _KICK_REDUCTION_AMP * np.maximum(0.0, (np.abs(M_kick) - _KICK_M_EXCESS_CTR)) * max(0.0, (_rpa_afm_seed['stoner'] - _KICK_JCHI_EXCESS_CTR)) * lambda_excess
                M_kick = M_kick * (1.0 - reduction)
                Delta_vec_kick = (complex(_amp_override) if _amp_override is not None else complex(np.clip(t_eff * 0.5 / np.sinh(1.0 / max(lambda_lin_max, 0.1)), _DELTA_ABS_FLOOR, _KICK_DELTA_MAX_FRAC * t_eff))) * frac
            
            eg_pair = np.asarray(self.p.pair7b_basis[1], dtype=complex)
            eg_coeff = np.einsum('aij,ij->a', _PAIR_KRAMERS_MATRICES.conj(), eg_pair, optimize=True) / 2.0
            spec = {}
            for name, phase_value in seed_complex_phase.items():
                phase = float(phase_value)
                if name not in _IRREP_NAMES:
                    raise ValueError(f'Unknown seed harmonic {name!r}')
                h = _IRREP_NAMES.index(name)
                phase_eg = float(seed_complex_phase.get(f'{name}_Eg', phase))
                for branch in range(_N_GAP_BRANCHES):
                    for comp in range(_N_PAIR_COMPONENTS):
                        ph = (phase_eg + float(np.angle(eg_coeff[comp]))
                              if branch == 1 and abs(eg_coeff[comp]) > 1e-10 else phase)
                        spec[branch * _N_BRANCH_IRREP + comp * _N_IRREP + h] = ph
            idx = list(spec)
            Delta_vec_kick[idx] = np.abs(Delta_vec_kick[idx]) * np.exp(1j * np.fromiter(spec.values(), dtype=float))

            Quad67_kick = _compute_B1g_quadrupole(self.k_weights, self.Phi_irrep_k, ev_n, ec_n, self.kT, self.B1g_op)
            mu, _ = self._find_mu_for_density(target_doping, M_kick, initial_Q, Delta_vec_kick, Quad67_kick, mu, g_t, g_J)
            g_Delta_s, g_Delta_ad, g_Delta_bd = self.estimate_gutzwiller_factors_occupation_based(target_doping, M_kick, initial_Q, Quad67_kick, mu, g_t, g_J)
            ev_n, ec_n = np.linalg.eigh(vbdg._build_H_stack(self.k_points, M_kick, initial_Q, Delta_vec_kick, Quad67_kick, mu, g_t, g_J, out=vbdg._H_stack))
            Gamma_tau, _, V_JT_corr, V_cap, _ = self._make_vertex_params(target_doping, M_kick, initial_Q, Delta_vec_kick, Quad67_kick, mu, g_t, g_J, Q_Eg2, (ev_n, ec_n), vertex_cache, verbose)
            _D_before = np.asarray(Delta_vec_kick, dtype=complex).copy()
            Delta_vec_kick, vertex_cache = vbdg.compute_gap_eq_vectorized(target_doping, M_kick, initial_Q, Delta_vec_kick, Quad67_kick, mu, t_eff, g_t, g_J, g_Delta_s, g_Delta_ad, g_Delta_bd, Gamma_tau, V_JT_corr, V_cap, 0.0, None, ev_n, ec_n, vertex_cache, verbose=verbose)
            # The final undamped map can increase the distance to the fixed point when the local gain rho = max|G(Δ)|/max|Δ| exceeds 1.
            _rho_loc = float(np.max(np.abs(Delta_vec_kick))) / max(float(np.max(np.abs(_D_before))), 1e-300)
            _alpha = min(1.0, 2.0 / (1.0 + _rho_loc))
            if _alpha < 1.0:
                Delta_vec_kick = _D_before + _alpha * (np.asarray(Delta_vec_kick, dtype=complex) - _D_before)
            _scf_log('GAP-MAP', f"final kick step: local gain rho={_rho_loc:.3f} → damping α={_alpha:.3f}", verbose)

            Quad67_kick = _compute_B1g_quadrupole(self.k_weights, self.Phi_irrep_k, ev_n, ec_n, self.kT, self.B1g_op)
            mu, _ = self._find_mu_for_density(target_doping, M_kick, initial_Q, Delta_vec_kick, Quad67_kick, mu, g_t, g_J)

        ev_n, ec_n = np.linalg.eigh(vbdg._build_H_stack(self.k_points, M_kick, initial_Q, Delta_vec_kick, Quad67_kick, mu, g_t, g_J, out=vbdg._H_stack))

        return {
            'mu':             mu,
            'M_kick':         M_kick,
            'Delta_vec':      Delta_vec_kick,
            'Quad67':         _compute_B1g_quadrupole(self.k_weights, self.Phi_irrep_k, ev_n, ec_n, self.kT, self.B1g_op),
            'lambda_lin_max': lambda_lin_max,
            'V_cap':          V_cap,
            'Gamma_tau':        Gamma_tau,
            'vertex_cache':   vertex_cache,
            'lambda_map':     (None if _gm is None else _gm['lam_map']),
            'gap_map':        (None if _gm is None else {k: _gm[k] for k in ('status', 'amp', 'lam_map', 'n_eval')}),
            'M_polish':       M_polish_info,
        }

    def _vertex_matrix_at_Q(self, target_doping: float, M: np.ndarray, Qv: float, Quad67: np.ndarray, mu: float, g_t: float, g_J: float, Gamma_tau: float, V_JT_corr: float, V_cap: float) -> Tuple[float, np.array, np.array]:
        """
        Evaluate the linearised pairing eigenvalue and diagonal RPA vertex at a trial JT distortion Qv.
        Used by the ∂λ/∂Q finite-difference scan (SC-triggered JT consistency check).
        Builds the full N_FS × N_FS RPA vertex matrix at Qv from the normal-state (Δ=0) susceptibilities

        Returns
        -------
        lambda_lin_max : float  — largest eigenvalue of the linearised gap kernel at Qv.
        V_diag         : ndarray — diagonal of the N_FS × N_FS vertex matrix (for diagnostics).
        sector_lambda  : ndarray — top eigenvalue of every (p,mx,my) pair sector (order _PAIR_SECTORS), from the same kernel build.
        """
        lin = self.compute_pairing_kernel_and_build_cache(target_doping, M, Qv, Quad67, mu, g_t, g_J, Gamma_tau, V_JT_corr, V_cap)
        return float(lin['lambda_lin_max']), np.asarray(lin['V_self_diag'], dtype=float).copy(), np.asarray(lin['sector_lambda'], dtype=float).copy()

    def _classify_scf_dynamics(self, delta_history: list) -> dict:
        """
        Classify the SCF |Δ| trajectory.

        Regimes: 'converging' | 'limit_cycle' | 'first_order_jump' | 'hysteretic'
          limit_cycle      : rel_std > threshold AND max/min < 2
          first_order_jump : max/min > 2 AND last value near max (jumped up, held)
          hysteretic       : max/min > 2 AND last value flips between high/low
          converging       : none of the above.
        """
        if len(delta_history) < _CYCLE_WINDOW:
            return {'in_cycle': False, 'regime': 'converging', 'rel_std': 0.0, 'jump_ratio': 1.0}
        arr  = np.array(delta_history[-_CYCLE_WINDOW:], dtype=float)
        mean = float(np.mean(arr))
        if mean < 1e-10:
            return {'in_cycle': False, 'regime': 'converging', 'rel_std': 0.0, 'jump_ratio': 1.0}
        std      = float(np.std(arr))
        rel_std  = std / mean
        arr_max  = float(np.max(arr))
        arr_min  = float(np.min(arr))
        jump_ratio = arr_max / max(arr_min, 1e-12)

        if rel_std <= _CYCLE_THRESHOLD:
            return {'in_cycle': False, 'regime': 'converging', 'rel_std': rel_std, 'jump_ratio': jump_ratio}

        # Oscillation detected — classify sub-type.
        if jump_ratio > 2.0:
            # Large amplitude: first-order-like behaviour; check if last value is near the high end (jumped and held) or alternating.
            _half = _CYCLE_WINDOW // 2
            _early_mean = float(np.mean(arr[:_half]))
            _late_mean  = float(np.mean(arr[_half:]))
            alternating = abs(_late_mean - _early_mean) < 0.3 * std * _half**0.5
            regime = 'hysteretic' if alternating else 'first_order_jump'
        else:
            regime = 'limit_cycle'

        return {'in_cycle': True, 'regime': regime, 'rel_std': rel_std, 'jump_ratio': jump_ratio}

    def _classify_q_dynamics(self, q_hist: list) -> dict:
        if len(q_hist) < _Q_CYCLE_WINDOW:
            return {'in_cycle': False, 'zigzag': 0.0, 'amp': 0.0}
        arr = np.asarray(q_hist[-_Q_CYCLE_WINDOW:], dtype=float)
        d = np.diff(arr)
        amp = float(np.max(np.abs(d)))
        big = np.abs(d) > _Q_CYCLE_AMP_MIN
        rev = (d[1:] * d[:-1] < 0.0) & big[1:] & big[:-1]
        zigzag = float(np.sum(rev)) / max(len(d) - 1, 1)
        return {'in_cycle': bool(zigzag >= _Q_CYCLE_ZIGZAG and amp > _Q_CYCLE_AMP_MIN), 'zigzag': zigzag, 'amp': amp}

    def solve_self_consistent(self, target_doping: float, seed_complex_phase: Dict[str, float], initial_M: Optional[np.ndarray] = None, initial_Q: Optional[float] = None, initial_Delta: Optional[np.ndarray] = None, initial_Quad67: Optional[np.ndarray] = None, initial_mu: Optional[float] = None, Q_Eg2: float = 0.0, force_delta_zero=False, force_Q_zero=False, max_iter: int = _MAX_ITER, verbose: bool = False) -> Dict:
        """
        Coupled (M, Q, Δ_s, Δ_d, μ) SCF via Anderson(5)-accelerated fixed-point + LM Newton.

        Order parameters
        ----------------
        M       : staggered AFM magnetisation (Gutzwiller-renormalised BdG Weiss field)
        Q       : B₁g JT lattice distortion (Å); zero in the AFM normal state by symmetry
        Δ_vec   : pairing amplitudes by symmetry channel
        μ       : chemical potential enforcing ⟨n⟩ = 1 − δ (Newton + Brentq fallback)

        Per-iteration algorithm:
          1. BdG diagonalisation H(k; M,Q,Δ,μ) → observables (M_bdg, ⟨τ_x⟩, ⟨B₁g⟩, pairs).
          2. SC+JT active (Δ>0, Q>0): inject Quad67s (Gorkov Γ₆–Γ₇ singlet amplitude) into J_B1g off-diagonal Weiss field, rebuild BdG cache.
          3. Gap equation Δ_out = g_Δ·V(q)·F_AA/AB via RPA vertex (always from Δ=0 χ₀). After fixed-point gap update, blend in the N_IRREP×N_IRREP
             pairing kernel eigenvector direction to ensure the SCF can always find a slope toward the dominant instability channel even when |Δ|≈0.
             The N_IRREP×N_IRREP kernel K_pair is built from V_irrep[i,j] projections over the extended basis; its eigenvector defines the optimal Δ*
             ratio that is mixed in with weight _ALPHA_MIX_2X2, preventing artificial channel locking.
          4. Cluster-ED (2×2 plaquette) mechanical stiffness correction: bare-electronic + AFM-MF Hessian in Q.
          5. Newton step for M (LM-damped, trust-region); blended with the *linearly*-mixed BdG fixpoint M_bdg.
          6. Q update (LOCAL window of half-width Q_trust around the current Q + bracketed root-find + curvature check in solve_Q_slave; the window keeps the choice between the two
             nearly degenerate ±Q wells of a B1g double well branch-continuous and never extrapolates the V_irrep cache — frozen at Q_in — far away from Q_in):
             The scan picks the correct basin; inside it brentq roots the Hellmann–Feynman force
                F_Q = ⟨∂H/∂Q⟩ + ½·Z_afm·Σ_c M_c²·∂J_c/∂Q + K_lattice·Q + ∂E_cond/∂Q,
             with the cached-V_irrep perturbation for the condensation term. Q_out is the raw profiler output.
             The Q step is HELD (Q keeps its value, the raw Q_out is only logged) in an iteration in which the frozen-Δ profile is not usable: the vertex was rebuilt in this iteration and more than _Q_HOLD_NULL_FRAC of the FS-weighted weight of Δ
             lies in non-attractive modes of the new vertex (a_m ≤ floor), or the gap-equation residual exceeds _Q_HOLD_DELTA_REL·max|Δ| (Δ not yet at the fixed point, so the profile is not the reduced one); capped by _Q_HOLD_MAX_ITER
             consecutive held iterations.  A held iteration is never declared converged.
          7. Anderson(5) mix on (Q, |Δ_s|, |Δ_d|) μ enforcing density is then re-solved at the freshly mixed (M,Q,Δ) μ is exactly profiled out as a slave
             variable at every accepted (M,Q,Δ) point rather than being an extra, imperfectly converged "fast" degree of freedom whose residual error could
             otherwise leak into the (Q,Δ_s,Δ_d) Anderson history from one iteration to the next.
          8. Adaptive α via Λ_inst = EMA[max(λ_pair, λ_JT, J·χ_SS)]: α_eff = α₀/(1+Λ); halved + history reset on divergence; past-QCP (det<0): exponential
             penalty on α; near-QCP: hard cap. FS-resolved ∂λ/∂Q computed at post-convergence to confirm SC-triggered JT consistency on hot-spot level.
             Limit-cycle detector: if |Δ| oscillates with relative std > _CYCLE_THRESHOLD, α is reduced by _CYCLE_DAMP_FAC and the Anderson history is reset to escape the cycle.
             Q has its own detector (signed Q increments that keep reversing): α_Q and the Q-window are halved, α is damped.

        Converged when max(|ΔM|,|ΔQ|,|ΔΔ_s|,|ΔΔ_d|)<tol and |n−(1−δ)|<10·tol.
        Post-convergence: 3×3 Hessian, linearised λ_max/gap symmetry, χ₀(q_AFM), χ_τ/λ_JT, Λ_inst.
        """
        converged = False
        Q0 = 0.0 if (force_Q_zero or initial_Q is None) else float(initial_Q)
        kick = self._scf_kick(target_doping, seed_complex_phase, initial_M, Q0, initial_Delta, initial_Quad67, initial_mu, Q_Eg2, force_delta_zero, verbose)

        M = kick['M_kick']
        _Delta_vec = kick['Delta_vec']
        _Quad67 = kick['Quad67']
        mu = kick['mu']
        _lambda_lin_max = kick['lambda_lin_max']
        _M_polish_info = kick.get('M_polish', {'status': 'not-run'})
        _alpha = max(_KICK_MIXING_FLOOR, _MIXING / (1 + _KICK_MIXING_SCALE * np.log1p(_lambda_lin_max)))  # adaptive mixing
        _Gamma_tau = kick['Gamma_tau']
        _V_cap = kick['V_cap']
        _vertex_cache = kick['vertex_cache']
        _chi_SS_sc_pipi = 0.0
        _chi_SQ_sc_pipi = 0.0
        _chi_SQ_sc_q0 = 0.0

        history = {
            'M': [], 'Q': [], 'Delta_total': [], 'n_kspace': [], 'F_cluster': [], 'mu': [], 'mixing': [],
        }
        scf_x_hist: list = []
        scf_f_hist: list = []
        _max_diff_prev = float('inf')
        _max_diff = float('inf')

        _stagnation_count   = 0                    # consecutive near-stagnation iterations
        _alpha_freeze_count = 0
        _det_afm_sc = _DET_AFM_FLOOR
        _det_afm_control = _DET_AFM_FLOOR
        _stoner_sc = 0.0                         # largest eigenvalue of the spin / coupled spin–JT RPA kernel at (π,π)
        _afm_unstable_sc = False                 # updated from the full F_phys longitudinal Hessian and the Δ-dressed transverse RPA mass
        _M_bdg_defect = float('nan')             # max|M_bdg − M| leftover at the fixed point (reported, not mixed in)
        _delta_run_hist: list = []
        _q_run_hist: list = []                     # signed Q iterates, for the Q-oscillation detector
        _alpha_Q: float = _ALPHA_Q
        _q_trust_scale: float = 1.0                # adaptive scale of the Q-window half-width
        _q_calm: int = 0                           # iterations since the last detected Q oscillation
        _q_hold_run: int = 0                       # consecutive iterations in which the Q update was held (_Q_HOLD_NULL_FRAC / _Q_HOLD_DELTA_REL)
        _scf_dynamics_regime: str = 'converging'
        _ansatz_unstable_ever: bool = False
        _solve_state = _SolveState()
        _vbdg = self._get_vbdg()

        if force_Q_zero:
            Q = 0.0
        elif initial_Q is not None and abs(float(initial_Q)) >= _Q_SEED_THR:
            Q = float(initial_Q)
        else:
            Q = _Q_SEED_THR   # symmetry-breaking seed
        
        g_t, g_J = self.p.get_gutzwiller_factors(target_doping)
        mu, n_kspace = self._find_mu_for_density(target_doping, M, Q, _Delta_vec, _Quad67, mu, g_t, g_J)
        _bdg_ev_sc, _bdg_ec_sc = np.linalg.eigh(_vbdg._build_H_stack(self.k_points, M, Q, _Delta_vec, _Quad67, mu, g_t, g_J, out=_vbdg._H_stack))

        for iteration in range(max_iter):
            if force_delta_zero:
                _Delta_vec = np.zeros(_N_DELTA, dtype=complex)
            
            _iter_t0 = _time.time()

            _Quad67_previous = _Quad67.copy()
            _Quad67 = _compute_B1g_quadrupole(self.k_weights, self.Phi_irrep_k, _bdg_ev_sc, _bdg_ec_sc, self.kT, self.B1g_op)
            _quad67_residual = float(np.max(np.abs(_Quad67 - _Quad67_previous)))

            g_Delta_s, g_Delta_ad, g_Delta_bd = self.estimate_gutzwiller_factors_occupation_based(target_doping, M, Q, _Quad67, mu, g_t, g_J)
            # J_eff comes exclusively from the analytic Gutzwiller/Kotliar–Ruckenstein exchange renormalisation. This is J(q_AFM); Z_afm_eff folds in the 2nd/3rd-neighbour (t', t'') exchange J2, J3 so it stays the exact AFM-point value of the same J(q) used q-resolved below.
            _J_eff = _m2_weighted_J(self.p._exchange_J_q(Q, g_J, np.pi, np.pi), M)

            _t_eff = g_t * self.p.hopping_scale(Q)
            _Gamma_tau, F_cluster, _V_JT_corr, _V_cap, _F_can = self._make_vertex_params(target_doping, M, Q, _Delta_vec, _Quad67, mu, g_t, g_J, Q_Eg2, (_bdg_ev_sc, _bdg_ec_sc), _vertex_cache)

            # ── SC-state (Δ≠0) RPA determinant ──────────────
            _rpa_pipi = self._rpa_closure(M, Q, _Delta_vec, _Quad67, mu, g_t, g_J, np.array([np.pi, np.pi]), _Gamma_tau, _V_JT_corr, (_bdg_ev_sc, _bdg_ec_sc), apply_diamagnetic_QQ=True)
            _chi_SS_sc_pipi, _chi_SQ_sc_pipi = _rpa_pipi['chi_SS'], _rpa_pipi['chi_SQ']
            _det_afm_sc = _rpa_pipi['det']
            _stoner_sc = float(_rpa_pipi['stoner'])
            _rpa_longitudinal_pole = bool((not _rpa_pipi.get('valid', True)) or _det_afm_sc < 0.0 or _stoner_sc >= _RPA_STONER_LIMIT)
            _afm_unstable_sc = False  # set below from the total M Hessian and transverse RPA mass
            _rpa_q0_sc = self._rpa_closure(M, Q, _Delta_vec, _Quad67, mu, g_t, g_J, np.zeros(2), _Gamma_tau, _V_JT_corr, (_bdg_ev_sc, _bdg_ec_sc), apply_diamagnetic_QQ=True)
            _chi_SQ_sc_q0, _chi_QQ_sc_q0 = _rpa_q0_sc['chi_SQ'], _rpa_q0_sc['chi_QQ']
            
            # Update Λ_inst: Rayleigh λ_pair, λ_JT=(g²/K)·χ_QQ, J·χ_SS
            if _vertex_cache is not None:
                _Lambda_raw = float(np.clip(_vertex_cache['lambda_lin_max'], 0.0, 10.0))
                _lambda_lin_max = (1-_EMA_NEW_WEIGHT) * _lambda_lin_max + _EMA_NEW_WEIGHT * _Lambda_raw

            # Full finite-difference Hessians are impractical for 1584 complex amplitudes; SCF uses damped fixed-point/Anderson mixing, with reduced Hessians reserved for stability checks.
            _delta_step = np.zeros(_N_DELTA, dtype=complex)
            Delta_vec_newton = _Delta_vec.copy()

            # Gap equation: V(q) always from Δ=0 χ₀; BdG amplitudes (u,v) from SC state.
            _vc_before = _vertex_cache
            Delta_out, _vertex_cache = _vbdg.compute_gap_eq_vectorized(target_doping, M, Q, _Delta_vec, _Quad67, mu, _t_eff, g_t, g_J, g_Delta_s, g_Delta_ad, g_Delta_bd, _Gamma_tau, _V_JT_corr, _V_cap, _det_afm_control, _solve_state, _bdg_ev_sc, _bdg_ec_sc, _vertex_cache, verbose and iteration == 10)
            _vc_rebuilt = _vertex_cache is not _vc_before
            Delta_vec_newton = Delta_out.copy()  # fixed-point direction
            Delta_vec_mixed = self._blend_update_candidates(_Delta_vec, Delta_vec_newton, Delta_out, alpha=_alpha, beta=0.0) if not force_delta_zero else np.zeros(_N_DELTA, dtype=complex)

            # Q hold: the frozen-Δ/vertex Q profile is valid only if (i) Δ isn't in non-attractive modes of a just-rebuilt vertex and
            # (ii) Δ ≈ the gap fixed point (envelope theorem); otherwise Q is kept, the raw minimum only logged, and the held step never counts as converged (no residual).
            _gap_res_abs = float(np.max(np.abs(Delta_out - _Delta_vec)))
            _gap_res_ref = max(float(np.max(np.abs(_Delta_vec))), _DELTA_ABS_FLOOR)
            _null_frac = float('nan')                      # weight of Δ on the non-attractive modes of the current (possibly just rebuilt) vertex, relative to its total weight
            if isinstance(_vertex_cache, dict) and not force_delta_zero:
                _Dbranches = _delta_branch_view(_Delta_vec)
                _stiff = [_sector_stiff_fraction(_Dbranches[_b].reshape(-1), g_t, g_Delta_s, _block_bond_gutzwiller(_b, g_Delta_s, g_Delta_ad, g_Delta_bd),
                                                 _V_JT_corr, _vertex_cache, _b) for _b in range(_N_GAP_BRANCHES)]
                _null_frac = float(sum(s[0] for s in _stiff) / max(sum(s[1] for s in _stiff), 1e-300))

            _hold_null  = bool((not force_delta_zero) and _vc_rebuilt and _Q_HOLD_NULL_FRAC > 0.0 and np.isfinite(_null_frac) and _null_frac > _Q_HOLD_NULL_FRAC)
            _hold_res   = bool((not force_delta_zero) and _Q_HOLD_DELTA_REL > 0.0 and _gap_res_abs > max(_Q_HOLD_DELTA_REL * _gap_res_ref, 2.0 * self.p.tol))
            _q_hold_raw = _hold_null or _hold_res
            _q_hold     = bool(_q_hold_raw and (_Q_HOLD_MAX_ITER <= 0 or _q_hold_run < _Q_HOLD_MAX_ITER))
            _q_hold_run = (_q_hold_run + 1) if _q_hold_raw else 0
            _q_hold_why = '; '.join(_w for _w in (
                (f"{_null_frac:.1e} of the weight of Δ lies in non-attractive modes of the rebuilt vertex, > {_Q_HOLD_NULL_FRAC:.0e}: the E_cond penalty of these modes distorts the profile" if _hold_null else ''),
                (f"gap-equation residual {_gap_res_abs:.1e} = {_gap_res_abs / _gap_res_ref:.0%} of max|Δ| > {_Q_HOLD_DELTA_REL:.0%}: Δ is not yet at the fixed point of the current vertex (not the reduced profile)" if _hold_res else '')) if _w)

            # Local Q window: the vertex cache is frozen at the CURRENT Q, so the profile is only trusted around it.  Radius ≥ 5·tol so that a window-limited step can never pass the convergence test.
            if not force_Q_zero:
                Q_out, _qslave_info = self.solve_Q_slave(target_doping, M, Q, _Delta_vec, _Quad67, mu, g_t, g_J, _V_JT_corr, _q_trust_scale, vertex_cache=_vertex_cache)
                _Q_out_raw = Q_out
                if _q_hold:
                    Q_out = Q  # no Q step (and no Q residual) while Δ is not at the gap-equation fixed point of the current vertex; the raw value is only logged
                # Primary 2D Anderson vector: (|Δ_s7a|/t₀, |Δ_d7a|/t₀), scaled to O(1) for a balanced least-squares solve. The other _N_DELTA-2 amplitudes previously converged only via the fixed-point+Newton blend above;
                # each now gets its own Anderson step, so a state dominated by them isn't stuck on the slowest path and can't spoil the primary block's conditioning.
                Q_mixed = float(np.clip(Q + _alpha_Q * (Q_out - Q), -_Q_CAP, _Q_CAP))
                if abs(Q_mixed) >= _Q_CAP - 1e-12:
                    _scf_log("JT-WARN",
                       f"  ⚠ Q is pinned at the cap ±{_Q_CAP:.2f} Å (t_x/t0 = {(_BOND_LENGTH_D0 / (_BOND_LENGTH_D0 - _Q_CAP))**_HOP_PI_DIST_EXP:.2f}, t_y/t0 = {(_BOND_LENGTH_D0 / (_BOND_LENGTH_D0 + _Q_CAP))**_HOP_PI_DIST_EXP:.2f}): the normal state is most likely B1g-unstable "
                       f"(K_lattice = {self.p.K_lattice:.2f} eV/Å² too soft for the d^-7 hopping law) — this Q is not a physical solution")
                if verbose:
                    _mir_txt  = ('n/a' if not np.isfinite(_qslave_info['F_mirror']) else f"{_qslave_info['F_mirror']*1e3:+.4f} meV")
                    _noise_ratio = (abs(_qslave_info['F_mirror']) / max(_qslave_info['dF_window_ueV'] * 1e-6, 1e-12)
                                    if np.isfinite(_qslave_info['F_mirror']) and _qslave_info['dF_window_ueV'] > 1e-6 else float('nan'))
                    _noise_flag = ('≈ ±Q branches degenerate (<10% of window depth): Z2-symmetric profile, the sign of Q* is spontaneous (set by the seed); only Re(Δ_es Δ_d*) ≠ 0 lifts it' if np.isfinite(_noise_ratio) and _noise_ratio < 0.1
                                else '✓ ±Q branches split (> window depth): linear γ·Q·Re(Δ_es Δ_d*) coupling, or a Δ/Quad67/cache asymmetry' if np.isfinite(_noise_ratio) and _noise_ratio > 1.0
                                else '~ mixed')
                    _scf_log("Q-SLAVE",
                        f"  Q_in={Q:+.5f} → Q_out={_Q_out_raw:+.5f} → Q_next={Q_mixed:+.5f} Å  win=±{0.5 * (_qslave_info['hi_w'] - _qslave_info['lo_w']):.4f}  ΔF_win={_qslave_info['dF_window_ueV']:.1f}  μeV"
                        f"  ({'edge' if _qslave_info['edge'] else 'interior min'})  F(−Q)−F(+Q)={_mir_txt}  |mirror|/window-depth={_noise_ratio:.2f}  {_noise_flag}  Δ non-attractive={_null_frac:.1e}"
                        + (f"  [Q HELD ({_q_hold_run}/{_Q_HOLD_MAX_ITER}): {_q_hold_why}; the raw Q_out is not applied]" if _q_hold else "")
                        + (f"  [Q hold DROPPED after {_Q_HOLD_MAX_ITER} consecutive held iterations (_Q_HOLD_MAX_ITER): {_q_hold_why} — Q follows the profile of an UNRELAXED Δ]" if (_q_hold_raw and not _q_hold) else ""))
            else:
                Q_out   = 0.0
                Q_mixed = 0.0

            # Anderson acceleration acts on every band/harmonic amplitude; work with magnitudes and restore the physical complex phases after the least-squares step.
            _mag_in = np.abs(_Delta_vec) / max(self.p.t0, 1e-12)
            _mag_out = np.abs(Delta_vec_mixed) / max(self.p.t0, 1e-12)
            scf_x_hist.append(_mag_in.copy())
            scf_f_hist.append(_mag_out.copy())
            _mag_new = self._anderson_mix(scf_x_hist, scf_f_hist, m=5, alpha=_alpha)
            _phase_new = np.divide(Delta_vec_mixed, np.abs(Delta_vec_mixed),
                                   out=np.ones(_N_DELTA, dtype=complex),
                                   where=np.abs(Delta_vec_mixed) > _MATH_EPS)
            Delta_vec_mixed = np.clip(_mag_new * self.p.t0, 0.0, 1.0) * _phase_new

            # Run history: total |Δ| across ALL _N_DELTA channels (monitors the limit cycle).
            _delta_run_hist.append(float(np.sum(np.abs(Delta_vec_mixed))))
            _q_run_hist.append(Q_mixed)

            # V_s/V_d/K are irrelevant here: the elastic and condensation terms have zero M-derivatives.
            grad_M, Hess_M = self.compute_dF_dM_and_hessian(target_doping, M, Q, _Delta_vec, _Quad67, mu, g_t, g_J, _V_JT_corr, Q_Eg2, _vertex_cache)
            
            # adaptive LM floor from the softest Hessian eigenvalue
            _eig_M = np.linalg.eigvalsh(0.5 * (Hess_M + Hess_M.T))
            _lam_min_M = float(_eig_M[0])
            _transverse_mass_pipi = float(_rpa_pipi.get('transverse_mass', float('nan')))
            _transverse_unstable_pipi = bool(np.isfinite(_transverse_mass_pipi) and _transverse_mass_pipi < _HESS_NEG_TOL)
            _afm_unstable_sc = bool(_lam_min_M < _HESS_NEG_TOL or _transverse_unstable_pipi)
            _det_afm_control = -max(abs(_det_afm_sc), 1e-4) if _afm_unstable_sc else max(abs(_det_afm_sc), 1e-4)
            _near_crit_mu_M = _MU_LM / (1.0 + float(np.sum(np.abs(Delta_vec_mixed))) / (2 * self.p.t0))
            _mu_LM_eff = _lm_damping(_lam_min_M, _MU_LM, _t_eff, near_critical_mu=_near_crit_mu_M)
            
            # 1. J_eff threshold (against Anderson overshoot)
            _j_eff_floor = max(abs(_J_eff), _M_J_EFF_FLOOR_FRAC * _t_eff, 1e-4)

            # 2. Trust-region upper bound: J/t stiffness cut + curvature-based penalty near QCP
            _cap_stiff = _TR_M_STEP_MAX / max(1.0, abs(_J_eff) / (2.0 * max(_t_eff, 1e-6)))
            _cap_curv = 0.5 + 0.5 * (max(_lam_min_M, 0.0) / max(_lam_min_M + _mu_LM_eff, 1e-6))
            _step_upper = float(np.clip(_cap_stiff * _cap_curv, _TR_M_STEP_MIN_FLOOR, _TR_M_STEP_MAX))

            # 3. Enforcing a dynamic step limit between the lower and upper trust-region boundaries (per channel)
            _step_floor = np.maximum(_M_STEP_FLOOR_REL * np.abs(M), _M_STEP_FLOOR_ABS)
            _step_limit = np.clip(max(self.kT, 0.05 * _t_eff) / _j_eff_floor, _step_floor, _step_upper)

            # 4. M update and hybrid mixing (linear BdG fixed point + Newton trajectory), per channel
            M_newton = np.clip(M + np.clip(_lm_newton_step(Hess_M, grad_M, _mu_LM_eff), -_step_limit, _step_limit), -1.0, 1.0)
            M_bdg = _vbdg.compute_channel_staggered_magnetizations(Q, _Delta_vec, mu, _bdg_ev_sc, _bdg_ec_sc)
            if float(np.dot(M, M_bdg)) < 0.0:
                M_bdg = -M_bdg
            # M is determined solely by the total-free-energy Newton step; the BdG fixed point only stabilises early iterations and vanishes at convergence. The residual defect is reported, not mixed in.
            _r_newton = float(np.max(np.abs(M_newton - M)))
            _beta_M = 1.0 - (1.0 - _ALPHA_HF) * min(1.0, _r_newton / max(20.0 * self.p.tol, 1e-3))
            _M_bdg_defect = float(np.max(np.abs(M_bdg - M)))
            M_mixed = self._blend_update_candidates(M, M_newton, M_bdg, alpha=_alpha, beta=_beta_M)

            if len(scf_x_hist) > 1 and (Q * Q_mixed < 0):
                # A genuine Q sign change (rare now: the Q window is local).  The Anderson history and the V_irrep EMA refer to the other branch → reset them.
                scf_x_hist.clear()
                scf_f_hist.clear()
                _solve_state.V_irrep_ema = None   # EMA from old topology is invalid after Q sign flip
                self._chi0_norm_cache = None # χ₀ eigenvectors keyed on Q → must rebuild
            
            # Convergence requires Newton stationarity, Q-profile, complex-gap, and Quad67 residuals; the BdG magnetisation mismatch is reported separately.
            _max_diff = max(
                _r_newton,
                float(abs(Q_out - Q)),
                float(np.max(np.abs(np.abs(Delta_out) - np.abs(_Delta_vec)))),
                float(self._relative_phase_change(_Delta_vec, Delta_out)),
                _quad67_residual,
            )

            if iteration >= 5 and iteration % 5 == 0:
                _diverging  = _max_diff > _max_diff_prev * _SCF_DIVERGE_RATIO
                _stagnating = _max_diff > _max_diff_prev * _SCF_STAGNATE_RATIO and not _diverging

                # Unified α_eff = α₀ / (1 + 0.5·Λ): Λ_inst measures pairing instability, the 0.5 prefactor suppresses overdamping
                _alpha_base = float(np.clip(
                    _MIXING / (1.0 + 0.5 * _lambda_lin_max),
                    _MIXING / 6.0,
                    _MIXING,
                ))

                # --- Limit cycle / first-order dynamics detection ---
                _dyn = self._classify_scf_dynamics(_delta_run_hist)
                _dyn_Q = self._classify_scf_dynamics(list(np.abs(_q_run_hist)))
                if _dyn['in_cycle']:
                    _scf_dynamics_regime = _dyn['regime']
                    _alpha = max(_alpha_base * _CYCLE_DAMP_FAC, _MIXING / 16.0)
                    if len(scf_x_hist) > 4:
                        scf_x_hist.clear()
                        scf_f_hist.clear()
                    _stagnation_count   = 0
                    _alpha_freeze_count = 0
                    if verbose:
                        _scf_log("LIMIT-CYCLE",
                            f"⚠ SCF dynamics [{_dyn['regime']}] iter={iteration} rel_std={_dyn['rel_std']:.3f}  jump_ratio={_dyn['jump_ratio']:.2f}"
                            f"  → α damped to {_alpha:.5f} {'  [first-order basin: SCF may not converge to single point]' if _dyn['regime'] in ('first_order_jump', 'hysteretic') else ''}")
            
                elif _dyn_Q['in_cycle']:
                    _scf_dynamics_regime = f"Q-{_dyn_Q['regime']}"
                    _alpha = max(_alpha_base * _CYCLE_DAMP_FAC, _MIXING / 16.0)
                    if verbose:
                        _scf_log("LIMIT-CYCLE",
                            f"⚠ Q dynamics [{_dyn_Q['regime']}] iter={iteration} "
                            f"rel_std={_dyn_Q['rel_std']:.3f} jump_ratio={_dyn_Q['jump_ratio']:.2f} → α damped to {_alpha:.5f}")

                # --- Diverging ---
                elif _diverging:
                    _alpha = max(_alpha_base * 0.5, _MIXING / 8.0)
                    scf_x_hist.clear()
                    scf_f_hist.clear()
                    _stagnation_count   = 0
                    _alpha_freeze_count = 0

                # --- Stagnating ---
                elif _stagnating:
                    _stagnation_count   += 1
                    _alpha_freeze_count += 1
                    if _stagnation_count >= 2:
                        scf_x_hist.clear()
                        scf_f_hist.clear()
                        _stagnation_count = 0
                    # Subcritical plateau: boost α slightly if pairing is weak.
                    _alpha = min(_alpha_base * 1.2, _MIXING) if _lambda_lin_max < 0.3 else _alpha_base

                # --- Converging ---
                else:
                    _stagnation_count   = 0
                    _alpha_freeze_count = max(_alpha_freeze_count - 1, 0)
                    if float(np.sum(np.abs(Delta_vec_mixed)) / self.p.Delta_CF) * max(abs(_Quad67)) > _JT_ACT_THR:
                        if abs(Q) < 1e-4:
                            _alpha = _alpha_base * _SCF_ALPHA_DECAY
                        else:
                            _alpha = min(_alpha_base * _SCF_ALPHA_CONVG_BOOST, _MIXING * _SCF_ALPHA_CONVG_CAP)
                    else:
                        _alpha = _alpha_base
                    # Q injected this iteration (genuine displacement) → be more conservative
                    if abs(Q_mixed - Q) > _Q_THR_REL:
                        _alpha = min(_alpha, _MIXING * _SCF_ALPHA_QMOVE_CAP)

                # --- Alpha freeze recovery ---
                if _alpha_freeze_count >= _SCF_FREEZE_THR and _alpha < _MIXING * _SCF_ALPHA_FREEZE_LO:
                    _alpha = min(_alpha * _SCF_ALPHA_RECOVER, _MIXING * _SCF_ALPHA_FREEZE_HI)
                    _alpha_freeze_count = 0
                    if verbose:
                        _scf_log("SCF", f"↺ α-recovery after freeze → {_alpha:.5f}")
            _max_diff_prev = _max_diff
            
            if _afm_unstable_sc:
                _ansatz_unstable_ever = True   # physical instability: collinear AFM+SC ansatz broke down
                # Near/past the RPA stability boundary: exponential α penalty ∝ det/Stoner excess; Λ_inst boosted to keep Anderson conservative.
                _inst_depth = max(-_det_afm_sc, _stoner_sc - _RPA_STONER_LIMIT, max(0.0, -_lam_min_M) / max(float(np.max(np.abs(_eig_M))), 1e-6), 0.0)
                _det_penalty = float(np.clip(_inst_depth / max(_RPA_DET_WARN, 1e-6), 0.0, 5.0))
                _alpha = float(np.clip(_alpha * math.exp(-_RPA_QCP_PENALTY * _det_penalty), _MIXING / 16.0, _alpha))
                _lambda_lin_max = float(np.clip(_lambda_lin_max + 1.5 * _det_penalty, 0.0, 10.0))
                # Count iterations where det-penalty pins alpha at floor → enables recovery
                if _alpha <= _MIXING / 16.0 * 1.1:
                    _alpha_freeze_count += 1
            # Near QCP: belt-and-suspenders α cap
            elif (abs(_det_afm_sc) < _RPA_DET_WARN or _stoner_sc >= _RPA_STONER_WARN) or (_vertex_cache is not None and float(np.max(
                    np.abs(np.diagonal(_vertex_cache['V_irrep_branch'], axis1=1, axis2=2)[:,
                            [i for i, h in enumerate(_PAIR_BRANCH_HARMONIC)
                             if _PSI_D4H[_IRREP_NAMES[h]] == 'B1g']]))) > _V_CUT):
                _alpha = min(_alpha, _MIXING / (1.0 + _lambda_lin_max))
            else:
                # Safe zone (det > 0): fast exponential forgetting of past instability
                if _lambda_lin_max > 1.0:
                    _lambda_lin_max = float(np.clip((1-_EMA_NEW_WEIGHT) * _lambda_lin_max, 0.0, 10.0))

            # Store current det_afm so next iteration's sign-flip check can compare the cached value with the live value.
            if _vertex_cache is not None:
                _vertex_cache['det_afm_current'] = _det_afm_control

            if verbose:
                _scf_log("SCF-PROG",
                    f"{iteration+1:3d}/{max_iter}"
                    f"  conv={_max_diff:.1e}  M={np.array2string(M, precision=3)}"
                    f"  Q={Q:+.4f} Å  mu={mu:.5f}  J_eff={_J_eff:.4f} eV"
                    f"  g_Delta_ad={g_Delta_ad:.4f}  g_Delta_bd={g_Delta_bd:.4f}"
                    f"  F_can={_F_can:.4f} eV  Γ_τ={_Gamma_tau*1000:.2f} meV"
                    f"  α={_alpha:.4f}  {(_time.time() - _iter_t0):3.0f}s/it")
                _scf_log("SCF-STAB",
                    f"  Q_fluct={F_cluster['Q_fluct']:.3f}  F_cluster={F_cluster['F_per_site']:.4f} eV  K_cluster={F_cluster['Delta_K_cluster']:+.4f}"
                    f"  |Δ|₂={float(np.linalg.norm(np.abs(_Delta_vec))):.4e}"
                    f"  Δ: {_fmt_amplitude_line(_Delta_vec, _PAIR_BASIS_NAMES, top_n=4)}")
                _scf_log("SCF-TRW",
                    f"  Quad67_a: {_fmt_amplitude_line(_Quad67[_IDX_7A_ARR], _IRREP_NAMES, top_n=4)}"
                    f"  Quad67_b: {_fmt_amplitude_line(_Quad67[_IDX_7B_ARR], _IRREP_NAMES, top_n=4)}")

                _f12 = 1.0 - 2.0 * _fermi_function(_bdg_ev_sc, self.kT)
                _uA, _uB, _vA, _vB = _get_nambu_spinors(_bdg_ec_sc)
                _pair66 = np.sum((_uA[:, 0, :] * np.conj(_vA[:, 1, :]) - _uA[:, 1, :] * np.conj(_vA[:, 0, :])
                                + _uB[:, 0, :] * np.conj(_vB[:, 1, :]) - _uB[:, 1, :] * np.conj(_vB[:, 0, :])) * _f12, axis=1)
                _pair7a7a = np.sum((_uA[:, 2, :] * np.conj(_vA[:, 3, :]) - _uA[:, 3, :] * np.conj(_vA[:, 2, :])
                                + _uB[:, 2, :] * np.conj(_vB[:, 3, :]) - _uB[:, 3, :] * np.conj(_vB[:, 2, :])) * _f12, axis=1)
                _intra6  = g_Delta_s * abs(np.dot(self.k_weights, _pair66))   / 4.0
                _intra7a = g_Delta_s * abs(np.dot(self.k_weights, _pair7a7a)) / 4.0

                _H0_diag = _vbdg._build_H_stack(self.k_points, M, Q, np.zeros(_N_DELTA, dtype=complex), _Quad67, mu, g_t, g_J, out=_vbdg._H_stack)
                _band_frames_diag = _normal_band_frames_from_bdg(_H0_diag)
                _src_parts = _compute_pair_correlator(
                    self.k_weights, self.Phi_irrep_k, _bdg_ev_sc, _bdg_ec_sc,
                    self.kT, _Delta_vec, g_Delta_s, g_Delta_ad, g_Delta_bd,
                    self.p.pair7b_basis, _band_frames_diag, g_t=g_t,
                    return_parts=True)
                _intra_n = float(np.linalg.norm(_src_parts['intraband']))
                _inter_n = float(np.linalg.norm(_src_parts['interband']))
                _total_n = float(np.linalg.norm(_src_parts['total']))
                _frac_inter = _inter_n / max(_total_n, _MATH_EPS)
                _scf_log("SCF-INTERBAND",
                    f"  variational anomalous source: intraband={_intra_n:.3e}  "
                    f"interband={_inter_n:.3e}  total={_total_n:.3e}  "
                    f"interband/total={_frac_inter:.1%} (both pieces feed the same gap update)")

                if _vertex_cache is not None:
                    _scf_log("SCF-RPA",
                        f"  Stoner: FM={_rpa_q0_sc['stoner']:+.3f}  SDW={_stoner_sc:+.3f}  V_JT_corr*χQQ(q): (0,0)={_V_JT_corr*_vertex_cache['chi_QQ_q0']:.4f}  (π,π)={_V_JT_corr*_vertex_cache['chi_QQ_afm']:.4f}"
                        f"  χSQ_sc(q=π,π)={_chi_SQ_sc_pipi:.4f}  χSQ_sc(q=0)={_chi_SQ_sc_q0:.4f}"
                        f"  V_diag: {_fmt_amplitude_line(np.real(_vertex_cache['V_irrep_branch'][int(_vertex_cache['leading_branch'])].diagonal()), _PAIR_BASIS_NAMES[0:_N_BRANCH_IRREP], top_n=4, signed=True)}  lead={_vertex_cache.get('leading_sector')}")

            mu_new, n_kspace_new = self._find_mu_for_density(target_doping, M_mixed, Q_mixed, Delta_vec_mixed, _Quad67, mu, g_t, g_J)

            history['M'].append(M_mixed.copy())
            history['Q'].append(abs(Q_mixed))
            history['Delta_total'].append(float(np.sum(np.abs(Delta_vec_mixed))))
            history['n_kspace'].append(n_kspace_new)
            history['F_cluster'].append(F_cluster['F_per_site'])
            history['mu'].append(mu_new)
            history['mixing'].append(_alpha)

            M, Q, mu, n_kspace = M_mixed, Q_mixed, mu_new, n_kspace_new

            # ── Q-oscillation guard (signed Q iterates) ──
            _qdyn = self._classify_q_dynamics(_q_run_hist)
            if _qdyn['in_cycle']:
                _alpha_Q       = max(_alpha_Q * 0.5, _ALPHA_Q_MIN)
                _q_trust_scale = max(_q_trust_scale * 0.5, _Q_TRUST_MIN_SCALE)
                _alpha         = max(min(_alpha, _MIXING / (1.0 + 0.5 * _lambda_lin_max)) * _CYCLE_DAMP_FAC, _MIXING / 16.0)
                _q_calm = 0
                _q_run_hist[:] = _q_run_hist[-1:]          # a fresh window is needed before the next reaction
                if verbose:
                    _scf_log("Q-CYCLE", f"⚠ Q oscillates (zigzag={_qdyn['zigzag']:.2f}, max|ΔQ|={_qdyn['amp']:.4f} Å)  → α_Q={_alpha_Q:.3f}  Q-window scale={_q_trust_scale:.2f}  α={_alpha:.5f}")
            else:
                _q_calm += 1
                if _q_calm >= _Q_CYCLE_WINDOW and (_alpha_Q < _ALPHA_Q or _q_trust_scale < 1.0):
                    _alpha_Q       = min(_ALPHA_Q, _alpha_Q * 1.25)
                    _q_trust_scale = min(1.0, _q_trust_scale * 1.25)
            _Delta_vec = Delta_vec_mixed.copy()
            _bdg_ev_sc, _bdg_ec_sc = np.linalg.eigh(
                _vbdg._build_H_stack(self.k_points, M, Q, _Delta_vec, _Quad67, mu, g_t, g_J, out=_vbdg._H_stack)
                )
            
            # Saddle-escape: |Δ|≈0 + negative Hessian eigenvalue → kick along λ_min eigenvector.
            Delta_total = float(np.sum(np.abs(_Delta_vec)))
            if Delta_total < 5.0 * self.p.tol and iteration > 3 and iteration % 8 == 0:
                _hk = self.compute_hessian(target_doping, M, Q, _Delta_vec, _Quad67, mu, g_t, g_J, _V_JT_corr, Q_Eg2, _vertex_cache)
                
                lambda_min = _hk['lambda_min']
                if np.isfinite(lambda_min) and lambda_min < 0:
                    _kick_damp = 1.0 / (1.0 + _lambda_lin_max)   # Kick magnitude Λ-damped: 1/(1+Λ)
                    _curvature = min(abs(lambda_min), 1.0)
                    _kick_mag  = _KICK_BASE_FRACTION * _kick_damp * _curvature
                    step = self._project_kick_from_hessian(_hk, _kick_mag)

                    # Gentle pull toward the Γ6-only Stoner estimate: detect overshoot via M[0], then shrink all moments uniformly to preserve their relative weights.
                    _M_phys_est = self.refine_M_state(target_doping, *self._default_state(target_doping), verbose=False)[0][0]
                    _m_was_pulled = False
                    if _hk['mode'] in ('pure-SC', 'SC-triggered-JT') and abs(M[0]) > 2.0 * abs(_M_phys_est):
                        _pull_frac = _MODE_PULL_FRAC * _kick_damp
                        _shrink = 1.0 - _pull_frac * (1.0 - abs(_M_phys_est) / max(abs(M[0]), 1e-12))
                        _M_kick_component = M * _shrink
                        _m_was_pulled = True
                    else:
                        _M_kick_component = np.clip(M + step[:_N_MOM], -1.0, 1.0)
                    
                    # Apply the kick only if the Δ component of the soft mode is significant
                    if _hk['frac_D'] > _KICK_MIN_DELTA_FRAC:
                        # Δ: signed kick along eigenvector component, preserving the full per-channel ratio (Delta_frac, now _N_DELTA components).
                        _D_kick_signed = max(0.0, Delta_total + step[_I_D])
                        _phase_old = np.divide(_Delta_vec, np.abs(_Delta_vec), out=np.ones(_N_DELTA, dtype=complex), where=np.abs(_Delta_vec) > _MATH_EPS)                        
                        M = _M_kick_component
                        Q = float(np.clip(Q + step[_I_Q], -_Q_CAP, _Q_CAP))
                        _Delta_vec = np.clip(_D_kick_signed * _hk['Delta_frac'], 0.0, 0.3) * _phase_old
                        scf_x_hist.clear()
                        scf_f_hist.clear()
                        _vertex_cache = None
                        # Mark the EMA as stale so the vertex loop uses a higher blend weight for the first post-kick iteration
                        _solve_state._ema_kick_pending = True
                        if verbose:
                            _scf_log("SADDLE-ESC",
                                f"⚡kick iter={iteration}  mode={_hk['mode']}  λ_min={lambda_min:+.4f} "
                                f"  damp={_kick_damp:.3f}  → M={np.array2string(M, precision=3)} Q={Q:+.4f} |Δ|={_D_kick_signed:.4f}  {' [M-pulled]' if _m_was_pulled else ''}")

            # Post-kick convergence re-evaluation
            _M_post  = abs(M) - abs(M_mixed)
            _Q_post  = abs(Q) - abs(Q_mixed)
            _Deltas_post = np.abs(_Delta_vec) - np.abs(Delta_vec_mixed)
            _kick_fired = (np.sum(np.abs(_M_post)) + abs(_Q_post) + np.sum(np.abs(_Deltas_post))) > 1e-10
            gc.collect()

            if (not _kick_fired
                    and not iteration < _MIN_ITER
                    and not _afm_unstable_sc
                    and not (_q_hold and not force_Q_zero)          # a held Q step has no residual: never declare convergence while Q is frozen
                    and _max_diff < self.p.tol
                    and (_EMA_CONV_TOL <= 0.0 or _solve_state.ema_gap <= _EMA_CONV_TOL)      # the EMA-smoothed vertex diagonal has relaxed onto the raw one
                    and abs(n_kspace - (1 - target_doping)) < self.p.tol * 10):
                converged = True
                break

        if verbose and _stoner_sc >= _RPA_STONER_WARN:
            _scf_log("SCF-RES", f"⚠ Near the RPA Stoner limit at (π,π): Moriya-damped factor={_stoner_sc:.5f}.")

        if not converged and verbose:
            _scf_log("SCF-RES",
                f"⚠ no conv after {_MAX_ITER} iters,  max_diff={_max_diff:.2e}"
                f"  dens_err={abs(n_kspace-(1-target_doping)):.2e}"
                f"  M={np.array2string(M, precision=4)}  Q={Q:+.4f}  |Δ|_{_PAIR_BRANCH_NAMES[0]}(s+d)={float(np.linalg.norm(_delta_branch_norms(_Delta_vec)[0, [_IR_S, _IR_D]])):.4f}  |Δ|(total)={float(np.linalg.norm(_Delta_vec)):.4f}"
                f"  dyn={_scf_dynamics_regime}"
                f"{'  [ansatz unstable]' if _ansatz_unstable_ever else ''}")

        # Post-loop diagnostic: λ_max and Rayleigh JT projection and store converged gap and distortion
        if _vertex_cache is None:
            _vertex_cache = self.compute_pairing_kernel_and_build_cache(target_doping, M, Q, _Quad67, mu, g_t, g_J, _Gamma_tau, _V_JT_corr, _V_cap, det_afm_sc=_det_afm_sc)
        _vertex_cache = self.scf_gap_diagnostics(_Delta_vec, g_Delta_s, g_Delta_ad, g_Delta_bd, g_t, self._get_chi0_norm_cache(M, Q, _Quad67, mu, g_t, g_J, _vbdg), _vertex_cache)

        if verbose and isinstance(_vertex_cache, dict) and float(np.sum(np.abs(_Delta_vec))) > _QQ_DELTA_THRESH:      
            _ec = _econd_consistency(_Delta_vec, g_t, g_Delta_s, g_Delta_ad, g_Delta_bd, _V_JT_corr, _vertex_cache)
            _ema_ok = _EMA_CONV_TOL <= 0.0 or _solve_state.ema_gap < _EMA_CONV_TOL
            _scf_log("E_COND-CHECK", f"  E_cond(reg)={_ec['E_reg']*1e3:+.4f} meV  E_cond(exact HS)={_ec['E_exact']*1e3:+.4f} meV  weight of Δ on repulsive modes={_ec['w_rep']:.2e}spurious/physical gradient={_ec['grad_ratio']:.2e}  EMA lag of V_diag={_solve_state.ema_gap:.2e}  → {'✓ fixed point is stationary in F_can' if _ec['w_rep'] < 1e-3 and _ema_ok else '⚠ F_can and the gap equation disagree here'}")

        _Dsummary = _delta_branch_norms(_Delta_vec)
        _Delta_s_mag = float(np.sqrt(np.sum(_Dsummary[:, _IR_S]**2)))
        _Delta_d_mag = float(np.sqrt(np.sum(_Dsummary[:, _IR_D]**2)))
        _Delta_irrep_scf_mag = np.sqrt(np.sum(_Dsummary**2, axis=0))

        _dlam_dQ_fs = float('nan')     # only meaningful once converged with a non-negligible gap
        _hot_spot_frac = 0.0

        # ── FS-resolved ∂λ/∂Q and gap-channel decomposition (SC state only) ──────
        if converged and (_Delta_s_mag + _Delta_d_mag) > _QQ_DELTA_THRESH:
            # Adaptive finite-difference step: 5 % of |Q| protects against noise at larger distortions.
            _dQ_step = max(_DQ_FS_VERTEX, _DQ_FS_VERTEX_FRAC * abs(Q))
            lmax_p, V_diag_p, sec_p = self._vertex_matrix_at_Q(target_doping, M, Q + _dQ_step, _Quad67, mu, g_t, g_J, _Gamma_tau, _V_JT_corr, _V_cap)
            lmax_m, V_diag_m, sec_m = self._vertex_matrix_at_Q(target_doping, M, Q - _dQ_step, _Quad67, mu, g_t, g_J, _Gamma_tau, _V_JT_corr, _V_cap)
            _dlam_dQ_fs = (lmax_p - lmax_m) / (2.0 * _dQ_step)
            _dsec_dQ = (sec_p - sec_m) / (2.0 * _dQ_step)                  # same two kernel builds, now resolved per G-sector
            if verbose:
                _scf_log("SCF-RES", "  ∂λ_σ/∂Q per (p,mx,my) pair sector (Å⁻¹): " + "  ".join(f"{_pair_sector_label(_k)}:{float(_v):+.3f}" for _k, _v in zip(_PAIR_SECTORS, _dsec_dQ)))
            if len(V_diag_p) == len(V_diag_m):
                _dV_dQ_diag = (V_diag_p - V_diag_m) / (2.0 * _dQ_step)
                _hot_spot_frac = float(np.mean(_dV_dQ_diag > 0)) if len(_dV_dQ_diag) > 0 else 0.0
            else:
                # FS point count differs at Q±dQ_step (likely a pocket appearing/merging near pinned Q≈0). Keep _hot_spot_frac = 0.0 rather than aborting over this post-hoc diagnostic.
                _scf_log("SCF-RES", f"⚠ hot-spot diagnostic skipped: FS point count differs at Q±dQ ({len(V_diag_p)} vs {len(V_diag_m)})")

            # Channel-resolved pairing strength from the full N_IRREP x N_IRREP kernel projection — handles arbitrary irrep mixing exactly via the off-diagonal entries of V_irrep, unlike a single-eigenvector scalar split.
            _lambda_by_d4h_vc = _vertex_cache['lambda_by_d4h']

            # Dominant symmetry channel.  The cached band-qualified label is retained for compatibility; comparisons and D4h lookups use the explicit harmonic label.
            _sym_scf = _IRREP_NAMES[int(np.argmax(_Delta_irrep_scf_mag))]
            _sym_lin_label = _vertex_cache['sym_lin']
            _sym_lin = _vertex_cache.get('sym_lin_harmonic', str(_sym_lin_label).split(':', 1)[-1])
            _sym_mismatch = _sym_scf != _sym_lin

            left, right = _PSI_D4H[_sym_scf], _PSI_D4H[_sym_lin]
            _sym_relation = (f'different irreps ({left} vs {right})' if not (left == right) else f'same harmonic ({left})' if _sym_scf == _sym_lin else 'Eu x/y partner' if left == 'Eu' and _EU_PARTNER_PAIRS.get(_sym_scf) == _sym_lin else f'same irrep ({left})')

            if _vertex_cache['frac_seed'] is not None:
                gap_symmetry = f'{_PSI_D4H[_sym_lin]} ({_sym_lin}-wave)'
            if _sym_mismatch:
                gap_symmetry = (gap_symmetry.split(' [')[0] + f' [lin={_sym_lin_label}, SCF={_sym_scf}: nonlinear quench; {_sym_relation}]')
            else:
                gap_symmetry += f' [lin={_sym_lin_label}, SCF={_sym_scf}: consistent; {_sym_relation}]'

            if verbose:
                _neg_note = ('  [⚠ λ<0: FS-avg repulsive — instability requires nodal sign change]'
                            if _vertex_cache['lambda_lin_max'] < 0 else '')
                _scf_log("SCF-RES",
                    f"  ∂λ/∂Q(FS)={_dlam_dQ_fs:+.4f} eV⁻¹"
                    f"  {'✓ SC condensate enhances pairing at hot spots' if np.isfinite(_dlam_dQ_fs) and _dlam_dQ_fs > 0 else '⚠ SC-JT FS coupling absent'}"
                    f"  hot_spot_frac={_hot_spot_frac:.2f}  {'[concentrated]' if _hot_spot_frac > 0.6 else '[diffuse]' if _hot_spot_frac > 0.3 else '[anti-nodal suppressed]'}")
                _scf_log("SCF-RES",
                    f"  λ_lin_max={_vertex_cache['lambda_lin_max']:.3f}"
                    f"  λ_D4h={{{', '.join(f'{key}:{_lambda_by_d4h_vc[key]:.4f}' for key in ('A1g', 'A2g', 'B1g', 'B2g', 'Eu'))}}}   [{gap_symmetry}]{_neg_note}"
                    f"  |Δ_7a|({','.join(_IRREP_NAMES)})={np.array2string(_Delta_irrep_scf_mag * 1000, precision=3)}meV"
                    f"  unresolved_weight={float(_vertex_cache['unresolved_weight']) * 100:.1f}%"
                    f"  {'[NL SYMMETRY MIXING]' if (_sym_mismatch and _Delta_s_mag > 1e-5 and _Delta_d_mag > 1e-5) else ''}")

        # ── Incommensurate nesting scan ──
        # Normal-state (Δ = 0) Lindhard kernel over the BdG eigenstates at the converged (M, Q, μ); only χ_SS is evaluated since χ_SQ = 0 in the normal state (Shubnikov argument: the odd-in-k integrand cancels over the MBZ).
        # The BdG H is commensurate (q_AFM = (π,π)); incommensurate nesting (δq > 0) is detected via the Lindhard sum at shifted momenta q = (π, π−δq), keeping Δ = 0 in the BdG.
        _ic_dq_max  = 0.0
        _ic_chi_max = 0.0
        _ic_chi_0   = 0.0
        if converged:
            _ic_dq_max, _ic_chi_max, _ic_chi_0 = self._scan_incommensurate_nesting(M, Q, _Quad67, mu, g_t, g_J)
            _ic_flag = 0.05 * np.pi < _ic_dq_max < 0.10 * np.pi
            _scf_log("SCF-RES", f"Incommensurate scan: dq*={_ic_dq_max/np.pi:.3f}π  χ(0)={_ic_chi_0:.4f}  χ(max)={_ic_chi_max:.4f}  {'⚠ incommensurate' if _ic_flag else '✓ commensurate'}")

        # ── SCF convergence summary ──────────────────────────────────────────────
        if verbose and converged:
            _scf_log("SCF-RES",
                f"  dyn={_scf_dynamics_regime}{'  ⚠ ANSATZ UNSTABLE' if _ansatz_unstable_ever else ''}"
                f"  χ_SQ^SC(π,π)={_chi_SQ_sc_pipi:+.5f} eV⁻¹  χ_SQ/χ_SS={_chi_SQ_sc_pipi / _chi_SS_sc_pipi if abs(_chi_SS_sc_pipi) > 1e-12 else float('nan'):+.4f}"
                f"  [{'strong' if abs(_chi_SQ_sc_pipi) > 0.10 else 'moderate' if abs(_chi_SQ_sc_pipi) > 0.02 else 'weak'}]")

        if verbose and converged:
            _scf_log("SCF-RES", f"  M fixed point = stationarity of F_tot (Newton step); BdG-closure defect max|M_bdg − M| = {_M_bdg_defect:.2e}")
        
        # ── Post-SCF Mott filter ──────────────────────────────────────────────
        # g_t<0.10 (δ<0.053): incoherent ZRS band; ξ/a<1.0: BEC limit, Cooper pairs not lattice-coherent.
        _mott_suspect = (g_t < _G_T_COHERENCE_MIN) or (_vertex_cache['xi_nodal'] < 1.0)
        if _mott_suspect:
            _Delta_vec = np.zeros(_N_DELTA, dtype=complex)
            converged = False
            if verbose:
                _reason = 'g_t<min (Mott)' if g_t < _G_T_COHERENCE_MIN else f"ξ/a={_vertex_cache['xi_nodal']:.2f}<1 (BEC)"
                _scf_log("SCF-RES", f"⚠ MOTT-SUSPECT [{_reason}]  g_t={g_t:.3f}  ξ/a={_vertex_cache['xi_nodal']:.2f}  — gap suppressed")
        
        _dFc_ref = self._dFc_reference(target_doping, mu, g_t, g_J)
        _dFc_sc  = self._dF_cluster(M, Q, _Delta_vec, _Quad67, mu, g_t, g_J)[0]
        
        # ── Post-convergence Eg,2 PHONON STABILITY diagnostic
        _chi_Eg2Eg2_final = float(self._chi_QQ_matrix_elements(M, Q, _Delta_vec, _Quad67, mu, g_t, g_J, Q_Eg2, return_matrix=True)[1, 1])
        _G44_final        = 1.0 - _chi_Eg2Eg2_final * self.p.g_Eg2**2 / self.p.K_lattice_Eg2
        _eg2_exp_final    = self.Eg2_expectation((_bdg_ev_sc, _bdg_ec_sc))
        if verbose:
            _scf_log("SCF-EG2",
                f"δ={target_doping:.4f}  Q_Eg2(fixed)={Q_Eg2:+.4f}  <Eg2>={_eg2_exp_final:+.3e}  "
                f"χ_Eg2,Eg2={_chi_Eg2Eg2_final:+.4f}  G44={_G44_final:+.4f} [{'stable' if _G44_final > 0 else 'SOFT Eg2 PHONON'}]")
        
        _final_grad_M, _final_Hess_M = self.compute_dF_dM_and_hessian(target_doping, M, Q, _Delta_vec, _Quad67, mu, g_t, g_J, _V_JT_corr, Q_Eg2, _vertex_cache)
        _final_M_eigs = np.linalg.eigvalsh(0.5 * (_final_Hess_M + _final_Hess_M.T))
        _M_grad_max = float(np.max(np.abs(_final_grad_M)))
        _M_hessian_min = float(_final_M_eigs[0])
        _M_stationary = bool(_M_grad_max < max(5.0 * self.p.tol, _POLISH_GRAD_TOL))
        _M_longitudinal_stable = bool(_M_hessian_min >= _HESS_NEG_TOL)

        _transverse_stability = None
        if converged:
            _bdg_ev_final, _bdg_ec_final = np.linalg.eigh(_vbdg._build_H_stack(self.k_points, M, Q, _Delta_vec, _Quad67, mu, g_t, g_J, out=_vbdg._H_stack))
            _dHdQ_final = self._calc_dHdQ(M, Q, _Quad67, mu, g_t, g_J)
            _transverse_stability = self._transverse_stability_grid(M, Q, _Delta_vec, _Quad67, mu, g_t, g_J, _Gamma_tau, _V_JT_corr, (_bdg_ev_final, _bdg_ec_final), _dHdQ_final)
            if verbose:
                _scf_log("SCF-TRANSVERSE", f"min transverse RPA mass={_transverse_stability['mass_min']:+.4e} at q={np.array2string(_transverse_stability['q_min'], precision=3)}; max χ_perp={_transverse_stability['chi_perp_max']:.4e} at q={np.array2string(_transverse_stability['q_chi_max'], precision=3)} ({_transverse_stability['n_q']} q points)")

        _transverse_unstable = bool(_transverse_stability is not None and not _transverse_stability['stable'])
        _past_qcp = bool((not _M_longitudinal_stable) or _transverse_unstable)
        _converged_reported = bool(converged) and _M_stationary and not _past_qcp
        if verbose and not _M_stationary:
            _scf_log("SCF-RES", f"M is not stationary in F_phys: max|∇_M F|={_M_grad_max:.3e}; converged=False")
        if _past_qcp:
            _t_note = '' if _transverse_stability is None else f", transverse mass={_transverse_stability['mass_min']:+.3e}"
            _scf_log("SCF-RES", f"⚠ AFM-UNSTABLE: λmin(H_M)={_M_hessian_min:+.3e}{_t_note}; total F_phys / transverse stability rejects the collinear state (raw RPA Stoner={_stoner_sc:.4f}, det={_det_afm_sc:+.4g})")

        _kappa_ok = abs(Q) < self.p.kappa_Q_max
        if not _kappa_ok:
            _scf_log("JT-WARN", f"⚠ |Q| = {abs(Q):.4f} Å ≥ {self.p.kappa_Q_max:.2f} Å: beyond the κ(Q) ED grid (±{_KAPPA_Q_GRID_MAX} Å) the power-law extrapolation is verified only while the d1d1 reference space stays isolated — J(Q) and the JT energetics at this Q are not reliable")

        result = dict(_vertex_cache)
        result.update({
            'kappa_reliable': _kappa_ok,
            'past_qcp': _past_qcp,
            'stoner_final': float(_stoner_sc),
            'rpa_longitudinal_pole': bool((not _rpa_pipi.get('valid', True)) or _det_afm_sc < 0.0 or _stoner_sc >= _RPA_STONER_LIMIT),
            'M_gradient_max': _M_grad_max,
            'M_hessian_min': _M_hessian_min,
            'M_hessian_eigenvalues': _final_M_eigs,
            'M_stationary': _M_stationary,
            'M_longitudinal_stable': _M_longitudinal_stable,
            'M_polish': _M_polish_info,
            'M_bdg_defect': float(_M_bdg_defect),         # max|M_bdg − M| leftover at the fixed point (the BdG closure is not mixed in any more)
            'det_afm_final': _det_afm_sc,
            'transverse_stability': _transverse_stability,
            'scf_iteration_converged': bool(converged),   # raw tolerance-level convergence, before the QCP policy is applied to 'converged'
            'M': M,
            'Q': Q,
            'Eg2_expectation': _eg2_exp_final,            # sanity check: should be ~0 for real Delta_s,Delta_d
            'chi_Eg2Eg2': _chi_Eg2Eg2_final,
            'G44_Eg2_stable': bool(_G44_final > 0) if math.isfinite(_G44_final) else None,
            'Delta_s': _Delta_s_mag,
            'Delta_d': _Delta_d_mag,
            'Delta_vec': _Delta_vec,
            'Quad67': _Quad67,
            'V_JT_corr': _V_JT_corr,
            'mu': mu,
            'n_kspace': n_kspace,
            'F_bdg': _F_can + (_dFc_sc - _dFc_ref),
            'J_eff': _J_eff,
            'target_doping': target_doping,
            'afm_unstable': bool(not _M_longitudinal_stable or _transverse_unstable),
            'history': history,
            'converged': _converged_reported,
            'mott_suspect': _mott_suspect,
            'scf_dynamics_regime': _scf_dynamics_regime,   # 'converging'|'limit_cycle'|'first_order_jump'|'hysteretic'
            'ansatz_unstable': _ansatz_unstable_ever,      # True if the total M Hessian or transverse RPA mass was unstable during SCF
            'dlam_dQ_fs': _dlam_dQ_fs,
            'incommensurate_dq': _ic_dq_max,
            'incommensurate_chi_ratio': _ic_chi_max / max(_ic_chi_0, 1e-12) if _ic_chi_0 else float('nan'),
            'vertex_cache': _vertex_cache,
        })
        return result

    def _make_Q_profile(self, target_doping: float, M: np.ndarray, Delta_vec: np.ndarray, Quad67: np.ndarray, mu_guess: float, g_t: float, g_J: float, V_JT_corr: float, Q_Eg2: float = 0.0, vertex_cache: Optional[dict] = None) -> Tuple[Callable[[float], float], Callable[[float], float]]:
        """F_total(Q) = F_can(Q; μ(Q), V_JT_corr) + ΔF_cluster(Q) − ΔF_cluster(0); returns (F_total, force)."""
        vbdg = self._get_vbdg()
        mu_at = self._mu_cache(target_doping, M, Delta_vec, Quad67, mu_guess, g_t, g_J)
        dFc_cache: Dict[float, float] = {}
        econd_cache: Dict[float, float] = {}

        def dFc_at(Qv: float) -> float:
            k = round(float(Qv), 10)
            if k not in dFc_cache:
                dFc_cache[k] = self._dF_cluster(M, Qv, Delta_vec, Quad67, mu_at(Qv)[0], g_t, g_J)[0]
            return dFc_cache[k]

        # --- E_cond(Q) at frozen V_irrep (for the force derivative) ---
        def E_cond_at(Qv: float) -> float:
            k = round(float(Qv), 10)
            if k not in econd_cache:
                mu_v, _ = mu_at(Qv)
                g_Delta_s, g_Delta_ad, g_Delta_bd = self.estimate_gutzwiller_factors_occupation_based(target_doping, M, Qv, Quad67, mu_v, g_t, g_J)
                econd_cache[k] = _condensation_energy(Delta_vec, g_t, g_Delta_s, g_Delta_ad, g_Delta_bd, V_JT_corr, vertex_cache)
            return econd_cache[k]

        def F_total(Qv: float) -> float:
            F_bulk = self._canonical_free_energy(target_doping, M, Qv, Delta_vec, Quad67, mu_guess, g_t, g_J, V_JT_corr, Q_Eg2, vertex_cache, mu_n=mu_at(Qv))
            return F_bulk + dFc_at(Qv) - dFc_at(0.0)

        def force(Qv: float) -> float:
            mu_q, _ = mu_at(Qv)
            ev, ec = np.linalg.eigh(vbdg._build_H_stack(self.k_points, M, Qv, Delta_vec, Quad67, mu_q, g_t, g_J, out=vbdg._H_stack))
            dHdQ = self._calc_dHdQ(M, Qv, Quad67, mu_q, g_t, g_J)
            # Hellmann–Feynman:
            hf = float(np.sum(self.k_weights[:, None] * _fermi_function(ev, self.kT) * np.einsum('kin,kij,kjn->kn', ec.conj(), dHdQ, ec).real) / 4.0)

            # AFM Weiss-field force
            eps, _ = _q_fd_step(Qv)
            dJ_q_dQ = (self.p._exchange_J_q(Qv + eps, g_J, np.pi, np.pi) - self.p._exchange_J_q(Qv - eps, g_J, np.pi, np.pi)) / (2.0 * eps)
            ex = 0.5 * float(np.asarray(M, dtype=float) @ dJ_q_dQ @ np.asarray(M, dtype=float))
            # Condensation-energy force (V_irrep frozen → only μ(Q) and g_i(Q) vary)
            dE_cond_dQ = (E_cond_at(Qv + eps) - E_cond_at(Qv - eps)) / (2.0 * eps)
            # TRW double-counting force
            dE_TRW_dc_dQ = (self._trw_dc_energy(Qv + eps, g_J, Quad67) - self._trw_dc_energy(Qv - eps, g_J, Quad67)) / (2.0 * eps)

            # Cluster-correction force (h_c = 1e-3 Å: coarse on purpose — dFc is smooth on that scale)
            h_c = 1e-3
            dFc_dQ = (dFc_at(Qv + h_c) - dFc_at(Qv - h_c)) / (2.0 * h_c)
            return hf + ex + self.p.K_lattice * Qv + dE_cond_dQ + dE_TRW_dc_dQ + dFc_dQ
        return F_total, force

    def solve_Q_slave(self, target_doping: float, M: np.ndarray, Q_prev: float, Delta_vec: np.ndarray, Quad67: np.ndarray, mu_guess: float, g_t: float, g_J: float, V_JT_corr: float, q_trust_scale: float = 1.0, vertex_cache: Optional[dict] = None) -> Tuple[float, dict]:
        """
        Q-profile minimization: F_total(Q) = F_can(Q) + ΔF_cluster(Q) − ΔF_cluster(0).

        Trust-region search in [Q_prev − Q_trust, Q_prev + Q_trust] with _Q_WINDOW_NPTS points. V_irrep is frozen at Q_prev and strongly Q-dependent, so the profile is only trustworthy
        near Q_prev; the B1g profile is a shallow, almost symmetric double well (Z2 partners differ by a few μeV — less than the cache drift from one iteration to the next), 
        A trust region around the current Q is branch-continuous BY CONSTRUCTION without modifying F. If the profile is flat to numerical noise (< _Q_FLAT_EV), Q_prev is returned unchanged.

        Envelope theorem: the Schur term (Δ-relaxation) is NOT part of the Q equation; it only changes the curvature (K_relaxed vs K_frozen); the SCF fixpoint is stationary on F_total by construction.
        """
        _F_total, _total_force = self._make_Q_profile(target_doping, M, Delta_vec, Quad67, mu_guess, g_t, g_J, V_JT_corr, 0.0, vertex_cache)

        def _refine(lo: float, hi: float, Q_grid: float) -> float:
            if lo > hi:
                lo, hi = hi, lo
            f_lo, f_hi = _total_force(lo), _total_force(hi)
            Q_ref = float(Q_grid)
            if f_lo * f_hi < 0.0:
                try:
                    Q_root = float(brentq(_total_force, lo, hi, xtol=1e-6, rtol=1e-10))
                except ValueError:
                    Q_root = None
                if Q_root is not None:
                    eps_c, _ = _q_fd_step(Q_root)
                    curvature = (_total_force(Q_root + eps_c) - _total_force(Q_root - eps_c)) / (2.0 * eps_c)
                    if curvature > 0.0:
                        Q_ref = Q_root
            return Q_ref

        r_w = q_trust_scale * (_Q_TRUST_ABS + _Q_TRUST_REL * abs(Q_prev))
        lo_w, hi_w = max(-_Q_CAP, float(Q_prev) - r_w), min(_Q_CAP, float(Q_prev) + r_w)

        Qs = np.linspace(lo_w, hi_w, _Q_WINDOW_NPTS)
        Fs = np.array([_F_total(q) for q in Qs], dtype=float)
        i_min = int(np.argmin(Fs))

        if float(Fs.max() - Fs.min()) < _Q_FLAT_EV:
            Q_loc, edge = float(Q_prev), False
        elif i_min == 0 or i_min == len(Qs) - 1:
            Q_loc, edge = float(Qs[i_min]), True
        else:
            Q_loc, edge = _refine(
                float(Qs[i_min - 1]),
                float(Qs[i_min + 1]),
                float(Qs[i_min]),
            ), False

        F_mirror = float(_F_total(-Q_loc) - _F_total(Q_loc)) if abs(Q_loc) > 1e-4 else float('nan')

        qslave_info = {
            'edge': edge,
            'lo_w': float(lo_w),
            'hi_w': float(hi_w),
            'dF_window_ueV': float((Fs.max() - Fs.min()) * 1e6),
            'F_mirror': F_mirror,
            'Qs': np.asarray(Qs) if Qs is not None else np.array([]),
            'Fs_phys': (
                np.asarray(Fs - np.min(Fs))
                if Fs is not None and len(Fs) > 0
                else np.array([])
            ),
        }
        return Q_loc, qslave_info

    def _scan_incommensurate_nesting(self, M: np.ndarray, Q: float, Quad67: np.ndarray, mu: float, g_t: float, g_J: float) -> Tuple[float, float, float]:
        """
        Incommensurate nesting scan: q* = (π, π−δq) that maximizes χ_SS. The BdG Hamiltonian is fixed to a commensurate q_AFM = (π, π),
        so any incommensurate nesting is only detected here. Uses the normal-state (Δ=0) Lindhard kernel evaluated at the converged (M, Q, μ).
        Consistent with the Shubnikov-group analysis: in the collinear AFM normal state χ_SQ vanishes by k → −k symmetry, so only χ_SS is evaluated.
        
        Known limitation: the vertex is the STAGGERED Sz operator, which is exact only at q = (π, π). For δq ≠ 0 the proper vertex carries
        e^{iq·r_α} phase factors on each sublattice. Because the code's convention uses the unfolded chemical BZ with explicit A/B sublattices,
        this correction is not included here and the δq ≠ 0 values should be read as a "staggered-approximation" scan, not the exact χ_SS^{phys}(q).
        """
        sz_bdg24 = np.concatenate([
            self.sz_op,   # particle A   (+)
            -self.sz_op,   # particle B  (stagger)
            -self.sz_op,   # hole A      (p-h conjugate)
            self.sz_op,   # hole B       (double flip)
        ])
        _vbdg = self._get_vbdg()
        _Ek_ic, _Vk_ic = self._get_chi0_norm_cache(M, Q, Quad67, mu, g_t, g_J, _vbdg)

        ev_pos = np.where(_Ek_ic > 0.0, _Ek_ic, np.inf)
        Emin = ev_pos[np.arange(len(ev_pos)), np.argmin(ev_pos, axis=1)]
        
        w_mbz = _mbz_deduplication(np.asarray(self.k_points), Emin, self.kT, self.k_weights)
        
        eta_norm = max(_ETA_T_FRAC * self.kT, _ETA_GRID_FLOOR * self.p.t0)
        _dq_scan = np.linspace(0.0, 0.15 * np.pi, 7)
        _chi_SS_q_scan = []

        for _dq_v in _dq_scan:
            _dk_ic = 2.0 * np.pi / _NK
            _q_ic = np.array([np.pi, np.pi - _dq_v])
            if _dq_v == 0.0:
                # Commensurate point q=(π,π): k and k+q are pairwise identified under the magnetic-zone folding
                _nxq = int(round(_q_ic[0] / _dk_ic)) % _NK
                _nyq = int(round(_q_ic[1] / _dk_ic)) % _NK
                _shift_q = self.shift_table[_nxq, _nyq]
                _Ekq_ic = _Ek_ic[_shift_q]
                _Vkq_ic = _Vk_ic[_shift_q]
            else:
                _kpts_q = (self.k_points + _q_ic[None, :] + np.pi) % (2 * np.pi) - np.pi
                _Ekq_ic, _Vkq_ic = np.linalg.eigh(
                    _vbdg._build_H_stack(_kpts_q, M, Q, np.zeros(_N_DELTA, dtype=complex), Quad67, mu, g_t, g_J)
                )

            _fk  = _fermi_function(_Ek_ic, self.kT)
            _fkq = _fermi_function(_Ekq_ic, self.kT)

            # <n, k| Sz_stag |m, k+q>: apply Sz to the q-shifted states
            if self._axis_is_z:
                _SzV = sz_bdg24[None, :, None] * _Vkq_ic
            else:
                _SzV = np.einsum('ab,kbm->kam', self._S_stag_nambu_total, _Vkq_ic)
            _Mm  = np.einsum('kin,kim->knm', _Vk_ic.conj(), _SzV)
            _kernel = _lehmann_kernel(_fk, _fkq, _Ek_ic, _Ekq_ic, eta_norm, self.kT)
            _r = w_mbz * np.abs(_Mm) ** 2 * _kernel
            _chi_SS_q_scan.append(_NAMBU_MBZ_NORMFACTOR * float(_r.sum()))

        _idx_max    = int(np.argmax(_chi_SS_q_scan))
        _ic_dq_max  = float(_dq_scan[_idx_max])
        _ic_chi_max = _chi_SS_q_scan[_idx_max]
        _ic_chi_0   = _chi_SS_q_scan[0]
        return _ic_dq_max, _ic_chi_max, _ic_chi_0
    
    def _anderson_mix(self, x_history: list, f_history: list, m: int = 5, alpha: float = None) -> np.ndarray:
        """
        Robust Anderson(m) acceleration with scale normalisation, adaptive Tikhonov regularisation,
        condition-number guard, residual-norm acceptance test, trust-region safeguard,
        and automatic fallback to linear mixing. Safe for stiff SCF problems (BdG + JT + feedback).
        """
        alpha = _MIXING if alpha is None else alpha
        x_last = np.asarray(x_history[-1], dtype=float)
        f_last = np.asarray(f_history[-1], dtype=float)

        # Simple linear mixing fallback
        x_simple = (1.0 - alpha) * x_last + alpha * f_last

        n = min(len(x_history), m)
        if n < 2:
            return x_simple

        # Build history arrays
        X = np.asarray(x_history[-n:], dtype=float)
        F = np.asarray(f_history[-n:], dtype=float)
        R = F - X   # residuals
        dR = np.diff(R, axis=0)
        dX = np.diff(X, axis=0)
        r_last = R[-1]

        # Component scaling
        scale = np.ones_like(x_last)

        dX_scaled = dX * scale           # shape (n-1, d)
        dR_scaled = dR * scale           # shape (n-1, d)
        r_scaled  = r_last * scale       # shape (d,)
        x_last_scaled = x_last * scale   # shape (d,)

        # Regularised normal equations in scaled space: min ||r_scaled − dR_scaled·θ||² + β||θ||²
        A = dR_scaled @ dR_scaled.T
        b = dR_scaled @ r_scaled
        diag_max = max(float(np.max(np.abs(np.diag(A)))), 1e-30)
        A.flat[::A.shape[0] + 1] += _ANDERSON_TIKHONOV * diag_max

        # Condition number guard
        try:
            condA = np.linalg.cond(A)
            if not np.isfinite(condA) or condA > 1e12:
                return x_simple
            theta = np.linalg.solve(A, b)
        except np.linalg.LinAlgError:
            return x_simple

        # Canonical Anderson update fully in scaled space, then unscale.
        correction_scaled = (dX_scaled + dR_scaled).T @ theta
        x_opt_scaled = x_last_scaled + r_scaled - correction_scaled
        x_opt = x_opt_scaled / scale

        if not np.all(np.isfinite(x_opt)):
            return x_simple

        # Only accept Anderson if it actually reduces residual relative to the simple-mixing fallback
        r_simple = f_last - x_simple
        r_opt    = f_last - x_opt

        norm_simple = np.linalg.norm(r_simple)
        norm_opt    = np.linalg.norm(r_opt)

        # If Anderson worsens residual vs. simple mixing -> fallback
        if norm_opt > norm_simple:
            return x_simple

        # Trust region safeguard (limit step size)
        step_simple = x_simple - x_last
        step_opt    = x_opt - x_last

        norm_step_simple = np.linalg.norm(step_simple)
        norm_step_opt    = np.linalg.norm(step_opt)

        if norm_step_opt > _ANDERSON_TRUST * max(norm_step_simple, 1e-12):
            # Too aggressive → shrink
            shrink = (_ANDERSON_TRUST * norm_step_simple) / (norm_step_opt + 1e-12)
            x_opt = x_last + shrink * step_opt

        # Blended final step: conservative near small alpha, more Anderson near full mixing.
        w = float(np.clip(alpha / max(_MIXING, _MATH_EPS), _ANDERSON_W_LO, _ANDERSON_W_HI))
        x_new = w * x_opt + (1.0 - w) * x_simple

        if not np.all(np.isfinite(x_new)):
            return x_simple
        return x_new

    def _dFc_reference(self, target_doping, mu_guess, g_t, g_J):
        """
        Beyond-MF cluster correction at the fully normal reference state: M = 0, Q = 0, Delta = 0, Quad67 = 0.
        This is a fixed additive reference for all SCF states at the same doping and Gutzwiller factors.
        """
        key = (round(float(target_doping), 6), round(float(g_t), 8), round(float(g_J), 8))
        cache = self.__dict__.setdefault('_dFc_ref_cache', {})

        if key not in cache:
            zM = np.zeros(_N_MOM, dtype=float)
            zD = np.zeros(_N_DELTA, dtype=complex)
            zX = np.zeros(_N_QUAD67, dtype=complex)
            mu_ref, _ = self._find_mu_for_density(target_doping, zM, 0.0, zD, zX, mu_guess, g_t, g_J)
            value = self._dF_cluster(zM, 0.0, zD, zX, mu_ref, g_t, g_J)[0]
            cache[key] = float(value)
        return cache[key]

    def compute_hessian(self, target_doping: float, M: np.ndarray, Q: float, Delta_vec: np.ndarray, Quad67: np.ndarray, mu: float, g_t: float, g_J: float, V_JT_corr: float, Q_Eg2: float, vertex_cache: dict = None, probe_all_delta: bool = False, full_amp_max_channels: int = _HESS_FULL_MAX_CH) -> Dict:
        """
        (_N_MOM+2)×(_N_MOM+2) finite-difference Hessian in (M_d, Q, |Δ|) of the beyond-MF free energy F_phys = F_bulk + ΔF_cluster(M,Q,Δ) − ΔF_cluster(0,0,0) at fixed Q_Eg2;
        the reference is the fully normal state (M = Q = Δ = 0, Quad67 = 0), shared with _dFc_reference. |Δ| is the total amplitude over all _N_DELTA channels;
        the probed direction rescales all of them together and keeps their converged relative phases (collapsing them onto a real, phase-stripped split would
        evaluate F off the stationary point whenever the state carries a nontrivial relative phase).
        """
        Delta = float(np.sum(np.abs(Delta_vec)))
        _abs = np.abs(Delta_vec)
        Delta_frac = (_abs / Delta) if Delta > _QQ_DELTA_THRESH else np.full(_N_DELTA, 1.0 / _N_DELTA)
        # Converged relative phase, held fixed for every probe point below. Falls back to 1.0+0j (real, positive) when a channel's amplitude is too small to define a phase
        phase = np.where(_abs > 1e-12, Delta_vec / np.where(_abs > 1e-12, _abs, 1.0), 1.0 + 0j)

        eps_M = np.maximum(1e-3, np.abs(M) * 1e-3)    # see compute_dF_dM_and_hessian
        eps_Q, _ = _q_fd_step(Q)
        eps_D = max(_HESS_DELTA_EPS_MIN, abs(Delta) * 1e-3)       # not ≤ |Δ|/2: at Δ = 0 that gave 1e-10 and a curvature that was pure rounding noise (F is even in Δ, so the stencil may straddle Δ = 0)
        eps_x = np.concatenate((eps_M, [eps_Q, eps_D]))

        _dFc_ref = self._dFc_reference(target_doping, mu, g_t, g_J)
        mu_at = self._mu_cache(target_doping, M, Delta_vec, Quad67, mu, g_t, g_J)

        def F(x: np.ndarray) -> float:
            m_vals     = x[:_N_MOM]
            q_val      = x[_I_Q]
            delta_val  = x[_I_D]
            d_vec      = phase * abs(delta_val) * Delta_frac
            _mu_i, _n_i = self._find_mu_for_density(target_doping, m_vals, q_val, d_vec, Quad67, mu_at(q_val)[0], g_t, g_J)
            F_bulk = self._canonical_free_energy(target_doping, m_vals, q_val, d_vec, Quad67, _mu_i, g_t, g_J, V_JT_corr, Q_Eg2, vertex_cache, mu_n=(_mu_i, _n_i))
            return F_bulk + (self._dF_cluster(m_vals, q_val, d_vec, Quad67, _mu_i, g_t, g_J)[0] - _dFc_ref)

        x0 = np.concatenate((np.asarray(M, dtype=float), [Q, Delta]))
        F0, grad_x, H = _fd_grad_hessian(F, x0, eps_x, need_grad=True)
        _P_gauge = _moment_gauge_projector(self.p._exchange_J_q(Q, g_J, np.pi, np.pi))
        grad_x = np.asarray(grad_x, dtype=float).copy()
        grad_x[:_N_MOM] = _P_gauge @ grad_x[:_N_MOM]
        H = _stiffen_gauge(H, _P_gauge)
        _evals, _evecs = np.linalg.eigh(H)

        # beyond-MF correction at x0
        F_bulk_x0 = self._canonical_free_energy(target_doping, M, Q, Delta_vec, Quad67, mu, g_t, g_J, V_JT_corr, Q_Eg2, vertex_cache)
        
        t_eff = g_t * self.p.hopping_scale(Q)
        _scales_h = np.concatenate((np.full(_N_MOM, _KICK_M_CLIP_ABS), [1.0, t_eff]))
        _S_h = np.diag(_scales_h)
        _evals_scaled, _evecs_scaled = np.linalg.eigh(_S_h @ H @ _S_h)
        _idx_min_scaled = int(np.argmin(_evals_scaled))
        _physical_dir = _scales_h * _evecs_scaled[:, _idx_min_scaled]

        _wsum = max(float(np.linalg.norm(_physical_dir[:_N_MOM])) + abs(_physical_dir[_I_Q]) + abs(_physical_dir[_I_D]), 1e-12)

        if   abs(_physical_dir[_I_D]) / _wsum > _MODE_FRAC_DOMINANT:                     _mode = 'pure-SC'
        elif abs(_physical_dir[_I_Q]) / _wsum > _MODE_FRAC_DOMINANT:                     _mode = 'pure-JT'
        elif float(np.linalg.norm(_physical_dir[:_N_MOM])) / _wsum > _MODE_FRAC_DOMINANT: _mode = 'AFM-fluctuation'
        else:                                                                         _mode = 'mixed'

        _tol_scf = float(getattr(self.p, 'tol', 1e-4))
        _step_x = _newton_step_psd(H, grad_x)
        _tol_x = np.maximum(_HESS_STEP_TOL_FACTOR * _tol_scf, _HESS_STEP_FRAC * np.abs(x0))
        result = {
            'grad_x':             grad_x,                      # gradient / Hessian / Newton step in the coordinates _HESS_NAMES
            'hessian_x':          H.copy(),
            'newton_step_x':      _step_x,
            'step_tol_x':         _tol_x,
            'delta_probe_off':    bool(Delta <= _QQ_DELTA_THRESH),      # |Δ| = 0: the |Δ| direction is a boundary of the amplitude domain (F even in Δ), no stationarity statement there
            'Delta_frac':         Delta_frac,
            'F_bdg':              F0,
            'F_bulk':             F_bulk_x0,
            'F_cluster_corr':     F0 - F_bulk_x0,
            'eigenvectors':       _evecs,
            'eigenvalues':        _evals,
            'physical_dir':       _physical_dir,
            'lambda_min':         float(_evals_scaled[_idx_min_scaled]),
            'mode':               _mode,
            'frac_D':             float(abs(_physical_dir[_I_D]) / _wsum),
        }

        if probe_all_delta:
            def _F_full_at_D(D_in: np.ndarray) -> float:
                _mu_i, _n_i = self._find_mu_for_density(target_doping, M, Q, D_in, Quad67, mu, g_t, g_J)          # density-consistent μ of the probed point (bulk AND cluster term)
                return (self._canonical_free_energy(target_doping, M, Q, D_in, Quad67, _mu_i, g_t, g_J, V_JT_corr, Q_Eg2, vertex_cache, mu_n=(_mu_i, _n_i) ) + self._dF_cluster( M, Q, D_in, Quad67, _mu_i, g_t, g_J)[0] - _dFc_ref)

            _per_channel_curv = np.zeros(_N_DELTA, dtype=float)
            _per_channel_slope = np.zeros(_N_DELTA, dtype=float)
            _active_mask = np.abs(Delta_vec) > _MATH_EPS
            _F_0 = _F_full_at_D(Delta_vec)

            # (a) Central 3-point stencil per active channel (others fixed, phase fixed): DIAGONAL information only
            for _i in np.flatnonzero(_active_mask):
                _e = max(_HESS_INACTIVE_EPS, abs(Delta_vec[_i]) * 1e-3)
                _ph = Delta_vec[_i] / abs(Delta_vec[_i])
                _D_p = Delta_vec.copy(); _D_p[_i] += _e * _ph
                _D_m = Delta_vec.copy(); _D_m[_i] -= _e * _ph
                _F_p = _F_full_at_D(_D_p)
                _F_m = _F_full_at_D(_D_m)
                _per_channel_curv[_i]  = (_F_p - 2.0 * _F_0 + _F_m) / _e ** 2
                _per_channel_slope[_i] = (_F_p - _F_m) / (2.0 * _e)

            if _active_mask.any():
                _min_curv = float(_per_channel_curv[_active_mask].min())
                _worst_i  = int(np.argmin(
                    np.where(_active_mask, _per_channel_curv, np.inf)))
                _worst_name = _PAIR_BASIS_NAMES[_worst_i]
            else:
                _min_curv, _worst_i, _worst_name = 0.0, -1, None

            result.update({
                'per_channel_curvature':        _per_channel_curv,
                'per_channel_slope':            _per_channel_slope,
                'min_active_channel_curvature': _min_curv,
                'worst_channel':                _worst_i,
                'worst_channel_name':           _worst_name,
            })

            # (b) FULL mixed second-derivative matrix of the dominant active complex amplitudes in (Re, Im) coordinates. Separately positive diagonal curvatures do NOT guarantee a positive Hessian
            #   (F = x² + y² + 4xy: both diagonals +2, eigenvalues −2 and +6): relative amplitudes and relative phases are probed here. The global U(1) phase is an exact zero mode and is projected out.
            _act_idx = np.flatnonzero(_active_mask)
            if _act_idx.size:
                _a2 = np.abs(Delta_vec[_act_idx]) ** 2
                _ord = _act_idx[np.argsort(-_a2)]
                _cum = np.cumsum(np.abs(Delta_vec[_ord]) ** 2) / max(float(_a2.sum()), _MATH_EPS)
                _K = int(min(max(1, int(full_amp_max_channels)), int(np.searchsorted(_cum, _HESS_FULL_WEIGHT)) + 1, _ord.size))

                # The leading pairing mode can distribute weight over several orbital branches and Kramers components. Always relax a branch/component-balanced set so a stability stencil cannot silently miss a subleading component.
                _sel = _pair_component_balanced_selection(Delta_vec, _K)
                _x0 = np.concatenate([Delta_vec[_sel].real, Delta_vec[_sel].imag])
                _ex = np.tile(np.maximum(_HESS_INACTIVE_EPS, np.abs(Delta_vec[_sel]) * 1e-3), 2)

                def _F_x(x: np.ndarray) -> float:
                    D = Delta_vec.copy()
                    D[_sel] = x[:_K] + 1j * x[_K:]
                    return _F_full_at_D(D)

                _, _gx, _Hx = _fd_grad_hessian(_F_x, _x0, _ex, F0=_F_0, need_grad=True)
                _gauge = np.concatenate([-Delta_vec[_sel].imag, Delta_vec[_sel].real])
                _amax = float(np.max(np.abs(Delta_vec[_act_idx])))
                _stab = _mixed_amplitude_stability(_Hx, _gx, _gauge, max(_HESS_STEP_TOL_FACTOR * _tol_scf, _HESS_STEP_FRAC * _amax))
                result.update({
                    'full_amp_channels':          [_PAIR_BASIS_NAMES[i] for i in _sel],
                    'full_amp_hessian':           _Hx,
                    'full_amp_gradient':          _gx,
                    'full_amp_eigenvalues':       _stab['eigenvalues'],
                    'full_amp_min_eig':           _stab['min_eig'],
                    'full_amp_gauge_curvature':   _stab['gauge_curvature'],
                    'full_amp_grad_norm':         _stab['grad_norm'],
                    'full_amp_newton_step_max':   _stab['newton_step_max'],
                    'full_amp_step_tol':          _stab['step_tol'],
                    'full_amp_omitted_weight':    float(max(0.0, 1.0 - float(np.sum(np.abs(Delta_vec[_sel]) ** 2)) / max(float(_a2.sum()), _MATH_EPS))),
                })
        return result

    def compute_full_relaxed_stiffness_of(self, target_doping: float, res: dict, g_t: float, g_J: float, Q: Optional[float] = None) -> dict:
        """`compute_full_relaxed_stiffness` of an SCF result at Q (default: its own Q), expanded about that result's own (M, Δ, Ξ, μ) and vertex cache (Ξ is the converged Ξ = ⟨Ô⟩, not 0)."""
        Q = res['Q'] if Q is None else Q
        _, _, V_JT, _, _ = self._make_vertex_params(target_doping, res['M'], Q, res['Delta_vec'], res['Quad67'], res['mu'], g_t, g_J, vertex_cache=res['vertex_cache'])
        return self.compute_full_relaxed_stiffness(target_doping, res['M'], Q, res['Delta_vec'], res['Quad67'], res['mu'], g_t, g_J, V_JT, 0.0, vertex_cache=res['vertex_cache'])

    def compute_full_relaxed_stiffness(self, target_doping: float, M: np.ndarray, Q: float, Delta_vec: np.ndarray, Quad67: np.ndarray, mu: float, g_t: float, g_J: float, V_JT_corr: float, Q_Eg2: float = 0.0, vertex_cache: Optional[dict] = None, n_delta: int = _FULL_RELAX_N_DELTA, n_xi: int = _FULL_RELAX_N_XI) -> dict:
        """
        Independent CHECK of a CONVERGED state (not part of any SCF step): Schur curvature K = H_QQ − H_Qy H_yy⁺ H_yQ of the TOTAL functional F_tot = F_bulk + [ΔF_cluster(M,Q,Δ,Ξ) − ΔF_cluster(0, 0, 0, 0)] (the cluster term is already inside:
        never add Delta_K_cluster or subtract K_schur_raw) over y = (M, Re/Im of the n_delta largest Δ, Re/Im of the n_xi most relevant Ξ); μ refit at fixed density, vertex frozen, U(1) mode δΔ = iΔ projected out.
        K_full_relaxed is a physical relaxed curvature only if well_defined: y stationary (predicted Newton step below tolerance) ∧ H_yy^⊥ has no negative eigenvalue ∧ Q does not couple to the dropped flat modes.
        Otherwise it is an algebraic number and 'reason' says why the SCF state is not a true minimum of the full functional.
        Also returned: 'min_eig_full' (smallest eigenvalue of the JOINT (Q, y⊥) Hessian — the quantity a final stability verdict needs; blockwise positivity does not imply it), 'partial' / 'coverage' (by default only the
        _FULL_RELAX_N_DELTA largest complex Δ and _FULL_RELAX_N_XI most relevant Ξ components are relaxed: a pass is a PARTIAL check), and the gradient split 'grad_total' = 'grad_bulk' + 'grad_cluster' over 'grad_names'
        """
        _ref = self._dFc_reference( target_doping, mu, g_t, g_J )
        # The relaxed Δ set is balanced over orbital branches and Kramers components: the leading pairing mode may carry appreciable weight on more than one normal-state sheet.
        aD = _pair_component_balanced_selection(Delta_vec, n_delta)
        aD = aD[np.abs(Delta_vec[aD]) > _QQ_DELTA_THRESH]
        _vb = self._get_vbdg()
        _ev, _ec = np.linalg.eigh(_vb._build_H_stack(self.k_points, M, Q, Delta_vec, Quad67, mu, g_t, g_J, out=_vb._H_stack))
        _score = np.abs(Quad67) + np.abs(_compute_B1g_quadrupole(self.k_weights, self.Phi_irrep_k, _ev, _ec, self.kT, self.B1g_op) - Quad67)
        aX = np.sort(np.argsort(-_score)[:n_xi]); aX = aX[_score[aX] > _FULL_RELAX_XI_MIN]
        nD, nX = len(aD), len(aX)
        n_act_D, n_act_X = int(np.sum(np.abs(Delta_vec) > _QQ_DELTA_THRESH)), int(np.sum(_score > _FULL_RELAX_XI_MIN))      # channels that carry weight; the relaxed sets above are the n_delta / n_xi largest of them

        x0 = np.concatenate([[Q], M, Delta_vec[aD].real, Delta_vec[aD].imag, Quad67[aX].real, Quad67[aX].imag])      # z = [Q | M(_N_MOM) | ReΔ | ImΔ | ReΞ | ImΞ]
        # step floor from the free-energy noise: the old absolute floors (1e-6 for Δ) gave Hessian noise 4·F_noise/h² ~ 1e2, i.e. λ_min(H_yy) = -85 and K_schur = ±1e1..1e8
        _h_noise = math.sqrt(4.0 * _FULL_RELAX_F_NOISE / _FULL_RELAX_H_NOISE)
        h = np.concatenate([[_q_fd_step(Q)[0]], np.maximum(max(1e-4, _h_noise), 1e-3 * np.abs(M)), np.maximum(max(1e-6, _h_noise), 1e-3 * np.abs(np.tile(Delta_vec[aD], 2))), np.maximum(max(1e-4, _h_noise), 1e-3 * np.abs(np.tile(Quad67[aX], 2)))])

        _o = 1 + _N_MOM                                                                       # offset of the Δ block inside z
        _cache: Dict[bytes, Tuple[float, float, float]] = {}                                  # z → (F_tot, F_bulk, ΔF_cluster − ΔF_cluster(0)); the stencils revisit points (x0 and the ±h_Q points are shared)

        def _F_parts(z: np.ndarray) -> Tuple[float, float, float]:
            if (key := z.tobytes()) not in _cache:
                Dz, Xz = Delta_vec.copy(), Quad67.copy()
                Dz[aD] = z[_o:_o + nD] + 1j * z[_o + nD:_o + 2 * nD]
                Xz[aX] = z[_o + 2 * nD:_o + 2 * nD + nX] + 1j * z[_o + 2 * nD + nX:]
                mu_z, n_z = self._find_mu_for_density(target_doping, z[1:_o], float(z[0]), Dz, Xz, mu, g_t, g_J)
                _Fb = self._canonical_free_energy(target_doping, z[1:_o], float(z[0]), Dz, Xz, mu_z, g_t, g_J, V_JT_corr, Q_Eg2, vertex_cache, mu_n=(mu_z, n_z))
                _Fc = self._dF_cluster(z[1:_o], float(z[0]), Dz, Xz, mu_z, g_t, g_J)[0] - _ref
                _cache[key] = (_Fb + _Fc, _Fb, _Fc)
            return _cache[key]

        def _F(z: np.ndarray) -> float:
            return _F_parts(z)[0]

        _, g, H = _fd_grad_hessian(_F, x0, h)
        F0, hQ = _F(x0), float(h[0])                                                           # 5-point stencil for the Q gradient and H_QQ (the Schur subtraction is a small difference of large numbers)
        Fq = np.array([_F(x0 + k * hQ * np.eye(x0.size)[0]) for k in (-2, -1, 1, 2)])
        g[0] = Fq @ np.array([1.0, -8.0, 8.0, -1.0]) / (12.0 * hQ)
        H[0, 0] = (Fq @ np.array([-1.0, 16.0, 16.0, -1.0]) - 30.0 * F0) / (12.0 * hQ ** 2)

        # Gradient SPLIT  ∂F_tot = ∂F_bulk + ∂ΔF_cluster. The Ξ closure of the SCF is the stationarity of F_BULK in Ξ (Ξ = ⟨Ô⟩); the stationarity of the TOTAL functional also needs ∂ΔF_cluster/∂Ξ = 0: the two are different conditions the split below measures the difference.
        _gp = np.zeros((2, x0.size))
        for _i in range(1, x0.size):
            _xp, _xm = x0.copy(), x0.copy()
            _xp[_i] += h[_i]; _xm[_i] -= h[_i]
            _gp[:, _i] = (np.array(_F_parts(_xp)[1:]) - np.array(_F_parts(_xm)[1:])) / (2.0 * h[_i])
        _gp[:, 0] = np.array([1.0, -8.0, 8.0, -1.0]) @ np.array([_F_parts(x0 + k * hQ * np.eye(x0.size)[0])[1:] for k in (-2, -1, 1, 2)]) / (12.0 * hQ)
        _gnames = (['Q', *_MOM_NAMES] + [f"ReΔ[{_PAIR_BASIS_NAMES[i]}]" for i in aD] + [f"ImΔ[{_PAIR_BASIS_NAMES[i]}]" for i in aD]
                   + [f"ReΞ[{_PAIR_BASIS_NAMES[i]}]" for i in aX] + [f"ImΞ[{_PAIR_BASIS_NAMES[i]}]" for i in aX])

        gen_D = np.concatenate([-Delta_vec[aD].imag, Delta_vec[aD].real])                                    # U(1) generator, acts on the Δ block only (Ξ = ⟨particle-hole⟩ is gauge neutral)
        ng_D = float(np.linalg.norm(gen_D))
        if ng_D > _QQ_DELTA_THRESH:
            _, _, Vt_D = np.linalg.svd((gen_D / ng_D)[None, :], full_matrices=True)
            B_D = Vt_D[1:].T
        else:
            B_D = np.eye(2 * nD)
        B = _block_diag(np.eye(_N_MOM), B_D, np.eye(2 * nX))
        Hyy, hyQ = B.T @ H[1:, 1:] @ B, B.T @ H[1:, 0]
        h_qy = np.asarray(hyQ, dtype=float).ravel()
        Hj = np.block([[np.array([[float(H[0, 0])]]), h_qy[None, :]], [h_qy[:, None], np.asarray(Hyy, dtype=float).reshape(h_qy.size, h_qy.size)]])
        min_eig_full = float(np.linalg.eigvalsh(0.5 * (Hj + Hj.T))[0])

        partial = not (nD >= _N_DELTA and nX >= _N_QUAD67)
        
        # Kramers-component coverage of the relaxed stencil within the leading branch/sector.
        component_cov: Dict[int, Dict[str, float]] = {}
        if vertex_cache is not None and 'sector_frac_branch' in vertex_cache:
            _lead_b = int(vertex_cache.get('leading_branch', 0))
            _lead_si = int(vertex_cache['leading_sector_by_branch'][_lead_b])
            if _lead_si >= 0:
                _key = tuple(list(_PAIR_SECTORS)[_lead_si])
                _lead_cols = np.asarray(vertex_cache['sector_member_cols_branch'][_lead_b][_key], dtype=int)
                _sf = np.asarray(vertex_cache['sector_frac_branch'], dtype=float)[_lead_b, _lead_si]
                _sel_local = {int(i) - _lead_b * _N_BRANCH_IRREP for i in aD
                              if int(i) // _N_BRANCH_IRREP == _lead_b}
                for comp in range(_N_PAIR_COMPONENTS):
                    _cols_c = [int(c) for c in _lead_cols
                               if int(c) // _N_IRREP == comp]
                    if not _cols_c:
                        continue
                    _w_c = float(np.sum(_sf[_cols_c]))
                    _w_cov = float(np.sum(_sf[[c for c in _cols_c if c in _sel_local]]))
                    component_cov[comp] = {'leader_weight': _w_c,
                                           'covered_fraction': (_w_cov / _w_c if _w_c > 0.0 else 0.0)}
        _bcov_txt = ("; Kramers-component coverage of the leader's pairing weight: " + " ".join(
            f"{_PAIR_COMPONENT_NAMES[c]}:{100.0*component_cov[c]['covered_fraction']:.0f}% of {100.0*component_cov[c]['leader_weight']:.0f}%"
            for c in sorted(component_cov) if component_cov[c]['leader_weight'] > 1e-3)) if component_cov else ""
        coverage = (f"relaxed {nD} complex Δ ({n_act_D} active) + {nX} complex Ξ ({n_act_X} active) of {_N_DELTA} Δ / {_N_QUAD67} Ξ components; "
                    f"inactive channels and their linear couplings to Q, M, Δ, Ξ are not probed"
                    + _bcov_txt)

        H_noise = 4.0 * _FULL_RELAX_F_NOISE / np.outer(h[1:], h[1:])                               # finite-difference noise of every y–y Hessian element
        _fro = lambda idx: float(np.linalg.norm(H_noise[np.ix_(idx, idx)])) if len(idx) else 0.0   # eigenvalues below this are indistinguishable from zero
        noise_yy = float(np.linalg.norm(H_noise)) if H_noise.size else 0.0

        def _schur(A: np.ndarray, q: np.ndarray, noise: float = 0.0) -> Tuple[float, float, int]:
            w, V = np.linalg.eigh(0.5 * (A + A.T))
            c, cut = V.T @ q, max(_FULL_RELAX_FLAT_REL * max(float(np.max(np.abs(w))), 1e-300), noise)
            keep = np.abs(w) > cut
            return float(np.sum(c[keep] ** 2 / w[keep])), float(np.sum(c[~keep] ** 2) / cut), int(np.sum(~keep))

        q_full, flat_bound, n_flat = _schur(Hyy, hyQ, noise_yy)
        _sub = lambda idx: float(H[0, 0] - _schur(H[1:, 1:][np.ix_(idx, idx)], H[1:, 0][idx], _fro(idx))[0]) if len(idx) else float(H[0, 0])
        _idx_D = np.arange(_N_MOM, _N_MOM + 2 * nD)
        K_D = float(H[0, 0] - _schur(B_D.T @ H[1:, 1:][np.ix_(_idx_D, _idx_D)] @ B_D, B_D.T @ H[1:, 0][_idx_D], _fro(_idx_D))[0]) if nD else float(H[0, 0])
        w_yy = np.linalg.eigvalsh(0.5 * (Hyy + Hyy.T)) if Hyy.size else np.array([1.0])
        step = B @ _newton_step_psd(Hyy, B.T @ g[1:], abs_floor=noise_yy) if Hyy.size else np.zeros(0)
        tol_y = np.maximum(_HESS_STEP_TOL_FACTOR * float(getattr(self.p, 'tol', 1e-4)), _HESS_STEP_FRAC * np.abs(x0[1:]))
        stationary, y_stable = bool(np.all(np.abs(step) <= tol_y)), bool(w_yy[0] > -max(abs(_HESS_NEG_TOL), noise_yy))
        flat_ok = bool(flat_bound <= _FULL_RELAX_FLAT_TOL * max(abs(float(H[0, 0])), 1e-3))
        reason = 'ok' if (stationary and y_stable and flat_ok) else '; '.join(
            m for m, bad in ((f"y not stationary (Newton step {float(np.max(np.abs(step))):.2e})", not stationary), (f"H_yy has λ_min={float(w_yy[0]):+.2e}", not y_stable),
                             (f"Q couples to {n_flat} flat mode(s) (bound {flat_bound:.2e})", not flat_ok)) if bad)
        return {
            'K_full_relaxed': float(H[0, 0] - q_full),
            'min_eig_full': min_eig_full,
            'partial': bool(partial),
            'coverage': coverage,
            'component_coverage': component_cov, 'component_balanced': True,
            'n_active_delta': n_act_D, 'n_active_xi': n_act_X,
            'grad_names': _gnames, 'grad_total': g.copy(), 'grad_bulk': _gp[0].copy(), 'grad_cluster': _gp[1].copy(),
            'well_defined': bool(stationary and y_stable and flat_ok),
            'reason': reason,
            'K_frozen_full': float(H[0, 0]),
            'K_schur_M': _sub(np.arange(_N_MOM)),
            'K_schur_Delta': K_D,
            'K_schur_Xi': _sub(np.arange(_N_MOM + 2 * nD, _N_MOM + 2 * nD + 2 * nX)),
            'grad_Q': float(g[0]), 'step_y_max': float(np.max(np.abs(step))) if step.size else 0.0,
            'min_eig_yy': float(w_yy[0]),
            'fd_noise': {'F': float(_FULL_RELAX_F_NOISE), 'h_floor': float(_h_noise), 'H_element': float(4.0 * _FULL_RELAX_F_NOISE / _h_noise ** 2), 'H_yy_fro': noise_yy},
            'flat_bound': flat_bound,
            'n_flat_modes': n_flat,
            'delta_channels': [_PAIR_BASIS_NAMES[i] for i in aD],
            'xi_channels': [_PAIR_BASIS_NAMES[i] for i in aX]
        }

    @staticmethod
    def _relative_phase_change(D_old: np.ndarray, D_new: np.ndarray) -> float:
        """
        Gauge-invariant change of the Δ vector between two iterates (eV): both vectors are referenced to the phase of the OLD vector's largest component (removing the global U(1) gauge), then
        max_i |Δ_new,i·e^{−iφ_new,ref} − Δ_old,i·e^{−iφ_old,ref}|.  Unlike max|(|Δ_new| − |Δ_old|)| it sees phase drifts such as the relaxation of an s+id relative phase.
        """
        D_old = np.asarray(D_old, dtype=complex); D_new = np.asarray(D_new, dtype=complex)
        a_old = np.abs(D_old)
        if float(a_old.max()) <= _MATH_EPS or float(np.abs(D_new).max()) <= _MATH_EPS:
            return 0.0
        i_ref = int(np.argmax(a_old))
        ref_old = D_old[i_ref] / a_old[i_ref]
        ref_new = D_new[i_ref] / abs(D_new[i_ref]) if abs(D_new[i_ref]) > _MATH_EPS else ref_old
        return float(np.max(np.abs(D_new * np.conj(ref_new) - D_old * np.conj(ref_old))))

    @staticmethod
    def _embed1(op: np.ndarray, site: int) -> np.ndarray:
        """Embed a 6x6 operator into the 4-site 1296-dim tensor-product space."""
        mats = [_I6, _I6, _I6, _I6]
        mats[site] = np.asarray(op, dtype=complex)
        return np.kron(np.kron(mats[0], mats[1]), np.kron(mats[2], mats[3]))

    @staticmethod
    def _embed_two_site_operator(op_pair: np.ndarray, siteA: int, siteB: int) -> np.ndarray:
        sites = (siteA, siteB) + tuple(i for i in range(_CLUSTER_SIZE) if i not in (siteA, siteB))
        H = np.kron(np.asarray(op_pair, dtype=complex), np.eye(_N_ORB**(_CLUSTER_SIZE - 2), dtype=complex))
        positions = {site: i for i, site in enumerate(sites)}
        perm = [positions[i] for i in range(_CLUSTER_SIZE)] + [ _CLUSTER_SIZE + positions[i] for i in range(_CLUSTER_SIZE)]
        return H.reshape((_N_ORB,) * (2 * _CLUSTER_SIZE)).transpose(perm).reshape(_N_CLUSTER, _N_CLUSTER)

    @staticmethod
    def _embed2(opA: np.ndarray, siteA: int, opB: np.ndarray, siteB: int) -> np.ndarray:
        """Embed a two-site operator opA⊗opB at sites siteA, siteB."""
        mats = [_I6, _I6, _I6, _I6]
        mats[siteA] = np.asarray(opA, dtype=complex)
        mats[siteB] = np.asarray(opB, dtype=complex)
        return np.kron(np.kron(mats[0], mats[1]), np.kron(mats[2], mats[3]))

    def _blend_update_candidates(self, old, newton, fixed_point, alpha=None, beta=None):
        alpha = _MIXING if alpha is None else alpha
        beta = _ALPHA_HF if beta is None else beta

        d_newton = np.asarray(newton) - np.asarray(old)
        d_fixed = np.asarray(fixed_point) - np.asarray(old)
        direction = (1.0 - beta) * d_fixed + beta * d_newton
        cand = np.asarray(old) + alpha * direction
        if np.iscomplexobj(cand):
            # complex gap vector: clip the modulus, keep the phase (np.clip on complex numbers orders lexicographically and would zero every component with Re < 0)
            amp = np.abs(cand)
            phase = np.divide(cand, amp, out=np.ones(cand.shape, dtype=complex), where=amp > _MATH_EPS)
            return np.clip(amp, 0.0, 1.0) * phase
        # Real vectors passed here are the signed AFM doublet moments M_c. Only the physical spin-expectation bound is imposed; relative signs between Γ6, Γ7a and Γ7b carry physical information.
        return np.clip(cand, -1.0, 1.0)

    def _project_kick_from_hessian(self, hessian_result: Dict, kick_scale: float, sign_ref: Optional[float] = None) -> np.ndarray:
        """
        Convert a compute_hessian() result into a signed step vector [ΔM_Γ6, ΔM_Γ7a, ΔM_Γ7b, ΔM_Sint, ΔQ, ΔΔ] along the most-unstable direction, scaled by kick_scale.
        
        sign_ref: if given, flip physical_dir so its Q-component (index _I_Q) matches sign_ref, preserving the external initial_Q/Q sign convention.
        
        step[_I_D] is the linear eigenvector projection of Δ. It is used directly for saddle-escape kicks, but NOT for cold-start seed sizing:
        near weak-coupling SC instabilities, Δ ~ exp(-1/λ), so the linear projection can severely underestimate the physical seed magnitude.
        """
        edir = np.array(hessian_result['physical_dir'], dtype=float)
        if sign_ref is not None and sign_ref * edir[_I_Q] < 0:
            edir = -edir
        return kick_scale * edir

    def _bcs_ratio_2D(self, sc_result: dict, Tc: float, doping: Optional[float] = None, Q_Eg2: float = 0.0, refine: bool = True) -> Dict:
        """
        Spectral FS gap of a converged SC state: 2Δ_ref/kTc is the measured coupling ratio. Empirical cuprate range: 4–8

        Δ_gap(k_F) = min_n |E_n(k_F)|, refined by a 1D line search along the local FS normal starting at the ξ=0 crossing. The FS sample is a thermal shell (|ξ| ≲ 6 kT), not the exact ξ=0
        surface, so the line search is needed to extract the physical gap. Thresholds _BCS_RATIO_STRONG/_BCS_RATIO_EXOTIC are calibrated to the weak-coupling s-wave value (2π/e^γ); no shape
        prediction is applied — a pure d-wave state will land in the 'very-strong' band despite being weak-coupling, because the analytical d-wave weak-coupling value is 4.28.
        """
        empty = {'Delta_max': 0.0, 'Delta_min': 0.0, 'Delta_ref': 0.0, 'nodal': False, 'dominant': None, 'coupling_regime': "unknown", 'T_state': float(self.kT), 'gap_saturated': False}
        if sc_result is None:
            return empty
        Delta_vec = np.asarray(sc_result.get('Delta_vec', np.zeros(_N_DELTA, dtype=complex)), dtype=complex)
        if Delta_vec.size != _N_DELTA or float(np.max(np.abs(Delta_vec))) < _MATH_EPS:
            return empty
        if doping is None:
            doping = float(sc_result['target_doping'])

        M    = np.asarray(sc_result['M'])
        Q    = float(sc_result['Q'])
        mu   = float(sc_result['mu'])
        Quad67  = np.asarray(sc_result['Quad67'])
        g_t, g_J = self.p.get_gutzwiller_factors(doping)

        fs_pts, vF, fs_idx, fs_band_idx, fs_w = self._get_fs_points(M, Q, Quad67, mu, g_t, g_J, store_cache=False)
        if len(fs_pts) == 0:
            return empty
        vbdg = self._get_vbdg()
        # Unresolved rows remain in the thermal FS sample. At a degeneracy the spectral gap is evaluated from the complete multiplet subspace.

        def _gaps_at(kpts: np.ndarray, bands: np.ndarray) -> np.ndarray:
            kpts = np.asarray(kpts, dtype=float)
            bands = np.asarray(bands, dtype=np.int64)
            if bands.shape != (len(kpts),):
                raise ValueError("one signed-normal band index is required per k point")
            H_sc = vbdg._build_H_stack(kpts, M, Q, Delta_vec, Quad67, mu, g_t, g_J, Q_Eg2=Q_Eg2)
            H_0 = vbdg._build_H_stack(kpts, M, Q, np.zeros(_N_DELTA, dtype=complex), Quad67, mu, g_t, g_J, Q_Eg2=Q_Eg2)
            frame_k, frame_m, _, info = _normal_band_frames_from_bdg(H_0)
            groups_k = _degenerate_band_groups(info['degenerate_link_k'])
            groups_m = _degenerate_band_groups(info['degenerate_link_minus_k'])
            out = np.empty(len(kpts), dtype=float)
            for row, band in enumerate(bands):
                group_k = next((g for g in groups_k[row] if int(band) in g), (int(band),))
                group_m = next((g for g in groups_m[row] if int(band) in g), (int(band),))
                cols_k = np.asarray(group_k, dtype=np.int64)
                cols_m = np.asarray(group_m, dtype=np.int64)
                nk_sub = 2 * len(group_k)
                nm_sub = 2 * len(group_m)
                W = np.zeros((_N_BDG, nk_sub + nm_sub), dtype=complex)
                W[:2*_N_ORB, :nk_sub] = frame_k[row][:, cols_k, :].reshape(2*_N_ORB, nk_sub)
                W[2*_N_ORB:, nk_sub:] = frame_m[row][:, cols_m, :].conj().reshape(2*_N_ORB, nm_sub)
                H_eff = W.conj().T @ H_sc[row] @ W
                H_eff = 0.5 * (H_eff + H_eff.conj().T)
                out[row] = float(np.min(np.abs(np.linalg.eigvalsh(H_eff))))
            return out

        # Stratified farthest-point subsampling: every occupied signed-energy sheet receives at least one sample, and the remaining budget is apportioned by its thermal FS weight.
        n_sub = min(len(fs_pts), _GAP_N_SUB)
        active_bands = np.unique(fs_band_idx)
        band_mass = np.bincount(fs_band_idx, weights=fs_w, minlength=_N_BAND_GAP)
        quota = np.zeros(_N_BAND_GAP, dtype=int)
        quota[active_bands] = 1
        remaining = max(n_sub - len(active_bands), 0)
        if remaining:
            mass_active = band_mass[active_bands]
            raw = remaining * mass_active / max(float(mass_active.sum()), 1e-300)
            add = np.floor(raw).astype(int)
            quota[active_bands] += add
            left = remaining - int(add.sum())
            if left:
                order = np.argsort(-(raw - add), kind='stable')
                quota[active_bands[order[:left]]] += 1
        # If fewer points than occupied sheets are available, keep the sheets with the largest thermal contribution.
        if len(active_bands) > n_sub:
            quota[:] = 0
            keep = active_bands[np.argsort(-band_mass[active_bands], kind='stable')[:n_sub]]
            quota[keep] = 1

        selected = []
        for band in active_bands:
            rows = np.flatnonzero(fs_band_idx == band)
            take = min(int(quota[band]), len(rows))
            if take <= 0:
                continue
            pts_b = fs_pts[rows]
            d_k = pts_b[:, None, :] - pts_b[None, :, :]
            d_k = (d_k + np.pi) % (2.0 * np.pi) - np.pi
            D = np.sqrt(np.sum(d_k**2, axis=2))
            chosen = [int(np.argmin(np.arctan2(pts_b[:, 1], pts_b[:, 0])))]
            dmin = D[chosen[0]].copy()
            while len(chosen) < take:
                nxt = int(np.argmax(dmin))
                chosen.append(nxt)
                dmin = np.minimum(dmin, D[nxt])
            selected.extend(rows[np.asarray(chosen, dtype=int)].tolist())
        sub = np.asarray(selected, dtype=int)

        pts_s = fs_pts[sub]
        v_s = np.linalg.norm(vF[sub], axis=1) if vF is not None else np.zeros(len(sub))
        n_s = (vF[sub] / np.maximum(v_s, 1e-12)[:, None]) if vF is not None else np.zeros_like(pts_s)
        bands_s = fs_band_idx[sub]
        gaps = _gaps_at(pts_s, bands_s)

        # Line search at the ξ=0 crossing along the local FS normal
        valid = np.ones(len(sub), dtype=bool)
        if refine and vF is not None:
            H0_s = vbdg._build_H_stack(pts_s, M, Q, np.zeros(_N_DELTA, dtype=complex), Quad67, mu, g_t, g_J, Q_Eg2=Q_Eg2)
            _, _, xi_s, _ = _normal_band_frames_from_bdg(H0_s)
            xi_n = xi_s[np.arange(len(sub)), fs_band_idx[sub]]

            # Physical line-search half-window (eV → k): |Δ|/v_F scale, floored at _GAP_WIN.
            win_eV = max(_GAP_WIN, 3.0 * float(np.max(np.abs(Delta_vec))))

            for i in range(len(sub)):
                if v_s[i] < _GAP_VF_MIN:
                    valid[i] = False   # flat band: no FS normal → skip
                    continue
                # Extrapolate to the true ξ=0 crossing along the local normal:  ξ(k_F) ≈ ξ(k_sample) + v_F · s  = 0  →  s = -ξ/v_F
                s0 = float(np.clip(-xi_n[i] / v_s[i], -_GAP_SCENTER_MAX, _GAP_SCENTER_MAX))
                W = float(np.clip(win_eV / v_s[i], 0.02, _GAP_WIN_KMAX))
                line = pts_s[i][None, :] + (s0 + np.linspace(-W, W, _GAP_NLINE))[:, None] * n_s[i][None, :]
                gaps[i] = min(gaps[i], float(np.min(_gaps_at(line, np.full(len(line), bands_s[i], dtype=np.int64)))))

        valid &= np.isfinite(gaps)
        if not valid.any():
            return empty
        fs_pts = pts_s[valid] 
        gaps = gaps[valid]

        # Gap statistics
        weights = np.asarray(fs_w)[sub][valid]
        if (not np.all(np.isfinite(weights))) or weights.sum() <= 0.0:
            weights = np.ones_like(gaps)
        D_max = float(np.max(gaps))
        D_min = float(np.min(gaps))
        top = gaps >= np.quantile(gaps, 1.0 - _GAP_REF_TOP_FRAC)
        D_ref = float(np.average(gaps[top], weights=weights[top])) if (top.any() and weights[top].sum() > 0.0) else D_max
        dominant = _IRREP_NAMES[int(np.argmax(np.sqrt(np.sum(np.abs(_delta_branch_view(Delta_vec))**2, axis=(0, 1)))))]
        nodal = bool(D_min < _GAP_NODAL_ANISO * D_max)
        bfs_frac = float(np.average(gaps < _GAP_BFS_TOL, weights=weights))

        # Measured coupling ratio and regime
        gap_saturated = bool(Tc > 1e-8 and self.kT <= 0.25 * Tc)
        ratio_2D = (2.0 * D_ref / Tc) if (Tc > 1e-8 and D_ref > 0.0) else 0.0
        if bfs_frac > 0.5:
            coupling_regime = f"gapless ({100*bfs_frac:.0f}% BFS)"
        elif not gap_saturated:
            coupling_regime = "undetermined (T not << Tc)"
        elif ratio_2D < _BCS_RATIO_STRONG:
            coupling_regime = "BCS-like"
        elif ratio_2D < _BCS_RATIO_EXOTIC:
            coupling_regime = "very-strong"
        else:
            coupling_regime = "exotic"

        return {'Delta_max': D_max, 'Delta_min': D_min, 'Delta_ref': D_ref, 'nodal': nodal, 'dominant': dominant,
                'coupling_regime': coupling_regime, 'T_state': float(self.kT), 'gap_saturated': gap_saturated}

    def compute_Tc_linearized_normal(self, target_doping: float, T_grid: Optional[np.ndarray] = None) -> Dict:
        """
        Linearised gap instability in the common fixed-orbital pair basis.

        The same 12x12 orbital templates define the RPA-FS projection, full-BZ
        Cooper metric, nonlinear anomalous source and BdG gap operator.  The
        off-shell Cooper metric sums complete signed-energy multiplet projectors
        at k and -k; no arbitrary normal-band frame is used in the gap coordinates.
        """
        T_original = float(self.kT)
        if T_grid is None:
            T_grid = np.unique(np.r_[np.geomspace(_TC_LIN_T_LO_FRAC * T_original, _TC_LIN_T_HI_FRAC * T_original, _TC_LIN_N_T), T_original, _TC_TARGET_K / _EV_TO_K])
        T_grid = np.asarray(T_grid, dtype=float)
        if T_grid.ndim != 1 or len(T_grid) < 2 or not np.all(np.isfinite(T_grid)) or np.any(T_grid <= 0.0):
            raise ValueError("T_grid must contain at least two finite positive temperatures")
        T_grid = np.sort(T_grid)

        zero_Delta = np.zeros(_N_DELTA, dtype=complex)
        zero_Quad67 = np.zeros(_N_QUAD67, dtype=complex)
        g_t, g_J = self.p.get_gutzwiller_factors(target_doping)
        vbdg = self._get_vbdg()
        templates = _pairing_templates(self.p.pair7b_basis)
        nT = len(T_grid)

        M_per_T = np.zeros((nT, _N_MOM), dtype=float)
        mu_per_T = np.zeros(nT, dtype=float)
        n_per_T = np.zeros(nT, dtype=float)
        Q_per_T = np.zeros(nT, dtype=float)
        Quad67_per_T = np.zeros((nT, _N_QUAD67), dtype=complex)
        pair_symmetry = self._pair_symmetry()
        Lambda_sector_per_T = {key: np.full(nT, np.nan) for key in _PAIR_SECTORS}
        Lambda_irrep_per_T = {}
        linear_response_hermiticity_error = np.zeros(nT, dtype=float)

        M_seed = None
        mu_seed = None
        Q_seed = 0.0
        Quad_seed = zero_Quad67.copy()
        _orig_kT = self.kT
        vec_per_T = []
        lam = np.zeros(nT, dtype=float)
        lam_re = np.zeros(nT, dtype=float)
        cplx = np.zeros(nT, dtype=bool)

        # Each branch owns one fixed (four Kramers matrices × 66 harmonics) block.
        branch_indices = [b * _N_BRANCH_IRREP + np.arange(_N_BRANCH_IRREP, dtype=int)
                          for b in range(_N_GAP_BRANCHES)]

        try:
            for it, T in enumerate(T_grid):
                self.kT = float(T)
                self._reset_transient_state()
                normal = self.solve_self_consistent(
                    target_doping=target_doping,
                    seed_complex_phase={'s': 0.0, 'd': 0.0},
                    initial_M=None if M_seed is None else M_seed.copy(),
                    initial_Q=Q_seed,
                    initial_Delta=zero_Delta.copy(),
                    initial_Quad67=Quad_seed.copy(),
                    initial_mu=mu_seed,
                    Q_Eg2=0.0,
                    force_delta_zero=True,
                    force_Q_zero=False,
                    verbose=False)
                if not normal.get('converged', False):
                    raise RuntimeError(f"Normal-state SCF failed at T={T:.8g}: converged={normal.get('converged')}, past_qcp={normal.get('past_qcp')}")
                if normal.get('past_qcp', False):
                    raise RuntimeError(f"Normal state is past the AFM QCP at T={T:.8g}")

                M_T = np.asarray(normal['M'], dtype=float).copy()
                Q_T = float(normal['Q'])
                mu_T = float(normal['mu'])
                Quad_T = np.asarray(normal['Quad67'], dtype=complex).copy()

                M_per_T[it], mu_per_T[it] = M_T, mu_T
                n_per_T[it] = float(normal.get('n_kspace', np.nan))
                Q_per_T[it], Quad67_per_T[it] = Q_T, Quad_T
                M_seed, mu_seed, Q_seed, Quad_seed = M_T.copy(), mu_T, Q_T, Quad_T.copy()

                Gamma_tau_T, _, V_JT_corr_T, V_cap_T, _ = self._make_vertex_params(target_doping, M_T, Q_T, zero_Delta, Quad_T, mu_T, g_t, g_J)
                cache_T = self.compute_pairing_kernel_and_build_cache(target_doping, M_T, Q_T, Quad_T, mu_T, g_t, g_J, Gamma_tau_T, V_JT_corr_T, V_cap_T)
                V_irrep_T = np.asarray(cache_T['V_irrep_branch'], dtype=complex)

                g_Delta_s_T, g_Delta_ad_T, g_Delta_bd_T = self.estimate_gutzwiller_factors_occupation_based(target_doping, M_T, Q_T, Quad_T, mu_T, g_t, g_J)
                g_by_branch = _block_gutzwiller_branch_vectors(g_Delta_s_T, g_Delta_ad_T, g_Delta_bd_T, g_t)

                # B is block diagonal only between the independent orbital pair blocks.
                # Inside each branch, retain the FULL (n,i) -> (m,j) scattering matrix, including n != m inter-sheet Cooper-pair scattering.
                B_T = np.zeros((_N_DELTA, _N_DELTA), dtype=complex)
                for b in range(_N_GAP_BRANCHES):
                    idx_b = branch_indices[b]
                    gb = np.maximum(np.asarray(g_by_branch[b], dtype=float).reshape(-1), 1e-12)
                    if idx_b.size != _N_BRANCH_IRREP or gb.size != _N_BRANCH_IRREP:
                        raise RuntimeError("Inconsistent fixed-orbital Gutzwiller block in Tc kernel")
                    B_T[np.ix_(idx_b, idx_b)] = (
                        V_irrep_T[b] * np.sqrt(np.outer(gb, 1.0 / gb))
                    )

                # Build H0 at this temperature and obtain gauge-invariant rank-2 normal-state Kramers projectors at k and -k.
                H0 = vbdg._build_H_stack(self.k_points, M_T, Q_T, zero_Delta, Quad_T, mu_T, g_t, g_J, out=vbdg._H_stack)
                frames = _normal_band_frames_from_bdg(H0)
                frame_k, frame_m, xi, frame_info = frames
                if not np.all(np.isfinite(xi)):
                    raise RuntimeError(f"Non-finite normal-state band energies at T={T}")

                # The same fixed-orbital full-BZ Cooper metric used by the RPA-FS cache, including complete degenerate multiplets.
                xi_minus = np.asarray(frame_info['xi_minus_k'], dtype=float)
                R_branch, gram_diag_T = _full_bz_pair_cooper_gram(frame_k, frame_m, xi, xi_minus, frame_info['degenerate_link_k'], frame_info['degenerate_link_minus_k'], templates, self.Phi_irrep_k, self.k_weights, float(T))
                R_raw = np.zeros((_N_DELTA, _N_DELTA), dtype=complex)
                for b in range(_N_GAP_BRANCHES):
                    idx_b = branch_indices[b]
                    R_raw[np.ix_(idx_b, idx_b)] = R_branch[b]
                err_h = float(gram_diag_T['max_response_hermiticity_defect'])
                linear_response_hermiticity_error[it] = err_h
                if err_h > 2e-6:
                    _scf_log('TC-LIN-WARN', f"Raw band-mixed Cooper metric is not Hermitian at T={T:.6g}: relative defect={err_h:.2e}")
                # The physical Cooper metric is Hermitian before the outgoing Gutzwiller row factors are applied.
                g_out = np.concatenate([g_by_branch[b] for b in range(_N_GAP_BRANCHES)])
                R_T = g_out[:, None] * R_raw

                # Full linearized map of the implemented band-mixed Cooper ansatz.
                w, U = np.linalg.eig(B_T @ R_T)
                idx_lead, lam[it], cplx[it] = _leading_attractive_eig(w)
                lam_re[it] = float(np.max(w.real))
                vec_per_T.append(U[:, idx_lead].copy())

                # Character-resolved leading eigenvalues are computed from the same B R map restricted to each exact G-character subspace.
                for key in _PAIR_SECTORS:
                    cols_by_branch = [np.asarray(pair_symmetry['branch_cols'][b][key], dtype=int)
                                     for b in range(_N_GAP_BRANCHES)]
                    pieces = [_delta_flat_indices_for_branch(cols, b)
                              for b, cols in enumerate(cols_by_branch) if cols.size]
                    if not pieces:
                        continue
                    idx_sector = np.concatenate(pieces)
                    ws = np.linalg.eigvals((B_T @ R_T)[np.ix_(idx_sector, idx_sector)])
                    _, ls, _ = _leading_attractive_eig(ws)
                    Lambda_sector_per_T[key][it] = ls

                # In C4-covariant normal states, resolve one-dimensional sectors by the actual sigma_d action on the full fixed-orbital basis.
                sd_exact_T = bool(pair_symmetry['sd'] is not None and self.p.M_axis == 'z'
                                  and abs(Q_T) < _SYM_THRESH and abs(self.p.Delta_B1g_static) < _SYM_THRESH)
                if sd_exact_T:
                    for key in _PAIR_SECTORS:
                        if key[1] != key[2]:
                            continue
                        pieces = [_delta_flat_indices_for_branch(np.asarray(pair_symmetry['branch_cols'][b][key], dtype=int), b)
                                  for b in range(_N_GAP_BRANCHES) if pair_symmetry['branch_cols'][b][key].size]
                        if not pieces:
                            continue
                        isub = np.concatenate(pieces)
                        sd_sub = np.asarray(pair_symmetry['sd'])[np.ix_(isub, isub)]
                        sw, sv = np.linalg.eigh(0.5 * (sd_sub + sd_sub.conj().T))
                        labels = { (1, 1, 1): ('A1g', 'B1g'), (1, -1, -1): ('B2g', 'A2g'),
                                   (-1, 1, 1): ('B2u', 'A2u'), (-1, -1, -1): ('A1u', 'B1u') }
                        even_lab, odd_lab = labels[key]
                        Msub = (B_T @ R_T)[np.ix_(isub, isub)]
                        for sign, lab in ((1.0, even_lab), (-1.0, odd_lab)):
                            keep_sd = sw * sign > 0.5
                            if np.any(keep_sd):
                                Qsd = sv[:, keep_sd]
                                ws = np.linalg.eigvals(Qsd.conj().T @ Msub @ Qsd)
                                _, ls, _ = _leading_attractive_eig(ws)
                                Lambda_irrep_per_T.setdefault((key, lab), np.full(nT, np.nan))[it] = ls

        finally:
            self.kT = _orig_kT
            self._reset_transient_state()

        ref_it = int(np.argmin(np.abs(T_grid - T_original)))
        vec0 = vec_per_T[ref_it]
        complex_mode = bool(np.any(cplx & (lam_re >= 1.0)))

        def _crossing(lam_T: np.ndarray, cplx_T: np.ndarray) -> float:
            if lam_T[0] < 1.0 or lam_T[-1] >= 1.0:
                return float('nan')
            crossings = np.flatnonzero((lam_T[:-1] >= 1.0) & (lam_T[1:] < 1.0))
            if crossings.size == 0:
                return float('nan')
            i = int(crossings[-1])
            if cplx_T[i] or cplx_T[i + 1]:
                return float('nan')
            den = max(float(lam_T[i] - lam_T[i + 1]), 1e-30)
            return float(T_grid[i] + (lam_T[i] - 1.0) / den * (T_grid[i + 1] - T_grid[i]))

        if np.any(cplx & (lam_re >= 1.0)):
            status, Tc = 'complex', float('nan')
        elif lam[0] < 1.0:
            status, Tc = 'below', float('nan')
        elif lam[-1] >= 1.0:
            status, Tc = 'above', float('nan')
        else:
            Tc = _crossing(lam, cplx)
            status = 'inside' if np.isfinite(Tc) else 'complex'

        sector_Lambda = {key: val for key, val in Lambda_sector_per_T.items() if np.any(np.isfinite(val))}
        sector_Tc = {}
        for key, val in sector_Lambda.items():
            # Restricted-sector eigenvalues are real for a Hermitian R and positive metric B; retain complex status only for global mode.
            sector_Tc[key] = _crossing(val, np.zeros(nT, dtype=bool))

        names = [_PAIR_BASIS_NAMES[i] for i in np.argsort(-np.abs(vec0))[:8]]
        return {
            'Tc': Tc,
            'T': T_grid,
            'Lambda': lam,
            'Lambda_real': lam_re,
            'status': status,
            'vec': vec0,
            'leading_channels': names,
            'complex_mode': complex_mode,
            'M_normal': M_per_T[ref_it].copy(),
            'mu_normal': float(mu_per_T[ref_it]),
            'n_normal': float(n_per_T[ref_it]),
            'Q_normal_per_T': Q_per_T,
            'M_normal_per_T': M_per_T,
            'mu_normal_per_T': mu_per_T,
            'n_normal_per_T': n_per_T,
            'Quad67_normal_per_T': Quad67_per_T,
            'complex_linearity_error': linear_response_hermiticity_error[:, None],
            'linear_response_hermiticity_error': linear_response_hermiticity_error,
            'sector_Lambda': sector_Lambda,
            'sector_Tc': sector_Tc,
            'irrep_Lambda': Lambda_irrep_per_T,
        }

    def compute_Tc_thermodynamic(self, doping: float, sc_result: dict, T_min: float = 1e-4, T_max: float = 0.20, n_scan: int = 15, n_bisect: int = 10, check_stability: bool = True, max_retries: int = 1) -> dict:
        """
        Thermodynamic transition temperature from a warm-start UPWARD temperature scan with a free-energy crossing (diagnostic estimate, see the caveats below).

        Why heating: for the SC-triggered JT mechanism the effective Landau potential F_eff(Δ) = a(T)Δ² + [b−γ²/(8K)]Δ⁴+… can have a negative quartic term; the transition is then first-order and
        the equilibrium Tc* lies where a(T*) > 0. Cooling from Δ≈0 misses this and returns a temperature far below Tc*.

        Algorithm
          1. Ascending geometric grid T_vals. At every T two branches are solved with the SAME solver / functional: the SC branch (warm-started from the previous valid SC state — the FULL state M, Q, μ, Δ, Ξ=Quad67 is passed on,
             not only Δ) and the NORMAL branch (Δ ≡ 0; M, Q, μ, Ξ all relaxed by the SCF; warm-started from the previous valid normal state).
          2. A branch result is VALID only if the SCF converged, is not past the AFM QCP and its free energy is finite. An invalid result is retried (fresh start from the reference state, up to `max_retries` times) and otherwise kept as an
             explicit INVALID point (no energy, no verdict). It is never converted into a large energy or a vanishing gap, i.e. a numerical failure is never read as a physical loss of a phase. A crossing is formed only between two VALID neighbouring
             points; invalid points in between widen the reported bracket ('T_cross_bracket', 'invalid_points').
          3. The SC branch WINS at T if its gap has not collapsed (|Δ| ≥ _DELTA_ABS_FLOOR) and F_SC < F_N (same density, same functional). Bracket [T_lo, T_hi] = last winning point / first valid non-winning point. The bracket is refined by
             n_bisect BISECTION steps (each step solves both branches at the midpoint, warm-started from the T_lo state); T_cross is the F_SC = F_N interpolation inside the final bracket (midpoint if an end carries no energy pair).
          4. SC-branch collapse temperature ("spinodal" of the SC branch): first collapsed point of the scan, refined by n_bisect bisection steps of the SC branch alone (the scan stops at the first collapse).
          5. Order and Tc: T_cross ≈ T_spinodal (within _THRESHOLD_RATIO) → second-order-like, Tc = mean; T_spinodal > T_cross → first-order, Tc = T_cross; only a collapse → second-order-like, Tc = T_spinodal; only a crossing → first-order if the gap
             at the crossing is a sizeable fraction of the reference gap, otherwise 'unknown'. GL extrapolation is applied only for near-second-order collapses.
          6. check_stability: at the last winning point the Hessian verdict AND the full-relaxation check (joint Q–M–Δ–Ξ block) are computed for the SC AND the NORMAL branch ('stability'). Status 'ok' needs BOTH branches'
             checks to have actually run and passed; an unknown stability (check skipped, exception → ok = None) gives the separate status 'stability_unverified', a failed one 'unstable_branch_at_crossing'.
             'stability_partial' is True if the full-relaxation check relaxed only part of the Δ / Ξ components (the default).
          7. hysteresis: cooling pass from the high-T side (invalid points are skipped, not interpreted).

        Caveats: both branches use the hybrid self-consistent functional of the code (bulk BdG + cluster correction + regularised condensation energy), not one exactly stationary functional; Tc values are
        therefore diagnostic estimates. The quantities are k_B·T in eV. Without a converged, stable normal branch and a bracket without invalid points no crossing is reported as reliable (see 'status').
        """
        g_t, g_J = self.p.get_gutzwiller_factors(doping)
        Delta_vec0 = np.asarray(_sc_gap_amplitude(sc_result), dtype=complex)
        Delta0 = float(np.linalg.norm(Delta_vec0))

        _nan = float('nan')
        _empty = {
            'Tc': 0.0, 'Tc_spinodal': 0.0, 'T_cross': 0.0, 'T_spinodal_cool': _nan,
            'transition_order': 'unknown', 'Q_at_Tc': 0.0, 'Delta_jump': 0.0, 'hysteresis': 0.0, 'history': [],
            'status': 'invalid_reference', 'T_cross_bracket': (_nan, _nan), 'T_spinodal_bracket': (_nan, _nan),
            'invalid_points': [], 'invalid_points_cooling': [], 'stability': {}, 'n_bisect_used': 0,
            'gap_info': self._bcs_ratio_2D(None, 0.0, doping),
        }
        if (not sc_result.get('converged', False) or Delta0 < _DELTA_ABS_FLOOR):
            return _empty

        seed_ref = {
            'M': np.asarray(sc_result['M'], dtype=float).copy(),
            'Q': float(sc_result['Q']),
            'mu': float(sc_result['mu']),
            'Delta_vec': Delta_vec0.copy(),
            'Quad67': np.asarray(sc_result['Quad67'], dtype=complex).copy(),
        }

        def _seed_of(res: dict) -> dict:
            return {'M': np.asarray(res['M'], dtype=float).copy(), 'Q': float(res['Q']), 'mu': float(res['mu']),
                    'Delta_vec': np.asarray(res['Delta_vec'], dtype=complex).copy(), 'Quad67': np.asarray(res['Quad67'], dtype=complex).copy()}

        def _branch_valid(res: dict) -> Tuple[bool, str]:
            if not bool(res.get('converged', False)):
                return False, f"not converged (scf_iteration_converged={res.get('scf_iteration_converged')})"
            if bool(res.get('past_qcp', False)):
                return False, 'past the AFM QCP'
            if not np.isfinite(res.get('F_bdg', np.nan)):
                return False, 'non-finite F_bdg'
            return True, 'ok'

        def _solve_sc(solver: 'RMFT_Solver', seed: dict) -> Tuple[Optional[dict], str]:
            try:
                res = solver.solve_self_consistent(doping, {'s': 0.0, 'd': 0.0}, initial_M=seed['M'], initial_Q=seed['Q'], initial_Delta=seed['Delta_vec'], initial_Quad67=seed['Quad67'], initial_mu=seed['mu'], force_delta_zero=False, force_Q_zero=False, verbose=False)
            except Exception as exc:
                return None, f"SC branch raised {type(exc).__name__}: {exc}"
            ok, why = _branch_valid(res)
            return (res if ok else None), why

        def _solve_normal(solver: 'RMFT_Solver', seed: Optional[dict]) -> Tuple[Optional[dict], str]:
            kw = {} if seed is None else dict(initial_M=seed['M'], initial_Q=seed['Q'], initial_Quad67=seed['Quad67'], initial_mu=seed['mu'])
            try:
                res = solver.solve_self_consistent(doping, {'s': 0.0, 'd': 0.0}, force_delta_zero=True, force_Q_zero=False, verbose=False, **kw)
            except Exception as exc:
                return None, f"normal branch raised {type(exc).__name__}: {exc}"
            ok, why = _branch_valid(res)
            return (res if ok else None), why

        def _eval_point(T: float, sc_seed: dict, nm_seed: Optional[dict], need_normal: bool = True) -> dict:
            """Both branches at T. status: 'wins' | 'loses' | 'collapsed' | 'invalid' (never a physical verdict from a failed solve)."""
            sc_res = nm_res = None
            sc_why = nm_why = 'not evaluated'
            for attempt in range(1 + max(0, int(max_retries))):
                s = self._clone_solver_at_T(T)
                sc_res, sc_why = _solve_sc(s, sc_seed if attempt == 0 else seed_ref)
                if sc_res is not None:
                    break
            collapsed = False
            if sc_res is not None:
                collapsed = float(np.linalg.norm(_sc_gap_amplitude(sc_res))) < _DELTA_ABS_FLOOR
            if need_normal and not collapsed and sc_res is not None:
                for attempt in range(1 + max(0, int(max_retries))):
                    s = self._clone_solver_at_T(T)
                    nm_res, nm_why = _solve_normal(s, nm_seed if attempt == 0 else None)
                    if nm_res is not None:
                        break
            pt = {'T': float(T), 'sc': sc_res, 'nm': nm_res, 'sc_why': sc_why, 'nm_why': nm_why, 'collapsed': collapsed,
                  'D': _nan, 'Q': _nan, 'F_sc': _nan, 'F_nm': _nan}
            if sc_res is not None:
                pt['D'] = float(np.linalg.norm(_sc_gap_amplitude(sc_res)))
                pt['Q'] = float(sc_res['Q'])
                pt['F_sc'] = float(sc_res['F_bdg'])
            if nm_res is not None:
                pt['F_nm'] = float(nm_res['F_bdg'])
            if sc_res is None:
                pt['status'] = 'invalid'
            elif collapsed:
                pt['status'] = 'collapsed'
            elif nm_res is None:
                pt['status'] = 'invalid'                    # the SC branch is alive but the normal reference at this T failed: no verdict
            else:
                pt['status'] = 'wins' if pt['F_sc'] < pt['F_nm'] else 'loses'
            return pt

        def _interp_cross(lo: dict, hi: dict) -> float:
            if all(np.isfinite(v) for v in (lo['F_sc'], lo['F_nm'], hi['F_sc'], hi['F_nm'])):
                d_lo, d_hi = lo['F_sc'] - lo['F_nm'], hi['F_sc'] - hi['F_nm']
                den = d_hi - d_lo
                if abs(den) > 1e-30:
                    return float(np.clip(lo['T'] - d_lo * (hi['T'] - lo['T']) / den, lo['T'], hi['T']))
            return 0.5 * (lo['T'] + hi['T'])

        # ── 1. ascending scan ────────────────────────────────────────────────────
        T_vals = list(np.geomspace(T_min, T_max, n_scan + 1))
        points: list = []
        sc_seed, nm_seed = seed_ref, None
        spin_alive, spin_dead = None, None
        for T in T_vals:
            pt = _eval_point(T, sc_seed, nm_seed)
            points.append(pt)
            if pt['sc'] is not None and not pt['collapsed']:
                sc_seed = _seed_of(pt['sc'])                  # full state (M, Q, μ, Δ, Ξ) is carried to the next temperature
            if pt['nm'] is not None:
                nm_seed = _seed_of(pt['nm'])
            if pt['status'] == 'collapsed':
                alive = [p for p in points[:-1] if p['sc'] is not None and not p['collapsed']]
                spin_alive = alive[-1] if alive else None
                spin_dead = pt
                break                                           # no SC state to follow any further

        # ── 2. crossing bracket (valid neighbours only) + bisection ───────────────
        wins_i = [i for i, p in enumerate(points) if p['status'] == 'wins']
        lose_i = [i for i, p in enumerate(points) if p['status'] in ('loses', 'collapsed')]     # a collapsed SC branch is a valid non-winning point too (continuous disappearance)
        cross_lo = cross_hi = None
        if wins_i and lose_i:
            first_lose = next((i for i in lose_i if i > wins_i[0]), None)
            if first_lose is not None:
                lo_i = max(i for i in wins_i if i < first_lose)
                cross_lo, cross_hi = points[lo_i], points[first_lose]
        invalid_pts = [(p['T'], p['sc_why'] if p['sc'] is None else p['nm_why']) for p in points if p['status'] == 'invalid']

        n_used = 0
        extra_points: list = []
        T_cross, D_cross, Q_cross = 0.0, 0.0, 0.0
        cross_bracket = (_nan, _nan)
        if cross_lo is not None:
            lo, hi = cross_lo, cross_hi
            for _ in range(max(0, int(n_bisect))):
                pt = _eval_point(0.5 * (lo['T'] + hi['T']), _seed_of(lo['sc']), None if lo['nm'] is None else _seed_of(lo['nm']))
                extra_points.append(pt)
                n_used += 1
                if pt['status'] == 'wins':
                    lo = pt
                elif pt['status'] in ('loses', 'collapsed'):
                    hi = pt
                else:
                    invalid_pts.append((pt['T'], pt['sc_why'] if pt['sc'] is None else pt['nm_why']))
                    break                                       # the bracket stays as it is: reported as uncertainty, not as a result
            T_cross = _interp_cross(lo, hi)
            D_cross, Q_cross = lo['D'], lo['Q']
            cross_bracket = (lo['T'], hi['T'])
            cross_lo, cross_hi = lo, hi

        # ── 3. collapse ("spinodal") temperature of the SC branch, bisected on the SC branch alone ──
        T_spinodal, D_spinodal, Q_spinodal = 0.0, 0.0, 0.0
        spin_bracket = (_nan, _nan)
        if spin_dead is not None:
            a, b = spin_alive, spin_dead
            if a is not None:
                for _ in range(max(0, int(n_bisect))):
                    pt = _eval_point(0.5 * (a['T'] + b['T']), _seed_of(a['sc']), None, need_normal=False)
                    extra_points.append(pt)
                    if pt['sc'] is None:
                        invalid_pts.append((pt['T'], pt['sc_why']))
                        break
                    if pt['collapsed']:
                        b = pt
                    else:
                        a = pt
                T_spinodal = 0.5 * (a['T'] + b['T'])
                D_spinodal, Q_spinodal = a['D'], a['Q']
                spin_bracket = (a['T'], b['T'])
            else:
                T_spinodal = b['T']
                spin_bracket = (0.0, b['T'])

        history_pts = sorted(points + extra_points, key=lambda p: p['T'])
        heating_history = [(p['T'], p['D'], p['Q'], p['F_sc'], p['F_nm'], (p['status'] == 'wins') if p['status'] != 'invalid' else None) for p in history_pts]

        # ── 4. Ginzburg-Landau extrapolation for a near-second-order collapse ─────
        valid = [h for h in heating_history if np.isfinite(h[1]) and h[1] > _GL_DELTA_MIN]
        if (len(valid) >= _GL_MIN_PTS and T_spinodal > 0.0 and T_cross > 0.0
                and abs(T_spinodal - T_cross) < _THRESHOLD_RATIO * T_cross
                and (D_spinodal / max(Delta0, _MATH_EPS)) < _GL_SPINODAL_JUMP):
            pts_gl = valid[-_GL_MAX_PTS:]
            T_v = np.array([h[0] for h in pts_gl])
            D2_v = np.array([h[1]**2 for h in pts_gl])
            a_gl, b_gl = np.polyfit(T_v, D2_v, 1)
            if a_gl < 0.0:
                _Tc_GL = -b_gl / a_gl
                if np.isfinite(_Tc_GL):
                    T_spinodal = _Tc_GL

        # ── 5. cooling pass (hysteresis); invalid points are skipped, never interpreted ──
        T_spinodal_cool = _nan
        hysteresis = 0.0
        invalid_cool: list = []
        if T_cross > 0.0:
            T_cool_vals = list(np.geomspace(T_min, min(T_cross * 1.2, T_max), n_scan + 1))
            prev_D = None
            for T in reversed(T_cool_vals):
                s = self._clone_solver_at_T(T)
                try:
                    res = s.solve_self_consistent(doping, {'s': 0.0, 'd': 0.0}, verbose=False)
                except Exception as exc:
                    invalid_cool.append((float(T), f"cooling pass raised {type(exc).__name__}: {exc}"))
                    continue
                ok, why = _branch_valid(res)
                if not ok:
                    invalid_cool.append((float(T), f"cooling pass: {why}"))
                    continue
                D_eff = float(np.linalg.norm(np.asarray(_sc_gap_amplitude(res))))
                if prev_D is not None and D_eff > _DELTA_ABS_FLOOR and prev_D < _DELTA_ABS_FLOOR:
                    T_spinodal_cool = float(T)
                    break
                prev_D = D_eff
            if np.isfinite(T_spinodal_cool) and T_spinodal > 0.0:
                hysteresis = T_spinodal_cool - T_spinodal

        # ── 6. order of the transition and Tc ─────────────────────────────────────
        if T_cross > 0.0 and T_spinodal > 0.0:
            _ratio = max(T_cross, T_spinodal) / max(min(T_cross, T_spinodal), 1e-30)
            if _ratio < 1.0 + _THRESHOLD_RATIO:
                transition_order = 'second-order'
                Tc, Q_at_Tc, Delta_jump = 0.5 * (T_cross + T_spinodal), Q_cross, 0.0
            elif T_spinodal > T_cross:
                # the SC branch extends ABOVE the free-energy crossing → metastable SC region → first-order transition; Tc is the crossing
                transition_order = 'first-order'
                Tc, Q_at_Tc, Delta_jump = T_cross, Q_cross, D_cross
            else:
                _scf_log("TC-WARN", f"⚠ T_cross ({T_cross*1e3:.2f} meV) > T_spinodal ({T_spinodal*1e3:.2f} meV) by more than {_THRESHOLD_RATIO:.0%} — unusual ordering. Using T_cross")
                transition_order = 'first-order (verify: crossing > spinodal)'
                Tc, Q_at_Tc, Delta_jump = T_cross, Q_cross, D_cross
        elif T_cross > 0.0:
            transition_order = 'first-order' if D_cross > 0.1 * Delta0 else 'unknown'
            Tc, Q_at_Tc, Delta_jump = T_cross, Q_cross, D_cross
        elif T_spinodal > 0.0:
            Tc, Q_at_Tc, Delta_jump = T_spinodal, Q_spinodal, 0.0
            transition_order = 'second-order'
        else:
            Tc, Q_at_Tc, Delta_jump = T_max, 0.0, 0.0
            transition_order = 'unknown'

        # ── 7. stability of BOTH branches at the last winning point ───────────────
        def _stability_of(T: float, res: Optional[dict], frozen: tuple = ()) -> dict:
            if res is None:
                return {'ok': None, 'why': 'no branch state'}
            try:
                s = self._clone_solver_at_T(T)
                D = np.asarray(res['Delta_vec'], dtype=complex)
                hk = s.compute_hessian(doping, np.asarray(res['M'], dtype=float), float(res['Q']), D, np.asarray(res['Quad67'], dtype=complex), float(res['mu']), g_t, g_J,
                                       float(res['V_JT_corr']), 0.0, vertex_cache=res.get('vertex_cache'), probe_all_delta=bool(np.linalg.norm(D) > _QQ_DELTA_THRESH))
                kf = s.compute_full_relaxed_stiffness(res['target_doping'], res['M'], res['Q'], res['Delta_vec'], res['Quad67'], res['mu'], g_t, g_J, res['V_JT_corr'], 0.0, res['vertex_cache'])
                ok, why = _hessian_reliability(res, hk, frozen=frozen, k_full=kf, require_full_relax=True)
                return {'ok': bool(ok), 'why': why, 'lambda_min': float(hk['lambda_min']), 'partial': bool(kf.get('partial', True)), 'coverage': str(kf.get('coverage', ''))}
            except Exception as exc:
                return {'ok': None, 'why': f"stability check failed: {type(exc).__name__}: {exc}"}

        stability = {}
        ref_pt = cross_lo if cross_lo is not None else next((p for p in reversed(points) if p['status'] == 'wins'), None)
        if check_stability and ref_pt is not None:
            stability = {'T': ref_pt['T'], 'sc': _stability_of(ref_pt['T'], ref_pt['sc']), 'normal': _stability_of(ref_pt['T'], ref_pt['nm'], ('Delta',))}

        # ── 8. honest status ──────────────────────────────────────────────────────
        n_valid = sum(1 for p in points if p['status'] != 'invalid')
        any_invalid_scan = any(p['status'] == 'invalid' for p in points)
        if n_valid == 0:
            status = 'no_valid_points'                                  # every solve failed: nothing is established
        elif cross_lo is None and not wins_i and not any_invalid_scan:
            status = 'sc_never_wins'
        elif cross_lo is None and any_invalid_scan:
            status = 'crossing_undecided_invalid_points'                 # no comparable pair around a crossing: a first-order crossing below a reported collapse can NOT be excluded
        elif cross_lo is None and T_spinodal <= 0.0:
            status = 'no_transition_in_range'                            # SC wins up to T_max: Tc ≥ T_max (lower bound)
        elif cross_lo is not None and any(cross_bracket[0] < t < cross_bracket[1] for t, _ in invalid_pts if np.isfinite(cross_bracket[0])):
            status = 'bracket_contains_invalid_points'
        elif _branch_stability_state(stability) == 'unstable':
            status = 'unstable_branch_at_crossing'
        elif _branch_stability_state(stability) != 'verified':
            status = 'stability_unverified'
        elif invalid_pts:
            status = 'ok_with_invalid_points_elsewhere'
        else:
            status = 'ok'

        if status in ('no_valid_points', 'sc_never_wins'):
            Tc, Q_at_Tc, Delta_jump, transition_order = 0.0, 0.0, 0.0, 'unknown'
        gap_info = self._bcs_ratio_2D(sc_result, Tc, doping)
        combined_history = [('heating',) + h for h in heating_history]
        return {
            'Tc':                  Tc,
            'T_cross':             T_cross,
            'Tc_spinodal':         T_spinodal,
            'T_spinodal_cool':     T_spinodal_cool,
            'transition_order':    transition_order,
            'Q_at_Tc':             Q_at_Tc,
            'gap_info':            gap_info,
            'Delta_jump':          Delta_jump,
            'hysteresis':          hysteresis,
            'history':             combined_history,
            'status':              status,
            'T_cross_bracket':     cross_bracket,
            'T_spinodal_bracket':  spin_bracket,
            'invalid_points':      invalid_pts,
            'invalid_points_cooling': invalid_cool,
            'stability':           stability,
            'stability_partial':   bool(any(stability.get(k, {}).get('partial', True) for k in ('sc', 'normal'))) if stability else True,
            'n_bisect_used':       n_used,
        }

    def _get_fs_points(self, M: np.ndarray, Q: float, Quad67: np.ndarray, mu: float, g_t: float, g_J: float, store_cache: bool = True, verbose: bool = False) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Normal-state (Δ=0, current Ξ) Fermi-surface sample: (points, velocities, full-grid indices, signed-energy normal-band indices, weights).

        Weights: w_k = f(1−f)/kT, averaged over the orbit group (no 1/v_F singularity), × dA/(2π)², renormalised so that the truncated sample keeps the thermal weight of the whole shell.
        Unresolved neighbouring Kramers doublets are retained as separate DOS labels but are later represented by the same complete 2g-dimensional RPA-FS frame.
        Orbit group: D4h if the normal-state spectrum is C4-symmetric (max|E(k)−E(Rk)| < _C4_SPECTRAL_TOL), else D2h; decided from E(k) alone.
        M ∥ z does not break C4; a static B1g field and Q ≠ 0 do. Whole orbits are taken in order of their thermal score and tied orbits enter/leave together, so the sample is closed under
        k→−k, kx→−kx, ky→−ky (and kx↔ky in the D4h regime) and every non-A1g moment cancels exactly. The kernel itself uses the D2h×T_Q character group and does not assume C4.

        T_Q fundamental domain: the sample lives in the diamond |kx|+|ky| ≤ π, a fundamental domain of T_Q: k→k+(π,π). The sector kernel adds the T_Q images V(k_i − T_Q k_j) explicitly (with the
        T_Q parity of the gap function), so the interior must NOT be T_Q-closed. T_Q maps the boundary |kx|+|ky| = π onto itself in pairs (no fixed point): it is kept with weight ½ per point and both
        partners are always selected together (the D2h boundary orbits (a,b)/(b,a) form one atomic orbit), so every pair counts exactly once. The boundary also contains the diagonal nodal
        points (π/2,π/2) of the AFM hole pockets (φ_d = 0, φ_px = 1 there), so it must remain in the thermal sample.
        """
        _M_key = tuple(np.asarray(M, dtype=float).ravel())
        _Quad67_key = tuple(np.round(np.concatenate([Quad67.real, Quad67.imag]), 9))
        _cache_key_vals = (_M_key, float(Q), float(mu), float(g_t), float(g_J), int(self.thermal_fs_nat_size), _Quad67_key)
        vbdg = self._get_vbdg()

        # --- Cache lookup ---
        if self._fs_cache_dict is not None:
            for key, val in self._fs_cache_dict.items():
                if (np.allclose(key[0], _M_key, atol=_FS_CACHE_TOL, rtol=0.0)
                        and all(abs(float(key[i]) - float(_cache_key_vals[i])) < _FS_CACHE_TOL for i in range(1, 6))
                        and int(key[5]) == int(self.thermal_fs_nat_size)
                        and (len(key) < 7 or key[6] == _Quad67_key)):
                    return val

        # --- 1. Full normal-state spectrum and six signed particle Kramers bands ---
        H_normal = vbdg._build_H_stack(self.k_points, M, Q, np.zeros(_N_DELTA, dtype=complex), Quad67, mu, g_t, g_J, out=vbdg._H_stack).copy()
        ev_all, ec_all = np.linalg.eigh(H_normal)  # BdG spectrum retained for symmetry diagnostics
        h_particle = H_normal[:, :2*_N_ORB, :2*_N_ORB]
        xi_all, U_particle = np.linalg.eigh(h_particle)
        xi_doublets = xi_all.reshape(len(self.k_points), _N_BAND_GAP, 2).mean(axis=2)
        groups_k = _degenerate_band_groups(_degenerate_links(xi_doublets))

        k_all = np.asarray(self.k_points)
        N_k_total = len(k_all)

        # ---- 2. Diamond |kx|+|ky| ≤ π = T_Q fundamental domain: interior weight 1, boundary (T_Q-paired) weight ½ ----
        _r1 = np.abs(k_all[:, 0]) + np.abs(k_all[:, 1])
        on_bdy_k = np.abs(_r1 - np.pi) < _BDY_TOL
        bdy_factor_k = np.where(on_bdy_k, 0.5, 1.0)
        mbz_mask = _r1 < np.pi + _BDY_TOL

        # ---- 3. Thermal weight for EVERY signed normal-state Kramers band ----
        f_doublets = _fermi_function(xi_doublets, self.kT)
        therm_raw = f_doublets * (1.0 - f_doublets) / self.kT  # (N_k, 6), energy-rank band labels

        # Grid-index -> array-index map for exact symmetry images on the full BZ grid.
        grid_step = 2.0 * np.pi / _NK
        ix_all = np.round((k_all[:, 0] + np.pi) / grid_step).astype(int) % _NK
        iy_all = np.round((k_all[:, 1] + np.pi) / grid_step).astype(int) % _NK
        idx_map = np.empty((_NK, _NK), dtype=np.int64)
        idx_map[ix_all, iy_all] = np.arange(N_k_total)

        ix_n = (-ix_all) % _NK
        iy_n = (-iy_all) % _NK

        # --- 4. Symmetry regime: is C4 an exact symmetry of the normal-state spectrum? ---
        # Decided from E(k) alone: with D2h-only orbits the C4-partner orbits (a,b)/(b,a) of a C4-symmetric spectrum tie, and the n_target truncation would keep one and drop the other (sample not C4-closed).
        ev_rot = ev_all[idx_map[iy_n, ix_all]]                          # spectrum at R·k,  R: (kx, ky) → (−ky, kx)
        symmetry_group = "D2h" if float(np.max(np.abs(ev_all - ev_rot))) > _C4_SPECTRAL_TOL else "D4h"

        if symmetry_group == "D4h":
            orbit_idx = np.stack([
                idx_map[ix_all, iy_all], idx_map[ix_n,   iy_all],
                idx_map[ix_all, iy_n  ], idx_map[ix_n,   iy_n  ],
                idx_map[iy_all, ix_all], idx_map[iy_n,   ix_all],
                idx_map[iy_all, ix_n  ], idx_map[iy_n,   ix_n  ],
            ], axis=1)
        else:
            orbit_idx = np.stack([
                idx_map[ix_all, iy_all], idx_map[ix_n,   iy_all],
                idx_map[ix_all, iy_n  ], idx_map[ix_n,   iy_n  ],
            ], axis=1)

        # Same band rank is followed under every exact normal-state symmetry.
        therm_sym = therm_raw[orbit_idx].mean(axis=1)  # (N_k, 6)
        # DOS represented by the complete AFM diamond before applying the finite thermal-shell threshold.
        full_mbz_band_mass = np.sum((bdy_factor_k * mbz_mask)[:, None] * therm_sym, axis=0)
        near_fs = therm_sym > (_FS_THERMAL_THRESHOLD / self.kT)
        fs_k_shell, fs_band_shell = np.where(near_fs & mbz_mask[:, None])
        
        if len(fs_k_shell) == 0:
            empty_pts = np.empty((0, 2), dtype=float)
            empty_i = np.empty(0, dtype=np.int64)
            empty_w = np.empty(0, dtype=float)
            result = (empty_pts, empty_pts.copy(), empty_i, empty_i.copy(), empty_w)
            return result

        # --- 5. Full-orbit grouping, now keyed by (canonical k, doublet) ---
        k_shell = k_all[fs_k_shell]
        if symmetry_group == "D4h":
            kx_c = np.maximum(np.abs(k_shell[:, 0]), np.abs(k_shell[:, 1]))
            ky_c = np.minimum(np.abs(k_shell[:, 0]), np.abs(k_shell[:, 1]))
        else:
            kx_c = np.abs(k_shell[:, 0])
            ky_c = np.abs(k_shell[:, 1])

        kx_q = np.round(kx_c / grid_step).astype(np.int64)
        ky_q = np.round(ky_c / grid_step).astype(np.int64)

        orbit_of_shell = {}
        for row, (b, qx, qy) in enumerate(zip(fs_band_shell, kx_q, ky_q)):
            oid = (int(qx), int(qy), int(b))
            orbit_of_shell.setdefault(oid, []).append(int(row))

        orbit_scores = [
            (float(np.mean(therm_sym[fs_k_shell[rows], band])), oid, rows)
            for oid, rows in orbit_of_shell.items()
            for band in (oid[2],)
        ]
        orbit_scores.sort(key=lambda x: -x[0])

        # --- 6. Stratified whole-orbit selection ---
        n_target = min(int(self.thermal_fs_nat_size), len(fs_k_shell))
        shell_state_w = bdy_factor_k[fs_k_shell] * therm_sym[fs_k_shell, fs_band_shell]
        full_band_mass = np.bincount(
            fs_band_shell, weights=shell_state_w, minlength=_N_BAND_GAP
        ).astype(float)
        active_bands = np.flatnonzero(full_band_mass > 0.0)
        raw_quota = n_target * full_band_mass / max(float(full_band_mass.sum()), 1e-300)
        band_quota = np.floor(raw_quota).astype(int)
        band_quota[active_bands] = np.maximum(band_quota[active_bands], 1)
        band_counts = np.bincount(fs_band_shell, minlength=_N_BAND_GAP)
        band_quota = np.minimum(band_quota, band_counts)

        # Largest-remainder apportionment, while giving every active doublet at least one row whenever the global cap permits it.
        while band_quota.sum() > n_target:
            reducible = active_bands[band_quota[active_bands] > 1]
            if len(reducible) == 0:
                break
            b = int(reducible[np.argmax(band_quota[reducible] - raw_quota[reducible])])
            band_quota[b] -= 1
        while band_quota.sum() < n_target:
            addable = active_bands[band_quota[active_bands] < band_counts[active_bands]]
            if len(addable) == 0:
                break
            b = int(addable[np.argmax(raw_quota[addable] - band_quota[addable])])
            band_quota[b] += 1

        selected_rows = []
        for band in active_bands:
            band_items = [item for item in orbit_scores if item[1][2] == int(band)]
            tie_blocks = []
            for item in band_items:
                if tie_blocks and abs(item[0] - tie_blocks[-1][0][0]) <= _FS_ORBIT_TIE_RTOL * max(abs(tie_blocks[-1][0][0]), 1e-300):
                    tie_blocks[-1].append(item)
                else:
                    tie_blocks.append([item])

            selected_band = []
            quota = int(band_quota[band])
            for block in tie_blocks:
                rows = [r for (_, _, row_list) in block for r in row_list]
                if len(selected_band) + len(rows) > quota and selected_band:
                    if len(selected_band) < 0.5 * quota:
                        selected_band.extend(rows)
                    break
                selected_band.extend(rows)
                if len(selected_band) >= quota:
                    break
            if not selected_band and band_items:
                selected_band = list(band_items[0][2])
            selected_rows.extend(selected_band)

        selected_rows = np.asarray(sorted(set(selected_rows)), dtype=np.int64)
        fs_idx = fs_k_shell[selected_rows]
        fs_band_idx = fs_band_shell[selected_rows]
        fs_pts = k_all[fs_idx]
        n_sel = len(fs_pts)

        # --- 7. Hellmann-Feynman velocities averaged over the complete active multiplet. ---
        # If g doublets are unresolved, use (1/2g) Tr[P_G dH/dk], which is invariant under arbitrary U(2g) rotations of the eigensolver frame.
        dk = min(1e-3, max(1e-5, grid_step / 10.0))
        kx, ky = fs_pts[:, 0], fs_pts[:, 1]
        H_buf_p = np.empty((n_sel, _N_BDG, _N_BDG), dtype=complex)
        H_buf_m = np.empty((n_sel, _N_BDG, _N_BDG), dtype=complex)

        Hp_x = vbdg._build_H_stack(np.column_stack((kx + dk, ky)), M, Q, np.zeros(_N_DELTA, dtype=complex), Quad67, mu, g_t, g_J, out=H_buf_p).copy()
        Hm_x = vbdg._build_H_stack(np.column_stack((kx - dk, ky)), M, Q, np.zeros(_N_DELTA, dtype=complex), Quad67, mu, g_t, g_J, out=H_buf_m).copy()
        dH_dkx = (Hp_x[:, :2*_N_ORB, :2*_N_ORB] - Hm_x[:, :2*_N_ORB, :2*_N_ORB]) / (2.0 * dk)

        Hp_y = vbdg._build_H_stack(np.column_stack((kx, ky + dk)), M, Q, np.zeros(_N_DELTA, dtype=complex), Quad67, mu, g_t, g_J, out=H_buf_p).copy()
        Hm_y = vbdg._build_H_stack(np.column_stack((kx, ky - dk)), M, Q, np.zeros(_N_DELTA, dtype=complex), Quad67, mu, g_t, g_J, out=H_buf_m).copy()
        dH_dky = (Hp_y[:, :2*_N_ORB, :2*_N_ORB] - Hm_y[:, :2*_N_ORB, :2*_N_ORB]) / (2.0 * dk)

        vF_x = np.empty(n_sel, dtype=float)
        vF_y = np.empty(n_sel, dtype=float)
        for i, (krow, band) in enumerate(zip(fs_idx, fs_band_idx)):
            group = next(group for group in groups_k[int(krow)] if int(band) in group)
            cols = np.asarray([2 * ib + j for ib in group for j in (0, 1)], dtype=int)
            U_group = U_particle[int(krow)][:, cols]
            d = len(cols)
            vF_x[i] = float(np.trace(U_group.conj().T @ dH_dkx[i] @ U_group).real / d)
            vF_y[i] = float(np.trace(U_group.conj().T @ dH_dky[i] @ U_group).real / d)
        vF_vec = np.column_stack((vF_x, vF_y))

        # --- 8. Integration weights, renormalise each doublet separately ---
        dA = grid_step ** 2
        therm_sel = bdy_factor_k[fs_idx] * therm_sym[fs_idx, fs_band_idx]
        full_band_weight = full_band_mass * dA
        selected_band_weight = np.bincount(fs_band_idx, weights=therm_sel, minlength=_N_BAND_GAP) * dA
        scale_band = np.divide(
            full_band_weight, selected_band_weight,
            out=np.ones_like(full_band_weight),
            where=selected_band_weight > 1e-30,
        )
        weights = therm_sel * dA / _BZ_NORM * scale_band[fs_band_idx]

        # --- 9. Diagnostics ---
        if verbose and n_sel > 0:
            h_breaks_C4 = bool(abs(self.p.Delta_B1g_static) > _SYM_THRESH or abs(Q) > _SYM_THRESH)
            print(f"[FS-SYM] orbit group (spectrum)={symmetry_group}  explicit C4-breaker in H={'yes' if h_breaks_C4 else 'no'}  "
                f"Δ_B1g={abs(self.p.Delta_B1g_static):+.3e}  |Q|={abs(Q):.3e}")
            print(f"[FS-SYM] states={n_sel}  unique-k={len(np.unique(fs_idx))}  shell-states={len(fs_k_shell)}  cap={self.thermal_fs_nat_size}")

            band_fraction = full_band_weight / max(float(full_band_weight.sum()), 1e-300)
            band_coverage = np.divide(
                selected_band_weight, full_band_weight,
                out=np.zeros_like(full_band_weight), where=full_band_weight > 0.0
            )
            shell_fraction_by_band = np.divide(
                full_band_mass, full_mbz_band_mass,
                out=np.zeros_like(full_band_mass), where=full_mbz_band_mass > 0.0
            )
            print("[FS-DOS] shell fraction by Kramers doublet: " + " ".join(
                f"D{b}={100.0 * band_fraction[b]:.2f}%" for b in range(_N_BAND_GAP)
            ))
            print("[FS-DOS] thermal threshold retention by doublet: " + " ".join(
                f"D{b}={100.0 * shell_fraction_by_band[b]:.1f}%" for b in range(_N_BAND_GAP)
            ))
            print("[FS-DOS] raw sample coverage of shell by doublet: " + " ".join(
                f"D{b}={100.0 * band_coverage[b]:.1f}%" for b in range(_N_BAND_GAP)
            ))
            kramers_split = float(np.max(np.abs(xi_all.reshape(len(self.k_points), _N_BAND_GAP, 2)[:, :, 0] - xi_all.reshape(len(self.k_points), _N_BAND_GAP, 2)[:, :, 1])))
            print(f"[FS-DOS] max Kramers splitting={kramers_split:.3e} eV")
            print(f"[FS-DOS] shell retains {100.0 * full_band_mass.sum() / max(float(full_mbz_band_mass.sum()), 1e-300):.2f}% of the full diamond thermal weight; sample renormalisation target is the shell, not the entire BZ")

            _bdy_sel = on_bdy_k[fs_idx]
            tq_spec_dev = float(np.max(np.abs(ev_all - ev_all[idx_map[(ix_all + _HALF_NK) % _NK, (iy_all + _HALF_NK) % _NK]])))
            print(f"[FS-SYM] T_Q: {int(_bdy_sel.sum())}/{n_sel} boundary rows (paired, weight ½) carry {100.0 * float(np.sum(weights[_bdy_sel])) / max(float(np.sum(weights)), 1e-300):.1f}% of the weight  max|E(k)-E(k+Q)|={tq_spec_dev:.2e} eV")
            if tq_spec_dev > 1e-8:
                print("[FS-WARN] the normal-state spectrum is not T_Q-invariant — the T_Q fundamental-domain weights are not valid.")

            phi_d_fs = np.cos(fs_pts[:, 0]) - np.cos(fs_pts[:, 1])
            s_norm = float(np.sum(weights))
            if s_norm > 0.0:
                avg_d = float(np.dot(weights, phi_d_fs) / s_norm)
                avg_px = float(np.dot(weights, np.sin(fs_pts[:, 0])) / s_norm)
                avg_py = float(np.dot(weights, np.sin(fs_pts[:, 1])) / s_norm)
                denom = np.sqrt(np.sum(weights) * np.sum(weights * phi_d_fs ** 2))
                S_sd = float(np.sum(weights * phi_d_fs) / denom) if denom > 0.0 else 0.0
                print(f"[FS-SYM] <phi_d>={avg_d:+.3e}  <sin kx>={avg_px:+.3e}  <sin ky>={avg_py:+.3e}  S_sd={S_sd:+.3e}")
                
                # Odd moments: D2h-odd in both regimes → must cancel exactly.
                if max(abs(avg_px), abs(avg_py)) > 1e-10:
                    print("[FS-WARN] D2h-odd moment did not cancel — check orbit closure / grid indexing.")
                # S_sd: only required to vanish in the D4h regime.
                if symmetry_group == "D4h" and abs(S_sd) > 1e-10:
                    print("[FS-WARN] D4h regime but S_sd != 0 — check D4h orbit closure.")

            w_max = float(np.max(weights))
            w_med = float(np.median(weights))
            if w_med > 0.0 and w_max > 5.0 * w_med:
                top_k = min(5, n_sel)
                top_idx = np.argsort(weights)[::-1][:top_k]
                pts_str = "  ".join(
                    f"k=({fs_pts[i, 0]:+.3f},{fs_pts[i, 1]:+.3f}) D{fs_band_idx[i]} w={weights[i]:.3e}"
                    for i in top_idx)
                print(f"[FS-WARN] dominant FS weight: w_max/w_median={w_max / w_med:.1f}x  top: {pts_str}")

        # --- 10. Cache ---
        result = (fs_pts, vF_vec, fs_idx, fs_band_idx, weights)
        if store_cache:
            if self._fs_cache_dict is None:
                self._fs_cache_dict = {}
            if len(self._fs_cache_dict) >= 32:
                self._fs_cache_dict.pop(next(iter(self._fs_cache_dict)))
            self._fs_cache_dict[_cache_key_vals] = result
        return result

class VectorizedBdG:
    def __init__(self, solver: 'RMFT_Solver'):
        self.solver    = solver
        self._H_stack  = np.zeros((solver.N_k, _N_BDG, _N_BDG), dtype=complex)  # SCF grid buffer
        self.Z_afm_eff = solver.p.Z_afm_eff  # q_AFM-consistent A1g coupling multiplier (includes J2, J3)
        self.g_Eg2     = solver.p.g_Eg2
        self.t_prime   = solver.p.t_prime
        self.t_dprime  = solver.p.t_dprime
        self.M_stag_nambu_channels = solver.M_stag_nambu_channels
    
    def _build_H_stack(self, kpts: np.ndarray, M: np.ndarray, Q: float, Delta_vec: np.ndarray, Quad67: np.ndarray, mu: float, g_t: float, g_J: float, out: Optional[np.ndarray] = None, Q_Eg2: float = 0.0) -> np.ndarray:
        """
        Build the (N, 24, 24) BdG Hamiltonian stack for an arbitrary kpts array.

        24×24 Nambu basis: [Part_A(0:6), Part_B(6:12), Hole_A(12:18), Hole_B(18:24)], each sub-block in the FULL [6↑, 6↓, 7ₐ↑, 7ₐ↓, 7ᵦ↑, 7ᵦ↓] orbital basis
        (no downfolding; all three Kramers doublets fully dynamical). The gap is a fixed orbital-space tensor, independent of the normal-state eigensolver gauge.

        ┌──────────────┬──────────────────────────────┐
        │  H_A   T_AB  │  D_s        D_bond            │  Part_A, Part_B
        │  T_AB† H_B   │  D_bond     D_s               │
        ├──────────────┼──────────────────────────────┤
        │  D_s†  D_bond†│ −H_A*      −T_AB†            │  Hole_A, Hole_B
        │  D_bond† D_s† │ −T_AB*     −H_B*             │
        └──────────────┴──────────────────────────────┘

        Delta_vec contains six independent orbital pair blocks, each resolved by four independent Kramers-matrix components and the 66 harmonics.
        Quad67 remains the two-block particle-hole quadrupole source: 7a and 7b.

        D_bond packs the inter-sublattice (nn_AB) symmetry channels (es, d, px, py); the same-sublattice bond channels (g, px2, py2: kind 'nnn_*') are written
        ONLY into the A–A / B–B PAIRING blocks together with the on-site D_s.

        Fermion antisymmetry, Δ_ij(k) = -Δ_ji(-k):
        EVEN-in-k channels use the antisymmetric full-index structure; ODD-in-k channels use the symmetric full-index structure.

        Hole-block convention (k → −k):
        The hole blocks are −H_part(−k)^*. Since even parts satisfy f(−k)=f(k) and odd parts satisfy f(−k)=−f(k), the ODD contributions enter the hole block with the
        OPPOSITE sign of the particle block.
        """
        N = len(kpts)
        solver = self.solver

        if out is None:
            H = np.zeros((N, _N_BDG, _N_BDG), dtype=complex)
        else:
            H = out
            H[:] = 0.0 + 0.0j

        # --- Hopping and exchange ---
        tx_b, ty_b = solver.p.effective_hopping_anisotropic(Q)
        # (T_x(Q), T_y(Q)): the 6×6 NN-hopping operators in the Γ6⊕Γ7a⊕Γ7b basis. The Slater–Koster orbital weights are Q-independent; Q enters through the distance laws.
        Tx_op, Ty_op = tx_b * solver.p.hop_Wpi_x + solver.p.hop_Tdd_x, ty_b * solver.p.hop_Wpi_y + solver.p.hop_Tdd_y      # ligand-mediated (Q-dependent) + direct dd (Q-independent)
        
        J_A1g_tensor = solver.p.exchange_weiss_tensor(Q, g_J, solver.p.M_axis)
        _, J_B1g_scalar = solver.p.exchange_channels(Q, g_J)

        # --- Local Hamiltonians (A/B sublattice), full 6×6 (Γ6⊕Γ7a⊕Γ7b) ---
        H_A = solver.build_local_hamiltonian_for_bdg(+1.0, M, J_A1g_tensor, mu, self.Z_afm_eff)
        H_B = solver.build_local_hamiltonian_for_bdg(-1.0, M, J_A1g_tensor, mu, self.Z_afm_eff)

        # --- k-dependent quantities ---
        _kx = kpts[:, 0]
        _ky = kpts[:, 1]
        beta_k = solver.p.wave_function_weight(tx_b, ty_b, _kx, _ky)

        # --- Local JT coupling (β_k-weighted) ---
        H_JT_loc = (solver.g_JT_bare * Q * solver.B1g_op).astype(complex)
        H_JT_k = beta_k[:, None, None] * H_JT_loc[None, :, :]

        # --- Form-factor matrix on the current k-points (needed for both the NN-bond and the NNN-bond TRW) ---
        if N == solver.N_k and (kpts is solver.k_points or np.array_equal(kpts, solver.k_points)):
            Phi_irrep_k_here = solver.Phi_irrep_k
        else:
            Phi_irrep_k_here = _pairing_basis_matrix(_kx, _ky)

        # --- Eg,2 distortion: UNIFORM across sublattices ---
        H_Eg2 = (self.g_Eg2 * Q_Eg2) * solver.Eg2_op

        # --- 2nd/3rd-neighbor (t', t'') dispersion ---
        _disp_nnn = (-4.0 * g_t * self.t_prime * np.cos(_kx) * np.cos(_ky) - 2.0 * g_t * self.t_dprime * (np.cos(2.0 * _kx) + np.cos(2.0 * _ky)))
        H_nnn_k = _disp_nnn[:, None, None] * np.eye(_N_ORB, dtype=complex)[None, :, :]

        # --- Same-sublattice (NNN / 3NN) transverse Weiss field ---
        # Split even (parity +1) / odd (parity -1): the odd part flips sign under k → −k.
        H_TRW_nnn_even = np.zeros((N, _N_ORB, _N_ORB), dtype=complex)
        H_TRW_nnn_odd  = np.zeros((N, _N_ORB, _N_ORB), dtype=complex)
        for i_irr, _name in enumerate(_IRREP_NAMES):
            if not _is_nnn_bond(_name):
                continue
            _s_trw = float(solver.p.trw_irrep_scale[i_irr])          # bond-class weight (t_δ/t)² of this channel
            Quad67a_nnn = _s_trw * Quad67[_IDX_7A_ARR[i_irr]]
            Quad67b_nnn = _s_trw * Quad67[_IDX_7B_ARR[i_irr]]
            if Quad67a_nnn == 0 and Quad67b_nnn == 0:
                continue
            TRW_weight_nnn = np.zeros((_N_ORB, _N_ORB), dtype=complex)
            TRW_weight_nnn[0:2, 2:4] = Quad67a_nnn * J_B1g_scalar[0]
            TRW_weight_nnn[2:4, 0:2] = np.conj(Quad67a_nnn) * J_B1g_scalar[0]
            TRW_weight_nnn[0:2, 4:6] = Quad67b_nnn * J_B1g_scalar[1]
            TRW_weight_nnn[4:6, 0:2] = np.conj(Quad67b_nnn) * J_B1g_scalar[1]
            Quad67_nnn_matrix = solver.B1g_offdiag * TRW_weight_nnn
            contribution = _trw_form_factor(_name, i_irr, Phi_irrep_k_here)[:, None, None] * Quad67_nnn_matrix[None, :, :]
            if _IRREP_PARITY[_name] > 0:
                H_TRW_nnn_even += contribution
            else:
                H_TRW_nnn_odd += contribution

        # --- Particle and hole diagonal blocks ---
        H_part_0_base = H_A + H_Eg2 + H_JT_k - H_TRW_nnn_even - H_TRW_nnn_odd + H_nnn_k
        H_part_1_base = H_B + H_Eg2 + H_JT_k + H_TRW_nnn_even + H_TRW_nnn_odd + H_nnn_k

        H[:, 0:_N_ORB, 0:_N_ORB] = H_part_0_base
        H[:, _N_ORB:2*_N_ORB, _N_ORB:2*_N_ORB] = H_part_1_base

        # Hole-diagonal blocks: −H_part(−k)^*. EVEN pieces keep their sign, ODD pieces flip.
        H_part_0_even = H_A + H_Eg2 + H_JT_k - H_TRW_nnn_even + H_nnn_k
        H_part_1_even = H_B + H_Eg2 + H_JT_k + H_TRW_nnn_even + H_nnn_k
        H_part_0_odd = -H_TRW_nnn_odd
        H_part_1_odd = +H_TRW_nnn_odd

        H[:, 2*_N_ORB:3*_N_ORB, 2*_N_ORB:3*_N_ORB] = -np.conj(H_part_0_even) + np.conj(H_part_0_odd)
        H[:, 3*_N_ORB:_N_BDG, 3*_N_ORB:_N_BDG] = -np.conj(H_part_1_even) + np.conj(H_part_1_odd)

        # --- Inter-sublattice transverse Weiss field, every NN-bond irrep (es, d, px, py) ---
        # Kept split into an EVEN part (es, d) and an ODD part (px, py): both are fine in the PARTICLE block (Hermiticity alone governs it), but the hole block below needs them with opposite signs.
        H_TRW_AB_even = np.zeros((N, _N_ORB, _N_ORB), dtype=complex)
        H_TRW_AB_odd  = np.zeros((N, _N_ORB, _N_ORB), dtype=complex)
        for i_irr, _name in enumerate(_IRREP_NAMES):
            if not _is_nn_bond(_name):       # TRW lives on inter-sublattice (NN-type) bonds only
                continue
            _s_trw = float(solver.p.trw_irrep_scale[i_irr])
            Quad67a_bond = _s_trw * Quad67[_IDX_7A_ARR[i_irr]]
            Quad67b_bond = _s_trw * Quad67[_IDX_7B_ARR[i_irr]]
            TRW_weight_bond = np.zeros((_N_ORB, _N_ORB), dtype=complex)
            TRW_weight_bond[0:2, 2:4] = Quad67a_bond * J_B1g_scalar[0]
            TRW_weight_bond[2:4, 0:2] = np.conj(Quad67a_bond) * J_B1g_scalar[0]
            TRW_weight_bond[0:2, 4:6] = Quad67b_bond * J_B1g_scalar[1]
            TRW_weight_bond[4:6, 0:2] = np.conj(Quad67b_bond) * J_B1g_scalar[1]
            Quad67_bond_inter_matrix = solver.B1g_offdiag * TRW_weight_bond
            # σd-partner form factor (Σ_δ η_δ c_δ e^{ik·δ}) for A1g/B1g channels, own form factor otherwise
            contribution = _trw_form_factor(_name, i_irr, Phi_irrep_k_here)[:, None, None] * Quad67_bond_inter_matrix[None, :, :]
            if _IRREP_PARITY[_name] > 0:
                H_TRW_AB_even += contribution
            else:
                H_TRW_AB_odd += contribution

        H_AB_even = _build_H_AB_block(_kx, _ky, Tx_op, Ty_op, g_t) + H_TRW_AB_even   # (N,6,6): orbital-selective hopping (even) + even-parity TRW
        H_AB_odd  = H_TRW_AB_odd                                                     # odd-parity (px, py) TRW only
        H_AB = H_AB_even + H_AB_odd

        H_AB_T = H_AB.transpose(0, 2, 1)

        # Particle sector: A→B is H_AB, B→A is its conjugate transpose (Hermiticity at fixed k; parity-independent)
        H[:, 0:_N_ORB, _N_ORB:2*_N_ORB] += H_AB
        H[:, _N_ORB:2*_N_ORB, 0:_N_ORB] += np.conj(H_AB_T)

        # Hole sector needs H_AB evaluated at -k: the EVEN part reuses H_AB_even(k), while the ODD part flips sign under k->-k 
        H_AB_even_T = H_AB_even.transpose(0, 2, 1)
        H_AB_odd_T  = H_AB_odd.transpose(0, 2, 1)
        H[:, 2*_N_ORB:3*_N_ORB, 3*_N_ORB:_N_BDG] += -np.conj(H_AB_even) + np.conj(H_AB_odd)
        H[:, 3*_N_ORB:_N_BDG, 2*_N_ORB:3*_N_ORB] += -H_AB_even_T + H_AB_odd_T
        
        # Cooper pairing operator in the common fixed orbital basis.  These are
        # the same templates used by the full-BZ Cooper metric and anomalous source.
        Dfixed = _delta_branch_view(Delta_vec)
        templates = _pairing_templates(solver.p.pair7b_basis)
        Delta_asym = np.einsum('bch,kh,bchij->kij', Dfixed, Phi_irrep_k_here, templates, optimize=True)

        H[:, 0:2*_N_ORB, 2*_N_ORB:_N_BDG] = Delta_asym
        H[:, 2*_N_ORB:_N_BDG, 0:2*_N_ORB] = Delta_asym.conj().transpose(0, 2, 1)

        # Final Hermitian symmetrization (numerical cleanup against roundoff).
        H[:] = 0.5 * (H + H.conj().transpose(0, 2, 1))
        return H

    def compute_channel_staggered_magnetizations(self, Q: float, Delta_vec: np.ndarray, mu: float, ev: np.ndarray, ec: np.ndarray) -> np.ndarray:
        """
        BdG staggered moments ⟨O_d⟩ of the _N_MOM static order parameters: the Γ6, Γ7a, Γ7b intradoublet S^{M_axis} blocks
        (the channels orthogonally partition the 6 orbitals, so their sum is the intradoublet S^{M_axis}_stag trace) and the interdoublet S^{M_axis}.
        """
        solver = self.solver
        fn = _fermi_function(ev, solver.kT)
        M_obs = np.zeros(_N_MOM)
        for c in range(_N_MOM):
            diag_qp = np.einsum('kan,ab,kbn->kn', ec.conj(), self.M_stag_nambu_channels[c], ec).real
            exp_k = np.einsum('kn,kn->k', diag_qp, fn)
            M_obs[c] = float(np.dot(solver.k_weights, exp_k)) / 4.0
        return M_obs

    def gap_map_raw(self, M: np.ndarray, Q: float, Delta_vec: np.ndarray, Quad67: np.ndarray, mu: float, g_t: float, g_J: float, g_Delta_s: float, g_Delta_ad: float, g_Delta_bd: float, vertex_cache: dict, band_frames: np.ndarray) -> np.ndarray:
        """Pure physical gap map Delta -> V·anom(Delta) with a FROZEN vertex (no seed guiding, EMA, mixing or jump limiter).

        Used for the Arnoldi analysis of the true linear mode and for the amplitude fixed-point search.  The
        odd-harmonic diagonal EMA of V used inside compute_gap_eq_vectorized is not applied (raw frozen vertex).
        """
        solver = self.solver
        ev, ec = np.linalg.eigh(self._build_H_stack(solver.k_points, M, Q, np.asarray(Delta_vec, dtype=complex), Quad67, mu, g_t, g_J))
        parts = _compute_pair_correlator(solver.k_weights, solver.Phi_irrep_k, ev, ec, solver.kT, Delta_vec, g_Delta_s, g_Delta_ad, g_Delta_bd, solver.p.pair7b_basis, band_frames, g_t=g_t, return_parts=True)
        anom = np.asarray(parts['total'], dtype=complex).reshape(_N_GAP_BRANCHES, _N_BRANCH_IRREP)
        V = np.asarray(vertex_cache['V_irrep_branch'], dtype=complex)
        g_blk = _block_gutzwiller_branch_vectors(g_Delta_s, g_Delta_ad, g_Delta_bd, g_t)
        out = np.zeros_like(anom)
        for b in range(_N_GAP_BRANCHES):
            ratio = np.sqrt(np.outer(g_blk[b], 1.0 / np.maximum(g_blk[b], 1e-12)))
            out[b] = (V[b] * ratio) @ anom[b]
        return out.reshape(-1)

    def compute_gap_eq_vectorized(self, target_doping: float, M: np.ndarray, Q: float, Delta_vec: np.ndarray, Quad67: np.ndarray, mu: float, t_eff: float, g_t: float, g_J: float, g_Delta_s: float, g_Delta_ad: float, g_Delta_bd: float, Gamma_tau: float, V_JT_corr: float, V_cap: float, det_afm_sc: float, solve_state: '_SolveState', ev: np.ndarray, ec: np.ndarray, vertex_cache: dict = None, verbose: bool = False) -> Tuple[np.ndarray, dict]:
        """Self-consistent nonlinear gap map in the fixed orbital (branch, Kramers matrix, harmonic) basis.

        Delta[b,c,i] is one of four independent 2x2 Kramers-matrix components in one of
        the independent orbital pair blocks. The full anomalous orbital matrix is contracted directly with these templates.
        """
        solver = self.solver
        staleness = (
            not isinstance(vertex_cache, dict)
            or float(np.max(np.abs(M - vertex_cache['M']))) > _M_THR_REL * max(float(np.sqrt(abs(det_afm_sc))), 1e-8)
            or abs(Q - vertex_cache['Q']) > _Q_THR_REL
            or (det_afm_sc * vertex_cache.get('det_afm_current', det_afm_sc)) < 0.0
            or abs(V_JT_corr - vertex_cache['V_JT_corr']) > 1e-2 * max(abs(V_JT_corr), 1e-12)
            or (Quad67 is not None and float(np.max(np.abs(Quad67 - np.asarray(vertex_cache.get('Quad67', np.zeros(_N_QUAD67)), dtype=complex))))
                > 0.02 * max(float(np.max(np.abs(Quad67))), 0.05))     # Ξ moved: the normal state the vertex is built on moved with it
        )
        if staleness:
            vertex_cache = solver.compute_pairing_kernel_and_build_cache(target_doping, M, Q, Quad67, mu, g_t, g_J, Gamma_tau, V_JT_corr, V_cap, det_afm_sc=det_afm_sc)
        
        H0 = self._build_H_stack(solver.k_points, M, Q, np.zeros(_N_DELTA, dtype=complex), Quad67, mu, g_t, g_J)
        band_frames = _normal_band_frames_from_bdg(H0)
        anom_parts = _compute_pair_correlator(solver.k_weights, solver.Phi_irrep_k, ev, ec, solver.kT, Delta_vec, g_Delta_s, g_Delta_ad, g_Delta_bd, solver.p.pair7b_basis, band_frames, g_t=g_t, return_parts=True)
        anom = np.asarray(anom_parts['total'], dtype=complex).reshape(_N_GAP_BRANCHES, _N_BRANCH_IRREP)

        V_by_branch = np.asarray(vertex_cache['V_irrep_branch'], dtype=complex).copy()
        Vdiag_raw = np.diagonal(V_by_branch, axis1=1, axis2=2).real.copy()

        if solve_state is not None:
            if solve_state.V_irrep_ema is None or np.asarray(solve_state.V_irrep_ema).shape != Vdiag_raw.shape:
                solve_state.V_irrep_ema = Vdiag_raw.copy()
            else:
                prev = np.asarray(solve_state.V_irrep_ema, dtype=float)
                new_diag = prev.copy()
                kick_boost = 2.0 if solve_state._ema_kick_pending else 1.0
                for branch in range(_N_GAP_BRANCHES):
                    for idx, h in enumerate(_PAIR_BRANCH_HARMONIC):
                        name = _IRREP_NAMES[h]
                        if _IRREP_PARITY[name] > 0:
                            new_diag[branch, idx] = Vdiag_raw[branch, idx]
                            continue
                        flipped = (Vdiag_raw[branch, idx] * prev[branch, idx] < 0.0
                                   and abs(prev[branch, idx]) > _V_PREV_SIGN_FLOOR)
                        if flipped and Vdiag_raw[branch, idx] < 0.0:
                            ratio = abs(det_afm_sc) / max(_DET_SIGN_FLIP_SCALE, 1e-12)
                            weight = _EMA_NEW_WEIGHT * (
                                _EMA_SIGN_FLIP_W_MIN + (1.0 - _EMA_SIGN_FLIP_W_MIN) /
                                (1.0 + math.exp(-_EMA_SIGN_FLIP_SLOPE * (ratio - 0.5))))
                        else:
                            weight = min(_EMA_NEW_WEIGHT * kick_boost, 1.0)
                        new_diag[branch, idx] = (
                            (1.0 - weight) * prev[branch, idx]
                            + weight * Vdiag_raw[branch, idx])
                solve_state._ema_kick_pending = False
                solve_state.V_irrep_ema = new_diag
            for branch in range(_N_GAP_BRANCHES):
                for idx, h in enumerate(_PAIR_BRANCH_HARMONIC):
                    if _IRREP_PARITY[_IRREP_NAMES[h]] < 0:
                        V_by_branch[branch, idx, idx] = solve_state.V_irrep_ema[branch, idx]
            odd_idx = np.asarray([i for i, h in enumerate(_PAIR_BRANCH_HARMONIC) if _IRREP_PARITY[_IRREP_NAMES[h]] < 0], dtype=int)
            if odd_idx.size:
                solve_state.ema_gap = float(np.max(np.abs(solve_state.V_irrep_ema[:, odd_idx] - Vdiag_raw[:, odd_idx]))) / max(float(np.max(np.abs(Vdiag_raw))), 1e-12)
            else:
                solve_state.ema_gap = 0.0

        g_blk = _block_gutzwiller_branch_vectors(g_Delta_s, g_Delta_ad, g_Delta_bd, g_t)
        D_raw = np.zeros_like(anom)
        ratios = tuple(np.sqrt(np.outer(g_blk[b], 1.0 / np.maximum(g_blk[b], 1e-12))) for b in range(_N_GAP_BRANCHES))
        for branch in range(_N_GAP_BRANCHES):
            D_raw[branch] = (V_by_branch[branch] * ratios[branch]) @ anom[branch]

        # A separate normalized eigenmode seeds each branch in its own psi-Gram metric.
        seed_dirs = np.asarray(vertex_cache['frac_seed_signed_branch'], dtype=complex).copy()
        branch_lambda = np.asarray(vertex_cache['lambda_lin_max_by_branch'], dtype=float)
        branch_sector = np.asarray(vertex_cache['leading_sector_by_branch'], dtype=int)
        branch_vraw = np.asarray(vertex_cache['sector_vraw_branch'], dtype=complex)
        for branch in range(_N_GAP_BRANCHES):
            if np.linalg.norm(seed_dirs[branch]) < 1e-14:
                si = int(branch_sector[branch])
                if si >= 0:
                    seed_dirs[branch] = branch_vraw[branch, si]
            seed_norm = float(np.linalg.norm(seed_dirs[branch]))
            if seed_norm > 0.0:
                seed_dirs[branch] /= seed_norm

        lambda_max = float(vertex_cache['lambda_lin_max'])
        D_out = np.zeros_like(D_raw)
        for branch in range(_N_GAP_BRANCHES):
            raw_norm = float(np.linalg.norm(D_raw[branch]))
            seed_norm = float(np.linalg.norm(seed_dirs[branch]))
            lambda_b = max(float(branch_lambda[branch]), 0.0)
            seed_value = float(max(
                _BCS_SEED_FRACTION * t_eff * np.exp(-1.0 / max(lambda_b, 0.1)),
                _DELTA_ABS_FLOOR))
            if raw_norm < _QQ_DELTA_THRESH:
                if seed_norm > 1e-14 and branch_lambda[branch] > 0.0:
                    D_out[branch] = seed_value * seed_dirs[branch]
                continue
            if seed_norm <= 1e-14 or branch_lambda[branch] <= 0.0:
                D_out[branch] = D_raw[branch]
                continue
            guide = seed_dirs[branch].copy()
            if np.vdot(D_raw[branch], guide).real < 0.0:
                guide *= -1.0
            decay = (math.exp(-raw_norm / (_KERNEL_BLEND_DECAY * max(seed_value, _DELTA_ABS_FLOOR)))
                     if _KERNEL_BLEND_DECAY > 0.0 else 1.0)
            alpha = _ALPHA_MIX_2X2 * decay
            phase = np.divide(D_raw[branch], np.abs(D_raw[branch]),
                              out=np.ones(_N_BRANCH_IRREP, dtype=complex),
                              where=np.abs(D_raw[branch]) > 1e-30)
            guided = raw_norm * guide
            mag = ((1.0 - alpha) * np.maximum(np.abs(D_raw[branch]),
                                              _KERNEL_DIR_MIN_FRAC * decay * np.abs(guided))
                   + alpha * np.abs(guided))
            D_out[branch] = mag * phase

        # Jump limiter is applied branch-wise, with the old total gap as scale.
        cap = _DELTA_JUMP_CAP
        if det_afm_sc < 0.0:
            depth = float(np.clip(abs(det_afm_sc) / max(_RPA_DET_WARN, 1e-6), 0.0, _DET_DEPTH_CAP))
            cap = max(_JUMP_CAP_FLOOR, cap * math.exp(-_DET_JUMP_HALF_SCALE * depth))

        ceiling = max(cap * np.linalg.norm(_delta_branch_view(Delta_vec)), _DELTA_ABS_FLOOR)
        for branch in range(_N_GAP_BRANCHES):
            branch_norm = float(np.linalg.norm(D_out[branch]))
            if branch_norm > ceiling:
                D_out[branch] *= ceiling / branch_norm

        if verbose:
            _scf_log("PAIR-DIAG", f"  fixed-orbital gap map: N_branch={_N_GAP_BRANCHES}  N_Kramers={_N_PAIR_COMPONENTS}  N_harmonic={_N_IRREP}  N_Delta={_N_DELTA}")
            _scf_log("PAIR-DIAG", f"  λ_pair(gΔ)={lambda_max:+.6f}  ||Δ_out||={np.linalg.norm(D_out):.4e}")
            si_b1g = _PAIR_SECTORS.index((1, 1, 1))
            _lead_b = int(vertex_cache['leading_branch'])
            csp, cjt, ccx = (float(x) for x in vertex_cache['sector_C_branch'][_lead_b, si_b1g])
            lb1g = float(vertex_cache['sector_sd_lambda_branch'][_lead_b, si_b1g, 1])
            if not np.isfinite(lb1g):
                lb1g = float(vertex_cache['sector_lambda_branch'][_lead_b, si_b1g])
            _scf_log("PAIR-DIAG", f"  B1g (p,mx,my)=(+1,+1,+1), sigma_d-odd: λ={lb1g:+.6f} spin={csp:+.6f} JT={cjt:+.6f} cross={ccx:+.6f}")
            _scf_log("PAIR-DIAG", f"  JT-only B1g FS-kernel eigenvalue={vertex_cache['lambda_JT_B1g_full']:+.6f}")
            if vertex_cache.get('uncovered_sector') is not None and vertex_cache.get('lambda_uncovered_exceeds'):
                _scf_log("PAIR-DIAG", f"  ⚠ strongest full-FS sector {_pair_sector_label(vertex_cache['uncovered_sector'])} is not resolved by the fixed-orbital pair library")
            _xi_fs = vertex_cache.get('xi_normal')
            _fs_idx = vertex_cache.get('fs_idx')
            if _xi_fs is not None and _fs_idx is not None:
                _xi_fs = np.asarray(_xi_fs)[np.asarray(_fs_idx, dtype=int)]
            _spl = _interband_splitting_report(anom_parts, D_out, _xi_fs, solver.kT)
            _scf_log("GAP-DIAG", "  intraband share of |Δ|²: " + ", ".join(
                "%s %.1f%%" % (lab, 100.0 * _spl['intraband_frac'][i])
                for i, lab in enumerate(_PAIR_BRANCH_NAMES)))
            _scf_log("GAP-DIAG", "  interband level splittings (eV): median %.4f, p10 %.4f, kT %.4f "
                     "(interband share %.1f%%)"
                     % (_spl['split_median'], _spl['split_p10'], solver.kT,
                        100.0 * _spl['interband_frac']))
            if _spl['split_median'] > 3.0 * solver.kT:
                _scf_log("GAP-DIAG", "  ⚠ the interband splittings exceed 3·kT: the interband part of the "
                         "source is NOT in the logarithmic regime and is suppressed like T²/Δ²")
            for b, label in enumerate(_PAIR_BRANCH_NAMES):
                by_component = np.linalg.norm(D_out[b].reshape(_N_PAIR_COMPONENTS, _N_IRREP), axis=1)
                _scf_log("GAP-DIAG", f"  {label} Kramers components: " + ", ".join(
                    f"{name}={value:.3e}" for name, value in zip(_PAIR_COMPONENT_NAMES, by_component)))
            for _ln in self.lambda_channel_decomposition(Q, vertex_cache):
                _scf_log("SECTOR", _ln)

        return _delta_pack(D_out.reshape(_N_GAP_BRANCHES, _N_PAIR_COMPONENTS, _N_IRREP)), vertex_cache

    def lambda_channel_decomposition(self, Q: float, cache: dict, kmax: int = 3) -> List[str]:
        """Report eigenvalues and channel content in every (p,mx,my) sector.

        lambda, lambda2, C and the sigma_d split come from the (branch independent) sector kernel; the channel content is taken from the pair branch that
        carries the sector best, and `resolved` is the library coverage of the whole leading eigen-subspace summed over all orbital pair blocks."""
        names = _PAIR_BRANCH_NAMES
        lead = int(cache.get('leading_branch', 0))
        keys = tuple(_PAIR_SECTORS)
        lam_b = np.asarray(cache['sector_lambda_branch'], dtype=float)
        lam, lam2 = lam_b[lead], np.asarray(cache['sector_lambda2_branch'], dtype=float)[lead]
        contributions = np.asarray(cache['sector_C_branch'], dtype=float)[lead]
        frac_b = np.asarray(cache['sector_frac_branch'], dtype=float)
        res_b = np.asarray(cache['sector_resolved_branch'], dtype=float)
        res_all = np.asarray(cache.get('sector_resolved_all', np.full(len(keys), np.nan)), dtype=float)
        deg_b = np.asarray(cache.get('sector_deg_branch', np.zeros(lam_b.shape, dtype=int)), dtype=int)
        swap_lam = np.asarray(cache.get('sector_sd_lambda_branch', np.full((_N_GAP_BRANCHES, len(keys), 2), np.nan)), dtype=float)[lead]
        swap_def = np.asarray(cache.get('sector_sd_defect_branch', np.full((_N_GAP_BRANCHES, len(keys)), np.nan)), dtype=float)[lead]
        lines = [f"  Pair sectors (p,mx,my): leading branch {names[lead]}; resolved = library fraction of the leading eigen-subspace, summed over all orbital pair blocks; basis=(fixed orbital branch,Kramers matrix,harmonic)."]
        deg_rows = int(cache.get('deg_rows', 0))
        if deg_rows:
            lines.append(
                f"  degenerate FS rows: {deg_rows} "
                f"({100.0 * float(cache.get('deg_weight_frac', 0.0)):.3f}% thermal weight); complete 2g multiplet frames used in the RPA-FS vertex")
        for si, key in sorted(enumerate(keys), key=lambda x: -float(lam[x[0]])
                              if np.isfinite(lam[x[0]]) else float('inf')):
            if not np.isfinite(lam[si]):
                continue
            cspin, cjt, ccross = (float(x) for x in contributions[si])
            carrier = int(np.argmax(res_b[:, si])) if float(np.max(res_b[:, si])) > 0.0 else lead
            frac, cols = frac_b[carrier], np.asarray(cache['sector_member_cols_branch'][carrier][key], dtype=int)
            component_weight = np.array([
                np.sum(frac[si, [int(c) for c in cols if int(c) // _N_IRREP == comp]])
                for comp in range(_N_PAIR_COMPONENTS)], dtype=float)
            component_weight /= max(float(component_weight.sum()), 1e-30)
            component_txt = ",".join(
                f"{name}:{weight:.0%}" for name, weight in
                zip(_PAIR_COMPONENT_NAMES, component_weight) if weight > 0.005)
            sd_txt = ''
            if np.any(np.isfinite(swap_lam[si])):
                even_lab, odd_lab = _SECTOR_D4H[key]
                if swap_def[si] <= _SWAP_DEFECT_TOL:
                    sd_txt = (f"  sigma_d[{even_lab}={swap_lam[si,0]:+.5f},"
                              f" {odd_lab}={swap_lam[si,1]:+.5f}, defect={swap_def[si]:.1e}]")
                else:   # the two numbers are variational only, not irrep eigenvalues
                    sd_txt = f"  sigma_d: not an exact split (defect={swap_def[si]:.1e} > {_SWAP_DEFECT_TOL:.0e})"
            deg_txt = f" deg={int(deg_b[lead, si])}" if int(deg_b[lead, si]) > 1 else ""
            covered = bool(res_all[si] >= _SECTOR_COVERED_MIN)
            res_txt = (f"{res_all[si]:.1%}[{names[carrier]}]" if covered else f"{res_all[si]:.1%}  ⚠ UNCOVERED by the library")
            lines.append(
                f"   {_pair_sector_label(key):<34} λ_pair(gΔ)={lam[si]:+.5f}  λ₂={lam2[si]:+.5f}{deg_txt} "
                f"spin={cspin:+.5f} JT={cjt:+.5f} cross={ccross:+.5f} "
                f"resolved={res_txt} Kramers[{component_txt}]{sd_txt}")
        empty = [_pair_sector_label(k) for si, k in enumerate(keys) if not np.isfinite(lam[si])]
        if empty:
            lines.append("  empty on the FS (no intraband pair state): " + "; ".join(empty))
        if cache.get('uncovered_sector') is not None and cache.get('lambda_uncovered_exceeds'):
            lines.append(f"  ⚠ the strongest full-FS mode is in {_pair_sector_label(cache['uncovered_sector'])}, outside the covered fixed-orbital pair library")
        return lines

def plot_ground_state_comparison(results: Dict[str, dict], labels: Optional[Dict[str, str]] = None):
    default_labels = {'ref': 'ref (SC+JT)', 'normal': 'normal (Δ=0)', 'SC_Q0': 'SC, Q=0'}
    default_colors = {'ref': 'tab:blue', 'normal': 'tab:gray', 'SC_Q0': 'tab:orange'}
    labels = {**default_labels, **(labels or {})}

    preferred_order = ['ref', 'normal', 'SC_Q0']
    ordered_keys = ([k for k in preferred_order if results.get(k)]
                     + [k for k in results if k not in preferred_order and results.get(k)])
    scenarios = [(k, results[k]) for k in ordered_keys]
    if not scenarios:
        raise ValueError("plot_ground_state_comparison: no non-empty results to plot.")

    _gs_fig, axes = plt.subplots(2, 2, figsize=(13, 10))
    _gs_fig.suptitle('Ground-state comparison: ref vs. normal vs. SC-only (Q=0)', fontsize=14, fontweight='bold')

    # (0,0) F_cluster per iteration
    ax = axes[0, 0]
    for key, res in scenarios:
        c, lbl = default_colors.get(key), labels.get(key, key)
        ok  = bool(res.get('hess_ok', True))
        why = res.get('hess_why', '')
        ax.plot(res['history']['F_cluster'], '-' if ok else '--', color=c, linewidth=2, label=lbl + ('' if ok else f'  ⚠ {why}'))
        ax.axhline(res.get('F_bdg', np.nan), color=c, linestyle=':', linewidth=1.2, alpha=0.8)
    ax.set_xlabel('Iteration'); ax.set_ylabel('Free energy (eV)')
    ax.set_title('F_cluster per iteration  (dotted = converged F_bdg)', fontsize=11)
    ax.legend(fontsize=8); ax.grid(True, alpha=0.3)

    # (0,1) Final F_bdg bar
    ax = axes[0, 1]
    keys   = [k for k, _ in scenarios]
    F_vals = [res.get('F_bdg', np.nan) for _, res in scenarios]
    bars = ax.bar([labels.get(k, k) for k in keys], F_vals,
                   color=[default_colors.get(k, 'gray') for k in keys], alpha=0.85)
    for (k, res), bar in zip(scenarios, bars):
        if not res.get('hess_ok', True):
            bar.set_hatch('//'); bar.set_edgecolor('red')
    finite = [(k, v) for k, v in zip(keys, F_vals) if np.isfinite(v)]
    if finite:
        best_key = min(finite, key=lambda kv: kv[1])[0]
        ax.set_title(f'Final F_bdg  (lowest = ground state → {labels.get(best_key, best_key)})', fontsize=11)
    ax.set_ylabel('F_bdg (eV)'); ax.grid(True, alpha=0.3, axis='y'); ax.tick_params(axis='x', labelrotation=10)

    # (1,0) AFM order parameter (Gamma6 channel) convergence, all scenarios overlaid.
    ax = axes[1, 0]
    for key, res in scenarios:
        m0_hist = [float(m[0]) for m in res['history']['M']]
        ax.plot(m0_hist, color=default_colors.get(key), linewidth=2, label=labels.get(key, key))
    ax.set_xlabel('Iteration'); ax.set_ylabel('Magnetization M[Γ6]')
    ax.set_title('AFM order parameter convergence', fontsize=11)
    ax.legend(fontsize=9); ax.grid(True, alpha=0.3)

    # (1,1) |Q| convergence -- the key symmetry-forbiddenness check: "normal" should relax back to ~0 on its own (Q was NOT forced there), while "ref" settles at a finite value.
    ax = axes[1, 1]
    for key, res in scenarios:
        ax.plot(res['history']['Q'], color=default_colors.get(key), linewidth=2, label=labels.get(key, key))
    ax.axhline(0.0, color='k', linewidth=0.7, linestyle=':')
    ax.set_xlabel('Iteration'); ax.set_ylabel('|Q| (Å)')
    ax.set_title('JT distortion: "normal" should self-consistently relax to ≈0', fontsize=10)
    ax.legend(fontsize=9); ax.grid(True, alpha=0.3)

    plt.tight_layout()
    _gs_path = "ground_state_comparison.png"
    _gs_fig.savefig(_gs_path, dpi=150)
    plt.close(_gs_fig)
    _scf_log("PLOT", f"  Ground-state comparison saved -> {_gs_path}")


if __name__ == "__main__":
    with _log_lock:
        print("""
    ╔═══════════════════════════════════════════════════════════════════╗
    ║  SC-Activated JT Model - Variational Free Energy Minimization     ║
    ║  Implements: SC → Γ₆–Γ₇ mixing → JT via ∂F/∂M = ∂F/∂Q = 0         ║
    ║  Optimizer: Unified 5D pipeline (DE→GP→TuRBO→LocalRefine)         ║
    ╚═══════════════════════════════════════════════════════════════════╝
    """, flush=True)

    params = ModelParams(
        t_pd             = 0.465,
        t_prime_ratio    = -0.169,
        t_dprime_ratio   = 0.036,
        U_dd             = 2.440,
        lambda_soc       = 0.036,
        Delta_tetra      = -0.012,
        g_JT             = 0.170,
        K_lattice        = 8.800,
        g_Eg2            = 0.050,
        K_lattice_Eg2    = 13.000,
        Delta_CT         = 1.810,
        Delta_B1g_static = 0.0,
        hybrid_scale     = 5.000,
        Upp_ratio_bare   = 0.600,
        J_H_ratio        = 0.142,
        M_eff            = 20.0,
        kT               = 0.019,
        M_axis           = 'z',
        tol              = 1e-4,
        )

    target_doping = 0.133
    doping_margin = 0.20          # scan covers target ± 20 %
    min_doping    = max(target_doping * (1.0 - doping_margin), _G_T_COHERENCE_MIN / (2.0 - _G_T_COHERENCE_MIN))
    max_doping    = target_doping * (1.0 + doping_margin)
    
    seed_complex_phase = {'s': 0.0, 'd':  0.0}   # or {'s': 0.0, 'd': np.pi / 2.0}

    _scf_log("INIT",
        f"t_pd={params.t_pd:.3f} eV  t_prime={params.t_prime_ratio:.3f}  t_dprime={params.t_dprime_ratio:.3f}  U_dd={params.U_dd:.4f} eV  λ_SOC={params.lambda_soc:.4f} eV"
        f"  Δ_tetra={params.Delta_tetra:.3f} eV  bare g_JT={params.g_JT:.3f} eV  K_lattice={params.K_lattice:.3f}  Δ_CT={params.Delta_CT:.3f} eV"
        f"  Δ_ip={params.Delta_B1g_static:.1e} eV  hyb_scale={params.hybrid_scale:.2f}  w_par/w_diag={params.hop_w_par:.2f}/{params.hop_w_diag:.2f}  V_ddπ={params.V_ddpi*1000:.1f} meV  V_ddδ/V_ddπ={params.rho_dddelta_over_pi:.2f}  M_eff={params.M_eff}  Z={_Z}  kT={params.kT*1000:.2f} meV  N_k={params.N_k}  δ={target_doping:.4f}")
    _scf_log("DERIVED",
        f"  U_pp={params.U_pp:.4f}  J_H={params.J_H:.4f}  t0={params.t0*1000:.2f} meV  Δ_CF={params.Delta_CF:.4f} eV "
        f"  kappa_G6={params.kappa_doublets[0]:.4f} eV  Γ₇split={params.g7split:.5f} eV [{'⚠ < 2kT' if abs(params.g7split) < 2.0 * params.kT else '✓'}]")

    # J_eff chain: κ from the two-hole ED, Z_afm_eff from J2/J3 frustration, 1/(4 s_eff² from Wigner–Eckart (the Weiss-field sum Σ_j J_ij)
    g_t, g_J = params.get_gutzwiller_factors(target_doping)
    J_q = params._exchange_J_q(0.0, g_J, np.pi, np.pi)
    _scf_log("DERIVED",
        f"  J-chain(Γ6): κ̄_G6={params.kappa_doublets[0]*1000:.2f} meV [mean x/y, {params.M_axis}-axis Weiss component; pairing uses full Jαβ]  "
        f"c_x(G6)=[{params.c_tensors_x[0,0,0]*1000:.2f},{params.c_tensors_x[0,1,1]*1000:.2f},{params.c_tensors_x[0,2,2]*1000:.2f}] meV; "
        f"c_y(G6)=[{params.c_tensors_y[0,0,0]*1000:.2f},{params.c_tensors_y[0,1,1]*1000:.2f},{params.c_tensors_y[0,2,2]*1000:.2f}] meV; "
        f"g_J={g_J:.3f}  → single-bond ×Z_afm_eff: J_q,Γ6Γ6(π,π)={J_q[0,0]*1000:.1f} meV  J_q,SintSint(π,π)={J_q[_I_M_INT,_I_M_INT]*1000:.1f} meV  J_q,Γ6Sint(π,π)={J_q[0,_I_M_INT]*1000:.1f} meV")

    bandwidth = _RPA_BW_FACTOR * g_t * params.hopping_scale(0.0)
    E_G7b = params.Delta_CF + params.g7split
    _scf_log("DERIVED",
        f"Γ7b (E={E_G7b:.3f} eV) vs. estimated Γ6/Γ7a bandwidth ({bandwidth:.3f} eV): "
        + ("within bandwidth — bands may cross/overlap; handled exactly by the full 3-band " if E_G7b < bandwidth else "well separated from the Γ6/Γ7a manifold."))

    solver_ref    = RMFT_Solver(copy.deepcopy(params))
    solver_normal = RMFT_Solver(copy.deepcopy(params))
    solver_Q0     = RMFT_Solver(copy.deepcopy(params))
    solver_N0     = RMFT_Solver(copy.deepcopy(params))
    
    # --- 1. Reference SCF ---
    _scf_log("REF-SCF", "="*60) 
    tasks = {
        "ref":    lambda: solver_ref.solve_self_consistent(target_doping, seed_complex_phase, force_delta_zero=False, force_Q_zero=False, verbose=True),
        "normal": lambda: solver_normal.solve_self_consistent(target_doping, seed_complex_phase, force_delta_zero=True, force_Q_zero=False, verbose=False),
        "SC_Q0":  lambda: solver_Q0.solve_self_consistent(target_doping, seed_complex_phase, force_delta_zero=False, force_Q_zero=True, verbose=False),
        "N_Q0":   lambda: solver_N0.solve_self_consistent(target_doping, seed_complex_phase, force_delta_zero=True, force_Q_zero=True, verbose=False)
    }

    results = {}
    with ThreadPoolExecutor(max_workers=len(tasks)) as executor:
        futures = {executor.submit(task): name for name, task in tasks.items()}
        for future in as_completed(futures):
            name = futures[future]
            try:
                results[name] = future.result()
            except Exception as e:
                _scf_log("PARALLEL", f"Task {name} failed: {e}")

    ref_result = results.get("ref")
    # --- 2. SCF diagnostics ---
    if ref_result is not None:
        _ref_M    = ref_result['M']
        _ref_Q    = ref_result['Q']
        _ref_mu   = ref_result['mu']

        _scf_log("REF-SCF",
            f"  converged={ref_result['converged']}"
            f"  (raw SCF flag: {ref_result.get('scf_iteration_converged')})"
            f"  mott_suspect={ref_result.get('mott_suspect', False)}"
            f"  past_qcp={ref_result.get('past_qcp')}"
            f"  det_afm(final)={ref_result.get('det_afm_final', float('nan')):+.5f}")
        _scf_log("REF-SCF",
            f"  M={np.array2string(_ref_M, precision=4)}  Q={_ref_Q:+.5f} Å  μ={ref_result['mu']:.4f} eV"
            f"  Δs={ref_result['Delta_s']:.5f}  Δd={ref_result['Delta_d']:.5f}"
            f"  Q-active weight={_q_active_weight(ref_result['Delta_vec']):.3f}")

        # --- 3. JT mechanism: THERMODYNAMIC Q-curvature at Q=0 in N vs SC ---
        # The SC-triggered JT definition is curvature-based:
        #     K_N(0)  > 0    (the normal state has a stable Q=0 minimum)
        #     K_SC(0) < 0    (the condensate flips the Q=0 curvature → Q relaxes to Q* ≠ 0)
        # K_N(0) is taken at the Q = 0-constrained normal state (own M, μ, Ξ); the free-Q normal branch differs from it whenever Q_N ≠ 0, and K_N(0) > 0 does not exclude a deeper distorted minimum (_N_first_order)
        with ThreadPoolExecutor(max_workers=4) as executor:
            _kf = {k: executor.submit(f) for k, f in {
                'N_Q0':   lambda: solver_N0.compute_full_relaxed_stiffness_of(target_doping, results['N_Q0'], g_t, g_J, Q=0.0),
                'SC_Q0':  lambda: solver_Q0.compute_full_relaxed_stiffness_of(target_doping, results['SC_Q0'], g_t, g_J, Q=0.0),
                'normal': lambda: solver_normal.compute_full_relaxed_stiffness_of(target_doping, results['normal'], g_t, g_J),
                'ref':    lambda: solver_ref.compute_full_relaxed_stiffness_of(target_doping, ref_result, g_t, g_J)}.items()}
        K_full_N, K_full_SC = _kf['N_Q0'].result(), _kf['SC_Q0'].result()
        for _name in ('SC_Q0', 'normal', 'ref'):
            results[_name]['K_full'] = _kf[_name].result()

        # These Q profiles keep M, Δ and Ξ fixed; they are not fully re-relaxed branch comparisons.
        _F_tot_N,  _ = solver_ref._make_Q_profile(target_doping, results['normal']['M'], np.zeros(_N_DELTA, dtype=complex), results['normal']['Quad67'], results['normal']['mu'], g_t, g_J, results['normal']['V_JT_corr'], 0.0, results['normal']['vertex_cache'])
        _F_tot_SC, _ = solver_ref._make_Q_profile(target_doping, _ref_M, ref_result['Delta_vec'], ref_result['Quad67'], _ref_mu, g_t, g_J, ref_result['V_JT_corr'], 0.0, ref_result['vertex_cache'])

        _dN  = _F_tot_N(0.0)  - _F_tot_N(results['normal']['Q'])
        _dSC = _F_tot_SC(0.0) - _F_tot_SC(ref_result['Q'])

        _E_DIST, _Q_DIST = 1e-5, 1e-3
        _N_first_order = abs(results['normal']['Q']) > _Q_DIST and _dN > _E_DIST
        if K_full_N['well_defined'] and K_full_SC['well_defined']:
            K_N_at_Q0 = K_full_N['K_full_relaxed']
            K_SC_at_Q0 = K_full_SC['K_full_relaxed']

            _jt_soft = (K_N_at_Q0 - K_SC_at_Q0) / max(abs(K_N_at_Q0), _MATH_EPS)
            if K_N_at_Q0 <= 0.0:
                _jt_lab = 'N-UNSTABLE'
            elif _N_first_order:
                _jt_lab = 'N-Q-PROFILE-1ST'
            elif K_SC_at_Q0 < 0.0:
                _jt_lab = 'SC-TRIGGERED'
            elif _jt_soft >= _JT_SOFT_THR:
                _jt_lab = 'SOFTENED'
            else:
                _jt_lab = 'BLOCKED'
        else:
            K_N_at_Q0 = K_full_N['K_frozen_full']
            K_SC_at_Q0 = K_full_SC['K_frozen_full']
            _jt_soft = float('nan')
            _jt_lab = 'INDETERMINATE'
            _scf_log("JT-WARN", "Full relaxed Q-curvature is not physically well-defined: " f"N={K_full_N['reason']} | SC={K_full_SC['reason']}")

        if _jt_lab == 'SC-TRIGGERED':
            if abs(ref_result['Q']) <= _Q_DIST:
                _consistency = '⚠ K_SC(0) < 0 but Q_SC ≈ 0 (the SCF did not relax out of the saddle)'
            elif _dSC <= _E_DIST:
                _consistency = '⚠ K_SC(0) < 0 but ΔF_SC ≥ 0 (numerical inconsistency: Landau picture violated)'
            else:
                _consistency = '✓'
        else:
            _consistency = '—'    # ΔF has no diagnostic value for the other labels

        _scf_log("REF-SCF",
            f"  JT={_jt_lab} {_consistency}: K(Q=0) N→SC = {K_N_at_Q0:+.3f} → {K_SC_at_Q0:+.3f} eV/Å²  "
            f"(softening {_jt_soft:+.2f})  |  ΔF(0→Q*): N={_dN*1e3:+7.2f} meV, SC={_dSC*1e3:+7.2f} meV  "
            f"(Q_N={results['normal']['Q']:+.4f}, Q_SC={ref_result['Q']:+.4f} Å)")

        # --- 4. Static-field test (does the spontaneous Q survive a small but non-zero static field, or is it the field's response?) ---
        solver_ns = RMFT_Solver(replace(params, Delta_B1g_static=5e-4))
        _, Fcl_ns, V_JT_corr_ns, *_ = solver_ns._make_vertex_params(target_doping, _ref_M, _ref_Q, ref_result['Delta_vec'], ref_result['Quad67'], ref_result['mu'], g_t, g_J)
        s0 = max(0.5 * abs(_ref_Q), 1e-2)
        _qscale = max(1.0, 2.2 * s0 / (_Q_TRUST_ABS + _Q_TRUST_REL * s0))
        Qpm, _qedge = {}, {}
        for tag, q0 in (('+', +s0), ('-', -s0)):
            Qpm[tag], _qinfo = solver_ns.solve_Q_slave(target_doping, _ref_M, q0, ref_result['Delta_vec'], ref_result['Quad67'], ref_result['mu'], g_t, g_J, V_JT_corr_ns, q_trust_scale=_qscale)
            _qedge[tag] = bool(_qinfo.get('edge', False))
        _F_ns, _ = solver_ns._make_Q_profile(target_doping, _ref_M, ref_result['Delta_vec'], ref_result['Quad67'], ref_result['mu'], g_t, g_J, V_JT_corr_ns)
        F0, Fp, Fm = _F_ns(0.0), _F_ns(Qpm['+']), _F_ns(Qpm['-'])

        # Test solver: Δ_B1g_static = 5e-4 eV → Qpm[±] measures the amplification of a tiny static field.
        Qspont = abs(_ref_Q)
        qa, qb = max(abs(Qpm['+']), abs(Qpm['-'])), min(abs(Qpm['+']), abs(Qpm['-']))
        _wlim  = _qedge['+'] or _qedge['-']
        _opposite_wells = (Qpm['+'] > 0.0) and (Qpm['-'] < 0.0)      # Z2-double-well signature in the test run
        _e_gain         = (min(Fp, Fm) < F0 - 1e-4)                  # ≥ 0.1 meV energy gain in the test run

        if Qspont > 1e-3:
            if _wlim:
                verdict = (f'✓ likely spontaneous: Q*(Δ_B1g_static=0) = {_ref_Q:+.5f} Å (test window-limited: edge min (+,-) = {_qedge["+"]}, {_qedge["-"]}); Q*(Δ_B1g_static=5e-4) = ({Qpm["+"]:+.5f}, {Qpm["-"]:+.5f})')
            elif _opposite_wells and _e_gain and qb >= 0.8 * qa and qa <= 2.0 * Qspont:
                verdict = (f'✓ spontaneous (SC-driven): Q*(Δ_B1g_static=0) = {_ref_Q:+.5f} Å and the tiny 5e-4 eV field preserves the Z2 pair ±Q ({Qpm["+"]:+.5f}, {Qpm["-"]:+.5f}) at comparable magnitude')
            elif qa > 2.0 * Qspont:
                verdict = (f'? enhanced by the static field: Qspont = {_ref_Q:+.5f} Å → Q_test = ({Qpm["+"]:+.5f}, {Qpm["-"]:+.5f}) with only 5e-4 eV; the mechanism may be very sensitive to Δ_B1g_static')
            else:
                verdict = (f'✓ spontaneous: Q*(Δ_B1g_static=0) = {_ref_Q:+.5f} Å; 5e-4 eV test field gives ({Qpm["+"]:+.5f}, {Qpm["-"]:+.5f})')
        elif qa > 1e-3:
            verdict = (f'— field-driven: Q*(Δ_B1g_static=0) = {_ref_Q:+.5f} Å (≈ 0); a 5e-4 eV field generates Q* = ({Qpm["+"]:+.5f}, {Qpm["-"]:+.5f}) → the JT response is linear in Δ_B1g_static, not SC-triggered')
        elif _wlim:
            verdict = '? inconclusive: the minimum sits at the edge of the local window (|Q*| is only a lower bound)'
        else:
            verdict = (f'— no distortion: Q*(Δ_B1g_static=0) = {_ref_Q:+.5f} Å and Q*(Δ_B1g_static=5e-4) = ({Qpm["+"]:+.5f}, {Qpm["-"]:+.5f}); neither spontaneous nor field-driven distortion')

        _scf_log("SCF-RES",
            f"STATIC-FIELD: Q*(Δ_B1g_static=0) = {_ref_Q:+.5f} Å  vs  Q*(Δ_B1g_static=5e-4 eV) = ({Qpm['+']:+.5f}, {Qpm['-']:+.5f}) Å  [F−F(0) = {Fp-F0:+.3e}, {Fm-F0:+.3e} eV]  → {verdict}")
        
        # --- 5. Hessian ---
        compute_and_log_hessian_diagnostics(target_doping, g_t, g_J, results, solvers={'ref': solver_ref, 'normal': solver_normal, 'SC_Q0': solver_Q0})

        # --- 6. Coherence lengths (single line; orbital selectivity shown when relevant) ---
        _scf_log("SCF-RES", f"Gap eq: λ_lin_max={ref_result['lambda_lin_max']:.4f}")
        if not ref_result['valid_BdG']:
            _xi_note = f"⚠ ξ_nodal/a={ref_result['xi_nodal']:.2f} < 2 (marginal)"
        elif ref_result['orbital_selective']:
            _xi_note = (f"✓ ξ_nodal/a={ref_result['xi_nodal']:.2f}  ξ_anti/a={ref_result.get('xi_antinodal', float('nan')):.2f}"
                        f"  ORBITAL-SEL: ξ_Γ6/a={ref_result['xi_Gamma6']:.2f}  ξ_Γ7/a={ref_result['xi_Gamma7']:.2f}")
        else:
            _xi_note = (f"✓ ξ_nodal/a={ref_result['xi_nodal']:.2f}"
                        f"  ξ_anti/a={ref_result.get('xi_antinodal', float('nan')):.2f} (uniform)")
        _scf_log("SCF-RES", f"  {_xi_note}")

        # --- 7. Three independent Tc estimates ---
        #   Tc₁: McMillan (analytical, ω_SF = J_A1g[0])
        _pre_Delta_total = float(np.linalg.norm(np.asarray(_sc_gap_amplitude(ref_result))))
        _scf_log("TC-PRELIM", f"Pre-BO Tc estimates at |Δ|={_pre_Delta_total*1000:.3f} meV")
        _sc_viable = (not ref_result.get('mott_suspect', False)) and (float(g_t) >= _G_T_COHERENCE_MIN) and bool(ref_result['converged'])
        if _sc_viable:
            _omega_SF  = float(solver_ref.p.exchange_channels(_ref_Q, g_J)[0][0])
            _lmax_safe = max(ref_result['lambda_lin_max'], _MATH_EPS)
            _Tc1_eV    = float((_omega_SF / _MAD_DENOM) * np.exp(-_MAD_NUM * (1.0 + _lmax_safe) / _lmax_safe))
            _scf_log("TC-PRELIM",
                f"  Tc₁(Allen–Dynes-SF): ω_SF=J_nn={float(_omega_SF)*1000:.1f} meV (Weiss-field sum J_eff=J_q(π,π)={float(ref_result['J_eff'])*1000:.1f} meV is NOT used: ×{float(ref_result['J_eff'])/max(float(_omega_SF), _MATH_EPS):.2f} above the paramagnon scale)"
                f"  → {_Tc1_eV*1000:.2f} meV  ({_Tc1_eV*_EV_TO_K:.1f} K) [denom={_MAD_DENOM} (Allen–Dynes SF compromise); for phonon Debye use 1.45]")
        
        #   Tc₂: linearized normal
        _tc_lin = solver_ref.compute_Tc_linearized_normal(target_doping)
        _Lam58 = float(np.interp(solver_ref.kT, _tc_lin['T'], _tc_lin['Lambda']))
        _scf_log("TC-PRELIM",
            f"  Tc₂(linearized gap eq)={_tc_lin['Tc']*1000:.2f} meV"
            f"  ({_tc_lin['Tc']*_EV_TO_K:.1f} K)  status={_tc_lin['status']}"
            f"{'  ⚠ complex mode' if _tc_lin['complex_mode'] else ''}"
            f"  Λ(kT={solver_ref.kT*_EV_TO_K:.0f} K)={_Lam58:.2f};  leading channels {_tc_lin['leading_channels']}")
        if _tc_lin['status'] in ('below', 'above'):
            _scf_log("TC-PRELIM",
                f"  ⚠ Λ=1 crossing lies {_tc_lin['status'].upper()} T_grid range "
                f"[{_tc_lin['T'][0]*_EV_TO_K:.0f}, {_tc_lin['T'][-1]*_EV_TO_K:.0f}] K — extend T_grid for a Tc value")
        elif _tc_lin['status'] == 'complex':
            _scf_log("TC-PRELIM", "  ⚠ the dominant eigenmode at the Λ = 1 crossing is complex (not a static instability): Tc₂ is unverified and not reported")

        # sector-resolved linearised gap equation — which G-sector (and which D4h partner inside it) crosses Λ = 1 first; the sectors are exact characters of the normal-state group G, so B·R(T) is block-diagonal in them.
        _iT = int(np.argmin(np.abs(np.asarray(_tc_lin['T']) - solver_ref.kT)))
        _rank = sorted(_tc_lin['sector_Lambda'].items(), key=lambda kv: -float(kv[1][_iT]))
        _lead_key = _rank[0][0]
        for _k, _lam_arr in _rank:
            _parts = ", ".join(f"{_lab}={float(_v[_iT]):.3f}" for (_kk, _lab), _v in _tc_lin['irrep_Lambda'].items() if _kk == _k)
            _tcs = _tc_lin['sector_Tc'].get(_k, float('nan'))
            _scf_log("TC-SECTOR", f"  sector {_k}: Λ(kT)={float(_lam_arr[_iT]):.3f}  max_T Λ={float(np.max(_lam_arr)):.3f}  Tc_σ={'—' if not np.isfinite(_tcs) else f'{_tcs*1000:.2f} meV ({_tcs*_EV_TO_K:.0f} K)'}   [{_parts}]")
        _k = (1, 1, 1)
        _a = _tc_lin['irrep_Lambda'].get((_k, 'A1g'))  # sigma_d-even: bare d harmonic after B1g pair core
        _b = _tc_lin['irrep_Lambda'].get((_k, 'B1g'))  # sigma_d-odd: bare s harmonic after B1g pair core
        if _a is not None and _b is not None:
            _hi, _lo = max(float(_a[_iT]), float(_b[_iT])), min(float(_a[_iT]), float(_b[_iT]))
            _scf_log("TC-SECTOR", f"  (+,+,+) sigma_d partners: Λ_A1g={float(_a[_iT]):.3f}  Λ_B1g={float(_b[_iT]):.3f}  partner ratio Λ_min/Λ_max={_lo/max(_hi, 1e-12):.2f}  {'← LEADING sector' if _k == _lead_key else f'(leading sector by Λ is {_lead_key})'}")

        #   Tc₃: thermodynamic Tc from reference SCF (first-order aware free-energy crossing)
        try:
            _Tc_ref_thermo = solver_ref.compute_Tc_thermodynamic(
                target_doping,
                sc_result = ref_result,
                T_min     = 1e-4,
                T_max     = 0.25,
                n_scan    = 12,
                n_bisect  = 8,
            )
            _Tc_rt = _Tc_ref_thermo['Tc']
            _Tc_spinodal = _Tc_ref_thermo['Tc_spinodal']   # metastability limit, companion to Tc₃
            _scf_log("TC-THERMO",
                f"  Tc₃(thermo)={_Tc_rt*1000:.2f} meV ({_Tc_rt*_EV_TO_K:.1f} K)  Tc_spinodal(spinodal)={_Tc_spinodal*1000:.2f} meV  order={_Tc_ref_thermo['transition_order']}  Δ_jump={_Tc_ref_thermo['Delta_jump']*1000:.2f} meV")
            _scf_log("TC-THERMO", f"  vs. target {_TC_TARGET_K:.0f} K: Tc₃={_Tc_rt*_EV_TO_K:.1f} K = {_Tc_rt*_EV_TO_K/_TC_TARGET_K:.0%} of the target")
            _brk = _Tc_ref_thermo.get('T_cross_bracket', (float('nan'), float('nan')))
            _scf_log("TC-THERMO", f"  status={_Tc_ref_thermo.get('status')}  crossing bracket=({_brk[0]*1000:.3f}, {_brk[1]*1000:.3f}) meV  bisections={_Tc_ref_thermo.get('n_bisect_used')}  invalid scan points={len(_Tc_ref_thermo.get('invalid_points', []))}")
            for _t_inv, _why_inv in _Tc_ref_thermo.get('invalid_points', [])[:6]:
                _scf_log("TC-WARN", f"  invalid point at T={_t_inv*1000:.3f} meV: {_why_inv}")
            _stab = _Tc_ref_thermo.get('stability') or {}
            for _br in ('sc', 'normal'):
                if _br in _stab:
                    _scf_log("TC-THERMO", f"  stability of the {_br} branch at T={_stab['T']*1000:.3f} meV: {('ok' + (' (partial)' if _stab[_br].get('partial', True) else '')) if _stab[_br].get('ok') else ('UNVERIFIED' if _stab[_br].get('ok') is None else 'NOT a minimum')} — {_stab[_br].get('why')}")
            if not _Tc_ref_thermo.get('stability'):
                _scf_log("TC-WARN", "  no branch-stability data (check skipped or no reference point): stability of both branches is UNVERIFIED")
            if _Tc_ref_thermo.get('status') not in ('ok',):
                _scf_log("TC-WARN", f"  ⚠ Tc₃ is NOT a clean result (status = {_Tc_ref_thermo.get('status')}): read it as a bound / diagnostic estimate")
            _gi = _Tc_ref_thermo['gap_info']
            _scf_log("TC-THERMO",
                f"  spectral FS gap: Δ_ref={_gi['Delta_ref']*1000:.3f}  Δ_max={_gi['Delta_max']*1000:.3f}  Δ_min={_gi['Delta_min']*1000:.3f} meV"
                f"  [dominant irrep: {_gi['dominant']}{', nodal FS points' if _gi['nodal'] else ''}]  vs amplitude |Δ_vec|={_pre_Delta_total*1000:.3f} meV")
            _scf_log("TC-THERMO", f" weak-coupling BCS for this gap shape: {_gi['coupling_regime']}")
            if not _gi['gap_saturated']:
                _scf_log("TC-THERMO", f"  ⚠ SCF state at kT={_gi['T_state']*1000:.2f} meV is not ≲0.25·Tc: Δ_ref is below its T=0 value, ratio underestimated")
            if _Tc_spinodal > 1e-6:
                _uplift_r = (_Tc_rt - _Tc_spinodal) / _Tc_spinodal * 100.0
                _scf_log("TC-THERMO",
                    f"  Tc uplift (Tc₃ vs Tc_spinodal): {_uplift_r:+.1f}%   [{'first-order dominant' if abs(_uplift_r)>20 else 'weakly first-order' if abs(_uplift_r)>5 else 'effectively second-order'}]")
        except Exception as _Tc_rt_err:
            _scf_log("TC-THERMO", f" Tc₃(thermo) failed: {_Tc_rt_err}")
    else:
        _scf_log("TC-THERMO", " Thermodynamic Tc skipped: reference SCF not converged.")

    # --- 8. Ground-state comparison plot (ref vs. normal vs. SC-only Q=0) ---
    _scf_log("PLOT", "=" * 60)
    plot_ground_state_comparison(results)