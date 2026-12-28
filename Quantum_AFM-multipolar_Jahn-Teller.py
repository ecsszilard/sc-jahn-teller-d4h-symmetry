import os as _os
import sys
import numpy as np
import itertools
from concurrent.futures import ThreadPoolExecutor, as_completed
from scipy.linalg import eigh as _scipy_eigh, null_space as _null_space
from scipy.sparse.linalg import LinearOperator, cg, eigs, eigsh, gmres, ArpackNoConvergence, ArpackError
from scipy.interpolate import CubicSpline
from scipy.optimize import brentq
from scipy.sparse import coo_matrix, csr_matrix, diags, identity, kron as _sparse_kron
from scipy.sparse.csgraph import connected_components
from dataclasses import dataclass
from typing import Tuple, Dict, List, Optional, Callable, Any
import warnings
import functools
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

_MOM_NAMES   = ('M_G6', 'M_G7a', 'M_G7b', 'M_Sint')   # static staggered moments M: intradoublet S^{M_axis} of Γ6, Γ7a, Γ7b + the interdoublet one (M_axis: the Néel easy axis)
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
_IDX_7AB_ARR           : np.ndarray = 2 * _N_IRREP + np.arange(_N_IRREP, dtype=int)
_IDX_TRW               : np.ndarray = np.stack((_IDX_7A_ARR, _IDX_7B_ARR, _IDX_7AB_ARR))   # Ξ branches Γ6–Γ7a, Γ6–Γ7b, Γ7a–Γ7b: the inter-doublet blocks _PAIR_BLOCK_DOUBLETS[:3], one J_B1g each
_QUAD67_ONSITE         : np.ndarray = np.concatenate([_IDX_TRW[:, i] for i, c in enumerate(_PAIR_CHANNELS) if c.kind == 'onsite'])   # local Ξ components
_PAIR_BASIS_HARMONIC   : tuple = tuple(i for _branch in _PAIR_BRANCH_NAMES for _component in _PAIR_COMPONENT_NAMES for i in range(_N_IRREP))
_N_ORB                 : int   = 6                                                   # orbital flavors [Γ6↑,Γ6↓,Γ7a↑,Γ7a↓,Γ7b↑,Γ7b↓]: full 3-Kramers-doublet CF+SOC manifold, no downfolding.
_N_BDG                 : int   = 4 * _N_ORB                                          # 24: BdG dimension = 2 sublattices (A,B) × particle/hole × N_ORB.
_CHANNEL_ORB_IDX       : tuple = ((0, 1), (2, 3), (4, 5))                            # orbital indices per channel in the 6-dim basis
_N_PAIR_SECTORS        : int   = 3                                                   # Physical local Kramers doublets (Γ6, Γ7a, Γ7b)
_PAIR_BLOCK_DOUBLETS   : tuple = ((0, 1), (0, 2), (1, 2), (0, 0), (1, 1), (2, 2))    # orbital pair blocks (left, right doublet; 0=Γ6 1=Γ7a 2=Γ7b): the three inter-doublet, then the three intra-doublet blocks
_N_GAP_BRANCHES        : int   = len(_PAIR_BLOCK_DOUBLETS)                           # independent orbital pair blocks (each with its own 2x2 Kramers-matrix space and 66 harmonics)
_N_BAND_GAP            : int   = _N_ORB                                              # normal-state signed Kramers doublets; not gap coordinates
_N_BRANCH_IRREP        : int   = _N_PAIR_COMPONENTS * _N_IRREP
_N_DELTA               : int   = _N_GAP_BRANCHES * _N_BRANCH_IRREP
_N_QUAD67              : int   = _IDX_TRW.size

# ── Cluster (local irreducible vertex) ───────────────────────────────────────────────────                                             
_SPIN_AXES             : tuple = ('x', 'y', 'z')
_N_SPIN_CHANNELS       : int   = len(_SPIN_AXES) * _N_PAIR_SECTORS
_N_RPA_SPIN_CHANNELS   : int   = _N_SPIN_CHANNELS + len(_SPIN_AXES)                   # 9 intradoublet + 3 interdoublet spin channels
_AXIS_CHANNELS         : tuple = tuple(tuple(3 * a + c for c in range(_N_PAIR_SECTORS)) + (_N_SPIN_CHANNELS + a,) for a in range(len(_SPIN_AXES)))   # RPA spin channels of each spin axis
_N_MOM                 : int   = len(_MOM_NAMES)                                     # static order parameters: 3 intradoublet S^{M_axis} + 1 interdoublet S^{M_axis} (the collinear component of the 3 interdoublet RPA spin channels)
_I_M_INT               : int   = _N_MOM - 1                                          # index of the interdoublet moment inside M
_I_Q                   : int   = _N_MOM                                              # Q and |Δ| follow the moments in the (M, Q, |Δ|) Hessian coordinates
_I_D                   : int   = _N_MOM + 1
_CLUSTER_SIZE          : int   = 4                                                   # 2x2 plaquette
_N_CLUSTER             : int   = _N_ORB ** _CLUSTER_SIZE
_BETA_BZ_NK            : int   = 64                                                  # BZ mesh of the Wannier d content β (wave_function_weight)

# ── Real-space bond content of a pairing form factor φ(k) = Σ_δ c_δ e^{i k·δ} ────────────
_Z                     : int   = 4                                                   # metal's coordination number in 2D square lattice
_BOND_GRID             : int   = 32                                                  # exact for bonds with |δ_x|, |δ_y| < 16 (Nyquist ≥ the library's max harmonic order 11 + margin); FFT import-time only
_SIGN_M                : tuple = (+1.0, -1.0, +1.0, -1.0)
_BONDS                 : tuple = ((0, 1, +1.0), (1, 2, -1.0), (2, 3, +1.0), (3, 0, -1.0))
_Z_EFF                 : int   = _Z - 2.0 * len(_BONDS) / _CLUSTER_SIZE              # intra-cluster NN bonds per site (2 for the 2x2 plaquette) must be subtracted to get external NN neighbours per site
_CLUSTER_EXACT         : tuple = (True,  _Z_EFF)                                     # beyond-MF cluster scheme (include_exchange, Z_val): exact intra-plaquette exchange + _Z_EFF external MF bonds (bulk Weiss field)
_CLUSTER_MF            : tuple = (False, _Z)                                         # the same cluster without intra-plaquette exchange, all _Z bonds at MF: what the bulk BdG already contains

# ── Pairing-kernel construction mode ─────────────────────────────────────────────────────
_SECTOR_NEAR_FRAC      : float = 0.25               # covered sectors with λ_top ≥ this × the leading one are near-degenerate: their eigenvectors also seed the kick
_V_REPULSIVE_FLOOR_FRAC: float = 1e-4               # eigenvalues of the (FS-weighted) pairing matrix below this fraction of its largest one count as 'not attractive'
_FLOOR_REF_MIN_REL     : float = 0.1                # floor reference of _sector_basis_transforms ≥ this × max|a| of the unscaled (g- and so Q-independent) spectrum: weaker sectors are floored as if at 10 %
_EMA_CONV_TOL          : float = 0.02               # no convergence while max_i|V_ema,i − V_raw,i| / max|V_raw| of the AFM-odd channels exceeds this (0 = guard off)
_GRAM_RCOND            : float = 1e-12              # relative numerical floor of Gram-matrix eigenvalues
_BDY_TOL               : float = 1e-9               # |(|kx|+|ky|) − π| below this: the point lies on the T_Q-paired diamond boundary
_CLUSTER_BLOCK_TOL     : float = 1e-13              # |H_ij| ≤ this·max|H| counts as 'no coupling' when the blocks are detected
_PAIR_FIELD_HF         : float = 2.0                # ∂Ω_BdG/∂Δ* = −2A (Δ in both anomalous Nambu blocks; _chk_pair_hellmann_feynman c = −4): weight of the gap-map energies Δ = VA
_PAIR_BLOCK_TOL        : float = 1e-9               # |X_ij| ≤ this·max|X| is 'no coupling' in the block detection of pair vertex and Cooper metric (_coupled_blocks)
_HESS_DELTA_EPS_MIN    : float = 1e-5               # floor of the |Δ| finite-difference step (F is even in Δ, the stencil may straddle Δ = 0)
_HESS_INACTIVE_EPS     : float = 4e-4               # finite-difference step for gap amplitudes that are exactly zero in compute_hessian
_HESS_NEG_TOL          : float = -1e-6              # a Hessian / channel curvature below this is negative (saddle); one threshold for the 5×5 block, the diagonal and the mixed amplitude block
_HESS_FULL_MAX_CH      : int   = 6                  # at most this many dominant active gap amplitudes enter the FULL mixed (Re, Im) Hessian of compute_hessian (cost grows like (2K)² F-evaluations)
_HESS_FULL_WEIGHT      : float = 0.999              # … the dominant channels are taken until they hold this fraction of Σ|Δ_i|² (the remainder is reported as 'omitted_weight')
_HESS_STEP_FRAC        : float = 0.02               # stationarity: the predicted Newton step stays below max(_HESS_STEP_TOL_FACTOR·tol_SCF, this·|x_i|) in every free variable
_HESS_STEP_TOL_FACTOR  : float = 3.0
_XI_SHIFT_Q_MIN        : float = 1e-7               # Å  below this |Q| the TRW terms (∝ J_B1g(Q), odd in Q) vanish: no cluster shift of Ξ
_XI_SHIFT_FD_H         : float = 1e-2               # step in the cluster TRW amplitude p for ∂ΔF_cluster/∂p (ΔF_cluster is smooth and nearly quadratic in p)
_DVDQ_REUSE_Q          : float = 0.005              # Å  ∂V/∂Q is re-taken when Q moved by more than this ...
_DVDQ_REUSE_M          : float = 0.01               # ... or M by more than this
_THOULESS_TOL          : float = 1e-3               # mean-field stability: max eigenvalue of the (gauge-deflated) map Jacobian must stay below 1 − this
_THOULESS_H            : float = 1e-6               # finite-difference step of the map Jacobian (eV for Δ, dimensionless for Ξ)
_THOULESS_IMAG_RTOL    : float = 1e-3               # |Im λ|/|λ| above which the leading eigenvalue of the (Δ, Ξ) map counts as complex
_JOINT_GMRES_TOL       : float = 1e-6               # relative tolerance of the linear-response solves (1 − J) x' = ∂G/∂w
_PRESCREEN_DQ          : float = 0.004              # Å  Q step of ∂V/∂Q (vertex Q force) and of the Landau pre-screen in prescreen.py (K_N uses a 5-point stencil with 2·δ)
_FULL_RELAX_F_NOISE    : float = 1e-10              # eV; noise of one total-free-energy evaluation: FD step floor h ≥ sqrt(4·F_noise/H_noise); a Hessian element carries 4·F_noise/(h_i h_j)
_SECTOR_DEGENERACY_RTOL: float = 1e-8               # relative width of a sector kernel's degenerate top subspace (σd pairs, e.g. A2u/B2u): resolved / C / frac / vraw use the whole subspace
_SECTOR_COVERED_MIN    : float = 0.5                # minimum full-FS eigenmode coverage by the fixed-orbital pair library

# ── NOT free parameters ───────────────────────────────────────────────────────────────────
_EV_TO_K               : float = 11604.518121       # 1 eV in Kelvin
_JT_PHONON_EV2_CONST   : float = 0.0041801          # force-constant-to-phonon-energy conversion (derived from hbar, eV, Ang, amu)
_SK_PDS_OVER_PDP       : float = -2.1691            # V_pdσ/V_pdπ (Harrison: −2.95/1.36); only tilted / buckled bonds of the SK helper use it, not the straight 180° t2g bond
_SK_PPP_OVER_PPS       : float = -0.284             # V_ppπ/V_ppσ of the O–O hopping (Harrison 1980: η_ppπ/η_ppσ = −0.63/2.22); V_ppσ itself is fixed by t′ (ModelParams._calibrate_V_pp)
_FAR_SHELL_BONDS       : Dict[str, Tuple[int, int]] = {'d1': (1, 1), 'd2': (1, -1), '3x': (2, 0), '3y': (0, 2)}   # second- and third-neighbour metal pairs (lattice vectors)
_HOP_PI_DIST_EXP       : float = 7.0                # t_eff = V_pdπ²/Δ_CT ∝ d^-7 (Harrison); the same law for H, ∂H/∂Q and J(Q): t_x,y = t0·(d0/(d0∓Q))^n, n = 7
_KAPPA_Q_GRID_MAX      : float = 0.04               # Å: |Q| range of the κ(Q) cluster grid (κ'' at Q = 0 equal for 0.03–0.12 Å); beyond it the grid-edge power law (≤ 0.9 % off up to 0.10 Å)
_KAPPA_Q_ISO_WARN      : float = 0.15               # Å: the 36-state d1d1 reference space is also checked for isolation at ±this |Q| (κ beyond the grid edge is extrapolated)
_KAPPA_Q_GRID_N        : int   = 9                  # grid points (odd: contains Q = 0)
_BOND_LENGTH_D0        : float = 2.0                # Å — equilibrium TM-ligand bond length (Harrison)

# ── Fermi surface sampling and k-grid ─────────────────────────────────────────────────────
_NK                   : int   = 64                  # k-grid points per direction (even required for commensurate q_AFM=(π,π))
_HALF_NK              : int   = _NK // 2
_FS_SAMPLING          : float = 4.4                 # integration window around the Fermi level
_FS_THERMAL_THRESHOLD : float = 0.0025              # 1% of peak value of f(E)*(1-f(E)) = 1/4, used as baseline for thermal FS weight
_CHI_LOC_BIN_KT       : float = 0.125               # energy-bin width (in kT) of the k-averaged local spectral function behind the local B1g bubble of the double-counting term
_FS_NAT_MAX           : int   = 2000                # cap on the Fermi-surface sample (pair tables ∝ N_fs²: ~3.1 GB at 1859 points); the full thermal shell is kept below it
_FS_ORBIT_TIE_RTOL    : float = 1e-9                # relative score difference below which two FS orbits are TIED (degenerate by a symmetry of the spectrum) and enter / leave the sample together
_VERTEX_DIAG_MIN_FS   : int   = 10                  # minimum FS points required for V_mat structure diagnostics; below this std/mean statistics are unreliable.
_NODAL_REGION_PCTL    : int   = 25                  # lower and upper 25% percentile for node gap estimation
_BZ_NORM              : float = (2.0 * np.pi) ** 2  # BZ area in reduced coordinates (a=1, ħ=1): area = (2π)², FS arc-length integration measure is dl/((2π)²·vF)
_FS_CACHE_TOL         : float = 1e-3                # parameter-change threshold for FS-points cache invalidation
_RISB_STEPS           : int   = 8                   # continuation steps in the interaction strength f: 0 → 1 (V → f·V)
_RISB_RES_TOL         : float = 1e-6                # |residual| below which a continuation step counts as converged
_RISB_MIN_STEP_DIV    : int   = 64                  # smallest continuation step = (1/_RISB_STEPS)/_RISB_MIN_STEP_DIV before the RISB gives up
_NEEL_AXIS_TIE_RTOL   : float = 2e-3                # relative spread of the per-axis λmax[(J+I)χ_f] estimates below which the model does not decide the Néel axis ('z' by convention, warned)
_NEEL_M_STEP          : float = 0.05                # longest staggered-moment step of the two-sublattice RISB free-energy curve (risb_neel_curve)
_SPIN_VERTEX_MOMENTA  : tuple = ((np.pi, 0.0), (0.0, np.pi), (0.5 * np.pi, 0.0), (0.0, 0.5 * np.pi), (0.5 * np.pi, 0.5 * np.pi), (np.pi, 0.5 * np.pi), (0.5 * np.pi, np.pi),
                                 (0.75 * np.pi, 0.75 * np.pi))   # I(q) besides 0, (π,π): closed under C4, so that the fit keeps it
_MOMENT_FIELD_RADIUS  : float = 0.005               # _RisbMomentField: largest radius of a solved centre (a moment within it uses the centre's expansions)
_MOMENT_FIELD_STEP    : float = 0.02                # _RisbMomentField: longest step between solved centres
_MOMENT_FIELD_RTOL    : float = 0.25                # _RisbMomentField: a step is halved while the expansion of the previous centre misses h by more than this fraction of its change
_MOMENT_FIELD_MIN_DIV : int   = 16                  # _RisbMomentField: shortest step _MOMENT_FIELD_RADIUS/_MOMENT_FIELD_MIN_DIV
_AT_CACHE             : int   = 8                   # Renormalisation.at keeps the states of the last this many static moments
_NEEL_MIN_STEP_DIV    : int   = 16                  # shortest moment step _NEEL_M_STEP/_NEEL_MIN_STEP_DIV: where it does not converge, the curve ends (saturation)
_NEEL_NEWTON_ITER     : int   = 20                  # Newton–Broyden iterations per point of risb_neel_curve
_NEEL_GAUGE_RCOND     : float = 1e-4                # relative singular-value cut of the forward-difference Jacobian of risb_neel_curve: gauge modes ≲ 1e-6 (noise), physical ≳ 1e-2
_NEEL_MIN_DAMPING     : float = 1e-3                # a Newton step of risb_neel_curve is halved while it raises |residual|, down to this fraction of |unknowns|
_RENORM_KT_RTOL       : float = 0.25                # |T/kT_RISB − 1| above which the RISB renormalisation is reused at another temperature (warned)
_RISB_NU_MARGIN_KT    : float = 1.0                 # margin (in kT) of the even-parity window of the Nambu embedding (risb_pair_response)
_RISB_GAUGE_RCOND     : float = 1e-6                # relative singular-value cut of the RISB Jacobians F_u: gauge zero modes ≲ 1e-8 (finite-difference noise), physical ≳ 1e-4
_RISB_RANGE_TOL       : float = 1e-3                # relative residual of a RISB linear-response solve above which the drive leaves the range of F_u (singular saddle); noise ≲ 1e-5
_VERTEX_CHI_RTOL      : float = 1e-3                # spin / pair channels with χ_frozen below this fraction of its largest eigenvalue get no RISB local vertex
_TORUS_SITES          : Tuple[Tuple[int, int], ...] = ((0, 0), (1, 0), (0, 1), (1, 1))   # periodic 2×2 cluster of the vertex correction (k mesh {0, π}²)
_TORUS_MOMENTA        : Dict[str, Tuple[float, float]] = {'0': (0.0, 0.0), 'x': (np.pi, 0.0), 'y': (0.0, np.pi), 'pi': (np.pi, np.pi)}   # its four momenta
_TORUS_P_THERMAL      : float = 1e-16               # Boltzmann weight below which a torus state enters the Kubo sum only through its pairs with heavier states
_TORUS_W_EXCLUDED     : float = 1e-7                # largest allowed weight of the lowest state of a particle sector left out of the torus ensemble
_TORUS_FULL_DIM       : int   = 3000                # _TorusED: a left-out sector up to this dimension is diagonalised in full when needed (else eigsh / its resolvent)
_TORUS_PAIR_TAIL      : float = 1e-4                # _TorusED.pair_chi: the source states of a resolvent carry all but this thermal weight
_MU_MEMO_MAX          : int   = 4096                # μ(Q) memo entries (_mu_n_at) before the memo is cleared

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
_TC_LIN_COMPLEX_TOL   : float = 0.1                 # |Im λ|/|λ| above this: a complex (TRS-broken) gap eigenvalue, never Λ; flagged only if Re λ also exceeds this (Λ = 1 units)
_TC_TARGET_K          : float = 210
_TC_LIN_T_LO_FRAC     : float = 0.5                 # default T_grid of compute_Tc_linearized_normal: geometric from this × the solver's kT ...
_TC_LIN_T_HI_FRAC     : float = 6.0                 # ... to this × kT (≈ 0.11 eV at kT = 19 meV, i.e. well past the 230 K target), always containing kT itself and kT(_TC_TARGET_K)
_TC_LIN_N_T           : int   = 22                  # grid points (step ≈ 13 % at the defaults: the Λ = 1 crossing is interpolated linearly in T inside its bracket)

# ── Lindhard / χ₀ kernel ─────────────────────────────────────────────────────────────────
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
_MORIYA_Q_N           : int   = 8                   # q mesh per direction of the BZ average of the Moriya sum rule (at most _NK); includes Γ and (π,π)
_RPA_BW_FACTOR        : float = 8.0                 # 2D t-t'-t'' BW = 8t exactly when |t'/t|<0.5 and t''/t<(1−t'/t)/2 (t' and t'' cancel at (0,0) and (π,π) corners).
_TRANSVERSE_Q_N       : int   = 2                   # small uniform q mesh for the transverse stability check
_RPA_STONER_LIMIT     : float = 1.0                 # SC-state RPA rejection threshold; formal pole at 1
_RPA_STONER_CAP       : float = 0.99                # global normal-state pairing-kernel cap used only to continue a nonlinear SC seed
_RPA_STONER_WARN      : float = 0.9                 # diagnostic warning threshold only; the mathematical RPA pole is at λmax = 1
_RPA_V_CAP_ALPHA      : float = 2.2                 # V_cap = α·max(8·max(|tx|,|ty|), J_eff): perturbative RPA fails at V_pair ~ bandwidth; stops the runaway at the AFM QCP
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
_TRW_FAR_SCALE        : float = 1.0                 # scales the TRW weight of the NNN, 3NN bond classes: 1 = the cluster ratio, 0 = off, >1 = stress test

# ── JT / SC-triggered Jahn–Teller ─────────────────────────────────────────────────────────
_JT_ACT_THR           : float = 0.04                # The threshold of Γ₆–Γ₇ mixing induced by SC condensate
_JT_SOFT_THR          : float = 0.04                # relative B1g softening (K^N − K^SC)/|K^N| by the condensate labelled 'SOFTENED' in REF-SCF (not _JT_ACT_THR)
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
_Q_SEED_THR           : float = 3e-4                # initial |Q| (sign +) when initial_Q is smaller; only a start, solve_Q_slave takes over
_KICK_M_CLIP_ABS      : float = 0.9                 # absolute bound on each signed channel magnetisation
_GAPMAP_EPS           : float = 1e-6                # eV: probe amplitude (max-norm) of the linearised gap-map matvec
_GAPMAP_NCV           : int   = 20                  # Arnoldi subspace size
_GAPMAP_K             : int   = 8                   # Arnoldi eigenvalues of the gap-map Jacobian (each appears twice in the (Re Δ, Im Δ) representation)
_GAPMAP_MAXITER       : int   = 200                 # Arnoldi restarts
_GAPMAP_GRID          : int   = 14                  # log-grid points for the amplitude bracketing rho(a)=max|G(a v)|/a
_KICK_DELTA_MAX_FRAC  : float = 0.4                 # maximum allowed seed gap as a fraction of the effective hopping scale t_eff.
_GAP_MODES_KEPT       : int   = 4                   # leading attractive modes of J = V N kept in the vertex cache (coordinates of the fixed-amplitude solver)
_FIXED_AMP_TOL        : float = 1e-7                # fixed-amplitude solver: complement step max|P_⊥P(VA − Δ)|/max(max|η|, kT) and Ξ change per sweep
_FIXED_AMP_MAX_ITER   : int   = 200                 # complement/Ξ/μ sweeps between two M polishes
_FIXED_AMP_MAX_OUTER  : int   = 6                   # M polish ↔ complement alternations
_FIXED_AMP_MAX_Q_STEPS: int   = 8                   # Newton steps of the Q relaxation per amplitude
_KICK_MIXING_FLOOR    : float = 0.004               # minimum mixing weight in the kick; prevents α from collapsing to zero when λ_plus is huge.
_KICK_MIXING_SCALE    : float = 4.0                 # damping scale for λ_plus in α = _MIXING / (1 + scale·log1p(λ_plus)).
_EARLY_KICK_BASE      : float = 0.01                # base step fraction in the coupled space
_MAX_ITER_FOR_REFINE_M: float = 130

# ── SCF iteration / mixing adaptive control ────────────────────────────────────────────────
_MAX_ITER             : int   = 500
_MIN_ITER             : int   = 4
_MIXING               : float = 0.19                # base weight of the newly computed residual in the solution update; lower values improve stability at the cost of slower convergence.
_ALPHA_HF             : float = 0.85                # Newton vs BdG fixpoint blend for M update (0=fixpoint, 1=Newton)
_ALPHA_Q              : float = 0.5                 # Q relaxation weight, Q kept out of the Anderson least squares (the Δ/M weight ~0.03 would need >100 iterations)
_ALPHA_Q_MIN          : float = 0.10                # floor of the Q relaxation weight while Q oscillates (halved at every detected oscillation, restored when Q has been calm for a window)
_Q_TRUST_ABS          : float = 0.006               # Å: half-width of the solve_Q_slave window around the current Q (V_irrep frozen at Q_in is reliable only near it)
_Q_CAP                : float = 0.5                 # Å: hard clip of |Q|; the d^-7 law gives t_x/t0 = 7.5 there (t_y/t0 = 0.21): a Q at the cap is an artefact (JT-WARN)
_Q_TRUST_REL          : float = 0.50                # … plus this fraction of |Q_in| (the vertex itself varies on the scale of |Q|: λ_FS falls ≈25 % between Q=0.016 and 0.026 Å)
_Q_TRUST_MIN_SCALE    : float = 0.05                # lower bound of the oscillation-adaptive scale of the window half-width
_Q_WINDOW_NPTS        : int   = 7                   # profile evaluations inside the window (spacing = half-width/2); the force root is refined inside the bracket of the grid minimum
_Q_FLAT_EV            : float = 1e-9                # eV: a window profile flatter than this is numerical noise → Q stays where it is
_Q_CYCLE_WINDOW       : int   = 7                   # signed-Q iterates inspected by the oscillation detector (catches period-2 and period-3 cycles)
_Q_CYCLE_ZIGZAG       : float = 0.5                 # fraction of consecutive Q increments that reverse direction above which Q is declared oscillating
_Q_CYCLE_AMP_MIN      : float = 5e-4                # Å: Q increments below this are noise, not an oscillation
_Q_THR_REL            : float = 2e-5                # Å (ABSOLUTE since the d^-7 law; was a fraction of lambda_hop): a Q change below this skips the vertex rebuild
_M_THR_REL            : float = 0.01                # absolute M change threshold
_EMA_NEW_WEIGHT       : float = 0.12                # EMA weight for V_d, Λ_inst
_SCF_DIVERGE_RATIO    : float = 1.05                # max_diff > prev × this → SCF classified as diverging
_SCF_STAGNATE_RATIO   : float = 0.95                # max_diff > prev × this (and not diverging) → SCF stagnating
_SCF_ALPHA_DECAY      : float = 0.95                # α *= this when SC+JT active and converging (mild damping)
_SCF_ALPHA_QMOVE_CAP  : float = 0.30                # α ≤ _MIXING × this while Q moves (|Q_mixed−Q| > _Q_THR_REL, most of the Q approach): this, not _SCF_ALPHA_DECAY, limits α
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
_MU_SC_DERIV_THRESH   : float = 1e-4                # eV; |Δ_s|+|Δ_d| above which dn/dμ is a centred numeric derivative (the analytic one holds at Δ = 0)
_MU_BACKTRACK_MAX     : int   = 6                   # max step-halvings per Newton iteration before declaring the direction unreliable
_MU_BACKTRACK_FLOOR   : float = 0.05                # minimum backtracking damping factor η before giving up on the current Newton direction

# ── Gap (Δ) update ───────────────────────────────────────────────────────────────────────────
_KERNEL_BLEND_DECAY   : float = 3.0                 # seeding only: kernel-direction weight × exp(−|D_fp|/(DECAY·seed_val)); 0 = constant weight (fixed point ≠ gap solution)
_ALPHA_MIX_2X2        : float = 0.6                 # blend weight of 2×2 eigenvector direction vs fixed-point gap update, 0 = pure fixed-point; 1 = pure 2×2 eigenvector
_BCS_SEED_FRACTION    : float = 0.1                 # BCS seed magnitude as fraction of t_eff
_DELTA_JUMP_CAP       : float = 5.0                 # max |Δ_new| / |Δ_current| ratio per iteration
_DELTA_ABS_FLOOR      : float = 1e-4                # eV — absolute |Δ| below which the jump limiter is bypassed (seed-gap free-growth phase). floor is ~0.7–2% of t0
_KERNEL_DIR_MIN_FRAC  : float = 0.5                 # below this fraction of the 2×2 eigenvector amplitude the 2×2 direction may dominate the mixing

# ── Physical thresholds (SC viability / Mott) ────────────────────────────────────────────────
_G_T_COHERENCE_MIN    : float = 0.10                # g_t floor for coherent ZRS band (δ<0.053 → incoherent FS). Used in: _scf_kick, Mott filter, _score, __main__ doping floor.
_V_CUT                : float = 20.0                # pairing vertex near-divergence detector threshold
_WIGNER_ECKART_DIV_FLOOR: float = 1e-6              # denominator floor in the Wigner–Eckart factor κ_c/(4 s_eff²)
_S_EFF_FLOOR          : float = 0.15                # below this physical-spin projection the scalar selected-axis κ is reported as NaN (unreliable); the Weiss field and RPA use the full tensor
_B1G_BLOCK_MIN_FRAC   : float = 0.02                # cutoff on ‖U6† B1g U7‖²/‖B1g_op‖_F² against an ill-conditioned 1/‖M‖⁴; not a selection rule once a static B1g field breaks C4

# ── Pairing-kernel basis ──────────────────────────────────────────────────────────────────────
# The FS projection uses the signed, Kramers-sewn pair basis psi_i(k)=z_i(k) phi_i(k).
_SYM_THRESH           : float = 1e-8                # symmetry-breaking floor for Δ_B1g_static / |Q| classification
_C4_SPECTRAL_TOL      : float = 1e-8                # eV: C4 is an exact symmetry of the normal-state BdG spectrum if max_{k,n}|E_n(k) − E_n(R·k)| is below this

_I2 = np.eye(2, dtype=complex)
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
_PAULI3 = (_SIGMA_X, _SIGMA_Y, _SIGMA_Z)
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
# p: form-factor parity under k → −k; only intra-doublet blocks tie p = +1 to the Kramers singlet (p = −1 triplets); inter-doublet blocks allow all four. Sigma_d splits a block only when mx == my; mixed-mirror labels are Eg components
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
        t, mx, my = gen
        # Exact continuous-momentum action g·k = (mx·kx + s, my·ky + s), s = π for the T_Q-containing elements (no lattice rounding).
        sh = np.pi if t == -1 else 0.0
        ratio = np.asarray(ff(mx * kx + sh, my * ky + sh), dtype=float)[ok] / base[ok]
        if not (np.all(np.abs(ratio - 1.0) < 1e-9) or np.all(np.abs(ratio + 1.0) < 1e-9)):
            raise ValueError("form factor is not a 1-D character of {E, T_Q} x D2h")
        out.append(int(np.sign(ratio[0])))
    return tuple(out)

def _scf_log(tag: str, msg: str, verbose: bool = True) -> None:
    """Thread-safe logger.  tag is left-padded to 18 chars so columns stay aligned."""
    if not verbose:
        return
    with _log_lock:
        print(f"[{tag:<18s}] {msg}", flush=True)


def _amplitude_text(eta: np.ndarray) -> str:
    """Mode amplitudes in meV for the logs: '20.000', or '(20.000, 3.000+2.000i)' for several modes."""
    parts = [f"{z.real * 1e3:.3f}" + (f"{z.imag * 1e3:+.3f}i" if z.imag else "") for z in np.atleast_1d(eta)]
    return parts[0] if len(parts) == 1 else "(" + ", ".join(parts) + ")"


def _delta_branch_view(Delta_vec: np.ndarray) -> np.ndarray:
    """View the common gap vector as (inter-doublet branch, Kramers component, harmonic)."""
    return np.asarray(Delta_vec, dtype=complex).reshape(_N_GAP_BRANCHES, _N_PAIR_COMPONENTS, _N_IRREP)

def _delta_flat_indices_for_branch(cols: np.ndarray, branch: int) -> np.ndarray:
    """Map branch-local (Kramers component, harmonic) coordinates to the flat gap vector."""
    return int(branch) * _N_BRANCH_IRREP + cols

def _pair_sector_label(key: tuple) -> str:
    return f"(p{key[0]:+d},mx{key[1]:+d},my{key[2]:+d}) {'/'.join(dict.fromkeys(_SECTOR_D4H[key]))}"

def _bond_irrep_scales(irrep_names, irrep_ff, w_cls, irrep_d4h) -> np.ndarray:
    """Bond-class weighted Weiss-field scale per irrep, Σ_class w_class·(weight of the class in the form factor); w_class may be signed.

    A1g / B1g scale is set to 0 when either
      (a) φ̃ = Σ_δ η_δ c_δ e^{ik·δ} ≡ 0 (only diagonal / on-site bonds: no B1g function
          on that shell, e.g. cc, cc2, cc3, cc4, s), or
      (b) the channel has no σd partner in _PARTNER_PAIRS, so the actual TRW
          block built from it is 0 and a non-zero scale would be inconsistent.
    Weights are normalised to Σ|c_δ|² = 1, so an NN-only channel has scale 1."""
    k = 2.0 * np.pi * np.arange(_BOND_GRID) / _BOND_GRID
    KX, KY = np.meshgrid(k, k, indexing='ij')
    _m = np.arange(_BOND_GRID)
    _m = np.where(_m > _BOND_GRID // 2, _m - _BOND_GRID, _m)
    DX, DY = np.meshgrid(_m, _m, indexing='ij')
    eta = np.sign(DX ** 2 - DY ** 2)
    ax = np.minimum(np.arange(_BOND_GRID), _BOND_GRID - np.arange(_BOND_GRID))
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
            np.asarray(irrep_ff[name](KX, KY), dtype=float), KX.shape)) / _BOND_GRID ** 2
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

def _cubic_spline(x: np.ndarray, y: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Cubic spline through (x, y) (scipy CubicSpline, not-a-knot) as plain arrays (breakpoints, coefficients): a CubicSpline may hold its array namespace,
    a module, which copy.deepcopy of ModelParams cannot copy."""
    s = CubicSpline(x, y)
    return np.array(s.x, dtype=float), np.array(s.c, dtype=float)

def _spline_eval(spline: Tuple[np.ndarray, np.ndarray], Q: float, nu: int = 0) -> np.ndarray:
    """Value (nu = 0) or first derivative (nu = 1) at Q of a _cubic_spline (the end pieces continue outside the breakpoints)."""
    x, c = spline
    i = int(np.clip(np.searchsorted(x, Q, side='right') - 1, 0, len(x) - 2))
    d = float(Q) - x[i]
    if nu == 0:
        return ((c[0, i] * d + c[1, i]) * d + c[2, i]) * d + c[3, i]
    return (3.0 * c[0, i] * d + 2.0 * c[1, i]) * d + c[2, i]

def _t2g_soc_cf_operators(lambda_soc: float, Delta_tetra: float, Delta_inplane: float = 0.0):
    """Build the 6-dim (3 t2g orbitals × 2 spin) SOC + crystal-field Hamiltonian and the operators needed to analyse it."""
    Lz = np.diag([1.0, 0.0, -1.0])
    Lp = np.array([[0, np.sqrt(2), 0], [0, 0, np.sqrt(2)], [0, 0, 0]], dtype=complex)
    Lm = Lp.T.conj()
    Lx = (Lp + Lm) / 2.0
    Ly = (Lp - Lm) / 2.0j
    
    H_SOC =  0.5 * lambda_soc * (np.kron(Lx, _SIGMA_X) + np.kron(Ly, _SIGMA_Y) + np.kron(Lz, _SIGMA_Z))
    # orbital operators embedded in the 6-dim spin space (⊗_I2) — e.g. for the B1g operator Lx²−Ly².
    Lx_t2g = np.kron(Lx, _I2)
    Ly_t2g = np.kron(Ly, _I2)
    Lz_t2g = np.kron(Lz, _I2)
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
# Straight bond: every t2g p–d path is π (σ enters only for tilted / buckled bonds); along x two t2g orbitals have an O partner:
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

def _sk_pp(l: float, m: float, n: float, V_pps: float, V_ppp: float) -> np.ndarray:
    """E[i, j] = <p_i|H|p_j> (Slater–Koster 1954) for i, j = (x, y, z); (l, m, n) = direction cosines of the O–O bond."""
    d = np.array([l, m, n], dtype=float)
    return V_ppp * np.eye(3) + (V_pps - V_ppp) * np.outer(d, d)

def _far_shell_geometry(bond: str) -> Tuple[np.ndarray, List[np.ndarray]]:
    """Second metal and the oxygens of a second- or third-neighbour pair (_FAR_SHELL_BONDS), in units of the metal–O distance, the first metal at the origin:
    the oxygens on the shortest metal–O–O(–O)–metal paths with nearest-neighbour O–O distance √2. (1, ±1): the four oxygens around the plaquette centre;
    (2, 0), (0, 2): the two end oxygens and the two bridging oxygens of the metal in between, which itself is left out (a hole there costs its U)."""
    bx, by = _FAR_SHELL_BONDS[bond]
    if abs(bx) == abs(by):
        O = [(1, 0), (0, by), (2, by), (1, 2 * by)]
    else:
        ex, ey = np.sign(bx), np.sign(by)
        O = [(ex, ey), (3 * ex, 3 * ey), (2 * ex - ey, 2 * ey + ex), (2 * ex + ey, 2 * ey - ex)]
    return 2.0 * np.array([bx, by], dtype=float), [np.array(o, dtype=float) for o in O]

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

def _compute_pair_correlator(k_weights: np.ndarray, Phi_irrep_k: np.ndarray, ev: np.ndarray, ec: np.ndarray, kT: float) -> np.ndarray:
    """Anomalous source projected onto the fixed orbital pair basis: F_bci = Σ_k w_k φ_i(k) Tr[T_bci† F(k)] / 8, F(k) = ⟨c c⟩ from the BdG spectrum.
    The same templates T_bci define Δ(k) in the BdG Hamiltonian and the full-BZ Cooper metric; no normal-band frame enters the gap coordinates."""
    f_all = _fermi_function(ev, kT)
    Ffull = -(ec[:, :2*_N_ORB, :] * f_all[:, None, :]) @ ec[:, 2*_N_ORB:, :].conj().transpose(0, 2, 1)
    out = np.einsum('kh,kij,bchij->bch', k_weights[:, None] * Phi_irrep_k, Ffull, _pairing_templates_cached().conj(), optimize=True) / 8.0
    return out.reshape(-1)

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
    degenerate_link_k = _degenerate_links(pair_k)
    degenerate_link_minus_k = _degenerate_links(pair_m)
    deg_k = _links_to_mask(degenerate_link_k)
    deg_m = _links_to_mask(degenerate_link_minus_k)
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
            'degenerate_link_k': degenerate_link_k.copy(),
            'degenerate_link_minus_k': degenerate_link_minus_k.copy(),
            'xi_minus_k': xi_m.copy()}
    if verbose:
        if info['max_kramers_split'] > 2e-6:
            _scf_log('BAND-WARN', f"normal-state pair grouping: max within-doublet splitting={info['max_kramers_split']:.2e} eV; Kramers grouping may cross a non-Kramers pair")
        if pair_gap < _BAND_DEGENERACY_TOL:
            _scf_log('BAND-WARN', f"two distinct Kramers doublets approach the same SIGNED energy (min |xi_n-xi_m|={pair_gap:.2e} eV); use a combined degenerate projector there")
        if mismatch > 2e-5:
            _scf_log('BAND-WARN', f"k / -k signed-band mismatch={mismatch:.2e} eV; check normal-state inversion / AFM sewing symmetry")
    return frame_k, frame_m, xi_k, info

@functools.lru_cache(maxsize=1)
def _pairing_templates_cached(pair7b_basis: tuple = None) -> np.ndarray:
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
    
    templates.setflags(write=False)
    return templates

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
    return np.einsum('...pa,cpq,...qb->...cab', np.asarray(frame_k).conj(), np.asarray(templates), np.asarray(frame_minus_k).conj(), optimize=True)

def _project_one_body_operators(frame: np.ndarray, operators: np.ndarray) -> np.ndarray:
    """Project a stack of one-body operators onto a frame of arbitrary width."""
    return np.einsum('...pa,cpq->...caq', np.asarray(frame).conj(),  np.asarray(operators), optimize=True)

def _pair_self_coupling(acc: Dict[str, Any], reps: np.ndarray) -> np.ndarray:
    """Singlet (identity-component) self-coupling of every FS representative row: K_00(r, r) of the complete pair space."""
    out = acc['d2'].sum(axis=0)[np.arange(len(reps)), reps, 0].copy()
    for (ir, ixx), K in acc['multi'].items():
        if ixx == reps[ir]:
            out[ir] = K.sum(axis=0)[0, 0]
    return out

def _fs_gap_norms(g_fs: np.ndarray, g_fs_row: np.ndarray, n_fs: int, Delta_vec: np.ndarray) -> np.ndarray:
    """‖Δ(k_F)‖ of every FS row: Hilbert–Schmidt norm of its complete projected pair matrix (flat amplitudes g_fs with row index g_fs_row)."""
    a = np.asarray(g_fs, dtype=complex) @ np.asarray(Delta_vec, dtype=complex)
    return np.sqrt(np.bincount(np.asarray(g_fs_row, dtype=int), weights=np.abs(a) ** 2, minlength=int(n_fs)))

def _kramers_frame(frame: np.ndarray) -> np.ndarray:
    """The same Θ_AF-closed subspace in a Kramers-paired basis (v₁, Θv₁, v₂, Θv₂, …), Θ = Θ_AF·K: its sewing is ⊕ iσ_y, SS = −1.

    The Cooper contraction of _pair_kernel_rows is covariant only under frame changes that keep SS ∝ 1, i.e. Sp(d) inside a Kramers-paired frame
    (for d = 2 every frame qualifies); an eigh frame of a degenerate multiplet is an arbitrary U(d) rotation and is brought to this form first."""
    d = int(frame.shape[1])
    cols: List[np.ndarray] = []
    for w in frame.T:
        if len(cols) == d:
            break
        v = w - sum(c * np.vdot(c, w) for c in cols) if cols else w.copy()
        nv = float(np.linalg.norm(v))
        if nv < 1e-6:
            continue
        v = v / nv
        cols.extend((v, _THETA_AF @ v.conj()))
    if len(cols) != d:
        raise RuntimeError('multiplet frame is not closed under Θ_AF')
    return np.column_stack(cols)

def _multiplet_pair_spin_basis(frame: np.ndarray, tau_candidates: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Complete pair basis of a d = 2g dimensional multiplet frame: the whole two-particle space H_G ⊗ H_G of the two Cooper legs.

    σ_a (a < d²) are Hermitian d×d matrices, Tr σ_a σ_b = 2δ_ab for every d (the d = 2 Pauli normalisation), each even (+1) or odd (−1) under the
    frame's time reversal X → S X* S†, S = −W†Θ_AF W* the sewing; the pair amplitude is F = σ_a S. Pauli: F is antisymmetric (even k parity) on
    the d(d−1)/2 even σ_a and symmetric (odd k parity) on the d(d+1)/2 odd ones. Order: 1, up to three AFM-odd physical vertices projected into the
    frame (the d = 2 pseudospin), then the Gram–Schmidt completion. Returns (sigma, pair = σS, left = ±S†σᵀS, parity)."""
    d = int(frame.shape[1])
    sewing = -frame.conj().T @ _THETA_AF @ frame.conj()
    theta = lambda X: sewing @ X.conj() @ sewing.conj().T
    seeds = [np.eye(d, dtype=complex)] + [frame.conj().T @ tau @ frame for tau in tau_candidates]
    for a in range(d):
        for b in range(a, d):
            for z in ((1.0,) if a == b else (1.0, 1j)):
                E = np.zeros((d, d), dtype=complex)
                E[a, b] = z
                seeds.append(E)
    basis, parity, n_spin = [], [], 0
    for i, X in enumerate(seeds):
        X = 0.5 * (X + X.conj().T)
        for par in ((1,) if i == 0 else (-1,) if i <= len(tau_candidates) else (-1, 1)):
            if 0 < i <= len(tau_candidates) and n_spin == 3:
                break
            Y = 0.5 * (X + par * theta(X))
            for B in basis:
                Y = Y - B * (np.trace(B @ Y).real / 2.0)
            norm = math.sqrt(max(float(np.trace(Y @ Y).real) / 2.0, 0.0))
            if norm > 1e-9:
                basis.append(Y / norm)
                parity.append(par)
                n_spin += int(0 < i <= len(tau_candidates))
        if len(basis) == d * d:
            break
    if len(basis) != d * d or sum(parity) != -d:
        raise RuntimeError(f'incomplete multiplet pair basis: {len(basis)} of {d * d} components, {parity.count(1)} even (expected {d * (d - 1) // 2})')
    sigma, parity = np.stack(basis), np.asarray(parity, dtype=int)
    pair_basis = np.einsum('aij,jk->aik', sigma, sewing)
    left_basis = parity[:, None, None] * np.einsum('ji,akj,kl->ail', sewing.conj(), sigma, sewing, optimize=True)
    return sigma, pair_basis, left_basis, parity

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
    """Select large gap amplitudes while spreading the stencil across distinct orbital/Kramers buckets.

    At each round, each non-empty bucket contributes at most one candidate; the buckets are
    visited in descending order of that candidate's |Delta|.  Thus n_max=1 always selects
    the globally largest amplitude, while a larger stencil avoids filling itself with many
    harmonics from one component before checking another component of comparable weight.
    """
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
        available = [b for b in range(n_bucket) if pos[b] < len(buckets[b])]
        if not available:
            break
        available.sort(key=lambda b: (-amp[buckets[b][pos[b]]], b))
        for b in available:
            if len(selected) >= n_max:
                break
            selected.append(buckets[b][pos[b]])
            pos[b] += 1
    return np.sort(np.asarray(selected, dtype=int))

def _trw_weight(amps, J_B1g) -> np.ndarray:
    """6×6 block weight of the transverse Weiss field (Hadamard factor of B1g_offdiag): amps[c]·J_B1g[c] on the inter-doublet block c of _PAIR_BLOCK_DOUBLETS[:3], its conjugate on the partner block."""
    W = np.zeros((_N_ORB, _N_ORB), dtype=complex)
    for (left, right), x, j in zip(_PAIR_BLOCK_DOUBLETS[:3], amps, J_B1g):
        L, R = _CHANNEL_ORB_IDX[left], _CHANNEL_ORB_IDX[right]
        W[np.ix_(L, R)], W[np.ix_(R, L)] = x * j, np.conj(x) * j
    return W

def _bare_blocks(O: np.ndarray) -> np.ndarray:
    """A local one-body operator on every sublattice pair, undressed (2, 2, 6, 6): the bare counterpart of Renormalisation.blocks."""
    return np.broadcast_to(np.asarray(O, dtype=complex), (2, 2) + np.shape(O))

def _trw_block_operators(B1g_op: np.ndarray, blocks) -> np.ndarray:
    """(3, 2, 2, 6, 6): the operator of each Ξ branch, the upper inter-doublet block c of B1g_op (_PAIR_BLOCK_DOUBLETS[:3]) on every sublattice pair, as `blocks`
    maps it (renorm.at(M).blocks: R_a†·R_b, the operator of the TRW term in H; _bare_blocks: the bare local operator). The block is cut BEFORE the dressing, as in H:
    where R mixes doublets (Γ6–Γ7b is symmetry-allowed) R†(B ∘ U_c)R differs from (R†BR) ∘ U_c, and only the first is the operator the branch-c field couples to."""
    out = []
    for left, right in _PAIR_BLOCK_DOUBLETS[:3]:
        cut = np.zeros((_N_ORB, _N_ORB))
        cut[np.ix_(_CHANNEL_ORB_IDX[left], _CHANNEL_ORB_IDX[right])] = 1.0
        out.append(blocks(np.asarray(B1g_op) * cut))
    return np.array(out)

def _compute_B1g_quadrupole(k_weights, Phi_irrep_k, ev, ec, kT, B_ops):
    """
    Particle-hole B1g transition densities of the three inter-doublet blocks (Γ6–Γ7a, Γ6–Γ7b, Γ7a–Γ7b; _IDX_TRW). B_ops[c, a, b] (_trw_block_operators) is the 6×6
    operator of branch c between sublattices a, b ∈ (A, B), contracted over all six orbitals.

    On-site / NNN: staggered sublattice combination (A-B)/2
    NN:            inter-sublattice bond correlator O_AB + O_BA
    """
    uA, uB, vA, vB = _get_nambu_spinors(ec)
    f_n  = _fermi_function(ev, kT)
    fbar = 1.0 - f_n

    spinors = ((uA, vA), (uB, vB))
    Quad67 = np.zeros(_N_QUAD67, dtype=complex)
    for idx, B in zip(_IDX_TRW, np.asarray(B_ops, dtype=complex)):

        def _ph(a: int, b: int) -> np.ndarray:
            """⟨c†_a B_ab c_b⟩ per k and band: the particle part weighted by f, the hole part by 1 − f."""
            (u_a, v_a), (u_b, v_b) = spinors[a], spinors[b]
            return (np.einsum('kan,ab,kbn->kn', u_a.conj(), B[a, b], u_b) * f_n
                    + np.einsum('kan,ab,kbn->kn', v_a, B[a, b].conj(), v_b.conj()) * fbar)

        bond, stag = _ph(0, 1) + _ph(1, 0), _ph(0, 0) - _ph(1, 1)
        for i_irr, name in enumerate(_IRREP_NAMES):
            if _is_nn_bond(name) or _is_onsite(name) or _is_nnn_bond(name):
                Quad67[idx[i_irr]] = np.einsum('k,k,kn->', k_weights, Phi_irrep_k[:, i_irr], bond if _is_nn_bond(name) else stag) / 4.0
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

def _phonon_retardation(kT: float, omega0: float, W: float) -> float:
    """Factor r of the phonon line in the static Cooper vertex: the Einstein propagator D(iν) = D(0)·ω₀²/(ω₀² + ν²) reduced to a static coupling.
    Linearised gap equation at the lowest fermionic frequency πkT with a constant gap below the band cut-off W (the range of the static kernel):
        r = Σ_m [ω₀²/(ω₀² + ν_m²)] / |2m+1|  ÷  Σ_m 1/|2m+1|,   ν_m = 2πkT·m,   πkT·|2m+1| < W,
    so r·g²/K in the instantaneous kernel gives the retarded eigenvalue (the BCS cut-off ω₀ instead of W). r → 1 for ω₀ ≫ W; the mass renormalisation
    Z = 1 + λ_ph of the same reduction is left out (λ_ph = N(0)g²/K ≪ 1 here)."""
    m = np.arange(-int(W / (math.pi * kT)) - 1, int(W / (math.pi * kT)) + 1)
    m = m[math.pi * kT * np.abs(2 * m + 1) < W]
    if not m.size:
        return 1.0
    w = 1.0 / np.abs(2 * m + 1)
    return float(np.sum(w / (1.0 + (2.0 * math.pi * kT * m / omega0) ** 2)) / np.sum(w))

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
    """Map a spin-orbital index of a two-metal cluster (d1 = 0..5, d2 = 12..17, every other six-block a ligand site) to (site, channel m, spin s); ligand sites
    are labelled ('p', block)."""
    if sp < 6:
        return 'd1', sp // 2, sp % 2
    if 12 <= sp < 18:
        return 'd2', (sp - 12) // 2, (sp - 12) % 2
    return ('p', sp // 6), (sp % 6) // 2, sp % 2

def _kanamori_pairs(U: float, J: float) -> np.ndarray:
    """Full rotation-invariant Kanamori interaction (U' = U − 2J) of one t2g site on the 15 sorted spin-orbital pairs of the (Lz⊗spin) basis,
    built in the real (xz, yz, xy) basis (density-density + spin-flip + pair-hopping) and rotated with _U_ORB. Multiplets (E−U)/J: −3 (×9), −1 (×5), +2 (×1)."""
    V = _kanamori_tensor(U, J)
    pr = list(itertools.combinations(range(6), 2))
    return np.array([[V[a, b, c, d] - V[a, b, d, c] for (c, d) in pr] for (a, b) in pr])

def _kanamori_tensor(U: float, J: float) -> np.ndarray:
    """V[a,b,c,d] of the rotation-invariant Kanamori interaction in the (Lz⊗spin) basis, H_int = ½ Σ V_abcd c†_a c†_b c_d c_c (same object _kanamori_pairs antisymmetrises)."""
    u = np.zeros((3,) * 4)
    for a in range(3):
        u[a, a, a, a] = U
        for b in set(range(3)) - {a}:
            u[a, b, a, b], u[a, b, b, a], u[a, a, b, b] = U - 2.0 * J, J, J
    ul = np.einsum('ma,nb,pc,qd,abcd->mnpq', _U_ORB, _U_ORB, _U_ORB.conj(), _U_ORB.conj(), u)
    return np.einsum('mnpq,ik,jl->minjpkql', ul, np.eye(2), np.eye(2)).reshape(6, 6, 6, 6)

def _ordered_kanamori(U_ord: np.ndarray, U: float, J: float) -> np.ndarray:
    """The Kanamori tensor in the ordered doublet basis f†_a = Σ_p U_ord[p,a] c†_p."""
    return np.einsum('pqrs,pa,qb,rc,sd->abcd', _kanamori_tensor(U, J), U_ord.conj(), U_ord.conj(), U_ord, U_ord)

def _risb_herm_from_vec(v: np.ndarray, n: int) -> np.ndarray:
    H = np.zeros((n, n), dtype=complex)
    H[np.diag_indices(n)] = v[:n]
    k = n
    for a in range(n):
        for b in range(a + 1, n):
            H[a, b] = v[k] + 1j * v[k + 1]
            H[b, a] = np.conj(H[a, b])
            k += 2
    return H

def _risb_vec_from_herm(H: np.ndarray) -> np.ndarray:
    n = H.shape[0]
    v = list(np.real(np.diag(H)))
    for a in range(n):
        for b in range(a + 1, n):
            v += [H[a, b].real, H[a, b].imag]
    return np.asarray(v)

def _risb_sqrt_delta(Delta: np.ndarray, reg: float = 1e-10):
    """M = √(Δ(1−Δ)) and its eigen-decomposition (eigenvalues clipped to [0,1]; g floored at `reg` so M stays invertible for (almost) empty/full flavours)."""
    d, V = np.linalg.eigh(Delta)
    d = np.clip(d, 0.0, 1.0)
    g = np.sqrt(np.maximum(d * (1.0 - d), reg ** 2))
    return (V * g) @ V.conj().T, d, V, g

def _risb_divided_difference(d: np.ndarray, g: np.ndarray) -> np.ndarray:
    """K_ij = (g_i − g_j)/(d_i − d_j) (derivative g'(d) on the diagonal / for degenerate pairs): dM = V [K ∘ (V† dΔ V)] V†."""
    K = np.zeros((len(d), len(d)))
    for i in range(len(d)):
        for j in range(len(d)):
            if abs(d[i] - d[j]) > 1e-7:
                K[i, j] = (g[i] - g[j]) / (d[i] - d[j])
            else:
                dm = 0.5 * (d[i] + d[j])
                K[i, j] = (1.0 - 2.0 * dm) / (2.0 * max(np.sqrt(max(dm * (1.0 - dm), 1e-20)), 1e-10))
    return K

class _RisbNormalState:
    """Self-consistent normal-state RISB for M flavours (M=_N_ORB) with an arbitrary local one-/two-body Hamiltonian (c = R f, H_qp = R†εR + λ).

    The lattice quasiparticle occupations use finite kT, but the embedding selects and equally averages only the exactly degenerate local ground states (_ground). Thus this is a zero-temperature local embedding approximation, not a full finite-T RISB impurity density matrix; it needs checking when local multiplet gaps are comparable to kT."""

    def __init__(self, h_loc: np.ndarray, V_loc: np.ndarray, eps_k: np.ndarray, kT: float, n_target: float, sym_ops: Optional[np.ndarray] = None, kramers_Y: Optional[np.ndarray] = None, parity: bool = False):
        M = h_loc.shape[0]
        self.M, self.kT, self.n_target, self.eps_k = M, float(kT), float(n_target), eps_k
        self.sym_ops, self.kramers_Y = sym_ops, kramers_Y              # local point group (conjugation) and Θ = Y·K: R and λ are projected on the invariant subspace
        L = 2 * M
        if parity:                                                    # Nambu embedding: the fermion-parity sector (−1)^N = (−1)^M of all 2M modes
            allst = np.arange(1 << L, dtype=np.int64)
            odd = np.array([bin(int(x)).count("1") & 1 for x in allst]) != (M & 1)
            basis, below = allst[~odd], allst[odd]
        else:
            basis = np.array(sorted(sum(1 << i for i in c) for c in itertools.combinations(range(L), M)), dtype=np.int64)
            below = np.array(sorted(sum(1 << i for i in c) for c in itertools.combinations(range(L), M - 1)), dtype=np.int64)
        self.basis, self.below, self.dim = basis, below, len(basis)
        self.A = []                                                   # c_p : sector M → M−1 (parity: even → odd); Jordan–Wigner, ascending bit order
        for p in range(L):
            has = np.nonzero((basis >> p) & 1)[0]
            st = basis[has]
            par = np.array([bin(int(s) & ((1 << p) - 1)).count("1") & 1 for s in st])
            self.A.append(csr_matrix(((1.0 - 2.0 * par), (np.searchsorted(below, st ^ (1 << p)), has)), shape=(len(below), self.dim)))
        self.E = {(p, q): (self.A[p].T @ self.A[q]).tocsr() for p in range(L) for q in range(L)}      # c†_p c_q within the sector
        d = self.dim
        H = csr_matrix((d, d), dtype=complex)
        for a in range(M):
            for b in range(M):
                if abs(h_loc[a, b]) > 1e-14:
                    H = H + h_loc[a, b] * self.E[(a, b)]
        for p in range(M):
            for r in range(M):
                Z = csr_matrix((d, d), dtype=complex)
                for q in range(M):
                    for s in range(M):
                        if abs(V_loc[p, q, r, s]) > 1e-14:
                            Z = Z + V_loc[p, q, r, s] * self.E[(q, s)]
                if Z.nnz:
                    H = H + 0.5 * (self.E[(p, r)] @ Z)                # c†_p c†_q c_s c_r = E_pr E_qs − δ_qr E_ps
        for p in range(M):
            for s in range(M):
                w = sum(V_loc[p, q, q, s] for q in range(M))
                if abs(w) > 1e-14:
                    H = H - 0.5 * w * self.E[(p, s)]
        self.Hloc = H.tocsr()
        self.nc = sum((self.E[(a, a)] for a in range(M)), csr_matrix((d, d)))
        self.n_phys = np.array([bin(int(s) & ((1 << M) - 1)).count("1") for s in basis])               # physical occupation of every embedding basis state
        self.herm_err = float(abs(self.Hloc - self.Hloc.conj().T).max())

    def _ground(self, H, deg_tol: float = 1e-7):
        from scipy.sparse.linalg import eigsh, ArpackNoConvergence
        H = H.tocsr()
        k = 8
        while True:
            if H.shape[0] <= 256:                                      # small sectors (few flavours): dense
                w, v = np.linalg.eigh(H.toarray())
            else:
                try:
                    w, v = eigsh(H, k=k, which='SA', tol=1e-10, v0=np.random.default_rng(1).standard_normal(H.shape[0]) + 0j, ncv=min(H.shape[0] - 1, 3 * k + 20), maxiter=600)
                except ArpackNoConvergence:                            # strongly degenerate manifolds: dense fallback
                    w, v = np.linalg.eigh(H.toarray()); w, v = w[:40], v[:, :40]
            o = np.argsort(w); w, v = w[o], v[:, o]
            if not np.isfinite(w[0]):                                  # a root-finder trial point off the physical domain (caught in solve)
                raise FloatingPointError("embedding spectrum not finite")
            sel = w <= w[0] + deg_tol
            if sel.sum() < len(w) or k >= 40 or H.shape[0] <= 256:
                break
            k *= 2
        return w[0], np.linalg.qr(v[:, sel])[0]

    def _expect(self, psi):
        ng, L = psi.shape[1], 2 * self.M
        W = [self.A[p] @ psi for p in range(L)]
        out = np.zeros((L, L), dtype=complex)
        for p in range(L):
            for q in range(p, L):
                out[p, q] = sum(np.vdot(W[p][:, k], W[q][:, k]) for k in range(ng)) / ng
                out[q, p] = np.conj(out[p, q])
        return out

    def quasiparticle(self, R, lam):
        Hk = np.einsum('ba,kbc,cd->kad', R.conj(), self.eps_k, R) + lam[None]
        w, U = np.linalg.eigh(Hk)
        f = 0.5 * (1.0 - np.tanh(w / (2.0 * self.kT)))
        P = np.einsum('kai,ki,kbi->kab', U, f, U.conj())
        Pm = P.mean(0)
        return dict(Delta=Pm.T,
                    Ekin=float(np.einsum('ba,kbc,cd,kda->', R.conj(), self.eps_k, R, P).real / len(self.eps_k)),
                    Xi=np.einsum('kab,bc,kcd->ad', self.eps_k, R, P) / len(self.eps_k))

    @staticmethod
    def _kinetic_gradient(R, Xi, Delta):
        """G_ab = ∂E_kin/∂Δ_ab at fixed x = ⟨c†b⟩ (R* = x M⁻¹), through divided differences of g(d) = √(d(1−d)); any flavour dimension (Nambu: 2M)."""
        M = Delta.shape[0]
        Mm, d, V, g = _risb_sqrt_delta(Delta)
        K, Minv = _risb_divided_difference(d, g), np.linalg.inv(Mm)

        def dE(B):
            dMat = V @ (K * (V.conj().T @ B @ V)) @ V.conj().T
            return 2.0 * np.real(np.sum(Xi * (-R.conj() @ dMat @ Minv)))
        G = np.zeros((M, M), dtype=complex)
        for a in range(M):
            B = np.zeros((M, M), dtype=complex); B[a, a] = 1.0; G[a, a] = dE(B)
            for b in range(a + 1, M):
                B = np.zeros((M, M), dtype=complex); B[a, b] = B[b, a] = 1.0; s_ = dE(B)
                B = np.zeros((M, M), dtype=complex); B[a, b] = 1j; B[b, a] = -1j; t_ = dE(B)
                G[a, b] = 0.5 * (s_ - 1j * t_); G[b, a] = np.conj(G[a, b])
        return G

    def _h_emb(self, D, Lc, mu, dh=None):
        """H_emb = H_loc − μN_c (+ Σ dh_ab c†_a c_b) + Σ (D_αa c†_α b_a + h.c.) + Σ Lc_ab b†_a b_b."""
        M = self.M
        H = self.Hloc - mu * self.nc
        if dh is not None:
            for a, b in zip(*np.nonzero(np.abs(dh) > 1e-14)):
                H = H + dh[a, b] * self.E[(int(a), int(b))]
        for al in range(M):
            for a in range(M):
                if abs(D[al, a]) > 1e-14:
                    t = D[al, a] * self.E[(al, M + a)]
                    H = H + t + t.conj().T
        for a in range(M):
            for b in range(M):
                if abs(Lc[a, b]) > 1e-14:
                    H = H + Lc[a, b] * self.E[(M + a, M + b)]
        return H

    def embedding(self, R, lam, mu, qp, dh=None):
        """Embedding ground state; `dh` is an optional extra local one-body term Σ dh_ab c†_a c_b on the physical orbitals (a static field)."""
        M = self.M
        Minv = np.linalg.inv(_risb_sqrt_delta(qp['Delta'])[0])
        H = self._h_emb(qp['Xi'] @ Minv.conj(), lam - self._kinetic_gradient(R, qp['Xi'], qp['Delta']), mu, dh)
        E0, psi = self._ground(H)
        ex = self._expect(psi)
        Dt = np.eye(M) - ex[M:, M:]
        Hl = self.Hloc @ psi
        prob = np.sum(np.abs(psi) ** 2, axis=1) / psi.shape[1]
        return dict(Dt=0.5 * (Dt + Dt.conj().T), x=ex[:M, M:], nc=float(np.trace(ex[:M, :M]).real), rho=ex[:M, :M], ndeg=psi.shape[1],
                    Eloc=float(sum(np.vdot(psi[:, k], Hl[:, k]) for k in range(psi.shape[1])).real / psi.shape[1]),
                    P_N=np.array([prob[self.n_phys == n].sum() for n in range(M + 1)]))

    def residual(self, u, dh=None):
        """Root residual at u = pack(R, λ, μ); `dh` a static field on the physical orbitals of the embedding (embedding); the state is left in self._last."""
        n = self.M * self.M
        R_raw = (u[:n] + 1j * u[n:2 * n]).reshape(self.M, self.M)
        lam_raw = _risb_herm_from_vec(u[2 * n:3 * n], self.M)
        mu = float(u[3 * n])

        R = _local_symmetrize(R_raw, self.sym_ops, self.kramers_Y) if self.sym_ops is not None else R_raw
        lam = _local_symmetrize(lam_raw, self.sym_ops, self.kramers_Y) if self.sym_ops is not None else lam_raw
        qp = self.quasiparticle(R, lam)
        e = self.embedding(R, lam, mu, qp, dh)
        Rn = (e['x'] @ np.linalg.inv(_risb_sqrt_delta(e['Dt'])[0])).conj()
        self._last = dict(qp=qp, e=e, R=R, lam=lam, mu=mu, R_raw=R_raw, lam_raw=lam_raw)
        rR = Rn - R_raw
        rlam = e['Dt'] - qp['Delta']
        if self.sym_ops is not None:
            rlam = rlam + (lam_raw - lam)
        return np.concatenate([rR.real.ravel(), rR.imag.ravel(), _risb_vec_from_herm(rlam), [e['nc'] - self.n_target]])

    def pack(self, R, lam, mu):
        return np.concatenate([R.real.ravel(), R.imag.ravel(), _risb_vec_from_herm(lam), [mu]])

    def solve(self, u0, tol: float = 1e-9, maxiter: int = 600):
        """Anderson mixing, then Newton–Broyden (_newton_broyden) in the subspace invariant under the local symmetries (_neel_invariant_basis; the singular-
        value cut drops the gauge modes among doublets of equal symmetry, which stall MINPACK), then MINPACK hybr, each started from the best point found
        so far (every residual evaluation is tracked). Returns (u, |F(u)|) of the best point; self._last is left at that point, self.solve_info holds each
        method's exit message."""
        from scipy.optimize import root
        best = [np.asarray(u0, dtype=float).copy(), float(np.linalg.norm(self.residual(u0)))]

        def tracked_residual(u):
            r = self.residual(u)
            nr = float(np.linalg.norm(r))
            if nr < best[1]:
                best[0], best[1] = np.array(u, dtype=float), nr
            return r
        self.solve_info = []
        for method, opt in (('anderson', dict(maxiter=maxiter, jac_options=dict(M=12, w0=0.03, alpha=0.5))), ('newton', None), ('hybr', dict(maxfev=2000))):
            if best[1] < tol:
                break
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                try:
                    if method == 'newton':
                        u_b = best[0].copy()
                        B = _neel_invariant_basis(self, u_b) if self.sym_ops is not None else np.eye(len(u_b))
                        _newton_broyden(lambda v: tracked_residual(u_b + B @ v), np.zeros(B.shape[1]))
                        self.solve_info.append(f"newton: {B.shape[1]} invariant coordinates (best |res| {best[1]:.1e})")
                        continue
                    out = root(tracked_residual, best[0].copy(), method=method, tol=tol, options=opt)
                    self.solve_info.append(f"{method}: {out.message.strip().rstrip('.')} (nfev {getattr(out, 'nfev', getattr(out, 'nit', 0))}, best |res| {best[1]:.1e})")
                except (ValueError, FloatingPointError, np.linalg.LinAlgError, OverflowError) as err:
                    self.solve_info.append(f"{method}: {type(err).__name__} (best |res| {best[1]:.1e})")
        self.residual(best[0])
        return best[0], best[1]

def _local_symmetrize(X: np.ndarray, sym_ops: np.ndarray, kramers_Y: np.ndarray) -> np.ndarray:
    """Projection of a local operator (R, λ) on the subspace invariant under the local point group (g X g†, g ∈ sym_ops) and an antiunitary Θ = Y·K
    (time reversal, or time reversal times a point operation in a magnetic group)."""
    X = np.mean([g @ X @ g.conj().T for g in sym_ops], axis=0)
    return 0.5 * (X + kramers_Y @ X.conj() @ kramers_Y.conj().T)

def _slater_populations(Delta: np.ndarray) -> np.ndarray:
    """P_N (N = 0…n) of a Slater determinant whose local one-body density matrix is Delta: coefficients of Π_a (1 − d_a + d_a z), d_a = eig(Delta)."""
    poly = np.array([1.0])
    for d in np.clip(np.linalg.eigvalsh(0.5 * (Delta + Delta.conj().T)), 0.0, 1.0):
        poly = np.convolve(poly, [1.0 - d, d])
    return poly

def risb_normal_state(h_loc: np.ndarray, V_loc: np.ndarray, eps_k: np.ndarray, doping: float, kT: float, n_steps: int = _RISB_STEPS, sym_ops: Optional[np.ndarray] = None, kramers_Y: Optional[np.ndarray] = None, verbose: bool = False) -> Dict[str, Any]:
    """RISB interaction continuation V → f·V, f: 0 → 1, at fixed filling; the local symmetries (sym_ops, Θ = Y·K) are imposed in the root residual.

    Steps start at 1/n_steps; a step that does not reach |residual| < _RISB_RES_TOL is retried with half the step from the last converged point
    (the step grows back by ×2 after a success). A step below 1/(n_steps·_RISB_MIN_STEP_DIV) raises: an unconverged R, λ is never returned."""
    M = h_loc.shape[0]
    n_target = 1.0 - doping
    eye = np.eye(M)

    def _n0(mu: float) -> float:
        w = np.linalg.eigvalsh(eps_k + (h_loc - mu * eye)[None])
        return float(_fermi_function(w, kT).sum(axis=1).mean())
    
    mu0 = float(brentq(lambda mu: _n0(mu) - n_target, -50.0, 50.0, xtol=1e-12))
    lam0 = h_loc - mu0 * eye
    qp0 = _RisbNormalState(h_loc, 0.0 * V_loc, eps_k, kT, n_target).quasiparticle(eye.astype(complex), lam0)
    E0 = float(qp0['Ekin'])

    R, lam, mu_emb = eye.astype(complex), lam0.astype(complex), mu0
    path = []
    f, step, step_max = 0.0, 1.0 / n_steps, 1.0 / n_steps
    while f < 1.0 - 1e-12:
        f_try = min(1.0, f + step)
        s = _RisbNormalState(h_loc, f_try * V_loc, eps_k, kT, n_target, sym_ops, kramers_Y)
        u, res = s.solve(s.pack(R, lam, mu_emb))
        if not res < _RISB_RES_TOL:
            step *= 0.5
            if verbose:
                _scf_log("RISB", f"f={f_try:.4f}  |res|={res:.1e} ≥ {_RISB_RES_TOL:g}: step halved to {step:.4f} from f={f:.4f}; " + "; ".join(s.solve_info))
            if step < step_max / _RISB_MIN_STEP_DIV:
                raise RuntimeError(f"RISB continuation failed at f={f_try:.4f} (|residual|={res:.1e}) with the step {2 * step:.2e}; no renormalisation is returned")
            continue
        last = s._last
        R, lam, mu_emb, f = last['R'].copy(), last['lam'].copy(), float(last['mu']), f_try
        path.append(dict(f=float(f), residual=float(res), R=R, lam=lam, mu=mu_emb, Ekin_ratio=float(last['qp']['Ekin']) / E0, P_N=last['e']['P_N'].copy(), Delta=last['qp']['Delta'].copy()))
        step = min(2.0 * step, step_max)
        if verbose:
            _scf_log("RISB", f"f={f:.4f}  |res|={res:.1e}  diag(R†R)={np.round(np.real(np.diag(R.conj().T @ R)), 3)}  E_kin/E_kin(U=0)={path[-1]['Ekin_ratio']:.3f}")
    out = dict(path[-1])
    Rg, lamg = _risb_hermitian_gauge(out['R'], out['lam'])
    res_g = float(np.linalg.norm(s.residual(s.pack(Rg, lamg, out['mu']))))
    if res_g < _RISB_RES_TOL:
        out.update(R=Rg, lam=lamg, residual=res_g)
    elif verbose:
        _scf_log("RISB", f"Hermitian gauge not a root (|res|={res_g:.1e}); the solver's gauge is kept")
    out.update(path=path, converged=True, P_N0=_slater_populations(out['Delta']), lam0=lam0, mu0=mu0)
    return out

def _risb_hermitian_gauge(R: np.ndarray, lam: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Gauge f → W†f of a RISB saddle point with R = P W (polar): R → P = (R R†)^½, λ → W λ W†. The root solver leaves the U(n) freedom among quasi-particle
    flavours of equal symmetry (two doublets of the same irrep) path dependent; in this gauge the flavours are closest to the physical orbitals, so the bare
    local vertices of the f basis and the branch-diagonal pair legs are least gauge sensitive (measured: max|R_offdiag| 0.085 → 0.020, dropped R⊗R weight 5 % → 0.3 %)."""
    U, sv, Vh = np.linalg.svd(np.asarray(R, dtype=complex))
    W = U @ Vh
    return (U * sv) @ U.conj().T, W @ np.asarray(lam, dtype=complex) @ W.conj().T

class _RisbModulatedState(_RisbNormalState):
    """The normal RISB state with every site carrying u_i = u0 + (u − u0) cos(q·r_i), u = (R, λ) of the reference site r = 0 and u0 = (R0, λ0) the uniform saddle
    point: at linear order the response of the uniform state to a field ∝ cos(q·r) (q commensurate with the k mesh of eps_k). The mesh folds into the cosets
    k_n = κ + n q (n = 0…L−1); the modulation couples k_n to k_n±q (first order) and k_n±2q (second order, cancels in central differences). quasiparticle
    returns the moments of the reference site. q = 0 is the uniform state, q = (π, π) the Néel field."""

    def __init__(self, h_loc: np.ndarray, V_loc: np.ndarray, eps_k: np.ndarray, kT: float, n_target: float, q: Tuple[float, float], R0: np.ndarray, lam0: np.ndarray):
        super().__init__(h_loc, V_loc, eps_k, kT, n_target)
        nk = int(round(np.sqrt(len(eps_k))))
        shift = np.rint(np.asarray(q, dtype=float) * nk / (2.0 * np.pi)).astype(int) % nk
        if not np.allclose(np.exp(1j * 2.0 * np.pi * shift / nk), np.exp(1j * np.asarray(q, dtype=float))):
            raise ValueError(f"q = {q} is not commensurate with the {nk}×{nk} k mesh")
        ix, iy = np.divmod(np.arange(nk * nk), nk)
        L = nk // int(np.gcd.reduce([nk, *shift]))                                   # order of q on the mesh
        orbit = np.array([((ix + n * shift[0]) % nk) * nk + (iy + n * shift[1]) % nk for n in range(L)])
        self.coset = orbit[:, orbit.min(axis=0) == np.arange(nk * nk)]                # (L, cosets): k index of κ + n q
        self.L, self.R0, self.lam0 = L, np.asarray(R0, dtype=complex), np.asarray(lam0, dtype=complex)

    def quasiparticle(self, R, lam):
        return self._folded(R, lam, self.R0, self.lam0)

    def _folded(self, R, lam, R0, lam0):
        """Moments of the reference site with u = (R, λ) about the mean (R0, λ0); Ekin is the kinetic energy, Omega the grand potential of the quasi-particles
        (their chemical potential is in λ) per site."""
        M, L = self.M, self.L
        dR, dl = R - R0, lam - lam0
        eps = self.eps_k[self.coset]                                                  # (L, cosets, M, M): ε(κ + n q)
        H = np.zeros((eps.shape[1], L, L, M, M), dtype=complex)                       # [κ, n (row: f†_{k_n}), m (column: f_{k_m})], kinetic part
        Hl = np.zeros_like(H)                                                         # the λ part
        for m in range(L):
            H[:, m, m] += R0.conj().T @ eps[m] @ R0
            Hl[:, m, m] += lam0
            for s in (1, -1):
                H[:, (m + s) % L, m] += 0.5 * (dR.conj().T @ eps[m] @ R0 + R0.conj().T @ eps[(m + s) % L] @ dR)
                Hl[:, (m + s) % L, m] += 0.5 * dl
                for s2 in (1, -1):
                    H[:, (m + s + s2) % L, m] += 0.25 * dR.conj().T @ eps[(m + s2) % L] @ dR
        H, Hl = (X.transpose(0, 1, 3, 2, 4).reshape(-1, L * M, L * M) for X in (H, Hl))
        w, U = np.linalg.eigh(H + Hl)
        f = 0.5 * (1.0 - np.tanh(w / (2.0 * self.kT)))
        P_full = np.einsum('kai,ki,kbi->kab', U, f, U.conj())
        P = P_full.reshape(-1, L, M, L, M).sum(axis=3)                                # Σ_m ⟨f†_{k_m} f_{k_n}⟩ (κ, n, M, M)
        hop = np.stack([eps[n] @ R0 + 0.5 * (eps[(n + 1) % L] + eps[(n - 1) % L]) @ dR for n in range(L)], axis=1)
        return dict(Delta=P.sum(axis=(0, 1)).T / len(self.eps_k), Xi=np.einsum('knab,knbc->ac', hop, P) / len(self.eps_k),
                    Ekin=float(np.real(np.einsum('kab,kba->', H, P_full))) / len(self.eps_k), Omega=-self.kT * float(np.sum(np.logaddexp(0.0, -w / self.kT))) / len(self.eps_k))


class _RisbNeelState(_RisbModulatedState):
    """Two-sublattice (Néel) RISB, exact at q = (π, π): site A carries u = (R, λ), site B its time-reversed image ΘuΘ⁻¹ (Θ = Y·K reverses the moment). The folded
    quasi-particle problem of _RisbModulatedState about the mean R0 = (R + Y R* Yᵀ)/2 (λ likewise); the embedding of A is solved and B follows by symmetry.
    R and λ of A are projected on the magnetic point group of a moment along moment_ops: the g ∈ sym_ops that keep every moment operator, and Θg for
    those that reverse it. The field `dh` of residual acts on the physical orbitals of A (ΘdhΘ⁻¹ on B: staggered for a moment operator)."""

    def __init__(self, h_loc: np.ndarray, V_loc: np.ndarray, eps_k: np.ndarray, kT: float, n_target: float, kramers_Y: np.ndarray, sym_ops: np.ndarray, moment_ops: np.ndarray):
        M = h_loc.shape[0]
        super().__init__(h_loc, V_loc, eps_k, kT, n_target, (np.pi, np.pi), np.eye(M, dtype=complex), np.zeros((M, M), dtype=complex))
        self.Y = np.asarray(kramers_Y, dtype=complex)
        sign = [sum(np.real(np.vdot(O, g @ O @ g.conj().T)) for O in moment_ops) / sum(np.real(np.vdot(O, O)) for O in moment_ops) for g in sym_ops]
        self.sym_ops = np.array([g for g, s in zip(sym_ops, sign) if s > 0.5])
        self.kramers_Y = next(g for g, s in zip(sym_ops, sign) if s < -0.5) @ self.Y

    def quasiparticle(self, R, lam):
        return self._folded(R, lam, 0.5 * (R + self.Y @ R.conj() @ self.Y.T), 0.5 * (lam + self.Y @ lam.conj() @ self.Y.T))

def _neel_invariant_basis(st: '_RisbNeelState', u0: np.ndarray) -> np.ndarray:
    """Orthonormal basis of the (R, λ, μ) subspace invariant under the (magnetic) point group of st, normal or Néel (the projector of _local_symmetrize,
    by its action on unit vectors)."""
    n = st.M * st.M

    def project(u):
        sym = lambda X: _local_symmetrize(X, st.sym_ops, st.kramers_Y)
        return st.pack(sym((u[:n] + 1j * u[n:2 * n]).reshape(st.M, st.M)), sym(_risb_herm_from_vec(u[2 * n:3 * n], st.M)), u[3 * n])
    P = np.stack([project(e) - project(0.0 * e) for e in np.eye(len(u0))], axis=1)
    U, sv, _ = np.linalg.svd(P)
    return U[:, sv > 0.5]                                                              # P is a projector

def _newton_broyden(F: Callable, v: np.ndarray, J: Optional[np.ndarray] = None, fd: float = 1e-6) -> Tuple[np.ndarray, np.ndarray, float]:
    """Root of the (overdetermined, gauge-degenerate) residual F by Newton steps: least squares with the singular-value cut _NEEL_GAUGE_RCOND, step halving
    while |F| rises, Broyden updates of the forward-difference Jacobian (or of J, if given), rebuilt after a step that does not halve |F|; two such slow steps
    on a new Jacobian end it (no root nearby). Returns (v, J at v, |F|)."""
    r, stalled = F(v), 0
    for _ in range(_NEEL_NEWTON_ITER):
        if np.linalg.norm(r) < _RISB_RES_TOL or stalled == 2:
            break
        fresh = J is None
        if fresh:
            J = np.stack([(F(v + fd * e) - r) / fd for e in np.eye(len(v))], axis=1)
        step = -np.linalg.lstsq(J, r, rcond=_NEEL_GAUGE_RCOND)[0]
        r_new = F(v + step)
        while np.linalg.norm(r_new) > np.linalg.norm(r) and np.linalg.norm(step) > _NEEL_MIN_DAMPING * np.linalg.norm(v):
            step *= 0.5
            r_new = F(v + step)
        slow = np.linalg.norm(r_new) > 0.5 * np.linalg.norm(r)
        stalled += fresh and slow
        J = None if slow else J + np.outer(r_new - r - J @ step, step) / (step @ step)
        v, r = v + step, r_new
    F(v)
    return v, J, float(np.linalg.norm(r))

def _bare_spin_vertex(V: np.ndarray, S: np.ndarray, G_inv: np.ndarray) -> np.ndarray:
    """Hartree–Fock spin vertex of the local interaction H = ½ Σ V_abcd f†_a f†_b f_d f_c in the channels S (moments m_a = Σ_ij S_a,ij ⟨f†_i f_j⟩), in the
    convention χ = χ₀(1 − Uχ₀)⁻¹ of the RPA: U = −G⁻¹KG⁻¹, K = ∂²E_HF/∂x∂x for δn = Σ_a x_a S_a*, E_HF = ½ Σ V_abcd (n_ac n_bd − n_ad n_bc), G = tr(S_a S_b)."""
    D = S.conj()
    A = np.einsum('abcd,xac,ybd->xy', V, D, D, optimize=True)
    B = np.einsum('abcd,xad,ybc->xy', V, D, D, optimize=True)
    K = np.real(0.5 * (A + A.T - B - B.T))
    U = -G_inv @ K @ G_inv
    return 0.5 * (U + U.T)

def _screened_vertex(I: np.ndarray, U: np.ndarray) -> np.ndarray:
    """The local vertex I bounded by the bare vertex U in the metric of U: U^½ min(A, 1) U^½, A = U^-½ I U^-½ (eigenvalues of A clipped at 1); I where it
    screens U (A ≤ 1), U where it would exceed it. A model bound: I > U occurs only in channels the quasi-particles hardly carry (I = A_cluster/χ_f; the Γ7b
    pseudospin channels at (π,π)); in the dilute limit the static vertex tends to the two-particle T-matrix, which U bounds; and the exact 2×2 torus does not
    support the pairing the unbounded vertex gives (test_mesh_cooper_vertex). I: (..., n, n) symmetric; U positive definite."""
    w, v = np.linalg.eigh(U)
    Uh, Uih = (v * np.sqrt(w)) @ v.T, (v / np.sqrt(w)) @ v.T
    a, b = np.linalg.eigh(Uih @ (0.5 * (I + I.swapaxes(-1, -2))) @ Uih)
    S = Uh @ ((b * np.minimum(a, 1.0)[..., None, :]) @ b.swapaxes(-1, -2)) @ Uh
    return 0.5 * (S + S.swapaxes(-1, -2))

def _spin_vertex_harmonics(qx, qy) -> np.ndarray:
    """The harmonics of the local spin vertex I(q): 1, cos qx, cos qy, cos qx cos qy, cos 2qx, cos 2qy (the NN, t′ and t″ shells), stacked on the last axis."""
    qx, qy = np.asarray(qx, dtype=float), np.asarray(qy, dtype=float)
    return np.stack([np.ones_like(qx), np.cos(qx), np.cos(qy), np.cos(qx) * np.cos(qy), np.cos(2.0 * qx), np.cos(2.0 * qy)], axis=-1)

def _moment_exchange(J: np.ndarray, chi_r: np.ndarray, Bm: np.ndarray) -> np.ndarray:
    """A coupling J of the twelve exchange operators S as the static moments M = Bmᵀm see it (moment operators O_c = Σ_a S_a Bm_ac): Pᵀ J P, with
    P = ∂m/∂M = χ_r Bm (Bmᵀ χ_r Bm)⁺ the polarisation of the twelve per unit moment in the relaxed RISB (χ_r: their relaxed response at (π, π)), so that
    −½ MᵀPᵀJPM is the exchange energy −½ mᵀJm of the RISB state at M to second order. Zero moment operators drop out."""
    P = chi_r @ Bm @ np.linalg.pinv(Bm.T @ chi_r @ Bm, rcond=1e-12)
    JM = P.T @ J @ P
    return 0.5 * (JM + JM.T)

def risb_neel_curve(R: np.ndarray, lam: np.ndarray, mu: float, h_loc: np.ndarray, V_loc: np.ndarray, eps_k: np.ndarray, kT: float, n_target: float, kramers_Y: np.ndarray,
                    sym_ops: np.ndarray, moment_ops: np.ndarray, J_moment: np.ndarray) -> Dict[str, Any]:
    """Free energy of the two-sublattice RISB (_RisbNeelState) at a fixed staggered moment m = ⟨O⟩ (O = Σ moment_ops), from the paramagnetic saddle point
    (R, λ, μ) at m = 0 up. The inter-site exchange is the static Weiss field of the BdG, −Σ_c (J M)_c O_c (J = J_moment(π,π) of the moments M_c = ⟨O_c⟩),
    a Lagrange field −h·O holds m, and F(m) − F_PM = ∫₀^m h dm (h = ∂F/∂m; cubic Hermite rule with dh/dm from the implicit derivative): the free energy
    at the best moment composition for m. A step (at most _NEEL_M_STEP, twice the previous one) is halved while the linear prediction of h from the previous
    point misses it by more than _MOMENT_FIELD_RTOL of its change, or the RISB does not converge, down to _NEEL_M_STEP/_NEEL_MIN_STEP_DIV; a step of that
    length that does not converge ends the curve (the moment saturates). Unknowns: (R, λ, μ) in the invariant subspace of the magnetic group, h and M
    (_newton_broyden)."""
    st = _RisbNeelState(h_loc, V_loc, eps_k, kT, n_target, kramers_Y, sym_ops, moment_ops)
    O = np.sum(moment_ops, axis=0)
    u0 = st.pack(R, lam, mu)
    B = _neel_invariant_basis(st, u0)
    nb, nm = B.shape[1], len(moment_ops)
    moments = lambda rho: np.array([float(np.real(np.sum(o * rho))) for o in moment_ops])

    def F(v, m):
        r = st.residual(u0 + B @ v[:nb], -v[nb] * O - np.einsum('c,cij->ij', J_moment @ v[nb + 1:], moment_ops))
        M = moments(st._last['e']['rho'])
        return np.concatenate([r, [M.sum() - m], v[nb + 1:] - M])

    def slope(v, m):
        """dv/dm at the solution v (implicit derivative, forward-difference Jacobian); leaves the solver at v."""
        r0 = F(v, m)
        J = np.stack([(F(v + 1e-6 * e, m) - r0) / 1e-6 for e in np.eye(len(v))], axis=1)
        F(v, m)
        return np.linalg.lstsq(J, np.eye(len(r0))[len(r0) - nm - 1], rcond=_NEEL_GAUGE_RCOND)[0]

    v = np.zeros(nb + 1 + nm)
    dv = slope(v, 0.0)
    out = dict(m=[0.0], h=[0.0], dh=[float(dv[nb])], F=[0.0], moments=[np.zeros(nm)], z=[np.real(np.diag(R.conj().T @ R))], R=[R], lam=[lam], mu=[float(mu)])
    step, shortest = _NEEL_M_STEP, _NEEL_M_STEP / _NEEL_MIN_STEP_DIV
    while step >= shortest * (1.0 - 1e-9):
        m, h0, dh0 = out['m'][-1] + step, out['h'][-1], out['dh'][-1]
        v_new, _, res = _newton_broyden(lambda v_: F(v_, m), v + dv * step)
        if not res < _RISB_RES_TOL:
            step *= 0.5
            continue
        L = st._last
        dv_new = slope(v_new, m)
        h1, dh1 = float(v_new[nb]), float(dv_new[nb])
        if abs(h1 - h0 - dh0 * step) > _MOMENT_FIELD_RTOL * abs(h1 - h0) and step >= 2.0 * shortest * (1.0 - 1e-9):
            step *= 0.5
            continue
        out['F'].append(out['F'][-1] + 0.5 * (h0 + h1) * step + (dh0 - dh1) * step ** 2 / 12.0)
        for key, val in (('m', m), ('h', h1), ('dh', dh1), ('moments', moments(L['e']['rho'])), ('z', np.real(np.diag(L['R'].conj().T @ L['R']))),
                         ('R', L['R']), ('lam', L['lam']), ('mu', float(L['mu']))):
            out[key].append(val)
        v, dv = v_new, dv_new
        step = min(2.0 * step, _NEEL_M_STEP)
    out = {k: np.array(v_) for k, v_ in out.items()}
    i = int(np.argmin(out['F']))
    out.update(m_saturated=float(out['m'][-1]), i_min=i, ordered=bool(out['F'][i] < 0.0), gauge_free_coordinates=nb)
    return out

class _RisbMomentField:
    """The two-sublattice RISB family at a fixed staggered moment M, from which the BdG takes its quasi-particles at M. M is physical: the moments ⟨O_c⟩ of the
    embedding of A along the moment operators of the Néel axis (channels whose O_c vanishes stay at zero), held by the field −Σ h_c O_c on the physical
    orbitals, without inter-site exchange (_RisbNeelState). state(M) gives R and λ of A (B: their time-reversed images), h(M) = ∂F/∂M, F(M) − F_PM = ∫ h dM,
    the quasi-particle moment M_qp = ⟨f† O f⟩ of the bands (it differs from M: the RISB quasi-particle and physical density matrices differ), A = ∂M_qp/∂M,
    and F_qp, the quasi-particle free energy of the bands on the RISB mesh. Evaluated on demand: centres (the first one the paramagnetic saddle point) carry
    the solution y = (R, λ, μ in the magnetic-group subspace; h), dy/dM, F and A. Every moment gets its own relaxed solution, a Newton solve started from the
    first-order expansion of the nearest centre (or of its time-reversed image −M_i), so a state does not depend on which centres earlier calls created
    (the expansion alone is linear in M and misses the cubic term of h, i.e. the Landau quartic); F is h integrated along the segment from the centre (h
    quadratic through h_c, K_c and h(M)), A is the centre's. Beyond the radius of the nearest centre, centres are solved on the way from it. A step (at most
    _MOMENT_FIELD_STEP, twice the previous one) is halved while the expansion of the previous centre misses the new h by more than _MOMENT_FIELD_RTOL of the
    change, or the RISB does not converge, down to _MOMENT_FIELD_RADIUS/_MOMENT_FIELD_MIN_DIV; the radius of a centre is its step, at most
    _MOMENT_FIELD_RADIUS. F is carried from centre to centre by the cubic Hermite rule. A moment beyond one that the relaxed RISB did not reach from a centre
    (it saturates; _beyond), or where the Newton solve at M fails, has no RISB state: state raises (as risb_neel_curve ends there). Continuing the
    centre's expansions instead gave R†R up to 6 and F down to −1.3 eV/site past the saturation of the Néel ray at the __main__ set; other directions from
    a saturated centre are still solved."""

    def __init__(self, R: np.ndarray, lam: np.ndarray, mu: float, h_loc: np.ndarray, V_loc: np.ndarray, eps_k: np.ndarray, kT: float, n_target: float,
                 kramers_Y: np.ndarray, sym_ops: np.ndarray, moment_ops: np.ndarray):
        self.st = _RisbNeelState(h_loc, V_loc, eps_k, kT, n_target, kramers_Y, sym_ops, moment_ops)
        self.Y = np.asarray(kramers_Y, dtype=complex)
        self.u0 = self.st.pack(R, lam, mu)
        self.B = _neel_invariant_basis(self.st, self.u0)
        self.active = np.array([c for c, O in enumerate(moment_ops) if np.linalg.norm(O) > 0.0])
        self.ops = np.asarray(moment_ops)[self.active]
        self.n_mom = len(moment_ops)
        na, nb = len(self.active), self.B.shape[1]
        c0 = dict(M=np.zeros(na), y=np.zeros(nb + na), F=0.0, Jy=None, r=_MOMENT_FIELD_RADIUS, fail=[])
        self._complete(c0, c0)
        self.centres = [c0]
        self.F_qp0 = self._bands(c0['y'])['F_qp']

    def _moments(self, rho):
        return np.array([float(np.real(np.sum(O * rho))) for O in self.ops])

    def _relaxed(self, y, M):
        nb = self.B.shape[1]
        r = self.st.residual(self.u0 + self.B @ y[:nb], -np.einsum('a,aij->ij', y[nb:], self.ops))
        return np.concatenate([r, self._moments(self.st._last['e']['rho']) - M])

    def _bands(self, y):
        """R, λ of A at the solution y, the quasi-particle moments and free energy of its bands (folded problem, RISB mesh)."""
        n, M = self.st.M * self.st.M, self.st.M
        u = self.u0 + self.B @ y[:self.B.shape[1]]
        R = _local_symmetrize((u[:n] + 1j * u[n:2 * n]).reshape(M, M), self.st.sym_ops, self.st.kramers_Y)
        lam = _local_symmetrize(_risb_herm_from_vec(u[2 * n:3 * n], M), self.st.sym_ops, self.st.kramers_Y)
        qp = self.st.quasiparticle(R, lam)
        return dict(R=R, lam=lam, M_qp=self._moments(qp['Delta']), F_qp=qp['Omega'])

    def _solve(self, c, M):
        """The relaxed solution at M from centre c (linear predictor, Jacobian of c); None if the RISB does not converge."""
        y, _, res = _newton_broyden(lambda y_: self._relaxed(y_, M), c['y'] + c['dy'] @ (M - c['M']), c['Jy'])
        return dict(M=M.copy(), y=y, fail=[]) if res < _RISB_RES_TOL else None

    def _complete(self, c, new):
        """Implicit derivative dy/dM at the new centre (forward-difference Jacobian), A = ∂M_qp/∂M, and F carried from c (cubic Hermite rule)."""
        M, y, na, nb, fd = new['M'], new['y'], len(new['M']), self.B.shape[1], 1e-6
        r0 = self._relaxed(y, M)
        Jy = np.stack([(self._relaxed(y + fd * e, M) - r0) / fd for e in np.eye(len(y))], axis=1)
        dy = np.linalg.lstsq(Jy, np.vstack([np.zeros((len(r0) - na, na)), np.eye(na)]), rcond=_NEEL_GAUGE_RCOND)[0]
        m0 = self._bands(y)['M_qp']
        dm = np.stack([(self._bands(y + fd * e)['M_qp'] - m0) / fd for e in np.eye(nb + na)[:nb]], axis=1)
        K = 0.5 * (dy[nb:] + dy[nb:].T)
        h, d = y[nb:], M - c['M']
        F = c['F'] + 0.5 * (c['y'][nb:] + h) @ d + (d @ (c['K'] - K) @ d) / 12.0 if c is not new else 0.0
        new.update(Jy=Jy, dy=dy, K=K, A=dm @ dy[:nb], F=float(F), r=new.get('r', _MOMENT_FIELD_RADIUS))

    def _beyond(self, c, M):
        """M lies beyond a moment the RISB did not reach from c: in the cone of half-width r_c (at that moment) about the ray from c through it, farther out."""
        d = M - c['M']
        for f in c['fail']:
            u = f - c['M']
            t = float(d @ u) / float(u @ u)
            if t >= 1.0 and np.linalg.norm(d - t * u) <= c['r'] * t:
                return True
        return False

    def _centre(self, M):
        """The centre that answers M (within its radius); new centres are solved on the way from the nearest one when none covers M."""
        nb = self.B.shape[1]
        c = min(self.centres, key=lambda c_: np.linalg.norm(M - c_['M']))
        length = _MOMENT_FIELD_STEP
        while np.linalg.norm(M - c['M']) > c['r'] and not self._beyond(c, M):
            d = M - c['M']
            step = min(np.linalg.norm(d), length)
            while True:
                new = self._solve(c, c['M'] + d * step / np.linalg.norm(d))
                shortest = step <= _MOMENT_FIELD_RADIUS / _MOMENT_FIELD_MIN_DIV
                if new is not None and (shortest or np.linalg.norm(c['y'][nb:] + c['K'] @ (new['M'] - c['M']) - new['y'][nb:])
                                        <= _MOMENT_FIELD_RTOL * np.linalg.norm(new['y'][nb:] - c['y'][nb:])):
                    break
                if shortest:
                    break
                step *= 0.5
            if new is None:
                c['fail'].append(c['M'] + d * step / np.linalg.norm(d))
                _scf_log("RISB-FIELD", f"the relaxed two-sublattice RISB does not reach M = {np.array2string(M, precision=4)} from the centre {np.array2string(c['M'], precision=4)}: "
                         "saturated moment, no state beyond it")
                break
            new['r'] = min(step, _MOMENT_FIELD_RADIUS)
            self._complete(c, new)
            self.centres.append(new)
            _scf_log("RISB-FIELD", f"centre {len(self.centres) - 1}: M = {np.array2string(new['M'], precision=4)}  h = {np.array2string(new['y'][nb:] * 1e3, precision=1)} meV  "
                     f"F − F_PM = {new['F'] * 1e3:+.3f} meV  M_qp = {np.array2string(self._bands(new['y'])['M_qp'], precision=4)}")
            c, length = new, min(2.0 * step, _MOMENT_FIELD_STEP)
        return c

    def state(self, M_full: np.ndarray) -> Dict[str, Any]:
        """R, λ of A, h, F − F_PM, M_qp, A (one entry per moment operator) and F_qp at the moment M_full."""
        M_full = np.asarray(M_full, dtype=float)
        M, nb, na = M_full[self.active], self.B.shape[1], len(self.active)
        near = lambda X: min(np.linalg.norm(X - c_['M']) for c_ in self.centres)
        sign = 1.0 if near(M) <= near(-M) else -1.0
        c = self._centre(sign * M)
        d = sign * M - c['M']
        exact = None if self._beyond(c, sign * M) else (c if not d.any() else self._solve(c, sign * M))
        if exact is None:
            raise RuntimeError(f"_RisbMomentField: no relaxed two-sublattice RISB state at M = {np.array2string(sign * M, precision=4)} (beyond the saturated moment "
                               f"reached from the centre {np.array2string(c['M'], precision=4)}, or no convergence within its radius)")
        y = exact['y']
        b = self._bands(y)
        h_c, h_M = c['y'][nb:], y[nb:]
        h, M_qp, A = np.zeros(self.n_mom), np.zeros(self.n_mom), np.zeros((self.n_mom, self.n_mom))
        h[self.active], M_qp[self.active] = sign * h_M, sign * b['M_qp']
        A[np.ix_(self.active, self.active)] = c['A']
        R, lam = (b['R'], b['lam']) if sign > 0 else (self.Y @ b['R'].conj() @ self.Y.T, self.Y @ b['lam'].conj() @ self.Y.T)
        return dict(R=R, lam=lam, h=h, F=float(c['F'] + d @ (2.0 * h_c + h_M) / 3.0 + d @ c['K'] @ d / 6.0), M_qp=M_qp, A=A, F_qp=b['F_qp'])

def _risb_linear_response(response: Callable, frozen: Callable, n_u: int, fields: np.ndarray, fd: float) -> Tuple[np.ndarray, np.ndarray, Dict[str, float]]:
    """Linear response of a RISB saddle point u0 to the fields h·O_j (O_j = fields[j]), by central differences of step fd.
      response(du, field) → (F, a): the RISB residual F and the measured observables a at u0 + du with the field (None: no field)
      frozen(field)       → a of the quasi-particles with the field added to their levels, u0 fixed
    The RISB variables relax as du/dh = −F_u⁺ ∂F/∂h; the singular values of F_u below _RISB_GAUGE_RCOND are its gauge zero modes, which do not reach the
    observables, and are cut. Returns the Hermitian parts of da/dh relaxed (∂a/∂h + a_u du/dh) and frozen, and the conditioning of the solve: the largest
    relative residual |F_u du + ∂F/∂h|/|∂F/∂h| (> 0: part of the field drive lies outside the range of F_u and is not relaxed), the number of gauge modes
    and the condition number of F_u on its range."""
    def central(du, field):
        (F_p, a_p), (F_m, a_m) = response(du, field), response(-du, None if field is None else -field)
        return (F_p - F_m) / (2.0 * fd), (a_p - a_m) / (2.0 * fd)

    F_u, a_u = (np.stack(c, axis=-1) for c in zip(*(central(fd * e, None) for e in np.eye(n_u))))
    F_h, a_h = (np.stack(c, axis=-1) for c in zip(*(central(np.zeros(n_u), fd * O) for O in fields)))
    du, _, rank, sv = np.linalg.lstsq(F_u, -F_h, rcond=_RISB_GAUGE_RCOND)
    a_f = np.stack([(frozen(fd * O) - frozen(-fd * O)) / (2.0 * fd) for O in fields], axis=-1)
    hermitian = lambda X: 0.5 * (X + X.conj().T)
    solve_res = np.linalg.norm(F_u @ du + F_h, axis=0) / np.maximum(np.linalg.norm(F_h, axis=0), _MATH_EPS)
    return hermitian(a_h + a_u @ du), hermitian(a_f), dict(solve_residual=float(solve_res.max()), gauge_modes=n_u - int(rank), Fu_cond=float(sv[0] / sv[rank - 1]))

def risb_static_response(R: np.ndarray, lam: np.ndarray, mu: float, h_loc: np.ndarray, V_loc: np.ndarray, eps_k: np.ndarray, kT: float, n_target: float, ops: np.ndarray, q: Tuple[float, float], fd: float = 1e-6) -> Dict[str, Any]:
    """Static response of the paramagnetic RISB saddle point (R, λ, μ) to the local fields h·cos(q·r)·O_j (O_j = ops[j]), q commensurate with the k mesh of
    eps_k (_RisbModulatedState: q = 0 the uniform, q = (π, π) the Néel field). The density is held on the reference site: exact at q = 0, and at any q for
    time-reversal-odd fields (they do not change the density at linear order).

    Linearised at u = (R, λ, μ) (_risb_linear_response). χ_ij = −∂⟨O_i⟩/∂h_j per site:
      chi_relaxed  physical ⟨O_i⟩ (embedding density matrix) ← field on the physical orbitals of the embedding only, R, λ, μ relaxed;
      chi_frozen   ⟨f† O_i f⟩ ← field h·O_j added to λ, R, λ, μ frozen: the static bubble the BdG / RPA code uses (bare local vertices).
    A local one-body operator is f†Of in RISB (⟨c†_a c_b⟩_loc = Δ_ab at the saddle point); R†OR and R*ΔRᵀ belong to inter-site operators (coherent part only).
    The field enters once: adding R†O_jR to λ as well counts it twice (χ_relaxed ≠ χ_frozen at V_loc = 0)."""
    R0, lam0 = np.asarray(R, dtype=complex), 0.5 * (lam + lam.conj().T)
    emb = _RisbModulatedState(h_loc, V_loc, eps_k, kT, n_target, q, R0, lam0)
    moment = lambda rho: np.array([float(np.real(np.trace(O @ rho.T))) for O in ops])
    u0 = emb.pack(R0, lam0, float(mu))

    def response(du, field):
        F = emb.residual(u0 + du, field)
        return F, moment(emb._last['e']['rho'])

    frozen = lambda field: moment(emb.quasiparticle(R0, lam0 + field)['Delta'])
    chi_r, chi_f, conditioning = _risb_linear_response(response, frozen, len(u0), ops, fd)
    return dict(chi_relaxed=-chi_r, chi_frozen=-chi_f, **conditioning)

class _RisbNambuEmbedding(_RisbNormalState):
    """Nambu (anomalous) RISB, linearised at a normal saddle point: c = R f + Q f†, H_qp = ½ F†(ℛ†ℰ_kℛ + ℒ)F with F = (f, f†), ℛ = [[R, Q], [Q*, R*]],
    ℰ_k = diag(ε_k, −ε_k*) (ε_k = ε_−k), ℒ = [[λ, Λ], [Λ†, −λᵀ]]; every normal-RISB relation holds with these 2M×2M Nambu matrices. Embedding: C = (c, c†),
    𝔅 = (b, −b†), H_emb = H_loc − μN_c + ½Σ(𝒟_αa C†_α 𝔅_a + h.c.) + ½Σ ℒc_ab 𝔅†_a 𝔅_b, outputs 𝒳 = ⟨C†𝔅⟩, Δ = ⟨𝔅𝔅†⟩ᵀ. The anomalous terms
    Σ_{p<q} g_pq c†_p c†_q + h.c. (g from 𝒟, ℒc and a pair field) connect the N = M ground state (Dh, Lc: the normal blocks) to N = M ± 2 only; they are
    taken to first order, so ⟨c c⟩ is linear in g and the normal blocks keep their zeroth-order values."""

    def __init__(self, h_loc: np.ndarray, V_loc: np.ndarray, eps_k: np.ndarray, kT: float, n_target: float, Dh: np.ndarray, Lc: np.ndarray, mu: float):
        super().__init__(h_loc, V_loc, eps_k, kT, n_target, parity=True)
        M, L = self.M, 2 * self.M
        H = self._h_emb(Dh, Lc, mu)
        N = np.array([bin(int(x)).count("1") for x in self.basis])
        s0, sp, sm = (np.flatnonzero(N == M + d) for d in (0, 2, -2))
        self.E0, self.psi0 = self._ground(H[s0][:, s0])
        Hp, Hm = H[sp][:, sp].toarray(), H[sm][:, sm].toarray()
        e_p, e_m = (float(np.linalg.eigvalsh(Hs)[0]) - self.E0 for Hs in (Hp, Hm))
        # E(M±2) − E(M) individually shift by ±2ν under ν·N_total (the split of the chemical potential between −μN_c and the bath levels);
        self.sectors = dict(plus2=e_p, minus2=e_m, pair_binding=e_p + e_m, summary=f"E(M+2)−E(M) {e_p:+.3f}, E(M−2)−E(M) {e_m:+.3f}, pair binding {e_p + e_m:+.3f} eV")
        self._Hp, self._Hm = Hp, Hm
        psi = np.zeros((self.dim, self.psi0.shape[1]), dtype=complex)
        psi[s0] = self.psi0
        self.ex0 = self._expect(psi)
        odd = self.below
        self.up, self.dn = {}, {}                                     # c_p c_q (p < q): N = M + 2 → M and N = M → M − 2 blocks
        for p in range(L):
            has = np.nonzero((odd >> p) & 1)[0]
            par = np.array([bin(int(x) & ((1 << p) - 1)).count("1") & 1 for x in odd[has]])
            Bp = csr_matrix(((1.0 - 2.0 * par), (np.searchsorted(self.basis, odd[has] ^ (1 << p)), has)), shape=(self.dim, len(odd)))
            for q in range(p + 1, L):
                C = (Bp @ self.A[q]).tocsr()
                self.up[(p, q)], self.dn[(p, q)] = C[s0][:, sp], C[sm][:, s0]

    @functools.cached_property
    def Gp(self) -> np.ndarray:
        """Resolvent (H − E0)⁻¹ of the N = M + 2 sector, built on first use: the unshifted reference embedding of risb_pair_response only reads the sector
        energies to choose ν, and at a local pair instability its resolvent would be singular."""
        return np.linalg.inv(self._Hp - self.E0 * np.eye(len(self._Hp)))

    @functools.cached_property
    def Gm(self) -> np.ndarray:
        """Resolvent (H − E0)⁻¹ of the N = M − 2 sector, built on first use (see Gp)."""
        return np.linalg.inv(self._Hm - self.E0 * np.eye(len(self._Hm)))

    def anomalous(self, g: np.ndarray) -> np.ndarray:
        """K_pq = ⟨c_p c_q⟩ (2M×2M) to first order in H_A = Σ_{p<q} g_pq c†_p c†_q + h.c., averaged over the degenerate N = M ground states."""
        L = 2 * self.M
        ap = np.zeros((self.Gp.shape[0], self.psi0.shape[1]), dtype=complex)
        am = np.zeros((self.Gm.shape[0], self.psi0.shape[1]), dtype=complex)
        for key in self.up:
            if abs(g[key]) > 1e-14:                                   # c†_p c†_q = −(c_p c_q)ᵀ
                ap -= g[key] * (self.up[key].T @ self.psi0)
                am -= np.conj(g[key]) * (self.dn[key] @ self.psi0)
        ap, am = -self.Gp @ ap, -self.Gm @ am
        K = np.zeros((L, L), dtype=complex)
        for key in self.up:
            K[key] = (np.vdot(self.psi0, self.up[key] @ ap) + np.vdot(am, self.dn[key] @ self.psi0)) / self.psi0.shape[1]
        return K - K.T

    def outputs(self, K: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Nambu 𝒳 = ⟨C†𝔅⟩ and Δ = ⟨𝔅𝔅†⟩ᵀ from the zeroth-order normal and first-order anomalous correlators."""
        M, ex = self.M, self.ex0
        X = np.block([[ex[:M, M:], K[:M, M:].conj()], [K[:M, M:], ex[:M, M:].conj()]])
        Dt = np.block([[np.eye(M) - ex[M:, M:], -K[M:, M:].conj()], [K[M:, M:], ex[M:, M:].T]])
        return X, 0.5 * (Dt + Dt.conj().T)

def _nambu_quasiparticle(eps_k: np.ndarray, kT: float, RN: np.ndarray, LN: np.ndarray) -> Dict[str, np.ndarray]:
    """Nambu Δ = ⟨F†F⟩ᵀ-convention density and Ξ = ⟨ℰ ℛ P⟩ of H_qp = ½ F†(ℛ†ℰ_kℛ + ℒ)F (the normal-RISB quasiparticle sums with 2M×2M matrices)."""
    M = eps_k.shape[1]
    EN = np.zeros((len(eps_k), 2 * M, 2 * M), dtype=complex)
    EN[:, :M, :M], EN[:, M:, M:] = eps_k, -eps_k.conj()
    w, U = np.linalg.eigh(np.einsum('ba,kbc,cd->kad', RN.conj(), EN, RN) + LN[None])
    P = np.einsum('kai,ki,kbi->kab', U, _fermi_function(w, kT), U.conj(), optimize=True)
    return dict(Delta=P.mean(0).T, Xi=np.einsum('kab,bc,kcd->ad', EN, RN, P, optimize=True) / len(EN))

def _nambu_hybridisation(eps_k: np.ndarray, kT: float, RN: np.ndarray, LN: np.ndarray) -> Tuple[Dict[str, np.ndarray], np.ndarray, np.ndarray]:
    """Nambu quasi-particles of (ℛ, ℒ) and the embedding's hybridisation and bath levels D̂, ℒc that they imply (risb_pair_response)."""
    q = _nambu_quasiparticle(eps_k, kT, RN, LN)
    return q, q['Xi'] @ np.linalg.inv(_risb_sqrt_delta(q['Delta'])[0]).conj(), LN - _RisbNormalState._kinetic_gradient(RN, q['Xi'], q['Delta'])

def risb_nambu_sectors(R: np.ndarray, lam: np.ndarray, mu: float, h_loc: np.ndarray, V_loc: np.ndarray, eps_k: np.ndarray, kT: float, n_target: float) -> Dict[str, Any]:
    """Pair sectors of the Nambu embedding of the normal saddle point (R, λ, μ) at the normal split ν = 0: E(M±2) − E(M) and the pair binding, the input of the
    ν rule _nambu_nu."""
    M = h_loc.shape[0]
    R0, lam0 = np.asarray(R, dtype=complex), 0.5 * (lam + lam.conj().T)
    zero = np.zeros((M, M), dtype=complex)
    _, Dh, Lc = _nambu_hybridisation(eps_k, kT, np.block([[R0, zero], [zero, R0.conj()]]), np.block([[lam0, zero], [zero, -lam0.T]]))
    return _RisbNambuEmbedding(h_loc, V_loc, eps_k, kT, n_target, Dh[:M, :M], Lc[:M, :M], float(mu)).sectors

def _nambu_nu(sec0: Dict[str, Any], kT: float) -> float:
    """ν of the Nambu embedding from its sectors at ν = 0 (risb_pair_response): ν = clip(0, (kT − E₊)/2, (E₋ − kT)/2) with the margin _RISB_NU_MARGIN_KT·kT;
    an empty window is a local pairing instability. The one place of the rule (test_nambu_nu_dependence and the ν scan replace it)."""
    nu_lo, nu_hi = 0.5 * (_RISB_NU_MARGIN_KT * kT - sec0['plus2']), 0.5 * (sec0['minus2'] - _RISB_NU_MARGIN_KT * kT)
    if nu_lo > nu_hi:
        raise RuntimeError(f"RISB embedding: pair binding {sec0['pair_binding']:.4f} eV < 2kT, no even-parity window for the half-filled state (local pairing instability)")
    return float(np.clip(0.0, nu_lo, nu_hi))

def risb_pair_response(R: np.ndarray, lam: np.ndarray, mu: float, h_loc: np.ndarray, V_loc: np.ndarray, eps_k: np.ndarray, kT: float, n_target: float, ops: np.ndarray, nu: float,
                       fd: float = 1e-5) -> Dict[str, Any]:
    """Static on-site pair response of the normal RISB saddle point (R, λ, μ) in the Nambu RISB (_RisbNambuEmbedding), q = 0.

    Field d_j(P_j† + P_j), P_j† = ½ Σ_ab (O_j)_ab c†_a c†_b (O_j = ops[j] antisymmetric); measured a_i = ¼ Σ_ab (O_i)*_ab ⟨c_a c_b⟩, the per-site normalisation of
    _compute_pair_correlator, so S_ij = ∂a_i/∂d_j is the Cooper metric of the gap map. U(1) decouples the anomalous variables u = (Q, Λ) from (R, λ, μ) at linear
    order, so only u is relaxed (_risb_linear_response; the Bogoliubov gauge modes of F_u do not reach ⟨c c⟩).
      S_relaxed  ⟨c c⟩ of the embedding ← field on the physical orbitals of the embedding, (Q, Λ) relaxed;
      S_frozen   ⟨f f⟩ ← field added to ℒ, ℛ = diag(R, R*): the Cooper bubble of the BdG code (bare local pair vertices).
    sectors: E(M±2) − E(M) of the embedding and the pair binding E(M+2) + E(M−2) − 2E(M) (_RisbNambuEmbedding).

    Nambu stationarity. The normal solution fixes the multipliers only up to ν·N_total (the split between −μN_c and the bath levels, invisible in the N = M
    sector), but the Nambu embedding is not number-conserving: the normal point is a saddle of the Nambu Lagrangian (maximal over the multipliers) only if the
    half-filled state is the even-parity ground state, E(M±2) − E(M) > 0. The normal split (ν = 0) is the one exact at U → 0 (I_pp → 0); when it violates
    the condition, ν is moved to the nearest point of the allowed window, with the resolution kT of the zero-T embedding as margin:
    ν = clip(0, (kT − E₊)/2, (E₋ − kT)/2), E± = E(M±2) − E(M) at ν = 0 (a ν·N_total term shifts them by ±2ν). An empty window (pair binding < 2kT) is a local
    pairing instability of the embedding, where the second-order vertex does not exist. ν is an input: the rule is _nambu_nu(risb_nambu_sectors(…), kT), and a
    scan passes its own value (every call computes the whole response at that ν)."""
    M = h_loc.shape[0]
    R0, lam0, mu0 = np.asarray(R, dtype=complex), 0.5 * (lam + lam.conj().T), float(mu)
    iu, nQ = np.triu_indices(M, 1), M * M
    nL = len(iu[0])
    n_u = 2 * nQ + 2 * nL

    def nambu(u, field=None):
        Q = (u[:nQ] + 1j * u[nQ:2 * nQ]).reshape(M, M)
        A = np.zeros((M, M), dtype=complex)
        A[iu] = u[2 * nQ:2 * nQ + nL] + 1j * u[2 * nQ + nL:]
        A = A - A.T + (np.zeros((M, M)) if field is None else field)
        return np.block([[R0, Q], [Q.conj(), R0.conj()]]), np.block([[lam0, A], [A.conj().T, -lam0.T]])

    hyb = lambda RN, LN: _nambu_hybridisation(eps_k, kT, RN, LN)
    q0, Dh0, Lc0 = hyb(*nambu(np.zeros(n_u)))
    sec0 = _RisbNambuEmbedding(h_loc, V_loc, eps_k, kT, n_target, Dh0[:M, :M], Lc0[:M, :M], mu0).sectors
    nu = float(nu)
    emb = _RisbNambuEmbedding(h_loc, V_loc, eps_k, kT, n_target, Dh0[:M, :M], Lc0[:M, :M] + nu * np.eye(M), mu0 - nu)
    emb.sectors.update(nu=nu, plus2_normal=sec0['plus2'], minus2_normal=sec0['minus2'],
                       summary=f"E(M+2)−E(M) {sec0['plus2']:+.3f}, E(M−2)−E(M) {sec0['minus2']:+.3f} (normal split) → ν = {nu:+.4f} eV, pair binding E(M+2) + E(M−2) − 2E(M) = {sec0['pair_binding']:+.3f} eV (> 0: local pairs unbound)")

    pair_amp = lambda K: np.array([0.25 * np.sum(O.conj() * K) for O in ops])

    def pair_residual(u, field=None):
        RN, LN = nambu(u)
        q, Dh, Lc = hyb(RN, LN)
        g = np.zeros((2 * M, 2 * M), dtype=complex)
        g[:M, M:], g[M:, M:] = -Dh[:M, M:], -Lc[:M, M:]
        if field is not None:
            g[:M, :M] = field
        K = emb.anomalous(g)
        X, Dt = emb.outputs(K)
        rQ = ((X @ np.linalg.inv(_risb_sqrt_delta(Dt)[0])).conj() - RN)[:M, M:]
        rD = (Dt - q['Delta'])[:M, M:]
        return np.concatenate([rQ.real.ravel(), rQ.imag.ravel(), rD[iu].real, rD[iu].imag]), pair_amp(K[:M, :M])

    frozen = lambda field: pair_amp(_nambu_quasiparticle(eps_k, kT, *nambu(np.zeros(n_u), field))['Delta'][M:, :M])
    S_r, S_f, conditioning = _risb_linear_response(pair_residual, frozen, n_u, ops, fd)
    return dict(S_relaxed=S_r, S_frozen=S_f, sectors=emb.sectors, normal_residual=float(np.abs(emb.outputs(np.zeros((2 * M, 2 * M)))[1] - q0['Delta']).max()), **conditioning)

def _vertex_directions(chi_relaxed: np.ndarray, chi_frozen: np.ndarray, rtol: float = _VERTEX_CHI_RTOL) -> Tuple[np.ndarray, np.ndarray]:
    """Generalized directions of (χ_relaxed, χ_frozen) on the span of the χ_frozen eigenvectors above rtol·max (a channel the quasi-particles do not carry
    gets no vertex): C = χ_f^{-1/2} χ_r χ_f^{-1/2} = X diag(c) X†. Returns (c, D), D = χ_f^{-1/2} X (columns), so that D†χ_f D = 1 and D†χ_r D = diag(c).
    c_i = χ_r/χ_f along direction i: c_i < 1 a suppressed, c_i > 1 an enhanced relaxed response, c_i ≤ 0 a direction in which the embedding is not locally stable."""
    w, V = np.linalg.eigh(0.5 * (chi_frozen + chi_frozen.conj().T))
    keep = w > rtol * max(float(w.max()), _MATH_EPS)
    T = V[:, keep] / np.sqrt(w[keep])
    c, X = np.linalg.eigh(T.conj().T @ (0.5 * (chi_relaxed + chi_relaxed.conj().T)) @ T)
    return c, T @ X


def _risb_local_vertex(chi_relaxed: np.ndarray, chi_frozen: np.ndarray, rtol: float = _VERTEX_CHI_RTOL) -> np.ndarray:
    """Local static vertex of the embedding, I = χ_frozen⁻¹ − χ_relaxed⁻¹, so that χ_frozen / (1 − I χ_frozen) = χ_relaxed, on the span of _vertex_directions:
    I = χ_f^{-1/2}(1 − C⁻¹)χ_f^{-1/2} = D diag(1 − 1/c) D†. A strongly suppressed relaxed response (c ≪ 1, e.g. the on-site pairs under the local repulsion)
    gives a large repulsive vertex; it is resolved, not a finite-difference effect (test_risb_vertex_directions: step, Jacobian, ν of the Nambu embedding)."""
    c, D = _vertex_directions(chi_relaxed, chi_frozen, rtol)
    I = (D * (1.0 - 1.0 / c)) @ D.conj().T
    return 0.5 * (I + I.conj().T)

def _onsite_pair_channels() -> Tuple[np.ndarray, List[Tuple[int, int]]]:
    """The on-site pair operators of the gap basis: the 's' template (one site, 6×6) of every (orbital pair block, Kramers component) that is not Pauli-null."""
    T, h = _pairing_templates_cached(), _IRREP_NAMES.index('s')
    bc = [(b, c) for b in range(_N_GAP_BRANCHES) for c in range(_N_PAIR_COMPONENTS) if np.any(T[b, c, h])]
    return np.array([T[b, c, h][:_N_ORB, :_N_ORB] for b, c in bc]), bc

def _fock_one_body(states: np.ndarray, op: np.ndarray) -> csr_matrix:
    """Σ_PQ op[P,Q] c†_P c_Q in the Fock basis `states` (sorted bit strings; mode P = _N_ORB·site + orbital)."""
    rows, cols, vals = [], [], []
    one = np.int64(1)
    for p_mode, q_mode in zip(*np.nonzero(np.abs(op) > 1e-14)):
        if p_mode == q_mode:
            idx = np.flatnonzero(((states >> p_mode) & 1) == 1)
            rows.append(idx); cols.append(idx); vals.append(np.full(len(idx), op[p_mode, p_mode], dtype=complex))
            continue
        ok = (((states >> q_mode) & 1) == 1) & (((states >> p_mode) & 1) == 0)
        s0 = states[ok]
        s1 = s0 ^ (one << q_mode)
        sign = (-1.0) ** (np.bitwise_count(s0 & ((one << q_mode) - 1)) + np.bitwise_count(s1 & ((one << p_mode) - 1)))
        rows.append(np.searchsorted(states, s1 | (one << p_mode))); cols.append(np.flatnonzero(ok)); vals.append(op[p_mode, q_mode] * sign)
    n = len(states)
    if not rows:
        return csr_matrix((n, n), dtype=complex)
    return csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(n, n))

def _fock_pair_creation(states_from: np.ndarray, states_to: np.ndarray, op: np.ndarray) -> csr_matrix:
    """½ Σ_PQ op[P,Q] c†_P c†_Q (op antisymmetric) from the Fock sector `states_from` into `states_to` (two more particles; sorted bit strings)."""
    rows, cols, vals = [], [], []
    one = np.int64(1)
    for p_mode, q_mode in zip(*np.nonzero(np.triu(np.abs(op) > 1e-14, 1))):
        ok = (((states_from >> q_mode) & 1) == 0) & (((states_from >> p_mode) & 1) == 0)
        s0 = states_from[ok]
        s1 = s0 | (one << q_mode)
        sign = (-1.0) ** (np.bitwise_count(s0 & ((one << q_mode) - 1)) + np.bitwise_count(s1 & ((one << p_mode) - 1)))
        rows.append(np.searchsorted(states_to, s1 | (one << p_mode))); cols.append(np.flatnonzero(ok)); vals.append(op[p_mode, q_mode] * sign)
    if not rows:
        return csr_matrix((len(states_to), len(states_from)), dtype=complex)
    return csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(len(states_to), len(states_from)))

def _fock_site_operator(states: np.ndarray, local: np.ndarray, site: int) -> csr_matrix:
    """A number-conserving operator of one site, given on its 2^_N_ORB occupation patterns, in the Fock basis `states`."""
    shift = _N_ORB * site
    mask = np.int64((1 << _N_ORB) - 1) << shift
    pattern = (states >> shift) & ((1 << _N_ORB) - 1)
    rows, cols, vals = [], [], []
    for old in np.unique(pattern):
        idx = np.flatnonzero(pattern == old)
        rest = states[idx] & ~mask
        for new in np.flatnonzero(np.abs(local[:, old]) > 1e-14):
            rows.append(np.searchsorted(states, rest | (np.int64(new) << shift))); cols.append(idx); vals.append(np.full(len(idx), local[new, old]))
    n = len(states)
    if not rows:
        return csr_matrix((n, n), dtype=complex)
    return csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(n, n))

def _local_interaction_patterns(V_loc: np.ndarray) -> np.ndarray:
    """½ Σ V_loc[a,b,c,d] c†_a c†_b c_d c_c of one site on its 2^_N_ORB occupation patterns."""
    n_pat = 1 << _N_ORB
    pats = np.arange(n_pat)
    ann = []
    for q_mode in range(_N_ORB):
        has = ((pats >> q_mode) & 1) == 1
        c_q = np.zeros((n_pat, n_pat))
        c_q[pats[has] ^ (1 << q_mode), pats[has]] = (-1.0) ** np.array([bin(int(x) & ((1 << q_mode) - 1)).count('1') for x in pats[has]])
        ann.append(c_q)
    out = np.zeros((n_pat, n_pat), dtype=complex)
    for a, b, c, d in zip(*np.nonzero(np.abs(V_loc) > 1e-14)):
        out += 0.5 * V_loc[a, b, c, d] * ann[a].T @ ann[b].T @ ann[d] @ ann[c]
    return out

def _fock_sector(n_modes: int, n_part: int) -> np.ndarray:
    """Sorted bit strings of n_part fermions in n_modes modes."""
    return np.array(sorted(sum(1 << i for i in c) for c in itertools.combinations(range(n_modes), n_part)), dtype=np.int64)

def _fock_translation(states: np.ndarray, shift: Tuple[int, int]) -> csr_matrix:
    """Signed permutation matrix of a translation of the periodic 2×2 cluster on a Fock sector (the sign of reordering the creation operators)."""
    site_map = [_TORUS_SITES.index(((x + shift[0]) % 2, (y + shift[1]) % 2)) for x, y in _TORUS_SITES]
    mode_map = np.array([_N_ORB * site_map[m // _N_ORB] + m % _N_ORB for m in range(_N_ORB * len(_TORUS_SITES))])
    n_part = int(np.bitwise_count(states[0]))
    occupied = np.array([[m for m in range(_N_ORB * len(_TORUS_SITES)) if (st >> m) & 1] for st in states], dtype=int).reshape(len(states), n_part)
    moved = mode_map[occupied]
    inversions = sum((moved[:, i] > moved[:, j]).astype(int) for i in range(n_part) for j in range(i + 1, n_part)) if n_part > 1 else np.zeros(len(states), int)
    target = (np.int64(1) << moved.astype(np.int64)).sum(axis=1)
    return csr_matrix(((-1.0) ** inversions, (np.searchsorted(states, target), np.arange(len(states)))), shape=(len(states),) * 2)

def _kubo_weights(E_n: np.ndarray, E_m: np.ndarray, p_n: np.ndarray, p_m: np.ndarray, kT: float) -> np.ndarray:
    """Static Kubo weights W_nm = (p_n − p_m)/(E_m − E_n) of the transitions n → m (p_n/kT when degenerate)."""
    d_en = E_m[None, :] - E_n[:, None]
    deg = np.abs(d_en) < 1e-10
    return np.where(deg, p_n[:, None] / kT, (p_n[:, None] - p_m[None, :]) / np.where(deg, 1.0, d_en))

class _TorusED:
    """Exact diagonalisation of the d-only RISB lattice model (bare bands on the k mesh {0, π}², Kanamori V_loc) on the periodic 2×2 cluster, grand canonical at
    kT and the target filling. The particle sectors around the filling are diagonalised in full, blocked by the cluster momentum; a neighbouring sector is left out
    only if its lowest state weighs less than _TORUS_W_EXCLUDED (excluded_weight). Static isothermal responses by the Kubo sum: one-body site fields (chi),
    uniform on-site pair fields (pair_chi)."""

    def __init__(self, h_loc: np.ndarray, V_loc: np.ndarray, eps_mesh: np.ndarray, k_mesh: List[Tuple[float, float]], kT: float, n_target: float):
        n_sites = len(_TORUS_SITES)
        self.kT, self.n_sites = kT, n_sites
        hop = np.zeros((n_sites * _N_ORB, n_sites * _N_ORB), dtype=complex)
        for i, ri in enumerate(_TORUS_SITES):
            for j, rj in enumerate(_TORUS_SITES):
                blk = sum(np.exp(1j * (k[0] * (ri[0] - rj[0]) + k[1] * (ri[1] - rj[1]))) * e for k, e in zip(k_mesh, eps_mesh)) / n_sites
                hop[_N_ORB * i:_N_ORB * (i + 1), _N_ORB * j:_N_ORB * (j + 1)] = blk + (h_loc if i == j else 0.0)
        interaction = _local_interaction_patterns(V_loc)
        self._ham_of = lambda st: (_fock_one_body(st, hop) + sum(_fock_site_operator(st, interaction, i) for i in range(n_sites))).tocsr()
        n_bar = n_sites * n_target
        self.sectors = {n: self._sector(n, True) for n in sorted({n for n in (math.floor(n_bar) - 1, math.floor(n_bar), math.ceil(n_bar)) if 0 < n <= n_sites})}
        levels = lambda mu: np.concatenate([b['E'] - mu * n for n, sec in self.sectors.items() for b in sec['blocks']])
        counts = np.concatenate([np.full(len(b['E']), n) for n, sec in self.sectors.items() for b in sec['blocks']])

        def n_mean(mu: float) -> float:
            a = -levels(mu) / kT
            w = np.exp(a - a.max())
            return float((w * counts).sum() / w.sum())

        self.mu = float(brentq(lambda m: n_mean(m) - n_bar, -5.0, 5.0, xtol=1e-13))
        lev = levels(self.mu)
        z_part = float(np.exp(-(lev - lev.min()) / kT).sum())
        self.omega0 = float(lev.min() - kT * np.log(z_part))           # grand potential Ω(μ) of the kept sectors
        self._weight = lambda n, E: np.exp(-((E - self.mu * n) - lev.min()) / kT) / z_part
        for n, sec in self.sectors.items():
            for b in sec['blocks']:
                b['p'] = self._weight(n, b['E'])
        self.excluded_weight = {}
        for n in (min(self.sectors) - 1, max(self.sectors) + 1):
            if 0 <= n <= n_sites * _N_ORB:
                ham = self._ham_of(_fock_sector(n_sites * _N_ORB, n))
                e0 = float(np.linalg.eigvalsh(ham.toarray())[0]) if ham.shape[0] <= _TORUS_FULL_DIM else float(eigsh(0.5 * (ham + ham.conj().T), k=1, which='SA', tol=1e-10)[0][0])
                self.excluded_weight[n] = float(np.exp(-((e0 - self.mu * n) - lev.min()) / kT) / z_part)
        if max(self.excluded_weight.values()) > _TORUS_W_EXCLUDED:
            raise RuntimeError(f"torus ED: a left-out particle sector is thermally occupied ({self.excluded_weight})")

    def _sector(self, n_part: int, diagonalise: bool) -> Dict[str, Any]:
        """Fock sector of n_part particles blocked by the cluster momentum K ∈ {0, π}² (characters e^{iK·a}): per block its basis and either the full spectrum
        (E, U) or the block Hamiltonian H."""
        states = _fock_sector(self.n_sites * _N_ORB, n_part)
        ham = self._ham_of(states)
        ham = 0.5 * (ham + ham.conj().T)
        tx, ty = _fock_translation(states, (1, 0)), _fock_translation(states, (0, 1))
        txy = (tx @ ty).tocsr()
        reps = np.unique(np.vstack([np.arange(len(states)), tx.tocsc().indices, ty.tocsc().indices, txy.tocsc().indices]).min(axis=0))
        blocks = []
        for cx, cy in itertools.product((1.0, -1.0), repeat=2):
            proj = (0.25 * (identity(len(states), dtype=complex, format='csr') + cx * tx + cy * ty + cx * cy * txy)).tocsc()[:, reps]
            norms = np.sqrt(np.asarray(abs(proj.multiply(proj.conj())).sum(axis=0)).ravel())
            keep = norms > 1e-10
            if np.any(keep):
                basis = (proj[:, keep] @ diags(1.0 / norms[keep])).tocsr()
                h_blk = (basis.conj().T @ ham @ basis).tocsr()
                blk = {'K': (cx, cy), 'basis': basis}
                if diagonalise:
                    blk['E'], blk['U'] = np.linalg.eigh(h_blk.toarray())
                else:
                    blk['H'] = h_blk
                blocks.append(blk)
        return {'states': states, 'blocks': blocks}

    def chi(self, ops: np.ndarray, signs: np.ndarray) -> np.ndarray:
        """χ_ab = −(1/N_S) ∂²Ω/∂h_a∂h_b for the fields h_a Σ_i signs[i] ops[a](i) (one-body, per site; the RISB convention of risb_static_response):
        Σ_nm W_nm ⟨n|A_a|m⟩⟨m|A_b|n⟩ − β⟨A_a⟩⟨A_b⟩, W_nm = (p_n − p_m)/(E_m − E_n) (β p_n when degenerate), over every pair with at least one state above _TORUS_P_THERMAL."""
        n_ops, beta = len(ops), 1.0 / self.kT
        out = np.zeros((n_ops, n_ops), dtype=complex)
        mean = np.zeros(n_ops, dtype=complex)
        for n_part, sec in self.sectors.items():
            field_ops = [_fock_one_body(sec['states'], np.kron(np.diag(np.asarray(signs, dtype=float)), o)) for o in ops]
            for bi in sec['blocks']:
                ti = bi['p'] > _TORUS_P_THERMAL
                for bj in sec['blocks']:
                    blk = [(bi['basis'].conj().T @ a @ bj['basis']).tocsr() for a in field_ops]
                    if max((abs(m).max() if m.nnz else 0.0) for m in blk) < 1e-13:
                        continue
                    tj = bj['p'] > _TORUS_P_THERMAL
                    kubo_w = _kubo_weights(bi['E'], bj['E'], bi['p'], bj['p'], self.kT)
                    rows = [bi['U'][:, ti].conj().T @ (m @ bj['U']) for m in blk]               # ⟨n|A|m⟩: n heavy (block i), every m
                    cols = [bi['U'][:, ~ti].conj().T @ (m @ bj['U'][:, tj]) for m in blk]       # n light, m heavy (block j)
                    w_rows, w_cols = kubo_w[ti], kubo_w[np.ix_(~ti, tj)]
                    for a in range(n_ops):
                        for b in range(a, n_ops):
                            out[a, b] += np.sum(w_rows * rows[a] * rows[b].conj()) + np.sum(w_cols * cols[a] * cols[b].conj())
                    if bi is bj:
                        mean += np.array([np.sum(bi['p'][ti] * np.diagonal(r[:, ti])) for r in rows])
        out = out + np.triu(out, 1).T.conj() - beta * np.outer(mean, mean.conj())
        return np.real(0.5 * (out + out.T)) / self.n_sites

    def pair_chi(self, ops: np.ndarray) -> np.ndarray:
        """Response to pair fields h_b (B_b + B_b†), B_b = ½ Σ_PQ ops[b]_PQ c†_P c†_Q over the cluster modes (site-major; a uniform on-site channel o is
        1_sites ⊗ o), of a_a = −½⟨B_a†⟩/N_S — the convention of risb_pair_response: S_ab = ½(1/N_S) Σ_nm W_nm ⟨n|B_a†|m⟩⟨m|B_b|n⟩ (W of chi), n in a
        sector, m in the one with two more particles. Sector pairs with both
        spectra (kept, or left out but at most _TORUS_FULL_DIM states) exactly; a larger left-out upper sector (weight < _TORUS_W_EXCLUDED) through its resolvent,
        W = p_n/(E_m − E_n), by conjugate gradients from the states carrying all but _TORUS_PAIR_TAIL of the weight."""
        n_s, n_modes = self.n_sites, self.n_sites * _N_ORB
        spectra = dict(self.sectors)
        p_all = np.sort(np.concatenate([b['p'] for sec in self.sectors.values() for b in sec['blocks']]))[::-1]
        p_cut = p_all[np.searchsorted(np.cumsum(p_all), 1.0 - _TORUS_PAIR_TAIL)]
        out = np.zeros((len(ops), len(ops)), dtype=complex)
        for lo in range(min(self.sectors) - 2, max(self.sectors) + 1):
            hi = lo + 2
            if lo < 0 or hi > n_modes or not ({lo, hi} & set(self.sectors)):
                continue
            for n in (lo, hi):
                if n not in spectra and math.comb(n_modes, n) <= _TORUS_FULL_DIM:
                    spectra[n] = self._sector(n, True)
                    for b in spectra[n]['blocks']:
                        b['p'] = self._weight(n, b['E'])
            upper = spectra[hi] if hi in spectra else self._sector(hi, False)
            B = [_fock_pair_creation(spectra[lo]['states'], upper['states'], o) for o in ops]
            for bi in spectra[lo]['blocks']:
                bj = next((b for b in upper['blocks'] if b['K'] == bi['K']), None)
                if bj is None:
                    continue
                mats = [(bj['basis'].conj().T @ Bb @ bi['basis']).tocsr() for Bb in B]
                if 'U' in bj:
                    amp = [bj['U'].conj().T @ (m @ bi['U']) for m in mats]                     # ⟨m|B_b|n⟩
                    w = _kubo_weights(bi['E'] + 2.0 * self.mu, bj['E'], bi['p'], bj['p'], self.kT).T
                    for a in range(len(ops)):
                        for b in range(len(ops)):
                            out[a, b] += np.sum(w * amp[a].conj() * amp[b])
                    continue
                diag = bj['H'].diagonal().real
                for n in np.flatnonzero(bi['p'] >= p_cut):
                    shift = bi['E'][n] + 2.0 * self.mu
                    op = bj['H'] - shift * identity(bj['H'].shape[0], dtype=complex, format='csr')
                    phi = np.stack([m @ bi['U'][:, n] for m in mats])
                    x = []
                    for ph in phi:
                        sol, info = cg(op, ph, rtol=1e-10, atol=0.0, M=diags(1.0 / (diag - shift)))
                        if info != 0:
                            raise RuntimeError(f"_TorusED.pair_chi: no convergence of the resolvent of the N = {hi} sector (cg info {info})")
                        x.append(sol)
                    out += bi['p'][n] * phi.conj() @ np.array(x).T
        return 0.25 * (out + out.conj().T) / n_s

def _bubble_power(chi_f: np.ndarray, power: float, rtol: float = _VERTEX_CHI_RTOL) -> np.ndarray:
    """χ_f^power of a frozen bubble on the span of its eigenvectors above rtol·max (zero on the rest, the channels that get no local vertex)."""
    w, V = np.linalg.eigh(0.5 * (chi_f + chi_f.conj().T))
    keep = w > rtol * max(float(w.max()), _MATH_EPS)
    return (V[:, keep] * w[keep] ** power) @ V[:, keep].conj().T

def _cluster_vertex_correction(p: 'ModelParams', V_loc: np.ndarray) -> Dict[str, Any]:
    """Local vertices from the periodic 2×2 cluster of the d-only model (_TorusED), against the frozen bubble χ_f of the RISB solved on the same k mesh {0, π}²
    (the same operators, normalisation and reference state): the cluster's dimensionless RPA matrix A = χ_f^{1/2} I_ED χ_f^{1/2}, I_ED = χ_f⁻¹ − χ_ED⁻¹
    (_risb_local_vertex), i.e. χ_ED = χ_f^{1/2}(1 − A)⁻¹χ_f^{1/2}. Twelve spin channels at the four cluster momenta _TORUS_MOMENTA (fields cos(K·r) on the
    sites), the local B1g operator at q = 0 (A_b1g), and the 15 uniform on-site pair channels (_onsite_pair_channels; Nambu RISB of the mesh at its own ν,
    _TorusED.pair_chi): A_pp. Renormalisation puts A on the lattice bubble of the same q: I = χ_f^{-1/2} A(q) χ_f^{-1/2}, A(q) = Σ_K ¼(1 + cos Kx cos qx)
    (1 + cos Ky cos qy) A_K. 1 − A_K is positive definite (the cluster is exact and stable) and the weights are non-negative with sum 1, so 1 − A(q) is too:
    no relaxed lattice response turns negative or diverges where the cluster's does not. The RISB enters the vertices only through the lattice bubble; its
    own relaxed responses (chi_risb, S_risb) are kept for comparison. (Carrying the difference I_ED − I_RISB instead lets the RISB's Stoner overshoot on
    four k points and its 1/χ vertices of the nearly empty Γ7b doublet through: Γ6 vertex 0.41 → 0.016 eV, negative relaxed pair responses at
    λ_SOC = 0.03 eV.)"""
    eps2 = p.qp_dispersion(2)
    ks = np.linspace(-np.pi, np.pi, 2, endpoint=False)
    k_mesh = [(kx, ky) for kx in ks for ky in ks]                  # the kx-major order of qp_dispersion
    n_target = 1.0 - p.target_doping
    r2 = risb_normal_state(p.h_loc_bare, V_loc, eps2, p.target_doping, p.kT, _RISB_STEPS, p.local_sym_ops, p.kramers_Y)
    R2, lam2 = r2['R'], 0.5 * (r2['lam'] + r2['lam'].conj().T)
    ops = {K: np.concatenate((p.spin_exchange_ops, p.B1g_op[None])) if K == '0' else p.spin_exchange_ops for K in _TORUS_MOMENTA}
    resp = {K: risb_static_response(R2, lam2, r2['mu'], p.h_loc_bare, V_loc, eps2, p.kT, n_target, ops[K], q) for K, q in _TORUS_MOMENTA.items()}
    ed = _TorusED(p.h_loc_bare, V_loc, eps2, k_mesh, p.kT, n_target)
    chi_ed = {K: ed.chi(ops[K], np.array([np.cos(q[0] * x + q[1] * y) for x, y in _TORUS_SITES])) for K, q in _TORUS_MOMENTA.items()}
    pair_ops = _onsite_pair_channels()[0]
    pr = risb_pair_response(R2, lam2, r2['mu'], p.h_loc_bare, V_loc, eps2, p.kT, n_target, pair_ops,
                            _nambu_nu(risb_nambu_sectors(R2, lam2, r2['mu'], p.h_loc_bare, V_loc, eps2, p.kT, n_target), p.kT))
    S_ed = ed.pair_chi(np.array([np.kron(np.eye(len(_TORUS_SITES)), o) for o in pair_ops]))
    spin, b1g = slice(0, _N_RPA_SPIN_CHANNELS), _N_RPA_SPIN_CHANNELS
    def metric_vertex(chi_ed: np.ndarray, chi_f: np.ndarray) -> np.ndarray:
        root = _bubble_power(chi_f, 0.5)
        A = root @ _risb_local_vertex(chi_ed, chi_f) @ root
        return 0.5 * (A + A.conj().T)
    return {'A': {K: metric_vertex(chi_ed[K][spin, spin], resp[K]['chi_frozen'][spin, spin]) for K in _TORUS_MOMENTA},
            'A_b1g': float(1.0 - resp['0']['chi_frozen'][b1g, b1g] / chi_ed['0'][b1g, b1g]),
            'A_pp': metric_vertex(S_ed, pr['S_frozen']), 'S_ed': S_ed, 'S_risb': (pr['S_frozen'], pr['S_relaxed']),
            'chi_ed': chi_ed, 'chi_risb': {K: (d['chi_frozen'], d['chi_relaxed']) for K, d in resp.items()}, 'mu_ed': ed.mu, 'excluded_weight': ed.excluded_weight}

class Renormalisation:
    """Quasi-particle renormalisation of the BdG / RPA model: RISB of the d-only Kanamori lattice model of a ModelParams at its target doping and kT,
        paramagnetic and two-sublattice.

        The BdG quasi-particles at a static moment M are those of the two-sublattice RISB at M (at(M), _set_state: R, h_qp on sublattice A, their
        time-reversed images R_B, h_B on B); M = 0 is the paramagnetic saddle point. pair_leg: the Cooper legs of c = R f on the gap coordinates,
        Δ_f = R2† Δ_phys R2* = A Δ_phys, R2 = R ⊕ R_B. Enters ONLY at these places (the BdG through at(M)):
          hopping        T_δ(Q) → R† T_δ(Q) R_B (NN), t′, t″ → t′·R†R, t′·R_B†R_B (site)                  _build_H_stack, _calc_dHdQ
          TRW, Ξ         B1g bond operators → R_a† O R_b                                                     _build_H_stack, _calc_dHdQ, _trw_quadrupole
          local levels   h_qp = λ − λ_Γ6(PM) on A, h_B on B                                                  build_local_hamiltonian_for_bdg
          Cooper vertex  V → A V A† + I_pp (onsite_pair_matrix); I_pp = S_frozen⁻¹ − S_relaxed⁻¹ of the Nambu RISB, in the gap coordinates; it replaces
                         the on-site part of the first-order spin vertex (_cooper_interaction_q)               compute_pairing_kernel_and_build_cache
          exchange       J(q) → J(q) + I(q), I the 12×12 local spin vertex (spin_vertex_q)                   _rpa_closure, _cooper_interaction_q, _exchange_J_q
                         static moments: Weiss field J(π,π)M − h_field, double counting −½MJM + M_qp·(JM − h_field) + E_loc;
                         quasi-particle → physical moments (physical_moments)                                   build_local_hamiltonian_for_bdg, _compute_bdg_free_energy
          local B1g      U_QQ → U_QQ + I_QQ (b1g_vertex); K → K − (b/χ_f)²(χ_r − χ_f), b = χ_f[∂H/∂Q, B1g] (b1g_mech); the pairing-kernel Q channel
                         ∂H/∂Q is not dressed by I_QQ                                                           _rpa_closure(mechanical=False), ModelParams.K_elastic
        J is the cluster exchange minus the Mott–Hubbard superexchange of the d-only model (ModelParams._clu_dd), which I carries. stoner_neel = λmax[Jχ_f],
        λmax[(J+I)χ_f] at (π,π); stoner_removed_dd that of the subtracted part; stoner_relaxed = λmax[Jχ_r(π,π)]. neel_curve (risb_neel_curve): F(m) of the
        two-sublattice RISB with the Weiss field of the BdG moments up to saturation; `ordered` if it has a minimum below the paramagnetic saddle (also first
        order). moment_chi, moment_vertex I_M = χ_f,M⁻¹ − χ_r,M⁻¹ on the four static moments; moment_field (_RisbMomentField): the RISB family the BdG follows.
        Cluster vertices (cluster_correction, _cluster_vertex_correction): every relaxed local response is the periodic 2×2 cluster's dimensionless RPA matrix A
        on the lattice bubble, χ_r = χ_f^{1/2}(1 − A)⁻¹χ_f^{1/2} (12 spin channels at its four momenta, bilinear in cos qx, cos qy; local B1g; 15 on-site pair
        channels), so I, I(q), b1g_vertex, b1g_chi, spin_chi_pi, moment_chi, the Stoner numbers, onsite_pair_chi and I_pp are the cluster's; the RISB's own
        vertices are kept in cluster_correction['I_risb'], ['I_pp_risb']. Not from the cluster: the nonlinear two-sublattice RISB (moment_field, neel_curve)
        and the finite size of the cluster.
        State cache: any assignment to the renormalisation starts a new cache of at(M) states; those states are marked copies (_state) and do not touch it.
"""

    def __setattr__(self, name: str, value: Any) -> None:
        object.__setattr__(self, name, value)
        if name != '_at' and '_at' in self.__dict__ and not self.__dict__.get('_state', False):
            object.__setattr__(self, '_at', {})

    def __init__(self, p: 'ModelParams', verbose: bool = True):
        V_loc = _ordered_kanamori(p.U_ord, p.U_risb, p.J_H_risb)
        eps_k = p.qp_dispersion(_NK)
        n_target = 1.0 - p.target_doping
        r = risb_normal_state(p.h_loc_bare, V_loc, eps_k, p.target_doping, p.kT, _RISB_STEPS, p.local_sym_ops, p.kramers_Y, verbose=verbose)
        R, lam = r['R'], 0.5 * (r['lam'] + r['lam'].conj().T)

        # static local responses at q = 0 (12 spin channels + the local B1g operator) and q = (π, π) (12 spin channels)
        ops0 = np.concatenate((p.spin_exchange_ops, p.B1g_op[None]))
        resp0 = risb_static_response(R, lam, r['mu'], p.h_loc_bare, V_loc, eps_k, p.kT, n_target, ops0, (0.0, 0.0))
        resp_pi = risb_static_response(R, lam, r['mu'], p.h_loc_bare, V_loc, eps_k, p.kT, n_target, p.spin_exchange_ops, (np.pi, np.pi))
        spin, b1g = slice(0, _N_RPA_SPIN_CHANNELS), slice(_N_RPA_SPIN_CHANNELS, _N_RPA_SPIN_CHANNELS + 1)
        # every relaxed local response below is the cluster's (_cluster_vertex_correction) on the lattice bubble χ_f of the same q:
        # χ_relaxed = χ_f^{1/2}(1 − A)⁻¹χ_f^{1/2}, i.e. I = χ_f^{-1/2} A χ_f^{-1/2}; A(q) passes through the four cluster momenta K
        self.cluster_correction = cc = _cluster_vertex_correction(p, V_loc)
        relaxed = lambda A, chi_f: _bubble_power(chi_f, 0.5) @ np.linalg.solve(np.eye(len(A)) - A, _bubble_power(chi_f, 0.5))
        A_q = lambda q: sum(0.25 * (1.0 + np.cos(K[0]) * np.cos(q[0])) * (1.0 + np.cos(K[1]) * np.cos(q[1])) * cc['A'][k] for k, K in _TORUS_MOMENTA.items())
        cc['I_risb'] = (_risb_local_vertex(resp0['chi_relaxed'][spin, spin], resp0['chi_frozen'][spin, spin]), _risb_local_vertex(resp_pi['chi_relaxed'], resp_pi['chi_frozen']),
                        float(_risb_local_vertex(resp0['chi_relaxed'][b1g, b1g], resp0['chi_frozen'][b1g, b1g])[0, 0]))
        resp0['chi_relaxed'] = np.zeros_like(resp0['chi_frozen'])                  # block by block: the B1g operator is not coupled to the spin channels at q = 0 (D4h)
        resp0['chi_relaxed'][spin, spin], resp0['chi_relaxed'][b1g, b1g] = relaxed(cc['A']['0'], resp0['chi_frozen'][spin, spin]), resp0['chi_frozen'][b1g, b1g] / (1.0 - cc['A_b1g'])
        resp_pi['chi_relaxed'] = relaxed(cc['A']['pi'], resp_pi['chi_frozen'])
        I0 = _risb_local_vertex(resp0['chi_relaxed'][spin, spin], resp0['chi_frozen'][spin, spin])
        Ipi = _risb_local_vertex(resp_pi['chi_relaxed'], resp_pi['chi_frozen'])
        cc['dI'] = (I0 - cc['I_risb'][0], Ipi - cc['I_risb'][1], float(_risb_local_vertex(resp0['chi_relaxed'][b1g, b1g], resp0['chi_frozen'][b1g, b1g])[0, 0]) - cc['I_risb'][2])
        self.spin_vertex = (I0, Ipi)
        self.spin_vertex_bare = _bare_spin_vertex(V_loc, p.spin_exchange_ops, p.spin_exchange_gram_inv)   # Hartree–Fock vertex of the same interaction: bounds I in C(q)
        # I(q) at eight further momenta of the k mesh; spin_vertex_q is the least-squares fit of those with the harmonics of _spin_vertex_harmonics, exact at
        # q = 0 and (π,π) (the static moments and the Stoner numbers use the endpoints): c = c_e + N z, N the null space of the two endpoint rows
        q_mesh = [tuple(2.0 * np.pi * np.rint(np.asarray(q) * _NK / (2.0 * np.pi)) / _NK) for q in _SPIN_VERTEX_MOMENTA]
        I_q = [_risb_local_vertex(relaxed(A_q(q), d['chi_frozen']), d['chi_frozen']) for d, q in
               ((risb_static_response(R, lam, r['mu'], p.h_loc_bare, V_loc, eps_k, p.kT, n_target, p.spin_exchange_ops, q), q) for q in q_mesh)]
        H_e, Y_e = np.array([_spin_vertex_harmonics(0.0, 0.0), _spin_vertex_harmonics(np.pi, np.pi)]), np.array([I0.reshape(-1), Ipi.reshape(-1)])
        H_o, Y_o = np.array([_spin_vertex_harmonics(*q) for q in q_mesh]), np.array([I.reshape(-1) for I in I_q])
        c_e, N = np.linalg.pinv(H_e) @ Y_e, np.linalg.svd(H_e)[2][len(H_e):].T
        fit = c_e + N @ np.linalg.lstsq(H_o @ N, Y_o - H_o @ c_e, rcond=None)[0]
        self.spin_vertex_fit = fit.reshape(-1, *I0.shape)
        self.spin_vertex_fit_residual = float(np.linalg.norm(H_o @ fit - Y_o) / np.linalg.norm(Y_o))   # at the six further momenta
        self.spin_chi_pi = np.real(0.5 * (resp_pi['chi_relaxed'] + resp_pi['chi_relaxed'].T))      # relaxed (π,π) response of the twelve: how the static moments polarise them
        self.b1g_chi = (float(resp0['chi_frozen'][b1g, b1g][0, 0]), float(resp0['chi_relaxed'][b1g, b1g][0, 0]))
        self.b1g_vertex = float(_risb_local_vertex(resp0['chi_relaxed'][b1g, b1g], resp0['chi_frozen'][b1g, b1g])[0, 0])

        # frozen q = 0 cross bubble of the mechanical vertex at Q = 0 (β g_JT B1g + R† ∂ε_k/∂Q R, as in _calc_dHdQ) with the local B1g operator
        ks = np.linspace(-np.pi, np.pi, _NK, endpoint=False)
        kx, ky = (a.ravel() for a in np.meshgrid(ks, ks, indexing='ij'))
        V_mech = (p.g_JT * p.wave_function_weight(*p.effective_hopping_anisotropic(0.0)) * p.B1g_op
                  - 2.0 * p.t0 * _HOP_PI_DIST_EXP / _BOND_LENGTH_D0 * R.conj().T @ (np.cos(kx)[:, None, None] * p.hop_Wpi_x - np.cos(ky)[:, None, None] * p.hop_Wpi_y) @ R)
        H_qp = R.conj().T @ eps_k @ R + lam
        b1g_moment = []
        for h in (1e-5, -1e-5):
            w, Uk = np.linalg.eigh(H_qp + h * V_mech)
            b1g_moment.append(float(np.real(np.einsum('ab,kbi,ki,kai->', p.B1g_op, Uk, _fermi_function(w, p.kT), Uk.conj(), optimize=True))) / len(kx))
        self.b1g_mech = -(b1g_moment[0] - b1g_moment[1]) / 2e-5

        # λmax of Jχ_frozen and (J+I)χ_frozen per spin axis (blocks do not mix in D4h); the Néel easy axis has the largest; 'x' (a bond axis) for an in-plane
        # moment (bond vs diagonal is quartic, not resolved), unless a static B1g strain makes y lead by more than the tie tolerance.
        Jpi = p._lattice_exchange(*p.exchange_tensors_rpa(0.0), np.pi, np.pi)
        chi_pi = resp_pi['chi_frozen']
        J0 = p._lattice_exchange(*p.exchange_tensors_rpa(0.0), 0.0, 0.0)
        self.stoner_neel = tuple(float(np.max(np.linalg.eigvals(J_ @ chi_pi).real)) for J_ in (Jpi, Jpi + Ipi))
        cc['stoner_pi'] = (tuple(float(np.max(np.linalg.eigvals((Jpi + I) @ chi_pi).real)) for I in (cc['I_risb'][1], Ipi))
                           + tuple(float(np.max(np.linalg.eigvals((J0 + I) @ resp0['chi_frozen'][spin, spin]).real)) for I in (cc['I_risb'][0], I0)))   # λmax[(J+I)χ_f]: (π,π) RISB, corrected; q = 0 RISB, corrected
        self.stoner_removed_dd = float(np.max(np.linalg.eigvals(2.0 * (p.J_dd_bonds[0] + p.J_dd_bonds[1]) @ chi_pi).real))   # the subtracted d-only NN superexchange alone
        self.stoner_uniform = float(np.max(np.linalg.eigvals((J0 + I0) @ resp0['chi_frozen'][spin, spin]).real))   # q = 0 with J(0) + I0 (frozen bubble, no Moriya mass: an upper estimate)
        S_pi = (Jpi + Ipi) @ chi_pi
        self.stoner_axes = tuple(float(np.max(np.linalg.eigvals(S_pi[np.ix_(b, b)]).real)) for b in _AXIS_CHANNELS)
        lx, ly, lz = self.stoner_axes
        _spread = (max(self.stoner_axes) - min(self.stoner_axes)) / max(max(self.stoner_axes), _MATH_EPS)
        self.neel_axis_tie = bool(_spread < _NEEL_AXIS_TIE_RTOL)
        if self.neel_axis_tie:
            self.neel_axis = 'z'
            if verbose:
                _scf_log("RENORM-WARN", f"Néel axis undecided by the model: per-axis λmax[(J+I)χ_frozen] x,y,z = {lx:.5f}, {ly:.5f}, {lz:.5f} agree within {_spread:.1e} (< {_NEEL_AXIS_TIE_RTOL:g}); "
                         "'z' is used by convention. The in-plane choice 'x' (C4 broken, linear Q allowed by symmetry) is not excluded by the exchange alone.")
        else:
            in_plane = 'y' if ly - lx > _NEEL_AXIS_TIE_RTOL * max(self.stoner_axes) else 'x'
            self.neel_axis = 'z' if lz >= max(lx, ly) else in_plane

        # J·χ_relaxed(π,π): J must grow by its inverse for the Néel instability (the same threshold as λmax[(J+I)χ_frozen], not the same value away from it); and the
        # two-sublattice RISB along the Néel axis with the exchange of the BdG static moments as its Weiss field: the free energy F(m) of the staggered moment, up to saturation
        self.stoner_relaxed = float(np.max(np.linalg.eigvals(Jpi @ resp_pi['chi_relaxed']).real))
        moment_ops = p._M_ops_axes[self.neel_axis]
        S = p.spin_exchange_ops
        Bm = np.linalg.lstsq(S.reshape(len(S), -1).T, moment_ops.reshape(len(moment_ops), -1).T, rcond=None)[0].real   # O_c = Σ_a S_a Bm_ac
        self.neel_curve = risb_neel_curve(R, lam, r['mu'], p.h_loc_bare, V_loc, eps_k, p.kT, n_target, p.kramers_Y, p.local_sym_ops, moment_ops,
                                          _moment_exchange(Jpi, self.spin_chi_pi, Bm))

        # The BdG holds fields only on the four static moments M (M_ops of the Néel axis). χ restricted to those fields gives the vertex I_M = χ_f,M⁻¹ − χ_r,M⁻¹
        # with which the frozen quasi-particles reproduce χ_r,M exactly, and _RisbMomentField its finite-M form.
        self.moment_chi = tuple(Bm.T @ (0.5 * (c + c.T)) @ Bm for c in (resp_pi['chi_frozen'], resp_pi['chi_relaxed']))
        self.moment_vertex = _risb_local_vertex(self.moment_chi[1], self.moment_chi[0]).real
        self.moment_field = _RisbMomentField(R, lam, r['mu'], p.h_loc_bare, V_loc, eps_k, p.kT, n_target, p.kramers_Y, p.local_sym_ops, moment_ops)

        Zd = np.real(np.diag(R.conj().T @ R))
        self.z_doublet = np.array([0.5 * (Zd[2 * i] + Zd[2 * i + 1]) for i in range(_N_PAIR_SECTORS)])
        self.g_t = float(np.mean(self.z_doublet))          # scalar band factor: energy SCALES only (t_eff, bandwidth brackets, V_cap), never the Hamiltonian

        pr = risb_pair_response(R, lam, r['mu'], p.h_loc_bare, V_loc, eps_k, p.kT, n_target, _onsite_pair_channels()[0],
                                _nambu_nu(risb_nambu_sectors(R, lam, r['mu'], p.h_loc_bare, V_loc, eps_k, p.kT, n_target), p.kT))
        cc['I_pp_risb'] = _risb_local_vertex(pr['S_relaxed'], pr['S_frozen'])
        pr['S_relaxed'] = relaxed(cc['A_pp'], pr['S_frozen'])
        cc['dI_pp'] = _risb_local_vertex(pr['S_relaxed'], pr['S_frozen']) - cc['I_pp_risb']
        self.onsite_pair_chi = (pr['S_frozen'], pr['S_relaxed'])
        # c = χ_relaxed/χ_frozen along the generalized directions of every local vertex (_vertex_directions)
        self.vertex_ratios = {'q=0': _vertex_directions(resp0['chi_relaxed'][spin, spin], resp0['chi_frozen'][spin, spin])[0],
                              '(π,π)': _vertex_directions(resp_pi['chi_relaxed'], resp_pi['chi_frozen'])[0],
                              'B1g': _vertex_directions(resp0['chi_relaxed'][b1g, b1g], resp0['chi_frozen'][b1g, b1g])[0],
                              'pair': _vertex_directions(pr['S_relaxed'], pr['S_frozen'])[0]}
        self.onsite_pair_vertex = _risb_local_vertex(pr['S_relaxed'], pr['S_frozen'])
        self.embedding_sectors = pr['sectors']
        _, bc = _onsite_pair_channels()
        same = np.array([[a[0] == b[0] for b in bc] for a in bc])
        self.onsite_pair_leakage = float(np.sum(np.abs(self.onsite_pair_vertex[~same]) ** 2) / max(float(np.sum(np.abs(self.onsite_pair_vertex) ** 2)), _MATH_EPS))

        self.scheme = f"RISB (single-site, U={p.U_risb:.3f} eV, J_H={p.J_H_risb:.3f} eV)"
        self.doping, self.kT, self.U = float(p.target_doping), float(p.kT), float(p.U_risb)
        self.P_N, self.P_N0 = np.asarray(r['P_N'], dtype=float), np.asarray(r['P_N0'], dtype=float)
        self.Ekin_ratio, self.converged = float(r['Ekin_ratio']), bool(r['converged'])
        self.Y, self.lam_Gamma6, self._at = np.asarray(p.kramers_Y, dtype=complex), 0.5 * float(np.real(lam[0, 0] + lam[1, 1])), {}
        self._W, self._dh = np.eye(_N_ORB, dtype=complex), np.zeros((_N_ORB, _N_ORB), dtype=complex)
        self._set_state(np.zeros(_N_MOM))
        if verbose:
            _scf_log("RENORM", f"cluster vertex correction (periodic 2×2 ED, {self._cluster_summary()})")
            _scf_log("RISB", f"on-site pair response: eig S_frozen ∈ [{np.linalg.eigvalsh(pr['S_frozen'])[0]:.3f}, {np.linalg.eigvalsh(pr['S_frozen'])[-1]:.3f}], "
                     f"eig S_relaxed ∈ [{np.linalg.eigvalsh(pr['S_relaxed'])[0]:.3f}, {np.linalg.eigvalsh(pr['S_relaxed'])[-1]:.3f}] 1/eV; "
                     f"embedding E(N)−E(M): {pr['sectors']['summary']}")
            if float(self.vertex_ratios['pair'][-1]) > 1.0:
                _scf_log("RENORM-WARN", f"the on-site pair vertex I_pp has an attractive direction (max eig {np.linalg.eigvalsh(self.onsite_pair_vertex)[-1]:+.3f} eV: relaxed pair response "
                         f"{self.vertex_ratios['pair'][-1]:.2f}× the frozen one) although the embedding pair binding is {pr['sectors']['pair_binding']:+.3f} eV: "
                         "check it (test_risb_pair_vertex_spectrum, test_risb_vertex_directions) before reading Λ of the gap map in that channel")
            if self.stoner_uniform >= 1.0:
                _scf_log("RENORM-WARN", f"the paramagnetic normal state is unstable to a uniform spin order: λmax[(J0+I0)χ_f] = {self.stoner_uniform:.3f} ≥ 1 (frozen bubble, "
                         "no Moriya mass), outside the staggered-M ansatz: the normal state is not the minimum and a Tc on it is not valid")
            nc = self.neel_curve
            _scf_log("RISB-NEEL", f"axis {self.neel_axis}, staggered moment m = ⟨Σ M_ops⟩ → field h = ∂F/∂m, F − F_PM per site, z_A(Γ6,Γ7a,Γ7b): " + "  ".join(
                f"{m_:.3f}: {h_*1e3:+.2f}, {F_*1e3:+.3f} meV ({', '.join(f'{z_:.2f}' for z_ in z_[::2])})" for m_, h_, F_, z_ in zip(nc['m'], nc['h'], nc['F'], nc['z'])))
            if nc['ordered']:
                i = nc['i_min']
                _scf_log("RENORM-WARN", f"the two-sublattice RISB has a Néel minimum below the paramagnetic saddle point: axis {self.neel_axis}, m = {nc['m'][i]:.3f} "
                         f"(M = {np.array2string(nc['moments'][i], precision=3)}), F − F_PM = {nc['F'][i]*1e3:+.3f} meV/site (λmax[(J+I)χ_f] {self.stoner_neel[1]:.3f}, "
                         f"λmax[Jχ_r] {self.stoner_relaxed:.3f}): the normal state is Néel ordered; the BdG quasi-particles follow the moment (renorm.at), I and I_pp are those of the paramagnetic saddle point")
            if float(self.vertex_ratios['B1g'][0]) <= 0.0:
                _scf_log("RENORM-WARN", f"the paramagnetic RISB saddle point is unstable to a uniform B1g order (χ_r/χ_f = {self.vertex_ratios['B1g'][0]:.2f}): I_QQ χ_frozen > 1, "
                         "an instability outside the staggered-M ansatz")

    def _neel_text(self) -> str:
        nc = self.neel_curve
        i = nc['i_min']
        if nc['ordered']:
            return f"Néel minimum m={nc['m'][i]:.3f}, F−F_PM={nc['F'][i]*1e3:+.3f} meV/site"
        return f"no Néel minimum, F(m) > 0 up to the saturated m={nc['m_saturated']:.3f} (F={nc['F'][-1]*1e3:+.2f} meV/site)"

    def _set_levels(self, R: np.ndarray, h_qp: np.ndarray, R_B: np.ndarray, h_B: np.ndarray) -> None:
        """R and the QP levels h_qp of sublattice A, R_B and h_B of B, and the quantities that follow from them alone."""
        self.R, self.h_qp, self.R_B, self.h_B = R, h_qp, R_B, h_B
        e = np.real(np.diag(h_qp + h_B)) / 2.0
        self.Delta_CF = float(0.5 * (e[2] + e[3]) - 0.5 * (e[0] + e[1]))
        self.g7split = float(0.5 * (e[4] + e[5]) - 0.5 * (e[2] + e[3]))
        # Cooper-pair legs: A_ij = ⟨T_i, R2† T_j R2*⟩/‖T_i‖² within a harmonic, R2 = R ⊕ R_B on the two sublattices (the template of a harmonic closes under it)
        T = _pairing_templates_cached().reshape(_N_DELTA, -1)
        R2 = np.block([[R, np.zeros_like(R)], [np.zeros_like(R), R_B]])
        image = (R2.conj().T @ _pairing_templates_cached().reshape(_N_DELTA, 2 * _N_ORB, 2 * _N_ORB) @ R2.conj()).reshape(_N_DELTA, -1)
        norm = np.sum(np.abs(T) ** 2, axis=1)
        harmonic = np.asarray(_PAIR_BASIS_HARMONIC)
        self.pair_leg = np.zeros((_N_DELTA, _N_DELTA), dtype=complex)
        for h in np.unique(harmonic):
            i = np.flatnonzero(harmonic == h)
            self.pair_leg[np.ix_(i, i)] = (T[i].conj() @ image[i].T) / np.where(norm[i] > 0.0, norm[i], np.inf)[:, None]
        block = np.arange(_N_DELTA) // _N_BRANCH_IRREP
        self.pair_leg_leakage = float(np.sum(np.abs(self.pair_leg[np.not_equal.outer(block, block)]) ** 2) / max(float(np.sum(np.abs(self.pair_leg) ** 2)), _MATH_EPS))   # R⊗R weight across blocks

    def _set_state(self, M: np.ndarray) -> None:
        """Levels and moment quantities of the two-sublattice RISB state at the static moment M (moment_field.state): R and h_qp = λ − λ_Γ6(PM) of A, their
        time-reversed images on B, the holding field h_field, M_qp, dMqp_dM and E_loc = (F − F_qp)(M) − (F − F_qp)(0), the non-quasi-particle part of the RISB
        free energy relative to the paramagnet."""
        st = self.moment_field.state(M)
        h = st['lam'] - self.lam_Gamma6 * np.eye(_N_ORB)
        W, dh = self._W, self._dh
        self._set_levels(*(W @ X @ W.conj().T + c for X, c in ((st['R'], 0.0), (h, dh), (self.Y @ st['R'].conj() @ self.Y.T, 0.0), (self.Y @ h.conj() @ self.Y.T, dh))))
        self.M, self.h_field, self.M_qp, self.dMqp_dM = np.asarray(M, dtype=float).copy(), st['h'], st['M_qp'], st['A']
        self.E_loc = float(st['F'] - st['F_qp'] + self.moment_field.F_qp0)

    def at(self, M: np.ndarray) -> 'Renormalisation':
        """The renormalisation of the BdG quasi-particles at the static moment M (_set_state; the last _AT_CACHE states are kept)."""
        key = np.round(np.asarray(M, dtype=float), 12).tobytes()
        if key not in self._at:
            new = copy.copy(self)
            new._state = True
            new._set_state(M)
            self._at[key] = new
            if len(self._at) > _AT_CACHE:
                self._at.pop(next(iter(self._at)))
        return self._at[key]

    def physical_moments(self, M_qp: np.ndarray) -> np.ndarray:
        """The physical moments of a BdG state at this M whose quasi-particle moments are M_qp: M + A⁺(M_qp − M_qp(M)), A = ∂M_qp/∂M of the RISB family."""
        return self.M + np.linalg.pinv(self.dMqp_dM) @ (np.asarray(M_qp, dtype=float) - self.M_qp)

    def rotated(self, W: np.ndarray, dh: np.ndarray) -> 'Renormalisation':
        """The same renormalisation in a rotated local basis f → W f (W unitary), with an additional local one-body term dh in the QP levels (also at every M)."""
        new = copy.copy(self)
        new._W, new._dh, new._at = W @ self._W, W @ self._dh @ W.conj().T + dh, {}
        new._set_levels(W @ self.R @ W.conj().T, W @ self.h_qp @ W.conj().T + dh, W @ self.R_B @ W.conj().T, W @ self.h_B @ W.conj().T + dh)
        return new

    def _cluster_summary(self) -> str:
        """One-line summary of the cluster vertices: I_B1g, the cluster's dimensionless matrices A, and λmax[(J+I)χ_frozen] with the RISB and the cluster vertex."""
        cc = self.cluster_correction
        st = cc['stoner_pi']
        eig = {K: np.linalg.eigvalsh(A)[[0, -1]] for K, A in cc['A'].items()}
        return (f"μ_ED {cc['mu_ed']:+.4f} eV): I_B1g {cc['I_risb'][2]:+.4f} → {self.b1g_vertex:+.4f} eV (A {cc['A_b1g']:+.3f}); eig A ∈ "
                + ", ".join(f"{K} [{e[0]:+.2f}, {e[1]:+.2f}]" for K, e in eig.items()) + f"; Stoner(π,π) λmax[(J+I)χ_f] {st[0]:.3f} → {st[1]:.3f}, q = 0 {st[2]:.3f} → {st[3]:.3f}")

    def spin_vertex_q(self, qx, qy) -> np.ndarray:
        """12×12 local spin vertex I(q) of the embedding (12 RPA channels) at q (scalars or arrays → (..., 12, 12)): the least-squares fit of I(q) calculated at
        the _SPIN_VERTEX_MOMENTA of the k mesh with the harmonics of _spin_vertex_harmonics, exact at q = 0 and (π,π) (spin_vertex_fit; spin_vertex_fit_residual).
        The single-site vertex is q-dependent: the R fluctuations couple to e_q = Σ_k ε_{k+q} n_k, whose t, t′, t″ parts carry these harmonics."""
        return np.einsum('...n,nab->...ab', _spin_vertex_harmonics(qx, qy), self.spin_vertex_fit)

    def qp(self, T: np.ndarray) -> np.ndarray:
        """Inter-site operator from sublattice A to B in the QP basis, R† T R_B (the NN hopping, the NN-bond TRW)."""
        return self.R.conj().T @ np.asarray(T, dtype=complex) @ self.R_B

    def site(self, O: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Same-sublattice operator in the QP basis on A and on B: R† O R, R_B† O R_B (t′, t″, the NNN-bond TRW)."""
        O = np.asarray(O, dtype=complex)
        return self.R.conj().T @ O @ self.R, self.R_B.conj().T @ O @ self.R_B

    def blocks(self, O: np.ndarray) -> np.ndarray:
        """A one-body operator O in the QP basis on every sublattice pair: [[R†OR, R†OR_B], [R_B†OR, R_B†OR_B]] (2, 2, 6, 6)."""
        Rs = (self.R, self.R_B)
        return np.array([[Rs[a].conj().T @ np.asarray(O, dtype=complex) @ Rs[b] for b in range(2)] for a in range(2)])

    def onsite_pair_matrix(self) -> np.ndarray:
        """The on-site pair vertex I_pp on the gap coordinates (_N_DELTA × _N_DELTA): the 's' harmonic of every on-site pair channel, all blocks jointly."""
        idx = np.array([b * _N_BRANCH_IRREP + c * _N_IRREP + _IRREP_NAMES.index('s') for b, c in _onsite_pair_channels()[1]])
        out = np.zeros((_N_DELTA, _N_DELTA), dtype=complex)
        out[np.ix_(idx, idx)] = self.onsite_pair_vertex
        return out

    def scale_pair_vertex(self, V: np.ndarray) -> np.ndarray:
        """Quasi-particle Cooper vertex on the gap coordinates: A V A† (pair legs) + I_pp (onsite_pair_matrix)."""
        return self.pair_leg @ np.asarray(V, dtype=complex) @ self.pair_leg.conj().T + self.onsite_pair_matrix()

    def summary(self) -> str:
        return (f"{self.scheme}: z(Γ6,Γ7a,Γ7b)={np.array2string(self.z_doublet, precision=3)}  g_t(mean)={self.g_t:.3f}  "
                f"λmax[Jπχ_f]={self.stoner_neel[0]:.3f} (d-only part {self.stoner_removed_dd:.3f})  "
                f"λmax[(Jπ+Iπ)χ_f]={self.stoner_neel[1]:.3f}, axes x,y,z={np.array2string(np.array(self.stoner_axes), precision=3)} → Néel axis {self.neel_axis}  "
                f"λmax[Jπχ_r]={self.stoner_relaxed:.3f} (same ideal λ=1 threshold, not same value away from it)  "
                f"two-sublattice RISB: {self._neel_text()}  λmax[(J0+I0)χ_f]={self.stoner_uniform:.3f}  "
                f"Δ_CF,qp={self.Delta_CF*1e3:.1f} meV  Δ77,qp={self.g7split*1e3:.1f} meV  max|R_offdiag|={float(np.max(np.abs(self.R - np.diag(np.diag(self.R))))):.3f}  "
                f"pair legs max|A_ii|² per block={np.array2string(np.abs(np.diagonal(self.pair_leg)).reshape(_N_GAP_BRANCHES, -1).max(axis=1) ** 2, precision=3)} (cross-block R⊗R weight {self.pair_leg_leakage:.3f}, kept)  on-site pair vertex eig(I_pp)=[{float(np.linalg.eigvalsh(self.onsite_pair_vertex)[0]):.2f}, {float(np.linalg.eigvalsh(self.onsite_pair_vertex)[-1]):.2f}] eV (cross-block share of ‖I‖² {self.onsite_pair_leakage:.3f}, kept)  E_kin/E_kin(U=0)={self.Ekin_ratio:.3f}  "
                f"P_N(0,1,2)={np.array2string(self.P_N[:3], precision=3)} vs Slater {np.array2string(self.P_N0[:3], precision=3)}  embedding {self.embedding_sectors['summary']}  "
                f"local vertices χ_r/χ_f ∈ " + ", ".join(f"{name} [{c.min():+.3f}, {c.max():+.3f}]" for name, c in self.vertex_ratios.items()) + f"  converged={self.converged}")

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
    return _two_hole_hamiltonian(0.5 * (H1 + H1.conj().T), U_dd, U_pp, J_H, W)

def _two_hole_hamiltonian(H1, U_dd, U_pp, J_H, W=None):
    """2-hole Hamiltonian on the C(n, 2) Fock states of a two-metal cluster with the one-particle matrix H1 (n spin-orbitals: d1 = 0..5, d2 = 12..17, every
    other six-block a ligand site, _multiorbital_site_of): ligand sites with the same-mode U_pp, the d sites with W or the density-density Kanamori form of
    _multiorbital_2hole_hamiltonian. Returns (H, basis)."""
    n_sp = H1.shape[0]
    basis = list(itertools.combinations(range(n_sp), 2))
    idx_of = {st: i for i, st in enumerate(basis)}
    dim = len(basis)
    H = np.zeros((dim, dim), dtype=complex)

    for idx, (p_, q_) in enumerate(basis):
        bits = (1 << p_) | (1 << q_)
        H[idx, idx] += H1[p_, p_].real + H1[q_, q_].real

        site_p, m_p, s_p = _multiorbital_site_of(p_)
        site_q, m_q, s_q = _multiorbital_site_of(q_)
        if site_p == site_q:
            if site_p[0] == 'p':
                if m_p == m_q:
                    H[idx, idx] += U_pp
            elif W is None:
                if m_p == m_q:
                    H[idx, idx] += U_dd                                  # same orbital → Pauli forces opposite spin
                else:
                    H[idx, idx] += (U_dd - 3.0 * J_H) if s_p == s_q else (U_dd - 2.0 * J_H)

        for source in (p_, q_):
            for target in range(n_sp):
                if target == source:
                    continue
                hij = H1[target, source]
                if abs(hij) < 1e-13:
                    continue
                res = _apply_hop(bits, target, source)
                if res is None:
                    continue
                new_bits, sign = res
                new_sp = tuple(sorted(i for i in range(n_sp) if (new_bits >> i) & 1))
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
    c_tensors = np.zeros((len(pairs), 3, 3), dtype=float)
    for i, (name, D) in enumerate(pairs):
        U = np.column_stack((D['up'], D['dn']))
        W4 = np.column_stack([np.kron(U[:, a], U[:, b]) for a in range(2) for b in range(2)])
        H4 = W4.conj().T @ H36 @ W4
        c_tensor = np.array([
            [np.real(np.trace(np.kron(sa, sb) @ H4)) / 4.0 for sb in _PAULI3]
            for sa in _PAULI3
        ], dtype=float)
        # Inversion-symmetric two-site exchange has a reciprocal tensor.
        asym = np.linalg.norm(c_tensor - c_tensor.T)
        scale = max(float(np.linalg.norm(c_tensor)), 1e-12)
        if asym > 1e-7 * scale:
            _scf_log("RMFT-WARN", f"κ[{name}]: antisymmetric exchange part ||c-cᵀ||/||c||={asym/scale:.2e}; the present real-cosine bond kernel retains the symmetric part only.")
        c_tensors[i] = 0.5 * (c_tensor + c_tensor.T)
    return _axis_kappa(pairs, c_tensors, S_axis_full), c_tensors

def _axis_kappa(pairs, c_tensors, S_axis_full):
    """Scalar Weiss κ of each doublet along the physical spin S_axis = s_eff n·σ: κ = 4 nᵀ c n / (4 s_eff²) (Wigner–Eckart);
    NaN where s_eff < _S_EFF_FLOOR (diagnostic only; the Weiss field and the RPA use J̃ = 4c)."""
    kappa_axis = np.full(len(pairs), np.nan)
    for i, (_, D) in enumerate(pairs):
        U = np.column_stack((D['up'], D['dn']))
        S_proj = U.conj().T @ S_axis_full @ U
        s_vec = np.array([0.5 * np.real(np.trace(sig @ S_proj)) for sig in _PAULI3])
        s_eff = float(np.linalg.norm(s_vec))
        if s_eff >= _S_EFF_FLOOR:
            n = s_vec / s_eff
            kappa_axis[i] = 4.0 * float(n @ c_tensors[i] @ n) / max(4.0 * s_eff ** 2, _WIGNER_ECKART_DIV_FLOOR)
    return kappa_axis

def _spin_exchange_matrix(H36: np.ndarray, operators: np.ndarray, gram_inv: np.ndarray) -> np.ndarray:
    H4 = np.asarray(H36).reshape(_N_ORB, _N_ORB, _N_ORB, _N_ORB)
    h = np.einsum('aik,bjl,klij->ab', operators, operators, H4, optimize=True).real
    J = gram_inv @ h @ gram_inv
    return 0.5 * (J + J.T)

def _cross_doublet_kappas(H36, pairs, B1g_t2g):
    """
    Cross-doublet coefficient J_B1g of each doublet pair (Γ, Γ') in `pairs` (the model uses Γ6↔Γ7a, Γ6↔Γ7b, Γ7a↔Γ7b); the model multiplies it by B1g_op(i)·B1g_op(j).
    On the 8 states {|Γ a⟩₁|Γ' b⟩₂} ∪ {|Γ' a⟩₁|Γ b⟩₂} of the 36-state H_eff that product is M⊗M† with M = U† B1g_t2g U' (2×2, no fermionic sign), so
        J_B1g = Re Tr[(M⊗M†)† H_block] / ‖M‖_F⁴ ,   H_block = H36[ΓΓ' ← Γ'Γ].
    Returns 0 below the configured numerical cutoff; this is a regularisation of the ill-conditioned scalar projection, not an exact selection rule when C4 is explicitly broken.
    """
    B_norm2 = float(np.linalg.norm(B1g_t2g, 'fro') ** 2)
    kappas = np.zeros(len(pairs))
    for i, (G, D) in enumerate(pairs):
        U6, U7 = np.column_stack((G['up'], G['dn'])), np.column_stack((D['up'], D['dn']))
        M = U6.conj().T @ B1g_t2g @ U7
        T = np.kron(M, M.conj().T)
        t2 = float(np.real(np.vdot(T, T)))
        if np.linalg.norm(M, 'fro') ** 2 < max(_B1G_BLOCK_MIN_FRAC * B_norm2, _WIGNER_ECKART_DIV_FLOOR) or t2 <= 0.0:
            continue
        Wa = np.column_stack([np.kron(U6[:, a], U7[:, b]) for a in range(2) for b in range(2)])
        Wb = np.column_stack([np.kron(U7[:, a], U6[:, b]) for a in range(2) for b in range(2)])
        kappas[i] = float(np.real(np.vdot(T, Wa.conj().T @ H36 @ Wb))) / t2
    return kappas

def _build_H_AB_block(kx: np.ndarray, ky: np.ndarray, Tx_qp: np.ndarray, Ty_qp: np.ndarray) -> np.ndarray:
    """
    Vectorized, orbital-selective inter-sublattice hopping block of the quasi-particles:
        H_AB(k) = -2·[cos(kx)·R†T_xR + cos(ky)·R†T_yR]      shape (N_k, 6, 6)   (Tx_qp, Ty_qp already carry the renormalisation R)
    """
    cos_kx = np.cos(kx)[:, None, None]
    cos_ky = np.cos(ky)[:, None, None]
    return (-2.0 * (cos_kx * Tx_qp[None, :, :] + cos_ky * Ty_qp[None, :, :])).astype(complex)

def compute_and_log_hessian_diagnostics(results: Dict[str, Optional[dict]], solvers: Dict[str, 'RMFT_Solver']):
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
    _FROZEN = {'SC_Q0': ('Q',), 'normal': ('Delta',), 'N_Q0': ('Q', 'Delta')}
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

        _, F_cluster, _, _, F_can = solver._make_vertex_params(M, Q, Delta_vec, Quad67, mu, vertex_cache=vertex_cache)

        hess = {'F_bdg': float('nan'), 'F_bulk': float('nan'), 'eigenvalues': None, 'lambda_min': float('nan')}
        try:
            _probe_delta = bool(np.linalg.norm(Delta_vec) >= _DELTA_ABS_FLOOR)
            _hk = solver.compute_hessian(M, Q, Delta_vec, Quad67, mu, V_JT_corr, 0.0, vertex_cache=vertex_cache, probe_all_delta=_probe_delta)
            hess = dict(_hk)
            for _key in ('F_bdg', 'F_bulk', 'lambda_min'):
                hess[_key] = float(_hk[_key])
        except Exception as e:
            hess['error'] = str(e)
        return name, {'F_can': F_can, 'hessian_result': hess, 'K_full': res.get('K_full')}

    with ThreadPoolExecutor(max_workers=min(4, len(scenario_present))) as pool:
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
        _scf_log("FULL-RELAX", f" {name:<8s}  K_frozen={_kf['K_frozen_full']:+.4f}  K_full_relaxed={_kf['K_full_relaxed']:+.4f}  K_Eg2,relaxed={_kf.get('K_Eg2_relaxed', float('nan')):+.4f} eV/Å² [{'well-defined' if _kf['well_defined'] else 'NOT a local minimum of F_tot: ' + _kf['reason']}]")
        _lam_relax, _relax_label = (_kf['min_eig_yy'], "reduced (Q_Eg2, M) Hessian, Q frozen") if 'Q' in _FROZEN.get(name, ()) else (_kf['min_eig_full'], "reduced (Q, Q_Eg2, M) Hessian")
        _scf_log("FULL-RELAX", f" {_relax_label}: λ_min = {_lam_relax:+.3e};  mean fields: {_kf.get('coverage', '')};  map residual {_kf.get('map_residual', float('nan')):.1e}"
                               f";  max|δΞ_cluster| = {_kf.get('xi_cluster_shift_max', 0.0):.1e};  ‖∂V/∂Q‖ = {_kf.get('vertex_dVdQ_norm', 0.0):.2e}")
        _gt, _gb, _gc = (np.asarray(_kf.get(k, []), dtype=float) for k in ('grad_total', 'grad_bulk', 'grad_cluster'))
        if _gt.size:
            _scf_log("FULL-RELAX", " ∇_(Q,M) F̃ = " + "  ".join(f"{n}: {t:+.2e} (bulk {b:+.2e}, cluster {c:+.2e})" for n, t, b, c in zip(_kf['grad_names'], _gt, _gb, _gc)))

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
    fs_closed_swap = bool(closed_sw and float(np.max(np.abs(fs_weights - fs_weights[perm_sw]))) <= _ODD_VTX_TOL * max(float(np.max(fs_weights)), 1e-300))
    return fs_closed_swap, tq_ok, bool(closed_sw), bool(closed_inv), bool(closed_mx), bool(closed_my), float(weight_asym), float(fs_boundary_frac)

def _sc_gap_amplitude(res: dict) -> np.ndarray:
    if isinstance(res, dict):
        Delta_vec = res.get('Delta_vec')
        if Delta_vec is not None:
            return np.asarray(Delta_vec, dtype=complex)
    return np.zeros(_N_DELTA, dtype=complex)

def _moment_gauge_projector(J: np.ndarray, rel: float = 1e-12) -> np.ndarray:
    """Projector onto range(J) in the static-moment space.  Only numerically exact null directions of J are gauge coordinates: a small but finite eigenvalue
    represents a weak physical exchange mode and must remain in the Hessian.  The 1e-12 cutoff is intended to remove round-off-level null singular values,
    not to classify every weak interdoublet exchange direction as redundant."""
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

def _fd_grad_hessian(func, x0: np.ndarray, eps: np.ndarray, F0: float = None, need_grad: bool = True) -> Tuple[float, Optional[np.ndarray], np.ndarray]:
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
    n = x0.shape[0]
    if F0 is None:
        F0 = func(x0)
    grad = np.zeros(n, dtype=float) if need_grad else None
    Hess = np.zeros((n, n), dtype=float)

    for i in range(n):
        xp, xm = x0.copy(), x0.copy()
        xp[i] += eps[i]; xm[i] -= eps[i]
        Fp, Fm = func(xp), func(xm)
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
            val = (func(xpp) - func(xpm) - func(xmp) + func(xmm)) / (4.0 * eps[i] * eps[j])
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

def _stationarity_step(H: np.ndarray, g: np.ndarray, floor: float) -> np.ndarray:
    """Predicted step −H⁻¹g with every curvature ≤ floor (flat, negative or within the finite-difference noise) replaced by floor. Unlike _newton_step_psd it does
    not drop those directions: a non-zero gradient along a flat direction gives a large step, i.e. the point is not stationary there."""
    H = 0.5 * (np.asarray(H, dtype=float) + np.asarray(H, dtype=float).T)
    g = np.asarray(g, dtype=float)
    w, V = np.linalg.eigh(H)
    fl = max(float(floor), 1e-300)
    return -V @ ((V.T @ g) / np.where(w > fl, w, fl))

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
    its joint (Q, M, Δ, Ξ) block (relaxed block if Q is frozen) is positive. A complete `k_full` uses the exact HS term and decides alone."""
    if res.get('past_qcp') and (res.get('converged') or res.get('scf_iteration_converged')):
        return False, f"past QCP (det={res.get('det_afm_final', float('nan')):+.4f})"
    if not res.get('converged'):
        return False, "not converged"
    if k_full is not None and 'error' not in k_full and not k_full.get('partial', True):
        # The complete check (all Δ, Ξ by the Thouless test, (Q, M) by the reduced Hessian, exact HS energy) decides; the (M, Q, |Δ|) stencil below uses the
        # regularised E_cond and only the dominant channels, so it is a fallback, not a second vote.
        if k_full.get('well_defined') is not True:
            return False, k_full.get('reason', 'not a local minimum')
        _kf_tol = max(abs(_HESS_NEG_TOL), float((k_full.get('fd_noise') or {}).get('H_yy_fro', 0.0)))
        _lam = float(k_full.get('min_eig_yy' if 'Q' in frozen else 'min_eig_full', np.nan))
        if not _lam >= -_kf_tol:                                    # also a missing or NaN eigenvalue
            return False, f"saddle (reduced {'M' if 'Q' in frozen else '(Q, M)'} Hessian: λ_min = {_lam:+.2e}, FD noise {_kf_tol:.1e})"
        return True, "ok"
    if hess.get('error'):
        return False, "Hessian failed"
    H_x = hess.get('hessian_x')
    if H_x is None:
        return False, "Hessian matrix missing"
    if bad := set(frozen) - set(_HESS_NAMES):
        return False, f"unknown frozen coordinate(s): {sorted(bad)}"
    if hess.get('delta_probe_off') and 'Delta' not in frozen:
        frozen = tuple(frozen) + ('Delta',)          # a branch without a gap is judged as the normal state it is
    free = [i for i, n in enumerate(_HESS_NAMES) if n not in frozen]
    Hf = np.asarray(H_x, dtype=float)[np.ix_(free, free)]
    if not np.all(np.isfinite(Hf)):
        return False, "Hessian not finite in the free subspace"
    Hf = 0.5 * (Hf + Hf.T)
    # A negative eigenvalue counts only beyond the finite-difference noise of the free block (as in compute_full_relaxed_stiffness): a flat direction is not a saddle.
    _noise = hess.get('fd_noise_x')
    _neg_tol = max(abs(_HESS_NEG_TOL), float(np.linalg.norm(np.asarray(_noise)[np.ix_(free, free)])) if (_noise is not None and free) else 0.0)
    if free and np.linalg.eigvalsh(Hf)[0] < -_neg_tol:
        return False, f"saddle ((M, Q, |Δ|) Hessian in free subspace: λ_min = {float(np.linalg.eigvalsh(Hf)[0]):+.2e}, FD noise {_neg_tol:.1e})"
    if 'Delta' not in frozen:
        for key, label in (('min_active_channel_curvature', 'per-channel'), ('full_amp_min_eig', 'mixed amplitude/phase')):
            if hess.get(key) is not None and not float(hess[key]) >= _HESS_NEG_TOL:
                return False, f"saddle ({label}: λ_min = {float(hess[key]):+.2e})"
    tol_x = hess.get('step_tol_x')
    if free and tol_x is not None:
        if hess.get('grad_x') is not None:
            step = _stationarity_step(Hf, np.asarray(hess['grad_x'], dtype=float)[free], _neg_tol)        # a gradient along a flat direction is not filtered out
        elif not frozen and hess.get('newton_step_x') is not None:
            step = np.asarray(hess['newton_step_x'], dtype=float)
        else:
            return False, "Newton-step data missing"
        for st, i in zip(step, free):
            if _HESS_NAMES[i] == 'Delta' and hess.get('delta_probe_off'):
                continue
            if not abs(st) <= float(tol_x[i]):
                return False, f"not stationary ({_HESS_NAMES[i]}: predicted Newton step {st:+.2e} > {float(tol_x[i]):.2e})"
    elif free and frozen:
        return False, "constrained Newton-step data missing"
    if 'Delta' not in frozen and not float(hess.get('full_amp_newton_step_max', 0.0)) <= float(hess.get('full_amp_step_tol', float('inf'))):
        return False, f"not stationary (amplitude block: predicted Newton step {hess['full_amp_newton_step_max']:.2e} > {hess['full_amp_step_tol']:.2e})"
    if k_full is None:
        return (not require_full_relax), ("full-relaxation check missing (stability not established)" if require_full_relax else "ok")
    if 'error' in k_full:
        return False, f"full-relaxation check failed: {k_full['error']}"
    if k_full.get('well_defined') is not True:
        return False, f"full relaxation: {k_full.get('reason', 'not well-defined')}"
    _kf_tol = max(abs(_HESS_NEG_TOL), float((k_full.get('fd_noise') or {}).get('H_yy_fro', 0.0)))
    if 'Q' not in frozen and not float(k_full.get('min_eig_full', np.nan)) >= -_kf_tol:
        return False, f"saddle (joint Q–M–Δ–Ξ block: λ_min = {float(k_full['min_eig_full']):+.2e}, FD noise {_kf_tol:.1e})"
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

def _moriya_damp_matrix(chi: np.ndarray, operator_gram: np.ndarray, Gamma: float, n_spin: Optional[int] = None) -> np.ndarray:
    """Apply a scalar Moriya mass in an orthonormal spin-operator basis.

    `chi` may contain only the spin block or the joint (spin,Q) block.  The
    operator Gram matrix fixes the metric of the 12 spin-transition channels;
    the Q coordinate, when present, is left in its own physical normalization.
    The Woodbury form updates spin–Q cross-correlations and χ_QQ consistently.
    Γ < 0 (above the stability edge of _moriya_sum_rule) enhances the bubble.
    """
    out = 0.5 * (chi + chi.T)
    gram = np.asarray(operator_gram, dtype=float)
    n = gram.shape[0] if n_spin is None else int(n_spin)
    if gram.shape != (n, n) or out.shape[0] not in (n, n + 1) or out.shape[0] != out.shape[1]:
        raise ValueError('Moriya damping received incompatible susceptibility/Gram dimensions')
    if Gamma == 0.0:
        return out

    ge, gv = np.linalg.eigh(0.5 * (gram + gram.T))
    gmax = max(float(np.max(ge, initial=0.0)), 1.0)
    keep = ge > 1e-12 * gmax
    if int(np.sum(keep)) != n:
        raise RuntimeError(f'RPA spin-operator Gram matrix is rank deficient ({int(np.sum(keep))}/{n}); cannot define a basis-independent Moriya damping')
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

def _gram_sqrt(gram: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """(G^{1/2}, G^{-1/2}) of the spin-operator Gram matrix: ⟨Õ⟩ = G^{-1/2}⟨O⟩ are the expectations of an orthonormal operator set."""
    ge, gv = np.linalg.eigh(0.5 * (gram + gram.T))
    return (gv * np.sqrt(ge)) @ gv.T, (gv / np.sqrt(ge)) @ gv.T


def _moriya_K(chi0: np.ndarray, J: np.ndarray, gram: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """(K, K0) of the 12 spin channels in the unit operator metric: K = χ̃0⁻¹ − J̃ the fixed-moment (Legendre) quadratic form, K0 = χ̃0⁻¹ that of the bare bubble;
    the Moriya mass is the scalar K → K + Γ, K0 → K0 + Γ (_moriya_damp_matrix). Bubble eigenvalues below 1e-12 of the largest are channels without response."""
    g_sqrt, g_isqrt = _gram_sqrt(gram)
    w, U = np.linalg.eigh(g_isqrt @ (0.5 * (chi0 + chi0.T)) @ g_isqrt)
    K0 = (U / np.maximum(w, 1e-12 * w.max())) @ U.T
    K = K0 - g_sqrt @ (0.5 * (J + J.T)) @ g_sqrt
    return 0.5 * (K + K.T), 0.5 * (K0 + K0.T)

def _moriya_sum_rule(K_q: List[Tuple[np.ndarray, np.ndarray]], weights: np.ndarray, target: float) -> Tuple[float, float]:
    """Moriya mass Γ of the spin channels from the local static sum rule Σ_q w_q Tr[(K(q) + Γ)⁻¹] = target (K_q from _moriya_K, weights w_q summing to 1).
    The left side falls monotonically from +∞ at the stability edge Γ_edge = −min_q λ_min(K(q), K0(q)) to 0, so the root is unique; Γ < 0 where the RPA is
    locally weaker than the target. Returns (Γ, Γ_edge)."""
    eye = np.eye(K_q[0][0].shape[0])
    edge = -min(min(float(np.linalg.eigvalsh(K_rpa)[0]), float(np.linalg.eigvalsh(K_bare)[0])) for K_rpa, K_bare in K_q)
    residual = lambda mass: float(sum(w_q * np.trace(np.linalg.inv(K_rpa + mass * eye)) for w_q, (K_rpa, _) in zip(weights, K_q))) - target
    hi = max(1.0, 2.0 * abs(edge))
    while residual(hi) > 0.0:
        hi *= 2.0
    return float(brentq(residual, edge + 1e-12 * max(1.0, abs(edge)), hi, xtol=1e-14, rtol=1e-12)), edge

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

def _sector_basis_transforms(D: np.ndarray, V_JT_corr: float, vertex_cache: Optional[dict]) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    FS-weighted eigenbasis and a stable repulsive-mode floor of the gap coordinates (all orbital pair blocks jointly).

    Pairing modes are grouped by their (p,mx,my) pair character; every sector is diagonalised on its own (V, S are block-diagonal in the sectors).
    The p=+1 sectors provide the p-even reference scale; triplet p=-1 modes use the
    same Q-independent floor rather than acquiring enormous stiffness when
    their channel support is weak.
    """
    if vertex_cache is None:
        V = float(V_JT_corr) * np.eye(_N_DELTA)
        S = np.eye(_N_DELTA)
        sector_of_channel = np.zeros(_N_DELTA, dtype=int)
    else:
        V = np.asarray(vertex_cache['V_irrep'], dtype=complex)
        S = np.asarray(vertex_cache['S_irrep'], dtype=complex)
        sector_map = vertex_cache.get('channel_sector')
        if sector_map is not None:
            sector_of_channel = np.asarray(sector_map, dtype=int).copy()
        else:
            sector_of_channel = np.zeros(len(V), dtype=int)

    # A missing sector label is kept in its own fallback block.
    if np.any(sector_of_channel < 0):
        sector_of_channel[sector_of_channel < 0] = len(_PAIR_SECTORS)
    mean_diag = max(float(np.mean(np.diag(S).real)), 1e-300)
    blocks = [np.flatnonzero(sector_of_channel == block) for block in np.unique(sector_of_channel)]
    s_eig = [np.linalg.eigh(0.5 * (S[np.ix_(idx, idx)] + S[np.ix_(idx, idx)].conj().T) / mean_diag) for idx in blocks]
    s_top = max(float(s[-1]) for s, _ in s_eig)
    D = np.asarray(D, dtype=complex)
    a, c2, block_of_mode = np.empty(len(V)), np.empty(len(V)), np.empty(len(V), dtype=int)
    for idx, (s, Us) in zip(blocks, s_eig):
        T = (Us * np.sqrt(np.maximum(s, _GRAM_RCOND * max(s_top, 1e-300)))) @ Us.conj().T
        A = T @ V[np.ix_(idx, idx)] @ T
        a[idx], U = np.linalg.eigh(0.5 * (A + A.conj().T))
        c2[idx] = np.abs(U.conj().T @ (T @ D[idx])) ** 2
        block_of_mode[idx] = sector_of_channel[idx]
    amax_of_block = {
        int(block): float(np.max(np.abs(a[block_of_mode == block])))
        for block in np.unique(block_of_mode)
    }
    a_all = max(float(np.max(np.abs(a))), _MATH_EPS)
    even_amax = [amax_of_block[i] for i, key in enumerate(_PAIR_SECTORS) if key[0] > 0 and i in amax_of_block]
    A_even = max(even_amax) if even_amax else a_all
    A0 = a_all

    floor_per_mode = np.empty(len(V), dtype=float)
    for block, block_amax in amax_of_block.items():
        floor_per_mode[block_of_mode == block] = max(
            _V_REPULSIVE_FLOOR_FRAC * max(block_amax, A_even, _FLOOR_REF_MIN_REL * A0),
            _MATH_EPS)
    return a, c2, floor_per_mode

def _sector_stiff_fraction(D: np.ndarray, V_JT_corr: float, vertex_cache: Optional[dict]) -> Tuple[float, float]:
    """
    (weight of D on the non-attractive modes a <= floor, total weight of D) in the FS-weighted eigenbasis.
    The ratio is the fraction of |D|^2 that the repulsive/near-zero penalty 1/max(|a|, floor) of _sector_condensation_energy charges — 
    the part of the gap the vertex cannot support and the SCF  should not populate.
    """
    a, c2, floor = _sector_basis_transforms(D, V_JT_corr, vertex_cache)
    return float(np.sum(c2[a <= floor])), float(np.sum(c2))

def _sector_condensation_energy(D: np.ndarray, V_JT_corr: float, vertex_cache: Optional[dict]) -> float:
    """
    Condensation-energy density Re[D^dag V^{-1} D] in the FS-weighted metric:
        E_cond = sum_m c2_m * stiff_m,   c2_m = |U^T T D|_m^2,   A = T V T = U diag(a) U^T.

    Per-mode stiffness (strictly positive => E_cond >= 0):
        attractive (a > floor):             1/a
        repulsive / near-zero (a <= floor): 1/max(|a|, floor)

    The attractive branch is the exact D^dag V^{-1} D, so the gap-equation fixed point is stationary along it.
    The repulsive stiffness only damps D in modes the vertex does not support
    """
    a, c2, floor = _sector_basis_transforms(D, V_JT_corr, vertex_cache)
    stiff = 1.0 / np.where(a > floor, a, np.maximum(np.abs(a), floor))
    return float(np.sum(c2 * stiff))

def _condensation_energy(Delta_vec: np.ndarray, V_JT_corr: float, vertex_cache: Optional[dict]) -> float:
    """Hubbard–Stratonovich energy _PAIR_FIELD_HF·E_cond in the fixed orbital pair basis (all orbital pair blocks jointly)."""
    if not np.any(Delta_vec):
        return 0.0
    return _PAIR_FIELD_HF * _sector_condensation_energy(np.asarray(Delta_vec, dtype=complex).reshape(-1), V_JT_corr, vertex_cache)

def _econd_consistency(Delta_vec: np.ndarray, V_JT_corr: float, vertex_cache: Optional[dict]) -> Dict[str, float]:
    """
    How much does the positive damping of the repulsive modes change E_cond and its gradient at the given Δ?
        w_rep          : weight of Δ on the non-attractive modes (FS-weighted), relative to its total weight
        grad_ratio     : ‖spurious gradient along the repulsive modes‖ / ‖physical gradient along the attractive modes‖  (2√c2_m·(1/|a_m| − 1/a_m) vs 2√c2_m/a_m)
    The regularised E_cond sets no force: the gap map is exact (_repulsive_preconditioner keeps its fixed points), at a fixed vertex cache E_cond does not depend on
    Q, and the Q force takes the vertex derivative from the signed E_HS (QProfile); at the gap-equation fixed point it is dF_var/dQ for any w_rep. w_rep only
    measures how far the regularised energy is from the variational one (F_reg − F_var, reported).
    """
    out = {'E_reg': 0.0, 'E_exact': 0.0, 'w_rep': 0.0, 'grad_ratio': 0.0}
    D = np.asarray(Delta_vec, dtype=complex).reshape(-1)
    out['E_reg'] = _PAIR_FIELD_HF * _sector_condensation_energy(D, V_JT_corr, vertex_cache)

    a, c2, floor = _sector_basis_transforms(D, V_JT_corr, vertex_cache)
    rep = a <= floor
    live = np.abs(a) > floor
    stiff = np.where(live, 1.0 / np.where(live, a, 1.0), 1.0 / floor)
    # Exact HS term Re[D† V⁻¹ D] in the FS-weighted eigenbasis: 1/a for every mode with |a| > floor (repulsive ones included), 1/floor for null modes.
    # Its stationary points solve D = V·F(D), but it is a saddle along repulsive modes, so the SCF Newton steps do not use it.
    out['E_exact'] = _PAIR_FIELD_HF * float(np.sum(c2 * stiff))

    w_rep = float(np.sum(c2[rep]))
    w_tot = float(np.sum(c2))
    g2_sp = float(np.sum(c2[rep & live] * (1.0 / np.abs(a[rep & live]) - 1.0 / a[rep & live]) ** 2))
    g2_ph = float(np.sum(c2[~rep] / a[~rep] ** 2))

    out['w_rep'] = w_rep / max(w_tot, 1e-300)
    out['grad_ratio'] = float(np.sqrt(g2_sp / max(g2_ph, 1e-300)))
    return out

def _q_active_weight(Delta_vec: np.ndarray) -> float:
    """L1 fraction of the gap in nearest-neighbour channels, summed over pair blocks."""
    q_active = np.asarray([_is_nn_bond(name) for name in _IRREP_NAMES], dtype=bool)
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
    """Full-BZ Cooper Gram of the complete fixed-orbital gap basis (all orbital pair blocks jointly, _N_DELTA × _N_DELTA), including complete multiplets:
        N_ij = Σ_k w_k Σ_pq L_pq(k)/8 Σ_ab conj(C_i) C_j,   C_i = φ_h(k) [U_p(k)† T_i U_q*(−k)]_ab.
    A harmonic enters only through its template (harmonics of equal template share one core), so the band sum runs on the cores,
    M_k = Σ_pq w_k L_pq/8 core† core, and the harmonics follow: N_ij = Σ_k conj(φ_h) φ_h' M_k[core_i, core_j]."""
    n_flat, n_orb = _N_GAP_BRANCHES * _N_PAIR_COMPONENTS, 2 * _N_ORB
    flat = np.asarray(templates).reshape(n_flat, _N_IRREP, n_orb, n_orb)
    _, core_first, core_of = np.unique(flat.transpose(1, 0, 2, 3).reshape(_N_IRREP, -1), axis=0, return_index=True, return_inverse=True)
    core_rows = [np.flatnonzero(core_of.ravel() == c) for c in range(len(core_first))]
    core = flat[:, core_first].reshape(-1, n_orb, n_orb)
    acc = np.zeros((n_flat, n_flat, _N_IRREP, _N_IRREP), dtype=complex)

    def add(M: np.ndarray, phi: np.ndarray) -> None:
        M = M.reshape(len(M), n_flat, len(core_rows), n_flat, len(core_rows))
        for ca, rows_a in enumerate(core_rows):
            for cb, rows_b in enumerate(core_rows):
                P = (phi[:, rows_a, None].conj() * phi[:, None, rows_b]).reshape(len(phi), -1)
                acc[:, :, rows_a[:, None], rows_b[None, :]] += (M[:, :, ca, :, cb].reshape(len(M), -1).T @ P).reshape(n_flat, n_flat, len(rows_a), len(rows_b))

    # (1) Rows without any unresolved multiplet: every group is a single Kramers doublet, core_k = U_p(k)^dag T U_q*(-k); vectorised in batches of rows.
    flagged = np.any(degenerate_link_k | degenerate_link_minus_k, axis=1)
    iso_rows = np.flatnonzero(~flagged & (k_weights > 0.0))
    for lo in range(0, iso_rows.size, 256):
        rows = iso_rows[lo:lo + 256]
        M = np.zeros((len(rows), len(core), len(core)), dtype=complex)
        for p in range(_N_BAND_GAP):
            Tu = np.einsum('kpa,cpq->kcaq', frame_k[rows, :, p, :].conj(), core, optimize=True)
            for q in range(_N_BAND_GAP):
                weight = np.maximum(k_weights[rows] * _cooper_pair_susceptibility(xi_k[rows, p], xi_minus[rows, q], kT) / 8.0, 0.0)
                C = np.einsum('kcaq,kqb->kcab', Tu, frame_m[rows, :, q, :].conj(), optimize=True).reshape(len(rows), len(core), -1)
                M += (C.conj() * weight[:, None, None]) @ C.transpose(0, 2, 1)
        add(M, Phi_irrep_k[rows])

    # (2) Rows with unresolved multiplets: complete 2g-dimensional projectors at k and -k, energies averaged inside a group (< _BAND_DEGENERACY_TOL).
    flag_rows = np.flatnonzero(flagged & (k_weights > 0.0))
    if flag_rows.size:
        groups_k = _degenerate_band_groups(degenerate_link_k[flag_rows])
        groups_m = _degenerate_band_groups(degenerate_link_minus_k[flag_rows])
        M = np.zeros((len(flag_rows), len(core), len(core)), dtype=complex)
        for local, k in enumerate(flag_rows):
            for Gp in groups_k[local]:
                ids_p = np.asarray(Gp, dtype=int)
                Up = frame_k[k][:, ids_p, :].reshape(n_orb, -1)
                ep = float(np.mean(xi_k[k, ids_p]))
                for Gq in groups_m[local]:
                    ids_q = np.asarray(Gq, dtype=int)
                    Vq = frame_m[k][:, ids_q, :].reshape(n_orb, -1)
                    eq = float(np.mean(xi_minus[k, ids_q]))
                    bubble = float(_cooper_pair_susceptibility(np.asarray([ep]), np.asarray([eq]), kT)[0])
                    if bubble <= 0.0:
                        continue
                    C = _project_cooper_templates(Up, core, Vq).reshape(len(core), -1)
                    M[local] += float(k_weights[k]) * bubble / 8.0 * (C.conj() @ C.T)
        add(M, Phi_irrep_k[flag_rows])
    R = acc.transpose(0, 2, 1, 3).reshape(_N_DELTA, _N_DELTA)
    defect = float(np.linalg.norm(R - R.conj().T) / max(np.linalg.norm(R), 1e-30))
    return 0.5 * (R + R.conj().T), defect

def _full_bz_pair_cooper_gram(frame_k: np.ndarray, frame_m: np.ndarray, xi_k: np.ndarray, xi_minus: np.ndarray, degenerate_link_k: np.ndarray, degenerate_link_minus_k: np.ndarray, templates: np.ndarray, Phi_irrep_k: np.ndarray, k_weights: np.ndarray, kT: float) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Full-BZ Cooper metric on the common fixed-orbital gap basis, all orbital pair blocks jointly (_N_DELTA × _N_DELTA).

    Every ordered pair of complete signed-energy multiplet subspaces at k and -k enters;
    no isolated rank-2 seed, gauge choice or unresolved-pair weight is discarded.
    """
    N_full, defect = _fixed_orbital_cooper_gram(frame_k, frame_m, xi_k, xi_minus, degenerate_link_k, degenerate_link_minus_k, templates, Phi_irrep_k, k_weights, float(kT))
    if defect > 2e-6:
        raise RuntimeError(f'Fixed-orbital full-BZ Cooper Gram is not Hermitian: relative defect={defect:.3e}')
    ev = []
    for idx in _coupled_blocks(N_full):
        sub = np.ix_(idx, idx)
        w, U = np.linalg.eigh(N_full[sub])
        if float(w[0]) < -1e-9 * max(float(w[-1]), 1e-300):
            raise RuntimeError(f'fixed-orbital Cooper metric is not PSD (lambda_min/lambda_max={w[0]/w[-1]:.3e})')
        if np.any(w < 0.0):
            N_full[sub] = (U * np.maximum(w, 0.0)) @ U.conj().T
        ev.append(np.maximum(w, 0.0))
    N_full = 0.5 * (N_full + N_full.conj().T)
    ev = np.sort(np.concatenate(ev))
    scale = max(float(ev[-1]), 1e-300)
    keep = ev > _GRAM_RCOND * scale
    return N_full, {'rank': int(np.sum(keep)), 'cond': float(ev[-1] / ev[keep][0]) if np.any(keep) else float('inf'),
                    'trace': float(np.trace(N_full).real), 'minimum_eigenvalue': float(ev[0]),
                    'max_response_hermiticity_defect': float(defect), 'max_metric_imaginary_ratio': float(np.max(np.abs(N_full.imag), initial=0.0)) / max(float(np.max(np.abs(N_full.real), initial=0.0)), 1e-300),
                    'degenerate_pair_rows': int(np.sum(np.any(degenerate_link_k | degenerate_link_minus_k, axis=1))),
                    'degenerate_cooper_weight_fraction': 0.0, 'multiplet_support_measure_zero': True}

def _basis(d):
    """Columns [up, dn] of a Kramers doublet as a 6×2 matrix."""
    return np.column_stack((d['up'], d['dn']))

def _get_G6_G7a_G7b(evals_soc, evecs_soc, LS_op, B1g_t2g, Jz_t2g):
    """The three Kramers doublets of the SOC + CF levels, |dn⟩ = Θ|up⟩ in each. Inside an exactly degenerate quartet (Δ_tetra = 0: j = 3/2) the eigensolver's
    basis is arbitrary and need not split into Kramers pairs of one irrep; there the states are the eigenstates of the projected J_z, ordered by |m_j|, so the
    two doublets are the double-group irreps (m_j = ±1/2 and ±3/2). Γ7a is the doublet with the larger B1g matrix element to Γ6.

    NAMING: these are model labels built on the effective (l=1) J_z, not the D4h (Koster) irreps of the d states. d_xy ⊗ spin is Γ7 in D4h, so the doublet called
    'Γ6' here (it contains d_xy) is D4h Γ7, 'Γ7a' (pure xz/yz) is D4h Γ6 and 'Γ7b' is D4h Γ7. The selection rules used (B1g only between different irreps) are unaffected."""
    evecs_soc = np.array(evecs_soc, dtype=complex)
    for lo in (0, 2):
        if abs(evals_soc[lo + 3] - evals_soc[lo]) < 1e-9 * max(float(np.max(np.abs(evals_soc))), 1e-12):
            U4 = evecs_soc[:, lo:lo + 4]
            m, W = np.linalg.eigh(U4.conj().T @ Jz_t2g @ U4)
            evecs_soc[:, lo:lo + 4] = U4 @ W[:, np.lexsort((m, np.round(np.abs(m), 6)))]
            break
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

def _coupled_blocks(*matrices: np.ndarray) -> List[np.ndarray]:
    """Index sets of the connected components of the coupling pattern |X_ij| > _PAIR_BLOCK_TOL·max|X| of the given square matrices: their common exact block
    structure (the pair-symmetry sectors and the isolated Pauli-null coordinates), so that a dense _N_DELTA × _N_DELTA decomposition runs block by block."""
    from scipy.sparse.csgraph import connected_components
    link = sum(np.abs(m) > _PAIR_BLOCK_TOL * max(float(np.max(np.abs(m))), 1e-300) for m in matrices)
    n_block, label = connected_components(link, directed=False)
    return [np.flatnonzero(label == b) for b in range(n_block)]

def _repulsive_preconditioner(vertex: np.ndarray, cooper: np.ndarray) -> Tuple[np.ndarray, np.ndarray, Tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """(preconditioner, spectrum, leading modes) of the linearised gap map J = V N (N: the full-zone Cooper metric; all orbital pair blocks jointly).

    The gap update Δ → Δ + P (V F(Δ) − Δ) solves the non-attractive modes (λ ≤ 0) by the frozen linear response: P = 1 + N^(−½) U_r diag(λ_r/(1 − λ_r)) U_r† N^(½),
    U, λ the eigenpairs of N^(½) V N^(½) (similar to J). Along these modes the update has the Jacobian 0 instead of λ; a mixed fixed-point step diverges there
    once α(1 − λ) > 2, and the on-site I_pp modes reach λ ≈ −50. Attractive modes, λ_map and every fixed point are unchanged. spectrum: the ascending λ.
    leading modes: (Ψ, Φ, λ) of the _GAP_MODES_KEPT largest positive λ, descending; JΨ = Ψ diag λ and Φ†J = diag λ Φ† (ψ = N^(−½)u, φ = N^(½)u), each ψ scaled to
    max|ψ| = 1 with that component real, Φ†Ψ = 1: ΨΦ† is the spectral projector of J on these modes and commutes with P. Evaluated block by block (_coupled_blocks of V and N)."""
    precond, spectrum, lead = np.zeros((len(vertex), len(vertex)), dtype=complex), [], []
    for idx in _coupled_blocks(vertex, cooper):
        sub = np.ix_(idx, idx)
        ne, nu = np.linalg.eigh(0.5 * (cooper[sub] + cooper[sub].conj().T))
        keep = ne > _GRAM_RCOND * max(float(ne[-1]), 1e-300)
        n_sqrt = (nu[:, keep] * np.sqrt(ne[keep])) @ nu[:, keep].conj().T
        n_isqrt = (nu[:, keep] / np.sqrt(ne[keep])) @ nu[:, keep].conj().T
        lam, modes = np.linalg.eigh(n_sqrt @ (0.5 * (vertex[sub] + vertex[sub].conj().T)) @ n_sqrt)
        rep = lam <= 0.0
        precond[sub] = np.eye(len(idx), dtype=complex) + n_isqrt @ (modes[:, rep] * (lam[rep] / (1.0 - lam[rep]))) @ modes[:, rep].conj().T @ n_sqrt
        spectrum.append(lam)
        lead += [(float(lam[j]), idx, n_isqrt @ modes[:, j], n_sqrt @ modes[:, j]) for j in range(len(lam) - 1, max(len(lam) - 1 - _GAP_MODES_KEPT, -1), -1) if lam[j] > 0.0]
    lead = sorted(lead, key=lambda m: -m[0])[:_GAP_MODES_KEPT]
    Psi, Phi = np.zeros((len(vertex), len(lead)), dtype=complex), np.zeros((len(vertex), len(lead)), dtype=complex)
    for i, (_, idx, right, left) in enumerate(lead):
        scale = right[int(np.argmax(np.abs(right)))]
        Psi[idx, i], Phi[idx, i] = right / scale, left * np.conj(scale)
    return precond, np.sort(np.concatenate(spectrum)), (Psi, Phi, np.array([m[0] for m in lead]))


@dataclass
class ModelParams:
    t_pd:             float      # eV    pd hybridisation integral
    t_prime_ratio:    float      # —     2nd-neighbor (diagonal, (1,1)-type) hopping ratio
    t_dprime_ratio:   float      # —     3rd-neighbor (axial, (2,0)-type) hopping ratio
    U_dd:             float      # eV    d-shell Kanamori U of the explicit d-p-d two-hole cluster (ligand holes explicit, with U_pp and J_H)
    U_risb:           float      # eV    Kanamori U of the d-only RISB model: the screened (e.g. cRPA) d-shell interaction, an input, not a function of U_dd
    J_H_risb:         float      # eV    Hund's J of the d-only RISB lattice model (same origin as U_risb)
    lambda_soc:       float      # eV    atomic SOC λ t2g shell; determines Γ₆–Γ₇ splitting
    Delta_tetra:      float      # eV    tetragonal CF Δ_tet·Lz² (negative = z-compression); tunes the Γ₆–Γ₇ gap independently of λ
    g_JT:             float      # eV/Å  JT coupling, B1g channel (Q·(Lx²−Ly²))
    K_lattice:        float      # eV/Å² bare B1g spring constant (no exchange)
    g_Eg2:            float      # eV/Å  JT coupling, Eg,2 channel (Q_Eg2·(LyLz+LzLy)); local, no t(Q) term unlike B1g
    K_lattice_Eg2:    float      # eV/Å² bare lattice spring constant, Eg,2 channel (independent stiffness from K_lattice)
    Delta_B1g_static: float      # eV    static B1g (x²-y²) crystal-field splitting, Δ_ip·(Lx²-Ly²); splits Γ₇→Γ₇a+Γ₇b.
    hybrid_scale:     float      #       ligand covalency: scales t_pd² in the d content β of the Wannier orbital (wave_function_weight)
    Upp_ratio_bare:   float      #       bare U_pp/U_dd (0.2–2.0 for 3d–5d metals, by the extent of the ligand orbital)
    J_H_ratio:        float      #       Kanamori Hund's coupling for the virtual d^2 superexchange intermediate state
    Delta_CT:         float      # eV    charge-transfer gap (ZSA scale); sets scale for CT-insulator crossover
    M_eff:            float      # amu   reduced mass of the B1g normal mode (ligand dominated: the metal sits near a symmetry node)
    kT:               float      # eV    temperature
    tol:              float
    target_doping:    float
    V_ddpi:           float = 0.0   # eV    signed direct d–d π hopping of a straight NN bond (xz, xy on x; yz, xy on y); its sign against −V_pdπ²/Δ_CT sets the interference; 0 = ligand-only. Enters the d–p–d cluster, the d-only twin and the BdG hopping alike
    rho_dddelta_over_pi: float = -0.25  # —  V_ddδ/V_ddπ; −1/4 from Harrison's −6:4:−1, a starting estimate (no effect while V_ddpi = 0)

    def __post_init__(self):
        self._build_model()
        self._set_renorm(Renormalisation(self))

    def _build_model(self) -> None:
        """Single-ion levels and operators, exchange tensors κ(Q), hopping and k grids: everything except the quasi-particle renormalisation."""
        # ── 1. SOC + CF Hamiltonian and t2g operators ──────────────────────────
        H_soc_cf, Lx_t2g, Ly_t2g, Lz_t2g, LS_op = _t2g_soc_cf_operators(self.lambda_soc, self.Delta_tetra, self.Delta_B1g_static)
        evals_soc, evecs_soc = np.linalg.eigh(H_soc_cf)

        B1g_t2g  = Lx_t2g @ Lx_t2g - Ly_t2g @ Ly_t2g
        Eg2_t2g  = Ly_t2g @ Lz_t2g + Lz_t2g @ Ly_t2g
        mu_z_t2g = Lz_t2g + 2.0 * _S_FULL['z']

        # ── 2. Orbital vectors and their projectors in the spin⊗orbital basis ──
        P_orb = {name: np.kron(np.outer(u, u.conj()), _I2) for name, u in _ORBITAL_VECTORS.items()}

        # ── 3. Kramers doublets: identify, order, warn ─────────────────────────
        G6, G7a, G7b = _get_G6_G7a_G7b(evals_soc, evecs_soc, LS_op, B1g_t2g, Lz_t2g + _S_FULL['z'])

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
        # _N_MOM static moments along M_axis: the three intradoublet ones and the interdoublet S^{M_axis} (the RPA softens in a direction mixing it with
        # τ^{M_axis}(Γ6)); their exchange matrix is the 12-channel RPA tensor projected on them (exchange_weiss_tensor); the transverse interdoublet
        # components stay dynamic RPA/cluster channels.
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
        # Static order-parameter operators O_d per spin axis (d = Γ6, Γ7a, Γ7b: the S_axis block of that doublet; d = _I_M_INT: the interdoublet S^axis); M_ops is the Néel-axis set.
        # ⟨O_d⟩_stag = M_d and the Weiss field is Σ_d h_d O_d with h = J_weiss·M — the single definition shared by the Hamiltonian, the Nambu vertices and the exchange projection.
        self._M_ops_axes = {}
        for _ax in _SPIN_AXES:
            _m = np.zeros((_N_MOM, _N_ORB, _N_ORB), dtype=complex)
            for _c, _idx in enumerate(_CHANNEL_ORB_IDX):
                _m[_c][np.ix_(_idx, _idx)] = self.S_ops[_ax][np.ix_(_idx, _idx)]
            _m[_I_M_INT] = self.S_ops_inter[_ax]
            self._M_ops_axes[_ax] = _m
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

        self.Delta_CF = float(evals_ord[2] - evals_ord[0])   # Γ7a − Γ6 gap (JT-active), bare single-ion value (the QP value is renorm.Delta_CF)
        self.g7split  = float(evals_ord[4] - evals_ord[2])   # Γ7b − Γ7a splitting, bare single-ion value (the QP value is renorm.g7split)
        self.h_loc_bare = (U_ord.conj().T @ H_soc_cf @ U_ord)  # SOC + CF levels in the ordered Γ basis (diagonal)

        # Local symmetry group acting on the Γ basis by conjugation: C4 = exp(−iπJz/2) and the mirror mx (D4), or only C2 and mx when a static B1g field breaks C4; plus time reversal
        # Θ = Y·K with Y = ⊕(iσ_y) in the T-adapted gauge |↓⟩ = Θ|↑⟩. Used to project the RISB R and λ on the invariant subspace.
        _jw, _jv = np.linalg.eigh(Lz_t2g + _S_FULL['z'])
        _C4 = U_ord.conj().T @ ((_jv * np.exp(-0.5j * np.pi * _jw)) @ _jv.conj().T) @ U_ord
        _, _P3, _n_mx = _MIRRORS['mx']
        _MX = U_ord.conj().T @ np.kron(_U_ORB @ _P3 @ _U_ORB.conj().T, -1j * np.tensordot(np.asarray(_n_mx), _PAULI4[1:], axes=1)) @ U_ord
        _rot = range(4) if abs(self.Delta_B1g_static) < 1e-12 else (0, 2)
        self.local_sym_ops = np.array([np.linalg.matrix_power(_C4, k) @ m for k in _rot for m in (np.eye(_N_ORB), _MX)])
        self.kramers_Y = np.kron(np.eye(3), np.array([[0.0, -1.0], [1.0, 0.0]]))
        for _g in self.local_sym_ops:
            if np.abs(_g @ self.h_loc_bare @ _g.conj().T - self.h_loc_bare).max() > 1e-10:
                raise RuntimeError("local symmetry operation does not commute with the SOC+CF levels")
        if np.abs(self.kramers_Y @ self.h_loc_bare.conj() @ self.kramers_Y.T - self.h_loc_bare).max() > 1e-10:
            raise RuntimeError("Kramers matrix Y does not leave the SOC+CF levels invariant")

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
        self.t_prime  = self.t_prime_ratio  * self.t0      # t'/t, t''/t are relative to the ligand-mediated NN hopping t0 = t_pd²/Δ_CT, not to a direct-dd-modified NN hopping
        self.t_dprime = self.t_dprime_ratio * self.t0
        # FS k-points used in the vertex q-loop; resolves the d-wave node and B1g anti-nodal hot spots.
        self.thermal_fs_nat_size = _FS_NAT_MAX


        # Ligand coordination + weak-hybridisation limit for U_pp.
        z_O  = _Z / 2.0
        self.U_pp = (self.Upp_ratio_bare * self.U_dd) / (
            1.0 + z_O * self.t_pd ** 2 / (self.Delta_CT * (self.Delta_CT + self.U_dd)))
        self.J_H  = self.J_H_ratio * self.U_dd

        # ── 7. Orbital structure of the NN hopping: Slater–Koster, straight 180° TM–O–TM bond ────
        # x-bond: only xz (via p_z) and xy (via p_y) have O π paths, yz none; the y-bond is the C4 image (xz ↔ yz); V_pdσ drops out of the straight t2g bond.
        # T = −E(r1)ᵀ E(r2), r1 = (1, 0, 0) = −r2, order (xz, yz, xy), normalised to t0 = V_pdπ²/Δ_CT: x-bond weights (1, 0, 1).
        self.hop_w_par = 1.0
        weights = np.diag(-(_sk_pd_t2g(1.0, 0.0, 0.0, _SK_PDS_OVER_PDP, 1.0).T @ _sk_pd_t2g(-1.0, 0.0, 0.0, _SK_PDS_OVER_PDP, 1.0)))
        self.hop_w_diag = weights[2] / weights[0]

        # ── 8. 2-hole cluster ED per bond direction, κ(Q) on a Q grid ────
        # (i) the d–p–d cluster of the exchange (t_pd, T_dd, U_dd, J_H, U_pp); (ii) its d-only twin with the lattice's own NN hopping T_x(Q) as a direct term
        # and the lattice interaction (U_RISB, J_H_RISB). Its Mott–Hubbard superexchange is already in the RISB vertex I and is subtracted from every spin
        # channel; the B1g cross terms keep the full cluster value (the RISB has no inter-site B1g vertex).
        _common = dict(H_soc_cf=H_soc_cf, pairs=[('G6', G6), ('G7a', G7a), ('G7b', G7b)], G6=G6, B1g=B1g_t2g, V36={}, iso_log=[])
        self._clu = dict(_common, t_pd=self.t_pd, t_dir=0.0, U=self.U_dd, J_H=self.J_H, W=_kanamori_pairs(self.U_dd, self.J_H))
        # The twin is taken at the RISB (U, J_H) because it removes what I carries: J + I then keeps the d–p–d exchange of the cluster as its perturbative content
        # whatever the screening of the RISB interaction. J itself keeps the charge-transfer part of the cluster plus the screening term J_dd(U_dd, J_H) − J_dd(U_RISB, J_H_RISB).
        self._clu_dd = dict(_common, iso_log=[], t_pd=0.0, t_dir=self.t0, U=self.U_risb, J_H=self.J_H_risb, W=_kanamori_pairs(self.U_risb, self.J_H_risb))
        _Qg = np.linspace(-_KAPPA_Q_GRID_MAX, _KAPPA_Q_GRID_MAX, _KAPPA_Q_GRID_N)
        _parts = [self._cluster_kappa_parts(q, self._clu) for q in _Qg]
        _parts_dd = [self._cluster_kappa_parts(q, self._clu_dd) for q in _Qg]
        _mh = self._cluster_kappa_parts(0.0, dict(self._clu_dd, iso_log=[], U=self.U_dd, J_H=self.J_H, W=_kanamori_pairs(self.U_dd, self.J_H)))[0]['z']
        _bond_mean = lambda k: 1e3 * 0.5 * (np.asarray(k[:3]) + np.asarray(k[3:6]))
        _dpd0, _mh0, _dd0 = _bond_mean(_parts[len(_Qg) // 2][0]['z']), _bond_mean(_mh), _bond_mean(_parts_dd[len(_Qg) // 2][0]['z'])
        _fmt3 = lambda v: np.array2string(v, precision=2)
        _scf_log("DERIVED", f"exchange split at Q = 0, z axis (κ per doublet Γ6, Γ7a, Γ7b, mean of the x and y bonds, meV): d–p–d cluster {_fmt3(_dpd0)} = d-only Mott–Hubbard part at "
                 f"(U_dd, J_H) = ({self.U_dd:.3f}, {self.J_H:.3f}) eV {_fmt3(_mh0)} + charge-transfer part {_fmt3(_dpd0 - _mh0)}; removed: the d-only part at (U_RISB, J_H_RISB) = "
                 f"({self.U_risb:.3f}, {self.J_H_risb:.3f}) eV {_fmt3(_dd0)}, which I carries → J keeps the charge-transfer part + the screening term {_fmt3(_mh0 - _dd0)}")
        _cross = np.zeros(len(_parts[0][1]), dtype=bool)
        _cross[54:60] = True                                  # B1g cross terms (κ slots 60:66)
        _Ks = {ax: np.array([pt[0][ax] - pd[0][ax] for pt, pd in zip(_parts, _parts_dd)]) for ax in _SPIN_AXES}
        self._kappa_axis_reliable = {ax: np.all(np.isfinite(_Ks[ax]), axis=0) for ax in _SPIN_AXES}   # scalar κ_axis (x, y bonds) defined (s_eff ≥ _S_EFF_FLOOR) on the whole grid
        self._kappa_axis_spline = {ax: _cubic_spline(_Qg, np.nan_to_num(_Ks[ax])) for ax in _SPIN_AXES}
        self._kappa_spline = _cubic_spline(_Qg, np.nan_to_num(np.array([np.concatenate((np.zeros(6), np.where(_cross, pt[1], pt[1] - pd[1]))) for pt, pd in zip(_parts, _parts_dd)])))   # slots 0:6 from _kappa_axis_spline
        n2 = _N_RPA_SPIN_CHANNELS ** 2
        _rest_dd0 = _parts_dd[len(_Qg) // 2][1]
        self.J_dd_bonds = (_rest_dd0[60:60 + n2].reshape(_N_RPA_SPIN_CHANNELS, -1), _rest_dd0[60 + n2:60 + 2 * n2].reshape(_N_RPA_SPIN_CHANNELS, -1))   # removed d-only bond tensors at Q = 0 (diagnostics)
        for _q in (-_KAPPA_Q_ISO_WARN, _KAPPA_Q_ISO_WARN):
            self._cluster_kappa_parts(_q, self._clu)
            self._cluster_kappa_parts(_q, self._clu_dd)
        _iso_bad = [b for c in (self._clu, self._clu_dd) for b in c['iso_log'] if b[2] < 0.5 or b[3] > 0.5 * b[2]]
        self.kappa_Q_max = min((abs(b[0]) for b in _iso_bad), default=_KAPPA_Q_ISO_WARN)
        if _iso_bad:
            _scf_log("RMFT-WARN", f"κ(Q): the 36-state d1d1 reference space is not isolated from |Q| = {self.kappa_Q_max:.2f} Å on (checked up to {_KAPPA_Q_ISO_WARN} Å; min P-weight of the selected states {min(b[2] for b in _iso_bad):.2f}, max rejected {max(b[3] for b in _iso_bad):.2f}); quasi-degenerate projection unreliable there.")
        self._clu['iso_log'] = self._clu_dd['iso_log'] = None
        _k0 = self._kappa_tensors_Q(0.0)
        self.c_tensors_x = _k0[6:33].reshape(_N_PAIR_SECTORS, 3, 3).copy()
        self.c_tensors_y = _k0[33:60].reshape(_N_PAIR_SECTORS, 3, 3).copy()
        self.kappa_tensors_x = 4.0 * self.c_tensors_x
        self.kappa_tensors_y = 4.0 * self.c_tensors_y
        self.kappa_cross = 0.5 * (_k0[60:63] + _k0[63:66])

        # (iii) Second- and third-neighbour exchange, explicit 12×12 tensors at Q = 0 (_FAR_SHELL_BONDS): the oxygen paths (_far_shell_h36 with self._clu, O–O
        # hopping V_pp_sigma fixed by t′, _calibrate_V_pp) minus their d-only twin with the band's own t′·1 or t″·1 at the RISB interaction, the convention of the
        # NN tensors. The B1g cross-doublet coupling of a far bond relative to the NN one weighs the TRW of that bond class (B1g cross terms: full cluster value).
        self.V_pp_sigma = self._calibrate_V_pp()
        _pairs3 = [(self._clu['pairs'][a][1], self._clu['pairs'][b][1]) for a, b in _PAIR_BLOCK_DOUBLETS[:3]]
        self.J_far, _cross_far = {}, {}
        for _b in _FAR_SHELL_BONDS:
            _H_lig, _H_twin = self._far_shell_h36(_b, self._clu), self._far_shell_h36(_b, self._clu_dd)
            self.J_far[_b] = (_spin_exchange_matrix(_H_lig, self.spin_exchange_ops_ed, self.spin_exchange_gram_inv)
                              - _spin_exchange_matrix(_H_twin, self.spin_exchange_ops_ed, self.spin_exchange_gram_inv))
            _cross_far[_b] = _cross_doublet_kappas(_H_lig, _pairs3, self._clu['B1g'])
        _ratio = lambda bonds: float(np.mean([_cross_far[b] @ self.kappa_cross for b in bonds]) / max(float(self.kappa_cross @ self.kappa_cross), _MATH_EPS))
        # Weight of the B1g transverse Weiss field (TRW) of every pairing channel relative to the NN-bond value J_B1g: the cluster ratio of the B1g cross-doublet
        # exchange of the bond class (NN 1); the weight of a channel is the squared-amplitude average over the bond classes of its form factor.
        _w_cls = np.array([0.0, 1.0, _ratio(('d1', 'd2')) * _TRW_FAR_SCALE, _ratio(('3x', '3y')) * _TRW_FAR_SCALE, 0.0])      # on-site | NN | NNN | 3NN | longer
        self.trw_class_weights = _w_cls
        self.trw_irrep_scale = _bond_irrep_scales(_IRREP_NAMES, _IRREP_FF, _w_cls, _IRREP_D4H)
        _nn = 0.5 * (_k0[66:66 + n2] + _k0[66 + n2:66 + 2 * n2])
        _scf_log("DERIVED", f"far shells (oxygen paths, V_ppσ = {self.V_pp_sigma:.3f} eV): ‖J‖ NNN {np.linalg.norm(self.J_far['d1']) * 1e3:.2f}, 3NN "
                 f"{np.linalg.norm(self.J_far['3x']) * 1e3:.2f} meV against NN {np.linalg.norm(_nn) * 1e3:.2f} meV; projection on the NN tensor "
                 f"{np.mean([self.J_far[b].ravel() @ _nn for b in ('d1', 'd2')]) / (_nn @ _nn):+.4f} (NNN), {np.mean([self.J_far[b].ravel() @ _nn for b in ('3x', '3y')]) / (_nn @ _nn):+.4f} (3NN) "
                 f"[(t′/t)² = {self.t_prime_ratio ** 2:.4f}, (t″/t)² = {self.t_dprime_ratio ** 2:.4f}]; TRW weight NNN {_w_cls[2]:+.4f}, 3NN {_w_cls[3]:+.4f}")

        # ── 9. Ligand-mediated π hopping  ─────────────────────
        # (t ∝ d^-7 under the B1g modulation) and direct d–d hopping (Q-independent: the metals stay) are kept apart; the orbital weights are Q-independent
        # (straight bond); W_y = S W_x S⁺ (P_xz ↔ P_yz) is the C4 image, so (T_x(Q), T_y(Q)) is B1g-covariant under Q → −Q.
        self.hop_Wpi_x = self.hop_w_par * orb_in_basis['xz'] + self.hop_w_diag * orb_in_basis['xy']
        self.hop_Wpi_y = self.hop_w_par * orb_in_basis['yz'] + self.hop_w_diag * orb_in_basis['xy']
        # Direct dd part with the cluster's signed V_ddπ, V_ddδ. The ligand path is +t0·W in the cluster (odd p parity) and in H_AB = −2 g_t [cos kx Tx + cos ky Ty]
        # (a global sign, immaterial on the bipartite lattice); the direct path carries the same sign, Tx_dd = +V_dd·P, so both add as in the cluster.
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

    def _set_renorm(self, renorm: 'Renormalisation') -> None:
        """Attach the quasi-particle renormalisation and the Néel-axis quantities it decides (Weiss-field operators, scalar κ diagnostics)."""
        self.renorm = renorm
        axis = renorm.neel_axis
        self.S_axis_op = self.S_ops[axis]                  # doublet-projected spin along the Néel axis (Weiss field, M observable)
        self.M_ops = self._M_ops_axes[axis]                # the _N_MOM static order-parameter operators along the Néel axis
        reliable = self._kappa_axis_reliable[axis]         # scalar κ along the Néel axis defined (s_eff ≥ _S_EFF_FLOOR) on the whole Q grid
        k0 = self._kappa_Q(0.0)
        self.kappa_doublets_x = np.where(reliable[:3], k0[:3], np.nan)
        self.kappa_doublets_y = np.where(reliable[3:6], k0[3:6], np.nan)
        self.kappa_doublets = 0.5 * (self.kappa_doublets_x + self.kappa_doublets_y)   # scalar Weiss κ per doublet, mean of the two bonds (diagnostic)

    def qp_dispersion(self, nk: int, split: bool = False):
        """Paramagnetic single-site lattice dispersion ε(k) (N_k, 6, 6) of the BdG model at Q = 0 in the Γ basis: −2(T_x cos kx + T_y cos ky) − [4t′ cos kx cos ky + 2t″(cos 2kx + cos 2ky)]·1,
        on the k points of the BdG mesh for nk = _NK (k = −π + 2πn/nk; kx-major order). split=True returns the NN (inter-sublattice) and the t′, t″ (intra-sublattice) parts separately."""
        ks = np.linspace(-np.pi, np.pi, nk, endpoint=False)
        KX, KY = np.meshgrid(ks, ks, indexing='ij')
        kx, ky = KX.ravel(), KY.ravel()
        Tx = self.t0 * self.hop_Wpi_x + self.hop_Tdd_x
        Ty = self.t0 * self.hop_Wpi_y + self.hop_Tdd_y
        nnn = -4.0 * self.t_prime * np.cos(kx) * np.cos(ky) - 2.0 * self.t_dprime * (np.cos(2.0 * kx) + np.cos(2.0 * ky))
        e_nn = (-2.0 * (np.cos(kx)[:, None, None] * Tx[None] + np.cos(ky)[:, None, None] * Ty[None])).astype(complex)
        e_nnn = (nnn[:, None, None] * np.eye(_N_ORB)[None]).astype(complex)
        return (e_nn, e_nnn) if split else e_nn + e_nnn

    def with_static_B1g_field(self, Delta_ip: float) -> 'ModelParams':
        """Copy with a static B1g crystal field, carrying the SAME frozen RISB solution into the reordered Γ basis."""
        new = copy.copy(self)
        new.Delta_B1g_static = float(Delta_ip)
        new._build_model()
        W = new.U_ord.conj().T @ self.U_ord
        dh = new.h_loc_bare - W @ self.h_loc_bare @ W.conj().T
        new._set_renorm(self.renorm.rotated(W, dh))
        return new

    def _cluster_h36(self, Q: float, ax: str, c: dict) -> np.ndarray:
        """36-state d1d1 Bloch–des Cloizeaux effective two-site Hamiltonian H36 of one bond direction (ax = 'x' or 'y') at Q (the object every exchange/Weiss tensor is projected from).
        c: the cluster (self._clu: d–p–d with ligand; self._clu_dd: its d-only twin with the lattice NN hopping as a direct term)."""
        sgn = 1.0 if ax == 'x' else -1.0
        bond_length = _BOND_LENGTH_D0 - sgn * float(Q)
        if bond_length <= 0.0:
            raise ValueError(f"unphysical {ax}-bond length {bond_length:.6g} Å at Q={Q}")

        # (d1, d2) ← O 2p hopping blocks (6×6) of a straight TM–O–TM bond: Slater–Koster π paths along the TM1→O unit vector (V_pdσ drops out for t2g).
        t = c['t_pd'] * (_BOND_LENGTH_D0 / bond_length) ** (0.5 * _HOP_PI_DIST_EXP)
        lmn = (1.0, 0.0, 0.0) if ax == 'x' else (0.0, 1.0, 0.0)
        E = [_sk_pd_t2g(s * lmn[0], s * lmn[1], s * lmn[2], _SK_PDS_OVER_PDP * t, t) for s in (1.0, -1.0)]
        T1, T2 = tuple(np.kron(_U_ORB @ e.T, np.eye(2)) for e in E)
        # Direct d–d t2g hopping block (signed, 6×6): real order (xz, yz, xy) = (ddπ, ddδ, ddπ) on x, (ddδ, ddπ, ddπ) on y; ddσ vanishes for t2g.
        # The twin adds the downfolded ligand path t0(Q)·W with the lattice orbital weights (w_xz, w_yz, w_xy) = (1, 0, w_diag) on x and its d^-7 law
        V_dddelta = self.rho_dddelta_over_pi * self.V_ddpi
        t_dir = c['t_dir'] * (_BOND_LENGTH_D0 / bond_length) ** _HOP_PI_DIST_EXP
        d = ([self.V_ddpi + t_dir, V_dddelta, self.V_ddpi + t_dir * self.hop_w_diag] if ax == 'x'
             else [V_dddelta, self.V_ddpi + t_dir, self.V_ddpi + t_dir * self.hop_w_diag])
        T_dd = np.kron(_U_ORB @ np.diag(d).astype(complex) @ _U_ORB.conj().T, np.eye(2, dtype=complex))
        return self._two_site_h36(*_multiorbital_2hole_hamiltonian(t, self.Delta_CT, c['H_soc_cf'], c['U'], self.U_pp, c['J_H'], T=(T1, T2), W=c['W'], T_dd=T_dd),
                                  c, (float(Q), ax))

    def _two_site_h36(self, H: np.ndarray, basis: List[Tuple[int, int]], c: dict, tag: Tuple[float, str]) -> np.ndarray:
        """36-state d1d1 Bloch–des Cloizeaux H_eff of a two-metal cluster from its two-hole Hamiltonian H on basis (_two_hole_hamiltonian layout: d1 = 0..5,
        d2 = 12..17). tag = (Q, bond) labels the isolation log and the errors."""
        def _refvec(u_local, u_offset, v_local, v_offset):
            u = np.zeros(n_sp, dtype=complex); u[u_offset:u_offset + 6] = u_local
            v = np.zeros(n_sp, dtype=complex); v[v_offset:v_offset + 6] = v_local
            vec = np.array([u[i] * v[j] - u[j] * v[i] for (i, j) in basis], dtype=complex)
            return vec / np.linalg.norm(vec)

        Q, ax = tag
        if len(basis) not in c['V36']:
            # 36-state d1d1 reference |a>_d1 |b>_d2 spanning the complete six-state metal space on each site: antisymmetrized 2-hole Slater determinants with Kramers vectors embedded at site offsets (0 for d1, 12 for d2); Q-invariant (V V†) under any rotation within either metal space.
            eye = np.eye(_N_ORB, dtype=complex)
            n_sp = max(max(st) for st in basis) + 1
            V = np.column_stack([_refvec(eye[a], 0, eye[b], 12) for a in range(_N_ORB) for b in range(_N_ORB)])
            if not np.allclose(V.conj().T @ V, np.eye(_N_ORB ** 2), atol=1e-11):
                raise RuntimeError("The d1-d1 reference basis is not orthonormal.")
            c['V36'][len(basis)] = V
        V36 = c['V36'][len(basis)]
        evals, evecs = np.linalg.eigh(H)
        # 36-state d1d1 energy-independent Bloch–des Cloizeaux H_eff for one bond direction; Phi = U @ Vh is the Löwdin/polar orthonormalisation of the SVD C = U diag(s) Vh.
        A = evecs.conj().T @ V36
        weights = np.sum(np.abs(A) ** 2, axis=1)
        selected = np.argsort(weights)[::-1][:V36.shape[1]]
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
        return H36

    def _far_shell_one_particle(self, bond: str, t_pd: float, t_dir: float, V_pps: float) -> np.ndarray:
        """One-particle matrix of a second- or third-neighbour cluster at Q = 0 (_far_shell_geometry; layout of _two_hole_hamiltonian, oxygens from 18 on after
        the first at 6): metal–O π hopping t_pd (Slater–Koster, as on the NN bond) with each metal level dressed back by its oxygens (+T T†/Δ_CT), O–O hopping
        (ppσ = V_pps, ppπ = _SK_PPP_OVER_PPS·V_pps) on every O–O pair at √2, and the direct metal–metal hopping t_dir·1."""
        R2, O = _far_shell_geometry(bond)
        offs = [6] + [18 + 6 * i for i in range(len(O) - 1)]
        H1 = np.zeros((18 + 6 * (len(O) - 1), 18 + 6 * (len(O) - 1)), dtype=complex)
        for d, Rd in ((0, np.zeros(2)), (12, R2)):
            H1[d:d + 6, d:d + 6] = self._clu['H_soc_cf']
            for o, Ro in zip(offs, O):
                if np.isclose(np.linalg.norm(Ro - Rd), 1.0):
                    l, m = Ro - Rd
                    blk = np.kron(_U_ORB @ _sk_pd_t2g(l, m, 0.0, _SK_PDS_OVER_PDP * t_pd, t_pd).T, _I2)
                    H1[d:d + 6, o:o + 6], H1[o:o + 6, d:d + 6] = blk, blk.conj().T
                    H1[d:d + 6, d:d + 6] += blk @ blk.conj().T / self.Delta_CT
        for i, (oi, Ri) in enumerate(zip(offs, O)):
            H1[oi:oi + 6, oi:oi + 6] = self.Delta_CT * _I6
            for oj, Rj in list(zip(offs, O))[i + 1:]:
                if np.isclose(np.linalg.norm(Rj - Ri), math.sqrt(2.0)):
                    l, m = (Rj - Ri) / math.sqrt(2.0)
                    H1[oj:oj + 6, oi:oi + 6] = H1[oi:oi + 6, oj:oj + 6] = np.kron(_sk_pp(l, m, 0.0, V_pps, _SK_PPP_OVER_PPS * V_pps), _I2)
        H1[12:18, 0:6], H1[0:6, 12:18] = t_dir * _I6, t_dir * _I6
        return 0.5 * (H1 + H1.conj().T)

    def _far_shell_t_eff(self, bond: str, V_pps: float) -> np.ndarray:
        """Metal–metal hopping (6×6, d2 ← d1) of the oxygen paths of a far-shell cluster at O–O ppσ = V_pps, downfolded (Schur complement at E = 0)."""
        H1 = self._far_shell_one_particle(bond, self.t_pd, 0.0, V_pps)
        d = np.r_[0:6, 12:18]
        o = np.setdiff1d(np.arange(len(H1)), d)
        return -(H1[np.ix_(d, o)] @ np.linalg.solve(H1[np.ix_(o, o)], H1[np.ix_(o, d)]))[6:, :6]

    def _calibrate_V_pp(self) -> float:
        """O–O ppσ fixed by the band: the oxygen paths of the (1,1) cluster carry the second-order weight of the band's t′·1 (qp_dispersion),
        Tr(t_eff t_eff†)/6 = t′², the quantity an exchange ∝ t² sees; the orbital structure and the signs of t_eff are the oxygen paths' own."""
        return float(brentq(lambda V: np.linalg.norm(self._far_shell_t_eff('d1', V)) / math.sqrt(_N_ORB) - abs(self.t_prime), 0.0, 0.5 * self.Delta_CT, xtol=1e-12))

    def _far_shell_h36(self, bond: str, c: dict) -> np.ndarray:
        """36-state d1d1 H_eff of a second- or third-neighbour pair at Q = 0 (_far_shell_one_particle, _two_site_h36) with the interaction and hopping of c:
        self._clu the oxygen paths at (U_dd, J_H), self._clu_dd its d-only twin (no ligand, the band's own direct hopping t′·1 or t″·1, at (U_RISB, J_H_RISB))."""
        t_band = self.t_prime if abs(_FAR_SHELL_BONDS[bond][0]) == abs(_FAR_SHELL_BONDS[bond][1]) else self.t_dprime
        H1 = self._far_shell_one_particle(bond, c['t_pd'], c['t_dir'] / self.t0 * t_band, self.V_pp_sigma)
        return self._two_site_h36(*_two_hole_hamiltonian(H1, c['U'], self.U_pp, c['J_H'], c['W']), c, (0.0, bond))

    def _cluster_kappa_parts(self, Q: float, c: dict) -> Tuple[Dict[str, np.ndarray], np.ndarray]:
        """Scalar Weiss κ per spin axis {axis: (x-bond, y-bond) × (Γ6, Γ7a, Γ7b)} and the axis-independent rest of the κ vector
        (three intradoublet c tensors per bond, B1g cross terms, the x/y 12×12 spin-transition tensors)."""
        out = {}
        for ax in ('x', 'y'):
            H36 = self._cluster_h36(Q, ax, c)
            out[ax] = (
                _intra_doublet_kappa(H36, c['pairs'], _S_FULL['z'])[1],
                _cross_doublet_kappas(H36, [(c['pairs'][a][1], c['pairs'][b][1]) for a, b in _PAIR_BLOCK_DOUBLETS[:3]], c['B1g']),
                _spin_exchange_matrix(H36, self.spin_exchange_ops_ed, self.spin_exchange_gram_inv),
            )
        scalar = {s: np.concatenate([_axis_kappa(c['pairs'], out[ax][0], _S_FULL[s]) for ax in ('x', 'y')]) for s in _SPIN_AXES}
        return scalar, np.concatenate((out['x'][0].ravel(), out['y'][0].ravel(), out['x'][1], out['y'][1], out['x'][2].ravel(), out['y'][2].ravel()))

    def _kappa_Q(self, Q: float) -> np.ndarray:
        """The κ(Q) vector: the scalar Weiss κ along the Néel axis, κx (0:3) and κy (3:6), with their component-wise local power law outside the ED grid,
        and the axis-independent tensors of _kappa_tensors_Q (6:)."""
        out = self._kappa_tensors_Q(Q)
        Qe = float(np.clip(Q, -_KAPPA_Q_GRID_MAX, _KAPPA_Q_GRID_MAX))
        spline = self._kappa_axis_spline[self.renorm.neel_axis]
        k, kp = _spline_eval(spline, Qe), _spline_eval(spline, Qe, 1)
        out[:6] = k
        if Qe == Q:
            return out
        for bond_idx, side in enumerate((+1.0, -1.0)):
            d_edge = _BOND_LENGTH_D0 - side * Qe
            scale_base = d_edge / (_BOND_LENGTH_D0 - side * Q)
            for c in range(_N_PAIR_SECTORS):
                i = bond_idx * _N_PAIR_SECTORS + c
                exponent = 0.0 if abs(k[i]) <= 1e-12 else float(np.clip(side * d_edge * kp[i] / k[i], 0.0, 4.0 * _HOP_PI_DIST_EXP))
                out[i] *= scale_base ** exponent
        return out

    def _kappa_tensors_Q(self, Q: float) -> np.ndarray:
        """Axis-independent part of κ(Q) (slots 6: of the κ layout, slots 0:6 zero), with direction-specific continuation outside the ED grid.
        Each c_ab tensor uses the derivative of its Frobenius norm, applying one scale to the complete tensor (stable when an off-diagonal element is small
        or changes sign); the cross-doublet B1g scalars keep their bond-wise continuation."""
        Qe = float(np.clip(Q, -_KAPPA_Q_GRID_MAX, _KAPPA_Q_GRID_MAX))
        k, kp = _spline_eval(self._kappa_spline, Qe), _spline_eval(self._kappa_spline, Qe, 1)
        if Qe == Q:
            return k

        out = k.copy()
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

        # Cross-doublet B1g coefficients: x (60:63), y (63:66).
        side_vec = np.array([+1.0, +1.0, +1.0, -1.0, -1.0, -1.0])
        for j, side in enumerate(side_vec):
            i = 60 + j
            if abs(k[i]) <= 1e-12:
                exponent = 0.0
            else:
                d_edge = _BOND_LENGTH_D0 - side * Qe
                exponent = float(np.clip(side * d_edge * kp[i] / k[i], 0.0, 4.0 * _HOP_PI_DIST_EXP))
            out[i] *= ((_BOND_LENGTH_D0 - side * Qe) / (_BOND_LENGTH_D0 - side * Q)) ** exponent

        for bond_idx, side in enumerate((+1.0, -1.0)):
            lo = 66 + bond_idx * _N_RPA_SPIN_CHANNELS**2
            hi = lo + _N_RPA_SPIN_CHANNELS**2
            C = k[lo:hi].reshape(_N_RPA_SPIN_CHANNELS, _N_RPA_SPIN_CHANNELS)
            dC = kp[lo:hi].reshape(_N_RPA_SPIN_CHANNELS, _N_RPA_SPIN_CHANNELS)
            norm2 = float(np.vdot(C, C).real)
            exponent = 0.0 if norm2 <= 1e-24 else float(np.clip(side * (_BOND_LENGTH_D0 - side * Qe) * np.vdot(C, dC).real / norm2, 0.0, 4.0 * _HOP_PI_DIST_EXP))
            out[lo:hi] *= ((_BOND_LENGTH_D0 - side * Qe) / (_BOND_LENGTH_D0 - side * Q)) ** exponent
        return out

    def exchange_tensors_rpa(self, Q: float) -> Tuple[np.ndarray, np.ndarray]:
        """Full 12×12 exchange in the (τx,y,z per doublet, Sx,y,z interdoublet) basis."""
        k = self._kappa_tensors_Q(Q)
        n2 = _N_RPA_SPIN_CHANNELS**2
        return k[66:66+n2].reshape(_N_RPA_SPIN_CHANNELS, _N_RPA_SPIN_CHANNELS), k[66+n2:66+2*n2].reshape(_N_RPA_SPIN_CHANNELS, _N_RPA_SPIN_CHANNELS)

    def exchange_weiss_tensor(self, Q: float, axis: Optional[str] = None) -> np.ndarray:
        """_N_MOM×_N_MOM exchange tensor (per bond) of the static moments M (Γ6, Γ7a, Γ7b intradoublet S^{axis}, interdoublet S^{axis}): the 12-channel RPA tensor as the moments see it (_moment_projection)."""
        Jx, Jy = self.exchange_tensors_rpa(Q)
        return self._moment_projection(0.5 * (Jx + Jy), axis)

    def _moment_projection(self, J12: np.ndarray, axis: Optional[str] = None) -> np.ndarray:
        """A 12-channel coupling seen by the _N_MOM static moments along `axis` (_moment_exchange, relaxed (π,π) response of the paramagnetic saddle point)."""
        axis = self.renorm.neel_axis if axis is None else str(axis)
        S, O = self.spin_exchange_ops, self._M_ops_axes[axis]
        Bm = np.linalg.lstsq(S.reshape(len(S), -1).T, O.reshape(len(O), -1).T, rcond=None)[0].real
        return _moment_exchange(J12, self.renorm.spin_chi_pi, Bm)

    def _far_exchange(self, qx, qy) -> np.ndarray:
        """12×12 exchange of the second and third neighbours at q (explicit tensors J_far, Q = 0): −2 Σ_b J_b cos(q·b) over (1,1), (1,−1), (2,0), (0,2);
        qx, qy scalars or arrays (then (n, 12, 12))."""
        qx, qy = np.asarray(qx, dtype=float), np.asarray(qy, dtype=float)
        J = -2.0 * sum(np.cos(bx * qx + by * qy)[..., None, None] * self.J_far[b] for b, (bx, by) in _FAR_SHELL_BONDS.items())
        return 0.5 * (J + np.swapaxes(J, -1, -2))

    def _lattice_exchange(self, Jx: np.ndarray, Jy: np.ndarray, qx: float, qy: float) -> np.ndarray:
        """12×12 lattice exchange J(q) of the RPA channels (NN bond tensors and the explicit far shells), without the local vertex."""
        J = -2.0 * (Jx * np.cos(qx) + Jy * np.cos(qy))
        return 0.5 * (J + J.T) + self._far_exchange(qx, qy)
    
    @property
    def omega0(self) -> float:
        """Bare B1g Einstein phonon energy ħ√(K_lattice / M_eff) (eV)."""
        return math.sqrt(_JT_PHONON_EV2_CONST * self.K_lattice / self.M_eff)

    @property
    def K_elastic(self) -> float:
        """Lattice stiffness seen by the static Q: K_lattice − (b/χ_frozen)²(χ_relaxed − χ_frozen), the embedding relaxation of the local B1g response
        (normal state, q = 0) that the frozen quasi-particle bands do not produce, taken by the mechanical vertex through its B1g projection b = b1g_mech
        (b = g_JT χ_frozen for a purely local coupling). ω₀ and the phonon-mediated g²/K keep the bare K_lattice."""
        chi_f, chi_r = self.renorm.b1g_chi
        return float(self.K_lattice - (self.renorm.b1g_mech / chi_f) ** 2 * (chi_r - chi_f))

    def local_moment_vertex(self, qx: float = np.pi, qy: float = np.pi) -> np.ndarray:
        """I(q) projected onto the _N_MOM static moments; at (π,π), where the static moments of the BdG live, the vertex I_M of the moment-restricted responses
        (moment_vertex: the frozen quasi-particles reproduce χ_relaxed for fields on the moments), whose finite-M form is moment_field."""
        if abs(np.cos(qx) + 1.0) < 1e-10 and abs(np.cos(qy) + 1.0) < 1e-10:
            return np.asarray(self.renorm.moment_vertex, dtype=float)
        return self._moment_projection(self.renorm.spin_vertex_q(qx, qy))

    def exchange_channels(self, Q: float) -> Tuple[np.ndarray, np.ndarray]:
        """Diagonal compatibility view of the full physical-spin Weiss tensor, plus the three B1g cross-doublet couplings (Γ6–Γ7a, Γ6–Γ7b, Γ7a–Γ7b).
        """
        J_weiss = self.exchange_weiss_tensor(Q)
        k = self._kappa_tensors_Q(Q)
        J_B1g_scalar = 0.5 * (k[60:63] - k[63:66])
        return np.repeat(np.diag(J_weiss)[:_N_PAIR_SECTORS], 2), J_B1g_scalar

    def _exchange_J_q(self, Q: float, qx: float, qy: float, local: bool = True) -> np.ndarray:
        """Static-moment exchange matrix at q (+ the projected local spin vertex I(q) unless local=False): the projected NN bond tensor (mean of the x and y
        bonds) times −2(cos qx + cos qy), plus the projection of the explicit far shells (_far_exchange, Q = 0). At (π,π) it is the Weiss tensor of the AFM
        state, 4·J_bond(Q) + J_far(π,π), the per-site tensor build_local_hamiltonian_for_bdg takes on the lattice (with Z = 1)."""
        return (np.asarray(self.exchange_weiss_tensor(Q), dtype=float) * (-2.0 * (np.cos(qx) + np.cos(qy))) + self._moment_projection(self._far_exchange(qx, qy))
                + (self.local_moment_vertex(qx, qy) if local else 0.0))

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

    def wave_function_weight(self, tx_b: float, ty_b: float) -> float:
        """d content β of the effective (d + ligand) Wannier orbital: the weight with which the local JT field g_JT·Q·B1g of the metal d shell reaches the
        quasi-particle (∂E_k/∂ε_d). Two-level p–d band at the order of the downfolding (t_α = t_pd,α²/Δ_CT; hybrid_scale·t_pd,α² the ligand hybridisation):
            w_d(k) = ½[1 + Δ_CT/√(Δ_CT² + 4|V_k|²)],   |V_k|² = 4·hybrid_scale·Δ_CT·(t_x sin²(k_x/2) + t_y sin²(k_y/2)),   β = ⟨w_d⟩_BZ,
        the on-site (Wannier) part, a local field that enters once (RISB). The k-dependent rest of w_d is an inter-site operator (R†·R; rms 0.03 T_Q-even,
        0.06 T_Q-odd at hybrid_scale = 5) and is not carried."""
        k = 2.0 * np.pi * (np.arange(_BETA_BZ_NK) + 0.5) / _BETA_BZ_NK
        s2 = np.sin(0.5 * k) ** 2
        v2 = 4.0 * self.hybrid_scale * self.Delta_CT * (tx_b * s2[:, None] + ty_b * s2[None, :])
        return float(np.mean(0.5 * (1.0 + self.Delta_CT / np.sqrt(self.Delta_CT ** 2 + 4.0 * v2))))


@dataclass
class _SolveState:
    """
    Mutable SCF-run-local state passed explicitly into compute_gap_eq_vectorized.
    """
    V_irrep_ema: Optional[np.ndarray] = None   # sign-flip EMA state for diag(V_irrep)
    _ema_kick_pending: bool  = False           # True for one iter after a kick: doubles blend weight so EMA adapts faster
    ema_gap: float           = 0.0             # relative lag of the signed psi-basis diagonal interaction entries

class QProfile:
    """F_total(Q) = F_can(Q; μ(Q), V_JT_corr) + ΔF_cluster(Q) − ΔF_cluster(0) − (Q − Q_c)·c1 and its Q force, at frozen (M, Δ, Ξ) and vertex cache.
    c1 is the vertex part of the Q dependence (the cache is built at Q_c; E_HS(Q) = Δ†V(Q)⁻¹Δ ≈ E_HS(Q_c) − (Q − Q_c)·Re A†V'A): without it the force misses ∂V/∂Q.
    The condensation energy at the frozen cache does not depend on Q (only Δ and the cached vertex enter it)."""

    def __init__(self, solver: 'RMFT_Solver', M: np.ndarray, Delta_vec: np.ndarray, Quad67: np.ndarray, mu_guess: float, V_JT_corr: float, Q_Eg2: float = 0.0, vertex_cache: Optional[dict] = None):
        self.s, self.M, self.Delta_vec, self.Quad67, self.mu_guess = solver, M, Delta_vec, Quad67, mu_guess
        self.V_JT_corr, self.Q_Eg2, self.vertex_cache = V_JT_corr, Q_Eg2, vertex_cache
        self.Q_c, self.c1_vertex = solver._vertex_force_term(M, Delta_vec, Quad67, mu_guess, vertex_cache)
        self._dFc: Dict[float, float] = {}

    def mu_n(self, Q: float) -> Tuple[float, float]:
        return self.s._mu_n_at(self.M, Q, self.Delta_vec, self.Quad67, self.mu_guess)

    def cluster_correction(self, Q: float) -> float:
        """ΔF_cluster(Q), memoised on Q."""
        k = round(float(Q), 10)
        if k not in self._dFc:
            self._dFc[k] = self.s._dF_cluster(self.M, Q, self.Delta_vec, self.Quad67, self.mu_n(Q)[0])[0]
        return self._dFc[k]

    def free_energy(self, Q: float) -> float:
        F_bulk = self.s._canonical_free_energy(self.M, Q, self.Delta_vec, self.Quad67, self.mu_guess, self.V_JT_corr, self.Q_Eg2, self.vertex_cache, mu_n=self.mu_n(Q))
        return F_bulk + self.cluster_correction(Q) - self.cluster_correction(0.0) - (Q - self.Q_c) * self.c1_vertex

    def force(self, Q: float) -> float:
        s, M = self.s, np.asarray(self.M, dtype=float)
        mu_q, _ = self.mu_n(Q)
        vbdg = s._get_vbdg()
        ev, ec = np.linalg.eigh(vbdg._build_H_stack(s.k_points, M, Q, self.Delta_vec, self.Quad67, mu_q, out=vbdg._H_stack))
        dHdQ = s._calc_dHdQ(M, Q, self.Quad67, mu_q)
        hf = float(np.sum(s.k_weights[:, None] * _fermi_function(ev, s.kT) * np.einsum('kin,kij,kjn->kn', ec.conj(), dHdQ, ec).real) / 4.0)   # Hellmann–Feynman
        eps, _ = _q_fd_step(Q)
        dJ_q_dQ = (s.p._exchange_J_q(Q + eps, np.pi, np.pi) - s.p._exchange_J_q(Q - eps, np.pi, np.pi)) / (2.0 * eps)
        ex = 0.5 * float(M @ dJ_q_dQ @ M)                                                   # AFM Weiss-field force
        dE_TRW_dc_dQ = (s._trw_dc_energy(Q + eps, self.Quad67) - s._trw_dc_energy(Q - eps, self.Quad67)) / (2.0 * eps)
        h_c = 1e-3                                                                           # coarse on purpose: ΔF_cluster is smooth on that scale
        dFc_dQ = (self.cluster_correction(Q + h_c) - self.cluster_correction(Q - h_c)) / (2.0 * h_c)
        return hf + ex + s.p.K_elastic * Q + dE_TRW_dc_dQ + dFc_dQ - self.c1_vertex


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
        self._fs_pin     = None                         # FS sample pinned while V(Q) is differentiated (_vertex_Q_derivative)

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
        self._axis_is_z = (self.p.renorm.neel_axis == 'z')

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
        self._chi_MA_buf = None  # chunked band-basis vertex buffer

    def _trw_quadrupole(self, M: np.ndarray, ev: np.ndarray, ec: np.ndarray) -> np.ndarray:
        """Ξ = Quad67 of a BdG spectrum at the static moment M. Bond harmonics are inter-site one-body averages, evaluated with the quasi-particle operator
        R_a†B1g R_b of the sublattice pair (renorm.at(M).blocks; exact for a bond in RISB, the same operator as the TRW term); the on-site harmonics are local
        and keep the bare operator."""
        X = _compute_B1g_quadrupole(self.k_weights, self.Phi_irrep_k, ev, ec, self.kT, _trw_block_operators(self.B1g_op, self.p.renorm.at(M).blocks))
        X[_QUAD67_ONSITE] = _compute_B1g_quadrupole(self.k_weights, self.Phi_irrep_k, ev, ec, self.kT, _trw_block_operators(self.B1g_op, _bare_blocks))[_QUAD67_ONSITE]
        return X

    def _get_vbdg(self) -> 'VectorizedBdG':
        if self._vbdg is None:
            self._vbdg = VectorizedBdG(self)
        return self._vbdg

    def _get_chi0_norm_cache(self, M: np.ndarray, Q: float, Quad67: np.ndarray, mu: float, vbdg: 'VectorizedBdG') -> Tuple[np.ndarray, np.ndarray]:
        """
        Normal-state (Δ=0) BdG spectrum (E_k, V_k) on k_points, cached on the EXACT arguments (M, Q, μ, kT, Ξ): within one SCF iteration they are constant across the q-loop.
        No tolerance: E_cond of the free energy is read from this spectrum, and a tolerance larger than the Q-stencil step (h ≈ 1.7e-4 Å) hands a finite-difference centre point a stale spectrum (δF/h² ~ O(10²) eV/Å²).
        """
        _Quad67 = np.asarray(Quad67, dtype=complex)    # the Δ=0 state of the CURRENT Ξ (Ξ ≠ 0 in the normal state: H_TRW stays in the spectrum)
        _key = (np.asarray(M, dtype=float).tobytes(), float(Q), float(mu), float(self.kT), _Quad67.tobytes())
        if self._chi0_norm_cache is not None and self._chi0_norm_cache[2] == _key:
            return self._chi0_norm_cache[0], self._chi0_norm_cache[1]
        E_k, V_k = np.linalg.eigh(vbdg._build_H_stack(self.k_points, M, Q, np.zeros(_N_DELTA, dtype=complex), _Quad67, mu, out=vbdg._H_stack))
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
        self._dFc_ref = None
        self._mu_memo = {}     # (M, Q, Δ, Ξ) → (μ, n) at fixed density (_mu_n_at)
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

    def build_local_hamiltonian_for_bdg(self, sign_M: float, M_in: np.ndarray, J_weiss: np.ndarray, mu: float, Z: float, local: bool = True) -> np.ndarray:
        """
        Local 6×6 BdG Hamiltonian for one sublattice, basis [6↑, 6↓, 7ₐ↑, 7ₐ↓, 7ᵦ↑, 7ᵦ↓] — full 3 Kramers-doublet manifold, no downfolding. sign_M = ±1 for sublattices A/B (staggered AFM).

        Terms:
          1. Chemical potential −μ (all six states — Γ7b is a genuine dynamical band, not a frozen core level,
             so its occupation responds to μ exactly like Γ6/Γ7a; this is what lets Γ6/Γ7a bands rise to, or past, Γ7b's level without any special-casing).
          2. Quasi-particle level matrix of the attached Renormalisation (RISB: λ − λ_Γ6(PM), i.e. the correlation-renormalised Δ_CF and Δ77 incl. the
             symmetry-allowed Γ6–Γ7b mixing): on the lattice (local=True) that of the two-sublattice RISB state at M (renorm.at(M): h_qp on A, h_B on B,
             whose time-odd parts carry the moment), in the cluster (local=False) the paramagnetic one.
          3. Physical-spin Weiss field from the full _N_MOM×_N_MOM moment-space exchange
             tensor: h_c = Σ_d J_cd M_d.  Each intradoublet channel couples to its own
             physical S_axis block, the last one to the interdoublet S^{M_axis}, while
             off-diagonal J_cd transfers the static Weiss field between them; on the lattice minus the field h_field that holds M in the RISB without
             inter-site exchange (zero at its saddle point with J, where the quasi-particles are those of the RISB).
        """
        # Full moment-space Weiss field: h_c = Σ_d J_cd M_d.
        h_channel = J_weiss @ M_in
        ren = self.p.renorm.at(M_in) if local and M_in.shape == (_N_MOM,) else self.p.renorm
        h_channel -= ren.h_field / Z                                       # the RISB holding field (no bond factor); zero for the paramagnetic levels
        H_weiss = np.einsum('d,dij->ij', h_channel, self.p.M_ops)
        return np.array(ren.h_qp if sign_M > 0 else ren.h_B, dtype=complex) - mu * np.eye(_N_ORB) - sign_M * Z * H_weiss

    def _calc_dHdQ(self, M: np.ndarray, Q: float, Quad67: np.ndarray, mu: float) -> np.ndarray:
        """
        Bare explicit Q-vertex
            dH/dQ = (∂H/∂Q)_{M, μ, Quad67 fixed}
        for the 24×24 BdG Hamiltonian, with block-symmetric TRW weights.

        Explicit Q-dependent channels differentiated here:
            1. Local JT:                  ∂/∂Q [β(Q) · g_JT · Q · B1g_op]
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

        # --- β(Q) and its 5-point Q-derivative ---
        def _beta_at(Qv: float) -> float:
            return self.p.wave_function_weight(*self.p.effective_hopping_anisotropic(Qv))

        # Internal finite-difference step
        eps_beta, _ = _q_fd_step(Q)
        beta = _beta_at(Q)
        beta_p1, beta_m1 = _beta_at(Q + eps_beta), _beta_at(Q - eps_beta)
        beta_p2, beta_m2 = _beta_at(Q + 2.0 * eps_beta), _beta_at(Q - 2.0 * eps_beta)
        dbeta_dQ = (beta_m2 - 8.0 * beta_m1 + 8.0 * beta_p1 - beta_p2) / (12.0 * eps_beta)

        J_A1g_p1 = self.p.exchange_weiss_tensor(Q + eps_beta)
        J_A1g_m1 = self.p.exchange_weiss_tensor(Q - eps_beta)
        J_A1g_p2 = self.p.exchange_weiss_tensor(Q + 2.0 * eps_beta)
        J_A1g_m2 = self.p.exchange_weiss_tensor(Q - 2.0 * eps_beta)
        _, J_B1g_p1 = self.p.exchange_channels(Q + eps_beta)
        _, J_B1g_m1 = self.p.exchange_channels(Q - eps_beta)
        _, J_B1g_p2 = self.p.exchange_channels(Q + 2.0 * eps_beta)
        _, J_B1g_m2 = self.p.exchange_channels(Q - 2.0 * eps_beta)

        dJ_B1g_dQ = (J_B1g_m2 - 8.0 * J_B1g_m1 + 8.0 * J_B1g_p1 - J_B1g_p2) / (12.0 * eps_beta)

        # --- 1. Local JT: d/dQ [β(Q) · g_JT · Q · B1g_op] ---
        dH_JT = (beta + dbeta_dQ * Q) * (self.g_JT_bare * self.B1g_op).astype(complex)

        # --- 2. Hopping: analytic ∂T/∂Q ---
        dTx_op = self.p.hop_Wpi_x * self.p.t0 * _HOP_PI_DIST_EXP / _BOND_LENGTH_D0 * (_BOND_LENGTH_D0 / (_BOND_LENGTH_D0 - Q)) ** (_HOP_PI_DIST_EXP + 1.0)
        dTy_op = -self.p.hop_Wpi_y * self.p.t0 * _HOP_PI_DIST_EXP / _BOND_LENGTH_D0 * (_BOND_LENGTH_D0 / (_BOND_LENGTH_D0 + Q)) ** (_HOP_PI_DIST_EXP + 1.0)

        ren = self.p.renorm.at(M)
        dH_AB_hop_dQ = _build_H_AB_block(kx, ky, ren.qp(dTx_op), ren.qp(dTy_op))

        # --- 3. AFM Weiss: d/dQ [Z·J_A1g(Q) + J_far(π,π)] · M · sz_op (via 5-point FD on J_A1g; the far shells are Q-independent) ---
        J_far_M = self.p._moment_projection(self.p._far_exchange(np.pi, np.pi))
        def _Hloc(sign: float, JA1g) -> np.ndarray:
            return self.build_local_hamiltonian_for_bdg(sign, M, _Z * JA1g + J_far_M, mu, 1.0)

        def _dHloc_dQ(sign: float) -> np.ndarray:
            return (_Hloc(sign, J_A1g_m2)
                    - 8.0 * _Hloc(sign, J_A1g_m1)
                    + 8.0 * _Hloc(sign, J_A1g_p1)
                    - _Hloc(sign, J_A1g_p2)) / (12.0 * eps_beta)

        dH_A_dQ = _dHloc_dQ(+1.0)
        dH_B_dQ = _dHloc_dQ(-1.0)

        # --- 4. TRW block weight: the module-level _trw_weight (three inter-doublet blocks) with ∂J_B1g/∂Q in place of J_B1g ---
        # --- 5. Inter-sublattice (NN) TRW: ∂/∂Q [J_B1g^{(i)}(Q)] · φ_i(k) · Quad67_i · B1g_offdiag ---
        # Split even (es, d) / odd (px, py): even part survives k → −k, odd part flips sign. The hole block below must treat them separately
        dH_TRW_AB_even = np.zeros((self.N_k, _N_ORB, _N_ORB), dtype=complex)
        dH_TRW_AB_odd  = np.zeros((self.N_k, _N_ORB, _N_ORB), dtype=complex)
        for i_irr, _name in enumerate(_IRREP_NAMES):
            if not _is_nn_bond(_name):          # on-site: local term above; g / px2 / py2: same-sublattice blocks below
                continue
            _s_trw = float(self.p.trw_irrep_scale[i_irr])            # same bond-class weight as in _build_H_stack
            trw_dQ_bond = ren.qp(self.B1g_offdiag * _trw_weight(_s_trw * Quad67[_IDX_TRW[:, i_irr]], dJ_B1g_dQ))
            # σd-partner form factor for A1g/B1g channels, own form factor otherwise
            _c = _trw_form_factor(_name, i_irr, self.Phi_irrep_k)[:, None, None] * trw_dQ_bond[None, :, :]
            if _IRREP_PARITY[_name] > 0:
                dH_TRW_AB_even += _c
            else:
                dH_TRW_AB_odd  += _c

        # --- 6. Same-sublattice (NNN / 3NN) TRW ---
        # Split even / odd: some NNN channels are k-odd (px2, py2, px3, py3 have parity −1), and their hole-block sign must follow the k → −k rule.
        dH_TRW_nnn_even = np.zeros((2, self.N_k, _N_ORB, _N_ORB), dtype=complex)                               # [A, B]
        dH_TRW_nnn_odd  = np.zeros((2, self.N_k, _N_ORB, _N_ORB), dtype=complex)
        for i_irr, _name in enumerate(_IRREP_NAMES):
            if not _is_nnn_bond(_name):
                continue
            _s_trw = float(self.p.trw_irrep_scale[i_irr])
            if not np.any(Quad67[_IDX_TRW[:, i_irr]]):
                continue
            trw_dQ_nnn = np.array(ren.site(self.B1g_offdiag * _trw_weight(_s_trw * Quad67[_IDX_TRW[:, i_irr]], dJ_B1g_dQ)))
            _phi_nnn = _trw_form_factor(_name, i_irr, self.Phi_irrep_k)  
            if _IRREP_PARITY[_name] > 0:
                dH_TRW_nnn_even += _phi_nnn[None, :, None, None] * trw_dQ_nnn[:, None, :, :]
            else:
                dH_TRW_nnn_odd  += _phi_nnn[None, :, None, None] * trw_dQ_nnn[:, None, :, :]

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
        dH_diag_A_even = dH_JT + dH_A_dQ[None, :, :] - dH_TRW_nnn_even[0]
        dH_diag_A_odd  = -dH_TRW_nnn_odd[0]
        dH_diag_B_even = dH_JT + dH_B_dQ[None, :, :] + dH_TRW_nnn_even[1]
        dH_diag_B_odd  = +dH_TRW_nnn_odd[1]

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

    def _eval_B1g_and_kweights_at_Q(self, M: np.ndarray, Q_val: float, Delta_vec: np.ndarray, Quad67: np.ndarray, mu_guess: float) -> Tuple[float, np.ndarray]:
        """Scalar <B1g> and its k-resolved (beta^2(k)-weighted, /4) array at fixed (M, Q, Δ, Quad67); mu is re-solved at fixed density."""
        vbdg = self._get_vbdg()
        mu_v, n_v = self._find_mu_for_density(M, Q_val, Delta_vec, Quad67, mu_guess)
        txb, tyb = self.p.effective_hopping_anisotropic(Q_val)
        ev, ec = np.linalg.eigh(vbdg._build_H_stack(self.k_points, M, Q_val, Delta_vec, Quad67, mu_v, out=vbdg._H_stack))
        f_n = _fermi_function(ev, self.kT)
        diag_qp = np.einsum('kan,ab,kbn->kn', ec.conj(), self.B1g_24, ec).real
        beta = self.p.wave_function_weight(txb, tyb)
        B1g_k = np.einsum('kn,kn->k', diag_qp, f_n) * beta / 4.0
        return float(np.dot(self.k_weights, B1g_k)), B1g_k

    def _diamagnetic_QQ_term(self, M: np.ndarray, Q: float, Quad67: np.ndarray, mu: float, f_k: np.ndarray, V_k_all: np.ndarray) -> float:
        """
        Full explicit-Hamiltonian contact contribution to χ_QQ at fixed M, μ and Quad67.
        The complete second derivative includes JT, hopping, AFM and TRW contributions.
        """
        # The outer stencil stays accurate down to a roundoff floor roughly 2-3 orders of magnitude below this step.
        h_QQ = np.sqrt(_JT_FD_H2_BASE + _JT_FD_H2_QCOEF * Q**2)

        dHdQ_m2 = self._calc_dHdQ(M, Q - 2.0 * h_QQ, Quad67, mu)
        dHdQ_m1 = self._calc_dHdQ(M, Q - h_QQ, Quad67, mu)
        dHdQ_p1 = self._calc_dHdQ(M, Q + h_QQ, Quad67, mu)
        dHdQ_p2 = self._calc_dHdQ(M, Q + 2.0 * h_QQ, Quad67, mu)

        # 5-point derivative of the complete first-derivative vertex.
        d2HdQ2 = (dHdQ_m2 - 8.0 * dHdQ_m1 + 8.0 * dHdQ_p1 - dHdQ_p2) / (12.0 * h_QQ)

        # Remove numerical anti-Hermitian noise.
        d2HdQ2 = 0.5 * (d2HdQ2 + d2HdQ2.conj().swapaxes(1, 2))
        H_QQ_diag = np.einsum('kin,kij,kjn->kn', V_k_all.conj(), d2HdQ2, V_k_all, optimize=True)

        H_QQ_expect = np.sum(self.k_weights[:, None] * f_k * H_QQ_diag.real)
        return H_QQ_expect / 4.0  # 2 (sublattice) × 2 (particle-hole) Nambu doubling

    def _rpa_closure(self, M: np.ndarray, Q: float, Delta_vec: np.ndarray, Quad67: np.ndarray, mu: float, q: np.ndarray, Gamma_tau: float, V_JT_corr: float, E_k_cache: tuple, apply_diamagnetic_QQ: bool = False, dHdQ_precomputed: np.ndarray = None, diamagnetic_QQ_precomputed: float = None, mechanical: bool = True) -> dict:
        E_k_all, V_k_all = E_k_cache
        eta = max(_ETA_DELTA_FRAC * float(np.sum(np.abs(Delta_vec))), _ETA_GRID_FLOOR * self.p.t0)
        dk = 2.0 * np.pi / _NK
        nx, ny = (int(round(q[i] / dk)) % _NK for i in range(2))
        shift_idx = self.shift_table[nx, ny]
        V_kQ, E_kQ = V_k_all[shift_idx], E_k_all[shift_idx]
        f_k, f_kQ = _fermi_function(E_k_all, self.kT), _fermi_function(E_kQ, self.kT)
        kernel = _lehmann_kernel(f_k, f_kQ, E_k_all, E_kQ, eta, self.kT) * self.k_weights[:, None, None]

        if mechanical:
            dHdQ = dHdQ_precomputed if dHdQ_precomputed is not None else self._calc_dHdQ(M, Q, Quad67, mu)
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
            dia_QQ = self._diamagnetic_QQ_term(M, Q, Quad67, mu, f_k, V_k_all) if diamagnetic_QQ_precomputed is None else float(diamagnetic_QQ_precomputed)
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
        
        J_q = self.p._lattice_exchange(*self.p.exchange_tensors_rpa(Q), q[0], q[1]) + self.p.renorm.spin_vertex_q(q[0], q[1])

        U = np.zeros((_N_RPA_SPIN_CHANNELS + 1, _N_RPA_SPIN_CHANNELS + 1), dtype=float)
        U[:_N_RPA_SPIN_CHANNELS, :_N_RPA_SPIN_CHANNELS] = J_q
        U[_N_RPA_SPIN_CHANNELS, _N_RPA_SPIN_CHANNELS] = float(V_JT_corr) + (0.0 if mechanical else self.p.renorm.b1g_vertex)      # I_QQ dresses the local B1g operator only, not ∂H/∂Q
        w_chi, v_chi = np.linalg.eigh(chi0)
        sqrt_chi = (v_chi * np.sqrt(np.maximum(w_chi, 0.0))) @ v_chi.T
        K = np.eye(n_vertex) - sqrt_chi @ U @ sqrt_chi
        K = 0.5 * (K + K.T)

        S_coeff = np.zeros((3, _N_SPIN_CHANNELS), dtype=float)
        for ia, ax in enumerate(_SPIN_AXES):
            for c, cidx in enumerate(_CHANNEL_ORB_IDX):
                block = self.p.S_ops[ax][np.ix_(cidx, cidx)]
                for a, sigma in enumerate(_PAULI3):
                    S_coeff[ia, a * _N_PAIR_SECTORS + c] = float(np.real(np.trace(sigma @ block)))
        C_spin = np.zeros((3, _N_RPA_SPIN_CHANNELS), dtype=float)
        C_spin[:, :_N_SPIN_CHANNELS] = S_coeff
        C_spin[:, _N_SPIN_CHANNELS:] = np.eye(3)
        transverse_axes = [i for i, ax in enumerate(_SPIN_AXES) if ax != self.p.renorm.neel_axis]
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
        axis_idx = _SPIN_AXES.index(self.p.renorm.neel_axis)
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

    def _transverse_stability_grid(self, M: np.ndarray, Q: float, Delta_vec: np.ndarray, Quad67: np.ndarray, mu: float, Gamma_tau: float, V_JT_corr: float, E_k_cache: tuple, dHdQ: np.ndarray, n_q: int = _TRANSVERSE_Q_N) -> dict:
        q_idx = np.unique(np.rint(np.arange(n_q) * _NK / n_q).astype(int)) % _NK
        dk = 2.0 * np.pi / _NK
        axes = [i for i, ax in enumerate(_SPIN_AXES) if ax != self.p.renorm.neel_axis]
        mass_min, mass_q, chi_max, chi_q = float('inf'), np.zeros(2), 0.0, np.zeros(2)
        mass_grid = np.empty((len(q_idx), len(q_idx)), dtype=float)
        chi_valid = False
        f_k = _fermi_function(E_k_cache[0], self.kT)
        dia_QQ = self._diamagnetic_QQ_term(M, Q, Quad67, mu, f_k, E_k_cache[1])
        for i, ix in enumerate(q_idx):
            for j, iy in enumerate(q_idx):
                q = np.array([ix * dk, iy * dk])
                rp = self._rpa_closure(M, Q, Delta_vec, Quad67, mu, q, Gamma_tau, V_JT_corr, E_k_cache, apply_diamagnetic_QQ=True, dHdQ_precomputed=dHdQ, diamagnetic_QQ_precomputed=dia_QQ)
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

    def _moriya_gamma_tau(self, mu: float) -> float:
        """Moriya mass Γ_τ of the spin channels from the local static sum rule (_moriya_sum_rule), the zero-frequency form of the bosonic self-consistency of
        extended DMFT (the q average of the lattice χ equals the local χ) with a scalar mass as in the Moriya λ correction of the ladder DΓA:
            ⟨Tr[(K(q) + Γ)⁻¹]⟩_q = ¼ Σ_K Tr χ̃_c(K),   χ_c(K) = (χ_ED(K)⁻¹ − J(K))⁻¹.
        Left: the RPA of the 12 spin channels in the unit operator metric, K(q) = χ̃0⁻¹ − J̃(q) (_moriya_K; J with the cluster vertex I(q)), in the paramagnet
        (M = Q = 0) on the _MORIYA_Q_N² q mesh; the trace is D4h invariant, so only the irreducible wedge is computed, with its multiplicities. Right: the local
        static susceptibility of the periodic 2×2 cluster (cluster_correction['chi_ed'] at its four momenta), with the exchange the d-only cluster lacks
        (J of _lattice_exchange) added at the RPA level as on the lattice. kT·Tr χ_loc is the classical local fluctuation amplitude: the RPA may move it in q
        but not exceed the cluster's. Like every cluster quantity the right side is taken at the model kT (the renormalisation is not rebuilt in a
        temperature scan); the left side is at self.kT."""
        cache = self.__dict__.setdefault('_moriya_cache', {})
        key = round(float(self.kT), 10)
        if key in cache:
            self._moriya_info = cache[key]
            return float(cache[key]['Gamma_tau'])

        Q0 = 0.0
        M0 = np.zeros(_N_MOM, dtype=float)
        D0 = np.zeros(_N_DELTA, dtype=complex)
        X0 = np.zeros(_N_QUAD67, dtype=complex)
        mu0, _ = self._find_mu_for_density(M0, Q0, D0, X0, mu)
        gram = self.p.spin_exchange_gram
        n_spin = _N_RPA_SPIN_CHANNELS

        E_k_cache = self._get_chi0_norm_cache(M0, Q0, X0, mu0, self._get_vbdg())
        n_q = min(_MORIYA_Q_N, _NK)
        wedge = {}
        for ix in range(n_q):
            for iy in range(n_q):
                rep = tuple(sorted((min(ix, n_q - ix), min(iy, n_q - iy))))
                wedge[rep] = wedge.get(rep, 0) + 1
        K_q = []
        for ix, iy in wedge:
            rp = self._rpa_closure(M0, Q0, D0, X0, mu0, 2.0 * np.pi * np.array([ix, iy]) / n_q, 0.0, 0.0, E_k_cache, mechanical=False)
            K_q.append(_moriya_K(rp['chi0_spin_bare'], rp['J_q'], gram))
            if 2 * ix == n_q and 2 * iy == n_q:
                chi0_Q, J_Q = rp['chi0_spin_bare'], rp['J_q']
        weights = np.array(list(wedge.values()), dtype=float) / n_q ** 2

        g_isqrt = _gram_sqrt(gram)[1]
        chi_ed = self.p.renorm.cluster_correction['chi_ed']
        chi_c = [np.linalg.inv(np.linalg.inv(chi_ed[name][:n_spin, :n_spin]) - self.p._lattice_exchange(*self.p.exchange_tensors_rpa(0.0), *mom)) for name, mom in _TORUS_MOMENTA.items()]
        target = float(np.mean([np.trace(g_isqrt @ chi_k @ g_isqrt) for chi_k in chi_c]))
        Gamma_tau, edge = _moriya_sum_rule(K_q, weights, target)
        stoner = [float(np.max(np.linalg.eigvals(J_Q @ _moriya_damp_matrix(chi0_Q, gram, mass, n_spin)).real)) for mass in (0.0, Gamma_tau)]
        info = {'target': target, 'Gamma_edge': edge, 'stoner_pi': tuple(stoner), 'Gamma_tau': Gamma_tau, 'n_q': len(K_q)}
        cache[key] = info
        self._moriya_info = info
        return float(Gamma_tau)

    def preflight_report(self, M: np.ndarray, Q: float, Delta_vec: np.ndarray, Quad67: np.ndarray, mu: float, mu0: float, tx_bare: float, ty_bare: float, J_eff: float, Gamma_tau: float, F_cluster: dict, E_k_cache: tuple, vertex_cache: dict):
        params = self.p
        omega0_bare = self.p.omega0
        ren    = params.renorm
        t_eff  = self.p.renorm.g_t * self.p.hopping_scale(Q)
        J_over_t0 = params.exchange_channels(0.0)[0][0] / params.t0
        dCF_over_teff   = ren.Delta_CF / max(t_eff, _MATH_EPS)
        U_over_t0       = params.U_dd / max(params.t0, _MATH_EPS)
        omega_over_teff = omega0_bare / max(t_eff, _MATH_EPS)
        omega_over_dCF  = omega0_bare / max(ren.Delta_CF, _MATH_EPS)
        dB1g_over_dCF   = abs(params.Delta_B1g_static) / max(ren.Delta_CF, _MATH_EPS)
        kTc_over_teff   = _TC_TARGET_K / _EV_TO_K / max(t_eff, _MATH_EPS)
        g7split_over_kT = abs(ren.g7split) / max(params.kT, _MATH_EPS)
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
            f"U_dd/t0={U_over_t0:.1f} outside [5, 20] — {'weak coupling, no Mott' if U_over_t0 < 5.0 else 'large-U slave-boson regime; itinerant coherence reduced'}"))
        _scf_log("PREFLIGHT", "  " + _flag(
            J_over_t0 < 1.0,
            f"J_A1g/t0={J_over_t0:.2f} < 1 — itinerant BdG valid (cuprate range)",
            f"J_A1g/t0={J_over_t0:.2f} ≥ 1 — strong superexchange (needed by SC-triggered JT); itinerant BdG marginal"))
        _scf_log("PREFLIGHT", "  " + _flag(
            (not _omega_suppressed) and omega_over_teff < 0.5,
            f"ω₀/t_eff={omega_over_teff:.2f} < 0.5 — adiabatic (static Q valid)",
            (f"ω₀≈{omega0_bare*1e3:.2f} meV — RPA phonon instability (χ_QQ has absorbed K_lattice); static-Q at spontaneous-JT edge"
            if _omega_suppressed else
            f"ω₀/t_eff={omega_over_teff:.2f} ≥ 0.5 — non-adiabatic phonon: Q is the static q = 0 distortion, the Cooper channel carries the retarded phonon line (r_ph={vertex_cache['pair_kernel_rpa']['r_ph']:.2f})")))
        _scf_log("PREFLIGHT", "  " + _flag(
            dCF_over_teff < 2.0,
            f"Δ_CF/t_eff={dCF_over_teff:.2f} < 2 — Γ7a inside the coherent band",
            f"Δ_CF/t_eff={dCF_over_teff:.2f} ≥ 2 — Γ7a near band edge, JT channel weakened"))
        _scf_log("PREFLIGHT", "  " + _flag(
            g7split_over_kT > 2.0,
            f"Γ7split/kT={g7split_over_kT:.1f} > 2 — Γ7a/Γ7b resolved",
            f"Γ7split/kT={g7split_over_kT:.1f} ≤ 2 — Γ7a/Γ7b thermally mixed (Boltzmann factor {np.exp(-g7split_over_kT):.2f}); the B1g partner of Γ6 is still Γ7a by symmetry"))
        _scf_log("PREFLIGHT", "  " + _flag(
            dB1g_over_dCF < 0.1,
            f"Δ_B1g/Δ_CF={dB1g_over_dCF:.2e} < 0.1 — D4h good approximation",
            f"Δ_B1g/Δ_CF={dB1g_over_dCF:.2e} ≥ 0.1 — static B1g breaks D4h, mechanism modified"))
        _scf_log("PREFLIGHT", "  " + _flag(
            kTc_over_teff < 0.5,
            f"kTc/t_eff={kTc_over_teff:.2f} < 0.5 — Tc below coherence scale",
            f"kTc/t_eff={kTc_over_teff:.2f} ≥ 0.5 — target Tc above mean-field BdG scale: MF Tc is a lower bound, λ_lin_max is the real indicator"))
        
        mor = self._moriya_info
        _scf_log("MORIYA", f"  local sum rule ⟨Tr χ̃⟩ = {mor['target']:.4f} 1/eV (2×2 cluster + J); Γ_edge={mor['Gamma_edge']*1e3:+.2f} meV; Γ_τ={Gamma_tau*1e3:.2f} meV; "
                            f"λmax^RPA(π,π) {mor['stoner_pi'][0]:.3f} → {mor['stoner_pi'][1]:.3f} with Γ_τ")

        total_n = np.sum(self._compute_orbital_densities(*E_k_cache))
        b1g_ratio = float(np.linalg.norm(self.B1g_offdiag)) / max(float(np.linalg.norm(np.diag(self.B1g_op))), _MATH_EPS)
        b1g_weight = float(b1g_ratio / (1.0 + b1g_ratio))
        _w_fs = np.einsum('k,kc->c', vertex_cache['fs_weights'], vertex_cache['fs_doublet_weights'])
        _w_fs = _w_fs / max(_w_fs.sum(), _MATH_EPS)
        _delta_B1g = self._eval_B1g_and_kweights_at_Q(M, Q, Delta_vec, Quad67, mu)[0] \
                    - self._eval_B1g_and_kweights_at_Q(M, Q, np.zeros(_N_DELTA, dtype=complex), Quad67, mu0)[0]
        _doublet_tag = ('mixed local-doublet composition' if 0.5 < _w_fs[0] <= 0.85
                        else 'Γ6-dominated local-doublet composition' if _w_fs[0] > 0.85
                        else 'Γ7-dominated local-doublet composition')
        _scf_log("PREFLIGHT", f"renormalisation: {ren.summary()}")
        _scf_log("PREFLIGHT",
            f"state: δ={self.p.target_doping:.4f}  n={total_n:.6f} (target {1.0 - self.p.target_doping:.6f})  "
            f"b1g_weight={b1g_weight:.4f} [{'SC-triggered only' if b1g_weight > 0.90 else 'partial D2h mixing'}]  "
            f"β={self.p.wave_function_weight(tx_bare, ty_bare):.3f}  δB1g(Δ)={_delta_B1g:+.4f}")
        _scf_log("PREFLIGHT",
            f"state: E_F doublet Γ6={_w_fs[0]:.2f} Γ7a={_w_fs[1]:.2f} Γ7b={_w_fs[2]:.2f}  [{_doublet_tag}]")

        # ── 4. ⟨B1g⟩ cluster-vs-BdG benchmark (single line) ───────────────
        _B1g_exp = self._eval_B1g_and_kweights_at_Q(M, Q, np.zeros(_N_DELTA, dtype=complex), Quad67, mu0)[0]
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
        h_afm_M0  = float((self.p._exchange_J_q(Q, np.pi, np.pi) @ np.asarray(M, dtype=float))[0] * _s_ax_amp[0])
        h_Sint_M0 = float((self.p._exchange_J_q(Q, np.pi, np.pi) @ np.asarray(M, dtype=float))[_I_M_INT] * np.max(np.abs(np.linalg.eigvalsh(self.p.M_ops[_I_M_INT]))))      # Weiss field on the interdoublet S^{M_axis}
        _h_over_halfBW = h_afm_M0 / (_Z * t_eff)
        _h_over_dCF    = h_afm_M0 / abs(ren.Delta_CF)
        _kappa_over_dCF = float(np.max(np.abs(self.p.kappa_cross))) / abs(ren.Delta_CF)
        _scf_log("PREFLIGHT",
            f"h_afm={h_afm_M0*1e3:.1f} meV  h_Sint={h_Sint_M0*1e3:.1f} meV  h_afm/(Z·t_eff)={_h_over_halfBW:.2f} [{'metallic AFM' if _h_over_halfBW < 1.0 else 'marginal/insulating'}]  "
            f"h_afm/Δ_CF={_h_over_dCF:.2f} [{'not marginal' if _h_over_dCF < 0.6 else 'level-crossing proximity'}]  "
            f"κ_B1g/Δ_CF={_kappa_over_dCF:.3f} [{'perturbative' if _kappa_over_dCF < 0.4 else 'Löwdin estimate biased'}]")
        
        K_full = self.compute_full_relaxed_stiffness(M, Q, Delta_vec, Quad67, mu, F_cluster['V_JT_corr'], 0.0, vertex_cache=vertex_cache)
        _scf_log("PREFLIGHT",
            f"state: M₀={np.array2string(M, precision=4)}  |Δ|₂={float(np.linalg.norm(np.abs(Delta_vec))):.4e}  "
            f"λ_FS,proj(RISB)={vertex_cache['lambda_lin_max']:.3f}  λ_FS,bare(covered)={vertex_cache['lambda_lin_max_FS']:.3f}  λ_FS,bare(all)={vertex_cache['lambda_lin_max_all']:.3f} ")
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
        a = np.eye(3)[('x', 'y', 'z').index(self.p.renorm.neel_axis)]
        flips = float(np.dot(2.0 * np.dot(a, n) * n - a, a)) < 0.0
        return np.kron(_SIGMA_X if flips else np.eye(2), U6)

    def _mode_label(self, psi: np.ndarray) -> str:
        """Pair sector of a gap mode, its D4h irrep where σd acts within the sector (by the measured σd parity; 'mixed' where C4 is broken) and its largest component."""
        sym = self._pair_symmetry()
        i_max = int(np.argmax(np.abs(psi)))
        key = tuple(int(c) for c in sym['chars'][i_max])
        irrep = ''
        if key[1] == key[2] and sym['sd'] is not None:
            even, odd = (float(np.linalg.norm(psi + sign * (sym['sd'] @ psi))) for sign in (1.0, -1.0))
            names = _SECTOR_D4H[key]
            irrep = f" {names[0]}" if odd < 1e-2 * even else f" {names[1]}" if even < 1e-2 * odd else f" mixed ({names[0]} {even ** 2 / (even ** 2 + odd ** 2):.0%})"
        return f"{_pair_sector_label(key)}:{irrep} [{_PAIR_BASIS_NAMES[i_max]}]"

    def _moment_keeps_c4(self, M: np.ndarray) -> bool:
        """The magnetic normal state keeps C4 and σd: a Néel moment along z, or none above the SCF tolerance (an in-plane one breaks them; the axis alone does not)."""
        return self.p.renorm.neel_axis == 'z' or float(np.max(np.abs(M))) < self.p.tol

    def _pair_symmetry(self) -> Dict[str, Any]:
        """Characters of the complete fixed-orbital pair matrices."""
        cached = getattr(self, '_pair_sym', None)
        if cached is not None:
            return cached
        templates = _pairing_templates_cached()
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
        b1g_basis = np.all(chars == (1, 1, 1), axis=1)          # basis elements whose complete pair function is B1g
        if sd is not None:
            b1g_basis &= np.sum(np.abs(0.5 * (np.eye(len(harm)) - sd)) ** 2, axis=0) > 0.5
        self._pair_sym = {
            'templates': templates, 'X': X, 'harm': harm, 'parity': parity,
            'chars': chars, 'cols': cols, 'branch_cols': branch_cols, 'branch_channel_sector': channel_sector,
            'class': np.asarray(cls, dtype=int), 'sd': sd, 'sd_residual': sd_residual, 'b1g_basis': b1g_basis,
        }
        return self._pair_sym

    def gap_irrep_parts(self, Delta_vec: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """A1g and B1g components of Δ: its (p,mx,my) = (+,+,+) sector split by σ_d (even: A1g, odd: B1g)."""
        sym = self._pair_symmetry()
        sector = np.where(np.all(sym['chars'] == (1, 1, 1), axis=1), Delta_vec, 0.0)
        mirrored = sym['sd'] @ sector
        return 0.5 * (sector + mirrored), 0.5 * (sector - mirrored)

    def gap_irrep_weights(self, Delta_vec: np.ndarray) -> Dict[str, float]:
        """Share of |Δ|² in each D4h irrep of the complete pair function (internal pair matrix × form factor; the form factor alone does not fix it)."""
        sym = self._pair_symmetry()
        D = np.asarray(Delta_vec, dtype=complex).reshape(-1)
        out: Dict[str, float] = {}
        for key in _PAIR_SECTORS:
            sector = np.where(np.all(sym['chars'] == key, axis=1), D, 0.0)
            names = _SECTOR_D4H[key]
            if key[1] == key[2] and sym['sd'] is not None:
                mirrored = sym['sd'] @ sector
                parts = ((names[0], 0.5 * (sector + mirrored)), (names[1], 0.5 * (sector - mirrored)))
            else:
                parts = (('/'.join(dict.fromkeys(names)), sector),)
            for name, v in parts:
                out[name] = out.get(name, 0.0) + float(np.vdot(v, v).real)
        total = max(sum(out.values()), 1e-300)
        return {name: w / total for name, w in out.items()}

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

    def _fs_pair_basis(self, h_x: np.ndarray, bands_x: np.ndarray, orb: Dict[str, Any], k_x: np.ndarray):
        """Complete 2g-dimensional normal-state frames and the complete pair bases of every FS row.

        Degenerate groups are made from neighbour LINKS; every row of a group receives the same frame. The group's pair space H_G ⊗ H_G
        (d² components) is carried by the lowest band row of the group present in the sample at that k (k_x: grid index of every row;
        ncomp = d²); its other rows carry none (ncomp = 0), so a multiplet enters the kernel once, with the weight of one band — the same
        weight a resolved Kramers doublet has — however many of its bands the FS sample holds.
        """
        r = np.asarray(orb['reps'], dtype=int)
        bands_rep = np.asarray(bands_x, dtype=int)[r]
        if len(r) == 0:
            W = np.zeros((0, 2 * _N_ORB, 2 * _N_ORB), dtype=complex)
            empty = np.zeros((0, 4, 2, 2), dtype=complex)
            return W, [np.eye(2 * _N_ORB, dtype=complex)], {'sigma': empty.copy(), 'pair': empty.copy(), 'left': empty.copy(), 'size': np.zeros(0, dtype=int),
                                                            'ncomp': np.zeros(0, dtype=int), 'parity': np.zeros((0, 4), dtype=int)}

        E, V = np.linalg.eigh(np.asarray(h_x)[r])
        pair_e = E.reshape(len(r), _N_BAND_GAP, 2).mean(axis=2)
        links = _degenerate_links(pair_e)
        groups = _degenerate_band_groups(links)

        W_rep = np.zeros((len(r), 2 * _N_ORB, 2 * _N_ORB), dtype=complex)
        group_size_rep = np.empty(len(r), dtype=int)
        group_rep = []
        for ir, b in enumerate(bands_rep):
            group = next(group for group in groups[ir] if int(b) in group)
            ids = np.asarray([2 * ib + j for ib in group for j in (0, 1)], dtype=int)
            d = int(len(ids))
            W_rep[ir, :, :d] = V[ir][:, ids] if d == 2 else _kramers_frame(V[ir][:, ids])
            group_size_rep[ir] = d
            group_rep.append(group)
        lowest: Dict[tuple, int] = {}
        for x in range(len(bands_x)):
            key = (int(k_x[x]), group_rep[orb['rep_of'][x]])
            lowest[key] = min(lowest.get(key, _N_BAND_GAP), int(bands_x[x]))
        leader = np.array([int(bands_x[x]) == lowest[(int(k_x[x]), group_rep[orb['rep_of'][x]])] for x in range(len(bands_x))], dtype=bool)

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
        ncomp = np.where(leader, group_sizes ** 2, 0)
        if np.any(ncomp != ncomp[orb['reps']][orb['rep_of']]):
            raise RuntimeError('the carrier row of a multiplet is not invariant on its mirror orbit')
        d_max, c_max = int(group_sizes.max()), int(max(4, ncomp.max()))
        sigma = np.zeros((len(W), c_max, d_max, d_max), dtype=complex)
        pair = np.zeros_like(sigma)
        left = np.zeros_like(sigma)
        parity = np.zeros((len(W), c_max), dtype=int)
        for i, d in enumerate(group_sizes):
            if ncomp[i]:
                sigma_i, pair_i, left_i, parity_i = _multiplet_pair_spin_basis(W[i, :, :int(d)], tau_candidates)
                c = len(parity_i)
                sigma[i, :c, :int(d), :int(d)] = sigma_i
                pair[i, :c, :int(d), :int(d)] = pair_i
                left[i, :c, :int(d), :int(d)] = left_i
                parity[i, :c] = parity_i
        pair_data = {'sigma': sigma, 'pair': pair, 'left': left, 'size': group_sizes, 'ncomp': ncomp, 'parity': parity}
        return W, G, pair_data

    def _cooper_interaction_q(self, h: np.ndarray, dH: np.ndarray, Q: float, Gamma_tau: float, V_JT_corr: float, V_cap: float) -> Tuple[np.ndarray, Dict[str, Any]]:
        """Static Cooper interaction C(q) = U + U χ_RPA U on the full q grid, (_NK, _NK, 13, 13): the 12 spin channels and the JT vertex (on q + (π, π)),
        capped at the operator norm ‖C(q)‖₂ ≤ 2·V_cap. χ_RPA = χ₀(1 − (J + I)χ₀)⁻¹ is the relaxed RISB response with the exchange; the vertices of C are
        J + I_s, I_s = _screened_vertex(I, U_HF) (U_HF = spin_vertex_bare, the Hartree–Fock vertex of the RISB interaction), at first order without the zone
        average of I_s (I_pp is the local Cooper vertex). One interaction for the FS rows (_pair_kernel_rows) and the library vertex (_library_pair_vertex)."""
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
        Jx, Jy = self.p.exchange_tensors_rpa(Q)
        q = q_idx * (2.0 * np.pi / _NK)
        cx, cy = np.cos(q[:, 0]), np.cos(q[:, 1])
        J = -2.0 * (cx[:, None, None] * Jx[None] + cy[:, None, None] * Jy[None])
        J_ex = 0.5 * (J + J.swapaxes(1, 2)) + self.p._far_exchange(q[:, 0], q[:, 1])
        J = J_ex + self.p.renorm.spin_vertex_q(q[:, 0], q[:, 1])                 # with the local spin vertex of the embedding: χ_RPA = the relaxed RISB response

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
        # Cooper channel: V_JT_corr = V_irr + g²/K; the phonon line g²/K is retarded (r_ph), the electronic irreducible V_irr is not; no local B1g vertex (mechanical channel)
        r_ph = _phonon_retardation(self.kT, self.p.omega0, float(np.max(np.abs(E))))
        U_QQ = V_JT_corr - (1.0 - r_ph) * self.g_JT_bare ** 2 / self._K_bare
        U_rpa[:, _N_RPA_SPIN_CHANNELS, _N_RPA_SPIN_CHANNELS] = U_QQ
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
            _scf_log('RPA-KERNEL-WARN', f"normal-state pairing kernel regularised: raw λmax^RPA={stoner:.4f} at q={q_max.tolist()}, global χ₀ scale={chi_scale:.4f}, capped λmax^RPA={stoner_cap:.4f}; this continuation kernel is not a physical normal-state instability kernel")
        pair_rpa_info = {'stoner_raw': float(stoner), 'chi0_scale': float(chi_scale), 'q_max': q_max.copy(), 'regularised': bool(chi_scale < 1.0), 'r_ph': r_ph, 'U_QQ': float(U_QQ)}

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

        # the vertices of C: exchange + the local vertex bounded by the bare one (_screened_vertex: I where it is below U_HF, U_HF where I would exceed it,
        # I ∝ 1/χ in a nearly empty doublet); first order without its zone average (on site, I_pp replaces it in the Cooper channel)
        I_s = _screened_vertex(J - J_ex, self.p.renorm.spin_vertex_bare)
        mult = np.where((q_idx == 0) | (q_idx == _HALF_NK), 1.0, 2.0).prod(axis=1) / _NK ** 2
        U_leg = U_rpa.copy()
        U_leg[:, :_N_RPA_SPIN_CHANNELS, :_N_RPA_SPIN_CHANNELS] = J_ex + I_s
        U_first = U_leg.copy()
        U_first[:, :_N_RPA_SPIN_CHANNELS, :_N_RPA_SPIN_CHANNELS] -= np.einsum('q,qab->ab', mult, I_s)
        C_half = U_first + U_leg @ chiR @ U_leg
        C_half = 0.5 * (C_half + C_half.swapaxes(1, 2))
        cap = np.minimum(1.0, 2.0 * V_cap / np.maximum(np.linalg.norm(C_half, ord=2, axis=(1, 2)), 1e-300))
        C_half *= cap[:, None, None]
        pair_rpa_info['V_cap_scale'] = float(cap.min())
        C_half = C_half.reshape(_HALF_NK + 1, _HALF_NK + 1, _N_RPA_SPIN_CHANNELS + 1, _N_RPA_SPIN_CHANNELS + 1)
        fold = np.minimum(np.arange(_NK), _NK - np.arange(_NK))

        # Full-grid C(q)=U+U chi_RPA U with the Q vertex on q+(pi,pi).
        C_q = C_half[fold[:, None], fold[None, :]].copy()
        sx = np.concatenate((np.repeat([-1.0, 1.0, -1.0], _N_PAIR_SECTORS), [-1.0, 1.0, -1.0], [-1.0 if self.p.renorm.neel_axis in ('x', 'z') else 1.0]))
        sy = np.concatenate((np.repeat([1.0, -1.0, -1.0], _N_PAIR_SECTORS), [1.0, -1.0, -1.0], [-1.0 if self.p.renorm.neel_axis in ('y', 'z') else 1.0]))
        C_q[_HALF_NK + 1:] *= np.outer(sx, sx)
        C_q[:, _HALF_NK + 1:] *= np.outer(sy, sy)
        return C_q, pair_rpa_info

    def _pair_kernel_rows(self, C_q: np.ndarray, dH: np.ndarray, group_frames: np.ndarray, pair_data: Dict[str, Any], grid_x: np.ndarray, orb: Dict[str, Any], probe_pairs: Optional[list] = None) -> Tuple[Dict[str, Any], Dict[str, Any]]:
        """Cooper vertex of C(q) (_cooper_interaction_q) on the FS rows: {'d2': (3, n_rep, n_x, 10) singlet + triplet blocks of resolved doublet pairs (spin, JT, cross),
        'multi': {(rep, row): (3, c_r, c_x)} complete pair-space blocks of every pair touching a multiplet}. probe_pairs: also return the complete-space
        block of these (rep, row) pairs in the second dict (tests: on resolved pairs it must equal the 'd2' entry)."""
        group_sizes = np.asarray(pair_data['size'], dtype=int)
        dH_x = dH[grid_x]
        tz = np.repeat([1.0, -1.0], _N_ORB)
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
                    Cq = C_q[(sign * ix[None, :] - r_ix + n * _HALF_NK) % _NK,
                        (sign * iy[None, :] - r_iy + n * _HALF_NK) % _NK]
                    Z = Mn.swapaxes(2, 3) @ (Cq @ Mc)
                    Z_spin = Mn[:, :, :_N_RPA_SPIN_CHANNELS].swapaxes(2, 3) @ (Cq[:, :, :_N_RPA_SPIN_CHANNELS, :_N_RPA_SPIN_CHANNELS] @ Mc[:, :, :_N_RPA_SPIN_CHANNELS])
                    Z_QQ = Cq[:, :, _N_RPA_SPIN_CHANNELS, _N_RPA_SPIN_CHANNELS, None, None] * (Mn[:, :, _N_RPA_SPIN_CHANNELS, :, None] * Mc[:, :, _N_RPA_SPIN_CHANNELS, None, :])

                    for part, Zp in enumerate((Z_spin, Z_QQ, Z - Z_spin - Z_QQ)):
                        # n=0 direct (normal), n=1 AFM-umklapp; retain the original Cooper-pair 1/2.
                        K = (0.5 if n == 1 else -0.5) * (Zp.reshape(nc, n_x, 16) @ T10.T)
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

        # A pair touching an unresolved multiplet keeps the complete pair spaces of both legs: a (d_r² × d_x²) block, even/odd (Pauli) components only.
        ncomp, parity = np.asarray(pair_data['ncomp'], dtype=int), pair_data['parity']
        multi = {}

        def block(ir, ixx):
            row_r = int(reps[ir])
            dr, dx, cr, cx = int(group_sizes[row_r]), int(group_sizes[ixx]), int(ncomp[row_r]), int(ncomp[ixx])
            Wr = group_frames[row_r, :, :dr]
            Wx = group_frames[ixx, :, :dx]
            Uh_full = Wr.conj().T
            Ls_full = np.einsum('ai,cij->caj', Uh_full, Tspin, optimize=True)
            LQ_full = Uh_full @ dH_x[row_r]
            dUx_full = dH_x[ixx] @ Wx
            Arow = pair_data['left'][row_r, :cr, :dr, :dr]
            Sx = pair_data['sigma'][ixx, :cx, :dx, :dx]
            same = parity[row_r, :cr, None] == parity[ixx, None, :cx]
            odd = same & (parity[row_r, :cr, None] < 0)
            rix, riy = int(ix[row_r]), int(iy[row_r])
            xix, xiy = int(ix[ixx]), int(iy[ixx])
            K = np.zeros((3, cr, cx), dtype=complex)
            for n in (0, 1):
                Lsn = Ls_full if n == 0 else Ls_full * tz[None, None, :]
                Mspin = np.einsum('caj,jb->cab', Lsn, Wx, optimize=True)
                if n == 0:
                    MQ = 0.5 * ((LQ_full * tz[None, :]) @ Wx + (Uh_full * tz[None, :]) @ dUx_full) / self.g_JT_bare
                else:
                    MQ = 0.5 * (LQ_full @ Wx + Uh_full @ dUx_full) / self.g_JT_bare
                Mflat = np.concatenate((Mspin, MQ[None]), axis=0).reshape(_N_RPA_SPIN_CHANNELS + 1, dr * dx)
                Mspin_flat = Mspin.reshape(_N_RPA_SPIN_CHANNELS, dr * dx)
                mq = MQ.reshape(-1)
                for sign in (1, -1):
                    Cq = C_q[(sign * xix - rix + n * _HALF_NK) % _NK, (sign * xiy - riy + n * _HALF_NK) % _NK]
                    Z = Mflat.T @ (Cq @ Mflat.conj())
                    Zspin = Mspin_flat.T @ (Cq[:_N_RPA_SPIN_CHANNELS, :_N_RPA_SPIN_CHANNELS] @ Mspin_flat.conj())
                    Zqq = Cq[_N_RPA_SPIN_CHANNELS, _N_RPA_SPIN_CHANNELS] * np.outer(mq, mq.conj())
                    for part, Zp in enumerate((Zspin, Zqq, Z - Zspin - Zqq)):
                        Kab = (0.5 if n == 1 else -0.5) * np.einsum('aki,bjl,ijkl->ab', Arow, Sx, Zp.reshape(dr, dx, dr, dx), optimize=True)
                        K[part] += np.where(same, np.where(odd, float(sign), 1.0) * Kab, 0.0)
            return K

        rows_live = np.flatnonzero(ncomp > 0)
        pairs = [(int(ir), int(ixx)) for ir in np.flatnonzero((group_sizes[reps] > 2) & (ncomp[reps] > 0)) for ixx in rows_live]
        pairs.extend((int(ir), int(ixx)) for ir in np.flatnonzero(group_sizes[reps] == 2) for ixx in rows_live if group_sizes[ixx] > 2)
        for ir, ixx in pairs:
            multi[(ir, ixx)] = block(ir, ixx)
        probe = {(int(ir), int(ixx)): block(int(ir), int(ixx)).real for ir, ixx in (probe_pairs or ())}

        imag = max([float(np.max(np.abs(acc.imag), initial=0.0))] + [float(np.max(np.abs(K.imag))) for K in multi.values()])
        scale = max([float(np.max(np.abs(acc.real), initial=0.0))] + [float(np.max(np.abs(K.real))) for K in multi.values()] + [1e-300])
        if imag > 1e-7 * scale:
            raise RuntimeError(f'band-basis pairing vertex is not real in the Kramers gauge (imag/real={imag/scale:.3e})')
        return {'d2': acc.real, 'multi': {k: K.real for k, K in multi.items()}}, probe

    def _library_pair_vertex(self, C_q: np.ndarray, dH: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Cooper vertex of the fixed-orbital pair library on the whole zone (no Fermi-surface deconvolution): (gram, vertex), each _N_DELTA × _N_DELTA (all orbital pair blocks jointly).

        Library function i of a block: D_i(k) = φ_h(k) T_i Θ_AF (the pair in operator form). The vertex of _pair_kernel_rows acts on it as
            K[D](k) = −Σ_k' w_k' Σ_μν C_μν(k' − k) O_μ D(k') O_ν†,   O = τ_μ (spin), O = ½(dH(k)·tz + tz·dH(k'))/g (JT),
        and gram_ij = ¼ Σ_k w_k Tr D_i† D_j, vertex_ij = ¼ Σ_k w_k Tr D_i† K[D_j]: the normalisation of the FS projection S, B of _solve_pair_sector
        (the T_Q fundamental domain is half of the zone, pair components carry Tr/2), so that V = gram⁺ vertex gram⁺ is the object the FS fit estimated.
        Domain and measure do not depend on T. Evaluated in real space: every leg is a short Fourier sum O(k_side) = Σ_s O_s e^{−i k_side·s} (harmonics, dH),
        C enters through C̃(R) = Σ_q w_q C(q) e^{iq·R}, and Σ_kk' w w C(k' − k) X(k) Y(k') = Σ_R C̃(R) X̌(R) Y̌(−R)."""
        n_grid, n_orb = _NK, 2 * _N_ORB
        tz = np.repeat([1.0, -1.0], _N_ORB)
        grid_sign = (-1.0) ** np.add.outer(np.arange(n_grid), np.arange(n_grid))

        def real_space(field: np.ndarray) -> np.ndarray:
            """Σ_k w_k field(k) e^{ik·R} on the R grid (field in k_points order)."""
            grid = np.swapaxes(field.reshape((n_grid, n_grid) + field.shape[1:]), 0, 1)
            return np.fft.ifft2(grid, axes=(0, 1)) * grid_sign.reshape((n_grid, n_grid) + (1,) * (field.ndim - 1))

        def support(field_R: np.ndarray) -> np.ndarray:
            mag = np.abs(field_R).reshape(n_grid, n_grid, -1).max(axis=2)
            return np.argwhere(mag > 1e-12 * mag.max())

        C_R = np.fft.ifft2(C_q, axes=(0, 1))
        phi_R = real_space(self.Phi_irrep_k)
        bond_lists = [support(phi_R[:, :, harmonic]) for harmonic in range(_N_IRREP)]
        bond = np.zeros((_N_IRREP, max(len(lst) for lst in bond_lists), 2), dtype=int)
        bond_amp = np.zeros(bond.shape[:2], dtype=complex)
        for harmonic, lst in enumerate(bond_lists):
            bond[harmonic, :len(lst)], bond_amp[harmonic, :len(lst)] = lst, phi_R[lst[:, 0], lst[:, 1], harmonic]

        # legs: spin τ_μ; JT ½ dH(k)·tz/g on the k side and ½ tz·dH(k')/g on the k' side, one entry per Fourier shift
        dH_R = real_space(dH) / self.g_JT_bare
        shifts = support(dH_R)
        dH_s = dH_R[shifts[:, 0], shifts[:, 1]]
        Tspin = np.stack([self.Tau_nambu_channels[ax][c][:n_orb, :n_orb] for ax in _SPIN_AXES for c in range(_N_PAIR_SECTORS)] + [self.S_inter_nambu[ax][:n_orb, :n_orb] for ax in _SPIN_AXES])
        leg_op = np.concatenate((Tspin, 0.5 * dH_s * tz, 0.5 * tz[:, None] * dH_s))
        leg_shift = np.concatenate((np.zeros((len(Tspin), 2), dtype=int), shifts, shifts))
        leg_on_kp = np.concatenate((np.zeros(len(Tspin) + len(shifts), dtype=bool), np.ones(len(shifts), dtype=bool)))
        leg_channel = np.concatenate((np.arange(len(Tspin)), np.full(2 * len(shifts), _N_RPA_SPIN_CHANNELS)))

        # cores T Θ of every (block, Kramers component, template); a harmonic enters only through its template (shared by harmonics of equal template) and its bonds
        n_flat = _N_GAP_BRANCHES * _N_PAIR_COMPONENTS
        flat = _pairing_templates_cached().reshape(n_flat, _N_IRREP, n_orb, n_orb)
        _, core_first, core_of = np.unique(flat.transpose(1, 0, 2, 3).reshape(_N_IRREP, -1), axis=0, return_index=True, return_inverse=True)
        core_of = core_of.ravel()
        core_rows = [np.flatnonzero(core_of == c) for c in range(len(core_first))]
        core = (flat[:, core_first] @ _THETA_AF).reshape(-1, n_orb, n_orb)
        core_dag = core.conj().swapaxes(-1, -2)

        # vertex_ij = −¼ Σ_{legs p, q} Σ Tr(M_i† P_p M_j Q_q) S^{μ_p ν_q}_{h_i h_j}(s, s'),  Q_q = (leg q)†,  s (s') the summed shifts of the k (k') side,
        # S(s, s') = Σ_R C̃_μν(R) φ̌_h(R − s) φ̌_h'(−R − s')
        left = np.einsum('kab,pbc->pkac', core_dag, leg_op, optimize=True).reshape(len(leg_op), len(core), -1)
        right = np.einsum('lab,qbc->qlca', core, leg_op.conj().swapaxes(-1, -2), optimize=True).reshape(len(leg_op), len(core), -1)
        leg_p, leg_q = (grid.ravel() for grid in np.meshgrid(np.arange(len(leg_op)), np.arange(len(leg_op)), indexing='ij'))
        shift_q = (-leg_shift) % n_grid
        on_k = (np.where(~leg_on_kp[leg_p, None], leg_shift[leg_p], 0) + np.where(~leg_on_kp[leg_q, None], shift_q[leg_q], 0)) % n_grid
        on_kp = (np.where(leg_on_kp[leg_p, None], leg_shift[leg_p], 0) + np.where(leg_on_kp[leg_q, None], shift_q[leg_q], 0)) % n_grid
        terms, term_of = np.unique(np.column_stack((on_k, on_kp, leg_channel[leg_p], leg_channel[leg_q])), axis=0, return_inverse=True)
        term_of = term_of.ravel()
        order = np.argsort(term_of, kind='stable')
        vertex_acc = np.zeros((n_flat, n_flat, _N_IRREP, _N_IRREP), dtype=complex)
        for lo in range(0, len(terms), 64):
            block = np.arange(lo, min(lo + 64, len(terms)))
            pairs = order[np.searchsorted(term_of[order], block[0]):np.searchsorted(term_of[order], block[-1], side='right')]
            trace = np.zeros((len(block), len(core), len(core)), dtype=complex)
            for sub in range(0, len(pairs), 64):
                chunk = pairs[sub:sub + 64]
                np.add.at(trace, term_of[chunk] - lo, left[leg_p[chunk]] @ right[leg_q[chunk]].swapaxes(-1, -2))
            trace = trace.reshape(len(block), n_flat, len(core_rows), n_flat, len(core_rows))
            shift_k, shift_kp, mu, nu = terms[block, 0:2], terms[block, 2:4], terms[block, 4], terms[block, 5]
            at_R = (bond[None] + shift_k[:, None, None]) % n_grid
            at_out = (-bond[None] - shift_k[:, None, None] - shift_kp[:, None, None]) % n_grid
            S_shift = np.einsum('hm,thm,thmg->thg', bond_amp, C_R[at_R[..., 0], at_R[..., 1], mu[:, None, None], nu[:, None, None]], phi_R[at_out[..., 0], at_out[..., 1]], optimize=True)
            for ca, rows_a in enumerate(core_rows):
                for cb, rows_b in enumerate(core_rows):
                    vertex_acc[:, :, rows_a[:, None], rows_b[None, :]] -= np.tensordot(trace[:, :, ca, :, cb], S_shift[:, rows_a][:, :, rows_b], axes=(0, 0))
        vertex = vertex_acc.transpose(0, 2, 1, 3).reshape(_N_DELTA, _N_DELTA) / 4.0
        core_gram = np.einsum('kab,lba->kl', core_dag, core, optimize=True).reshape(n_flat, len(core_rows), n_flat, len(core_rows))
        harmonic_gram = self.Phi_irrep_k.T @ (self.k_weights[:, None] * self.Phi_irrep_k)
        gram = core_gram[:, core_of][:, :, :, core_of] * harmonic_gram[None, :, None, :]
        return gram.reshape(_N_DELTA, _N_DELTA) / 4.0, vertex

    def _solve_pair_sector(self, key: tuple, acc: Dict[str, Any], group_frames: np.ndarray, pair_data: Dict[str, Any], G: List[np.ndarray], orb: Dict[str, Any], g_ch: np.ndarray, sd_exact: bool) -> Dict[str, Any]:
        """Solve one (p,mx,my) sector on the complete pair spaces of the FS rows.

        Every half-FS row carries its complete pair space in a flat component layout (4 components for a resolved Kramers doublet, d² for the
        leading row of a d-dimensional multiplet, none for its other rows; see _fs_pair_basis). Pauli keeps the even components for p = +1 and the
        odd ones for p = −1. Rows are reduced to mirror-orbit representatives; frames are transported exactly, so a row's components map to its
        representative's by the overlap of the two complete bases (Rx). g_ch: library amplitudes (all orbital pair blocks of the sector) in the same flat row layout.
        S, B: FS Gram and FS-projected vertex of the library (diagnostics; the vertex itself is _library_pair_vertex)."""
        p, mx, my = key
        reps, rep_of, W, orbit_size = orb['reps'], orb['rep_of'], orb['W'], orb['size']
        n_rep, n_x = len(reps), len(W)
        chi = np.array([1.0, mx, my, mx * my])
        phi = chi[orb['g_x']] * np.where(orb['s_x'] == 1, p, 1)
        sigma_basis, parity = pair_data['sigma'], pair_data['parity']
        group_sizes, nc = np.asarray(pair_data['size'], dtype=int), np.asarray(pair_data['ncomp'], dtype=int)
        off_x = np.concatenate(([0], np.cumsum(nc)))
        nc_r = nc[reps]
        off_r = np.concatenate(([0], np.cumsum(nc_r)))
        Nx, Nr = int(off_x[-1]), int(off_r[-1])
        comp_x = np.repeat(np.arange(n_x), nc)
        comp_r = np.repeat(np.arange(n_rep), nc_r)
        rep_in_x = np.concatenate([off_x[reps[r]] + np.arange(nc_r[r]) for r in range(n_rep)]).astype(int) if Nr else np.zeros(0, dtype=int)

        def adjoint(S, row_left, row_right):
            """Components of S σ_b(right) S† on σ_a(left): the complete-space image of a frame transport S."""
            d, cl, cr = int(group_sizes[row_left]), int(nc[row_left]), int(nc[row_right])
            return np.einsum('aij,jk,bkl,li->ab', sigma_basis[row_left, :cl, :d, :d], S, sigma_basis[row_right, :cr, :d, :d], S.conj().T, optimize=True).real / 2.0

        # kernel (3, Nr, Nx): resolved doublet pairs from the 10-component blocks, multiplet pairs from their complete blocks
        K = np.zeros((3, Nr, Nx), dtype=float)
        rd = np.flatnonzero(group_sizes[reps] == 2)
        xd = np.flatnonzero(group_sizes == 2)
        if rd.size and xd.size:
            a10 = acc['d2'][:, rd][:, :, xd]
            K[np.ix_(np.arange(3), off_r[rd], off_x[xd])] = a10[..., 0]
            for a in range(3):
                for b in range(3):
                    K[np.ix_(np.arange(3), off_r[rd] + 1 + a, off_x[xd] + 1 + b)] = a10[..., 1 + 3 * a + b]
            del a10
        for (ir, ixx), blk in acc['multi'].items():
            K[:, off_r[ir]:off_r[ir + 1], off_x[ixx]:off_x[ixx + 1]] += blk

        # row → representative component map P (Nx × Nr): P[x, rep(x)] = φ_x Rx[x],  Rx[x]_ab = Tr σ_a(x) σ_b(rep) / 2
        from scipy.sparse import csr_matrix
        pr, pc, pv = [], [], []
        for x in range(n_x):
            if nc[x]:
                rep_row = int(reps[rep_of[x]])
                Rxx = adjoint(np.eye(int(group_sizes[x]), dtype=complex), x, rep_row)
                pr.append(np.repeat(off_x[x] + np.arange(nc[x]), nc[x]))
                pc.append(np.tile(off_r[rep_of[x]] + np.arange(nc[x]), nc[x]))
                pv.append(phi[x] * Rxx.ravel())
        P = csr_matrix((np.concatenate(pv) if pv else np.zeros(0), (np.concatenate(pr) if pr else np.zeros(0, int), np.concatenate(pc) if pc else np.zeros(0, int))), shape=(Nx, Nr))

        # symmetry + Pauli projector of every representative; its +1 eigenvectors span the sector
        allowed = (parity[reps] == (1 if p > 0 else -1))
        zcols = []
        for ir, row in enumerate(reps):
            c = int(nc_r[ir])
            if not c or (p < 0 and orb['fixed'][row]):
                continue
            Pr, count = np.zeros((c, c)), 0
            for ig, Ug in enumerate(G):
                if orb['img'][ig, row] != row:
                    continue
                Wr = group_frames[row, :, :int(group_sizes[row])]
                Pr += chi[ig] * (p if orb['s'][ig, row] == 1 else 1) * adjoint(Wr.conj().T @ (Ug @ Wr), row, row)
                count += 1
            Pr /= max(count, 1)
            m = allowed[ir, :c].astype(float)
            pe, pv_ = np.linalg.eigh(0.5 * (Pr + Pr.T) * m[:, None] * m[None, :])
            for k in np.flatnonzero(pe > 0.5):
                col = np.zeros(Nr)
                col[off_r[ir]:off_r[ir + 1]] = pv_[:, k]
                zcols.append(col)
        Zbasis = np.stack(zcols, axis=1) if zcols else np.zeros((Nr, 0))

        def _reduce(Kpart):
            return np.asarray(Kpart @ P)

        A = _reduce(K.sum(axis=0))
        wr = orbit_size * W[reps]
        Lw = np.sqrt(wr)[comp_r]
        Rw = np.sqrt(W[reps] / orbit_size)[comp_r]
        H = Zbasis.T @ ((Lw[:, None] * A * Rw[None, :]) @ Zbasis)
        H = 0.5 * (H + H.T)
        out = {'lambda': np.nan, 'lambda2': np.nan,
               'sd': np.full(2, np.nan), 'sd_defect': np.nan, 'C': np.zeros(3),
               'live': np.zeros(g_ch.shape[-1], dtype=bool),
               'jt_lambda': 0.0, 'sd_jt': np.full(2, np.nan),
               'resolved': 0.0, 'deg': 0,
               'B': np.zeros((0, 0), dtype=complex), 'S': np.zeros((0, 0), dtype=complex),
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
        wr_c = wr[comp_r]
        positive_weight = wr_c > 1e-300
        W_c = W[comp_x]

        def _rep_amplitude(v):
            raw = Zbasis @ v
            amp = np.zeros_like(raw)
            amp[positive_weight] = raw[positive_weight] / np.sqrt(wr_c[positive_weight])
            return amp

        g_top = np.stack([_rep_amplitude(Vtop[:, i]) for i in range(d_top)])
        psi_top = [P @ g_top[i] for i in range(d_top)]
        out['C'] = np.asarray([[float((wr_c * g_top[i]) @ (K[j] @ (W_c * psi_top[i]))) for j in range(3)] for i in range(d_top)]).mean(axis=0)

        if sd_exact and mx == my and orb['swap'] is not None:
            y, sy = orb['swap']
            Usd = self._mirror_rep('swap')
            rho = rep_of[y]
            fac = np.sqrt(wr / wr[rho]) * np.where(sy == 1, p, 1) * phi[y]
            Tsd = np.zeros((Nr, Nr))
            for ir, row in enumerate(reps):
                yr = int(y[ir])
                if not nc_r[ir]:
                    continue
                Wr = group_frames[row, :, :int(group_sizes[row])]
                Wy = group_frames[yr, :, :int(group_sizes[yr])]
                Rsd = adjoint(Wr.conj().T @ (Usd @ Wy), row, yr) @ adjoint(np.eye(int(group_sizes[yr]), dtype=complex), yr, int(reps[rho[ir]]))
                Tsd[off_r[ir]:off_r[ir + 1], off_r[rho[ir]]:off_r[rho[ir] + 1]] = fac[ir] * Rsd
            Tsd = Zbasis.T @ Tsd @ Zbasis
            out['sd_defect'] = float(max(np.max(np.abs(Tsd @ Tsd - np.eye(len(Tsd)))),
                np.max(np.abs(Tsd @ H - H @ Tsd)) / max(float(np.max(np.abs(H))), 1e-300)))
            tw, tv = np.linalg.eigh(0.5 * (Tsd + Tsd.T))
            for i, sel in enumerate((tw > 0.0, tw < 0.0)):
                if np.any(sel):
                    out['sd'][i] = float(np.linalg.eigvalsh(tv[:, sel].T @ H @ tv[:, sel])[-1])

        Ajt = _reduce(K[1])
        Hjt = Zbasis.T @ ((Lw[:, None] * Ajt * Rw[None, :]) @ Zbasis)
        Hjt = 0.5 * (Hjt + Hjt.T)
        if Hjt.size:
            out['jt_lambda'] = float(np.linalg.eigvalsh(Hjt)[-1])
            if sd_exact and mx == my and orb['swap'] is not None:
                for i_sd, mask_sd in enumerate((tw > 0.0, tw < 0.0)):
                    if np.any(mask_sd):
                        out['sd_jt'][i_sd] = float(np.linalg.eigvalsh(tv[:, mask_sd].T @ Hjt @ tv[:, mask_sd])[-1])

        norm = 2.0 * np.einsum('c,cj->j', W_c, np.abs(g_ch) ** 2).real
        live = norm > 1e-12 * 2.0 * float(W.sum())
        out['live'] = live
        if not np.any(live):
            return out
        g = g_ch[:, live]
        S = 2.0 * (g.conj().T @ (W_c[:, None] * g))
        gr = wr_c[:, None] * g[rep_in_x]
        Wg = W_c[:, None] * g
        B = 2.0 * sum(gr.conj().T @ (K[j] @ Wg) for j in range(3))
        B = 0.5 * (B + B.conj().T)
        CP = 2.0 * (gr.conj().T @ g_top.T)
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
        out.update({'S': S, 'B': B, 'vraw': vraw, 'frac': frac, 'resolved': resolved,
                    'rank': int(rank)})
        return out

    def _fs_signed_pair_amplitudes(self, fs_pts: np.ndarray, fs_idx: np.ndarray, fs_band_idx: np.ndarray, fs_weights: np.ndarray, h_fs: np.ndarray) -> Tuple[Tuple[np.ndarray, np.ndarray], np.ndarray, Dict[str, Any], np.ndarray, List[np.ndarray], Dict[str, Any], Dict[str, Any]]:
        """Project the fixed orbital pair templates onto the complete pair spaces of the FS rows (flat component layout of _solve_pair_sector).

        Returns ((g_fs, g_fs_row), g_half, orb, frames, mirror frames, pair_data, psym): g_fs (N_comp, N_DELTA) are the amplitudes of every
        component of every FS row (row index g_fs_row; the −k partner carries the parity character), g_half (N_comp(half FS), N_DELTA)."""
        n_fs = len(fs_pts)
        psym = self._pair_symmetry()
        orb = self._fs_pair_orbits(fs_pts, fs_band_idx, fs_weights)
        H = orb['H']
        group_frames, G, pair_data = self._fs_pair_basis(h_fs[H], fs_band_idx[H], orb, fs_idx[H])
        nc = np.asarray(pair_data['ncomp'], dtype=int)
        off = np.concatenate(([0], np.cumsum(nc)))
        g_template = np.zeros((int(off[-1]), len(psym['X'])), dtype=complex)
        for x in np.flatnonzero(nc):
            d = int(pair_data['size'][x])
            frame = group_frames[x, :, :d]
            projected = _project_cooper_templates(frame, psym['X'], frame)
            g_template[off[x]:off[x + 1]] = np.einsum('aij,uij->au', pair_data['pair'][x, :nc[x], :d, :d].conj(), projected, optimize=True) / 2.0
        Phi_fs = _pairing_basis_matrix(fs_pts[:, 0], fs_pts[:, 1])
        g_template *= Phi_fs[H][np.repeat(np.arange(len(H)), nc)][:, psym['harm']]

        partner = np.asarray(orb['perm_inv'][H], dtype=int)
        half_of = np.full(n_fs, -1, dtype=int)
        half_of[H] = np.arange(len(H))
        half_of[partner] = np.arange(len(H))
        signed = np.isin(np.arange(n_fs), partner)
        nc_fs = nc[half_of]
        g_fs_row = np.repeat(np.arange(n_fs), nc_fs)
        src = np.concatenate([off[half_of[i]] + np.arange(nc_fs[i]) for i in range(n_fs)]).astype(int) if len(g_fs_row) else np.zeros(0, dtype=int)
        char = np.where(signed[g_fs_row][:, None], np.tile(psym['parity'].astype(float), 1)[None, :], 1.0)
        g_fs = g_template[src] * char
        return (g_fs, g_fs_row), g_template, orb, group_frames, G, pair_data, psym

    def _make_vertex_params(self, M: np.ndarray, Q: float, Delta_vec: np.ndarray, Quad67: np.ndarray, mu: float, Q_Eg2: float = 0.0, E_k_cache: tuple = None, vertex_cache: Optional[dict] = None, verbose: bool = False) -> Tuple[float, dict, float, float, float]:

        mu0, n_kspace0 = self._find_mu_for_density(M, Q, np.zeros(_N_DELTA, dtype=complex), Quad67, mu)
        tx_bare, ty_bare = self.p.effective_hopping_anisotropic(Q)

        F_cluster = self.compute_cluster_free_energy(M, Q, Delta_vec, Quad67, mu0, Q_Eg2, vertex_cache)
        V_JT_corr = F_cluster['V_JT_corr']
        mu_state, n_state = self._find_mu_for_density(M, Q, Delta_vec, Quad67, mu0)
        F_can = self._canonical_free_energy(M, Q, Delta_vec, Quad67, mu_state, V_JT_corr, Q_Eg2, vertex_cache, mu_n=(mu_state, n_state))
        J_eff = _m2_weighted_J(self.p._exchange_J_q(Q, np.pi, np.pi), M)
        V_cap = _RPA_V_CAP_ALPHA * max(_RPA_BW_FACTOR * self.p.renorm.g_t * self.p.hopping_scale(Q), J_eff)
        Gamma_tau = self._moriya_gamma_tau(mu0)
        if verbose:
            self.preflight_report(M, Q, Delta_vec, Quad67, mu, mu0, tx_bare, ty_bare, J_eff, Gamma_tau, F_cluster, E_k_cache, vertex_cache)
        return Gamma_tau, F_cluster, V_JT_corr, V_cap, F_can

    def compute_pairing_kernel_and_build_cache(self, M: np.ndarray, Q: float, Quad67: np.ndarray, mu: float, Gamma_tau: float, V_JT_corr: float, V_cap: float, det_afm_sc: float = 0.0) -> Dict:
        """Build the RPA-FS kernel in the fixed orbital pair basis.

        The common gap vector has 1584 fixed-orbital coordinates: six independent
        orbital pair blocks (G6-G7a, G6-G7b, G7a-G7b, G6-G6, G7a-G7a, G7b-G7b) × four Kramers-matrix components × 66
        harmonics. The vertex, the Cooper metric and the sector problems treat all orbital pair blocks jointly (no block-diagonal truncation),
        so they do not depend on how a degenerate doublet pair (Γ7a/Γ7b) is split. Pair symmetry is resolved by
        (p,mx,my), with the exact sigma_d action retained where C4 is unbroken.
        The vertex V_irrep is the whole-zone library projection (_library_pair_vertex), per sector; the FS rows give the sector spectra and seeds.
        """
        zD = np.zeros(_N_DELTA, dtype=complex)
        zQ = np.zeros(_N_QUAD67, dtype=complex)
        mu, _ = self._find_mu_for_density(M, Q, zD, zQ, mu)
        fs_pts, vF_arr, fs_idx, fs_band_idx, fs_weights = self._get_fs_points(M, Q, Quad67, mu, store_cache=True)
        if np.any((fs_band_idx < 0) | (fs_band_idx >= _N_BAND_GAP)):
            raise IndexError('FS normal-band index is outside the signed-energy band range')

        fs_closed_swap, *_ = _check_fs_closure(fs_pts, fs_weights, fs_band_idx)

        vbdg = self._get_vbdg()
        H0 = vbdg._build_H_stack(self.k_points, M, Q, zD, Quad67, mu, out=vbdg._H_stack).copy()

        h = H0[:, :2 * _N_ORB, :2 * _N_ORB].copy()
        dH_full = self._calc_dHdQ(M, Q, Quad67, mu)
        dH = dH_full[:, :2 * _N_ORB, :2 * _N_ORB].copy()

        # Keep the complete 2x2 projected Kramers pair matrices. In particular, a zero singlet component does not kill a pure-triplet odd channel.
        (g_fs, g_fs_row), g_half, orb, group_frames, mirror_frames, pair_data, psym = self._fs_signed_pair_amplitudes(fs_pts, fs_idx, fs_band_idx, fs_weights, h[fs_idx])

        # Full-BZ signed Kramers frames: normal-state orbital weights and unresolved rows of the thermal shell (below).
        frame_k, frame_m, xi_normal, band_info = _normal_band_frames_from_bdg(H0)

        # C(q)=U+U chi_RPA U; the final operator is the JT vertex at q+Q. FS rows: sector spectra and diagnostics; the library vertex: whole zone.
        H_half = np.asarray(orb['H'], dtype=int)
        C_q, pair_kernel_rpa = self._cooper_interaction_q(h, dH, Q, Gamma_tau, V_JT_corr, V_cap)
        acc, _ = self._pair_kernel_rows(C_q, dH, group_frames, pair_data, fs_idx[H_half], orb)
        library_gram, library_vertex = self._library_pair_vertex(C_q, dH)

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
            and self._moment_keeps_c4(M) and abs(Q) < _SYM_THRESH
            and abs(self.p.Delta_B1g_static) < _SYM_THRESH)

        # library vertex per sector (all orbital pair blocks of the sector jointly), then the quasi-particle legs A V A† and the on-site I_pp
        V_lib = np.zeros((_N_DELTA, _N_DELTA), dtype=complex)
        for cols in psym['cols']:
            if cols.size:
                sector = np.ix_(cols, cols)
                gram_pinv = _gram_factors(library_gram[sector])[0]
                V_lib[sector] = gram_pinv @ library_vertex[sector] @ gram_pinv
        V_irrep = self.p.renorm.at(M).scale_pair_vertex(0.5 * (V_lib + V_lib.conj().T))
        S_irrep = np.zeros_like(V_irrep)
        B_irrep = np.zeros_like(V_irrep)
        sector_lambda = np.full(n_sector, np.nan)
        sector_lambda2 = np.full_like(sector_lambda, np.nan)
        sector_lambda_full = np.full_like(sector_lambda, np.nan)
        sector_vraw = np.zeros((n_sector, _N_DELTA), dtype=complex)
        sector_frac = np.zeros((n_sector, _N_DELTA), dtype=float)
        sector_resolved = np.zeros(n_sector, dtype=float)
        sector_C = np.zeros((n_sector, 3), dtype=float)
        sector_jt_lambda = np.full(n_sector, np.nan)
        sector_sd_lambda = np.full((n_sector, 2), np.nan)
        sector_sd_jt = np.full_like(sector_sd_lambda, np.nan)
        sector_sd_defect = np.full(n_sector, np.nan)
        sector_deg = np.zeros(n_sector, dtype=int)
        sector_gram_rank = np.zeros(n_sector, dtype=int)

        for si, key in enumerate(_PAIR_SECTORS):
            cols = np.asarray(psym['cols'][si], dtype=int)
            result = self._solve_pair_sector(key, acc, group_frames, pair_data, mirror_frames, orb, g_half[:, cols], sd_exact)
            sector_deg[si] = result['deg']
            sector_gram_rank[si] = result['rank']
            sector_lambda_full[si] = result['lambda']
            sector_resolved[si] = result['resolved']
            sector_C[si] = result['C']
            sector_jt_lambda[si] = result['jt_lambda']
            sector_sd_lambda[si] = result['sd']
            sector_sd_jt[si] = result['sd_jt']
            sector_sd_defect[si] = result['sd_defect']

            live_cols = cols[np.asarray(result['live'], dtype=bool)]
            if live_cols.size:
                ix = np.ix_(live_cols, live_cols)
                S_irrep[ix] = result['S']
                B_irrep[ix] = result['B']
                se, su = np.linalg.eigh(0.5 * (result['S'] + result['S'].conj().T))
                keep = se > _GRAM_RCOND * max(float(se[-1]), _MATH_EPS)
                S_sqrt = (su[:, keep] * np.sqrt(se[keep])) @ su[:, keep].conj().T
                S_inv_sqrt = (su[:, keep] / np.sqrt(se[keep])) @ su[:, keep].conj().T
                K_eff = S_sqrt @ V_irrep[ix] @ S_sqrt
                K_eff = 0.5 * (K_eff + K_eff.conj().T)
                ew, ev = np.linalg.eigh(K_eff)
                sector_lambda[si] = float(ew[-1])
                sector_lambda2[si] = float(ew[-2]) if ew.size > 1 else np.nan
                mode = S_inv_sqrt @ ev[:, -1]
                mode /= max(float(np.abs(mode).sum()), 1e-300)
                sector_vraw[si, live_cols] = mode
                sector_frac[si, live_cols] = np.abs(mode)

        # Linearised gap map J = V N (N: the full-zone Cooper metric of compute_Tc_linearized_normal): spectrum and the preconditioner of its non-attractive modes
        cooper, _ = _full_bz_pair_cooper_gram(frame_k, frame_m, xi_normal, np.asarray(band_info['xi_minus_k'], dtype=float), np.asarray(band_info['degenerate_link_k'], dtype=bool),
                                              np.asarray(band_info['degenerate_link_minus_k'], dtype=bool), np.asarray(psym['templates'], dtype=complex), self.Phi_irrep_k, self.k_weights, float(self.kT))
        gap_preconditioner, gap_map_lam, gap_map_modes = _repulsive_preconditioner(V_irrep, cooper)

        # Every pair-symmetry sector is kept separate.  Triplet (p=-1) sectors are valid even when their singlet trace vanishes identically.
        valid = [si for si in range(n_sector) if sector_gram_rank[si] > 0 and np.isfinite(sector_lambda[si])]
        si_lead = max(valid, key=lambda j: sector_lambda[j]) if valid else 0
        lambda_lin_max = float(sector_lambda[si_lead]) if valid else -np.inf

        sector_uncovered = np.isfinite(sector_lambda_full) & ~(sector_resolved >= _SECTOR_COVERED_MIN)
        lambda_uncovered_max, uncovered_sector = 0.0, None
        covered_fs = sector_lambda_full[sector_resolved >= _SECTOR_COVERED_MIN]
        lambda_lin_max_FS = float(np.max(covered_fs)) if covered_fs.size else 0.0
        if np.any(sector_uncovered):
            si_unc = int(np.flatnonzero(sector_uncovered)[np.argmax(sector_lambda_full[sector_uncovered])])
            lambda_uncovered_max, uncovered_sector = float(sector_lambda_full[si_unc]), _PAIR_SECTORS[si_unc]
        leading_sector = _PAIR_SECTORS[si_lead]

        # Near-degenerate sectors seed the gap together, each with its own leading mode (orthogonal triplet components are not combined).
        seed_w = np.zeros(n_sector, dtype=float)
        frac_seed = np.zeros(_N_DELTA, dtype=float)
        frac_seed_signed = np.zeros(_N_DELTA, dtype=complex)
        for si in valid:
            if lambda_lin_max > 0.0 and sector_lambda[si] > 0.0 and sector_lambda[si] >= _SECTOR_NEAR_FRAC * lambda_lin_max:
                seed_w[si] = sector_lambda[si] / lambda_lin_max
        frac_sum = np.sum(seed_w[:, None] * sector_frac, axis=0)
        if float(frac_sum.sum()) > 0.0:
            frac_seed = frac_sum / float(frac_sum.sum())
        for si in np.flatnonzero(seed_w):
            v_sector = sector_vraw[si]
            if not np.any(v_sector):
                continue
            imax = int(np.argmax(np.abs(v_sector)))
            frac_seed_signed += seed_w[si] * np.conj(v_sector[imax]) / max(abs(v_sector[imax]), 1e-300) * v_sector
        frac_seed_signed /= max(float(np.abs(frac_seed_signed).sum()), 1e-12)

        # B1g is sigma_d-odd inside the (+,+,+) pair sector; A1g is even.
        b1g_sector = _PAIR_SECTORS.index((1, 1, 1))
        lambda_JT_B1g_full = float(sector_sd_jt[b1g_sector, 1])

        E_k_cache = self._get_chi0_norm_cache(M, Q, Quad67, mu, vbdg)
        rp_q0 = self._rpa_closure(M, Q, zD, Quad67, mu, np.zeros(2), Gamma_tau, V_JT_corr, E_k_cache, apply_diamagnetic_QQ=True)
        rp_afm = self._rpa_closure(M, Q, zD, Quad67, mu, np.array([np.pi, np.pi]), Gamma_tau, V_JT_corr, E_k_cache, apply_diamagnetic_QQ=True)

        return {
            'M': np.asarray(M, dtype=float).copy(),
            'Q': float(Q),
            'Quad67': np.asarray(Quad67, dtype=complex).copy(),
            'vF_arr': vF_arr,
            'fs_idx': np.asarray(fs_idx, dtype=int),
            'fs_weights': np.asarray(fs_weights, dtype=float),
            'fs_doublet_weights': fs_doublet_weights,
            'g_fs': g_fs, 'g_fs_row': g_fs_row,
            'V_irrep': V_irrep,
            'V_onsite': self.p.renorm.onsite_pair_matrix(),
            'fs_pts': np.asarray(fs_pts, dtype=float), 'sector_gram_rank': sector_gram_rank, 'sector_jt_lambda': sector_jt_lambda,
            'seed_w': seed_w,
            'S_irrep': S_irrep,
            'B_irrep': B_irrep,
            'gap_preconditioner': gap_preconditioner,
            'gap_map_spectrum': np.array([gap_map_lam[-1], gap_map_lam[0]]),
            'gap_map_modes': gap_map_modes,
            'sym_lin': _PAIR_BASIS_NAMES[int(np.argmax(np.abs(sector_vraw[si_lead])))],
            'sym_lin_harmonic': _IRREP_NAMES[int(_PAIR_BASIS_HARMONIC[int(np.argmax(np.abs(sector_vraw[si_lead])))])],
            'frac_seed': frac_seed,
            'frac_seed_signed': frac_seed_signed,
            'unresolved_weight': float(1.0 - sector_resolved[si_lead]),
            'lambda_lin_max': lambda_lin_max,
            'lambda_lin_max_FS': float(lambda_lin_max_FS),
            'lambda_lin_max_all': float(max(lambda_lin_max_FS, lambda_uncovered_max)),
            'sector_lambda_full': sector_lambda_full,
            'lambda_uncovered_max': float(lambda_uncovered_max),
            'pair_kernel_rpa': pair_kernel_rpa,
            'uncovered_sector': uncovered_sector,
            'lambda_uncovered_exceeds': bool(lambda_uncovered_max > lambda_lin_max_FS),
            'sector_deg': sector_deg,
            'V_JT_corr': float(V_JT_corr),
            'sector_lambda': sector_lambda,
            'sector_lambda2': sector_lambda2,
            'sector_C': sector_C,
            'sector_frac': sector_frac,
            'sector_vraw': sector_vraw,
            'sector_resolved': sector_resolved,
            'sector_sd_lambda': sector_sd_lambda,
            'sector_sd_defect': sector_sd_defect,
            'sector_member_cols': psym['cols'],
            'channel_sector': psym['branch_channel_sector'].reshape(-1),
            'lambda_JT_B1g_full': float(lambda_JT_B1g_full),
            'leading_sector': leading_sector,
            'V_self_diag': _pair_self_coupling(acc, orb['reps']),
            'xi_normal': xi_normal.copy(),
            'deg_rows': deg_rows,
            'deg_weight_frac': float(np.sum(_deg_weight) / max(float(np.sum(_shell_weight)), 1e-300)) if deg_rows else 0.0,
            'sd_exact': bool(sd_exact),
            'det_afm_current': float(det_afm_sc),
            'chi_QQ_q0': float(rp_q0['chi_QQ']),
            'chi_QQ_afm': float(rp_afm['chi_QQ']),
        }

    def scf_gap_diagnostics(self, Delta_vec: np.ndarray, E_k_cache: tuple, vertex_cache: dict) -> Dict:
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
        lam_all = np.asarray(vertex_cache['sector_lambda'], dtype=float)
        sd_all = np.asarray(vertex_cache['sector_sd_lambda'], dtype=float)
        defect_all = np.asarray(vertex_cache['sector_sd_defect'], dtype=float)

        sd_valid = bool(vertex_cache.get('sd_exact', False))
        for si, key in enumerate(_PAIR_SECTORS):
            lam = float(lam_all[si])
            if not np.isfinite(lam):
                continue
            labels = _SECTOR_D4H[key]
            if key[1] == key[2] and sd_valid and defect_all[si] <= _SWAP_DEFECT_TOL and np.all(np.isfinite(sd_all[si])):
                candidates = zip(labels, sd_all[si])
            else:
                candidates = ((labels[0], lam),)
            for label, value in candidates:
                if label in lambda_by_d4h:
                    lambda_by_d4h[label] = max(lambda_by_d4h[label], float(value))

        # The gap on a FS row is its complete projected pair matrix. Take its Hilbert-Schmidt norm; no singlet-only scalar trace is assumed.
        gap_k = None
        if np.any(active):
            gap_k = _fs_gap_norms(vertex_cache['g_fs'], vertex_cache['g_fs_row'], len(active), Delta_vec)[active]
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

    def _find_mu_for_density(self, M: float, Q: float, Delta_vec: np.ndarray, Quad67: np.ndarray, mu_guess: float) -> Tuple[float, float]:
        """
        Find the chemical potential μ such that the BdG electron density satisfies n(μ) = 1 − target_doping.

        The cheap estimator: ∂n/∂μ ≈ Σₖ,ₙ wₖ f(Eₙ)[1−f(Eₙ)]/kT  is the standard BCS approximation. It effectively replaces the exact Hellmann–Feynman slope,
          ∂Eₙ/∂μ = ⟨n|∂H/∂μ|n⟩ = −(Pₙ−Hₙ),  Pₙ+Hₙ=1,
        by −1, assuming purely particle-like BdG states (Pₙ=1). This is exact only for Δ=0, where eigenstates are pure particle or hole branches.
        For finite Δₛ or Δ_d, Bogoliubov mixing gives Pₙ≠1, so ∂Eₙ/∂μ = 1−2Pₙ ≠ −1, and dn/dμ acquires additional eigenvector (Sternheimer-type) contributions omitted by the shortcut.
        Thus, once superconductivity is present, the analytic slope is only approximate: although μ enters H only through the diagonal −μτ_z term, the density's μ-dependence also reflects the evolving u/v coherence factors.
        A plain Newton step can overshoot when the DOS—and hence ∂n/∂μ—changes rapidly (e.g. near a Van Hove singularity). Instead, each step is backtracked (halved) until |n(μ)−target_n| decreases.
        If backtracking fails, the routine switches to a numerical derivative; if convergence is still not achieved within the iteration budget, it falls back to a guaranteed bracketed Brent solve rather than returning an unconverged μ.
        """
        target_n = 1.0 - self.p.target_doping
        vbdg = self._get_vbdg()
        _use_numeric_deriv = np.sum(np.abs(Delta_vec)) > _MU_SC_DERIV_THRESH
        w = _RPA_BW_FACTOR * self.p.renorm.g_t * self.p.hopping_scale(Q)

        def _diag_and_density(mu_val: float) -> Tuple[np.ndarray, np.ndarray, float]:
            ev, ec = np.linalg.eigh(
                vbdg._build_H_stack(self.k_points, M, Q, Delta_vec, Quad67, mu_val, out=vbdg._H_stack)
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
                _n_lo, _n_hi = density_error(mu - 11.0 * w) + target_n, density_error(mu + 11.0 * w) + target_n
                _h_loc = float(np.max(np.abs(self.p.renorm.at(M).h_field))) if np.ndim(M) > 0 else float('nan')
                warnings.warn(
                    f"_find_mu_for_density: failed to bracket the density root after {_MU_NEWTON_MAXIT} Newton iterations (M={_M_repr}, Q={Q:.4f}, "
                    f"|Δ|={np.sum(np.abs(Delta_vec)):.4f}); n ∈ [{_n_lo:.4f}, {_n_hi:.4f}] over μ ± {11.0 * w:.2f} eV, target {target_n:.4f} (a band split off by the "
                    f"Weiss field? RISB holding field max|h(M)| = {_h_loc:.2f} eV); returning best estimate μ={mu:.6f} with |n−target|={abs(n_at_mu-target_n):.2e}.",
                    RuntimeWarning,
                )
        return mu, n_at_mu

    def _mu_n_at(self, M: np.ndarray, Q: float, Delta_vec: np.ndarray, Quad67: np.ndarray, mu_guess: float) -> Tuple[float, float]:
        """(μ, n) at fixed density for (M, Q, Δ, Quad67), memoised: Q profiles and Q stencils re-use every μ solve of the same state."""
        key = (np.asarray(M, dtype=float).tobytes(), round(float(Q), 10), np.asarray(Delta_vec, dtype=complex).tobytes(), np.asarray(Quad67, dtype=complex).tobytes())
        if key not in self._mu_memo:
            if len(self._mu_memo) > _MU_MEMO_MAX:
                self._mu_memo.clear()
            self._mu_memo[key] = self._find_mu_for_density(M, Q, Delta_vec, Quad67, mu_guess)
        return self._mu_memo[key]

    def _trw_dc_energy(self, Q: float, Quad67: np.ndarray) -> float:
        """
        Double-counting constant of the transverse Weiss field H_TRW — the variational partner of the one-body term built in _build_H_stack.

        One-body term (per σd pair (a, b) and inter-doublet block c = (Γ, Γ') ∈ {Γ6–Γ7a, Γ6–Γ7b, Γ7a–Γ7b}, κ = s_irrep · J_B1g,c(Q)):
            H_TRW = κ [ Ξ_a · Ô_b + Ξ_b · Ô_a + h.c. ],     Ô_i = Σ_k φ_i(k) c†_Γ B1g_ΓΓ' c_Γ'     (a transition operator, NOT Hermitian),     Ξ_i = ⟨Ô_i⟩ = Quad67[i]   (_compute_B1g_quadrupole),
        i.e. the source Ξ_a enters un-conjugated and multiplies the σd-partner operator Ô_b. This is the mean-field decoupling Ô_aÔ_b ≈ ⟨Ô_a⟩Ô_b + Ô_a⟨Ô_b⟩ − ⟨Ô_a⟩⟨Ô_b⟩ of the pair-flip interaction κ(Ô_aÔ_b + h.c.),
        so the constant that removes the double counting is
            E_dc = −κ (Ξ_aΞ_b + c.c.) = −2 κ Re(Ξ_a Ξ_b)           for inter-sublattice (nn_AB) pairs, whose one-body term enters the A–B block with a + sign,
            E_dc = +2 κ Re(Ξ_a Ξ_b)                                  for same-sublattice (nnn) pairs: the one-body term enters the A block with −, the B block with +, while the staggered source Quad67 = (⟨Ô_A⟩ − ⟨Ô_B⟩)/4 → opposite sign of the derivative.
        Each σd pair is counted ONCE. Channels without a σd partner carry no TRW term (_trw_form_factor → 0 for A1g/B1g, the own-form-factor B2g/A2g/Eu channels have s_irrep = 0 or a vanishing source) and therefore no constant.
        This is an internally consistent mean-field closure of THIS pair-flip form; it is not a derivation from a B_i B_j Hartree/Fock decoupling of a Hermitian density-density interaction.
        """
        _, J_B = self.p.exchange_channels(Q)
        e = 0.0
        for a, b in _SIGMA_D_PAIRS:
            ia, ib = _IRREP_NAMES.index(a), _IRREP_NAMES.index(b)
            kappa_scale = 0.5 * (self.p.trw_irrep_scale[ia] + self.p.trw_irrep_scale[ib])
            _sgn = 1.0 if _is_nn_bond(a) else -1.0        # nn_AB pairs: −2κRe(Ξ_aΞ_b); same-sublattice (nnn): +2κRe(Ξ_aΞ_b)
            for c, idxs in enumerate(_IDX_TRW):
                e -= _sgn * 2.0 * kappa_scale * J_B[c] * np.real(Quad67[idxs[ia]] * Quad67[idxs[ib]])
        return e

    def _compute_bdg_free_energy(self, M: np.ndarray, Q: float, Delta_vec: np.ndarray, Quad67: np.ndarray, mu: float, V_JT_corr: float, Q_Eg2: float = 0.0, K_eff_for_free_energy: float = 0.0, K_eff_Eg2_for_free_energy: float = 0.0, vertex_cache: dict = None, return_cond: bool = False):
        """BdG free energy with lattice, Weiss and regularised condensation terms.

        The branch-resolved `vertex_cache` contains the fixed RISB leg projection and is
        the same vertex used by the gap equation. Repulsive/null modes are regularised
        in the SCF energy; the full-relaxation stability check uses the signed exact HS term.
        """
        vbdg = self._get_vbdg()

        ev_all, ec_all = np.linalg.eigh(
            vbdg._build_H_stack(self.k_points, M, Q, Delta_vec, Quad67, mu, out=vbdg._H_stack, Q_Eg2=Q_Eg2)
        )
        
        # Weiss double counting of the quasi-particle field f = J M − h_field (zero at the RISB saddle point with J): −½ M J M + M_qp(M)·f, plus the non-quasi-particle
        # part E_loc of the RISB free energy at M; at self-consistency F = F_RISB(M) − ½ M J M
        J_lattice_q = self.p._exchange_J_q(Q, np.pi, np.pi, local=False)
        ren, M_arr = self.p.renorm.at(M), np.asarray(M, dtype=float)
        E_mf_correction = -0.5 * float(M_arr @ J_lattice_q @ M_arr) + float(ren.M_qp @ (J_lattice_q @ M_arr - ren.h_field)) + ren.E_loc

        E_TRW_dc = self._trw_dc_energy(Q, Quad67)

        _arg = np.clip(np.abs(ev_all) / self.kT, 0.0, _FERMI_ARG_CLIP)
        Omega_kn = np.minimum(0.0, ev_all) - self.kT * np.log1p(np.exp(-_arg))
        Omega_cell = np.einsum('k,kn->', self.k_weights, Omega_kn)
        Omega_trace = np.einsum('k,k->', self.k_weights, np.real(np.trace(vbdg._H_stack[:, 0:12, 0:12], axis1=1, axis2=2)))

        elastic_energy = 0.5 * K_eff_for_free_energy * Q**2
        if Q_Eg2 != 0.0 or K_eff_Eg2_for_free_energy != 0.0:
            elastic_energy += 0.5 * K_eff_Eg2_for_free_energy * Q_Eg2**2
        
        condensation = _condensation_energy(Delta_vec, V_JT_corr, vertex_cache)
        F_total = 0.25 * (Omega_cell+Omega_trace) + elastic_energy + condensation + E_mf_correction + E_TRW_dc
        return (F_total, float(condensation)) if return_cond else F_total

    @staticmethod
    def _hs_energy(D: np.ndarray, A: np.ndarray, V: np.ndarray) -> float:
        """Signed Hubbard–Stratonovich energy _PAIR_FIELD_HF·[2Re(Δ†A) − A†V A] of the gap map Δ = V·A (A: pair correlator of the state). With A taken in the BdG
        state of Δ, Ω_BdG(Δ) + this is the Gibbs–Bogoliubov variational free energy: an upper bound for every Δ, stationary exactly on the gap equation, in
        attractive and repulsive sectors alike (the regularised E_cond is not: it charges repulsive modes |Δ|²/|a| instead of |Δ|²/a)."""
        D, A = np.asarray(D, dtype=complex).reshape(-1), np.asarray(A, dtype=complex).reshape(-1)
        return float(_PAIR_FIELD_HF * (2.0 * np.real(D.conj() @ A) - np.real(A.conj() @ V @ A)))

    def _variational_free_energy(self, M: np.ndarray, Q: float, Delta_vec: np.ndarray, Quad67: np.ndarray, mu: float, n: float, V_JT_corr: float, Q_Eg2: float = 0.0, vertex_cache: Optional[dict] = None, V: Optional[np.ndarray] = None, A: Optional[np.ndarray] = None) -> Tuple[float, float]:
        """Canonical variational free energy F_var = Ω_BdG − E_cond,reg + E_HS + μN of the state (μ, n of the state given; A recomputed unless given): the ONE energy
        that compares branches (SCF 'F_bdg') and that compute_full_relaxed_stiffness differentiates. Returns (F_var, E_cond,reg − E_HS): what the regularised SCF
        functional adds on top (zero without a gap, and in purely attractive sectors at the gap-equation fixed point)."""
        Fb, Ec = self._compute_bdg_free_energy(M, Q, Delta_vec, Quad67, mu, V_JT_corr, Q_Eg2, self.p.K_elastic, self.p.K_lattice_Eg2, vertex_cache, return_cond=True)
        E_hs = 0.0
        if vertex_cache is not None and np.any(Delta_vec):
            if A is None:
                ev, ec = np.linalg.eigh(self._get_vbdg()._build_H_stack(self.k_points, M, Q, Delta_vec, Quad67, mu, Q_Eg2=Q_Eg2))
                A = _compute_pair_correlator(self.k_weights, self.Phi_irrep_k, ev, ec, self.kT)
            E_hs = self._hs_energy(Delta_vec, A, vertex_cache['V_irrep'] if V is None else V)
        return float(Fb - Ec + E_hs + mu * n), float(Ec - E_hs)

    def _canonical_free_energy(self, M: np.ndarray, Q: float, Delta_vec: np.ndarray, Quad67: np.ndarray, mu_guess: float, V_JT_corr: float, Q_Eg2: float, vertex_cache: dict = None, return_cond: bool = False, mu_n: Optional[Tuple[float, float]] = None):
        """
        Canonical-ensemble (fixed particle number) free energy F = Ω + μN with the regularised condensation term, retained for SCF and Q-profile continuation.
        M-Hessian and M-polish use _variational_free_energy instead, with the signed exact-HS term. The routine refits μ at the Q-consistent Fermi-velocity scale,
        evaluates the BdG grand potential at the refit point, and Legendre-transforms it.
        return_cond=True returns (F, E_cond) — the condensation-energy part of the SAME evaluation (used to split the Q stiffness into its parts).
        mu_n=(μ, n): the already solved μ of THIS point (e.g. from _mu_n_at); skips the μ solve.
        """
        mu_opt, n_opt = mu_n if mu_n is not None else self._find_mu_for_density(M, Q, Delta_vec, Quad67, mu_guess)
        Omega = self._compute_bdg_free_energy(M, Q, Delta_vec, Quad67, mu_opt, V_JT_corr, Q_Eg2, self.p.K_elastic, self.p.K_lattice_Eg2, vertex_cache, return_cond)
        if return_cond:
            return Omega[0] + mu_opt * n_opt, Omega[1]
        return Omega + mu_opt * n_opt

    def compute_dF_dM_and_hessian(self, M: np.ndarray, Q: float, Delta_vec: np.ndarray, Quad67: np.ndarray, mu: float, V_JT_corr: float, Q_Eg2: float, vertex_cache: dict = None) -> Tuple[np.ndarray, np.ndarray]:
        """Gradient and Hessian of the signed canonical variational free energy plus the cluster correction, with μ profiled to fixed density."""
        eps = np.maximum(1e-3, np.abs(M) * 1e-3)      # ≥1e-3: F noise ~1e-9 eV (μ re-fit) gives ~0.03 eV² Hessian noise at a 1e-4 step
        _dFc_ref = self._dFc_reference(mu)

        def F_eval(Mc: np.ndarray) -> float:
            """Signed canonical variational free energy at fixed density; the same functional is polished below."""
            _mu_i, _n_i = self._find_mu_for_density(Mc, Q, Delta_vec, Quad67, mu)
            F_bulk, _ = self._variational_free_energy(Mc, Q, Delta_vec, Quad67, _mu_i, _n_i, V_JT_corr, Q_Eg2, vertex_cache)
            dFc = self._dF_cluster(Mc, Q, Delta_vec, Quad67, _mu_i)[0]
            return F_bulk + (dFc - _dFc_ref)

        _, grad, Hess = _fd_grad_hessian(F_eval, M, eps)
        _P_gauge = _moment_gauge_projector(self.p._exchange_J_q(Q, np.pi, np.pi))
        return _P_gauge @ np.asarray(grad, dtype=float), _stiffen_gauge(Hess, _P_gauge)

    def _build_H_cluster(self, M_vec, Q_val, Z_val, Quad67, mu_v, beta_cluster, trw_cluster, include_exchange, include_JT: bool = True):
        """
        Cluster BdG Hamiltonian on the 2x2 plaquette. All inputs explicit — no closures.
        The bulk transverse Weiss term Quad67·J_B1g(Q)·B1g_offdiag, one-site, identical in EVERY scheme. It is an external
        field from the bulk, so it carries no double-counting constant of its own; the cluster only responds to it.
        """
        _Spin_ops = self.p.spin_exchange_ops
        J_A1g_diag = self.p.exchange_weiss_tensor(Q_val)
        _, J_B1g_scalar = self.p.exchange_channels(Q_val)

        H_JT = (float(include_JT) * beta_cluster * self.g_JT_bare * Q_val * self.p.B1g_op).astype(complex)
        H_trw_nn, H_trw_nnn = self._cluster_trw_matrices(J_B1g_scalar, Quad67, trw_cluster)
        
        H = np.zeros((_N_CLUSTER, _N_CLUSTER), dtype=complex)
        for site, sign in enumerate(_SIGN_M):
            Hs = self.build_local_hamiltonian_for_bdg(sign, M_vec, J_A1g_diag, mu_v, Z_val, local=False)
            if H_trw_nn is not None and H_JT is not None and H_trw_nnn is not None:
                Hs = Hs + H_JT + H_trw_nn - sign * H_trw_nnn
            H += self._embed1(0.5 * (Hs + Hs.conj().T), site)

        if include_exchange:
            _Jx_tensor, _Jy_tensor = self.p.exchange_tensors_rpa(Q_val)

            _B67_ops = []
            for _l, _r in _PAIR_BLOCK_DOUBLETS[:3]:
                _B67 = np.zeros((_N_ORB, _N_ORB), dtype=complex)
                _L, _R = np.ix_(_CHANNEL_ORB_IDX[_l], _CHANNEL_ORB_IDX[_r]), np.ix_(_CHANNEL_ORB_IDX[_r], _CHANNEL_ORB_IDX[_l])
                _B67[_L], _B67[_R] = self.p.B1g_op[_L], self.p.B1g_op[_R]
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
                _J_B1g_ex = sum(float(J_B1g_scalar[_c]) * self._embed2(_B67_ops[_c], i, _B67_ops[_c], j) for _c in range(len(_B67_ops)))
                H += _J_ex + eta * _J_B1g_ex
        return 0.5 * (H + H.conj().T)

    def _cluster_fs_projection(self, M_vec: np.ndarray, Q: float, Quad67: np.ndarray, mu_v: float) -> Tuple[float, np.ndarray]:
        """
        The bulk couplings of the k-less cluster: the JT weight β(Q) (the Wannier d content, k-independent) and trw_cluster = ⟨s_i·φ̃_i(k)⟩ (_N_IRREP), the TRW form
        factor of every irrep averaged with the thermal-FS weights −∂f/∂E of the normal-state (Δ = 0, current Quad67) spectrum at (M, Q, μ_v).
        Symmetry: the normal-state spectrum is T_Q-symmetric (E(k) = E(k + (π,π)) in the two-sublattice cell), so the weights are too; a T_Q-ODD form factor (every NN-bond irrep es, d, px, py:
        φ(k + (π,π)) = −φ(k)) averages to zero.
        """
        ev_n, _ = np.linalg.eigh(self._get_vbdg()._build_H_stack(self.k_points, M_vec, Q, np.zeros(_N_DELTA, dtype=complex), Quad67, mu_v))
        f_n = _fermi_function(ev_n, self.kT)
        w_k = self.k_weights * np.sum(f_n * (1.0 - f_n) / self.kT, axis=1)
        w_k = w_k / w_k.sum() if w_k.sum() >= _MATH_EPS else np.full(self.N_k, 1.0 / self.N_k)
        return self.p.wave_function_weight(*self.p.effective_hopping_anisotropic(Q)), w_k @ self.Phi_trw

    def _cluster_trw_matrices(self, J_B1g_scalar, Quad67: np.ndarray, trw_cluster: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        The bulk TRW term as a one-site 6×6 operator pair (_trw_weight of the three Ξ branches with J_B1g_scalar, Hadamard-multiplied by B1g_offdiag),
        with the k-dependent form factor replaced by its thermal-FS average `trw_cluster`; amplitudes are summed first (the weights are real, so Σ_i w_i·W(Quad67_i) = W(Σ_i w_i·Quad67_i) exactly).
          uniform   (NN-bond irreps, inter-sublattice block of the bulk)      : added to every site
          staggered (same-sublattice NNN / 3NN irreps, A–A / B–B blocks)       : −sign_M·H on site (A: −, B: +), as in H_part_0/1_base of `_build_H_stack`
        On-site channels carry no TRW. J_B1g_scalar = exchange_channels(Q)[1] (the one `_build_H_cluster` already holds) is odd in Q, so the term vanishes at Q = 0 (up to Δ_B1g_static).
        The band factor g_t does not enter: the TRW is exchange-borne (J_B1g(Q)), the hopping renormalisation acts on the kinetic blocks only. The strain is Q_val itself (it is inside J_B1g_scalar).
        """
        amp = {True: np.zeros(len(_IDX_TRW), dtype=complex), False: np.zeros(len(_IDX_TRW), dtype=complex)}      # key: is_nn_bond
        for i_irr, _name in enumerate(_IRREP_NAMES):
            w = float(trw_cluster[i_irr])
            if w == 0.0 or not (_is_nn_bond(_name) or _is_nnn_bond(_name)):
                continue
            amp[_is_nn_bond(_name)] += w * Quad67[_IDX_TRW[:, i_irr]]
        return self.B1g_offdiag * _trw_weight(amp[True], J_B1g_scalar), self.B1g_offdiag * _trw_weight(amp[False], J_B1g_scalar)

    def _cluster_F(self, M: np.ndarray, Q_val: float, Quad67: np.ndarray, mu_v: float, beta_cluster: float, trw_cluster: np.ndarray, scheme: Tuple[bool, float], include_JT: bool = True, need_evecs: bool = False) -> Tuple[float, np.ndarray, Optional[np.ndarray]]:
        """F = E0 − kT·ln Σ_n e^{−(E_n−E0)/kT} + F_dc of ONE cluster scheme (include_exchange, Z_val) — the single home of this formula."""
        include_exchange, Z_val = scheme
        H = self._build_H_cluster(M, Q_val, Z_val, Quad67, mu_v, beta_cluster, trw_cluster, include_exchange, include_JT)
        
        evals, evecs = _eigh_blocks(H) if need_evecs else (_eigvalsh_blocks(H), None)
        E0 = float(evals[0])
        w = np.exp(np.clip(-(evals - E0) / self.kT, -700.0, 0.0))

        # _build_H_cluster` puts the selected-axis Weiss field Z·J̄_c·M_c·sign·S_axis,c on every channel; J̄_c is the x/y mean because the homogeneous AFM ansatz has one x and one y external bond per site.
        # The intra-plaquette term is separate and uses the full direction-resolved J_{αβ,c}^{x/y} tensor. The double-counting term therefore compensates only the Weiss field.
        J_weiss = self.p.exchange_weiss_tensor(Q_val)
        # Double counting is the same full quadratic form that generated the cluster Weiss field.
        F_per_site = (E0 - self.kT * np.log(max(float(w.sum()), _MATH_EPS))) / _CLUSTER_SIZE + 0.5 * Z_val * float(M @ J_weiss @ M)
        return F_per_site, evals, evecs

    def _dF_cluster(self, M_vec: np.ndarray, Q: float, Delta_vec: np.ndarray, Quad67: np.ndarray, mu_v: float, need_evecs: bool = False):
        """
        Beyond-MF cluster correction at (M_vec, Q), per site:  ΔF_cluster = F_cluster^exact(g_JT) − F_cluster^MF(g_JT = 0) + ½ g_JT² Q² χ_loc.
        exact: _Z_EFF = 2 external bonds at MF + 2 intra-plaquette bonds exact; MF: all _Z = 4 bonds at MF. Total functional (fixed density n = 1 − δ, μ of every probe point refit by the BULK density constraint):
            F_tot(M, Q, Δ, Ξ) = F_bulk + [ΔF_cluster(M, Q, Ξ) − ΔF_cluster(0, 0, 0)],   ΔF_cluster(0, 0, 0) = `_dFc_reference`.
        Subtracted at the SAME mean-field closure: Weiss field (with +½ Z J_c M_c² per channel), TRW field (Ξ comes from the bulk, the cluster only responds) and hopping; NNN / 3NN exchange stays in the bulk.
        JT term: the bulk already holds the coupling β g_JT Q B1g as its own site-local B1g bubble −½ g_JT² Q² χ_loc (`_bdg_local_B1g_chi`, β inside), so the subtracted reference is that bubble, not the cluster-MF
        response: the cluster replaces the bulk's local bubble by its exact one, −½ g_JT² Q² (β² χ_ED − χ_loc), while the bulk's non-local response stays. At Q = 0 the JT term vanishes (ΔF = exact − MF).
        Frozen dependences (approximations, not identities): χ_loc is the normal-state (Δ = Ξ = 0) bubble at Q = 0, exact to O(Q²) only (its SC modification stays in F_bulk: that is the SC-triggered JT physics); the cluster's
        TRW form factors are thermal-FS averages of the normal state; the cluster has no Δ (one hole per site, no charge fluctuation that a pair could use); the cluster's μ enters
        every derivative of F_tot through the re-solved μ of the probe points (QProfile, _xi_cluster_shift, compute_dF_dM_and_hessian, compute_full_relaxed_stiffness), not as a density
        of its own (the density constraint is the bulk one); gap equation and E_cond use the frozen Δ = 0 vertex (Baym–Kadanoff-type closure, ∂V/∂Q only through c1);
        Ξ = ⟨Ô⟩ + δΞ_cl (_xi_cluster_shift) closes ∂F_tot/∂Ξ = 0, and M converges to ∂F_tot/∂M = 0 (the Newton step of compute_dF_dM_and_hessian, cluster included).
        F_tot is thus a HYBRID functional: free-energy comparisons and Tc are diagnostics of it, and stability verdicts are taken on F_tot itself, never on a single SCF closure.
        """
        beta_c, trw_cluster = self._cluster_fs_projection(M_vec, Q, Quad67, mu_v)
        F_exact, evals_j, evecs_j = self._cluster_F(M_vec, Q, Quad67, mu_v, beta_c, trw_cluster, _CLUSTER_EXACT, True, need_evecs)
        if need_evecs:
            # Per-site thermal <B1g> and <B1g^2> of the cluster: contract the site-projected B1g op against vecs ((6⁴, n_states) eigenvector matrix), trace with vecs*, weight by the Boltzmann p.
            vecs = evecs_j.reshape(_N_ORB, _N_ORB, _N_ORB, _N_ORB, evecs_j.shape[1])
            p = np.exp(np.clip(-(evals_j - evals_j[0]) / self.kT, -700.0, 0.0)); p /= max(float(p.sum()), _MATH_EPS)
            _B1g2_op = self.p.B1g_op @ self.p.B1g_op
            b_mean = np.array([p @ np.einsum('ijkln,ijkln->n', vecs.conj(), np.moveaxis(np.tensordot(self.p.B1g_op, vecs, axes=([1], [s])), 0, s)).real for s in range(4)])
            b2_mean = np.array([p @ np.einsum('ijkln,ijkln->n', vecs.conj(), np.moveaxis(np.tensordot(_B1g2_op, vecs, axes=([1], [s])), 0, s)).real for s in range(4)])
        
        dFc = F_exact - self._cluster_F(M_vec, Q, Quad67, mu_v, 0.0, trw_cluster, _CLUSTER_MF, False, False)[0]      # JT off in the MF reference: it does not depend on β
        if Q != 0.0:
            # Site-local static B1g bubble χ_loc (1/eV per site, Ω(Q) = −½ g_JT² Q² χ) of the normal-state bulk BdG at (M, Q=0, μ), JT weight β, same sublattice:
            # χ_loc = ¼ Σ_{b,b'} K(ε_b, ε_b') Tr[B Ā_b B Ā_b'], Ā_b = Σ_{k,n∈b} w_k β P_kn; replaced by the cluster in the double counting. Cached per (M, μ, g_t, g_J, kT).
            _key = (np.asarray(M_vec, dtype=float).tobytes(), float(mu_v), float(self.kT))
            _cache = self.__dict__.setdefault('_chi_loc_cache', {})
            if _key in _cache:
                chi_loc = _cache[_key]
            else:
                E, V = np.linalg.eigh(self._get_vbdg()._build_H_stack(self.k_points, M_vec, 0.0, np.zeros(_N_DELTA, dtype=complex), np.zeros(_N_QUAD67, dtype=complex), mu_v))
                n_k = len(E)
                bw = _CHI_LOC_BIN_KT * self.kT
                beta = self.p.wave_function_weight(*self.p.effective_hopping_anisotropic(0.0))   # β(Q = 0)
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
                    A += csr_matrix((wk * beta, (ib, np.arange(len(ib)))), shape=(n_b, len(ib))) @ P.reshape(len(ib), -1)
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

    def compute_cluster_free_energy(self, M: np.ndarray, Q: float, Delta_vec: np.ndarray, Quad67: np.ndarray, mu: float, Q_Eg2: float = 0.0, vertex_cache: Optional[dict] = None) -> Dict:
        """
        Cluster exact diagonalization on a 2×2 plaquette; JT carries the Wannier d content β, TRW its thermal-FS average; every scheme (exact, MF, bare) carries the same TRW field from the bulk Quad67.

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
        def _site_channel_susceptibility_tensor(include_exchange: bool, Z_val: float, Q_ref: float = 0.0) -> np.ndarray:
            M_vec_zero = np.zeros(_N_MOM, dtype=float)
            mu_v = self._mu_n_at(M, Q_ref, np.zeros(_N_DELTA, dtype=complex), np.zeros(_N_QUAD67, dtype=complex), mu)[0]
            beta_c, trw_cluster = self._cluster_fs_projection(M_vec_zero, Q_ref, np.zeros(_N_QUAD67, dtype=complex), mu_v)
            H = self._build_H_cluster(M_vec_zero, Q_ref, Z_val, np.zeros(_N_QUAD67, dtype=complex), mu_v, beta_c, trw_cluster, include_exchange)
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
        out = [self._dF_cluster(M, Q + i * h_Q, Delta_vec, Quad67, self._mu_n_at(M, Q + i * h_Q, Delta_vec, Quad67, mu)[0], i == 0) for i in (-2, -1, 0, 1, 2)]
        Delta_K_cluster = np.dot([-1, 16, -30, 16, -1], np.asarray([x[0] for x in out])) / (12.0 * h_Q**2)

        center_result = out[2]

        # Irreducible Vertex Extraction (Normal State Reference)
        chi0_tensor     = _site_channel_susceptibility_tensor(include_exchange=False, Z_val=_Z_EFF, Q_ref=0.0)
        chi_full_tensor = _site_channel_susceptibility_tensor(include_exchange=True,  Z_val=_Z_EFF, Q_ref=0.0)
        Gamma_ED        = _stable_inverse(chi0_tensor) - _stable_inverse(chi_full_tensor)

        # Only now project onto the uniform q=0 [spin, B1g] channel subspace.
        V_irr = _project_vertex_to_staggered(Gamma_ED)
        V_JT_corr = V_irr[1, 1] + self.g_JT_bare ** 2 / self._K_bare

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

    def _default_state(self) -> Tuple[np.ndarray, float, np.ndarray, np.ndarray, float]:
        """This helper only supplies the canonical normal-state start."""
        return (np.full(_N_MOM, 0.01, dtype=float), 0.0, np.zeros(_N_DELTA, dtype=complex), np.zeros(_N_QUAD67, dtype=complex), -2.0 * self.p.t0 * np.tanh(self.p.target_doping / 0.1))

    def _polish_M_newton(self, M: np.ndarray, Q: float, Delta_vec: np.ndarray, Quad67: np.ndarray, mu: float, V_JT_corr: float = 0.0, Q_Eg2: float = 0.0, vertex_cache: dict = None, verbose: bool = False) -> Tuple[np.ndarray, Dict[str, Any]]:
        """Saddle-free Newton polish of the signed canonical variational functional in all static moment coordinates."""
        M = np.asarray(M, dtype=float).copy()
        dFc_ref = self._dFc_reference(mu)

        def free_energy_at(Mc: np.ndarray) -> float:
            mu_i, n_i = self._find_mu_for_density(Mc, Q, Delta_vec, Quad67, mu)
            F_bulk, _ = self._variational_free_energy(Mc, Q, Delta_vec, Quad67, mu_i, n_i, V_JT_corr, Q_Eg2, vertex_cache)
            return float(F_bulk + self._dF_cluster(Mc, Q, Delta_vec, Quad67, mu_i)[0] - dFc_ref)

        F_cur = free_energy_at(M)
        grad, H = self.compute_dF_dM_and_hessian(M, Q, Delta_vec, Quad67, mu, V_JT_corr, Q_Eg2, vertex_cache)
        info = {'grad_before': float(np.max(np.abs(grad))), 'iterations': 0, 'F_before': F_cur, 'status': 'max-iter'}
        for it in range(_POLISH_MAX_ITER):
            w, V = np.linalg.eigh(0.5 * (H + H.T))
            eig_min = float(w[0])
            if float(np.max(np.abs(grad))) < _POLISH_GRAD_TOL and eig_min >= _HESS_NEG_TOL:
                info['status'] = 'stationary-minimum'
                break
            if float(np.max(np.abs(grad))) < _POLISH_GRAD_TOL:
                step = _POLISH_MAX_STEP * V[:, 0] * np.sign(V[int(np.argmax(np.abs(V[:, 0]))), 0])
            else:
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
                F_try = free_energy_at(M_try)
                if F_try < F_cur + 1e-4 * min(slope, 0.0):
                    accepted = True
                    break
                scale *= 0.5
            if not accepted:
                info['status'] = 'line-search-failed'
                break
            M, F_cur = M_try, F_try
            grad, H = self.compute_dF_dM_and_hessian(M, Q, Delta_vec, Quad67, mu, V_JT_corr, Q_Eg2, vertex_cache)
            info['iterations'] = it + 1
        w = np.linalg.eigvalsh(0.5 * (H + H.T))
        info.update({'grad_after': float(np.max(np.abs(grad))), 'F_after': F_cur, 'hessian_min': float(w[0]),
                     'stationary': bool(np.max(np.abs(grad)) < _POLISH_GRAD_TOL),
                     'local_minimum': bool(w[0] >= _HESS_NEG_TOL)})
        if info['status'] == 'max-iter' and info['stationary']:
            info['status'] = 'stationary-minimum' if info['local_minimum'] else 'stationary-saddle'
        _scf_log('M-POLISH', f"F_phys: |∇F| {info['grad_before']:.2e} → {info['grad_after']:.2e}  F {info['F_before']:+.6f} → {F_cur:+.6f}  λmin(H)={info['hessian_min']:+.3e}  iterations={info['iterations']}  [{info['status']}]  M={np.array2string(M, precision=5)}", verbose)
        return M, info

    def refine_M_state(self, M: np.ndarray, Q: float, Delta_vec: np.ndarray, Quad67: np.ndarray, mu: float, force_delta_zero: bool = False, damping: float = 0.45, anderson_m: int = 5, verbose: bool = False, V_JT_corr: float = 0.0, Q_Eg2: float = 0.0, vertex_cache: dict = None) -> Tuple[np.ndarray, np.ndarray, np.ndarray, float, float, float, float, float, float, float]:
        """
        Converge the channel-resolved staggered magnetization M and the chemical potential mu self-consistently at fixed (Q, Delta_s, Delta_d).
        anderson_m : Anderson history depth.  5 is the standard choice.
        """
        # --- The state (M, Q, Delta_vec, Quad67, mu) is a mandatory input; force_delta_zero resets Delta ---
        if force_delta_zero:
            Delta_vec = np.zeros(_N_DELTA, dtype=complex)
        n_kspace = 1.0 - self.p.target_doping
        vbdg = self._get_vbdg()
        M_out = M.copy()

        x_hist: list = []
        f_hist: list = []
        
        for it in range(_MAX_ITER_FOR_REFINE_M):
            M_in = M.copy()
            mu, n_kspace = self._find_mu_for_density(M_in, Q, Delta_vec, Quad67, mu)
            ev, ec = np.linalg.eigh(vbdg._build_H_stack(self.k_points, M_in, Q, Delta_vec, Quad67, mu, out=vbdg._H_stack))
            Quad67 = self._trw_quadrupole(M_in, ev, ec)

            M_out = self.p.renorm.at(M_in).physical_moments(vbdg.compute_channel_staggered_magnetizations(Q, Delta_vec, mu, ev, ec))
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
            if float(np.max(np.abs(M_out - M_in))) < 0.1 * self.p.tol:
                break
        
        M_out = M_out.copy()
        M_out[np.abs(M_out) < 1e-12] = 0.0
        M_out, _ = self._polish_M_newton(M_out, Q, Delta_vec, Quad67, mu, V_JT_corr, Q_Eg2, vertex_cache, verbose)
        M_out[np.abs(M_out) < 1e-12] = 0.0
        mu, n_kspace = self._find_mu_for_density(M_out, Q, Delta_vec, Quad67, mu)
        ev_p, ec_p = np.linalg.eigh(vbdg._build_H_stack(self.k_points, M_out, Q, Delta_vec, Quad67, mu, out=vbdg._H_stack))

        Quad67 = self._trw_quadrupole(M_out, ev_p, ec_p)

        if verbose:
            M_bdg_check = self.p.renorm.at(M_out).physical_moments(vbdg.compute_channel_staggered_magnetizations(Q, Delta_vec, mu, ev_p, ec_p))
            final_resid = float(np.linalg.norm(M_out - M_bdg_check))
            dens_err = abs(n_kspace - (1.0 - self.p.target_doping))
            nc, m_sum = self.p.renorm.neel_curve, float(np.sum(M_out))
            risb = (f"F − F_PM = {np.interp(abs(m_sum), nc['m'], nc['F']) * 1e3:+.3f} meV/site at the best moment composition" if abs(m_sum) <= nc['m_saturated']
                    else f"beyond its saturated moment {nc['m_saturated']:.3f}")
            _scf_log("REFINE-M",
                    f"|M-M_BdG|={final_resid:.3e}  "
                    f"|Δn|={dens_err:.3e}  "
                    f"M_out={np.array2string(M_out, precision=6)}  ΣM={m_sum:+.4f}, two-sublattice RISB: {risb}")
        return M_out, Delta_vec, Quad67, n_kspace, mu

    def _gap_map_seed(self, M: np.ndarray, Q: float, Quad67: np.ndarray, mu: float, t_eff: float, vertex_cache: dict, lambda_lin_max: float, verbose: bool = False) -> Optional[Dict[str, Any]]:
        """Leading real attractive mode (Arnoldi) and amplitude fixed point of the frozen-vertex gap map G.

        1. Direction: the leading numerically real, positive eigenpair of dG(0), the full-BZ BdG gap-map Jacobian, via Arnoldi on (Re Δ, Im Δ).
           A complex mode is not a static Λ=1 instability: the seed is the leading real positive one among the _GAPMAP_K eigenvalues of largest real part,
           whatever complex modes lie above it (with k = 2 a complex pair on top hid it).
           A repulsive mode is not an instability.
        2. Amplitude: rho(a) = Re⟨v, G(a v)⟩ / (a⟨v, v⟩), the gain along v, on a log grid up to _KICK_DELTA_MAX_FRAC·t_eff (rho is not monotone), then Brent on the first
           crossing rho=1 from above.  No crossing with rho>1 everywhere: 'amplifying' (no fixed point on the physical scale; seed at the amplitude
           of smallest rho and warn); rho<1 everywhere: 'stable' (Δ=0 is attracting, no seed from this analysis).
        The vertex is frozen (Γ_τ, V_JT, V_cap, Q, Ξ fixed), so the root is approximate; the vertex is rebuilt afterwards by the caller.
        """
        vbdg = self._get_vbdg()
        n_eval = [0]

        def gap_map(d):
            n_eval[0] += 1
            return vbdg.gap_map_raw(M, Q, d, Quad67, mu, vertex_cache)

        def matvec(x):
            x = np.asarray(x, dtype=float).ravel()
            y = gap_map(_GAPMAP_EPS * (x[:_N_DELTA] + 1j * x[_N_DELTA:])) / _GAPMAP_EPS
            return np.concatenate((y.real, y.imag))
        
        op = LinearOperator((2 * _N_DELTA, 2 * _N_DELTA), matvec=matvec, dtype=float)
        seed0 = np.asarray(vertex_cache['frac_seed_signed'], dtype=complex)
        rng = np.random.default_rng(12345)
        v0 = np.concatenate((seed0.real, seed0.imag)) + 1e-2 * max(float(np.max(np.abs(seed0))), 1e-12) * rng.standard_normal(2 * _N_DELTA)

        try:
            w, V = eigs(op, k=_GAPMAP_K, which='LR', ncv=min(_GAPMAP_NCV, 2 * _N_DELTA - 2), tol=1e-3, maxiter=_GAPMAP_MAXITER, v0=v0)
        except ArpackNoConvergence as exc:
            w = np.asarray(exc.eigenvalues if exc.eigenvalues is not None else [], dtype=complex)
            V = exc.eigenvectors

        if w is None or len(w) == 0 or V is None:
            _scf_log('GAP-MAP', 'Arnoldi found no eigenpair; keeping the FS-kernel seed', verbose)
            return None

        k, lam_map, complex_leading = _leading_attractive_eig(w)
        if complex_leading:
            _scf_log('GAP-MAP', f"largest-Re Jacobian eigenmode is complex (λ={w[int(np.argmax(w.real))]:+.4f}), not a static instability; the seed is the leading real mode", verbose)
        if not np.isfinite(lam_map) or lam_map <= 0.0:
            _scf_log('GAP-MAP', 'no positive numerically-real eigenvalue of the full-BZ gap-map Jacobian; keeping the FS-kernel seed', verbose)
            return None
        z = np.asarray(V[:, k], dtype=complex)
        z *= np.exp(-1j * np.angle(z[int(np.argmax(np.abs(z)))]))
        if np.linalg.norm(z.imag) > 1e-2 * max(np.linalg.norm(z.real), _MATH_EPS):
            _scf_log('GAP-MAP', 'the nominally-real Arnoldi eigenvector has a significant imaginary defect; keeping the FS-kernel seed', verbose)
            return None
        x = z.real
        d = x[:_N_DELTA] + 1j * x[_N_DELTA:]
        i0 = int(np.argmax(np.abs(d)))
        d = d * (np.conj(d[i0]) / abs(d[i0])) / abs(d[i0])          # max-norm 1, largest component real positive
        gain = lambda a: float(np.real(np.vdot(d, gap_map(a * d)))) / (a * float(np.vdot(d, d).real))

        grid = np.geomspace(max(1e-6 * t_eff, 1e-8), _KICK_DELTA_MAX_FRAC * t_eff, _GAPMAP_GRID)
        rho = np.array([gain(a) for a in grid])
        status, amp = 'amplifying', float(grid[int(np.argmin(rho))])
        if np.all(rho < 1.0):
            status = 'stable'
        else:
            for j in range(len(grid) - 1):
                if rho[j] > 1.0 >= rho[j + 1]:
                    amp = math.exp(brentq(lambda la: gain(math.exp(la)) - 1.0, math.log(grid[j]), math.log(grid[j + 1]), xtol=1e-4, rtol=1e-4, maxiter=40))
                    status = 'root'
                    break
        if status == 'amplifying':
            _scf_log('GAP-MAP', f"⚠ gap map still amplifying at {_KICK_DELTA_MAX_FRAC:.2f} t_eff (rho={rho[-1]:.3f}): no fixed point on the physical scale; seeding at the smallest-rho amplitude {amp:.3e} eV", verbose)
        _amp_txt = (f"amplitude a*={amp:.4e} eV = {amp / max(t_eff, 1e-12):.3f} t_eff" if status != 'stable' else "Δ = 0 is attracting along the leading mode: probe-size seed")
        rpa_info = vertex_cache.get('pair_kernel_rpa', {})
        rpa_regularised = bool(rpa_info.get('regularised', False))
        _kernel_tag = (f"capped continuation kernel (raw λ_RPA={rpa_info.get('stoner_raw', float('nan')):.3f}, χ₀ scale={rpa_info.get('chi0_scale', 1.0):.3f}; Λ_map is not physical)"
                       if rpa_regularised else "unregularised frozen kernel; Λ_map=1 is the local full-BZ instability criterion")
        _scf_log('GAP-MAP', f"Λ_map={lam_map:.4f} ({_kernel_tag}; λ_FS,proj={lambda_lin_max:.4f} is a separate FS-shell diagnostic)  "
                            f"status={status}  {_amp_txt}  rho(grid)=[{rho[0]:.2f} … {rho.max():.2f} … {rho[-1]:.2f}]  map evaluations={n_eval[0]}", verbose)
        _top, _low = np.asarray(vertex_cache['gap_map_spectrum'])
        _scf_log('GAP-MAP', f"signed spectrum of V·N, all orbital pair blocks jointly: max {_top:+.4f}, min {_low:+.2f}; the non-attractive modes (λ ≤ 0) are preconditioned in the gap update", verbose)
        _Psi, _, _lam_modes = vertex_cache['gap_map_modes']
        _scf_log('GAP-MAP', "leading modes of V·N (these decide T_c, not the FS-shell sector λ): " + "; ".join(f"{l:.4f} {self._mode_label(_Psi[:, i])}" for i, l in enumerate(_lam_modes)), verbose)
        return {'lam_map': lam_map, 'v': d, 'amp': float(amp), 'status': status, 'rho_grid': rho, 'a_grid': grid, 'n_eval': n_eval[0],
                'rpa_regularised': rpa_regularised, 'lambda_map_physical': not rpa_regularised}

    def _scf_kick(self, seed_complex_phase: Dict[str, float], initial_M: Optional[np.ndarray] = None, initial_Q: float = 0.0, initial_Delta: Optional[np.ndarray] = None, initial_Quad67: Optional[np.ndarray] = None, initial_mu: Optional[float] = None, Q_Eg2: float = 0.0, force_delta_zero: bool = False, verbose: bool = False) -> Dict:

        vbdg = self._get_vbdg()
        # The start state: the explicit initial values, or the canonical normal state.
        _dM, _dQ, _dD, _dQuad, _dmu = self._default_state()
        initial_M = _dM if initial_M is None else initial_M
        initial_Delta = _dD if initial_Delta is None else initial_Delta
        initial_Quad67 = _dQuad if initial_Quad67 is None else initial_Quad67
        initial_mu = _dmu if initial_mu is None else initial_mu
        # M and μ at fixed (Q, Δ, Ξ): BdG fixed point, then the saddle-free Newton polish on F_tot = F_bulk + ΔF_cluster (inside refine_M_state)
        M_kick, Delta_vec_kick, Quad67_kick, n_kspace, mu = self.refine_M_state(initial_M, initial_Q, initial_Delta, initial_Quad67, initial_mu, force_delta_zero, damping=0.45, verbose=verbose)
        t_eff = self.p.renorm.g_t * self.p.hopping_scale(initial_Q)
        ev_m, ec_m = np.linalg.eigh(vbdg._build_H_stack(self.k_points, M_kick, initial_Q, Delta_vec_kick, Quad67_kick, mu, out=vbdg._H_stack))
        Gamma_tau, F_cluster, V_JT_corr, V_cap, _ = self._make_vertex_params(M_kick, initial_Q, Delta_vec_kick, Quad67_kick, mu, Q_Eg2, (ev_m, ec_m))
        if force_delta_zero:
            # Normal branch: no pairing kernel, no gap seed (Δ ≡ 0 is imposed; building the Cooper vertex here only cost time and its seed polluted the residual).
            return {'mu': mu, 'M_kick': M_kick, 'Delta_vec': np.zeros(_N_DELTA, dtype=complex), 'Quad67': Quad67_kick, 'lambda_lin_max': 0.0,
                    'V_cap': V_cap, 'Gamma_tau': Gamma_tau, 'vertex_cache': None, 'gap_map': None}

        # --- Linearised BdG+RPA eigenproblem ---
        vertex_cache = self.compute_pairing_kernel_and_build_cache(M_kick, initial_Q, Quad67_kick, mu, Gamma_tau, V_JT_corr, V_cap)

        lambda_lin_max = float(vertex_cache['lambda_lin_max'])
        lambda_excess = max(0.0, lambda_lin_max - 1.0) / max(lambda_lin_max, 1e-12)

        # --- Gap seed ---
        # A supplied gap (T-scan, bisection, hand-built s+id state) IS the start state. Replacing it by the linear Δ = 0 mode loses the metastable SC branch of a
        # first-order transition (there Δ = 0 is linearly stable, so the seed would be probe-size) and, through |Δ|-phases, the sign structure of the gap.
        gap_map = None
        if float(np.linalg.norm(Delta_vec_kick)) >= _DELTA_ABS_FLOOR:
            Delta_vec_kick = np.array(Delta_vec_kick, dtype=complex)          # copy: the caller's seed array must not be modified below
        else:
            # Cold start: the gap-map mode and amplitude ('stable', Δ = 0 attracting: a probe-size seed along the same mode); no map result: the FS-kernel seed at the BCS scale
            gap_map = self._gap_map_seed(M_kick, initial_Q, Quad67_kick, mu, t_eff, vertex_cache, lambda_lin_max, verbose)
            if gap_map is not None:
                frac = gap_map['v']
                amp = gap_map['amp'] if gap_map['status'] in ('root', 'amplifying') else _DELTA_ABS_FLOOR
            else:
                frac = np.asarray(vertex_cache['frac_seed_signed'], dtype=complex)
                amp = t_eff * math.exp(-1.0 / lambda_lin_max) if lambda_lin_max >= 1.0 else _DELTA_ABS_FLOOR
            Delta_vec_kick = float(np.clip(amp, _DELTA_ABS_FLOOR, _KICK_DELTA_MAX_FRAC * t_eff)) * np.asarray(frac, dtype=complex)

        # --- Early Hessian in the seed neighbourhood ---
        hk_early = self.compute_hessian(M_kick, initial_Q, Delta_vec_kick, Quad67_kick, mu, V_JT_corr, Q_Eg2, vertex_cache)
        lambda_min = hk_early['lambda_min']

        M_n = M_kick.copy()
        ev_n, ec_n = np.linalg.eigh(vbdg._build_H_stack(self.k_points, M_n, initial_Q, Delta_vec_kick, Quad67_kick, mu, out=vbdg._H_stack))
        if lambda_min < 0.0:
            # physical_dir basis: [M_Γ6, M_Γ7a, M_Γ7b, M_Sint, Q, Δ] = _MOM_NAMES + (Q, Δ)
            step = self._project_kick_from_hessian(hk_early, (_EARLY_KICK_BASE + lambda_excess) * min(1.0, abs(lambda_min)), sign_ref=initial_Q)
            M_kick = np.clip(M_kick + step[:_N_MOM], -_KICK_M_CLIP_ABS, _KICK_M_CLIP_ABS)
        else:
            _rpa_afm_seed = self._rpa_closure(M_kick, initial_Q, Delta_vec_kick, Quad67_kick, mu, np.array([np.pi, np.pi]), Gamma_tau, V_JT_corr, (ev_n, ec_n), apply_diamagnetic_QQ=True)
            reduction = _KICK_REDUCTION_AMP * np.maximum(0.0, (np.abs(M_kick) - _KICK_M_EXCESS_CTR)) * max(0.0, (_rpa_afm_seed['stoner'] - _KICK_JCHI_EXCESS_CTR)) * lambda_excess
            M_kick = M_kick * (1.0 - reduction)
        
        eg_coeff = np.einsum('aij,ij->a', _PAIR_KRAMERS_MATRICES.conj(), self.p.pair7b_basis[1], optimize=True) / 2.0
        spec = {}
        for name, phase_value in seed_complex_phase.items():
            if name.endswith('_Eg'):          # optional Eg-partner phase of harmonic `name`, read below
                continue
            phase = float(phase_value)
            h = _IRREP_NAMES.index(name)
            phase_eg = float(seed_complex_phase.get(f'{name}_Eg', phase))
            for branch in range(_N_GAP_BRANCHES):
                for comp in range(_N_PAIR_COMPONENTS):
                    ph = phase_eg if branch == 1 and abs(eg_coeff[comp]) > 1e-10 else phase
                    spec[branch * _N_BRANCH_IRREP + comp * _N_IRREP + h] = ph
        idx = list(spec)
        Delta_vec_kick[idx] *= np.exp(1j * np.fromiter(spec.values(), dtype=float))      # rotate, do not overwrite: |Δ|·e^{iφ} would erase every relative sign

        Quad67_kick = self._trw_quadrupole(M_n, ev_n, ec_n)
        mu, _ = self._find_mu_for_density(M_kick, initial_Q, Delta_vec_kick, Quad67_kick, mu)
        ev_n, ec_n = np.linalg.eigh(vbdg._build_H_stack(self.k_points, M_kick, initial_Q, Delta_vec_kick, Quad67_kick, mu, out=vbdg._H_stack))
        Gamma_tau, _, V_JT_corr, V_cap, _ = self._make_vertex_params(M_kick, initial_Q, Delta_vec_kick, Quad67_kick, mu, Q_Eg2, (ev_n, ec_n), vertex_cache, verbose)
        _D_before = np.asarray(Delta_vec_kick, dtype=complex).copy()
        Delta_vec_kick, vertex_cache = vbdg.compute_gap_eq_vectorized(M_kick, initial_Q, Delta_vec_kick, Quad67_kick, mu, t_eff, Gamma_tau, V_JT_corr, V_cap, 0.0, None, ev_n, ec_n, vertex_cache, verbose=verbose)
        # The final undamped map can increase the distance to the fixed point when the local gain rho = max|G(Δ)|/max|Δ| exceeds 1.
        _rho_loc = float(np.max(np.abs(Delta_vec_kick))) / max(float(np.max(np.abs(_D_before))), 1e-300)
        _alpha = min(1.0, 2.0 / (1.0 + _rho_loc))
        if _alpha < 1.0:
            Delta_vec_kick = _D_before + _alpha * (np.asarray(Delta_vec_kick, dtype=complex) - _D_before)
        _scf_log('GAP-MAP', f"final kick step: local gain rho={_rho_loc:.3f} → damping α={_alpha:.3f}", verbose)

        Quad67_kick = self._trw_quadrupole(M_kick, ev_n, ec_n)
        mu, _ = self._find_mu_for_density(M_kick, initial_Q, Delta_vec_kick, Quad67_kick, mu)
        ev_n, ec_n = np.linalg.eigh(vbdg._build_H_stack(self.k_points, M_kick, initial_Q, Delta_vec_kick, Quad67_kick, mu, out=vbdg._H_stack))

        return {'mu': mu, 'M_kick': M_kick, 'Delta_vec': Delta_vec_kick, 'Quad67': self._trw_quadrupole(M_kick, ev_n, ec_n),
                'lambda_lin_max': lambda_lin_max, 'V_cap': V_cap, 'Gamma_tau': Gamma_tau, 'vertex_cache': vertex_cache,
                'gap_map': (None if gap_map is None else {k: gap_map[k] for k in ('status', 'amp', 'lam_map', 'n_eval')})}

    def _vertex_matrix_at_Q(self, M: np.ndarray, Qv: float, Quad67: np.ndarray, mu: float, Gamma_tau: float, V_JT_corr: float, V_cap: float) -> Tuple[float, np.array, np.array]:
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
        lin = self.compute_pairing_kernel_and_build_cache(M, Qv, Quad67, mu, Gamma_tau, V_JT_corr, V_cap)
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

    def solve_self_consistent(self, seed_complex_phase: Dict[str, float], initial_M: Optional[np.ndarray] = None, initial_Q: Optional[float] = None, initial_Delta: Optional[np.ndarray] = None, initial_Quad67: Optional[np.ndarray] = None, initial_mu: Optional[float] = None, Q_Eg2: float = 0.0, force_delta_zero=False, force_Q_zero=False, max_iter: int = _MAX_ITER, verbose: bool = False) -> Dict:
        """        Coupled (M, Q, Δ, Ξ, μ) SCF: Anderson-accelerated fixed point + LM Newton.

                Order parameters: M staggered moments (Weiss field of the exchange on the RISB quasi-particles); Q the B1g distortion (Å, zero in the AFM normal
                state by symmetry); Δ_vec the gap amplitudes; Ξ = Quad67; μ fixes ⟨n⟩ = 1 − δ (Newton + brentq) and is re-solved at every accepted point.

                Per iteration:
                  1. BdG diagonalisation → M_bdg, ⟨τ_x⟩, ⟨B1g⟩, pair amplitudes.
                  2. SC + JT active: Quad67 (Γ6–Γ7 singlet amplitude) enters the J_B1g transverse Weiss field; the BdG cache is rebuilt.
                  3. Gap equation Δ_out = V(q)·F with the Δ = 0 RPA vertex and the RISB pair legs; the leading kernel eigenvector is blended in (_ALPHA_MIX_2X2)
                     so that a slope toward the dominant channel exists even at |Δ| ≈ 0.
                  4. Cluster correction of the mechanical stiffness in Q.
                  5. M: LM-damped Newton step blended with the linearly mixed fixed point M_bdg.
                  6. Q (solve_Q_slave): bracketed root of the Hellmann–Feynman force (⟨∂H/∂Q⟩ + exchange and elastic terms + ∂E_cond/∂Q, cached V_irrep) in a
                     local window around the current Q (branch-continuous between the ±Q wells; V_irrep is frozen at Q_in). Nested: Q moves only after the
                     inner (Δ, Ξ, M) problem at the current Q has converged (envelope theorem); until then Q is held and the iteration never counts as converged.
                  7. Anderson mixing of (Q, |Δ_s|, |Δ_d|), then μ re-solved at the mixed point (μ stays out of the Anderson history).
                  8. Adaptive α: α₀/(1 + Λ_inst), Λ_inst = EMA[max(λ_pair, λ_JT, J·χ_SS)]; halved with history reset on divergence; damped past/near the QCP;
                     limit-cycle detectors for |Δ| (_CYCLE_THRESHOLD, _CYCLE_DAMP_FAC) and for Q (α_Q and the Q window halved).

                Converged when max(|ΔM|, |ΔQ|, |ΔΔ_s|, |ΔΔ_d|) < tol and |n − (1 − δ)| < 10·tol. Post-convergence: Hessian, linearised λ_max and gap symmetry,
                χ₀(q_AFM), χ_τ / λ_JT, Λ_inst, FS-resolved ∂λ/∂Q.
"""
        converged = False
        Q0 = 0.0 if (force_Q_zero or initial_Q is None) else float(initial_Q)
        kick = self._scf_kick(seed_complex_phase, initial_M, Q0, initial_Delta, initial_Quad67, initial_mu, Q_Eg2, force_delta_zero, verbose)

        M = kick['M_kick']
        _Delta_vec = kick['Delta_vec']
        _Quad67 = kick['Quad67']
        mu = kick['mu']
        _lambda_lin_max = kick['lambda_lin_max']
        _alpha = max(_KICK_MIXING_FLOOR, _MIXING / (1 + _KICK_MIXING_SCALE * np.log1p(_lambda_lin_max)))  # adaptive mixing
        _Gamma_tau = kick['Gamma_tau']
        _V_cap = kick['V_cap']
        _vertex_cache = kick['vertex_cache']
        _chi_SS_sc_pipi = 0.0
        _chi_SQ_sc_pipi = 0.0
        _chi_SQ_sc_q0 = 0.0

        history = {'M': [], 'Q': [], 'Delta_total': [], 'F_cluster': [], 'mixing': []}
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
        _inner_diff: float = float('inf')          # residual of the inner (Δ, Ξ, M) problem at fixed Q in the previous iteration: the Q step waits for it to fall below tol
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
        mu, n_kspace = self._find_mu_for_density(M, Q, _Delta_vec, _Quad67, mu)
        _bdg_ev_sc, _bdg_ec_sc = np.linalg.eigh(_vbdg._build_H_stack(self.k_points, M, Q, _Delta_vec, _Quad67, mu, out=_vbdg._H_stack))

        for iteration in range(max_iter):
            if force_delta_zero:
                _Delta_vec = np.zeros(_N_DELTA, dtype=complex)
            
            _iter_t0 = _time.time()

            _Quad67_previous = _Quad67.copy()
            _Quad67 = self._trw_quadrupole(M, _bdg_ev_sc, _bdg_ec_sc)
            _Quad67 = _Quad67 + self._xi_cluster_shift(M, Q, _Delta_vec, _Quad67_previous, mu)       # Ξ closure = ∂F_tot/∂Ξ = 0 (cluster term included; zero at Q = 0)
            _quad67_residual = float(np.max(np.abs(_Quad67 - _Quad67_previous)))

            # J_eff = J(q_AFM) of the cluster exchange, the explicit second/third-neighbour tensors included: the AFM-point value of the same J(q) used q-resolved below.
            _J_eff = _m2_weighted_J(self.p._exchange_J_q(Q, np.pi, np.pi), M)

            _t_eff = self.p.renorm.g_t * self.p.hopping_scale(Q)
            _Gamma_tau, F_cluster, _V_JT_corr, _V_cap, _F_can = self._make_vertex_params(M, Q, _Delta_vec, _Quad67, mu, Q_Eg2, (_bdg_ev_sc, _bdg_ec_sc), _vertex_cache)

            # ── SC-state (Δ≠0) RPA determinant ──────────────
            _rpa_pipi = self._rpa_closure(M, Q, _Delta_vec, _Quad67, mu, np.array([np.pi, np.pi]), _Gamma_tau, _V_JT_corr, (_bdg_ev_sc, _bdg_ec_sc), apply_diamagnetic_QQ=True)
            _chi_SS_sc_pipi, _chi_SQ_sc_pipi = _rpa_pipi['chi_SS'], _rpa_pipi['chi_SQ']
            _det_afm_sc = _rpa_pipi['det']
            _stoner_sc = float(_rpa_pipi['stoner'])
            _afm_unstable_sc = False  # set below from the total M Hessian and transverse RPA mass
            if verbose:     # q = 0 closure: logged only
                _rpa_q0_sc = self._rpa_closure(M, Q, _Delta_vec, _Quad67, mu, np.zeros(2), _Gamma_tau, _V_JT_corr, (_bdg_ev_sc, _bdg_ec_sc), apply_diamagnetic_QQ=True)
                _chi_SQ_sc_q0 = _rpa_q0_sc['chi_SQ']
            
            # Update Λ_inst: Rayleigh λ_pair, λ_JT=(g²/K)·χ_QQ, J·χ_SS
            if _vertex_cache is not None:
                _Lambda_raw = float(np.clip(_vertex_cache['lambda_lin_max'], 0.0, 10.0))
                _lambda_lin_max = (1-_EMA_NEW_WEIGHT) * _lambda_lin_max + _EMA_NEW_WEIGHT * _Lambda_raw

            # Gap equation (SC branch only): V(q) always from the Δ = 0 χ₀, BdG amplitudes (u, v) from the SC state; damped fixed point + Anderson on |Δ| below.
            # Normal branch: Δ ≡ 0 is imposed. The gap map is NOT evaluated: its seed of a Δ = 0 state is not a residual of this branch (it blocked convergence), and the
            # Cooper vertex is not needed for the normal-state functional (E_cond(Δ = 0) = 0).
            if force_delta_zero:
                Delta_out = np.zeros(_N_DELTA, dtype=complex)
                Delta_vec_mixed = Delta_out.copy()
            else:
                Delta_out, _vertex_cache = _vbdg.compute_gap_eq_vectorized(M, Q, _Delta_vec, _Quad67, mu, _t_eff, _Gamma_tau, _V_JT_corr, _V_cap, _det_afm_control, _solve_state, _bdg_ev_sc, _bdg_ec_sc, _vertex_cache, verbose and iteration == 10)
                Delta_vec_mixed = self._blend_update_candidates(_Delta_vec, Delta_out, Delta_out, alpha=_alpha, beta=0.0)

            # Nested Q: the frozen-Δ/vertex Q profile is the reduced one only at the fixed point of the inner (Δ, Ξ, M) problem at the current Q (envelope theorem),
            # so Q is held until that problem has converged; the raw minimum is only logged, and a held step never counts as converged (no Q residual).
            _null_frac = float('nan')                      # weight of Δ on the non-attractive modes of the current (possibly just rebuilt) vertex, relative to its total weight (logged)
            if isinstance(_vertex_cache, dict) and not force_delta_zero:
                _stiff = _sector_stiff_fraction(_Delta_vec, _V_JT_corr, _vertex_cache)
                _null_frac = float(_stiff[0] / max(_stiff[1], 1e-300))
            _q_hold = bool(_inner_diff >= self.p.tol)

            # Local Q window: the vertex cache is frozen at the CURRENT Q, so the profile is only trusted around it.  Radius ≥ 5·tol so that a window-limited step can never pass the convergence test.
            if not force_Q_zero:
                Q_out, _qslave_info = self.solve_Q_slave(M, Q, _Delta_vec, _Quad67, mu, _V_JT_corr, _q_trust_scale, vertex_cache=_vertex_cache)
                _Q_out_raw = Q_out
                if _q_hold:
                    Q_out = Q  # no Q step (and no Q residual) while Δ is not at the gap-equation fixed point of the current vertex; the raw value is only logged
                # Primary 2D Anderson vector (|Δ_s7a|/t₀, |Δ_d7a|/t₀), O(1) for a balanced least squares; every other amplitude gets its own Anderson step
                # (a state dominated by them is not stuck on the slowest path and does not spoil the primary block's conditioning).
                Q_mixed = float(np.clip(Q + _alpha_Q * (Q_out - Q), -_Q_CAP, _Q_CAP))
                if abs(Q_mixed) >= _Q_CAP - 1e-12:
                    _scf_log("JT-WARN",
                       f"  ⚠ Q is pinned at the cap ±{_Q_CAP:.2f} Å (t_x/t0 = {(_BOND_LENGTH_D0 / (_BOND_LENGTH_D0 - _Q_CAP))**_HOP_PI_DIST_EXP:.2f}, t_y/t0 = {(_BOND_LENGTH_D0 / (_BOND_LENGTH_D0 + _Q_CAP))**_HOP_PI_DIST_EXP:.2f}): the normal state is most likely B1g-unstable "
                       f"(K_lattice = {self.p.K_lattice:.2f} eV/Å² too soft for the d^-7 hopping law) — this Q is not a physical solution")
                if verbose:
                    _mir_txt  = ('n/a' if not np.isfinite(_qslave_info['F_mirror']) else f"{_qslave_info['F_mirror']*1e3:+.4f} meV")
                    _noise_ratio = (abs(_qslave_info['F_mirror']) / max(_qslave_info['dF_window_ueV'] * 1e-6, 1e-12)
                                    if np.isfinite(_qslave_info['F_mirror']) and _qslave_info['dF_window_ueV'] > 1e-6 else float('nan'))
                    _noise_flag = ('≈ ±Q branches degenerate (<10% of window depth): Z2-symmetric profile, the sign of Q* is spontaneous (set by the seed); only Re(Δ_A1g Δ_B1g*) ≠ 0 lifts it' if np.isfinite(_noise_ratio) and _noise_ratio < 0.1
                                else '✓ ±Q branches split (> window depth): linear γ·Q·Re(Δ_A1g Δ_B1g*) coupling, or a Δ/Quad67/cache asymmetry' if np.isfinite(_noise_ratio) and _noise_ratio > 1.0
                                else '~ mixed')
                    _scf_log("Q-SLAVE",
                        f"  Q_in={Q:+.5f} → Q_out={_Q_out_raw:+.5f} → Q_next={Q_mixed:+.5f} Å  win=±{0.5 * (_qslave_info['hi_w'] - _qslave_info['lo_w']):.4f}  ΔF_win={_qslave_info['dF_window_ueV']:.1f}  μeV"
                        f"  ({'edge' if _qslave_info['edge'] else 'interior min'})  F(−Q)−F(+Q)={_mir_txt}  |mirror|/window-depth={_noise_ratio:.2f}  {_noise_flag}  Δ non-attractive={_null_frac:.1e}"
                        + (f"  [Q HELD: the inner (Δ, Ξ, M) problem at this Q is not converged yet (residual {_inner_diff:.1e} ≥ tol {self.p.tol:.0e}); the raw Q_out is not applied]" if _q_hold else ""))
            else:
                Q_out   = 0.0
                Q_mixed = 0.0

            # Anderson acceleration acts on every band/harmonic amplitude; work with magnitudes and restore the physical complex phases after the least-squares step.
            if not force_delta_zero:
                _mag_in = np.abs(_Delta_vec) / max(self.p.t0, 1e-12)
                _mag_out = np.abs(Delta_vec_mixed) / max(self.p.t0, 1e-12)
                scf_x_hist.append(_mag_in.copy())
                scf_f_hist.append(_mag_out.copy())
                _mag_new = self._anderson_mix(scf_x_hist, scf_f_hist, m=5, alpha=_alpha)
                _phase_new = np.divide(Delta_vec_mixed, np.abs(Delta_vec_mixed), out=np.ones(_N_DELTA, dtype=complex), where=np.abs(Delta_vec_mixed) > _MATH_EPS)
                Delta_vec_mixed = np.clip(_mag_new * self.p.t0, 0.0, 1.0) * _phase_new

            # Run history: total |Δ| across ALL _N_DELTA channels (monitors the limit cycle).
            _delta_run_hist.append(float(np.sum(np.abs(Delta_vec_mixed))))
            _q_run_hist.append(Q_mixed)

            # V_s/V_d/K are irrelevant here: the elastic and condensation terms have zero M-derivatives.
            grad_M, Hess_M = self.compute_dF_dM_and_hessian(M, Q, _Delta_vec, _Quad67, mu, _V_JT_corr, Q_Eg2, _vertex_cache)
            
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
            M_bdg = self.p.renorm.at(M).physical_moments(_vbdg.compute_channel_staggered_magnetizations(Q, _Delta_vec, mu, _bdg_ev_sc, _bdg_ec_sc))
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
            # The inner (Δ, Ξ, M) part of it decides whether the next iteration may move Q (nested Q update).
            _inner_diff = max(
                _r_newton,
                float(np.max(np.abs(np.abs(Delta_out) - np.abs(_Delta_vec)))),
                float(self._relative_phase_change(_Delta_vec, Delta_out)),
                _quad67_residual,
            )
            _max_diff = max(_inner_diff, float(abs(Q_out - Q)))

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
                    if float(np.sum(np.abs(Delta_vec_mixed)) / self.p.renorm.Delta_CF) * max(abs(_Quad67)) > _JT_ACT_THR:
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
                    np.abs(np.diagonal(_vertex_cache['V_irrep'])[self._pair_symmetry()['b1g_basis']]), initial=0.0)) > _V_CUT):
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
                    f"  F_can={_F_can:.4f} eV  Γ_τ={_Gamma_tau*1000:.2f} meV"
                    f"  α={_alpha:.4f}  {(_time.time() - _iter_t0):3.0f}s/it")
                _scf_log("SCF-STAB",
                    f"  Q_fluct={F_cluster['Q_fluct']:.3f}  F_cluster={F_cluster['F_per_site']:.4f} eV  K_cluster={F_cluster['Delta_K_cluster']:+.4f}"
                    f"  |Δ|₂={float(np.linalg.norm(np.abs(_Delta_vec))):.4e}"
                    f"  Δ: {_fmt_amplitude_line(_Delta_vec, _PAIR_BASIS_NAMES, top_n=4)}")
                _scf_log("SCF-TRW",
                    f"  Quad67_a: {_fmt_amplitude_line(_Quad67[_IDX_7A_ARR], _IRREP_NAMES, top_n=4)}"
                    f"  Quad67_b: {_fmt_amplitude_line(_Quad67[_IDX_7B_ARR], _IRREP_NAMES, top_n=4)}"
                    f"  Quad67_ab: {_fmt_amplitude_line(_Quad67[_IDX_7AB_ARR], _IRREP_NAMES, top_n=4)}")

                _scf_log("SCF-RPA", f"  λmax_RPA^SC: q=0={_rpa_q0_sc['stoner']:+.3f}  q=(π,π)={_stoner_sc:+.3f}  χSQ_sc(q=π,π)={_chi_SQ_sc_pipi:.4f}  χSQ_sc(q=0)={_chi_SQ_sc_q0:.4f}"
                         + (f"  V_JT_corr*χQQ(q): (0,0)={_V_JT_corr*_vertex_cache['chi_QQ_q0']:.4f}  (π,π)={_V_JT_corr*_vertex_cache['chi_QQ_afm']:.4f}"
                            f"  V_diag: {_fmt_amplitude_line(np.real(np.diagonal(_vertex_cache['V_irrep'])), _PAIR_BASIS_NAMES, top_n=4, signed=True)}  lead={_vertex_cache.get('leading_sector')}"
                            if _vertex_cache is not None else ""))

            mu_new, n_kspace_new = self._find_mu_for_density(M_mixed, Q_mixed, Delta_vec_mixed, _Quad67, mu)

            history['M'].append(M_mixed.copy())
            history['Q'].append(abs(Q_mixed))
            history['Delta_total'].append(float(np.sum(np.abs(Delta_vec_mixed))))
            history['F_cluster'].append(F_cluster['F_per_site'])
            history['mixing'].append(_alpha)

            if Q_mixed != Q:
                _inner_diff = float('inf')                 # Q moved: the inner (Δ, Ξ, M) problem has to converge again at the new Q before the next Q step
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
                _vbdg._build_H_stack(self.k_points, M, Q, _Delta_vec, _Quad67, mu, out=_vbdg._H_stack)
                )
            
            # Saddle-escape: |Δ|≈0 + negative Hessian eigenvalue → kick along λ_min eigenvector.
            Delta_total = float(np.sum(np.abs(_Delta_vec)))
            if (not force_delta_zero) and Delta_total < 5.0 * self.p.tol and iteration > 3 and iteration % 8 == 0:
                _hk = self.compute_hessian(M, Q, _Delta_vec, _Quad67, mu, _V_JT_corr, Q_Eg2, _vertex_cache)
                
                lambda_min = _hk['lambda_min']
                if np.isfinite(lambda_min) and lambda_min < 0:
                    _kick_damp = 1.0 / (1.0 + _lambda_lin_max)   # Kick magnitude Λ-damped: 1/(1+Λ)
                    _curvature = min(abs(lambda_min), 1.0)
                    _kick_mag  = _KICK_BASE_FRACTION * _kick_damp * _curvature
                    step = self._project_kick_from_hessian(_hk, _kick_mag)

                    # Gentle pull toward the Γ6-only Stoner estimate: detect overshoot via M[0], then shrink all moments uniformly to preserve their relative weights.
                    _M_phys_est = self.refine_M_state(*self._default_state(), verbose=False)[0][0]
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
                        Q = 0.0 if force_Q_zero else float(np.clip(Q + step[_I_Q], -_Q_CAP, _Q_CAP))
                        _Delta_vec = np.clip(_D_kick_signed * _hk['Delta_frac'], 0.0, 0.3) * _phase_old
                        scf_x_hist.clear()
                        scf_f_hist.clear()
                        _vertex_cache = None
                        _inner_diff = float('inf')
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
                    and abs(n_kspace - (1 - self.p.target_doping)) < self.p.tol * 10):
                converged = True
                break

        if verbose and _stoner_sc >= _RPA_STONER_WARN:
            _scf_log("SCF-RES", f"⚠ RPA pole proximity at (π,π): Moriya-damped λmax_RPA^SC={_stoner_sc:.5f}.")

        _raw_converged = bool(converged)       # tolerance-level convergence of the iteration, before the stationarity / QCP / Mott policies below
        if not converged and verbose:
            _scf_log("SCF-RES",
                f"⚠ no conv after {max_iter} iters,  max_diff={_max_diff:.2e}  dens_err={abs(n_kspace-(1-self.p.target_doping)):.2e}"
                f"  M={np.array2string(M, precision=4)}  Q={Q:+.4f}  |Δ|(total)={float(np.linalg.norm(_Delta_vec)):.4f}  dyn={_scf_dynamics_regime}"
                f"{'  [ansatz unstable]' if _ansatz_unstable_ever else ''}")

        # ── SC branch: final vertex at the converged normal-state part and the FS gap diagnostics (the normal branch carries no Cooper vertex) ──
        _has_gap = (not force_delta_zero) and float(np.linalg.norm(_Delta_vec)) >= _DELTA_ABS_FLOOR      # same criterion as the 'collapsed' SC branch of the Tc scan
        if not force_delta_zero:
            if _vertex_cache is None:
                _vertex_cache = self.compute_pairing_kernel_and_build_cache(M, Q, _Quad67, mu, _Gamma_tau, _V_JT_corr, _V_cap, det_afm_sc=_det_afm_sc)
            _vertex_cache = self.scf_gap_diagnostics(_Delta_vec, self._get_chi0_norm_cache(M, Q, _Quad67, mu, _vbdg), _vertex_cache)
            if verbose and _has_gap:
                _ec = _econd_consistency(_Delta_vec, _V_JT_corr, _vertex_cache)
                _ema_ok = _EMA_CONV_TOL <= 0.0 or _solve_state.ema_gap < _EMA_CONV_TOL
                _scf_log("E_COND-CHECK", f"  E_cond(reg)={_ec['E_reg']*1e3:+.4f} meV  E_cond(exact HS)={_ec['E_exact']*1e3:+.4f} meV  weight of Δ on repulsive modes={_ec['w_rep']:.2e}  spurious/physical gradient={_ec['grad_ratio']:.2e}  EMA lag of V_diag={_solve_state.ema_gap:.2e}  → {'✓ fixed point is stationary in F_can' if _ec['w_rep'] < 1e-3 and _ema_ok else '⚠ F_can and the gap equation disagree here'}")

        _Dsummary = np.sqrt(np.sum(np.abs(_delta_branch_view(_Delta_vec))**2, axis=1))
        _Delta_s_mag, _Delta_d_mag = (float(np.linalg.norm(part)) for part in self.gap_irrep_parts(_Delta_vec))     # A1g, B1g irreps (not form factors)
        _Delta_irrep_scf_mag = np.sqrt(np.sum(_Dsummary**2, axis=0))

        _dlam_dQ_fs = float('nan')     # only meaningful once converged with a non-negligible gap
        _hot_spot_frac = 0.0

        # ── FS-resolved ∂λ/∂Q and gap-channel decomposition (SC state only) ──────
        if converged and _has_gap:
            # Adaptive finite-difference step: 5 % of |Q| protects against noise at larger distortions.
            _dQ_step = max(_DQ_FS_VERTEX, _DQ_FS_VERTEX_FRAC * abs(Q))
            lmax_p, V_diag_p, sec_p = self._vertex_matrix_at_Q(M, Q + _dQ_step, _Quad67, mu, _Gamma_tau, _V_JT_corr, _V_cap)
            lmax_m, V_diag_m, sec_m = self._vertex_matrix_at_Q(M, Q - _dQ_step, _Quad67, mu, _Gamma_tau, _V_JT_corr, _V_cap)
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

            # Symmetry of the converged gap and of the leading linear mode, from the complete pair matrices.
            _sym_scf = _IRREP_NAMES[int(np.argmax(_Delta_irrep_scf_mag))]      # dominant form-factor harmonic (not an irrep of the pair)
            _sym_lin_label = _vertex_cache['sym_lin']
            _w_scf = self.gap_irrep_weights(_Delta_vec)
            _e_lin = np.zeros(_N_DELTA, dtype=complex)
            _e_lin[_PAIR_BASIS_NAMES.index(_sym_lin_label)] = 1.0
            _w_lin = self.gap_irrep_weights(_e_lin)
            _scf_irrep, _lin_irrep = max(_w_scf, key=_w_scf.get), max(_w_lin, key=_w_lin.get)
            _sym_mismatch = _scf_irrep != _lin_irrep
            gap_symmetry = (", ".join(f"{k} {v:.0%}" for k, v in sorted(_w_scf.items(), key=lambda kv: -kv[1]) if v >= 0.005)
                            + f"; lin={_sym_lin_label} ({_lin_irrep}), dominant SCF harmonic={_sym_scf}: "
                            + ("leading irrep differs (nonlinear)" if _sym_mismatch else "same leading irrep"))

            if verbose:
                _neg_note = ('  [⚠ λ<0: FS-avg repulsive — instability requires nodal sign change]'
                            if _vertex_cache['lambda_lin_max'] < 0 else '')
                _scf_log("SCF-RES",
                    f"  ∂λ/∂Q(FS)={_dlam_dQ_fs:+.4f} eV⁻¹"
                    f"  {'✓ SC condensate enhances pairing at hot spots' if np.isfinite(_dlam_dQ_fs) and _dlam_dQ_fs > 0 else '⚠ SC-JT FS coupling absent'}"
                    f"  hot_spot_frac={_hot_spot_frac:.2f}  {'[concentrated]' if _hot_spot_frac > 0.6 else '[diffuse]' if _hot_spot_frac > 0.3 else '[anti-nodal suppressed]'}")
                _scf_log("SCF-RES",
                    f"  λ_FS,proj={_vertex_cache['lambda_lin_max']:.3f}"
                    f"  λ_D4h={{{', '.join(f'{key}:{_lambda_by_d4h_vc[key]:.4f}' for key in ('A1g', 'A2g', 'B1g', 'B2g', 'Eu'))}}}   [{gap_symmetry}]{_neg_note}"
                    f"  |Δ_7a|({','.join(_IRREP_NAMES)})={np.array2string(_Delta_irrep_scf_mag * 1000, precision=3)}meV"
                    f"  unresolved_weight={float(_vertex_cache['unresolved_weight']) * 100:.1f}%"
                    f"  {'[NL SYMMETRY MIXING]' if (_sym_mismatch and _Delta_s_mag > 1e-5 and _Delta_d_mag > 1e-5) else ''}")

        if verbose and converged:
            _scf_log("SCF-RES",
                f"  dyn={_scf_dynamics_regime}{'  ⚠ ANSATZ UNSTABLE' if _ansatz_unstable_ever else ''}"
                f"  χ_SQ^SC(π,π)={_chi_SQ_sc_pipi:+.5f} eV⁻¹  χ_SQ/χ_SS={_chi_SQ_sc_pipi / _chi_SS_sc_pipi if abs(_chi_SS_sc_pipi) > 1e-12 else float('nan'):+.4f}"
                f"  [{'strong' if abs(_chi_SQ_sc_pipi) > 0.10 else 'moderate' if abs(_chi_SQ_sc_pipi) > 0.02 else 'weak'}]"
                f"  BdG-closure defect max|M_bdg − M| = {_M_bdg_defect:.2e} (M is fixed by the stationarity of F_tot)")

        # ── Mott / BEC filter of a SUPERCONDUCTING state (incoherent band, or ξ/a < 1). A state without a gap has no coherence length and is never filtered:
        #    applying the ξ test to Δ = 0 (ξ ≡ 0) declared every normal-state run and every collapsed SC branch "not converged".
        _mott_suspect = bool(_has_gap and ((self.p.renorm.g_t < _G_T_COHERENCE_MIN) or (_vertex_cache['xi_nodal'] < 1.0)))
        if _mott_suspect:
            _Delta_vec = np.zeros(_N_DELTA, dtype=complex)
            converged = False
            if verbose:
                _reason = 'g_t<min (Mott)' if self.p.renorm.g_t < _G_T_COHERENCE_MIN else f"ξ/a={_vertex_cache['xi_nodal']:.2f}<1 (BEC)"
                _scf_log("SCF-RES", f"⚠ MOTT-SUSPECT [{_reason}]  g_t={self.p.renorm.g_t:.3f}  ξ/a={_vertex_cache['xi_nodal']:.2f}  — gap suppressed")

        _dFc_ref = self._dFc_reference(mu)
        _dFc_sc  = self._dF_cluster(M, Q, _Delta_vec, _Quad67, mu)[0]

        _final_grad_M, _final_Hess_M = self.compute_dF_dM_and_hessian(M, Q, _Delta_vec, _Quad67, mu, _V_JT_corr, Q_Eg2, _vertex_cache)
        _final_M_eigs = np.linalg.eigvalsh(0.5 * (_final_Hess_M + _final_Hess_M.T))
        _M_grad_max = float(np.max(np.abs(_final_grad_M)))
        _M_hessian_min = float(_final_M_eigs[0])
        _M_stationary = bool(_M_grad_max < max(5.0 * self.p.tol, _POLISH_GRAD_TOL))
        _M_longitudinal_stable = bool(_M_hessian_min >= _HESS_NEG_TOL)

        _transverse_stability = None
        if converged:
            _bdg_ev_final, _bdg_ec_final = np.linalg.eigh(_vbdg._build_H_stack(self.k_points, M, Q, _Delta_vec, _Quad67, mu, out=_vbdg._H_stack))
            _dHdQ_final = self._calc_dHdQ(M, Q, _Quad67, mu)
            _transverse_stability = self._transverse_stability_grid(M, Q, _Delta_vec, _Quad67, mu, _Gamma_tau, _V_JT_corr, (_bdg_ev_final, _bdg_ec_final), _dHdQ_final)
            if verbose:
                _scf_log("SCF-TRANSVERSE", f"min transverse RPA mass={_transverse_stability['mass_min']:+.4e} at q={np.array2string(_transverse_stability['q_min'], precision=3)}; max χ_perp={_transverse_stability['chi_perp_max']:.4e} at q={np.array2string(_transverse_stability['q_chi_max'], precision=3)} ({_transverse_stability['n_q']} q points)")

        _transverse_unstable = bool(_transverse_stability is not None and not _transverse_stability['stable'])
        _past_qcp = bool((not _M_longitudinal_stable) or _transverse_unstable)
        _converged_reported = bool(converged) and _M_stationary and not _past_qcp
        if verbose and not _M_stationary:
            _scf_log("SCF-RES", f"M is not stationary in F_phys: max|∇_M F|={_M_grad_max:.3e}; converged=False")
        if _past_qcp:
            _t_note = '' if _transverse_stability is None else f", transverse mass={_transverse_stability['mass_min']:+.3e}"
            _scf_log("SCF-RES", f"⚠ AFM-UNSTABLE: λmin(H_M)={_M_hessian_min:+.3e}{_t_note}; total F_phys / transverse stability rejects the collinear state (Moriya-damped λmax_RPA^SC={_stoner_sc:.4f}, det={_det_afm_sc:+.4g})")

        _kappa_ok = abs(Q) < self.p.kappa_Q_max
        if not _kappa_ok:
            _scf_log("JT-WARN", f"⚠ |Q| = {abs(Q):.4f} Å ≥ {self.p.kappa_Q_max:.2f} Å: beyond the κ(Q) ED grid (±{_KAPPA_Q_GRID_MAX} Å) the power-law extrapolation is verified only while the d1d1 reference space stays isolated — J(Q) and the JT energetics at this Q are not reliable")

        _vc = _vertex_cache if isinstance(_vertex_cache, dict) else {}
        # the reported (branch-comparison) energy: variational F_var on the returned state, the same functional as compute_full_relaxed_stiffness
        _mu_v, _n_v = self._find_mu_for_density(M, Q, _Delta_vec, _Quad67, mu)
        _F_var, _F_reg_gap = self._variational_free_energy(M, Q, _Delta_vec, _Quad67, _mu_v, _n_v, _V_JT_corr, Q_Eg2, _vertex_cache if isinstance(_vertex_cache, dict) else None)
        if verbose and abs(_F_reg_gap) > 1e-6:
            _scf_log("SCF-RES", f"variational F = {_F_var:+.6f} eV; the regularised SCF functional is {_F_reg_gap * 1e3:+.3f} meV higher (repulsive pair modes charged |Δ|²/|a|)")
        return {
            # state
            'M': M, 'Q': Q, 'mu': mu, 'n_kspace': n_kspace, 'Delta_vec': _Delta_vec, 'Quad67': _Quad67, 'V_JT_corr': _V_JT_corr, 'target_doping': self.p.target_doping,
            'F_bdg': _F_var + (_dFc_sc - _dFc_ref), 'F_bdg_regularised': _F_can + (_dFc_sc - _dFc_ref), 'F_reg_minus_var': _F_reg_gap, 'J_eff': _J_eff, 'history': history,
            # convergence and stability policy
            'converged': _converged_reported, 'scf_iteration_converged': _raw_converged, 'past_qcp': _past_qcp, 'mott_suspect': _mott_suspect,
            'M_stationary': _M_stationary, 'M_hessian_min': _M_hessian_min, 'stoner_final': float(_stoner_sc), 'det_afm_final': _det_afm_sc,
            'ansatz_unstable': _ansatz_unstable_ever, 'scf_dynamics_regime': _scf_dynamics_regime, 'kappa_reliable': _kappa_ok,
            # gap summary (SC branch; NaN / False for the normal branch)
            'Delta_s': _Delta_s_mag, 'Delta_d': _Delta_d_mag, 'dlam_dQ_fs': _dlam_dQ_fs,
            'lambda_lin_max': float(_vc.get('lambda_lin_max', float('nan'))),
            'lambda_lin_max_FS': float(_vc.get('lambda_lin_max_FS', float('nan'))),
            'lambda_lin_max_all': float(_vc.get('lambda_lin_max_all', float('nan'))),
            'xi_nodal': float(_vc.get('xi_nodal', float('nan'))),
            'xi_antinodal': float(_vc.get('xi_antinodal', float('nan'))), 'xi_Gamma6': float(_vc.get('xi_Gamma6', float('nan'))), 'xi_Gamma7': float(_vc.get('xi_Gamma7', float('nan'))),
            'valid_BdG': bool(_vc.get('valid_BdG', False)), 'orbital_selective': bool(_vc.get('orbital_selective', False)),
            'vertex_cache': _vertex_cache,
        }

    def solve_Q_slave(self, M: np.ndarray, Q_prev: float, Delta_vec: np.ndarray, Quad67: np.ndarray, mu_guess: float, V_JT_corr: float, q_trust_scale: float = 1.0, vertex_cache: Optional[dict] = None) -> Tuple[float, dict]:
        """
        Q-profile minimization: F_total(Q) = F_can(Q) + ΔF_cluster(Q) − ΔF_cluster(0).

        Trust-region search in [Q_prev − Q_trust, Q_prev + Q_trust] with _Q_WINDOW_NPTS points. V_irrep is frozen at Q_prev and strongly Q-dependent, so the profile is only trustworthy
        near Q_prev; the B1g profile is a shallow, almost symmetric double well (Z2 partners differ by a few μeV — less than the cache drift from one iteration to the next), 
        A trust region around the current Q is branch-continuous BY CONSTRUCTION without modifying F. If the profile is flat to numerical noise (< _Q_FLAT_EV), Q_prev is returned unchanged.

        Envelope theorem: the Schur term (Δ-relaxation) is NOT part of the Q equation; it only changes the curvature (K_relaxed vs K_frozen); the SCF fixpoint is stationary on F_total by construction.
        """
        profile = QProfile(self, M, Delta_vec, Quad67, mu_guess, V_JT_corr, 0.0, vertex_cache)
        r_w = q_trust_scale * (_Q_TRUST_ABS + _Q_TRUST_REL * abs(Q_prev))
        lo_w, hi_w = max(-_Q_CAP, float(Q_prev) - r_w), min(_Q_CAP, float(Q_prev) + r_w)

        Qs = np.linspace(lo_w, hi_w, _Q_WINDOW_NPTS)
        Fs = np.array([profile.free_energy(q) for q in Qs], dtype=float)
        i_min = int(np.argmin(Fs))

        if float(Fs.max() - Fs.min()) < _Q_FLAT_EV:
            Q_loc, edge = float(Q_prev), False
        elif i_min == 0 or i_min == len(Qs) - 1:
            Q_loc, edge = float(Qs[i_min]), True
        else:
            # force root between the grid neighbours of the minimum, accepted only with positive curvature
            Q_loc, edge = float(Qs[i_min]), False
            lo, hi = float(Qs[i_min - 1]), float(Qs[i_min + 1])
            if profile.force(lo) * profile.force(hi) < 0.0:
                Q_root = float(brentq(profile.force, lo, hi, xtol=1e-6, rtol=1e-10))
                eps_c, _ = _q_fd_step(Q_root)
                if profile.force(Q_root + eps_c) > profile.force(Q_root - eps_c):
                    Q_loc = Q_root

        F_mirror = float(profile.free_energy(-Q_loc) - profile.free_energy(Q_loc)) if abs(Q_loc) > 1e-4 else float('nan')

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

    def _dFc_reference(self, mu_guess):
        """
        Beyond-MF cluster correction at the fully normal reference state: M = 0, Q = 0, Delta = 0, Quad67 = 0.
        This is a fixed additive reference for all SCF states at the same doping and renormalisation.
        """
        if self._dFc_ref is None:
            zM = np.zeros(_N_MOM, dtype=float)
            zD = np.zeros(_N_DELTA, dtype=complex)
            zX = np.zeros(_N_QUAD67, dtype=complex)
            mu_ref, _ = self._find_mu_for_density(zM, 0.0, zD, zX, mu_guess)
            self._dFc_ref = float(self._dF_cluster(zM, 0.0, zD, zX, mu_ref)[0])
        return self._dFc_ref

    def compute_hessian(self, M: np.ndarray, Q: float, Delta_vec: np.ndarray, Quad67: np.ndarray, mu: float, V_JT_corr: float, Q_Eg2: float, vertex_cache: dict = None, probe_all_delta: bool = False, full_amp_max_channels: int = _HESS_FULL_MAX_CH) -> Dict:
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

        _dFc_ref = self._dFc_reference(mu)

        def free_energy_at(x: np.ndarray) -> float:
            m_vals     = x[:_N_MOM]
            q_val      = x[_I_Q]
            delta_val  = x[_I_D]
            d_vec      = phase * abs(delta_val) * Delta_frac
            _mu_i, _n_i = self._find_mu_for_density(m_vals, q_val, d_vec, Quad67, self._mu_n_at(M, q_val, Delta_vec, Quad67, mu)[0])
            F_bulk = self._canonical_free_energy(m_vals, q_val, d_vec, Quad67, _mu_i, V_JT_corr, Q_Eg2, vertex_cache, mu_n=(_mu_i, _n_i))
            return F_bulk + (self._dF_cluster(m_vals, q_val, d_vec, Quad67, _mu_i)[0] - _dFc_ref)

        x0 = np.concatenate((np.asarray(M, dtype=float), [Q, Delta]))
        F0, grad_x, H = _fd_grad_hessian(free_energy_at, x0, eps_x, need_grad=True)
        _P_gauge = _moment_gauge_projector(self.p._exchange_J_q(Q, np.pi, np.pi))
        grad_x = np.asarray(grad_x, dtype=float).copy()
        grad_x[:_N_MOM] = _P_gauge @ grad_x[:_N_MOM]
        H = _stiffen_gauge(H, _P_gauge)
        _evals, _evecs = np.linalg.eigh(H)

        # beyond-MF correction at x0
        F_bulk_x0 = self._canonical_free_energy(M, Q, Delta_vec, Quad67, mu, V_JT_corr, Q_Eg2, vertex_cache)
        
        t_eff = self.p.renorm.g_t * self.p.hopping_scale(Q)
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
            'fd_noise_x':         4.0 * _FULL_RELAX_F_NOISE / np.outer(eps_x, eps_x),      # finite-difference noise of every Hessian element (F noise _FULL_RELAX_F_NOISE)
            'newton_step_x':      _step_x,
            'step_tol_x':         _tol_x,
            'delta_probe_off':    bool(float(np.linalg.norm(Delta_vec)) < _DELTA_ABS_FLOOR),      # no gap: |Δ| is a boundary coordinate (F even in Δ); the stability is Λ(T) < 1, not an FD curvature at noise level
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
                _mu_i, _n_i = self._find_mu_for_density(M, Q, D_in, Quad67, mu)          # density-consistent μ of the probed point (bulk AND cluster term)
                return (self._canonical_free_energy(M, Q, D_in, Quad67, _mu_i, V_JT_corr, Q_Eg2, vertex_cache, mu_n=(_mu_i, _n_i) ) + self._dF_cluster( M, Q, D_in, Quad67, _mu_i)[0] - _dFc_ref)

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

    def _xi_cluster_shift(self, M: np.ndarray, Q: float, Delta_vec: np.ndarray, Quad67: np.ndarray, mu: float) -> np.ndarray:
        """δΞ such that Ξ = ⟨Ô⟩ + δΞ is stationary for F_tot = F_bulk + ΔF_cluster: ∂F_bulk/∂Ξ = H_dc (Ξ − ⟨Ô⟩) (E_dc is the double-counting partner of the one-body TRW term),
        so δΞ = −H_dc⁺ dΔF_cluster/dΞ. The cluster sees Ξ only through the FS-averaged TRW amplitudes p = Σ_i w_i Ξ_i (`_cluster_trw_matrices`); dΔF_cluster/dp by central
        differences along minimum-norm carrier directions, at fixed density: μ is re-solved at every probe point, as in every other derivative of F_tot (∂F_bulk/∂Ξ at
        fixed N is the Hellmann–Feynman term, the cluster keeps its ∂ΔF_cluster/∂μ · ∂μ/∂Ξ). Zero at Q = 0 (both terms ∝ J_B1g(Q), odd in Q) and when no irrep carries a cluster TRW weight."""
        if abs(Q) < _XI_SHIFT_Q_MIN:
            return np.zeros(_N_QUAD67, dtype=complex)
        _, w = self._cluster_fs_projection(M, Q, Quad67, mu)
        g = np.zeros(2 * _N_QUAD67)
        for is_nn in (True, False):
            irr = [i for i, nm in enumerate(_IRREP_NAMES) if abs(float(w[i])) > 1e-14 and (_is_nn_bond(nm) if is_nn else _is_nnn_bond(nm))]
            if not irr:
                continue
            ww = np.array([float(w[i]) for i in irr])
            for arr in _IDX_TRW:
                for part in (1.0, 1j):
                    u = np.zeros(_N_QUAD67, dtype=complex)
                    u[[int(arr[i]) for i in irr]] = part * ww / float(ww @ ww)
                    dfp, dfm = (self._dF_cluster(M, Q, Delta_vec, X, self._mu_n_at(M, Q, Delta_vec, X, mu)[0])[0] for X in (Quad67 + _XI_SHIFT_FD_H * u, Quad67 - _XI_SHIFT_FD_H * u))
                    dfdp = (dfp - dfm) / (2.0 * _XI_SHIFT_FD_H)
                    for k, i in enumerate(irr):
                        g[int(arr[i]) + (0 if part == 1.0 else _N_QUAD67)] += ww[k] * dfdp
        if not np.any(g):
            return np.zeros(_N_QUAD67, dtype=complex)

        # Real Hessian of the TRW double-counting term E_dc(Ξ) in x = (ReΞ, ImΞ) (exactly quadratic: polarisation identity on the σd-paired components).
        idx = sorted({int(arr[_IRREP_NAMES.index(c)]) for a, b in _SIGMA_D_PAIRS for c in (a, b, _PARTNER_PAIRS.get(a, a)) for arr in _IDX_TRW})
        coords = idx + [_N_QUAD67 + i for i in idx]
        H = np.zeros((2 * _N_QUAD67, 2 * _N_QUAD67))
        e1 = {}
        for i in coords:
            x = np.zeros(2 * _N_QUAD67)
            x[i] = 1.0
            e1[i] = self._trw_dc_energy(Q, x[:_N_QUAD67] + 1j * x[_N_QUAD67:])
            H[i, i] = 2.0 * e1[i]
        for a_, i in enumerate(coords):
            for j in coords[a_ + 1:]:
                x = np.zeros(2 * _N_QUAD67)
                x[i] = 1.0
                x[j] = 1.0
                H[i, j] = H[j, i] = self._trw_dc_energy(Q, x[:_N_QUAD67] + 1j * x[_N_QUAD67:]) - e1[i] - e1[j]

        dx = -np.linalg.pinv(H, rcond=1e-10) @ g
        return dx[:_N_QUAD67] + 1j * dx[_N_QUAD67:]

    def _vertex_Q_derivative(self, M: np.ndarray, Q: float, Quad67: np.ndarray, mu: float) -> Tuple[np.ndarray, np.ndarray]:
        """(∂V/∂Q, ∂²V/∂Q²) of the Cooper vertex (all orbital pair blocks jointly) by central differences of kernels rebuilt at Q − h, Q, Q + h (normal-state ingredients
        at the given M, Ξ, all three alike) on the Fermi-surface sample of Q, pinned: a re-selected thermal sample changes by whole orbits between stencil
        points and makes the differences non-smooth (measured: V′ from h and 2h stencils 47 % apart, V″ 74 %). Cached on the solver and reused while Q and M
        stay within _DVDQ_REUSE_Q / _DVDQ_REUSE_M of the point."""
        c = getattr(self, '_dVdQ_cache', None)
        if c is not None and abs(c['Q'] - Q) < _DVDQ_REUSE_Q and float(np.max(np.abs(c['M'] - M))) < _DVDQ_REUSE_M and c['kT'] == self.kT:
            return c['dV'], c['d2V']
        zD = np.zeros(_N_DELTA, dtype=complex)
        V = []
        mu_c, _ = self._find_mu_for_density(M, Q, zD, Quad67, mu)
        self._fs_pin = self._get_fs_points(M, Q, Quad67, mu_c, store_cache=False)
        for q in (Q + _PRESCREEN_DQ, Q, Q - _PRESCREEN_DQ):
            mu_q, _ = self._find_mu_for_density(M, q, zD, Quad67, mu)
            Gt, _, VJ, Vc, _ = self._make_vertex_params(M, q, zD, Quad67, mu_q)
            V.append(np.asarray(self.compute_pairing_kernel_and_build_cache(M, q, Quad67, mu_q, Gt, VJ, Vc)['V_irrep'], dtype=complex))
        self._fs_pin = None
        dV, d2V = (V[0] - V[2]) / (2.0 * _PRESCREEN_DQ), (V[0] - 2.0 * V[1] + V[2]) / _PRESCREEN_DQ ** 2
        self._dVdQ_cache = {'Q': float(Q), 'M': np.asarray(M, dtype=float).copy(), 'kT': self.kT, 'dV': dV, 'd2V': d2V}
        return dV, d2V

    def _vertex_at(self, M: np.ndarray, Q: float, Quad67: np.ndarray, mu: float, vertex_cache: dict) -> np.ndarray:
        """Cooper vertex at Q from a cache built at Q_c: V(Q_c) + δV′ + ½δ²V″, δ = Q − Q_c (_vertex_Q_derivative at the given M, Ξ; not taken at δ = 0)."""
        V_c, Q_c = np.asarray(vertex_cache['V_irrep'], dtype=complex), float(vertex_cache['Q'])
        if Q == Q_c:
            return V_c
        dV, d2V = self._vertex_Q_derivative(M, Q_c, Quad67, mu)
        return V_c + (Q - Q_c) * dV + 0.5 * (Q - Q_c) ** 2 * d2V

    def _vertex_force_term(self, M: np.ndarray, Delta_vec: np.ndarray, Quad67: np.ndarray, mu: float, vertex_cache: Optional[dict]) -> Tuple[float, float]:
        """(Q_c, c1): the vertex part of F_tot(Q) to first order about the build point Q_c of the cache, F ∋ −(Q − Q_c)·c1, c1 = _PAIR_FIELD_HF·Re A†(∂V/∂Q)A
        (E_HS = _PAIR_FIELD_HF·Δ†V(Q)⁻¹Δ and V⁻¹Δ = A at the gap fixed point). (0, 0) without a gap or a vertex."""
        if vertex_cache is None or float(np.linalg.norm(Delta_vec)) < _DELTA_ABS_FLOOR or 'Q' not in vertex_cache:
            return 0.0, 0.0
        Q_c = float(vertex_cache['Q'])
        dV, _ = self._vertex_Q_derivative(M, Q_c, Quad67, mu)
        mu_c, _ = self._find_mu_for_density(M, Q_c, Delta_vec, Quad67, mu)
        ev, ec = np.linalg.eigh(self._get_vbdg()._build_H_stack(self.k_points, M, Q_c, Delta_vec, Quad67, mu_c))
        A = _compute_pair_correlator(self.k_weights, self.Phi_irrep_k, ev, ec, self.kT)
        c1 = _PAIR_FIELD_HF * float(np.real(A.conj() @ dV @ A))
        return Q_c, c1

    def compute_full_relaxed_stiffness_of(self, res: dict, Q: Optional[float] = None) -> dict:
        """`compute_full_relaxed_stiffness` of an SCF result at Q (default: its own Q), expanded about that result's own (M, Δ, Ξ, μ) and vertex cache (Ξ is the converged Ξ = ⟨Ô⟩, not 0)."""
        Q = res['Q'] if Q is None else Q
        _, _, V_JT, _, _ = self._make_vertex_params(res['M'], Q, res['Delta_vec'], res['Quad67'], res['mu'], vertex_cache=res['vertex_cache'])
        return self.compute_full_relaxed_stiffness(res['M'], Q, res['Delta_vec'], res['Quad67'], res['mu'], V_JT, 0.0, vertex_cache=res['vertex_cache'])

    def compute_full_relaxed_stiffness(self, M: np.ndarray, Q: float, Delta_vec: np.ndarray, Quad67: np.ndarray, mu: float, V_JT_corr: float, Q_Eg2: float = 0.0, vertex_cache: Optional[dict] = None) -> dict:
        """Joint stationarity and stability of F_tot = F_bulk + ΔF_cluster at fixed density.

        Ξ includes the cluster correction δΞ_cl(w) to first order in w = (Q, M) (∂_w δΞ_cl by central differences); the vertex is V(Q_c) + δ V′ + ½δ² V″
        (δ = Q − Q_c), so the HS energy 2Re(Δ†A) − A†V(Q)A carries the A†V″A curvature; stability uses that signed exact energy. The Thouless test of the
        (Δ, Ξ) map takes the largest-real-part eigenvalues (stability of the stationary point) and also checks the spectral radius and the reality of
        the leading eigenvalue: a complex leading pair with |λ| ≥ 1 is not accepted.
        """
        vb = self._get_vbdg()
        has_gap = bool(vertex_cache is not None and float(np.linalg.norm(Delta_vec)) >= _DELTA_ABS_FLOOR)
        nD, nX = (_N_DELTA if has_gap else 0), _N_QUAD67
        n_x = 2 * nD + 2 * nX
        dV, d2V = self._vertex_Q_derivative(M, float(vertex_cache['Q']), Quad67, mu) if has_gap else (None, None)
        dX_cl = self._xi_cluster_shift(M, Q, Delta_vec, Quad67, mu)
        hxi = np.concatenate([[max(_q_fd_step(Q)[0], 10.0 * _XI_SHIFT_Q_MIN), 0.0], np.maximum(1e-3, 1e-3 * np.abs(np.asarray(M, dtype=float)))])
        dXdw = np.zeros((2 + _N_MOM, _N_QUAD67), dtype=complex)                      # ∂δΞ_cl/∂w (Q_Eg2 does not enter the cluster shift)
        for i in [0] + list(range(2, 2 + _N_MOM)):
            e = np.zeros(2 + _N_MOM); e[i] = hxi[i]
            Mp, Mm = np.asarray(M, dtype=float) + e[2:], np.asarray(M, dtype=float) - e[2:]
            dXdw[i] = (self._xi_cluster_shift(Mp, Q + e[0], Delta_vec, Quad67, mu) - self._xi_cluster_shift(Mm, Q - e[0], Delta_vec, Quad67, mu)) / (2.0 * hxi[i])
        _ref = self._dFc_reference(mu)

        def pack(D: np.ndarray, X: np.ndarray) -> np.ndarray:
            return np.concatenate(([D.real, D.imag] if has_gap else []) + [X.real, X.imag])

        x0 = pack(Delta_vec, Quad67)
        w0 = np.concatenate([[float(Q), float(Q_Eg2)], np.asarray(M, dtype=float)])          # w = (Q, Q_Eg2, M)

        def solve_state(w: np.ndarray, x: np.ndarray):
            D = (x[:nD] + 1j * x[nD:2 * nD]) if has_gap else np.zeros(_N_DELTA, dtype=complex)
            o = 2 * nD
            X = x[o:o + nX] + 1j * x[o + nX:]
            mu_w, n_w = self._find_mu_for_density(w[2:], float(w[0]), D, X, mu)          # Q_Eg2 (E_g) shifts the density only at O(Q_Eg2²): F error O(Q_Eg2⁴)
            ev, ec = np.linalg.eigh(vb._build_H_stack(self.k_points, w[2:], float(w[0]), D, X, mu_w, Q_Eg2=float(w[1])))
            A = _compute_pair_correlator(self.k_weights, self.Phi_irrep_k, ev, ec, self.kT) if has_gap else None
            return D, X, mu_w, n_w, ev, ec, A

        def vertex_at(Qw: float) -> np.ndarray:
            return self._vertex_at(M, Qw, Quad67, mu, vertex_cache)

        def stationary_map(w: np.ndarray, x: np.ndarray) -> np.ndarray:
            D, X, mu_w, n_w, ev, ec, A = solve_state(w, x)
            if has_gap:
                V = vertex_at(float(w[0]))
                D = V @ A
            return pack(D, self._trw_quadrupole(w[2:], ev, ec) + dX_cl + (w - w0) @ dXdw)

        def F_parts(w: np.ndarray, x: np.ndarray) -> Tuple[float, float, float]:
            D, X, mu_w, n_w, ev, ec, A = solve_state(w, x)
            # the variational energy of the SCF result (exact HS term 2Re(Δ†A) − A†V(Q)A, first-order insensitive to the residual of x)
            Fb, _ = self._variational_free_energy(w[2:], float(w[0]), D, X, mu_w, n_w, V_JT_corr, float(w[1]), vertex_cache if has_gap else None, V=vertex_at(float(w[0])) if has_gap else None, A=A)
            Fc = self._dF_cluster(w[2:], float(w[0]), D, X, mu_w)[0] - _ref
            return Fb + Fc, Fb, Fc

        # gauge direction (U(1): δΔ = iΔ) and the deflated Jacobian
        gdir = pack(1j * Delta_vec, np.zeros(nX, dtype=complex)) if has_gap else np.zeros(n_x)
        gn = float(np.linalg.norm(gdir))
        ghat = gdir / gn if gn > 0.0 else gdir
        
        def deflate_gauge(v: np.ndarray) -> np.ndarray:
            return v - ghat * float(ghat @ v) if gn > 0.0 else v
        
        G0 = stationary_map(w0, x0)
        res_x = float(np.max(np.abs(G0 - x0)))

        def map_jacobian_vec(v: np.ndarray) -> np.ndarray:
            v = deflate_gauge(np.asarray(v, dtype=float).ravel())
            return deflate_gauge((stationary_map(w0, x0 + _THOULESS_H * v) - stationary_map(w0, x0 - _THOULESS_H * v)) / (2.0 * _THOULESS_H))

        opJ = LinearOperator((n_x, n_x), matvec=map_jacobian_vec, dtype=float)
        _probe = deflate_gauge(np.random.default_rng(7).standard_normal(n_x))
        th_converged = True
        if float(np.linalg.norm(map_jacobian_vec(_probe))) <= 1e-12 * float(np.linalg.norm(_probe)):
            ev_J = np.zeros(1)                                   # the map does not depend on x (e.g. Ξ at Q = 0, where every TRW coupling ∝ J_B1g(Q) vanishes)
        else:
            ev_by = {}
            for which in ('LR', 'LM'):
                try:
                    ev_by[which] = eigs(opJ, k=min(4, n_x - 2), which=which, tol=1e-5, ncv=min(24, n_x - 1), maxiter=400, v0=_probe, return_eigenvectors=False)
                except ArpackNoConvergence as exc:              # the converged subset need not contain the leading eigenvalue: no verdict from it
                    ev_by[which] = exc.eigenvalues
                    th_converged = False
                except ArpackError:
                    ev_by[which] = np.array([np.nan])
                    th_converged = False
            ev_J = np.concatenate([ev_by['LR'], ev_by['LM']])
        th_lead = ev_J[int(np.nanargmax(ev_J.real))] if len(ev_J) and np.any(np.isfinite(ev_J.real)) else complex('nan')
        th_max = float(np.real(th_lead))
        th_rho = float(np.nanmax(np.abs(ev_J))) if len(ev_J) else float('nan')
        th_imag = float(abs(np.imag(th_lead)))
        th_complex = bool(th_imag > _THOULESS_IMAG_RTOL * max(abs(th_lead), 1e-12) and th_rho >= 1.0)
        th_ok = bool(th_converged and th_max < 1.0 - _THOULESS_TOL and not th_complex)

        # linear response x' = (1 − J)⁻¹ ∂G/∂w_i
        hw = np.concatenate([[_q_fd_step(Q)[0], _q_fd_step(Q_Eg2)[0]], np.maximum(1e-3, 1e-3 * np.abs(np.asarray(M, dtype=float)))])
        opA = LinearOperator((n_x, n_x), matvec=lambda v: deflate_gauge(np.asarray(v, dtype=float).ravel()) - map_jacobian_vec(v), dtype=float)
        xp, lin_res = [], 0.0
        for i in range(w0.size):
            e = np.zeros_like(w0); e[i] = hw[i]
            b = deflate_gauge((stationary_map(w0 + e, x0) - stationary_map(w0 - e, x0)) / (2.0 * hw[i]))
            if not np.any(b):
                xp.append(np.zeros(n_x)); continue
            sol, info = gmres(opA, b, rtol=_JOINT_GMRES_TOL, atol=0.0, restart=40, maxiter=6)
            r_rel = float(np.linalg.norm(opA.matvec(sol) - b) / max(float(np.linalg.norm(b)), 1e-300))
            lin_res = max(lin_res, r_rel if (info == 0 and np.all(np.isfinite(sol))) else float('inf'))
            xp.append(deflate_gauge(sol))
        xp = np.array(xp)
        lin_ok = bool(lin_res <= 10.0 * _JOINT_GMRES_TOL)

        cache: Dict[bytes, Tuple[float, float, float]] = {}
        def relaxed_free_energy(dw: np.ndarray) -> Tuple[float, float, float]:
            k = np.round(dw, 14).tobytes()
            if k not in cache:
                cache[k] = F_parts(w0 + dw, x0 + (dw / hw) @ (xp * hw[:, None]))
            return cache[k]

        def frozen_free_energy(dQ: float) -> float:
            return F_parts(w0 + np.r_[dQ, 0.0, np.zeros(_N_MOM)], x0)[0]

        nw = w0.size
        Hw, gw, gw_parts = np.zeros((nw, nw)), np.zeros(nw), np.zeros((2, nw))
        F0 = relaxed_free_energy(np.zeros(nw))[0]
        for i in range(nw):
            ei = np.zeros(nw); ei[i] = hw[i]
            Fp, Fm = relaxed_free_energy(ei), relaxed_free_energy(-ei)
            gw[i] = (Fp[0] - Fm[0]) / (2.0 * hw[i])
            gw_parts[:, i] = (np.array(Fp[1:]) - np.array(Fm[1:])) / (2.0 * hw[i])
            Hw[i, i] = (Fp[0] - 2.0 * F0 + Fm[0]) / hw[i] ** 2
            for j in range(i):
                ej = np.zeros(nw); ej[j] = hw[j]
                Hw[i, j] = Hw[j, i] = (relaxed_free_energy(ei + ej)[0] - relaxed_free_energy(ei - ej)[0] - relaxed_free_energy(-ei + ej)[0] + relaxed_free_energy(-ei - ej)[0]) / (4.0 * hw[i] * hw[j])
        hq = hw[0]
        K_frozen = float((-frozen_free_energy(2 * hq) + 16 * frozen_free_energy(hq) - 30 * F0 + 16 * frozen_free_energy(-hq) - frozen_free_energy(-2 * hq)) / (12 * hq ** 2))

        # the exact gauge of the moment block (zero modes of the Weiss tensor) as in compute_hessian
        _P_gauge = _moment_gauge_projector(self.p._exchange_J_q(Q, np.pi, np.pi))
        Hs = Hw.copy(); Hs[2:, 2:] = _stiffen_gauge(Hw[2:, 2:], _P_gauge)
        gw[2:] = _P_gauge @ gw[2:]
        noise = 4.0 * _FULL_RELAX_F_NOISE / np.outer(hw, hw)
        HMM = Hs[1:, 1:]                                                                  # Q frozen: (Q_Eg2, M) block
        noise_MM = float(np.linalg.norm(noise[1:, 1:]))
        wM = np.linalg.eigvalsh(0.5 * (HMM + HMM.T))
        K_rel = float(Hs[0, 0] - Hs[0, 1:] @ np.linalg.pinv(HMM, rcond=1e-10) @ Hs[1:, 0])
        _o = [0] + list(range(2, nw))
        K_eg2 = float(Hs[1, 1] - Hs[1, _o] @ np.linalg.pinv(Hs[np.ix_(_o, _o)], rcond=1e-10) @ Hs[_o, 1])
        min_eig = float(np.linalg.eigvalsh(0.5 * (Hs + Hs.T))[0])
        step = _stationarity_step(Hs, gw, float(np.linalg.norm(noise)))            # a free gradient along a flat direction counts (not filtered to the positive subspace)
        tol_w = np.maximum(_HESS_STEP_TOL_FACTOR * self.p.tol, _HESS_STEP_FRAC * np.abs(w0))
        map_ok = bool(res_x <= max(10.0 * self.p.tol * max(float(np.max(np.abs(x0))), 1e-3), 1e-9))
        stationary = bool(np.all(np.abs(step) <= tol_w) and map_ok)                     # NaN compares False
        M_ok = bool(wM[0] > -max(abs(_HESS_NEG_TOL), noise_MM))
        well = bool(stationary and th_ok and M_ok and lin_ok)
        reason = 'ok' if well else '; '.join(m for m, bad in (
            (f"not stationary in the free energy (predicted step {float(np.max(np.abs(step))):.2e} with curvatures floored at the FD noise; free gradient {np.array2string(gw, precision=2)})", not np.all(np.abs(step) <= tol_w)),
            (f"mean-field map not converged (residual {res_x:.2e})", not map_ok),
            (f"linear response (1 − J)x′ = ∂G/∂w not solved (GMRES relative residual {lin_res:.1e})", not lin_ok),
            ("(Δ, Ξ) map eigenvalues not converged (Arnoldi): no Thouless verdict", not th_converged),
            (f"mean-field (Δ, Ξ) Thouless eigenvalue {th_max:.4f} ≥ 1 − {_THOULESS_TOL:g}: the state is a saddle in the order-parameter space", th_converged and not th_ok and not th_complex),
            (f"leading (Δ, Ξ) map eigenvalue is complex ({th_lead:.4f}) with spectral radius {th_rho:.4f} ≥ 1: the real-part Thouless test is not conclusive", th_complex),
            (f"reduced Hessian H̃ over (Q_Eg2, M) has λ_min = {float(wM[0]):+.2e}", not M_ok)) if bad)
        _gnames = ['Q', 'Q_Eg2', *_MOM_NAMES]
        coverage = (f"all {_N_DELTA} complex Δ and {_N_QUAD67} complex Ξ (mean fields eliminated; Thouless λ_max = {th_max:.4f}, ρ = {th_rho:.4f}, |Im λ_max| = {th_imag:.1e})" if has_gap
                    else f"all {_N_QUAD67} complex Ξ (Δ ≡ 0 branch: pairing stability is Λ(T) < 1; Thouless λ_max(Ξ) = {th_max:.4f}, ρ = {th_rho:.4f})")
        return {
            'K_full_relaxed': K_rel, 'K_Eg2_relaxed': K_eg2, 'min_eig_full': min_eig, 'partial': False, 'coverage': coverage,
            'component_coverage': {}, 'component_balanced': True,
            'grad_names': _gnames, 'grad_total': gw.copy(), 'grad_bulk': gw_parts[0].copy(), 'grad_cluster': gw_parts[1].copy(),
            'well_defined': well, 'reason': reason, 'K_frozen_full': K_frozen,
            'K_schur_M': float(Hs[0, 0]), 'K_schur_Delta': float(Hs[0, 0]), 'K_schur_Xi': float(Hs[0, 0]),          # mean fields relaxed jointly: H̃_QQ (M frozen)
            'grad_Q': float(gw[0]), 'step_y_max': float(np.max(np.abs(step))), 'min_eig_yy': float(wM[0]),
            'fd_noise': {'F': float(_FULL_RELAX_F_NOISE), 'H_yy_fro': noise_MM}, 'flat_bound': 0.0, 'n_flat_modes': 0,
            'delta_channels': ['all'] if has_gap else [], 'xi_channels': ['all'],
            'thouless_max': th_max, 'thouless_eigs': np.asarray(ev_J), 'thouless_spectral_radius': th_rho, 'thouless_lead_imag': th_imag, 'map_residual': res_x,
            'thouless_converged': th_converged, 'linear_response_residual': lin_res, 'stationarity_step': step, 'stationarity_tol': tol_w,
            'hessian_w': Hs, 'xi_cluster_shift_max': float(np.max(np.abs(dX_cl))), 'xi_cluster_shift_dQ_max': float(np.max(np.abs(dXdw[0]))), 'xi_cluster_shift_dw': dXdw,
            'vertex_dVdQ_norm': float(np.linalg.norm(dV)) if has_gap else 0.0, 'vertex_d2VdQ2_norm': float(np.linalg.norm(d2V)) if has_gap else 0.0,
        }

    def solve_fixed_gap_amplitude(self, eta, Q: float, M: np.ndarray, Delta_vec: np.ndarray, Quad67: np.ndarray, mu: float, vertex_cache: dict, verbose: bool = False) -> Dict[str, Any]:
        """Mean-field state at FIXED amplitudes η (eV: a number, or the complex amplitudes of the m leading linear gap modes) and fixed Q: the Lyapunov–Schmidt reduction
        of the gap equation. Δ = Ψη + Δ_⊥, (Ψ, Φ, λ) = vertex_cache['gap_map_modes'] (JΨ = Ψ diag λ, Φ†Ψ = 1, Φ†Δ_⊥ = 0); several modes hold e.g. both members of a
        near-degenerate pair and their relative phase. The complement solves P_⊥(V(Q)A − Δ) = 0, P_⊥ = 1 − ΨΦ†, by Δ ← Δ + P_⊥P(VA − Δ): P (the cache
        preconditioner) commutes with ΨΦ†, so the fixed points are exactly those of the complement equation. Ξ = ⟨Ô⟩ + δΞ_cl and μ (fixed density) relax with it,
        M by _polish_M_newton, alternating until M and δΞ_cl stop moving. V(Q) = _vertex_at about the cache build point: the vertex belongs to the normal state of
        the cache and is not rebuilt ('xi_drift' measures how far Ξ moved from that state).
        F = F_var + ΔF_cluster − ΔF_cluster,ref is the reduced Landau function F(η), a variational upper bound. G = Φ†VA is the reduced gap map: the full gap
        equation holds where G = η, which is also where ∂F/∂η = 0; Λ(η) = Re η†G/|η|² → λ_1 as η → 0 along mode 1."""
        eta = np.atleast_1d(np.asarray(eta, dtype=complex))
        Psi, Phi, lam_modes = vertex_cache['gap_map_modes']
        if len(eta) > Psi.shape[1]:
            raise ValueError(f"solve_fixed_gap_amplitude: {len(eta)} amplitudes, but the vertex has {Psi.shape[1]} attractive linear gap modes")
        Psi, Phi = np.asarray(Psi[:, :len(eta)], dtype=complex), np.asarray(Phi[:, :len(eta)], dtype=complex)
        vb, P = self._get_vbdg(), np.asarray(vertex_cache['gap_preconditioner'], dtype=complex)
        V = self._vertex_at(vertex_cache['M'], Q, vertex_cache['Quad67'], mu, vertex_cache)
        scale = max(float(np.max(np.abs(eta))), self.kT)
        M, X = np.asarray(M, dtype=float).copy(), np.asarray(Quad67, dtype=complex).copy()
        D = np.asarray(Delta_vec, dtype=complex) + Psi @ (eta - Phi.conj().T @ Delta_vec)
        dX_cl = self._xi_cluster_shift(M, Q, D, X, mu)
        n_sweep, res, moved = 0, np.inf, np.inf
        for _ in range(_FIXED_AMP_MAX_OUTER):
            for _ in range(_FIXED_AMP_MAX_ITER):
                mu, n = self._find_mu_for_density(M, Q, D, X, mu)
                ev, ec = np.linalg.eigh(vb._build_H_stack(self.k_points, M, Q, D, X, mu, out=vb._H_stack))
                step = P @ (V @ _compute_pair_correlator(self.k_weights, self.Phi_irrep_k, ev, ec, self.kT) - D)
                step -= Psi @ (Phi.conj().T @ step)
                X_new = self._trw_quadrupole(M, ev, ec) + dX_cl
                res = max(float(np.max(np.abs(step))) / scale, float(np.max(np.abs(X_new - X))))
                D, X, n_sweep = D + step, X_new, n_sweep + 1
                if res < _FIXED_AMP_TOL:
                    break
            M_new, polish = self._polish_M_newton(M, Q, D, X, mu, vertex_cache['V_JT_corr'], 0.0, vertex_cache, verbose)
            dX_new = self._xi_cluster_shift(M_new, Q, D, X, mu)
            moved = max(float(np.max(np.abs(M_new - M))), float(np.max(np.abs(dX_new - dX_cl))))
            X, M, dX_cl = X + dX_new - dX_cl, M_new, dX_new
            if moved < self.p.tol and res < _FIXED_AMP_TOL:
                break
        mu, n = self._find_mu_for_density(M, Q, D, X, mu)
        ev, ec = np.linalg.eigh(vb._build_H_stack(self.k_points, M, Q, D, X, mu, out=vb._H_stack))
        A = _compute_pair_correlator(self.k_weights, self.Phi_irrep_k, ev, ec, self.kT)
        F_var, _ = self._variational_free_energy(M, Q, D, X, mu, n, vertex_cache['V_JT_corr'], 0.0, vertex_cache, V=V, A=A)
        F_cl = self._dF_cluster(M, Q, D, X, mu)[0] - self._dFc_reference(mu)
        G = Phi.conj().T @ (V @ A)
        norm2 = float(np.real(np.vdot(eta, eta)))
        lam_eta = float(np.real(np.vdot(eta, G))) / norm2 if norm2 > 0.0 else float(lam_modes[0])
        out = {'eta': eta, 'Q': float(Q), 'F': float(F_var + F_cl), 'F_var': float(F_var), 'F_cluster': float(F_cl), 'Lambda_eta': lam_eta, 'reduced_map': G,
               'M': M, 'Delta_vec': D, 'Quad67': X, 'mu': float(mu), 'n': float(n),
               'complement': float(np.max(np.abs(D - Psi @ eta))) / scale, 'xi_drift': float(np.max(np.abs(X - np.asarray(vertex_cache['Quad67'], dtype=complex)))),
               'residual': res, 'M_moved': moved, 'sweeps': n_sweep, 'converged': bool(res < _FIXED_AMP_TOL and moved < self.p.tol),
               'M_hessian_min': polish['hessian_min'], 'M_status': polish['status']}
        _scf_log('FIXED-AMP', f"η={_amplitude_text(eta)} meV  Q={Q:+.5f} Å  F={out['F']:+.9f} eV  Λ(η)={lam_eta:.5f}  max|Δ_⊥|/|η|={out['complement']:.3e}  |ΔΞ|={out['xi_drift']:.2e}  "
                              f"|M|={float(np.max(np.abs(M))):.2e}  res={res:.1e}  sweeps={n_sweep}  λmin(H_M)={polish['hessian_min']:+.3e}  {'✓' if out['converged'] else '✗ not converged'}", verbose)
        return out

    def fixed_gap_amplitude_scan(self, etas, M: np.ndarray, Quad67: np.ndarray, mu: float, vertex_cache: dict, verbose: bool = False) -> List[Dict[str, Any]]:
        """Reduced Landau function at η = 0 and the given amplitudes (each a number or a vector of mode amplitudes as in solve_fixed_gap_amplitude, eV; each warm-started
        from the previous one), Q = 0 vs Q relaxed. At each η: the constrained state at Q = 0 and Q ± h (h = _PRESCREEN_DQ) gives g_Q, K_Q, the B1g force and stiffness
        dF/dQ, d²F/dQ² at Q = 0 with all but η relaxed (K_Q < 0: Q is unstable at this amplitude); Q then relaxes by Newton steps on these central differences, limited
        to the trust radius _Q_TRUST_ABS + _Q_TRUST_REL|Q| and taken downhill by that radius where the curvature is not positive, halved until F decreases, to a step
        below tol. Records: 'Q0' and 'relaxed' (solve_fixed_gap_amplitude), dF_Q0 and dF (F − F(η = 0, Q = 0)), g_Q, K_Q, and K_Q at the relaxed Q."""
        h = _PRESCREEN_DQ

        def solve(eta: np.ndarray, Q: float, start: dict) -> dict:
            return self.solve_fixed_gap_amplitude(eta, Q, start['M'], start['Delta_vec'], start['Quad67'], start['mu'], vertex_cache, verbose)

        def slope_curvature(c: dict) -> Tuple[float, float]:
            Fp, Fm = solve(c['eta'], c['Q'] + h, c)['F'], solve(c['eta'], c['Q'] - h, c)['F']
            return (Fp - Fm) / (2.0 * h), (Fp - 2.0 * c['F'] + Fm) / h ** 2

        amplitudes = [np.atleast_1d(np.asarray(e, dtype=complex)) for e in etas]
        records, start = [], {'M': M, 'Delta_vec': np.zeros(_N_DELTA, dtype=complex), 'Quad67': Quad67, 'mu': mu}
        for eta in [np.zeros_like(amplitudes[0])] + amplitudes:
            q0 = solve(eta, 0.0, start)
            g0, K0 = slope_curvature(q0)
            c, g, K = q0, g0, K0
            for _ in range(_FIXED_AMP_MAX_Q_STEPS):
                r = _Q_TRUST_ABS + _Q_TRUST_REL * abs(c['Q'])
                step = float(np.clip(-g / K, -r, r)) if K > 0.0 else float(np.copysign(r, -g))
                while abs(step) >= self.p.tol:
                    trial = solve(eta, c['Q'] + step, c)
                    if trial['F'] < c['F']:
                        break
                    step *= 0.5
                if abs(step) < self.p.tol:
                    break
                c = trial
                g, K = slope_curvature(c)
            records.append({'eta': eta, 'Q0': q0, 'relaxed': c, 'g_Q': g0, 'K_Q': K0, 'K_Q_relaxed': K})
            _scf_log('FIXED-AMP', f"η={_amplitude_text(eta)} meV: g_Q={g0:+.3e} eV/Å  K_Q={K0:+.4f} eV/Å² at Q = 0;  relaxed Q*={c['Q']:+.5f} Å  K_Q*={K:+.4f} eV/Å²  "
                                  f"F(Q*) − F(0)={(c['F'] - q0['F']) * 1e6:+.2f} μeV", verbose)
            start = q0
        for rec in records:
            rec['dF_Q0'], rec['dF'] = rec['Q0']['F'] - records[0]['Q0']['F'], rec['relaxed']['F'] - records[0]['Q0']['F']
        return records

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

    def _bcs_ratio_2D(self, sc_result: dict, Tc: float, Q_Eg2: float = 0.0, refine: bool = True) -> Dict:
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

        M    = np.asarray(sc_result['M'])
        Q    = float(sc_result['Q'])
        mu   = float(sc_result['mu'])
        Quad67  = np.asarray(sc_result['Quad67'])

        fs_pts, vF, fs_idx, fs_band_idx, fs_w = self._get_fs_points(M, Q, Quad67, mu, store_cache=False)
        if len(fs_pts) == 0:
            return empty
        vbdg = self._get_vbdg()
        # Unresolved rows remain in the thermal FS sample. At a degeneracy the spectral gap is evaluated from the complete multiplet subspace.

        def _gaps_at(kpts: np.ndarray, bands: np.ndarray) -> np.ndarray:
            if bands.shape != (len(kpts),):
                raise ValueError("one signed-normal band index is required per k point")
            H_sc = vbdg._build_H_stack(kpts, M, Q, Delta_vec, Quad67, mu, Q_Eg2=Q_Eg2)
            H_0 = vbdg._build_H_stack(kpts, M, Q, np.zeros(_N_DELTA, dtype=complex), Quad67, mu, Q_Eg2=Q_Eg2)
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

        pts_s = fs_pts[selected]
        v_s = np.linalg.norm(vF[selected], axis=1) if vF is not None else np.zeros(len(selected))
        n_s = (vF[selected] / np.maximum(v_s, 1e-12)[:, None]) if vF is not None else np.zeros_like(pts_s)
        bands_s = fs_band_idx[selected]
        gaps = _gaps_at(pts_s, bands_s)

        # Line search at the ξ=0 crossing along the local FS normal
        valid = np.ones(len(selected), dtype=bool)
        if refine and vF is not None:
            H0_s = vbdg._build_H_stack(pts_s, M, Q, np.zeros(_N_DELTA, dtype=complex), Quad67, mu, Q_Eg2=Q_Eg2)
            _, _, xi_s, _ = _normal_band_frames_from_bdg(H0_s)
            xi_n = xi_s[np.arange(len(selected)), fs_band_idx[selected]]

            # Physical line-search half-window (eV → k): |Δ|/v_F scale, floored at _GAP_WIN.
            win_eV = max(_GAP_WIN, 3.0 * float(np.max(np.abs(Delta_vec))))

            for i in range(len(selected)):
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
        weights = np.asarray(fs_w)[selected][valid]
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

    def compute_Tc_linearized_normal(self, T_grid: Optional[np.ndarray] = None) -> Dict:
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
        _renorm_kT = float(self.p.renorm.kT)
        _renorm_T_mismatch = float(np.max(np.abs(T_grid / _renorm_kT - 1.0)))
        if _renorm_T_mismatch > _RENORM_KT_RTOL:
            _scf_log("RENORM-WARN", f"the RISB renormalisation (R, λ, spin and pair vertices) was computed at kT={_renorm_kT*1e3:.2f} meV and is reused on a T grid of {T_grid[0]*1e3:.2f}–{T_grid[-1]*1e3:.2f} meV "
                     f"(max |T/kT−1| = {_renorm_T_mismatch:.2f}): quasi-particle weights and local vertices are only approximate away from kT_RISB")

        zero_Delta = np.zeros(_N_DELTA, dtype=complex)
        vbdg = self._get_vbdg()
        templates = _pairing_templates_cached()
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
        # A normal-state RPA kernel is not a physical PM/AFM instability kernel after _cooper_interaction_q has globally rescaled χ0 to keep Stoner < 1.
        rpa_regularised_per_T = np.zeros(nT, dtype=bool)
        rpa_stoner_raw_per_T = np.full(nT, np.nan, dtype=float)
        rpa_chi_scale_per_T = np.ones(nT, dtype=float)

        M_seed = None
        mu_seed = None
        Q_seed = 0.0
        Quad_seed = np.zeros(_N_QUAD67, dtype=complex)
        _orig_kT = self.kT
        vec_per_T = []
        lam = np.zeros(nT, dtype=float)
        lam_re = np.zeros(nT, dtype=float)
        cplx = np.zeros(nT, dtype=bool)

        try:
            for it, T in enumerate(T_grid):
                self.kT = float(T)
                self._reset_transient_state()
                normal = self.solve_self_consistent(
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

                Gamma_tau_T, _, V_JT_corr_T, V_cap_T, _ = self._make_vertex_params(M_T, Q_T, zero_Delta, Quad_T, mu_T)
                cache_T = self.compute_pairing_kernel_and_build_cache(M_T, Q_T, Quad_T, mu_T, Gamma_tau_T, V_JT_corr_T, V_cap_T)
                V_irrep_T = np.asarray(cache_T['V_irrep'], dtype=complex)
                _rpa_info_T = cache_T.get('pair_kernel_rpa', {})
                rpa_regularised_per_T[it] = bool(_rpa_info_T.get('regularised', False))
                rpa_stoner_raw_per_T[it] = float(_rpa_info_T.get('stoner_raw', np.nan))
                rpa_chi_scale_per_T[it] = float(_rpa_info_T.get('chi0_scale', 1.0))

                # The FULL (n,i) -> (m,j) scattering matrix of all orbital pair blocks jointly, including n != m inter-sheet Cooper-pair scattering.
                B_T = V_irrep_T

                # Build H0 at this temperature and obtain gauge-invariant rank-2 normal-state Kramers projectors at k and -k.
                H0 = vbdg._build_H_stack(self.k_points, M_T, Q_T, zero_Delta, Quad_T, mu_T, out=vbdg._H_stack)
                frames = _normal_band_frames_from_bdg(H0)
                frame_k, frame_m, xi, frame_info = frames
                if not np.all(np.isfinite(xi)):
                    raise RuntimeError(f"Non-finite normal-state band energies at T={T}")

                # The same fixed-orbital full-BZ Cooper metric used by the RPA-FS cache, including complete degenerate multiplets.
                xi_minus = np.asarray(frame_info['xi_minus_k'], dtype=float)
                R_raw, gram_diag_T = _full_bz_pair_cooper_gram(frame_k, frame_m, xi, xi_minus, frame_info['degenerate_link_k'], frame_info['degenerate_link_minus_k'], templates, self.Phi_irrep_k, self.k_weights, float(T))
                err_h = float(gram_diag_T['max_response_hermiticity_defect'])
                linear_response_hermiticity_error[it] = err_h
                if err_h > 2e-6:
                    _scf_log('TC-LIN-WARN', f"Raw band-mixed Cooper metric is not Hermitian at T={T:.6g}: relative defect={err_h:.2e}")
                # The pair legs sit in the vertex B (V → A V A†); the Cooper metric R is the quasi-particle one.
                R_T = R_raw

                # Full linearized map with the same pair basis and vertex as the nonlinear gap equation.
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
                sd_exact_T = bool(pair_symmetry['sd'] is not None and self._moment_keeps_c4(M_T)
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
                        even_lab, odd_lab = _SECTOR_D4H[key]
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
            crossings = np.flatnonzero((lam[:-1] >= 1.0) & (lam[1:] < 1.0))
            i_cross = int(crossings[-1]) if crossings.size else -1
            # Do not quote a Tc crossing if either endpoint uses the Stoner-capped
            # RPA vertex: that Λ belongs to a numerical continuation kernel, not
            # to the unstable normal-state RPA.
            if i_cross >= 0 and np.any(rpa_regularised_per_T[i_cross:i_cross + 2]):
                Tc, status = float('nan'), 'rpa-regularised'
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
            'rpa_regularised_per_T': rpa_regularised_per_T,
            'rpa_stoner_raw_per_T': rpa_stoner_raw_per_T,
            'rpa_chi_scale_per_T': rpa_chi_scale_per_T,
            'sector_Lambda': sector_Lambda,
            'sector_Tc': sector_Tc,
            'irrep_Lambda': Lambda_irrep_per_T,
        }

    def compute_Tc_thermodynamic(self, sc_result: dict, T_min: float = 1e-4, T_max: float = 0.20, n_scan: int = 15, n_bisect: int = 10, check_stability: bool = True, max_retries: int = 1) -> dict:
        """        Thermodynamic Tc from a warm-started UPWARD temperature scan with a free-energy crossing (a diagnostic estimate, see the caveats).

                Why heating: eliminating Q from γQ(Δ_sΔ_d* + c.c.) + KQ²/2 adds −(2γ²/K)|Δ_s|²|Δ_d|²cos²φ, an O(Δ⁴) term: the linear Tc is unchanged, but the
                quartic form loses positivity when γ²/K > β_sd/2 + β₂ + √(β_sβ_d) (s+d beats s+id if γ²/K > 2β₂). The transition is then first order and Tc*
                lies where the quadratic coefficients are already positive; cooling from Δ ≈ 0 misses it.

                Algorithm
                  1. Ascending geometric grid. At every T the SC branch (warm start from the previous valid full SC state M, Q, μ, Δ, Ξ) and the NORMAL branch
                     (Δ ≡ 0, M, Q, μ, Ξ relaxed) are solved with the same solver and functional.
                  2. A result is VALID if the SCF converged, is not past the AFM QCP and has a finite free energy; otherwise it is retried (up to max_retries)
                     and kept as an explicit INVALID point, never read as a physical loss of a phase. Crossings are formed only between valid neighbours;
                     invalid points widen the bracket ('T_cross_bracket', 'invalid_points').
                  3. The SC branch wins at T if |Δ| ≥ _DELTA_ABS_FLOOR and F_SC < F_N. The bracket (last win / first valid loss) is refined by n_bisect
                     bisections; T_cross interpolates F_SC = F_N inside it.
                  4. SC-branch collapse ("spinodal"): first collapsed point, refined by n_bisect bisections of the SC branch alone.
                  5. Order: T_cross ≈ T_spinodal (_THRESHOLD_RATIO) → second-order-like, Tc = mean; T_spinodal > T_cross → first order, Tc = T_cross; only a
                     collapse → Tc = T_spinodal; only a crossing → first order if the gap there is a sizeable fraction of the reference gap, else 'unknown'.
                     GL extrapolation only for near-second-order collapses.
                  6. check_stability: Hessian verdict and full-relaxation check (joint Q–M–Δ–Ξ) of both branches at the last winning point; 'ok' needs both to
                     have run and passed ('stability_unverified' / 'unstable_branch_at_crossing' otherwise; 'stability_partial' when only part of Δ, Ξ relaxed).
                  7. hysteresis: a cooling pass from the high-T side.

                Caveats: crossings use the SCF's regularised condensation energy, the stability test the exact HS term; Tc stays a diagnostic until the two agree
                on the converged gap. Energies are k_B·T in eV.
"""
        Delta_vec0 = np.asarray(_sc_gap_amplitude(sc_result), dtype=complex)
        Delta0 = float(np.linalg.norm(Delta_vec0))

        _nan = float('nan')
        _empty = {
            'Tc': 0.0, 'Tc_spinodal': 0.0, 'T_cross': 0.0, 'T_spinodal_cool': _nan,
            'transition_order': 'unknown', 'Q_at_Tc': 0.0, 'Delta_jump': 0.0, 'hysteresis': 0.0, 'history': [],
            'status': 'invalid_reference', 'T_cross_bracket': (_nan, _nan), 'T_spinodal_bracket': (_nan, _nan),
            'invalid_points': [], 'invalid_points_cooling': [], 'stability': {}, 'n_bisect_used': 0,
            'gap_info': self._bcs_ratio_2D(None, 0.0),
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
                res = solver.solve_self_consistent({'s': 0.0, 'd': 0.0}, initial_M=seed['M'], initial_Q=seed['Q'], initial_Delta=seed['Delta_vec'], initial_Quad67=seed['Quad67'], initial_mu=seed['mu'], force_delta_zero=False, force_Q_zero=False, verbose=False)
            except Exception as exc:
                return None, f"SC branch raised {type(exc).__name__}: {exc}"
            ok, why = _branch_valid(res)
            return (res if ok else None), why

        def _solve_normal(solver: 'RMFT_Solver', seed: Optional[dict]) -> Tuple[Optional[dict], str]:
            kw = {} if seed is None else dict(initial_M=seed['M'], initial_Q=seed['Q'], initial_Quad67=seed['Quad67'], initial_mu=seed['mu'])
            try:
                res = solver.solve_self_consistent({'s': 0.0, 'd': 0.0}, force_delta_zero=True, force_Q_zero=False, verbose=False, **kw)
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
                    res = s.solve_self_consistent({'s': 0.0, 'd': 0.0}, verbose=False)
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
                hk = s.compute_hessian(np.asarray(res['M'], dtype=float), float(res['Q']), D, np.asarray(res['Quad67'], dtype=complex), float(res['mu']), float(res['V_JT_corr']), 0.0, vertex_cache=res.get('vertex_cache'), probe_all_delta=bool(np.linalg.norm(D) > _QQ_DELTA_THRESH))
                kf = s.compute_full_relaxed_stiffness(res['M'], res['Q'], res['Delta_vec'], res['Quad67'], res['mu'], res['V_JT_corr'], 0.0, res['vertex_cache'])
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
        gap_info = self._bcs_ratio_2D(sc_result, Tc)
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

    def _get_fs_points(self, M: np.ndarray, Q: float, Quad67: np.ndarray, mu: float, store_cache: bool = True, verbose: bool = False) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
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
        if self._fs_pin is not None:                                      # a pinned sample (finite differences of the vertex in Q)
            return self._fs_pin
        _M_key = tuple(np.asarray(M, dtype=float).ravel())
        _Quad67_key = tuple(np.round(np.concatenate([Quad67.real, Quad67.imag]), 9))
        _cache_key_vals = (_M_key, float(Q), float(mu), int(self.thermal_fs_nat_size), _Quad67_key)
        vbdg = self._get_vbdg()

        # --- Cache lookup ---
        if self._fs_cache_dict is not None:
            for key, val in self._fs_cache_dict.items():
                if (np.allclose(key[0], _M_key, atol=_FS_CACHE_TOL, rtol=0.0)
                        and all(abs(float(key[i]) - float(_cache_key_vals[i])) < _FS_CACHE_TOL for i in (1, 2))
                        and int(key[3]) == int(self.thermal_fs_nat_size)
                        and key[4] == _Quad67_key):
                    return val

        # --- 1. Full normal-state spectrum and six signed particle Kramers bands ---
        H_normal = vbdg._build_H_stack(self.k_points, M, Q, np.zeros(_N_DELTA, dtype=complex), Quad67, mu, out=vbdg._H_stack).copy()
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

        Hp_x = vbdg._build_H_stack(np.column_stack((kx + dk, ky)), M, Q, np.zeros(_N_DELTA, dtype=complex), Quad67, mu, out=H_buf_p).copy()
        Hm_x = vbdg._build_H_stack(np.column_stack((kx - dk, ky)), M, Q, np.zeros(_N_DELTA, dtype=complex), Quad67, mu, out=H_buf_m).copy()
        dH_dkx = (Hp_x[:, :2*_N_ORB, :2*_N_ORB] - Hm_x[:, :2*_N_ORB, :2*_N_ORB]) / (2.0 * dk)

        Hp_y = vbdg._build_H_stack(np.column_stack((kx, ky + dk)), M, Q, np.zeros(_N_DELTA, dtype=complex), Quad67, mu, out=H_buf_p).copy()
        Hm_y = vbdg._build_H_stack(np.column_stack((kx, ky - dk)), M, Q, np.zeros(_N_DELTA, dtype=complex), Quad67, mu, out=H_buf_m).copy()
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
        self.g_Eg2     = solver.p.g_Eg2
        self.t_prime   = solver.p.t_prime
        self.t_dprime  = solver.p.t_dprime
        self.M_stag_nambu_channels = solver.M_stag_nambu_channels
    
    def _build_H_stack(self, kpts: np.ndarray, M: np.ndarray, Q: float, Delta_vec: np.ndarray, Quad67: np.ndarray, mu: float, out: Optional[np.ndarray] = None, Q_Eg2: float = 0.0) -> np.ndarray:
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
        ren = solver.p.renorm.at(M)                                                                              # the quasi-particles at this static moment
        Tx_qp, Ty_qp = ren.qp(Tx_op), ren.qp(Ty_op)                                                             # quasi-particle hopping R† T R_B
        
        J_A1g_tensor = solver.p.exchange_weiss_tensor(Q)
        _, J_B1g_scalar = solver.p.exchange_channels(Q)

        # --- Local Hamiltonians (A/B sublattice), full 6×6 (Γ6⊕Γ7a⊕Γ7b) ---
        J_weiss_afm = solver.p._exchange_J_q(Q, np.pi, np.pi, local=False)                                   # per site: 4·J_A1g(Q) + the far shells at (π,π)
        H_A = solver.build_local_hamiltonian_for_bdg(+1.0, M, J_weiss_afm, mu, 1.0)
        H_B = solver.build_local_hamiltonian_for_bdg(-1.0, M, J_weiss_afm, mu, 1.0)

        # --- k-dependent quantities ---
        _kx = kpts[:, 0]
        _ky = kpts[:, 1]

        # --- Local JT coupling, weighted by the Wannier d content β ---
        H_JT_k = (solver.p.wave_function_weight(tx_b, ty_b) * solver.g_JT_bare * Q * solver.B1g_op).astype(complex)

        # --- Form-factor matrix on the current k-points (needed for both the NN-bond and the NNN-bond TRW) ---
        if N == solver.N_k and (kpts is solver.k_points or np.array_equal(kpts, solver.k_points)):
            Phi_irrep_k_here = solver.Phi_irrep_k
        else:
            Phi_irrep_k_here = _pairing_basis_matrix(_kx, _ky)

        # --- Eg,2 distortion: UNIFORM across sublattices ---
        H_Eg2 = (self.g_Eg2 * Q_Eg2) * solver.Eg2_op

        # --- 2nd/3rd-neighbor (t', t'') dispersion ---
        _disp_nnn = (-4.0 * self.t_prime * np.cos(_kx) * np.cos(_ky) - 2.0 * self.t_dprime * (np.cos(2.0 * _kx) + np.cos(2.0 * _ky)))
        H_nnn_k = np.stack([_disp_nnn[:, None, None] * Z[None, :, :] for Z in ren.site(np.eye(_N_ORB))])  # t′, t″ → t′·R†R on A, t′·R_B†R_B on B

        # --- Same-sublattice (NNN / 3NN) transverse Weiss field ---
        # Split even (parity +1) / odd (parity -1): the odd part flips sign under k → −k.
        H_TRW_nnn_even = np.zeros((2, N, _N_ORB, _N_ORB), dtype=complex)                                      # [A, B]
        H_TRW_nnn_odd  = np.zeros((2, N, _N_ORB, _N_ORB), dtype=complex)
        for i_irr, _name in enumerate(_IRREP_NAMES):
            if not _is_nnn_bond(_name):
                continue
            _s_trw = float(solver.p.trw_irrep_scale[i_irr])          # bond-class weight of this channel (trw_class_weights)
            if not np.any(Quad67[_IDX_TRW[:, i_irr]]):
                continue
            Quad67_nnn_matrix = np.array(ren.site(solver.B1g_offdiag * _trw_weight(_s_trw * Quad67[_IDX_TRW[:, i_irr]], J_B1g_scalar)))             # inter-site one-body term: R† O R on A, R_B† O R_B on B (exact for a bond in RISB)
            contribution = _trw_form_factor(_name, i_irr, Phi_irrep_k_here)[None, :, None, None] * Quad67_nnn_matrix[:, None, :, :]
            if _IRREP_PARITY[_name] > 0:
                H_TRW_nnn_even += contribution
            else:
                H_TRW_nnn_odd += contribution

        # --- Particle and hole diagonal blocks ---
        H_part_0_base = H_A + H_Eg2 + H_JT_k - H_TRW_nnn_even[0] - H_TRW_nnn_odd[0] + H_nnn_k[0]
        H_part_1_base = H_B + H_Eg2 + H_JT_k + H_TRW_nnn_even[1] + H_TRW_nnn_odd[1] + H_nnn_k[1]

        H[:, 0:_N_ORB, 0:_N_ORB] = H_part_0_base
        H[:, _N_ORB:2*_N_ORB, _N_ORB:2*_N_ORB] = H_part_1_base

        # Hole-diagonal blocks: −H_part(−k)^*. EVEN pieces keep their sign, ODD pieces flip.
        H_part_0_even = H_A + H_Eg2 + H_JT_k - H_TRW_nnn_even[0] + H_nnn_k[0]
        H_part_1_even = H_B + H_Eg2 + H_JT_k + H_TRW_nnn_even[1] + H_nnn_k[1]
        H_part_0_odd = -H_TRW_nnn_odd[0]
        H_part_1_odd = +H_TRW_nnn_odd[1]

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
            Quad67_bond_inter_matrix = ren.qp(solver.B1g_offdiag * _trw_weight(_s_trw * Quad67[_IDX_TRW[:, i_irr]], J_B1g_scalar))
            # σd-partner form factor (Σ_δ η_δ c_δ e^{ik·δ}) for A1g/B1g channels, own form factor otherwise
            contribution = _trw_form_factor(_name, i_irr, Phi_irrep_k_here)[:, None, None] * Quad67_bond_inter_matrix[None, :, :]
            if _IRREP_PARITY[_name] > 0:
                H_TRW_AB_even += contribution
            else:
                H_TRW_AB_odd += contribution

        H_AB_even = _build_H_AB_block(_kx, _ky, Tx_qp, Ty_qp) + H_TRW_AB_even         # (N,6,6): orbital-selective QP hopping (even) + even-parity TRW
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
        templates = _pairing_templates_cached()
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

    def gap_map_raw(self, M: np.ndarray, Q: float, Delta_vec: np.ndarray, Quad67: np.ndarray, mu: float, vertex_cache: dict) -> np.ndarray:
        """Pure physical gap map Delta -> V·anom(Delta) with a FROZEN vertex (no seed guiding, EMA, mixing or jump limiter).

        Used for the Arnoldi analysis of the true linear mode and for the amplitude fixed-point search.  The
        odd-harmonic diagonal EMA of V used inside compute_gap_eq_vectorized is not applied (raw frozen vertex).
        """
        solver = self.solver
        ev, ec = np.linalg.eigh(self._build_H_stack(solver.k_points, M, Q, np.asarray(Delta_vec, dtype=complex), Quad67, mu))
        anom = _compute_pair_correlator(solver.k_weights, solver.Phi_irrep_k, ev, ec, solver.kT)
        return np.asarray(vertex_cache['V_irrep'], dtype=complex) @ anom

    def compute_gap_eq_vectorized(self, M: np.ndarray, Q: float, Delta_vec: np.ndarray, Quad67: np.ndarray, mu: float, t_eff: float, Gamma_tau: float, V_JT_corr: float, V_cap: float, det_afm_sc: float, solve_state: '_SolveState', ev: np.ndarray, ec: np.ndarray, vertex_cache: dict = None, verbose: bool = False) -> Tuple[np.ndarray, dict]:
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
            vertex_cache = solver.compute_pairing_kernel_and_build_cache(M, Q, Quad67, mu, Gamma_tau, V_JT_corr, V_cap, det_afm_sc=det_afm_sc)
        
        anom = _compute_pair_correlator(solver.k_weights, solver.Phi_irrep_k, ev, ec, solver.kT)

        V_full = np.asarray(vertex_cache['V_irrep'], dtype=complex).copy()
        Vdiag_raw = np.diagonal(V_full).real.copy()

        if solve_state is not None:
            if solve_state.V_irrep_ema is None or np.asarray(solve_state.V_irrep_ema).shape != Vdiag_raw.shape:
                solve_state.V_irrep_ema = Vdiag_raw.copy()
            else:
                prev = np.asarray(solve_state.V_irrep_ema, dtype=float)
                new_diag = prev.copy()
                kick_boost = 2.0 if solve_state._ema_kick_pending else 1.0
                for idx, h in enumerate(_PAIR_BASIS_HARMONIC):
                    name = _IRREP_NAMES[h]
                    if _IRREP_PARITY[name] > 0:
                        new_diag[idx] = Vdiag_raw[idx]
                        continue
                    flipped = (Vdiag_raw[idx] * prev[idx] < 0.0
                               and abs(prev[idx]) > _V_PREV_SIGN_FLOOR)
                    if flipped and Vdiag_raw[idx] < 0.0:
                        ratio = abs(det_afm_sc) / max(_DET_SIGN_FLIP_SCALE, 1e-12)
                        weight = _EMA_NEW_WEIGHT * (
                            _EMA_SIGN_FLIP_W_MIN + (1.0 - _EMA_SIGN_FLIP_W_MIN) /
                            (1.0 + math.exp(-_EMA_SIGN_FLIP_SLOPE * (ratio - 0.5))))
                    else:
                        weight = min(_EMA_NEW_WEIGHT * kick_boost, 1.0)
                    new_diag[idx] = (1.0 - weight) * prev[idx] + weight * Vdiag_raw[idx]
                solve_state._ema_kick_pending = False
                solve_state.V_irrep_ema = new_diag
            odd_idx = np.asarray([i for i, h in enumerate(_PAIR_BASIS_HARMONIC) if _IRREP_PARITY[_IRREP_NAMES[h]] < 0], dtype=int)
            V_full[odd_idx, odd_idx] = solve_state.V_irrep_ema[odd_idx]
            if odd_idx.size:
                solve_state.ema_gap = float(np.max(np.abs(solve_state.V_irrep_ema[odd_idx] - Vdiag_raw[odd_idx]))) / max(float(np.max(np.abs(Vdiag_raw))), 1e-12)
            else:
                solve_state.ema_gap = 0.0

        # non-attractive modes by the frozen linear response (_repulsive_preconditioner): same fixed points, no divergent mixing along the stiff I_pp modes
        D_in = np.asarray(Delta_vec, dtype=complex).reshape(-1)
        D_raw = D_in + vertex_cache['gap_preconditioner'] @ (V_full @ anom - D_in)

        # The leading sector modes seed the gap (the leading mode itself when no near-degenerate seed was built).
        seed_dir = np.asarray(vertex_cache['frac_seed_signed'], dtype=complex).copy()
        if np.linalg.norm(seed_dir) < 1e-14:
            seed_dir = np.asarray(vertex_cache['sector_vraw'], dtype=complex)[_PAIR_SECTORS.index(tuple(vertex_cache['leading_sector']))].copy()
        seed_norm = float(np.linalg.norm(seed_dir))
        if seed_norm > 0.0:
            seed_dir /= seed_norm

        lambda_max = float(vertex_cache['lambda_lin_max'])
        raw_norm = float(np.linalg.norm(D_raw))
        seed_value = float(max(
            _BCS_SEED_FRACTION * t_eff * np.exp(-1.0 / max(lambda_max, 0.1)),
            _DELTA_ABS_FLOOR))
        if raw_norm < _QQ_DELTA_THRESH:
            # re-seed only a linearly UNSTABLE gap map (Λ ≥ 1)
            D_out = seed_value * seed_dir if (seed_norm > 1e-14 and lambda_max >= 1.0) else np.zeros_like(D_raw)
        elif seed_norm <= 1e-14 or lambda_max < 1.0:
            D_out = D_raw
        else:
            guide = seed_dir.copy()
            if np.vdot(D_raw, guide).real < 0.0:
                guide *= -1.0
            decay = (math.exp(-raw_norm / (_KERNEL_BLEND_DECAY * max(seed_value, _DELTA_ABS_FLOOR)))
                     if _KERNEL_BLEND_DECAY > 0.0 else 1.0)
            alpha = _ALPHA_MIX_2X2 * decay
            phase = np.divide(D_raw, np.abs(D_raw), out=np.ones(_N_DELTA, dtype=complex), where=np.abs(D_raw) > 1e-30)
            guided = raw_norm * guide
            mag = ((1.0 - alpha) * np.maximum(np.abs(D_raw), _KERNEL_DIR_MIN_FRAC * decay * np.abs(guided))
                   + alpha * np.abs(guided))
            D_out = mag * phase

        # Jump limiter, with the old total gap as scale.
        cap = _DELTA_JUMP_CAP
        if det_afm_sc < 0.0:
            depth = float(np.clip(abs(det_afm_sc) / max(_RPA_DET_WARN, 1e-6), 0.0, _DET_DEPTH_CAP))
            cap = max(_JUMP_CAP_FLOOR, cap * math.exp(-_DET_JUMP_HALF_SCALE * depth))

        ceiling = max(cap * np.linalg.norm(D_in), _DELTA_ABS_FLOOR)
        out_norm = float(np.linalg.norm(D_out))
        if out_norm > ceiling:
            D_out = D_out * (ceiling / out_norm)

        if verbose:
            _scf_log("PAIR-DIAG", f"  fixed-orbital gap map: N_branch={_N_GAP_BRANCHES}  N_Kramers={_N_PAIR_COMPONENTS}  N_harmonic={_N_IRREP}  N_Delta={_N_DELTA}")
            _scf_log("PAIR-DIAG", f"  λ_FS,proj={lambda_max:+.6f}  ||Δ_out||={np.linalg.norm(D_out):.4e}")
            si_b1g = _PAIR_SECTORS.index((1, 1, 1))
            csp, cjt, ccx = (float(x) for x in vertex_cache['sector_C'][si_b1g])
            lb1g = float(vertex_cache['sector_sd_lambda'][si_b1g, 1])
            if not np.isfinite(lb1g):
                lb1g = float(vertex_cache['sector_lambda'][si_b1g])
            _scf_log("PAIR-DIAG", f"  B1g (p,mx,my)=(+1,+1,+1), sigma_d-odd, bare-leg FS kernel: λ={lb1g:+.6f} spin={csp:+.6f} JT={cjt:+.6f} cross={ccx:+.6f}")
            ljt = float(vertex_cache['lambda_JT_B1g_full'])
            _scf_log("PAIR-DIAG", f"  JT-only B1g FS-kernel eigenvalue={ljt:+.6f}" if np.isfinite(ljt) else
                     f"  JT-only FS-kernel eigenvalue of the whole (+,+,+) sector={float(vertex_cache['sector_jt_lambda'][si_b1g]):+.6f} (σd is not resolved here: C4 broken, A1g and B1g mix)")
            if vertex_cache.get('uncovered_sector') is not None and vertex_cache.get('lambda_uncovered_exceeds'):
                _scf_log("PAIR-DIAG", f"  ⚠ strongest full-FS sector {_pair_sector_label(vertex_cache['uncovered_sector'])} is not resolved by the fixed-orbital pair library")
            for b, label in enumerate(_PAIR_BRANCH_NAMES):
                by_component = np.linalg.norm(_delta_branch_view(D_out)[b], axis=1)
                _scf_log("GAP-DIAG", f"  {label} Kramers components: " + ", ".join(
                    f"{name}={value:.3e}" for name, value in zip(_PAIR_COMPONENT_NAMES, by_component)))
            for _ln in self.lambda_channel_decomposition(Q, vertex_cache):
                _scf_log("SECTOR", _ln)

        return D_out, vertex_cache

    def lambda_channel_decomposition(self, Q: float, cache: dict, kmax: int = 3) -> List[str]:
        """Report eigenvalues and channel content in every (p,mx,my) sector.

        lambda, lambda2, C and the sigma_d split come from the sector kernel of all orbital pair blocks jointly; the channel content is the weight of the
        leading mode per Kramers component and per orbital pair block, and `resolved` is the library coverage of the whole leading eigen-subspace."""
        keys = tuple(_PAIR_SECTORS)
        lam, lam2 = np.asarray(cache['sector_lambda'], dtype=float), np.asarray(cache['sector_lambda2'], dtype=float)
        contributions = np.asarray(cache['sector_C'], dtype=float)
        frac_all = np.asarray(cache['sector_frac'], dtype=float)
        res_all = np.asarray(cache['sector_resolved'], dtype=float)
        deg = np.asarray(cache['sector_deg'], dtype=int)
        swap_lam = np.asarray(cache['sector_sd_lambda'], dtype=float)
        swap_def = np.asarray(cache['sector_sd_defect'], dtype=float)
        lines = ["  Pair sectors (p,mx,my), all orbital pair blocks jointly: λ_FS,proj includes RISB pair legs; spin/JT/cross and sigma_d are bare-leg FS-kernel contributions; this is not Λ_map. resolved = library fraction of the leading eigen-subspace."]
        deg_rows = int(cache.get('deg_rows', 0))
        if deg_rows:
            lines.append(
                f"  degenerate FS rows: {deg_rows} "
                f"({100.0 * float(cache.get('deg_weight_frac', 0.0)):.3f}% thermal weight); complete H_G⊗H_G pair spaces (d² components) used in the RPA-FS vertex")
        for si, key in sorted(enumerate(keys), key=lambda x: -float(lam[x[0]])
                              if np.isfinite(lam[x[0]]) else float('inf')):
            if not np.isfinite(lam[si]):
                continue
            cspin, cjt, ccross = (float(x) for x in contributions[si])
            frac = frac_all[si].reshape(_N_GAP_BRANCHES, _N_PAIR_COMPONENTS, _N_IRREP)
            component_weight = frac.sum(axis=(0, 2)) / max(float(frac.sum()), 1e-30)
            block_weight = frac.sum(axis=(1, 2)) / max(float(frac.sum()), 1e-30)
            component_txt = ",".join(
                f"{name}:{weight:.0%}" for name, weight in
                zip(_PAIR_COMPONENT_NAMES, component_weight) if weight > 0.005)
            block_txt = ",".join(f"{name}:{weight:.0%}" for name, weight in zip(_PAIR_BRANCH_NAMES, block_weight) if weight > 0.005)
            sd_txt = ''
            if np.any(np.isfinite(swap_lam[si])):
                even_lab, odd_lab = _SECTOR_D4H[key]
                if swap_def[si] <= _SWAP_DEFECT_TOL:
                    sd_txt = (f"  sigma_d[{even_lab}={swap_lam[si,0]:+.5f},"
                              f" {odd_lab}={swap_lam[si,1]:+.5f}, defect={swap_def[si]:.1e}]")
                else:   # the two numbers are variational only, not irrep eigenvalues
                    sd_txt = f"  sigma_d: not an exact split (defect={swap_def[si]:.1e} > {_SWAP_DEFECT_TOL:.0e})"
            deg_txt = f" deg={int(deg[si])}" if int(deg[si]) > 1 else ""
            covered = bool(res_all[si] >= _SECTOR_COVERED_MIN)
            res_txt = (f"{res_all[si]:.1%}" if covered else f"{res_all[si]:.1%}  ⚠ UNCOVERED by the library")
            lines.append(
                f"   {_pair_sector_label(key):<34} λ_FS,proj={lam[si]:+.5f}  λ₂={lam2[si]:+.5f}{deg_txt} "
                f"spin={cspin:+.5f} JT={cjt:+.5f} cross={ccross:+.5f} "
                f"resolved={res_txt} Kramers[{component_txt}] blocks[{block_txt}]{sd_txt}")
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


def _run_parallel(tasks: Dict[str, Callable[[], dict]]) -> Dict[str, Optional[dict]]:
    """Run independent SCF tasks in threads (LAPACK releases the GIL; one BLAS thread each, see the top of the file). A failed task is logged and returned as None."""
    out: Dict[str, Optional[dict]] = {}
    with ThreadPoolExecutor(max_workers=max(1, len(tasks))) as executor:
        futures = {executor.submit(task): name for name, task in tasks.items()}
        for future in as_completed(futures):
            name = futures[future]
            try:
                out[name] = future.result()
            except Exception as e:
                _scf_log("PARALLEL", f"Task {name} failed: {type(e).__name__}: {e}")
                out[name] = None
    return out


if __name__ == "__main__":
    with _log_lock:
        print("""
    ╔═══════════════════════════════════════════════════════════════════╗
    ║  SC-Activated JT Model - Variational Free Energy Minimization     ║
    ║  RISB quasi-particles + cluster exchange + RPA spin/JT pairing    ║
    ║  SC → Γ₆–Γ₇ mixing → JT via ∂F/∂M = ∂F/∂Q = 0                     ║
    ╚═══════════════════════════════════════════════════════════════════╝
    """, flush=True)

    params = ModelParams(
        t_pd             = 0.470,
        t_prime_ratio    = -0.170,
        t_dprime_ratio   = 0.038,
        U_dd             = 2.500,
        U_risb           = 2.200,
        J_H_risb         = 0.375,
        lambda_soc       = 0.044,
        Delta_tetra      = -0.019,
        g_JT             = 0.270,
        K_lattice        = 5.000,
        g_Eg2            = 0.050,
        K_lattice_Eg2    = 13.000,
        Delta_CT         = 1.850,
        Delta_B1g_static = 0.0,
        hybrid_scale     = 5.000,
        Upp_ratio_bare   = 0.600,
        J_H_ratio        = 0.15,
        M_eff            = 20.0,
        kT               = 0.018,
        tol              = 1e-4,
        target_doping    = 0.131,
    )
    seed_complex_phase = {'s': 0.0, 'd': 0.0}

    # ── 1. Quasi-particle renormalisation was built unconditionally inside ModelParams.__post_init__ ──
    _scf_log("RENORM", params.renorm.summary())
    if not params.renorm.converged:
        _scf_log("RENORM-WARN", "the RISB continuation did not converge at every step: the renormalisation (and everything below) is approximate")
    _x = params.target_doping
    _scf_log("RENORM", f"for reference, SU(2) Gutzwiller: g_t=2x/(1+x)={2*_x/(1+_x):.3f}, g_J=4/(1+x)²={4/(1+_x)**2:.3f} (not used)")

    _scf_log("INIT",
        f"t_pd={params.t_pd:.3f} eV  t'/t={params.t_prime_ratio:.3f}  t''/t={params.t_dprime_ratio:.3f}  U_dd={params.U_dd:.4f} eV  λ_SOC={params.lambda_soc:.4f} eV"
        f"  Δ_tetra={params.Delta_tetra:.3f} eV  g_JT={params.g_JT:.3f} eV/Å  K_lattice={params.K_lattice:.3f} eV/Å²  Δ_CT={params.Delta_CT:.3f} eV"
        f"  Δ_ip={params.Delta_B1g_static:.1e} eV  hyb_scale={params.hybrid_scale:.2f}  V_ddπ={params.V_ddpi*1000:.1f} meV  M_eff={params.M_eff}  kT={params.kT*1000:.2f} meV  N_k={params.N_k}  δ={params.target_doping:.4f}")
    _scf_log("DERIVED",
        f"U_pp={params.U_pp:.4f}  J_H(cluster)={params.J_H:.4f}  J_H(RISB)={params.J_H_risb:.4f}  t0={params.t0*1000:.2f} meV  Δ_CF: bare {params.Delta_CF*1e3:.1f} → QP {params.renorm.Delta_CF*1e3:.1f} meV"
        f"  Γ7a–Γ7b: bare {params.g7split*1e3:.2f} → QP {params.renorm.g7split*1e3:.2f} meV [{'⚠ < 2kT' if abs(params.renorm.g7split) < 2.0 * params.kT else '✓'}]")
    J_q, J_lat = params._exchange_J_q(0.0, np.pi, np.pi), params._exchange_J_q(0.0, np.pi, np.pi, local=False)
    _scf_log("DERIVED",
        f"J-chain(Γ6): κ̄_G6={params.kappa_doublets[0]*1000:.2f} meV  → ×Z_afm_eff: lattice exchange J_q,Γ6Γ6(π,π)={J_lat[0,0]*1000:.1f} meV  J_q,SintSint(π,π)={J_lat[_I_M_INT,_I_M_INT]*1000:.1f} meV  J_q,Γ6Sint(π,π)={J_lat[0,_I_M_INT]*1000:.1f} meV")
    _scf_log("DERIVED",
        f"  + local RISB spin vertex I(π,π) (single-site, not an exchange): Γ6Γ6 {(J_q - J_lat)[0,0]*1000:.1f} meV  SintSint {(J_q - J_lat)[_I_M_INT,_I_M_INT]*1000:.1f} meV  Γ6Sint {(J_q - J_lat)[0,_I_M_INT]*1000:.1f} meV"
        f"  → J_q + I: Γ6Γ6 {J_q[0,0]*1000:.1f} meV")
    bandwidth = _RPA_BW_FACTOR * params.renorm.g_t * params.hopping_scale(0.0)
    E_G7b = params.renorm.Delta_CF + params.renorm.g7split
    _scf_log("DERIVED", f"Γ7b (QP level {E_G7b:.3f} eV) vs. QP Γ6/Γ7a bandwidth ({bandwidth:.3f} eV): "
             + ("within bandwidth — bands overlap; handled exactly by the full 3-doublet BdG" if E_G7b < bandwidth else "well separated from the Γ6/Γ7a manifold."))

    solvers = {name: RMFT_Solver(copy.deepcopy(params)) for name in ('normal', 'N_Q0', 'ref', 'SC_Q0')}

    # ── 2. The four branches in parallel: each kick converges the same Q = 0, Δ = 0 fixed point (M, μ, Ξ) from the same default start ──
    _scf_log("REF-SCF", "=" * 60)
    results = _run_parallel({
        'ref':    lambda: solvers['ref'].solve_self_consistent(seed_complex_phase, force_delta_zero=False, force_Q_zero=False, verbose=True),
        'normal': lambda: solvers['normal'].solve_self_consistent(seed_complex_phase, force_delta_zero=True, force_Q_zero=False, verbose=False),
        'SC_Q0':  lambda: solvers['SC_Q0'].solve_self_consistent(seed_complex_phase, force_delta_zero=False, force_Q_zero=True, verbose=False),
        'N_Q0':   lambda: solvers['N_Q0'].solve_self_consistent(seed_complex_phase, force_delta_zero=True, force_Q_zero=True, verbose=False)})
    for _name in ('normal', 'N_Q0'):
        _r = results.get(_name)
        if _r is not None:
            _scf_log("NORMAL-SCF", f"  {_name:<7s} converged={_r['converged']} (iteration: {_r['scf_iteration_converged']})  past_qcp={_r['past_qcp']}  M={np.array2string(_r['M'], precision=4)}  Q={_r['Q']:+.5f} Å  μ={_r['mu']:.4f} eV  λmax^RPA,SC(π,π)={_r['stoner_final']:.3f}  F={_r['F_bdg']:+.6f} eV")
    if not all(results.get(k) is not None and results[k]['converged'] for k in ('normal', 'N_Q0')):
        _scf_log("NORMAL-SCF", "⚠ the normal branch is not converged/stable: the SC comparison, the relaxed curvatures and Tc are not evaluated (they all need K_N and F_N)")
        plot_ground_state_comparison({k: v for k, v in results.items() if v is not None})
        raise SystemExit(0)

    ref_result = results.get('ref')
    if ref_result is None or results.get('SC_Q0') is None:
        _scf_log("REF-SCF", "⚠ an SC branch failed; nothing to compare")
        plot_ground_state_comparison({k: v for k, v in results.items() if v is not None})
        raise SystemExit(0)

    _ref_M, _ref_Q, _ref_mu = ref_result['M'], ref_result['Q'], ref_result['mu']
    _scf_log("REF-SCF",
        f"  converged={ref_result['converged']}  (iteration: {ref_result['scf_iteration_converged']})  mott_suspect={ref_result['mott_suspect']}"
        f"  past_qcp={ref_result['past_qcp']}  det_afm(final)={ref_result['det_afm_final']:+.5f}")
    _scf_log("REF-SCF",
        f"  M={np.array2string(_ref_M, precision=4)}  Q={_ref_Q:+.5f} Å  μ={_ref_mu:.4f} eV  Δs={ref_result['Delta_s']:.5f}  Δd={ref_result['Delta_d']:.5f}"
        f"  Q-active weight={_q_active_weight(ref_result['Delta_vec']):.3f}  λ_FS,proj={ref_result['lambda_lin_max']:.4f}")

    # ── 4. JT mechanism: fully relaxed Q-curvature at Q = 0 in N vs SC ─────────────────────────
    with ThreadPoolExecutor(max_workers=4) as executor:
        _kf = {k: executor.submit(f) for k, f in {
            'N_Q0':   lambda: solvers['N_Q0'].compute_full_relaxed_stiffness_of(results['N_Q0'], Q=0.0),
            'SC_Q0':  lambda: solvers['SC_Q0'].compute_full_relaxed_stiffness_of(results['SC_Q0'], Q=0.0),
            'normal': lambda: solvers['normal'].compute_full_relaxed_stiffness_of(results['normal']),
            'ref':    lambda: solvers['ref'].compute_full_relaxed_stiffness_of(ref_result)}.items()}
    K_full_N, K_full_SC = _kf['N_Q0'].result(), _kf['SC_Q0'].result()
    for _name in ('N_Q0', 'SC_Q0', 'normal', 'ref'):
        results[_name]['K_full'] = _kf[_name].result()

    # Compare independently converged branches, not a Q-profile with M, Δ and Ξ frozen.
    # F_bdg is the same SCF functional on all four branches, but its condensation term is regularised;
    # the exact-HS Hessian below is therefore a separate consistency check, not an identical energy functional.
    _sc_branch_ok = bool(results['SC_Q0'].get('converged', False) and ref_result.get('converged', False))
    _dN = float(results['N_Q0']['F_bdg'] - results['normal']['F_bdg'])
    _dSC = float(results['SC_Q0']['F_bdg'] - ref_result['F_bdg']) if _sc_branch_ok else float('nan')

    _E_DIST, _Q_DIST = 1e-5, 1e-3
    _N_first_order = bool(abs(results['normal']['Q']) > _Q_DIST and np.isfinite(_dN) and _dN > _E_DIST)
    _M_ORDER_TOL = 1e-5
    _M_NORM = float(np.linalg.norm(results['normal']['M']))
    _M_SC = float(np.linalg.norm(ref_result['M']))
    # A finite in-plane Néel vector already breaks C4 and allows Q(Mx²−My²).
    # Such a solution may be AFM-assisted JT, but it is not a clean SC-only trigger.
    _magnetic_C4_broken = bool(params.renorm.neel_axis in ('x', 'y') and max(_M_NORM, _M_SC) > _M_ORDER_TOL)
    if _magnetic_C4_broken:
        _jt_soft, _jt_lab = float('nan'), 'AFM-C4-BROKEN (not purely SC-triggered)'
        K_N_at_Q0, K_SC_at_Q0 = K_full_N['K_full_relaxed'], K_full_SC['K_full_relaxed']
        _scf_log("JT-WARN", f"The selected Néel axis is {params.renorm.neel_axis} with |M_N|={_M_NORM:.3e}, |M_SC|={_M_SC:.3e}: the normal/SC magnetic state already breaks C4; a B1g distortion is symmetry-allowed without SC.")
    elif K_full_N['well_defined'] and K_full_SC['well_defined'] and _sc_branch_ok:
        K_N_at_Q0, K_SC_at_Q0 = K_full_N['K_full_relaxed'], K_full_SC['K_full_relaxed']
        _jt_soft = (K_N_at_Q0 - K_SC_at_Q0) / max(abs(K_N_at_Q0), _MATH_EPS)
        if K_N_at_Q0 <= 0.0:
            _jt_lab = 'N-UNSTABLE'
        elif _N_first_order:
            _jt_lab = 'N-Q-PROFILE-1ST'
        elif K_SC_at_Q0 < 0.0 and np.isfinite(_dSC) and _dSC > _E_DIST:
            _jt_lab = 'SC-TRIGGERED-CANDIDATE'
        elif K_SC_at_Q0 < 0.0:
            _jt_lab = 'SC-Q-SOFT-MODE (finite-Q free-energy gain unconfirmed)'
        elif _jt_soft >= _JT_SOFT_THR:
            _jt_lab = 'SOFTENED'
        else:
            _jt_lab = 'BLOCKED'
    else:
        K_N_at_Q0, K_SC_at_Q0 = K_full_N['K_frozen_full'], K_full_SC['K_frozen_full']
        _jt_soft, _jt_lab = float('nan'), 'INDETERMINATE'
        _scf_log("JT-WARN", f"Full relaxed Q-curvature or SC branch is not physically well-defined: N={K_full_N['reason']} | SC={K_full_SC['reason']} | SC branches converged={_sc_branch_ok}")

    if _jt_lab == 'SC-TRIGGERED-CANDIDATE':
        if abs(ref_result['Q']) <= _Q_DIST:
            _consistency = '⚠ K_SC(0) < 0 but Q_SC ≈ 0 (the SCF did not relax out of the saddle)'
        elif _dSC <= _E_DIST:
            _consistency = '⚠ K_SC(0) < 0 but ΔF_SC ≥ 0 (numerical inconsistency: Landau picture violated)'
        else:
            _consistency = '✓'
    else:
        _consistency = '—'
    _scf_log("REF-SCF",
        f"  JT={_jt_lab} {_consistency}: K(Q=0) N→SC = {K_N_at_Q0:+.3f} → {K_SC_at_Q0:+.3f} eV/Å²  (softening {_jt_soft:+.2f})  |  ΔF(0→Q*): N={_dN*1e3:+7.2f} meV, SC={_dSC*1e3:+7.2f} meV"
        f"  (Q_N={results['normal']['Q']:+.4f}, Q_SC={ref_result['Q']:+.4f} Å)")

    # ── 5. Static-field test ──────────────────────────────────────────────────────────────────
    solver_ns = RMFT_Solver(params.with_static_B1g_field(5e-4))
    _, Fcl_ns, V_JT_corr_ns, *_ = solver_ns._make_vertex_params(_ref_M, _ref_Q, ref_result['Delta_vec'], ref_result['Quad67'], _ref_mu)
    s0 = max(0.5 * abs(_ref_Q), 1e-2)
    _qscale = max(1.0, 2.2 * s0 / (_Q_TRUST_ABS + _Q_TRUST_REL * s0))
    Qpm, _qedge = {}, {}
    for tag, q0 in (('+', +s0), ('-', -s0)):
        Qpm[tag], _qinfo = solver_ns.solve_Q_slave(_ref_M, q0, ref_result['Delta_vec'], ref_result['Quad67'], _ref_mu, V_JT_corr_ns, q_trust_scale=_qscale)
        _qedge[tag] = bool(_qinfo.get('edge', False))
    _F_ns = QProfile(solver_ns, _ref_M, ref_result['Delta_vec'], ref_result['Quad67'], _ref_mu, V_JT_corr_ns).free_energy
    F0, Fp, Fm = _F_ns(0.0), _F_ns(Qpm['+']), _F_ns(Qpm['-'])
    Qspont = abs(_ref_Q)
    qa, qb = max(abs(Qpm['+']), abs(Qpm['-'])), min(abs(Qpm['+']), abs(Qpm['-']))
    _wlim = _qedge['+'] or _qedge['-']
    _opposite_wells = (Qpm['+'] > 0.0) and (Qpm['-'] < 0.0)
    _e_gain = (min(Fp, Fm) < F0 - 1e-4)
    if Qspont > 1e-3:
        if _wlim:
            verdict = f'✓ likely spontaneous (test window-limited: edge (+,-) = {_qedge["+"]}, {_qedge["-"]})'
        elif _opposite_wells and _e_gain and qb >= 0.8 * qa and qa <= 2.0 * Qspont:
            verdict = '✓ spontaneous (SC-driven): the 5e-4 eV field preserves the Z2 pair ±Q at comparable magnitude'
        elif qa > 2.0 * Qspont:
            verdict = '? enhanced by the static field: the mechanism may be very sensitive to Δ_B1g_static'
        else:
            verdict = '✓ spontaneous'
    elif qa > 1e-3:
        verdict = '— field-driven: Q* ≈ 0 without the field; the JT response is linear in Δ_B1g_static, not SC-triggered'
    elif _wlim:
        verdict = '? inconclusive: the minimum sits at the edge of the local window (|Q*| is only a lower bound)'
    else:
        verdict = '— no distortion: neither spontaneous nor field-driven'
    _scf_log("SCF-RES", f"STATIC-FIELD: Q*(Δ_ip=0) = {_ref_Q:+.5f} Å  vs  Q*(Δ_ip=5e-4 eV) = ({Qpm['+']:+.5f}, {Qpm['-']:+.5f}) Å  [F−F(0) = {Fp-F0:+.3e}, {Fm-F0:+.3e} eV]  → {verdict}")

    # ── 6. Fixed-gap superconducting branch at η = 40 meV ─────────────────────────────────────
    # Reduced Landau test: relax the gap complement, μ, Ξ, M and Q at fixed leading-mode η.
    _eta40_records = solvers['ref'].fixed_gap_amplitude_scan([0.040], _ref_M, ref_result['Quad67'], _ref_mu, ref_result['vertex_cache'], verbose=True)
    _eta40 = _eta40_records[-1]['relaxed']
    _scf_log('ETA40', f"η=40 meV: converged={_eta40['converged']}  Q*={_eta40['Q']:+.5f} Å  M={np.array2string(_eta40['M'], precision=5)}  λmin(H_M)={_eta40['M_hessian_min']:+.3e} eV F_var={_eta40['F']:+.9f} eV  Λ(η)={_eta40['Lambda_eta']:.5f}")

    # ── 7. Hessian / stability ──────────────────────────────────────────────────────────────────
    compute_and_log_hessian_diagnostics(results, solvers=solvers)

    # ── 8. Coherence lengths ────────────────────────────────────────────────────────────────────
    if not ref_result['valid_BdG']:
        _xi_note = f"⚠ ξ_nodal/a={ref_result['xi_nodal']:.2f} < 2 (marginal)"
    elif ref_result['orbital_selective']:
        _xi_note = f"✓ ξ_nodal/a={ref_result['xi_nodal']:.2f}  ξ_anti/a={ref_result['xi_antinodal']:.2f}  ORBITAL-SEL: ξ_Γ6/a={ref_result['xi_Gamma6']:.2f}  ξ_Γ7/a={ref_result['xi_Gamma7']:.2f}"
    else:
        _xi_note = f"✓ ξ_nodal/a={ref_result['xi_nodal']:.2f}  ξ_anti/a={ref_result['xi_antinodal']:.2f} (uniform)"
    _scf_log("SCF-RES", f"  {_xi_note}")

    # ── 9. Three independent Tc estimates ───────────────────────────────────────────────────────
    _pre_Delta_total = float(np.linalg.norm(np.asarray(_sc_gap_amplitude(ref_result))))
    _scf_log("TC-PRELIM", f"Tc estimates at |Δ|={_pre_Delta_total*1000:.3f} meV")
    if (not ref_result['mott_suspect']) and params.renorm.g_t >= _G_T_COHERENCE_MIN and bool(ref_result['converged']):
        _omega_SF  = float(solvers['ref'].p.exchange_channels(_ref_Q)[0][0])
        _lmax_safe = max(ref_result['lambda_lin_max'], _MATH_EPS)
        _Tc1_eV    = float((_omega_SF / _MAD_DENOM) * np.exp(-_MAD_NUM * (1.0 + _lmax_safe) / _lmax_safe))
        _scf_log("TC-PRELIM", f"  Tc₁(Allen–Dynes-SF): ω_SF=J_nn={_omega_SF*1000:.1f} meV → {_Tc1_eV*1000:.2f} meV ({_Tc1_eV*_EV_TO_K:.1f} K) [denom={_MAD_DENOM}]")
    _tc_lin = solvers['ref'].compute_Tc_linearized_normal()
    _Lam_ref = float(np.interp(solvers['ref'].kT, _tc_lin['T'], _tc_lin['Lambda']))
    _scf_log("TC-PRELIM",
        f"  Tc₂(linearized gap eq)={_tc_lin['Tc']*1000:.2f} meV ({_tc_lin['Tc']*_EV_TO_K:.1f} K)  status={_tc_lin['status']}{'  ⚠ complex mode' if _tc_lin['complex_mode'] else ''}"
        f"  Λ(kT={solvers['ref'].kT*_EV_TO_K:.0f} K)={_Lam_ref:.2f};  leading channels {_tc_lin['leading_channels']}")
    if _tc_lin['status'] in ('below', 'above'):
        _scf_log("TC-PRELIM", f"  ⚠ Λ=1 crossing lies {_tc_lin['status'].upper()} the T range [{_tc_lin['T'][0]*_EV_TO_K:.0f}, {_tc_lin['T'][-1]*_EV_TO_K:.0f}] K")
    elif _tc_lin['status'] == 'complex':
        _scf_log("TC-PRELIM", "  ⚠ the dominant eigenmode at the Λ = 1 crossing is complex (not a static instability): Tc₂ is not reported")
    _iT = int(np.argmin(np.abs(np.asarray(_tc_lin['T']) - solvers['ref'].kT)))
    _rank = sorted(_tc_lin['sector_Lambda'].items(), key=lambda kv: -float(kv[1][_iT]))
    for _k, _lam_arr in _rank:
        _parts = ", ".join(f"{_lab}={float(_v[_iT]):.3f}" for (_kk, _lab), _v in _tc_lin['irrep_Lambda'].items() if _kk == _k)
        _tcs = _tc_lin['sector_Tc'].get(_k, float('nan'))
        _scf_log("TC-SECTOR", f"  sector {_k}: Λ(kT)={float(_lam_arr[_iT]):.3f}  max_T Λ={float(np.max(_lam_arr)):.3f}  Tc_σ={'—' if not np.isfinite(_tcs) else f'{_tcs*1000:.2f} meV ({_tcs*_EV_TO_K:.0f} K)'}   [{_parts}]")
    try:
        _Tc_th = solvers['ref'].compute_Tc_thermodynamic(sc_result=ref_result, T_min=1e-4, T_max=0.25, n_scan=12, n_bisect=8)
        _Tc_rt, _Tc_spinodal = _Tc_th['Tc'], _Tc_th['Tc_spinodal']
        _scf_log("TC-THERMO", f"  Tc₃(thermo)={_Tc_rt*1000:.2f} meV ({_Tc_rt*_EV_TO_K:.1f} K)  Tc_spinodal={_Tc_spinodal*1000:.2f} meV  order={_Tc_th['transition_order']}  Δ_jump={_Tc_th['Delta_jump']*1000:.2f} meV"
                 f"  [{_Tc_rt*_EV_TO_K/_TC_TARGET_K:.0%} of the {_TC_TARGET_K:.0f} K target]")
        _brk = _Tc_th.get('T_cross_bracket', (float('nan'), float('nan')))
        _scf_log("TC-THERMO", f"  status={_Tc_th.get('status')}  crossing bracket=({_brk[0]*1000:.3f}, {_brk[1]*1000:.3f}) meV  bisections={_Tc_th.get('n_bisect_used')}  invalid scan points={len(_Tc_th.get('invalid_points', []))}")
        for _t_inv, _why_inv in _Tc_th.get('invalid_points', [])[:6]:
            _scf_log("TC-WARN", f"  invalid point at T={_t_inv*1000:.3f} meV: {_why_inv}")
        _stab = _Tc_th.get('stability') or {}
        for _br in ('sc', 'normal'):
            if _br in _stab:
                _scf_log("TC-THERMO", f"  stability of the {_br} branch at T={_stab['T']*1000:.3f} meV: {('ok' + (' (partial)' if _stab[_br].get('partial', True) else '')) if _stab[_br].get('ok') else ('UNVERIFIED' if _stab[_br].get('ok') is None else 'NOT a minimum')} — {_stab[_br].get('why')}")
        if _Tc_th.get('status') not in ('ok',):
            _scf_log("TC-WARN", f"  ⚠ Tc₃ is NOT a clean result (status = {_Tc_th.get('status')}): read it as a bound / diagnostic estimate")
        _gi = _Tc_th['gap_info']
        _scf_log("TC-THERMO", f"  spectral FS gap: Δ_ref={_gi['Delta_ref']*1000:.3f}  Δ_max={_gi['Delta_max']*1000:.3f}  Δ_min={_gi['Delta_min']*1000:.3f} meV  [dominant irrep: {_gi['dominant']}{', nodal FS points' if _gi['nodal'] else ''}]  {_gi['coupling_regime']}")
        if _Tc_spinodal > 1e-6:
            _uplift_r = (_Tc_rt - _Tc_spinodal) / _Tc_spinodal * 100.0
            _scf_log("TC-THERMO", f"  Tc uplift (Tc₃ vs Tc_spinodal): {_uplift_r:+.1f}%  [{'first-order dominant' if abs(_uplift_r) > 20 else 'weakly first-order' if abs(_uplift_r) > 5 else 'effectively second-order'}]")
    except Exception as _Tc_rt_err:
        _scf_log("TC-THERMO", f" Tc₃(thermo) failed: {type(_Tc_rt_err).__name__}: {_Tc_rt_err}")

    # ── 10. Ground-state comparison plot ────────────────────────────────────────────────────────
    _scf_log("PLOT", "=" * 60)
    plot_ground_state_comparison(results)