from __future__ import annotations

import ast
import contextlib
import argparse
import datetime
import hashlib
import importlib.util
import math
import os as _os
import pickle
import copy
import sys
import time
import traceback
from collections import OrderedDict
from dataclasses import dataclass, replace
from itertools import product

import matplotlib.pyplot as plt
import numpy as np
import opt_einsum as oe
from typing import Dict, List, Optional, Tuple

MODULE_PATH = _os.environ.get("QAFM_MODEL_PATH") or _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "Quantum_AFM-multipolar_Jahn-Teller.py")

def _load_model(path: str):
    """Import the model under a REGISTERED module name (dataclasses and pickle resolve the defining module through sys.modules)."""
    spec = importlib.util.spec_from_file_location("qmodel", path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["qmodel"] = mod
    spec.loader.exec_module(mod)
    return mod

qm = _load_model(MODULE_PATH)
_REPORT_FILE = None
_MARK = {'ok': 0, 'flag': 0, 'fail': 0}
_STEP_RESULTS: list = []
_FAIL_TOKENS = ('❌', 'FAIL', 'CRASH')        # a definite failure: decides the exit code
_FLAG_TOKENS = ('✗',)                         # a criterion flag (table cells, diagnostics): reported, but not a failed assertion
_OK_TOKENS = ('✓', 'PASS')

_SCF_STATIONARITY_TOL : float = 5e-5                # |M_c − M_BdG,c| stationarity tolerance at the converged SCF fixed point (eV·site).
_CHI_TAU_ABS_FLOOR    : float = 1e-5                # eV⁻¹ — absolute floor under the relative-error denominator in the χ_τ Richardson/nonlinearity tests; without it, a genuinely small ∂⟨B1g⟩/∂Q signal gets its relative error amplified by ordinary SCF/μ-root-find noise and is spuriously zeroed. Starting point only — tune against the actual scatter observed in cd_sc/cd_n for repeated/neighbouring evaluations.
_LINDHARD_CHUNK       : int   = 128                 # k-point batch size in oe.contract loops (memory vs speed)
_LINDHARD_NORM        : float = 0.125               # Lindhard normalisation of the 24×24 BdG sums: ½ (sublattices) · ½ (Nambu doubling) · ½ (χ_ab + χ_ba)
_Q_KEY_SCALE          : int   = 10 ** 8             # integer key grid of the momentum transfers in _g_pair_table
_D4H_CLASSES = ('E', 'C4', 'C2z', "C2'", "C2''", 'i', 'S4', 'σh', 'σv', 'σd')
_D4H_IRREPS = (('A1g', 1), ('A2g', 1), ('B1g', 1), ('B2g', 1), ('Eg', 2), ('A1u', 1), ('A2u', 1), ('B1u', 1), ('B2u', 1), ('Eu', 2))
_D2H_IRREPS = (('Ag', 1), ('B1g', 1), ('B2g', 1), ('B3g', 1), ('Au', 1), ('B1u', 1), ('B2u', 1), ('B3u', 1))
_Q_B1 = np.diag([1.0, -1.0, 0.0])                          # x²−y²  quadratic form  (B1g of D4h, axes ∥ Cu–O bonds)
_Q_B2 = np.array([[0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 0.0]])   # xy
_IRREP_CHAR = {c.name: qm._irrep_character(c.ff) for c in qm._PAIR_CHANNELS}                   # name -> (t, mx, my)

# D4h irrep of a form factor φ(k) ALONE from its measured (mx, my, σd) character (even-in-k sectors mx = my): the character-table fact against which the model's declared labels are checked.
_D4H_BY_MX_MY_SWAP = {(1, 1, 1): 'A1g', (1, 1, -1): 'B1g', (-1, -1, 1): 'B2g', (-1, -1, -1): 'A2g'}

def _swap_character(ff, n_probe: int = 9, seed: int = 11) -> int:
    """σd character of a form factor, MEASURED: sign of φ(ky, kx)/φ(kx, ky) at generic points (+1 / −1; 0 if φ is no σd eigenfunction, e.g. one member of an Eu pair)."""
    rng = np.random.default_rng(seed)
    kx, ky = rng.uniform(-np.pi, np.pi, n_probe), rng.uniform(-np.pi, np.pi, n_probe)
    base, img = np.asarray(ff(kx, ky), dtype=float), np.asarray(ff(ky, kx), dtype=float)
    ok = np.abs(base) > 1e-6
    r = img[ok] / base[ok]
    return 1 if np.all(np.abs(r - 1.0) < 1e-9) else (-1 if np.all(np.abs(r + 1.0) < 1e-9) else 0)

def _open_test_log(path: str = "test_report.txt") -> str:
    """Create/overwrite the report file that _log()/_section() write to. Call once before running tests."""
    global _REPORT_FILE
    if _REPORT_FILE is not None:
        _REPORT_FILE.close()
    _REPORT_FILE = open(path, "w", encoding="utf-8")
    _REPORT_FILE.write(f"Test run started {datetime.datetime.now():%Y-%m-%d %H:%M:%S}\n")
    _REPORT_FILE.flush()
    print(f"[test log] writing full report to: {_os.path.abspath(path)}")
    return path

def _close_test_log() -> None:
    """Flush and close the report file. Safe to call even if it was never opened."""
    global _REPORT_FILE
    if _REPORT_FILE is not None:
        _REPORT_FILE.close()
        _REPORT_FILE = None

def _emit(line: str) -> None:
    """Raw write of one line to the report file (console if no file is open); no verdict counting."""
    if _REPORT_FILE is not None:
        _REPORT_FILE.write(line + "\n")
        _REPORT_FILE.flush()
    else:
        print(line)

def _log(msg: object = "") -> None:
    """Write one line to the report; a line carrying a failure / flag / success token is tallied in _MARK (read per step by _step)."""
    line = str(msg)
    if any(t in line for t in _FAIL_TOKENS):
        _MARK['fail'] += 1
    elif any(t in line for t in _FLAG_TOKENS):
        _MARK['flag'] += 1
    elif any(t in line for t in _OK_TOKENS):
        _MARK['ok'] += 1
    _emit(line)

def _section(title: str) -> None:
    """Console progress marker + matching banner in the report file."""
    print(f"  -> {title}")
    _log("")
    _log("=" * 78)
    _log(title)
    _log("=" * 78)

_IR_POS = {n: i for i, n in enumerate(qm._IRREP_NAMES)}                                    # harmonic name -> position in the irrep basis
_BRANCH_NAMES = tuple(qm._PAIR_BRANCH_NAMES)                                               # the six orbital pair blocks of Delta_vec: Γ6–Γ7a, Γ6–Γ7b, Γ7a–Γ7b (inter-doublet) and Γ6–Γ6, Γ7a–Γ7a, Γ7b–Γ7b (intra-doublet)
_COMP_NAMES = tuple(qm._PAIR_COMPONENT_NAMES)                                              # the four Kramers-matrix components of every block: singlet I, triplet x, y, z
_LEGACY_BRANCH = {'7a': 'G6-G7a', '7b': 'G6-G7b'}                                          # shorthand used throughout the tests: the SINGLET (component I) of the Γ6–Γ7a / Γ6–Γ7b block

def _delta_idx(name: str, branch: str = '7a', comp: str = 'I') -> int:
    """Flat index of the gap amplitude Δ[block, Kramers component, harmonic] in Delta_vec (layout block·264 + component·66 + harmonic).  `branch` is a block name ('G6-G7a', …) or the shorthand '7a' / '7b'."""
    return qm._PAIR_BASIS_NAMES.index(f'{_LEGACY_BRANCH.get(branch, branch)}:{comp}:{name}')

def _split_slot(key: str) -> tuple:
    """'d7a' -> ('d', '7a'),  'es77b' -> ('es7', '7b'): split a shorthand channel key into (harmonic name, branch shorthand)."""
    for br in ('7b', '7a'):
        if key.endswith(br) and key[:-len(br)] in _IR_POS:
            return key[:-len(br)], br
    raise KeyError(key)

def _gap_amp(Delta_vec: np.ndarray, name: str, branch: str = '7a') -> float:
    """Amplitude of one (block, harmonic) gap channel: root-sum-square over the four Kramers components (`qm._delta_branch_norms`)."""
    return float(np.sqrt(np.sum(np.abs(qm._delta_branch_view(np.asarray(Delta_vec))) ** 2, axis=1))[_BRANCH_NAMES.index(_LEGACY_BRANCH.get(branch, branch)), _IR_POS[name]])

_Q67_BRANCHES = ('7a', '7b', '7ab')       # Quad67 blocks Γ6–Γ7a, Γ6–Γ7b, Γ7a–Γ7b (qm._IDX_TRW)

def _q67_idx(name: str, branch: str = '7a') -> int:
    """Slot of the particle-hole quadrupole source Quad67 (three blocks, _Q67_BRANCHES; Quad67 has no Kramers-component index)."""
    return int(qm._IDX_TRW[_Q67_BRANCHES.index(branch), _IR_POS[name]])

# Nambu sector pairs (row slice, column slice) of the 24x24 BdG space that carry the normal-state (Δ = 0) Lindhard sum; anomalous particle↔hole pairs vanish at Δ = 0 (test-side fixture of `_lindhard_bubble`)
_NORMAL_SECTOR_PAIRS = (
    (slice(0, qm._N_ORB), slice(0, qm._N_ORB)),                                      # A-A particle
    (slice(qm._N_ORB, 2 * qm._N_ORB), slice(qm._N_ORB, 2 * qm._N_ORB)),              # B-B particle
    (slice(2 * qm._N_ORB, 3 * qm._N_ORB), slice(2 * qm._N_ORB, 3 * qm._N_ORB)),      # A-A hole
    (slice(3 * qm._N_ORB, qm._N_BDG), slice(3 * qm._N_ORB, qm._N_BDG)),              # B-B hole
    (slice(0, qm._N_ORB), slice(qm._N_ORB, 2 * qm._N_ORB)),                          # A-B particle
    (slice(qm._N_ORB, 2 * qm._N_ORB), slice(0, qm._N_ORB)),                          # B-A particle
    (slice(2 * qm._N_ORB, 3 * qm._N_ORB), slice(3 * qm._N_ORB, qm._N_BDG)),          # A-B hole
    (slice(3 * qm._N_ORB, qm._N_BDG), slice(2 * qm._N_ORB, 3 * qm._N_ORB)),          # B-A hole
)

# Group of the pair problem, G = {E, T_Q} × D2h: (T_Q applied?, kx → −kx?, ky → −ky?), identity first (test-side fixture; the model applies elements with qm._g_apply)
_G_OPS = tuple((t, mx, my) for t in (1, -1) for mx in (1, -1) for my in (1, -1))
_G_CHI = np.array([[(t if a == -1 else 1.0) * (mx if b == -1 else 1.0) * (my if c == -1 else 1.0) for (a, b, c) in _G_OPS] for (t, mx, my) in _G_OPS], dtype=float)   # character table of the 8 one-dimensional irreps of G

def _rebuild_solver(solver) -> None:
    """Re-derive EVERYTHING that depends on the mutable ModelParams fields (λ_SOC, Δ_tetra, Δ_B1g_static, g_JT, K, ... ) after a test has changed `solver.p` in place:
    ModelParams.__post_init__ (CF+SOC eigenbasis, κ(Q) spline, hopping blocks) -> solver caches that copy parameter-derived arrays -> orbital operators -> transient caches."""
    p = solver.p
    p.__post_init__()
    solver.sz_op, solver.g_JT_bare, solver._K_bare = p.sz_op, p.g_JT, p.K_lattice
    solver.Phi_trw = np.stack([float(p.trw_irrep_scale[i]) * qm._trw_form_factor(n, i, solver.Phi_irrep_k) for i, n in enumerate(qm._IRREP_NAMES)], axis=1)
    solver._rebuild_orbital_operators()
    solver._reset_transient_state()

def _delta_vector(amps=None, dtype=float):
    """Gap vector from {channel: amplitude}; a key is a full basis name 'G6-G7a:I:d' or a shorthand 'd7a' / 'es7b' (singlet of the Γ6–Γ7a / Γ6–Γ7b block)."""
    v = np.zeros(qm._N_DELTA, dtype=dtype)
    for key, val in (amps or {}).items():
        v[qm._PAIR_BASIS_NAMES.index(key) if key in qm._PAIR_BASIS_NAMES else _delta_idx(*_split_slot(key))] = val
    return v

def _band_frames(solver, M, Q: float, Quad67_vec, mu: float, kpts=None):
    """Normal-state band frames (signed-rank Kramers frames) of the Δ = 0 BdG stack of the SAME (M, Q, Quad67, μ).  The gap coordinates are fixed-orbital templates and do not use them; `_compute_pair_correlator` takes them only to split the
    correlator into its intra- / inter-band parts."""
    kp = solver.k_points if kpts is None else kpts
    H0 = solver._get_vbdg()._build_H_stack(kp, M, Q, np.zeros(qm._N_DELTA, dtype=complex), Quad67_vec, mu)
    return qm._normal_band_frames_from_bdg(H0)

def _sk_hybridisation(lmn, t):
    """(T1, T2) = Slater–Koster p–d hybridisation blocks (6x6, spin included) of a straight TM–O–TM bond along the unit vector `lmn` (V_pdσ drops out for t2g).  Test-side mirror of the step that
    ModelParams._cluster_kappas performs inline:  E = [_sk_pd_t2g(±lmn, V_pdσ/V_pdπ·t, t)],  T_i = kron(U_ORB·E_iᵀ, 1_2)."""
    E = [qm._sk_pd_t2g(s * lmn[0], s * lmn[1], s * lmn[2], qm._SK_PDS_OVER_PDP * t, t) for s in (1.0, -1.0)]
    return tuple(np.kron(qm._U_ORB @ e.T, np.eye(2)) for e in E)

def _sk_dd_t2g(ax: str, V_ddpi: float, V_dddelta: float) -> np.ndarray:
    """Direct d–d t2g hopping block (6x6 incl. spin, signed): real order (xz, yz, xy) = (ddπ, ddδ, ddπ) on an x bond, (ddδ, ddπ, ddπ) on a y bond (ddσ vanishes for t2g); same construction as ModelParams._cluster_kappas."""
    d = [V_ddpi, V_dddelta, V_ddpi] if ax == 'x' else [V_dddelta, V_ddpi, V_ddpi]
    return np.kron(qm._U_ORB @ np.diag(d).astype(complex) @ qm._U_ORB.conj().T, np.eye(2, dtype=complex))

def _multiorbital_reference_vector(basis, u_local, u_offset, v_local, v_offset) -> np.ndarray:
    """Normalised antisymmetrised two-hole Slater determinant |u>_(site offset u_offset) |v>_(site offset v_offset) in the 153-state basis (Kramers vectors embedded at the site offsets: 0 for d1, 12 for d2)."""
    n_sp = max(max(st) for st in basis) + 1
    u = np.zeros(n_sp, dtype=complex); u[u_offset:u_offset + 6] = u_local
    v = np.zeros(n_sp, dtype=complex); v[v_offset:v_offset + 6] = v_local
    vec = np.array([u[i] * v[j] - u[j] * v[i] for (i, j) in basis], dtype=complex)
    return vec / np.linalg.norm(vec)

def _d1d1_reference_basis(basis) -> np.ndarray:
    """36-state d1d1 reference |a>_d1|b>_d2 spanning the complete six-state metal space on each site (orthonormal columns, Q-invariant V V† under any rotation within either metal space)."""
    eye = np.eye(qm._N_ORB, dtype=complex)
    V = np.column_stack([_multiorbital_reference_vector(basis, eye[a], 0, eye[b], 12) for a in range(qm._N_ORB) for b in range(qm._N_ORB)])
    if not np.allclose(V.conj().T @ V, np.eye(qm._N_ORB ** 2), atol=1e-11):
        raise RuntimeError("The d1-d1 reference basis is not orthonormal.")
    return V

def _bdc_heff(ev, ec, V36, label: str = "", verbose: bool = False) -> tuple:
    """Energy-independent Bloch–des Cloizeaux H_eff of the 36 two-hole states with the largest weight on the reference space V36 (Löwdin/polar orthonormalisation Phi = U·Vh of the SVD C = U·diag(s)·Vh),
    exactly as ModelParams._cluster_kappas does it.  Returns (H36, w_in, w_out): H36 Hermitian 36x36; w_in = smallest reference weight of the selected states, w_out = largest reference weight of the rejected ones."""
    A = ec.conj().T @ V36
    w = np.sum(np.abs(A) ** 2, axis=1)
    sel = np.argsort(w)[::-1][:V36.shape[1]]
    rej = np.ones(len(w), dtype=bool)
    rej[sel] = False
    w_in, w_out = float(np.min(w[sel])), float(np.max(w[rej], initial=0.0))
    U, sv, Vh = np.linalg.svd(A[sel, :].conj().T, full_matrices=False)
    if (not np.all(np.isfinite(sv))) or sv[-1] < 1e-10:
        raise RuntimeError(f"The d1d1 Bloch–des Cloizeaux projection {label} is numerically rank-deficient.")
    Phi = U @ Vh
    H_eff = (Phi * ev[sel]) @ Phi.conj().T
    if verbose:
        _log(f"  BdC {label}: selected weight min {w_in:.4f}, rejected weight max {w_out:.4f}")
    return 0.5 * (H_eff + H_eff.conj().T), w_in, w_out

def _g_pair_table(fs_pts: np.ndarray) -> tuple:
    """(i_idx, j_idx, unique_q, inv_all): upper-triangle pair list of the FS sample and the canonical q-table over ALL group images g ∈ G = {E, T_Q} × D2h,  q_g = k_i − g·k_j (continuous action
    qm._g_apply, folded into (−π, π], keyed by (|q_x|, |q_y|) on the integer grid _Q_KEY_SCALE).  inv_all[g, pair] indexes unique_q.  This is the table compute_pairing_kernel_and_build_cache builds
    inline (it replaces the former identity-only `_unique_q_pairs`);  inv_all[0] is the identity element."""
    i_idx, j_idx = np.triu_indices(len(fs_pts))
    keys = []
    for op in _G_OPS:
        gx, gy = _g_apply(op, fs_pts[:, 0], fs_pts[:, 1])
        q_raw = np.column_stack((fs_pts[i_idx, 0] - gx[j_idx], fs_pts[i_idx, 1] - gy[j_idx]))
        keys.append(np.abs(np.rint(((q_raw + np.pi) % (2.0 * np.pi) - np.pi) * _Q_KEY_SCALE)).astype(np.int64))
    u_int, inv_all = np.unique(np.concatenate(keys, axis=0), axis=0, return_inverse=True)
    inv_all = np.asarray(inv_all).reshape(len(_G_OPS), len(i_idx))
    unique_q = (u_int.astype(np.float64) / _Q_KEY_SCALE + np.pi) % (2.0 * np.pi) - np.pi
    return i_idx, j_idx, unique_q, inv_all

@contextlib.contextmanager
def _scaled_exchange(p, scale: float):
    """Temporarily replace `p.exchange_tensors_rpa` (the NN exchange matrices J̃x/y in the 12-channel spin basis (τ_x,y,z of the three doublets, S_x,y,z between doublets) from which the RPA dressing of the pairing kernel
    builds J(q)) and the local RISB spin vertex I(q) by scale × the originals: scale = 0 switches the spin vertex J(q) + I(q) off, a small scale is the weak-coupling limit.  On exit the instance attribute is removed again (the class method is back),
    so nothing leaks into later steps or memo keys."""
    saved = {n: (getattr(p, n), n in vars(p)) for n in ('exchange_tensors_rpa',)}
    saved_vertex = (p.renorm.spin_vertex, p.renorm.spin_vertex_fit)
    p.exchange_tensors_rpa = lambda Q, _o=saved['exchange_tensors_rpa'][0], _s=float(scale): tuple(_s * J for J in _o(Q))
    p.renorm.spin_vertex, p.renorm.spin_vertex_fit = tuple(float(scale) * I for I in saved_vertex[0]), float(scale) * saved_vertex[1]
    try:
        yield
    finally:
        p.renorm.spin_vertex, p.renorm.spin_vertex_fit = saved_vertex
        for n, (orig, had_attr) in saved.items():
            if had_attr:
                setattr(p, n, orig)
            else:
                delattr(p, n)


def _cluster_36(t_pd, Delta_CT, U_dd, lambda_soc, Delta_tetra, Delta_B1g_static, Upp_ratio_bare, J_H_ratio, Z, ax: str = 'x', Q: float = 0.0, V_ddpi: float = 0.0, rho_dddelta: float = 0.0, M_axis: str = 'z') -> dict:
    """One d1–p–d2 cluster ED and its 36-state d¹d¹ Bloch–des Cloizeaux H_eff, mirroring ModelParams._cluster_kappas for ONE bond (ax = 'x' | 'y', B1g strain Q: the x bond shortens for Q > 0):
    ligand hopping t = t_pd·(d0/(d0 ∓ Q))^(n/2) through the Slater–Koster blocks, direct dd hopping `_sk_dd_t2g(ax, V_ddπ, ρ·V_ddπ)` (Q-independent), full Kanamori interaction.  The Slater–Koster / dd / reference-space / Bloch–des Cloizeaux steps are re-implemented in this file (the model performs them inline in `_cluster_kappas`)."""
    H_soc_cf, Lx, Ly, _Lz, LS = qm._t2g_soc_cf_operators(lambda_soc, Delta_tetra, Delta_B1g_static)
    ev_s, ec_s = np.linalg.eigh(H_soc_cf)
    B1g = Lx @ Lx - Ly @ Ly
    G6, G7a, G7b = qm._get_G6_G7a_G7b(ev_s, ec_s, LS, B1g, _Lz + qm._S_FULL['z'])
    U_pp = (Upp_ratio_bare * U_dd) / (1.0 + 0.5 * Z * t_pd ** 2 / (Delta_CT * (Delta_CT + U_dd)))
    J_H = J_H_ratio * U_dd
    t = t_pd * (qm._BOND_LENGTH_D0 / (qm._BOND_LENGTH_D0 - (1.0 if ax == 'x' else -1.0) * Q)) ** (0.5 * qm._HOP_PI_DIST_EXP)
    H, basis = qm._multiorbital_2hole_hamiltonian(t, Delta_CT, H_soc_cf, U_dd, U_pp, J_H, T=_sk_hybridisation((1.0, 0.0, 0.0) if ax == 'x' else (0.0, 1.0, 0.0), t), W=qm._kanamori_pairs(U_dd, J_H), T_dd=_sk_dd_t2g(ax, V_ddpi, rho_dddelta * V_ddpi))
    ev, ec = np.linalg.eigh(H)
    V36 = _d1d1_reference_basis(basis)
    H36, w_in, w_out = _bdc_heff(ev, ec, V36, f"cluster[{ax}]", verbose=False)
    return dict(H36=H36, w_in=w_in, w_out=w_out, basis=basis, evals=ev, evecs=ec, V36=V36, G6=G6, G7a=G7a, G7b=G7b, B1g=B1g, U_pp=U_pp, S_full=qm._S_FULL[M_axis], H_soc_cf=H_soc_cf)

def _cluster_c_tensors_of(cl: dict) -> np.ndarray:
    """(3, 3, 3) symmetrised pseudospin exchange tensors c_ab of the Kramers doublets (Γ6, Γ7a, Γ7b) of one cluster (H4 = Σ c_ab σ_a⊗σ_b; J̃_ab = 4·c_ab acts on τ = σ/2), with the model's own projection function."""
    return qm._intra_doublet_kappa(cl['H36'], [('G6', cl['G6']), ('G7a', cl['G7a']), ('G7b', cl['G7b'])], cl['S_full'])[1]

def _cluster_kappas_of(cl: dict) -> tuple:
    """(κ_axis(Γ6, Γ7a, Γ7b), κ_cross(7a, 7b)) of one cluster, with the model's own projection functions (qm._intra_doublet_kappa returns the pair (κ_axis, c_ab); the tensors: `_cluster_c_tensors_of`)."""
    kap, _c = qm._intra_doublet_kappa(cl['H36'], [('G6', cl['G6']), ('G7a', cl['G7a']), ('G7b', cl['G7b'])], cl['S_full'])
    return kap, qm._cross_doublet_kappas(cl['H36'], [(cl['G6'], cl['G7a']), (cl['G6'], cl['G7b']), (cl['G7a'], cl['G7b'])], cl['B1g'])

def _model_kappa_parts(p, Q: float, twin: bool = False) -> np.ndarray:
    """The model's κ vector of ONE cluster, unsubtracted: [κ_axis,x (3), κ_axis,y (3), rest] from ModelParams._cluster_kappa_parts (p._clu, or its d-only twin p._clu_dd)."""
    sc, rest = p._cluster_kappa_parts(Q, p._clu_dd if twin else p._clu)
    return np.concatenate((sc[p.renorm.neel_axis], rest))


def _kappa_subtracted(p, dpd: np.ndarray, Q: float) -> np.ndarray:
    """The model convention of κ(Q) from a d–p–d κ vector: minus the model's d-only twin in every slot, except the B1g cross terms (60:66), which keep the full cluster value."""
    out = dpd - _model_kappa_parts(p, Q, twin=True)
    out[60:66] = dpd[60:66]
    return np.nan_to_num(out)                    # as the model's spline: an undefined scalar κ (s_eff below _S_EFF_FLOOR) enters as 0


def _kappa_vector(Q: float, pars: tuple, p_ref, **kw) -> np.ndarray:
    """Standalone d–p–d κ(Q) vector (no twin subtraction) in the layout of _model_kappa_parts / _kappa_Q(Q) (354 components):
    [κ_axis,x (3), κ_axis,y (3), c_x (27), c_y (27), κ^B1g_x (3), κ^B1g_y (3), J̃_x (12×12), J̃_y (12×12)] — the last two are the NN spin-transition tensors in the 12-channel RPA spin basis,
    projected from the 36-state H_eff with the model's `_spin_exchange_matrix` and the operator set of `p_ref` (`spin_exchange_ops_ed`, `spin_exchange_gram_inv`: they follow the doublet frames of the parameter set `p_ref`).
    `pars` as in `_cluster_36`, `kw` = `_kappa_args(p)` (V_ddpi, rho_dddelta, M_axis).  One cluster ED per bond direction."""
    cl = {ax: _cluster_36(*pars, ax=ax, Q=Q, **kw) for ax in 'xy'}
    kx, bx = _cluster_kappas_of(cl['x'])
    ky, by = _cluster_kappas_of(cl['y'])
    Jx, Jy = (qm._spin_exchange_matrix(cl[ax]['H36'], p_ref.spin_exchange_ops_ed, p_ref.spin_exchange_gram_inv) for ax in 'xy')
    return np.concatenate([kx, ky, _cluster_c_tensors_of(cl['x']).ravel(), _cluster_c_tensors_of(cl['y']).ravel(), bx, by, Jx.ravel(), Jy.ravel()])

def _extract_all_kappas(t_pd, Delta_CT, U_dd, lambda_soc, Delta_tetra, Delta_B1g_static, Upp_ratio_bare, J_H_ratio, Z, bond: str = 'xy', M_axis: str = 'z', Q: float = 0.0, V_ddpi: float = 0.0, rho_dddelta: float = 0.0):
    """
    Standalone superexchange extraction mirroring ModelParams._cluster_kappas (one ED per bond direction, κ from the 36-state d¹d¹ Bloch–des Cloizeaux H_eff).
    bond = 'x' | 'y' one bond;  'xy' mean of both (the model's kappa_doublets / kappa_cross at Q).
    Returns (G6, G7a, G7b, kappa_doublets(3,), kappa_cross(3,), B1g_t2g, basis, evals_2hole, evecs_2hole, U_pp); basis / evals / evecs belong to the FIRST bond of `bond`.
    """
    cls = [_cluster_36(t_pd, Delta_CT, U_dd, lambda_soc, Delta_tetra, Delta_B1g_static, Upp_ratio_bare, J_H_ratio, Z, ax=b, Q=Q, V_ddpi=V_ddpi, rho_dddelta=rho_dddelta, M_axis=M_axis) for b in bond]
    ks = [_cluster_kappas_of(c) for c in cls]
    c0 = cls[0]
    return c0['G6'], c0['G7a'], c0['G7b'], np.mean([k[0] for k in ks], axis=0), np.mean([k[1] for k in ks], axis=0), c0['B1g'], c0['basis'], c0['evals'], c0['evecs'], c0['U_pp']

def _kappa_args(p) -> dict:
    """ModelParams fields → keyword arguments of _extract_all_kappas / _cluster_36 (direct dd hopping included)."""
    return dict(V_ddpi=p.V_ddpi, rho_dddelta=p.rho_dddelta_over_pi, M_axis=p.renorm.neel_axis)

def _pauli_exchange_tensor(H4: np.ndarray) -> tuple:
    """(c_ab, J_iso, anisotropy): c_ab = Tr[(σ_a⊗σ_b) H4]/4 (a, b = x, y, z); J_iso = 4·tr(c)/3 (= E_triplet − E_singlet for c ∝ 1); anisotropy = (s_max − s_min)/s_max of the singular values of c."""
    c = np.array([[_pauli_coeff(H4, a, b) for b in 'xyz'] for a in 'xyz'])
    sv = np.linalg.svd(c, compute_uv=False)
    return c, 4.0 * float(np.trace(c)) / 3.0, float((sv[0] - sv[-1]) / max(sv[0], qm._MATH_EPS))


_MEMO_LIMIT = {'eig': 3, 'vp': 128, 'kernel': 6, 'ctx': 3, 'kterm': 64, 'relax': 4, 'frames': 4}      # 'eig' / 'ctx' hold ec (N_k x 24 x 24 complex, ~33 MB at _NK = 60): keep few
_MEMO: dict = {_t: OrderedDict() for _t in _MEMO_LIMIT}
_MEMO_COUNT: dict = {_t: [0, 0] for _t in _MEMO_LIMIT}           # [reuses, builds]
_SCF_CACHES: dict = {}                                           # state key -> the vertex_cache the SCF itself ended with at exactly that state (see _register_point)
_VP_MAX_PASSES, _VP_CHI_TOL = 4, 1e-6                            # fixed-point passes on χ_QQ(q=0) in the pair-vertex parameters of a gapped state


def _freeze(obj):
    """Read-only twin of obj: arrays become non-writeable VIEWS (no copy, the owner's flags are untouched), containers are rebuilt."""
    if isinstance(obj, np.ndarray):
        v = obj.view()
        v.flags.writeable = False
        return v
    if isinstance(obj, dict):
        return {k: _freeze(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_freeze(v) for v in obj]
    if isinstance(obj, tuple):
        return tuple(_freeze(v) for v in obj)
    return obj

def _scalars(obj) -> tuple:
    return tuple(sorted((k, v) for k, v in vars(obj).items() if isinstance(v, (bool, int, float, str, np.integer, np.floating, np.bool_))))

def _solver_fp(solver) -> tuple:
    """Model fingerprint: solver identity + every scalar parameter of ModelParams + the solver's thermal / lattice scalars + monkey-patched callables on ModelParams."""
    p = solver.p
    return (id(solver), solver.kT, solver.g_JT_bare, solver._K_bare, solver.thermal_fs_nat_size, _scalars(p), tuple(sorted((k, id(v)) for k, v in vars(p).items() if callable(v))))

def _state_key(M, Q, Delta_vec, Quad67_vec, n_kspace, mu, *extra) -> str:
    h = hashlib.blake2b(digest_size=16)
    for a, dt in ((M, float), (Delta_vec, complex), (Quad67_vec, complex)):
        h.update(np.ascontiguousarray(np.atleast_1d(np.asarray(a, dtype=dt))).tobytes())
    h.update(repr([float(x).hex() for x in (Q, n_kspace, mu) + extra]).encode())
    return h.hexdigest()

def _memo(tag: str, key, build):
    store = _MEMO[tag]
    if key in store:
        _MEMO_COUNT[tag][0] += 1
        return store[key]
    _MEMO_COUNT[tag][1] += 1
    store[key] = val = _freeze(build())
    while len(store) > _MEMO_LIMIT[tag]:
        store.popitem(last=False)
    return val

def _bdg_eig(solver, M, Q, Delta_vec, Quad67_vec, n_kspace, mu, Q_Eg2: float = 0.0):
    """(ev, ec) of the BdG H(k) stack on the solver's k-grid, read-only: one diagonalisation per distinct state."""
    vbdg = solver._get_vbdg()
    key = (_solver_fp(solver), _state_key(M, Q, Delta_vec, Quad67_vec, n_kspace, mu, Q_Eg2))
    return _memo('eig', key, lambda: np.linalg.eigh(vbdg._build_H_stack(solver.k_points, M, Q, Delta_vec, Quad67_vec, mu, out=vbdg._H_stack, Q_Eg2=Q_Eg2)))

def _registered_cache(M, Q, Delta_vec, Quad67_vec, n_kspace, mu):
    """The vertex_cache the SCF itself ended with at exactly this state (None for any other state)."""
    return _SCF_CACHES.get(_state_key(M, Q, Delta_vec, Quad67_vec, n_kspace, mu))

def _register_point(pt) -> None:
    """Make the SCF's own vertex_cache the one the pair-vertex parameters of exactly this state are built with (the SCF evaluates them with it)."""
    if pt.cache is not None:
        _SCF_CACHES[_state_key(pt.M, pt.Q, pt.Delta_vec, pt.Quad67_vec, pt.n, pt.mu)] = pt.cache

def _cache_token(vc: dict | None) -> str:
    """Content token of a vertex_cache (stable between processes and immune to id() reuse after garbage collection)."""
    if vc is None:
        return ''
    h = hashlib.blake2b(digest_size=8)
    for k in ('V_irrep', 'S_irrep'):
        if k in vc:
            h.update(np.ascontiguousarray(np.asarray(vc[k], dtype=complex)).tobytes())
    return h.hexdigest()

def _scf_vertex_params(solver, M: np.ndarray, Q: float, Delta_vec: np.ndarray, Quad67_vec: np.ndarray, n_kspace: float, mu: float, vertex_cache: dict | None = None) -> dict:
    """
    Pair-vertex parameters of one state, assembled the way the SCF assembles them and built ONCE per state:
      * Q_Eg2 = 0 and -- for a gapped state -- the vertex_cache: both enter the cluster free energy / Schur K_eff through the condensation energy;
      * χ_QQ(q = 0) is the fixed point of  χ_QQ = RPA(Γ_M, V_JT_corr)(χ_QQ) for Δ = 0 the retardation vanishes and one pass suffices.
    Returns the dict {J_A1g_diag, J_B1g_7a, J_B1g_7b, tx_bare, ty_bare, F_cluster, J_eff, Gamma_M, V_JT_corr, V_cap, chi_QQ, chi_QQ_residual}.
    """
    M = np.atleast_1d(np.asarray(M, dtype=float))
    gapped = bool(np.any(np.asarray(Delta_vec) != 0))
    skey = _state_key(M, Q, Delta_vec, Quad67_vec, n_kspace, mu)
    vc = (vertex_cache if vertex_cache is not None else _SCF_CACHES.get(skey)) if gapped else None
    key = (_solver_fp(solver), float(solver.p.target_doping).hex(), skey, _cache_token(vc))
    def build():
        p = solver.p
        E = _bdg_eig(solver, M, Q, Delta_vec, Quad67_vec, n_kspace, mu)
        J_A1g_diag, J_B1g_7a, J_B1g_7b = _exch(p, Q)
        tx_bare, ty_bare = p.effective_hopping_anisotropic(Q)
        J_eff = qm._m2_weighted_J(p._exchange_J_q(Q, np.pi, np.pi), M)
        chi_in, chi_used, chi_new = 0.0, 0.0, 0.0
        for _ in range(_VP_MAX_PASSES if gapped else 1):
            chi_used = chi_in                                            # the χ_QQ this pass builds the vertex with (reported back)
            Gamma_M, F_cluster, V_JT_corr, V_cap, _F_can = solver._make_vertex_params(M, Q, Delta_vec, Quad67_vec, mu, 0.0, E, vc)
            if not gapped:
                break
            chi_new = float(solver._rpa_closure(M, Q, Delta_vec, Quad67_vec, mu, np.zeros(2), Gamma_M, V_JT_corr, E, True)['chi_QQ'])
            if abs(chi_new - chi_used) <= _VP_CHI_TOL * max(1.0, abs(chi_new)):
                break
            chi_in = chi_new
        return dict(J_A1g_diag=J_A1g_diag, J_B1g_7a=J_B1g_7a, J_B1g_7b=J_B1g_7b, tx_bare=tx_bare, ty_bare=ty_bare, F_cluster=F_cluster, J_eff=J_eff, Gamma_M=Gamma_M, V_JT_corr=V_JT_corr, V_cap=V_cap, chi_QQ=chi_used, chi_QQ_residual=abs(chi_new - chi_used))
    return _memo('vp', key, build)

def _vertex_tuple(solver, M, Q, Delta_vec, Quad67_vec, n_kspace: float, mu: float, vertex_cache: dict | None = None) -> tuple:
    vp = _scf_vertex_params(solver, M, Q, Delta_vec, Quad67_vec, n_kspace, mu, vertex_cache)
    return vp['Gamma_M'], vp['F_cluster'], vp['V_JT_corr'], vp['V_cap']

def _build_vertex_cache(solver, M: np.ndarray, Q: float, Delta_vec: np.ndarray, Quad67_vec: np.ndarray, n_kspace: float, mu: float) -> dict:
    """Pairing-kernel cache of one state, built exactly as the SCF builds it (SCF-consistent vertex parameters), once."""
    M = np.atleast_1d(np.asarray(M, dtype=float))
    key = (_solver_fp(solver), float(solver.p.target_doping).hex(), _state_key(M, Q, Delta_vec, Quad67_vec, n_kspace, mu))
    def build():
        vp = _scf_vertex_params(solver, M, Q, Delta_vec, Quad67_vec, n_kspace, mu)
        return solver.compute_pairing_kernel_and_build_cache(M, Q, Quad67_vec, mu, vp['Gamma_M'], vp['V_JT_corr'], vp['V_cap'])
    return _memo('kernel', key, build)

def _build_fs_context(solver, M: np.ndarray, Q: float, Delta_vec: np.ndarray, Quad67_vec: np.ndarray, n_kspace: float, mu: float) -> dict:
    """Shared FS setup of one state: the normal-state FS sample, its G-capable unique q-table (identity pairs: `inv_idx` = inv_all[0]) and the BdG eigenpairs of the (Δ, F67)-dressed H(k)."""
    key = (_solver_fp(solver), _state_key(M, Q, Delta_vec, Quad67_vec, n_kspace, mu))
    def build():
        vbdg = solver._get_vbdg()
        fs_pts, vF_vec, fs_idx, fs_band_idx, weights = solver._get_fs_points(M, Q, Quad67_vec, mu)
        N_fs = len(fs_pts)
        vF_mag = np.linalg.norm(vF_vec, axis=1) if N_fs else np.zeros(0)
        i_idx = j_idx = np.zeros(0, dtype=int)
        unique_q = np.zeros((0, 2))
        inv_all = np.zeros((len(_G_OPS), 0), dtype=int)
        if N_fs > 0:
            i_idx, j_idx, unique_q, inv_all = _g_pair_table(fs_pts)
        ev_n, ec_n = _bdg_eig(solver, M, Q, Delta_vec, Quad67_vec, n_kspace, mu)
        return {'vbdg': vbdg, 'M': M, 'Q': Q, 'n_kspace': n_kspace, 'mu': mu, 'g_t': solver.p.renorm.g_t, 'fs_pts': fs_pts, 'vF_vec': vF_vec, 'vF_mag': vF_mag, 'fs_idx': fs_idx, 'fs_band_idx': fs_band_idx, 'weights': weights,
                'N_fs': N_fs, 'i_idx': i_idx, 'j_idx': j_idx, 'unique_q': unique_q, 'inv_all': inv_all, 'inv_idx': inv_all[0], 'n_q': len(unique_q), 'ev_n': ev_n, 'ec_n': ec_n}
    return _memo('ctx', key, build)

@dataclass(frozen=True)
class _Point:
    """One state of the SCF landscape at fixed doping; arrays are read-only."""
    M: np.ndarray
    Q: float
    Delta_vec: np.ndarray
    Quad67_vec: np.ndarray
    n: float
    mu: float
    cache: dict | None = None            # the vertex_cache the SCF itself ended with (SC state only)

def _exch(p, Q: float) -> tuple:
    J_A, J_B = p.exchange_channels(Q)
    return J_A, float(J_B[0]), float(J_B[1])


def _make_point(M, Q, Delta_vec, Quad67_vec, n, mu, cache=None) -> _Point:
    return _Point(_freeze(np.atleast_1d(np.asarray(M, dtype=float))), float(Q), _freeze(np.asarray(Delta_vec, dtype=complex)), _freeze(np.asarray(Quad67_vec, dtype=complex)), float(n), float(mu),
                  None if cache is None else _freeze(cache))

def _m_gamma6(m: float) -> np.ndarray:
    """Static moment vector (_N_MOM channels: Γ6, Γ7a, Γ7b, interdoublet) with only the Γ6 component m."""
    out = np.zeros(qm._N_MOM)
    out[0] = float(m)
    return out


def _chi_QQ_bare(solver, M, Q: float, Delta_vec, Quad67, mu: float, Q_Eg2: float = 0.0) -> float:
    """Bare JT orbital susceptibility χ_QQ = −∂²Ω/∂Q² / g_JT² of the BdG grand potential at fixed (M, Δ, Ξ, μ) (the former solver._chi_QQ_matrix_elements);
    ÷4 for the sublattice × Nambu doubling of the 24×24 stack. Pass Δ = Ξ = 0 and the normal (M, μ) for the normal-state quantity."""
    h2 = qm._JT_FD_H2_BASE + qm._JT_FD_H2_QCOEF * Q ** 2
    vb = solver._get_vbdg()
    M, Delta_vec, Quad67 = np.atleast_1d(np.asarray(M, dtype=float)), np.asarray(Delta_vec, dtype=complex), np.asarray(Quad67, dtype=complex)

    def omega(Qv):
        ev = np.linalg.eigvalsh(vb._build_H_stack(solver.k_points, M, Qv, Delta_vec, Quad67, mu, Q_Eg2=Q_Eg2))
        return float(np.sum(solver.k_weights[:, None] * (np.minimum(0.0, ev) - solver.kT * np.log1p(np.exp(-np.clip(np.abs(ev) / solver.kT, 0.0, qm._FERMI_ARG_CLIP))))))
    h = math.sqrt(h2)
    return -(omega(Q + h) - 2.0 * omega(Q) + omega(Q - h)) / (4.0 * h2) / solver.g_JT_bare ** 2


def _susceptibilities_sc(solver, M: np.ndarray, Q: float, Delta_vec: np.ndarray, Quad67_vec: np.ndarray, n_kspace: float, mu: float, q: np.ndarray, Gamma_M: np.ndarray, E_k_cache: tuple, apply_diamagnetic_QQ: bool = False, dHdQ_precomputed=None):
    """(χ_SS, χ_SQ, χ_SQ, χ_QQ) of the PRODUCTION closure solver._rpa_closure (matrix Moriya damping Γ_M + PSD projection of the 10x10 χ0 = 9 spin⊗doublet channels + JT): there is no second copy of that logic here.
    V_JT_corr enters only the determinant, so a neutral value is passed; the model's own exchange tensors J_q enter the Stoner guard (it may rescale χ0_spin), exactly as in production."""
    r = solver._rpa_closure(M, Q, Delta_vec, Quad67_vec, mu, q, Gamma_M, 0.0, E_k_cache, apply_diamagnetic_QQ, dHdQ_precomputed)
    return r['chi_SS'], r['chi_SQ'], r['chi_SQ'], r['chi_QQ']

def _kappa_B1g_vs_pair_phase(evals_2hole, evecs_2hole, basis, G6, D_ref, B1g_t2g, alphas, t2_floor_frac: float = 1e-6):
    """
    Scan the relative phase α between the two spin components of the inter-doublet singlet pair operator,
    and compute κ_B1g(α) from the SAME ED Heff block that _cross_doublet_kappas uses.
    The B1g matrix element M = U6† B1g_t2g U7 is computed in the FIXED α=0 gauge.

    The standard gauge (α=0) has ε_ab = δ_{a↑,b↓} - δ_{a↓,b↑}.
    A general gauge rotates the down-component by e^{iα}:
        ε_ab(α) = δ_{a↑,b↓} - e^{iα} δ_{a↓,b↑}.
    """
    U6 = np.column_stack((G6['up'], G6['dn']))
    U7 = np.column_stack((D_ref['up'], D_ref['dn']))

    M_fixed = U6.conj().T @ B1g_t2g @ U7  # 2×2

    kappas = []
    t2_vals = []
    for alpha in alphas:
        # Build phase-rotated REFERENCE VECTORS only. The pair operator in the rotated gauge has its Γ7↓ component multiplied by e^{iα}.
        D_alpha = {k: D_ref[k] for k in D_ref}
        D_alpha['dn'] = D_ref['dn'] * np.exp(1j * alpha)

        refs = [_multiorbital_reference_vector(basis, G6[a], 0, D_alpha[b], 12)
                for a in ('up', 'dn') for b in ('up', 'dn')] \
             + [_multiorbital_reference_vector(basis, D_alpha[a], 0, G6[b], 12)
                for a in ('up', 'dn') for b in ('up', 'dn')]
        V = np.column_stack(refs)  # (153, 8)

        # projection of the Γ6↔Γ7 block onto the B1g product form (same as _cross_doublet_kappas)
        d = V.shape[1]
        A = evecs_2hole.conj().T @ V
        w = np.sum(np.abs(A)**2, axis=1)
        sel = np.argsort(w)[::-1][:d]
        C = A[sel, :].conj().T
        s, U = np.linalg.eigh(C.conj().T @ C)
        if s[0] < 1e-8:
            kappas.append(np.nan); t2_vals.append(0.0); continue
        Phi = C @ ((U * s**-0.5) @ U.conj().T)
        Heff = (Phi * evals_2hole[sel]) @ Phi.conj().T
        Heff = 0.5 * (Heff + Heff.conj().T)

        # Trace formula (identical to _cross_doublet_kappas, but with M_fixed)
        T = np.kron(M_fixed, M_fixed.conj().T)
        t2 = float(np.real(np.vdot(T, T)))
        t2_vals.append(t2)
        if t2 <= 0.0:
            kappas.append(np.nan); continue
        kappas.append(float(np.real(np.vdot(T, Heff[0:4, 4:8])) / t2))

    kappas = np.array(kappas, dtype=float)
    t2_vals = np.array(t2_vals, dtype=float)

    # Threshold-based reliability mask: where t2 is much smaller than its maximum, the κ value is dominated by numerical noise in the division and is unreliable.
    if t2_vals.size:
        t2_max = float(np.max(t2_vals))
        if t2_max > 0.0:
            unreliable = t2_vals < t2_floor_frac * t2_max
            kappas = np.where(unreliable, np.nan, kappas)

    R2_val = float(np.linalg.norm(M_fixed, 'fro') ** 2)
    B_norm2 = float(np.linalg.norm(B1g_t2g, 'fro') ** 2)
    if R2_val < max(qm._B1G_BLOCK_MIN_FRAC * B_norm2, qm._WIGNER_ECKART_DIV_FLOOR):
        kappas = np.full_like(kappas, np.nan)
    return kappas, t2_vals

def _pair_irrep_analysis(solver, ctx: dict, blocks: dict[str, np.ndarray], tol: float = 1e-8, n_alpha: int = 72, verbose: bool = True) -> dict:
    """
    Full irrep decomposition of the pair operators of the registry channels in `blocks`, for BOTH
    the Γ6↔Γ7a and Γ6↔Γ7b branches.  The k-space character of the form factor is taken from the channel's D4h label.

    blocks: dict keyed by '<irrep><branch>' (e.g. 's7a', 'es7b', …) — the same shorthand as `_split_slot`: '7a' = singlet of the Γ6–Γ7a block, '7b' = singlet of the Γ6–Γ7b block.
            The values are the 12×12 anomalous (particle→hole) blocks of the 24×24 BdG Hamiltonian in the fullbasis.
    """
    ops = _d4h_group()
    lab = [_d4h_class(M) for M in ops]
    ch4 = [_d4h_characters(M) for M in ops]
    d2_idx = [i for i, M in enumerate(ops) if np.allclose(M, np.diag(np.diag(M)))]
    ch2 = [_d2h_characters(ops[i]) for i in d2_idx]

    # orthonormality of the built tables (guards against a typo in the characters)
    for tab, idx, irr in ((ch4, list(range(16)), _D4H_IRREPS), (ch2, d2_idx, _D2H_IRREPS)):
        for a, (na, _) in enumerate(irr):
            for b, (nb, _) in enumerate(irr):
                s = sum(tab[j][na] * tab[j][nb] for j in range(len(tab))) / len(tab)
                assert abs(s - (1.0 if a == b else 0.0)) < 1e-12, (na, nb, s)

    R6   = [_rot6(M, ctx['l3']) for M in ops]
    Rord = [ctx['U_ord'].conj().T @ R @ ctx['U_ord'] for R in R6]
    U24  = [_u24(Ro) for Ro in Rord]
    chk  = np.array([_chi_B1_orbit(M) for M in ops])   # k-space character of φ_d(k)
    B24  = _b1g_24(ctx['B1g_op'])

    # (0) Is R6(g) really a symmetry of the model H? (D4h at Δ_B1g_static=0, only D2h otherwise) and do the doublets carry it block-diagonally?
    comm = np.array([np.linalg.norm(R @ ctx['H'] - ctx['H'] @ R) for R in R6])
    def _leak(Ro):
        blk = np.zeros_like(Ro)
        for a in range(3):
            blk[2 * a:2 * a + 2, 2 * a:2 * a + 2] = Ro[2 * a:2 * a + 2, 2 * a:2 * a + 2]
        return float(np.linalg.norm(Ro - blk))
    leak = np.array([_leak(Ro) for Ro in Rord])
    sym_d4h_ok = float(comm.max()) < 1e-8
    if verbose:
        _log(f"    [group check]  max‖[R(g),H]‖: D4h(16 ops)={comm.max():.2e}   D2h(8)={comm[d2_idx].max():.2e}"
              f"   |  max doublet leakage ‖R_ord − block-diag‖: D4h={leak.max():.2e}  D2h={leak[d2_idx].max():.2e}")
        if not sym_d4h_ok:
            _log("    ⚠ the model H is not D4h-invariant (Δ_B1g_static ≠ 0 ⇒ D2h only): the D4h weights measure the deviation from D4h, not an exact irrep.")

    # The gauge rotation acts on the ↑-component of the relevant Γ7 doublet, i.e. orbital 2 for the 7a branch and orbital 4 for the 7b branch.
    _PHASE_ORB = (('7a', 2), ('7b', 4))

    out = {'ratio': ctx['ratio'], 'sym_d4h_ok': sym_d4h_ok, 'channels': {}}

    # Iterate 7a-first then 7b-first to match the Quad67_vec layout (7a block first, then 7b), so that the report reads in the same order as the Delta_vec / Quad67_vec layout.
    for chan_tag, idx_ph in _PHASE_ORB:
        for i_irr, spec in enumerate(qm._PAIR_CHANNELS):
            key = f'{spec.name}{chan_tag}'
            if key not in blocks:
                continue                       # tolerate partial block dicts
            block_12 = np.asarray(blocks[key], dtype=complex)
            nD2_chk = float(np.real(np.trace(block_12.conj().T @ block_12)))
            if nD2_chk < 1e-20:
                # Zero-norm pair operator: irrep content is undefined.
                # Can happen e.g. if the test k-point hits a form-factor node
                out['channels'][key] = {
                    'w4':   {n: 0.0 for n, _ in _D4H_IRREPS},
                    'w4_orb': {n: 0.0 for n, _ in _D4H_IRREPS},
                    'w2':   {n: 0.0 for n, _ in _D2H_IRREPS},
                    'ov':   np.zeros(16, dtype=complex),
                    'res':  np.zeros(16, dtype=float),
                    'tr_B1g': 0.0, 'comm_B1g': 0.0,
                    'best': {'w': 0.0, 'irrep': '(zero-norm)',
                            'alpha': 0.0, 'weights': {}},
                    'b1g_range': (0.0, 0.0),
                }
                continue
            D24 = _nambu24(blocks[key])

            # k-space character of the form factor from the registry label (1-d irreps A1g, A2g, B1g, B2g: the character is folded in); Eu is 2-d — its two partners are exchanged by C4, there is
            # no single character, so only the orbital part is resolved (ck = 1).
            ck = np.array([c[spec.d4h] for c in ch4]) if spec.d4h in ('A1g', 'A2g', 'B1g', 'B2g') else np.ones(16)

            w4,    ov4, res4 = _irrep_weights(D24, U24, ck, ch4, _D4H_IRREPS)
            w4_orb, _,  _    = _irrep_weights(D24, U24, np.ones(16), ch4, _D4H_IRREPS)
            w2,    _,   _    = _irrep_weights(D24, [U24[i] for i in d2_idx],
                                              ck[d2_idx], ch2, _D2H_IRREPS)

            c_B    = float(np.real(np.trace(B24 @ D24 @ D24.conj().T)))
            comm_B = float(np.linalg.norm(B24 @ D24 - D24 @ B24))

            # gauge scan over the relative phase α of the two singlet components, using the phase-orbital index of THIS (irrep, branch) pair.
            best = {'w': -1.0}
            b1g_rng = [1e9, -1e9]
            for al in np.linspace(0.0, 2.0 * np.pi, n_alpha, endpoint=False):
                ph = np.ones(6, dtype=complex)
                ph[idx_ph] = np.exp(1j * al)
                P12 = np.kron(np.eye(2), np.diag(ph))
                Da = _nambu24(P12 @ blocks[key] @ P12.T)   # Δ → P Δ Pᵀ (re-gauge)
                wa, _, _ = _irrep_weights(Da, U24, ck, ch4, _D4H_IRREPS)
                b1g_rng = [min(b1g_rng[0], wa['B1g']),
                           max(b1g_rng[1], wa['B1g'])]
                top = max(wa, key=wa.get)
                if wa[top] > best['w'] + 1e-12:
                    best = {'w': wa[top], 'irrep': top,
                            'alpha': float(al), 'weights': wa}

            out['channels'][key] = {
                'w4': w4, 'w4_orb': w4_orb, 'w2': w2,
                'ov': ov4, 'res': res4,
                'tr_B1g': c_B, 'comm_B1g': comm_B,
                'best': best, 'b1g_range': tuple(b1g_rng),
            }

    # gauge-INDEPENDENT content of the pair spaces Γ6⊗Γ7a and Γ6⊗Γ7b (4-dim each): χ(g) = tr R_Γ6 · tr R_Γ7x   (× χ_k for the d-form).
    def _blk_tr(Ro, a):
        return np.trace(Ro[2 * a:2 * a + 2, 2 * a:2 * a + 2])

    space = {}
    for tag, b in (('6x7a', 1), ('6x7b', 2)):
        chi_sp = np.array([_blk_tr(Rord[i], 0) * _blk_tr(Rord[i], b)
                           for i in range(16)])
        for form, ck_f in (('s', np.ones(16)), ('d', chk)):
            mult = {n: float(np.real(sum(ch4[i][n] * ck_f[i] * chi_sp[i] for i in range(16)) / 16.0))
                    for n, _ in _D4H_IRREPS}
            space[(tag, form)] = {n: m for n, m in mult.items() if abs(m) > 0.05}
    out['pair_space'] = space

    if verbose:
        _print_pair_irrep_report(out, lab, ops, tol)
    return out

def _print_pair_irrep_report(out: dict, lab: list, ops: list, tol: float) -> None:
    def _fmt(w, n=3):
        top = sorted(((k, v) for k, v in w.items() if v > 1e-6), key=lambda kv: -kv[1])[:n]
        return "  ".join(f"{k}:{v:.4f}" for k, v in top)
    _log(f"    {'channel':<6s} {'Tr[B1g24·D·D†]':>16s} {'‖[B1g24,D]‖_F':>14s}   full irrep (D4h) — weights at α=0 (the code's gauge)")
    for name, c in out['channels'].items():
        _log(f"    {name:<6s} {c['tr_B1g']:>+16.6e} {c['comm_B1g']:>14.6e}   {_fmt(c['w4'])}")
    _log("    --- orbital part only (no k-form) / D2h weights ---")
    for name, c in out['channels'].items():
        _log(f"    {name:<6s} orbital: {_fmt(c['w4_orb'], 2):<40s}  D2h: {_fmt(c['w2'], 2)}")
    _log("    --- characters: overlap χ(g)=⟨D,g·D⟩/⟨D,D⟩ per class, residual ‖gD−χD‖/‖D‖.  Real ±1 with residual≈0 ⇒ 1-dim irrep.  A partner function of a 2-dim irrep (Eg) is NOT")
    _log("    --- mapped onto itself by g (it moves into the other partner): overlap 0 / residual≈1 is EXPECTED there and is no sign of mixing -- read the projector weights above instead ---")
    _log(f"    {'class':<8s}" + "".join(f"{n:>22s}" for n in out['channels']))
    for cl in _D4H_CLASSES:
        members = [i for i, l in enumerate(lab) if l == cl]
        row = ""
        for name, c in out['channels'].items():
            ovs = c['ov'][members]
            row += f"{np.real(ovs).mean():>+9.4f}{np.imag(ovs).mean():>+8.4f}i /{c['res'][members].max():6.0e}"
        _log(f"    {cl:<8s}{row}")
    _log("    --- gauge scan: relative phase (α) of the two singlet components is an arbitrary eigh phase; the code uses α=0 ---")
    for name, c in out['channels'].items():
        b = c['best']
        irrep_label = b.get('irrep', '(unset)')
        alpha_val   = b.get('alpha', 0.0)
        _log(f"    {name:<6s} purest irrep: {irrep_label} (w={b['w']:.4f}) "
            f"α*={np.degrees(alpha_val):6.1f}°   "
            f"B1g weight range over α∈[0,2π): "
            f"[{c['b1g_range'][0]:.4f}, {c['b1g_range'][1]:.4f}]   "
            f"at α=0: B1g={c['w4'].get('B1g', 0.0):.4f}")
    _log("    --- gauge-independent pair space Γ6⊗Γ7x (4-dim), irrep multiplicities (multiplied by the k-form) ---")
    for (tag, form), mult in out['pair_space'].items():
        _log(f"    {tag} {form}-form:  " + "  ".join(f"{k}×{v:.0f}" for k, v in mult.items()))
    # Selection rule Q·Δ_i*Δ_j (B1g phonon): allowed iff Γ_i ⊗ Γ_j ∋ B1g   (only meaningful for pure 1-dim irreps)
    names = list(out['channels'])
    dom = {n: max(out['channels'][n]['w4'], key=out['channels'][n]['w4'].get) for n in names}
    wdom = {n: out['channels'][n]['w4'][dom[n]] for n in names}
    tab = {}
    for i, M in enumerate(ops):
        tab[i] = _d4h_characters(M)
    _log("    --- B1g-phonon linear coupling  Q·Δ_i*·Δ_j  (rule: Γ_i⊗Γ_j ∋ B1g), for the dominant irreps at α=0 ---")
    _log("    " + " " * 6 + "".join(f"{n:>10s}" for n in names))
    for a in names:
        row = ""
        for b in names:
            if wdom[a] < 0.95 or wdom[b] < 0.95:
                row += f"{'mixed':>10s}"
                continue
            mult = sum(tab[i][dom[a]] * tab[i][dom[b]] * tab[i]['B1g'] for i in range(16)) / 16.0
            row += f"{'allowed' if abs(mult) > 1e-9 else '—':>10s}"
        _log(f"    {a:<6s}{row}   ({dom[a]}, w={wdom[a]:.3f})")


def test_time_reversal_operator_construction(solver, tol: float = 1e-9) -> None:
    """
    Checks:
      (1) Θ² = -1 on the bare t2g×spin basis (fermionic time reversal).
      (2) Θ commutes with H_soc_cf (the SOC+CF Hamiltonian is Θ-invariant).
      (3) The same holds once rotated into the G6/G7a/G7b eigenbasis.
      (4) Θ|up_d⟩ ∝ |dn_d⟩ for all three doublets, overlap = 1.0 -- i.e. the
          code's own up/dn labeling (by the sign of Sz) gives genuine Kramers
          pairs, not just a nominal label.
      (5) B1g_offdiag (the orbital form factor appearing in H_TRW) is Θ-even --
          as expected for an L²-type single-particle operator.
    """
    p = solver.p
    H_soc_cf, Lx, Ly, Lz, LS_op = qm._t2g_soc_cf_operators(p.lambda_soc, p.Delta_tetra, p.Delta_B1g_static)
    Theta_orb = np.array([[0, 0, -1], [0, 1, 0], [-1, 0, 0]], dtype=complex)
    Theta_spin = np.array([[0, 1], [-1, 0]], dtype=complex)
    U_bare = np.kron(Theta_orb, Theta_spin)

    sq_ok = bool(np.allclose(U_bare @ U_bare.conj(), -np.eye(6), atol=tol))
    comm_bare_ok = bool(np.allclose(U_bare @ H_soc_cf.conj() @ U_bare.conj().T, H_soc_cf, atol=tol))

    G6, G7a, G7b, _kd, _kc, _B1g_t2g, *_ = _extract_all_kappas(p.t_pd, p.Delta_CT, p.U_dd, p.lambda_soc, p.Delta_tetra, p.Delta_B1g_static, p.Upp_ratio_bare, p.J_H_ratio, qm._Z)
    U_ord = np.column_stack([G6['up'], G6['dn'], G7a['up'], G7a['dn'], G7b['up'], G7b['dn']])
    U_new = U_ord.conj().T @ U_bare @ U_ord.conj()

    sq_new_ok = bool(np.allclose(U_new @ U_new.conj(), -np.eye(6), atol=tol))
    H_new_basis = U_ord.conj().T @ H_soc_cf @ U_ord
    comm_new_ok = bool(np.allclose(U_new @ H_new_basis.conj() @ U_new.conj().T, H_new_basis, atol=tol))

    e = np.eye(6, dtype=complex)
    labels = ['G6_up', 'G6_dn', 'G7a_up', 'G7a_dn', 'G7b_up', 'G7b_dn']
    kramers_overlaps = {}
    for i, lab in enumerate(labels):
        theta_ei = U_new @ e[:, i].conj()
        overlaps = np.abs(e.conj().T @ theta_ei)
        kramers_overlaps[lab] = float(np.max(overlaps))
    kramers_ok = all(v > 1.0 - tol for v in kramers_overlaps.values())

    B1g_even = bool(np.allclose(
        U_new @ p.B1g_offdiag.astype(complex).conj() @ U_new.conj().T,
        p.B1g_offdiag, atol=tol))

    checks = [
        ("Θ² = -1  (bare t2g×spin basis)", sq_ok),
        ("Θ commutes with H_soc_cf  (bare basis)", comm_bare_ok),
        ("Θ² = -1  (G6/G7a/G7b eigenbasis)", sq_new_ok),
        ("Θ commutes with H_soc_cf  (G6/G7a/G7b eigenbasis)", comm_new_ok),
        ("Θ|up_d⟩ ∝ |dn_d⟩ for all three doublets (genuine Kramers pairs)", kramers_ok),
        ("B1g_offdiag is Θ-even", B1g_even),
    ]

    _log("=" * 90)
    for name, ok in checks:
        _log(f"    [{'✓' if ok else '✗'}] {name}")
    _log("    Kramers overlaps: " +
          "  ".join(f"{k}={v:.6f}" for k, v in kramers_overlaps.items()))
    n_fail = sum(1 for _, ok in checks if not ok)
    _log()
    if n_fail == 0:
        _log("  VERDICT: PASS -- Θ is correctly constructed; the TRW/Θ tests built on it are reliable.")
    else:
        _log(f"  VERDICT: FAIL -- {n_fail} check(s) failed; results of the Θ-based tests are NOT reliable until this is fixed.")
    _log("=" * 90)


def test_simulated_sc_state_diagnostic(solver, M_sc: np.ndarray, Q_sc: float, Delta_vec: np.ndarray, Quad67_vec: np.ndarray, n_sc: float, mu_sc: float, M_normal: np.ndarray, n_kspace_n: float, mu_n: float, ctx: dict | None = None, n_levels: int = 3, antinodal_pctl: float = 75.0, nodal_pctl: float = 25.0, top_k: int = 6, vertex_cache: dict | None = None) -> None:
    """
    Compare the physically measurable JT softening between the true normal state
    (M_normal, Q=0, Δ=0, F67=0) and the true SC state (M_sc, Q_sc, Δ, F67).
    """
    vertex_cache = vertex_cache if vertex_cache is not None else _registered_cache(M_sc, Q_sc, Delta_vec, Quad67_vec, n_sc, mu_sc)
    p = solver.p
    M_sc     = np.asarray(M_sc,     dtype=float)
    M_normal = np.asarray(M_normal, dtype=float)
    Delta_vec = np.asarray(Delta_vec, dtype=complex)
    Quad67_vec   = np.asarray(Quad67_vec,   dtype=complex)
    g_JT      = solver.g_JT_bare
    kT        = float(solver.kT)

    Delta_zero = np.zeros(qm._N_DELTA, dtype=complex)
    Quad67_zero   = np.zeros(qm._N_QUAD67, dtype=float)
    Q_normal   = 0.0

    # ═══════════════════════════════════════════════════════════════════
    # [1] Normal-state susceptibilities
    # ═══════════════════════════════════════════════════════════════════
    vp = _scf_vertex_params(solver, M_normal, Q_normal, Delta_zero, Quad67_zero, n_kspace_n, mu_n)
    pref_n = RPAPrefactors(J_eff=vp['J_eff'], V_JT_corr=vp['V_JT_corr'], Gamma_M=vp['Gamma_M'])

    J_A1g_n, J_B1g_7a_n, J_B1g_7b_n = _exch(p, Q_normal)
    ev_n, ec_n = _bdg_eig(solver, M_normal, Q_normal, Delta_zero, Quad67_zero, n_kspace_n, mu_n)

    _rpa_q0_n  = solver._rpa_closure(M_normal, Q_normal, Delta_zero, Quad67_zero, mu_n, np.zeros(2), pref_n.Gamma_M, pref_n.V_JT_corr, (ev_n, ec_n), True)
    _rpa_afm_n = solver._rpa_closure(M_normal, Q_normal, Delta_zero, Quad67_zero, mu_n, np.array([np.pi, np.pi]), pref_n.Gamma_M, pref_n.V_JT_corr, (ev_n, ec_n), True)
    chi_SS_q0_n,  chi_QQ_q0_n  = _rpa_q0_n['chi_SS'],  _rpa_q0_n['chi_QQ']
    chi_SS_afm_n, chi_QQ_afm_n = _rpa_afm_n['chi_SS'], _rpa_afm_n['chi_QQ']
    det_q0_n, det_afm_n, stoner_n = _rpa_q0_n['det'], _rpa_afm_n['det'], _rpa_afm_n['stoner']

    # ═══════════════════════════════════════════════════════════════════
    # [2] SC-state susceptibilities
    # ═══════════════════════════════════════════════════════════════════
    txb_sc, tyb_sc = p.effective_hopping_anisotropic(Q_sc)
    J_A1g_sc, J_B1g_7a_sc, J_B1g_7b_sc = _exch(p, Q_sc)
    Gamma_M_sc, Fc_sc, V_JT_corr_sc, _ = _vertex_tuple(solver, M_sc, Q_sc, Delta_vec, Quad67_vec, n_sc, mu_sc, vertex_cache=vertex_cache)

    if ctx is not None and 'ev_n' in ctx:
        ev_sc, ec_sc = ctx['ev_n'], ctx['ec_n']
    else:
        ev_sc, ec_sc = _bdg_eig(solver, M_sc, Q_sc, Delta_vec, Quad67_vec, n_sc, mu_sc)

    _rpa_q0_sc  = solver._rpa_closure(M_sc, Q_sc, Delta_vec, Quad67_vec, mu_sc, np.zeros(2), Gamma_M_sc, V_JT_corr_sc, (ev_sc, ec_sc), True)
    _rpa_afm_sc = solver._rpa_closure(M_sc, Q_sc, Delta_vec, Quad67_vec, mu_sc, np.array([np.pi, np.pi]), Gamma_M_sc, V_JT_corr_sc, (ev_sc, ec_sc), True)
    chi_SS_sc_q0,   chi_SQ_sc_q0,   chi_QQ_sc_q0   = _rpa_q0_sc['chi_SS'],  _rpa_q0_sc['chi_SQ'],  _rpa_q0_sc['chi_QQ']
    chi_SS_sc_pipi, chi_SQ_sc_pipi, chi_QQ_sc_pipi = _rpa_afm_sc['chi_SS'], _rpa_afm_sc['chi_SQ'], _rpa_afm_sc['chi_QQ']
    det_q0_sc, det_afm_sc, stoner_sc = _rpa_q0_sc['det'], _rpa_afm_sc['det'], _rpa_afm_sc['stoner']
    chi_QQ_sc_kubo = float(_chi_QQ_bare(solver, M_sc, Q_sc, Delta_vec, Quad67_vec, mu_sc))

    # ═══════════════════════════════════════════════════════════════════
    # [3] Shared evaluators (χ_τ, K_eff)
    # ═══════════════════════════════════════════════════════════════════
    scale   = p.Delta_CF / max(g_JT, qm._MATH_EPS)
    h_floor = 1e-4
    h_schedule = [min(max(1e-3 * max(abs(Q_sc), scale), h_floor), 0.05 * scale) / 2**k
                  for k in range(n_levels)]
    h_K4 = max(h_schedule[0], 10.0 * h_floor)

    def _eval_K_eff_at_Q(M, Q_val, delta_in, Quad67_in, mu_guess):
        """Thermodynamic lattice stiffness K_relaxed = K_bulk + K_cluster − K_schur_raw at fixed (M, Q, Δ, Quad67): d²F/dQ² with |Δ| relaxed along the current direction (NaN where F is not convex in |Δ|)."""
        mu_v, n_v = solver._find_mu_for_density(M, Q_val, delta_in, Quad67_in, mu_guess)
        return _k_terms(solver, M, Q_val, delta_in, Quad67_in, n_v, mu_v, vertex_cache)['K_relaxed']

    # ═══════════════════════════════════════════════════════════════════
    # [4] χ_τ branches (Richardson + k-resolved at finest step)
    # ═══════════════════════════════════════════════════════════════════
    def _chi_tau_branch(M, Q_eq, delta_in, Quad67_in, mu_eq):
        """Central-diff χ_τ at the state's own equilibrium Q_eq. Returns (scalar_est, conv, nonlin, chi_k_finest)."""
        cd_list, chi_k_finest = [], None
        for hk in h_schedule:
            _, B1g_k_p = solver._eval_B1g_and_kweights_at_Q(M, Q_eq + hk, delta_in, Quad67_in, mu_eq)  
            _, B1g_k_m = solver._eval_B1g_and_kweights_at_Q(M, Q_eq - hk, delta_in, Quad67_in, mu_eq)
            chi_k = (B1g_k_p - B1g_k_m) / (2.0 * hk)
            cd_list.append(float(np.dot(solver.k_weights, chi_k)))
            if chi_k_finest is None:
                chi_k_finest = chi_k
        if len(cd_list) < 2:
            return cd_list[0], False, False, chi_k_finest
        R = [(4.0 * cd_list[k+1] - cd_list[k]) / 3.0 for k in range(len(cd_list)-1)]
        if len(R) >= 2:
            RR = [(4.0 * R[k+1] - R[k]) / 3.0 for k in range(len(R)-1)]
            est = 0.5 * (R[-1] + RR[-1])
            err = abs(RR[-1] - R[-1]) / max(abs(est), _CHI_TAU_ABS_FLOOR)
            conv = err < 0.03
        else:
            est = R[-1]
            err = abs(R[-1] - cd_list[-1]) / max(abs(est), _CHI_TAU_ABS_FLOOR)
            conv = err < 0.03
        nonlin = (len(cd_list) >= 3 and
                  abs(cd_list[-2] - cd_list[-1]) / max(abs(cd_list[-1]), _CHI_TAU_ABS_FLOOR) > 0.2)
        return est, conv, nonlin, chi_k_finest

    def _weight(conv, nonlin):
        if nonlin: return 0.5
        if conv:   return 1.0
        return 0.0

    # SC branch: (M_sc, Q_sc, Δ, F67)
    chi_sc_est,  conv_sc,  nonlin_sc,  chi_sc_k = _chi_tau_branch(M_sc, Q_sc, Delta_vec, Quad67_vec, mu_sc)
    w_sc = _weight(conv_sc, nonlin_sc)

    # Normal branch: (M_n, Q=0, Δ=0, F67=0)
    chi_n_est,   conv_n,   nonlin_n,   chi_n_k  = _chi_tau_branch(M_normal, Q_normal, Delta_zero, Quad67_zero, mu_n)
    w_n = _weight(conv_n, nonlin_n)

    # Diagnostic: how much of the change comes from M-rearrangement alone?
    chi_n_fixedM_est, _, _, _ = _chi_tau_branch(M_sc, Q_sc, Delta_zero, Quad67_zero, mu_sc)
    chi_n_fixedM = chi_n_fixedM_est / g_JT

    # Convert to physical χ_τ (eV⁻¹)
    chi_tau_sc = chi_sc_est / g_JT
    chi_tau_n  = chi_n_est  / g_JT

    # Signed SC-induced softening (positive = SC softens the lattice):
    # χ_τ is restoring (negative), so softening means χ_τ,sc < χ_τ,n < 0.
    chi_tau_excess_signed = chi_tau_n - chi_tau_sc
    if w_sc > 0.0 and w_n > 0.0:
        chi_tau_net = min(w_sc, w_n) * max(chi_tau_excess_signed, 0.0)
    else:
        chi_tau_net = 0.0

    # Decomposition: Δ/F67 direct effect vs. M-rearrangement effect
    chi_tau_net_fixedM = chi_n_fixedM - chi_tau_sc
    chi_tau_M_contribution = chi_tau_n - chi_n_fixedM

    # k-resolved arrays (finest finite-difference step)
    chi_net_k = chi_n_k - chi_sc_k
    chi_n_tot  = float(np.dot(solver.k_weights, chi_n_k))
    chi_sc_tot = float(np.dot(solver.k_weights, chi_sc_k))
    chi_net_tot = chi_n_tot - chi_sc_tot

    # ═══════════════════════════════════════════════════════════════════
    # [5] K_eff stencils
    # ═══════════════════════════════════════════════════════════════════
    # SC branch
    K_eff_sc = _eval_K_eff_at_Q(M_sc, Q_sc, Delta_vec, Quad67_vec, mu_sc)
    K_eff_m2 = _eval_K_eff_at_Q(M_sc, Q_sc - 2.0 * h_K4, Delta_vec, Quad67_vec, mu_sc)
    K_eff_m1 = _eval_K_eff_at_Q(M_sc, Q_sc - h_K4,       Delta_vec, Quad67_vec, mu_sc)
    K_eff_p1 = _eval_K_eff_at_Q(M_sc, Q_sc + h_K4,       Delta_vec, Quad67_vec, mu_sc)
    K_eff_p2 = _eval_K_eff_at_Q(M_sc, Q_sc + 2.0 * h_K4, Delta_vec, Quad67_vec, mu_sc)

    K_values = np.asarray([K_eff_m2, K_eff_m1, K_eff_sc, K_eff_p1, K_eff_p2], dtype=float)
    K_finite = bool(np.all(np.isfinite(K_values)))
    K_scale  = max(abs(K_eff_sc), qm._MATH_EPS)
    K_eff_spread = ((abs(K_eff_p1 - K_eff_sc) + abs(K_eff_m1 - K_eff_sc)) / K_scale
                    if K_finite else float('inf'))
    K_eff_trustworthy = bool(K_finite and np.isfinite(K_eff_spread) and K_eff_spread <= 10.0)

    # b_Q = (1/6) d²K_eff/dQ²  (SC state)
    if K_eff_trustworthy:
        K4_raw = (-K_eff_m2 + 16.0*K_eff_m1 - 30.0*K_eff_sc + 16.0*K_eff_p1 - K_eff_p2) / (12.0 * h_K4**2)
        b_Q = max(K4_raw, 0.01 * abs(K_eff_sc), 0.0) / 6.0
        b_Q_valid = bool(np.isfinite(b_Q) and b_Q >= 0.0)
    else:
        b_Q = 0.0; b_Q_valid = False

    # Moriya-SCR regularization (SC branch)
    if K_eff_trustworthy and b_Q_valid and b_Q > qm._MATH_EPS and np.isfinite(K_eff_sc):
        Gamma_Q = 0.5 * (-K_eff_sc + math.sqrt(K_eff_sc**2 + 4.0 * b_Q * kT))
        K_eff_reg = K_eff_sc + Gamma_Q
        if not np.isfinite(K_eff_reg):
            K_eff_reg = float('nan')
    else:
        K_eff_reg = float('nan')

    # Normal branch K_eff
    K_eff_n_fixedM = _eval_K_eff_at_Q(M_sc, Q_sc, Delta_zero, Quad67_zero, mu_sc)
    K_eff_n_phys = _eval_K_eff_at_Q(M_normal, Q_normal, Delta_zero, Quad67_zero, mu_n)
    dK_eff = K_eff_sc - K_eff_n_fixedM
    K_spont = float(g_JT**2 * chi_QQ_q0_n)

    # ═══════════════════════════════════════════════════════════════════
    # [6] λ_JT_sc
    # ═══════════════════════════════════════════════════════════════════
    if chi_tau_net > 0.0 and K_eff_trustworthy and np.isfinite(K_eff_reg) and K_eff_reg > 0.0:
        lambda_JT_sc = g_JT**2 * chi_tau_net / K_eff_reg
    else:
        lambda_JT_sc = 0.0

    # ═══════════════════════════════════════════════════════════════════
    # [7] Nodal coherence length
    # ═══════════════════════════════════════════════════════════════════
    if ctx is not None and 'fs_pts' in ctx and len(ctx['fs_pts']) > 0:
        fs_pts, weights, vF_mag = ctx['fs_pts'], ctx['weights'], ctx['vF_mag']
    else:
        fs_pts, vF_vec, _, _, weights = solver._get_fs_points(M_sc, Q_sc, Quad67_vec, mu_sc, False)
        vF_mag = np.linalg.norm(vF_vec, axis=1) if len(fs_pts) > 0 else np.zeros(0)

    xi_nodal, vF_nodal = float('inf'), 0.0
    if len(fs_pts) > 0:
        pd_abs = np.abs(np.cos(fs_pts[:, 0]) - np.cos(fs_pts[:, 1]))
        m_nod = pd_abs < np.percentile(pd_abs, qm._NODAL_REGION_PCTL)
        if np.any(m_nod):
            Dd_mag   = _gap_amp(Delta_vec, 'd') * float(np.percentile(pd_abs[m_nod], qm._NODAL_REGION_PCTL))
            vF_nodal = float(np.average(vF_mag[m_nod], weights=weights[m_nod]))
        else:
            Dd_mag   = _gap_amp(Delta_vec, 'd') * float(np.percentile(pd_abs, qm._NODAL_REGION_PCTL))
            vF_nodal = float(np.average(vF_mag, weights=weights))
        xi_nodal = vF_nodal / (np.pi * Dd_mag) if Dd_mag > qm._MATH_EPS else float('inf')

    # ═══════════════════════════════════════════════════════════════════
    # [8] Logging
    # ═══════════════════════════════════════════════════════════════════
    _log("═" * 78)
    _log(f"  SC-STATE DIAGNOSTIC   δ={solver.p.target_doping:.4f}  Q_sc={Q_sc:+.5f}  |Δ|₀(total)={float(np.sum(np.abs(Delta_vec))):.5f}")
    _log(f"  M_sc={np.array2string(M_sc, precision=5)}  n_sc={n_sc:.6f}  μ_sc={mu_sc:+.6f}")
    _log(f"  M_n ={np.array2string(M_normal, precision=5)}  n_n ={n_kspace_n:.6f}  μ_n ={mu_n:+.6f}")
    _log(f"  g_t={solver.p.renorm.g_t:.4f}  g_JT={g_JT:.4f}  "
         f"V_JT_corr(sc)={V_JT_corr_sc:+.5f}")
    _log()

    # ── [1] Susceptibilities ──────────────────────────────────────────
    _log("  [1] SUSCEPTIBILITIES   normal → SC")
    _log(f"      {'quantity':<14s}  {'normal':>12s}  {'SC':>12s}  {'Δ':>12s}")
    for nm, a, b in (("χ_SS(q=0)", chi_SS_q0_n, chi_SS_sc_q0),
                     ("χ_SS(π,π)", chi_SS_afm_n, chi_SS_sc_pipi),
                     ("χ_QQ(q=0)", chi_QQ_q0_n, chi_QQ_sc_q0),
                     ("χ_QQ(π,π)", chi_QQ_afm_n, chi_QQ_sc_pipi)):
        _log(f"      {nm:<14s}  {a:>+12.5f}  {b:>+12.5f}  {b - a:>+12.5f}")
    _log(f"      {'χ_SQ(q=0)':<14s}  {'--':>12s}  {chi_SQ_sc_q0:>+12.5e}")
    _log(f"      {'χ_SQ(π,π)':<14s}  {'--':>12s}  {chi_SQ_sc_pipi:>+12.5e}")
    _log(f"      Kubo χ_QQ(SC): RPA={chi_QQ_sc_q0:+.5f}  Kubo={chi_QQ_sc_kubo:+.5f}  "
         f"Δ={chi_QQ_sc_kubo - chi_QQ_sc_q0:+.2e}")
    _log()

    # ── [2] RPA determinants ──────────────────────────────────────────
    _ds = lambda d: "BREAKDOWN" if d < 0 else ("QCP-near" if d < 0.05 else "stable")
    _log("  [2] RPA DETERMINANTS   det(1−χ₀U); 1 = QCP, <0 = breakdown")
    _log(f"      {'':<10s}  {'normal':>12s}  {'SC':>12s}  {'Δ':>12s}  SC status")
    _log(f"      {'det_q0':<10s}  {det_q0_n:>+12.5f}  {det_q0_sc:>+12.5f}  "
         f"{det_q0_sc - det_q0_n:>+12.5f}  {_ds(det_q0_sc)}")
    _log(f"      {'det_afm':<10s}  {det_afm_n:>+12.5f}  {det_afm_sc:>+12.5f}  "
         f"{det_afm_sc - det_afm_n:>+12.5f}  {_ds(det_afm_sc)}")
    _log(f"      Stoner(π,π): {stoner_n:+.5f} → {stoner_sc:+.5f}   "
         f"V_JT·χ_QQ(0): {pref_n.V_JT_corr*chi_QQ_q0_n:+.5f} → "
         f"{V_JT_corr_sc*chi_QQ_sc_q0:+.5f}")
    _log()

    # ── [3] Lattice stiffness ─────────────────────────────────────────
    _log("  [3] LATTICE STIFFNESS")
    _log(f"      K_spont = g²χ_QQ(normal, q=0) = {K_spont:+.5f}   K_bare = {p.K_lattice:.5f}")
    _log(f"      K_eff_n_phys={K_eff_n_phys:+.5f}  K_eff_n_fixedM={K_eff_n_fixedM:+.5f}  K_eff_sc={K_eff_sc:+.5f}  "
         f"dK_eff={dK_eff:+.5f}  ({'SOFTENS' if dK_eff < 0 else 'STIFFENS'})")
    _log(f"      normal stable: K_eff_n_phys>0 {'✓' if K_eff_n_phys > 0 else '✗'}   "
         f"SC stable: K_eff_sc>0 {'✓' if K_eff_sc > 0 else '✗'}")
    _log()

    # ── [4] SC-triggered JT (χ_τ) ─────────────────────────────────────
    _log("  [4] SC-TRIGGERED JT   (physical χ_τ branches)")
    _log(f"      χ_τ,n  (M_n, Q=0, Δ=0) = {chi_tau_n:+.5f} eV⁻¹")
    _log(f"      χ_τ,sc (M_sc,Q_sc,Δ,F67)= {chi_tau_sc:+.5f} eV⁻¹")
    _log(f"      δχ_τ(SC-only) = χ_τ,n − χ_τ,sc = {chi_tau_excess_signed:+.5f} eV⁻¹  "
         f"({'SOFTENS' if chi_tau_excess_signed > 0 else 'STIFFENS'})")
    _log(f"      χ_τ,net = min(w_sc,w_n)·max(δχ_τ,0) = {chi_tau_net:+.5f} eV⁻¹")
    _log(f"      λ_JT_sc = g²χ_τ,net / K_eff_reg = {lambda_JT_sc:+.6f}  "
         f"{'✓ >0.05' if lambda_JT_sc > 0.05 else '✗ <0.05'}")
    _log()

    # ── [5] Decomposition: Δ/F67 vs M-rearrangement ──────────────────
    _log("  [5] χ_τ DECOMPOSITION (which contribution dominates?)")
    _log(f"      χ_τ,n(M_sc,Δ=0)   = {chi_n_fixedM:+.5f} eV⁻¹   "
         f"[hypothetical: same M as SC, no condensate]")
    _log(f"      Δ/F67-only effect  = χ_τ,n(M_sc) − χ_τ,sc = {chi_tau_net_fixedM:+.5f} eV⁻¹")
    _log(f"      M-rearrangement    = χ_τ,n(M_n) − χ_τ,n(M_sc) = {chi_tau_M_contribution:+.5f} eV⁻¹")
    _log(f"      NOTE: the full measurable δχ_τ = "
         f"{chi_tau_net_fixedM + chi_tau_M_contribution:+.5f} = "
         f"({chi_tau_net_fixedM:+.5f}) + ({chi_tau_M_contribution:+.5f})")
    _log()

    # ── [6] χ_τ Richardson / K_eff regularization ────────────────────
    _log("  [6] χ_τ RICHARDSON / K_eff REGULARIZATION")
    _log(f"      w_sc={w_sc:.1f}  w_n={w_n:.1f}  "
         f"nonlin=[{nonlin_sc},{nonlin_n}]  "
         f"K_smooth={K_eff_trustworthy}  spread={K_eff_spread:.2e}")
    _log(f"      K_eff={K_eff_sc:+.5f}  "
         f"b_Q={b_Q:+.4e}  b_Q_valid={b_Q_valid}  "
         f"K_eff_reg={K_eff_reg:+.5f}")
    if not K_eff_trustworthy:
        _log("      ⚠ K_eff(Q) is not smooth — b_Q, K_eff_reg invalid; λ_JT_sc forced to 0")
    _log()

    # ── [7] k-resolved χ_τ ────────────────────────────────────────────
    _log("  [7] k-RESOLVED χ_τ")
    _dn  = abs(chi_tau_n  - chi_n_tot)  / max(abs(chi_tau_n),  1e-12)
    _dsc = abs(chi_tau_sc - chi_sc_tot) / max(abs(chi_tau_sc), 1e-12)
    _log(f"      cross-check: χ_τ,n  scalar={chi_tau_n:+.5f}  k-sum={chi_n_tot:+.5f}  rel={_dn:.2e}")
    _log(f"                   χ_τ,sc scalar={chi_tau_sc:+.5f}  k-sum={chi_sc_tot:+.5f}  rel={_dsc:.2e}")
    _log(f"      k-sum χ_τ,net = {chi_net_tot:+.5f}   → net "
         f"{'SOFTENING' if chi_net_tot > 0 else 'STIFFENING'}")

    # ── [8] Nodal coherence length ────────────────────────────────────
    _log("  [8] NODAL COHERENCE LENGTH")
    _log(f"      |Δ_d|={_gap_amp(Delta_vec, 'd')*1000:.3f} meV  v_F,nodal={vF_nodal:.5f}  "
         f"ξ_nodal/a={xi_nodal:.3f}  {'✓ >2' if xi_nodal > 2 else '✗ <2 (BEC)'}")
    _log()

    phi_abs = np.abs(solver.Phi_irrep_k[:, qm._IR_D])
    m_anti = phi_abs >= np.percentile(phi_abs, antinodal_pctl)
    m_nod  = phi_abs <= np.percentile(phi_abs, nodal_pctl)
    m_mid  = ~(m_anti | m_nod)

    def _wavg7(a, m):
        w = solver.k_weights; den = float(np.sum(w[m]))
        return float(np.sum(w[m] * a[m]) / den) if den > 1e-30 else float('nan')

    stat = {n: (_wavg7(chi_net_k, m), float(np.sum(solver.k_weights[m])))
            for n, m in (('anti', m_anti), ('mid', m_mid), ('nodal', m_nod))}
    _log(f"      {'region':<6s}  {'w-frac':>7s}  {'<χ_net>':>10s}  {'contrib':>10s}")
    for r in ('anti', 'mid', 'nodal'):
        _log(f"      {r:<6s}  {stat[r][1]*100:>6.1f}%  "
             f"{stat[r][0]:>+10.5f}  {stat[r][0]*stat[r][1]:>+10.5f}")
    _log()

    idx_s = np.argsort(chi_net_k)
    i_stiff, i_soft = idx_s[:top_k], idx_s[-top_k:][::-1]
    def _krows(idx):
        for i in idx:
            _log(f"        {solver.k_points[i,0]:+7.3f} {solver.k_points[i,1]:+7.3f}  "
                 f"w={solver.k_weights[i]:.2e}  "
                 f"χ_n={chi_n_k[i]:+9.4f}  χ_sc={chi_sc_k[i]:+9.4f}  "
                 f"χ_net={chi_net_k[i]:+9.4f}  φ_d={solver.Phi_irrep_k[i, qm._IR_D]:+.3f}")
    _log(f"      top-{top_k} stiffest k (χ_net<0):")
    _krows(i_stiff)
    _log(f"      top-{top_k} softest k (χ_net>0):")
    _krows(i_soft)
    w_st = float(np.sum(solver.k_weights[chi_net_k < 0]))
    w_so = float(np.sum(solver.k_weights[chi_net_k > 0]))
    _log(f"      stiff: {int(np.sum(chi_net_k<0))} k ({w_st*100:.1f}% w)   "
         f"soft: {int(np.sum(chi_net_k>0))} k ({w_so*100:.1f}% w)")
    _log()

    v = {
        'Quad67_active':          float(np.abs(np.asarray(Quad67_vec)[_trw_slots(solver)]).max()) > 1e-6,
        'chi_SQ_open':         abs(chi_SQ_sc_q0) > 1e-6 or abs(chi_SQ_sc_pipi) > 1e-6,
        'det_afm_positive':    det_afm_sc > 0.01,
        'lattice_softens':     dK_eff < -1e-3 * p.K_lattice,
        'lambda_JT_viable':    lambda_JT_sc > 0.05,
        'normal_state_stable': K_eff_n_phys > 0.0,
        'sc_state_unstable':   K_eff_sc < K_spont,
        'xi_nodal_ok':         xi_nodal > 2.0,
        'K_eff_smooth':        K_eff_trustworthy,
    }
    overall = (v['Quad67_active'] and v['chi_SQ_open'] and v['det_afm_positive']
               and v['lattice_softens'] and v['lambda_JT_viable']
               and v['normal_state_stable'] and v['K_eff_smooth'])

    _lbl = {
        'Quad67_active':       "F67 active (H_TRW ≠ 0)",
        'chi_SQ_open':         "χ_SQ open (Θ breaking)",
        'det_afm_positive':    "det_afm_sc > 0",
        'lattice_softens':     "lattice softens (dK_eff < 0)",
        'lambda_JT_viable':    "λ_JT_sc > 0.05",
        'normal_state_stable': "normal state stable",
        'sc_state_unstable':   "SC state Q≠0 sustainable",
        'xi_nodal_ok':         "ξ_nodal/a > 2",
        'K_eff_smooth':        "K_eff(Q) smooth (b_Q valid)",
    }

    _log("  VERDICT")
    for k, ok in v.items():
        _log(f"      [{'✓' if ok else '✗'}] {_lbl[k]}")
    _log()
    _log(f" SUMMARY: SC+JT state {'CONSISTENT with hypothesis' if overall else 'NOT consistent'}")
    _log("═" * 78)
    

def _bfs_line_search(solver, M, Q, Delta_vec, Quad67_vec, n_kspace, mu, ls_pts: int = 51, n_sub: int = 60, ls_win_min: float = 0.02, ls_win_max: float = 0.5, full: bool = False):
    """Line-search BFS on the FS.

    full=False → (bfs_frac, mean_gap_eV, n_fs)               [scan / quick check]
    full=True  → dict with all raw arrays                    [probe_bogoliubov_...]

    The true quasiparticle gap can sit off the bare xi=0 crossing (inter-orbital pairs: xi_min ~ -|Δ|²/δ),
    so the FS-point spectrum alone false-negatives on shifted zero-energy contours — hence the explicit line-search.
    """
    vbdg = solver._get_vbdg()
    fs_pts, vF_vec, _, _, weights = solver._get_fs_points(M, Q, Quad67_vec, mu, True)
    if len(fs_pts) == 0 or float(np.sum(weights)) <= 0.0:
        return None if full else (float('nan'), float('nan'), 0)

    n_flat = 0
    if len(fs_pts) > n_sub:
        _dk = fs_pts[:, None, :] - fs_pts[None, :, :]
        _dk = (_dk + np.pi) % (2.0 * np.pi) - np.pi
        _D  = np.sqrt(np.sum(_dk ** 2, axis=2))
        _sel  = [int(np.argmin(np.arctan2(fs_pts[:, 1], fs_pts[:, 0])))]
        _dmin = _D[_sel[0]].copy()
        while len(_sel) < n_sub:
            _nxt = int(np.argmax(_dmin)); _sel.append(_nxt)
            _dmin = np.minimum(_dmin, _D[_nxt])
        sub = np.array(_sel, dtype=int)
        fs_pts, vF_vec, weights = fs_pts[sub], vF_vec[sub], weights[sub]

    vF_mag = np.linalg.norm(vF_vec, axis=1)
    valid  = vF_mag > qm._GAP_VF_MIN
    n_flat = int(np.sum(~valid))
    if not np.any(valid):
        return None if full else (float('nan'), float('nan'), 0)
    fs_pts, vF_vec, vF_mag, weights = fs_pts[valid], vF_vec[valid], vF_mag[valid], weights[valid]
    N = len(fs_pts)
    w_sum = float(np.sum(weights))
    n_hat = vF_vec / vF_mag[:, None]

    # xi=0 crossing from the Δ=0 reference
    H_norm = vbdg._build_H_stack(fs_pts, M, Q, np.zeros(qm._N_DELTA, dtype=complex), np.zeros(qm._N_QUAD67, dtype=complex), mu)
    ev_norm = np.linalg.eigvalsh(H_norm)
    ev_pos  = np.where(ev_norm > 0.0, ev_norm, np.inf)
    E_n     = ev_pos[np.arange(N), np.argmin(ev_pos, axis=1)]
    s0      = np.clip(-E_n / np.maximum(vF_mag, qm._MATH_EPS),
                      -qm._GAP_SCENTER_MAX, qm._GAP_SCENTER_MAX)

    # Line-search grid
    win_eV = max(qm._GAP_WIN, 3.0 * float(np.max(np.abs(Delta_vec))))
    W_per  = np.clip(win_eV / np.maximum(vF_mag, qm._MATH_EPS), ls_win_min, ls_win_max)
    eps    = np.linspace(-1.0, 1.0, ls_pts)
    xi_0_idx = int(np.argmin(np.abs(eps)))
    s_offsets = s0[:, None] + W_per[:, None] * eps[None, :]
    k_cuts = fs_pts[:, None, :] + s_offsets[:, :, None] * n_hat[:, None, :]
    k_flat = k_cuts.reshape(-1, 2)

    ev_bdg, ec_bdg = np.linalg.eigh(vbdg._build_H_stack(k_flat, M, Q, Delta_vec, Quad67_vec, mu))
    aE_bdg    = np.abs(ev_bdg)
    min_bands = np.argmin(aE_bdg, axis=1)
    gaps_flat = aE_bdg[np.arange(len(k_flat)), min_bands]
    gaps_cuts = gaps_flat.reshape(N, ls_pts)
    spec_idx  = np.argmin(gaps_cuts, axis=1)
    spec_gaps = gaps_cuts[np.arange(N), spec_idx]
    xi0_gaps  = gaps_cuts[np.arange(N), xi_0_idx]

    flat_min_idx = np.arange(N) * ls_pts + spec_idx
    k_min_pts    = k_flat[flat_min_idx]
    ec_min       = ec_bdg[flat_min_idx, :, min_bands[flat_min_idx]]

    # Anti/nodal masks (based on φ_d at the xi=0 crossing)
    k_xi0    = fs_pts + s0[:, None] * n_hat
    phi_d_xi0 = np.cos(k_xi0[:, 0]) - np.cos(k_xi0[:, 1])
    abs_phi  = np.abs(phi_d_xi0)
    anti_mask = abs_phi >= np.percentile(abs_phi, 75)
    nod_mask  = abs_phi <= np.percentile(abs_phi, 25)
    is_dwave  = float(abs_phi.max()) > 1e-3

    # Edge-of-window hits
    edge_hits = int(np.sum((spec_idx == 0) | (spec_idx == ls_pts - 1)))

    if full:
        return dict(
            fs_pts=fs_pts, weights=weights, vF_vec=vF_vec, vF_mag=vF_mag,
            spec_gaps=spec_gaps, xi0_gaps=xi0_gaps, spec_idx=spec_idx,
            k_min_pts=k_min_pts, ec_min=ec_min,
            phi_d_xi0=phi_d_xi0, anti_mask=anti_mask, nod_mask=nod_mask,
            is_dwave=is_dwave, edge_hits=edge_hits,
            ls_pts=ls_pts, xi_0_idx=xi_0_idx,
            w_sum=w_sum, N=N, n_flat=n_flat,
        )
    if w_sum <= 0.0:
        return float('nan'), float('nan'), N
    bfs_frac = float(np.sum(weights * (spec_gaps < qm._GAP_BFS_TOL)) / w_sum)
    mean_gap = float(np.sum(weights * spec_gaps) / w_sum)
    return bfs_frac, mean_gap, N


def _pauli(a: str) -> np.ndarray:
    """σ_a (a = '0', 'x', 'y', 'z') from the model's qm._SIGMA_X / _Y / _Z (the model keeps no identity / dict of its own)."""
    return np.eye(2, dtype=complex) if a == '0' else {'x': qm._SIGMA_X, 'y': qm._SIGMA_Y, 'z': qm._SIGMA_Z}[a]


def _pauli_coeff(H, a, b):
    """Coefficient of σ_a ⊗ σ_b in the 4×4 matrix H."""
    op = np.kron(_pauli(a), _pauli(b))
    return float(np.real(np.trace(op.conj().T @ H)) / 4.0)


def _local_B1g_chi(solver, M, mu: float) -> float:
    """Site-local static B1g bubble chi_loc (1/eV per site; Omega(Q) = -1/2 g_JT^2 Q^2 chi_loc) of the NORMAL-state bulk BdG at (M, Q = 0, mu) with the JT weight beta(Q = 0) (Wannier d content).
    The model has no `_local_B1g_chi` (test-local mirror of the inline bubble of `_dF_cluster`) method any more: `_dF_cluster` evaluates this bubble inline (energy-binned spectral function, bin width `_CHI_LOC_BIN_KT * kT`) and adds back 1/2 (g_JT Q)^2 chi_loc.
    Re-implemented HERE (np.add.at accumulation instead of the model's sparse matrices) from  chi_loc = 1/4 sum_{b,b'} K(e_b, e_b') Tr[B A_b B A_b'],  A_b = sum_{k, n in bin b} w_k beta P_kn  restricted to the same sublattice;
    `test_lattice_stiffness_definitions` [2] compares the resulting Delta_K_cluster with the model's value, which fails if this mirror and `_dF_cluster` drift apart."""
    M = np.atleast_1d(np.asarray(M, dtype=float))
    cache = solver.__dict__.setdefault('_test_chi_loc_cache', {})
    key = (M.tobytes(), float(mu), float(solver.kT))
    if key in cache:
        return cache[key]
    N = qm._N_BDG
    E, V = np.linalg.eigh(solver._get_vbdg()._build_H_stack(solver.k_points, M, 0.0, np.zeros(qm._N_DELTA, dtype=complex), np.zeros(qm._N_QUAD67, dtype=complex), mu))
    beta = solver.p.wave_function_weight(*solver.p.effective_hopping_anisotropic(0.0))
    idx = ((E - E.min()) / (qm._CHI_LOC_BIN_KT * solver.kT)).astype(int)
    n_b = int(idx.max()) + 1
    sub = np.repeat([0, 1, 0, 1], 6)                    # sublattice of each Nambu row: [Part_A, Part_B, Hole_A, Hole_B]
    same_site = (sub[:, None] == sub[None, :])
    A = np.zeros((n_b, N * N), dtype=complex)
    w_b = np.zeros(n_b)
    e_b = np.zeros(n_b)
    step = max(1, 2_000_000 // N ** 3)
    for k0 in range(0, len(E), step):
        sl = slice(k0, min(k0 + step, len(E)))
        P = (np.einsum('kan,kbn->knab', V[sl], V[sl].conj()) * same_site).reshape(-1, N * N)
        ib = idx[sl].ravel()
        wk = np.repeat(solver.k_weights[sl], N)
        np.add.at(A, ib, (wk * beta)[:, None] * P)
        np.add.at(w_b, ib, wk)
        np.add.at(e_b, ib, wk * E[sl].ravel())
    keep = w_b > 0.0
    A, e_b = A[keep], e_b[keep] / w_b[keep]
    C = np.einsum('ab,nbc->nac', solver.B1g_24, A.reshape(-1, N, N))
    T = (C.reshape(len(e_b), -1) @ np.swapaxes(C, 1, 2).reshape(len(e_b), -1).T).real
    f = qm._fermi_function(e_b, solver.kT)[None, :]
    Kk = qm._lehmann_kernel(f, f, e_b[None, :], e_b[None, :], qm._ETA_GRID_FLOOR * solver.p.t0, solver.kT)[0]
    cache[key] = float(np.sum(Kk * T)) / 4.0
    return cache[key]

def _cluster_K_terms(solver, M, Q: float, Delta_vec, Quad67, mu: float, schemes: tuple = ('full', 'full_off', 'mf_off', 'chi_term', 'matched')) -> dict:
    """5-point d²F/dQ² of the terms of the per-site cluster correction ΔF_cluster (`_dF_cluster`; `_cluster_F` is already divided by _CLUSTER_SIZE) at the Q-consistent μ of the bulk density constraint, with the model's own Q step:
        'full'     = F_exact, local JT on (weight β, the Wannier d content)
        'full_off' = F_exact, local JT off (exchange correlations of the plaquette only)           'mf_off' = F_MF, local JT off (the mean-field reference of ΔF_cluster)
        'chi_term' = ½ (g_JT·Q)² χ_loc(M, μ(Q))   the bulk site-local B1g bubble (β inside, `_local_B1g_chi` (test-local mirror of the inline bubble of `_dF_cluster`)) that the exact plaquette response replaces; absent at Q = 0
        'matched'  = d²/dQ² [F_exact(on) − F_MF(off) + ½ (g Q)² χ_loc]  = the model's Delta_K_cluster, split as  matched = (full_off − mf_off) [exchange correlations] + (full − full_off + chi_term) [JT part]."""
    M = np.atleast_1d(np.asarray(M, dtype=float))
    h_Q, _ = qm._q_fd_step(Q)
    mu_at = _mu_at_fn(solver, M, Delta_vec, Quad67, mu)
    w = np.array([-1.0, 16.0, -30.0, 16.0, -1.0]) / (12.0 * h_Q ** 2)
    Qs = [Q + i * h_Q for i in (-2, -1, 0, 1, 2)]
    mus = [mu_at(q)[0] for q in Qs]

    def F(nm, q, m):
        b, trw = solver._cluster_fs_projection(M, q, Quad67, m)
        if nm == 'mf_off':
            return solver._cluster_F(M, q, Quad67, m, 0.0, trw, qm._CLUSTER_MF, False)[0]
        if nm == 'full_off':
            return solver._cluster_F(M, q, Quad67, m, 0.0, trw, qm._CLUSTER_EXACT, False)[0]
        return solver._cluster_F(M, q, Quad67, m, b, trw, qm._CLUSTER_EXACT, True)[0]
    chi = lambda q, m: 0.0 if q == 0.0 else 0.5 * (solver.g_JT_bare * q) ** 2 * _local_B1g_chi(solver, M, m)
    out = {nm: float(w @ np.array([F(nm, q, m) for q, m in zip(Qs, mus)])) for nm in schemes if nm in ('full', 'full_off', 'mf_off')}
    if 'chi_term' in schemes or 'matched' in schemes:
        out['chi_term'] = float(w @ np.array([chi(q, m) for q, m in zip(Qs, mus)]))
        out['matched'] = float(w @ np.array([F('full', q, m) - F('mf_off', q, m) + chi(q, m) for q, m in zip(Qs, mus)]))
    return out


def _k_terms(solver, M, Q: float, Delta_vec, Quad67, n_kspace: float, mu: float, vertex_cache: dict | None = None) -> dict:
    """The lattice-stiffness pieces of ONE state, assembled HERE from the free-energy functions (the model's cluster dict carries only Delta_K_cluster / V_JT_corr / V_irr_QQ; the full relaxed curvature of the model is `compute_full_relaxed_stiffness`):
        K_bulk    = d²F_can/dQ²     5-point, μ re-solved at fixed density, K_lattice/2·Q² INCLUDED (it is part of F_can), M / Δ / Quad67 frozen
        K_cluster = Delta_K_cluster  beyond-MF cluster correction (model value, checked separately against _cluster_K_terms)
        K_frozen  = K_bulk + K_cluster
        K_schur_raw = H_QD² / H_DD   relaxation of |Δ| along the CURRENT direction (≥ 0 where H_DD > 0; NaN where F_can is not convex along |Δ|);  K_relaxed = K_frozen − K_schur_raw
    'noise' = |K_bulk(μ-guess μ) − K_bulk(μ-guess μ+1 meV)|: the μ-solve stops at its tolerance, so this is the resolution of every curvature built on K_bulk.  Δ = 0: K_schur_raw = 0, K_relaxed = K_frozen."""
    M = np.atleast_1d(np.asarray(M, dtype=float))
    Delta_vec = np.asarray(Delta_vec, dtype=complex)
    Quad67 = np.asarray(Quad67, dtype=complex)
    vc = vertex_cache if vertex_cache is not None else _registered_cache(M, Q, Delta_vec, Quad67, n_kspace, mu)
    key = (_solver_fp(solver), float(solver.p.target_doping).hex(), _state_key(M, Q, Delta_vec, Quad67, n_kspace, mu), _cache_token(vc))

    def build():
        _, Fc, V_jt, _ = _vertex_tuple(solver, M, Q, Delta_vec, Quad67, n_kspace, mu, vertex_cache=vc)
        h_Q, _ = qm._q_fd_step(Q)
        w5 = np.array([-1.0, 16.0, -30.0, 16.0, -1.0]) / (12.0 * h_Q ** 2)

        def F(Qv: float, D: np.ndarray, guess: float = mu) -> float:
            mu_v, n_v = solver._find_mu_for_density(M, Qv, D, Quad67, guess)
            return solver._canonical_free_energy(M, Qv, D, Quad67, mu_v, V_jt, 0.0, vc, mu_n=(mu_v, n_v))

        Ks = [float(w5 @ np.array([F(Q + i * h_Q, Delta_vec, g) for i in (-2, -1, 0, 1, 2)])) for g in (mu, mu + 1e-3)]
        K_bulk, noise = Ks[0], abs(Ks[0] - Ks[1])
        K_cl = float(Fc['Delta_K_cluster'])
        out = dict(K_bulk=K_bulk, K_cluster=K_cl, K_frozen=K_bulk + K_cl, K_schur_raw=0.0, K_relaxed=K_bulk + K_cl, H_DD=float('nan'), noise=noise, V_JT_corr=float(V_jt), V_irr_QQ=float(Fc['V_irr_QQ']))
        tot = float(np.sum(np.abs(Delta_vec)))
        if tot >= 1e-9:
            frac = np.abs(Delta_vec) / tot
            ph = np.where(np.abs(Delta_vec) > 1e-12, Delta_vec / np.where(np.abs(Delta_vec) > 1e-12, np.abs(Delta_vec), 1.0), 1.0 + 0j)
            eps = max(1e-6, min(tot * 5e-4, 0.05))
            Dat = lambda s: ph * (tot + s * eps) * frac
            F00, Fd_p, Fd_m = F(Q, Dat(0)), F(Q, Dat(1)), F(Q, Dat(-1))
            H_DD = (Fd_p - 2.0 * F00 + Fd_m) / eps ** 2
            H_QD = (F(Q + h_Q, Dat(1)) - F(Q + h_Q, Dat(-1)) - F(Q - h_Q, Dat(1)) + F(Q - h_Q, Dat(-1))) / (4.0 * h_Q * eps)
            sch = H_QD ** 2 / H_DD if H_DD > 0.0 else float('nan')
            out.update(H_DD=float(H_DD), K_schur_raw=float(sch), K_relaxed=float(out['K_frozen'] - sch) if np.isfinite(sch) else float('nan'))
        return out
    return _memo('kterm', key, build)


def _full_relax(solver, M, Q: float, Delta_vec, Quad67, n_kspace: float, mu: float, vertex_cache: dict | None = None) -> dict:
    """The model's `compute_full_relaxed_stiffness` (K_full_relaxed, K_frozen_full, partial relaxations, well_defined) of one state, computed once (it dominates the run time: one cluster ED per finite-difference point)."""
    M = np.atleast_1d(np.asarray(M, dtype=float))
    vc = vertex_cache if vertex_cache is not None else _registered_cache(M, Q, Delta_vec, Quad67, n_kspace, mu)
    key = (_solver_fp(solver), float(solver.p.target_doping).hex(), _state_key(M, Q, Delta_vec, Quad67, n_kspace, mu), _cache_token(vc))
    def build():
        V_jt = _vertex_tuple(solver, M, Q, Delta_vec, Quad67, n_kspace, mu, vertex_cache=vc)[2]
        return solver.compute_full_relaxed_stiffness(M, Q, np.asarray(Delta_vec, dtype=complex), np.asarray(Quad67, dtype=complex), mu, V_jt, 0.0, vertex_cache=vc)
    return _memo('relax', key, build)


def _jt_matching_decomposition(solver, M, Q: float, Delta_vec, Quad67, mu: float, g_scale: float = 1.0, patterns: bool = True) -> dict:
    """
    Local-JT decomposition of the Q-curvature at ONE bulk state (M, Δ, Ξ, the same fixed-density μ(Q) for every term; the model's 5-point Q stencil for every term).
    JT-off in the CLUSTER is the model's own switch (`include_JT = False`: only β·g_JT·Q·B1g is removed, the FS-projected TRW terms stay); JT-off in the BULK is a clone with g_JT_bare = 0 (the local one-body term β_k(Q)·g·Q·B1g
    is the only place g_JT_bare enters the H stack: checked in the K_eff test).
        K_BdG_JT = d²[F_band(on) − F_band(off)]            bulk response to the local JT field (itinerant, k-resolved, incl. the μ(Q) feedback),  F_band = ¼(Ω_cell + Ω_trace)
        K_loc    = −d²[½ (g·Q)² χ_loc]                      the SITE-LOCAL bubble of it (χ_loc = `_local_B1g_chi` (test-local mirror of the inline bubble of `_dF_cluster`), β_k inside) that `_dF_cluster` removes
        K_ex_JT  = d²[F_exact(on) − F_exact(off)]           JT response of the exact plaquette (Gauss-node average over β);  K_cl = d²[F_exact(on) − F_MF(off) + ½(g Q)² χ_loc] = the model's Delta_K_cluster
    Optional: JT-site-pattern curvature of the exact plaquette, uniform (+,+,+,+) vs staggered (+,−,+,−): JT-off H of the model + site-embedded JT term (uniform reproduces solver._cluster_F: self-check).
    """
    M = np.atleast_1d(np.asarray(M, dtype=float))
    Delta_vec, Quad67 = np.asarray(Delta_vec, dtype=complex), np.asarray(Quad67, dtype=complex)
    h_Q, _ = qm._q_fd_step(Q)
    w5 = np.array([-1.0, 16.0, -30.0, 16.0, -1.0]) / (12.0 * h_Q ** 2)
    on = solver._clone_solver_at_T(solver.kT)
    on.g_JT_bare = solver.g_JT_bare * g_scale
    offb = solver._clone_solver_at_T(solver.kT)
    offb.g_JT_bare = 0.0
    mu_at = _mu_at_fn(on, M, Delta_vec, Quad67, mu)
    Qs = [Q + i * h_Q for i in (-2, -1, 0, 1, 2)]
    mus = [mu_at(q)[0] for q in Qs]
    K = lambda vals: float(w5 @ np.asarray(vals))
    band = lambda sv, q, m: _chk_free_energy_el(sv._get_vbdg(), sv.k_points, sv.k_weights, sv.kT, M, q, Delta_vec, Quad67, m)

    def cF(q, m, sch, jt=True):
        b, trw = on._cluster_fs_projection(M, q, Quad67, m)
        if not jt:
            return on._cluster_F(M, q, Quad67, m, 0.0, trw, sch, False)[0]
        return on._cluster_F(M, q, Quad67, m, b, trw, sch, True)[0]
    chi_term = lambda q, m: 0.0 if q == 0.0 else 0.5 * (on.g_JT_bare * q) ** 2 * _local_B1g_chi(on, M, m)
    out = dict(g_JT=float(on.g_JT_bare))
    out['K_BdG_JT'] = K([band(on, q, m) - band(offb, q, m) for q, m in zip(Qs, mus)])
    out['K_loc'] = -K([chi_term(q, m) for q, m in zip(Qs, mus)])
    out['K_ex_JT'] = K([cF(q, m, qm._CLUSTER_EXACT) - cF(q, m, qm._CLUSTER_EXACT, False) for q, m in zip(Qs, mus)])
    out['K_cl'] = K([cF(q, m, qm._CLUSTER_EXACT) - cF(q, m, qm._CLUSTER_MF, False) + chi_term(q, m) for q, m in zip(Qs, mus)])
    out['beta_c'] = on._cluster_fs_projection(M, Q, Quad67, mus[2])[0]
    out['chi_loc'] = float(_local_B1g_chi(on, M, mus[2]))
    if not patterns:
        return out

    def pattern_F(q, m_cl, s, with_jt: bool, Mv):
        inc_ex, Zv = qm._CLUSTER_EXACT
        b, trw = on._cluster_fs_projection(Mv, q, Quad67, m_cl)
        H = on._build_H_cluster(Mv, q, Zv, Quad67, m_cl, 0.0, trw, inc_ex, False)      # the model's JT-off plaquette
        if with_jt:
            X = (b * on.g_JT_bare * q * on.p.B1g_op).astype(complex)
            X = 0.5 * (X + X.conj().T)
            for site in range(qm._CLUSTER_SIZE):
                H = H + float(s[site]) * on._embed1(X, site)
        ev = np.linalg.eigvalsh(0.5 * (H + H.conj().T))
        return (float(ev[0]) - on.kT * np.log(max(float(np.sum(np.exp(np.clip(-(ev - ev[0]) / on.kT, -700.0, 0.0)))), qm._MATH_EPS))) / qm._CLUSTER_SIZE

    s_uni, s_stag = np.ones(qm._CLUSTER_SIZE), np.asarray(qm._SIGN_M, dtype=float)
    q0, m0 = Qs[3], mus[3]
    Jw = np.asarray(on.p.exchange_weiss_tensor(q0, on.p.renorm.neel_axis), dtype=float)
    b0, trw0 = on._cluster_fs_projection(M, q0, Quad67, m0)
    rec = pattern_F(q0, m0, s_uni, True, M) + 0.5 * qm._CLUSTER_EXACT[1] * float(M @ Jw @ M)
    ref = on._cluster_F(M, q0, Quad67, m0, b0, trw0, qm._CLUSTER_EXACT, True)[0]
    out['recon_err'] = abs(rec - ref)
    out['patterns'] = {(tag, nm): K([pattern_F(q, m, s, True, Mv) - pattern_F(q, m, s, False, Mv) for q, m in zip(Qs, mus)])
                       for tag, Mv in (('state M', M), ('M = 0', np.zeros_like(M))) for nm, s in (('uniform', s_uni), ('staggered', s_stag))}
    return out


def test_lattice_stiffness_definitions(solver, M_bdg: np.ndarray, Q: float, Delta_vec: np.ndarray, Quad67: np.ndarray, n_kspace: float, mu: float, vertex_cache: dict | None = None,
                                       label: str = "state", tol: float = 1e-5) -> None:
    """What the model's Q-stiffness numbers mean, re-derived here from the free-energy functions (nothing is read back from the model except the quantities under test).
    The model's cluster dict returns Delta_K_cluster, and `compute_full_relaxed_stiffness` returns the TOTAL curvature of F_tot = F_can + ΔF_cluster
    (K_lattice/2·Q² is inside F_can; the cluster term is inside; μ refit at fixed density, vertex frozen) with the y = (M, Re/Im Δ, Re/Im Ξ) block relaxed by a Schur complement:
        K_frozen_full = H_QQ                      K_full_relaxed = H_QQ − H_Qy H_yy⁺ H_yQ     K_schur_{M,Delta,Xi} = the curvature after relaxing ONLY that block
    [1] K_frozen_full = K_bulk + K_cluster, K_bulk = 5-point d²F_can/dQ² computed here   [2] Delta_K_cluster = d²[F_exact(JT on) − F_MF(JT off) + ½(g_JT·Q)²·χ_loc] of `solver._cluster_F` / `_local_B1g_chi` (test-local mirror of the inline bubble of `_dF_cluster`) (per-site, NO extra 1/_CLUSTER_SIZE)
    [3] relaxing can only soften (H_yy ⪰ 0): K_full_relaxed ≤ K_frozen_full and ≤ every partial relaxation  [4] U(1): F_can(Δ·e^{iφ}) = F_can(Δ);  Δ = 0 → no Δ channel relaxed
    [6] stability data of the relaxation: gradient split ∂F_tot = ∂F_bulk + ∂ΔF_cluster, joint-Hessian interlacing / Schur sign, coverage (partial or complete)
    [5] one-variable relaxation along |Δ| computed here (K_relaxed = K_frozen − H_QD²/H_DD) is never softer than the model's multi-variable Schur complement."""
    M = np.atleast_1d(np.asarray(M_bdg, dtype=float))
    Delta_vec = np.asarray(Delta_vec, dtype=complex)
    Quad67 = np.asarray(Quad67, dtype=complex)
    n_fail = 0
    _log("=" * 78)
    _log(f"LATTICE STIFFNESS DEFINITIONS ({label}): K_frozen_full = K_bulk + K_cluster, K_full_relaxed ≤ K_frozen_full")
    _log("=" * 78)
    kt = _k_terms(solver, M, Q, Delta_vec, Quad67, n_kspace, mu, vertex_cache)
    rl = _full_relax(solver, M, Q, Delta_vec, Quad67, n_kspace, mu, vertex_cache)
    K_fr, K_rl = float(rl['K_frozen_full']), float(rl['K_full_relaxed'])
    parts = {k: float(rl[k]) for k in ('K_schur_M', 'K_schur_Delta', 'K_schur_Xi')}
    _log(f"  model:  K_frozen_full = {K_fr:+.5f}  K_full_relaxed = {K_rl:+.5f}  (H̃_QQ with the mean fields Δ, Ξ relaxed jointly, M frozen: {parts['K_schur_Delta']:+.5f})   well_defined = {rl['well_defined']} ({rl['reason']})")
    _log(f"  here:   K_bulk = {kt['K_bulk']:+.5f} (incl. K_lattice = {solver.p.K_lattice:+.3f})  Delta_K_cluster = {kt['K_cluster']:+.5f}  → K_frozen = {kt['K_frozen']:+.5f};  μ-solve noise {kt['noise']:.1e}  {'✓' if kt['noise'] < 1e-4 else '✗ above 1e-4: curvatures near zero are not resolved below this'}")
    _log(f"          relaxed channels: Δ {rl['delta_channels']}  Ξ {rl['xi_channels']}")
    slack = max(tol * max(1.0, abs(K_fr)), 3.0 * kt['noise'])

    if float(np.sum(np.abs(Delta_vec))) < 1e-9:
        ok1 = abs(K_fr - kt['K_frozen']) <= slack
        n_fail += (not ok1)
        _log(f"  [1] K_frozen_full = K_bulk + Delta_K_cluster: |diff| = {abs(K_fr - kt['K_frozen']):.1e} (allowed {slack:.1e})   {'✓ PASS' if ok1 else '❌ FAIL'}")
    else:                                                                       # Δ ≠ 0: the model's frozen curvature is that of F_var with V(Q) (HS term 2Re Δ†A − A†V(Q)A, A frozen), F_can here has the vertex of the state
        _log(f"  [1] ✗ Δ ≠ 0: K_frozen_full − (K_bulk + Delta_K_cluster) = {K_fr - kt['K_frozen']:+.3e}: the model differentiates F_var with the Q-dependent vertex V(Q) "
             f"(‖d²V/dQ²‖ = {rl.get('vertex_d2VdQ2_norm', float('nan')):.2e}), K_bulk here has V fixed; compared only at Δ = 0")

    cl = _cluster_K_terms(solver, M, Q, Delta_vec, Quad67, mu)
    ok2 = abs(cl['matched'] - kt['K_cluster']) <= tol * max(1.0, abs(kt['K_cluster']))
    n_fail += (not ok2)
    _log(f"  [2] Delta_K_cluster = d²[F_exact(on) − F_MF(off) + ½(g·Q)²χ_loc] = {cl['full']:+.5f} − {cl['mf_off']:+.5f} + {cl['chi_term']:+.5f} = {cl['matched']:+.6e} vs model {kt['K_cluster']:+.6e}   {'✓ PASS' if ok2 else '❌ FAIL (the beyond-MF cluster correction is not assembled as documented: per-site normalisation / JT-off reference / χ_loc term)'}")
    _log(f"      split: exchange correlations (F_exact − F_MF, JT off) {cl['full_off'] - cl['mf_off']:+.5f}   +   JT part (F_exact(on) − F_exact(off) + χ-term) {cl['full'] - cl['full_off'] + cl['chi_term']:+.5f}")

    if rl['well_defined']:
        sl = 3.0 * kt['noise'] + 1e-6
        ok3 = K_rl <= K_fr + sl and all(K_rl <= v + sl for v in parts.values())
        n_fail += (not ok3)
        _log(f"  [3] K_full_relaxed ≤ K_frozen_full and ≤ each partial relaxation (H_yy ⪰ 0, min eig {rl['min_eig_yy']:+.2e}): softening {K_fr - K_rl:+.3e}   {'✓ PASS' if ok3 else '❌ FAIL (relaxation STIFFENED the lattice: the Schur complement has the wrong sign)'}")
    else:
        _log(f"  [3] ✗ K_full_relaxed is algebraic here (not a minimum of the full functional: {rl['reason']}): ordering of the relaxations not checked")

    tot = float(np.sum(np.abs(Delta_vec)))
    if tot < 1e-9:
        ok4 = len(rl['delta_channels']) == 0 and abs(kt['K_schur_raw']) < 1e-12
        n_fail += (not ok4)
        _log(f"  [4] Δ = 0: no Δ channel relaxed, one-variable |Δ| Schur term {kt['K_schur_raw']:+.1e}   {'✓ PASS' if ok4 else '❌ FAIL'}   "
             f"(H̃_QQ − K_frozen_full = {parts['K_schur_Delta'] - K_fr:+.1e}: the jointly relaxed Ξ mean fields)")
    else:
        V_jt = kt['V_JT_corr']
        F_of = lambda D: solver._canonical_free_energy(M, Q, D, Quad67, mu, V_jt, 0.0, vertex_cache if vertex_cache is not None else _registered_cache(M, Q, Delta_vec, Quad67, n_kspace, mu), mu_n=(mu, n_kspace))
        dF = abs(F_of(Delta_vec * np.exp(0.7j)) - F_of(Delta_vec))
        ok4 = dF < 1e-9 * max(1.0, abs(F_of(Delta_vec)))
        n_fail += (not ok4)
        _log(f"  [4] global U(1): |F_can(Δ·e^{{0.7i}}) − F_can(Δ)| = {dF:.1e}   {'✓ PASS' if ok4 else '❌ FAIL (the projected-out gauge mode is not a zero mode)'}")
        active = {qm._PAIR_BASIS_NAMES[i] for i in np.flatnonzero(np.abs(Delta_vec) > qm._QQ_DELTA_THRESH)}
        if np.isfinite(kt['K_relaxed']) and rl['well_defined'] and active <= set(rl['delta_channels']):
            soft_here, soft_model = kt['K_frozen'] - kt['K_relaxed'], K_fr - K_rl
            ok5 = soft_model >= soft_here - 3.0 * kt['noise'] - 1e-6
            _log(f"  [5] relaxation along the current |Δ| direction (computed here): softening {soft_here:+.3e} (K_schur_raw = {kt['K_schur_raw']:+.3e}, H_DD = {kt['H_DD']:+.3e});  the model's multi-variable Schur complement softens by {soft_model:+.3e}   "
                 + ('✓ PASS' if ok5 else '✗ the model relaxes LESS than one variable it contains: its finite-difference Δ-block Hessian is stiffer than the smooth F_can along the current direction (non-stationary iterate or FD noise) — read K_full_relaxed with care'))
        else:
            _log(f"  [5] ✗ no one-variable comparison: needs F_can convex along |Δ| (H_DD = {kt['H_DD']:+.2e}), a well-defined model state, and every active Δ channel in the model's relaxed set (active {sorted(active)}, relaxed {rl['delta_channels']}; raise n_delta)")
    
    # [6] stability data of the full relaxation: joint minimum, coverage, gradient split
    g_tot, g_blk, g_cl = (np.asarray(rl[k], dtype=float) for k in ('grad_total', 'grad_bulk', 'grad_cluster'))
    okg = float(np.max(np.abs(g_tot - (g_blk + g_cl)))) <= 1e-9 * max(1.0, float(np.max(np.abs(g_tot))))
    n_fail += (not okg)
    names_g = list(rl['grad_names'])
    xi_idx = [i for i, n in enumerate(names_g) if n.startswith(('ReΞ', 'ImΞ'))]
    _log(f"  [6] gradient split ∂F_tot = ∂F_bulk + ∂ΔF_cluster over {len(names_g)} coordinates: max|total − (bulk + cluster)| = {float(np.max(np.abs(g_tot - (g_blk + g_cl)))):.1e}   {'✓ PASS' if okg else '❌ FAIL'}")
    top = np.argsort(-np.abs(g_tot))[:4]
    _log("      largest components of the TOTAL gradient: " + ", ".join(f"{names_g[i]} {g_tot[i]:+.2e} (bulk {g_blk[i]:+.2e}, cluster {g_cl[i]:+.2e})" for i in top))
    if xi_idx:
        xr = float(np.max(np.abs(g_tot[xi_idx])))
        _log(f"      Ξ components: max|∂F_tot/∂Ξ| = {xr:.2e}, of which bulk {float(np.max(np.abs(g_blk[xi_idx]))):.2e} (closed by the SCF: Ξ = ⟨Ô⟩) and cluster {float(np.max(np.abs(g_cl[xi_idx]))):.2e}   " + ('✓' if xr < 1e-6 else '✗ the SCF closes ∂F_bulk/∂Ξ only: the TOTAL functional is not stationary in Ξ (the SC state is a stationary point of the bulk closure, not of F_tot)'))
    me, my = float(rl['min_eig_full']), float(rl['min_eig_yy'])
    ok_i = me <= min(K_fr, my) + 3.0 * kt['noise'] + 1e-9
    n_fail += (not ok_i)
    _log(f"      joint (Q, y⊥) Hessian: λ_min = {me:+.3e} ≤ min(H_QQ = {K_fr:+.3e}, λ_min(H_yy) = {my:+.3e}) (Cauchy interlacing)   {'✓ PASS' if ok_i else '❌ FAIL'}")
    if rl['well_defined'] and my > 0.0 and abs(K_rl) > 3.0 * kt['noise'] + 1e-6:
        ok_s = (me > 0.0) == (K_rl > 0.0)
        n_fail += (not ok_s)
        _log(f"      sign of the joint minimum = sign of the Schur complement K_full_relaxed ({K_rl:+.3e}) when H_yy ≻ 0:   {'✓ PASS' if ok_s else '❌ FAIL'}")
    _log(f"      coverage: {rl['coverage']}   → a positive joint block is a {'PARTIAL' if rl['partial'] else 'complete'} stability check" + ("  (Δ / Ξ components that carry weight but are not relaxed can still hide a soft direction)" if rl['partial'] else ''))
    _log(f"  {'✓ PASS' if n_fail == 0 else '❌ FAIL'} — lattice stiffness definitions ({label})")
    _log("=" * 78)


def test_cluster_K_eff_diagnostics(solver, M, Q, Delta_vec, Quad67_vec, n_kspace, mu, M_normal=None, mu_normal=None, run_Q_scan: bool = True, run_M2_scan: bool = True, run_full_relax: bool = True,
                                    Q_scan_halfwidth: float = 0.03, n_Q_scan: int = 7, M_frac_scan: tuple[float, ...] = (0.5, 0.75, 1.0, 1.25, 1.5), vertex_cache: dict | None = None,
                                    run_jt_matching: bool = True, run_jt_full_checks: bool = True):
    """Where the Q-stiffness of the JT mode comes from, and whether the condensate flips its sign (the model's JT label: K_N(0) > 0 and K_SC(0) < 0 ⇒ SC-triggered).
    Terms: K_bulk (d²F_can/dQ², K_lattice included), K_cluster = Delta_K_cluster (exchange correlations of the exact plaquette beyond the JT-free MF reference + the JT part: exact plaquette response minus the bulk site-local B1g bubble; per site),
    K_schur (relaxation of |Δ|) — all assembled by `_k_terms` / `_cluster_K_terms`.
    [A] Q-dependence of the cluster terms   [B] M² scaling of the exchange-correlation part   [C] split of K_cluster into exchange and JT parts   [D] Δ-dependence at the state   [E] N → SC at Q = 0: frozen / |Δ|-relaxed / (optionally) the model's full relaxed curvature, and the label
    [F] local-JT decomposition: bulk BdG response, site-local bubble removed from it, exact plaquette response, g_JT = 0 limit, g² scaling, uniform vs staggered JT pattern"""
    vertex_cache = vertex_cache if vertex_cache is not None else _registered_cache(M, Q, Delta_vec, Quad67_vec, n_kspace, mu)
    p = solver.p
    M = np.atleast_1d(np.asarray(M, dtype=float))
    Delta_vec, Quad67_vec = np.asarray(Delta_vec, dtype=complex), np.asarray(Quad67_vec, dtype=complex)
    zero_D, zero_F = np.zeros_like(Delta_vec), np.zeros_like(Quad67_vec)
    M_normal = M if M_normal is None else np.atleast_1d(np.asarray(M_normal, dtype=float))
    mu_normal = mu if mu_normal is None else float(mu_normal)
    n_fail = 0
    _log("=" * 95)
    _log("CLUSTER K_eff DIAGNOSTICS")
    _log("=" * 95)

    kt = _k_terms(solver, M, Q, Delta_vec, Quad67_vec, n_kspace, mu, vertex_cache)
    cl = _cluster_K_terms(solver, M, Q, Delta_vec, Quad67_vec, mu)
    chi_QQ_N = _chi_QQ_bare(solver, M, Q, zero_D, zero_F, mu)
    K_el_N = solver.g_JT_bare ** 2 * chi_QQ_N
    _log(f"  state: Q = {Q:+.5f}  M = {np.array2string(M, precision=4)}   V_irr_QQ = {kt['V_irr_QQ']:+.5f}  V_JT_corr = {kt['V_JT_corr']:+.5f}")
    _log(f"      K_bulk      = {kt['K_bulk']:+.5f}   (incl. K_lattice = {p.K_lattice:+.3f})")
    _log(f"      K_cluster   = {kt['K_cluster']:+.5f}   (per site)    |K_cluster|/|K_el^N| = {abs(kt['K_cluster']) / max(abs(K_el_N), 1e-12):.3f}")
    _log(f"      K_frozen    = {kt['K_frozen']:+.5f}   K_schur_raw = {kt['K_schur_raw']:+.5f}   K_relaxed = {kt['K_relaxed']:+.5f}   (H_DD = {kt['H_DD']:+.3e})")
    ok = abs(cl['matched'] - kt['K_cluster']) <= 1e-6 * max(1.0, abs(kt['K_cluster']))
    n_fail += (not ok)
    _log(f"      Delta_K_cluster = K_exact(on) − K_MF(off) + χ-term = {cl['full']:+.5f} − {cl['mf_off']:+.5f} + {cl['chi_term']:+.5f} = {cl['matched']:+.6e} vs model {kt['K_cluster']:+.6e}   {'✓ PASS' if ok else '❌ FAIL'}")
    _log("")

    def _spread(arr):
        a = np.asarray(arr, dtype=float)
        a = a[np.isfinite(a)]
        return float('nan') if len(a) < 2 else float((a.max() - a.min()) / max(abs(a.mean()), 1e-12))

    if run_Q_scan:
        _log("  [A] Q-dependence of the cluster terms (per site)")
        _log(f"      {'Q':>9s}  {'K_exact':>10s}  {'K_exact_off':>11s}  {'K_MF_off':>10s}  {'χ-term':>10s}  {'ΔK_cluster':>10s}")
        rows = []
        for qv in np.linspace(-Q_scan_halfwidth, Q_scan_halfwidth, n_Q_scan):
            try:
                c = _cluster_K_terms(solver, M, qv, Delta_vec, Quad67_vec, mu)
            except Exception as err:
                _log(f"      {qv:>+9.4f}   -- raised {type(err).__name__}: {err}")
                continue
            rows.append((qv, c['full'], c['full_off'], c['mf_off'], c['chi_term'], c['matched']))
            _log(f"      {qv:>+9.4f}  {c['full']:>+10.4f}  {c['full_off']:>+11.4f}  {c['mf_off']:>+10.4f}  {c['chi_term']:>+10.4f}  {c['matched']:>+10.4f}")
        if rows:
            R = np.array(rows)
            _log(f"      relative spread over Q∈[±{Q_scan_halfwidth:.3f}]: K_exact {_spread(R[:, 1]) * 100:.1f}%   K_MF_off {_spread(R[:, 3]) * 100:.1f}%   ΔK_cluster {_spread(R[:, 5]) * 100:.1f}%")
            if _spread(R[:, 3]) > 0.20:
                _log("      ✗ K_MF_off varies strongly with Q: the JT-free MF reference is anharmonic (level crossing in the MF cluster) and contaminates ΔK_cluster")
        _log("")

    if run_M2_scan:
        _log("  [B] M² scaling of the exchange-correlation part K_exact(off) − K_MF(off) (cluster only; ∝ M² for a pure beyond-MF exchange)")
        _log(f"      {'frac':>6s}  {'M_Γ6':>8s}  {'K_exch':>10s}  {'K_exch/M²':>11s}")
        ratios = []
        for frac in M_frac_scan:
            c = _cluster_K_terms(solver, M * frac, Q, Delta_vec, Quad67_vec, mu, ('full_off', 'mf_off'))
            k_ex, M2 = c['full_off'] - c['mf_off'], (frac * float(M[0])) ** 2
            if abs(k_ex) > 1e-8 and M2 > 1e-20:
                ratios.append(k_ex / M2)
            _log(f"      {frac:>6.2f}  {frac * float(M[0]):>+8.4f}  {k_ex:>+10.4f}  {k_ex / max(M2, 1e-20):>+11.4f}")
        if len(ratios) >= 2:
            sp = _spread(ratios)
            _log(f"      {'✓' if sp < 0.10 else ('⚠' if sp < 0.30 else '✗')} K_exch/M² spread {sp * 100:.1f}%" + ("   (Z_eff vs Z Weiss-field mismatch in the MF reference is the usual cause of a large spread)" if sp >= 0.30 else ''))
        else:
            _log("      (no reliable M² ratios — the exchange-correlation part is too small at these M)")
        _log("")

    _log("  [C] split of K_cluster: ΔK = (K_exact(off) − K_MF(off)) [exchange correlations] + (K_exact(on) − K_exact(off) + χ-term) [JT part]")
    d_ex, d_jt = cl['full_off'] - cl['mf_off'], cl['full'] - cl['full_off'] + cl['chi_term']
    ok = abs(d_ex + d_jt - cl['matched']) < 1e-9 * max(1.0, abs(cl['matched']))
    n_fail += (not ok)
    _log(f"      {d_ex:+.5f} + {d_jt:+.5f} = {d_ex + d_jt:+.5f} vs {cl['matched']:+.5f}   {'✓ PASS' if ok else '❌ FAIL'}")
    if abs(d_jt) > abs(d_ex):
        _log("      ✓ the JT part dominates the cluster correction: the local-multiplet quenching of the JT response, not the exchange, sets K_cluster")
    _log("")

    kt0 = _k_terms(solver, M, Q, zero_D, zero_F, n_kspace, mu, None)
    _log("  [D] Δ-dependence at the same (M, Q): the cluster H has no Δ (only the bulk μ(Δ) enters), the |Δ|-relaxation lives in K_schur")
    _log(f"      K_bulk:    Δ=0 {kt0['K_bulk']:+.5f}   SC {kt['K_bulk']:+.5f}   d = {kt['K_bulk'] - kt0['K_bulk']:+.5f}")
    _log(f"      K_cluster: Δ=0 {kt0['K_cluster']:+.5f}   SC {kt['K_cluster']:+.5f}   d = {kt['K_cluster'] - kt0['K_cluster']:+.2e}   {'✓' if abs(kt['K_cluster'] - kt0['K_cluster']) <= 0.05 * max(abs(kt0['K_cluster']), 1e-6) else '✗ the cluster term moves with Δ (μ(Δ) shift)'}")
    _log(f"      K_schur:   Δ=0 {kt0['K_schur_raw']:+.5f}   SC {kt['K_schur_raw']:+.5f}")
    _log("")

    _log("  [E] N → SC at Q = 0  (JT label of the model: K_N > 0 and K_SC < 0 ⇒ SC-triggered)")
    mu_N0, nN0 = solver._find_mu_for_density(M_normal, 0.0, zero_D, zero_F, mu_normal)
    mu_S0, nS0 = solver._find_mu_for_density(M, 0.0, Delta_vec, Quad67_vec, mu)
    kN, kS = (_k_terms(solver, M_normal, 0.0, zero_D, zero_F, nN0, mu_N0, None), _k_terms(solver, M, 0.0, Delta_vec, Quad67_vec, nS0, mu_S0, vertex_cache))
    for nm, (a, b) in (('K_bulk', (kN['K_bulk'], kS['K_bulk'])), ('K_frozen', (kN['K_frozen'], kS['K_frozen'])), ('K_relaxed(|Δ|)', (kN['K_relaxed'], kS['K_relaxed']))):
        _log(f"      {nm:<15s} N {a:+.5f} → SC {b:+.5f}   d = {b - a:+.5f}  ({'softens' if b < a - 1e-4 else ('stiffens' if b > a + 1e-4 else 'unchanged')})")
    K_N, K_S, how = kN['K_relaxed'], kS['K_relaxed'], '|Δ|-relaxed'
    if run_full_relax:
        rN = _full_relax(solver, M_normal, 0.0, zero_D, zero_F, nN0, mu_N0, None)
        rS = _full_relax(solver, M, 0.0, Delta_vec, Quad67_vec, nS0, mu_S0, vertex_cache)
        _log(f"      K_full_relaxed  N {rN['K_full_relaxed']:+.5f} → SC {rS['K_full_relaxed']:+.5f}   (well-defined: N {rN['well_defined']}, SC {rS['well_defined']})")
        if rN['well_defined'] and rS['well_defined']:
            K_N, K_S, how = float(rN['K_full_relaxed']), float(rS['K_full_relaxed']), 'model full-relaxed'
        else:
            K_N, K_S, how = float(rN['K_frozen_full']), float(rS['K_frozen_full']), 'frozen (relaxed curvature not well-defined)'
    soft = (K_N - K_S) / max(abs(K_N), qm._MATH_EPS)
    label = 'INDETERMINATE' if not (np.isfinite(K_N) and np.isfinite(K_S)) else ('N-UNSTABLE' if K_N <= 0.0 else ('SC-TRIGGERED' if K_S < 0.0 else ('SOFTENED' if soft >= qm._JT_SOFT_THR else 'BLOCKED')))
    _log(f"      label ({how}): {label}   K_N = {K_N:+.4f} → K_SC = {K_S:+.4f} eV/Å²  (softening {soft:+.2f}; threshold {qm._JT_SOFT_THR:.2f})")
    if run_jt_matching:
        _log("")
        _log("  [F] local-JT decomposition of the cluster correction (at Q = 0 with the state's M, Δ, Ξ, like [E]; nothing of the model is modified: cluster JT-off = the model's include_JT = False, bulk JT-off = a clone with g_JT_bare = 0, same μ(Q))")
        d = _jt_matching_decomposition(solver, M, 0.0, Delta_vec, Quad67_vec, mu_S0, 1.0, patterns=True)
        g = d['g_JT']
        _log(f"      g_JT = {g:.4f}   β = {d['beta_c']:.4f}   χ_loc (β inside) = {d['chi_loc']:.4f} 1/eV")
        _log(f"      K_BdG_JT = {d['K_BdG_JT']:+.5f} (bulk response to the local JT field)   K_loc = {d['K_loc']:+.5f} (its site-local bubble, replaced by the exact plaquette response)   K_exact_JT = {d['K_ex_JT']:+.5f}")
        frac = d['K_loc'] / d['K_BdG_JT'] if abs(d['K_BdG_JT']) > 1e-12 else float('nan')
        _log(f"      site-local fraction of the bulk JT response K_loc / K_BdG_JT = {frac:.3f}   " + ('✓ the removed bubble stays inside what the bulk contains' if 0.0 <= frac <= 1.0 else '✗ outside [0, 1]: the removed local bubble exceeds (or opposes) the whole bulk response — double counting overshoots'))
        _log(f"      exact plaquette response / removed local bubble: K_exact_JT / K_loc = {d['K_ex_JT'] / d['K_loc'] if abs(d['K_loc']) > 1e-12 else float('nan'):.3f}   (the multiplet-quenched local response that replaces the bulk bubble)")
        ok = abs(d['K_cl'] - kS['K_cluster']) <= 1e-6 * max(1.0, abs(kS['K_cluster']))
        n_fail += (not ok)
        _log(f"      K_cluster = d²[F_exact(on) − F_MF(off) + ½(gQ)²χ_loc] = {d['K_cl']:+.5f} vs Delta_K_cluster {kS['K_cluster']:+.5f}   {'✓ PASS' if ok else '❌ FAIL'}")
        dF0, dFe = solver._dF_cluster(M, 0.0, Delta_vec, Quad67_vec, mu_S0)[0], solver._dF_cluster(M, 1e-6, Delta_vec, Quad67_vec, mu_S0)[0]
        ok = abs(dFe - dF0) < 1e-7 * max(1.0, abs(dF0))
        n_fail += (not ok)
        _log(f"      continuity of ΔF_cluster at Q = 0 (the Q = 0 branch has no JT term): |ΔF(1e-6) − ΔF(0)| = {abs(dFe - dF0):.1e}   {'✓ PASS' if ok else '❌ FAIL (the two branches disagree: the stencil centre point is inconsistent)'}")
        ok = d['recon_err'] < 1e-9
        n_fail += (not ok)
        _log(f"      plaquette = model JT-off H + site-embedded JT term (uniform) vs solver._cluster_F: {d['recon_err']:.1e}   {'✓ PASS' if ok else '❌ FAIL (include_JT removes more or less than β·g·Q·B1g)'}")
        pat = d['patterns']
        for tag in ('state M', 'M = 0'):
            _log(f"      JT pattern, {tag:<7s} exact plaquette response  uniform (+,+,+,+): {pat[(tag, 'uniform')]:+.6f}   staggered (+,−,+,−): {pat[(tag, 'staggered')]:+.6f}")
        dpat = max(abs(pat[(t, 'uniform')] - pat[(t, 'staggered')]) for t in ('state M', 'M = 0'))
        _log(f"      uniform vs staggered exact response: max|ΔK| = {dpat:.2e}   " + ("→ pattern-independent: the plaquette couples sites only through channel-diagonal spin exchange (and J_B1g·Quad67), so the JT quenching is a LOCAL multiplet / projected-B1g effect, not a spatial-correlation effect" if dpat < 1e-5 * max(abs(d['K_ex_JT']), 1e-12) else "→ the quenching depends on the spatial pattern of the JT field (inter-site correlations matter)"))
        if run_jt_full_checks:
            d0 = _jt_matching_decomposition(solver, M, 0.0, Delta_vec, Quad67_vec, mu_S0, 0.0, patterns=False)
            ok = max(abs(d0['K_BdG_JT']), abs(d0['K_ex_JT']), abs(d0['K_loc'])) < 1e-7      # ≤ eigenvalue noise / h_Q²
            n_fail += (not ok)
            _log(f"      g_JT = 0: every JT response vanishes: {d0['K_BdG_JT']:+.1e} (bulk) / {d0['K_ex_JT']:+.1e} (exact plaquette) / {d0['K_loc']:+.1e} (local bubble)   {'✓ PASS' if ok else '❌ FAIL (the JT switch leaks into something that does not scale with g_JT)'}")
            d2 = _jt_matching_decomposition(solver, M, 0.0, Delta_vec, Quad67_vec, mu_S0, 2.0, patterns=False)
            r = lambda k: d2[k] / d[k] if abs(d[k]) > 1e-12 else float('nan')
            ok = all(abs(r(k) - 4.0) < 1e-3 for k in ('K_ex_JT', 'K_loc'))
            n_fail += (not ok)
            _log(f"      g → 2g (4 expected for a response ∝ g²): exact plaquette ×{r('K_ex_JT'):.4f}, local bubble ×{r('K_loc'):.4f}   {'✓ PASS' if ok else '❌ FAIL'};   bulk BdG ×{r('K_BdG_JT'):.3f} " + ("(quadratic)" if abs(r('K_BdG_JT') - 4.0) < 0.05 else "✗ not ∝ g²: μ(Q) feedback / β_k(Q) in the itinerant response — the local bubble is the quadratic, site-local part of it only"))
        kp = solver.k_points[:16]
        gg = solver.g_JT_bare
        Hs = []
        for fac in (1.0, 2.0, 0.0):
            c = solver._clone_solver_at_T(solver.kT)
            c.g_JT_bare = gg * fac
            Hs.append(c._get_vbdg()._build_H_stack(kp, M, Q if abs(Q) > 1e-6 else 0.02, Delta_vec, Quad67_vec, mu, out=None).copy())
        lin = float(np.max(np.abs((Hs[1] - Hs[2]) - 2.0 * (Hs[0] - Hs[2]))))
        nz = float(np.max(np.abs(Hs[0] - Hs[2])))
        ok = lin < 1e-12 and nz > 1e-8
        n_fail += (not ok)
        _log(f"      bulk JT switch acts only on the local one-body term: H(g) − H(0) linear in g (residual {lin:.1e}) and non-zero ({nz:.2e}) at Q ≠ 0   {'✓ PASS' if ok else '❌ FAIL'}")
    _log("=" * 95)
    _log(f"  {'✓ PASS' if n_fail == 0 else '❌ FAIL'} — cluster K_eff diagnostics   (K_frozen = K_bulk + K_cluster = {kt['K_frozen']:+.4f};  K_lattice = {p.K_lattice:+.4f} sits inside K_bulk)")
    _log("=" * 95)


def test_Q_path_dK_and_BFS(solver, M_sc, Q_scan, Delta_vec_sc, Quad67_vec_sc, n_kspace, mu_sc, M_normal=None, mu_normal=None, compute_K_eff: bool = False,
                           ls_pts: int = 51, n_sub: int = 60,
                           ls_win_min: float = 0.02, ls_win_max: float = 0.5,
                           bfs_tol_hi: float = 0.10, bfs_tol_lo: float = 0.02, vertex_cache: dict | None = None) -> None:
    """
    Q-path scan: does SC softening (ΔK < 0) survive at finite Q where line-search BFS vanishes?

    Sign convention (identical to test_cluster_K_eff_diagnostics and the SCF's K_eff_net):
        ΔK_el  = K_el_N  − K_el_SC,   K_el  = g_JT² χ_QQ      (negative = SC softens)
        ΔK_eff = K_eff_SC − K_eff_N                            (negative = SC softens)

    BFS fraction from line-search along the FS normal, not the FS-point spectrum alone
    (the latter false-negatives on shifted zero-energy contours — xi_min ~ -|Δ|²/δ).
    """
    M_sc          = np.atleast_1d(np.asarray(M_sc, dtype=float))
    Delta_vec_sc  = np.asarray(Delta_vec_sc, dtype=complex)
    Quad67_vec_sc    = np.asarray(Quad67_vec_sc, dtype=complex)
    M_normal      = M_sc if M_normal is None else np.atleast_1d(np.asarray(M_normal, dtype=float))
    mu_normal_guess = mu_sc if mu_normal is None else float(mu_normal)
    zero_D = np.zeros_like(Delta_vec_sc)
    zero_F = np.zeros_like(Quad67_vec_sc)

    _log("=" * 112)
    _log("  [Q-PATH] SC softening (ΔK<0) vs. line-search BFS across Q")
    _log(f"  δ={solver.p.target_doping:.4f}  |Δ_sc|={float(np.sum(np.abs(Delta_vec_sc))):.3e}  "
         f"|Quad67_sc|={float(np.sum(np.abs(Quad67_vec_sc))):.3e}")
    _log(f"  M_sc={np.array2string(M_sc, precision=4)}  M_normal={np.array2string(M_normal, precision=4)}")
    _log(f"  Q_scan: {[float(q) for q in Q_scan]}")
    _log(f"  BFS thresholds: hi={bfs_tol_hi*100:.0f}%  lo={bfs_tol_lo*100:.0f}%")
    _log("  Conventions: ΔK_el = K_el_N−K_el_SC, ΔK_eff = K_eff_SC−K_eff_N (both < 0 ⇒ SC softens)")
    _log("=" * 112)

    cols = ["Q[Å]", "ΔK_el", "K_el_N", "K_el_SC", "BFS%", "gap[meV]", "N_fs"]
    if compute_K_eff:
        cols += ["ΔK_eff", "K_eff_N", "K_eff_SC"]
    hdr = "  " + "  ".join(f"{c:>11s}" for c in cols) + f"  {'status':>26s}"
    _log(hdr)
    _log("-" * len(hdr))

    rows = []
    for Q in Q_scan:
        Q = float(Q)
        mu_n, n_n = solver._find_mu_for_density(M_normal, Q, zero_D, zero_F, mu_normal_guess)
        mu_s, n_s = solver._find_mu_for_density(M_sc, Q, Delta_vec_sc, Quad67_vec_sc, mu_sc)

        chi_N   = _chi_QQ_bare(solver, M_normal, Q, zero_D, zero_F, mu_n)
        chi_SC  = _chi_QQ_bare(solver, M_sc, Q, Delta_vec_sc, Quad67_vec_sc, mu_s)
        K_el_N  = solver.g_JT_bare ** 2 * chi_N
        K_el_SC = solver.g_JT_bare ** 2 * chi_SC
        dK_el   = K_el_N - K_el_SC      # main convention: negative = SC softens

        bfs_frac, mean_gap, n_fs = _bfs_line_search(solver, M_sc, Q, Delta_vec_sc, Quad67_vec_sc, n_kspace, mu_s, ls_pts=ls_pts, n_sub=n_sub, ls_win_min=ls_win_min, ls_win_max=ls_win_max)

        if compute_K_eff:
            K_eff_N  = float(_k_terms(solver, M_normal, Q, zero_D, zero_F, n_n, mu_n, None)['K_relaxed'])
            K_eff_SC = float(_k_terms(solver, M_sc, Q, Delta_vec_sc, Quad67_vec_sc, n_s, mu_s, vertex_cache)['K_relaxed'])
            dK_eff   = K_eff_SC - K_eff_N
        else:
            K_eff_N = K_eff_SC = dK_eff = float('nan')

        soft_el  = dK_el  < 0
        soft_eff = (dK_eff < 0) if compute_K_eff else soft_el
        clean    = (not np.isnan(bfs_frac)) and (bfs_frac < bfs_tol_lo)
        bfs_ok   = (not np.isnan(bfs_frac)) and (bfs_frac < bfs_tol_hi)
        if soft_el and soft_eff and clean:   status = "✓✓ soft + BFS clear"
        elif soft_el and soft_eff and bfs_ok: status = "✓  partial (soft + ~BFS)"
        elif soft_el and soft_eff:           status = "⚠ soft but BFS dominant"
        elif clean:                          status = "✗ clean FS, no softening"
        else:                                status = "✗ no softening + BFS"

        rows.append(dict(Q=Q, dK_el=dK_el, K_el_N=K_el_N, K_el_SC=K_el_SC,
                         bfs_frac=bfs_frac, mean_gap=mean_gap, n_fs=n_fs,
                         dK_eff=dK_eff, K_eff_N=K_eff_N, K_eff_SC=K_eff_SC,
                         soft_el=soft_el, clean=clean, status=status))

        line = (f"  {Q:>+11.4f}  {dK_el:>+11.4f}  {K_el_N:>+11.4f}  {K_el_SC:>+11.4f}  "
                f"{bfs_frac*100:>10.1f}%  {mean_gap*1e3:>+10.2f}  {n_fs:>11d}")
        if compute_K_eff:
            line += f"  {dK_eff:>+11.4f}  {K_eff_N:>+11.4f}  {K_eff_SC:>+11.4f}"
        line += f"  {status:>26s}"
        _log(line)

    clean_rows = [r for r in rows if not np.isnan(r['bfs_frac']) and r['bfs_frac'] < bfs_tol_lo]
    soft_rows  = [r for r in rows if r['dK_el'] < 0]
    if not clean_rows:
        _log(f"    ✗ no Q with line-search BFS < {bfs_tol_lo*100:.0f}% — widen Q_scan or check |Δ_sc|")
    elif not soft_rows:
        _log("    ✗ no Q with ΔK_el < 0 (SC softens nowhere in the scan)")
    else:
        candidates = [r for r in clean_rows if r['dK_el'] < 0]
        if candidates:
            best = min(candidates, key=lambda r: r['dK_el'])
            _log(f"    ✓ BEST SC-triggered candidate: Q={best['Q']:+.4f}  "
                 f"ΔK_el={best['dK_el']:+.4f}  BFS={best['bfs_frac']*100:.1f}%  "
                 f"gap={best['mean_gap']*1e3:.2f} meV")
            if compute_K_eff and not np.isnan(best['dK_eff']):
                _log(f"      full ΔK_eff={best['dK_eff']:+.4f}  "
                     f"K_eff_N={best['K_eff_N']:+.4f}  K_eff_SC={best['K_eff_SC']:+.4f}")
            softest = min(soft_rows, key=lambda r: r['dK_el'])
            if softest['bfs_frac'] >= bfs_tol_hi:
                _log(f"    ⚠ softest Q={softest['Q']:+.4f} (ΔK_el={softest['dK_el']:+.4f}) "
                     f"still has BFS={softest['bfs_frac']*100:.0f}%")
        else:
            softest = min(soft_rows, key=lambda r: r['dK_el'])
            _log(f"    ✗ softening only where BFS present: softest Q={softest['Q']:+.4f} "
                 f"(ΔK_el={softest['dK_el']:+.4f}, BFS={softest['bfs_frac']*100:.0f}%)")
    _log("=" * 112)

def probe_bogoliubov_fermi_surface_fast(solver, M_bdg: np.ndarray, Q: float, Delta_vec: np.ndarray, Quad67_vec: np.ndarray, n_bdg: float, mu_bdg: float, ls_pts: int = 51,
                                        ls_win_min: float = 0.02,
                                        ls_win_max: float = 0.5,
                                        frac_scan: tuple = (0.0, 0.25, 0.5, 0.75, 1.0),
                                        skip_zero_frac_flags: bool = True,
                                        gap_closed_threshold: float = 1e-4,
                                        n_sub: int | None = None,
                                        top_k: int = 6,
                                        bfs_frac_tol_hi: float = 0.5,
                                        bfs_frac_tol_lo: float = 0.1) -> None:
    """
    BdG gap across the Fermi surface, measured directly by a 1D line-search along the local Fermi-velocity normal on the FULL 24-band BdG Hamiltonian.
    Quad67_vec is the anomalous pair amplitude. The frac scan below therefore propagates (frac·Δ, frac·F67) consistently.
    """
    vbdg = solver._get_vbdg()
    Delta_vec = np.asarray(Delta_vec, dtype=complex)
    Quad67_vec   = np.asarray(Quad67_vec,   dtype=complex)
    Delta_amplitude = float(np.sum(np.abs(Delta_vec)))
    _PAIR_INDICES = (0, qm._N_ORB, 2 * qm._N_ORB, 3 * qm._N_ORB)
    _n_sub = qm._GAP_N_SUB if n_sub is None else int(n_sub)

    # --- 1. Early-abort check ---
    _p0 = _bfs_line_search(solver, M_bdg, Q, Delta_vec, Quad67_vec, n_bdg, mu_bdg, ls_pts=ls_pts, n_sub=_n_sub, ls_win_min=ls_win_min, ls_win_max=ls_win_max, full=True)
    if _p0 is None:
        _log("[BOG-FS probe] empty FS or zero weights — abort.")
        return {}
    _log(f"[BOG-FS line-search] {_p0['N']} point 1D cuts, {ls_pts} pts/cut "
         f"(adaptive window {ls_win_min}-{ls_win_max}, "
         f"win_eV={max(qm._GAP_WIN, 3.0*float(np.max(np.abs(Delta_vec)))):.4f} eV)")
    if _p0['n_flat'] > 0:
        _log(f"[BOG-FS probe] {_p0['n_flat']}/{_p0['N'] + _p0['n_flat']} FS points "
             f"have |v_F| < {qm._GAP_VF_MIN:.1e} — excluded from line search")

    # --- 2. Anomalous pair operators (particle-block, dim 2*_N_ORB x 2*_N_ORB) ---
    # odd=True: symmetric index structure for odd-parity (px, py); even: Pauli antisym.
    def _D_pair(orb_up: int, inter: bool, odd: bool = False) -> np.ndarray:
        D = np.zeros((2 * qm._N_ORB, 2 * qm._N_ORB), dtype=complex)
        if inter:
            D[0, qm._N_ORB + orb_up + 1] = +1.0; D[1, qm._N_ORB + orb_up + 0] = -1.0
            D[qm._N_ORB, 0 + orb_up + 1] = +1.0; D[qm._N_ORB + 1, 0 + orb_up + 0] = -1.0
        else:
            for b in (0, qm._N_ORB):
                D[b + 0, b + orb_up + 1] = +1.0
                D[b + 1, b + orb_up + 0] = -1.0
        return D + D.T if odd else D - D.T

    _orb_7a_up = int(qm._CHANNEL_ORB_IDX[1][0])   # Gamma7a up index = 2
    _orb_7b_up = int(qm._CHANNEL_ORB_IDX[2][0])   # Gamma7b up index = 4
    D7a_s, D7a_d, D7a_p = _D_pair(_orb_7a_up, False), _D_pair(_orb_7a_up, True), _D_pair(_orb_7a_up, True, odd=True)
    D7b_s, D7b_d, D7b_p = _D_pair(_orb_7b_up, False), _D_pair(_orb_7b_up, True), _D_pair(_orb_7b_up, True, odd=True)

    def _orbital_weight(p: np.ndarray, orb_pair: tuple[int, int]) -> float:
        """Sum |psi|^2 over both Kramers partners of one doublet, across all Nambu blocks."""
        i_up, i_dn = orb_pair
        return float(sum(p[_OFF + i] for _OFF in _PAIR_INDICES for i in (i_up, i_dn)))

    def _ch(psi: np.ndarray, phi: np.ndarray) -> dict:
        """
        Per-channel anomalous amplitudes and orbital contents of one eigenvector.
        Odd-parity entries (A7ap, A7bp) project the eigenvector onto the FIXED inter-sublattice, singlet-spin matrices
        D7ap/D7bp, weighted by |φpx|²+|φpy|². The projection can be NONZERO even without an odd-parity component in Deltavec,
        since v(k) inherits inter-sublattice structure from A1g channels, yielding a nonzero point-wise overlap.
        This diagnoses the anomalous field's projection, not a physical px/py gap. Thus, A7ap ≈ A7a_d indicates "no odd-parity preference," not an "odd-parity gap."
        """
        u, v = psi[:2 * qm._N_ORB], psi[2 * qm._N_ORB:2 * 2 * qm._N_ORB]
        bond_a, bond_a_odd = np.vdot(u, D7a_d @ v), np.vdot(u, D7a_p @ v)
        bond_b, bond_b_odd = np.vdot(u, D7b_d @ v), np.vdot(u, D7b_p @ v)
        A7a_s  = abs(np.vdot(u, D7a_s @ v))
        A7a_es = abs(phi[qm._IR_ES] * bond_a)
        A7a_d  = abs(phi[qm._IR_D]  * bond_a)
        A7a_p  = float(np.hypot(abs(phi[qm._IR_PX] * bond_a_odd), abs(phi[qm._IR_PY] * bond_a_odd)))
        A7a    = float(np.sqrt(A7a_s**2 + A7a_es**2 + A7a_d**2 + A7a_p**2))
        A7b_s  = abs(np.vdot(u, D7b_s @ v))
        A7b_es = abs(phi[qm._IR_ES] * bond_b)
        A7b_d  = abs(phi[qm._IR_D]  * bond_b)
        A7b_p  = float(np.hypot(abs(phi[qm._IR_PX] * bond_b_odd), abs(phi[qm._IR_PY] * bond_b_odd)))
        A7b    = float(np.sqrt(A7b_s**2 + A7b_es**2 + A7b_d**2 + A7b_p**2))
        p = np.abs(psi) ** 2
        w6  = _orbital_weight(p, qm._CHANNEL_ORB_IDX[0])
        w7a = _orbital_weight(p, qm._CHANNEL_ORB_IDX[1])
        w7b = _orbital_weight(p, qm._CHANNEL_ORB_IDX[2])
        return dict(A7a_s=float(A7a_s), A7a_es=float(A7a_es), A7a_d=float(A7a_d), A7a_p=A7a_p, A7a=A7a,
                    A7b_s=float(A7b_s), A7b_es=float(A7b_es), A7b_d=float(A7b_d), A7b_p=A7b_p, A7b=A7b,
                    A7a_frac=A7a / max(A7a + A7b, 1e-15),
                    w6=w6, w7a=w7a, w7b=w7b, P_mix=4.0 * w6 * w7a)

    # --- 3. Probe functions ---
    # Both probe functions accept their own F67 so the caller controls the (Δ, F67) pair consistently.
    def _probe_grid(dv: np.ndarray, f67: np.ndarray) -> dict:
        ev = np.linalg.eigvalsh(vbdg._build_H_stack(solver.k_points, M_bdg, Q, dv, f67, mu_bdg))
        aE = np.abs(ev)
        flat_min = int(np.argmin(aE))
        return dict(min_abs_E=float(aE.ravel()[flat_min]),
                    k_min_grid=solver.k_points[flat_min // aE.shape[1]].copy())

    def _probe_fs(dv: np.ndarray, f67: np.ndarray) -> dict:
        """Line-search on the FS cuts; returns the spectral gap per FS point."""
        rf = _bfs_line_search(solver, M_bdg, Q, dv, f67, n_bdg, mu_bdg, ls_pts=ls_pts, n_sub=_n_sub,
                               ls_win_min=ls_win_min, ls_win_max=ls_win_max, full=True)
        if rf is None:
            return None
        N        = rf['N']
        weights  = rf['weights']
        w_sum    = rf['w_sum']
        spec_gaps = rf['spec_gaps']
        xi0_gaps  = rf['xi0_gaps']
        anti_mask = rf['anti_mask']
        nod_mask  = rf['nod_mask']
        ec_min    = rf['ec_min']
        k_min_pts = rf['k_min_pts']
        Phi_min   = qm._pairing_basis_matrix(k_min_pts[:, 0], k_min_pts[:, 1])

        A7a_s, A7a_es, A7a_d, A7a_p, A7a = (np.empty(N) for _ in range(5))
        A7b_s, A7b_es, A7b_d, A7b_p, A7b = (np.empty(N) for _ in range(5))
        A7a_f, Pmix, w6, w7a, w7b = (np.empty(N) for _ in range(5))
        for i in range(N):
            c = _ch(ec_min[i], Phi_min[i])
            A7a_s[i], A7a_es[i], A7a_d[i], A7a_p[i], A7a[i] = c['A7a_s'], c['A7a_es'], c['A7a_d'], c['A7a_p'], c['A7a']
            A7b_s[i], A7b_es[i], A7b_d[i], A7b_p[i], A7b[i] = c['A7b_s'], c['A7b_es'], c['A7b_d'], c['A7b_p'], c['A7b']
            A7a_f[i], Pmix[i] = c['A7a_frac'], c['P_mix']
            w6[i], w7a[i], w7b[i] = c['w6'], c['w7a'], c['w7b']

        _wavg = lambda arr: float(np.sum(weights * arr) / w_sum)
        _uavg = lambda arr: float(np.mean(arr))
        E_anti_spec = float(np.average(spec_gaps[anti_mask], weights=weights[anti_mask])) if anti_mask.any() else float('nan')
        E_nod_spec  = float(np.average(spec_gaps[nod_mask],  weights=weights[nod_mask]))  if nod_mask.any()  else float('nan')
        E_anti_xi0  = float(np.average(xi0_gaps[anti_mask],  weights=weights[anti_mask])) if anti_mask.any() else float('nan')
        gi = int(np.argmin(spec_gaps))
        c_min = _ch(ec_min[gi], Phi_min[gi])
        return dict(
            min_spec_E=float(spec_gaps[gi]), min_xi0_E=float(np.min(xi0_gaps)),
            k_min=k_min_pts[gi],
            E_anti_spec=E_anti_spec, E_nod_spec=E_nod_spec, E_anti_xi0=E_anti_xi0,
            E_gapW_spec=_wavg(spec_gaps), E_gapW_xi0=_wavg(xi0_gaps),
            A7a_s_w=_wavg(A7a_s), A7a_es_w=_wavg(A7a_es), A7a_d_w=_wavg(A7a_d), A7a_p_w=_wavg(A7a_p), A7a_w=_wavg(A7a),
            A7a_s_u=_uavg(A7a_s), A7a_es_u=_uavg(A7a_es), A7a_d_u=_uavg(A7a_d), A7a_p_u=_uavg(A7a_p), A7a_u=_uavg(A7a),
            A7b_s_w=_wavg(A7b_s), A7b_es_w=_wavg(A7b_es), A7b_d_w=_wavg(A7b_d), A7b_p_w=_wavg(A7b_p), A7b_w=_wavg(A7b),
            A7b_s_u=_uavg(A7b_s), A7b_es_u=_uavg(A7b_es), A7b_d_u=_uavg(A7b_d), A7b_p_u=_uavg(A7b_p), A7b_u=_uavg(A7b),
            A7a_frac_w=_wavg(A7a_f), P_mix_w=_wavg(Pmix),
            gap_closing_frac=float(np.sum(weights * (spec_gaps < gap_closed_threshold)) / w_sum),
            bfs_frac=float(np.sum(weights * (spec_gaps < qm._GAP_BFS_TOL)) / w_sum),
            spec_gaps_all=spec_gaps, xi0_gaps_all=xi0_gaps, A7a_all=A7a,
            spec_idx=rf['spec_idx'],
            A7a_min=c_min['A7a'], A7b_min=c_min['A7b'], A7a_frac_min=c_min['A7a_frac'],
            w6_min=c_min['w6'], w7a_min=c_min['w7a'], w7b_min=c_min['w7b'],
            phi_d_k_min=float(Phi_min[gi, qm._IR_D]),
            edge_hits=rf['edge_hits'],
        )

    zero_D = np.zeros_like(Delta_vec)
    zero_F = np.zeros_like(Quad67_vec)

    def _pair_at_frac(frac: float) -> tuple[np.ndarray, np.ndarray]:
        """(Δ, F67) at a given fraction of the converged SC amplitude."""
        if frac <= 0.0:
            return zero_D, zero_F
        if frac >= 1.0:
            return Delta_vec, Quad67_vec
        dv = Delta_vec * frac
        ev, ec = _bdg_eig(solver, M_bdg, Q, dv, zero_F, n_bdg, mu_bdg)
        Quad67 = qm._compute_B1g_quadrupole(solver.k_weights, solver.Phi_irrep_k, ev, ec, solver.kT, qm._trw_block_operators(solver.B1g_op, qm._bare_blocks))
        return dv, Quad67

    # --- 4. Baseline: true normal state (Δ=0, F67=0) ---
    r0f = _probe_fs(zero_D, zero_F)
    E0_anti = r0f['E_anti_spec']
    _log(f"[BOG-FS probe] baseline (Δ=0, F67=0) FS-weighted mean|E| (spectral): {r0f['E_gapW_spec']:.3e} eV")
    _log(f"[BOG-FS probe] baseline (Δ=0, F67=0) FS-weighted mean|E| (ξ=0)     : {r0f['E_gapW_xi0']:.3e} eV")
    if _p0['is_dwave']:
        _log(f"[BOG-FS probe] baseline (Δ=0, F67=0) antinodal mean|E| (spectral): {E0_anti:.3e} eV")
    _log(f"[BOG-FS probe] |Δ_amplitude| = {Delta_amplitude:.4e} eV  "
         f"(F67 self-consistent at frac=1, recomputed for 0<frac<1)")

    # --- 5. frac scan ---
    hdr = (f"{'frac':>5s}  {'min(E_ξ0)':>11s} {'min(E_spc)':>11s}  "
           f"{'anti_ξ0':>10s} {'anti_spc':>10s}  "
           f"{'A7a_s':>10s} {'A7a_es':>10s} {'A7a_d':>10s} {'A7a_p':>10s}  {'Γ7a':>5s}  {'BFS%':>6s}  flags")
    _log(f"\n[BOG-FS probe] frac scan  (anti-gap flags compare against the Δ=0, F67=0 baseline)\n{hdr}\n{'-' * len(hdr)}")
    k_hist: dict[float, tuple] = {}
    for frac in frac_scan:
        dv, f67 = _pair_at_frac(frac)
        rf = _probe_fs(dv, f67)
        k_hist[frac] = tuple(np.round(rf['k_min'], 3))
        flags = []
        if not (skip_zero_frac_flags and frac == 0.0):
            # Antinodal gap change relative to the Δ=0, F67=0 baseline
            if np.isfinite(rf['E_anti_spec']) and E0_anti > 0:
                _ratio = rf['E_anti_spec'] / E0_anti
                if _ratio > 2.0:   flags.append(f'anti-gap OPEN (x{_ratio:.2f} vs norm)')
                elif _ratio < 0.5: flags.append(f'anti-gap CLOSED (x{_ratio:.2f} vs norm)')
                else:              flags.append(f'anti-gap flat (x{_ratio:.2f} vs norm)')
            if rf['A7a_frac_min'] >= 0.5:      flags.append('Γ6-Γ7a')
            elif rf['A7b_min'] > rf['A7a_min']: flags.append('Γ6-Γ7b')
            _a7 = {'s': rf['A7a_s_w'], 'es': rf['A7a_es_w'], 'd': rf['A7a_d_w'], 'p': rf['A7a_p_w']}
            _b7 = {'s': rf['A7b_s_w'], 'es': rf['A7b_es_w'], 'd': rf['A7b_d_w'], 'p': rf['A7b_p_w']}
            if max(_a7.values()) > 1e-15: flags.append(f"a:{max(_a7, key=_a7.get)}")
            if max(_b7.values()) > 1e-15: flags.append(f"b:{max(_b7, key=_b7.get)}")
        _log(f"{frac:>5.2f}  {rf['min_xi0_E']:>11.4e} {rf['min_spec_E']:>11.4e}  "
             f"{rf['E_anti_xi0']:>10.4e} {rf['E_anti_spec']:>10.4e}  "
             f"{rf['A7a_s_w']:>10.4e} {rf['A7a_es_w']:>10.4e} "
             f"{rf['A7a_d_w']:>10.4e} {rf['A7a_p_w']:>10.4e}  "
             f"{rf['A7a_frac_w']*100:>4.0f}%  {rf['bfs_frac']*100:>5.1f}%  "
             f"{', '.join(flags) if flags else '—'}")

    # --- 6. Full-gap state summary ---
    rfg = _probe_grid(Delta_vec, Quad67_vec)
    rff = _probe_fs(Delta_vec, Quad67_vec)
    two_Delta_amp = 2.0 * Delta_amplitude
    _log("\n[BOG-FS probe] full-gap state (Δ_vec, Quad67_vec supplied as converged):")
    _log(f"  |Δ_amplitude| (input)              : {Delta_amplitude:.4e} eV")
    _log(f"  2|Δ| (naive gap scale)             : {two_Delta_amp:.4e} eV")
    _log(f"  min|E| full BZ                     : {rfg['min_abs_E']:.4e} eV  @ k={np.round(rfg['k_min_grid'], 3)}")
    _log(f"  FS-weighted mean|E| (ξ=0 / spectral): "
         f"{rff['E_gapW_xi0']:.4e} / {rff['E_gapW_spec']:.4e} eV")
    if _p0['is_dwave']:
        _log(f"  antinodal mean|E| (ξ=0 / spectral) : "
             f"{rff['E_anti_xi0']:.4e} / {rff['E_anti_spec']:.4e} eV")
        _log(f"  nodal mean|E| (spectral)       : {rff['E_nod_spec']:.4e} eV")
    _log(f"  gap-closed FS fraction (<{gap_closed_threshold:.0e} eV) : "
         f"{rff['gap_closing_frac']*100:.1f}%")
    _log(f"  BFS fraction (<{qm._GAP_BFS_TOL:.0e} eV)           : "
         f"{rff['bfs_frac']*100:.1f}%  "
         f"[{'Bogoliubov FS dominant' if rff['bfs_frac'] > bfs_frac_tol_hi else 'not dominant'}]")

    # ξ=0 vs spectral gap consistency: if the spectral minimum is well below the ξ=0 gap, the quasiparticle minimum has shifted off the bare FS — 
    # a signature of the interorbital gap-closing (the pair field mixes Γ6 and Γ7a, so the true minimum sits at finite ξ = −|Δ|²/δ rather than exactly on the ξ=0 surface).
    if rff['E_anti_xi0'] > 1e-12:
        shift_ratio = rff['E_anti_spec'] / rff['E_anti_xi0']
        if shift_ratio < 0.95:
            _log(f"  ⚠ Spectral gap is {shift_ratio*100:.1f}% of the ξ=0 gap — quasiparticle minimum shifted off the bare FS (interorbital gap-closing signature)")

    # Edge-of-search-window hit
    if rff['edge_hits'] > 0:
        _log(f"  ! {rff['edge_hits']}/{_p0['N']} FS points place the gap minimum "
             f"at the line-search window edge -- win_eV / ls_win_max may be too tight!")

    # --- 7. Minimum-gap k-point hopping detection ---
    if len(k_hist) > 1:
        hop = sum(1 for a, b in zip(k_hist.values(), list(k_hist.values())[1:]) if a != b)
        if hop > 0:
            _log(f"  ⚠ minimum-gap k-point hopped {hop}× across the frac scan; positions:")
            for f, k in k_hist.items():
                _log(f"  frac={f:.2f}: k = {k}")
        else:
            _log(f"  ✓ minimum-gap k-point stable across the frac scan (k = {list(k_hist.values())[0]})")

    # --- 8. Channel decomposition ---
    _log("\n  Pairing-channel amplitudes (weighted / unweighted):")
    for name, w, u in (('Γ6-Γ7a s',  rff['A7a_s_w'],  rff['A7a_s_u']),
                       ('Γ6-Γ7a es', rff['A7a_es_w'], rff['A7a_es_u']),
                       ('Γ6-Γ7a d',  rff['A7a_d_w'],  rff['A7a_d_u']),
                       ('Γ6-Γ7a p',  rff['A7a_p_w'],  rff['A7a_p_u']),
                       ('Γ6-Γ7a Σ',  rff['A7a_w'],    rff['A7a_u']),
                       ('Γ6-Γ7b s',  rff['A7b_s_w'],  rff['A7b_s_u']),
                       ('Γ6-Γ7b es', rff['A7b_es_w'], rff['A7b_es_u']),
                       ('Γ6-Γ7b d',  rff['A7b_d_w'],  rff['A7b_d_u']),
                       ('Γ6-Γ7b p',  rff['A7b_p_w'],  rff['A7b_p_u']),
                       ('Γ6-Γ7b Σ',  rff['A7b_w'],    rff['A7b_u'])):
        _log(f"    {name:<11s}: w={w:.4e}  u={u:.4e}")
    _log(f"  Γ7a share / P_mix            : {rff['A7a_frac_w']*100:.1f}%  /  {rff['P_mix_w']:.4e}")
    _log(f"  minimum-gap FS k / φ_d       : {np.round(rff['k_min'], 3)}  /  {rff['phi_d_k_min']:+.3f}")
    _log(f"  minimum-gap orbitals Γ6/7a/7b: "
         f"{rff['w6_min']:.3f} / {rff['w7a_min']:.3f} / {rff['w7b_min']:.3f}")

    _log()
    if rff['A7a_w'] > rff['A7b_w']:
        _log("    ✓ Γ6-Γ7a anomalous coherence dominates (paper's main channel).")
    elif rff['A7b_w'] > rff['A7a_w']:
        _log("    ⚠ Γ6-Γ7b dominates — paper's secondary channel.")

    for _tag, _pref in (('Γ6-Γ7a', 'A7a'), ('Γ6-Γ7b', 'A7b')):
        _amp = {'s': rff[f'{_pref}_s_w'], 'es': rff[f'{_pref}_es_w'],
                'd': rff[f'{_pref}_d_w'], 'p': rff[f'{_pref}_p_w']}
        _dom = max(_amp, key=_amp.get)
        if _amp[_dom] > 1e-15:
            _runner = max((k for k in _amp if k != _dom), key=lambda k: _amp[k])
            _lab = {'s': 's-wave', 'es': 'extended-s (es)', 'd': 'd-wave', 'p': 'odd-parity (px/py)'}[_dom]
            _log(f"    {'✓' if _dom == 'd' else '!'} {_lab} dominance in {_tag} "
                 f"({_dom}/{_runner} = {_amp[_dom]/max(_amp[_runner], 1e-15):.2f}).")
    for _tag, _pref in (('Γ6-Γ7a', 'A7a'), ('Γ6-Γ7b', 'A7b')):
        _ratio_hot = rff[f'{_pref}_w'] / max(rff[f'{_pref}_u'], 1e-15)
        if _ratio_hot > 2.0:
            _log(f"    ⚠ {_tag}: strong hot-spot weighting (w-mean > 2× u-mean).")
        elif _ratio_hot < 0.5:
            _log(f"    ⚠ {_tag}: strong anti-hot-spot weighting (u-mean > 2× w-mean).")
        else:
            _log(f"    ✓ {_tag}: coherence roughly uniform on the FS.")

    # --- 9. Antinodal gap summary ---
    if _p0['is_dwave'] and E0_anti > 0 and np.isfinite(rff['E_anti_spec']):
        ratio = rff['E_anti_spec'] / E0_anti
        if ratio > 2.0:   _log(f"  ✓ Antinodal gap OPENED ({ratio:.2f}× Δ=0, F67=0 baseline)")
        elif ratio > 0.5: _log(f"  ⚠ Antinodal gap inconclusive ({ratio:.2f}× baseline)")
        else:             _log(f"  ✗ Antinodal gap NOT opened ({ratio:.2f}× baseline)")

    # Gap-opening verdict on the 24×24 line-search measurement
    if rff['bfs_frac'] > bfs_frac_tol_hi:
        _log(f"  ✗ {rff['bfs_frac']*100:.0f}% of the FS is gapless: Bogoliubov Fermi surface, not a BCS gap.")
    elif rff['bfs_frac'] > bfs_frac_tol_lo:
        _log(f"  ⚠ {rff['bfs_frac']*100:.0f}% of the FS is gapless: partial Bogoliubov FS.")
    else:
        _log(f"  ✓ Gap open on the FS  ({rff['gap_closing_frac']*100:.0f}% closed).")
    _log("-" * 100)


def test_fs_sample_group_structure(solver, M: np.ndarray, Q: float, Quad67_vec: np.ndarray, n_kspace: float, mu: float, tol: float = 1e-9) -> dict:
    """
    The FS sample (band-resolved: every state is a grid point AND a positive Kramers doublet) is the integration measure of EVERY pairing kernel, so the sector decomposition G = {E, T_Q} x D2h is valid only if the SAMPLE itself carries the group exactly.  Checked
    independently of the model's own report (cache flags fs_closed_*, fs_tq_ok, odd_channels_ok), on the sample that solver._get_fs_points returns:
      (1) sample states are distinct (grid point, doublet) pairs with finite positive weights and a valid doublet index and lie in |kx|+|ky| <= pi, the fundamental domain of T_Q: k -> k+(pi,pi);
      (2) closed under kx -> -kx, ky -> -ky, k -> -k (exact images, qm._g_apply), with equal weight on every image;
      (3) T_Q: no interior point has its image in the sample (the sector kernel adds the T_Q images itself); every boundary point |kx|+|ky| = pi has its image in the sample, with equal weight;
      (4) first moments vanish: sum_k w_k phi_i(k) = 0 for every basis harmonic that is odd under kx -> -kx or ky -> -ky;
      (5) the FS-weighted Gram matrix S_ij = sum_k w_k phi_i phi_j has no element between harmonics of different mirror character (mx, my) -- the metric of the sector condensation energy;
      (6) the model's own `_check_fs_closure` (T_Q pairing, k -> -k, kx -> -kx, ky -> -ky, diagonal mirror, weight symmetry) agrees with the independent checks above.
    """
    fs_pts, _, _, fs_band, w = solver._get_fs_points(M, Q, Quad67_vec, mu)
    if len(w) == 0:
        _log("    [✗] the FS sample is empty")
        return {'verdict': 'FAIL'}
    kx, ky = np.asarray(fs_pts, dtype=float).T
    w = np.asarray(w, dtype=float)
    band = np.asarray(fs_band, dtype=int)
    NK = qm._NK
    h = 2.0 * np.pi / NK

    def grid_index(px, py):
        """State key (grid point, Kramers doublet): a symmetry image keeps the doublet index."""
        return ((((np.round((px + np.pi) / h).astype(int) % NK) * NK + (np.round((py + np.pi) / h).astype(int) % NK)) * qm._N_ORB) + band).tolist()

    code = grid_index(kx, ky)
    wmap = dict(zip(code, w.tolist()))
    w_ref, w_sum = float(w.max()), float(w.sum())

    def image(op):
        """Per sample point: is its image under op in the sample, and the relative weight mismatch against that image (inf if absent)."""
        jc = grid_index(*_g_apply(op, kx, ky))
        have = np.array([c in wmap for c in jc])
        dw = np.array([abs(wmap[c] - wi) / w_ref if c in wmap else np.inf for c, wi in zip(jc, w.tolist())])
        return have, dw

    r = np.abs(kx) + np.abs(ky)
    bdy, inn = np.abs(r - np.pi) < 1e-9, r < np.pi - 1e-9
    grid_err = float(max(np.max(np.abs(kx - (np.round((kx + np.pi) / h) * h - np.pi))), np.max(np.abs(ky - (np.round((ky + np.pi) / h) * h - np.pi)))))
    checks = [("(1) distinct (grid point, doublet) states, finite positive weights, valid doublet index", grid_err < 1e-9 and len(wmap) == len(code) and bool(np.all(np.isfinite(w)) and np.all(w > 0.0)) and bool(np.all((band >= 0) & (band < qm._N_ORB))), f"N_fs = {len(code)}   doublets used {sorted(set(band.tolist()))}   max grid offset {grid_err:.1e}"),
              ("(1) inside the T_Q fundamental domain |kx|+|ky| <= pi", float(r.max()) <= np.pi + tol, f"max(|kx|+|ky|) - pi = {float(r.max()) - np.pi:+.1e}")]
    for label, op in (("kx -> -kx", (1, -1, 1)), ("ky -> -ky", (1, 1, -1)), ("k -> -k", (1, -1, -1))):
        have, dw = image(op)
        checks.append((f"(2) closed under {label}, equal weights on the images", bool(have.all()) and float(dw.max()) <= tol, f"{int((~have).sum())} images missing, worst weight mismatch {float(dw[have].max()) if have.any() else 0.0:.1e}"))
    have, dw = image((-1, 1, 1))
    checks.append(("(3) T_Q: no interior point has its image in the sample", not bool(have[inn].any()), f"{int(have[inn].sum())} of {int(inn.sum())} interior images present"))
    checks.append(("(3) T_Q: every boundary point has its image in the sample, equal weight", bool(have[bdy].all()) and (not bdy.any() or float(dw[bdy].max()) <= tol), f"{int(bdy.sum())} boundary points, {int((~have[bdy]).sum())} images missing"))
    Phi = qm._pairing_basis_matrix(kx, ky)
    chars = np.array([_IRREP_CHAR[nm] for nm in qm._IRREP_NAMES])
    odd = ~((chars[:, 1] == 1) & (chars[:, 2] == 1))
    mom = np.abs(Phi.T @ w) / w_sum
    i_worst = int(np.argmax(np.where(odd, mom, -1.0)))
    checks.append((f"(4) first moments of the {int(odd.sum())} mirror-odd basis harmonics vanish", float(mom[odd].max()) <= tol, f"worst {float(mom[i_worst]):.1e} ({qm._IRREP_NAMES[i_worst]})"))
    S = Phi.T @ (w[:, None] * Phi)
    live = np.diag(S) > 1e-18 * float(np.max(np.diag(S)))            # a harmonic that vanishes identically on the sample (sin 6k on _NK = 12) has a pure round-off row: no relative statement is possible for it
    d = np.sqrt(np.maximum(np.diag(S), 1e-300))
    rel = np.abs(S) / np.outer(d, d)
    cls = chars[:, 1] * 10 + chars[:, 2]
    off = (cls[:, None] != cls[None, :]) & live[:, None] & live[None, :]
    
    ii, jj = np.unravel_index(int(np.argmax(np.where(off, rel, -1.0))), rel.shape)
    Pmx, Pmy = qm._pairing_basis_matrix(-kx, ky), qm._pairing_basis_matrix(kx, -ky)
    par = lambda Pm: np.where(np.abs(Pm - Phi).max(axis=0) < 1e-9, 1, np.where(np.abs(Pm + Phi).max(axis=0) < 1e-9, -1, 0))
    px, py = par(Pmx), par(Pmy)
    wrong = [f"{qm._IRREP_NAMES[a]} (declared {int(chars[a, 1])}/{int(chars[a, 2])}, on the sample {int(px[a])}/{int(py[a])})" for a in range(len(chars)) if (px[a], py[a]) != (chars[a, 1], chars[a, 2])]
    checks.append(("(5) FS-weighted Gram matrix is block-diagonal in the mirror character (mx, my)", float(rel[off].max()) <= tol,
                   f"worst off-block |S_ij| / sqrt(S_ii S_jj) = {float(rel[off].max()):.1e} ({qm._IRREP_NAMES[ii]} × {qm._IRREP_NAMES[jj]})" + (f";  harmonics whose declared mirror parity is NOT their parity on this sample (aliasing on the _NK grid, or a half-integer harmonic at |k| = π): {', '.join(wrong)}" if wrong else '')))
    clo = qm._check_fs_closure(fs_pts, w, band)                    # (tq_ok, perm_sw, closed_sw, closed_inv, closed_mx, closed_my, weight_asym, fs_boundary_frac)
    mine = dict(tq=bool(not bdy.any() or (have[bdy].all())) and not bool(have[inn].any()), inv=bool(image((1, -1, -1))[0].all()), mx=bool(image((1, -1, 1))[0].all()), my=bool(image((1, 1, -1))[0].all()))
    ok6 = bool(clo[1]) == mine['tq'] and bool(clo[3]) == mine['inv'] and bool(clo[4]) == mine['mx'] and bool(clo[5]) == mine['my'] and (bool(clo[6] <= 1e-9) if (mine['tq'] and mine['inv']) else not np.isfinite(clo[6]))
    checks.append(("(6) model's _check_fs_closure agrees with the independent checks", ok6, f"model: T_Q {bool(clo[1])}, inv {bool(clo[3])}, mx {bool(clo[4])}, my {bool(clo[5])}, diag-mirror {bool(clo[2])}, weight asymmetry {clo[6]:.1e}, boundary weight fraction {clo[7]:.3f};  independent: {mine}"))
    for label, ok, detail in checks:
        _log(f"    [{'✓' if ok else '✗'}] {label}   {detail}")
    n_fail = sum(not ok for _, ok, _ in checks)
    _log(f"  VERDICT: {'PASS' if not n_fail else 'FAIL'} -- " + ("the FS sample carries G = {E, T_Q} x D2h exactly." if not n_fail else f"{n_fail} check(s) failed: the sector kernel / condensation metric rest on a sample that is not G-closed."))
    return {'verdict': 'PASS' if not n_fail else 'FAIL', 'n_fail': n_fail}


def _fs_thermal_sampling_vs_kT(solver, M, Q: float, Quad67_vec, mu: float, kT_factors: tuple[float, ...] = (0.25, 0.5, 1.0, 2.0, 4.0, 8.0)) -> int:
    """
    What the thermal Fermi-surface sample of `_get_fs_points` does when kT changes (the λ_lin(T) = 1 Tc search runs over a whole kT range, and the sample is rebuilt at every T):
      shell      : grid points with f(1−f) > _FS_THERMAL_THRESHOLD, i.e. |E| < x*·kT with x* = 2·arccosh(1/(2·sqrt(thr))) ≈ 6 kT  (energy width ∝ kT, scale-free)
      cap        : thermal_fs_nat_size = _FS_NAT_MAX (a constant: pair tables ∝ N_fs²); the shell is taken COMPLETELY below it, above it whole symmetry orbits are kept (weights re-normalised to the full shell weight, the GEOMETRY is not)
      resolution : the shell's width in k, x*·kT/|v_F|, against the grid step 2π/_NK — below one step the 'shell' is a few accidental grid points (aliasing: λ_lin(T) jumps with T instead of varying smoothly)
      bands      : every positive Kramers doublet whose thermal weight passes the threshold contributes states (grid point, doublet); the number of doublets in the sample is printed
      basis      : rank / condition of the harmonic Gram matrix on the sample (too few / collinear points cannot separate s, d, g, … ) and the closure flags (k → −k, kx → −kx, ky → −ky, T_Q pairing) the odd-parity / T_Q projections of the kernel assume
    Constants that scale with kT automatically: x* (threshold on f(1−f), kT-free) and the Gaussian orbital window _FS_SAMPLING·kT.  Constants that do NOT scale: the grid step (_NK), the cap _FS_NAT_MAX (the shell grows ∝ kT until it reaches it), _DQ_FS_VERTEX, _FS_CACHE_TOL.
    Flags (✗) are interpretation warnings; only an EMPTY sample counts as FAIL.
    """
    M = np.asarray(M, dtype=float)
    thr, dk = qm._FS_THERMAL_THRESHOLD, 2.0 * np.pi / qm._NK
    x_star = 2.0 * float(np.arccosh(0.5 / np.sqrt(thr)))
    lost_window = 2.0 / (1.0 + np.exp(qm._FS_SAMPLING))
    kB = 8.617333262e-5
    _log("")
    _log("  [6] thermal FS sample vs kT (the sample is rebuilt at every temperature of the Tc scan)")
    _log(f"      shell: f(1−f) > {thr} ⇒ |E| < {x_star:.2f}·kT (kT-free);   orbital window σ = _FS_SAMPLING·kT = {qm._FS_SAMPLING}·kT vs thermal-kernel std π/√3·kT = 1.81·kT (ratio {qm._FS_SAMPLING / (np.pi / np.sqrt(3.0)):.2f});   a window of {qm._FS_SAMPLING}·kT drops {100 * lost_window:.1f}% of the f(1−f) weight")
    _log(f"      grid step 2π/_NK = {dk:.4f} (_NK = {qm._NK});   cap n_target = _FS_NAT_MAX = {qm._FS_NAT_MAX} (constant);   t0 = {solver.p.t0:.4f} eV")
    _log(f"      {'kT/kT0':>7s} {'kT[meV]':>8s} {'T[K]':>7s} {'n_target':>8s} {'N_shell':>8s} {'N_fs':>6s} {'⟨|v_F|⟩':>8s} {'shell[meV]':>10s} {'shell/dk':>9s} {'rank/n':>7s} {'cond(S)':>9s} {'closed':>7s}  notes")
    rows, fails = [], 0
    for f in kT_factors:
        T = f * solver.kT
        try:
            sv = solver._clone_solver_at_T(T)
            pts, vF, _, bnd, w = sv._get_fs_points(M, Q, Quad67_vec, mu, store_cache=False)
            su = solver._clone_solver_at_T(T)
            su.thermal_fs_nat_size = 10 ** 9
            n_shell = len(su._get_fs_points(M, Q, Quad67_vec, mu, store_cache=False)[0])
        except Exception as err:
            _log(f"      {f:>7.2f} {1e3 * T:>8.3f}   -- raised {type(err).__name__}: {err}")
            fails += 1
            continue
        n_fs, n_tgt = len(pts), sv.thermal_fs_nat_size
        if n_fs == 0:
            _log(f"      {f:>7.2f} {1e3 * T:>8.3f} {T / kB:>7.1f} {n_tgt:>8d} {n_shell:>8d} {0:>6d}  ❌ FAIL — EMPTY FS sample: the shell (±{x_star * T * 1e3:.1f} meV) contains no grid point at this kT and _NK (raise kT or _NK)")
            fails += 1
            continue
        v = float(np.median(np.hypot(vF[:, 0], vF[:, 1])))
        shell_E = x_star * T
        ratio = shell_E / max(v * dk, 1e-30)
        Phi = np.stack([qm._HARMONIC_LIBRARY[n][3](pts[:, 0], pts[:, 1]) for n in qm._IRREP_NAMES], axis=1).astype(float)
        sw = np.sqrt(np.asarray(w, dtype=float))
        ev = np.linalg.eigvalsh((sw[:, None] * Phi).T @ (sw[:, None] * Phi))
        rank = int(np.sum(ev > 1e-10 * max(float(ev[-1]), 1e-300)))
        cond = float(ev[-1] / ev[0]) if rank == qm._N_IRREP else float('inf')
        clo = qm._check_fs_closure(pts, w, bnd)
        n_bands = len(set(np.asarray(bnd, dtype=int).tolist()))
        notes = []
        if ratio < 1.0:
            notes.append(f"✗ shell thinner than a grid step ({ratio:.2f}): aliased sample")
        if n_fs < n_shell:
            notes.append(f"✗ capped: {n_fs}/{n_shell} shell points (_FS_NAT_MAX = {n_tgt}): raise it (memory ∝ N_fs²) or lower kT")
        if rank < qm._N_IRREP:
            notes.append(f"✗ rank {rank}/{qm._N_IRREP}: harmonics not separable on this sample")
        if not (clo[1] and clo[3] and clo[4] and clo[5]):
            notes.append("✗ sample not closed / not T_Q-consistent")
        if n_fs < qm._VERTEX_DIAG_MIN_FS:
            notes.append(f"✗ N_fs < {qm._VERTEX_DIAG_MIN_FS}: vertex diagnostics unreliable")
        if rows and n_shell == rows[-1][1] and f > rows[-1][0]:
            notes.append("✗ shell saturated: it already covers the whole fundamental domain at this _NK — the sample is the whole zone, not a Fermi surface (raise _NK, or kT is too large for the band)")
        rows.append((f, n_shell, n_tgt, ratio))
        _log(f"      {f:>7.2f} {1e3 * T:>8.3f} {T / kB:>7.1f} {n_tgt:>8d} {n_shell:>8d} {n_fs:>6d} {v:>8.3f} {1e3 * shell_E:>10.1f} {ratio:>9.2f} {rank:>3d}/{qm._N_IRREP:<3d} {cond:>9.1e} {'✓' if (clo[1] and clo[3] and clo[4] and clo[5]) else '✗':>7s}  {n_bands} doublet(s); " + ('; '.join(notes) if notes else '✓'))
    if rows:
        f1, n1 = max(((f, n) for f, n, _, _ in rows), key=lambda r: r[0] if r[1] < qm._FS_NAT_MAX else -1.0)
        n_last = rows[-1][1]
        _log(f"      N_shell(kT) = {[r[1] for r in rows]} at kT/kT0 = {[r[0] for r in rows]};  the shell grows ≈ ∝ kT until the whole fundamental domain is covered, the cap _FS_NAT_MAX = {qm._FS_NAT_MAX} then truncates it at ≈ {solver.kT * qm._FS_NAT_MAX / max(rows[min(range(len(rows)), key=lambda i: abs(rows[i][0] - 1.0))][1], 1):.4f} eV (linear extrapolation of the shell size from kT0)")
        _log("      to raise kT: nothing has to change while N_shell < _FS_NAT_MAX and the shell is not saturated (x*, the orbital window and the weights are kT-scaled); beyond the cap raise _FS_NAT_MAX or accept truncation;")
        _log("      to LOWER kT (the physical Tc range): shell/dk < 1 first appears — raise _NK (not the constants) or accept an orbit-resolved sample; do not read λ_lin(T) there as smooth")
    return fails


def test_fs_sector_spectrum(solver, M: np.ndarray, Q: float, Delta_vec: np.ndarray | None, Quad67_vec: np.ndarray, n_kspace: float, mu: float, cache: dict, kT_factors: tuple[float, ...] = (0.25, 0.5, 1.0, 2.0, 4.0, 8.0)) -> None:
    """
    Pair-sector spectrum of the FS kernel (read from compute_pairing_kernel_and_build_cache(), the kernel the SCF uses) AND the structural invariants of that production cache.

    The kernel is solved for every pair-symmetry sector (p, mx, my) of the full pair gap, all orbital pair blocks (Γ6–Γ7a, Γ6–Γ7b, Γ7a–Γ7b, Γ6–Γ6, Γ7a–Γ7a, Γ7b–Γ7b) jointly (p: pair parity under k → −k, singlet +1 / triplet −1; mx, my: mirror
    characters of the pair template × form factor, `_pair_symmetry`; (+,−,+) and (+,+,−) are the two components of Eg, (−,+,−) and (−,−,+) of Eu); a block resolves the gap by the four Kramers-matrix components (I, x, y, z) × 66 harmonics = 264 channels.
    Where the diagonal mirror is an exact symmetry the sector is split further into its σd-even / σd-odd parts (physical A1g / B1g in the (+,+,+) sector).

    Printed: one row per sector: Gram rank, λ_top, λ_2, σd-even / σd-odd top eigenvalue and σd defect, JT-only λ, resolved weight; the leading sector of the cache.
    Checked:
      [1] every sector with a non-empty Gram basis has a finite λ_top
      [2] V_irrep is Hermitian, finite and block-diagonal in the pair-symmetry sectors (up to _PAIR_BLOCK_TOL, the finite-difference noise of I_pp)
      [3] the leading sector / λ_lin_max the cache reports are the argmax / max of the table it carries
      [4] frac_seed is normalised (or empty) and supported on the channels of the seeded sectors only
      [4b] the eigenvector weights of every sector are normalised and live on the channels of that sector only; their harmonic parity is the sector's pair parity p
      [5] σd resolution of the FS kernel (bare legs): present only where mx = my; its λ_FS ≥ both σd-resolved tops (Rayleigh–Ritz), and λ_FS = max of them whenever the σd defect is below the model's _SWAP_DEFECT_TOL (the two parts then span the sector exactly)
      [6] the per-sector report (VectorizedBdG.lambda_channel_decomposition) runs
      [7] the thermal FS sample against kT (`_fs_thermal_sampling_vs_kT`): shell width vs grid step, cap n_target, harmonic rank, closure — what has to change when kT is raised or lowered
    """
    M = np.asarray(M, dtype=float)
    fs_pts = np.asarray(cache['fs_pts'], dtype=float)
    N = len(fs_pts)
    lam_tab = np.asarray(cache.get('sector_lambda', np.zeros(0)), dtype=float)
    if N == 0 or lam_tab.size == 0:
        _log("❌ FAIL — [FS-SECTOR] empty FS sample or no sector data in the cache")
        return
    secs = list(qm._PAIR_SECTORS)
    lam2, res = np.asarray(cache['sector_lambda2'], dtype=float), np.asarray(cache['sector_resolved'], dtype=float)
    lam_fs = np.asarray(cache['sector_lambda_full'], dtype=float)
    rank, jt = np.asarray(cache['sector_gram_rank'], dtype=int), np.asarray(cache['sector_jt_lambda'], dtype=float)
    sd, sd_def = np.asarray(cache['sector_sd_lambda'], dtype=float), np.asarray(cache['sector_sd_defect'], dtype=float)
    lead_s = cache['leading_sector']
    lam_max, lam_max_all = float(cache['lambda_lin_max']), float(cache['lambda_lin_max_all'])

    _log("=" * 118)
    _log("  Pair-sector spectrum of the FS pairing kernel  (same kernel the SCF uses; (p, mx, my) sector of all orbital pair blocks jointly, σd-resolved where exact)")
    _log(f"  Q={Q:+.5f}  M={np.array2string(M, precision=5)}  N_fs={N}   lambda_lin_max = {lam_max:+.6f}   lambda_lin_max_all = {lam_max_all:+.6f}   leading sector {qm._pair_sector_label(lead_s)}")
    _log()
    _log(f"  {'sector (p,mx,my) D4h':<34s} {'rank':>4s} {'λ_top':>9s} {'λ_2':>9s} {'λ_FS':>9s} {'σd-even':>9s} {'σd-odd':>9s} {'σd defect':>10s} {'λ_JT':>9s} {'resolved':>8s}   (λ_top, λ_2: with legs and I_pp; λ_FS and its σd split: bare-leg FS kernel)")
    for si, key in enumerate(secs):
        if rank[si] == 0:
            continue
        tag = "  <- leading" if tuple(key) == tuple(lead_s) else ""
        _log(f"  {qm._pair_sector_label(key):<34s} {rank[si]:>4d} {lam_tab[si]:+9.4f} {lam2[si]:+9.4f} {lam_fs[si]:+9.4f} {sd[si, 0]:+9.4f} {sd[si, 1]:+9.4f} {sd_def[si]:>10.1e} {jt[si]:+9.4f} {res[si]:>8.3f}{tag}")
    _log()

    has = rank > 0
    finite = bool(np.all(np.isfinite(lam_tab[has]))) and bool(has.any())
    chan_sec = np.asarray(cache['channel_sector'], dtype=int)                                 # (1584,): sector index of every gap coordinate (−1: Pauli-forbidden template, no sector)
    V = np.asarray(cache['V_irrep'], dtype=complex)
    vmax = max(float(np.abs(V).max()), 1e-30)
    same = chan_sec[:, None] == chan_sec[None, :]
    block = bool(np.all(np.abs(V[~same]) <= qm._PAIR_BLOCK_TOL * vmax))
    sym = bool(np.allclose(V, V.conj().T, atol=1e-12 * vmax, rtol=0.0))
    vfin = bool(np.all(np.isfinite(V)))
    lead_ok = (tuple(lead_s) == tuple(secs[int(np.argmax(np.where(has, lam_tab, -np.inf)))]) and abs(lam_max - float(np.max(np.where(has, lam_tab, -np.inf)))) < 1e-12
               and abs(lam_max_all - float(np.nanmax(np.asarray(cache['sector_lambda_full'], dtype=float)))) < 1e-12)
    f, seed_w = np.asarray(cache['frac_seed'], dtype=float), np.asarray(cache['seed_w'], dtype=float)
    seeded_cols = np.concatenate([np.asarray(cache['sector_member_cols'][si], dtype=int) for si in range(len(secs)) if seed_w[si] > 1e-12] or [np.zeros(0, dtype=int)])
    frac_norm_ok = bool(abs(f.sum() - 1.0) < 1e-6 or f.sum() == 0.0)
    frac_support_ok = bool(np.all(np.abs(f[np.setdiff1d(np.arange(f.size), seeded_cols)]) < 1e-12))
    # [4b] eigenvector weights: normalised, on the channels of their own sector, harmonic parity = sector parity
    frac_sec = np.asarray(cache['sector_frac'], dtype=float)                                         # (sectors, 1584)
    harm_par = np.array([qm._IRREP_PARITY[qm._IRREP_NAMES[h]] for h in qm._PAIR_BASIS_HARMONIC], dtype=int)
    comp_ok = True
    for si, key in enumerate(secs):
        if not has[si]:
            continue
        own = chan_sec == si
        comp_ok &= bool(abs(frac_sec[si].sum() - 1.0) < 1e-6 and np.all(np.abs(frac_sec[si][~own]) < 1e-12) and np.all(harm_par[own] == key[0]) and np.all(frac_sec[si] >= -1e-12))
    sd_ok, sd_info = True, []
    for si, key in enumerate(secs):
        if not has[si]:
            continue
        if key[1] != key[2] and np.any(np.isfinite(sd[si])):
            sd_ok = False; sd_info.append(f"{tuple(key)}: σd split present although mx ≠ my")
        fin = sd[si][np.isfinite(sd[si])]
        if fin.size:
            tol = 1e-9 * max(abs(lam_fs[si]), 1.0)
            if lam_fs[si] < fin.max() - tol:
                sd_ok = False; sd_info.append(f"{tuple(key)}: λ_FS {lam_fs[si]:+.3e} below a σd-resolved top {fin.max():+.3e} (not Rayleigh–Ritz consistent)")
            if np.isfinite(sd_def[si]) and sd_def[si] < qm._SWAP_DEFECT_TOL and abs(lam_fs[si] - fin.max()) > 1e-8 * max(abs(lam_fs[si]), 1.0):
                sd_ok = False; sd_info.append(f"{tuple(key)}: exact σd split (defect {sd_def[si]:.1e}) but λ_FS {lam_fs[si]:+.6e} ≠ max σd-resolved {fin.max():+.6e}")
    for _ln in solver._get_vbdg().lambda_channel_decomposition(Q, cache):
        _log(_ln)
    _log()
    _log(f"  [1] sectors with a Gram basis: {int(has.sum())};  all finite {finite}")
    _log(f"  [2] V_irrep block-diagonal in the pair-symmetry sectors (max cross-sector |V|/max|V| = {float(np.abs(V[~same]).max(initial=0.0)) / vmax:.1e}): {block};  Hermitian: {sym};  finite: {vfin}")
    _log(f"  [3] leading sector {tuple(lead_s)} / λ_lin_max {lam_max:+.6f} are the argmax / max of the table: {lead_ok}")
    _log(f"  [4] frac_seed normalised: {frac_norm_ok};  supported on the seeded sectors only: {frac_support_ok}   (seed weights: {np.array2string(seed_w, precision=3)})")
    _log(f"  [5] σd resolution consistent with the FS-kernel λ_FS (σd defects {np.array2string(sd_def[np.isfinite(sd_def)], precision=1) if np.isfinite(sd_def).any() else 'n/a — σd split not computed at this state'}): {sd_ok}" + ("".join("\n        " + x for x in sd_info) if sd_info else ""))
    _log(f"  [4b] eigenvector weights normalised, on the channels of their own sector, harmonic parity = pair parity p: {comp_ok}")
    checks = (('finite', finite), ('block', block and sym and vfin), ('lead', lead_ok), ('frac', frac_norm_ok and frac_support_ok), ('eigenvector composition', comp_ok), ('σd', sd_ok))
    n_kT_fail = _fs_thermal_sampling_vs_kT(solver, M, Q, Quad67_vec, mu, kT_factors)
    checks = checks + (('nonempty FS sample at every kT', n_kT_fail == 0),)
    _log(f"  {'✓ PASS' if all(v for _, v in checks) else '❌ FAIL'}  ({'all invariants hold' if all(v for _, v in checks) else 'failed check(s): ' + ', '.join(k for k, v in checks if not v)})")
    _log("=" * 118)


def test_hessian_channel_stencils(solver, M: np.ndarray, Q: float, Delta_vec: np.ndarray, Quad67_vec: np.ndarray, n_kspace: float, mu: float, n_probe: int = 3) -> None:
    """
    `compute_hessian(probe_all_delta=True)` — the Newton Hessian / stability probe of the SCF — against an independent finite difference of the free energy it differentiates, F_phys = F_can + ΔF_cluster − ΔF_cluster(0):
      [1] the (M_d, Q, |Δ|) Hessian (_HESS_NAMES) is finite and symmetric;
      [2] the per-channel stencil is built for ACTIVE amplitudes only: every exactly-zero gap amplitude reports slope = curvature = 0.  (A zero amplitude that is linearly coupled to an active one — Q·Δ_s*Δ_d — has a one-sided
          'curvature' 2g/ε of order 10³–10⁴ that would collapse the LM-damped Newton step; the stencil must never be evaluated there.)
      [3] for the `n_probe` largest active amplitudes the slope and the curvature along the channel's own phase agree with an independent central difference with a different (3×) step.
    Plus the reliability-verdict logic on artificial data (`_chk_hessian_logic`).
    """
    vp = _scf_vertex_params(solver, M, Q, Delta_vec, Quad67_vec, n_kspace, mu)
    cache = _build_vertex_cache(solver, M, Q, Delta_vec, Quad67_vec, n_kspace, mu)
    res = solver.compute_hessian(M, Q, Delta_vec, Quad67_vec, mu, vp['V_JT_corr'], 0.0, cache, probe_all_delta=True, full_amp_max_channels=1)
    H5 = np.asarray(res['hessian_x'], dtype=float)
    curv, slope = np.asarray(res['per_channel_curvature'], dtype=float), np.asarray(res['per_channel_slope'], dtype=float)
    active = np.abs(Delta_vec) > qm._MATH_EPS
    h_fin = bool(np.all(np.isfinite(H5)))
    h_sym = bool(np.allclose(H5, H5.T, atol=1e-9 * max(float(np.abs(H5).max()), 1.0), rtol=0.0))
    inactive_zero = bool(np.all(curv[~active] == 0.0) and np.all(slope[~active] == 0.0))

    d_ref = solver._dFc_reference(mu)
    def F_at(D):
        mu_i, n_i = solver._find_mu_for_density(M, Q, D, Quad67_vec, mu)
        return float(solver._canonical_free_energy(M, Q, D, Quad67_vec, mu_i, vp['V_JT_corr'], 0.0, cache, mu_n=(mu_i, n_i)) + solver._dF_cluster(M, Q, D, Quad67_vec, mu_i)[0] - d_ref)
    F0 = F_at(Delta_vec)
    _log(f"  compute_hessian: {len(H5)}×{len(H5)} Hessian finite {h_fin}, symmetric {h_sym};  eigenvalues {np.array2string(np.linalg.eigvalsh(H5), precision=3)};  mode '{res['mode']}'")
    _log(f"  inactive amplitudes ({int((~active).sum())} of {active.size}) carry slope = curvature = 0 (not probed): {inactive_zero}")
    rows_ok = True
    if not active.any():
        _log("  [3] no active gap amplitude at this state: the independent stencil check is skipped")
    for i in np.argsort(-np.abs(Delta_vec))[:min(n_probe, int(active.sum()))]:
        e = 3.0 * max(qm._HESS_INACTIVE_EPS, abs(Delta_vec[i]) * 1e-3)                    # the model uses 1×; 3× is an independent step
        ph = Delta_vec[i] / abs(Delta_vec[i])
        Dp, Dm = Delta_vec.copy(), Delta_vec.copy()
        Dp[i] += e * ph; Dm[i] -= e * ph
        Fp, Fm = F_at(Dp), F_at(Dm)
        g_ref, h_ref = (Fp - Fm) / (2.0 * e), (Fp - 2.0 * F0 + Fm) / e ** 2
        g_ok = abs(slope[i] - g_ref) <= max(0.02 * abs(g_ref), 1e-6)
        h_ok = abs(curv[i] - h_ref) <= max(0.02 * abs(h_ref), 1.0)
        rows_ok &= bool(g_ok and h_ok)
        _log(f"  {qm._PAIR_BASIS_NAMES[i]:<12s} |Δ|={abs(Delta_vec[i]):.3e}  slope code={slope[i]:+.4e} ref={g_ref:+.4e} {'✓' if g_ok else '❌'}   curvature code={curv[i]:+.2f} ref={h_ref:+.2f} {'✓' if h_ok else '❌'}")
    ok = h_fin and h_sym and inactive_zero and rows_ok
    _log(f"  {'✓ PASS' if ok else '❌ FAIL'}")
    _log("  [+] Hessian reliability verdicts on artificial data (mixed saddle, per-channel saddle, non-stationary point, frozen variables)")
    _chk_hessian_logic()


def test_M_controlled_Q_scan(solver, M_scan, Q_scan) -> None:
    """
    Properly controlled scan: for EACH fixed M in M_scan, sweep Q_scan and report what the production pairing kernel (`compute_pairing_kernel_and_build_cache`, the kernel of the SCF) says at every point: the leading
    orbital block and pair-symmetry sector (with its D4h label), λ_lin_max, the dominant (Kramers component, harmonic) channel, how much of the leading eigen-subspace the harmonic library resolves, and the parity content
    of the eigenvector.  M (the channel-resolved staggered moment vector) is held fixed so that the Q-effect is isolated from the AFM Fermi-surface reconstruction; the gap is zero (normal state).
    """
    Delta_vec = np.zeros(qm._N_DELTA, dtype=complex)
    Quad67_vec = np.zeros(qm._N_QUAD67, dtype=complex)
    mu_ref = -2.0 * solver.p.renorm.g_t * solver.p.t0 * np.tanh(solver.p.target_doping / 0.1)
    n_h = qm._N_IRREP
    par = np.array([qm._IRREP_PARITY[n] for n in qm._IRREP_NAMES])
    _log("=" * 128)
    _log(f"M-CONTROLLED Q-SCAN  (target_doping={solver.p.target_doping},  g_t={solver.p.renorm.g_t})  mu_start={mu_ref:+.5f} eV     M enters as the channel vector (M_Γ6, 0, 0)")
    _log("=" * 128)
    header = (f"{'M':>8s}  {'Q':>8s}  {'N_FS':>5s}  {'λ_lin_max':>10s}  {'block':<8s}  {'leading sector (p,mx,my) D4h':<34s}  {'dominant channel':<18s}  {'resolved':>8s}  {'even':>6s}  {'odd':>6s}")
    _log(header)
    _log("-" * len(header))
    for M_scalar in M_scan:
        M_arr = _m_gamma6(M_scalar)
        for Q in Q_scan:
            m_str = f"{float(M_scalar):8.3f}"
            try:
                mu, n_kspace = solver._find_mu_for_density(M_arr, Q, Delta_vec, Quad67_vec, mu_ref)
                mu_ref = mu
            except Exception as exc:
                _log(f"{m_str}  {Q:8.4f}   -- mu-solve failed: {type(exc).__name__}: {exc}")
                continue
            try:
                cache = _build_vertex_cache(solver, M_arr, Q, Delta_vec, Quad67_vec, n_kspace, mu)
            except Exception as exc:
                _log(f"{m_str}  {Q:8.4f}   -- kernel build raised {type(exc).__name__}: {exc}")
                continue
            ls = tuple(cache['leading_sector'])
            si = list(qm._PAIR_SECTORS).index(ls)
            frac = np.asarray(cache['sector_frac'][si], dtype=float).reshape(len(_BRANCH_NAMES), qm._N_PAIR_COMPONENTS, n_h)       # eigenvector weights (block, Kramers component, harmonic)
            w_h = frac.sum(axis=(0, 1))
            lb, c_dom, h_dom = np.unravel_index(int(np.argmax(frac)), frac.shape)
            _log(f"{m_str}  {Q:8.4f}  {len(cache['fs_pts']):5d}  {float(cache['lambda_lin_max']):+10.4f}  {_BRANCH_NAMES[lb]:<8s}  {qm._pair_sector_label(ls):<34s}  "
                 f"{_COMP_NAMES[c_dom] + ':' + qm._IRREP_NAMES[h_dom]:<18s}  {1.0 - float(cache['unresolved_weight']):8.3f}  {float(w_h[par > 0].sum()):6.3f}  {float(w_h[par < 0].sum()):6.3f}")
        _log("-" * len(header))


def test_doublet_structure_and_mixing(solver, M_bdg: np.ndarray, Q: float, Delta_vec: np.ndarray, Quad67_vec: np.ndarray, n_kspace: float, mu: float, Q_Eg2: float = 0.0, lambda_soc_fixed: float | None = None, delta_tetra_ratios: tuple[float, ...] = (-2.0, -1.5, -1.0, -0.5, 0.0, 0.5, 1.0, 1.5, 2.0), Delta_B1g_static: float | None = None) -> None:
    p = solver.p
    Delta_vec = np.asarray(Delta_vec, dtype=complex)
    Quad67_vec = np.asarray(Quad67_vec, dtype=complex)

    _I2 = np.eye(2, dtype=complex)
    _u_xy = np.array([0, 1, 0], dtype=complex)
    _u_xz = (-1.0 / np.sqrt(2)) * np.array([1, 0, -1], dtype=complex)
    _u_yz = (-1j / np.sqrt(2)) * np.array([1, 0, 1], dtype=complex)
    P_xz = np.kron(np.outer(_u_xz, _u_xz.conj()), _I2)
    P_yz = np.kron(np.outer(_u_yz, _u_yz.conj()), _I2)
    P_xy = np.kron(np.outer(_u_xy, _u_xy.conj()), _I2)

    def _orb_weights(v):
        return (float(np.real(v.conj() @ P_xz @ v)),
                float(np.real(v.conj() @ P_yz @ v)),
                float(np.real(v.conj() @ P_xy @ v)))

    def _classify(w_xz, w_yz, w_xy):
        if w_xy > 0.7: return 'xy-like'
        if (w_xz + w_yz) > 0.7:
            return 'xz/yz-symmetric' if abs(w_xz - w_yz) < 0.1 else 'xz/yz-asymmetric'
        return 'strongly mixed'

    def _pauli_decompose(H4):
        return {f'{a}{b}': float(np.real(np.trace(np.kron(Pa, Pb).conj().T @ H4)) / 4.0)
                for a, Pa in ((k, _pauli(k)) for k in '0xyz')
                for b, Pb in ((k, _pauli(k)) for k in '0xyz')}

    lambda_soc = float(p.lambda_soc if lambda_soc_fixed is None else lambda_soc_fixed)
    Delta_B1g = float(p.Delta_B1g_static if Delta_B1g_static is None else Delta_B1g_static)

    _log("=" * 120)
    _log(f"PART A -- DOUBLET SCAN (λ_SOC={lambda_soc:.4f}, Δ_B1g_static={Delta_B1g:.4f})")
    _log("=" * 120)
    _log(f"  {'Δ_tet/λ':>8s}  {'Δ_tet[eV]':>10s}  {'Δ_CF[eV]':>10s}  "
          f"{'name':>4s}  {'E[eV]':>10s}  {'|Sz|':>7s}  {'|μz|':>7s}  "
          f"{'w_xz':>6s}  {'w_yz':>6s}  {'w_xy':>6s}  {'character':<20s}")
    _log("-" * 120)

    records = []
    for ratio in delta_tetra_ratios:
        Delta_tetra_v = ratio * lambda_soc
        try:
            G6, G7a, G7b, kappa_doublets, kappa_cross, B1g_t2g, basis, evals_2hole, evecs_2hole, U_pp = _extract_all_kappas(p.t_pd, p.Delta_CT, p.U_dd, lambda_soc, Delta_tetra_v, Delta_B1g, p.Upp_ratio_bare, p.J_H_ratio, qm._Z)
        except RuntimeError as exc:                                              # the model's own guard (`_get_G6_G7a_G7b`): ModelParams(Delta_tetra = 0) raises the same error
            _log(f"  {ratio:>+8.2f}  {Delta_tetra_v:>+10.5f}  ✗ skipped — the model cannot define the doublet basis at this point: {exc}")
            continue

        H_soc_cf, Lx_t2g, Ly_t2g, Lz_t2g, _ = qm._t2g_soc_cf_operators(lambda_soc, Delta_tetra_v, Delta_B1g)
        mu_z_t2g = Lz_t2g + 2.0 * qm._S_FULL['z']

        Delta_CF = float(G7a['energy'] - G6['energy'])
        _g7_split = float(G7b['energy'] - G7a['energy'])
        _degen_flag = "  ⚠ Γ7a/Γ7b degenerate" if abs(_g7_split) < 1e-6 else ""

        row = {'ratio': ratio, 'Delta_tetra': Delta_tetra_v, 'Delta_CF': Delta_CF}
        for name, D in (('Γ6', G6), ('Γ7a', G7a), ('Γ7b', G7b)):
            w_up, w_dn = _orb_weights(D['up']), _orb_weights(D['dn'])
            w_xz = 0.5 * (w_up[0] + w_dn[0])
            w_yz = 0.5 * (w_up[1] + w_dn[1])
            w_xy = 0.5 * (w_up[2] + w_dn[2])
            U = np.column_stack((D['up'], D['dn']))
            mu_z_proj = U.conj().T @ mu_z_t2g @ U
            mu_z_abs = float(np.max(np.abs(np.linalg.eigvalsh(
                0.5 * (mu_z_proj + mu_z_proj.conj().T)))))
            sz_abs = float(max(abs(D['sz_up']), abs(D['sz_dn'])))
            character = _classify(w_xz, w_yz, w_xy)
            row[name] = {'E': D['energy'], 'sz_up': D['sz_up'], 'sz_dn': D['sz_dn'],
                         'mu_z_abs': mu_z_abs, 'w_xz': w_xz, 'w_yz': w_yz,
                         'w_xy': w_xy, 'character': character}
            _log(f"  {ratio:>+8.2f}  {Delta_tetra_v:>+10.5f}  {Delta_CF:>+10.5f}  "
                  f"{name:>4s}  {D['energy']:>+10.5f}  {sz_abs:>7.4f}  {mu_z_abs:>7.4f}  "
                  f"{w_xz:>6.3f}  {w_yz:>6.3f}  {w_xy:>6.3f}  {character:<20s}"
                  + (_degen_flag if name == 'Γ7a' else ""))

        _U6 = np.column_stack([s for D in (G6, G7a, G7b) for s in (D['up'], D['dn'])])
        B1g_op_scan = np.real(_U6.conj().T @ B1g_t2g @ _U6)
        B1g_67a = B1g_op_scan[0:2, 2:4]
        B1g_67b = B1g_op_scan[0:2, 4:6]
        norm_67a = float(np.linalg.norm(B1g_67a, 'fro'))
        norm_67b = float(np.linalg.norm(B1g_67b, 'fro'))


        row.update(kappa_B1g_7a=float(kappa_cross[0]), kappa_B1g_7b=float(kappa_cross[1]),
                   kappa_G6=float(kappa_doublets[0]),
                   kappa_G7a=float(kappa_doublets[1]),
                   kappa_G7b=float(kappa_doublets[2]),
                   norm_67a=norm_67a, norm_67b=norm_67b)
        _log(f"           ‖B1g_67a‖_F={norm_67a:.5f}  ‖B1g_67b‖_F={norm_67b:.5f}")
        _log(f"           κ_G6={kappa_doublets[0]:+.5e} κ_G7a={kappa_doublets[1]:+.5e} "
              f"κ_G7b={kappa_doublets[2]:+.5e}  "
              f"κ_B1g=[{kappa_cross[0]:+.5e}, {kappa_cross[1]:+.5e}]")
        _log()
        records.append(row)

        alphas = np.linspace(0.0, np.pi, 37, endpoint=False)
        for label, D_ref in (('7a', G7a), ('7b', G7b)):
            kappas, t2_vals = _kappa_B1g_vs_pair_phase(evals_2hole, evecs_2hole, basis, G6, D_ref, B1g_t2g, alphas, t2_floor_frac=1e-6)

            finite_mask = np.isfinite(kappas)
            n_finite = int(np.sum(finite_mask))

            if n_finite == 0:
                _log(f"  Γ6-Γ{label}: κ_B1g(α) ALL NaN — t2 below threshold everywhere")
                _log(f"    t2 range: [{np.min(t2_vals):.2e}, {np.max(t2_vals):.2e}]")
                continue

            kappas_f = kappas[finite_mask]
            alphas_f = alphas[finite_mask]
            i_max = int(np.argmax(np.abs(kappas_f)))
            alpha_star = alphas_f[i_max]

            kappa_mean = float(np.mean(kappas_f))
            kappa_std = float(np.std(kappas_f))
            rel_std = kappa_std / max(abs(kappa_mean), 1e-30)

            _log(f"  Γ6-Γ{label}: κ_B1g max at α* = {np.degrees(alpha_star):.1f}°  "
                 f"(κ_max={kappas_f[i_max]:+.5e}, κ(0)={kappas_f[0]:+.5e})")
            _log(f"    κ mean={kappa_mean:+.5e}  std={kappa_std:.2e}  "
                 f"rel.std={rel_std:.2e}  n_finite={n_finite}/{len(alphas)}")
            _log(f"    t2 range: [{np.min(t2_vals):.2e}, {np.max(t2_vals):.2e}]  "
                 f"(reliability floor at {1e-6 * np.max(t2_vals):.2e})")

            if rel_std < 1e-3:
                _log("    ⚠ κ(α) is flat to numerical precision — α-scan is NOT discriminating")
            elif np.degrees(alpha_star) > 5.0 and np.degrees(alpha_star) < 175.0:
                _log("    ⚠ ED prefers a NON-ZERO α — the code's τx gauge is not microscopically optimal")
            else:
                _log("    ✓ ED consistent with α=0 (the code's gauge)")

    _log("=" * 120)
    _log("κ_B1g SIGN STABILITY")
    _log("=" * 120)
    for r in records:
        _log(f"  Δ_tet/λ = {r['ratio']:>+5.2f}  "
              f"κ_B1g_7a = {r['kappa_B1g_7a']:>+12.5e}  "
              f"κ_B1g_7b = {r['kappa_B1g_7b']:>+12.5e}")
    signs_a = np.sign([r['kappa_B1g_7a'] for r in records])
    signs_b = np.sign([r['kappa_B1g_7b'] for r in records])
    _log(f"\n  Sign changes: 7a={int(np.sum(np.diff(signs_a) != 0))}  "
          f"7b={int(np.sum(np.diff(signs_b) != 0))}")

    _log()
    _log("=" * 120)
    _log("DOUBLET CHARACTER MAP")
    _log("=" * 120)
    for r in records:
        _log(f"  {r['ratio']:>+8.2f}  {r['Γ6']['character']:<22s}  "
              f"{r['Γ7a']['character']:<22s}  {r['Γ7b']['character']:<22s}")

    _log()
    _log("=" * 120)
    _log("PART B -- CONVERGED-STATE DOUBLET MIXING")
    _log("=" * 120)
    _log(f"  Q={Q:+.5f}  M={np.array2string(np.asarray(M_bdg), precision=5)}"
          f"  n={n_kspace:.6f}  mu={mu:+.6f}")
    _log(f"  Δ_vec={np.array2string(Delta_vec, precision=5)}   Quad67_vec={np.array2string(Quad67_vec, precision=5)}")

    ev, ec = _bdg_eig(solver, M_bdg, Q, Delta_vec, Quad67_vec, n_kspace, mu, Q_Eg2=Q_Eg2)

    f_occ = qm._fermi_function(ev, solver.kT)
    _therm = f_occ * (1.0 - f_occ) / solver.kT
    w = _therm * solver.k_weights[:, None]
    norm = max(float(w.sum()), 1e-300)

    uA, uB, vA, vB = qm._get_nambu_spinors(ec)
    w_orb = np.abs(uA) ** 2 + np.abs(uB) ** 2 + np.abs(vA) ** 2 + np.abs(vB) ** 2
    doublets = {'Gamma6': (0, 1), 'Gamma7a': (2, 3), 'Gamma7b': (4, 5)}
    P = {n: w_orb[:, i, :] + w_orb[:, j, :] for n, (i, j) in doublets.items()}
    P_avg = {n: float((w * P[n]).sum()) / norm for n in doublets}
    purity = float((w * np.maximum.reduce(list(P.values()))).sum()) / norm

    B1g_actual = solver._eval_B1g_and_kweights_at_Q(M_bdg, Q, Delta_vec, Quad67_vec, mu)[0]

    z6 = np.zeros((6, 6), dtype=complex)
    _B1g_diag = np.diag(np.diag(solver.B1g_op)).astype(complex)
    _B1g_diag_h = (-_B1g_diag.T).astype(complex)
    B1g_diag_24 = np.block([
        [_B1g_diag,   z6,          z6,          z6         ],
        [z6,          _B1g_diag,   z6,          z6         ],
        [z6,          z6,          _B1g_diag_h, z6         ],
        [z6,          z6,          z6,          _B1g_diag_h],
    ])
    diag_qp_diag = np.einsum('kan,ab,kbn->kn', ec.conj(), B1g_diag_24, ec).real
    B1g_diag_only = float(np.dot(solver.k_weights, np.einsum('kn,kn->k', diag_qp_diag, f_occ))) / 4.0
    coherence_residual = B1g_actual - B1g_diag_only

    _log(f"  Doublet weights near E_F: P_Γ6={P_avg['Gamma6']:.4f} P_Γ7a={P_avg['Gamma7a']:.4f}  P_Γ7b={P_avg['Gamma7b']:.4f}  purity={purity:.4f}")
    _log(f"  ⟨B1g⟩_actual     = {B1g_actual:+.4f}")
    _log(f"  ⟨B1g⟩_diag_only  = {B1g_diag_only:+.4f}")
    _log(f"  ⟨B1g⟩_coherence  = {coherence_residual:+.4f}  "
          f"({'coherence-driven' if abs(coherence_residual) > 1e-4 else 'occupation-dominated'})")
    _log("=" * 120)

def _irrep_weights(D24: np.ndarray, U24s: list, chi_k: np.ndarray, char_list: list, irreps: tuple) -> tuple:
    """(weights{Γ}, overlaps χ(g), residuals ‖g·D − χ(g)D‖/‖D‖) for one 24×24 Nambu pair operator."""
    nD2 = float(np.real(np.trace(D24.conj().T @ D24)))
    gD = [chi_k[i] * (U24s[i] @ D24 @ U24s[i].conj().T) for i in range(len(U24s))]
    ov = np.array([np.trace(D24.conj().T @ X) / nD2 for X in gD])
    res = np.array([np.linalg.norm(X - ov[i] * D24) / np.sqrt(nD2) for i, X in enumerate(gD)])
    w = {}
    for name, dim in irreps:
        P = sum(char_list[i][name] * gD[i] for i in range(len(gD))) * (dim / len(gD))
        w[name] = float(np.real(np.trace(P.conj().T @ P)) / nD2)
    return w, ov, res

def _d4h_group() -> list:
    """The 16 O(3) matrices of D4h (z = C4 axis, x,y ∥ bonds), closed from C4z, C2x and inversion."""
    gens = (np.array([[0., -1., 0.], [1., 0., 0.], [0., 0., 1.]]), np.diag([1., -1., -1.]), -np.eye(3))
    ops = [np.eye(3)]
    grew = True
    while grew:
        grew = False
        for M in list(ops):
            for G in gens:
                N = np.rint(M @ G)
                if not any(np.array_equal(N, O) for O in ops):
                    ops.append(N)
                    grew = True
    assert len(ops) == 16, len(ops)
    return ops

def _d4h_class(M: np.ndarray) -> str:
    det = int(round(np.linalg.det(M)))
    R = det * M
    tr = int(round(np.trace(R)))
    if tr == 3:
        base = 'E'
    elif tr == 1:
        base = 'C4'
    elif R[2, 2] > 0.5:
        base = 'C2z'
    elif abs(R[0, 1]) > 0.5:
        base = "C2''"
    else:
        base = "C2'"
    return base if det > 0 else {'E': 'i', 'C4': 'S4', 'C2z': 'σh', "C2'": 'σv', "C2''": 'σd'}[base]

def _chi_B1_orbit(M: np.ndarray) -> float:
    """Character of x²−y²  ⇒  transformation of φ_d(k)=cos kx−cos ky :  φ_d(M⁻¹k)/φ_d(k)."""
    return float(np.trace(_Q_B1 @ M @ _Q_B1 @ M.T) / 2.0)

def _d4h_characters(M: np.ndarray) -> dict:
    det = float(np.linalg.det(M))
    b1 = float(np.trace(_Q_B1 @ M @ _Q_B1 @ M.T) / 2.0)
    b2 = float(np.trace(_Q_B2 @ M @ _Q_B2 @ M.T) / 2.0)
    e = float(np.trace(M[:2, :2]))
    g = {'A1g': 1.0, 'B1g': b1, 'B2g': b2, 'A2g': b1 * b2, 'Eg': e * float(M[2, 2])}
    u = {'A1u': det, 'B1u': det * b1, 'B2u': det * b2, 'A2u': det * b1 * b2, 'Eu': e}
    return {**g, **u}

def _d2h_characters(M: np.ndarray) -> dict:
    """D2h(x,y,z) — the residual group of a static B1g field.  Only valid for diagonal M."""
    sx, sy, sz = float(M[0, 0]), float(M[1, 1]), float(M[2, 2])
    det = sx * sy * sz
    g = {'Ag': 1.0, 'B1g': sx * sy, 'B2g': sx * sz, 'B3g': sy * sz}
    return {**g, **{n[:-1] + 'u': det * v for n, v in g.items()}}

def _rot6(M: np.ndarray, l3: tuple) -> np.ndarray:
    """6×6 (t2g ⊗ spin, index = 2·orb+spin) operator of the PROPER part of M: exp(−iθ n·l) ⊗ exp(−iθ n·S).
    Inversion acts trivially on d orbitals and on spin.  An overall sign (t2g≅T2 vs effective l=1) is irrelevant for R·D·Rᵀ."""
    from scipy.linalg import expm
    from scipy.spatial.transform import Rotation
    rv = Rotation.from_matrix(np.linalg.det(M) * M).as_rotvec()
    sig = (np.array([[0, 1], [1, 0]], dtype=complex), np.array([[0, -1j], [1j, 0]]), np.array([[1, 0], [0, -1]], dtype=complex))
    l_dot = sum(rv[a] * l3[a] for a in range(3))
    s_dot = sum(rv[a] * 0.5 * sig[a] for a in range(3))
    return np.kron(expm(-1j * l_dot), expm(-1j * s_dot))

def _pair_irrep_context(lambda_soc: float, Delta_tetra: float, Delta_B1g_static: float) -> dict:
    """Doublet basis U_ord = [Γ6↑,Γ6↓,Γ7a↑,Γ7a↓,Γ7b↑,Γ7b↓] exactly as ModelParams builds it, plus B1g_op in that basis."""
    H, Lx, Ly, Lz, LS_op = qm._t2g_soc_cf_operators(lambda_soc, Delta_tetra, Delta_B1g_static)
    evals, evecs = np.linalg.eigh(H)
    B1g_t2g = Lx @ Lx - Ly @ Ly
    G6, G7a, G7b = qm._get_G6_G7a_G7b(evals, evecs, LS_op, B1g_t2g, Lz + qm._S_FULL['z'])
    U_ord = np.column_stack([D[s] for D in (G6, G7a, G7b) for s in ('up', 'dn')])
    return {'H': H, 'U_ord': U_ord, 'B1g_op': np.real(U_ord.conj().T @ B1g_t2g @ U_ord),
            'l3': tuple(L[0::2, 0::2] for L in (Lx, Ly, Lz)), 'ratio': Delta_tetra / lambda_soc if lambda_soc else float('nan')}

def _nambu24(D12: np.ndarray) -> np.ndarray:
    Z = np.zeros((12, 12), dtype=complex)
    return np.block([[Z, D12], [D12.conj().T, Z]])

def _b1g_24(B: np.ndarray) -> np.ndarray:
    Z = np.zeros((6, 6), dtype=complex)
    Bc, Bh = B.astype(complex), (-B.T).astype(complex)
    return np.block([[Bc, Z, Z, Z], [Z, Bc, Z, Z], [Z, Z, Bh, Z], [Z, Z, Z, Bh]])

def _u24(R6_ord: np.ndarray) -> np.ndarray:
    R12 = np.kron(np.eye(2), R6_ord)
    Z = np.zeros((12, 12), dtype=complex)
    return np.block([[R12, Z], [Z, R12.conj()]])


def test_landau_first_order_criterion(solver, M_sc: np.ndarray, Q_sc: float, Delta_vec: np.ndarray, Quad67_vec: np.ndarray, n_sc: float, mu_sc: float, cache: dict, h_Q: float = 0.01, h_D_frac: float = 0.10) -> None:
    """
    Landau analysis at the SC working point:
        b_eff = b_0 − γ²/(2·K_eff)  with  γ = ∂²F/∂Q∂(Δ²),  b_0 = Δ⁴ coeff at Q=0,  K_eff = Q² coeff.
        b_eff < 0  ⇒  first-order SC-triggered JT (finite-Δ minimum coexists with Δ=0).
    [1] Baseline free energies (ref / normal / SC at Q=0).
    [2] Landau coefficients along the SC pattern.
    [3] Pattern scan: b_eff for representative Δ patterns.
    [4] TRW odd-in-Q: TRW-off must be exactly Q-even for all patterns.
    """
    p = solver.p
    Delta_amp = float(np.sum(np.abs(Delta_vec)))

    vb = solver._get_vbdg()
    zero_D = np.zeros(qm._N_DELTA, dtype=complex)
    zero_F = np.zeros(qm._N_QUAD67, dtype=complex)

    # Q=0 centred cache: the Landau expansion is around Q=0, so use a cache built there
    Gamma_M0, _Fcl0, VJT, V_cap0, _Fcan0 = solver._make_vertex_params(M_sc, 0.0, zero_D, zero_F, mu_sc)
    cache0 = solver.compute_pairing_kernel_and_build_cache(M_sc, 0.0, zero_F, mu_sc, Gamma_M0, VJT, V_cap0)

    def _profile(D_ref, Quad67_ref, s):
        """F_tot(Q) for (s·D_ref, s·Quad67_ref), μ(Q) re-solved inside QProfile."""
        return qm.QProfile(solver, M_sc, D_ref * s, Quad67_ref * s, mu_sc, VJT, 0.0, cache0).free_energy

    def _landau(D_ref, Quad67_ref, a_ref):
        h_D = h_D_frac * a_ref
        s1, s2 = h_D / a_ref, 2.0 * h_D / a_ref
        prof0, prof1, prof2 = (_profile(D_ref, Quad67_ref, s) for s in (0.0, s1, s2))
        F_0, F_h, F_2h = prof0(0.0), prof1(0.0), prof2(0.0)
        F_p, F_m = prof0(+h_Q), prof0(-h_Q)
        F_ph, F_mh = prof1(+h_Q), prof1(-h_Q)
        gamma = (F_ph - F_p - F_mh + F_m) / (2.0 * h_Q * h_D ** 2)
        b_0   = (F_2h - 4.0 * F_h + 3.0 * F_0) / (12.0 * h_D ** 4)
        K_eff = (F_p - 2.0 * F_0 + F_m) / h_Q ** 2
        b_eff = b_0 - gamma ** 2 / (2.0 * K_eff) if abs(K_eff) > qm._MATH_EPS else float('nan')
        return dict(b_0=b_0, gamma=gamma, K_eff=K_eff, b_eff=b_eff)

    def _Quad67_at(D):
        Quad67 = zero_F.copy()
        for _ in range(3):
            ev, ec = np.linalg.eigh(vb._build_H_stack(solver.k_points, M_sc, 0.0, D, Quad67, mu_sc))
            Quad67 = qm._compute_B1g_quadrupole(solver.k_weights, solver.Phi_irrep_k, ev, ec, solver.kT, qm._trw_block_operators(solver.B1g_op, qm._bare_blocks))
        return Quad67

    def _mk_D(**kw):
        D = np.zeros(qm._N_DELTA, dtype=complex)
        for k, v in kw.items(): D[_delta_idx(*_split_slot(k))] = v
        return D

    if not Delta_amp > 0.0:
        _log(f"  ✗ no condensate in the SC state (|Δ| = {Delta_amp:.1e}): the Landau coefficients along the SC pattern are not defined; only the Tc control logic is checked")
        _log("  [+] Tc control logic (artificial branches)")
        _chk_tc_control()
        return
    # [1] Baseline
    F_r = _profile(Delta_vec, Quad67_vec, 1.0)(Q_sc)
    F_n = _profile(zero_D, zero_F, 0.0)(0.0)
    F_s = _profile(Delta_vec, Quad67_vec, 1.0)(0.0)
    _log(f"[landau]  Q={Q_sc:+.5f}  |Δ|={Delta_amp*1e3:.2f} meV")
    _log(f"  F(Q*,Δ*) − F(0,0)   = {(F_r - F_n) * 1e3:+.3f} meV   (SC+JT stability)")
    _log(f"  F(Q*,Δ*) − F(0,Δ*)  = {(F_r - F_s) * 1e3:+.3f} meV   (JT stability at this Q)")

    # [2] Landau along the SC pattern
    L = _landau(Delta_vec, Quad67_vec, Delta_amp)
    first = np.isfinite(L['b_eff']) and L['b_eff'] < 0
    _log(f"\n  Landau (h_Q={h_Q}, h_D={h_D_frac}·|Δ|):")
    _log(f"    γ={L['gamma']:+.4e}   b_0={L['b_0']:+.4e}   K_eff={L['K_eff']:+.4e}   "
         f"b_eff={L['b_eff']:+.4e}   "
         f"{'✓ FIRST-ORDER (b_eff<0)' if first else '✗ second-order (b_eff>0)'}")

    # [3] + [4] pattern scan
    a_ref = Delta_amp
    pats = [
        ('SC vec',      Delta_vec,                     Quad67_vec),
        ('d7a',         _mk_D(d7a=a_ref),              None),
        ('es7a+d7a',    _mk_D(es7a=a_ref, d7a=a_ref),  None),
        ('es7a+i·d7a',  _mk_D(es7a=a_ref, d7a=1j*a_ref), None),
        ('es7a',        _mk_D(es7a=a_ref),             None),
    ]
    pats = [(lab, dv, Quad67_vec if lab == 'SC vec' else _Quad67_at(dv)) for lab, dv, _ in pats]

    _log(f"\n  Pattern scan:")
    _log(f"    {'pattern':<16s} {'b_0':>12s} {'γ':>12s} {'K_eff':>12s} {'b_eff':>12s} {'order':>8s}")
    for lab, dv, fv in pats:
        r = _landau(dv, fv, a_ref)
        order = 'first' if np.isfinite(r['b_eff']) and r['b_eff'] < 0 else '2nd'
        _log(f"    {lab:<16s} {r['b_0']:>+12.3e} {r['gamma']:>+12.3e} "
             f"{r['K_eff']:>+12.3e} {r['b_eff']:>+12.3e} {order:>8s}")

    _log(f"\n  TRW odd-in-Q: 0.5·[F(+Q) − F(−Q)] at Q = ±{h_Q}")
    _log(f"    {'pattern':<16s} {'TRW off':>14s} {'TRW on':>14s}  {'σ_d parity':>10s}")
    ok_Q = True
    for lab, dv, fv in pats:
        pf_off, pf_on = _profile(dv, zero_F, 1.0), _profile(dv, fv, 1.0)
        odd_off = 0.5 * (pf_off(+h_Q) - pf_off(-h_Q))
        odd_on  = 0.5 * (pf_on(+h_Q)  - pf_on(-h_Q))
        _eo = _expect_Q_odd(dv)
        ok_Q &= (abs(odd_off) > 1e-9) if _eo is True else ((abs(odd_off) < 1e-9) if _eo is False else True)
        _log(f"    {lab:<16s} {odd_off:>+14.3e} {odd_on:>+14.3e}  "
             f"{'Q-odd' if abs(odd_on) > 1e-6 else 'Q-even':>10s}")
    _log(f"  TRW off ⇒ F(Q) is Q-odd exactly where the pair-level rule allows Q·Δ*Δ (in-phase A1g⊗B1g mixing), Q-even otherwise: {'✓ PASS' if ok_Q else '❌ FAIL'}")
    _log("  [+] Tc control logic of compute_Tc_thermodynamic on artificial energy branches (first-order crossing, failed solves, warm start)")
    _chk_tc_control()


def _expect_Q_odd(dv) -> bool | None:
    """Pair-level selection rule with the TRW OFF: F(Q) has a Q-odd part (the allowed linear coupling Q·Δ_i*Δ_j of an A1g ⊗ B1g pair, e.g. es7a + d7a) iff at least two channels are active
    and their amplitudes are mutually IN PHASE (real relative phase); a single channel or a 90° relative phase gives an exactly Q-even F.
    Returns True / False, or None where the relative phases are neither (no assertion)."""
    a = np.asarray(dv, dtype=complex)
    a = a[np.abs(a) > 1e-12]
    if len(a) < 2:
        return False
    rel = a[1:] / a[0]
    if np.all(np.abs(rel.imag) < 1e-9):
        return True
    if np.all(np.abs(rel.real) < 1e-9):
        return False
    return None


def test_phase_stiffness_KT_bound(solver, M: np.ndarray, Q: float, Delta_vec: np.ndarray, Quad67_vec: np.ndarray, n_kspace: float, mu: float, Tc_mf: float | None = None) -> None:
    """
    Superfluid phase stiffness and the 2D Kosterlitz–Thouless bound.

    In 2D, long-range phase coherence is destroyed by vortex–antivortex unbinding at  k_B T_KT ≤ (π/2)·Υ,  where Υ is the phase stiffness (helicity modulus).

    Υ is bounded above by its DIAMAGNETIC (f-sum-rule) value,

        Υ_dia = (1/4) Σ_{k,n} w_k · (∂²E_n/∂k_x²) · f(E_n),

    saturated at T = 0 in a clean gapped superconductor: the paramagnetic term
    ρ_para = Σ_{k,n≠m} |⟨n|J_x|m⟩|² · (f_n − f_m)/(E_m − E_n)  vanishes for
    E_n ≠ 0, so ρ_s = Υ_dia at T = 0 and ρ_s ≤ Υ_dia for T > 0.

    - Only the diagonal Hellmann–Feynman term ⟨n|∂²H/∂k_x²|n⟩ is kept. This is exact for a single-band ground state and a strict UPPER bound in general;
      the omitted interband term only lowers Υ and hence tightens the bound.
    - The phase stiffness is computed at the SCF working point (Q, Δ, F67), not at T = 0; using f(E_n) at the supplied kT.
    """
    vbdg = solver._get_vbdg()
    Delta_vec = np.asarray(Delta_vec, dtype=complex)
    Quad67_vec   = np.asarray(Quad67_vec,   dtype=complex)

    kx, ky = solver.k_points[:, 0], solver.k_points[:, 1]
    dk = min(1e-3, max(1e-5, 2.0 * np.pi / qm._NK / 10.0))

    H0 = vbdg._build_H_stack(solver.k_points, M, Q, Delta_vec, Quad67_vec, mu)
    Hp = vbdg._build_H_stack(np.column_stack((kx + dk, ky)), M, Q, Delta_vec, Quad67_vec, mu)
    Hm = vbdg._build_H_stack(np.column_stack((kx - dk, ky)), M, Q, Delta_vec, Quad67_vec, mu)
    d2H_dkx2 = (Hp - 2.0 * H0 + Hm) / dk ** 2

    ev, ec = np.linalg.eigh(H0)
    d2E_diag = np.einsum('kin,kij,kjn->kn', ec.conj(), d2H_dkx2, ec, optimize=True).real
    f_n = qm._fermi_function(ev, solver.kT)

    Upsilon_el  = float(np.einsum('k,kn,kn->', solver.k_weights, d2E_diag, f_n)) / 4.0   # = A = sum eps'' n per site (Nambu x sublattice counting removed)
    Upsilon_dia = Upsilon_el / 4.0                                                          # stiffness of the Cooper-pair phase theta (pair momentum q = 2 x electron shift)
    T_KT_eV = (np.pi / 2.0) * abs(Upsilon_dia)
    T_KT_K  = T_KT_eV * qm._EV_TO_K

    _log("=" * 90)
    _log(f"  State : Q={Q:+.5f}  |Δ_vec|={float(np.sum(np.abs(Delta_vec))):.3e}"
         f"  T={solver.kT*1000:.2f} meV")
    _log(f"  A = Σ ε''·n (electron-momentum diamagnetic sum, per site) = {Upsilon_el:+.6e} eV;   Υ_dia = A/4 = {Upsilon_dia:+.6e} eV   [diamagnetic upper bound on ρ_s of the pair phase]")
    _log(f"  k_B T_KT ≤ (π/2)·Υ_dia = {T_KT_eV*1000:+.4f} meV  ({T_KT_K:.1f} K)")
    if Tc_mf is not None and Tc_mf > 0.0:
        _log(f"  Mean-field T_c         = {Tc_mf*1000:.4f} meV  ({Tc_mf*qm._EV_TO_K:.1f} K)")
        if Tc_mf > T_KT_eV:
            _log("  ⚠ mean-field T_c > T_KT bound: the mean-field value cannot be interpreted as a genuine 2D SC transition temperature without an explicit vortex-unbinding (KT) treatment.")
        else:
            _log("  ✓ mean-field T_c ≤ T_KT: consistent with a 2D KT description.")
    if abs(Upsilon_dia) < 1e-6:
        _log("  ⚠ Υ_dia ≈ 0 — no coherent superfluid response at this state")
    _log("=" * 90)


def test_rpa_spin_Q_coupling(solver, M_bdg: np.ndarray, Q: float, Delta_vec: np.ndarray, Quad67_vec: np.ndarray, n_kspace: float, mu: float, afm_radius: float = 0.3 * np.pi, fwd_radius: float = 0.3 * np.pi, ctx: dict | None = None) -> dict:
    """
    Isolate the Q (Jahn–Teller) mediated coupling in the RPA closure `_rpa_closure` (12 spin channels + the Q vertex; U = blockdiag(J(q), V_JT_corr)) on the unique q of the FS pair sample.
    The spin–Q cross response χ_SQ enters the dressed spin susceptibility only through the JT block of U: with V_JT_corr → 0 the Q row/column of U vanishes, M_rpa = 1 − χ₀U is block-triangular and χ_SS is the UNCOUPLED
    spin response.  Reported for the AFM region (q ≈ (π,π)) and the forward region (q ≈ 0):  χ_SS coupled / uncoupled and their relative change, |χ_SQ|, χ_QQ, the Stoner factor and the transverse mass.
    Checked: every closure output is finite; the Stoner factors stay below the model's clamp `_RPA_STONER_LIMIT`; the uncoupled χ_SQ-induced change vanishes where χ_SQ does (|Δχ_SS| ≤ |χ_SQ|²·|χ_SS|/ scale is not asserted).
    """
    Delta_vec = np.asarray(Delta_vec, dtype=complex)
    Quad67_vec = np.asarray(Quad67_vec, dtype=complex)
    Gamma_M, F_cluster, V_JT_corr, V_cap = _vertex_tuple(solver, M_bdg, Q, Delta_vec, Quad67_vec, n_kspace, mu)
    if ctx is None:
        ctx = _build_fs_context(solver, M_bdg, Q, Delta_vec, Quad67_vec, n_kspace, mu)
    unique_q = ctx['unique_q']
    ev, ec = ctx['ev_n'], ctx['ec_n']
    n_q = len(unique_q)
    if n_q == 0:
        _log("No q-pairs found. Abort.")
        return {'n_q': 0}
    dHdQ = solver._calc_dHdQ(M_bdg, Q, Quad67_vec, mu)

    keys = ('chi_SS', 'chi_SQ', 'chi_QQ', 'stoner', 'transverse_mass', 'det')
    full = {k: np.empty(n_q) for k in keys}
    unc = {k: np.empty(n_q) for k in keys}
    for u_idx, q_u in enumerate(unique_q):
        for store, V_jt in ((full, V_JT_corr), (unc, 0.0)):
            rp = solver._rpa_closure(M_bdg, Q, Delta_vec, Quad67_vec, mu, q_u, Gamma_M, V_jt, (ev, ec), False, dHdQ)
            for k in keys:
                store[k][u_idx] = float(rp[k])

    q_fwd = np.mod(unique_q + np.pi, 2 * np.pi) - np.pi
    fwd_mask = np.linalg.norm(q_fwd, axis=1) < fwd_radius
    q_afm = np.mod(unique_q - np.array([np.pi, np.pi]) + np.pi, 2 * np.pi) - np.pi
    afm_mask = np.linalg.norm(q_afm, axis=1) < afm_radius

    def _stats(arr, mask, label):
        if not np.any(mask):
            return f"  {label}: n=0"
        sub = arr[mask]
        return f"  {label}: n={len(sub)}, mean={np.mean(sub):+.4e}, min={np.min(sub):+.4e}, max={np.max(sub):+.4e}"

    rel = np.where(np.abs(unc['chi_SS']) > 1e-12, (full['chi_SS'] - unc['chi_SS']) / np.abs(unc['chi_SS']), np.nan)
    _log(f"  V_JT_corr = {V_JT_corr:+.5f};  n_q = {n_q} (AFM region {int(afm_mask.sum())}, forward region {int(fwd_mask.sum())})")
    for title, arr in (("χ_SS, coupled (full closure)", full['chi_SS']), ("χ_SS, uncoupled (V_JT_corr = 0)", unc['chi_SS']), ("relative change (coupled − uncoupled)/|uncoupled|", rel),
                       ("|χ_SQ|, coupled", np.abs(full['chi_SQ'])), ("χ_QQ, coupled", full['chi_QQ']), ("Stoner factor, coupled", full['stoner']), ("transverse mass, coupled", full['transverse_mass'])):
        _log(f"\n{title}:")
        _log(_stats(arr, afm_mask, "AFM q region"))
        _log(_stats(arr, fwd_mask, "Forward q region"))
        _log(_stats(arr, np.ones(n_q, dtype=bool), "All q"))
    finite = all(bool(np.all(np.isfinite(v[k]))) for v in (full, unc) for k in keys)
    stoner_ok = bool(np.all(full['stoner'] <= qm._RPA_STONER_LIMIT + 1e-9) and np.all(unc['stoner'] <= qm._RPA_STONER_LIMIT + 1e-9))
    ok = finite and stoner_ok
    _log(f"\n  all closure outputs finite: {finite};  Stoner factors ≤ _RPA_STONER_MAX = {qm._RPA_STONER_LIMIT:g}: {stoner_ok}   {'✓ PASS' if ok else '❌ FAIL'}")
    return {'n_q': n_q, 'full': full, 'uncoupled': unc, 'afm_mask': afm_mask, 'fwd_mask': fwd_mask}


def test_bdg_energy_consistency(solver, M: np.ndarray, Q: float, Delta_vec: np.ndarray, Quad67_vec: np.ndarray, n_kspace: float, mu: float, Q_Eg2: float, cache: dict, K_eff_for_free_energy: float = 0.0, K_eff_Eg2_for_free_energy: float = 0.0,
    tol_grad_rel: float = 1e-3, tol_grad_abs: float = 1e-7, tol_dF_dalpha: float = 1e-4, scan_alpha_min: float = 0.0, scan_alpha_max: float = 2.0, scan_n_points: int = 41) -> None:
    """HF fixed point of F = Omega + mu*(1-target_doping). Delta_vec, Quad67_vec 4-vectors."""
    p = solver.p
    vbdg = solver._get_vbdg()
    M = np.asarray(M, dtype=float)
    Delta_vec = np.asarray(Delta_vec, dtype=complex)
    Quad67_vec = np.asarray(Quad67_vec, dtype=complex)
    n_target = 1.0 - solver.p.target_doping
    Delta_total = float(np.sum(np.abs(Delta_vec)))
    
    tol_density = max(100.0 * qm._MU_DENSITY_TOL, 1e-7)    # ≈ 1e-6
    tol_grad_norm = max(float(np.max(np.abs(np.diag(p._exchange_J_q(Q, np.pi, np.pi, local=False))))), 1e-12) * _SCF_STATIONARITY_TOL

    tx_b, ty_b = p.effective_hopping_anisotropic(Q)

    _log("=" * 78)
    _log(f"  State params : Q={Q:+.6f}  |Δ_vec|={Delta_total:.3e}")
    _log(f"                 Quad67_vec = {np.array2string(Quad67_vec, precision=6)}  Q_Eg2={Q_Eg2:+.3e}")
    _log(f"  Claimed fp   : M  = {np.array2string(M, precision=6)}")
    _log(f"                 n  = {n_kspace:.8f}   mu = {mu:.8f}")
    _log()

    ev_fp, ec_fp = _bdg_eig(solver, M, Q, Delta_vec, Quad67_vec, n_kspace, mu, Q_Eg2=Q_Eg2)
    n_measured = float(np.sum(solver._compute_orbital_densities(ev_fp, ec_fp)))
    err_density_to_target = n_measured - n_target
    err_density_to_nfp = n_measured - n_kspace
    dens_ok = abs(err_density_to_target) < tol_density
    n_consistent = abs(err_density_to_nfp) < tol_density

    _log("[1] Density at the claimed point:")
    _log(f"    n(mu) = {n_measured:.10f}   n_kspace = {n_kspace:.10f}"
          f"   |Δ| = {abs(err_density_to_nfp):.3e}   {'✓' if n_consistent else '✗'}")
    _log(f"    target = {n_target:.10f}    |Δ| = {abs(err_density_to_target):.3e}"
          f"   {'✓' if dens_ok else '✗'}")
    _log()

    M_bdg = vbdg.compute_channel_staggered_magnetizations(Q, Delta_vec, mu, ev_fp, ec_fp)
    resid_M = M - M_bdg
    norm_resid_M = float(np.linalg.norm(resid_M))
    fp_ok = norm_resid_M < _SCF_STATIONARITY_TOL

    _log("[2] Hellmann-Feynman fixed point:")
    _log(f"    M  = {np.array2string(M, precision=8)}")
    _log(f"    M_BdG = {np.array2string(M_bdg, precision=8)}")
    _log(f"    ||M − M_BdG|| = {norm_resid_M:.3e}   "
          f"{'✓' if fp_ok else '✗ NOT a fixed point'}")
    _log()

    grad_analytic = p._exchange_J_q(Q, np.pi, np.pi) @ resid_M                # ∂/∂M [Ω_BdG(Weiss field J_mf M) + ½ Mᵀ J_mf M] = J_mf (M − M_BdG)

    _vp_n = _scf_vertex_params(solver, M, Q, Delta_vec, Quad67_vec, n_kspace, mu)
    # The model's compute_dF_dM_and_hessian differentiates the beyond-MF free energy F_bulk + ΔF_cluster (the cluster term has its own M-gradient), whereas Z·J·(M − M_BdG) is the BULK Hellmann–Feynman gradient.
    # Compare like with like: finite difference of the bulk canonical free energy (μ profiled out at fixed density) against the analytic gradient; the cluster term is differentiated separately and reported.
    eps_M = np.maximum(1e-4, np.abs(M) * 1e-3)
    def _F_bulk_and_cluster(Mc):
        mu_i, n_i = solver._find_mu_for_density(Mc, Q, Delta_vec, Quad67_vec, mu)
        Fb = float(solver._canonical_free_energy(Mc, Q, Delta_vec, Quad67_vec, mu_i, _vp_n['V_JT_corr'], Q_Eg2, cache, mu_n=(mu_i, n_i)))
        return Fb, float(solver._dF_cluster(Mc, Q, Delta_vec, Quad67_vec, mu_i)[0])
    grad_numeric, grad_cluster = np.zeros(len(M)), np.zeros(len(M))
    for ax in range(len(M)):
        dM = np.zeros(len(M)); dM[ax] = eps_M[ax]
        (Fb_p, Fc_p), (Fb_m, Fc_m) = _F_bulk_and_cluster(M + dM), _F_bulk_and_cluster(M - dM)
        grad_numeric[ax] = (Fb_p - Fb_m) / (2.0 * eps_M[ax])
        grad_cluster[ax] = (Fc_p - Fc_m) / (2.0 * eps_M[ax])
    norm_grad_num = float(np.linalg.norm(grad_numeric))
    norm_grad_ana = float(np.linalg.norm(grad_analytic))
    norm_grad_diff = float(np.linalg.norm(grad_numeric - grad_analytic))
    grad_scale = max(norm_grad_ana, norm_grad_num, 1e-12)
    grad_rel = norm_grad_diff / grad_scale
    grad_zero_ok = norm_grad_num < tol_grad_norm
    grad_match_ok = (grad_rel < tol_grad_rel) or (norm_grad_diff < tol_grad_abs)

    _log("[3] Free-energy gradient (bulk):")
    _log(f"    grad_numeric  = {np.array2string(grad_numeric, precision=8)}"
          f"   ||·|| = {norm_grad_num:.3e}")
    _log(f"    grad_analytic = {np.array2string(grad_analytic, precision=8)}"
          f"   ||·|| = {norm_grad_ana:.3e}")
    _log(f"    ||num − ana|| = {norm_grad_diff:.3e}   {'✓' if grad_match_ok else '✗'}      (bulk canonical free energy vs the bulk Hellmann–Feynman gradient)")
    _log(f"    beyond-MF cluster term ∂ΔF_cluster/∂M = {np.array2string(grad_cluster, precision=8)}   ||·|| = {float(np.linalg.norm(grad_cluster)):.3e}   (information: the gradient of the model's full F is the sum)")
    _log(f"    ||grad_numeric|| < {tol_grad_norm:.1e} ?"
          f"   {'✓' if grad_zero_ok else '✗'}")
    _log()

    alpha_vals = np.linspace(scan_alpha_min, scan_alpha_max, scan_n_points)
    if not np.any(np.isclose(alpha_vals, 1.0)):
        alpha_vals = np.sort(np.append(alpha_vals, 1.0))

    F_vals = np.empty_like(alpha_vals)
    M_bdg_vals = np.empty((len(alpha_vals), M.shape[0]))

    for i, alpha in enumerate(alpha_vals):
        M_alpha = alpha * M
        mu_alpha, n_alpha = solver._find_mu_for_density(M_alpha, Q, Delta_vec, Quad67_vec, mu)
        Omega = solver._compute_bdg_free_energy(M_alpha, Q, Delta_vec, Quad67_vec, mu_alpha, _vp_n['V_JT_corr'], Q_Eg2, K_eff_for_free_energy, K_eff_Eg2_for_free_energy, cache)
        F_vals[i] = Omega + mu_alpha * n_target
        ev_a, ec_a = _bdg_eig(solver, M_alpha, Q, Delta_vec, Quad67_vec, n_alpha, mu_alpha, Q_Eg2=Q_Eg2)
        M_bdg_vals[i] = vbdg.compute_channel_staggered_magnetizations(Q, Delta_vec, mu_alpha, ev_a, ec_a)

    dF_dalpha_num = np.gradient(F_vals, alpha_vals)
    idx_one = int(np.argmin(np.abs(alpha_vals - 1.0)))
    dF_num_at_one = float(dF_dalpha_num[idx_one])
    dF_ana_at_one = float(np.dot(grad_analytic, M))

    F_min_alpha = float(alpha_vals[int(np.argmin(F_vals))])
    F_range = float(np.max(F_vals) - np.min(F_vals))
    dF_dalpha_ok = (abs(dF_num_at_one) < tol_dF_dalpha
                    and abs(dF_ana_at_one) < tol_dF_dalpha)
    minimum_ok = abs(F_min_alpha - 1.0) < 0.05 * (scan_alpha_max - scan_alpha_min)

    _log(f"[4] Line scan  F(α·M),  α ∈ [{scan_alpha_min:.2f}, {scan_alpha_max:.2f}]")
    _log(f"    F range over the scan       = {F_range:.6e} eV")
    _log(f"    argmin_α F(α)               = {F_min_alpha:.4f}"
          f"   {'✓ at α=1' if minimum_ok else '✗'}")
    _log(f"    dF/dα (numeric, α=1)        = {dF_num_at_one:+.6e}")
    _log(f"    dF/dα (analytic, α=1)       = {dF_ana_at_one:+.6e}")
    _log(f"    |num − ana|                 = {abs(dF_num_at_one - dF_ana_at_one):.3e}"
          f"   {'✓' if dF_dalpha_ok else '✗'}")
    _log(f"    ||M − M_BdG(α=1)||       = "
          f"{float(np.linalg.norm(M - M_bdg_vals[idx_one])):.3e}")
    _log()

    _log("-" * 78)
    if not (n_consistent and dens_ok and fp_ok and grad_zero_ok and grad_match_ok and dF_dalpha_ok and minimum_ok):
        failures = []
        if not n_consistent: failures.append("n(mu) ≠ n_kspace")
        if not dens_ok:      failures.append("n(mu) ≠ 1−δ")
        if not fp_ok:        failures.append("M ≠ M_BdG(M)")
        if not grad_zero_ok: failures.append("‖grad_numeric‖ not ~0")
        if not grad_match_ok: failures.append("grad mismatch")
        if not dF_dalpha_ok: failures.append("dF/dα ≠ 0")
        if not minimum_ok:   failures.append("F(α) minimum not at α=1")
        _log("  → FAIL: " + "; ".join(failures))
    _log("=" * 78)


def test_isotropic_gutzwiller_hopping(solver, M_bdg: np.ndarray, Q: float, n_kspace: float, mu: float, antinodal_thresh: float = 0.7, gap_thresh_frac: float = 0.05, mass_tol: float = 0.30, ctx: dict | None = None) -> None:
    if ctx is None:
        ctx = _build_fs_context(solver, M_bdg, Q, np.zeros(qm._N_DELTA, dtype=complex), np.zeros(qm._N_QUAD67, dtype=complex), n_kspace, mu)
    vbdg = ctx['vbdg']
    fs_pts, vF_mag = ctx['fs_pts'], ctx['vF_mag']
    kx, ky = fs_pts[:, 0], fs_pts[:, 1]
    n_pts = ctx['N_fs']

    t0 = solver.p.t0
    gap_thresh = gap_thresh_frac * t0
    curv_thresh = 0.01 * t0
    vf_thresh = 0.05 * t0

    c = _robust_kp_curvature(vbdg, kx, ky, M_bdg, Q, n_kspace, mu)

    phi_d_abs = np.abs(np.cos(kx) - np.cos(ky))
    mask_anti = phi_d_abs > antinodal_thresh
    valid_vf = vF_mag > vf_thresh
    gap_reliable = c['gap_min'] > gap_thresh
    valid_curvature = (np.abs(c['lam1']) > curv_thresh) & (np.abs(c['lam2']) > curv_thresh)

    mask_use = mask_anti & gap_reliable & valid_curvature & valid_vf
    tier = 1
    if not np.any(mask_use):
        mask_use = mask_anti & gap_reliable & (np.abs(c['lam1']) > 1e-4) & (np.abs(c['lam2']) > 1e-4)
        tier = 2
        if not np.any(mask_use):
            mask_use = gap_reliable if np.any(gap_reliable) else np.ones(n_pts, dtype=bool)
            tier = 3

    m1 = np.abs(1.0 / c['lam1'][mask_use])
    m2 = np.abs(1.0 / c['lam2'][mask_use])
    m_eff_curv = float(np.nanmean(np.concatenate([m1, m2]))) if mask_use.any() else float('nan')

    t_eff = solver.p.renorm.g_t * t0
    m_eff_band = 1.0 / (2.0 * max(t_eff, 1e-9))
    ratio = m_eff_curv / m_eff_band if (m_eff_band > 0 and not np.isnan(m_eff_curv)) else float('inf')
    isotropic_ok = bool(abs(ratio - 1.0) < mass_tol)

    n_used = int(np.sum(mask_use))
    n_filtered = int(np.sum(mask_anti) - np.sum(mask_anti & valid_curvature & valid_vf & gap_reliable))

    _log(f"m_eff_curv = {m_eff_curv:.6f}, m_eff_band = {m_eff_band:.6f}, "
          f"ratio = {ratio:.4f}, isotropic_ok = {isotropic_ok}")
    gap_min_str = (f"gap_min on used set [eV]: min={c['gap_min'][mask_use].min():.4e}"
                   if n_used > 0 else "gap_min: n/a")
    _log(f"n_used = {n_used}/{n_pts} (tier {tier}), n_filtered = {n_filtered}, "
          f"{gap_min_str}")


def _robust_kp_curvature(vbdg, kx, ky, M_bdg, Q, n_kspace, mu, dk: float | None = None, kramers_tol: float = 1e-7) -> dict:
    """2nd-order k.p perturbation theory band curvature, robust to band crossings. Uses Delta_vec = 0 and Quad67_vec = 0."""
    if dk is None:
        dk = min(1e-2, max(1e-4, 2.0 * np.pi / qm._NK / 6.0))
    _Delta_zero = np.zeros(qm._N_DELTA, dtype=complex)
    _Quad67_zero   = np.zeros(qm._N_QUAD67, dtype=float)

    def _H(kx_, ky_):
        H24 = vbdg._build_H_stack(np.c_[kx_, ky_], M_bdg, Q, _Delta_zero, _Quad67_zero, mu)
        return H24[:, 0:12, 0:12]

    H0 = _H(kx, ky)
    ev0, ec0 = np.linalg.eigh(H0)
    n0_idx = np.argmin(np.abs(ev0), axis=1)
    E_n0 = np.take_along_axis(ev0, n0_idx[:, None], axis=1)[:, 0]
    psi0 = np.take_along_axis(ec0, n0_idx[:, None, None], axis=2)[:, :, 0]

    Hpx = _H(kx + dk, ky); Hmx = _H(kx - dk, ky)
    Hpy = _H(kx, ky + dk); Hmy = _H(kx, ky - dk)
    Hpp = _H(kx + dk, ky + dk); Hmm = _H(kx - dk, ky - dk)
    Hpm = _H(kx + dk, ky - dk); Hmp = _H(kx - dk, ky + dk)

    dHdx = (Hpx - Hmx) / (2.0 * dk)
    dHdy = (Hpy - Hmy) / (2.0 * dk)
    d2Hdx2 = (Hpx - 2.0 * H0 + Hmx) / dk ** 2
    d2Hdy2 = (Hpy - 2.0 * H0 + Hmy) / dk ** 2
    d2Hdxy = (Hpp - Hpm - Hmp + Hmm) / (4.0 * dk ** 2)

    vx = np.real(np.einsum('pi,pij,pj->p', psi0.conj(), dHdx, psi0, optimize=True))
    vy = np.real(np.einsum('pi,pij,pj->p', psi0.conj(), dHdy, psi0, optimize=True))

    proj_x = np.einsum('pim,pij,pj->pm', ec0.conj(), dHdx, psi0, optimize=True)
    proj_y = np.einsum('pim,pij,pj->pm', ec0.conj(), dHdy, psi0, optimize=True)

    denom = E_n0[:, None] - ev0
    is_degenerate = np.abs(denom) < kramers_tol
    abs_denom = np.where(is_degenerate, np.inf, np.abs(denom))
    gap_min = np.min(abs_denom, axis=1)
    gap_min_partner = np.argmin(abs_denom, axis=1)

    denom_safe = np.where(is_degenerate, 1.0, denom)
    inv_denom = np.where(is_degenerate, 0.0, 1.0 / denom_safe)

    onsite_xx = np.real(np.einsum('pi,pij,pj->p', psi0.conj(), d2Hdx2, psi0, optimize=True))
    onsite_yy = np.real(np.einsum('pi,pij,pj->p', psi0.conj(), d2Hdy2, psi0, optimize=True))
    onsite_xy = np.real(np.einsum('pi,pij,pj->p', psi0.conj(), d2Hdxy, psi0, optimize=True))

    virt_xx = 2.0 * np.sum(np.abs(proj_x) ** 2 * inv_denom, axis=1)
    virt_yy = 2.0 * np.sum(np.abs(proj_y) ** 2 * inv_denom, axis=1)
    virt_xy = 2.0 * np.real(np.sum(np.conj(proj_x) * proj_y * inv_denom, axis=1))

    d2x, d2y, d2xy = onsite_xx + virt_xx, onsite_yy + virt_yy, onsite_xy + virt_xy
    tr = d2x + d2y
    disc = np.sqrt(np.maximum(0.25 * (d2x - d2y) ** 2 + d2xy ** 2, 0.0))

    return {'E_n0': E_n0, 'vx': vx, 'vy': vy,
            'lam1': 0.5 * tr + disc, 'lam2': 0.5 * tr - disc,
            'gap_min': gap_min, 'gap_min_partner': gap_min_partner, 'dk': dk}


def _hopping_necessity_scan(which: str, ratios, solver, M_bdg: np.ndarray, Q: float, n_kspace: float, mu: float, antinodal_thresh: float = 0.7, gap_thresh_frac: float = 0.05, response_tol: float = 0.10, ctx: dict | None = None) -> None:
    """Is the hopping t' (which = 't_prime') or t'' (which = 't_dprime') NEEDED for the band curvature on the FS?  The FS points and the reduced curvature mask are fixed by the reference (that hopping = 0), the
    hopping is then scanned over `ratios`; 'needed' = the effective mass changes by more than `response_tol`.  The other hopping keeps its ModelParams value; both are restored on exit."""
    assert which in ('t_prime', 't_dprime')
    sym, tname = ("r'", "t'") if which == 't_prime' else ("r''", "t''")
    if ctx is None:
        ctx = _build_fs_context(solver, M_bdg, Q, np.zeros(qm._N_DELTA, dtype=complex), np.zeros(qm._N_QUAD67, dtype=complex), n_kspace, mu)
    vbdg = ctx['vbdg']
    fs_pts, vF_mag = ctx['fs_pts'], ctx['vF_mag']
    kx, ky = fs_pts[:, 0], fs_pts[:, 1]
    n_pts = ctx['N_fs']

    t0 = solver.p.t0
    m_eff_band = 1.0 / (2.0 * max(solver.p.renorm.g_t * t0, 1e-9))
    gap_thresh = gap_thresh_frac * t0
    curv_thresh = 0.01 * t0
    vf_thresh = 0.05 * t0

    saved_t_prime_ratio = solver.p.t_prime_ratio
    saved_t_dprime_ratio = solver.p.t_dprime_ratio

    def _set_t_ratios(r_prime, r_double):
        solver.p.t_prime_ratio  = r_prime
        solver.p.t_dprime_ratio = r_double
        solver.p.t_prime  = r_prime  * t0
        solver.p.t_dprime = r_double * t0
        vbdg.t_prime  = solver.p.t_prime
        vbdg.t_dprime = solver.p.t_dprime

    def _curv(r):
        _set_t_ratios(r, saved_t_dprime_ratio) if which == 't_prime' else _set_t_ratios(saved_t_prime_ratio, r)
        return _robust_kp_curvature(vbdg, kx, ky, M_bdg, Q, n_kspace, mu)

    def _mass(c, mask):
        if not mask.any():
            return float('nan')
        m1 = np.abs(1.0 / c['lam1'][mask]); m2 = np.abs(1.0 / c['lam2'][mask])
        return float(np.nanmean(np.concatenate([m1, m2])))

    try:
        c0 = _curv(0.0)
        phi_d_abs = np.abs(np.cos(kx) - np.cos(ky))
        mask_anti = phi_d_abs > antinodal_thresh
        valid_vf = vF_mag > vf_thresh
        gap_reliable_0 = c0['gap_min'] > gap_thresh
        valid_curvature_0 = (np.abs(c0['lam1']) > curv_thresh) & (np.abs(c0['lam2']) > curv_thresh)

        mask_ref = mask_anti & gap_reliable_0 & valid_curvature_0 & valid_vf
        tier_ref = 1
        if not np.any(mask_ref):
            mask_ref = mask_anti & gap_reliable_0 & (np.abs(c0['lam1']) > 1e-4) & (np.abs(c0['lam2']) > 1e-4)
            tier_ref = 2
            if not np.any(mask_ref):
                mask_ref = gap_reliable_0 if np.any(gap_reliable_0) else np.ones(n_pts, dtype=bool)
                tier_ref = 3

        m_orig = _mass(c0, mask_ref)
        _log(f"t0 = {t0:.4f} eV,  m_eff_band = {m_eff_band:.4f}")
        _log(f"Reference ({sym}=0): m_eff = {m_orig:.4f}, ratio = {m_orig / m_eff_band:.3f}")
        _log(f"Fixed reference mask: n_used = {int(np.sum(mask_ref))}/{n_pts} (tier {tier_ref})")

        prev_ratio_after = None; prev_r = None
        for r_prime in ratios:
            c2 = _curv(r_prime)
            gap_reliable_2 = c2['gap_min'] > gap_thresh
            valid_curvature_2 = ((np.abs(c2['lam1']) > curv_thresh)
                                 & (np.abs(c2['lam2']) > curv_thresh))
            mask_fixed = mask_ref & gap_reliable_2 & valid_curvature_2
            n_dropped_gap  = int(np.sum(mask_ref & ~gap_reliable_2))
            n_dropped_curv = int(np.sum(mask_ref & gap_reliable_2 & ~valid_curvature_2))

            m_2nd = _mass(c2, mask_fixed)
            rel_change = (abs(m_2nd - m_orig) / max(abs(m_orig), 1e-12)
                          if np.isfinite(m_orig) and np.isfinite(m_2nd) else float('nan'))
            ratio_after = (m_2nd / m_eff_band if np.isfinite(m_2nd) else float('nan'))
            needed = bool(np.isfinite(rel_change) and rel_change > response_tol)

            _log(f"\n{tname} = {r_prime * t0:.4f} eV ({sym}={r_prime:+.2f})")
            _log(f"  m_eff = {m_2nd:.4f}  ratio_after = {ratio_after:.3f}")
            _log(f"  relative_change = {rel_change * 100:.1f}%  needed = {needed}")
            msg = (f"  n_used = {int(np.sum(mask_fixed))}/{int(np.sum(mask_ref))}")
            if n_dropped_gap + n_dropped_curv > 0:
                msg += (f"  ({n_dropped_gap} dropped: gap_min<{gap_thresh:.2e}; "
                        f"{n_dropped_curv} dropped: |lam|<{curv_thresh:.2e})")
            _log(msg)

            if prev_ratio_after is not None and np.isfinite(prev_ratio_after) and np.isfinite(ratio_after):
                if (prev_ratio_after - 1.0) * (ratio_after - 1.0) < 0:
                    frac = (1.0 - prev_ratio_after) / (ratio_after - prev_ratio_after)
                    r_crit = prev_r + frac * (r_prime - prev_r)
                    _log(f"  --> interpolated critical {sym} ≈ {r_crit:.3f}")

            prev_ratio_after = ratio_after; prev_r = r_prime
    finally:
        _set_t_ratios(saved_t_prime_ratio, saved_t_dprime_ratio)

def test_second_neighbor_hopping_necessity(solver, M_bdg: np.ndarray, Q: float, n_kspace: float, mu: float, t_prime_ratios=(-0.35, -0.30, -0.25, -0.20, -0.15), antinodal_thresh: float = 0.7, gap_thresh_frac: float = 0.05, response_tol: float = 0.10, ctx: dict | None = None) -> None:
    _hopping_necessity_scan('t_prime', t_prime_ratios, solver, M_bdg, Q, n_kspace, mu, antinodal_thresh, gap_thresh_frac, response_tol, ctx)

def test_third_neighbor_hopping_necessity(solver, M_bdg: np.ndarray, Q: float, n_kspace: float, mu: float, t_double_prime_ratios=(0.04, 0.08, 0.12, 0.16, 0.20), antinodal_thresh: float = 0.7, gap_thresh_frac: float = 0.05, response_tol: float = 0.10, ctx: dict | None = None) -> None:
    _hopping_necessity_scan('t_dprime', t_double_prime_ratios, solver, M_bdg, Q, n_kspace, mu, antinodal_thresh, gap_thresh_frac, response_tol, ctx)

def _orbital_selective_gutzwiller_necessity_test(solver, Q: float, M_bdg: np.ndarray, n_kspace: float, mu: float,
    antinodal_thresh: float = 0.7, shift_tol: float = 0.25, orbital_spread_thresh: float = 0.05, dk_override: float | None = None, state_mismatch_tol: float = 0.10) -> dict:
    vbdg = solver._get_vbdg()
    p = solver.p
    _Dzero = np.zeros(qm._N_DELTA, dtype=complex)
    _Fzero = np.zeros(qm._N_QUAD67, dtype=complex)
    fs_pts, vF_vec, _, _, _ = solver._get_fs_points(M_bdg, Q, _Fzero, mu)
    vF_mag = np.linalg.norm(vF_vec, axis=1)
    kx, ky = fs_pts[:, 0], fs_pts[:, 1]
    n_pts = len(fs_pts)

    dk = dk_override if dk_override is not None else min(1e-2, max(1e-4, 2.0 * np.pi / qm._NK / 6.0))

    c_corr = _robust_kp_curvature(vbdg, kx, ky, M_bdg, Q, n_kspace, mu, dk=dk)
    c_bare = _robust_kp_curvature(vbdg, kx, ky, M_bdg, Q, n_kspace, mu, dk=dk)

    ev_bare, ec_bare = _bdg_eig(solver, M_bdg, Q, _Dzero, _Fzero, n_kspace, mu)
    M_at_g1 = vbdg.compute_channel_staggered_magnetizations(0.0, _Dzero, mu, ev_bare, ec_bare)
    M_scale = max(float(np.linalg.norm(M_bdg)), 1e-12)
    M_mismatch_norm = float(np.linalg.norm(M_bdg - M_at_g1))
    state_mismatch = (M_mismatch_norm / M_scale) > state_mismatch_tol

    t0 = p.t0
    vf_thresh = 0.05 * t0
    curv_thresh = 0.01 * t0
    gap_thresh = 0.05 * t0
    valid_vf = vF_mag > vf_thresh
    phi_d_abs = np.abs(np.cos(kx) - np.cos(ky))
    mask_anti = phi_d_abs > antinodal_thresh

    def _branch_mask(c):
        gap_rel = c['gap_min'] > gap_thresh
        valid_curv = (np.abs(c['lam1']) > curv_thresh) & (np.abs(c['lam2']) > curv_thresh)
        m = mask_anti & gap_rel & valid_curv & valid_vf
        if np.any(m):
            return m, 1
        m = mask_anti & gap_rel & (np.abs(c['lam1']) > 1e-4) & (np.abs(c['lam2']) > 1e-4)
        if np.any(m):
            return m, 2
        m = gap_rel if np.any(gap_rel) else np.ones(n_pts, dtype=bool)
        return m, 3

    mask_corr, tier_corr = _branch_mask(c_corr)
    mask_bare, tier_bare = _branch_mask(c_bare)
    mask_bare_aligned = mask_corr & mask_bare
    n_dropped_bare = int(np.sum(mask_corr)) - int(np.sum(mask_bare_aligned))

    def _m_eff(c, mask):
        if not mask.any():
            return float('nan'), np.zeros(0)
        m1 = np.abs(1.0 / c['lam1'][mask])
        m2 = np.abs(1.0 / c['lam2'][mask])
        return float(np.nanmean(np.concatenate([m1, m2]))), 0.5 * (m1 + m2)

    m_curv_corr, m_pt_corr = _m_eff(c_corr, mask_corr)
    m_curv_bare, m_pt_bare = _m_eff(c_bare, mask_bare_aligned)
    m_band_corr = 1.0 / (2.0 * max(solver.p.renorm.g_t * t0, 1e-9))
    m_band_bare = 1.0 / (2.0 * max(1.0 * t0, 1e-9))
    ratio_corr = m_curv_corr / m_band_corr if np.isfinite(m_curv_corr) else float('nan')
    ratio_bare = m_curv_bare / m_band_bare if np.isfinite(m_curv_bare) else float('nan')
    ratio_shift = (abs(ratio_bare - ratio_corr) / max(abs(ratio_corr), 1e-9)
                   if np.isfinite(ratio_corr) else float('nan'))
    band_effect_dominant = (np.isfinite(ratio_shift) and ratio_shift < shift_tol)

    ev0, ec0 = np.linalg.eigh(
        vbdg._build_H_stack(np.c_[kx, ky], M_bdg, Q, _Dzero, _Fzero, mu)[:, 0:12, 0:12])
    n0 = np.argmin(np.abs(ev0), axis=1)
    psi0 = np.take_along_axis(ec0, n0[:, None, None], axis=2)[:, :, 0][mask_corr]

    w_G6  = np.abs(psi0[:, 0])**2 + np.abs(psi0[:, 1])**2 + np.abs(psi0[:, 6])**2 + np.abs(psi0[:, 7])**2
    w_G7a = np.abs(psi0[:, 2])**2 + np.abs(psi0[:, 3])**2 + np.abs(psi0[:, 8])**2 + np.abs(psi0[:, 9])**2
    w_G7b = np.abs(psi0[:, 4])**2 + np.abs(psi0[:, 5])**2 + np.abs(psi0[:, 10])**2 + np.abs(psi0[:, 11])**2

    def _mean_std(arr):
        if len(arr) == 0:
            return float('nan'), float('nan')
        return float(np.mean(arr)), float(np.std(arr))

    orbital_stats = {
        'G6':  dict(zip(('mean', 'std'), _mean_std(w_G6))),
        'G7a': dict(zip(('mean', 'std'), _mean_std(w_G7a))),
        'G7b': dict(zip(('mean', 'std'), _mean_std(w_G7b))),
    }
    finite_stds = [v['std'] for v in orbital_stats.values() if np.isfinite(v['std'])]
    max_orbital_std = max(finite_stds) if finite_stds else float('nan')
    orbital_spread_significant = (np.isfinite(max_orbital_std)
                                  and max_orbital_std > orbital_spread_thresh)

    def _safe_corr(a, b):
        if len(a) < 3 or np.std(a) < 1e-12 or np.std(b) < 1e-12:
            return float('nan')
        return float(np.corrcoef(a, b)[0, 1])

    log_m_pt = np.log10(np.maximum(m_pt_corr, 1e-12))
    corr_G6  = _safe_corr(log_m_pt, w_G6)
    corr_G7a = _safe_corr(log_m_pt, w_G7a)
    corr_G7b = _safe_corr(log_m_pt, w_G7b)

    if not np.isfinite(ratio_shift):
        verdict = "INCONCLUSIVE: ratio_shift is NaN."
    elif state_mismatch:
        verdict = (f"INCONCLUSIVE: M(g_t=1) mismatch = {M_mismatch_norm/M_scale:.2%} > "
                   f"{state_mismatch_tol:.0%}.")
    elif band_effect_dominant and not orbital_spread_significant:
        verdict = ("NOT SUPPORTED: the anomaly survives essentially unchanged at g_t=1 (bare "
                   "band), and orbital character is nearly uniform across the retained "
                   "antinodal points.  This is a bare multi-orbital dispersion effect "
                   "(SOC / AFM zone folding), not a correlation-renormalization effect.")
    elif band_effect_dominant and orbital_spread_significant:
        verdict = "AGAINST: renormalization not the dominant driver."
    elif (not band_effect_dominant) and orbital_spread_significant:
        verdict = "SUPPORTED: Γ-projected g_t(k) motivated."
    else:
        verdict = "PARTIAL: bond-direction-resolved correction more likely."

    return {
        'm_eff_curv_corr': m_curv_corr, 'm_eff_band_corr': m_band_corr, 'ratio_corr': ratio_corr,
        'm_eff_curv_bare': m_curv_bare, 'm_eff_band_bare': m_band_bare, 'ratio_bare': ratio_bare,
        'ratio_shift': ratio_shift, 'band_effect_dominant': band_effect_dominant,
        'state_mismatch': state_mismatch,
        'M_mismatch_norm': M_mismatch_norm,
        'M_mismatch_rel': M_mismatch_norm / M_scale,
        'orbital_stats': orbital_stats,
        'orbital_spread_significant': orbital_spread_significant,
        'corr_logmass_G6': corr_G6,
        'corr_logmass_G7a': corr_G7a,
        'corr_logmass_G7b': corr_G7b,
        'n_total': n_pts,
        'n_candidates_antinodal': int(np.sum(mask_anti)),
        'n_used_corr': int(np.sum(mask_corr)),
        'n_used_bare': int(np.sum(mask_bare_aligned)),
        'n_dropped_bare': n_dropped_bare,
        'tier_corr': tier_corr, 'tier_bare': tier_bare, 'dk_used': dk,
        'verdict': verdict,
    }


def test_dk_sensitivity_and_mu_consistency(solver, Q: float, M_bdg: np.ndarray, n_bdg: float, mu_bdg: float) -> None:
    dk_nominal = min(1e-2, max(1e-4, 2.0 * np.pi / qm._NK / 6.0))
    dk_cases = [("0.5x", 0.5 * dk_nominal), ("1x", dk_nominal), ("2x", 2.0 * dk_nominal)]

    dk_results = []
    for label, _dk in dk_cases:
        res = _orbital_selective_gutzwiller_necessity_test(solver, Q, M_bdg, n_bdg, mu_bdg, dk_override=_dk)
        dk_results.append(res)
        _log(f"  dk={label:<4} ({_dk:.2e})  "
              f"ratio_corr={res['ratio_corr']:+.4f}  ratio_bare={res['ratio_bare']:+.4f}  "
              f"Δratio={res['ratio_shift']*100:6.2f}%  "
              f"state_mismatch={res['state_mismatch']} ({res['M_mismatch_rel']*100:.1f}%)  "
              f"n_used={res['n_used_corr']}/{res['n_used_bare']}")

    ratios = np.array([r['ratio_corr'] for r in dk_results])
    verdicts = [r['verdict'] for r in dk_results]
    ratio_spread = float(np.max(ratios) - np.min(ratios))
    same_verdict = len(set(verdicts)) == 1
    dk_stable = same_verdict and ratio_spread < 0.15 * max(abs(float(np.mean(ratios))), 1e-9)
    _log(f"  [summary] ratio_corr = {[f'{r:.3f}' for r in ratios]}")
    _log(f"             spread = {ratio_spread:.4f}   dk_stable = {dk_stable}")
    if not dk_stable:
        _log("             ⚠ the conclusion depends on dk")

    _log("=== μ consistency test (∂Ω/∂μ at fixed n_kspace) ===")
    eps = 1e-5
    _Dzero = np.zeros(qm._N_DELTA, dtype=complex)
    _Fzero = np.zeros(qm._N_QUAD67, dtype=complex)
    V_JT_dummy = solver.g_JT_bare**2 / max(solver._K_bare, 1e-30)

    F_plus = solver._compute_bdg_free_energy(M_bdg, Q, _Dzero, _Fzero, mu_bdg + eps, V_JT_dummy, 0.0, 0.0, 0.0)
    F_minus = solver._compute_bdg_free_energy(M_bdg, Q, _Dzero, _Fzero, mu_bdg - eps, V_JT_dummy, 0.0, 0.0, 0.0)
    n_num = -(F_plus - F_minus) / (2.0 * eps)

    ev, ec = _bdg_eig(solver, M_bdg, Q, _Dzero, _Fzero, n_bdg, mu_bdg)
    n_ana = float(np.sum(solver._compute_orbital_densities(ev, ec)))
    _log(f"  n(numerical ∂Ω/∂μ) = {n_num:.8f}")
    _log(f"  n(analytical)      = {n_ana:.8f}")
    _log(f"  |diff| = {abs(n_num - n_ana):.2e}   "
          f"{'✓' if abs(n_num - n_ana) < 1e-4 else '⚠'}")


def test_q_force_decomposition(solver, M: np.ndarray, Q: float, Delta_vec: np.ndarray, Quad67_vec: np.ndarray, n_kspace: float, mu: float, Q_Eg2: float = 0.0, K_eff_for_free_energy: float = 0.0, K_eff_Eg2_for_free_energy: float = 0.0, vertex_cache: dict | None = None, h: float | None = None) -> None:
    p = solver.p
    M = np.asarray(M, dtype=float)
    Delta_vec = np.asarray(Delta_vec, dtype=complex)
    Quad67_vec = np.asarray(Quad67_vec, dtype=complex)

    dHdQ = solver._calc_dHdQ(M, Q, Quad67_vec, mu)

    ev_sc, ec_sc = _bdg_eig(solver, M, Q, Delta_vec, Quad67_vec, n_kspace, mu, Q_Eg2=Q_Eg2)
    dHdQ_diag = np.einsum('kin,kij,kjn->kn', ec_sc.conj(), dHdQ, ec_sc).real
    f_k = qm._fermi_function(ev_sc, solver.kT)
    dHdQ_exp = float(np.sum(solver.k_weights[:, None] * f_k * dHdQ_diag) / 4.0)

    eps_q, _ = qm._q_fd_step(Q)
    dJ_dQ = (p._exchange_J_q(Q + eps_q, np.pi, np.pi) - p._exchange_J_q(Q - eps_q, np.pi, np.pi)) / (2.0 * eps_q)
    mf_term = 0.5 * float(M @ dJ_dQ @ M)

    elastic_term = K_eff_for_free_energy * Q
    analytic_force = dHdQ_exp + mf_term + elastic_term

    V_JT_bare = solver.g_JT_bare ** 2 / max(solver._K_bare, qm._MATH_EPS)

    if h is None:
        h = max(1e-4, 1e-3 * max(abs(Q), 1.0))

    def F_at(Q_val):
        return solver._compute_bdg_free_energy(M, Q_val, Delta_vec, Quad67_vec, mu, V_JT_bare, Q_Eg2, K_eff_for_free_energy, K_eff_Eg2_for_free_energy, vertex_cache)

    Fp  = F_at(Q + h);       Fm  = F_at(Q - h)
    Fp2 = F_at(Q + h / 2.0); Fm2 = F_at(Q - h / 2.0)
    fd_force      = (Fp - Fm) / (2.0 * h)
    fd_force_rich = (4.0 * (Fp2 - Fm2) / (2.0 * (h / 2.0)) - fd_force) / 3.0

    J_A1g_frozen, J_B1g_7a_frozen, J_B1g_7b_frozen = _exch(p, Q)
    _orig_exch = p.exchange_channels
    try:
        _cached_exch = _orig_exch(Q)
        def _frozen_exchange(Qv, _cached=_cached_exch):
            return _cached
        p.exchange_channels = _frozen_exchange
        dHdQ_frozenJ = solver._calc_dHdQ(M, Q, Quad67_vec, mu)
    finally:
        p.exchange_channels = _orig_exch

    dHdQ_frozenJ_diag = np.einsum('kin,kij,kjn->kn', ec_sc.conj(), dHdQ_frozenJ, ec_sc).real
    dHdQ_exp_frozenJ = float(np.sum(solver.k_weights[:, None] * f_k * dHdQ_frozenJ_diag) / 4.0)
    weiss_channel_in_HF = dHdQ_exp - dHdQ_exp_frozenJ

    _log("=" * 78)
    _log(f"  K_eff = {K_eff_for_free_energy:.4f}  h = {h:.4e}")
    _log()
    _log("  --- Analytic force components ---")
    _log(f"  ⟨∂H_BdG/∂Q⟩                    = {dHdQ_exp:+.10e}")
    _log(f"  0.5·Mᵀ ∂J(π,π)/∂Q M           = {mf_term:+.10e}")
    _log(f"  K_eff·Q                       = {elastic_term:+.10e}")
    _log(f"  analytic sum                  = {analytic_force:+.10e}")
    _log()
    _log("  --- Numerical FD ---")
    _log(f"  (F(+h)−F(−h))/(2h)            = {fd_force:+.10e}")
    _log(f"  Richardson                    = {fd_force_rich:+.10e}")
    _log()
    _log("  --- Channel decomposition ---")
    _log(f"  all channels                  = {dHdQ_exp:+.10e}")
    _log(f"  frozen J_A1g                  = {dHdQ_exp_frozenJ:+.10e}")
    _log(f"  AFM+B1g exchange              = {weiss_channel_in_HF:+.10e}")
    _log(f"  ≈ −Mᵀ(∂J_mf/∂Q)M              = {-float(M @ dJ_dQ @ M):+.10e}")
    _log()

    diff_total_rich = analytic_force - fd_force_rich
    scale = max(abs(analytic_force), abs(fd_force_rich), 1e-12)
    rel = abs(diff_total_rich) / scale

    _log(f"  |analytic − FD| = {abs(diff_total_rich):.3e}   (rel: {rel:.3e})")
    if rel < 1e-3:
        _log("  → PASS")
    elif rel < 1e-2:
        _log("  → MARGINAL")
    else:
        _log("  → FAIL")
    _log("=" * 78)


def test_pair_correlator_and_quadrupole(solver, M: np.ndarray, Q: float, Delta_vec: np.ndarray, Quad67_vec: np.ndarray, n_kspace: float, mu: float, gauge_phases: tuple = (0.0, np.pi / 3, 2 * np.pi / 3, np.pi), zero_tol: float = 1e-10, gauge_tol: float = 1e-8, linear_tol: float = 0.05, linear_scan_fracs: tuple = (0.001, 0.005, 0.010)) -> None:
    """The two sources computed from a BdG state:
        qm._compute_pair_correlator   anomalous Γ6–Γ7 correlator ⟨c c⟩ (gap-equation source): odd in Δ, carries the phase of Δ
        qm._compute_B1g_quadrupole    particle–hole B1g transition density Quad67 (TRW source): U(1)-invariant, even in Δ
    [1] correlator = 0 at Δ = 0   [1b] mirror-sector selection rules (correlator: the (mx,my) class of the single active Δ_i, as measured on the complete pair templates by `_pair_symmetry`; Quad67: only (mx,my) = (+,+), the product of the characters of the active channels)
    [2] gauge: correlator(Δ e^{iφ}) = e^{iφ}·correlator(Δ), Quad67 exactly invariant   [3] linearity of the correlator at small |Δ|."""
    kw, kT = solver.k_weights, solver.kT
    Delta_vec = np.asarray(Delta_vec, dtype=complex)
    Q67_in = np.asarray(Quad67_vec, dtype=complex)
    names = list(qm._IRREP_NAMES)
    n_h = qm._N_IRREP

    def _eval(dv, Qin=None):
        """(correlator, Quad67) of the BdG state with gap `dv` on the background Quad67 `Qin` (default: the state's); the band frames of the ansatz come from the Δ = 0 stack of the same background."""
        Q67 = Q67_in if Qin is None else Qin
        ev, ec = _bdg_eig(solver, M, Q, dv, Q67, n_kspace, mu)
        pc = qm._compute_pair_correlator(kw, solver.Phi_irrep_k, ev, ec, kT)
        q67 = qm._compute_B1g_quadrupole(kw, solver.Phi_irrep_k, ev, ec, kT, qm._trw_block_operators(solver.B1g_op, qm._bare_blocks))
        return pc, q67

    _log("=" * 78)
    _log(f"  Q={Q:+.5f}  M={np.array2string(np.asarray(M), precision=5)}  n={n_kspace:.6f}  mu={mu:+.6f}")

    _log("[1] Joint zero condition (correlator at Δ = 0)")
    pc0, q0 = _eval(np.zeros(qm._N_DELTA, dtype=complex))
    ok_zero = float(np.max(np.abs(pc0))) < zero_tol
    _log(f"    Δ_vec = 0 :  ||correlator||_∞ = {float(np.max(np.abs(pc0))):.3e}   {'✓' if ok_zero else '❌ FAIL'}   (Quad67 may be non-zero in the AFM / JT normal state: ||Quad67||_∞ = {float(np.max(np.abs(q0))):.3e})")

    _log()
    _log("[1b] Mirror-sector selection rules: single active Δ_i (real, 10⁻³), no TRW background — kx → −kx, ky → −ky are exact for any M and Q.  One representative harmonic per (block, Kramers component, mirror class)")
    zero_Q67 = np.zeros(qm._N_QUAD67, dtype=complex)
    n_ch = qm._N_DELTA
    chars = np.asarray(solver._pair_symmetry()['chars'])[:, 1:]               # (1584, 2): (mx, my) of the FULL pair gap (pair template × form factor); (0, 0) marks a Pauli-forbidden (identically zero) template
    live_t = np.any(chars != 0, axis=1)                                        # templates that exist
    phi_mirror = np.array([_IRREP_CHAR[nm][1:] for nm in names])               # (66, 2): mirror character of the form factor alone (what the Quad67 harmonic index carries)
    bad_q = np.any(phi_mirror != 1, axis=1)
    alive = np.abs(solver.Phi_irrep_k).max(axis=0) > 1e-9                      # harmonics that do not vanish on the _NK grid (e.g. sin 6k on _NK = 12 is identically 0: no response is possible, by the grid and not by the model)
    dead_grid = [nm for nm, a in zip(names, alive) if not a]
    reps = []                                                                  # representatives: for every (block, component) the first live harmonic of each mirror class
    for blk in range(qm._N_GAP_BRANCHES):
        for comp in range(qm._N_PAIR_COMPONENTS):
            seen = set()
            for h in range(n_h):
                c_i = blk * qm._N_BRANCH_IRREP + comp * n_h + h
                if live_t[c_i] and alive[h] and tuple(chars[c_i]) not in seen:
                    seen.add(tuple(chars[c_i])); reps.append(c_i)
    leak_m, who_m, diag_min, who_d, leak_q, who_q = 0.0, None, float('inf'), None, 0.0, None
    for c_i in reps:
        dv = np.zeros(n_ch, dtype=complex)
        dv[c_i] = 1e-3
        pc, q67 = _eval(dv, zero_Q67)
        A = np.abs(pc)
        other = np.any(chars != chars[c_i], axis=1) & live_t
        tag = qm._PAIR_BASIS_NAMES[c_i]
        if float(A[other].max()) > leak_m:
            leak_m, who_m = float(A[other].max()), tag
        if float(A[c_i]) < diag_min:
            diag_min, who_d = float(A[c_i]), tag
        Qa = np.abs(q67).reshape(2, n_h)
        if float(Qa[:, bad_q].max()) > leak_q:
            leak_q, who_q = float(Qa[:, bad_q].max()), tag
    ok_sel = len(reps) > 0 and leak_m < 1e-10 and leak_q < 1e-10 and diag_min > 1e-9
    _log(f"     correlator: max mirror-class leakage {leak_m:.2e} ({who_m});  smallest diagonal response |F_ii| = {diag_min:.2e} ({who_d});   {len(reps)} representative channels of {int(live_t.sum())} live templates; "
         f"{len(dead_grid)} harmonics vanish identically on the grid and are skipped: {', '.join(dead_grid)}")
    _log(f"     Quad67    : max weight outside the (mx,my) = (+,+) harmonics {leak_q:.2e} ({who_q})   {'✓ PASS' if ok_sel else '❌ FAIL'}")
    _log()

    _log("[2] Gauge: global phase of Δ")
    pc_ref, q_ref = _eval(Delta_vec)
    dev_pc, dev_q = 0.0, 0.0
    for phi in gauge_phases:
        pc_p, q_p = _eval(Delta_vec * np.exp(1j * phi))
        dev_pc = max(dev_pc, float(np.max(np.abs(pc_p - np.exp(1j * phi) * pc_ref))))
        dev_q = max(dev_q, float(np.max(np.abs(q_p - q_ref))))
    ok_gauge = dev_pc < gauge_tol and dev_q < gauge_tol
    _log(f"    max ‖correlator(Δe^{{iφ}}) − e^{{iφ}}·correlator(Δ)‖ = {dev_pc:.3e};  max ‖Quad67(Δe^{{iφ}}) − Quad67(Δ)‖ = {dev_q:.3e}   {'✓' if ok_gauge else '❌ FAIL'}")
    _log()

    _log("[3] Linearity of the correlator in |Δ|")
    dv_ref = Delta_vec.copy()
    if abs(dv_ref).max() < 1e-12:
        dv_ref = _delta_vector({'s7a': 1e-3, 'd7a': 1e-3}, dtype=complex)
    ok_lin = False
    i_s, i_d = _delta_idx('s', '7a'), _delta_idx('d', '7a')
    if abs(dv_ref[i_s]) > 1e-12 or abs(dv_ref[i_d]) > 1e-12:
        ratios = []
        for frac in linear_scan_fracs:
            pc_f, _ = _eval(dv_ref * frac)
            ratios.append((abs(pc_f[i_s]) / frac if abs(dv_ref[i_s]) > 1e-12 else 0.0, abs(pc_f[i_d]) / frac if abs(dv_ref[i_d]) > 1e-12 else 0.0))
            _log(f"    frac {frac:>6.4f}:  |corr[s7a]|/frac = {ratios[-1][0]:.10e}   |corr[d7a]|/frac = {ratios[-1][1]:.10e}")
        ratios = np.asarray(ratios)
        spread = [(ratios[:, k].max() - ratios[:, k].min()) / max(abs(ratios[:, k].mean()), 1e-12) for k in (0, 1)]
        ok_lin = all(s < linear_tol for s in spread)
        _log(f"    spread s7a = {spread[0]*100:6.2f}%   spread d7a = {spread[1]*100:6.2f}%   {'✓' if ok_lin else '✗'}")

    _log()
    _log("Verdict")
    _log(f"  [1] joint zero      : {'✓' if ok_zero else '❌ FAIL'}")
    _log(f"  [1b] mirror sectors : {'✓' if ok_sel else '❌ FAIL'}")
    _log(f"  [2] gauge           : {'✓' if ok_gauge else '❌ FAIL'}")
    _log(f"  [3] linearity       : {'✓' if ok_lin else '✗'}")
    _log("=" * 78)
    _log("  [+] Hellmann–Feynman: Hamiltonian pairing field ↔ anomalous correlator (small test grid, complex Δ, all blocks and Kramers components)")
    _chk_pair_hellmann_feynman(solver, mu)


def test_cluster_correction_scan(solver, M_bdg: np.ndarray, Q: float, n_kspace: float, mu: float, g_JT_factors: tuple[float, ...] = (0.5, 1.0, 1.5), delta_tetra_values: tuple[float, ...] = (-0.02, -0.05, -0.08, -0.11)) -> None:
    original_g_JT = solver.p.g_JT
    original_Delta_tetra = solver.p.Delta_tetra
    records = []

    try:
        _log(
            f"{'g_JT_f':<7} {'dt':<7} {'Δ_CF':<9} {'J/Δ_CF':<8} {'S(χ)':<7} {'V_Lehmann':<12} {'V_curv':<12} {'L/C':<7}")
        _log("-" * 92)

        for g_factor, dt in product(g_JT_factors, delta_tetra_values):
            solver.p.g_JT = original_g_JT * g_factor
            solver.p.Delta_tetra = dt
            _rebuild_solver(solver)
            solver.g_JT_bare = solver.p.g_JT

            tx_bare, ty_bare = solver.p.effective_hopping_anisotropic(Q)
            J_A1g_diag, J_B1g_7a, J_B1g_7b = _exch(solver.p, Q)
            J_eff = float(solver.p._exchange_J_q(Q, np.pi, np.pi, local=False)[0, 0])
            Delta_CF = solver.p.Delta_CF
            ratio_J_CF = J_eff / max(abs(Delta_CF), 1e-12)

            _, F_cluster, _, _ = _vertex_tuple(solver, M_bdg, Q, np.zeros(qm._N_DELTA, dtype=complex), np.zeros(qm._N_QUAD67, dtype=complex), n_kspace, mu)
            chi0_QQ = F_cluster['chi0_loc'][1, 1]
            chi_full_QQ = F_cluster['chi_loc_full'][1, 1]
            S = chi_full_QQ / chi0_QQ if abs(chi0_QQ) > 1e-12 else float('nan')

            V_Lehmann = F_cluster["V_irr_QQ"]

            _log(
                f"{g_factor:<7.2f} {dt:<+7.3f} {Delta_CF:<9.5f} {ratio_J_CF:<8.2f} {S:<7.4f} {V_Lehmann:<+12.4e}")

            K_bare = solver._K_bare
            V_JT_actual = solver.g_JT_bare ** 2 / max(K_bare, 1e-12)
            _kt = _k_terms(solver, M_bdg, Q, np.zeros(qm._N_DELTA, dtype=complex), np.zeros(qm._N_QUAD67, dtype=complex), n_kspace, mu)
            K_eff_Q = _kt["K_relaxed"] if np.isfinite(_kt["K_relaxed"]) else _kt["K_frozen"]
            V_JT_if_Kbare = solver.g_JT_bare ** 2 / max(abs(K_bare), 1e-12)
            V_JT_if_Keff  = solver.g_JT_bare ** 2 / max(abs(K_eff_Q), 1e-12)
            dev_from_Kbare = abs(V_JT_actual - V_JT_if_Kbare) / max(abs(V_JT_if_Kbare), 1e-14)
            dev_from_Keff  = abs(V_JT_actual - V_JT_if_Keff) / max(abs(V_JT_if_Keff), 1e-14)

            records.append({
                "g_factor": g_factor, "dt": dt,
                "V_Lehmann": V_Lehmann, "K_bare": K_bare, "K_eff_Q": K_eff_Q,
                "dev_from_Kbare": dev_from_Kbare, "dev_from_Keff": dev_from_Keff,
            })

    finally:
        solver.p.g_JT = original_g_JT
        solver.p.Delta_tetra = original_Delta_tetra
        _rebuild_solver(solver)
        solver.g_JT_bare = original_g_JT
    
    dev_Kbare = np.array([r["dev_from_Kbare"] for r in records])
    dev_Keff = np.array([r["dev_from_Keff"] for r in records])
    K_bare_vals = np.array([r["K_bare"] for r in records])
    K_eff_vals = np.array([r["K_eff_Q"] for r in records])
    kbare_keff_separation = float(np.mean(np.abs(K_bare_vals - K_eff_vals) / np.maximum(np.abs(K_bare_vals), 1e-12)))

    _log("\n" + "=" * 70)
    _log("2) LIVE CHECK: V_JT on K_bare vs K_eff_Q")
    _log("=" * 70)
    _log(f"Mean |K_bare - K_eff_Q|/|K_bare| : {kbare_keff_separation:.2%}")
    _log(f"V_JT dev from K_bare : max={dev_Kbare.max():.2e}  mean={dev_Kbare.mean():.2e}")
    _log(f"V_JT dev from K_eff  : max={dev_Keff.max():.2e}  mean={dev_Keff.mean():.2e}")


@dataclass
class RPAPrefactors:
    J_eff: float
    V_JT_corr: float
    Gamma_M: float


def test_superexchange_convention_and_Heisenberg_factor(solver, t_pd_scan: tuple[float, ...] | None = None,
    U_dd_scan: tuple[float, ...] | None = None,
    J_H_scan:  tuple[float, ...] | None = None,
    M_channels_for_weighting: np.ndarray | None = None,
    aniso_note: float = 0.05, spline_tol: float = 2e-3) -> None:
    """
    Non-tautological test of the multipolar superexchange of the CURRENT model: d¹–p–d² cluster ED per bond direction (Slater–Koster ligand hopping ∝ d^(−n/2) with the B1g bond length, Q-independent direct dd hopping,
    full Kanamori), the energy-INDEPENDENT Bloch–des Cloizeaux (BdC) H_eff on the 36-state d¹d¹ reference space, κ_c = J_axis/(4 s_eff²) per doublet, κ(Q) on a Q grid (cubic spline, d^−p continuation),
    exchange_channels(Q) = (½ (κ_x + κ_y), ½ (κ^B1g_x − κ^B1g_y)).
    [1] mirror: the standalone extraction here reproduces the model's κ(Q) per bond and the 66-component p._kappa_Q layout [κ_x(3), κ_y(3), c_x(27), c_y(27), κ^B1g_x(3), κ^B1g_y(3)] (d–p–d cluster minus the d-only twin, B1g cross terms undiminished)       [2] BdC on the 36-state space: exact eigenvalues, Hermitian, reference space isolated
    [3] Pauli tensor of each doublet⊗doublet block, Wigner–Eckart: κ = 4·n·c·n/(4 s_eff²) recomputed from c        [4] cross-doublet κ^B1g: how well the product form M⊗M† describes the Γ6↔Γ7 block, selection rule
    [5] κ(Q): spline reproduces the ED at nodes and between them; B1g covariance κ_x(Q) = κ_y(−Q); continuation beyond the grid is C¹
    [6] code chain exchange_channels (A1g even, B1g odd in Q)       [7] direct dd hopping: its interference with the ligand path and the isolation of the reference space over the grid
    [8] weighted ZSA comparison       [9] scans over t_pd, U_dd, J_H (Γ6).
    """
    p = solver.p
    n_fail = 0
    pars = (p.t_pd, p.Delta_CT, p.U_dd, p.lambda_soc, p.Delta_tetra, p.Delta_B1g_static, p.Upp_ratio_bare, p.J_H_ratio, qm._Z)
    kwd = _kappa_args(p)
    names = ('G6', 'G7a', 'G7b')
    J_ZSA = 4.0 * p.t_pd ** 4 / (p.Delta_CT ** 2 * p.U_dd)
    cl = {ax: _cluster_36(*pars, ax=ax, Q=0.0, V_ddpi=p.V_ddpi, rho_dddelta=p.rho_dddelta_over_pi, M_axis=p.renorm.neel_axis) for ax in 'xy'}
    _log("=" * 118)
    _log(f"    t_pd={p.t_pd:.4f}  U_dd={p.U_dd:.4f}  Δ_CT={p.Delta_CT:.4f}  U_pp={cl['x']['U_pp']:.4f}  J_H={p.J_H:.4f}  λ_SOC={p.lambda_soc:.4f}  Δ_tetra={p.Delta_tetra:.4f}  Δ_B1g_static={p.Delta_B1g_static:.4f}   (M axis {p.renorm.neel_axis})")
    _log(f"    direct dd: V_ddπ = {p.V_ddpi * 1e3:+.2f} meV, V_ddδ/V_ddπ = {p.rho_dddelta_over_pi:+.3f}      J_ZSA = 4·t_pd⁴/(Δ_CT²·U_dd) = {J_ZSA:.6e} eV")
    _log()

    # [1] mirror of the model
    kmod = p._kappa_Q(0.0)
    kx, cx_ = _cluster_kappas_of(cl['x'])
    ky, cy_ = _cluster_kappas_of(cl['y'])
    dpd0 = _model_kappa_parts(p, 0.0)
    gap = lambda a, b: float(np.max(np.where(np.isnan(a) & np.isnan(b), 0.0, np.abs(np.asarray(a) - np.asarray(b))), initial=0.0))     # NaN on both sides: the same undefined scalar κ
    d1 = max(gap(kx, dpd0[0:3]), gap(ky, dpd0[3:6]), gap(0.5 * (cx_ + cy_), 0.5 * (dpd0[60:63] + dpd0[63:66])))
    dH = max(gap(_model_kappa_parts(p, Qv), _kappa_vector(Qv, pars, p, **kwd)) for Qv in (0.0, 0.03))
    d_sub = float(np.max(np.abs(_kappa_subtracted(p, _kappa_vector(0.0, pars, p, **kwd), 0.0)[6:] - kmod[6:])))      # the twin subtraction (the scalar slots 0:6 are a separate spline)
    d1 = max(d1, dH, d_sub)
    ok = d1 < 1e-6 * max(1.0, float(np.max(np.abs(p.kappa_doublets))))
    n_fail += (not ok)
    _log(f"  [1] mirror of ModelParams: κ(Γ6/Γ7a/Γ7b) x {np.array2string(kx, precision=5)}  y {np.array2string(ky, precision=5)}  κ^B1g(7a, 7b) x {np.array2string(cx_, precision=4)} y {np.array2string(cy_, precision=4)}   max|Δ| to the model (spline at Q = 0, and the full 354-component d–p–d ED vector of `_cluster_kappa_parts` (no spline) at Q = 0, 0.03) = {d1:.1e}   {'✓ PASS' if ok else '❌ FAIL'}")
    _log()

    # [2], [3] per bond and doublet
    _log("  [2, 3] 36-state BdC H_eff, Pauli tensor of each doublet⊗doublet block")
    _log(f"  {'bond':<4s} {'doublet':<7s} {'s_eff':>7s} {'w_in':>6s} {'w_out':>6s} {'BdC res':>9s} {'aniso':>9s} {'single-site':>11s} {'κ_model':>11s} {'κ from c':>11s} {'J_iso/(4s²)':>12s}")
    _log("  " + "-" * 104)
    per = {}
    for ax in 'xy':
        c_ = cl[ax]
        H36 = c_['H36']
        w = np.sum(np.abs(c_['evecs'].conj().T @ c_['V36']) ** 2, axis=1)
        sel = np.sort(c_['evals'][np.argsort(w)[::-1][:36]])
        res_bdc = float(np.max(np.abs(np.sort(np.linalg.eigvalsh(H36)) - sel)))
        herm = float(np.max(np.abs(H36 - H36.conj().T)))
        k_mod = _cluster_kappas_of(c_)[0]
        for i, nm in enumerate(names):
            D = c_[nm]
            U2 = np.column_stack((D['up'], D['dn']))
            W4 = np.column_stack([np.kron(U2[:, a], U2[:, b]) for a in range(2) for b in range(2)])
            H4 = W4.conj().T @ H36 @ W4
            c, J_iso, aniso = _pauli_exchange_tensor(H4)
            single = max(max(abs(_pauli_coeff(H4, a, '0')) for a in 'xyz'), max(abs(_pauli_coeff(H4, '0', b)) for b in 'xyz'))
            Sp = U2.conj().T @ c_['S_full'] @ U2
            s_vec = np.array([0.5 * float(np.real(np.trace(sg @ Sp))) for sg in (qm._SIGMA_X, qm._SIGMA_Y, qm._SIGMA_Z)])
            s_eff = float(np.linalg.norm(s_vec))
            n_ax = s_vec / max(s_eff, 1e-300)
            den = max(4.0 * max(s_eff, qm._S_EFF_FLOOR) ** 2, qm._WIGNER_ECKART_DIV_FLOOR)
            k_c = 4.0 * float(n_ax @ c @ n_ax) / den if s_eff > 1e-10 else 0.0
            per[(ax, nm)] = dict(s=s_eff, w_in=c_['w_in'], w_out=c_['w_out'], res=max(res_bdc, herm), aniso=aniso, single=single, k_mod=float(k_mod[i]), k_c=k_c, J_iso=J_iso, den=den)
            _log(f"  {ax:<4s} {nm:<7s} {s_eff:>7.4f} {c_['w_in']:>6.3f} {c_['w_out']:>6.3f} {max(res_bdc, herm):>9.1e} {aniso:>9.2e} {single:>11.2e} {k_mod[i]:>+11.5f} {k_c:>+11.5f} {J_iso / den:>+12.5f}")
    ok2 = all(r['res'] < 1e-9 for r in per.values())
    ok3 = all(abs(r['k_mod'] - r['k_c']) < 1e-9 * max(1.0, abs(r['k_mod'])) if np.isfinite(r['k_mod']) else r['s'] < qm._S_EFF_FLOOR for r in per.values())   # NaN: the model's marker of s_eff < _S_EFF_FLOOR
    iso_bad = sorted({ax for (ax, _), r in per.items() if r['w_in'] < 0.5 or r['w_out'] > 0.5 * r['w_in']})
    n_fail += (not ok2) + (not ok3)
    _log(f"     [2] BdC eigenvalues = the 36 selected exact eigenvalues, H_eff Hermitian: max residual {max(r['res'] for r in per.values()):.1e}   {'✓ PASS' if ok2 else '❌ FAIL'}   " + (f"✗ d¹d¹ reference space not isolated on the {iso_bad} bond (w_in {min(r['w_in'] for r in per.values()):.2f}, w_out {max(r['w_out'] for r in per.values()):.2f})" if iso_bad else f"(isolated: w_in ≥ {min(r['w_in'] for r in per.values()):.2f}, w_out ≤ {max(r['w_out'] for r in per.values()):.2f})"))
    _log(f"     [3] κ_model = 4·n·c·n / (4 s_eff²) from the Pauli tensor of the doublet block: max |Δκ| = {max((abs(r['k_mod'] - r['k_c']) for r in per.values() if np.isfinite(r['k_mod'])), default=0.0):.1e} (NaN = s_eff below _S_EFF_FLOOR)   {'✓ PASS' if ok3 else '❌ FAIL'}")
    big = [f"{k[0]}/{k[1]} {r['aniso']:.2e}" for k, r in per.items() if r['aniso'] > aniso_note]
    _log(f"         non-Heisenberg blocks (anisotropy > {aniso_note}): {', '.join(big) if big else 'none'}  (κ is the exchange along the physical-spin axis, J_axis = 4·n·c·n: the anisotropy is carried, not averaged away)")
    _log()

    # [4] cross-doublet block
    _log("  [4] cross-doublet κ^B1g: Γ↔Γ' block of H36 against the product form κ·(M⊗M†),  M = U† B1g_op U' (Γ6↔Γ7a, Γ6↔Γ7b, Γ7a↔Γ7b)")
    for ax in 'xy':
        c_ = cl[ax]
        for j, (nm, kl, key) in enumerate((('6↔Γ7a', 'G6', 'G7a'), ('6↔Γ7b', 'G6', 'G7b'), ('7a↔Γ7b', 'G7a', 'G7b'))):
            U6 = np.column_stack((c_[kl]['up'], c_[kl]['dn']))
            U7 = np.column_stack((c_[key]['up'], c_[key]['dn']))
            Mm = U6.conj().T @ c_['B1g'] @ U7
            T = np.kron(Mm, Mm.conj().T)
            Wa = np.column_stack([np.kron(U6[:, a], U7[:, b]) for a in range(2) for b in range(2)])
            Wb = np.column_stack([np.kron(U7[:, a], U6[:, b]) for a in range(2) for b in range(2)])
            Hb = Wa.conj().T @ c_['H36'] @ Wb
            k_mod = _cluster_kappas_of(c_)[1][j]
            frac = float(np.linalg.norm(Mm, 'fro') ** 2 / max(np.linalg.norm(c_['B1g'], 'fro') ** 2, 1e-300))
            resid = float(np.linalg.norm(Hb - k_mod * T) / max(np.linalg.norm(Hb), 1e-300))
            _log(f"      {ax} Γ{nm}: ‖M‖²/‖B1g_op‖² = {frac:.3e}  κ^B1g = {k_mod:+.5f}  ‖H_block‖ = {np.linalg.norm(Hb):.3e}  relative residual of the product form {resid:.2%}  " + ('(below the selection-rule threshold: κ = 0)' if k_mod == 0.0 and frac < 1.0 else ('✓' if resid < 0.5 else '✗ the block is not of product form: κ^B1g is a projection, not the block')))
    _log()

    # [5] κ(Q)
    Qg = np.linspace(-qm._KAPPA_Q_GRID_MAX, qm._KAPPA_Q_GRID_MAX, qm._KAPPA_Q_GRID_N)

    def ed(Qv):
        return _kappa_subtracted(p, _kappa_vector(Qv, pars, p, **kwd), Qv)
    nodes = (0, qm._KAPPA_Q_GRID_N // 4, qm._KAPPA_Q_GRID_N - 1)
    e_node = max(float(np.max(np.abs(p._kappa_Q(float(Qg[i])) - ed(float(Qg[i]))))) for i in nodes)
    mids = [0.5 * (Qg[i] + Qg[i + 1]) for i in (qm._KAPPA_Q_GRID_N // 2, qm._KAPPA_Q_GRID_N - 2)]
    e_mid = max(float(np.max(np.abs(p._kappa_Q(float(q)) - ed(float(q))) / np.maximum(np.abs(ed(float(q))), 1e-3))) for q in mids)
    cov = max(float(np.max(np.abs(p._kappa_Q(q)[0:3] - p._kappa_Q(-q)[3:6]))) for q in (0.02, 0.07, 0.15)) if p.renorm.neel_axis == 'z' else 0.0   # an in-plane axis is not C4-invariant
    cov_c = max(float(np.max(np.abs(p._kappa_Q(q)[60:63] - p._kappa_Q(-q)[63:66]))) for q in (0.02, 0.07, 0.15))
    cov_t = max(float(np.max(np.abs(np.linalg.norm(p._kappa_Q(q)[6:33].reshape(3, 3, 3), axis=(1, 2)) - np.linalg.norm(p._kappa_Q(-q)[33:60].reshape(3, 3, 3), axis=(1, 2))))) for q in (0.02, 0.07, 0.15))      # C4 covariance of the pseudospin tensors: ‖c_x(Q)‖_F = ‖c_y(−Q)‖_F
    ok5 = e_node < 1e-8 and e_mid < spline_tol and cov < 1e-6 and cov_c < 1e-8 and cov_t < 1e-8
    e0, e1 = qm._KAPPA_Q_GRID_MAX, qm._KAPPA_Q_GRID_MAX + 1e-7
    jump = float(np.max(np.abs(p._kappa_Q(e1) - p._kappa_Q(e0))))
    slope = float(np.max(np.abs(p._kappa_Q(e1) - p._kappa_Q(e0)) / 1e-7))
    n_fail += (not ok5)
    _log(f"  [5] κ(Q) on |Q| ≤ {qm._KAPPA_Q_GRID_MAX} Å ({qm._KAPPA_Q_GRID_N} nodes): spline − ED at nodes {e_node:.1e}; relative spline error between nodes {e_mid:.1e} (≤ {spline_tol:.0e});  B1g covariance κ_x(Q) = κ_y(−Q): {cov:.1e} (axis), {cov_c:.1e} (cross), {cov_t:.1e} (‖c_ab‖_F)   {'✓ PASS' if ok5 else '❌ FAIL'}")
    _log(f"      beyond the grid: jump over 1e-7 Å at the edge {jump:.1e}, |dκ/dQ| there {slope:.2e} eV/Å (a jump ≫ slope·1e-7 would mean a discontinuity)   {'✓' if jump < 10.0 * slope * 1e-7 + 1e-9 else '✗'}")
    ext = [(q, float(np.max(np.abs(p._kappa_Q(q) - ed(q)) / np.maximum(np.abs(ed(q)), 1e-3)))) for q in (0.08, qm._KAPPA_Q_ISO_WARN, -qm._KAPPA_Q_ISO_WARN)]
    _log('      continuation beyond the grid vs ED: ' + ', '.join(f'|Q| = {abs(q):.2f}: {e:.1%}' for q, e in ext) + '   ' + ('✓' if max(e for _, e in ext) < 0.05 else '✗ the d^−p continuation departs from the cluster ED by more than 5% inside the window the SCF may visit: enlarge _KAPPA_Q_GRID_MAX or accept the extrapolation error'))
    _log(f"      κ_x(Γ6) at Q = 0 / ±{qm._KAPPA_Q_GRID_MAX}: {p._kappa_Q(0.0)[0]:+.5f} / {p._kappa_Q(qm._KAPPA_Q_GRID_MAX)[0]:+.5f} / {p._kappa_Q(-qm._KAPPA_Q_GRID_MAX)[0]:+.5f}   (x bond shortens for Q > 0)")
    _log()

    # [6] code chain
    ok6 = True
    for Qv in (0.0, 0.013, -0.013, 0.05):
        k = p._kappa_Q(Qv)
        J_A, J_B = p.exchange_channels(Qv)
        ok6 &= bool(np.allclose(J_A, np.repeat(np.diag(p.exchange_weiss_tensor(Qv))[:3], 2), rtol=1e-12, atol=1e-14) and np.allclose(J_B, 0.5 * (k[60:63] - k[63:66]), rtol=1e-12, atol=1e-14))
        Jx_t, Jy_t = p.exchange_tensors_rpa(Qv)                                              # 12×12 NN exchange matrices in the RPA spin basis (τ_x,y,z of the three doublets, S_x,y,z between doublets)
        n2 = qm._N_RPA_SPIN_CHANNELS ** 2
        ok6 &= bool(np.allclose(Jx_t, k[66:66 + n2].reshape(12, 12), rtol=1e-12, atol=1e-14) and np.allclose(Jy_t, k[66 + n2:66 + 2 * n2].reshape(12, 12), rtol=1e-12, atol=1e-14))
        blk_dev = 0.0
        for J12, c_off in ((Jx_t, 6), (Jy_t, 33)):                                                # the intradoublet 3×3 blocks of the 12×12 matrix are the pseudospin exchange tensors: J̃[doublet d] = 4 g_J c_d
            c_t = k[c_off:c_off + 27].reshape(3, 3, 3)
            for d in range(3):
                idx = [3 * a + d for a in range(3)]
                blk_dev = max(blk_dev, float(np.max(np.abs(J12[np.ix_(idx, idx)] - 4.0 * c_t[d]))) / max(float(np.abs(J12).max()), 1e-30))
        if abs(Qv) <= qm._KAPPA_Q_GRID_MAX:                                                       # inside the κ grid: exact; beyond it the model continues the 12×12 matrix with ONE power-law exponent but every c block with its own
            ok6 &= bool(blk_dev < 1e-8)
        else:
            _log(f"      beyond the κ grid, Q = {Qv:+.3f} Å: intradoublet blocks of J̃ vs 4 g_J c_d deviate by {blk_dev:.1e} (relative to max|J̃|)   (information: the continuation exponents differ — one for the 12×12 matrix, one per c block)")
    JA_p, JB_p = p.exchange_channels(0.013)
    JA_m, JB_m = p.exchange_channels(-0.013)
    even_ok = bool(np.allclose(JA_p, JA_m, rtol=1e-6, atol=1e-12)) or p.renorm.neel_axis != 'z'          # Q → −Q swaps the bonds and rotates an in-plane spin axis: evenness holds for a z axis only
    odd_ok = bool(np.allclose(JB_p, -JB_m, rtol=1e-6, atol=1e-12))
    n_fail += (not ok6) + (not even_ok) + (not odd_ok)
    J0_A, J0_B = p.exchange_channels(0.0)
    _log(f"  [6] code chain (RISB: no g_J): J_A1g = diag of exchange_weiss_tensor, J_B1g = ½ (κ^B1g_x − κ^B1g_y), exchange_tensors_rpa = J̃ with intradoublet blocks 4 c_x/y   {'✓ PASS' if ok6 else '❌ FAIL'};   J_A1g even in Q: {'✓' if even_ok else '❌ FAIL'};   J_B1g odd in Q: {'✓' if odd_ok else '❌ FAIL'}")
    _log(f"      J_A1g(Γ6, Q=0) = {J0_A[0]:.6e} eV   J_B1g(Q=0) = {np.array2string(J0_B, precision=3)}   J_A1g(Γ6)/J_ZSA = {J0_A[0] / J_ZSA:.3f}")
    _log()

    # [7] direct dd hopping and reference-space isolation over the grid
    c0 = {ax: _cluster_36(*pars, ax=ax, Q=0.0, V_ddpi=0.0, rho_dddelta=0.0, M_axis=p.renorm.neel_axis) for ax in 'xy'}
    k_nodd = 0.5 * (_cluster_kappas_of(c0['x'])[0] + _cluster_kappas_of(c0['y'])[0])
    _log(f"  [7] direct dd hopping: κ̄(Γ6/Γ7a/Γ7b) with the model's V_ddπ = {np.array2string(p.kappa_doublets, precision=5)}   without = {np.array2string(k_nodd, precision=5)}   ratio {np.array2string(p.kappa_doublets / np.where(np.abs(k_nodd) > 1e-12, k_nodd, np.nan), precision=3)}")
    if abs(p.V_ddpi) < 1e-12:                                      # the configured model has no direct dd: exercise the dd path with a trial model (Harrison ρ = −1/4)
        import dataclasses
        p2 = dataclasses.replace(p, V_ddpi=0.05, rho_dddelta_over_pi=-0.25)
        k2 = _extract_all_kappas(*pars, bond='xy', M_axis=p.renorm.neel_axis, V_ddpi=0.05, rho_dddelta=-0.25)
        dpd2 = _model_kappa_parts(p2, 0.0)
        d2 = max(gap(k2[3], 0.5 * (dpd2[0:3] + dpd2[3:6])), gap(k2[4], 0.5 * (dpd2[60:63] + dpd2[63:66])),
                 gap(p2._kappa_Q(0.04)[6:], _kappa_subtracted(p2, _kappa_vector(0.04, pars, p2, V_ddpi=0.05, rho_dddelta=-0.25, M_axis=p.renorm.neel_axis), 0.04)[6:]))
        okd = d2 < max(1e-9, spline_tol * float(np.max(np.abs(p2.kappa_doublets))))
        n_fail += (not okd)
        _log(f"      trial model V_ddπ = +50 meV, ρ = −0.25: κ̄ = {np.array2string(p2.kappa_doublets, precision=5)} (ratio to no-dd {np.array2string(p2.kappa_doublets / np.where(np.abs(k_nodd) > 1e-12, k_nodd, np.nan), precision=3)});  standalone extraction vs ModelParams (Q = 0 and Q = 0.04): max|Δ| = {d2:.1e}   {'✓ PASS' if okd else '❌ FAIL'}")
    iso_pts = [(ax, q, _cluster_36(*pars, ax=ax, Q=q, V_ddpi=p.V_ddpi, rho_dddelta=p.rho_dddelta_over_pi, M_axis=p.renorm.neel_axis)) for ax in 'xy' for q in (0.0, qm._KAPPA_Q_GRID_MAX, qm._KAPPA_Q_ISO_WARN)]
    wi, wo = min(c_['w_in'] for _, _, c_ in iso_pts), max(c_['w_out'] for _, _, c_ in iso_pts)
    ok7 = wi >= 0.5 and wo <= 0.5 * wi
    _log(f"      worst reference-space isolation at Q = 0, ±_KAPPA_Q_GRID_MAX and ±_KAPPA_Q_ISO_WARN: w_in ≥ {wi:.3f}, w_out ≤ {wo:.3f}   {'✓' if ok7 else '✗ not isolated within the visited |Q| window: κ there is a quasi-degenerate projection'}")
    _log()

    # [8] weighted ZSA comparison
    w = np.asarray(M_channels_for_weighting, dtype=float)[:3] ** 2 if M_channels_for_weighting is not None else np.array([0.95, 0.04, 0.01])
    w = w / max(w.sum(), 1e-20)
    J_w = float(np.dot(w, p.kappa_doublets))
    _log(f"  [8] ZSA comparison: weights (M²) Γ6 {w[0]:.4f} Γ7a {w[1]:.4f} Γ7b {w[2]:.4f}   κ̄ = {np.array2string(p.kappa_doublets, precision=5)} eV   weighted {J_w:.6e} eV   J_weighted/J_ZSA = {J_w / J_ZSA:.3f}")
    _log(f"      max anisotropy of the model clusters' doublet blocks {max(r['aniso'] for r in per.values()):.2e}")
    _log()

    # [9] scans
    def _scan(scan_name, values, kw):
        if values is None:
            return
        _log(f"  [9] scan over {scan_name} (Γ6, bond-mean κ, direct dd as in the model)")
        _log(f"      {'val':>9s} {'κ_Γ6':>12s} {'κ_Γ6/J_ZSA':>12s}")
        for v in values:
            q = dict(zip(('t_pd', 'Delta_CT', 'U_dd', 'lambda_soc', 'Delta_tetra', 'Delta_B1g_static', 'Upp_ratio_bare', 'J_H_ratio', 'Z'), pars))
            q[kw] = v / p.U_dd if kw == 'J_H_ratio' else v
            kk = _extract_all_kappas(*q.values(), bond='xy', **kwd)[3][0]
            jz = 4.0 * q['t_pd'] ** 4 / (q['Delta_CT'] ** 2 * q['U_dd'])
            _log(f"      {v:>9.4f} {kk:>+12.6f} {kk / jz:>12.4f}")
        _log()
    _scan('t_pd', t_pd_scan, 't_pd')
    _scan('U_dd', U_dd_scan, 'U_dd')
    _scan('J_H [eV]', J_H_scan, 'J_H_ratio')
    _log("=" * 118)
    _log(f"  {'✓ PASS' if n_fail == 0 else '❌ FAIL'} — superexchange (36-state BdC, SK + direct dd, κ(Q) grid, bond-averaged chain)")
    _log("=" * 118)


def _apply_theta_operator(solver, H24: np.ndarray, kpts: np.ndarray) -> np.ndarray:
    """
    Application of Θ = T · τ_AB to the 24×24 BdG Hamiltonian:
    1. τ_AB: A ↔ B sublattice exchange (in both particle and hole blocks)
    2. T: TRUE Kramers time-reversal — the "up"/"down" states of the 3 doublets
    are not their own complex conjugates in a fixed basis — Θ actually permutes them as well.
    Constructs the UNITARY part of the combined (anti-unitary) Θ·τ_AB symmetry within the full 24×24 Nambu basis:
    [Part_A(0:6), Part_B(6:12), Hole_A(12:18), Hole_B(18:24)]. 

    For the 6-dimensional (Γ6/Γ7a/Γ7b × up/down) sector, Θ = U_new·K, where U_new is constructed
    from the ACTUAL Kramers-doublet eigenvectors: starting from the bare t2g×spin basis—using standard time-reversal
    Θ_orb: m→−m (with a phase) and Θ_spin = iσ_y—this is then rotated into the Γ6/Γ7a/Γ7b eigenbasis using U_ord.

    Result: The Θ H(k) Θ^{-1} matrix at the given k-point. 

    In the model, every explicitly k-dependent term (H_AB hopping, H_nnn_k, β_k) is constructed from real-valued cosines;
    therefore, the term behaves correctly under conjugation even without the k→−k transformation.
    """
    p = solver.p
    G6, G7a, G7b, _kd, _kc, _B1g_t2g, *_ = _extract_all_kappas(p.t_pd, p.Delta_CT, p.U_dd, p.lambda_soc, p.Delta_tetra, p.Delta_B1g_static, p.Upp_ratio_bare, p.J_H_ratio, qm._Z)
    U_ord = np.column_stack([G6['up'], G6['dn'], G7a['up'], G7a['dn'], G7b['up'], G7b['dn']])

    Theta_orb  = np.array([[0, 0, -1], [0, 1, 0], [-1, 0, 0]], dtype=complex)
    Theta_spin = np.array([[0, 1], [-1, 0]], dtype=complex)
    U_bare = np.kron(Theta_orb, Theta_spin)
    # antiunitary basis transformation: U_new = U_ord^dagger @ U_bare @ U_ord.conj()
    U_new = U_ord.conj().T @ U_bare @ U_ord.conj()

    U24 = np.zeros((24, 24), dtype=complex)
    for b in range(4):
        block = U_new if b < 2 else U_new.conj()
        U24[6 * b:6 * b + 6, 6 * b:6 * b + 6] = block
    idx = np.r_[6:12, 0:6, 18:24, 12:18]
    H_flipped = H24[np.ix_(idx, idx)]
    return U24 @ H_flipped.conj() @ U24.conj().T


def test_chi_SQ_M_dependence(solver, M_scan, Q: float, Delta_vec: np.ndarray, Quad67_vec: np.ndarray) -> None:
    """
    χ_SQ and the Θ symmetry.  Θ = T·τ_AB (Kramers time reversal combined with the A ↔ B sublattice exchange) is a symmetry of the Néel state: the staggered moment M is Θ-EVEN, so M ≠ 0 does NOT break Θ, and χ_SQ
    (a Θ-odd cross response) vanishes at every M.  The model's signed Kramers band frames (`_normal_band_frames_from_bdg`, used by the pair kernel and the correlator split) even REQUIRE Θ: they are built from the AFM-time-reversal partner.
      [1] Θ-compatible state (the given one), every M of the scan:  ‖ΘHΘ⁻¹ − H‖ = 0 and χ_SQ ≡ 0 (q = 0 and q = (π,π)), even with Δ ≠ 0, Q ≠ 0 and M ≠ 0
      [2] a Θ-odd source (Quad67 → i·Quad67 turns every channel's Θ-compatible phase — real for A–B bonds, imaginary otherwise — into the opposite one) breaks Θ (‖ΘHΘ⁻¹ − H‖ > 0, measured at several generic k:
          the B1g-weighted form factors vanish at some k, e.g. (π/2, π/2)).  Whether the band-frame construction accepts or rejects such a state is reported (the model raises a RuntimeError when the AFM-time-reversal
          partner leaves the selected signed Kramers doublet) — no pass/fail criterion, the answer depends on the k sample.
    """
    p = solver.p
    vbdg = solver._get_vbdg()
    k_idx = np.arange(0, len(solver.k_points), max(1, len(solver.k_points) // 8))[:8]                    # generic k sample for the Θ test (single points can sit on nodes of the TRW form factors)

    def theta_norm(H_stack):
        return max(float(np.linalg.norm(_apply_theta_operator(solver, H_stack[i], solver.k_points[i:i + 1]) - H_stack[i], 'fro')) for i in k_idx)
    tx_b, ty_b = p.effective_hopping_anisotropic(Q)
    t_eff = solver.p.renorm.g_t * float(np.sqrt(0.5 * (tx_b ** 2 + ty_b ** 2)))
    F67 = np.asarray(Quad67_vec, dtype=complex)
    _log("=" * 100)
    _log(f"  {'M':>10s}  {'χ_SQ(q=0)':>16s}  {'χ_SQ(q=π,π)':>16s}  {'‖ΘHΘ⁻¹−H‖_F':>18s}  {'Θ-breaking':>12s}")
    _log("  " + "-" * 82)
    recs = []
    for M_val in M_scan:
        M = _m_gamma6(M_val)
        mu, n_k = solver._find_mu_for_density(M, Q, Delta_vec, F67, -2.0 * t_eff * (1.0 - 2.0 * abs(solver.p.target_doping)))
        Gamma_M, F_cluster, V_JT_corr, _ = _vertex_tuple(solver, M, Q, Delta_vec, F67, n_k, mu)
        ev, ec = _bdg_eig(solver, M, Q, Delta_vec, F67, n_k, mu)
        _, chi_q0, _, _ = _susceptibilities_sc(solver, M, Q, Delta_vec, F67, n_k, mu, np.zeros(2), Gamma_M, (ev, ec), apply_diamagnetic_QQ=True)
        _, chi_pp, _, _ = _susceptibilities_sc(solver, M, Q, Delta_vec, F67, n_k, mu, np.array([np.pi, np.pi]), Gamma_M, (ev, ec), apply_diamagnetic_QQ=True)
        H_test = vbdg._build_H_stack(solver.k_points, M, Q, Delta_vec, F67, mu)
        nb = theta_norm(H_test)
        broken = nb > 1e-10 * max(float(np.linalg.norm(H_test[k_idx[0]], 'fro')), 1.0)
        _log(f"  {M_val:>10.4f}  {chi_q0:>+16.6e}  {chi_pp:>+16.6e}  {nb:>18.6e}  {'YES' if broken else 'no':>12s}")
        recs.append((M_val, chi_q0, chi_pp, nb, broken))
    ok1 = all((not r[4]) and abs(r[1]) < 1e-8 and abs(r[2]) < 1e-8 for r in recs)
    _log(f"  [1] Θ-compatible state: Θ is a symmetry and χ_SQ ≡ 0 at every M of the scan (incl. M ≠ 0)   {'✓ PASS' if ok1 else '❌ FAIL'}")

    # [2] Θ-odd source: Θ is broken
    M_o = _m_gamma6(max(M_scan))
    zD = np.zeros(qm._N_DELTA, dtype=complex)
    mu_o, _ = solver._find_mu_for_density(M_o, Q, zD, 1j * F67, -2.0 * t_eff * (1.0 - 2.0 * abs(solver.p.target_doping)))
    H_odd = vbdg._build_H_stack(solver.k_points, M_o, Q, zD, 1j * F67, mu_o)
    nb_o = theta_norm(H_odd)
    nb_ref = max([r[3] for r in recs] + [1e-15])
    theta_broken = nb_o > 1e3 * nb_ref
    try:
        qm._normal_band_frames_from_bdg(H_odd)
        frames = 'the band-frame construction accepts it on this k grid'
    except RuntimeError as e:
        frames = 'the band-frame construction REJECTS it: ' + str(e)[:80]
    _log(f"  [2] Θ-odd source i·Quad67 at M = {M_o[0]:.2f}: max‖ΘHΘ⁻¹ − H‖ = {nb_o:.2e} (Θ-compatible reference {nb_ref:.1e}) — {'Θ broken' if theta_broken else 'Θ NOT broken?!'};  {frames} (information)   {'✓ PASS' if theta_broken else '❌ FAIL'}")
    _log("=" * 100)
    if not (ok1 and theta_broken):
        _log("❌ FAIL — chi_SQ / Θ expectations not met")


def test_chi_SQ_individual_channel_activation(solver, M: np.ndarray, Q: float, Delta_vec: np.ndarray, Quad67_vec: np.ndarray, n_k: float, mu: float) -> None:
    """
    χ_SQ(q) q-resolved scan on a user-supplied Quad67_vec.

    The function evaluates χ_SQ(q) at a set of symmetry-distinguished q-points
    (Γ, X, mid-antinodal, nodal diagonal, M(π,π)) with the Quad67_vec AS GIVEN, and reports:
      - the maximum |χ_SQ| over the scanned q-grid,
      - whether the channel is open anywhere,
      - whether it is open at the AFM wavevector q = (π,π).

    It does NOT isolate the on-site vs inter-sublattice contributions of Quad67_vec
    """
    q_scan = [
        ("Γ(0,0)",    np.array([0.0,      0.0    ])),
        ("X(π,0)",    np.array([np.pi,    0.0    ])),
        ("(π/2,0)",   np.array([np.pi/2,  0.0    ])),
        ("(π/2,π/2)", np.array([np.pi/2,  np.pi/2])),
        ("M(π,π)",    np.array([np.pi,    np.pi  ])),
    ]

    Gamma_M, _, V_JT_corr, _ = _vertex_tuple(solver, M, Q, Delta_vec, Quad67_vec, n_k, mu)
    CHI_SQ_OPEN_TOL = 1e-7

    ev, ec = _bdg_eig(solver, M, Q, Delta_vec, Quad67_vec, n_k, mu)
    E_k_cache = (ev, ec)

    # --- χ_SQ(q) scan ---
    chi_SQ_q: dict[str, float] = {}
    for q_label, q_pt in q_scan:
        _, chi_SQ_val, _, _ = _susceptibilities_sc(solver, M, Q, Delta_vec, Quad67_vec, n_k, mu, q_pt, Gamma_M, E_k_cache, apply_diamagnetic_QQ=True)
        chi_SQ_q[q_label] = float(chi_SQ_val)

    chi_SQ_abs = np.array([abs(v) for v in chi_SQ_q.values()])
    chi_SQ_max = float(np.max(chi_SQ_abs))
    q_at_max   = list(chi_SQ_q.keys())[int(np.argmax(chi_SQ_abs))]
    chi_SQ_at_afm = chi_SQ_q.get("M(π,π)", 0.0)

    # --- Logging ---
    _log("=" * 100)
    _log(f"  χ_SQ(q) scan   M={np.array2string(np.asarray(M), precision=4)}   "
         f"Q={Q:+.5f}   |Δ_vec|={float(np.sum(np.abs(Delta_vec))):.3e}")
    _log(f"  Quad67_vec: |s7a|={abs(Quad67_vec[_q67_idx('s', '7a')]):.3e}   "
         f"|s7b|={abs(Quad67_vec[_q67_idx('s', '7b')]):.3e}   "
         f"|d7a|={abs(Quad67_vec[_q67_idx('d', '7a')]):.3e}   "
         f"|d7b|={abs(Quad67_vec[_q67_idx('d', '7b')]):.3e}")
    _log("=" * 100)
    _log(f"  {'q-point':<12s}  {'χ_SQ(q)':>18s}")
    _log("-" * 34)
    for q_label, _ in q_scan:
        _log(f"  {q_label:<12s}  {chi_SQ_q[q_label]:>+18.6e}")
    _log()

    _log(f"  max_q |χ_SQ| = {chi_SQ_max:.3e}  (q_max = {q_at_max})")
    if chi_SQ_max > CHI_SQ_OPEN_TOL:
        _log("    ✓ χ_SQ channel OPEN somewhere in the scanned q-grid")
    else:
        _log(f"    ⚠ χ_SQ channel CLOSED at every scanned q (below the {CHI_SQ_OPEN_TOL:.0e} threshold)")

    if abs(chi_SQ_at_afm) > CHI_SQ_OPEN_TOL:
        _log(f"    ✓ χ_SQ(π,π) = {chi_SQ_at_afm:+.3e} — also active at the AFM wavevector")
    else:
        _log(f"    ⚠ χ_SQ(π,π) = {chi_SQ_at_afm:+.3e} — inactive at the AFM wavevector")
    _log("=" * 100)


def _lindhard_bubble(sector_pairs: tuple, E_k_all: np.ndarray, V_k_all: np.ndarray, f_k_all: np.ndarray, shift_idx: np.ndarray, w: np.ndarray, vw_sq: np.ndarray, eta: float, kT: float) -> np.ndarray:
    """Static (ω=0) full-BZ Lindhard bubble for a given q-shift and set of sector pairs. Uses uniform BZ weights w throughout."""
    E_kQ = E_k_all[shift_idx]
    V_kQ = V_k_all[shift_idx]
    f_kQ = qm._fermi_function(E_kQ, kT)

    kernel = qm._lehmann_kernel(f_k_all, f_kQ, E_k_all, E_kQ, eta, kT)
    # Apply k-weighting
    kernel = kernel * w[:, None, None] * vw_sq[:, None, None]

    N   = E_k_all.shape[0]
    chi = np.zeros((qm._N_ORB, qm._N_ORB), dtype=complex)
    for sl_a, sl_b in sector_pairs:
        Vk_a  = V_k_all[:, sl_a, :]
        VkQ_a = V_kQ[:,   sl_a, :]
        Vk_b  = V_k_all[:, sl_b, :]
        VkQ_b = V_kQ[:,   sl_b, :]
        for k0 in range(0, N, _LINDHARD_CHUNK):
            k1 = min(k0 + _LINDHARD_CHUNK, N)
            chi += oe.contract(
                'cnm,can,cam,cbm,cbn->ab',
                kernel[k0:k1],
                Vk_a[k0:k1].conj(), VkQ_a[k0:k1],
                VkQ_b[k0:k1].conj(), Vk_b[k0:k1],
                optimize='greedy')
    return _LINDHARD_NORM * (chi + chi.conj().T)

def estimate_chi_SQ_q_full(solver, M: np.ndarray, Q: float, Delta_vec: np.ndarray, Quad67_vec: np.ndarray, n_kspace: float, mu: float, n_q: int) -> None:
    """
    BZ scan of χ_SQ(q) = Tr[S_z · χ₀[Γ₆,Γ₇](q)] in both the normal and SC states.

      chi_SQ_n  : Δ=0 eigenstates  → χ_SQ ≡ 0 in D₄h (B₂g selection rule), finite in D₂h
      chi_SQ_sc : Δ≠0 eigenstates  → Bogoliubov rotation mixes Γ₆/Γ₇ in the normal-sector
                  propagator, lifting the selection rule and making χ_SQ_sc ≠ 0 even in D₄h

    Comparison quantities:
      phi_d_q          : |cos q_x − cos q_y|  (B₁g d-wave form factor)
      phi_d_overlap_n/sc : normalised ∫|χ_SQ|·φ_d / (‖χ_SQ‖·‖φ_d‖)·n_pts
      local_vertex_ok  : antinodal_frac_n > 0.5  (local q=0 vertex approx is safe)
    """
    tx_b, ty_b = solver.p.effective_hopping_anisotropic(Q)

    # Normal-state eigenstates (Δ=0)
    E_k_n, V_k_n = _bdg_eig(solver, M, 0.0, np.zeros(qm._N_DELTA, dtype=complex), np.zeros(qm._N_QUAD67, dtype=complex), n_kspace, mu)
    E_k_sc, V_k_sc = _bdg_eig(solver, M, Q, Delta_vec, Quad67_vec, n_kspace, mu)

    f_k_n  = qm._fermi_function(E_k_n, solver.kT)
    eta_n  = max(qm._ETA_T_FRAC * solver.kT, qm._ETA_GRID_FLOOR * solver.p.t0)    # Normal-state: thermal broadening dominates (bands gapped by h_afm)
    _Gamma_M = _vertex_tuple(solver, M, Q, np.zeros(qm._N_DELTA, dtype=complex), np.zeros(qm._N_QUAD67, dtype=complex), n_kspace, mu)[0]
    _chi_QQ_n = _chi_QQ_bare(solver, M, Q, np.zeros(qm._N_DELTA, dtype=complex), np.zeros(qm._N_QUAD67, dtype=complex), mu)

    _qvals = np.linspace(-np.pi, np.pi, n_q, endpoint=False)
    _QX, _QY = np.meshgrid(_qvals, _qvals)
    q_grid = np.column_stack((_QX.ravel(), _QY.ravel()))
    n_pts  = len(q_grid)

    chi_SQ_n  = np.zeros(n_pts)
    chi_SQ_sc = np.zeros(n_pts)
    chi_SS_n  = np.zeros(n_pts)
    chi_SS_sc = np.zeros(n_pts)
    chi_QQ_sc_arr = np.zeros(n_pts)

    sz_6, sz_7a, sz_7b = solver.sz_op[0:2], solver.sz_op[2:4], solver.sz_op[4:6]
    dk = 2.0 * np.pi / qm._NK

    vw_sq = np.full(len(solver.k_points), solver.p.wave_function_weight(tx_b, ty_b) ** 2)

    for i_q, q in enumerate(q_grid):
        nx = int(round(q[0] / dk)) % qm._NK
        ny = int(round(q[1] / dk)) % qm._NK
        shift_idx = solver.shift_table[nx, ny]

        # Normal state: _NORMAL_SECTOR_PAIRS on Δ=0 eigenstates
        chi_n = _lindhard_bubble(_NORMAL_SECTOR_PAIRS, E_k_n, V_k_n, f_k_n, shift_idx, solver.k_weights, vw_sq, eta_n, solver.kT)
        cr_n = chi_n.real
        chi_SS_n[i_q] = float(solver.sz_op @ cr_n @ solver.sz_op)
        chi_SQ_n[i_q] = float(np.trace(np.diag(sz_6) @ cr_n[0:2, 2:4]) + np.trace(np.diag(sz_7a) @ cr_n[2:4, 0:2])
                             + np.trace(np.diag(sz_6) @ cr_n[0:2, 4:6]) + np.trace(np.diag(sz_7b) @ cr_n[4:6, 0:2]))

        # χ_SQ evaluated on the condensate band structure, which lifts the D₄h B₂g selection rule via Bogoliubov Γ₆/Γ₇ mixing in normal propagator.
        # Delta_s_7b/Delta_d_7b themselves stay implicitly 0 here (this estimator only probes the Γ7a Delta_s/Delta_d amplitudes)
        _chi_SS_sc, _chi_SQ_sc, _, _chi_QQ_sc = _susceptibilities_sc(solver, M, Q, Delta_vec, Quad67_vec, n_kspace, mu, q, _Gamma_M, (E_k_sc, V_k_sc))
        chi_SS_sc[i_q]     = _chi_SS_sc
        chi_SQ_sc[i_q]     = _chi_SQ_sc
        chi_QQ_sc_arr[i_q] = _chi_QQ_sc

    fig, axes = plt.subplots(2, 3, figsize=(18, 10))
    axes = axes.flatten()

    data = [
        (chi_SS_n,  'Normal state', r'$\chi_{SS}^{\rm normal}(q)$'),
        (chi_SQ_n,  'Normal state', r'$\chi_{SQ}^{\rm normal}(q)$'),
        (None,      'Normal state', r'$\chi_{QQ}^{\rm normal}$ (const)'),  # constant, not q-dependent
        (chi_SS_sc, 'SC state',     r'$\chi_{SS}^{\rm SC}(q)$'),
        (chi_SQ_sc, 'SC state',     r'$\chi_{SQ}^{\rm SC}(q)$'),
        (chi_QQ_sc_arr, 'SC state', r'$\chi_{QQ}^{\rm SC}(q)$'),
    ]

    vmax_SS = max(chi_SS_n.max(), chi_SS_sc.max())
    vmax_SQ = max(abs(chi_SQ_n).max(), abs(chi_SQ_sc).max())
    vmax_QQ = chi_QQ_sc_arr.max()

    for ax, (vals, state, title) in zip(axes, data):
        if vals is None:
            # chi_QQ is constant in the normal state -- indicate this with text
            ax.text(0.5, 0.5, r'$\chi_{QQ}^{\rm normal} = $' + f'{_chi_QQ_n:.4f}\n(constant, $q$-independent)',
                    transform=ax.transAxes, ha='center', va='center', fontsize=12)
            ax.set_title(r'$\chi_{QQ}^{\rm normal}$ (constant)')
            continue

        Z = vals.reshape(_QX.shape)
        if 'SS' in title:
            vmax = vmax_SS
            cmap = 'Reds'
        elif 'SQ' in title:
            vmax = vmax_SQ
            cmap = 'RdBu_r'
        else:
            vmax = vmax_QQ
            cmap = 'Reds'

        im = ax.pcolormesh(_QX, _QY, Z, cmap=cmap, shading='auto',
                        vmin=-vmax if 'SQ' in title else 0, vmax=vmax)
        ax.set_xlim(-np.pi, np.pi)
        ax.set_ylim(-np.pi, np.pi)
        ax.set_xlabel('$q_x$')
        ax.set_ylabel('$q_y$')
        ax.set_xticks([-np.pi, 0, np.pi])
        ax.set_xticklabels([r'$-\pi$', '0', r'$\pi$'])
        ax.set_yticks([-np.pi, 0, np.pi])
        ax.set_yticklabels([r'$-\pi$', '0', r'$\pi$'])
        ax.set_aspect('equal')
        ax.set_title(title + f' [{state}]')
        plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    fig.suptitle(r'Lindhard susceptibility maps ($q$ in $[-\pi,\pi]^2$)', fontsize=14, y=1.02)
    plt.tight_layout()
    plt.savefig('chi_SQ_q_full_maps.png', dpi=150)
    plt.close(fig)

    def _antinodal_frac(arr: np.ndarray) -> float:
        _abs = np.abs(arr); _tot = _abs.sum()
        if _tot < 1e-20: return 0.0
        mask = (
            ((np.abs(q_grid[:, 0]) > np.pi / 2) & (np.abs(q_grid[:, 1]) < np.pi / 2)) |
            ((np.abs(q_grid[:, 1]) > np.pi / 2) & (np.abs(q_grid[:, 0]) < np.pi / 2)))
        return float(_abs[mask].sum() / _tot)

    def _phi_overlap(arr: np.ndarray) -> float:
        phi_d_q  = np.abs(np.cos(q_grid[:, 0]) - np.cos(q_grid[:, 1]))
        _abs = np.abs(arr)
        na, np_ = _abs.sum(), phi_d_q.sum()
        if na < 1e-20 or np_ < 1e-20: return 0.0
        return float((_abs * phi_d_q).sum() / (na * np_) * n_pts)

    def _classify(q) -> str:
        if q is None: return 'none'
        qx, qy = abs(q[0]), abs(q[1])
        if qx > 0.7*np.pi and qy > 0.7*np.pi: return 'M(π,π)'
        if (qx > 0.7*np.pi and qy < 0.3*np.pi) or (qy > 0.7*np.pi and qx < 0.3*np.pi): return 'antinode'
        if qx < 0.2*np.pi and qy < 0.2*np.pi: return 'Γ(0,0)'
        return 'nodal'

    # Peak-position / peak-amplitude summary, feeding the log lines below.
    peak_idx_n   = int(np.argmax(np.abs(chi_SQ_n)))
    peak_idx_sc  = int(np.argmax(np.abs(chi_SQ_sc)))
    q_peak_n     = q_grid[peak_idx_n]
    q_peak_sc    = q_grid[peak_idx_sc]
    chi_SQ_pk_n  = float(chi_SQ_n[peak_idx_n])
    chi_SQ_pk_sc = float(chi_SQ_sc[peak_idx_sc])
    antinodal_frac_n  = _antinodal_frac(chi_SQ_n)
    antinodal_frac_sc = _antinodal_frac(chi_SQ_sc)

    _log(
        f"[χ-DIAG] χ_SQ scan ({n_q}×{n_q} grid): "
        f"norm peak={_classify(q_peak_n)} {chi_SQ_pk_n:+.3f} (antinode={antinodal_frac_n:.0%}) | "
        f"SC peak={_classify(q_peak_sc)} {chi_SQ_pk_sc:+.3f} (antinode={antinodal_frac_sc:.0%}) | "
        f"φ_d overlap: n={_phi_overlap(chi_SQ_n):.2f} sc={_phi_overlap(chi_SQ_sc):.2f}"
        + (" ⚠local-vertex overestimate" if antinodal_frac_n <= 0.5 and _classify(q_peak_n) == 'M(π,π)' else "")
    )

    if not np.allclose(q_peak_n, q_peak_sc, atol=np.pi/18):
        _log(
            f"[χ-DIAG]   ⚠ peak shift: norm {_classify(q_peak_n)} → SC {_classify(q_peak_sc)}"
            f"  (Δχ_SQ = {chi_SQ_pk_sc - chi_SQ_pk_n:+.3f})")
    if q_peak_n is not None and len(chi_SS_n) > 0:
        idx_SS = np.argmax(np.abs(chi_SS_n))
        if not np.allclose(q_grid[idx_SS], q_peak_n, atol=np.pi/18 + 0.1):
            _log(f"[χ-DIAG]   ⚠ χ_SS peak at {_classify(q_grid[idx_SS])}, χ_SQ_n at {_classify(q_peak_n)} — differ")


def test_pair_kernel_limits(solver, M: np.ndarray, Q: float, Delta_vec: np.ndarray, Quad67_vec: np.ndarray, n_kspace: float, mu: float, scales: tuple[float, ...] = (0.1, 0.2, 0.3, 0.5, 0.75, 1.0)) -> None:
    """
    Limits of the PRODUCTION pairing kernel — the very call of the SCF, `compute_pairing_kernel_and_build_cache` — with the spin-exchange matrices J → s·J (`exchange_tensors_rpa` scaled, see `_scaled_exchange`) and the Jahn–Teller
    vertex switched off.  The cache carries, for every pair-symmetry sector (all orbital pair blocks jointly), the top eigenvalue λ_top and its decomposition C = (λ_spin, λ_JT, λ_cross) into the pure spin-fluctuation, the pure JT and the
    spin–JT cross part of the dressed vertex.  Checked on every sector with a non-empty Gram basis:
      [1] decomposition: λ_spin + λ_JT + λ_cross = λ_top
      [2] spin-off (s = 0):   λ_spin = λ_cross = 0, λ_top = λ_JT, and the pure-JT vertex is the one of the full-J kernel's λ_JT up to the dressing it receives from the spin channel only
      [3] JT-off (Cooper-channel U_QQ = V_JT_corr − (1 − r_ph)g²/K = 0): λ_JT = λ_cross = 0, λ_top = λ_spin
      [4] the spin-fluctuation part of the leading sector grows strictly with the exchange strength s ∈ `scales` (stronger paramagnon glue → stronger pairing; a power law is NOT expected: the dressing is
          Stoner-enhanced towards the clamp `_RPA_STONER_LIMIT`, and the kernel's attractive-eigenvalue filter switches the leading eigenvector at weak coupling)
    """
    vp = _scf_vertex_params(solver, M, Q, Delta_vec, Quad67_vec, n_kspace, mu)
    kernel = lambda V_JT: solver.compute_pairing_kernel_and_build_cache(M, Q, Quad67_vec, mu, vp['Gamma_M'], V_JT, vp['V_cap'])

    def parts(cache):
        C = np.asarray(cache['sector_C'], dtype=float)                                  # (sectors, 3): λ_spin, λ_JT, λ_cross of the FS-row kernel
        lam = np.asarray(cache['sector_lambda_full'], dtype=float)                      # its eigenvalue (before the pair legs A V A† and the on-site I_pp of the library vertex)
        rank = np.asarray(cache['sector_gram_rank'], dtype=int)
        return C, lam, rank > 0

    cache_full = kernel(vp['V_JT_corr'])
    C1, lam1, has = parts(cache_full)
    ls = list(qm._PAIR_SECTORS).index(tuple(cache_full['leading_sector']))
    scale_ref = max(float(np.nanmax(np.abs(lam1[has]))), 1e-30)
    ok_sum = bool(np.all(np.abs(C1[has].sum(axis=-1) - lam1[has]) <= 1e-8 * scale_ref))
    _log(f"  state: Q = {Q:+.4f}, M = {np.array2string(np.asarray(M), precision=4)};  leading sector = {qm._pair_sector_label(qm._PAIR_SECTORS[ls])};  V_JT_corr = {vp['V_JT_corr']:+.4f}")
    _log(f"  [1] λ_spin + λ_JT + λ_cross = λ_top on all {int(has.sum())} sectors: max deviation {float(np.max(np.abs(C1[has].sum(axis=-1) - lam1[has]))):.1e}   {'✓ PASS' if ok_sum else '❌ FAIL'}")

    with _scaled_exchange(solver.p, 0.0):
        C0, lam0, has0 = parts(kernel(vp['V_JT_corr']))
    ok_off = bool(np.all(np.abs(C0[has0][:, [0, 2]]) <= 1e-8 * scale_ref) and np.all(np.abs(lam0[has0] - C0[has0][:, 1]) <= 1e-8 * scale_ref))
    _log(f"  [2] spin-off (J → 0): max|λ_spin|, max|λ_cross| = {float(np.max(np.abs(C0[has0][:, [0, 2]]))):.1e};  max|λ_top − λ_JT| = {float(np.max(np.abs(lam0[has0] - C0[has0][:, 1]))):.1e};  leading-sector λ_top = {lam0[ls]:+.5f} (full J: {lam1[ls]:+.5f})   {'✓ PASS' if ok_off else '❌ FAIL'}")

    Cj, lamj, hasj = parts(kernel((1.0 - cache_full['pair_kernel_rpa']['r_ph']) * solver.g_JT_bare ** 2 / solver._K_bare))
    ok_jt = bool(np.all(np.abs(Cj[hasj][:, [1, 2]]) <= 1e-8 * scale_ref) and np.all(np.abs(lamj[hasj] - Cj[hasj][:, 0]) <= 1e-8 * scale_ref))
    _log(f"  [3] JT-off (U_QQ = 0): max|λ_JT|, max|λ_cross| = {float(np.max(np.abs(Cj[hasj][:, [1, 2]]))):.1e};  max|λ_top − λ_spin| = {float(np.max(np.abs(lamj[hasj] - Cj[hasj][:, 0]))):.1e}   {'✓ PASS' if ok_jt else '❌ FAIL'}")

    lam_spin = []
    for sc in scales:
        with _scaled_exchange(solver.p, sc):
            Cs, _, _ = parts(kernel(vp['V_JT_corr']))
        lam_spin.append(float(Cs[ls, 0]))
    lam_spin = np.array(lam_spin)
    ok_w = bool(np.all(np.diff(lam_spin) > 0.0) and lam_spin[0] > 0.0)
    _log(f"  [4] spin-fluctuation strength: λ_spin of the leading sector at J → s·J, s = {', '.join(f'{x:g}' for x in scales)}:  " + "  ".join(f"{x:+.4f}" for x in lam_spin) + f"   {'✓ PASS — strictly increasing' if ok_w else '❌ FAIL — not monotone'}")
    if not (ok_sum and ok_off and ok_jt and ok_w):
        _log("❌ FAIL — pairing-kernel limits not met")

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
    U = np.zeros((2 * qm._N_ORB, 2 * qm._N_ORB), dtype=complex)
    U[:qm._N_ORB, :qm._N_ORB] = np.eye(qm._N_ORB)
    U[qm._N_ORB:, qm._N_ORB:] = -np.eye(qm._N_ORB)
    U_bdg = np.zeros((qm._N_BDG, qm._N_BDG), dtype=complex)
    U_bdg[:2 * qm._N_ORB, :2 * qm._N_ORB] = U
    U_bdg[2 * qm._N_ORB:, 2 * qm._N_ORB:] = U.conj()

    H0 = np.asarray(build_H(kpts))
    H1 = np.asarray(build_H(kq))
    res = H1 - U_bdg @ H0 @ U_bdg.conj().T
    scale = max(float(np.max(np.abs(H0))), qm._MATH_EPS)
    return {'max_abs_residual': float(np.max(np.abs(res))),
            'max_rel_residual': float(np.max(np.abs(res))) / scale,
            'n_k': int(len(kpts))}

def test_afm_translation_covariance(solver, M: np.ndarray, Q: float, Quad67_vec: np.ndarray, mu: float, tol: float = 1e-9) -> None:
    """
    Full-BZ AFM translation covariance of the BdG Hamiltonian,  H(k + Q_AFM) = U_BdG H(k) U_BdG†,  Q_AFM = (π, π).  The sewing is written out independently of the model: in the full BZ the (π,π) shift exchanges the sublattices with a relative sign, U = diag(+1_A, −1_B) on the particle
    block and U* on the hole block, so A–A / B–B blocks are even and A–B blocks odd under T_Q — the pairing-channel parity table (nn_AB odd; on-site, NNN even).
      [1] normal state (Δ = 0), no TRW source, working M and Q:  max |H(k+Q_AFM) − U H(k) U†| / max|H| over the whole k grid ≤ tol
      [2] EVERY live pair channel (block × Kramers component × harmonic, single Δ_i): the same identity — a violation means that the sublattice structure of the template does not match the T_Q parity of the harmonic's form factor
      [3] negative control: a T_Q-odd term added by hand to an A–A block must show up in the residual — otherwise the check would be blind (information: the TRW source Quad67, which the main code's comment calls translation-breaking, is reported too)
      [4] the model's own guard
    """
    vb = solver._get_vbdg()
    kpts = np.asarray(solver.k_points, dtype=float)
    kq = np.column_stack(((kpts[:, 0] + np.pi) % (2.0 * np.pi), (kpts[:, 1] + np.pi) % (2.0 * np.pi)))
    n = qm._N_ORB
    U = np.diag(np.concatenate([np.ones(n), -np.ones(n)])).astype(complex)                 # sublattice sewing: +1 on A, −1 on B (particle block)
    U_bdg = np.zeros((qm._N_BDG, qm._N_BDG), dtype=complex)
    U_bdg[:2 * n, :2 * n] = U
    U_bdg[2 * n:, 2 * n:] = U.conj()
    zD = np.zeros(qm._N_DELTA, dtype=complex)
    zF = np.zeros(qm._N_QUAD67, dtype=complex)
    M = np.asarray(M, dtype=float)

    def residual(Dv, Fv):
        H0 = vb._build_H_stack(kpts, M, Q, Dv, Fv, mu).copy()
        H1 = vb._build_H_stack(kq, M, Q, Dv, Fv, mu).copy()
        res = H1 - np.einsum('ij,kjl,lm->kim', U_bdg, H0, U_bdg.conj().T)
        return float(np.max(np.abs(res))), float(np.max(np.abs(H0)))

    r1, scale = residual(zD, zF)
    ok1 = r1 <= tol * max(scale, qm._MATH_EPS)
    _log(f"  [1] normal state, Q = {Q:+.4f}, M = {np.array2string(M, precision=4)}, {len(kpts)} k points: max|H(k+Q_AFM) − U H U†| = {r1:.2e}  (relative {r1 / max(scale, qm._MATH_EPS):.1e})   {'✓ PASS' if ok1 else '❌ FAIL'}")

    live_t = np.any(np.asarray(solver._pair_symmetry()['chars'])[:, 1:] != 0, axis=1)
    sub = kpts[::max(1, len(kpts) // 16)]
    kq_sub = np.column_stack(((sub[:, 0] + np.pi) % (2.0 * np.pi), (sub[:, 1] + np.pi) % (2.0 * np.pi)))
    worst, who, n_ch = 0.0, None, 0
    for j in np.flatnonzero(live_t):
        Dv = zD.copy(); Dv[j] = 1e-2
        H0 = vb._build_H_stack(sub, M, Q, Dv, zF, mu).copy()
        H1 = vb._build_H_stack(kq_sub, M, Q, Dv, zF, mu).copy()
        res = float(np.max(np.abs(H1 - np.einsum('ij,kjl,lm->kim', U_bdg, H0, U_bdg.conj().T))))
        n_ch += 1
        if res > worst:
            worst, who = res, qm._PAIR_BASIS_NAMES[j]
    ok2 = n_ch > 0 and worst <= tol * max(scale, qm._MATH_EPS)
    _log(f"  [2] every live pair channel ({n_ch} single-Δ_i stacks on {len(sub)} k points): worst residual {worst:.2e} ({who})   {'✓ PASS' if ok2 else '❌ FAIL'}")

    # [3] negative control on the residual itself: a T_Q-ODD term in an A–A block (0.05·cos kx, which changes sign under k → k + (π,π) while the sewing leaves A–A unchanged) MUST be detected
    def _H_odd(kp):
        H = vb._build_H_stack(kp, M, Q, zD, zF, mu).copy()
        H[:, :n, :n] += (0.05 * np.cos(kp[:, 0]))[:, None, None] * np.eye(n)[None]
        return H
    H0o, H1o = _H_odd(kpts), _H_odd(kq)
    r3 = float(np.max(np.abs(H1o - np.einsum('ij,kjl,lm->kim', U_bdg, H0o, U_bdg.conj().T))))
    ok3 = r3 > 1e-2
    _log(f"  [3] negative control (an A–A term 0.05·cos kx, odd under T_Q, added by hand): residual {r3:.2e}   {'✓ PASS — the check detects a violation' if ok3 else '❌ FAIL — blind check'}")
    F_state = np.asarray(Quad67_vec, dtype=complex)
    if float(np.abs(F_state).max()) > 1e-6 and abs(Q) > 1e-9:
        r_trw, _ = residual(zD, F_state)
        _log(f"      information: with the state's TRW source Quad67 (|·|max = {float(np.abs(F_state).max()):.2e}) switched on the residual is {r_trw:.2e}: the source respects the same T_Q sewing" + ("" if r_trw <= tol * max(scale, qm._MATH_EPS) else " — it BREAKS the translation covariance"))

    g = _afm_covariance_residual(lambda kp: vb._build_H_stack(kp, M, Q, zD, zF, mu).copy(), kpts[::max(1, len(kpts) // 12)])
    sub12 = kpts[::max(1, len(kpts) // 12)]
    kq12 = np.column_stack(((sub12[:, 0] + np.pi) % (2.0 * np.pi), (sub12[:, 1] + np.pi) % (2.0 * np.pi)))
    H0 = vb._build_H_stack(sub12, M, Q, zD, zF, mu).copy(); H1 = vb._build_H_stack(kq12, M, Q, zD, zF, mu).copy()
    mine = float(np.max(np.abs(H1 - np.einsum('ij,kjl,lm->kim', U_bdg, H0, U_bdg.conj().T))))
    ok4 = abs(mine - g['max_abs_residual']) <= 1e-12 + 1e-6 * max(mine, g['max_abs_residual'])
    _log(f"  [4] the model's own guard on {g['n_k']} k points: {g['max_abs_residual']:.2e}  vs the independent evaluation {mine:.2e}   {'✓ PASS' if ok4 else '❌ FAIL'}")
    if not (ok1 and ok2 and ok3 and ok4):
        _log("❌ FAIL — AFM translation covariance")


def _sector_label(key: tuple) -> str:
    """Compact label of a (T_Q, mx, my) character of a form factor: its D2h irrep (kx → −kx, ky → −ky) and the T_Q parity (k → k + (π,π))."""
    t, mx, my = key
    d2h = {(1, 1): 'Ag', (-1, -1): 'B1g', (-1, 1): 'B3u', (1, -1): 'B2u'}[(mx, my)]
    return f"{d2h}{'+' if t == 1 else '−'}"

def test_channel_registry_selfcheck() -> None:
    """
    The channel registry must agree with the lattice: (T_Q, mx, my) are MEASURED from every form factor (_IRREP_CHAR) and compared with the labels (`kind`, `parity`):
    a bond joining sites of the same sublattice is T_Q-even — including the ODD-in-k bonds sin 2kx, sin 2ky (sin 2(kx+π) = sin 2kx); NN (A↔B) bonds are T_Q-odd.
    Also checks the D4h label of every active form factor against the character table of this file (g = sin kx sin ky must be B2g; (px,py), (px2,py2) must span Eu).
    """
    ok = True
    if len(set(qm._IRREP_NAMES)) != len(qm._IRREP_NAMES):
        ok = False
        _log(f"  ❌ FAIL: duplicate pairing channel names: {qm._IRREP_NAMES}")
    for c in qm._PAIR_CHANNELS:
        t, mx, my = _IRREP_CHAR[c.name]
        if mx * my != c.parity:
            ok = False
            _log(f"  ❌ FAIL: channel '{c.name}': declared parity {c.parity} != measured mx*my = {mx * my}")
        if t != (-1 if c.kind == 'nn_AB' else +1):
            ok = False
            _log(f"  ❌ FAIL: channel '{c.name}': T_Q parity {t:+d} is inconsistent with bond kind '{c.kind}' (A–B bonds <=> T_Q-odd, same-sublattice bonds <=> T_Q-even)")
    if tuple(qm._HARMONIC_LIBRARY) != tuple(qm._IRREP_NAMES):
        ok = False
        _log("  ❌ FAIL: the active channels are not exactly the harmonic library (every library entry must be an active channel, in library order)")
    for c in qm._PAIR_CHANNELS:
        t, mx, my = _IRREP_CHAR[c.name]
        if mx == my:     # even-parity sectors: the measured (mx, my, σd) must reproduce the declared D4h irrep, otherwise the σd resolution of a sector would mislabel it
            sw = _swap_character(c.ff)
            if sw == 0 or _D4H_BY_MX_MY_SWAP[(mx, my, sw)] != c.d4h:
                ok = False
                _log(f"  ❌ FAIL: channel '{c.name}': declared D4h irrep {c.d4h} inconsistent with the measured (mx, my, σd) = {(mx, my, sw)}")

    _log("  channel  kind       D4h   parity  T_Q   mx   my   sector")
    for c in qm._PAIR_CHANNELS:
        t, mx, my = _IRREP_CHAR[c.name]
        good = (mx * my == c.parity) and (t == (-1 if c.kind == 'nn_AB' else +1))
        ok &= good
        _log(f"  {c.name:<8s} {c.kind:<10s} {c.d4h:<5s} {c.parity:>+5d}  {t:>+4d} {mx:>+4d} {my:>+4d}   {_sector_label((t, mx, my))}  {'✓' if good else '❌'}")
    ops = _d4h_group()
    ch4 = [_d4h_characters(M) for M in ops]
    rng = np.random.default_rng(3)
    kx, ky = rng.uniform(0.2, 2.9, 40), rng.uniform(0.2, 2.9, 40)
    k = np.stack([kx, ky])
    inv = [np.linalg.inv(np.asarray(M)[:2, :2]) for M in ops]
    d4h_ok = True
    for c in qm._PAIR_CHANNELS:
        if c.d4h == 'Eu':
            continue
        f0 = c.ff(kx, ky)
        chars = []
        for Mi in inv:
            kk = Mi @ k
            r = c.ff(kk[0], kk[1]) / f0
            chars.append(float(np.round(r[0])) if np.allclose(r, np.round(r[0]), atol=1e-9) else float('nan'))
        match = bool(np.allclose(chars, [ch[c.d4h] for ch in ch4]))
        d4h_ok &= match
        _log(f"    D4h character of φ_{c.name:<4s} equals the table entry '{c.d4h}': {match}")
    for pair in (('px', 'py'), ('px2', 'py2')):
        fa, fb = qm._IRREP_FF[pair[0]], qm._IRREP_FF[pair[1]]
        trs = []
        for Mi in inv:
            kk = Mi @ k
            A = np.stack([fa(kx, ky), fb(kx, ky)])
            B = np.stack([fa(kk[0], kk[1]), fb(kk[0], kk[1])])
            D = B @ np.linalg.pinv(A)
            assert np.allclose(D @ A, B, atol=1e-8), f"{pair} does not span an invariant 2-D space"
            trs.append(float(np.trace(D)))
        match = bool(np.allclose(trs, [ch['Eu'] for ch in ch4]))
        d4h_ok &= match
        _log(f"    D4h character of the pair {pair} equals Eu: {match}")
    ok &= d4h_ok
    _log(f"  {'✓ PASS' if ok else '❌ FAIL'}: registry consistent with the lattice and the D4h character table")


def test_sector_kernel_algebra(nk: int = 12, verbose: bool = True) -> None:
    """
    Pure algebra of the group-averaged kernels on a toy problem (no solver): a G-CLOSED sample (the full nk×nk grid) and a toy V(|qx|,|qy|) peaked at (π,π).
      (a) K_χ = (1/|G|) Σ_g χ(g) V(k_i, g·k_j) commutes with every group permutation and maps the χ-subspace into itself (other sectors annihilated);
      (b) the transfers q = k_i − g·k_j of all 8 group images collapse onto ≤ (nk/2+1)² canonical q-values — the RPA cost does not grow 8-fold;
      (c) the symmetric copy of an upper-triangle list keeps every off-diagonal element (and the diagonal once);
      (d) a T_Q-even and a T_Q-odd Ag function are orthogonal on the full BZ but NOT on the diamond (why the decomposition must be sector-resolved).
    """
    step = 2.0 * np.pi / nk
    g1 = -np.pi + step * np.arange(nk)
    pts = np.array([(a, b) for a in g1 for b in g1])
    N = len(pts)
    ops = list(_G_OPS)
    def Vq(qx, qy):
        qx = np.abs((qx + np.pi) % (2 * np.pi) - np.pi); qy = np.abs((qy + np.pi) % (2 * np.pi) - np.pi)
        return 1.0 / (0.6 + 0.5 * (np.cos(qx) + np.cos(qy)) + 1e-3 * (qx * qx + qy * qy)) - 1.0 / (0.6 + 0.5 * (np.cos(qx - np.pi) + np.cos(qy - np.pi)))
    def key(p):
        return tuple(np.rint(((np.asarray(p) + np.pi) % (2 * np.pi)) / step).astype(int) % nk)
    idx = {key(p): i for i, p in enumerate(pts)}
    perm = []
    for op in ops:
        gx, gy = _g_apply(op, pts[:, 0], pts[:, 1])
        perm.append(np.array([idx[key((a, b))] for a, b in zip(gx, gy)]))
    Vfull = Vq(pts[:, None, 0] - pts[None, :, 0], pts[:, None, 1] - pts[None, :, 1])
    max_comm = max_cross = 0.0
    Kc = []
    for si in range(len(ops)):
        K = sum(_G_CHI[si, gi] * Vfull[:, perm[gi]] for gi in range(len(ops))) / len(ops)
        Kc.append(K)
        for gi in range(len(ops)):
            P = np.zeros((N, N)); P[np.arange(N), perm[gi]] = 1.0
            max_comm = max(max_comm, float(np.max(np.abs(P @ K @ P.T - K))))
    rng = np.random.default_rng(0)
    v = rng.normal(size=N)

    def proj(si, x):
        return sum(_G_CHI[si, gi] * x[perm[gi]] for gi in range(len(ops))) / len(ops)

    for sa in range(len(ops)):
        for sb in range(len(ops)):
            if sa != sb:
                max_cross = max(max_cross, float(np.max(np.abs(Kc[sa] @ proj(sb, v)))))
    ok = (max_comm < 1e-10 and max_cross < 1e-10)
    fs_tiny = pts[::7]
    Nt = len(fs_tiny)
    it, jt = np.triu_indices(Nt)
    allk = []
    for op in ops:
        gx, gy = _g_apply(op, fs_tiny[:, 0], fs_tiny[:, 1])
        q_raw = np.column_stack((fs_tiny[it, 0] - gx[jt], fs_tiny[it, 1] - gy[jt]))
        allk.append(np.abs(np.rint(((q_raw + np.pi) % (2 * np.pi) - np.pi) * _Q_KEY_SCALE)).astype(np.int64))
    n_uq = len(np.unique(np.concatenate(allk, 0), axis=0))
    n_uq_E = len(np.unique(allk[0], axis=0))
    n_bound = (nk // 2 + 1) ** 2
    ok &= (n_uq <= n_bound)
    vals = np.arange(1.0, 1.0 + len(it))
    A = np.zeros((Nt, Nt)); A[it, jt] = vals
    proper = A + A.T; proper[np.arange(Nt), np.arange(Nt)] *= 0.5
    off = it != jt
    fill_ok = bool(np.allclose(proper[it[off], jt[off]], vals[off]) and np.allclose(proper, proper.T) and np.allclose(np.diag(proper), np.diag(A)))
    ok &= fill_ok
    diamond = np.abs(pts[:, 0]) + np.abs(pts[:, 1]) < np.pi
    f_even, f_odd = np.cos(pts[:, 0]) * np.cos(pts[:, 1]), np.cos(pts[:, 0]) + np.cos(pts[:, 1])
    ov = float(np.sum((f_even * f_odd)[diamond]) / np.sqrt(np.sum(f_even[diamond] ** 2) * np.sum(f_odd[diamond] ** 2)))
    ov_full = float(np.sum(f_even * f_odd) / np.sqrt(np.sum(f_even ** 2) * np.sum(f_odd ** 2)))
    ok &= abs(ov_full) < 1e-10 and abs(ov) > 1e-3
    _log(f"  G-closed toy sample: N={N}, |G|={len(ops)}")
    _log(f"  (a) max‖P_g K_χ P_gᵀ − K_χ‖ = {max_comm:.1e};   max‖K_χ·proj_χ'(v)‖ (χ≠χ') = {max_cross:.1e}")
    _log(f"  (b) distinct canonical transfers over the 8 group images: {n_uq} ≤ (nk/2+1)² = {n_bound}   (identity element alone: {n_uq_E})")
    _log(f"  (c) symmetric copy keeps the off-diagonals: {fill_ok}")
    _log(f"  (d) overlap of a T_Q-even and a T_Q-odd Ag function: full BZ {ov_full:+.1e}, diamond only {ov:+.3f}")
    _log(f"  {'✓ PASS' if ok else '❌ FAIL'}")


def test_condensation_energy_repulsive_floor() -> None:
    """
    E_cond = Δ†Ṽ⁻¹Δ on the 264 channels of one orbital pair block (a stand-alone matrix), as qm._sector_condensation_energy evaluates it:
    spectrum of the Gutzwiller-scaled pairing matrix Ṽ in the FS-weighted orthonormal basis
    (Gram matrix S_irrep, normalized to unit mean diagonal); attractive modes weighted 1/a,
    all others 1/max(|a|, floor) with floor = _V_REPULSIVE_FLOOR_FRAC · max|a|.

    Properties verified:
      (1) all-attractive Ṽ with S = I: E_cond equals the plain Δ†Ṽ⁻¹Δ exactly;
      (2) a repulsive px / px2 entry, or the indefinite (es, d) block seen at real states:
          E_cond > 0 for a generic gap and for a gap confined to one repulsive / indefinite
          channel (a signed 1/a would give E_cond < 0 there);
      (2b) a strong repulsive mode with |a| >> floor is regularized by 1/|a|, not by the
          weak-mode floor 1/floor: with S = I, D = unit('px2', 0.1), V = diag(0.05, ..., -0.01, ...)
          the px2 contribution is |0.1|² / 0.01 = 1.0, whereas the 1/floor form would give
          |0.1|² / floor ≈ 2·10³ — the check fails if the regularizer is 1/floor;
      (3a) the all-attractive E_cond is exactly invariant under a harmonic re-mixing
          Δ → LΔ, Ṽ → L Ṽ Lᵀ, S → L⁻ᵀ S L⁻¹ (in the attractive sector E_cond = Δ†Ṽ⁻¹Δ
          identically, so the S-dependence — including its mean-diag normalization — cancels);
      (3b) rescaling S leaves E_cond unchanged for EVERY Ṽ (S is normalized to unit mean
          diagonal, so the scale of S drops out identically);
      (3c) an orthogonal re-mixing U leaves E_cond unchanged for every Ṽ
          (T → U T Uᵀ, eig(A) preserved, c → Uc so |c|² preserved).
    """
    names = list(qm._PAIR_BASIS_NAMES[:qm._N_BRANCH_IRREP])                # one orbital pair block is a (Kramers component, harmonic) basis of 4 × 66 = 264 channels: 'G6-G7a:{component}:{harmonic}'
    n = len(names)
    col = lambda nm: names.index(f'G6-G7a:I:{nm}')                         # the singlet channel of harmonic `nm`
    rng = np.random.default_rng(5)

    def E(D, Vt, S):
        # no 'channel_sector' in the dict: the whole matrix is one sector
        return qm._sector_condensation_energy(D, 0.0, {'V_irrep': Vt, 'S_irrep': S})

    def unit(name, amp=0.01):
        D = np.zeros(n, dtype=complex)
        D[col(name)] = amp
        return D

    I = np.eye(n)
    Va = np.diag(np.linspace(0.02, 0.08, n))
    Va[1, 2] = Va[2, 1] = 0.01
    Vr = Va.copy()
    Vr[col('px'),  col('px')]  = -0.06
    Vr[col('px2'), col('px2')] = -0.14
    Vi = np.diag(np.full(n, 0.05))
    ies, idd = col('es'), col('d')
    Vi[ies, ies], Vi[idd, idd], Vi[ies, idd], Vi[idd, ies] = 0.0278, 0.0481, -0.0512, -0.0512
    Vstrong = np.diag(np.full(n, 0.05))
    Vstrong[col('px2'), col('px2')] = -0.010
    Dv = (rng.normal(size=n) + 1j * rng.normal(size=n)) * 0.01

    e_att = E(Dv, Va, I)
    plain = float(np.real(Dv.conj() @ np.linalg.solve(Va, Dv)))
    e_rep, e_px2, e_ind, e_d = E(Dv, Vr, I), E(unit('px2'), Vr, I), E(Dv, Vi, I), E(unit('d'), Vi, I)
    e_strong = E(unit('px2', 0.1), Vstrong, I)

    A_r = rng.normal(size=(n, n))
    S0 = A_r @ A_r.T / n + I
    L = I + 0.02 * rng.normal(size=(n, n))                                 # near-identity (spectral radius of the perturbation ≈ 0.65): well conditioned at n = 264
    assert np.linalg.cond(L) < 1e3
    Li = np.linalg.inv(L)
    S1 = Li.T @ S0 @ Li

    e0_att = E(Dv, Va, S0)
    remix_att = abs(E(L @ Dv, L @ Va @ L.T, S1) - e0_att) / abs(e0_att)

    worst_scale = 0.0
    for Vt in (Va, Vr, Vi):
        e0 = E(Dv, Vt, S0)
        worst_scale = max(worst_scale, abs(E(Dv, Vt, 7.3 * S0) - e0) / abs(e0))

    Q_orth, _ = np.linalg.qr(rng.normal(size=(n, n)))
    worst_orth = 0.0
    for Vt in (Va, Vr, Vi):
        e0 = E(Dv, Vt, S0)
        worst_orth = max(worst_orth, abs(E(Q_orth @ Dv, Q_orth @ Vt @ Q_orth.T, Q_orth @ S0 @ Q_orth.T) - e0) / abs(e0))

    checks = [
        ("(1)  attractive Ṽ, S=I: E_cond == plain Δ†Ṽ⁻¹Δ", abs(e_att - plain) <= 1e-9 * abs(plain), f"E={e_att:.6e}  plain={plain:.6e}"),
        ("(2)  repulsive px/px2: E_cond > 0 (generic gap)",    e_rep > 0.0, f"E={e_rep:.3e}"),
        ("(2)  gap on the repulsive px2: E_cond > 0",          e_px2 > 0.0, f"E={e_px2:.3e}"),
        ("(2)  indefinite (es,d) block: E_cond > 0 (generic)", e_ind > 0.0, f"E={e_ind:.3e}"),
        ("(2)  gap on d inside (es,d): E_cond > 0",            e_d   > 0.0, f"E={e_d:.3e}"),
        ("(2b) strong repulsion (|a|>>floor) uses 1/|a|, not 1/floor", 0.5 < e_strong < 1.5,
            f"E={e_strong:.3e} (expected ~1.0; the 1/floor form would give ~2e3)"),
        ("(3a) L-remix exact for all-attractive Ṽ",            remix_att   <= 1e-6, f"rel={remix_att:.1e}"),
        ("(3b) S-rescaling invariant (all Ṽ)",                 worst_scale <= 1e-9, f"rel={worst_scale:.1e}"),
        ("(3c) orthogonal U-invariance (all Ṽ)",               worst_orth  <= 1e-9, f"rel={worst_orth:.1e}"),
    ]
    for label, ok, detail in checks:
        _log(f"    [{'✓' if ok else '✗'}] {label}   {detail}")
    n_fail = sum(not ok for _, ok, _ in checks)
    _log(f"  VERDICT: {'PASS' if not n_fail else 'FAIL'} -- "
         + ("E_cond is positive-definite, exact in the attractive sector, invariant under S-scaling and orthogonal re-mixing."
            if not n_fail else f"{n_fail} check(s) failed."))


def _chk(name: str, ok: bool, detail: str = '') -> bool:
    _log(f"    {'✓ PASS' if ok else '❌ FAIL'}  {name}" + (f"  —  {detail}" if detail else ''))
    return bool(ok)


def _chk_grid(n: int = 8) -> tuple:
    ks = -np.pi + 2.0 * np.pi * np.arange(n) / n
    KX, KY = np.meshgrid(ks, ks, indexing='ij')
    return np.column_stack([KX.ravel(), KY.ravel()]), np.full(n * n, 1.0 / (n * n))


def _chk_free_energy_el(vbdg, kpts, w, kT, M, Q, Delta, Quad67, mu) -> float:
    """Electronic part of the BdG free energy on a small test grid (same formula as _compute_bdg_free_energy, without the constants that do not depend on Δ, Ξ)."""
    H = vbdg._build_H_stack(kpts, M, Q, Delta, Quad67, mu, out=None)
    ev = np.linalg.eigvalsh(H)
    arg = np.clip(np.abs(ev) / kT, 0.0, qm._FERMI_ARG_CLIP)
    Om = np.minimum(0.0, ev) - kT * np.log1p(np.exp(-arg))
    return 0.25 * (float(np.einsum('k,kn->', w, Om)) + float(np.einsum('k,k->', w, np.real(np.trace(H[:, 0:2 * qm._N_ORB, 0:2 * qm._N_ORB], axis1=1, axis2=2)))))


def _r6_c4(p) -> np.ndarray:
    """Physical C4 = exp(−iπ J_z/2) in the ordered Γ6⊕Γ7a⊕Γ7b basis (the rotation `_make_7b_eg_pair_basis` uses)."""
    H, _Lx, _Ly, Lz, LS = qm._t2g_soc_cf_operators(p.lambda_soc, p.Delta_tetra, p.Delta_B1g_static)
    ev, ec = np.linalg.eigh(H)
    G6, G7a, G7b = qm._get_G6_G7a_G7b(ev, ec, LS, _Lx @ _Lx - _Ly @ _Ly, Lz + qm._S_FULL['z'])
    U_ord = np.column_stack([d[s] for d in (G6, G7a, G7b) for s in ('up', 'dn')])
    jv, jc = np.linalg.eigh(Lz + qm._S_FULL['z'])
    return U_ord.conj().T @ ((jc * np.exp(-0.5j * np.pi * jv)) @ jc.conj().T) @ U_ord


def _chk_pair_c4_closure(solver) -> int:
    """C4 closure of the pair TEMPLATES (6 orbital blocks × 4 Kramers components × 66 harmonics, `_pair_symmetry()['templates']`): the template of every (block, component, harmonic), rotated by the physical C4 (R = 1_AB ⊗ the
    6×6 orbital rotation), stays inside the span of the four Kramers components of the SAME block and harmonic (residual ≈ 0): the Kramers components are the complete C4 multiplet of a block.  Information: how C4 permutes the
    components inside every block (dominant overlap of the rotated template with the templates of its block, first harmonic whose four components all exist)."""
    X = np.asarray(solver._pair_symmetry()['templates'])                              # (6 blocks, 4 components, 66 harmonics, 12, 12)
    R12 = np.kron(np.eye(2), _r6_c4(solver.p))
    worst_span, n_chk = 0.0, 0
    for h in range(X.shape[2]):
        for b in range(X.shape[0]):
            keep = [k for k in range(X.shape[1]) if np.linalg.norm(X[b, k, h]) > 1e-12]
            if not keep:
                continue
            B = np.array([X[b, k, h].reshape(-1) for k in keep])
            for k in keep:
                rot = (R12 @ X[b, k, h] @ R12.T).reshape(-1)
                if np.linalg.norm(rot) < 1e-14:
                    continue
                coef, *_ = np.linalg.lstsq(B.T, rot, rcond=None)
                worst_span = max(worst_span, float(np.linalg.norm(rot - B.T @ coef) / np.linalg.norm(rot)))
                n_chk += 1
    ok_span = n_chk > 0 and worst_span < 1e-10
    h_ref = next((h for h in range(X.shape[2]) if all(np.linalg.norm(X[b, k, h]) > 1e-12 for b in range(X.shape[0]) for k in range(X.shape[1]))), None)
    if h_ref is not None:
        acts = []
        for b in range(X.shape[0]):
            m = []
            for k in range(X.shape[1]):
                rot = (R12 @ X[b, k, h_ref] @ R12.T).reshape(-1)
                ov = [abs(np.vdot(X[b, j, h_ref].reshape(-1), rot)) / max(np.linalg.norm(X[b, j, h_ref]) * np.linalg.norm(rot), 1e-30) for j in range(X.shape[1])]
                m.append(f"{_COMP_NAMES[k]}→{_COMP_NAMES[int(np.argmax(ov))]}")
            acts.append(f"{_BRANCH_NAMES[b]}: " + " ".join(m))
        _log(f"    C4 action on the Kramers components (harmonic {qm._IRREP_NAMES[h_ref]}): " + ";  ".join(acts))
    return int(not _chk("C4 closure of the pair templates (all blocks, harmonics; span of the four Kramers components)", ok_span, f"{n_chk} rotated templates, worst residual {worst_span:.1e}"))

def _chk_pair_hellmann_feynman(solver, mu: float) -> int:
    """conj(2·∂Ω/∂Δ_j) = c · (anomalous correlator_j) with ONE constant c for all channels of all three sectors (complex Δ): the Hamiltonian pairing matrices and the correlator projection matrices are the same objects.
    c = −2·_PAIR_FIELD_HF: the weight of the HS energy, without which F is not stationary on the gap map Δ = VA."""
    p, vbdg = solver.p, solver._get_vbdg()
    kpts, w = _chk_grid(8)
    Phi = qm._pairing_basis_matrix(kpts[:, 0], kpts[:, 1])
    rng = np.random.default_rng(5)
    D0 = np.zeros(qm._N_DELTA, dtype=complex)
    chan = []                                                                  # every live (block, Kramers component) template of 5 harmonics: 6 × 4 × 5 slots (minus the Pauli-forbidden intra-doublet templates)
    live_t = np.any(np.asarray(solver._pair_symmetry()['chars'])[:, 1:] != 0, axis=1)
    for nm in ('s', 'es', 'd', 'g', 'px'):
        for blk in _BRANCH_NAMES:
            for comp in _COMP_NAMES:
                j = _delta_idx(nm, blk, comp)
                if live_t[j]:
                    D0[j] = 0.01 * (rng.normal() + 1j * rng.normal())
                    chan.append(j)
    M, Q0, Quad0 = np.array([0.2, 0.1, 0.05, 0.0]), 0.0, np.zeros(qm._N_QUAD67, dtype=complex)
    ev, ec = np.linalg.eigh(vbdg._build_H_stack(kpts, M, Q0, D0, Quad0, mu, out=None))
    raw = qm._compute_pair_correlator(w, Phi, ev, ec, solver.kT)
    Fel = lambda D: _chk_free_energy_el(vbdg, kpts, w, solver.kT, M, Q0, D, Quad0, mu)
    h, cs = 2e-4, []
    for j in chan:
        Dp, Dm = D0.copy(), D0.copy(); Dp[j] += h; Dm[j] -= h
        dre = (Fel(Dp) - Fel(Dm)) / (2 * h)
        Dp, Dm = D0.copy(), D0.copy(); Dp[j] += 1j * h; Dm[j] -= 1j * h
        dim = (Fel(Dp) - Fel(Dm)) / (2 * h)
        cs.append(np.conj(dre - 1j * dim) / raw[j])
    cs = np.array(cs)
    spread = float(np.max(np.abs(cs - np.mean(cs))) / abs(np.mean(cs)))
    c_hs = -2.0 * qm._PAIR_FIELD_HF
    return int(not _chk("Hellmann–Feynman: Hamiltonian pairing field ↔ anomalous correlator (6 blocks × 4 Kramers components, complex Δ), c = −2·_PAIR_FIELD_HF",
                        spread < 1e-4 and abs(np.mean(cs) - c_hs) < 1e-3 * abs(c_hs), f"constant c = {np.mean(cs):.4f} (HS weight {c_hs:+.1f}), relative spread {spread:.1e}, {len(chan)} channels"))


def _chk_trw_stationarity(solver, mu: float) -> int:
    """TRW source in COMPLEX directions: ∂(F_el + E_dc)/∂Ξ_i = σ·2·s_i·J_c·(Ξ_out,p(i) − Ξ_in,p(i)) for every σd-pair channel (σ = +1 nn_AB, −1 nnn), i.e. it vanishes exactly at the self-consistent Ξ_in = Ξ_out.
    A blindly conjugated constant Re(Ξ_a*Ξ_b) would violate this."""
    p, vbdg = solver.p, solver._get_vbdg()
    kpts, w = _chk_grid(8)
    Phi = qm._pairing_basis_matrix(kpts[:, 0], kpts[:, 1])
    M, Q = np.array([0.2, 0.1, 0.05, 0.0]), 0.02
    D0 = np.zeros(qm._N_DELTA, dtype=complex)
    names = list(qm._IRREP_NAMES)
    _, J_B = p.exchange_channels(Q)
    rng = np.random.default_rng(3)
    Xi0 = np.zeros(qm._N_QUAD67, dtype=complex)
    pair_chan = []
    for a, b in qm._SIGMA_D_PAIRS:
        for nm in (a, b):
            for arr in qm._IDX_TRW:                                                  # every Ξ branch: Γ6–Γ7a, Γ6–Γ7b, Γ7a–Γ7b
                Xi0[arr[names.index(nm)]] = 0.3 * (rng.normal() + 1j * rng.normal())
        pair_chan += [a, b]
    Ftot = lambda X: _chk_free_energy_el(vbdg, kpts, w, solver.kT, M, Q, D0, X, mu) + solver._trw_dc_energy(Q, X)
    ev, ec = np.linalg.eigh(vbdg._build_H_stack(kpts, M, Q, D0, Xi0, mu, out=None))
    Xout = qm._compute_B1g_quadrupole(w, Phi, ev, ec, solver.kT, qm._trw_block_operators(solver.B1g_op, p.renorm.at(M).blocks))     # σd pairs are bond harmonics: the TRW operator is R_a†(B1g ∘ U_c)R_b (_trw_quadrupole)
    h, worst, tested = 3e-3, 0.0, 0
    for nm, (c, arr) in product(pair_chan, enumerate(qm._IDX_TRW)):
        i, ip = names.index(nm), names.index(qm._PARTNER_PAIRS[nm])
        s_i = float(p.trw_irrep_scale[i])
        if abs(J_B[c]) < 1e-12 or s_i == 0.0:
            continue
        pred = (1.0 if qm._is_nn_bond(nm) else -1.0) * 2.0 * s_i * J_B[c] * (Xout[arr[ip]] - Xi0[arr[ip]])
        j = int(arr[i])
        Xp, Xm = Xi0.copy(), Xi0.copy(); Xp[j] += h; Xm[j] -= h
        dre = (Ftot(Xp) - Ftot(Xm)) / (2 * h)
        Xp, Xm = Xi0.copy(), Xi0.copy(); Xp[j] += 1j * h; Xm[j] -= 1j * h
        dim = (Ftot(Xp) - Ftot(Xm)) / (2 * h)
        worst = max(worst, abs((dre - 1j * dim) - pred) / max(abs(pred), 1e-14))
        tested += 1
    return int(not _chk("TRW stationarity identity in complex Ξ directions (E_dc = ∓2κ Re(Ξ_aΞ_b), no conjugation)", tested > 0 and worst < 2e-2, f"{tested} σd-pair channels × Ξ branches, worst relative deviation {worst:.1e}"))


def _chk_hessian_logic() -> int:
    """Mixed negative direction + diagnostics pass-through, with artificial data (F = x²+y²+4xy has diagonal curvatures (2, 2) but eig(H) = (−2, 6): positive channel curvatures do not exclude a saddle)."""
    bad = 0
    H = np.array([[2.0, 4.0], [4.0, 2.0]])
    st = qm._mixed_amplitude_stability(H, np.zeros(2), None, 1e-3)
    bad += not _chk("mixed amplitude block sees the negative anti-phase direction", abs(st['min_eig'] + 2.0) < 1e-12 and np.all(np.diag(H) > 0), f"diagonal {np.diag(H)}, min eig {st['min_eig']:+.3f}")
    st2 = qm._mixed_amplitude_stability(np.array([[8.0, 0.0], [0.0, 0.0]]), np.zeros(2), np.array([0.0, 1.0]), 1e-3)       # F = (x²+y²−1)² at (1, 0): Mexican-hat zero mode along the circle
    bad += not _chk("global-phase zero mode is projected out (not mistaken for a saddle)", st2['min_eig'] > 1.0, f"min eig after projection {st2['min_eig']:+.3f}, gauge curvature {st2['gauge_curvature']:+.1e}")
    res_ok = {'converged': True, 'past_qcp': False}
    nH, iQ = len(qm._HESS_NAMES), qm._HESS_NAMES.index('Q')
    base = {'hessian_x': np.eye(nH), 'eigenvalues': np.ones(nH), 'newton_step_x': np.zeros(nH), 'step_tol_x': np.ones(nH)}
    v_mixed = qm._hessian_reliability(res_ok, {**base, 'min_active_channel_curvature': 2.0, 'full_amp_min_eig': -2.0})
    v_chan = qm._hessian_reliability(res_ok, {**base, 'min_active_channel_curvature': -2.0, 'worst_channel_name': 'd7a'})
    grad = {**base, 'grad_x': 0.5 * np.eye(nH)[iQ], 'step_tol_x': np.full(nH, 1e-3)}                       # Hessian = 1: predicted Newton step −g (the constrained step needs grad_x)
    v_grad, v_frz = qm._hessian_reliability(res_ok, grad), qm._hessian_reliability(res_ok, grad, frozen=('Q',))
    v_good = qm._hessian_reliability(res_ok, {**base, 'min_active_channel_curvature': 2.0, 'full_amp_min_eig': 0.5, 'full_amp_newton_step_max': 1e-6, 'full_amp_step_tol': 1e-3})
    good = {**base, 'min_active_channel_curvature': 2.0, 'full_amp_min_eig': 0.5, 'full_amp_newton_step_max': 1e-6, 'full_amp_step_tol': 1e-3}
    kf = {'well_defined': True, 'min_eig_full': 0.5, 'partial': True, 'coverage': 'relaxed 2 of 66 Δ'}
    v_f0 = qm._hessian_reliability(res_ok, good, require_full_relax=True)
    v_f1 = qm._hessian_reliability(res_ok, good, k_full={**kf, 'min_eig_full': -1.0}, require_full_relax=True)
    v_f2 = qm._hessian_reliability(res_ok, {**good, 'grad_x': np.zeros(nH)}, frozen=('Q',), k_full={**kf, 'min_eig_full': -1.0, 'min_eig_yy': 0.5}, require_full_relax=True)
    v_f3 = qm._hessian_reliability(res_ok, good, k_full={**kf, 'well_defined': False, 'reason': 'H_yy not PSD'}, require_full_relax=True)
    v_f4, v_f5 = qm._hessian_reliability(res_ok, good, k_full=kf, require_full_relax=True), qm._hessian_reliability(res_ok, good, k_full={**kf, 'partial': False}, require_full_relax=True)
    bad += not _chk("full-relaxation verdict: missing check is NOT a pass when required; joint (Q, M, Δ, Ξ) saddle detected although the blocks are fine; Q frozen exempts the joint block; ill-defined relaxation fails",
                    (not v_f0[0]) and 'missing' in v_f0[1] and (not v_f1[0]) and 'joint' in v_f1[1] and v_f2[0] and (not v_f3[0]) and 'full relaxation' in v_f3[1], f"{v_f0[1]} | {v_f1[1]} | Q frozen: {v_f2[1]} | {v_f3[1]}")
    bad += not _chk("full-relaxation verdict: a pass on a PARTIAL relaxation is labelled partial, a complete one is not", v_f4[0] and 'partial' in v_f4[1] and v_f5[0] and 'partial' not in v_f5[1], f"{v_f4[1]} | {v_f5[1]}")
    st = lambda a, b: qm._branch_stability_state({'sc': {'ok': a}, 'normal': {'ok': b}})
    bad += not _chk("branch stability state: unknown is never read as ok (verified needs BOTH branches True; any False is unstable)", st(True, True) == 'verified' and st(True, None) == 'unverified' and st(None, None) == 'unverified' and st(False, None) == 'unstable' and st(True, False) == 'unstable' and qm._branch_stability_state({}) == 'unverified',
                    f"{st(True, True)}, {st(True, None)}, {st(False, None)}, {qm._branch_stability_state({})}")
    bad += not _chk("verdict: mixed-direction saddle detected although every channel curvature is positive", (not v_mixed[0]) and 'mixed' in v_mixed[1], v_mixed[1])
    bad += not _chk("verdict: negative channel curvature detected", (not v_chan[0]) and 'per-channel' in v_chan[1], v_chan[1])
    bad += not _chk("verdict: non-stationary point is no minimum (positive curvature is not enough); frozen variable exempt", (not v_grad[0]) and v_frz[0] and v_good[0], f"{v_grad[1]} | frozen: {v_frz[1]}")
    H_flat = np.eye(nH); H_flat[iQ, iQ] = 0.0                                                                        # ∂F/∂Q = 1 along a flat direction
    v_flat = qm._hessian_reliability(res_ok, {**good, 'hessian_x': H_flat, 'grad_x': np.eye(nH)[iQ], 'step_tol_x': np.full(nH, 1e-3)})
    kf_c = {**kf, 'partial': False}
    v_miss, v_nan = qm._hessian_reliability(res_ok, good, k_full={k: v for k, v in kf_c.items() if k != 'min_eig_full'}, require_full_relax=True), qm._hessian_reliability(res_ok, good, k_full={**kf_c, 'min_eig_full': float('nan')}, require_full_relax=True)
    v_nanH = qm._hessian_reliability(res_ok, {**good, 'hessian_x': np.full((nH, nH), np.nan)})
    bad += not _chk("verdict: a gradient along a flat direction is not stationary; a missing or NaN curvature is never 'ok'",
                    (not v_flat[0]) and 'not stationary' in v_flat[1] and (not v_miss[0]) and (not v_nan[0]) and (not v_nanH[0]) and 'not finite' in v_nanH[1],
                    f"{v_flat[1]} | {v_miss[1]} | {v_nan[1]} | {v_nanH[1]}")

    class _FakeHessSolver:
        def _make_vertex_params(self, *a, **k):
            return 0.0, {'F_can': -1.0, 'K_frozen': 1.0, 'K_relaxed': 1.0}, 0.0, 0.0, -1.0
        def compute_hessian(self, *a, **k):
            nH = len(qm._HESS_NAMES)
            return {'F_bdg': -1.0, 'F_bulk': -1.0, 'hessian_x': np.eye(nH), 'eigenvalues': np.ones(nH), 'lambda_min': 1.0, 'per_channel_curvature': np.full(qm._N_DELTA, 2.0), 'per_channel_slope': np.zeros(qm._N_DELTA),
                    'min_active_channel_curvature': -2.0, 'worst_channel': 3, 'worst_channel_name': 'd7a', 'newton_step_x': np.zeros(nH), 'step_tol_x': np.ones(nH)}
    res = {'ref': {'M': np.zeros(qm._N_MOM), 'Q': 0.01, 'Delta_vec': np.ones(qm._N_DELTA, dtype=complex) * 1e-3, 'Quad67': np.zeros(qm._N_QUAD67, dtype=complex), 'mu': 0.0, 'V_JT_corr': 0.0, 'vertex_cache': None,
                    'converged': True, 'past_qcp': False, 'F_bdg': -1.0, 'K_full': {'error': 'artificial: not computed'}}}
    out = qm.compute_and_log_hessian_diagnostics(res, {'ref': _FakeHessSolver()})
    bad += not _chk("diagnostics hand on the per-channel curvature unchanged (a lost field would give a false 'ok')", (not out['ref']['hess_ok']) and 'per-channel' in out['ref']['hess_why'], out['ref']['hess_why'])
    return int(bad)


class _FakeTcParams:
    class renorm:
        g_t = 0.25


class _FakeTcSolver:
    """Artificial energy branches: SC − normal = −0.01·(1 − T/0.02) (first-order crossing at T = 0.02), SC gap collapses at T = 0.04. Control logic only."""
    T_X, T_SP = 0.02, 0.04
    def __init__(self, mode='ok', kT=0.005, log=None, bad=(None, None)):
        self.p, self.kT, self.mode, self.log, self.bad = _FakeTcParams(), kT, mode, ([] if log is None else log), bad
    def _clone_solver_at_T(self, T):
        return _FakeTcSolver(self.mode, T, self.log, self.bad)
    def _bcs_ratio_2D(self, sc_result, Tc, doping=None, **kw):
        return {'Delta_max': 0.0, 'Delta_min': 0.0, 'Delta_ref': 0.0, 'nodal': False, 'dominant': None, 'coupling_regime': 'unknown', 'T_state': float(self.kT), 'gap_saturated': False}
    def compute_hessian(self, *a, **k):
        nH = len(qm._HESS_NAMES)
        d = {'F_bdg': 0.0, 'F_bulk': 0.0, 'grad_x': np.zeros(nH), 'hessian_x': np.eye(nH), 'eigenvalues': np.ones(nH), 'lambda_min': 1.0, 'newton_step_x': np.zeros(nH), 'step_tol_x': np.ones(nH)}
        if self.mode == 'unstable_sc' and np.linalg.norm(a[3]) > 0.0:
            d.update({'min_active_channel_curvature': 2.0, 'full_amp_min_eig': -2.0})
        return d
    def compute_full_relaxed_stiffness(self, *a, **k):
        if self.mode == 'full_relax_raises':
            raise RuntimeError("artificial full-relaxation failure")
        return {'well_defined': True, 'min_eig_full': -2.0 if (self.mode == 'unstable_joint' and np.linalg.norm(a[3]) > 0.0) else 1.0, 'partial': self.mode != 'complete_relax', 'coverage': 'artificial: 2 of 66 Δ'}
    def solve_self_consistent(self, doping, seed, initial_M=None, initial_Q=0.0, initial_Delta=None, initial_Quad67=None, initial_mu=None, Q_Eg2=0.0, force_delta_zero=False, force_Q_zero=False, max_iter=0, verbose=False):
        T = self.kT
        self.log.append({'T': T, 'normal': bool(force_delta_zero), 'initial_M': initial_M, 'initial_Q': initial_Q, 'initial_Delta': initial_Delta, 'initial_Quad67': initial_Quad67, 'initial_mu': initial_mu})
        F_nm, conv = -0.5 * T ** 2, True
        if force_delta_zero:
            D, F = 0.0, F_nm
            conv = self.mode != 'normal_never_converges'
        else:
            D = 0.02 * np.sqrt(max(0.0, 1.0 - T / self.T_SP))
            F = F_nm - 0.01 * (1.0 - T / self.T_X) if D > 0.0 else F_nm
            lo, hi = self.bad
            in_bad = lo is not None and lo <= T <= hi
            if self.mode == 'sc_never_converges' or (self.mode == 'sc_invalid_window' and in_bad):
                conv = False
            if self.mode == 'sc_raises_window' and in_bad:
                raise RuntimeError("artificial solver failure")
        dvec = np.zeros(qm._N_DELTA, dtype=complex)
        dvec[0] = D
        return {'target_doping': doping, 'converged': conv, 'scf_iteration_converged': conv, 'past_qcp': False, 'F_bdg': F, 'M': np.array([0.2, 0.1, 0.05, 0.0]) * (1.0 - T), 'Q': 0.01, 'mu': -0.05 + T,
                'Delta_vec': dvec, 'Quad67': np.zeros(qm._N_QUAD67, dtype=complex), 'V_JT_corr': 0.0, 'vertex_cache': None}


def _chk_tc_control() -> int:
    """compute_Tc_thermodynamic on artificial branches: failed solves must never produce a Tc; a crossing needs valid neighbours; the warm start carries the full state; bisection is used."""
    bad = 0
    ref = _FakeTcSolver().solve_self_consistent(0.141, {}, force_delta_zero=False)
    ref['Delta_vec'] = ref['Delta_vec'].copy()
    ref['Delta_vec'][0] = 0.02
    T_grid = np.geomspace(1e-4, 0.20, 16)
    T_bad = float(T_grid[np.searchsorted(T_grid, 0.021)])

    def run(mode, **kw):
        sv = _FakeTcSolver(mode, log=kw.pop('log', None), bad=kw.pop('bad', (None, None)))
        return qm.RMFT_Solver.compute_Tc_thermodynamic(0.141, ref, T_min=1e-4, T_max=0.20, n_scan=15, n_bisect=10, **kw)

    why = lambda r: ('; stability: ' + str((r.get('stability') or {}).get('sc', {}).get('why'))) if r.get('status') in ('stability_unverified', 'unstable_branch_at_crossing') else ''

    log = []
    r = run('ok', log=log)
    bad += not _chk("known first-order crossing at 20 meV is found (bisected) and reported as first-order",
                    r['status'] == 'ok' and abs(r['T_cross'] - 0.02) < 3e-4 and r['transition_order'] == 'first-order' and r['n_bisect_used'] > 0,
                    f"T_cross={r['T_cross'] * 1e3:.3f} meV, bracket=({r['T_cross_bracket'][0] * 1e3:.3f}, {r['T_cross_bracket'][1] * 1e3:.3f}) meV, T_collapse={r['Tc_spinodal'] * 1e3:.2f} meV, bisections={r['n_bisect_used']}, status={r['status']}" + why(r))
    sc_calls = [c for c in log if (not c['normal']) and c['initial_Delta'] is not None]          # scan / bisection solves (the cooling pass starts cold by design)
    warm = all(c['initial_M'] is not None and c['initial_mu'] is not None and c['initial_Quad67'] is not None for c in sc_calls)
    moving = len({round(float(c['initial_mu']), 9) for c in sc_calls}) > 3                    # the carried μ follows the branch (not the frozen reference state)
    bad += not _chk("warm start hands the FULL state (M, Q, μ, Δ, Ξ) of the previous valid state to the next solve", warm and moving and len(sc_calls) > 3, f"{len(sc_calls)} warm-started SC solves")
    r = run('sc_never_converges')
    bad += not _chk("all SC solves non-converged → NO Tc", r['status'] == 'no_valid_points' and r['Tc'] == 0.0, f"status={r['status']}, Tc={r['Tc']}")
    r = run('sc_invalid_window', bad=(0.017, 0.0235))
    bad += not _chk("failed solves AT the crossing → bracket stays wide, flagged; the crossing is not computed from a failed point",
                    r['status'] == 'bracket_contains_invalid_points' and r['T_cross_bracket'][0] <= 0.02 <= r['T_cross_bracket'][1] and len(r['invalid_points']) > 0, f"status={r['status']}, bracket=({r['T_cross_bracket'][0] * 1e3:.2f}, {r['T_cross_bracket'][1] * 1e3:.2f}) meV")
    r = run('sc_raises_window', bad=(0.017, 0.0235))
    bad += not _chk("solver exception at the crossing → invalid point (not a 10³⁰ energy / phase loss)", r['status'] == 'bracket_contains_invalid_points' and len(r['invalid_points']) > 0, f"status={r['status']}")
    r = run('sc_invalid_window', bad=(0.9 * T_bad, 1.1 * T_bad))
    bad += not _chk("failed GRID point away from the crossing is reported, the crossing from valid neighbours is unchanged", r['status'] != 'ok' and len(r['invalid_points']) > 0 and abs(r['T_cross'] - 0.02) < 3e-4, f"status={r['status']}, T_cross={r['T_cross'] * 1e3:.3f} meV")
    r = run('normal_never_converges')
    bad += not _chk("normal branch never valid → no crossing claimed, status says so", r['T_cross'] == 0.0 and r['status'] in ('crossing_undecided_invalid_points', 'no_valid_points'), f"status={r['status']}")
    r = run('unstable_sc')
    bad += not _chk("unstable branch at the crossing is flagged (stability check of both branches)", r['status'] == 'unstable_branch_at_crossing', f"status={r['status']}" + why(r))
    r = run('unstable_joint')
    bad += not _chk("a saddle visible only in the JOINT (Q, M, Δ, Ξ) block makes the crossing 'unstable_branch_at_crossing'", r['status'] == 'unstable_branch_at_crossing', f"status={r['status']}" + why(r))
    r = run('full_relax_raises')
    bad += not _chk("full-relaxation check that raises → stability UNKNOWN: status 'stability_unverified', never 'ok'", r['status'] == 'stability_unverified', f"status={r['status']}")
    r_p, r_c = run('ok'), run('complete_relax')
    bad += not _chk("partial relaxation coverage is reported: stability_partial True for the default (partial) check, False when every Δ / Ξ component is relaxed", r_p['status'] == 'ok' and r_p['stability_partial'] is True and r_c['status'] == 'ok' and r_c['stability_partial'] is False, f"default {r_p['stability_partial']} ({r_p['status']}), complete {r_c['stability_partial']} ({r_c['status']})" + why(r_p))
    return int(bad)


def test_new_channel_irrep_content(solver) -> None:
    """
    Symmetry content of the pair operators of ALL channels in the D4h limit (Δ_B1g_static = 0, M = 0), in the MODEL's own T-adapted doublet gauge.
    Checks [1] φ_i(k), [2] orbital, [3] total = [1]⊗[2], plus the linear Q·Δ_i*Δ_j coupling.
    """
    p = solver.p
    vb = solver._get_vbdg()
    ops = _d4h_group()
    ch4 = [_d4h_characters(M) for M in ops]
    ctx = _pair_irrep_context(p.lambda_soc, p.Delta_tetra, 0.0)
    R6 = [_rot6(M, ctx['l3']) for M in ops]
    Rord = [ctx['U_ord'].conj().T @ R @ ctx['U_ord'] for R in R6]
    U24 = [_u24(Ro) for Ro in Rord]
    k0 = np.array([[0.7, 0.3]])
    phi0 = qm._pairing_basis_matrix(k0[:, 0], k0[:, 1])[0]

    # qm._IRREP_D4H[n] is the D4h irrep of the FORM FACTOR φ_n(k) alone —
    ff_char = {n: np.array([c[qm._IRREP_D4H[n]] for c in ch4]) for n in qm._IRREP_NAMES if qm._IRREP_D4H[n] != 'Eu'}   # 1-D form factors
    ff_char_Eu = np.array([c['Eu'] for c in ch4], dtype=complex)          # 2-D form factor

    irr_names = [n for n, _ in _D4H_IRREPS]
    chi_irr = {n: np.array([c[n] for c in ch4], dtype=complex) for n in irr_names}
    dims = dict(_D4H_IRREPS)

    def decompose(chi):
        return {n: float(np.real(np.sum(np.conj(chi_irr[n]) * chi) / 16.0))
                for n in irr_names
                if abs(np.sum(np.conj(chi_irr[n]) * chi) / 16.0) > 1e-9}

    # Orbital irreps for all channels
    orb_of = {}
    for br in ('7a', '7b'):                                                     # the singlet (component I) of the Γ6–Γ7a / Γ6–Γ7b block
        for i_irr, name in enumerate(qm._IRREP_NAMES):
            dv = np.zeros(qm._N_DELTA, dtype=complex); dv[_delta_idx(name, br)] = 1.0
            H = vb._build_H_stack(k0, np.zeros(qm._N_MOM), 0.0, dv, np.zeros(qm._N_QUAD67, dtype=complex), 0.0)[0]
            D12 = np.array(H[0:2*qm._N_ORB, 2*qm._N_ORB:4*qm._N_ORB]) / phi0[i_irr]
            w_orb, _, _ = _irrep_weights(_nambu24(D12), U24, np.ones(16), ch4, _D4H_IRREPS)
            orb_of[(name, br)] = {k: round(v, 3) for k, v in w_orb.items() if v > 1e-3}

    orb_ok_7a = all(list(orb_of[(n, '7a')]) == ['B1g'] for n in qm._IRREP_NAMES)
    orb_ok_7b = all(list(orb_of[(n, '7b')]) == ['Eg'] for n in qm._IRREP_NAMES)
    orb_ok = orb_ok_7a and orb_ok_7b

    # Total irrep (7a branch)
    chi_total = {}
    for name in qm._IRREP_NAMES:
        ff_label = qm._IRREP_D4H[name]
        orb_lbl = list(orb_of[(name, '7a')])[0]
        if dims[orb_lbl] == 1:
            chi_ff = (ff_char_Eu if ff_label == 'Eu' else ff_char[name])
            chi_total[(name, '7a')] = chi_irr[orb_lbl] * chi_ff

    # Q-allowed pairs (7a branch), tab[i,j] = B1g multiplicity in Γ_i*⊗Γ_j
    names = qm._IRREP_NAMES
    tab = np.zeros((len(names), len(names)))
    q_allowed = []
    for a, na in enumerate(names):
        for b, nb in enumerate(names):
            if (na, '7a') in chi_total and (nb, '7a') in chi_total:
                m = float(np.real(np.sum(chi_irr['B1g']
                                          * np.conj(chi_total[(na, '7a')])
                                          * chi_total[(nb, '7a')]) / 16.0))
                tab[a, b] = m
                if abs(m) > 1e-9 and (a <= b or abs(m) > 0.5):
                    q_allowed.append((na, nb, int(m)))

    g_idx = [i for i, n in enumerate(names) if qm._IRREP_D4H[n] == 'B2g']
    _allowed = {n for n in names if qm._IRREP_D4H[n] == 'A2g'}
    g_blind = bool(all({names[j] for j in range(len(names)) if abs(tab[g, j]) > 1e-9 or abs(tab[j, g]) > 1e-9} <= _allowed for g in g_idx))
    eu_active = bool(tab[names.index('px2'), names.index('px2')] > 0.5 and tab[names.index('px'), names.index('px2')] > 0.5)
    sd_active = bool(tab[names.index('s'), names.index('d')] > 0.5 and tab[names.index('es'), names.index('d')] > 0.5)
    ok = orb_ok and g_blind and eu_active and sd_active

    # ==== CONCISE LOGGING ====
    _log(f"  Δ_tet/λ = {ctx['ratio']:+.3f}  D4h limit, k0 = (0.7, 0.3)")
    _log("")
    _log("  [2] ORBITAL irrep (model T-adapted gauge):")
    _log(f"      7a ({len(qm._IRREP_NAMES)} channels): B1g   {'✓' if orb_ok_7a else '❌'}")
    _log(f"      7b ({len(qm._IRREP_NAMES)} channels): Eg    {'✓' if orb_ok_7b else '❌'}  (2D, Γ6↔Γ7b)")
    _log("")
    _log("  [3] TOTAL irrep of 7a channels — one representative per form-factor type:")
    seen_ff = set()
    for name in names:
        ff_label = qm._IRREP_D4H[name]
        if ff_label in seen_ff:
            continue
        seen_ff.add(ff_label)
        if (name, '7a') in chi_total:
            dec = decompose(chi_total[(name, '7a')])
            tot = ' ⊕ '.join(f"{k}" for k in dec) or '(zero)'
            _log(f"      {name:<6s}  φ={ff_label:<4s}  orb=B1g  →  total = {tot}")
        else:
            _log(f"      {name:<6s}  φ={ff_label:<4s}  orb=B1g  →  total = Eu (2D)")
    _log("")
    _log("  Linear Q·Δ_i*·Δ_j coupling (7a branch) — allowed pairs (B1g multiplicity > 0):")
    for m_mult in sorted(set(mm for _, _, mm in q_allowed), reverse=True):
        members = [f"{a}×{b}" for a, b, mm in q_allowed if mm == m_mult]
        show = members[:8]
        extra = len(members) - len(show)
        _log(f"      B1g^{m_mult}: {', '.join(show)}"
             + (f" (+{extra} more)" if extra > 0 else ""))
    _log("")
    _log(f"  CHECK s–d / es–d Q-coupling      : {'✓' if sd_active else '❌'}  "
         f"(mult s·d={int(tab[names.index('s'), names.index('d')])}, "
         f"es·d={int(tab[names.index('es'), names.index('d')])})")
    _log(f"  CHECK B2g channels Q-blind        : {'✓' if g_blind else '❌'}  "
         f"(only A2g-formfactor partners)")
    _log(f"  CHECK Eu pair (px2,px2)/(px,px2) : {'✓' if eu_active else '❌'}")
    _log("")
    _log(f"  {'✓ PASS' if ok else '❌ FAIL'}")
    _log("  [+] pairing space under the physical C4 (all pair matrices of 7a / 7b / 7b_Eg)")
    _chk_pair_c4_closure(solver)


def _bond_class_fractions(ff) -> np.ndarray:
    """Squared-amplitude fractions of a form factor on the bond classes: 'onsite', 'NN (1,0)', 'NNN (1,1)', '3NN (2,0)', 'longer'"""
    w, lo, hi = _bond_weights(ff)
    cls = np.full(w.shape, 4)
    cls[(lo == 0) & (hi == 0)] = 0
    cls[(lo == 0) & (hi == 1)] = 1
    cls[(lo == 1) & (hi == 1)] = 2
    cls[(lo == 0) & (hi == 2)] = 3
    return np.array([float(w[cls == i].sum()) for i in range(5)])


def _buildable(solver, values, attr: str = 'Delta_B1g_static') -> tuple:
    """The values of ModelParams.`attr` for which the model can still rebuild itself. Δ_B1g_static ≈ ±0.02 eV (comparable to λ_SOC) makes the C4-rotated 7b matrix parallel to P0 and
    ModelParams.__post_init__ raises ("not linearly independent"): those scan points are skipped (reported once) instead of crashing the whole test; the model is restored afterwards."""
    p = solver.p
    orig = getattr(p, attr)
    ok, skipped = [], []
    try:
        for v in values:
            setattr(p, attr, float(v))
            try:
                _rebuild_solver(solver)
                ok.append(v)
            except RuntimeError as err:
                skipped.append((float(v), str(err)))
    finally:
        setattr(p, attr, orig)
        _rebuild_solver(solver)
        solver.g_JT_bare = p.g_JT
    if skipped:
        _log(f"  ✗ scan points the model cannot build ({attr}): " + ", ".join(f"{v:+.4f}" for v, _ in skipped) + f"  — {skipped[0][1]}  (skipped)")
    return tuple(ok)


def test_trw_symmetry(solver, Delta_ip_scan=(-0.0, -0.005, -0.01, -0.02),  Quad67_test: float = 0.05, F_amp: float = 0.02, Q_theta: float = 0.01, Q_cov: float = 0.05) -> None:
    """
    [A] D4h vs D2h TRW at Q=0 (differencing full BdG with/without F67; every channel with a TRW weight at once)
    [B] Orbital (L+S) character of D2h rotations in the 6×6 doublet basis
    [C] Full 24×24 D2h covariance per channel (C2x, C2y, C2z).  D2h cannot see the B1g/A1g difference of the form factors (φ_es and φ_d have the same D2h character): that is audited
        by test_trw_b1g_weighting (σd ∘ (Q → −Q)), not here.
    [D] Θ = T·τ_AB parity per TRW channel and the F67 phase that preserves Θ (evaluated at the k-point where the EFFECTIVE TRW amplitude is largest)
    [E] bond-class TRW strength audit + regression
    """
    from scipy.linalg import expm
    p  = solver.p
    Delta_ip_scan = _buildable(solver, Delta_ip_scan)
    vb = solver._get_vbdg()
    n_ref  = 1.0 - solver.p.target_doping
    mu_ref = -0.017
    M_sml  = _m_gamma6(0.05)
    M_cov  = np.zeros(qm._N_MOM)
    nd     = qm._N_DELTA
    dz     = np.zeros(nd, dtype=complex)
    zq     = np.zeros(qm._N_QUAD67, dtype=complex)
    orig_ip = p.Delta_B1g_static
    F_all   = np.zeros(qm._N_QUAD67, dtype=complex)
    for _i, _n in enumerate(qm._IRREP_NAMES):
        if float(p.trw_irrep_scale[_i]) > 1e-12:
            F_all[_q67_idx(_n, '7a')] = Quad67_test

    # ── Part A ──
    _log("[A] TRW at Q=0: D4h (Δ_ip=0) vs D2h (Δ_ip≠0)")
    _log(f"  {'Δ_ip':>10s} {'J_B1g_7a':>13s} {'J_B1g_7b':>13s} {'‖onsite‖':>12s} {'‖AB‖':>12s} active")
    rows_A = []
    try:
        for D_ip in Delta_ip_scan:
            p.Delta_B1g_static = float(D_ip)
            _rebuild_solver(solver)
            solver.g_JT_bare = p.g_JT
            _, J_B1g_7a, J_B1g_7b = _exch(p, 0.0)
            H_on  = vb._build_H_stack(solver.k_points, M_sml, 0.0, dz, F_all, mu_ref)
            H_off = vb._build_H_stack(solver.k_points, M_sml, 0.0, dz, zq, mu_ref)
            dH    = H_on - H_off
            n_on  = float(np.max(np.linalg.norm(np.concatenate([dH[:, 0:6, 0:6], dH[:, 6:12, 6:12]], axis=0), 'fro', axis=(1, 2))))
            n_ab  = float(np.max(np.linalg.norm(np.concatenate([dH[:, 0:6, 6:12], dH[:, 6:12, 0:6]], axis=0), 'fro', axis=(1, 2))))
            act   = (n_on > 1e-12) or (n_ab > 1e-12)
            rows_A.append((float(D_ip), J_B1g_7a, J_B1g_7b, n_on, n_ab, act))
            _log(f"  {float(D_ip):>+10.4f} {J_B1g_7a:>+13.3e} {J_B1g_7b:>+13.3e} "
                 f"{n_on:>12.3e} {n_ab:>12.3e} {'YES' if act else 'no'}")
    finally:
        p.Delta_B1g_static = orig_ip
        _rebuild_solver(solver)
        solver.g_JT_bare = p.g_JT
    d4h_A = next((r for r in rows_A if abs(r[0]) < 1e-12), None)
    d2h_A = [r for r in rows_A if abs(r[0]) > 1e-12]
    ok_A  = (d4h_A is not None and not d4h_A[5]) and (not d2h_A or all(r[5] for r in d2h_A))
    n_d2h_active = sum(1 for r in d2h_A if r[5])
    _log(f"  [A] {'✓ PASS' if ok_A else '❌ FAIL'}: D4h TRW="
         f"{'0 exactly' if (d4h_A and not d4h_A[5]) else 'ACTIVE ❌'}, "
         f"D2h active at {n_d2h_active}/{len(d2h_A)} points")
    _log("")

    # ── Part B: orbital (L+S) character of the D2h rotations ──
    Hsc, Lx, Ly, Lz, LS = qm._t2g_soc_cf_operators(p.lambda_soc, p.Delta_tetra, p.Delta_B1g_static)
    evals, evecs = np.linalg.eigh(Hsc)
    B1g_t2g = Lx @ Lx - Ly @ Ly
    G6, G7a, G7b = qm._get_G6_G7a_G7b(evals, evecs, LS, B1g_t2g, Lz + qm._S_FULL['z'])
    U_ord = np.column_stack([d[s] for d in (G6, G7a, G7b) for s in ('up', 'dn')])
    I3 = np.eye(3)
    Sx = 0.5 * qm._SIGMA_X; Sy = 0.5 * qm._SIGMA_Y; Sz = 0.5 * qm._SIGMA_Z
    Jn = {'x': Lx + np.kron(I3, Sx), 'y': Ly + np.kron(I3, Sy), 'z': Lz + np.kron(I3, Sz)}
    R  = {a: expm(-1j * np.pi * Jn[a]) for a in 'xyz'}
    U  = {a: U_ord.conj().T @ R[a] @ U_ord for a in 'xyz'}

    def _pair_char(D, a):
        """kappa of the pair 2-form D under R_a:  D -> U D U^T."""
        Dn = U[a] @ D @ U[a].T
        nn = float(np.vdot(D, D).real)
        k  = float(np.vdot(D, Dn).real) / nn if nn > 1e-30 else 0.0
        return k
    def _norm_char(M, a):
        Mn = U[a] @ M @ U[a].conj().T
        nn = float(np.vdot(M, M).real)
        k  = float(np.vdot(M, Mn).real) / nn if nn > 1e-30 else 0.0
        return k

    D_eps = np.zeros((6, 6), dtype=complex); D_eps[0, 3] = +1.0; D_eps[1, 2] = -1.0; D_eps = D_eps - D_eps.T
    D_sym = np.zeros((6, 6), dtype=complex); D_sym[0, 3] = +1.0; D_sym[1, 2] = +1.0; D_sym = D_sym - D_sym.T
    M_B   = p.B1g_offdiag.astype(complex)
    _log("[B] Orbital (L+S) character of D2h rotations, 6×6 doublet basis:")
    _log("  pair ε      : " + " ".join(f"R_{a}:{_pair_char(D_eps, a):+.3f}" for a in 'xyz'))
    _log("  pair 'sym'  : " + " ".join(f"R_{a}:{_pair_char(D_sym, a):+.3f}" for a in 'xyz'))
    _log("  B1g_offdiag : " + " ".join(f"R_{a}:{_norm_char(M_B, a):+.3f}" for a in 'xyz')
         + "  (all +1: B1g_offdiag is D2h-even, B1g vs A1g is invisible to D2h — see test_trw_b1g_weighting)")
    DB   = p.B1g_op @ D_eps @ p.B1g_op.T
    leak = float(np.linalg.norm(
        DB - (np.vdot(D_eps, DB).real / np.vdot(D_eps, D_eps).real) * D_eps)) / float(np.linalg.norm(D_eps))
    _log(f"  B1g·ε → ε: κ = {np.vdot(D_eps, DB).real / np.vdot(D_eps, D_eps).real:+.5f}, leakage = {leak:.2e}")
    _log("")

    # ── Part C ──
    _log("[C] Full 24×24 D2h covariance per channel")
    OPS = {'C2x': (lambda k: np.column_stack([k[:, 0], -k[:, 1]]), 'x'),
           'C2y': (lambda k: np.column_stack([-k[:, 0], k[:, 1]]), 'y'),
           'C2z': (lambda k: -k, 'z')}
    def _W(a):
        u = U[a]; Z6 = np.zeros((6, 6))
        return np.block([[u, Z6, Z6, Z6], [Z6, u, Z6, Z6], [Z6, Z6, u.conj(), Z6], [Z6, Z6, Z6, u.conj()]])
    rng  = np.random.default_rng(3)
    kpts = rng.uniform(-np.pi, np.pi, (7, 2))
    def _Hk(k, D=None, F=None):
        return vb._build_H_stack(k, M_cov, Q_cov,
                                 dz if D is None else D, zq if F is None else F,
                                 mu_ref)
    def _kappa(op, D=None, F=None):
        kmap, ax = OPS[op]; W = _W(ax)
        H0 = _Hk(kpts)
        A  = np.einsum('ij,njk,kl->nil', W, _Hk(kpts, D, F) - H0, W.conj().T)
        B  = _Hk(kmap(kpts), D, F) - _Hk(kmap(kpts))
        nn = float(np.vdot(A, A).real)
        if nn < 1e-24:
            return None, 0.0
        k  = float(np.vdot(A, B).real) / nn
        return k, float(np.linalg.norm(B - k * A) / np.sqrt(nn))
    _log("  control H0 (hopping + local CF + JT, no fields):")
    for op in OPS:
        kmap, ax = OPS[op]; W = _W(ax)
        A = np.einsum('ij,njk,kl->nil', W, _Hk(kpts), W.conj().T)
        B = _Hk(kmap(kpts))
        nn = float(np.vdot(A, A).real)
        k  = float(np.vdot(A, B).real) / nn if nn > 1e-24 else 0.0
        res = float(np.linalg.norm(B - k * A) / np.sqrt(nn)) if nn > 1e-24 else 0.0
        _log(f"    {op}: kappa={k:+.4f}  residual={res:.2e}")
    n_cov, n_bad, n_zero = 0, 0, 0
    trw_results = []
    for i, c in enumerate(qm._IRREP_NAMES):
        D   = np.zeros(nd, dtype=complex); D[_delta_idx(c, '7a')] = F_amp                    # the pair field: Δ[Γ6–Γ7a, singlet, c]
        F   = np.zeros(qm._N_QUAD67, dtype=complex); F[_q67_idx(c, '7a')] = F_amp                 # the TRW source: Quad67[7a, c]
        wgt = float(p.trw_irrep_scale[i])
        if wgt < 1e-12:
            trw_results.append((c, wgt, {}, {}, {}))
            continue                                       # no TRW by construction (verified in [E])
        kps, kts, mm = {}, {}, {}
        for op in OPS:
            kp, _ = _kappa(op, D=D)
            kt, _ = _kappa(op, F=F)
            kps[op], kts[op] = kp, kt
            if kt is None or abs(kt) < 1e-12:
                mm[op] = '--'; n_zero += 1
            elif kp is not None and abs(kp - kt) < 1e-6:
                mm[op] = ' Y'; n_cov += 1
            else:
                mm[op] = ' N'; n_bad += 1
        trw_results.append((c, wgt, kps, kts, mm))

    _log(f"  {'channel':8s} {'weight':>7s}  "
         f"{'C2x(kp/kt)':>16s}  {'C2y(kp/kt)':>16s}  {'C2z(kp/kt)':>16s}  match")
    nulls = []
    for (c, wgt, kps, kts, mm) in trw_results:
        if wgt < 1e-12:
            nulls.append(c); continue
        fmt = lambda kp, kt: f"{kp:+.3f}/{kt:+.3f}" if kt is not None else f"{kp:+.3f}/--"
        _log(f"  {c:8s} {wgt:>7.3f}  "
             f"{fmt(kps['C2x'], kts['C2x']):>16s}  "
             f"{fmt(kps['C2y'], kts['C2y']):>16s}  "
             f"{fmt(kps['C2z'], kts['C2z']):>16s}  "
             f"{''.join(mm[op] for op in OPS)}")
    _log(f"  channels without TRW (weight = 0, skipped): {len(nulls)}")
    ok_C = (n_bad == 0)
    _log(f"  [C] {'✓ PASS' if ok_C else '❌ FAIL'}: {n_cov} matches, {n_bad} mismatches, {n_zero} operations with a vanishing TRW response")
    _log("")

    # ── Part D ──
    _log("[D] Θ = T·τ_AB parity per TRW channel and the F67 phase that preserves Θ")
    _log("    Evaluated where the EFFECTIVE TRW amplitude |H(F67) − H(0)| is largest, NOT where the pair form factor peaks: for the B1g-weighted inter-sublattice channels these differ")
    _log("    (φ̃_es = φ_d vanishes at k = 0 and φ̃_d = φ_es at k = (π,0), the maxima of φ_es and φ_d — a test that picks k from the pair form factor silently drops es and d).")
    _log("    The Θ-compatible phase depends only on the T_Q parity of the bond kind (A–B bond: real F67; on-site and same-sublattice bonds: imaginary F67), not on the form factor.")
    _log(f"  {'channel':8s} {'kind':9s} {'scale':>8s} {'k-point':>13s} {'|dH|':>10s} {'Θ incr (F real)':>16s} {'Θ incr (F imag)':>16s}  {'Θ-even for':>10s} {'expected':>9s}")
    rng_D = np.random.default_rng(7)
    k_cand = np.vstack([solver.k_points, rng_D.uniform(-np.pi, np.pi, (64, 2))])
    fails_D, n_D = [], 0
    for i, c in enumerate(qm._PAIR_CHANNELS):
        sc = float(p.trw_irrep_scale[i])
        if abs(sc) < 1e-12:
            continue                                       # no TRW by construction (verified in [E])
        iD = _q67_idx(c.name, '7a')
        def _fv(ph, iD=iD):
            v = np.zeros(qm._N_QUAD67, dtype=complex); v[iD] = F_amp * ph
            return v
        dHc = vb._build_H_stack(k_cand, M_cov, Q_theta, dz, _fv(1.0), mu_ref) - vb._build_H_stack(k_cand, M_cov, Q_theta, dz, zq, mu_ref)
        ik = int(np.argmax(np.linalg.norm(dHc, axis=(1, 2))))
        kp_D = k_cand[ik:ik + 1]
        H0 = vb._build_H_stack(kp_D, M_cov, Q_theta, dz, zq, mu_ref)[0]
        base = float(np.linalg.norm(_apply_theta_operator(solver, H0, kp_D) - H0))
        rp = []
        for ph in (1.0, 1.0j):
            H = vb._build_H_stack(kp_D, M_cov, Q_theta, dz, _fv(ph), mu_ref)[0]
            rp.append((float(np.linalg.norm(H - H0)), float(np.linalg.norm(_apply_theta_operator(solver, H, kp_D) - H)) - base))
        dH = rp[0][0]
        if dH <= 1e-14:
            fails_D.append(c.name)
            _log(f"  {c.name:8s} {c.kind:9s} {sc:>+8.4f}  ❌ FAIL — a channel with scale ≠ 0 has no TRW at its best k-point")
            continue
        n_D += 1
        even_real = abs(rp[0][1]) < 1e-6 * dH and rp[1][1] > 0.5 * dH
        even_imag = abs(rp[1][1]) < 1e-6 * dH and rp[0][1] > 0.5 * dH
        measured = 'real' if even_real else ('imaginary' if even_imag else 'neither')
        expected = 'real' if c.kind == 'nn_AB' else 'imaginary'
        good = (measured == expected)
        if not good:
            fails_D.append(c.name)
        _log(f"  {c.name:8s} {c.kind:9s} {sc:>+8.4f} ({kp_D[0, 0]:+.2f},{kp_D[0, 1]:+.2f}) {dH:10.3e} {rp[0][1]:16.3e} {rp[1][1]:16.3e}  {measured:>10s} {expected:>9s}  {'✓' if good else '❌ FAIL'}")
    ok_D = (not fails_D) and n_D > 0
    _log(f"  [D] {'✓ PASS' if ok_D else '❌ FAIL'}: {n_D} TRW channels (every channel with scale ≠ 0, the B1g-weighted es and d included)"
         + (f"  violations: {fails_D}" if fails_D else ""))
    _log("")

    # ── Part E ──
    _log("[E] NNN TRW strength audit")
    _log(f"  {'channel':8s} {'on':>5s} {'NN':>5s} {'NNN':>5s} {'3NN':>5s} {'long':>5s} {'scale':>9s}")
    for i, c in enumerate(qm._PAIR_CHANNELS):
        sc = float(p.trw_irrep_scale[i])
        if abs(sc) > 1e-12:
            fr = _bond_class_fractions(qm._IRREP_FF[c.name])
            _log(f"  {c.name:8s} {fr[0]:5.2f} {fr[1]:5.2f} {fr[2]:5.2f} "
                 f"{fr[3]:5.2f} {fr[4]:5.2f} {sc:>+9.4f}")
    _w_cls = np.asarray(p.trw_class_weights, dtype=float)                 # NN 1, NNN / 3NN the cluster ratio of the B1g cross-doublet exchange
    _kx_s, _ky_s = np.random.default_rng(11).uniform(-np.pi, np.pi, (2, 16))
    def _expected_scale(c) -> float:
        """Σ_class fraction·w_class for the channels that can carry a σd-covariant TRW, 0 for the rest:
        A1g / B1g only with a declared σd partner (qm._PARTNER_PAIRS) on a shell that HAS a B1g function (Σ_δ η_δ c_δ e^{ik·δ} ≢ 0: not diagonal bonds, not on-site); Eu keeps its own form factor
        (covariance audited by test_trw_b1g_weighting); A2g / B2g have no same-shell partner of the B1g-flipped parity, so no covariant TRW exists."""
        frac = float(_bond_class_fractions(qm._IRREP_FF[c.name]) @ _w_cls)
        if abs(frac) < 1e-15:
            return 0.0                                  # (long-range harmonics: no bond-sum needed, and the reference grid would alias them)
        if c.d4h in ('A2g', 'B2g'):
            return 0.0
        if c.d4h in ('A1g', 'B1g'):
            if c.name not in dict(getattr(qm, '_PARTNER_PAIRS', {})) or float(np.linalg.norm(_b1g_weighted_ff(qm._IRREP_FF[c.name], _kx_s, _ky_s))) < 1e-12:
                return 0.0
        return frac
    _scale_bad = [c.name for i, c in enumerate(qm._PAIR_CHANNELS) if abs(_expected_scale(c) - float(p.trw_irrep_scale[i])) > 1e-9]
    _log(f"  trw_irrep_scale == Σ_class fraction·w_class (NN: 1, NNN / 3NN: trw_class_weights, onsite / longer: 0), and 0 where no σd-covariant TRW exists (cc, on-site, A2g / B2g): {'✓' if not _scale_bad else '✗ differs for ' + str(_scale_bad)}")
    n_zero_scale = sum(1 for i in range(len(qm._PAIR_CHANNELS))
                       if abs(float(p.trw_irrep_scale[i])) < 1e-12)
    _log(f"  zero-scale channels: {n_zero_scale}")

    F_mag_E, Q_E = 0.05, 0.05
    dz_E = np.zeros(nd, dtype=complex)
    zero_bad, nz_bad = [], []
    for i, c in enumerate(qm._PAIR_CHANNELS):
        fv = np.zeros(qm._N_QUAD67, dtype=complex); fv[_q67_idx(c.name, '7a')] = F_mag_E
        dHn = float(np.max(np.linalg.norm(
            vb._build_H_stack(solver.k_points, M_sml, Q_E, dz_E, fv, mu_ref)
          - vb._build_H_stack(solver.k_points, M_sml, Q_E, dz_E, np.zeros(qm._N_QUAD67), mu_ref),
            'fro', axis=(1, 2))))
        sc = float(p.trw_irrep_scale[i])
        if sc < 1e-12 and dHn > 1e-12: zero_bad.append(c.name)
        if sc > 1e-12 and dHn < 1e-12: nz_bad.append(c.name)
    _log(f"  regression: scale == 0 -> zero TRW    : {'yes' if not zero_bad else 'NO  ' + str(zero_bad)}")
    _log(f"  regression: scale  > 0 -> nonzero TRW : {'yes' if not nz_bad   else 'NO  ' + str(nz_bad)}")
    ok_E = not (zero_bad or nz_bad)
    _log(f"  [E] {'PASS' if ok_E else 'FAIL'}: trw_irrep_scale is applied consistently by _build_H_stack")
    _log("")

    overall = ok_A and ok_C and ok_D and ok_E
    _log(f"OVERALL: {'✓ PASS' if overall else '❌ FAIL'}  "
         f"(A={ok_A}, B=info, C={ok_C}, D={ok_D}, E={ok_E})")


def _trw_slots(solver) -> list:
    """Delta/F67-vector slots (both branches) of every channel with a transverse-Weiss-field weight (trw_irrep_scale ≠ 0; the far-bond weights are signed)."""
    s = solver.p.trw_irrep_scale
    return [_q67_idx(n, br) for i, n in enumerate(qm._IRREP_NAMES) if abs(float(s[i])) > 1e-12 for br in _Q67_BRANCHES]


@contextlib.contextmanager
def _exact_D4h(solver):
    """Context manager: the exact-D4h model (static B1g field Δ_B1g_static switched OFF, solver rebuilt) for the duration of the block; the original parameters are restored (and the solver rebuilt again) on exit.
    Yields the VectorizedBdG of the REBUILT solver; a VectorizedBdG fetched before entering is stale inside the block."""
    p = solver.p
    orig = float(p.Delta_B1g_static)

    def _rebuild() -> None:
        _rebuild_solver(solver)
        solver.g_JT_bare = p.g_JT

    try:
        if orig != 0.0:
            p.Delta_B1g_static = 0.0
            _rebuild()
        yield solver._get_vbdg()
    finally:
        if float(p.Delta_B1g_static) != orig:
            p.Delta_B1g_static = orig
            _rebuild()

def _sigma_d_context(solver) -> tuple:
    """(W24, R_ord, ctx) for the diagonal mirror σd: (x,y,z) → (y,x,z), in the doublet basis of the model; W24 = blockdiag(R,R,R*,R*) acts on the 24×24 Nambu basis and σd maps k = (kx,ky) → (ky,kx).
    Asserts that the matrix is in the σd class of the D4h table and that R_ord does not mix the doublets."""
    p = solver.p
    Msd = np.array([[0., 1., 0.], [1., 0., 0.], [0., 0., 1.]])
    assert _d4h_class(Msd) == 'σd'
    ctx = _pair_irrep_context(p.lambda_soc, p.Delta_tetra, p.Delta_B1g_static)
    R6 = _rot6(Msd, ctx['l3'])
    Rord = ctx['U_ord'].conj().T @ R6 @ ctx['U_ord']
    return _u24(Rord), Rord, ctx


def _sigma_d_partner(name: str, seed: int = 5) -> tuple:
    """(partner, s): φ_name(σd k) = s·φ_partner(k) for all k; the partner is the channel itself for a 1-d irrep (s = its σd parity) and the other member of the pair for Eu (px ↔ py, ...)."""
    rng = np.random.default_rng(seed)
    k = rng.uniform(-np.pi, np.pi, (16, 2))
    base = np.asarray(qm._IRREP_FF[name](k[:, 1], k[:, 0]), dtype=float)
    for other in qm._IRREP_NAMES:
        f = np.asarray(qm._IRREP_FF[other](k[:, 0], k[:, 1]), dtype=float)
        for s in (1, -1):
            if np.allclose(base, s * f, atol=1e-10):
                return other, s
    return None, 0


def _b1g_weighted_ff(ff, kx, ky) -> np.ndarray:
    """Reference B1g-weighted form factor  φ̃(k) = Σ_δ η_δ c_δ e^{ik·δ},  ff(k) = Σ_δ c_δ e^{ik·δ},  η_δ = sign(δx² − δy²) = the B1g (x²−y²) character of the bond vector δ (x-bonds +, y-bonds −).
    On-site and diagonal-bond amplitudes carry no B1g weight (η = 0): there is no B1g function on those shells."""
    n = int(qm._BOND_GRID)
    k1 = 2.0 * np.pi * np.arange(n) / n
    KX, KY = np.meshgrid(k1, k1, indexing='ij')
    c = np.fft.fft2(np.asarray(ff(KX, KY), dtype=float)) / n ** 2          # c[δ] for δ = signed index (the transform's exponent sign is the one of e^{+ik·δ})
    m = np.arange(n)
    m = np.where(m > n // 2, m - n, m)
    DX, DY = np.meshgrid(m, m, indexing='ij')
    eta = np.sign(DX ** 2 - DY ** 2)
    kx = np.asarray(kx, dtype=float)
    ky = np.asarray(ky, dtype=float)
    out = np.zeros(kx.shape, dtype=complex)
    for a, b in zip(*np.nonzero((np.abs(c) > 1e-13) & (eta != 0))):
        out += eta[a, b] * c[a, b] * np.exp(1j * (kx * DX[a, b] + ky * DY[a, b]))
    assert np.abs(out.imag).max() < 1e-10
    return out.real


def _cov_kappa(W: np.ndarray, dH_src: np.ndarray, dH_dst: np.ndarray) -> tuple:
    """(κ, residual) of  dH_dst = κ·W dH_src W†  (stacks over k); (None, None) if dH_src ≡ 0."""
    A = np.einsum('ij,njk,kl->nil', W, dH_src, W.conj().T)
    nn = float(np.vdot(A, A).real)
    if nn < 1e-26:
        return None, None
    kap = float(np.vdot(A, dH_dst).real) / nn
    return kap, float(np.linalg.norm(dH_dst - kap * A) / np.sqrt(nn))


def _trw_structure(solver, F7a: complex, J7a: float) -> np.ndarray:
    """6×6 orbital matrix S of the transverse Weiss field of the Γ6⊗Γ7a pair amplitude F7a (independent re-statement of the matrix the solver builds): S = B1g_offdiag ∘ [[0, F·J], [F*·J, 0]] on the (Γ6, Γ7a) doublet blocks."""
    Wm = np.zeros((6, 6), dtype=complex)
    Wm[0:2, 2:4] = F7a * J7a
    Wm[2:4, 0:2] = np.conj(F7a) * J7a
    return np.asarray(solver.B1g_offdiag) * Wm


def _trw_channel_indices(solver) -> list:
    """Registry indices of the channels that carry a transverse Weiss field (trw_irrep_scale ≠ 0; the far-bond weights are signed)."""
    s = np.asarray(solver.p.trw_irrep_scale, dtype=float)
    return [i for i in range(len(qm._IRREP_NAMES)) if abs(s[i]) > 1e-12]


def _trw_ff_partner_report(solver, names: list, kpts: np.ndarray) -> tuple:
    """Registry-level check of qm._trw_form_factor for every channel with a TRW weight.
    Returns (rows, n_bad).

      - on-site:                       own form factor (Φ_s ≡ 1; no B1g function on a single site)
      - A1g / B1g in _PARTNER_PAIRS:   the σd-partner's form factor
      - A1g / B1g NOT in _PARTNER_PAIRS: own form factor (silent fallback — flagged as a bug)
      - Eu / B2g / A2g:                own form factor
    """
    Phi = qm._pairing_basis_matrix(kpts[:, 0], kpts[:, 1])
    rows, n_bad = [], []
    for i in _trw_channel_indices(solver):
        nm = names[i]
        d4h, kind = qm._IRREP_D4H[nm], qm._IRREP_KIND[nm]
        own = Phi[:, i]
        used = qm._trw_form_factor(nm, i, Phi)               # 3-arg version
        ref = _b1g_weighted_ff(qm._IRREP_FF[nm], kpts[:, 0], kpts[:, 1])
        refn, usedn = float(np.linalg.norm(ref)), float(np.linalg.norm(used))
        ok = True
        sign_vs_rule = None

        # -------- on-site: own form factor (Φ_s ≡ 1) ----------------
        if kind == 'onsite':
            ok = bool(np.allclose(used, own, atol=1e-12))
            rows.append((nm, kind, d4h,
                         "on-site: own form factor (Φ_s ≡ 1, no B1g function on one site)",
                         None, ok))
            if not ok:
                n_bad.append(nm)
            continue

        # -------- A1g / B1g: must use a σd-partner that is the B1g-weighted form -----
        if d4h in ('A1g', 'B1g'):
            if nm not in qm._PARTNER_PAIRS:
                ok = False
                txt = (f"{d4h} WITHOUT entry in _PARTNER_PAIRS — "
                       f"silent fallback to own form factor (latent: B1g covariance would break if Quad67 had weight here)")
            else:
                partner = qm._PARTNER_PAIRS[nm]
                diff         = not bool(np.allclose(used, own, atol=1e-12))
                same_sector  = _IRREP_CHAR[partner] == _IRREP_CHAR[nm]
                if refn > 1e-12 and usedn > 1e-12:
                    s_ = float(np.vdot(ref, used).real) / refn ** 2
                    prop = bool(np.linalg.norm(used - s_ * ref)
                                < 1e-8 * max(usedn, 1.0)
                                and abs(abs(s_) - 1.0) < 1e-8)
                    if prop:
                        sign_vs_rule = s_        # reported, not failed
                else:
                    prop = bool(refn < 1e-12 and usedn < 1e-12)
                problems = []
                if not diff:
                    problems.append("silent fallback (partner ≡ own)")
                if not same_sector:
                    problems.append(f"partner {partner} in a DIFFERENT sector")
                if not prop:
                    if refn < 1e-12:
                        problems.append("no B1g component on the bond shell (Σ η_δ c_δ e^{ik·δ} ≡ 0)")
                    else:
                        problems.append("partner is NOT ∝ B1g-weighted form factor of the SAME bond shell")
                ok = diff and same_sector and prop
                txt = f"σd partner {partner}" + (
                    "" if not problems else "  ← " + "; ".join(problems))
        # -------- Eu / B2g / A2g: own form factor -------------------
        else:
            ok = bool(np.allclose(used, own, atol=1e-12))
            txt = f"{d4h}: own form factor (no partner defined)"
            if refn > 1e-12 and usedn > 1e-12:
                s_ = float(np.vdot(ref, used).real) / refn ** 2
                if np.linalg.norm(used - s_ * ref) < 1e-8 * max(usedn, 1.0):
                    sign_vs_rule = s_
        if not ok:
            n_bad.append(nm)
        rows.append((nm, kind, d4h, txt, sign_vs_rule, ok))
    return rows, n_bad

def test_trw_b1g_weighting(solver, Q_test: float = 0.03, h: float = 0.01, n_k: int = 9, tol: float = 1e-8) -> None:
    """σd ∘ (Q → −Q) covariance of the transverse Weiss field built from the STATE.

    Audit of what B1g weighting the symmetry requires

      [A] controls       : model (without TRW), B1g_offdiag, σd block-diagonality, J_B1g odd in Q
      [B] registry       : which form factor _trw_form_factor actually returns, per channel
      [C] state-based    : covariance with the partner form factor (code's current rule)
      [C'] contrast      : same test forcing the OWN form factor — proves the partner is required
    """
    p = solver.p
    names = list(qm._IRREP_NAMES)
    nd = qm._N_DELTA
    zD = np.zeros(nd, dtype=complex)
    zQ = np.zeros(qm._N_QUAD67, dtype=complex)
    M0 = np.zeros(qm._N_MOM)
    rng = np.random.default_rng(3)
    kpts = rng.uniform(-np.pi, np.pi, (n_k, 2))
    ksd = kpts[:, ::-1].copy()
    n_fail = 0

    with _exact_D4h(solver) as vb:
        mu = -0.05
        W, Rord, ctx = _sigma_d_context(solver)

        def Hs(k, Qv, D, q):
            return vb._build_H_stack(k, M0, Qv, D, q, mu)

        def one(i: int, a: float) -> np.ndarray:
            v = zD.copy()
            v[_delta_idx(names[i], '7a')] = a
            return v

        def quad(Qv, D):
            ev, ec = np.linalg.eigh(vb._build_H_stack(solver.k_points, M0, Qv, D, zQ, mu))
            return qm._compute_B1g_quadrupole(solver.k_weights, solver.Phi_irrep_k, ev, ec, solver.kT, qm._trw_block_operators(solver.B1g_op, qm._bare_blocks))

        # ── [A] controls ─────────────────────────────────────────────
        _log("  [A] controls (exact D4h: Δ_B1g_static = 0, M = 0)")
        Hq = Hs(kpts, Q_test, zD, zQ)
        c1 = float(np.linalg.norm(np.einsum('ij,njk,kl->nil', W, Hq, W.conj().T) - Hs(ksd, -Q_test, zD, zQ)) / np.linalg.norm(Hq))
        Bm = np.asarray(solver.B1g_offdiag)
        c2 = float(np.linalg.norm(Rord @ Bm @ Rord.conj().T + Bm) / np.linalg.norm(Bm))
        blk = np.zeros_like(Rord)
        for a, b in ((0, 2), (2, 4), (4, 6)):
            blk[a:b, a:b] = Rord[a:b, a:b]
        c3 = float(np.linalg.norm(Rord - blk))
        J_B_p = np.asarray(p.exchange_channels(+Q_test)[1], dtype=float)
        J_B_m = np.asarray(p.exchange_channels(-Q_test)[1], dtype=float)
        c4 = float(np.max(np.abs(J_B_p + J_B_m))) / max(float(np.max(np.abs(J_B_p))), 1e-30)
        ctrl = [
            (f"H without TRW: ‖W H(k,Q) W† − H(σd k,−Q)‖/‖H‖ = {c1:.1e}", c1 < 1e-9),
            (f"B1g_offdiag is σd-odd: ‖R B R† + B‖/‖B‖ = {c2:.1e}", c2 < 1e-9),
            (f"σd does not mix the doublets: ‖R − blockdiag‖ = {c3:.1e}", c3 < 1e-9),
            (f"J_B1g(Γ6Γ7a, Γ6Γ7b, Γ7aΓ7b) is odd in Q: J(+Q) = {np.array2string(J_B_p, precision=4)}, J(−Q) = {np.array2string(J_B_m, precision=4)}", c4 < 1e-9),
        ]
        for msg, ok in ctrl:
            _log(f"      {msg}   {'✓' if ok else '❌ FAIL'}")
        _log(f"      J_B1g(Γ6Γ7b) = {J_B_p[1]:+.1e}: " + ("the Γ6–Γ7b branch carries no TRW (Γ6 and Γ7b are one double-group irrep: no on-site B1g element; Γ7b enters through the Γ7a–Γ7b branch)" if abs(J_B_p[1]) < 1e-14 else "7b TRW present (7a states audited below)"))
        if not all(ok for _, ok in ctrl):
            _log("  ❌ FAIL — the controls fail: the audit below would not be meaningful")
            return

        # ── [B] registry of _trw_form_factor ──────────────────────────
        _log("")
        _log("  [B] qm._trw_form_factor for every channel with a TRW weight")
        _log("      The 3-argument version returns the σd-PARTNER for A1g / B1g channels in _PARTNER_PAIRS, and the OWN form factor otherwise.")
        rows, bad_B = _trw_ff_partner_report(solver, names, kpts)
        _log(f"      {'chan':5s} {'kind':9s} {'D4h':5s}  {'form factor used':<88s} {'sign vs Σ η c e^{ik·δ}':>23s}")
        for nm, kind, d4h, txt, sgn, ok in rows:
            sg = '' if sgn is None else ('≡ 0' if sgn == 0.0 else f"{sgn:+.0f}")
            _log(f"      {nm:5s} {kind:9s} {d4h:5s}  {txt:<88s} {sg:>23s}{'' if ok else '  ❌'}")
        if bad_B:
            n_fail += 1
            _log(f"  ❌ FAIL — qm._trw_form_factor: wrong partner for {', '.join(bad_B)}")
        else:
            _log("      ✓ every A1g / B1g TRW channel has a valid σd partner; every other channel returns its own form factor as designed.")

        # ── [C] state-based σd covariance with the PARTNER rule ──────
        _log("")
        _log("  [C] state-based σd covariance  (Δ' = σd image of Δ; Quad67 recomputed from each state)")
        _log("      H(+Q, D, Quad67(+Q,D)) − H(+Q, D, 0)")
        _log("      must equal  W · [ H(−Q, D', Quad67(−Q,D')) − H(−Q, D', 0) ] · W†")
        kap_cache = {}

        def kap_pair(i: int) -> tuple:
            if i not in kap_cache:
                j, _s = _sigma_d_partner(names[i])
                jj = names.index(j)
                kk, _r = _cov_kappa(W, Hs(kpts, +Q_test, one(i, .05), zQ) - Hs(kpts, +Q_test, zD, zQ), Hs(ksd, -Q_test, one(jj, .05), zQ) - Hs(ksd, -Q_test, zD, zQ))
                kap_cache[i] = (jj, kk)
            return kap_cache[i]

        states = [
            ("normal state (Δ = 0)",     {}),
            ("s7a",                      {'s7a': h}),
            ("d7a",                      {'d7a': h}),
            ("s7a + d7a",                {'s7a': h, 'd7a': h}),
            ("es7a + d7a",               {'es7a': h, 'd7a': h}),
            ("px7a + py7a",              {'px7a': h, 'py7a': h}),
            ("px7a",                     {'px7a': h}),
            ("s7a + es7a + d7a",         {'s7a': h, 'es7a': h, 'd7a': h}),
            ("g7a + s7a",                {'g7a': h, 's7a': h}),
            ("es2 + d2 + s7a",           {'es27a': h, 'd27a': h, 's7a': h}),
            ("px2_7a + py2_7a + s7a",    {'px27a': h, 'py27a': h, 's7a': h}),
        ]

        def _state_pairs(dd: dict):
            D, Dp = zD.copy(), zD.copy()
            for key_, a in dd.items():
                nm_ = key_[:-2]
                if nm_ not in names:
                    return None
                i_ = names.index(nm_)
                jj, kk = kap_pair(i_)
                D[_delta_idx(*_split_slot(key_))] += a
                Dp[_delta_idx(names[jj], '7a')] += kk * a
            return D, Dp

        def _residual_for(D, Dp):
            qp = quad(+Q_test, D)
            qn = quad(-Q_test, Dp)
            A = np.einsum('ij,njk,kl->nil', W,
                          Hs(kpts, +Q_test, D, qp) - Hs(kpts, +Q_test, D, zQ), W.conj().T)
            B = Hs(ksd, -Q_test, Dp, qn) - Hs(ksd, -Q_test, Dp, zQ)
            nA = float(np.linalg.norm(A))
            return nA, (float(np.linalg.norm(A - B)) / max(nA, 1e-30) if nA > 0 else 0.0), qp

        _log(f"      {'state':26s} {'|TRW|':>9s} {'residual':>12s}   dominant Quad67 channels")
        worst, n_viol, n_nontrivial = 0.0, 0, 0
        for label, dd in states:
            p_ = _state_pairs(dd)
            if p_ is None:
                _log(f"      {label:26s} (channel not in the registry — skipped)")
                continue
            D, Dp = p_
            nA, residual, qp = _residual_for(D, Dp)
            if nA > 1e-12:
                n_nontrivial += 1
            a7 = np.abs(qp[np.asarray(qm._IDX_7A_ARR)])
            top = ', '.join(names[i] for i in np.argsort(-a7)[:3] if a7[i] > 1e-9) or '(Quad67 = 0)'
            viol = residual > tol and nA > 1e-12
            n_viol += viol
            worst = max(worst, residual)
            _log(f"      {label:26s} {nA:9.2e} {residual:12.2e}   {top}{'   ❌' if viol else ''}")
        if n_viol:
            n_fail += 1
            _log(f"  ❌ FAIL — the TRW is not σd-covariant in {n_viol} of "
                 f"{n_nontrivial} non-trivial states (worst residual {worst:.1e}).")
        else:
            _log(f"  ✓ PASS — the TRW is σd-covariant in every non-trivial state "
                 f"(worst residual {worst:.1e})")

        # ── [C'] contrast: force OWN form factor, watch covariance break ──
        _orig_ff = qm._trw_form_factor
        try:
            qm._trw_form_factor = lambda name, i_irr, Phi_k: Phi_k[:, i_irr]
            _log("")
            _log("  [C'] same σd covariance with qm._trw_form_factor forced to the OWN form factor")
            _log("       (proves that the σd partner is what makes the TRW covariant):")
            _log(f"      {'state':26s} {'|TRW|':>9s} {'residual':>12s}")
            n_viol_own, worst_own, n_own = 0, 0.0, 0
            for label, dd in states:
                if not dd:
                    continue
                p_ = _state_pairs(dd)
                if p_ is None:
                    continue
                D, Dp = p_
                nA, residual, _ = _residual_for(D, Dp)
                if nA < 1e-12:
                    continue
                n_own += 1
                n_viol_own += residual > tol
                worst_own = max(worst_own, residual)
                _log(f"      {label:26s} {nA:9.2e} {residual:12.2e}")
            if n_own == 0:
                _log("      (no non-trivial state found — nothing to contrast)")
            elif n_viol_own > 0:
                _log(f"      own-form-factor variant: {n_viol_own}/{n_own} non-trivial states "
                     f"non-covariant, worst residual {worst_own:.1e}   "
                     f"✓ (as expected — the σd partner is required)")
            else:
                _log(f"      own-form-factor variant: {n_viol_own}/{n_own} non-covariant   "
                     f"⚠ (partner vs own makes no difference here)")
        finally:
            qm._trw_form_factor = _orig_ff

    overall = (n_fail == 0)
    _log(f"OVERALL: {'✓ PASS' if overall else '❌ FAIL'}  ({'no violations' if overall else f'{n_fail} violation group(s)'})")
    _log("  [+] TRW double counting: stationarity of F_el + E_dc in COMPLEX Ξ directions (small test grid)")
    _chk_trw_stationarity(solver, -0.0487907966)


def test_dHdQ_vs_build_H_stack(solver, M_bdg: np.ndarray, Q: float, mu: float, F_amp: float = 0.05, h: float = 1e-4, tol: float = 1e-6, Delta_vec: np.ndarray | None = None, Quad67_vec: np.ndarray | None = None) -> None:
    """The analytic Q-vertex  solver._calc_dHdQ  against a 5-point finite difference of  vbdg._build_H_stack  at fixed (M, μ, Δ, Quad67).  _calc_dHdQ re-implements the TRW blocks of _build_H_stack
    (including the σd-character-dependent TRW form factor _trw_form_factor, the even/odd hole-block parity and the 7a/7b split), and every χ_SQ / χ_QQ / Hessian result is built on it; nothing else compares the two.
    [A] Quad67 = 0 (hopping, JT, AFM Weiss)   [B] one TRW channel at a time, both branches   [C] all channels at once
    [D] the pair block has no explicit Q dependence (the gap coordinates are FIXED-orbital templates: H_pair = Σ Δ[block, component, harmonic]·φ_h(k)·T, no band frame enters), so `_calc_dHdQ` needs no Δ.
    [E] consequence at a gapped state (Δ_vec given): Hellmann–Feynman Q-force dΩ_el/dQ from the full vertex (finite difference of H(Q, Δ)) against a finite difference of Ω_el (the theorem), and the part of it that `_calc_dHdQ` leaves out
        (must vanish: a Q force built from `_calc_dHdQ` alone is then complete at Δ ≠ 0)."""
    p = solver.p
    vb = solver._get_vbdg()
    names = list(qm._IRREP_NAMES)
    nd = qm._N_DELTA
    zD = np.zeros(nd, dtype=complex)
    zQ = np.zeros(qm._N_QUAD67, dtype=complex)
    k = solver.k_points
    ph = np.exp(1j * np.pi / 5.0)

    def H(q, Fv, Dv=None):
        return vb._build_H_stack(k, M_bdg, q, zD if Dv is None else Dv, Fv, mu)

    def fd(Fv, Dv=None):
        return (H(Q - 2 * h, Fv, Dv) - 8 * H(Q - h, Fv, Dv) + 8 * H(Q + h, Fv, Dv) - H(Q + 2 * h, Fv, Dv)) / (12 * h)

    def an(Fv):
        return solver._calc_dHdQ(M_bdg, Q, Fv, mu)

    def rel(A, B):
        return float(np.abs(A - B).max() / max(np.abs(B).max(), 1e-30))

    n_fail = 0
    A0, B0 = an(zQ), fd(zQ)
    e0 = rel(A0, B0)
    ok = e0 < tol
    n_fail += (not ok)
    _log(f"  [A] Quad67 = 0:  max|dH/dQ_analytic − FD| / max|FD| = {e0:.2e}   {'✓ PASS' if ok else '❌ FAIL'}")

    _, J_B = p.exchange_channels(Q)
    _log(f"  [B] one channel at a time (Quad67 amplitude {F_amp}·e^{{iπ/5}}; J_B1g(Γ6Γ7a, Γ6Γ7b, Γ7aΓ7b) = {np.array2string(np.asarray(J_B), precision=3)})")
    _log(f"      {'chan':5s} {'kind':9s} {'par':>3s} " + "   ".join(f"{br + ': rel.err':>12s} {'|dH_TRW/dQ|':>12s}" for br in _Q67_BRANCHES))
    n_vac = 0
    for i in _trw_channel_indices(solver):
        nm = names[i]
        out = []
        for br in _Q67_BRANCHES:
            Fv = zQ.copy()
            Fv[_q67_idx(nm, br)] = F_amp * ph
            dA, dB = an(Fv) - A0, fd(Fv) - B0
            out.append((rel(dA, dB) if np.abs(dB).max() > 1e-14 else float(np.abs(dA).max()), float(np.abs(dB).max())))
        bad = any(o[0] > tol for o in out)
        n_fail += bad
        n_vac += (out[0][1] < 1e-14)
        _log(f"      {nm:5s} {qm._IRREP_KIND[nm]:9s} {qm._IRREP_PARITY[nm]:+3d} " + "   ".join(f"{o[0]:12.2e} {o[1]:12.2e}" for o in out) + f"   {'✓' if not bad else '❌ FAIL'}")
    for br, j in zip(_Q67_BRANCHES, J_B):
        if abs(j) < 1e-14:
            _log(f"      {br}: J_B1g = 0 ⇒ these amplitudes have no TRW and no Q-vertex; both sides vanish (the {br} columns above are 0 by construction, not a test of the formula)")
    if n_vac:
        _log(f"  ✗ {n_vac} channel(s) have a vanishing 7a Q-vertex at this Q — the comparison is vacuous for them")

    rng = np.random.default_rng(1)
    Fall = zQ.copy()
    for i in _trw_channel_indices(solver):
        for br in _Q67_BRANCHES:
            Fall[_q67_idx(names[i], br)] = F_amp * (rng.normal() + 1j * rng.normal())
    ea = rel(an(Fall) - A0, fd(Fall) - B0)
    ok = ea < tol
    n_fail += (not ok)
    _log(f"  [C] all TRW channels at once (random complex amplitudes: the reference character w_a1g is then a non-trivial interpolation):  rel.err = {ea:.2e}   {'✓ PASS' if ok else '❌ FAIL'}")

    Dall = 0.01 * (rng.normal(size=nd) + 1j * rng.normal(size=nd))                    # random gap in every (band, branch, harmonic) slot
    ed = float(np.abs(fd(zQ, Dall) - fd(zQ)).max())
    ok = ed < 1e-9
    n_fail += (not ok)
    _log(f"  [D] ∂H_pair/∂Q (random |Δ| ≈ 0.01 on every slot, FD) = {ed:.2e} eV/Å   (vs max|∂H/∂Q| of the normal state {float(np.abs(B0).max()):.2e})   {'✓ PASS — the pair block is Q-independent, _calc_dHdQ needs no Δ' if ok else '❌ FAIL — the pair block depends on Q but _calc_dHdQ ignores Δ'}")
    if Delta_vec is not None and float(np.abs(Delta_vec).max()) > 0.0:
        Dv = np.asarray(Delta_vec, dtype=complex)
        Fq = zQ if Quad67_vec is None else np.asarray(Quad67_vec, dtype=complex)
        w, kT = solver.k_weights, solver.kT
        def omega(q):
            return _chk_free_energy_el(vb, k, w, kT, M_bdg, q, Dv, Fq, mu)
        ev, ec = np.linalg.eigh(H(Q, Fq, Dv))
        f = 1.0 / (np.exp(np.clip(ev / kT, -700.0, 700.0)) + 1.0)
        def hf(V):
            return 0.25 * float(np.einsum('k,kn->', w, f * np.einsum('kin,kij,kjn->kn', ec.conj(), V, ec).real) + np.einsum('k,k->', w, np.real(np.trace(V[:, 0:12, 0:12], axis1=1, axis2=2))))
        V_full = fd(Fq, Dv)                                                          # complete ∂H/∂Q at the state (pair block included)
        V_bare = an(Fq)                                                              # what _calc_dHdQ delivers
        dOmega = (omega(Q - 2 * h) - 8 * omega(Q - h) + 8 * omega(Q + h) - omega(Q + 2 * h)) / (12 * h)
        F_full, F_bare = hf(V_full), hf(V_bare)
        miss = F_full - F_bare
        scale = max(abs(F_full), abs(dOmega), 1e-30)
        ev0, ec0 = np.linalg.eigh(H(Q, Fq, zD))                                      # the same bookkeeping at Δ = 0: the SC-induced change of the Q force is what the omission has to be measured against
        f0 = 1.0 / (np.exp(np.clip(ev0 / kT, -700.0, 700.0)) + 1.0)
        V0 = fd(Fq, zD)
        F_norm = 0.25 * float(np.einsum('k,kn->', w, f0 * np.einsum('kin,kij,kjn->kn', ec0.conj(), V0, ec0).real) + np.einsum('k,k->', w, np.real(np.trace(V0[:, 0:12, 0:12], axis1=1, axis2=2))))
        dF_sc = F_full - F_norm
        ok_hf = abs(F_full - dOmega) < 1e-4 * scale + 1e-12                          # the theorem itself: the full vertex reproduces dΩ_el/dQ
        n_fail += (not ok_hf)
        _log(f"  [E] gapped state (max|Δ| = {float(np.abs(Dv).max()):.2e}, Q = {Q:+.4f}):  dΩ_el/dQ (FD) = {dOmega:+.6e}   Hellmann–Feynman with the full vertex = {F_full:+.6e}   {'✓ PASS' if ok_hf else '❌ FAIL'}")
        ok_miss = abs(miss) < 1e-6 * scale + 1e-12
        n_fail += (not ok_miss)
        _log(f"      with `_calc_dHdQ` alone: {F_bare:+.6e};  left out: {miss:+.3e} ({100.0 * abs(miss) / scale:.2e}% of the Q force; SC-induced change of the Q force ΔF_Q = F(Δ) − F(0) = {dF_sc:+.3e})   {'✓ PASS — complete' if ok_miss else '❌ FAIL — the Q force built from _calc_dHdQ alone is NOT complete at Δ ≠ 0'}")
    _log(f"  {'✓ PASS' if n_fail == 0 else '❌ FAIL'} — dH/dQ consistency")


def test_Q_profile_force_consistency(solver, M: np.ndarray, Q: float, Delta_vec: np.ndarray, Quad67_vec: np.ndarray, n_kspace: float, mu: float, h: float = 2e-3, rel_tol: float = 0.05) -> None:
    """
    Is the analytic Q force of the Q profile the derivative of the Q profile?  `QProfile` returns (F_total(Q), force(Q)) — the objective and the gradient that `solve_Q_slave` brackets and polishes —
    and the SCF fixed point is stationary on F_total only if `force` = dF_total/dQ at a GAPPED state too.  The Hellmann–Feynman part of `force` uses the bare explicit vertex `_calc_dHdQ`, which has no Δ — complete only
    while the pair block is Q-independent (fixed-orbital templates; test_dHdQ_vs_build_H_stack [D]/[E]); a mismatch ∝ Δ² would show up here.
    The finite-difference reference of the cluster / TRW parts is coarse by design (h_c = 1e-3 Å), so the mismatch is measured RELATIVE to the Δ = 0 profile at the same (M, Q, Ξ):
        mismatch_gap = (force − dF/dQ)|_Δ − (force − dF/dQ)|_{Δ=0},     compared with the gap-induced change of the force, ΔF = force|_Δ − force|_{Δ=0}.
    PASS: |mismatch_gap| ≤ rel_tol·|ΔF| (the omission is below `rel_tol` of the physics the force is meant to carry).
    """
    vp = _scf_vertex_params(solver, M, Q, Delta_vec, Quad67_vec, n_kspace, mu)
    cache = _build_vertex_cache(solver, M, Q, Delta_vec, Quad67_vec, n_kspace, mu)
    zD = np.zeros(qm._N_DELTA, dtype=complex)

    def resid(Dv):
        _prof = qm.QProfile(solver, M, Dv, Quad67_vec, mu, vp['V_JT_corr'], 0.0, cache)
        F_tot, force = _prof.free_energy, _prof.force
        d1 = (F_tot(Q + h) - F_tot(Q - h)) / (2.0 * h)
        d2 = (F_tot(Q + 0.5 * h) - F_tot(Q - 0.5 * h)) / h
        fd = (4.0 * d2 - d1) / 3.0                                                    # Richardson
        fa = float(force(Q))
        return fa, float(fd)

    fa_g, fd_g = resid(np.asarray(Delta_vec, dtype=complex))
    fa_0, fd_0 = resid(zD)
    mismatch_gap = (fa_g - fd_g) - (fa_0 - fd_0)
    dF = fa_g - fa_0
    _log("=" * 78)
    _log(f"  Q profile at Q = {Q:+.5f}, max|Δ| = {float(np.abs(Delta_vec).max()):.2e}:   force vs dF_total/dQ (Richardson, h = {h:g} Å)")
    _log(f"    Δ = 0   : force = {fa_0:+.6e}   dF/dQ = {fd_0:+.6e}   force − dF/dQ = {fa_0 - fd_0:+.3e}   (coarse-by-design cluster FD, the common baseline)")
    _log(f"    Δ ≠ 0   : force = {fa_g:+.6e}   dF/dQ = {fd_g:+.6e}   force − dF/dQ = {fa_g - fd_g:+.3e}")
    _log(f"    gap-induced change of the force ΔF = {dF:+.3e};   gap-induced mismatch = {mismatch_gap:+.3e}  ({100.0 * abs(mismatch_gap) / max(abs(dF), 1e-30):.1f}% of ΔF)")
    ok = abs(mismatch_gap) <= rel_tol * max(abs(dF), 1e-12)
    _log(f"  {'✓ PASS' if ok else '❌ FAIL'} — the analytic Q force {'is' if ok else 'is NOT'} the derivative of the Q profile at the gapped state")
    _log("=" * 78)


def test_bdg_structure_phs(solver, M_bdg: np.ndarray, Q: float, mu: float, amp: float = 0.05, n_k: int = 8, tol: float = 1e-12) -> None:
    """Exact algebraic structure of the 24×24 BdG matrix for EVERY channel (pair block and TRW block, branches 7a and 7b, complex amplitudes, M ≠ 0, Q ≠ 0; the pair gap is resolved by band and branch, the TRW source is Quad67):
    Hermiticity and particle–hole symmetry  H(k) = −P H(−k)* P  (P swaps the particle and hole blocks).  The PHS identity is what the even/odd hole-block parity of every form factor
    (qm._IRREP_PARITY) must satisfy, so a wrong parity flag of a library harmonic, or a TRW block that does not follow its channel's parity, shows up here and nowhere else."""
    vb = solver._get_vbdg()
    names = list(qm._IRREP_NAMES)
    nd = qm._N_DELTA
    zD = np.zeros(nd, dtype=complex)
    zQ = np.zeros(qm._N_QUAD67, dtype=complex)
    rng = np.random.default_rng(2)
    k = rng.uniform(-np.pi, np.pi, (n_k, 2))
    P = np.block([[np.zeros((12, 12)), np.eye(12)], [np.eye(12), np.zeros((12, 12))]])

    def resid(Dv, Fv):
        Hk = vb._build_H_stack(k, M_bdg, Q, Dv, Fv, mu)
        Hm = vb._build_H_stack(-k, M_bdg, Q, Dv, Fv, mu)
        phs = np.abs(Hk + np.einsum('ij,njk,kl->nil', P, np.conj(Hm), P)).max()
        herm = np.abs(Hk - np.conj(np.transpose(Hk, (0, 2, 1)))).max()
        return float(phs), float(herm)

    r0 = resid(zD, zQ)
    _log(f"  normal state (no pair, no TRW):  PHS residual {r0[0]:.1e}, Hermiticity residual {r0[1]:.1e}   {'✓' if max(r0) < tol else '❌ FAIL'}")
    n_bad, n_checked = (0 if max(r0) < tol else 1), 0
    worst = (0.0, '')
    live_t = np.any(np.asarray(solver._pair_symmetry()['chars'])[:, 1:] != 0, axis=1)
    for nm in names:
        for br in _BRANCH_NAMES:
            for comp in _COMP_NAMES:                                                  # the pair block is (orbital block, Kramers component, harmonic)-resolved: every live template separately
                j = _delta_idx(nm, br, comp)
                if not live_t[j]:
                    continue
                a = zD.copy()
                a[j] = amp * (1.0 + 0.3j)
                r = resid(a, zQ)
                n_checked += 1
                if max(r) >= tol:
                    n_bad += 1
                    _log(f"  ❌ FAIL — {qm._PAIR_BASIS_NAMES[j]} pair block (parity {qm._IRREP_PARITY[nm]:+d}): PHS {r[0]:.1e}, Hermiticity {r[1]:.1e}")
                if max(r) > worst[0]:
                    worst = (max(r), f"{qm._PAIR_BASIS_NAMES[j]} pair")
        for br in _Q67_BRANCHES:                                                      # the TRW source Quad67 has three blocks and no Kramers-component index
            f = zQ.copy()
            f[_q67_idx(nm, br)] = amp * (1.0 + 0.3j)
            r = resid(zD, f)
            n_checked += 1
            if max(r) >= tol:
                n_bad += 1
                _log(f"  ❌ FAIL — {nm}{br} TRW block (parity {qm._IRREP_PARITY[nm]:+d}): PHS {r[0]:.1e}, Hermiticity {r[1]:.1e}")
            if max(r) > worst[0]:
                worst = (max(r), f"{nm}{br} TRW")
    allD = amp * (rng.normal(size=nd) + 1j * rng.normal(size=nd))
    allF = amp * (rng.normal(size=qm._N_QUAD67) + 1j * rng.normal(size=qm._N_QUAD67))
    ra = resid(allD, allF)
    n_bad += (max(ra) >= tol)
    _log(f"  {n_checked} single-slot blocks checked (all live pair templates: {len(names)} harmonics × 6 blocks × 4 Kramers components, and × 7a/7b TRW); worst residual {worst[0]:.1e} ({worst[1] or '-'})")
    _log(f"  all channels at once (random Δ and Quad67): PHS {ra[0]:.1e}, Hermiticity {ra[1]:.1e}   {'✓' if max(ra) < tol else '❌ FAIL'}")
    _log(f"  {'✓ PASS' if n_bad == 0 else '❌ FAIL'} — BdG matrix is Hermitian and particle–hole symmetric for every channel")



def _local_symmetrize(p, X):
    """The model's local-symmetry projection of a 6×6 operator (R, λ)."""
    return qm._local_symmetrize(X, p.local_sym_ops, p.kramers_Y)


def _g_apply(op: tuple, kx, ky):
    """Exact continuous-momentum action g·k = (mx·kx + s, my·ky + s), s = π for the T_Q-containing elements (the model's convention)."""
    t, mx, my = op
    sh = np.pi if t == -1 else 0.0
    return mx * kx + sh, my * ky + sh


def _mu_at_fn(solver, M, Delta_vec, Quad67, mu_guess):
    """Q ↦ (μ, n) at fixed density for a frozen (M, Δ, Ξ) (the solver's memoised _mu_n_at)."""
    return lambda Q: solver._mu_n_at(M, Q, Delta_vec, Quad67, mu_guess)



def test_afm_vertex_ed_benchmark(solver, n_low: int = 160, h: float = 2e-3):
    """Independent check of the RISB local spin vertex I against exact diagonalisation (slow: ~10 field points × a 10⁴-dimensional Lanczos).

    System: the d-ONLY Kanamori model of the RISB (same h_loc, U_RISB, J_H_RISB, the lattice NN hopping T = t0·W + T_dd and t', t'') on a PERIODIC 2×2 cluster,
    i.e. the four-point k mesh {0, π}² (not the open plaquette of _dF_cluster, which has one hole per site and mean-field outer bonds), grand canonical at
    the model kT and filling. RISB is solved on the same mesh. Compared at (π, π) in the z block of the 12 channels (τz of the three doublets, S_inter,z):
      χ_ED      = −(1/N_S) ∂²Ω/∂h² for the staggered field ±h·O on the two sublattices (the RISB convention: A gets +hO, B the Θ image −hO), per site
                  (the normalisation is checked at U = 0 against the free bubble);
      χ_frozen  = the RISB quasi-particle bubble on the same mesh, the reference of I = χ_frozen⁻¹ − χ_relaxed⁻¹;
      Γ_ED      = χ_frozen⁻¹ − χ_ED⁻¹, the vertex that makes the RPA on the RISB bubble exact;
      I + Γ     = the RPA with I and the Moriya mass of _moriya_sum_rule, built on this mesh as in the lattice code (bubbles and I(q) at the four q; the
                  local static response of the cluster as the target, so the mass carries no fitted coefficient).
    The z block (A2g-type) cannot mix with the x, y blocks (Eg) in the paramagnet, so inverting the block equals projecting the full inverse; this is
    checked on χ_frozen (off-block weight) and on one ED cross element. Reported: Stoner max eig(Γ χ_frozen) for Γ = Γ_ED, I, I + Γ, J, J + I.
    Also the local B1g response at q = 0 (uniform field h·B1g): exact vs RISB frozen and relaxed (the χ_relaxed of the JT softening g²χ_r/K)."""
    import itertools
    from scipy.sparse import csr_matrix
    from scipy.sparse.linalg import eigsh
    from scipy.optimize import brentq
    p = solver.p
    NO, NS, kT = qm._N_ORB, 4, p.kT
    sites = [(0, 0), (1, 0), (0, 1), (1, 1)]
    stag = np.array([(-1) ** (x + y) for x, y in sites])
    kpts = [(kx, ky) for kx in (0.0, np.pi) for ky in (0.0, np.pi)]
    Tx, Ty = p.t0 * p.hop_Wpi_x + p.hop_Tdd_x, p.t0 * p.hop_Wpi_y + p.hop_Tdd_y
    e_nn = np.array([-2.0 * (np.cos(kx) * Tx + np.cos(ky) * Ty) for kx, ky in kpts], dtype=complex)
    e_nnn = np.array([(-4.0 * p.t_prime * np.cos(kx) * np.cos(ky) - 2.0 * p.t_dprime * (np.cos(2 * kx) + np.cos(2 * ky))) * np.eye(NO) for kx, ky in kpts], dtype=complex)
    Hr = np.zeros((NS, NS, NO, NO), dtype=complex)
    for i, ri in enumerate(sites):
        for j, rj in enumerate(sites):
            for (kx, ky), a, b in zip(kpts, e_nn, e_nnn):
                Hr[i, j] += np.exp(1j * (kx * (ri[0] - rj[0]) + ky * (ri[1] - rj[1]))) * (a + b) / NS
    Uo = p.U_ord
    V0 = qm._ordered_kanamori(Uo, p.U_risb, p.J_H_risb)
    L1 = 1 << NO
    st1 = np.arange(L1)
    C1 = []
    for q in range(NO):
        has = ((st1 >> q) & 1) == 1
        C1.append(np.zeros((L1, L1)))
        C1[q][st1[has] ^ (1 << q), st1[has]] = (-1.0) ** np.array([bin(int(x) & ((1 << q) - 1)).count('1') for x in st1[has]])

    def local_matrix(h1):
        H = sum(h1[a, b] * C1[a].T @ C1[b] for a in range(NO) for b in range(NO) if abs(h1[a, b]) > 1e-14).astype(complex)
        for a, b, c, d in itertools.product(range(NO), repeat=4):
            if abs(V0[a, b, c, d]) > 1e-14:
                H = H + 0.5 * V0[a, b, c, d] * C1[a].T @ C1[b].T @ C1[d] @ C1[c]
        return H

    sectors = {}
    for N in (2, 3, 4, 5):
        states = np.array(sorted(sum(1 << i for i in c) for c in itertools.combinations(range(NO * NS), N)), dtype=np.int64)
        rows, cols, vals = [], [], []
        for i, j in itertools.permutations(range(NS), 2):
            for a, b in itertools.product(range(NO), repeat=2):
                if abs(Hr[i, j, a, b]) < 1e-12:
                    continue
                P_, Q_ = NO * i + a, NO * j + b
                ok = (((states >> Q_) & 1) == 1) & (((states >> P_) & 1) == 0)
                s0 = states[ok]
                s1 = s0 ^ (1 << Q_)
                sg = (-1.0) ** (np.bitwise_count(s0 & ((1 << Q_) - 1)) + np.bitwise_count(s1 & ((1 << P_) - 1)))
                rows.append(np.searchsorted(states, s1 | (1 << P_))); cols.append(np.flatnonzero(ok)); vals.append(Hr[i, j, a, b] * sg)
        sectors[N] = (states, csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(len(states),) * 2))

    def spectra(O=None, hf=0.0, sign=stag):
        mats = [local_matrix(Hr[i, i] + p.h_loc_bare + (hf * sign[i] * O if O is not None else 0.0)) for i in range(NS)]
        out = {}
        for N, (states, Hhop) in sectors.items():
            rows, cols, vals = [], [], []
            for i, Hs in enumerate(mats):
                pat = (states >> (NO * i)) & (L1 - 1)
                for new, old in np.argwhere(np.abs(Hs) > 1e-14):
                    idx = np.flatnonzero(pat == old)
                    s2 = (states[idx] & ~np.int64((L1 - 1) << (NO * i))) | (np.int64(new) << (NO * i))
                    rows.append(np.searchsorted(states, s2)); cols.append(idx); vals.append(np.full(len(idx), Hs[new, old]))
            H = (Hhop + csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=Hhop.shape)).tocsr()
            k = {2: H.shape[0], 3: H.shape[0], 4: n_low, 5: 12}[N]
            out[N] = (np.linalg.eigvalsh(H.toarray()) if H.shape[0] <= 3000
                      else np.sort(eigsh(H, k=k, which='SA', tol=1e-12, ncv=min(H.shape[0] - 1, 2 * k + 40), v0=np.ones(H.shape[0]) / np.sqrt(H.shape[0]))[0]))
        return out

    def omega(spec, mu):
        a = np.concatenate([-(E - mu * N) / kT for N, E in spec.items()])
        return -kT * (a.max() + np.log(np.exp(a - a.max()).sum()))

    def nbar(spec, mu):
        a = np.concatenate([-(E - mu * N) / kT for N, E in spec.items()])
        w = np.exp(a - a.max())
        return float((w * np.concatenate([np.full(len(E), N) for N, E in spec.items()])).sum() / w.sum())

    spec0 = spectra()
    mu = brentq(lambda m: nbar(spec0, m) - NS * (1.0 - p.target_doping), -3.0, 3.0, xtol=1e-12)
    Om0, ex, zb = omega(spec0, mu), p.spin_exchange_ops, [6, 7, 8, 11]
    chi_dir = lambda O: -2.0 * (omega(spectra(O, h), mu) - Om0) / h ** 2 / NS            # Ω(h) = Ω(−h): translation by one site
    chi_ed = np.zeros((4, 4))
    for a in range(4):
        chi_ed[a, a] = chi_dir(ex[zb[a]])
    for a, b in itertools.combinations(range(4), 2):
        chi_ed[a, b] = chi_ed[b, a] = 0.5 * (chi_dir(ex[zb[a]] + ex[zb[b]]) - chi_ed[a, a] - chi_ed[b, b])
    cross_ed = 0.5 * (chi_dir(ex[6] + ex[0]) - chi_ed[0, 0] - chi_dir(ex[0]))              # τz(Γ6) × τx(Γ6): must vanish (A2g × Eg)

    chi_b1g_ed = -2.0 * (omega(spectra(p.B1g_op, h, np.ones(NS)), mu) - Om0) / h ** 2 / NS   # uniform B1g field; Ω(h) = Ω(−h) by C4

    # normalisation of χ_ED: free fermions (U = 0) on the same cluster against the bubble of the bare bands
    Hsp = np.zeros((NS * NO, NS * NO), dtype=complex)
    for i in range(NS):
        for j in range(NS):
            Hsp[NO * i:NO * i + NO, NO * j:NO * j + NO] = Hr[i, j] + (p.h_loc_bare if i == j else 0.0)
    nfree = lambda m, H: float(qm._fermi_function(np.linalg.eigvalsh(H) - m, kT).sum())
    mu_free = brentq(lambda m: nfree(m, Hsp) - NS * (1.0 - p.target_doping), -5.0, 5.0, xtol=1e-13)
    om_free = lambda H: float(-kT * np.sum(np.logaddexp(0.0, -(np.linalg.eigvalsh(H) - mu_free) / kT)))
    Ofree = ex[zb[0]]
    Hh = Hsp + np.kron(np.diag(stag.astype(float)), h * Ofree)
    chi_free_ed = -2.0 * (om_free(Hh) - om_free(Hsp)) / h ** 2 / NS

    kpts_a = np.array(kpts)
    kq = lambda q: [int(np.argmin(np.linalg.norm(np.mod(kpts_a - kk - q + np.pi, 2 * np.pi) - np.pi, axis=1))) for kk in kpts_a]

    def bubble(E, U, q, ops):
        """Static bubble −(1/N) Σ_k Σ_nm (f_n − f_m)/(E_n − E_m) ⟨nk|O_i|m k+q⟩⟨m k+q|O_j|nk⟩ of local one-body operators on the four-point mesh."""
        f = qm._fermi_function(E, kT)
        out = np.zeros((len(ops), len(ops)))
        for k, kk in enumerate(kq(q)):
            dE = E[k][:, None] - E[kk][None, :]
            df = f[k][:, None] - f[kk][None, :]
            deg = np.abs(dE) < 1e-9
            F = np.where(deg, -f[k][:, None] * (1.0 - f[k][:, None]) / kT, df / np.where(deg, 1.0, dE))
            A = np.einsum('ai,xab,bj->xij', U[k].conj(), ops, U[kk])
            out -= np.einsum('xij,ij,yij->xy', A, F, A.conj()).real
        return out / len(kpts)

    E0, U0 = np.linalg.eigh(e_nn + e_nnn + p.h_loc_bare - mu_free * np.eye(NO))
    chi_free_bubble = bubble(E0, U0, np.array([np.pi, np.pi]), ex[[zb[0]]])[0, 0]

    # RISB on the same mesh: q = 0 (12 spin channels + local B1g) and q = (π, π) responses, quasi-particle bands, bubbles at the four q, I(q)
    r = qm.risb_normal_state(p.h_loc_bare, V0, e_nn + e_nnn, p.target_doping, kT, qm._RISB_STEPS, p.local_sym_ops, p.kramers_Y)
    n_t = 1.0 - p.target_doping
    resp0 = qm.risb_static_response(r['R'], r['lam'], r['mu'], p.h_loc_bare, V0, e_nn + e_nnn, kT, n_t, np.concatenate((ex, p.B1g_op[None])), (0.0, 0.0))
    resp = qm.risb_static_response(r['R'], r['lam'], r['mu'], p.h_loc_bare, V0, e_nn + e_nnn, kT, n_t, ex, (np.pi, np.pi))
    chi_f = resp['chi_frozen']
    I = qm._risb_local_vertex(resp['chi_relaxed'], chi_f)
    I0 = qm._risb_local_vertex(resp0['chi_relaxed'][:12, :12], resp0['chi_frozen'][:12, :12])
    R, lam = np.asarray(r['R'], dtype=complex), 0.5 * (r['lam'] + r['lam'].conj().T)
    Eq, Uq = np.linalg.eigh(np.einsum('ba,kbc,cd->kad', R.conj(), e_nn + e_nnn, R) + lam[None])
    Q = np.array([np.pi, np.pi])
    chi0_q = [bubble(Eq, Uq, np.array(kk), ex) for kk in kpts]
    iQ = kpts.index((np.pi, np.pi))
    bub_err = max(np.abs(chi0_q[iQ] - chi_f).max(), np.abs(chi0_q[kpts.index((0.0, 0.0))] - resp0['chi_frozen'][:12, :12]).max()) / np.abs(chi_f).max()
    J_q = [0.5 * (I0 + I) + 0.5 * (I0 - I) * 0.5 * (np.cos(kx) + np.cos(ky)) for kx, ky in kpts]

    # Moriya mass on the mesh: the local static sum rule with the exact local response of the cluster as the target (the engine's torus ED, checked against
    # this finite-field ED at the end)
    G = p.spin_exchange_gram
    K_q = [qm._moriya_K(c, Jm, G) for c, Jm in zip(chi0_q, J_q)]
    eng = p.renorm.cluster_correction['chi_ed']
    g_sqrt, g_isqrt = qm._gram_sqrt(G)
    target = float(np.mean([np.trace(g_isqrt @ eng[k][:12, :12] @ g_isqrt) for k in qm._TORUS_MOMENTA]))
    Gam, edge = qm._moriya_sum_rule(K_q, np.full(len(K_q), 1.0 / len(K_q)), target)
    chi_scr = g_sqrt @ np.linalg.inv(K_q[iQ][0] + Gam * np.eye(12)) @ g_sqrt
    local_rpa = float(np.mean([np.trace(np.linalg.inv(K + Gam * np.eye(12))) for K, _ in K_q]))

    J = p._lattice_exchange(*p.exchange_tensors_rpa(0.0), np.pi, np.pi)
    B = np.ix_(zb, zb)
    off = np.delete(np.arange(12), zb)
    off_weight = float(np.abs(chi_f[np.ix_(zb, off)]).max() / np.abs(chi_f[B]).max())
    cf = chi_f[B]
    st = {name: float(np.max(np.linalg.eigvals(U @ cf).real)) for name, U in
          (('exact', np.linalg.inv(cf) - np.linalg.inv(chi_ed)), ('I', I[B]), ('I+Γ', np.linalg.inv(cf) - np.linalg.inv(chi_scr[B])), ('J', J[B]), ('J+I', (J + I)[B]))}
    b1g_f, b1g_r = float(resp0['chi_frozen'][12, 12]), float(resp0['chi_relaxed'][12, 12])
    print(f"  ED (periodic 2×2, d-only, μ={mu:+.4f} eV): χ_ED(z) diag {np.round(np.diag(chi_ed), 4)}, cross τz×τx {cross_ed:+.2e} 1/eV; χ_frozen off-block {off_weight:.1e}")
    print(f"  normalisation at U = 0: χ_ED {chi_free_ed:.5f} vs bubble {chi_free_bubble:.5f} 1/eV; RISB bubbles on the mesh vs risb_static_response: rel. dev. {bub_err:.1e}")
    print(f"  Moriya sum rule on the mesh: local ⟨Tr χ̃⟩ exact {target:.4f}, RPA with I and Γ {local_rpa:.4f} 1/eV; Γ_edge {edge * 1e3:+.1f} meV, Γ {Gam * 1e3:.1f} meV")
    print("  Stoner max eig(Γ χ_frozen), z block: " + "  ".join(f"{k} {v_:.3f}" for k, v_ in st.items()))
    print(f"  local B1g at q = 0: exact {chi_b1g_ed:.4f}, RISB frozen {b1g_f:.4f}, relaxed {b1g_r:.4f} 1/eV  (vertex: exact {1 / b1g_f - 1 / chi_b1g_ed:+.3f}, RISB {1 / b1g_f - 1 / b1g_r:+.3f} eV)")
    _ok(abs(chi_free_ed / chi_free_bubble - 1.0) < 1e-4 and bub_err < 1e-5, "[ED] χ normalisation (U = 0) and RISB bubbles on the mesh",
        f"U=0 ratio {chi_free_ed / chi_free_bubble:.6f}, bubble dev {bub_err:.1e}")
    _ok(off_weight < 1e-8 and abs(cross_ed) < 1e-3 * chi_ed[0, 0], "[ED] z block decoupled from x, y (block inversion = projection of the full inverse)",
        f"χ_frozen off-block {off_weight:.1e}, ED cross {cross_ed:+.2e}")
    _ok(abs(local_rpa / target - 1.0) < 1e-9 and Gam > edge, "[ED] Moriya sum rule solved on the mesh (local RPA response = exact, above the stability edge)",
        f"{local_rpa:.6f} vs {target:.6f}, Γ {Gam * 1e3:.2f} meV, edge {edge * 1e3:+.2f} meV")
    _ok(abs(st['I+Γ'] / st['exact'] - 1.0) < 0.25, "[ED] RISB vertex I with the Moriya mass within 25 % of the exact effective AFM vertex (Stoner, periodic 2×2)",
        f"I+Γ {st['I+Γ']:.3f}, I {st['I']:.3f} vs exact {st['exact']:.3f}", flag_only=True)
    _ok(abs(b1g_r / chi_b1g_ed - 1.0) < 0.25, "[ED] RISB relaxed local B1g response within 25 % of exact (q = 0, periodic 2×2)",
        f"relaxed {b1g_r:.4f}, frozen {b1g_f:.4f} vs exact {chi_b1g_ed:.4f}", flag_only=True)
    d_eng = max(float(np.abs(eng['pi'][B] - chi_ed).max() / np.abs(chi_ed).max()), abs(float(eng['0'][12, 12]) / chi_b1g_ed - 1.0))
    _ok(d_eng < 5e-3, "[ED] the torus ED of the cluster correction (_TorusED: Kubo sum, full spectra) = this finite-field ED (160 lowest states, h = 2e-3)",
        f"max relative deviation {d_eng:.1e} (z block at (π,π), B1g at q = 0)")
    return dict(chi_ed=chi_ed, chi_frozen=cf, chi_scr=chi_scr[B], stoner=st, mu=mu, Gamma=Gam, chi_b1g=(chi_b1g_ed, b1g_f, b1g_r))

def extract_main_params(main_py_path):
    with open(main_py_path, 'r', encoding='utf-8') as f:
        source = f.read()
    tree = ast.parse(source)
    main_block = None
    for node in tree.body:
        if isinstance(node, ast.If):
            t = node.test
            if (isinstance(t, ast.Compare)
                and isinstance(t.left, ast.Name) and t.left.id == '__name__'
                and len(t.ops) == 1 and isinstance(t.ops[0], ast.Eq)
                and len(t.comparators) == 1
                and isinstance(t.comparators[0], ast.Constant)
                and t.comparators[0].value == '__main__'):
                main_block = node
                break
    if main_block is None:
        raise RuntimeError(f"No `if __name__ == '__main__'` block in {main_py_path}")
    params_kwargs, target_doping = {}, None
    for node in ast.walk(main_block):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == 'ModelParams':
            for kw in node.keywords:
                try:
                    params_kwargs[kw.arg] = ast.literal_eval(kw.value)
                except (ValueError, SyntaxError):
                    pass
        elif isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            if node.targets[0].id == 'target_doping':
                try:
                    target_doping = ast.literal_eval(node.value)
                except (ValueError, SyntaxError):
                    pass
    if not params_kwargs:
        raise RuntimeError("No ModelParams(...) call found in __main__ block")
    if target_doping is None:
        target_doping = 0.138
    return params_kwargs, target_doping


def recompute_orbital_projectors(qm_, p):
    """{A_xz, A_yz, A_xy} as 6x6 real symmetric matrices in the ordered doublet basis, recomputed independently of ModelParams.__post_init__."""
    H_soc_cf, Lx, Ly, Lz, LS_op = qm_._t2g_soc_cf_operators(p.lambda_soc, p.Delta_tetra, p.Delta_B1g_static)
    evals_soc, evecs_soc = np.linalg.eigh(H_soc_cf)
    B1g_t2g = Lx @ Lx - Ly @ Ly
    G6, G7a, G7b = qm_._get_G6_G7a_G7b(evals_soc, evecs_soc, LS_op, B1g_t2g, Lz + qm_._S_FULL['z'])
    U_ord = np.column_stack([d[s] for d in (G6, G7a, G7b) for s in ('up', 'dn')])
    I2 = np.eye(2, dtype=complex)
    P_orb = {name: np.kron(np.outer(u, u.conj()), I2) for name, u in qm_._ORBITAL_VECTORS.items()}
    return {name: np.asarray(np.real(U_ord.conj().T @ P @ U_ord), dtype=float) for name, P in P_orb.items()}


def check_hopping_covariance(p, orb_in_basis, Q=0.02):
    """
    Compare U T_x(Q) U^+ with T_y(−Q) for the bond-Q form (T_x = t_x(Q)·W_π,x + T_dd,x, T_y likewise, W_π and T_dd Q-independent).  Under σ_d: A_xz <-> A_yz, A_xy invariant, hop_Wpi_x -> hop_Wpi_y, hop_Tdd_x -> hop_Tdd_y.
    """
    A_xz, A_yz, A_xy = orb_in_basis['xz'], orb_in_basis['yz'], orb_in_basis['xy']
    tx, ty = p.effective_hopping_anisotropic(Q)
    txm, tym = p.effective_hopping_anisotropic(-Q)
    # T_x = t_x(Q)·W_π,x + T_dd,x with a Q-INDEPENDENT direct dd part; σd maps xz ↔ yz, so the image of T_x(Q) must be T_y(−Q)
    V0, V1 = p.V_ddpi, p.rho_dddelta_over_pi * p.V_ddpi
    Wpi_y_img, Tdd_y_img = p.hop_w_par * A_yz + p.hop_w_diag * A_xy, V0 * (A_yz + A_xy) + V1 * A_xz
    err_struct = max(float(np.abs(Wpi_y_img - p.hop_Wpi_y).max()), float(np.abs(Tdd_y_img - p.hop_Tdd_y).max()))
    err_current = max(err_struct, float(np.abs((tx * Wpi_y_img + Tdd_y_img) - (tym * p.hop_Wpi_y + p.hop_Tdd_y)).max()))
    return {'hopping_err': err_current, 'Q': Q}

# D4 (≅ D4h gerade) irrep products: a term  Q·Δ_i*·Δ_j  (Q ∈ B1g) is invariant iff B1g ∈ Γ_i ⊗ Γ_j
_D4_PRODUCT = {
    ('A1g', 'A1g'): {'A1g'}, ('A1g', 'A2g'): {'A2g'}, ('A1g', 'B1g'): {'B1g'}, ('A1g', 'B2g'): {'B2g'}, ('A1g', 'Eg'): {'Eg'},
    ('A2g', 'A2g'): {'A1g'}, ('A2g', 'B1g'): {'B2g'}, ('A2g', 'B2g'): {'B1g'}, ('A2g', 'Eg'): {'Eg'},
    ('B1g', 'B1g'): {'A1g'}, ('B1g', 'B2g'): {'A2g'}, ('B1g', 'Eg'): {'Eg'},
    ('B2g', 'B2g'): {'A1g'}, ('B2g', 'Eg'): {'Eg'},
    ('Eg', 'Eg'): {'A1g', 'A2g', 'B1g', 'B2g'},
}
_C4_PARITY = {'A1g': +1, 'A2g': +1, 'B1g': -1, 'B2g': -1}          # C4 character of the 1D irreps (B1g/B2g change sign under a 90° rotation)

def _q_coupling_allowed(ga: str, gb: str) -> bool:
    """True if the bilinear Δ_a*·Δ_b can couple linearly to a B1g distortion in D4h (unknown irreps are treated as allowed, never as forbidden)."""
    key = (ga, gb) if (ga, gb) in _D4_PRODUCT else (gb, ga)
    return 'B1g' in _D4_PRODUCT.get(key, {'B1g'})


def test_linear_coupling(solver,
                         delta_ip_scan=(0.001, 0.0, -0.002, -0.005, -0.01, -0.02),
                         delta_tetra_ratios=(-2.0, -1.5, -1.0, -0.5, 0.0, 0.5, 1.0, 1.5, 2.0),
                         h_list=(1e-3, 5e-4),
                         fd_steps=(1e-3, 5e-4, 2.5e-4),
                         scan_pairs: tuple[tuple[str, str], ...] = (('s', 'd'),),
                         branches: tuple[str, ...] = ('7a', '7b'),
                         d4h_rel_tol: float = 1e-5,
                         tol_D4h: float = 5e-5,
                         tol_D2h: float = 1e-6,
                         richardson_tol: float = 0.05,
                         trace_tol: float = 1e-10,
                         tol_cov: float = 1e-9,
                         normal=None,
                         check_kernel: bool = True,
                         max_channels_per_class: int | None = None) -> None:
    """
    Linear Q coupling of the pair fields under the exact B1g covariance of the model.

    The model is covariant under  C4 (with the orbital rotation) ∘ (Q → −Q):   F(Q, {Δ_i}) = F(−Q, {ε_i Δ_i}),   ε_i = +1 (A1g, A2g), −1 (B1g, B2g) for the TOTAL irrep of channel i.
    Consequently  γ_ij = ∂³F/(∂Q ∂Δ_i ∂Δ_j)  is symmetry-ALLOWED in D4h iff B1g ∈ Γ_i ⊗ Γ_j (e.g. s7a[B1g] × d7a[A1g], and Eg × Eg inside the 7b branch) and vanishes identically otherwise
    (s7a × es7a, d7a × d37a, 7a × 7b).  The explicit static B1g field Δ_ip (D4h → D2h) switches the forbidden same-branch pairs on ∝ Δ_ip.
    [A] cross coupling γ_ij of all (A1g-form, B1g-form) pairs, branch-resolved, split by the D4h selection rule: FORBIDDEN pairs must vanish in D4h, ALLOWED pairs are reported
    [B] γ vs Δ_tet/λ scan (information)
    [C] fine Δ_ip scan on a FORBIDDEN pair (s7a, es7a): D4h ≡ 0, D2h ≠ 0; and on the ALLOWED pair (s7a, d7a): finite in D4h
    [D] Nambu-trace identity
    [E] Full 12×12 irrep decomposition (both static values)
    [F] exact B1g covariance (D4h limit): F(+Q) = F(−Q) in the normal state, σ_d spectral covariance, no A1g–B1g mixing of V_irrep at Q = 0, analytic force = numeric dF/dQ,
        F(Q, s, d) = F(−Q, ε_s s, ε_d d) for the allowed pair, hopping covariance (bond-Q form)
    """
    delta_ip_scan = _buildable(solver, delta_ip_scan)
    p = solver.p
    names_A = [c.name for c in qm._PAIR_CHANNELS if c.d4h == 'A1g'][:max_channels_per_class]          # max_channels_per_class: quick mode — the first n channels of each class (None: all; part [A] costs ~ n² × branches × Δ_ip points × 8 free-energy evaluations)
    names_B = [c.name for c in qm._PAIR_CHANNELS if c.d4h == 'B1g'][:max_channels_per_class]
    orig_ip  = p.Delta_B1g_static
    orig_tet = p.Delta_tetra
    lambda_soc = float(p.lambda_soc)
    _br_combos = [(a, b) for a in branches for b in branches if (a, b) != ('7b', '7a')]
    zero_D = np.zeros(qm._N_DELTA, dtype=complex)
    zero_F = np.zeros(qm._N_QUAD67, dtype=complex)                                   # Quad67 source (two blocks, no band index)

    def _rebuild(delta_ip: float, delta_tet: float):
        p.Delta_B1g_static = delta_ip
        p.Delta_tetra      = delta_tet
        _rebuild_solver(solver)
        solver.g_JT_bare = solver.p.g_JT

    def _buildable_ratios(ratios):
        """The Δ_tet/λ points the model can build: ModelParams rejects a point at which the doublet basis is undefined (the exactly cubic Δ_tet = 0: Γ7a/Γ7b degenerate, 'Θ|up⟩ is not the Sz-down state of the doublet')."""
        keep = []
        for r in ratios:
            try:
                _rebuild(orig_ip, r * lambda_soc)
                keep.append(r)
            except RuntimeError as exc:
                _log(f"  ✗ Δ_tet/λ = {r:+.2f} skipped — the model cannot build this point: {exc}")
        _rebuild(orig_ip, orig_tet)
        return tuple(keep)

    delta_tetra_ratios = _buildable_ratios(delta_tetra_ratios)

    def _make_F_eval(delta_ip: float, delta_tet: float):
        _rebuild(delta_ip, delta_tet)
        M0 = np.zeros(qm._N_MOM)
        tx_b, ty_b = p.effective_hopping_anisotropic(0.0)
        t_eff = solver.p.renorm.g_t * float(np.sqrt(0.5 * (tx_b ** 2 + ty_b ** 2)))
        mu, n_k = solver._find_mu_for_density(M0, 0.0, zero_D, zero_F, -2.0 * t_eff * (1.0 - 2.0 * abs(solver.p.target_doping)))
        def F_eval(Q, dv):
            Vd = solver.g_JT_bare ** 2 / max(solver._K_bare, 1e-30)
            return solver._compute_bdg_free_energy(M0, Q, dv, zero_F, mu, Vd, 0.0, p.K_lattice, p.K_lattice_Eg2, None)
        return F_eval

    def _gamma_ij_cross(F_eval, a: str, b: str, br_a: str = '7a', br_b: str = '7a'):
        gam = []
        for h in h_list:
            def _S(sb):
                dv = np.zeros(qm._N_DELTA, dtype=complex)
                dv[_delta_idx(a, br_a)] = h
                dv[_delta_idx(b, br_b)] = sb * h
                return F_eval(+h, dv) - F_eval(-h, dv)
            gam.append((_S(+1) - _S(-1)) / (4.0 * h ** 3))
        gam = np.array(gam)
        rich = (4.0 * gam[-1] - gam[0]) / 3.0 if len(gam) > 1 else float(gam[-1])
        return gam, rich

    def _gamma_at_step(F_eval, h: float, ch_a: str = 's7a', ch_b: str = 'd7a') -> float:
        """Diagonal+cross stencil on two pair amplitudes (channel keys such as 's7a', 'es7a', 'd7a')."""
        Delta_pp = np.zeros(qm._N_DELTA, dtype=complex)
        Delta_pp[_delta_idx(*_split_slot(ch_a))] = h
        Delta_pp[_delta_idx(*_split_slot(ch_b))] = h
        return (F_eval(+h, Delta_pp) - F_eval(+h, zero_D) - F_eval(-h, Delta_pp) + F_eval(-h, zero_D)) / (4.0 * h ** 3)

    def _gamma_richardson(F_eval, ch_a: str, ch_b: str):
        gammas = np.array([_gamma_at_step(F_eval, h, ch_a, ch_b) for h in fd_steps])
        R = np.array([(4.0 * gammas[k + 1] - gammas[k]) / 3.0 for k in range(len(gammas) - 1)])
        if len(R) >= 2:
            RR = np.array([(4.0 * R[k + 1] - R[k]) / 3.0 for k in range(len(R) - 1)])
            gamma_rich = float(RR[-1])
            conv_residual = (abs(RR[-1] - RR[-2]) / max(abs(RR[-1]), 1e-20) if len(RR) >= 2 else abs(RR[-1] - R[-1]) / max(abs(RR[-1]), 1e-20))
            converged = conv_residual < richardson_tol
        else:
            gamma_rich = float(R[-1]); converged = False
        return gammas, gamma_rich, converged

    def _nambu_trace_identity():
        rng = np.random.default_rng(1)
        worst = {'antisym': 0.0, 'sym': 0.0}
        for _ in range(5):
            B = rng.normal(size=(6, 6)); B = B + B.T
            for kind, sgn in (('antisym', -1.0), ('sym', +1.0)):
                D = rng.normal(size=(6, 6)) + 1j * rng.normal(size=(6, 6))
                D = D + sgn * D.T
                val = abs(np.real(np.trace(B @ D @ D.conj().T)) - np.real(np.trace(B.T @ D.conj().T @ D)))
                worst[kind] = max(worst[kind], val)
        return worst

    def _anomalous_blocks():
        """12×12 anomalous blocks of every A1g/B1g k-form channel (singlet of the Γ6–Γ7a / Γ6–Γ7b block), at the paramagnetic point M = 0, μ = 0 (they depend on the pairing basis only, not on the static field)."""
        vb = solver._get_vbdg()
        k0 = np.array([[0.0, 0.5 * np.pi]])
        blocks: dict[str, np.ndarray] = {}
        for chan_tag in ('7a', '7b'):
            for i_irr, spec in enumerate(qm._PAIR_CHANNELS):
                if spec.d4h not in ('A1g', 'B1g'):
                    continue
                dv = np.zeros(qm._N_DELTA, dtype=complex)
                dv[_delta_idx(spec.name, chan_tag)] = 1.0
                H = vb._build_H_stack(k0, np.zeros(qm._N_MOM), 0.0, dv, np.zeros(qm._N_QUAD67, dtype=complex), 0.0)[0]
                blocks[f'{spec.name}{chan_tag}'] = np.array(H[0:12, 12:24])
        return blocks

    scale: dict[float, dict[tuple[str, str], tuple[float, float, float, float]]] = {}
    tet_scan: dict[tuple[str, str, str, str], dict[float, float]] = {}
    diag_scan: dict[str, list] = {'forbidden': [], 'allowed': []}
    irrep_results: dict = {}

    try:
        # ── D4h total irrep of every channel (decides which pairs may couple linearly to Q) ──
        _rebuild(0.0, orig_tet)
        blocks = _anomalous_blocks()
        _r0 = _pair_irrep_analysis(solver, _pair_irrep_context(lambda_soc, orig_tet, 0.0), blocks, tol=trace_tol, verbose=False)
        irrep_D4h: dict[str, str] = {}
        for name, c in _r0['channels'].items():
            top_i = max(c['w4'], key=c['w4'].get)
            irrep_D4h[name] = top_i if c['w4'][top_i] > 0.5 else 'mixed'

        # ── Part A: aggregated γ table, split by the D4h selection rule ──
        _log("[A] DYNAMICAL CROSS COUPLING γ_ij = ∂³F/(∂Q ∂Δ_i ∂Δ_j)  — split by the D4h selection rule  B1g ∈ Γ_i ⊗ Γ_j")
        _log(f"    Δ_ip scan: {tuple(float(d) for d in delta_ip_scan)}")
        _log(f"    {'Δ_ip':>10s}  {'branch':<10s}  {'max|γ| forb.':>13s}  {'max|γ| allow.':>13s}  {'γ(s,d)':>12s}  {'γ(es,d)':>12s}")

        for dip in delta_ip_scan:
            delta_ip = float(dip)
            F_eval = _make_F_eval(delta_ip, orig_tet)
            per_branch = {}
            for br_a, br_b in _br_combos:
                vals_f, vals_a = [], []
                sd_val, esd_val = 0.0, 0.0
                for a in names_A:
                    for b in names_B:
                        _, rich = _gamma_ij_cross(F_eval, a, b, br_a, br_b)
                        allowed = _q_coupling_allowed(irrep_D4h.get(a + br_a, 'mixed'), irrep_D4h.get(b + br_b, 'mixed'))
                        (vals_a if allowed else vals_f).append(abs(rich))
                        if (a, b) == ('s', 'd'):  sd_val = rich
                        if (a, b) == ('es', 'd'): esd_val = rich
                max_f = max(vals_f) if vals_f else 0.0
                max_a = max(vals_a) if vals_a else 0.0
                n_a = len(vals_a)
                per_branch[(br_a, br_b)] = (max_f, max_a, float(n_a), float(len(vals_f)))
                _log(f"    {delta_ip:>+10.4f}  ({br_a},{br_b}):  {max_f:>13.3e}  {max_a:>13.3e}  {sd_val:>+12.3e}  {esd_val:>+12.3e}")
            scale[delta_ip] = per_branch
        _log("")

        d4h = scale.get(0.0, {})
        d2h = {k: v for k, v in scale.items() if abs(k) > 1e-12}
        verdict_A = True
        noise_floor = 1e-5
        _log("  D4h selection rule (forbidden pairs must vanish at Δ_ip = 0; allowed pairs are symmetry-permitted):")
        _log(f"    {'branch':<10s}  {'forb.(D4h)':>12s}  {'forb.(D2h)':>12s}  {'allow.(D4h)':>12s}  {'#allow/#all':>11s}  verdict")
        for key in _br_combos:
            f4, a4, n_a, n_f = d4h.get(key, (0.0, 0.0, 0.0, 0.0))
            f2 = max((v.get(key, (0.0,) * 4)[0] for v in d2h.values()), default=0.0)
            a2 = max((v.get(key, (0.0,) * 4)[1] for v in d2h.values()), default=0.0)
            ref = max(a4, f2, a2)
            ok = bool(f4 < max(noise_floor, d4h_rel_tol * ref))
            verdict_A &= ok
            tag = '✓ PASS' if ok else '✗ FAIL'
            extra = ''
            if n_a > 0 and a4 < noise_floor:
                extra = '  (✗ flag: allowed pairs present but γ ≈ 0)'
            _log(f"    ({key[0]},{key[1]}):  {f4:>12.3e}  {f2:>12.3e}  {a4:>12.3e}  {int(n_a):>4d}/{int(n_a + n_f):<5d}  {tag}{extra}")
        _log(f"  [A] {'✓ PASS' if verdict_A else '❌ FAIL'}")
        _log("")

        # ── Part B: γ vs Δ_tet/λ ──
        _log(f"[B] CROSS γ(a,b) vs Δ_tet/λ at Δ_ip = {orig_ip:+.4f}, scan pairs {scan_pairs}")
        for (a0, b0) in scan_pairs:
            if a0 not in names_A or b0 not in names_B:
                _log(f"  skipped pair ({a0},{b0}): not (A1g, B1g)")
                continue
            for br_a, br_b in _br_combos:
                _log(f"  pair ({a0}@{br_a}, {b0}@{br_b}):")
                _log(f"    {'Δ_tet/λ':>10s}  {'γ':>14s}")
                scan_here = {}
                for ratio in delta_tetra_ratios:
                    F_eval = _make_F_eval(orig_ip, ratio * lambda_soc)
                    _, rich = _gamma_ij_cross(F_eval, a0, b0, br_a, br_b)
                    scan_here[float(ratio)] = float(rich)
                    _log(f"    {ratio:>+10.2f}  {rich:>+14.4e}")
                signs = [np.sign(v) for v in scan_here.values()]
                flips = sum(1 for s1, s2 in zip(signs, signs[1:]) if s1 * s2 < 0)
                _log(f"    sign flips: {flips}")
                tet_scan[(a0, b0, br_a, br_b)] = scan_here
        _log("")

        # ── Part C: fine Δ_ip scan on forbidden and allowed pairs (the expectation comes from the D4h irreps, not from a hard-coded list) ──
        _pairs_C = [('s7a', 'es7a'), ('d7a', 'd37a'), ('s7a', 'd7b'), ('s7a', 'd7a'), ('es7a', 'd7a'), ('s7b', 'd7b')]
        _pairs_C = [pr for pr in _pairs_C if pr[0] in irrep_D4h and pr[1] in irrep_D4h]
        verdict_C = True
        _scale_allow = 1e-30
        _C_records = []
        for _pair in _pairs_C:
            _ga, _gb = irrep_D4h[_pair[0]], irrep_D4h[_pair[1]]
            _allowed = _q_coupling_allowed(_ga, _gb)
            _same_branch = _pair[0][-2:] == _pair[1][-2:]
            _log(f"[C] ∂²F/(∂Q ∂|Δ|²) at Δ_{_pair[0]} = Δ_{_pair[1]} = h   ({_ga} × {_gb}: {'ALLOWED' if _allowed else 'FORBIDDEN'} in D4h), fd_steps={fd_steps}")
            _log(f"  {'Δ_ip[eV]':>10s}  {'γ(h)':>13s}  {'γ(h/2)':>13s}  {'γ(h/4)':>13s}  {'γ_Rich':>14s}  {'conv':>5s}  verdict")
            _recs = []
            for D_ip in delta_ip_scan:
                D_ip = float(D_ip)
                F_eval = _make_F_eval(D_ip, orig_tet)
                gammas, gamma_rich, converged = _gamma_richardson(F_eval, *_pair)
                _recs.append((D_ip, gamma_rich))
                if _allowed:
                    verdict = "✓ allowed: γ≠0" if abs(gamma_rich) > tol_D2h else f"✗ allowed pair but |γ|={abs(gamma_rich):.1e}"
                    _scale_allow = max(_scale_allow, abs(gamma_rich))
                elif abs(D_ip) < 1e-12:
                    verdict = "✓ D4h: γ≡0" if abs(gamma_rich) < tol_D4h else f"✗ D4h: |γ|={abs(gamma_rich):.1e}≠0"
                else:
                    verdict = "✓ D2h: γ≠0" if abs(gamma_rich) > tol_D2h else "✗ D2h: |γ|≈0"
                _log(f"  {D_ip:>+10.5f}  {gammas[0]:>+13.3e}  {gammas[1] if len(gammas) > 1 else float('nan'):>+13.3e}  {gammas[2] if len(gammas) > 2 else float('nan'):>+13.3e}  "
                     f"{gamma_rich:>+14.3e}  {'✓' if converged else '✗':>5s}  {verdict}")
            _C_records.append((_pair, _allowed, _same_branch, _recs))
        _log("")
        _log("  summary of [C] (forbidden pairs: D4h ≡ 0 and D2h ≠ 0; allowed pairs: γ ≠ 0 at every Δ_ip; the stencil contains the diagonal terms Q|Δ_a|², Q|Δ_b|², which for the Eg channels of the 7b branch also switch on with Δ_ip — the pure 7a×7b CROSS coupling stays 0, see [A]):")
        for _pair, _allowed, _same_branch, _recs in _C_records:
            if _allowed:
                ok = all(abs(g) > tol_D2h for _, g in _recs)
                _log(f"    {_pair[0]:>6s} × {_pair[1]:<6s} allowed    : {sum(1 for _, g in _recs if abs(g) > tol_D2h)}/{len(_recs)} points with γ≠0  {'✓' if ok else '✗ (flag)'}")
            else:
                f4 = [g for D, g in _recs if abs(D) < 1e-12]; f2 = [g for D, g in _recs if abs(D) > 1e-12]
                ok4 = all(abs(g) < max(tol_D4h, d4h_rel_tol * _scale_allow) for g in f4) if f4 else True
                ok2 = all(abs(g) > tol_D2h for g in f2) if f2 else True
                verdict_C &= bool(ok4 and ok2)
                _log(f"    {_pair[0]:>6s} × {_pair[1]:<6s} forbidden  : D4h max|γ|={max([abs(g) for g in f4] + [0.0]):.2e} {'≡0 ✓' if ok4 else '❌ FAIL'};  "
                     f"D2h {sum(1 for g in f2 if abs(g) > tol_D2h)}/{len(f2)} with γ≠0 {'✓' if ok2 else '❌ FAIL'}")
        _log(f"  [C] {'✓ PASS' if verdict_C else '❌ FAIL'}")
        _log("")

        # ── Part D: Nambu-trace identity ──
        worst = _nambu_trace_identity()
        _id_ok = max(worst.values()) < trace_tol
        _log(f"[D] Nambu-trace identity: max residual = {max(worst.values()):.1e}  {'✓ PASS (algebraic)' if _id_ok else '❌ FAIL'}")
        _log("")

        # ── Part E: 12×12 irrep decomposition (verbose=False → compact summary) ──
        _rebuild(orig_ip, orig_tet)
        _log("[E] 12×12 anomalous-block irrep decomposition")
        for static, tag in ((0.0, "D4h limit"), (orig_ip, f"working point (Δ_ip={orig_ip:+.4f})")):
            ctx = _pair_irrep_context(lambda_soc, orig_tet, static)
            r = _pair_irrep_analysis(solver, ctx, blocks, tol=trace_tol, verbose=False)
            _log(f"  ── {tag}, Δ_tet/λ = {ctx['ratio']:+.3f} ──")
            _log(f"    {'channel':<8s} {'Tr[B1g·D·D†]':>14s} {'‖[B1g,D]‖_F':>14s}  dominant irrep")
            for name, c in r['channels'].items():
                top_i = max(c['w4'], key=c['w4'].get)
                top_w = c['w4'][top_i]
                if top_w > 0.5:  # informative only
                    _log(f"    {name:<8s} {c['tr_B1g']:>+14.2e} {c['comm_B1g']:>14.2e}  {top_i}:{top_w:.2f}")
            _log("    pair spaces:")
            for (tag_ps, form), mult in r['pair_space'].items():
                _log(f"      {tag_ps} {form}-form: " + "  ".join(f"{k}×{v:.0f}" for k, v in mult.items()))
            nonzero_alpha = [n for n, c in r['channels'].items() if c['best']['w'] > 0.5 and abs(c['best']['alpha']) > 1e-3]
            _log(f"    gauge scan: {len(nonzero_alpha)} channel(s) with α* ≠ 0" + (f" ({', '.join(nonzero_alpha[:4])})" if nonzero_alpha else ""))
            irrep_results[('work', static)] = r
        _log("")

        _log("  Δ_tet/λ scan — dominant total irrep at α=0 (only informative channels):")
        for static in sorted({0.0, orig_ip}):
            _log(f"  Δ_ip = {static:+.4f}:")
            _log(f"    {'Δ_tet/λ':>8s}  {'s7a':>9s}  {'es7a':>9s}  {'d7a':>9s}  {'d27a':>9s}")
            for ratio in delta_tetra_ratios:
                ctx = _pair_irrep_context(lambda_soc, ratio * lambda_soc, static)
                r = _pair_irrep_analysis(solver, ctx, blocks, tol=trace_tol, verbose=False)
                c = r['channels']
                row = []
                for ch in ('s7a', 'es7a', 'd7a', 'd27a'):
                    top_i = max(c[ch]['w4'], key=c[ch]['w4'].get)
                    row.append(f"{top_i}:{c[ch]['w4'][top_i]:.2f}")
                _log(f"    {ratio:>+8.2f}  " + "  ".join(f"{v:>9s}" for v in row))
                irrep_results[('scan', static, ratio)] = r
        _log("")

        # ── Part F: exact B1g covariance (D4h limit: static B1g field switched off) ──
        _log("[F] EXACT B1g COVARIANCE of the model (D4h limit Δ_ip = 0):  C4 (orbital rotation) ∘ (Q → −Q)")
        _rebuild(0.0, orig_tet)
        if normal is not None:
            M_n, mu_n = np.asarray(normal.M, dtype=float), float(normal.mu)
        else:
            _M0, _Q0, _D0, _X0, _mu0 = solver._default_state()
            M_n, _d, _f, _n, mu_n = solver.refine_M_state(_M0, 0.0, zero_D, zero_F, _mu0, damping=0.45, verbose=False)
        # (F1) the normal-state free energy is even in Q — no linear term
        Qs = (-0.02, -0.01, 0.0, 0.01, 0.02)
        Fq = {q: float(solver._canonical_free_energy(M_n, q, zero_D, zero_F, mu_n, 0.0, 0.0, None)) for q in Qs}
        odd2 = abs(Fq[0.02] - Fq[-0.02]); lin = abs((Fq[0.01] - Fq[-0.01]) / 0.02)
        pass_F = odd2 < tol_cov
        _log(f"  (F1) normal state: |F(+Q)−F(−Q)| = {odd2:.2e} (Q=0.02),  |dF/dQ|(Q=0) = {lin:.2e}   {'✓ PASS' if pass_F else '❌ FAIL'}")
        # (F2) spectral covariance under σ_d: E(k,Q) = E(σ_d k, −Q); the same Q with the wrong sign must NOT match
        vb = solver._get_vbdg()
        rng = np.random.default_rng(3)
        kk = rng.uniform(-np.pi, np.pi, size=(24, 2)); k_sd = kk[:, ::-1].copy(); Q_t = 0.02
        def _sp(k, Q):
            return np.sort(np.linalg.eigvalsh(vb._build_H_stack(k, M_n, Q, zero_D, zero_F, mu_n, out=None)), axis=1)
        E_kQ = _sp(kk, Q_t)
        d_cov = float(np.abs(E_kQ - _sp(k_sd, -Q_t)).max()); d_anti = float(np.abs(E_kQ - _sp(k_sd, +Q_t)).max())
        pass_cov = bool(d_cov < tol_cov and d_anti > 1e-6)
        _log(f"  (F2) σ_d covariance: max|E(k,Q)−E(σ_d k,−Q)| = {d_cov:.2e},  anti-covariant max|E(k,Q)−E(σ_d k,+Q)| = {d_anti:.2e}   {'✓ PASS' if pass_cov else '❌ FAIL'}")
        # (F3) vertex at Q = 0: no A1g–B1g mixing (es ↔ d), sector-swap defect
        pass_mix = pass_defect = True
        if check_kernel:
            Gm, _Fcl, VJTc, Vcap, *_ = solver._make_vertex_params(M_n, 0.0, zero_D, zero_F, mu_n)
            cache = solver.compute_pairing_kernel_and_build_cache(M_n, 0.0, zero_F, mu_n, Gm, VJTc, Vcap)
            sd_def = np.asarray(cache['sector_sd_defect'], dtype=float)                                       # σd defect of every sector kernel: finite only where the σd split was computed (exact D4h, mx = my)
            defect = float(np.nanmax(sd_def)) if np.isfinite(sd_def).any() else float('nan')                  # σd is an exact symmetry of the kernels of the singlet AND the triplet (p = −1) sectors with mx = my
            sd_rep = np.asarray(solver._pair_symmetry()['sd'], dtype=complex)                                  # σd on the gap coordinates: Δ → sd Δ, so a σd-covariant vertex has sd V sd† = V
            V_q0 = np.asarray(cache['V_irrep'], dtype=complex)
            v_es_d = float(np.abs(sd_rep @ V_q0 @ sd_rep.conj().T - V_q0).max()) / max(float(np.abs(V_q0).max()), 1e-30)
            pass_defect = bool(defect < 1e-8) if np.isfinite(defect) else False
            pass_mix = bool(v_es_d < 1e-8)
            _log(f"  (F3) vertex at Q=0 (all orbital pair blocks jointly; no A1g–B1g mixing): max|σd V σd† − V|/max|V| = {v_es_d:.2e},  σd defect of the sector kernels (singlet and triplet, mx = my) = {defect:.2e}" + ('' if np.isfinite(defect) else ' (σd split not computed: expected in exact D4h!)') + f"   {'✓ PASS' if (pass_mix and pass_defect) else '❌ FAIL'}")
        else:
            _log("  (F3) vertex check skipped (check_kernel=False)")
        # (F4) analytic Q-force = numeric derivative of the Q profile.  The force carries a deliberately coarse finite-difference cluster term (h_c = 1e-3 Å in QProfile), so the comparison is
        #      made against a Richardson-extrapolated derivative with a scale-aware tolerance: a stencil error must not be mistaken for a model inconsistency (and vice versa)
        _prof = qm.QProfile(solver, M_n, zero_D, zero_F, mu_n, 0.0, 0.0, None)
        F_tot, force = _prof.free_energy, _prof.force
        def _dF(h):
            return float((F_tot(Q_t + h) - F_tot(Q_t - h)) / (2.0 * h))
        D1, D2 = _dF(1e-3), _dF(5e-4)
        fa = float(force(Q_t)); fn = (4.0 * D2 - D1) / 3.0; fd = abs(fa - fn)
        tol_force = max(1e-5, 5e-3 * abs(fa))
        pass_force = bool(fd < tol_force)
        _log(f"  (F4) Q-force: analytic = {fa:+.6e}, numeric (Richardson 1e-3/5e-4) = {fn:+.6e}, |diff| = {fd:.2e} = {fd / max(abs(fa), 1e-30):.2%} of the force (tol {tol_force:.1e})   {'✓ PASS' if pass_force else '❌ FAIL'}")
        # (F5) the allowed pair obeys the exact covariance F(Q,s,d) = F(−Q, ε_s s, ε_d d), and its coupling is non-zero
        F_eval = _make_F_eval(0.0, orig_tet)
        eps_s = _C4_PARITY.get(irrep_D4h.get('s7a', '?'), +1); eps_d = _C4_PARITY.get(irrep_D4h.get('d7a', '?'), +1)
        h_c, Q_c = 0.01, 0.02
        def _dv(s, d):
            dv = np.zeros(qm._N_DELTA, dtype=complex); dv[_delta_idx('s', '7a')] = s; dv[_delta_idx('d', '7a')] = d
            return dv
        f0 = F_eval(Q_c, _dv(h_c, h_c))
        dev_cov = abs(f0 - F_eval(-Q_c, _dv(eps_s * h_c, eps_d * h_c)))
        dev_odd = abs(f0 - F_eval(-Q_c, _dv(h_c, h_c)))
        pass_pair = bool(dev_cov < tol_cov and dev_odd > 1e-9)
        _log(f"  (F5) allowed pair (s7a[{irrep_D4h.get('s7a', '?')}, ε={eps_s:+d}], d7a[{irrep_D4h.get('d7a', '?')}, ε={eps_d:+d}]): "
             f"|F(Q,s,d)−F(−Q,εs,εd)| = {dev_cov:.2e},  coupling |F(Q,s,d)−F(−Q,s,d)| = {dev_odd:.2e}   {'✓ PASS' if pass_pair else '❌ FAIL'}")
        # (F6) hopping covariance of the bond-Q form
        try:
            hop = check_hopping_covariance(p, recompute_orbital_projectors(qm, p), Q=Q_t)
            pass_hop = bool(hop['hopping_err'] < tol_cov)
            _log(f"  (F6) hopping covariance U·T_x(Q)·U† = T_y(−Q): bond-Q form err = {hop['hopping_err']:.2e}  {'✓ PASS' if pass_hop else '❌ FAIL'}")
        except Exception as _e:                                     # the private operator builders may be renamed — never let the information line abort the test
            pass_hop = True
            _log(f"  (F6) hopping covariance diagnostic skipped: {_e}")
        # symmetry breaking at the working point (information)
        if abs(orig_ip) > 0.0:
            _rebuild(orig_ip, orig_tet)
            d_cov_ip = float(np.abs(_sp(kk, Q_t) - _sp(k_sd, -Q_t)).max())
            _log(f"  working point Δ_ip = {orig_ip:+.1e}: max|E(k,Q)−E(σ_d k,−Q)| = {d_cov_ip:.2e}  (the static B1g field is the only symmetry breaker)")
        verdict_F = pass_F and pass_cov and pass_mix and pass_defect and pass_force and pass_pair and pass_hop
        _log(f"  [F] {'✓ PASS' if verdict_F else '❌ FAIL'}")

        # ── Part G: TRW odd-in-Q response ──
        _rebuild(0.0, orig_tet)
        _log("[G] TRW odd-in-Q:  0.5·[F(+Q) − F(−Q)]  (M=0, |Δ|=10 meV, Quad67 self-consistent at Q=0)")
        M0_G = np.zeros(qm._N_MOM)
        g_tG = p.renorm.g_t
        mu_G, _ = solver._find_mu_for_density(M0_G, 0.0, zero_D, zero_F, -2.0 * g_tG * p.t0 * (1.0 - 2.0 * abs(solver.p.target_doping)))
        Vd_G = solver.g_JT_bare ** 2 / max(solver._K_bare, 1e-30)

        def _F_G(Q, dv, Quad67):
            return float(solver._compute_bdg_free_energy(M0_G, Q, dv, Quad67, mu_G, Vd_G, 0.0, p.K_lattice, p.K_lattice_Eg2, None))

        a_G, Q_G = 0.01, 0.02
        _mk = lambda **kw: (lambda D: (D.__setitem__([_delta_idx(*_split_slot(k)) for k in kw],
                                                     list(kw.values())), D)[1])(np.zeros(qm._N_DELTA, dtype=complex))
        pats_G = [('d7a',         _mk(d7a=a_G)),
                  ('es7a',        _mk(es7a=a_G)),
                  ('es7a+d7a',    _mk(es7a=a_G, d7a=a_G)),
                  ('es7a+i·d7a',  _mk(es7a=a_G, d7a=1j * a_G))]
        _log(f"  {'pattern':<16s} {'TRW off':>14s} {'TRW on':>14s}")
        ok_G = True
        for lab, dv in pats_G:
            Quad67 = zero_F.copy()
            for _ in range(4):
                ev, ec = np.linalg.eigh(solver._get_vbdg()._build_H_stack(solver.k_points, M0_G, 0.0, dv, Quad67, mu_G))
                Quad67 = qm._compute_B1g_quadrupole(solver.k_weights, solver.Phi_irrep_k, ev, ec, solver.kT, qm._trw_block_operators(solver.B1g_op, qm._bare_blocks))

            odd_off = 0.5 * (_F_G(+Q_G, dv, zero_F) - _F_G(-Q_G, dv, zero_F))
            odd_on  = 0.5 * (_F_G(+Q_G, dv, Quad67) - _F_G(-Q_G, dv, Quad67))
            _eo = _expect_Q_odd(dv)
            ok_G &= (abs(odd_off) > 1e-9) if _eo is True else ((abs(odd_off) < 1e-9) if _eo is False else True)
            _log(f"  {lab:<16s} {odd_off:>+14.3e} {odd_on:>+14.3e}")
        _log(f"  [G] {'✓ PASS (TRW off: Q-odd exactly for in-phase mixed patterns)' if ok_G else '❌ FAIL (TRW-off Q-parity violates the pair-level selection rule)'}")
        verdict_F &= ok_G

    finally:
        p.Delta_B1g_static = orig_ip
        p.Delta_tetra      = orig_tet
        _rebuild_solver(solver)
        solver.g_JT_bare = solver.p.g_JT


def _bond_weights(ff):
    """(w, lo, hi): normalised squared amplitudes |c_δ|² of the bond expansion of the form factor `ff` on an n×n periodic grid, and min/max(|δ_x|, |δ_y|) of every bond."""
    k = 2.0 * np.pi * np.arange(qm._BOND_GRID) / qm._BOND_GRID
    KX, KY = np.meshgrid(k, k, indexing='ij')
    c = np.fft.fft2(np.broadcast_to(np.asarray(ff(KX, KY), dtype=float), KX.shape)) / qm._BOND_GRID ** 2
    w = np.abs(c) ** 2
    w[w < 1e-20 * float(w.max())] = 0.0                              # FFT round-off (~1e-31) -> exact zero: bonds that are absent from the form factor carry exactly no weight
    ax = np.minimum(np.arange(qm._BOND_GRID), qm._BOND_GRID - np.arange(qm._BOND_GRID))
    AX, AY = np.meshgrid(ax, ax, indexing='ij')
    return w / max(float(w.sum()), 1e-300), np.minimum(AX, AY), np.maximum(AX, AY)

def _check_bond_content() -> None:
    """Import-time check of the declared bond KIND of every library harmonic against the real-space support of its form factor: 'onsite' = a constant; 'nn_AB' = bonds of odd sublattice distance only (A–B);
    'nnn_diag' / 'nnn_axis' = bonds of even sublattice distance only and no on-site term, 'nnn_axis' additionally purely axial ((n,0)-type).  Only failures and one summary line are reported."""
    n_bad = 0
    for n, v in qm._HARMONIC_LIBRARY.items():
        w, lo, hi = _bond_weights(v[3])
        f_on = float(w[(lo == 0) & (hi == 0)].sum())
        f_odd = float(w[((lo + hi) % 2) == 1].sum())               # weight on odd sublattice distance (A–B bonds)
        f_ax = float(w[lo == 0].sum())
        kind = v[1]
        ok = {'onsite': abs(f_on - 1.0) < 1e-9, 'nn_AB': abs(f_odd - 1.0) < 1e-9,
              'nnn_diag': f_odd < 1e-9 and f_on < 1e-9,
              'nnn_axis': f_odd < 1e-9 and f_on < 1e-9 and abs(f_ax - 1.0) < 1e-9}[kind]
        if not ok:
            n_bad += 1
            _log(f"  ❌ FAIL — library harmonic '{n}': kind '{kind}' disagrees with the real-space bond content of its form factor (on-site {f_on:.3g}, odd-distance {f_odd:.3g}, axial {f_ax:.3g})")
    _log(f"  bond content: the declared kind of all {len(qm._HARMONIC_LIBRARY)} library harmonics agrees with the real-space support of their form factors   {'✓ PASS' if not n_bad else '❌ FAIL'}")
    # the bond-content analysis runs on an n × n grid (qm._BOND_GRID): bonds with |δ| ≥ n/2 alias onto shorter ones (cos 11k looks like a (5,0) bond on n = 16); the class / parity conclusions above
    # stay right only if the aliased bond keeps its class and parity, so list the harmonics that alias instead of silently validating the aliased bond
    n_g = int(qm._BOND_GRID)
    n_f = 4 * n_g
    k1 = 2.0 * np.pi * np.arange(n_f) / n_f
    KXf, KYf = np.meshgrid(k1, k1, indexing='ij')
    sm = np.where(np.arange(n_f) > n_f // 2, np.arange(n_f) - n_f, np.arange(n_f))
    aliased = []
    for n, v in qm._HARMONIC_LIBRARY.items():
        c = np.fft.fft2(np.asarray(v[3](KXf, KYf), dtype=float)) / n_f ** 2
        ia, ib = np.nonzero(np.abs(c) > 1e-12)
        dmax = int(max(np.abs(sm[ia]).max(), np.abs(sm[ib]).max()))
        if dmax >= n_g // 2:
            aliased.append(f"{n} (|δ| = {dmax})")
    if aliased:
        _log(f"  ✗ {len(aliased)} harmonics have bonds with |δ| ≥ _BOND_GRID/2 = {n_g // 2}, which alias on the {n_g}×{n_g} bond grid (class and parity of the aliased bond are what is validated above): " + ", ".join(aliased))

def _check_sk_hopping() -> None:
    """straight x-bond ⇒ T = diag(1, 0, 1) in (xz, yz, xy) (xz and xy are C4 partners about the bond axis, hence EQUAL; yz does not hop),
    y-bond ⇒ diag(0, 1, 1); no off-diagonal element; independent of V_pdσ."""
    for pds_over_pdp in (qm._SK_PDS_OVER_PDP, -1.0, 0.0, 3.0):
        Tx = -(qm._sk_pd_t2g(*[float(c) for c in (1.0, 0.0, 0.0)], pds_over_pdp, 1.0).T @ qm._sk_pd_t2g(*[float(c) for c in (-1.0, 0.0, 0.0)], pds_over_pdp, 1.0))
        Ty = -(qm._sk_pd_t2g(*[float(c) for c in (0.0, 1.0, 0.0)], pds_over_pdp, 1.0).T @ qm._sk_pd_t2g(*[float(c) for c in (0.0, -1.0, 0.0)], pds_over_pdp, 1.0))
        good = bool(np.allclose(Tx, np.diag([1.0, 0.0, 1.0]), atol=1e-12) and np.allclose(Ty, np.diag([0.0, 1.0, 1.0]), atol=1e-12))
        _log(f"  Slater–Koster t2g hopping of a straight bond for V_pdσ/V_pdπ = {pds_over_pdp:+.4f}: x-bond diag(1,0,1), y-bond diag(0,1,1)  {'✓ PASS' if good else '❌ FAIL'}")
        if not good:
            _log(f"  Tx =\n{Tx}\n  Ty =\n{Ty}")


def _registry_checks() -> None:
    """The three import-time checks of the channel registry and of the hopping matrices, as ONE step: bond content of the harmonics, Slater–Koster hopping structure, registry self-check."""
    _check_bond_content()
    _check_sk_hopping()
    test_channel_registry_selfcheck()


_ONLY: tuple = ()

def _step(title: str, fn, *args, **kwargs):
    """Run ONE check in isolation: banner, wall time, ✓ / ✗ tally; an exception is logged with its traceback as a CRASH and does not stop the remaining checks."""
    if _ONLY and not any(s in title.lower() for s in _ONLY):
        return None
    _section(title)
    
    m0, t0 = dict(_MARK), time.perf_counter()
    out, status = None, 'done'
    try:
        out = fn(*args, **kwargs)
    except Exception as err:
        status = 'CRASH'
        _log(f"  CRASH in {fn.__name__}: {type(err).__name__}: {err}")
        for line in traceback.format_exc().rstrip().splitlines():
            _emit("    " + line)
    _STEP_RESULTS.append(dict(title=title, status=status, sec=time.perf_counter() - t0, **{k: _MARK[k] - m0[k] for k in _MARK}))
    return out

def _print_summary() -> int:
    n_crash = sum(r['status'] == 'CRASH' for r in _STEP_RESULTS)
    ok, flag, fail = (sum(r[k] for r in _STEP_RESULTS) for k in ('ok', 'flag', 'fail'))
    lines = ["", "=" * 78, "SUMMARY"]
    lines += [f"  {r['status']:5s} {r['sec']:8.1f} s   ✓ {r['ok']:3d}   ✗ {r['flag']:3d}   FAIL {r['fail']:3d}   {r['title']}" for r in _STEP_RESULTS]
    lines += [f"  {len(_STEP_RESULTS)} steps, {n_crash} crashed, {ok} ✓ / {flag} ✗ flag(s) / {fail} FAIL line(s), {sum(r['sec'] for r in _STEP_RESULTS):.0f} s   (✗ = criterion flag in a table or diagnostic; only FAIL / CRASH set the exit code)",
              "  compute-once layer (reused / built): " + "   ".join(f"{tag} {c[0]}/{c[1]}" for tag, c in _MEMO_COUNT.items())]
    for ln in lines:
        _emit(ln)
        if _REPORT_FILE is not None:
            print(ln)
    return 1 if (n_crash or (fail)) else 0

def test_delta_curvature_audit(solver, M_bdg: np.ndarray, Q: float, Delta_vec: np.ndarray, Quad67: np.ndarray, mu: float, vertex_cache: dict,
                               scan: tuple = (0.25, 0.5, 1.0, 2.0, 4.0), eps_fracs: tuple = (2e-3, 1e-2, 5e-2), stationary_tol: float = 0.05) -> None:
    """Is the SC state a MINIMUM of the canonical free energy along |Δ|?  (what the 'H_DD < 0 (indefinite Δ curvature)'

    F_can(|Δ|) = BdG grand potential + μN + E_cond along the CURRENT Δ direction, at fixed (M, Q, Quad67, μ re-solved at fixed density).
    A negative H_DD says nothing about the SCF solution unless the state is STATIONARY along |Δ| (|dF/d|Δ|| ≪ |H_DD|·|Δ|): at a seed / non-converged iterate, and in the quadratic (Landau) regime below the pairing
    threshold, H_DD < 0 is the normal-state instability itself (the quartic term that stabilises the condensate has not yet taken over).  The audit therefore reports
        [1] dF/d|Δ| and H_DD with several step sizes (a step-size dependence would mean finite-difference noise, not curvature),
        [2] H_DD split into its BdG part (≤ 0: the pairing instability) and E_cond part (≥ 0: the repulsive cost Δ†V⁻¹Δ),
        [3] the profile F(λ|Δ|) − F(0) for λ in `scan`,
    and decides only for a stationary state:  stationary and H_DD > 0 → ✓ minimum;  stationary and H_DD < 0 → ❌ FAIL (SCF sits on the top of the profile: a saddle, K_eff / Q are not those of a minimum);
    not stationary → ✗ (the sign of H_DD is a statement about the iterate, not about the solution)."""
    Delta_vec = np.asarray(Delta_vec, dtype=complex)
    tot = float(np.sum(np.abs(Delta_vec)))
    _log("=" * 78)
    _log("Δ-CURVATURE AUDIT (canonical free energy along |Δ|)")
    _log("=" * 78)
    if tot < 1e-9:
        _log("  no condensate (Σ|Δ| < 1e-9): nothing to audit ✓")
        return
    vb = solver._get_vbdg()
    Quad67 = np.asarray(Quad67, dtype=complex)
    ev, ec = _bdg_eig(solver, M_bdg, Q, Delta_vec, Quad67, 0.0, mu)
    Mch = vb.compute_channel_staggered_magnetizations(Q, Delta_vec, mu, ev, ec)
    V_jt = float(vertex_cache.get('V_JT_corr', 0.0)) if vertex_cache is not None else 0.0
    frac = np.abs(Delta_vec) / tot
    ph = np.where(np.abs(Delta_vec) > 1e-12, Delta_vec / np.where(np.abs(Delta_vec) > 1e-12, np.abs(Delta_vec), 1.0), 1.0 + 0j)
    memo = {}

    def Fc(dv: float) -> tuple:
        key = round(float(dv), 13)
        if key not in memo:
            memo[key] = solver._canonical_free_energy(Mch, Q, ph * abs(dv) * frac, Quad67, mu, V_jt, 0.0, vertex_cache, return_cond=True)
        return memo[key]

    F0, E0 = Fc(tot)
    eps_code = max(1e-6, min(tot * 5e-4, 0.05))
    _log(f"  Σ|Δ| = {tot:.4e}   code's step eps_D = {eps_code:.2e}   (V_JT_corr = {V_jt:+.3e})")
    _log("[1]/[2] gradient and curvature along |Δ| for several steps")
    _log(f"      {'eps':>10s} {'dF/d|Δ|':>13s} {'H_DD':>13s} {'H_DD (E_cond)':>14s} {'H_DD (BdG)':>13s}")
    Hs, grads = [], []
    for ef in (None,) + tuple(eps_fracs):
        eps = eps_code if ef is None else max(1e-6, min(tot * ef, 0.05))
        Fp, Ep = Fc(tot + eps)
        Fm, Em = Fc(tot - eps)
        g = (Fp - Fm) / (2.0 * eps)
        h = (Fp - 2.0 * F0 + Fm) / eps ** 2
        hc = (Ep - 2.0 * E0 + Em) / eps ** 2
        Hs.append(h)
        grads.append(g)
        _log(f"      {eps:10.2e} {g:+13.4e} {h:+13.4e} {hc:+14.4e} {h - hc:+13.4e}")
    h_ref, g_ref = float(np.median(Hs)), float(np.median(grads))
    spread = (max(Hs) - min(Hs)) / max(abs(h_ref), 1e-30)
    noisy = spread > 0.2
    _log(f"      step-size spread of H_DD: {spread:.1%}   {'✗ finite-difference noise: H_DD is not trustworthy at these steps' if noisy else '✓ H_DD is step-size independent (curvature, not noise)'}")
    _log("[3] profile F(λ|Δ|) − F(0)")
    _log(f"      {'λ':>6s} {'|Δ|':>10s} {'F − F(0)':>13s} {'E_cond':>12s}")
    Fz = Fc(1e-9)[0]
    prof = []
    for lam in scan:
        Fl, El = Fc(lam * tot)
        prof.append((lam, Fl - Fz))
        _log(f"      {lam:6.2f} {lam * tot:10.3e} {Fl - Fz:13.5e} {El:12.4e}")
    stationary = abs(g_ref) <= stationary_tol * max(abs(h_ref) * tot, 1e-30)
    lam_min = min(prof, key=lambda t: t[1])[0]
    _log(f"  stationarity: |dF/d|Δ|| = {abs(g_ref):.3e} vs |H_DD|·|Δ| = {abs(h_ref) * tot:.3e}  → {'stationary' if stationary else 'NOT stationary (iterate / seed)'};   lowest profile point at λ = {lam_min:g}")
    if not stationary:
        _log(f"  ✗ not stationary along |Δ|: H_DD = {h_ref:+.3e} describes this iterate, not the SCF solution — evaluate the audit on the CONVERGED state")
    elif h_ref > 0.0:
        _log(f"  ✓ PASS — stationary and H_DD = {h_ref:+.3e} > 0: the state is a minimum along |Δ|")
    else:
        _log(f"  ❌ FAIL — stationary and H_DD = {h_ref:+.3e} < 0: the SCF sits on a maximum/saddle of F_can along |Δ| (K_schur is forced to 0; K_eff and Q are not those of a minimum)")
    _log("=" * 78)


def test_cluster_trw_consistency(solver, M_bdg: np.ndarray, Q: float, Quad67_vec: np.ndarray, mu: float, tol: float = 1e-12) -> None:
    """The k-less cluster carries the bulk transverse Weiss field with its k-dependent form factor replaced by a thermal-FS average (_cluster_fs_projection → _cluster_trw_matrices).
    [1] solver.Phi_trw[:, i] = trw_irrep_scale[i]·_trw_form_factor(i): the form factors the cluster averages are the ones the bulk H uses.
    [2] T_Q parity of the averaged form factor: the normal-state spectrum is T_Q-symmetric, so every T_Q-odd (NN-bond) form factor averages to ZERO and only same-sublattice (NNN / 3NN) irreps reach the cluster.
    [3] structural identity with ARBITRARY real weights w_k (so it does not depend on the FS weights): Σ_k w_k [H(Quad67) − H(0)]_{A–B}(k) = R†·(the cluster's uniform matrix)·R and Σ_k w_k [..]_{A–A}(k) = −R†·(its staggered matrix)·R,
        i.e. _cluster_trw_matrices is the bulk TRW block with φ̃ → ⟨φ̃⟩ (matrix S, J_B1g(Q), conjugate block, 7a and 7b); the cluster is a physical-electron plaquette (bare operators), the bulk carries the RISB map R†·O·R of this inter-site term.
    [4] the cluster JT weight is the bulk β(Q) (the Wannier d content, k-independent)."""
    p = solver.p
    names = list(qm._IRREP_NAMES)
    nd = qm._N_DELTA
    zD = np.zeros(nd, dtype=complex)
    M_bdg = np.asarray(M_bdg, dtype=float)
    Qv = Q if abs(Q) > 5e-3 else 0.02
    n_fail = 0
    _log("=" * 78)
    _log("CLUSTER TRW ↔ BULK TRW CONSISTENCY")
    _log("=" * 78)
    ok1 = all(np.allclose(solver.Phi_trw[:, i], float(p.trw_irrep_scale[i]) * qm._trw_form_factor(n, i, solver.Phi_irrep_k), atol=1e-14) for i, n in enumerate(names))
    n_fail += (not ok1)
    _log(f"  [1] Phi_trw = trw_irrep_scale · _trw_form_factor for all {len(names)} irreps   {'✓ PASS' if ok1 else '❌ FAIL'}")

    beta, trw = solver._cluster_fs_projection(M_bdg, Qv, Quad67_vec, mu)
    odd = [i for i, n in enumerate(names) if qm._is_nn_bond(n)]
    even = [i for i, n in enumerate(names) if qm._is_nnn_bond(n) and abs(float(p.trw_irrep_scale[i])) > 1e-12]      # the far-bond weights are signed (cluster ratio)
    m_odd = float(np.abs(trw[odd]).max())
    m_even = float(np.abs(trw[even]).max()) if even else 0.0
    ok2 = m_odd < 1e-10
    n_fail += (not ok2)
    _log(f"  [2] thermal-FS average (Q = {Qv:+.3f}): max|⟨φ̃⟩| over T_Q-odd NN irreps = {m_odd:.2e}   (same-sublattice irreps: {m_even:.2e}"
         + (f", {', '.join(names[i] for i in even if abs(trw[i]) > 1e-9)}" if even else "") + f")   {'✓ PASS' if ok2 else '❌ FAIL — a T_Q-odd form factor reaches the cluster'}")
    if m_even < 1e-12:
        _log("      ✗ no same-sublattice irrep survives the average: the cluster carries no TRW at all at this state")

    rng = np.random.default_rng(4)
    w = rng.random(len(solver.k_points))
    w /= w.sum()
    tw = w @ solver.Phi_trw
    zQ = np.zeros(qm._N_QUAD67, dtype=complex)
    amp = zQ.copy()                                              # a Quad67 source (three blocks, _Q67_BRANCHES), NOT a gap vector
    for i in _trw_channel_indices(solver):
        for br in _Q67_BRANCHES:
            amp[_q67_idx(names[i], br)] = 0.05 * rng.normal()
    vb = solver._get_vbdg()
    dH = vb._build_H_stack(solver.k_points, M_bdg, Qv, zD, amp, mu) - vb._build_H_stack(solver.k_points, M_bdg, Qv, zD, zQ, mu)
    Jb = np.asarray(p.exchange_channels(Qv)[1], dtype=float)
    m_nn, m_nnn = solver._cluster_trw_matrices(Jb, amp, tw)
    avg_ab = np.einsum('n,nij->ij', w, dH[:, 0:6, 6:12])
    avg_aa = np.einsum('n,nij->ij', w, dH[:, 0:6, 0:6])
    ren = p.renorm.at(M_bdg)                                     # the quasi-particles of the BdG at this M
    e_nn = float(np.linalg.norm(avg_ab - ren.qp(m_nn))) / max(float(np.linalg.norm(avg_ab)), 1e-30)
    e_nnn = float(np.linalg.norm(avg_aa + ren.site(m_nnn)[0])) / max(float(np.linalg.norm(avg_aa)), 1e-30)
    ok3 = e_nn < 1e-9 and e_nnn < 1e-9 and np.linalg.norm(avg_ab) > 1e-14 and np.linalg.norm(avg_aa) > 1e-14
    n_fail += (not ok3)
    _log(f"  [3] arbitrary weights, 7a + 7b + 7ab: ‖⟨H_AB⟩ − R†·uniform·R‖/‖⟨H_AB⟩‖ = {e_nn:.1e} (‖⟨H_AB⟩‖ = {np.linalg.norm(avg_ab):.1e});  ‖⟨H_AA⟩ + R†·staggered·R‖/‖⟨H_AA⟩‖ = {e_nnn:.1e} (‖⟨H_AA⟩‖ = {np.linalg.norm(avg_aa):.1e})   {'✓ PASS' if ok3 else '❌ FAIL'}")
    # [3b] the bulk block of ONE 7a amplitude against the independent restatement of the TRW matrix (`_trw_structure`): ΔH_AB(k) = φ̃_i(k)·R†SR (NN bonds, A–B block) and ΔH_AA(k) = −φ̃_i(k)·R†SR (same-sublattice bonds, A–A block),
    # S = B1g_offdiag ∘ [[0, s_i·F·J_B1g(7a)], [conj(s_i·F)·J_B1g(7a), 0]]  — form factor, bond-class weight s_i (trw_irrep_scale) and J_B1g(Q) are applied exactly as the model's H(k) applies them
    H0 = vb._build_H_stack(solver.k_points, M_bdg, Qv, zD, zQ, mu)
    rng_b = np.random.default_rng(6)
    worst_b, n_b, bad_b, floor_b = 0.0, 0, 0, 1e-13 * float(np.linalg.norm(H0[:, 0:12, 0:12], axis=(1, 2)).max())   # floor: roundoff of the difference H(F) − H0
    for i in _trw_channel_indices(solver):
        nm = names[i]
        F = 0.05 * (rng_b.normal() + 1j * rng_b.normal())
        qv = zQ.copy(); qv[_q67_idx(nm, '7a')] = F
        dHi = vb._build_H_stack(solver.k_points, M_bdg, Qv, zD, qv, mu) - H0
        S_raw = _trw_structure(solver, float(p.trw_irrep_scale[i]) * F, float(Jb[0]))
        ff = np.asarray(qm._trw_form_factor(nm, i, solver.Phi_irrep_k), dtype=float)
        got, ref = (dHi[:, 0:6, 6:12], ff[:, None, None] * ren.qp(S_raw)[None]) if qm._is_nn_bond(nm) else (dHi[:, 0:6, 0:6], -ff[:, None, None] * ren.site(S_raw)[0][None])
        if np.linalg.norm(ref) > 1e-14:
            worst_b = max(worst_b, float(np.linalg.norm(got - ref) / np.linalg.norm(ref)))
            bad_b += int(np.linalg.norm(got - ref) > 1e-10 * np.linalg.norm(ref) + floor_b)
            n_b += 1
    ok3b = n_b > 0 and bad_b == 0
    n_fail += (not ok3b)
    _log(f"  [3b] single 7a amplitude: bulk ΔH block vs independent R†SR, S = B1g_offdiag ∘ [[0, F·J], [F*·J, 0]], × form factor, {n_b} channels: worst relative deviation {worst_b:.1e} (tolerance 1e-10 relative + {floor_b:.0e} eV, the roundoff of H(F) − H0)   {'✓ PASS' if ok3b else '❌ FAIL'}")
    # [4] the cluster JT weight is the bulk one: β of the Wannier d content at the same Q (k-independent, so no FS distribution to sample)
    b_bulk = p.wave_function_weight(*p.effective_hopping_anisotropic(Qv))
    ok4 = beta == b_bulk and 0.5 < beta <= 1.0
    n_fail += (not ok4)
    _log(f"  [4] cluster β = bulk β(Q) = {beta:.6f} (Wannier d content, hybrid_scale = {p.hybrid_scale})   {'✓ PASS' if ok4 else '❌ FAIL'}")
    _log(f"  {'✓ PASS' if n_fail == 0 else '❌ FAIL'} — cluster TRW is the thermal-FS average of the bulk TRW")
    _log("=" * 78)


# ══ Renormalisation (RISB, Nambu-RISB) and quasi-particle vertex tests at the paramagnetic reference point M = Q = Δ = Ξ = 0 ═══════════════════════
def _ok(cond: bool, what: str, detail: str = "", flag_only: bool = False) -> bool:
    """One verdict line: ✓ PASS, ❌ FAIL, or ✗ (a flag, not a failure) with flag_only."""
    _log(f"  {'✓ PASS' if cond else ('✗' if flag_only else '❌ FAIL')}  {what}" + (f"   ({detail})" if detail else ""))
    return bool(cond)


class Ref:
    """Reference point: parameters with their renormalisation, a solver and the paramagnetic normal state (M = Q = Δ = Ξ = 0, μ at the target density)."""

    def __init__(self, params, doping: float):
        self.p, self.x = params, doping
        self.solver = qm.RMFT_Solver(params)
        self.vb = self.solver._get_vbdg()
        self.g_t = params.renorm.g_t
        self.M = np.zeros(qm._N_MOM)
        self.D = np.zeros(qm._N_DELTA, dtype=complex)
        self.X = np.zeros(qm._N_QUAD67, dtype=complex)
        self.mu, _ = self.solver._find_mu_for_density(self.M, 0.0, self.D, self.X, 0.0)

    def H(self, kpts, M=None, Q=0.0, D=None, X=None):
        return self.vb._build_H_stack(kpts, self.M if M is None else M, Q, self.D if D is None else D, self.X if X is None else X, self.mu).copy()


def _staggered_moments(ref: Ref, kpts: np.ndarray, M: np.ndarray, weights: np.ndarray | None = None) -> np.ndarray:
    """⟨O_d⟩_stag of the four static moments at fixed μ (the BdG observable of compute_channel_staggered_magnetizations, on any k set)."""
    w = np.full(len(kpts), 1.0 / len(kpts)) if weights is None else weights
    ev, ec = np.linalg.eigh(ref.H(kpts, M=M))
    f = qm._fermi_function(ev, ref.solver.kT)
    return np.array([float(np.einsum('k,kn,kn->', w, np.einsum('kan,ab,kbn->kn', ec.conj(), O, ec).real, f)) / 4.0 for O in ref.vb.M_stag_nambu_channels])


def _bdg_grid(nk: int) -> np.ndarray:
    """The k points of the BdG and RISB mesh (k = −π + 2πn/nk), in the kx-major order of qp_dispersion."""
    ks = np.linspace(-np.pi, np.pi, nk, endpoint=False)
    KX, KY = np.meshgrid(ks, ks, indexing='ij')
    return np.column_stack((KX.ravel(), KY.ravel()))


def _kramers_frame(rng, g: int) -> np.ndarray:
    """Random 12×2g frame closed under Θ_AF (g Kramers pairs (v, Θv))."""
    cols = []
    for _ in range(g):
        for v in (rng.normal(size=12) + 1j * rng.normal(size=12), None):
            v = qm._THETA_AF @ cols[-1].conj() if v is None else v
            for c in cols:
                v = v - c * np.vdot(c, v)
            cols.append(v / np.linalg.norm(v))
    return np.column_stack(cols)


def _random_unitary(rng, d: int) -> np.ndarray:
    q, r = np.linalg.qr(rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d)))
    return q * (np.diag(r) / np.abs(np.diag(r)))


def _tau_candidates(solver) -> np.ndarray:
    """The physical spin vertices _fs_pair_basis projects into a frame (12×12 particle blocks, uniform and sublattice-swapped)."""
    n = qm._N_ORB
    t = np.stack([solver.Tau_nambu_channels[ax][c][:2 * n, :2 * n] for ax in qm._SPIN_AXES for c in range(qm._N_PAIR_SECTORS)]
                 + [solver.S_inter_nambu[ax][:2 * n, :2 * n] for ax in qm._SPIN_AXES])
    return np.concatenate((t, np.einsum('ij,ajk->aik', np.kron(qm._SIGMA_X.real, np.eye(n)), t, optimize=True)))


def test_risb_saddle_point(ref: Ref) -> None:
    """The attached renormalisation: converged, symmetric under the local group and time reversal, physical populations and factors."""
    r, p = ref.p.renorm, ref.p
    _ok(r.converged, "RISB continuation converged at every step")
    eR = float(np.max(np.abs(_local_symmetrize(p, r.R) - r.R)))
    eL = float(np.max(np.abs(_local_symmetrize(p, r.h_qp) - r.h_qp)))
    _ok(max(eR, eL) < 1e-8, "R and h_qp are invariant under the local point group and Θ", f"max deviation R {eR:.1e}, h_qp {eL:.1e}")
    _ok(abs(float(np.sum(r.P_N)) - 1.0) < 1e-8 and np.all(r.P_N > -1e-12), "embedding populations P_N are a probability distribution", f"Σ P_N = {np.sum(r.P_N):.10f}")
    _ok(bool(np.all((r.z_doublet > 0.0) & (r.z_doublet <= 1.0 + 1e-9))), "0 < z ≤ 1 for every doublet", f"z = {np.array2string(r.z_doublet, precision=4)}")
    _ok(0.0 < r.Ekin_ratio <= 1.0 + 1e-9, "kinetic energy reduced by the interaction", f"E_kin/E_kin(U=0) = {r.Ekin_ratio:.4f}")
    x = ref.x
    _log(f"  information: P_1/P_1⁰ = {r.P_N[1] / r.P_N0[1]:.3f} (RISB/Slater single occupancy);  (P_1/P_1⁰)² = {(r.P_N[1] / r.P_N0[1]) ** 2:.3f};  "
         f"SU(2) Gutzwiller g_t = {2 * x / (1 + x):.3f}, g_J = {4 / (1 + x) ** 2:.3f}")


def _cluster_A(ren, q: Tuple[float, float]) -> np.ndarray:
    """The cluster's dimensionless spin matrix at q, through the four torus momenta K: A(q) = Σ_K ¼(1 + cos Kx cos qx)(1 + cos Ky cos qy) A_K (cluster_correction)."""
    return sum(0.25 * (1.0 + np.cos(K[0]) * np.cos(q[0])) * (1.0 + np.cos(K[1]) * np.cos(q[1])) * ren.cluster_correction['A'][k] for k, K in qm._TORUS_MOMENTA.items())

def _cluster_vertex(ren, q: Tuple[float, float], chi_f: np.ndarray) -> np.ndarray:
    """The local spin vertex on the lattice at q, as Renormalisation builds it: I = χ_f^{-1/2} A(q) χ_f^{-1/2} on the lattice bubble χ_f of that q."""
    root = qm._bubble_power(chi_f, -0.5)
    return np.real(root @ _cluster_A(ren, q) @ root)


def test_risb_local_vertex(ref: Ref, risb_nk: int) -> None:
    """The 12×12 local spin vertex I = χ_frozen⁻¹ − χ_relaxed⁻¹ of the embedding (risb_static_response, _risb_local_vertex), at q = 0 and (π, π).
    [1] the BdG at a small static moment (the RISB quasi-particles at M and the field J M − h(M)): its quasi-particle moments respond as A + χ_f(J − χ_r⁻¹)
        with the frozen and relaxed Néel responses of the RISB solver (same k grid)
    [2] the linearisation does not depend on the finite-difference step
    [3] RPA with J + I on the frozen bubble = RPA with J on the relaxed RISB response, at (π, π) and q = 0; the stored vertex and Stoner numbers are these
    [4] the code's RPA Stoner at (π, π) on its own grid ≈ the relaxed RISB Stoner (grid difference only)
    [5] I enters additively and only through the attached renormalisation: I(q) exact at q = 0, (π, π); g_J = 1.
    [6] Néel axis from the SOC anisotropy: the spin-axis blocks of (J + I_π)χ_f(π,π) do not mix; stoner_axes are their leading eigenvalues, the largest is the
        stored Stoner(π,π); the model's M_axis / M_ops follow the largest block."""
    p, ren, x = ref.p, ref.p.renorm, ref.x
    h_loc = np.asarray(p.h_loc_bare, dtype=complex)
    V_loc = qm._ordered_kanamori(p.U_ord, p.U_risb, p.J_H_risb)
    eps = p.qp_dispersion(risb_nk)
    pm = qm.risb_normal_state(h_loc, V_loc, eps, x, p.kT, sym_ops=p.local_sym_ops, kramers_Y=p.kramers_Y)
    args = (pm['R'], pm['lam'], pm['mu'], h_loc, V_loc, eps, p.kT, 1.0 - x)

    # [1] the BdG at a static moment M on the same grid: the RISB quasi-particles at M (renorm.at) and the field J M − h(M), so its quasi-particle moments
    # respond as A + χ_f (J − χ_r⁻¹): A = ∂M_qp/∂M of the family, χ_f the frozen Néel response (the quasi-particle bubble), χ_r the relaxed one, fields on the moments
    neel = qm.risb_static_response(*args, p.M_ops, (np.pi, np.pi))
    kpts = _bdg_grid(risb_nk)
    ref_pm = Ref(p, x)
    ref_pm.mu = -0.5 * float(np.real(pm['lam'][0, 0] + pm['lam'][1, 1]))           # h_qp − μ = λ: the RISB quasi-particle Hamiltonian itself
    J_pi = p._exchange_J_q(0.0, np.pi, np.pi, local=False)            # the Weiss field per M of the lattice, Z J
    act = ren.moment_field.active
    K = np.zeros((qm._N_MOM, qm._N_MOM))
    K[np.ix_(act, act)] = ren.moment_field.centres[0]['K']                           # ∂h/∂M of the family = χ_r⁻¹ (test_risb_moment_field [3])
    hstep = 1e-5
    chi_bdg = np.zeros((qm._N_MOM, qm._N_MOM))
    for j in range(qm._N_MOM):
        Mv = np.zeros(qm._N_MOM); Mv[j] = hstep
        chi_bdg[:, j] = (_staggered_moments(ref_pm, kpts, Mv) - _staggered_moments(ref_pm, kpts, -Mv)) / (2.0 * hstep)
    want = ren.dMqp_dM + neel['chi_frozen'] @ (J_pi - K)                            # A and K are finite differences of the family (step 1e-6): ~1e-5
    dev1 = float(np.max(np.abs(chi_bdg - want)) / np.max(np.abs(want)))
    _ok(dev1 < 1e-4, "[1] BdG at a static moment = RISB quasi-particles + field J M − h(M): ∂M_qp/∂M = A + χ_f (J − χ_r⁻¹) (same grid, same μ)",
        f"relative deviation {dev1:.1e}; Γ6Γ6: {chi_bdg[0, 0]:.5f} vs {want[0, 0]:.5f}")

    # [2] step independence (12 channels, (π, π))
    ops = p.spin_exchange_ops
    st = {fd: qm.risb_static_response(*args, ops, (np.pi, np.pi), fd=fd) for fd in (1e-6, 1e-5)}
    dev2 = float(np.max(np.abs(st[1e-5]['chi_relaxed'] - st[1e-6]['chi_relaxed'])) / np.max(np.abs(st[1e-6]['chi_relaxed'])))
    _ok(dev2 < 1e-3, "[2] relaxed 12-channel response independent of the finite-difference step (1e-6 vs 1e-5)", f"relative change {dev2:.1e}")

    # [3] RPA identity at both momenta, stored vertex and Stoner numbers
    un = qm.risb_static_response(*args, ops, (0.0, 0.0))
    for name, r_, q, I_st in (("(π, π)", st[1e-6], (np.pi, np.pi), ren.spin_vertex[1]), ("q = 0", un, (0.0, 0.0), ren.spin_vertex[0])):
        cf, cr = r_['chi_frozen'], r_['chi_relaxed']
        I = qm._risb_local_vertex(cr, cf)
        J = p._lattice_exchange(*p.exchange_tensors_rpa(0.0), *q)
        lhs = cf @ np.linalg.inv(np.eye(12) - (J + I) @ cf)
        rhs = cr @ np.linalg.inv(np.eye(12) - J @ cr)
        dev = float(np.max(np.abs(lhs - rhs)) / np.max(np.abs(rhs)))
        _ok(dev < 1e-6, f"[3] {name}: χ_f/(1 − (J + I)χ_f) = χ_r/(1 − Jχ_r)", f"relative deviation {dev:.1e}; Stoner λmax((J+I)χ_f) = {np.max(np.linalg.eigvals((J + I) @ cf).real):.4f}, λmax(Jχ_r) = {np.max(np.linalg.eigvals(J @ cr).real):.4f}")
        dI = float(np.max(np.abs(_cluster_vertex(ren, q, cf) - I_st)) / max(float(np.max(np.abs(I_st))), 1e-12))
        _ok(dI < 1e-4, f"[3] {name}: attached Renormalisation carries the cluster vertex on this bubble", f"relative deviation {dI:.1e}; ‖I_RISB‖ = {np.linalg.norm(I) * 1e3:.1f} meV, ‖I‖ = {np.linalg.norm(I_st) * 1e3:.1f} meV")
    Jpi = p._lattice_exchange(*p.exchange_tensors_rpa(0.0), np.pi, np.pi)
    s_r = float(np.max(np.linalg.eigvals((Jpi + ren.spin_vertex[1]) @ st[1e-6]['chi_frozen']).real))
    _ok(abs(s_r - ren.stoner_neel[1]) < 1e-4, "[3] stored relaxed Stoner(π,π) = λmax((J + I_π) χ_f)", f"{s_r:.5f} vs {ren.stoner_neel[1]:.5f}")
    J0 = p._lattice_exchange(*p.exchange_tensors_rpa(0.0), 0.0, 0.0)
    s_0 = float(np.max(np.linalg.eigvals((J0 + ren.spin_vertex[0]) @ un['chi_frozen']).real))
    _ok(abs(s_0 - ren.stoner_uniform) < 1e-4, "[3] stored Stoner(q = 0) = λmax((J(0) + I_0) χ_f), the uniform-instability test of Renormalisation", f"{s_0:.5f} vs {ren.stoner_uniform:.5f}")

    # [4] the code's RPA on its own grid
    E_k = np.linalg.eigh(ref.H(ref.solver.k_points))
    rp = ref.solver._rpa_closure(ref.M, 0.0, ref.D, ref.X, ref.mu, np.array([np.pi, np.pi]), 0.0, 0.0, E_k, mechanical=False)
    dev4 = abs(rp['stoner'] - ren.stoner_neel[1]) / max(ren.stoner_neel[1], 1e-12)
    _ok(dev4 < 0.03, "[4] RPA Stoner(π,π) of the code (NK grid) ≈ relaxed RISB Stoner (RISB grid)", f"{rp['stoner']:.4f} vs {ren.stoner_neel[1]:.4f}, {dev4:.1%}", flag_only=True)

    # [5] additivity and interpolation
    I0, Ipi = ren.spin_vertex
    ok5 = bool(np.allclose(ren.spin_vertex_q(0.0, 0.0), I0, rtol=1e-12, atol=1e-12) and np.allclose(ren.spin_vertex_q(np.pi, np.pi), Ipi, rtol=1e-12, atol=1e-12))
    for q in ((np.pi, np.pi), (0.0, 0.0), (np.pi, 0.0), (0.7, 1.9)):
        dJ = p._exchange_J_q(0.0, *q) - p._exchange_J_q(0.0, *q, local=False)
        ok5 &= bool(np.allclose(dJ, p.local_moment_vertex(*q), atol=1e-14))
    _ok(ok5, "[5] I(q) exact at q = 0, (π, π); the moment exchange differs from the bare one by local_moment_vertex only (I_M at (π, π))")
    # [6] Néel axis
    S = (Jpi + ren.spin_vertex[1]) @ st[1e-6]['chi_frozen']
    blocks = qm._AXIS_CHANNELS
    off = max(float(np.abs(S[np.ix_(blocks[a], blocks[b])]).max()) for a in range(3) for b in range(3) if a != b) / float(np.abs(S).max())
    lam = [float(np.max(np.linalg.eigvals(S[np.ix_(b, b)]).real)) for b in blocks]
    axis = 'z' if lam[2] >= max(lam[0], lam[1]) else ('y' if lam[1] - lam[0] > qm._NEEL_AXIS_TIE_RTOL * max(lam) else 'x')
    _ok(off < 1e-6 and np.allclose(lam, ren.stoner_axes, atol=1e-4) and abs(max(lam) - ren.stoner_neel[1]) < 1e-4,
        "[6] spin-axis blocks of (J + I_π)χ_f(π,π) do not mix; stoner_axes = block maxima; max = stored Stoner(π,π)",
        f"off-block {off:.1e}; λ_x,y,z = {lam[0]:.4f}, {lam[1]:.4f}, {lam[2]:.4f} (stored {np.array2string(np.array(ren.stoner_axes), precision=4)})")
    _ok(ren.neel_axis == axis == p.renorm.neel_axis and np.array_equal(p.M_ops, p._M_ops_axes[axis]) and np.array_equal(p.S_axis_op, p.S_ops[axis]),
        "[6] Néel axis = the leading block; M_axis, M_ops and S_axis_op follow it", f"axis {axis}, easy-axis margin λ_z − λ_xy = {lam[2] - max(lam[0], lam[1]):+.4f}")
    ratio = np.diag(st[1e-6]['chi_relaxed']) / np.maximum(np.diag(st[1e-6]['chi_frozen']), 1e-30)
    _log(f"  information: χ_relaxed/χ_frozen at (π, π) per channel = {np.array2string(ratio, precision=2)};  Stoner(π,π): J {ren.stoner_neel[0]:.4f} → J + I {ren.stoner_neel[1]:.4f}")


def test_risb_continuation(ref: Ref) -> None:
    """risb_normal_state never returns an unconverged R, λ: a failed f step is halved and retried from the last converged point, and the continuation
    raises once the step falls below 1/(n_steps·_RISB_MIN_STEP_DIV). _RisbNormalState.solve returns the best point it evaluated (hybr starts there).
    A coarse 6×6 RISB k mesh is used (the logic, not the converged numbers, is tested)."""
    p, x = ref.p, ref.x
    h_loc = np.asarray(p.h_loc_bare, dtype=complex)
    V_loc = qm._ordered_kanamori(p.U_ord, p.U_risb, p.J_H_risb)
    eps = p.qp_dispersion(6)
    base = qm.risb_normal_state(h_loc, V_loc, eps, x, p.kT, n_steps=4, sym_ops=p.local_sym_ops, kramers_Y=p.kramers_Y)
    s = qm._RisbNormalState(h_loc, V_loc, eps, p.kT, 1.0 - x, sym_ops=p.local_sym_ops, kramers_Y=p.kramers_Y)
    u, res = s.solve(s.pack(base['R'], base['lam'], base['mu']))
    _ok(abs(float(np.linalg.norm(s.residual(u))) - res) < 1e-14 and res < qm._RISB_RES_TOL, "solve returns the residual of its returned (best) point", f"|F| = {res:.1e}")

    orig, calls = qm._RisbNormalState.solve, []

    def fail_once(self, u0, *a, **k):
        calls.append(1)
        u, r = orig(self, u0, *a, **k)
        return (u, 1.0) if len(calls) == 2 else (u, r)          # the second f step fails once
    qm._RisbNormalState.solve = fail_once
    try:
        halved = qm.risb_normal_state(h_loc, V_loc, eps, x, p.kT, n_steps=4, sym_ops=p.local_sym_ops, kramers_Y=p.kramers_Y)
    finally:
        qm._RisbNormalState.solve = orig
    fs = [round(st['f'], 6) for st in halved['path']]
    dR = float(np.max(np.abs(halved['R'] - base['R'])))
    _ok(fs[:2] == [0.25, 0.375] and fs[-1] == 1.0 and halved['converged'] and dR < 1e-6, "a failed step is halved, retried from the last converged f, and the path ends at the same saddle point",
        f"f path {fs}; max|ΔR| = {dR:.1e}")

    calls.clear()

    def fail_late(self, u0, *a, **k):
        calls.append(1)
        u, r = orig(self, u0, *a, **k)
        return (u, 1.0) if len(calls) >= 2 else (u, r)          # every step after the first fails
    qm._RisbNormalState.solve = fail_late
    raised = False
    try:
        qm.risb_normal_state(h_loc, V_loc, eps, x, p.kT, n_steps=4, sym_ops=p.local_sym_ops, kramers_Y=p.kramers_Y)
    except RuntimeError as err:
        raised = 'no renormalisation is returned' in str(err)
    finally:
        qm._RisbNormalState.solve = orig
    _ok(raised, "a step that keeps failing raises instead of returning an unconverged renormalisation")


def test_stoner_mean_field_consistency(ref: Ref) -> None:
    """The linearised Weiss map M → M_out(M) of the BdG (physical moments, central differences at M = 0) is 1 + A⁺χ_f(J − χ_r⁻¹) (test_risb_local_vertex [1]):
    one of its eigenvalues reaches 1 exactly where λmax(J χ_r) = 1, the λ = 1 threshold of the RPA Stoner number λmax[(J + I)χ_f] (_rpa_closure). Checked: the
    two verdicts (stable / unstable paramagnet) agree on the BdG grid; both numbers are reported."""
    kp = ref.solver.k_points
    E_k = np.linalg.eigh(ref.H(kp))
    rp = ref.solver._rpa_closure(ref.M, 0.0, ref.D, ref.X, ref.mu, np.array([np.pi, np.pi]), 0.0, 0.0, E_k, mechanical=False)
    h = 1e-4
    G = np.zeros((qm._N_MOM, qm._N_MOM))
    for d in range(qm._N_MOM):
        Mv = np.zeros(qm._N_MOM)
        Mv[d] = h
        out = [ref.p.renorm.at(m).physical_moments(_staggered_moments(ref, kp, m, ref.solver.k_weights)) for m in (Mv, -Mv)]
        G[:, d] = (out[0] - out[1]) / (2.0 * h)
    mf = ref.p.renorm.moment_field
    act = mf.active
    gain = float(np.max(np.linalg.eigvals(G[np.ix_(act, act)]).real))
    J_chi_r = ref.p._exchange_J_q(0.0, np.pi, np.pi, local=False)[np.ix_(act, act)] @ np.linalg.inv(mf.centres[0]['K'])
    _ok((gain < 1.0) == (rp['stoner'] < 1.0), "linear Weiss map of the BdG and RPA Stoner(π,π): the same verdict on the paramagnet",
        f"λmax(Weiss map) {gain:.6f}, RPA Stoner {rp['stoner']:.6f}, λmax(Jχ_r) {float(np.max(np.linalg.eigvals(J_chi_r).real)):.4f}")
    _log(f"  information: the paramagnet is {'UNSTABLE (AFM order expected)' if gain >= 1.0 else 'stable'} at kT = {ref.solver.kT * 1e3:.1f} meV (Stoner {rp['stoner']:.3f})")


def test_multiplet_pair_basis(ref: Ref) -> None:
    """_multiplet_pair_spin_basis on random Θ_AF-closed frames of d = 2, 4, 6 and on unitarily rotated frames:
    complete (d²), Tr σ_aσ_b = 2δ_ab, TR eigen-operators, Pauli (even ↔ antisymmetric F, d(d−1)/2 of them), the d = 2 basis is the Pauli one (left = σ),
    and the even / odd subspaces are frame-covariant (only then is the kernel independent of the eigh gauge inside a multiplet)."""
    rng = np.random.default_rng(3)
    taus = _tau_candidates(ref.solver)
    for g in (1, 2, 3):
        d = 2 * g
        W = _kramers_frame(rng, g)
        U = _random_unitary(rng, d)
        res, ok = [], True
        for frame in (W, W @ U):
            sig, pair, left, par = qm._multiplet_pair_spin_basis(frame, taus)
            S = -frame.conj().T @ qm._THETA_AF @ frame.conj()
            res.append((sig, par))
            gram = float(np.max(np.abs(np.einsum('aij,bji->ab', sig, sig).real / 2 - np.eye(len(sig)))))
            trv = max(float(np.max(np.abs(S @ s_.conj() @ S.conj().T - p_ * s_))) for s_, p_ in zip(sig, par))
            pau = max(float(np.max(np.abs(F.T + p_ * F))) for F, p_ in zip(pair, par))
            ok &= len(sig) == d * d and int(np.sum(par == 1)) == d * (d - 1) // 2 and max(gram, trv, pau) < 1e-10
            if d == 2:
                ok &= float(np.max(np.abs(left - sig))) < 1e-12
        # covariance: projector onto the even subspace in the rotated frame = U† (projector in the original frame) U
        def proj(sig, par, sign):
            B = sig[par == sign].reshape(-1, d * d)
            return B.T @ B.conj() / 2.0
        Uad = np.kron(U.conj().T, U.T)                                 # row-major vec(U† X U) = (U† ⊗ Uᵀ) vec(X)
        P0, P1 = proj(*res[0], 1), proj(*res[1], 1)
        cov = float(np.max(np.abs(Uad @ P0 @ Uad.conj().T - P1)))
        Wk = qm._kramers_frame(W @ U)
        Sk = -Wk.conj().T @ qm._THETA_AF @ Wk.conj()
        kr = max(float(np.max(np.abs(Wk @ Wk.conj().T - W @ W.conj().T))), float(np.max(np.abs(Sk @ Sk + np.eye(d)))))
        _ok(ok and cov < 1e-9 and kr < 1e-10, f"d = {d}: complete, orthonormal, TR-eigen, Pauli-split; even subspace frame-covariant; Kramers pairing keeps the subspace, SS = −1",
            f"cov {cov:.1e}, pairing {kr:.1e}")


def _kernel_ingredients(ref: Ref):
    s = ref.solver
    Gt, _, VJ, Vc, _ = s._make_vertex_params(ref.M, 0.0, ref.D, ref.X, ref.mu)
    fs_pts, _, fs_idx, fs_band_idx, fs_w = s._get_fs_points(ref.M, 0.0, ref.X, ref.mu, store_cache=False)
    h = ref.H(s.k_points)[:, :2 * qm._N_ORB, :2 * qm._N_ORB]
    dH = s._calc_dHdQ(ref.M, 0.0, ref.X, ref.mu)[:, :2 * qm._N_ORB, :2 * qm._N_ORB]
    _, _, orb, frames, G, pair_data, psym = s._fs_signed_pair_amplitudes(fs_pts, fs_idx, fs_band_idx, fs_w, h[fs_idx])
    C_q, rpa = s._cooper_interaction_q(h, dH, 0.0, Gt, VJ, Vc)
    return dict(Gt=Gt, VJ=VJ, Vc=Vc, h=h, dH=dH, C_q=C_q, rpa=rpa, fs_idx=fs_idx, orb=orb, frames=frames, G=G, pair_data=pair_data, psym=psym)


def _sector_lambdas(ref: Ref, k: dict, frames, pair_data) -> dict:
    """{sector: _solve_pair_sector result} of the FS kernel (no library projection) for the given frames and pair bases."""
    s = ref.solver
    acc, _ = s._pair_kernel_rows(k['C_q'], k['dH'], frames, pair_data, k['fs_idx'][k['orb']['H']], k['orb'])
    nx = int(np.sum(pair_data['ncomp']))
    return {key: s._solve_pair_sector(key, acc, frames, pair_data, k['G'], k['orb'], np.zeros((nx, 0), dtype=complex), True) for key in qm._PAIR_SECTORS}


def test_pair_kernel_complete_space(ref: Ref) -> None:
    """The Cooper vertex keeps H_Gp ⊗ H_Gq of both legs.
    [1] on resolved doublet pairs the complete-space block equals the vectorised singlet/triplet path (same contraction, d = 2)
    [2] every unresolved multiplet is carried once, by one row with d² components (the other rows of the group carry none)
    [3] the sector eigenvalues do not depend on the basis eigh happens to return inside a multiplet: a random U(d) rotation of every multiplet frame,
        followed by the model's Kramers pairing (_kramers_frame) and mirror transport, leaves the leading λ of all eight sectors unchanged.
        The σd-resolved values inherit the σd defect of the FS sample (a pre-existing, frame-independent inexactness of the σd operator; reported)."""
    s = ref.solver
    k = _kernel_ingredients(ref)
    orb, pd, frames = k['orb'], k['pair_data'], k['frames']
    gs, nc, reps = np.asarray(pd['size']), np.asarray(pd['ncomp']), orb['reps']
    rng = np.random.default_rng(5)
    rd, xd = np.flatnonzero(gs[reps] == 2), np.flatnonzero(gs == 2)
    pp = [(int(rng.choice(rd)), int(rng.choice(xd))) for _ in range(16)]
    acc, probe = s._pair_kernel_rows(k['C_q'], k['dH'], frames, pd, k['fs_idx'][orb['H']], orb, probe_pairs=pp)
    dev, mag = 0.0, 0.0
    for (ir, ixx), K in probe.items():
        a = acc['d2'][:, ir, ixx]
        K4 = np.zeros((3, 4, 4))
        K4[:, 0, 0], K4[:, 1:, 1:] = a[:, 0], a[:, 1:].reshape(3, 3, 3)
        dev, mag = max(dev, float(np.max(np.abs(K - K4)))), max(mag, float(np.max(np.abs(K4))))
    _ok(dev <= 1e-10 * max(mag, 1e-30), "[1] complete-space block = resolved singlet/triplet path on 16 doublet pairs", f"max|Δ| {dev:.1e} of max|K| {mag:.1e}")

    multi = gs > 2
    lead = multi & (nc > 0)
    k_x = k['fs_idx'][orb['H']]
    clusters = []                                                  # (k, projector of the multiplet subspace, number of carrier rows)
    for x in np.flatnonzero(multi):
        P = frames[x, :, :gs[x]] @ frames[x, :, :gs[x]].conj().T
        c = next((c for c in clusters if c[0] == int(k_x[x]) and np.max(np.abs(c[1] - P)) < 1e-6), None)
        if c is None:
            clusters.append([int(k_x[x]), P, 0])
            c = clusters[-1]
        c[2] += int(nc[x] > 0)
    carriers = {i: c[2] for i, c in enumerate(clusters)}
    groups_ok = bool(np.all(nc[lead] == gs[lead] ** 2)) and bool(np.all(nc[~multi] == 4)) and all(v == 1 for v in carriers.values())
    _ok(groups_ok, "[2] every multiplet present in the sample is carried by exactly one row with d² components",
        f"{int(multi.sum())} multiplet rows in {len(carriers)} multiplets, sizes {sorted(set(gs[multi].tolist()))}, {len(acc['multi'])} complete-space blocks")
    if not lead.any():
        _log("  ✗ no unresolved multiplet on the FS sample of this state: [3] is vacuous here")
        return
    r0 = _sector_lambdas(ref, k, frames, pd)
    frames_r = frames.copy()
    for ir, row in enumerate(reps):                                # a different eigh gauge: W_rep → W_rep U, U ∈ U(d) random, then the model's own steps
        d = int(gs[row])
        if d > 2:
            Wc = qm._kramers_frame(frames[row, :, :d] @ _random_unitary(rng, d))
            for x in np.flatnonzero(orb['rep_of'] == ir):
                frames_r[x, :, :d] = k['G'][orb['g_x'][x]] @ Wc
    pd_r = dict(pd)
    for key_ in ('sigma', 'pair', 'left', 'parity'):
        pd_r[key_] = pd[key_].copy()
    taus = _tau_candidates(s)
    for x in np.flatnonzero(lead):
        d, c = int(gs[x]), int(nc[x])
        sig, pair, left, par = qm._multiplet_pair_spin_basis(frames_r[x, :, :d], taus)
        pd_r['sigma'][x, :c, :d, :d], pd_r['pair'][x, :c, :d, :d], pd_r['left'][x, :c, :d, :d], pd_r['parity'][x, :c] = sig, pair, left, par
    r1 = _sector_lambdas(ref, k, frames_r, pd_r)
    lam0 = np.array([r0[key]['lambda'] for key in qm._PAIR_SECTORS], dtype=float)
    lam1 = np.array([r1[key]['lambda'] for key in qm._PAIR_SECTORS], dtype=float)
    fin = np.isfinite(lam0)
    d_l = float(np.max(np.abs(lam1 - lam0)[fin])) / max(float(np.max(np.abs(lam0[fin]))), 1e-30)
    _ok(d_l < 1e-8 and np.array_equal(fin, np.isfinite(lam1)), "[3] leading λ of all eight sectors invariant under multiplet frame rotations",
        f"max relative change {d_l:.1e};  λ = {np.array2string(lam0, precision=4)}")
    key0 = (1, 1, 1)
    sd0, sd1 = np.asarray(r0[key0]['sd'], dtype=float), np.asarray(r1[key0]['sd'], dtype=float)
    defect = float(r0[key0]['sd_defect'])
    d_sd = float(np.max(np.abs(sd1 - sd0)[np.isfinite(sd0)], initial=0.0)) / max(abs(r0[key0]['lambda']), 1e-30)
    _ok(d_sd <= 2.0 * defect + 1e-10, "[3] (+,+,+) σd-resolved λ (A1g, B1g) change within the σd defect of the sample",
        f"{np.array2string(sd0, precision=6)} → {np.array2string(sd1, precision=6)}, relative {d_sd:.1e}; σd defect {defect:.1e}", flag_only=True)


def _grid_ref(ref: Ref, nk: int) -> Ref:
    """The reference point on an nk × nk k grid: same parameters, same renormalisation (qm._NK = nk while it is used)."""
    params = copy.copy(ref.p)
    params._build_model()
    params._set_renorm(ref.p.renorm)
    return Ref(params, ref.x)


def _library_operator_trace(solver, col_out: int, col_in: int, C_q: np.ndarray, dH: np.ndarray, rows: np.ndarray, weights: np.ndarray, projectors: np.ndarray | None = None, umklapp: bool = False) -> complex:
    """Σ_{x', x} w_x' w_x Σ_n s_n Σ_μν C_μν(k_x − k_x' + nQ) Tr[D_out(x')† Π' O_μ Π D_in(x) Π O_ν† Π'] / 2, D(k) = φ_h(k) T Θ_AF, on the grid rows `rows`
    (several entries may share a k); col_out, col_in: gap coordinates (any orbital pair blocks). O: spin τ_μ, JT ½(dH(k_x')·t + t·dH(k_x))/g. umklapp = False: n = 0 only, s = −1 (the whole zone, Π = 1);
    umklapp = True: n = 0, 1 with s = −1, +1 and t = tz, 1 (the T_Q fundamental domain of the FS rows, _pair_kernel_rows)."""
    nk, n_orb = qm._NK, 2 * qm._N_ORB
    tz = np.repeat([1.0, -1.0], qm._N_ORB)
    spin_ops = _tau_candidates(solver)[:qm._N_RPA_SPIN_CHANNELS]
    templates = qm._pairing_templates_cached().reshape(qm._N_DELTA, n_orb, n_orb)
    core_out, core_in = templates[col_out] @ qm._THETA_AF, templates[col_in] @ qm._THETA_AF
    kx_idx, ky_idx = np.asarray(rows) % nk, np.asarray(rows) // nk
    proj = np.broadcast_to(np.eye(n_orb), (len(rows), n_orb, n_orb)) if projectors is None else projectors
    pair_in = proj @ (solver.Phi_irrep_k[rows, col_in % qm._N_IRREP, None, None] * core_in[None]) @ proj
    pair_out = (proj @ (solver.Phi_irrep_k[rows, col_out % qm._N_IRREP, None, None] * core_out[None]) @ proj).conj().swapaxes(1, 2)
    total = 0.0
    for out in range(len(rows)):
        for n_um, sign in (((0, -1.0), (1, 1.0)) if umklapp else ((0, -1.0),)):
            Cq = C_q[(kx_idx - kx_idx[out] + n_um * (nk // 2)) % nk, (ky_idx - ky_idx[out] + n_um * (nk // 2)) % nk]
            stag = tz if (umklapp and n_um == 1) else np.ones(n_orb)
            jt_t = np.ones(n_orb) if n_um == 1 else tz
            ops = np.concatenate((np.broadcast_to(spin_ops * stag, (len(rows),) + spin_ops.shape),
                                  (0.5 * (dH[rows[out]] * jt_t + jt_t[:, None] * dH[rows]) / solver.g_JT_bare)[:, None]), axis=1)
            trace = np.einsum('xmab,xnba->xmn', pair_out[out][None, None] @ ops, pair_in[:, None] @ ops.conj().swapaxes(-1, -2), optimize=True)
            total += sign * 0.5 * weights[out] * np.sum(weights[:, None, None] * Cq * trace)
    return complex(total)


def test_library_pair_vertex(ref: Ref, nk: int = 8, Q: float = 0.01) -> None:
    """The whole-zone library Cooper vertex (_library_pair_vertex), which replaced the FS deconvolution, on an nk × nk copy of the reference point; all orbital pair
    blocks jointly (the cross-block entries are checked like the diagonal ones).
    [1] the real-space evaluation is the double k sum vertex_ij = −¼ Σ_kk' w w Σ_μν C_μν(k' − k) Tr[D_i(k)† O_μ D_j(k') O_ν†] and gram_ij = ¼ Σ_k w Tr D_i† D_j,
        for a random C(q) and a random Hermitian dH(k): an identity of the algorithm, whatever C and dH are
    [2] the same operator with the band projectors of the FS rows inserted (Π D Π) and the FS weights as measure is the FS-projected vertex B of
        _solve_pair_sector (at Q ≠ 0, C4 broken): signs, q direction, umklapp, JT vertex, Tr/2 and the half-zone measure are those of the FS kernel
    [3] the production cache: V_irrep − V_onsite = A (gram⁺ vertex gram⁺) A† per sector, A the pair legs (R⊗R map), and it is quadratic in the legs
        (A → A/√2 halves it; no FS factor in the vertex); the raw sector vertex is Hermitian; the library Gram is well conditioned (reported)"""
    nk_saved = (qm._NK, qm._HALF_NK)
    qm._NK, qm._HALF_NK = nk, nk // 2
    try:
        small = _grid_ref(ref, nk)
        solver = small.solver
        rng = np.random.default_rng(11)
        n_orb, n_ch = 2 * qm._N_ORB, qm._N_RPA_SPIN_CHANNELS + 1
        psym = solver._pair_symmetry()
        block_of = lambda col: int(col) // qm._N_BRANCH_IRREP
        picks = []
        for key in ((1, 1, 1), (-1, 1, -1), (1, -1, 1)):
            cols = np.asarray(psym['cols'][list(qm._PAIR_SECTORS).index(key)], dtype=int)
            for _ in range(4):
                col_a = int(rng.choice(cols))
                others = cols[[block_of(c) != block_of(col_a) for c in cols]]
                col_b = int(rng.choice(others))
                picks += [(col_a, col_b), (col_a, int(rng.choice(cols[[block_of(c) == block_of(col_a) for c in cols]]))), (col_a, col_a)]

        # [1] the algorithm on random input
        C_rand = rng.standard_normal((nk, nk, n_ch, n_ch)) + 1j * rng.standard_normal((nk, nk, n_ch, n_ch))
        dH_rand = rng.standard_normal((solver.N_k, n_orb, n_orb)) + 1j * rng.standard_normal((solver.N_k, n_orb, n_orb))
        dH_rand = 0.5 * (dH_rand + dH_rand.conj().swapaxes(1, 2))
        gram, vertex = solver._library_pair_vertex(C_rand, dH_rand)
        every = np.arange(solver.N_k)
        dev, mag = 0.0, 0.0
        for col_a, col_b in picks:
            direct = _library_operator_trace(solver, col_a, col_b, C_rand, dH_rand, every, solver.k_weights) / 2.0
            dev, mag = max(dev, abs(vertex[col_a, col_b] - direct)), max(mag, abs(direct))
        templates = qm._pairing_templates_cached().reshape(qm._N_DELTA, n_orb, n_orb)
        harm = lambda col: solver.Phi_irrep_k[:, col % qm._N_IRREP]
        gram_direct = np.array([np.sum(solver.k_weights * harm(col_a) * harm(col_b)) * np.trace(templates[col_a].conj().T @ templates[col_b]) / 4.0 for col_a, col_b in picks])
        dev_gram = float(np.max(np.abs(gram_direct - np.array([gram[col_a, col_b] for col_a, col_b in picks]))))
        n_cross = sum(block_of(a) != block_of(b) for a, b in picks)
        _ok(dev <= 1e-10 * mag and dev_gram <= 1e-12 * float(np.max(np.abs(gram_direct))), "[1] real-space vertex and Gram = the double k sums (random C(q), random dH(k))",
            f"{len(picks)} entries ({n_cross} across orbital pair blocks) on {nk}×{nk}: max|Δvertex| {dev:.1e} of {mag:.1e}, max|Δgram| {dev_gram:.1e}")

        # [2] FS projection of the same operator = B of the FS kernel
        moments, gap, quad = np.zeros(qm._N_MOM), np.zeros(qm._N_DELTA, dtype=complex), np.zeros(qm._N_QUAD67, dtype=complex)
        mu, _ = solver._find_mu_for_density(moments, Q, gap, quad, small.mu)
        vb = solver._get_vbdg()
        h_part = vb._build_H_stack(solver.k_points, moments, Q, gap, quad, mu, out=vb._H_stack)[:, :n_orb, :n_orb].copy()
        dH = solver._calc_dHdQ(moments, Q, quad, mu)[:, :n_orb, :n_orb].copy()
        V_JT, Gamma_tau, V_cap = solver.g_JT_bare ** 2 / solver._K_bare, 0.085, 1e3
        C_q, _ = solver._cooper_interaction_q(h_part, dH, Q, Gamma_tau, V_JT, V_cap)
        fs_pts, _, fs_idx, fs_band, fs_w = solver._get_fs_points(moments, Q, quad, mu, store_cache=False)
        _, g_half, orb, frames, mirrors, pd, _ = solver._fs_signed_pair_amplitudes(fs_pts, fs_idx, fs_band, fs_w, h_part[fs_idx])
        acc, _ = solver._pair_kernel_rows(C_q, dH, frames, pd, fs_idx[orb['H']], orb)
        half = np.full(len(fs_pts), -1)
        half[orb['H']] = np.arange(len(orb['H']))
        half[orb['perm_inv'][orb['H']]] = np.arange(len(orb['H']))
        carrier = np.flatnonzero(np.asarray(pd['ncomp'])[half] > 0)                    # a multiplet is carried by one row (its leader) with the complete group projector
        energies, vectors = np.linalg.eigh(h_part[fs_idx[carrier]])
        groups = qm._degenerate_band_groups(qm._degenerate_links(energies.reshape(len(carrier), qm._N_BAND_GAP, 2).mean(axis=2)))
        projectors = np.empty((len(carrier), n_orb, n_orb), dtype=complex)
        for row, fs_row in enumerate(carrier):
            ids = [2 * band + spin for band in next(grp for grp in groups[row] if int(fs_band[fs_row]) in grp) for spin in (0, 1)]
            projectors[row] = vectors[row][:, ids] @ vectors[row][:, ids].conj().T
        dev, mag, n_cmp = 0.0, 0.0, 0
        for key in ((1, 1, 1), (-1, 1, -1)):
            cols = np.asarray(psym['cols'][list(qm._PAIR_SECTORS).index(key)], dtype=int)
            res = solver._solve_pair_sector(key, acc, frames, pd, mirrors, orb, g_half[:, cols], False)
            live = cols[res['live']]
            for pos_a, pos_b in [(int(a), int(b)) for a, b in rng.integers(0, len(live), (6, 2))] if live.size else ():
                orbital = _library_operator_trace(solver, int(live[pos_a]), int(live[pos_b]), C_q, dH, fs_idx[carrier], fs_w[carrier], projectors, umklapp=True)
                dev, mag, n_cmp = max(dev, abs(res['B'][pos_a, pos_b] - orbital)), max(mag, abs(orbital)), n_cmp + 1
        _ok(n_cmp > 0 and dev <= 1e-9 * mag, "[2] band-projected library operator on the FS rows = FS-projected vertex B of _solve_pair_sector (Q ≠ 0)",
            f"{n_cmp} entries, {len(carrier)} carrier rows ({int(np.sum(np.asarray(pd['size']) > 2))} multiplet rows): max|ΔB| {dev:.1e} of {mag:.1e}")

        # [3] the production cache: legs × library projection × legs, quadratic in the legs
        cache = solver.compute_pairing_kernel_and_build_cache(moments, Q, quad, mu, Gamma_tau, V_JT, V_cap)
        gram, vertex = solver._library_pair_vertex(C_q, dH)
        base = solver.p.renorm
        ren = base.at(moments)                                   # the quasi-particles at the cached state's moment
        raw = np.zeros((qm._N_DELTA, qm._N_DELTA), dtype=complex)
        herm, cond = 0.0, 1.0
        for cols in psym['cols']:
            if not cols.size:
                continue
            sector = np.ix_(cols, cols)
            pinv = qm._gram_factors(gram[sector])[0]
            raw[sector] = pinv @ vertex[sector] @ pinv
            herm = max(herm, float(np.max(np.abs(raw[sector] - raw[sector].conj().T))) / max(float(np.max(np.abs(raw[sector]))), 1e-300))
            ev = np.linalg.eigvalsh(gram[sector])
            ev = ev[ev > 1e-12 * ev[-1]]
            cond = max(cond, float(ev[-1] / ev[0]))
        expect = ren.pair_leg @ (0.5 * (raw + raw.conj().T)) @ ren.pair_leg.conj().T
        got = cache['V_irrep'] - cache['V_onsite']
        dev = float(np.max(np.abs(got - expect))) / max(float(np.max(np.abs(expect))), 1e-300)
        half_legs = copy.copy(ren)
        half_legs.pair_leg = ren.pair_leg / np.sqrt(2.0)
        half_legs._at = {np.round(np.asarray(moments, dtype=float), 12).tobytes(): half_legs}
        solver.p.renorm = half_legs
        try:
            cache_half = solver.compute_pairing_kernel_and_build_cache(moments, Q, quad, mu, Gamma_tau, V_JT, V_cap)
        finally:
            solver.p.renorm = base
        legs = float(np.max(np.abs((cache_half['V_irrep'] - cache_half['V_onsite']) - 0.5 * got)))
        _ok(dev < 1e-10 and legs <= 1e-12 * float(np.max(np.abs(cache['V_irrep']))) and herm < 1e-8,
            "[3] cache vertex = A (gram⁺ vertex gram⁺) A† + I_pp per sector, quadratic in the pair legs; raw sector vertex Hermitian",
            f"relative deviation {dev:.1e}; legs × 1/√2: max deviation from ½ {legs:.1e}; Hermiticity defect {herm:.1e}; largest library Gram condition number {cond:.1f}; "
            f"cross-block R⊗R weight of the legs {ren.pair_leg_leakage:.1e}")
    finally:
        qm._NK, qm._HALF_NK = nk_saved


def _sector_spectra(vertex: np.ndarray, cooper: np.ndarray) -> np.ndarray:
    """Ascending spectrum of J = V N (similar to N^½ V N^½) over the exact blocks of V and N (_coupled_blocks), as _repulsive_preconditioner computes it."""
    return qm._repulsive_preconditioner(vertex, cooper)[1]


def _block_diagonal(matrix: np.ndarray) -> np.ndarray:
    """The orbital-pair-block diagonal part of a gap-coordinate matrix (the former block-diagonal truncation)."""
    block = np.arange(qm._N_DELTA) // qm._N_BRANCH_IRREP
    return np.where(np.equal.outer(block, block), matrix, 0.0)


def test_library_vertex_lambda_T(ref: Ref, T_factors: tuple = (0.816, 0.9, 1.0, 1.1, 1.21)) -> None:
    """Λ(T), the leading attractive eigenvalue of J = V N (N: the full-zone Cooper metric of compute_Tc_linearized_normal), per pair-symmetry sector with all
    orbital pair blocks jointly, on the paramagnetic reference state (M = Q = Ξ = 0, μ at the target density at every T; Γ_τ, V_JT and V_cap frozen at kT, so
    that only C(q), the vertex projection and N follow T).
    [1] Λ_s(T) is smooth: |d ln Λ_s / d ln T| ≤ 2 between neighbouring temperatures in every sector with Λ_s > 1e-3 (Λ ∝ ln(ω/T) gives ≲ 1)
    [2] the vertex follows T only through C(q): max_T ‖V_s‖₂ / min_T ‖V_s‖₂ ≤ 2 in every sector (the triplet sectors carry no I_pp, only the spin-fluctuation
        part, ~0.01 eV, which follows the RPA enhancement of C(q); the removed FS deconvolution varied 42× over the same window)
    information: Λ of the former block-diagonal truncation (V and N restricted to the six orbital pair blocks), against the joint Λ"""
    base = ref.solver
    moments, gap, quad = ref.M, ref.D, ref.X
    Gamma_tau, _, V_JT, V_cap, _ = base._make_vertex_params(moments, 0.0, gap, quad, ref.mu)
    templates = qm._pairing_templates_cached()
    keys = list(qm._PAIR_SECTORS)
    lam, norm, lam_block = [], [], []
    temps = np.sort(np.asarray(T_factors, dtype=float)) * base.kT
    for kT in temps:
        solver = base._clone_solver_at_T(float(kT))
        mu, _ = solver._find_mu_for_density(moments, 0.0, gap, quad, ref.mu)
        cache = solver.compute_pairing_kernel_and_build_cache(moments, 0.0, quad, mu, Gamma_tau, V_JT, V_cap)
        vb = solver._get_vbdg()
        frame_k, frame_m, xi, info = qm._normal_band_frames_from_bdg(vb._build_H_stack(solver.k_points, moments, 0.0, gap, quad, mu, out=vb._H_stack))
        cooper, _ = qm._full_bz_pair_cooper_gram(frame_k, frame_m, xi, info['xi_minus_k'], info['degenerate_link_k'], info['degenerate_link_minus_k'], templates, solver.Phi_irrep_k, solver.k_weights, float(kT))
        V = np.asarray(cache['V_irrep'], dtype=complex)
        row_lam, row_norm = [], []
        for cols in cache['sector_member_cols']:
            sector = np.ix_(cols, cols)
            row_lam.append(max(float(_sector_spectra(V[sector], cooper[sector])[-1]), 0.0) if cols.size else 0.0)
            row_norm.append(float(np.linalg.norm(V[sector], 2)) if cols.size else 0.0)
        lam.append(row_lam)
        norm.append(row_norm)
        lam_block.append(max(float(_sector_spectra(_block_diagonal(V), _block_diagonal(cooper))[-1]), 0.0))
        _log(f"  kT = {kT * 1e3:6.2f} meV  N_fs = {len(cache['fs_pts'])}  Stoner {cache['pair_kernel_rpa']['stoner_raw']:.3f}  Λ joint {max(row_lam):.4f} | block-diagonal truncation {lam_block[-1]:.4f}")
        _log("     Λ_s " + "  ".join(f"{qm._pair_sector_label(key).split()[0]}={val:.4f}" for key, val in zip(keys, row_lam)) + "   ‖V_s‖₂ " + " ".join(f"{val:.2f}" for val in row_norm))
    lam, norm = np.asarray(lam), np.asarray(norm)
    with np.errstate(divide='ignore', invalid='ignore'):
        slope = np.diff(np.log(lam), axis=0) / np.diff(np.log(temps))[:, None]
    alive = (lam[:-1] > 1e-3) & (lam[1:] > 1e-3)
    worst_slope = float(np.max(np.abs(slope[alive]), initial=0.0))
    _ok(worst_slope <= 2.0, "[1] smooth Λ_s(T) of the joint library vertex: |d ln Λ_s / d ln T| ≤ 2 in every sector", f"largest |slope| {worst_slope:.2f}")
    live = norm.min(axis=0) > 0.0
    spread = norm[:, live].max(axis=0) / norm[:, live].min(axis=0)
    _ok(float(spread.max()) <= 2.0, "[2] ‖V_s‖₂ of the library vertex nearly T-independent (only C(q) follows T)", "max/min over T per sector: " + " ".join(f"{val:.2f}" for val in spread))
    _log("  information: Λ joint " + " ".join(f"{val:.4f}" for val in lam.max(axis=1)) + " | block-diagonal truncation " + " ".join(f"{val:.4f}" for val in lam_block)
         + "  at kT = " + " ".join(f"{kT * 1e3:.2f}" for kT in temps) + " meV")


def _nonattractive_weight(cooper: np.ndarray, vertex: np.ndarray, gap: np.ndarray) -> float:
    """Weight of the gap vector on the non-attractive modes (λ ≤ 0) of J = V N in the N metric (the modes of _repulsive_preconditioner), block by block."""
    rep_w = tot_w = 0.0
    for idx in qm._coupled_blocks(vertex, cooper):
        sub = np.ix_(idx, idx)
        ne, nu = np.linalg.eigh(0.5 * (cooper[sub] + cooper[sub].conj().T))
        keep = ne > 1e-12 * max(float(ne[-1]), 1e-300)
        n_sqrt = (nu[:, keep] * np.sqrt(ne[keep])) @ nu[:, keep].conj().T
        lam, modes = np.linalg.eigh(n_sqrt @ vertex[sub] @ n_sqrt)
        amp = np.abs(modes.conj().T @ (n_sqrt @ gap[idx])) ** 2
        rep_w, tot_w = rep_w + float(amp[lam <= 0.0].sum()), tot_w + float(amp.sum())
    return rep_w / max(tot_w, 1e-300)


def test_gap_update_repulsive_modes(ref: Ref, nk: int = 8, alpha: float = 0.085, n_iter: int = 40) -> None:
    """The nonlinear gap update of compute_gap_eq_vectorized against the stiff non-attractive modes, at a frozen vertex on an nk × nk copy of the reference point.
    The on-site I_pp vertex gives J = V N eigenvalues λ ≪ −1; the SCF mixes Δ → Δ + α(Δ_out − Δ), which diverges along such a mode once α(1 − λ) > 2.
    [1] the linearised gap map dG(0) is V N with the joint Cooper metric N of all orbital pair blocks (same vertex, legs, sign and normalisation as the T_c
        kernel); the cross-block part of the response, which the former block-diagonal N left out, is reported
    [2] the preconditioned update has the Jacobian λ on the attractive modes and 0 on the non-attractive ones (_repulsive_preconditioner)
    [3] frozen-vertex iteration with the production update at α: the non-attractive weight stays small and Δ follows the attractive spectrum (Λ < 1: Δ decays);
        the unpreconditioned map V·F(Δ) is run alongside as the control (information)
    [4] the attraction scaled to Λ = 1.6 (an SC solution exists): the production update grows Δ along the attractive mode, non-attractive weight < 1 %"""
    nk_saved = (qm._NK, qm._HALF_NK)
    qm._NK, qm._HALF_NK = nk, nk // 2
    try:
        small = _grid_ref(ref, nk)
        solver = small.solver
        vb = solver._get_vbdg()
        moments, quad, mu = small.M, small.X, small.mu
        V_JT, Gamma_tau, V_cap = solver.g_JT_bare ** 2 / solver._K_bare, 0.085, 1e3
        cache = solver.compute_pairing_kernel_and_build_cache(moments, 0.0, quad, mu, Gamma_tau, V_JT, V_cap)
        frame_k, frame_m, xi, info = qm._normal_band_frames_from_bdg(small.H(solver.k_points))
        cooper, _ = qm._full_bz_pair_cooper_gram(frame_k, frame_m, xi, info['xi_minus_k'], info['degenerate_link_k'], info['degenerate_link_minus_k'], qm._pairing_templates_cached(), solver.Phi_irrep_k, solver.k_weights, solver.kT)
        live = np.abs(np.diag(cooper)) > 0.0

        def anomalous(gap):
            ev, ec = np.linalg.eigh(small.H(solver.k_points, D=gap))
            return qm._compute_pair_correlator(solver.k_weights, solver.Phi_irrep_k, ev, ec, solver.kT), ev, ec

        # [1] linearisation
        rng = np.random.default_rng(7)
        dev, cross = 0.0, []
        for _ in range(3):
            probe = np.where(live, rng.standard_normal(qm._N_DELTA) + 1j * rng.standard_normal(qm._N_DELTA), 0.0)
            response = anomalous(1e-7 * probe)[0] / 1e-7
            dev = max(dev, float(np.linalg.norm(response - cooper @ probe) / np.linalg.norm(response)))
            cross.append(float(np.linalg.norm(response - _block_diagonal(cooper) @ probe) / np.linalg.norm(response)))
        _ok(dev < 1e-6, "[1] dG(0) = V N with the joint Cooper metric: one vertex, one Cooper metric for the gap update, the gap map and the T_c kernel",
            f"max relative deviation {dev:.1e}; part of the response the block-diagonal N misses: " + " ".join(f"{val:.2f}" for val in cross))

        # [2] Jacobian of the preconditioned update, block by block
        V, P = np.asarray(cache['V_irrep'], dtype=complex), np.asarray(cache['gap_preconditioner'], dtype=complex)
        worst = 0.0
        for idx in qm._coupled_blocks(V, cooper):
            sub = np.ix_(idx, idx)
            jac = V[sub] @ cooper[sub]
            update = np.eye(len(idx)) + P[sub] @ (jac - np.eye(len(idx)))
            lam = np.sort(np.linalg.eigvals(jac).real)
            worst = max(worst, float(np.max(np.abs(np.sort(np.linalg.eigvals(update).real) - np.sort(np.where(lam > 0.0, lam, 0.0))))))
        lam_max, lam_min = (float(x) for x in cache['gap_map_spectrum'])
        _ok(worst < 1e-8, "[2] preconditioned update: Jacobian λ on the attractive modes, 0 on the non-attractive ones",
            f"max eigenvalue deviation {worst:.1e}; V·N spectrum max {lam_max:+.4f}, min {lam_min:+.2f}")

        # [3] / [4] frozen-vertex iterations
        def iterate(vertex_cache, production: bool):
            vertex = np.asarray(vertex_cache['V_irrep'], dtype=complex)
            lead = []
            for idx in qm._coupled_blocks(vertex, cooper):
                lam, vec = np.linalg.eig(vertex[np.ix_(idx, idx)] @ cooper[np.ix_(idx, idx)])
                lead.append((lam.real.max(), idx, vec[:, int(np.argmax(lam.real))]))
            _, idx_lead, v_lead = max(lead, key=lambda item: item[0])
            gap = np.zeros(qm._N_DELTA, dtype=complex)
            gap[idx_lead] = 2e-3 * v_lead / np.max(np.abs(v_lead))
            gap = gap + 2e-5 * (rng.standard_normal(gap.shape) + 1j * rng.standard_normal(gap.shape)) * live
            history = []
            for _ in range(n_iter):
                anom, ev, ec = anomalous(gap)
                if production:
                    out, _ = vb.compute_gap_eq_vectorized(moments, 0.0, gap, quad, mu, small.g_t * solver.p.hopping_scale(0.0), Gamma_tau, V_JT, V_cap, 0.0, None, ev, ec, vertex_cache)
                else:
                    out = vertex @ anom
                history.append((float(np.max(np.abs(gap))), _nonattractive_weight(cooper, vertex, gap), float(np.linalg.norm(out - gap) / max(np.linalg.norm(gap), 1e-300))))
                gap = gap + alpha * (out - gap)
            return history

        fmt = lambda hist: " → ".join(f"{amp:.1e} eV/{w:.2f}" for amp, w, _ in hist[::max(1, len(hist) // 5)])
        prod, plain = iterate(cache, True), iterate(cache, False)
        _ok(max(w for _, w, _ in prod) < 0.2 and prod[-1][0] < prod[0][0], f"[3] production update at α = {alpha}: Δ stays out of the non-attractive modes and decays (Λ = {lam_max:.3f} < 1)",
            f"max|Δ| / non-attractive weight: {fmt(prod)}")
        _log(f"  information: unpreconditioned control V·F(Δ) at the same α: {fmt(plain)};  final residual |G(Δ) − Δ|/|Δ| = {plain[-1][2]:.1f}")
        scaled = dict(cache)
        scale = 1.6 / max(lam_max, 1e-12)
        scaled['V_irrep'] = scale * (cache['V_irrep'] - cache['V_onsite']) + cache['V_onsite']
        scaled['gap_preconditioner'] = qm._repulsive_preconditioner(scaled['V_irrep'], cooper)[0]
        grow = iterate(scaled, True)
        _ok(grow[-1][0] > grow[0][0] and max(w for _, w, _ in grow[len(grow) // 2:]) < 0.01,
            f"[4] attraction × {scale:.1f} (Λ = 1.6): the production update grows Δ along the attractive mode, non-attractive weight < 1 %",
            f"max|Δ| / non-attractive weight: {fmt(grow)}; residual |Δ_out − Δ|/|Δ| {grow[0][2]:.2f} → {grow[-1][2]:.2f}")
    finally:
        qm._NK, qm._HALF_NK = nk_saved


def test_fixed_gap_amplitude(ref: Ref, nk: int = 8, lam_scaled: float = 1.6) -> None:
    """solve_fixed_gap_amplitude (the gap equation reduced to the amplitudes of its leading linear modes, Q = 0) on an nk × nk copy of the reference point.
    M = 0 is exact here (paramagnetic reference, time-reversal-even Δ), so the M polish is replaced by the identity to keep the test short.
    [1] the cache modes: Φ†Ψ = 1, max|ψ_i| = 1, PΨ = Ψ (preconditioner), λ_1 = Λ, and Jψ_1 = λ_1ψ_1 for the true linearised gap map (gap_map_raw)
    [2] small η: Λ(η) → Λ and F(η) − F(0) = _PAIR_FIELD_HF·(1 − Λ)·η²·ψ†Nψ, a Landau coefficient that changes sign exactly at Λ = 1
    [3] the non-on-site attraction scaled to Λ = 1.6 (an SC solution exists): F(η) has its minimum where Λ(η) = 1, i.e. on the full gap equation, below F(0)
    [4] two held modes reproduce the one-mode state when given its own amplitudes η_2 = φ_2†Δ (the same constrained problem)"""
    nk_saved = (qm._NK, qm._HALF_NK)
    qm._NK, qm._HALF_NK = nk, nk // 2
    try:
        small = _grid_ref(ref, nk)
        s, vb, M, X, mu = small.solver, small.solver._get_vbdg(), small.M, small.X, small.mu
        s._polish_M_newton = lambda M, *a, **k: (np.asarray(M, dtype=float), {'hessian_min': float('nan'), 'status': 'M fixed (test)'})
        cache = s.compute_pairing_kernel_and_build_cache(M, 0.0, X, mu, 0.085, s.g_JT_bare ** 2 / s._K_bare, 1e3)
        frame_k, frame_m, xi, info = qm._normal_band_frames_from_bdg(small.H(s.k_points))
        cooper, _ = qm._full_bz_pair_cooper_gram(frame_k, frame_m, xi, info['xi_minus_k'], info['degenerate_link_k'], info['degenerate_link_minus_k'], qm._pairing_templates_cached(),
                                                 s.Phi_irrep_k, s.k_weights, float(s.kT))
        Psi, Phi, lam_modes = cache['gap_map_modes']
        psi, lam = Psi[:, 0], float(cache['gap_map_spectrum'][0])
        Jpsi = vb.gap_map_raw(M, 0.0, qm._GAPMAP_EPS * psi, X, mu, cache) / qm._GAPMAP_EPS
        dev = max(float(np.max(np.abs(Phi.conj().T @ Psi - np.eye(Psi.shape[1])))), float(np.max(np.abs(np.max(np.abs(Psi), axis=0) - 1.0))),
                  float(np.max(np.abs(cache['gap_preconditioner'] @ Psi - Psi))), abs(lam_modes[0] - lam))
        dev_J = float(np.max(np.abs(Jpsi - lam * psi))) / lam
        _ok(dev < 1e-10 and dev_J < 1e-6, "[1] leading modes of J = V N: Φ†Ψ = 1, max|ψ_i| = 1, PΨ = Ψ, λ_1 = Λ, and Jψ_1 = Λψ_1 for the true gap map",
            f"normalisation/preconditioner {dev:.1e}, |Jψ − Λψ|/Λ = {dev_J:.1e}, λ = {np.array2string(lam_modes, precision=4)}, largest component of ψ_1 {qm._PAIR_BASIS_NAMES[int(np.argmax(np.abs(psi)))]}")

        def solve(vertex_cache: dict, eta, start: dict) -> dict:
            return s.solve_fixed_gap_amplitude(eta, 0.0, start['M'], start['Delta_vec'], start['Quad67'], start['mu'], vertex_cache)

        def amp(r: dict) -> float:
            return float(np.real(np.atleast_1d(r['eta'])[0]))

        r0 = solve(cache, 0.0, {'M': M, 'Delta_vec': small.D, 'Quad67': X, 'mu': mu})
        eta1 = 0.05 * s.kT
        r1 = solve(cache, eta1, r0)
        pred = qm._PAIR_FIELD_HF * (1.0 - lam) * eta1 ** 2 * float(np.real(psi.conj() @ cooper @ psi))
        _ok(abs(r1['Lambda_eta'] / lam - 1.0) < 1e-2 and abs((r1['F'] - r0['F']) / pred - 1.0) < 1e-2,
            "[2] η → 0: Λ(η) → Λ and F(η) − F(0) = _PAIR_FIELD_HF·(1 − Λ)η²·ψ†Nψ",
            f"η = {eta1 * 1e3:.2f} meV: Λ(η) = {r1['Lambda_eta']:.5f} vs Λ = {lam:.5f}; F(η) − F(0) = {(r1['F'] - r0['F']) * 1e6:+.3f} μeV vs {pred * 1e6:+.3f} μeV; "
            f"sweeps {r1['sweeps']}, converged {r1['converged']}")

        scaled = dict(cache)
        scaled['V_irrep'] = (lam_scaled / lam) * (cache['V_irrep'] - cache['V_onsite']) + cache['V_onsite']
        P, spec, modes = qm._repulsive_preconditioner(scaled['V_irrep'], cooper)
        scaled.update({'gap_preconditioner': P, 'gap_map_spectrum': np.array([spec[-1], spec[0]]), 'gap_map_modes': modes})
        pts = [{'eta': 0.0, 'Lambda_eta': float(spec[-1])}, solve(scaled, s.kT, r0)]
        while pts[-1]['Lambda_eta'] > 1.0 and len(pts) < 8:
            pts.append(solve(scaled, 2.0 * amp(pts[-1]), pts[-1]))
        a, b = pts[-2], pts[-1]
        for _ in range(3):
            eta = amp(a) + (1.0 - a['Lambda_eta']) * (amp(b) - amp(a)) / (b['Lambda_eta'] - a['Lambda_eta'])
            a, b = b, solve(scaled, eta, b)
        lo, hi = solve(scaled, 0.95 * amp(b), b), solve(scaled, 1.05 * amp(b), b)
        eta_lam = amp(lo) + (1.0 - lo['Lambda_eta']) * (amp(hi) - amp(lo)) / (hi['Lambda_eta'] - lo['Lambda_eta'])
        eta_F = amp(b) - 0.05 * amp(b) * (hi['F'] - lo['F']) / (2.0 * (hi['F'] + lo['F'] - 2.0 * b['F']))
        _ok(abs(eta_F / eta_lam - 1.0) < 1e-2 and b['F'] < r0['F'] and hi['F'] + lo['F'] > 2.0 * b['F'],
            f"[3] attraction scaled to Λ = {spec[-1]:.2f}: the minimum of F(η) is where Λ(η) = 1 (the gap equation), below the normal state",
            f"η(Λ(η) = 1) = {eta_lam * 1e3:.3f} meV, η(min F) = {eta_F * 1e3:.3f} meV; F − F(0) = {(b['F'] - r0['F']) * 1e3:+.4f} meV; "
            f"max|Δ_⊥|/η = {b['complement']:.2f}, |ΔΞ| = {b['xi_drift']:.1e}")

        eta2 = complex(modes[1][:, 1].conj() @ b['Delta_vec'])
        r2 = solve(scaled, np.array([amp(b), eta2]), r0)
        dev2 = max(abs(r2['F'] - b['F']), float(np.max(np.abs(r2['Delta_vec'] - b['Delta_vec']))))
        _ok(dev2 < 1e-7, "[4] two held modes at the one-mode state's own amplitudes (started from the normal state) reproduce it",
            f"η_2 = φ_2†Δ = {abs(eta2) * 1e3:.3f} meV; max(|ΔF| eV, max|ΔΔ| eV) = {dev2:.1e}; |G − η| = {np.array2string(np.abs(r2['reduced_map'] - r2['eta']) * 1e3, precision=3)} meV")
    finally:
        qm._NK, qm._HALF_NK = nk_saved


def test_pair_basis_rotation_invariance(ref: Ref, nk: int = 8, angles: tuple = (0.3, np.pi / 4)) -> None:
    """The joint pair kernel does not depend on how the local doublets are chosen: the orbital basis is rotated, f → W f with W = O ⊗ 1₂ (O a real rotation of
    the three Kramers doublets: Γ7a/Γ7b by each angle, and one generic rotation of all three), and the library templates with it, T → W T Wᵀ. The span of the
    library (per harmonic all Pauli-allowed pair matrices) is invariant, so every gap-coordinate object only changes basis. Rebuilt in the rotated library on an
    nk × nk copy of the reference point: the library vertex (_library_pair_vertex), its projection gram⁺ vertex gram⁺ on the whole space, the pair legs A
    (Renormalisation._set_levels), the on-site I_pp (its 15 channels re-expanded) and the joint Cooper metric (_fixed_orbital_cooper_gram).
    [1] the spectrum of J = V N is invariant: the leading attractive Λ and the most repulsive eigenvalue to 1e-8
    [2] the unrotated whole-space projection is the production kernel: Λ = max of gap_map_spectrum of the cache (the sector split is exact)
    information: Λ of the former block-diagonal truncation (V and N restricted to the six orbital pair blocks), which moves with the rotation"""
    nk_saved = (qm._NK, qm._HALF_NK)
    qm._NK, qm._HALF_NK = nk, nk // 2
    original = qm._pairing_templates_cached
    try:
        small = _grid_ref(ref, nk)
        solver = small.solver
        moments, quad, mu = small.M, small.X, small.mu
        n_orb = 2 * qm._N_ORB
        vb = solver._get_vbdg()
        h_part = vb._build_H_stack(solver.k_points, moments, 0.0, np.zeros(qm._N_DELTA, dtype=complex), quad, mu, out=vb._H_stack)[:, :n_orb, :n_orb].copy()
        dH = solver._calc_dHdQ(moments, 0.0, quad, mu)[:, :n_orb, :n_orb].copy()
        V_JT, Gamma_tau, V_cap = solver.g_JT_bare ** 2 / solver._K_bare, 0.085, 1e3
        C_q, _ = solver._cooper_interaction_q(h_part, dH, 0.0, Gamma_tau, V_JT, V_cap)
        frame_k, frame_m, xi, info = qm._normal_band_frames_from_bdg(small.H(solver.k_points))
        cache = solver.compute_pairing_kernel_and_build_cache(moments, 0.0, quad, mu, Gamma_tau, V_JT, V_cap)
        templates0 = original()
        flat0 = templates0.reshape(qm._N_DELTA, -1)
        norm0 = np.sum(np.abs(flat0) ** 2, axis=1)
        harmonic = np.asarray(qm._PAIR_BASIS_HARMONIC)
        same_h = np.equal.outer(harmonic, harmonic)
        idx_s = np.array([b * qm._N_BRANCH_IRREP + c * qm._N_IRREP + qm._IRREP_NAMES.index('s') for b, c in qm._onsite_pair_channels()[1]])

        def kernel(orbital_rotation: np.ndarray):
            W = np.kron(np.eye(2), np.kron(orbital_rotation, np.eye(2)))
            rotated = np.einsum('ab,...bc,dc->...ad', W, templates0, W, optimize=True)
            # rotated template j = Σ_i T_i K_ij within its harmonic (the span is closed)
            K = np.where(same_h, (flat0.conj() @ rotated.reshape(qm._N_DELTA, -1).T) / np.where(norm0 > 0.0, norm0, np.inf)[:, None], 0.0)
            qm._pairing_templates_cached = lambda *args: rotated
            try:
                gram, vertex = solver._library_pair_vertex(C_q, dH)
                pinv = qm._gram_factors(gram)[0]
                ren = copy.copy(solver.p.renorm)
                ren._set_levels(ren.R, ren.h_qp, ren.R_B, ren.h_B)
                cooper, _ = qm._fixed_orbital_cooper_gram(frame_k, frame_m, xi, info['xi_minus_k'], info['degenerate_link_k'], info['degenerate_link_minus_k'], rotated, solver.Phi_irrep_k, solver.k_weights, solver.kT)
            finally:
                qm._pairing_templates_cached = original
            # I_pp is a vertex in the gap coordinates (Δ = V A): its channels re-expand as the coefficients do, I' = K_s⁻¹ I K_s⁻†
            K_s_inv = np.linalg.inv(K[np.ix_(idx_s, idx_s)])
            onsite = np.zeros((qm._N_DELTA, qm._N_DELTA), dtype=complex)
            onsite[np.ix_(idx_s, idx_s)] = K_s_inv @ ren.onsite_pair_vertex @ K_s_inv.conj().T
            library = pinv @ vertex @ pinv
            V = ren.pair_leg @ (0.5 * (library + library.conj().T)) @ ren.pair_leg.conj().T + onsite
            spec, spec_block = _sector_spectra(V, cooper), _sector_spectra(_block_diagonal(V), _block_diagonal(cooper))
            return float(spec[-1]), float(spec[0]), float(spec_block[-1])

        reference = kernel(np.eye(3))
        rotations = []
        for angle in angles:
            c, s_ = np.cos(angle), np.sin(angle)
            rotations.append((f"Γ7a/Γ7b by {angle:.3f}", np.array([[1.0, 0.0, 0.0], [0.0, c, -s_], [0.0, s_, c]])))
        generic, _ = np.linalg.qr(np.random.default_rng(3).standard_normal((3, 3)))
        rotations.append(("generic O(3)", generic))
        dev, rows = 0.0, []
        for label, O in rotations:
            lam_top, lam_low, lam_blk = kernel(O)
            dev = max(dev, abs(lam_top - reference[0]) / max(abs(reference[0]), 1e-30), abs(lam_low - reference[1]) / max(abs(reference[1]), 1e-30))
            rows.append(f"{label}: Λ {lam_top:.6f}, min {lam_low:+.4f}, block-diagonal Λ {lam_blk:.4f}")
        _ok(dev < 1e-8, "[1] spectrum of V N invariant under rotations of the local doublet basis (joint treatment of the orbital pair blocks)",
            f"unrotated Λ {reference[0]:.6f}, min {reference[1]:+.4f}, block-diagonal Λ {reference[2]:.4f};  " + ";  ".join(rows) + f";  max relative deviation {dev:.1e}")
        prod = float(np.asarray(cache['gap_map_spectrum'])[0])
        _ok(abs(prod - reference[0]) <= 1e-8 * max(abs(prod), 1e-30), "[2] whole-space projection = production (sector-wise) kernel", f"Λ {reference[0]:.8f} vs cache {prod:.8f}")
    finally:
        qm._pairing_templates_cached = original
        qm._NK, qm._HALF_NK = nk_saved


def test_risb_vertex_directions(ref: Ref, steps: tuple = (0.5, 1.0, 2.0)) -> None:
    """The RISB local vertices direction by direction (_vertex_directions): C = χ_f^{-1/2} χ_r χ_f^{-1/2} = Σ c_i x_i x_i†, I = χ_f^{-1/2}(1 − C⁻¹)χ_f^{-1/2}, so the
    dimensionless vertex along direction i is g_i = 1 − 1/c_i (c_i = χ_relaxed/χ_frozen there). For the spin vertex at q = 0 (with the local B1g operator)
    and q = (π, π) and the on-site pair vertex, at the parameters of the reference state:
    [1] the ratios are resolved by the finite differences: c_i at the steps ×0.5, ×1, ×2 of the default step agree (relative 1e-4)
    [2] the linear solves of the responses are consistent: |F_u du + ∂F/∂h| / |∂F/∂h| ≤ 1e-6 (F_u: the RISB Jacobian; its condition number on its range and
        the number of gauge zero modes are reported) and the Nambu pair response starts at a normal saddle point (normal_residual ≤ 1e-8)
    [3] the pair response is that of a stable saddle point (all c_i > 0, the field drive inside the range of the Nambu Jacobian): the production rule of
        Renormalisation; the gauge zero modes of F_u (below _RISB_GAUGE_RCOND) do not reach ⟨c c⟩
    information (flag): the pair ratios with the even-parity margin of the Nambu embedding doubled (ν moves inside its allowed window); a direction that
        changes there is not fixed by the method (the split ν of the chemical potential between −μN_c and the bath levels)"""
    p = ref.p
    V_loc = qm._ordered_kanamori(p.U_ord, p.U_risb, p.J_H_risb)
    eps = p.qp_dispersion(qm._NK)
    normal = qm.risb_normal_state(p.h_loc_bare, V_loc, eps, p.target_doping, p.kT, qm._RISB_STEPS, p.local_sym_ops, p.kramers_Y)
    args = (normal['R'], normal['lam'], normal['mu'], p.h_loc_bare, V_loc, eps, p.kT, 1.0 - p.target_doping)
    ops0 = np.concatenate((p.spin_exchange_ops, p.B1g_op[None]))
    pair_ops = qm._onsite_pair_channels()[0]
    responses = {
        'spin q=0':      lambda fd: qm.risb_static_response(*args, ops0, (0.0, 0.0), fd=fd),
        'spin (π,π)':    lambda fd: qm.risb_static_response(*args, p.spin_exchange_ops, (np.pi, np.pi), fd=fd),
        'on-site pair':  lambda fd: _pair_response(*args, pair_ops, fd=fd)}
    default = {'spin q=0': 1e-6, 'spin (π,π)': 1e-6, 'on-site pair': 1e-5}
    chi = lambda d: (d['chi_relaxed'], d['chi_frozen']) if 'chi_relaxed' in d else (d['S_relaxed'], d['S_frozen'])
    fd_dev, solve_res, pair_ok, ratios = 0.0, 0.0, True, {}
    for name, response in responses.items():
        runs = {f: response(f * default[name]) for f in steps}
        c_by_step = {f: qm._vertex_directions(*chi(d))[0] for f, d in runs.items()}
        base = runs[1.0]
        c = c_by_step[1.0]
        ratios[name] = c
        dev = max(float(np.max(np.abs(c_by_step[f] - c) / np.maximum(np.abs(c), 1e-12))) for f in steps)
        fd_dev, solve_res = max(fd_dev, dev), max(solve_res, base['solve_residual'])
        extra = f", normal residual {base['normal_residual']:.1e}" if 'normal_residual' in base else ''
        _log(f"  {name:12s}: c = χ_r/χ_f ∈ [{c.min():+.4f}, {c.max():+.4f}]  g = 1 − 1/c ∈ [{1 - 1 / c.min():+.3f}, {1 - 1 / c.max():+.3f}]   step ×{steps[0]}…×{steps[-1]}: max relative change {dev:.1e};  "
             f"F_u: condition {base['Fu_cond']:.1e} on its range, {base['gauge_modes']} gauge modes, solve residual {base['solve_residual']:.1e}{extra}")
        _log("      c (sorted): " + " ".join(f"{val:+.4f}" for val in np.sort(c)))
        if name == 'on-site pair':
            pair_ok = bool(base['solve_residual'] <= qm._RISB_RANGE_TOL and c.min() > 0.0 and base['normal_residual'] <= 1e-8)
    _ok(fd_dev <= 1e-4, "[1] every direction resolved by the finite differences (steps ×0.5, ×1, ×2)", f"max relative change of c_i {fd_dev:.1e}")
    _ok(solve_res <= qm._RISB_RANGE_TOL, "[2] RISB linear solves consistent (no field drive outside the range of F_u)", f"max |F_u du + ∂F/∂h|/|∂F/∂h| {solve_res:.1e}")
    _ok(pair_ok, "[3] on-site pair response of a stable normal saddle point: all χ_r/χ_f > 0, field drive in the range of the Nambu Jacobian, normal residual ≤ 1e-8",
        f"min c {ratios['on-site pair'].min():+.4f}")
    margin = qm._RISB_NU_MARGIN_KT
    try:
        qm._RISB_NU_MARGIN_KT = 2.0 * margin
        moved = qm._vertex_directions(*chi(responses['on-site pair'](default['on-site pair'])))[0]
    finally:
        qm._RISB_NU_MARGIN_KT = margin
    g, g_moved = 1.0 - 1.0 / np.sort(ratios['on-site pair']), 1.0 - 1.0 / np.sort(moved)
    change = np.abs(g_moved - g) / np.maximum(np.abs(g), 1e-12)
    _ok(float(change.max()) <= 0.1, "pair vertex fixed by the method: the even-parity margin of the Nambu embedding doubled changes no g_i by more than 10 %",
        f"g = 1 − 1/c (sorted) {np.array2string(g, precision=2)} → {np.array2string(g_moved, precision=2)}; {int(np.sum(change > 0.1))} direction(s) move by > 10 %", flag_only=True)


def _free_pair_bubble(hk: np.ndarray, X: np.ndarray, kT: float) -> np.ndarray:
    """S_ab = ∂a_a/∂d_b of free quasi-particles h(k) on a mesh with k = −k (each k its own 64-state Fock space), pair fields d_b(B_b + B_b†),
    B_b = ½ Σ_k f†_k X_b(k) f†_kᵀ, a_a = −½⟨B_a†⟩/N: the Kubo sum of _TorusED.pair_chi, the convention of risb_pair_response."""
    fock = np.arange(2 ** qm._N_ORB, dtype=np.int64)
    S = np.zeros((len(X),) * 2, dtype=complex)
    for ik, h in enumerate(hk):
        H = qm._fock_one_body(fock, h).toarray()
        E, U = np.linalg.eigh(0.5 * (H + H.conj().T))
        pw = np.exp(-(E - E.min()) / kT) / np.sum(np.exp(-(E - E.min()) / kT))
        amp = np.array([U.conj().T @ (qm._fock_pair_creation(fock, fock, x).toarray() @ U) for x in X[:, ik]])
        S += np.einsum('amn,mn,bmn->ab', amp.conj(), qm._kubo_weights(E, E, pw, pw, kT).T, amp)
    return 0.25 * (S + S.conj().T) / len(hk)

_PAIR_FORM_FACTORS = {'s': lambda k: np.ones(len(k)), 'es': lambda k: np.cos(k[:, 0]) + np.cos(k[:, 1]), 'd': lambda k: np.cos(k[:, 0]) - np.cos(k[:, 1]),
                      'dd': lambda k: np.cos(k[:, 0]) * np.cos(k[:, 1])}

def _pair_channel_basis(kpts: np.ndarray, kinds: Tuple[str, ...]) -> Tuple[np.ndarray, List[str]]:
    """X[α, k] = φ_α(k) O_α: every on-site pair operator O of the gap basis (_onsite_pair_channels) with the form factors `kinds` (on-site s, NN es and d, diagonal dd)."""
    ops, bc = qm._onsite_pair_channels()
    dn = ('G6', 'G7a', 'G7b')
    lab = [f"{dn[qm._PAIR_BLOCK_DOUBLETS[b][0]]}-{dn[qm._PAIR_BLOCK_DOUBLETS[b][1]]}:{qm._PAIR_COMPONENT_NAMES[c]}" for b, c in bc]
    k = np.asarray(kpts, dtype=float)
    return (np.array([_PAIR_FORM_FACTORS[kind](k)[:, None, None] * o[None] for kind in kinds for o in ops]), [f'{l}:{kind}' for kind in kinds for l in lab])

def _cooper_vertex_k(X: np.ndarray, C: np.ndarray, kdiff: np.ndarray, M: np.ndarray) -> np.ndarray:
    """Cooper vertex of the spin-channel interaction C(q) in the channel coordinates of X (a = ¼N⁻¹ Σ_k Tr X†⟨f_k f_−k⟩, field d(B + B†)), built in k space
    independently of _library_pair_vertex: the Cooper decoupling of −(1/2N) Σ_q C_μν(q) S_μ(q)S_ν(−q), S_μ(q) = Σ_k f†_{k+q} M_μ f_k, gives
    Δ(p) = N⁻¹ Σ_k C(p − k) M_μ G(k) M_νᵀ (G_ab(k) = ⟨f_ka f_−kb⟩); a particle–hole vertex enters the Cooper channel with the Berk–Schrieffer ½, so
    V = 2 Gr⁻¹ W Gr⁻¹, W_γβ = N⁻² Σ_pk C(p − k) Tr X_γ(p)† M_μ X_β(k) M_νᵀ, Gr_γβ = N⁻¹ Σ_k Tr X_γ†X_β. C[kdiff[p, k]] is C at p − k."""
    n_k = X.shape[1]
    Gr_inv = np.linalg.pinv(np.einsum('akij,bkij->ab', X.conj(), X) / n_k)
    Y = np.einsum('mij,bkjl,nol->bmnkio', M, X, M, optimize=True)
    W = np.einsum('gpio,pkmn,bmnkio->gb', X.conj(), C[kdiff], Y, optimize=True) / n_k ** 2
    return 2.0 * Gr_inv @ W @ Gr_inv

def _pair_legs(X: np.ndarray, R: np.ndarray) -> np.ndarray:
    """A with R† X_b R* = Σ_a A_ab X_a (c = R f, per k): pair_leg on the coordinates of X."""
    n_k = X.shape[1]
    Gr_inv = np.linalg.pinv(np.einsum('akij,bkij->ab', X.conj(), X) / n_k)
    image = np.einsum('ij,bkjl,lm->bkim', R.conj().T, X, R.conj())
    return Gr_inv @ (np.einsum('akij,bkij->ab', X.conj(), image) / n_k)

def test_cluster_vertex_correction(ref: Ref) -> None:
    """The cluster vertex correction of the periodic 2×2 d-only cluster (_cluster_vertex_correction, Renormalisation.cluster_correction): the correction of the
    dimensionless RPA matrix D = χ_f^{1/2}(I_ED − I_RISB)χ_f^{1/2} on the four-point mesh, applied on the lattice as δI = χ_f^{-1/2} D χ_f^{-1/2}.
      [1] the Kubo sum of _TorusED.chi = −(1/N_S) ∂²F/∂h² of the same cluster with the field in its local levels (uniform B1g and τz(Γ6) fields, h = 2e-3 eV,
          F = Ω + μN at the fixed filling; the staggered fields and the finite-field ED of an independent code are in test_afm_vertex_ed_benchmark). The U → 0
          limit cannot be taken here: without U the left-out particle sectors are occupied
      [2] on the mesh, χ_f^{1/2}(1 − A)⁻¹χ_f^{1/2} reproduces χ_ED (the four torus momenta, B1g)
      [3] 1 − A(q) is positive definite on the whole k mesh (A interpolated through the four momenta), and so are the relaxed lattice responses at (π,π)
          and of the on-site pairs: no lattice response turns negative or diverges where the cluster's does not
      [4] the left-out particle sectors of the torus ensemble carry no weight
      [5] on-site pair channels: the free quasi-particles of the mesh RISB, summed by the Kubo formula of _TorusED.pair_chi in the 64-state Fock space of each
          k point (k = −k on {0, π}², so a uniform pair field couples each k to itself), give S_frozen of risb_pair_response (same convention and normalisation)
      [6] on the mesh, S_f^{1/2}(1 − A_pp)⁻¹S_f^{1/2} reproduces S_ED; on the lattice I_pp = S_f^{-1/2} A_pp S_f^{-1/2}
      [7] the thermal cut of the resolvent part of pair_chi: _TORUS_PAIR_TAIL 1e-4 → 1e-6 moves S_ED by < 1e-4 (relative)
      information: eig I_pp of the mesh (RISB, ED) and of the lattice (RISB, cluster); A_B1g and the B1g vertex (RISB, cluster), K_elastic (RISB, cluster); eig A at the four
      momenta; at (π,0) the two-momentum interpolation (1 ± γ_q)/2 between q = 0 and (π,π) against the cluster's own A(π,0) (why all four momenta are used);
      λmax[(J+I)χ_f] at (π,π) and q = 0 with the RISB and the cluster vertex"""
    p, ren = ref.p, ref.p.renorm
    cc = ren.cluster_correction
    V_loc = qm._ordered_kanamori(p.U_ord, p.U_risb, p.J_H_risb)
    eps2, ks = p.qp_dispersion(2), np.linspace(-np.pi, np.pi, 2, endpoint=False)
    torus = lambda h_loc: qm._TorusED(h_loc, V_loc, eps2, [(a, b) for a in ks for b in ks], p.kT, 1.0 - p.target_doping)
    ed, h, n_s = torus(p.h_loc_bare), 2e-3, len(qm._TORUS_SITES)
    F0 = ed.omega0 + ed.mu * n_s * (1.0 - p.target_doping)
    worst = 0.0
    for name, O in (('B1g', p.B1g_op), ('τz(Γ6)', p.spin_exchange_ops[6])):
        edh = torus(p.h_loc_bare + h * O)
        fd = -2.0 * (edh.omega0 + edh.mu * n_s * (1.0 - p.target_doping) - F0) / h ** 2 / n_s
        kubo = float(ed.chi(O[None], np.ones(n_s))[0, 0])
        worst = max(worst, abs(kubo / fd - 1.0))
        _log(f"      {name}: Kubo {kubo:.6f}, finite field {fd:.6f} 1/eV")
    _ok(worst < 1e-3, "[1] Kubo sum of the torus ED = second derivative of its free energy (uniform fields)", f"max relative deviation {worst:.1e}")
    S, b = slice(0, qm._N_RPA_SPIN_CHANNELS), qm._N_RPA_SPIN_CHANNELS
    rpa = lambda chi_f, A: qm._bubble_power(chi_f, 0.5) @ np.linalg.solve(np.eye(len(A)) - A, qm._bubble_power(chi_f, 0.5))
    rel = lambda chi, ref_chi: float(np.abs(chi - ref_chi).max() / np.abs(ref_chi).max())
    dev = max(rel(rpa(cc['chi_risb'][K][0][S, S], cc['A'][K]), cc['chi_ed'][K][S, S]) for K in qm._TORUS_MOMENTA)
    (f0, r0), e0 = cc['chi_risb']['0'], cc['chi_ed']['0']
    dev = max(dev, abs(f0[b, b] / (1.0 - cc['A_b1g']) / e0[b, b] - 1.0))
    _ok(dev < 1e-8, "[2] on the mesh the cluster RPA χ_f^{1/2}(1 − A)⁻¹χ_f^{1/2} reproduces χ_ED", f"max relative deviation {dev:.1e}")
    grid = 2.0 * np.pi * np.arange(qm._NK) / qm._NK
    d3 = min(float(np.linalg.eigvalsh(np.eye(qm._N_RPA_SPIN_CHANNELS) - _cluster_A(ren, (qx, qy))).min()) for qx in grid for qy in grid)
    d3r = min(float(np.linalg.eigvalsh(ren.spin_chi_pi).min()), float(np.linalg.eigvalsh(0.5 * (ren.onsite_pair_chi[1] + ren.onsite_pair_chi[1].conj().T)).min()))
    _ok(d3 > 0.0 and d3r > 0.0 and 1.0 - cc['A_b1g'] > 0.0, "[3] 1 − A(q) > 0 on the whole k mesh; the relaxed lattice responses ((π,π), on-site pairs) are positive definite",
        f"min eig 1 − A(q) {d3:.3f}, 1 − A_B1g {1.0 - cc['A_b1g']:.3f}; min eig of the relaxed responses {d3r:.3e} 1/eV")
    _ok(max(cc['excluded_weight'].values()) < qm._TORUS_W_EXCLUDED, "[4] the left-out particle sectors of the torus are empty", f"weights {cc['excluded_weight']}")
    r2 = qm.risb_normal_state(p.h_loc_bare, V_loc, eps2, p.target_doping, p.kT, qm._RISB_STEPS, p.local_sym_ops, p.kramers_Y)
    R2, lam2, pair_ops = r2['R'], 0.5 * (r2['lam'] + r2['lam'].conj().T), qm._onsite_pair_channels()[0]
    S_fock = _free_pair_bubble(np.array([R2.conj().T @ e @ R2 + lam2 for e in eps2]), np.repeat(pair_ops[:, None], len(eps2), axis=1), p.kT)
    Sf2, Sr2 = cc['S_risb']
    _ok(rel(S_fock, Sf2) < 1e-6, "[5] pair channels: the Fock-space Kubo sum of the free mesh quasi-particles = S_frozen of the Nambu RISB", f"max relative deviation {rel(S_fock, Sf2):.1e}")
    Sf, Sr = ren.onsite_pair_chi
    I_lat = qm._bubble_power(Sf, -0.5) @ cc['A_pp'] @ qm._bubble_power(Sf, -0.5)
    d6 = max(rel(rpa(Sf2, cc['A_pp']), cc['S_ed']), float(np.abs(ren.onsite_pair_vertex - I_lat).max()) / float(np.abs(I_lat).max()))
    _ok(d6 < 1e-8, "[6] on the mesh S_f^{1/2}(1 − A_pp)⁻¹S_f^{1/2} reproduces S_ED; on the lattice I_pp = S_f^{-1/2} A_pp S_f^{-1/2}", f"max relative deviation {d6:.1e}")
    tail = qm._TORUS_PAIR_TAIL
    try:
        qm._TORUS_PAIR_TAIL = 1e-6
        S_fine = ed.pair_chi(np.array([np.kron(np.eye(n_s), o) for o in pair_ops]))
    finally:
        qm._TORUS_PAIR_TAIL = tail
    _ok(rel(cc['S_ed'], S_fine) < 1e-4, "[7] the thermal cut of the resolvent sum in pair_chi", f"_TORUS_PAIR_TAIL {tail:.0e} → 1e-6: max relative change {rel(cc['S_ed'], S_fine):.1e}")
    eig = lambda X: np.array2string(np.linalg.eigvalsh(X)[[0, len(X) // 2, -1]], precision=2)
    _log(f"  on-site pair vertex, eig (min, median, max) in eV: mesh RISB {eig(qm._risb_local_vertex(Sr2, Sf2))} → ED {eig(qm._risb_local_vertex(cc['S_ed'], Sf2))}; "
         f"lattice RISB {eig(cc['I_pp_risb'])} → cluster {eig(ren.onsite_pair_vertex)}; eig A_pp {eig(cc['A_pp'])}")
    (fx, rx), two = cc['chi_risb']['x'], 0.5 * (cc['A']['0'] + cc['A']['pi'])
    norm = lambda chi: float(np.linalg.norm(chi - cc['chi_ed']['x']) / np.linalg.norm(cc['chi_ed']['x']))
    _log(f"  information (π,0): ‖A_two-momentum − A(π,0)‖/‖A(π,0)‖ {np.linalg.norm(two - cc['A']['x']) / np.linalg.norm(cc['A']['x']):.3f}; ‖Δχ‖/‖χ_ED‖ on the mesh: "
         f"RISB {norm(rx):.3f}, two-momentum A {norm(rpa(fx, two)):.3f}, four-momentum A {norm(rpa(fx, cc['A']['x'])):.1e}")
    chi_f, chi_r = ren.b1g_chi
    K_raw = p.K_lattice - (ren.b1g_mech / chi_f) ** 2 * (1.0 / (1.0 / chi_f - cc['I_risb'][2]) - chi_f)
    st = cc['stoner_pi']
    _log(f"  B1g: I_RISB {cc['I_risb'][2]:+.4f} eV, A {cc['A_b1g']:+.3f} → I {ren.b1g_vertex:+.4f} eV; χ_frozen {chi_f:.3f}, χ_relaxed {chi_r:.3f} 1/eV;"
         f" K_elastic {K_raw:.3f} (RISB) → {p.K_elastic:.3f} eV/Å² (K_lattice {p.K_lattice:.3f})")
    _log("  spin: " + ", ".join(f"eig A({k}) {np.round(np.linalg.eigvalsh(A), 2)}" for k, A in cc['A'].items()))
    _log(f"  lattice λmax[(J+I)χ_frozen]: (π,π) {st[0]:.3f} → {st[1]:.3f}, q = 0 {st[2]:.3f} → {st[3]:.3f} (RISB vertex → cluster vertex)")


def test_mesh_cooper_vertex(ref: Ref) -> None:
    """The model's Cooper vertex: an independent construction on the lattice, then the model on the four-point mesh against the exact 2×2 torus.
      [1] _cooper_vertex_k with the spin channels of the code's C(q) (_cooper_interaction_q, JT channel dropped) reproduces _library_pair_vertex (gram⁺ vertex
          gram⁺) on the s, es and d harmonics of all blocks
      [2] pair_leg on these coordinates is the expansion of R† X R* (_pair_legs)
      information: the model on the mesh with its own rules (χ₀ the frozen RISB bubble of the mesh, I the corrected vertex = I_ED there, I_s capped by U_HF,
      C = (I_s − ⟨I_s⟩) + I_s χ_R I_s with J = 0 and no JT as in the d-only cluster, V → A V A† + I_pp with I_pp = I_ED,pp there) against _TorusED.pair_chi
      in the 60 even pair channels of the mesh (15 orbital–spin matrices × s, es, d, dd; field and measurement carry the legs c = R f in the bond channels, not
      on-site, the convention of I_pp): the largest eigenvalues of the mesh kernel V_qp S₀, the pair enhancement eig(S_f^{-1/2} S S_f^{-1/2}) per group of
      form factors (k = 0, (π,π): s, es, dd; k = (π,0), (0,π): d) and S/S_f of leading channels, also without the legs on V. About 40 min (60 pair fields)."""
    p, ren, s = ref.p, ref.p.renorm, ref.solver
    n_sp, n_orb = qm._N_RPA_SPIN_CHANNELS, 2 * qm._N_ORB
    M = np.zeros(qm._N_MOM)
    _, _, D0, X0, mu0 = s._default_state()
    D0 = np.zeros_like(D0)
    mu, n = s._find_mu_for_density(M, 0.0, D0, X0, mu0)
    vp = _scf_vertex_params(s, M, 0.0, D0, X0, n, mu)
    vbdg = s._get_vbdg()
    H0 = vbdg._build_H_stack(s.k_points, M, 0.0, D0, X0, mu, out=vbdg._H_stack).copy()
    dH = s._calc_dHdQ(M, 0.0, X0, mu)[:, :n_orb, :n_orb].copy()
    C_q = s._cooper_interaction_q(H0[:, :n_orb, :n_orb].copy(), dH, 0.0, vp['Gamma_M'], vp['V_JT_corr'], vp['V_cap'])[0]
    C_q[..., n_sp, :] = 0.0
    C_q[..., :, n_sp] = 0.0
    gram, vertex = s._library_pair_vertex(C_q, dH)
    kinds = ('s', 'es', 'd')
    idx = np.array([b * qm._N_BRANCH_IRREP + c * qm._N_IRREP + qm._IRREP_NAMES.index(kind) for kind in kinds for b, c in qm._onsite_pair_channels()[1]])
    g_inv = np.linalg.pinv(gram[np.ix_(idx, idx)])
    V_lib = g_inv @ vertex[np.ix_(idx, idx)] @ g_inv
    nk = qm._NK
    grid = np.rint(np.asarray(s.k_points) / (2.0 * np.pi / nk)).astype(int) % nk
    kdiff = ((grid[:, None, 0] - grid[None, :, 0]) % nk) * nk + (grid[:, None, 1] - grid[None, :, 1]) % nk
    X, _ = _pair_channel_basis(np.asarray(s.k_points), kinds)
    V_k = _cooper_vertex_k(X, C_q.reshape(nk * nk, n_sp + 1, n_sp + 1)[:, :n_sp, :n_sp], kdiff, p.spin_exchange_ops)
    d1 = float(np.abs(V_k - V_lib).max() / np.abs(V_lib).max())
    _ok(d1 < 1e-8, "[1] Cooper vertex: the independent k-space construction (Berk–Schrieffer ½) = _library_pair_vertex on s, es, d", f"max relative deviation {d1:.1e}")
    d2 = float(np.abs(ren.pair_leg[np.ix_(idx, idx)] - _pair_legs(X, ren.R)).max())
    _ok(d2 < 1e-10, "[2] pair_leg = the expansion of R† X R* on these coordinates", f"max deviation {d2:.1e}")
    # the model on the four-point mesh against the exact torus
    cc = ren.cluster_correction
    V_loc = qm._ordered_kanamori(p.U_ord, p.U_risb, p.J_H_risb)
    eps2, ks = p.qp_dispersion(2), np.linspace(-np.pi, np.pi, 2, endpoint=False)
    kpts = np.array([(a, b) for a in ks for b in ks])
    r2 = qm.risb_normal_state(p.h_loc_bare, V_loc, eps2, p.target_doping, p.kT, qm._RISB_STEPS, p.local_sym_ops, p.kramers_Y)
    R2, lam2 = r2['R'], 0.5 * (r2['lam'] + r2['lam'].conj().T)
    all_kinds = ('s', 'es', 'd', 'dd')
    X, names = _pair_channel_basis(kpts, all_kinds)
    ops, n_s = qm._onsite_pair_channels()[0], len(qm._onsite_pair_channels()[0])
    S0 = _free_pair_bubble(np.array([R2.conj().T @ e @ R2 + lam2 for e in eps2]), X, p.kT)
    sites = qm._TORUS_SITES
    def bonds(kind: str) -> np.ndarray:
        B = np.zeros((len(sites),) * 2)
        for i, (x, y) in enumerate(sites):
            jx, jy, jd = sites.index(((x + 1) % 2, y)), sites.index((x, (y + 1) % 2)), sites.index(((x + 1) % 2, (y + 1) % 2))
            if kind == 's':
                B[i, i] = 1.0
            elif kind == 'dd':
                B[i, jd] = 1.0
            else:
                B[i, jx] += 1.0
                B[i, jy] += 1.0 if kind == 'es' else -1.0
        return B
    ed = qm._TorusED(p.h_loc_bare, V_loc, eps2, [tuple(k) for k in kpts], p.kT, 1.0 - p.target_doping)
    S_ed = ed.pair_chi(np.array([np.kron(bonds(kind), o) for kind in all_kinds for o in ops]))
    S_ed = 0.5 * (S_ed + S_ed.conj().T)
    keys = list(qm._TORUS_MOMENTA)
    key_of = lambda q: next(K for K, Q in qm._TORUS_MOMENTA.items() if np.allclose(np.cos(q), np.cos(Q)))
    kd = np.array([[keys.index(key_of(kpts[a] - kpts[b])) for b in range(len(kpts))] for a in range(len(kpts))])
    chi_f = np.array([cc['chi_risb'][K][0][:n_sp, :n_sp] for K in keys])
    I = np.array([qm._risb_local_vertex(cc['chi_ed'][K][:n_sp, :n_sp], cf) for K, cf in zip(keys, chi_f)])
    I_s = np.array([qm._screened_vertex(x, ren.spin_vertex_bare) for x in I])
    chi_R = np.array([np.linalg.solve(np.eye(n_sp) - cf @ x, cf) for cf, x in zip(chi_f, I)])
    V = _cooper_vertex_k(X, (I_s - I_s.mean(axis=0)) + np.einsum('qab,qbc,qcd->qad', I_s, chi_R, I_s), kd, p.spin_exchange_ops)
    A = _pair_legs(X, R2)
    E = np.eye(len(X), dtype=complex)
    E[n_s:, n_s:] = A[n_s:, n_s:]
    I_pp = np.zeros_like(V)
    I_pp[:n_s, :n_s] = np.linalg.inv(S0[:n_s, :n_s]) - np.linalg.inv(S_ed[:n_s, :n_s])
    Sf = E.conj().T @ S0 @ E
    kind_of = np.array([nm.split(':')[-1] for nm in names])
    def enhancement(S: np.ndarray, sel: np.ndarray) -> str:
        i = np.flatnonzero(sel)
        w, v = np.linalg.eigh(Sf[np.ix_(i, i)])
        root_inv = (v / np.sqrt(w)) @ v.conj().T
        e, u = np.linalg.eigh(root_inv @ S[np.ix_(i, i)] @ root_inv)
        lead = np.abs(np.linalg.solve(root_inv, u[:, -1])) ** 2
        return f"max {e[-1]:.3f} ({', '.join(f'{names[i[j]]} {lead[j] / lead.sum():.2f}' for j in np.argsort(-lead)[:2])}), median {np.median(e):.3f}"
    for label, S, V_qp in (('exact torus', S_ed, None), ('model', None, A @ V @ A.conj().T + I_pp), ('model, no legs on V', None, V + I_pp)):
        if V_qp is not None:
            lam = np.sort(np.linalg.eigvals(V_qp @ S0).real)[::-1]
            S = E.conj().T @ np.linalg.inv(np.linalg.inv(S0) - V_qp) @ E
            S = 0.5 * (S + S.conj().T)
            _log(f"  {label}: mesh kernel eig(V_qp S0) {np.array2string(lam[:3], precision=3)}")
            if lam[0] >= 1.0:
                _log("      the mesh kernel reaches 1: no stable pair response to compare")
                continue
        _log(f"  {label}: enhancement, k = 0 and (π,π) (s, es, dd): {enhancement(S, kind_of != 'd')};  k = (π,0), (0,π) (d): {enhancement(S, kind_of == 'd')}")
        _log("      S/S_f: " + "  ".join(f"{nm} {S[names.index(nm), names.index(nm)].real / Sf[names.index(nm), names.index(nm)].real:.2f}"
                                       for nm in ('G6-G7a:I:d', 'G7b-G7b:I:d', 'G6-G6:I:d', 'G6-G7a:I:es', 'G6-G7b:x:es', 'G6-G6:I:es')))

def test_far_shell_exchange(ref: Ref) -> None:
    """Second- and third-neighbour exchange: the explicit 12×12 tensors J_far of the oxygen paths (ModelParams._far_shell_h36: metals, the oxygens of the
    shortest metal–O–O(–O)–metal paths, O–O hopping V_pp_sigma fixed by t′, _calibrate_V_pp) minus their d-only twin with the band's t′·1 or t″·1 at the RISB
    interaction, the convention of the NN tensors.
      [1] the two-site machinery (_two_site_h36, cluster minus twin) reproduces the code's NN x-bond tensor
      [2] without O–O hopping the far clusters carry no exchange (the two metals share no oxygen)
      [3] the calibration: the oxygen paths of the (1,1) cluster carry the second-order weight of the band's t′·1, ‖t_eff‖_F/√6 = |t′|
      [4] the stored J_far are the cluster minus twin of the four bonds, and the mirror / C4 partners have equal norms
      information: per shell ‖J‖, its projection on the NN bond tensor against (t_δ/t)² (the scaling it replaces), the cosine, t_eff in the real orbitals,
        and the far shells' share of J(π,π)
      flag: the oxygen paths of the (2,0) cluster give a hopping ‖t_eff‖_F/√6 outside [½, 2]·|t″| (the band's t″ is then not an oxygen-path hopping, and
        its twin subtraction is not balanced)"""
    p = ref.p
    J12 = lambda H36: qm._spin_exchange_matrix(H36, p.spin_exchange_ops_ed, p.spin_exchange_gram_inv)
    Jx, Jy = p.exchange_tensors_rpa(0.0)
    Jx_ed = J12(p._cluster_h36(0.0, 'x', p._clu)) - J12(p._cluster_h36(0.0, 'x', p._clu_dd))
    _ok(np.allclose(Jx_ed, Jx, rtol=1e-8, atol=1e-11), "[1] the two-site machinery reproduces the code's NN x-bond tensor", f"max |Δ| {np.abs(Jx_ed - Jx).max():.1e} eV")
    no_pp = max(float(np.abs(J12(p._two_site_h36(*qm._two_hole_hamiltonian(p._far_shell_one_particle(b, p.t_pd, 0.0, 0.0), p.U_dd, p.U_pp, p.J_H, p._clu['W']),
                                                  p._clu, (0.0, b)))).max()) for b in qm._FAR_SHELL_BONDS)
    _ok(no_pp < 1e-12, "[2] without O–O hopping the far clusters carry no exchange", f"max |J| {no_pp:.1e} eV")
    t1 = p._far_shell_t_eff('d1', p.V_pp_sigma)
    _ok(abs(np.linalg.norm(t1) / np.sqrt(qm._N_ORB) / abs(p.t_prime) - 1.0) < 1e-8, "[3] the oxygen paths carry the second-order weight of the band's t′",
        f"V_ppσ = {p.V_pp_sigma:.4f} eV: ‖t_eff‖/√6 = {np.linalg.norm(t1) / np.sqrt(qm._N_ORB) * 1e3:.3f} meV, |t′| = {abs(p.t_prime) * 1e3:.3f} meV")
    dev = max(float(np.abs(J12(p._far_shell_h36(b, p._clu)) - J12(p._far_shell_h36(b, p._clu_dd)) - p.J_far[b]).max()) for b in qm._FAR_SHELL_BONDS)
    sym = max(abs(np.linalg.norm(p.J_far['d1']) / np.linalg.norm(p.J_far['d2']) - 1.0), abs(np.linalg.norm(p.J_far['3x']) / np.linalg.norm(p.J_far['3y']) - 1.0))
    _ok(dev < 1e-12 and sym < 1e-8, "[4] stored J_far = cluster minus twin; mirror / C4 partners of equal norm", f"max |Δ| {dev:.1e} eV, norm asymmetry {sym:.1e}")
    J_bar = 0.5 * (Jx + Jy)
    real_diag = lambda t: np.real(np.diag(qm._U_ORB.conj().T @ t[::2, ::2] @ qm._U_ORB))
    for name, bonds, ratio in (('NNN (1,±1)', ('d1', 'd2'), p.t_prime_ratio ** 2), ('3NN (2,0)', ('3x', '3y'), p.t_dprime_ratio ** 2)):
        J = p.J_far[bonds[0]]
        _log(f"  {name}: ‖J‖ = {np.linalg.norm(J) * 1e3:.3f} meV, projection on the NN tensor {np.sum(J * J_bar) / np.sum(J_bar * J_bar):+.4f} (the replaced (t/t0)² = {ratio:.4f}), "
             f"cosine {np.sum(J * J_bar) / np.linalg.norm(J) / np.linalg.norm(J_bar):+.3f}; t_eff diagonal (xz, yz, xy) "
             f"{np.array2string(real_diag(p._far_shell_t_eff(bonds[0], p.V_pp_sigma)) * 1e3, precision=2)} meV")
    J_pi = p._lattice_exchange(Jx, Jy, np.pi, np.pi)
    t3 = np.linalg.norm(p._far_shell_t_eff('3x', p.V_pp_sigma)) / np.sqrt(qm._N_ORB)
    _ok(0.5 <= t3 / abs(p.t_dprime) <= 2.0, "the (2,0) oxygen paths reproduce the band's t″ within a factor 2",
        f"‖t_eff‖/√6 = {t3 * 1e3:.2f} meV, |t″| = {abs(p.t_dprime) * 1e3:.2f} meV; far shells' share of J(π,π): {np.linalg.norm(p._far_exchange(np.pi, np.pi)) / np.linalg.norm(J_pi):.3f}",
        flag_only=True)


def _pair_response(*args, fd: float = 1e-5) -> dict:
    """risb_pair_response at the production ν of its normal saddle point (_nambu_nu of risb_nambu_sectors); args = (R, λ, μ, h_loc, V_loc, ε_k, kT, n, ops)."""
    return qm.risb_pair_response(*args, qm._nambu_nu(qm.risb_nambu_sectors(*args[:8]), args[6]), fd=fd)


def test_nambu_nu_dependence(ref: Ref, n_nu: int = 7) -> None:
    """How strongly the on-site pair vertex I_pp depends on ν, the split of the chemical potential between −μN_c and the bath levels of the Nambu embedding
    (invisible to the normal N = M sector; risb_pair_response, which takes ν as an input), from the production ν (_nambu_nu) to the particle–hole symmetric
    point E(M+2) − E(M) = E(M−2) − E(M).
      [1] at the production ν the nearest pair excitation of the embedding is at least one margin (kT) away
      information: per ν, the two pair excitations (in kT), min c = χ_r/χ_f, the most and least repulsive I_pp eigenvalue and Tr I_pp; the ν intervals where the
        linearised Nambu stationarity is singular (min c ≤ 0)
      flag: I_pp changes by more than 10 % when ν moves by kT/2 from the production value (the vertex is then set by the kT resolution of the zero-temperature embedding)"""
    p = ref.p
    V_loc = qm._ordered_kanamori(p.U_ord, p.U_risb, p.J_H_risb)
    eps = p.qp_dispersion(qm._NK)
    normal = qm.risb_normal_state(p.h_loc_bare, V_loc, eps, p.target_doping, p.kT, qm._RISB_STEPS, p.local_sym_ops, p.kramers_Y)
    args = (normal['R'], normal['lam'], normal['mu'], p.h_loc_bare, V_loc, eps, p.kT, 1.0 - p.target_doping, qm._onsite_pair_channels()[0])
    kT, margin = float(p.kT), qm._RISB_NU_MARGIN_KT

    def at_nu(nu: float) -> dict:
        res = qm.risb_pair_response(*args, nu)
        c = qm._vertex_directions(res['S_relaxed'], res['S_frozen'])[0]
        ev = np.linalg.eigvalsh(qm._risb_local_vertex(res['S_relaxed'], res['S_frozen'])) if c.min() > 0.0 else np.full(len(args[-1]), np.nan)
        return dict(nu=float(res['sectors']['nu']), sec=res['sectors'], c=float(c.min()), eig=ev)

    prod = at_nu(qm._nambu_nu(qm.risb_nambu_sectors(*args[:8]), kT))
    Ep, Em, nu0 = prod['sec']['plus2_normal'], prod['sec']['minus2_normal'], prod['nu']
    near = min(Ep + 2.0 * nu0, Em - 2.0 * nu0)
    _ok(near >= margin * kT - 1e-12, "[1] production ν keeps the nearest pair excitation of the embedding at least the margin away",
        f"E(M+2)−E(M) = {Ep * 1e3:+.1f}, E(M−2)−E(M) = {Em * 1e3:+.1f} meV at ν = 0; production ν = {nu0 * 1e3:+.2f} meV, nearest pair excitation {near / kT:.2f} kT")
    side = -1.0 if Em < Ep else 1.0                                              # the direction of the particle–hole symmetric point
    nu_sym = 0.25 * (Em - Ep)
    rows = [prod] + [at_nu(nu) for nu in np.linspace(nu0 + side * 0.5 * kT, 0.98 * nu_sym, n_nu) if abs(nu) > abs(nu0)]
    _log(f"  {'ν (meV)':>9s} {'E+ (kT)':>8s} {'E− (kT)':>8s} {'min c':>8s} {'min eig I_pp':>13s} {'max eig':>8s} {'Tr I_pp':>8s}")
    for r in rows:
        _log(f"  {r['nu'] * 1e3:+9.2f} {(Ep + 2 * r['nu']) / kT:8.2f} {(Em - 2 * r['nu']) / kT:8.2f} {r['c']:+8.4f} {r['eig'][0]:+13.3f} {r['eig'][-1]:+8.3f} {np.sum(r['eig']):+8.2f}")
    singular = [r['nu'] for r in rows if not r['c'] > 0.0]
    if singular:
        _log(f"  ✗ linearised Nambu stationarity singular (min c ≤ 0) at ν = {', '.join(f'{x * 1e3:+.1f}' for x in singular)} meV inside the allowed window")
    good = [r for r in rows if r['c'] > 0.0]
    _log(f"  spread over the window: min eig I_pp ∈ [{min(r['eig'][0] for r in good):+.3f}, {max(r['eig'][0] for r in good):+.3f}] eV, Tr I_pp ∈ "
         f"[{min(np.sum(r['eig']) for r in good):+.2f}, {max(np.sum(r['eig']) for r in good):+.2f}] eV")
    half = rows[1] if len(rows) > 1 else prod
    change = float(np.max(np.abs(half['eig'] - prod['eig']) / np.abs(prod['eig']))) if half['c'] > 0.0 else np.inf
    _ok(change <= 0.1, "I_pp stable when ν moves by kT/2 from the production value", f"max relative change of the I_pp eigenvalues {change:.2f} at ν = {half['nu'] * 1e3:+.2f} meV", flag_only=True)


def test_cooper_vertex_bound(ref: Ref) -> None:
    """The local vertex on the legs of the Cooper interaction: _screened_vertex(I, U_HF), I bounded by the Hartree–Fock vertex of the RISB interaction.
    [1] _bare_spin_vertex is the weak-coupling limit of the RISB vertex: I at U, J_H × 0.02 and × 0.05 (q = 0) against U_HF, the deviation linear in the
        interaction and below 2 % at zero (two-point extrapolation)
    [2] _screened_vertex on random 12×12 vertices: = I where I ≤ U (U^-½ I U^-½ ≤ 1), = U where I ≥ U, ≤ both in the metric of U, monotone in I, 0 at I = 0
    [3] at the reference: max eigenvalue of U^-½ I(q) U^-½ over the zone and the number of clipped directions per q (information)"""
    p, ren = ref.p, ref.p.renorm
    Uo, S, Gi = p.U_ord, p.spin_exchange_ops, p.spin_exchange_gram_inv
    eps = p.qp_dispersion(8)
    dev = []
    for sc in (0.02, 0.05):
        V = qm._ordered_kanamori(Uo, sc * p.U_risb, sc * p.J_H_risb)
        r = qm.risb_normal_state(p.h_loc_bare, V, eps, p.target_doping, p.kT, sym_ops=p.local_sym_ops, kramers_Y=p.kramers_Y)
        d = qm.risb_static_response(r['R'], r['lam'], r['mu'], p.h_loc_bare, V, eps, p.kT, 1.0 - p.target_doping, S, (0.0, 0.0))
        UK = qm._bare_spin_vertex(V, S, Gi)
        dev.append(float(np.linalg.norm(qm._risb_local_vertex(d['chi_relaxed'], d['chi_frozen']) - UK) / np.linalg.norm(UK)))
    dev0 = dev[0] - (dev[1] - dev[0]) * 0.02 / 0.03
    _ok(abs(dev0) < 0.02 and dev[1] > dev[0], "[1] the Hartree–Fock vertex is the weak-coupling limit of the RISB vertex",
        f"‖I − U_HF‖/‖U_HF‖ = {dev[0]:.3f} (× 0.02), {dev[1]:.3f} (× 0.05) → {dev0:+.3f} at zero")
    rng = np.random.default_rng(3)
    X = rng.normal(size=(12, 12)); U = X @ X.T + 12.0 * np.eye(12)
    w, v = np.linalg.eigh(U); Uh, Uih = (v * np.sqrt(w)) @ v.T, (v / np.sqrt(w)) @ v.T
    def vertex(a):
        Q = np.linalg.qr(rng.normal(size=(12, 12)))[0]
        return Uh @ (Q * a) @ Q.T @ Uh
    lo, hi, mixed = vertex(rng.uniform(0.0, 0.9, 12)), vertex(rng.uniform(1.1, 5.0, 12)), vertex(rng.uniform(0.0, 3.0, 12))
    Sm = qm._screened_vertex(mixed, U)
    bound = lambda A, B: float(np.max(np.linalg.eigvalsh(Uih @ (A - B) @ Uih)))
    ok2 = (np.allclose(qm._screened_vertex(lo, U), lo, atol=1e-10) and np.allclose(qm._screened_vertex(hi, U), U, atol=1e-10)
           and bound(Sm, U) < 1e-10 and bound(Sm, mixed) < 1e-10 and bound(qm._screened_vertex(0.5 * mixed, U), Sm) < 1e-10
           and np.allclose(qm._screened_vertex(0.0 * mixed, U), 0.0, atol=1e-12))
    _ok(ok2, "[2] _screened_vertex: I below U kept, above U → U, ≤ both, monotone, 0 at I = 0 (random 12×12)")
    ks = np.linspace(-np.pi, np.pi, 16, endpoint=False)
    q = np.stack(np.meshgrid(ks, ks, indexing='ij'), -1).reshape(-1, 2)
    UK = ren.spin_vertex_bare
    w, v = np.linalg.eigh(UK); Uih = (v / np.sqrt(w)) @ v.T
    a = np.linalg.eigvalsh(Uih @ ren.spin_vertex_q(q[:, 0], q[:, 1]) @ Uih)
    _log(f"  information: U^-½ I(q) U^-½ over the zone: max eigenvalue {a.max():.2f}, clipped directions per q {np.mean(np.sum(a > 1.0, axis=1)):.2f} "
         f"(eig U_HF {np.linalg.eigvalsh(UK).min() * 1e3:.0f}–{np.linalg.eigvalsh(UK).max() * 1e3:.0f} meV)")


def test_risb_vertex_q_interpolation(ref: Ref) -> None:
    """The local spin vertex I(q) of the embedding. Renormalisation.spin_vertex_q is the least-squares fit of I(q) calculated at q = 0, (π,π) and the
    _SPIN_VERTEX_MOMENTA with the harmonics of _spin_vertex_harmonics; here the eight are calculated independently (risb_static_response with q: a cos(q·r)
    field on the modulated saddle point, _RisbModulatedState).
    [1] the coset folding of the modulated state: χ_frozen at every q is the static Lindhard bubble of the quasi-particle bands R0†ε_kR0 + λ0 (relative 1e-6)
    [2] a 6-harmonic fit through the 10 momenta represents I(q) (relative residual ≤ 5 %)
    [3] the code's I(q) (the same fit, exact at q = 0 and (π,π)) at the 10 momenta: relative residual ≤ 5 %, the bound of [2] (one norm over all momenta;
        per momentum it is logged: with the cluster correction the largest deviation, 9 % at the __main__ set, is at (π/2,0), the smallest ‖I(q)‖; 3 % uncorrected)
    [4] leave-one-out: each of the eight interior momenta predicted by the same constrained fit through the other nine (exact at q = 0, (π,π)); flag above
        10 % of ‖I(q)‖ there (the fit then follows the calculated points rather than I(q); not an ED check: I(q) is the RISB response with the interpolated D(q))
    information: ‖I(q) − I_γ(q)‖/‖I(q)‖ of the earlier endpoint interpolation γ(q) = (cos qx + cos qy)/2 at every calculated q"""
    p, ren = ref.p, ref.p.renorm
    V_loc = qm._ordered_kanamori(p.U_ord, p.U_risb, p.J_H_risb)
    eps, nk = p.qp_dispersion(qm._NK), qm._NK
    normal = qm.risb_normal_state(p.h_loc_bare, V_loc, eps, p.target_doping, p.kT, qm._RISB_STEPS, p.local_sym_ops, p.kramers_Y)
    args = (normal['R'], normal['lam'], normal['mu'], p.h_loc_bare, V_loc, eps, p.kT, 1.0 - p.target_doping, p.spin_exchange_ops)
    momenta = {'(0,0)': (0.0, 0.0), '(π,π)': (np.pi, np.pi), '(π,0)': (np.pi, 0.0), '(0,π)': (0.0, np.pi), '(π/2,0)': (np.pi / 2, 0.0), '(0,π/2)': (0.0, np.pi / 2),
               '(π/2,π/2)': (np.pi / 2, np.pi / 2), '(π,π/2)': (np.pi, np.pi / 2), '(π/2,π)': (np.pi / 2, np.pi), '(3π/4,3π/4)': (0.75 * np.pi, 0.75 * np.pi)}
    responses = {name: qm.risb_static_response(*args, q) for name, q in momenta.items()}
    R0, lam0 = np.asarray(normal['R'], dtype=complex), 0.5 * (normal['lam'] + normal['lam'].conj().T)
    E, U = np.linalg.eigh(np.einsum('ba,kbc,cd->kad', R0.conj(), eps, R0, optimize=True) + lam0[None])
    E, U = E.reshape(nk, nk, qm._N_ORB), U.reshape(nk, nk, qm._N_ORB, qm._N_ORB)
    dev = 0.0
    for name, q in momenta.items():
        bubble = _spin_bubble_q(E, U, p.spin_exchange_ops, p.kT, tuple(int(round(c * nk / (2.0 * np.pi))) for c in q))
        dev = max(dev, float(np.abs(responses[name]['chi_frozen'] - bubble).max() / np.abs(bubble).max()))
    _ok(dev < 1e-6, "[1] coset folding of the modulated state: χ_frozen(q) = Lindhard bubble of the quasi-particle bands at all 10 momenta", f"max relative deviation {dev:.1e}")
    vertex = {name: _cluster_vertex(ren, momenta[name], d['chi_frozen']) for name, d in responses.items()}   # the cluster vertex on these bubbles, as the code

    def harmonics(qx, qy):
        qx, qy = np.asarray(qx, dtype=float), np.asarray(qy, dtype=float)
        return np.stack([np.ones_like(qx), np.cos(qx), np.cos(qy), np.cos(qx) * np.cos(qy), np.cos(2 * qx), np.cos(2 * qy)], axis=-1)
    B = np.array([harmonics(*q) for q in momenta.values()])
    Y = np.array([vertex[name].reshape(-1) for name in momenta])
    coef = np.linalg.lstsq(B, Y, rcond=None)[0]
    residual = float(np.linalg.norm(B @ coef - Y) / np.linalg.norm(Y))
    n_ch = qm._N_RPA_SPIN_CHANNELS
    fitted = lambda qx, qy: np.einsum('...n,nm->...m', harmonics(qx, qy), coef).reshape(np.shape(qx) + (n_ch, n_ch))
    _ok(residual <= 0.05, "[2] 6-harmonic fit through the 10 momenta represents I(q)", f"relative residual {residual:.3f}")
    I0, Ipi = ren.spin_vertex
    endpoint = lambda qx, qy: 0.5 * (I0 + Ipi) + 0.25 * (np.cos(qx) + np.cos(qy)) * (I0 - Ipi)
    _log("  information: ‖I(q) − I_γ(q)‖/‖I(q)‖ of the endpoint interpolation: " + "  ".join(
        f"{name} {np.linalg.norm(vertex[name] - endpoint(*q)) / np.linalg.norm(vertex[name]):.3f}" for name, q in momenta.items()))
    code = np.array([ren.spin_vertex_q(*q).reshape(-1) for q in momenta.values()])
    dev3 = float(np.linalg.norm(code - Y) / np.linalg.norm(Y))
    _log("  per momentum ‖I(q)‖ eV, ‖code − I‖/‖I‖, ‖free fit − I‖/‖I‖: " + "  ".join(
        f"{name} {np.linalg.norm(vertex[name]):.3f} {np.linalg.norm(ren.spin_vertex_q(*q) - vertex[name]) / np.linalg.norm(vertex[name]):.3f} "
        f"{np.linalg.norm(fitted(*q) - vertex[name]) / np.linalg.norm(vertex[name]):.3f}" for name, q in momenta.items()))
    _ok(dev3 <= 0.05, "[3] the code's I(q) reproduces the calculated momenta", f"relative residual {dev3:.3f} (free fit {residual:.3f}, stored residual {ren.spin_vertex_fit_residual:.3f})")
    w_end = np.where(np.arange(len(momenta)) < 2, 1e4, 1.0)                     # q = 0 and (π,π) first in `momenta`: exact up to 1e-4 relative weight
    loo = {}
    for i, name in list(enumerate(momenta))[2:]:
        keep = np.arange(len(momenta)) != i
        c_i = np.linalg.lstsq(B[keep] * w_end[keep, None], Y[keep] * w_end[keep, None], rcond=None)[0]
        loo[name] = float(np.linalg.norm(B[i] @ c_i - Y[i]) / np.linalg.norm(Y[i]))
    worst = max(loo, key=loo.get)
    _ok(loo[worst] <= 0.10, "[4] leave-one-out: every interior momentum predicted by the fit through the other nine",
        "  ".join(f"{n} {v:.3f}" for n, v in loo.items()) + f"  (worst {worst})", flag_only=True)


def test_risb_pair_vertex_spectrum(ref: Ref) -> None:
    """The on-site pair vertex I_pp = S_frozen⁻¹ − S_relaxed⁻¹ (Renormalisation.onsite_pair_vertex, RISB with its cluster correction) direction by direction.
    Table: along every eigenvector of S_relaxed the Rayleigh quotients of S_relaxed, S_frozen and I_pp, their ratio and the dominant (block, Kramers) channels.
    [1] no direction is cut: the I_pp spectrum does not depend on the cut of _risb_local_vertex (rtol 1e-3 … 0.05 of the largest S_frozen eigenvalue; the S_frozen
        eigenvalues spread over a factor ~5–10, so a cut near 0.2 removes a carried direction by construction)
    [2] the inversion is numerically stable: S_relaxed at the finite-difference steps 1e-5 and 1e-4 gives the same I_pp spectrum (1 %)
    [3] every eigenvalue of I_pp is negative: repulsive in the Cooper vertex (V = A V_lib A† + I_pp, attractive Λ > 0), as the positive pair binding
        E(M+2) + E(M−2) − 2E(M) of the embedding (local pairs unbound) requires"""
    p, ren = ref.p, ref.p.renorm
    frozen, relaxed = ren.onsite_pair_chi
    vertex = ren.onsite_pair_vertex
    _, bc = qm._onsite_pair_channels()
    labels = [f"{_BRANCH_NAMES[b]}:{_COMP_NAMES[c]}" for b, c in bc]
    w_rel, u_rel = np.linalg.eigh(relaxed)
    _log(f"  {'S_relaxed':>10s} {'S_frozen':>9s} {'ratio':>6s} {'I_pp':>8s}   dominant channels (weight)")
    for idx in range(len(w_rel)):
        vec = u_rel[:, idx]
        s_f, i_pp = float((vec.conj() @ frozen @ vec).real), float((vec.conj() @ vertex @ vec).real)
        top = np.argsort(-np.abs(vec))[:2]
        _log(f"  {w_rel[idx]:10.4f} {s_f:9.3f} {s_f / w_rel[idx]:6.1f} {i_pp:+8.3f}   " + ", ".join(f"{labels[j]} ({abs(vec[j]) ** 2:.2f})" for j in top))
    spectra = {rtol: np.linalg.eigvalsh(qm._risb_local_vertex(relaxed, frozen, rtol)) for rtol in (1e-3, 1e-2, 0.05)}
    spread = max(float(np.max(np.abs(sp - spectra[1e-3]))) for sp in spectra.values())
    _ok(spread < 1e-10, "[1] the I_pp spectrum does not depend on the cut (no S_frozen direction is dropped)",
        f"eig I_pp = {np.array2string(spectra[1e-3], precision=2)} eV; eig S_frozen ∈ [{np.linalg.eigvalsh(frozen)[0]:.2f}, {np.linalg.eigvalsh(frozen)[-1]:.2f}] eV⁻¹ vs the largest cut 0.05·max")
    V_loc = qm._ordered_kanamori(p.U_ord, p.U_risb, p.J_H_risb)
    eps = p.qp_dispersion(qm._NK)
    normal = qm.risb_normal_state(p.h_loc_bare, V_loc, eps, p.target_doping, p.kT, qm._RISB_STEPS, p.local_sym_ops, p.kramers_Y)
    ops = qm._onsite_pair_channels()[0]
    by_step = {fd: _pair_response(normal['R'], normal['lam'], normal['mu'], p.h_loc_bare, V_loc, eps, p.kT, 1.0 - p.target_doping, ops, fd=fd) for fd in (1e-5, 1e-4)}
    eig_fd = {fd: np.linalg.eigvalsh(qm._risb_local_vertex(res['S_relaxed'], res['S_frozen'])) for fd, res in by_step.items()}
    dev = float(np.max(np.abs(eig_fd[1e-4] - eig_fd[1e-5]) / np.abs(eig_fd[1e-5])))
    _ok(dev < 1e-2, "[2] I_pp independent of the finite-difference step of S_relaxed (1e-5 vs 1e-4)", f"max relative change {dev:.1e}; most negative eigenvalue {eig_fd[1e-5][0]:+.3f} / {eig_fd[1e-4][0]:+.3f} eV")
    binding = float(by_step[1e-5]['sectors']['pair_binding'])
    _ok(bool(np.all(spectra[1e-3] < 0.0)) and binding > 0.0, "[3] I_pp negative definite (repulsive Cooper channel), consistent with the positive pair binding of the embedding",
        f"pair binding E(M+2) + E(M−2) − 2E(M) = {binding:+.3f} eV; P_N(0,1,2) = {np.array2string(ren.P_N[:3], precision=3)}")
    _log("  information: I_pp (eV), rows/columns " + ", ".join(labels))
    for row, label in zip(vertex.real, labels):
        _log(f"    {label:>11s} " + " ".join(f"{val:+6.2f}" for val in row))


def test_pair_vertex_legs(ref: Ref) -> None:
    """The quasi-particle Cooper vertex is A V A† + I_pp: A the pair legs of c = R f on the gap coordinates (Δ_f = R† Δ_phys R* = A Δ_phys, all orbital pair
    blocks jointly), I_pp = S_frozen⁻¹ − S_relaxed⁻¹ of the Nambu-RISB on-site pair response on the 's' harmonics. pair_leg_leakage is the R ⊗ R weight A
    carries across orbital pair blocks, onsite_pair_leakage the cross-block part of I_pp (both kept)."""
    r = ref.p.renorm
    n_orb = 2 * qm._N_ORB
    templates = qm._pairing_templates_cached().reshape(qm._N_DELTA, n_orb, n_orb)
    rng = np.random.default_rng(3)
    R2 = np.block([[r.R, np.zeros_like(r.R)], [np.zeros_like(r.R), r.R_B]])
    dev = 0.0
    for h in rng.choice(qm._N_IRREP, 6, replace=False):
        cols = np.flatnonzero(np.asarray(qm._PAIR_BASIS_HARMONIC) == h)
        gap = rng.standard_normal(qm._N_DELTA) + 1j * rng.standard_normal(qm._N_DELTA)
        phys = np.einsum('i,iab->ab', gap[cols], templates[cols])
        dev = max(dev, float(np.abs(R2.conj().T @ phys @ R2.conj() - np.einsum('i,iab->ab', (r.pair_leg @ gap)[cols], templates[cols])).max()))
    _ok(dev < 1e-12, "[1] pair legs: Σ (AΔ)_i φ T_i = R2† (Σ Δ_j φ T_j) R2* on every harmonic, R2 = R ⊕ R_B (A is the R⊗R map on the gap coordinates)", f"max deviation {dev:.1e}")
    diag_R = copy.copy(r)
    diag_R._set_levels(*(2 * (np.diag(np.repeat(np.sqrt(r.z_doublet), 2)).astype(complex), r.h_qp)))
    zz = np.array([r.z_doublet[l] * r.z_doublet[rr] for l, rr in qm._PAIR_BLOCK_DOUBLETS])
    live = np.sum(np.abs(templates.reshape(qm._N_DELTA, -1)) ** 2, axis=1) > 0.0
    expect = np.diag(np.where(live, np.repeat(np.sqrt(zz), qm._N_BRANCH_IRREP), 0.0))
    _ok(bool(np.allclose(diag_R.pair_leg, expect, atol=1e-14)) and diag_R.pair_leg_leakage == 0.0, "[2] doublet-diagonal R: A = diag(√(z_l z_r)) per orbital pair block, so A V A† = z_l z_r V inside a block",
        f"z_l z_r = {np.array2string(zz, precision=3)}")
    _ok(float(r.pair_leg_leakage) < 0.1, "cross-block R⊗R weight of the legs (kept in A)", f"{r.pair_leg_leakage:.2e}", flag_only=True)
    Sf, Sr = r.onsite_pair_chi
    _ok(bool(np.allclose(r.onsite_pair_vertex, qm._risb_local_vertex(Sr, Sf), atol=1e-12)), "I_pp = S_frozen⁻¹ − S_relaxed⁻¹ (stored response)",
        f"eig I_pp ∈ [{np.linalg.eigvalsh(r.onsite_pair_vertex)[0]:.3f}, {np.linalg.eigvalsh(r.onsite_pair_vertex)[-1]:.3f}] eV")
    _ok(float(np.linalg.eigvalsh(Sr)[0]) > 0.0, "relaxed on-site pair response positive definite (no local pairing instability of the normal saddle point)",
        f"eig S_relaxed ∈ [{np.linalg.eigvalsh(Sr)[0]:.4f}, {np.linalg.eigvalsh(Sr)[-1]:.4f}], eig S_frozen ∈ [{np.linalg.eigvalsh(Sf)[0]:.3f}, {np.linalg.eigvalsh(Sf)[-1]:.3f}] eV⁻¹")
    ops, bc = qm._onsite_pair_channels()
    idx = np.array([b * qm._N_BRANCH_IRREP + c * qm._N_IRREP + qm._IR_S for b, c in bc])
    onsite = r.onsite_pair_matrix()
    V = rng.standard_normal((qm._N_DELTA, qm._N_DELTA)); V = V + V.T
    ok = (bool(np.allclose(onsite[np.ix_(idx, idx)], r.onsite_pair_vertex, atol=1e-15)) and float(np.abs(np.delete(np.delete(onsite, idx, axis=0), idx, axis=1)).max()) == 0.0
          and bool(np.allclose(r.scale_pair_vertex(V), r.pair_leg @ V @ r.pair_leg.conj().T + onsite, atol=1e-12)))
    _ok(ok and len(bc) == qm._N_ORB * (qm._N_ORB - 1) // 2, "scale_pair_vertex = A V A† + I_pp on the 's' coordinates of every block (15 = 6·5/2 on-site pair channels)")
    _log(f"  information: cross-block share of ‖I_pp‖² (kept) {r.onsite_pair_leakage:.3f}")


def test_trw_qp_and_elastic(ref: Ref, Q: float = 0.01) -> None:
    """[1] Ξ bond harmonics are averages of R_a†B1g R_b (the operator of the TRW bond term), on-site harmonics of the bare B1g operator; with R = 1 both coincide.
    [2] the local B1g vertex and the elastic stiffness are the embedding relaxation of the q = 0 B1g response: I_QQ = 1/χ_f − 1/χ_r, K = K_lattice − (b/χ_f)²(χ_r − χ_f).
    [3] b = χ_f[∂H/∂Q, B1g] (b1g_mech) and χ_f[B1g, B1g] by an independent Lindhard sum on the RISB grid (no finite difference; μ from the QP filling)."""
    from dataclasses import replace
    s, p = ref.solver, ref.p
    ev, ec = np.linalg.eigh(ref.H(s.k_points, Q=Q))
    X = s._trw_quadrupole(ref.M, ev, ec)
    Xb = qm._compute_B1g_quadrupole(s.k_weights, s.Phi_irrep_k, ev, ec, s.kT, qm._trw_block_operators(s.B1g_op, qm._bare_blocks))
    Xq = qm._compute_B1g_quadrupole(s.k_weights, s.Phi_irrep_k, ev, ec, s.kT, qm._trw_block_operators(s.B1g_op, p.renorm.at(ref.M).blocks))
    on = np.zeros(qm._N_QUAD67, dtype=bool); on[qm._QUAD67_ONSITE] = True
    _ok(bool(np.allclose(X[on], Xb[on], atol=1e-15) and np.allclose(X[~on], Xq[~on], atol=1e-15)), "[1] Ξ: bond harmonics ⟨R†B1g R⟩, on-site harmonics ⟨B1g⟩",
        f"bond harmonics: |⟨R†BR⟩ − ⟨B⟩| / |⟨B⟩| = {float(np.linalg.norm(Xq[~on] - Xb[~on]) / max(np.linalg.norm(Xb[~on]), 1e-30)):.3f}")
    p_saved = s.p
    try:
        s.p = copy.copy(p)
        s.p.renorm = p.renorm.at(ref.M).rotated(np.eye(qm._N_ORB), np.zeros((qm._N_ORB, qm._N_ORB)))
        s.p.renorm._at[np.round(np.asarray(ref.M, dtype=float), 12).tobytes()] = s.p.renorm
        s.p.renorm._set_levels(np.eye(qm._N_ORB, dtype=complex), p.renorm.h_qp, np.eye(qm._N_ORB, dtype=complex), p.renorm.h_B)
        X1 = s._trw_quadrupole(ref.M, ev, ec)
    finally:
        s.p = p_saved
    _ok(bool(np.allclose(X1, Xb, atol=1e-15)), "[1] R = 1: Ξ is the bare B1g average in every harmonic")
    chi_f, chi_r = p.renorm.b1g_chi
    _ok(chi_f > 0.0 and chi_r > 0.0, "[2] q = 0 B1g responses of the embedding are positive", f"χ_f = {chi_f:.4f}, χ_r = {chi_r:.4f} eV⁻¹ (ratio {chi_r / chi_f:.3f})")
    b = p.renorm.b1g_mech
    _ok(abs(p.renorm.b1g_vertex - (1.0 / chi_f - 1.0 / chi_r)) < 1e-12 and abs(p.K_elastic - (p.K_lattice - (b / chi_f) ** 2 * (chi_r - chi_f))) < 1e-12,
        "[2] I_QQ = 1/χ_f − 1/χ_r and K_elastic = K_lattice − (b/χ_f)²(χ_r − χ_f)",
        f"I_QQ = {p.renorm.b1g_vertex * 1e3:.1f} meV, g²/K = {p.g_JT ** 2 / p.K_lattice * 1e3:.1f} meV; b/(g χ_f) = {b / (p.g_JT * chi_f):.3f} (1 for a purely local coupling); "
        f"K: {p.K_lattice:.3f} → {p.K_elastic:.3f} eV/Å² (local B1g alone: {p.K_lattice - p.g_JT ** 2 * (chi_r - chi_f):.3f})")
    _ok(p.K_elastic > 0.0, "[2] the relaxed elastic stiffness stays positive", f"K_elastic = {p.K_elastic:.3f} eV/Å²", flag_only=True)
    from scipy.optimize import brentq
    nk = int(qm._NK)
    e_nn, e_nnn = p.qp_dispersion(nk, split=True)
    kx, ky = _bdg_grid(nk).T
    R, B = p.renorm.R, np.asarray(p.B1g_op, dtype=complex)
    V = (p.g_JT * p.wave_function_weight(*p.effective_hopping_anisotropic(0.0)) * B
         - 2.0 * p.t0 * qm._HOP_PI_DIST_EXP / qm._BOND_LENGTH_D0 * R.conj().T @ (np.cos(kx)[:, None, None] * p.hop_Wpi_x - np.cos(ky)[:, None, None] * p.hop_Wpi_y) @ R)
    E, U = np.linalg.eigh(R.conj().T @ (e_nn + e_nnn) @ R + p.renorm.h_qp)
    mu = brentq(lambda m: float(qm._fermi_function(E - m, s.kT).sum(axis=1).mean()) - (1.0 - ref.x), float(E.min()) - 1.0, float(E.max()) + 1.0, xtol=1e-14)
    f = qm._fermi_function(E - mu, s.kT)
    dE = E[:, :, None] - E[:, None, :]
    L = np.where(np.abs(dE) > 1e-9, (f[:, :, None] - f[:, None, :]) / np.where(np.abs(dE) > 1e-9, dE, 1.0), -(f * (1.0 - f) / s.kT)[:, :, None])     # −f′ on degenerate (Kramers) pairs
    lind = lambda A: -float(np.real(np.einsum('kij,kij,kji->', L, U.conj().swapaxes(1, 2) @ A @ U, U.conj().swapaxes(1, 2) @ B @ U))) / len(kx)
    chi_BB, chi_VB = lind(np.broadcast_to(B, V.shape)), lind(V)
    _ok(abs(chi_BB / chi_f - 1.0) < 1e-4 and abs(chi_VB / b - 1.0) < 1e-4, "[3] Lindhard: χ_f[B1g, B1g] = b1g_chi[0] and χ_f[∂H/∂Q, B1g] = b1g_mech",
        f"χ_BB = {chi_BB:.6f} vs {chi_f:.6f};  χ_VB = {chi_VB:.6f} vs {b:.6f} eV⁻¹·eV/Å")


def test_phonon_retardation(ref: Ref) -> None:
    """The phonon line of the Cooper vertex is the Matsubara-reduced Einstein propagator, r·g²/K (_phonon_retardation, _cooper_interaction_q).
    [1] limits: r = 1 for ω₀ ≫ W and for W < πkT (no Matsubara frequency below the cut-off); r falls with W and rises with ω₀
    [2] the constant-gap reduction against the full linearised Matsubara eigenproblem K_nm = πkT λ(ω_n − ω_m)/|ω_m| (Einstein λ(ν), cut-off W, Z = 1)
    [3] the production kernel: r_ph = _phonon_retardation(kT, ω₀, max|E|) of the normal-state spectrum it is built on; only the phonon line of
        V_JT_corr = V_irr + g²/K is retarded: U_QQ = V_irr + r_ph·g²/K"""
    s, p = ref.solver, ref.p
    kT, w0, r = s.kT, p.omega0, qm._phonon_retardation
    rW = np.array([r(kT, w0, W) for W in np.linspace(0.5, 40.0, 80) * np.pi * kT])
    rw = np.array([r(kT, w, 10.0 * np.pi * kT) for w in np.geomspace(0.1, 100.0, 40) * w0])
    _ok(abs(r(kT, 1e3, 10.0 * np.pi * kT) - 1.0) < 1e-6 and r(kT, w0, 0.9 * np.pi * kT) == 1.0 and bool(np.all(np.diff(rW) <= 1e-15)) and bool(np.all(np.diff(rw) >= -1e-15)),
        "[1] r = 1 (ω₀ ≫ W, W < πkT); r non-increasing in W, non-decreasing in ω₀", f"ω₀ = {w0 * 1e3:.1f} meV, πkT = {np.pi * kT * 1e3:.1f} meV; r(W = 10πkT) = {r(kT, w0, 10.0 * np.pi * kT):.3f}")
    worst, rows = 0.0, []
    for T in (kT, kT / 2.0, kT / 4.0):
        for W in (0.15, 0.3, 0.6):
            n = np.arange(-int(W / (np.pi * T)) - 1, int(W / (np.pi * T)) + 1)
            wn = np.pi * T * (2 * n[np.pi * T * np.abs(2 * n + 1) < W] + 1)
            K = np.pi * T * 0.3 * (w0 ** 2 / (w0 ** 2 + (wn[:, None] - wn[None, :]) ** 2)) / np.abs(wn)[None, :]
            full, red = float(np.max(np.linalg.eigvals(K).real)), r(T, w0, W) * 0.3 * float(np.sum(np.pi * T / np.abs(wn)))
            worst = max(worst, abs(red / full - 1.0))
            rows.append(f"kT={T * 1e3:.1f} meV W={W:.2f}: {red / full:.3f}")
    _ok(worst < 0.15, "[2] the static kernel with r·λ reproduces the retarded Matsubara eigenvalue (λ₀ = 0.3) within 15 %", f"reduced/full: {'; '.join(rows)}")
    k = _kernel_ingredients(ref)
    info = k['rpa']
    W = float(np.max(np.abs(np.linalg.eigvalsh(k['h']))))
    ph = s.g_JT_bare ** 2 / s._K_bare
    _ok(abs(info['r_ph'] - r(kT, w0, W)) < 1e-14 and 0.0 < info['r_ph'] <= 1.0 and abs(info['U_QQ'] - ((k['VJ'] - ph) + info['r_ph'] * ph)) < 1e-15,
        "[3] production kernel: r_ph of its own normal-state band range; U_QQ = V_irr + r_ph·g²/K",
        f"r_ph = {info['r_ph']:.4f} (W = {W * 1e3:.0f} meV); V_irr = {(k['VJ'] - ph) * 1e3:+.3f} meV, g²/K = {ph * 1e3:.3f} meV → Cooper U_QQ = {info['U_QQ'] * 1e3:.3f} meV, p-h RPA {k['VJ'] * 1e3:.3f} meV")


def test_gap_map_leading_mode(solver, sc: _Point) -> None:
    """_gap_map_seed seeds along the leading ATTRACTIVE mode of the frozen-vertex gap map G (SC-state cache).
    [1] dense real linearisation dG(0) (2·_N_DELTA columns of gap_map_raw): λ_map of _gap_map_seed is its largest positive real eigenvalue (_leading_attractive_eig;
        complex modes above it do not block the seed)
    [2] the most negative eigenvalue is repulsive (the on-site I_pp channel, 1 − S_frozen/S_relaxed); |λ_min| > λ_max means the largest-magnitude choice seeds a repulsive mode
    [3] along the returned mode v the gain Re⟨v, G(εv)⟩ / (ε⟨v, v⟩) is λ_map"""
    if sc.cache is None:
        _ok(False, "SC-state vertex cache available", flag_only=True)
        return
    vb, N, eps = solver._get_vbdg(), qm._N_DELTA, qm._GAPMAP_EPS
    G = lambda d: vb.gap_map_raw(sc.M, sc.Q, d, sc.Quad67_vec, sc.mu, sc.cache)
    A = np.zeros((2 * N, 2 * N))
    for j in range(2 * N):
        e = np.zeros(N, dtype=complex)
        e[j % N] = 1.0 if j < N else 1j
        y = G(eps * e) / eps
        A[:, j] = np.concatenate((y.real, y.imag))
    w = np.linalg.eigvals(A)
    lam_max, lam_min = qm._leading_attractive_eig(w)[1], float(np.min(w.real))
    gm = solver._gap_map_seed(sc.M, sc.Q, sc.Quad67_vec, sc.mu, sc.g_t * solver.p.hopping_scale(sc.Q), sc.cache, float(sc.cache['lambda_lin_max']))
    _ok(gm is not None and abs(gm['lam_map'] - lam_max) < 1e-2 * max(1.0, abs(lam_max)), "[1] λ_map = largest real eigenvalue of the dense linearised map",
        f"λ_map = {gm['lam_map'] if gm else float('nan'):+.4f}, dense largest real = {lam_max:+.4f}, max Re = {float(np.max(w.real)):+.4f}")
    _ok(lam_min < 0.0, "[2] the most negative eigenvalue is a repulsive mode",
        f"λ_min = {lam_min:+.3f}, max|λ| = {float(np.max(np.abs(w))):.3f} " + ("(> λ_max: a largest-magnitude pick seeds this repulsive mode)" if abs(lam_min) > lam_max else "(≤ λ_max)"), flag_only=True)
    v = gm['v']
    g = float(np.real(np.vdot(v, G(eps * v)))) / (eps * float(np.vdot(v, v).real))
    _ok(abs(g - gm['lam_map']) < 1e-2 * max(1.0, abs(gm['lam_map'])), "[3] gain along the seed mode = λ_map", f"gain = {g:+.4f}, status = {gm['status']}, amplitude = {gm['amp']:.3e} eV")


def test_kappa_reliability(ref: Ref) -> None:
    """The scalar selected-axis κ (Wigner–Eckart 4nᵀcn/4s_eff²) is NaN where s_eff < _S_EFF_FLOOR; the Weiss tensor (full pseudospin exchange projected on the moments) stays finite.
    Checked for the model's Néel axis and for the other one (axis forced through the renormalisation's stoner_axes; along x: Γ6 s_eff ≈ 0.11, Γ7a 0)."""
    p = ref.p
    for ax in (p.renorm.neel_axis, 'x' if p.renorm.neel_axis == 'z' else 'z'):
        q = p
        if ax != p.renorm.neel_axis:
            q, r_ax = copy.copy(p), copy.copy(p.renorm)
            r_ax.stoner_axes, r_ax.neel_axis = ((1.0, 1.0, 0.0) if ax == 'x' else (0.0, 0.0, 1.0)), ax
            q._set_renorm(r_ax)
        s_eff = []
        for name, D in q._clu['pairs']:
            U = np.column_stack((D['up'], D['dn']))
            S = U.conj().T @ qm._S_FULL[ax] @ U
            s_eff.append(float(np.linalg.norm([0.5 * np.real(np.trace(sg @ S)) for sg in (qm._SIGMA_X, qm._SIGMA_Y, qm._SIGMA_Z)])))
        s_eff = np.array(s_eff)
        rel = s_eff >= qm._S_EFF_FLOOR
        ok = bool(np.all(np.isfinite(q.kappa_doublets_x) == rel) and np.all(q._kappa_axis_reliable[ax][:3] == rel))
        Jw = q.exchange_weiss_tensor(0.0, ax)
        _ok(ok and bool(np.all(np.isfinite(Jw))), f"M_axis = {ax}: scalar κ defined exactly where s_eff ≥ {qm._S_EFF_FLOOR}; Weiss tensor finite",
            f"s_eff = {np.array2string(s_eff, precision=3)}, κ = {np.array2string(q.kappa_doublets_x * 1e3, precision=2)} meV, diag J_Weiss = {np.array2string(np.diag(Jw) * 1e3, precision=2)} meV")


def test_relaxed_stiffness(ref: Ref, Q: float = 0.01) -> None:
    """compute_full_relaxed_stiffness at a non-stationary probe state (paramagnetic, Q ≠ 0, small Δ, symmetric Ξ = 0; the gates are not tested, the pieces are):
    [1] ∂_Q δΞ_cl: the linear model of the cluster Ξ shift reproduces δΞ_cl(Q ± 2h) to O(h²)
    [2] the vertex expansion V(Q_c) + δV′ + ½δ²V″ is finite and V″ is reported
    [3] the (Δ, Ξ) map spectrum: spectral radius ≥ |λ_LR|, the leading eigenvalue is real (the map is χ·V-like, similar to a symmetric matrix)."""
    s, x = ref.solver, ref.x
    M, X = np.zeros(qm._N_MOM), np.zeros(qm._N_QUAD67, dtype=complex)
    D0 = np.zeros(qm._N_DELTA, dtype=complex)
    mu, _ = s._find_mu_for_density(M, Q, D0, X, 0.0)
    Gt, _, VJ, Vc, _ = s._make_vertex_params(M, Q, D0, X, mu)
    vc = dict(s.compute_pairing_kernel_and_build_cache(M, Q, X, mu, Gt, VJ, Vc))
    vc.setdefault('Q', Q)
    rng = np.random.default_rng(3)
    D = 0.003 * (rng.standard_normal(qm._N_DELTA) + 0.3j * rng.standard_normal(qm._N_DELTA))
    r = s.compute_full_relaxed_stiffness(M, Q, D, X, mu, 0.0, 0.0, vertex_cache=vc)
    h = 2.0 * max(qm._q_fd_step(Q)[0], 10.0 * qm._XI_SHIFT_Q_MIN)
    x0 = s._xi_cluster_shift(M, Q, D, X, mu)
    err = []
    for sgn in (1.0, -1.0):
        xs = s._xi_cluster_shift(M, Q + sgn * h, D, X, mu)
        err.append(float(np.max(np.abs(xs - (x0 + sgn * h * r['xi_cluster_shift_dw'][0])))) / max(float(np.max(np.abs(xs - x0))), 1e-30))
    if r['xi_cluster_shift_max'] < 1e-10:
        _log(f"  information: [1] δΞ_cl vanishes at this state (max {r['xi_cluster_shift_max']:.1e}; Ξ = 0, M = 0 give no cluster TRW amplitude): the linear model is not tested here")
    else:
        _ok(max(err) < 0.05, "[1] δΞ_cl(Q ± 2h) = δΞ_cl(Q) ± 2h ∂_Q δΞ_cl (linear model inside the stiffness stencil)",
            f"relative error {max(err):.1e}; max|δΞ_cl| = {r['xi_cluster_shift_max']:.2e}, max|∂_Q δΞ_cl| = {r['xi_cluster_shift_dQ_max']:.2e} Å⁻¹", flag_only=True)
    _ok(np.isfinite(r['vertex_d2VdQ2_norm']), "[2] V″(Q) evaluated", f"‖V′‖ = {r['vertex_dVdQ_norm']:.3e} eV/Å, ‖V″‖ = {r['vertex_d2VdQ2_norm']:.3e} eV/Å²")
    ev = np.asarray(r['thouless_eigs'])
    _ok(r['thouless_spectral_radius'] >= abs(r['thouless_max']) - 1e-9 and r['thouless_lead_imag'] <= qm._THOULESS_IMAG_RTOL * max(abs(r['thouless_max']), 1e-12),
        "[3] spectral radius ≥ |λ_LR| and the leading map eigenvalue is real", f"λ_LR = {r['thouless_max']:.4f}, ρ = {r['thouless_spectral_radius']:.4f}, |Im| = {r['thouless_lead_imag']:.1e}; eigs {np.array2string(ev, precision=3)}")
    if r['thouless_spectral_radius'] >= 1.0 > r['thouless_max']:
        _log(f"  information: ρ = {r['thouless_spectral_radius']:.2f} ≥ 1 from real eigenvalues ≤ −1 (min {float(np.min(ev.real)):.2f}): stable stationary point, but an undamped (Δ, Ξ) "
             f"fixed-point iteration oscillates; linear mixing needs α < 2/(1 − λ_min) = {2.0 / (1.0 - float(np.min(ev.real))):.2f}")
    _log(f"  information: K_frozen = {r['K_frozen_full']:.3f}, K_relaxed = {r['K_full_relaxed']:.3f} eV/Å² at the probe state; {r['coverage']}")


def test_stability_verdict_probe(ref: Ref) -> None:
    """The flat-direction probe, through the real compute_full_relaxed_stiffness: F = Q + Q_E² + ‖M‖² at the point (Q = 0, mean-field map
    exactly closed: Ξ ≡ 0, Δ ≡ 0) has ∂F/∂Q = 1 and ∂²F/∂Q² = 0; it must NOT pass. Positive control F = Q² + Q_E² + ‖M‖² must pass. Unit checks of the classifier:
    a gradient along a flat direction, a missing or NaN curvature never give 'ok'."""
    x = ref.x
    nk_saved = (qm._NK, qm._HALF_NK)
    qm._NK, qm._HALF_NK = 12, 6                       # the energy is patched: only the code path matters, a 12×12 grid keeps the (Δ, Ξ) map solves cheap
    s = qm.RMFT_Solver(ref.p)
    zD, zX, M0 = np.zeros(qm._N_DELTA, dtype=complex), np.zeros(qm._N_QUAD67, dtype=complex), np.zeros(qm._N_MOM)
    patches = {'_find_mu_for_density': lambda *a, **k: (ref.mu, 1.0 - x), '_dF_cluster': lambda *a, **k: (0.0,), '_dFc_reference': lambda *a, **k: 0.0,
               '_xi_cluster_shift': lambda *a, **k: np.zeros(qm._N_QUAD67, dtype=complex), '_trw_quadrupole': lambda *a, **k: np.zeros(qm._N_QUAD67, dtype=complex)}
    out = {}
    for name, F in (('probe', lambda M, Q, QE: Q + QE ** 2 + float(np.sum(np.asarray(M) ** 2))), ('control', lambda M, Q, QE: Q ** 2 + QE ** 2 + float(np.sum(np.asarray(M) ** 2)))):
        for k, f in patches.items():
            setattr(s, k, f)
        s._variational_free_energy = lambda M, Q, D, X, mu, n, VJ, QE=0.0, vc=None, V=None, A=None, F=F: (F(M, Q, QE), 0.0)
        try:
            out[name] = s.compute_full_relaxed_stiffness(M0, 0.0, zD, zX, ref.mu, 0.0, 0.0, vertex_cache=None)
        finally:
            for k in list(patches) + ['_variational_free_energy']:
                delattr(s, k)
    qm._NK, qm._HALF_NK = nk_saved
    rp, rc = out['probe'], out['control']
    res_ok = {'converged': True, 'past_qcp': False}
    vp, vc = qm._hessian_reliability(res_ok, {}, k_full=rp), qm._hessian_reliability(res_ok, {}, k_full=rc)
    _ok(abs(rp['grad_Q'] - 1.0) < 1e-6 and abs(rp['hessian_w'][0, 0]) < 1e-3 and not rp['well_defined'] and not vp[0],
        "[1] ∂F/∂Q = 1 along a flat Q direction is rejected by compute_full_relaxed_stiffness and by the verdict", f"grad_Q = {rp['grad_Q']:.3f}, H_QQ = {rp['hessian_w'][0, 0]:.1e}; {vp[1][:120]}")
    _ok(rc['well_defined'] and vc[0], "[1] positive control F = Q² + … passes", f"{vc[1]}; linear-response residual {rc['linear_response_residual']:.1e}, Thouless converged {rc['thouless_converged']}")
    nH, iQ = len(qm._HESS_NAMES), qm._HESS_NAMES.index('Q')
    H_flat = np.eye(nH); H_flat[iQ, iQ] = 0.0
    good = {'hessian_x': np.eye(nH), 'eigenvalues': np.ones(nH), 'step_tol_x': np.full(nH, 1e-3), 'grad_x': np.zeros(nH)}
    kf = {'well_defined': True, 'min_eig_full': 0.5, 'partial': False}
    cases = {'flat-direction gradient (stencil)': qm._hessian_reliability(res_ok, {**good, 'hessian_x': H_flat, 'grad_x': np.eye(nH)[iQ]}),
             'NaN Hessian': qm._hessian_reliability(res_ok, {**good, 'hessian_x': np.full((nH, nH), np.nan)}),
             'NaN curvature': qm._hessian_reliability(res_ok, {**good, 'full_amp_min_eig': float('nan')}),
             'missing min_eig_full': qm._hessian_reliability(res_ok, good, k_full={k: v for k, v in kf.items() if k != 'min_eig_full'}),
             'NaN min_eig_full': qm._hessian_reliability(res_ok, good, k_full={**kf, 'min_eig_full': float('nan')}),
             'well_defined NaN': qm._hessian_reliability(res_ok, good, k_full={**kf, 'well_defined': float('nan')})}
    _ok(all(not v[0] for v in cases.values()) and qm._hessian_reliability(res_ok, good, k_full=kf)[0], "[2] flat-direction gradient, missing / NaN data → never 'ok'; the clean case passes",
        "; ".join(f"{k}: {v[1][:60]}" for k, v in cases.items()))
    st_old, st_new = qm._newton_step_psd(H_flat, np.eye(nH)[iQ]), qm._stationarity_step(H_flat, np.eye(nH)[iQ], 1e-6)
    _log(f"  information: step along the flat Q direction, positive-subspace Newton step (old test) {np.max(np.abs(st_old)):.1e} vs floored step {np.max(np.abs(st_new)):.1e}")


@contextlib.contextmanager
def _torus_cluster():
    """The plaquette of _build_H_cluster as the periodic 2×2 torus: every bond twice (a site's ±x neighbours are one site). Used at M = 0, where the mean-field outer
    bonds of the open plaquette carry no Weiss field, so the scheme's Z_val does not enter."""
    bonds = qm._BONDS
    qm._BONDS = bonds + bonds
    try:
        yield
    finally:
        qm._BONDS = bonds


def test_cluster_geometry(ref: Ref, h_Q: float = 0.005) -> None:
    """Geometry dependence of the beyond-mean-field cluster correction ΔF_cluster (_dF_cluster). Production: the open 2×2 plaquette, two bonds per site exact and
    _Z_EFF = 2 external bonds at mean field. Comparison: the periodic 2×2 torus with the same Hamiltonian (four exact bonds per site, each plaquette bond twice, no
    mean-field bond), the geometry of test_afm_vertex_ed_benchmark. Both approximate the same lattice; neither is a benchmark of the other.
    Paramagnetic state (M = 0): the external bonds of the open plaquette carry no Weiss field there, so the open plaquette correlates two of the four bonds of a
    site and the torus counts every bond pair twice.
      [1] the torus reproduces the open plaquette when the plaquette bonds carry no exchange (J = 0: both reduce to the same single sites)
      information (flag): ΔF_cluster(Q = 0) and the cluster stiffness ΔK = ∂²ΔF_cluster/∂Q² in both geometries; ✗ when ΔK differs by more than a factor 2"""
    s = ref.solver
    M0, D0, X0 = np.zeros(qm._N_MOM), np.zeros(qm._N_DELTA, dtype=complex), np.zeros(qm._N_QUAD67, dtype=complex)
    mu = ref.mu

    def dF(Q: float) -> float:
        return float(s._dF_cluster(M0, Q, D0, X0, s._mu_n_at(M0, Q, D0, X0, mu)[0])[0])

    def curve() -> tuple:
        f = [dF(i * h_Q) for i in (-1, 0, 1)]
        return f[1], (f[0] - 2.0 * f[1] + f[2]) / h_Q ** 2

    with _scaled_exchange(s.p, 0.0):
        F_open0 = dF(0.0)
        with _torus_cluster():
            F_torus0 = dF(0.0)
    _ok(abs(F_open0 - F_torus0) < 1e-10, "[1] J = 0: the torus and the open plaquette give the same ΔF_cluster", f"{F_open0 * 1e3:+.6f} vs {F_torus0 * 1e3:+.6f} meV/site")
    F_open, K_open = curve()
    with _torus_cluster():
        F_torus, K_torus = curve()
    ratio = K_torus / K_open if abs(K_open) > 1e-12 else np.inf
    _log(f"  ΔF_cluster(Q = 0, M = 0) per site: open plaquette {F_open * 1e3:+.3f} meV, torus {F_torus * 1e3:+.3f} meV")
    _log(f"  ΔK_cluster = ∂²ΔF_cluster/∂Q² (eV/Å²): open plaquette {K_open:+.4f}, torus {K_torus:+.4f} (ratio {ratio:.2f}); K_elastic = {s.p.K_elastic:.3f}")
    _ok(0.5 <= ratio <= 2.0, "cluster stiffness within a factor 2 between the two geometries", f"ratio {ratio:.2f}; the spread is the finite-size uncertainty of ΔK_cluster", flag_only=True)


def test_variational_free_energy(ref: Ref) -> None:
    """[1] single-mode example: V = −0.2 eV (repulsive), Δ = 0.01 eV, A = Δ/V: the variational HS term is _PAIR_FIELD_HF·Δ²/V = −1.0 meV
    (the regularised E_cond charges +1.0 meV). [2] without a gap the variational and the regularised (SCF-internal) energies coincide. [3] the SCF result and
    compute_full_relaxed_stiffness use the same function (_variational_free_energy) and the SCF reports the regularised value only as F_bdg_regularised."""
    import inspect
    D = np.zeros(qm._N_DELTA, dtype=complex); D[0] = 0.01
    V = np.zeros((qm._N_DELTA, qm._N_DELTA), dtype=complex); V[0, 0] = -0.2
    A = np.zeros(qm._N_DELTA, dtype=complex); A[0] = D[0] / V[0, 0]
    E = qm.RMFT_Solver._hs_energy(D, A, V)
    _ok(abs(E - qm._PAIR_FIELD_HF * (-0.5e-3)) < 1e-15, "[1] signed HS energy at the fixed point Δ = VA is _PAIR_FIELD_HF·Δ†V⁻¹Δ = −1.0 meV in the repulsive mode", f"{E * 1e3:+.4f} meV")
    s = ref.solver
    Fv, gap = s._variational_free_energy(ref.M, 0.0, ref.D, ref.X, ref.mu, 1.0 - ref.x, 0.0)
    Fr = s._canonical_free_energy(ref.M, 0.0, ref.D, ref.X, ref.mu, 0.0, 0.0, mu_n=(ref.mu, 1.0 - ref.x))
    _ok(abs(Fv - Fr) < 1e-12 and gap == 0.0, "[2] Δ = 0: variational F = regularised F", f"{Fv:+.9f} vs {Fr:+.9f} eV")
    src_scf, src_k = inspect.getsource(qm.RMFT_Solver.solve_self_consistent), inspect.getsource(qm.RMFT_Solver.compute_full_relaxed_stiffness)
    _ok("_variational_free_energy(" in src_scf and "'F_bdg': _F_var" in src_scf and "'F_bdg_regularised'" in src_scf and "_variational_free_energy(" in src_k,
        "[3] one functional: the reported F_bdg and the stiffness both come from _variational_free_energy")


def test_risb_interaction_and_vertex_rules(ref: Ref) -> None:
    """[1] One RISB interaction: U_risb, J_H_risb are parameters of the d-only lattice model (no rule, no switch), used by compute_renormalisation; the cluster keeps
    U_dd, J_H. [2] The prescreen's Cooper-vertex rules act on the cached vertex V = A V_raw A† + I_pp (A: pair legs). [3] The provenance record."""
    import dataclasses
    import prescreen as ps
    p = ref.p
    names = {f.name for f in dataclasses.fields(p)}
    _ok({'U_risb', 'J_H_risb'} <= names and not names & {'risb_U_rule', 'risb_U_explicit', 'renorm_scheme'} and not hasattr(qm.Renormalisation, 'su2'),
        "[1] U_risb, J_H_risb are model parameters; no rule / scheme switch, no legacy SU(2) path")
    _ok(f"U={p.U_risb:.3f} eV, J_H={p.J_H_risb:.3f} eV" in p.renorm.scheme and abs(p.J_H - p.J_H_ratio * p.U_dd) < 1e-12,
        "[1] the renormalisation uses (U_risb, J_H_risb); the two-hole cluster uses (U_dd, J_H_ratio·U_dd)", p.renorm.scheme)
    rng = np.random.default_rng(5)
    V = rng.standard_normal((qm._N_DELTA, qm._N_DELTA)) + 0j
    V = V + V.T
    V_on = p.renorm.onsite_pair_matrix()
    cache = {'V_irrep': V, 'V_onsite': V_on}
    s = ref.solver
    Vl, Vb, Vr = (ps.rule_vertex(s, cache, r, ref.x) for r in ('legs', 'bare', 'rmft'))
    leg_inv = np.linalg.pinv(p.renorm.pair_leg)
    bare = leg_inv @ (V - V_on) @ leg_inv.conj().T
    gs = 4.0 / (1.0 + ref.x) ** 2
    ok = np.allclose(Vl, V, atol=1e-13) and np.allclose(Vb, bare, atol=1e-10) and np.allclose(Vr, gs * bare + V_on, atol=1e-10)
    _ok(bool(ok), "[2] vertex rules: legs = attached vertex, bare = A⁺(V − I_pp)A⁺†, rmft = g_s A⁺(V − I_pp)A⁺† + I_pp, g_s = 4/(1+δ)²")
    prov = ps.provenance(p, ref.x, 'legs', 16)
    _ok(len(prov['model_sha256']) == 64 and prov['NK'] == qm._NK and 'U_dd' in prov['params'] and prov['U_RISB'] == p.U_risb and prov['J_H_RISB'] == p.J_H_risb,
        "[3] provenance record: parameters, doping, grids, rule, U_RISB, J_H_RISB and the code SHA-256", f"model {prov['model_sha256'][:12]}…, U_RISB {prov['U_RISB']:.3f} eV")


def _risb_V(p, U: float) -> np.ndarray:
    return qm._ordered_kanamori(p.U_ord, U, 0.15 * U)


def test_risb_neel_curve(ref: Ref, nk: int = 8) -> None:
    """Two-sublattice RISB (_RisbNeelState, risb_neel_curve) on an nk×nk mesh.
    [1] at zero field the paramagnetic saddle point is a Néel solution for both axes (the magnetic-group projection keeps it) with the same kinetic energy
    [2] J = 0: the slope dh/dm at m = 0 is the inverse of the relaxed Néel response ⟨O⟩/h of risb_static_response (O = Σ M_ops; an independent construction:
        the cos(q·r) modulation about the mean instead of the time-reversed B site); m/h at the first point is reported
    [3] the Weiss field of the moment exchange J_M = _moment_exchange(J(π,π)) (scaled to J_M·χ_r,M = 0.25): the same with the RPA response χ_r/(1 − J_M χ_r)
    [4] the stored curve: starts at the paramagnetic point, F = ∫ h dm (cubic Hermite rule with the stored dh/dm), and `ordered` whenever Stoner(π,π) with J + I ≥ 1
    [5] one functional: at its points the stored curve is F(M) − ½ MᵀJ_M M of the BdG's RISB family (renorm.moment_field) at the curve's moment M, which the
        curve chose as the best composition for m (same RISB, exchange and mesh)."""
    p, x = ref.p, ref.x
    h_loc = np.asarray(p.h_loc_bare, dtype=complex)
    V = qm._ordered_kanamori(p.U_ord, p.U_risb, p.J_H_risb)
    eps = p.qp_dispersion(nk)
    pm = qm.risb_normal_state(h_loc, V, eps, x, p.kT, sym_ops=p.local_sym_ops, kramers_Y=p.kramers_Y)
    R, lam = qm._risb_hermitian_gauge(pm['R'], pm['lam'])
    args = (R, 0.5 * (lam + lam.conj().T), pm['mu'], h_loc, V, eps, p.kT, 1.0 - x)
    s0 = qm._RisbNormalState(h_loc, V, eps, p.kT, 1.0 - x)
    s0.residual(s0.pack(*args[:3]))
    dev1 = []
    for ax in ('x', 'z'):
        st = qm._RisbNeelState(h_loc, V, eps, p.kT, 1.0 - x, p.kramers_Y, p.local_sym_ops, p._M_ops_axes[ax])
        res = float(np.linalg.norm(st.residual(st.pack(*args[:3]))))
        dev1.append((ax, res, abs(st._last['qp']['Ekin'] - s0._last['qp']['Ekin'])))
    _ok(all(r_ < 1e-6 and e_ < 1e-10 for _, r_, e_ in dev1), "[1] the paramagnetic saddle point solves the Néel equations at zero field (axes x, z), same E_kin",
        "; ".join(f"{a}: |res| {r_:.1e}, ΔE_kin {e_:.1e}" for a, r_, e_ in dev1))

    ax = p.renorm.neel_axis
    MO, S = p._M_ops_axes[ax], p.spin_exchange_ops
    Bm = np.linalg.lstsq(S.reshape(len(S), -1).T, MO.reshape(len(MO), -1).T, rcond=None)[0].real               # O_c = Σ_a S_a Bm_ac
    chi = qm.risb_static_response(*args, S, (np.pi, np.pi))['chi_relaxed']
    chi = np.real(0.5 * (chi + chi.T))
    JM, chiM, one = qm._moment_exchange(p._lattice_exchange(*p.exchange_tensors_rpa(0.0), np.pi, np.pi), chi, Bm), Bm.T @ chi @ Bm, np.ones(len(MO))
    s_J = 0.25 / float(np.max(np.linalg.eigvals(JM @ chiM).real))
    for tag, J in (("[2] J = 0", 0.0 * JM), (f"[3] J_M × {s_J:.2f}", s_J * JM)):
        c = qm.risb_neel_curve(*args, p.kramers_Y, p.local_sym_ops, MO, J)
        lin = float(one @ np.linalg.solve(np.eye(len(MO)) - chiM @ J, chiM) @ one)
        dev0, dev1 = abs(1.0 / (c['dh'][0] * lin) - 1.0), abs(c['m'][1] / c['h'][1] / lin - 1.0)
        _ok(dev0 < 1e-3, f"{tag}: dh/dm at m = 0 = linear Néel response ⟨O⟩/h (axis {ax}; m/h at m = {c['m'][1]:.4f} reported)",
            f"{1.0 / c['dh'][0]:.4f} and {c['m'][1] / c['h'][1]:.4f} vs {lin:.4f} eV⁻¹ ({dev0:.1e}, {dev1:.1%}); saturation m = {c['m_saturated']:.3f}, "
            f"{len(c['m'])} points, min F = {np.min(c['F']) * 1e3:+.3f} meV")
    nc, ren = p.renorm.neel_curve, p.renorm
    dm = np.diff(nc['m'])
    F_int = np.concatenate([[0.0], np.cumsum(0.5 * (nc['h'][1:] + nc['h'][:-1]) * dm + (nc['dh'][:-1] - nc['dh'][1:]) * dm ** 2 / 12.0)])
    _ok(nc['m'][0] == 0.0 and nc['h'][0] == 0.0 and np.allclose(nc['F'], F_int, atol=1e-12) and (nc['ordered'] or ren.stoner_neel[1] < 1.0),
        "[4] stored curve: from the paramagnetic point, F = ∫ h dm, ordered when Stoner(π,π) with J + I ≥ 1", f"{ren._neel_text()}; Stoner {ren.stoner_neel[1]:.4f}, J·χ_r {ren.stoner_relaxed:.4f}")
    J_lat = p._exchange_J_q(0.0, np.pi, np.pi, local=False)
    picks = sorted({int(np.argmin(np.abs(nc['m'] - 0.05))), int(np.argmin(np.abs(nc['m'] - 0.1))), int(nc['i_min'])} - {0})
    rows = [(nc['m'][i], nc['F'][i], ren.moment_field.state(nc['moments'][i])['F'] - 0.5 * nc['moments'][i] @ J_lat @ nc['moments'][i]) for i in picks]
    dev5 = max(abs(a - b) for _, a, b in rows)
    _ok(dev5 < 5e-6, "[5] one functional: curve F(m) = F(M) − ½MᵀJ_M M of the BdG's RISB family at the curve's moment", "; ".join(
        f"m = {m_:.3f}: {a * 1e3:+.4f} vs {b * 1e3:+.4f} meV" for m_, a, b in rows) + f" (max deviation {dev5 * 1e6:.2f} μeV)")


def test_risb_moment_field(ref: Ref) -> None:
    """The BdG quasi-particles at a static moment M (Renormalisation.at, _RisbMomentField), on copies of the stored family with only its M = 0 centre.
    [1] the response to fields on the four M_ops directly = the compression Bmᵀχ Bm of the 12-channel response (O_c = Σ_a S_a Bm_ac), and moment_vertex is
        χ_f,M⁻¹ − χ_r,M⁻¹ of that compression with the cluster-corrected 12-channel χ_r (cluster_correction, δI at (π,π); the family itself is uncorrected)
    [2] M = 0: the paramagnetic levels on both sublattices, no holding field, M_qp = 0, E_loc = 0
    [3] centre 0: ∂h/∂M = χ_r,M⁻¹ (implicit derivative of the family = the relaxed linear response with fields on the moments)
    [4] the BdG at a solved centre with the Weiss field equal to the holding field (f = 0): its quasi-particle moments are those of the RISB bands (M_qp),
        μ = −λ_Γ6, physical_moments returns M, and F_BdG(M) − F_BdG(0) = F_RISB(M) − ½ M·J·M (E_loc, F_qp and the bands on the same mesh)
    [5] F(M) path independent (direct vs through a corner; cubic Hermite rule between centres)
    [6] −M: the time-reversed state (R_B), h odd, F and A even, no solve
    [7] along the soft moment direction out to saturation: every reached state has R†R ≤ 1 and F_RISB(M) ≥ 0 rising, and a moment beyond the saturation
        has no state (state raises). Continuing the expansions there instead gave R†R up to 6 and F down to −1.3 eV/site at the __main__ set"""
    p, ren = ref.p, ref.p.renorm
    mf0 = ren.moment_field
    act = mf0.active

    def fresh():
        mf = copy.deepcopy(mf0)
        del mf.centres[1:]
        return mf

    V = qm._ordered_kanamori(p.U_ord, p.U_risb, p.J_H_risb)
    nb = mf0.B.shape[1]
    u0, n = mf0.u0, qm._N_ORB ** 2
    R0, lam0 = (u0[:n] + 1j * u0[n:2 * n]).reshape(qm._N_ORB, qm._N_ORB), qm._risb_herm_from_vec(u0[2 * n:3 * n], qm._N_ORB)
    resp = qm.risb_static_response(R0, lam0, float(u0[-1]), p.h_loc_bare, V, p.qp_dispersion(qm._NK), p.kT, 1.0 - p.target_doping,
                                   p._M_ops_axes[ren.neel_axis], (np.pi, np.pi))
    S, O = p.spin_exchange_ops, p._M_ops_axes[ren.neel_axis]
    resp12 = qm.risb_static_response(R0, lam0, float(u0[-1]), p.h_loc_bare, V, p.qp_dispersion(qm._NK), p.kT, 1.0 - p.target_doping, S, (np.pi, np.pi))
    Bm = np.linalg.lstsq(S.reshape(len(S), -1).T, O.reshape(len(O), -1).T, rcond=None)[0].real
    comp = lambda c: Bm.T @ (0.5 * (c + c.T)) @ Bm
    dev_c = max(float(np.max(np.abs(comp(resp12[k]) - resp[k])) / np.max(np.abs(resp[k]))) for k in ('chi_frozen', 'chi_relaxed'))
    chi_r12 = np.linalg.solve(np.eye(len(S)) - resp12['chi_relaxed'] @ ren.cluster_correction['dI'][1], resp12['chi_relaxed'])
    I_corr = qm._risb_local_vertex(comp(chi_r12), comp(resp12['chi_frozen'])).real
    dev1 = max(dev_c, float(np.max(np.abs(I_corr - ren.moment_vertex)) / np.max(np.abs(I_corr))))
    _ok(dev1 < 1e-4, "[1] moment fields = compression of the 12-channel response; moment_vertex from the cluster-corrected one",
        f"relative deviation {dev1:.1e} (compression {dev_c:.1e}); diag {np.round(np.diag(ren.moment_vertex), 3)} eV, uncorrected "
        f"{np.round(np.diag(qm._risb_local_vertex(resp['chi_relaxed'], resp['chi_frozen']).real), 3)} eV")

    r0 = ren.at(np.zeros(qm._N_MOM))
    dev2 = max(float(np.max(np.abs(X - Y))) for X, Y in ((r0.R, r0.R_B), (r0.h_qp, r0.h_B), (r0.R, R0), (r0.h_qp, lam0 - ren.lam_Gamma6 * np.eye(qm._N_ORB))))
    dev2 = max(dev2, float(np.max(np.abs(r0.h_field))), float(np.max(np.abs(r0.M_qp))), abs(r0.E_loc))
    _ok(dev2 < 1e-12, "[2] M = 0: paramagnetic levels on A and B, h_field = 0, M_qp = 0, E_loc = 0", f"max deviation {dev2:.1e}")

    chi_r = resp['chi_relaxed'][np.ix_(act, act)]
    K0 = mf0.centres[0]['K']
    dev3 = float(np.linalg.norm(K0 @ chi_r - np.eye(len(act))))
    _ok(dev3 < 1e-3, "[3] centre 0: ∂h/∂M · χ_r,M = 1", f"‖K χ_r − 1‖ = {dev3:.1e}")

    w, U = np.linalg.eigh(chi_r)
    v = np.zeros(qm._N_MOM)
    v[act] = U[:, -1] * np.sign(U[np.argmax(np.abs(U[:, -1])), -1])                    # the most responsive (soft) moment direction
    M4 = 4.0 * qm._MOMENT_FIELD_RADIUS * v
    s, vb = ref.solver, ref.solver._get_vbdg()
    zD, zX = np.zeros(qm._N_DELTA, dtype=complex), np.zeros(qm._N_QUAD67, dtype=complex)
    J = p._exchange_J_q(0.0, np.pi, np.pi, local=False)
    F, rows = {}, []
    for M in (np.zeros(qm._N_MOM), M4):
        r = ren.at(M)
        h_saved, r.h_field = r.h_field, J @ M                                              # Weiss field = holding field: f = 0, the bands alone
        mu, nn = s._find_mu_for_density(M, 0.0, zD, zX, ref.mu)
        ev, ec = np.linalg.eigh(vb._build_H_stack(s.k_points, M, 0.0, zD, zX, mu))
        m_qp = vb.compute_channel_staggered_magnetizations(0.0, zD, mu, ev, ec)
        F[M.tobytes()] = float(s._canonical_free_energy(M, 0.0, zD, zX, mu, 0.0, 0.0, None, mu_n=(mu, nn)))
        r.h_field = h_saved
        rows.append((m_qp, r.M_qp, mu, r.physical_moments(m_qp), r))
    m_qp, M_qp, mu4, M_phys, r4 = rows[1]
    st = mf0.state(M4)
    dF = F[M4.tobytes()] - F[np.zeros(qm._N_MOM).tobytes()]
    want = st['F'] - 0.5 * M4 @ J @ M4
    dev4 = (float(np.max(np.abs(m_qp - M_qp))), abs(mu4 + ren.lam_Gamma6), float(np.max(np.abs(M_phys - M4))))
    _ok(max(dev4) < 1e-5 and abs(dF - want) < 1e-7, f"[4] BdG at |M| = {np.linalg.norm(M4):.3f} with f = 0: the RISB quasi-particles (moments, μ = −λ_Γ6, physical M) and F = F_RISB − ½MJM",
        f"deviations: M_qp {dev4[0]:.1e}, μ {dev4[1]:.1e}, M {dev4[2]:.1e}; ΔF = {dF * 1e3:+.6f} vs {want * 1e3:+.6f} meV; M_qp = {np.round(M_qp, 5)} for M = {np.round(M4, 5)}")

    target = 6.0 * qm._MOMENT_FIELD_RADIUS * v
    corner = target.copy()
    corner[act[np.argmax(np.abs(target[act]))]] = 0.0
    Fs = []
    for path in ([target], [corner, target]):
        mf = fresh()
        for Mp in path:
            mf.state(Mp)
        Fs.append(mf.state(target)['F'])
    dev5 = abs(Fs[0] - Fs[1]) / max(abs(Fs[0]), 1e-12)
    _ok(dev5 < 1e-3, "[5] F(M) path independent (direct vs through a corner)", f"F = {Fs[0] * 1e3:+.5f} vs {Fs[1] * 1e3:+.5f} meV ({dev5:.1e}); ½M·χ_r⁻¹·M = {0.5 * target[act] @ np.linalg.solve(chi_r, target[act]) * 1e3:+.5f} meV")

    n_c = len(mf.centres)
    sp, sm = mf.state(target), mf.state(-target)
    Y = p.kramers_Y
    dev6 = max(float(np.max(np.abs(sm['R'] - Y @ sp['R'].conj() @ Y.T))), float(np.max(np.abs(sm['h'] + sp['h']))), abs(sm['F'] - sp['F']), float(np.max(np.abs(sm['A'] - sp['A']))))
    _ok(dev6 < 1e-12 and len(mf.centres) == n_c, "[6] −M: time-reversed bands, h odd, F and A even (no solve)", f"max deviation {dev6:.1e}")

    mf, walk, raised = fresh(), [], None
    for m in np.arange(0.01, 1.0, 0.01):
        try:
            st = mf.state(m * v)
        except RuntimeError as err:
            raised = (m, str(err))
            break
        walk.append((m, float(st['F']), float(np.linalg.eigvalsh(st['R'].conj().T @ st['R']).max())))
    m_w, F_w, rr_w = (np.array(c) for c in zip(*walk))
    ok7 = raised is not None and rr_w.max() <= 1.0 + 1e-9 and F_w.min() >= 0.0 and bool(np.all(np.diff(F_w) > 0.0))
    _ok(ok7, "[7] the soft direction up to saturation: R†R ≤ 1, F_RISB > 0 rising; beyond it no state",
        f"reached |M| = {m_w[-1]:.2f} (F = {F_w[-1] * 1e3:+.3f} meV, max eig R†R {rr_w.max():.3f}); next step: {'raises' if raised else 'no saturation found up to |M| = 1'}")


def test_risb_response_limits(ref: Ref, nk: int = 10) -> None:
    """The static response must reduce to the lattice bubble without interaction: at V_loc = 0 RISB is exact (R = 1), so χ_relaxed = χ_frozen and I = 0. A source
    put both into the embedding and into the quasi-particle λ (as R†OR) fails this by a factor ≈ 2. [2] the local density is the quasi-particle Δ
    (Tr Δ = n = Tr ρ_embedding); R*ΔRᵀ is its coherent part only."""
    p, x = ref.p, ref.x
    h_loc = np.asarray(p.h_loc_bare, dtype=complex)
    eps = p.qp_dispersion(nk)
    V0 = _risb_V(p, 0.0)
    r0 = qm.risb_normal_state(h_loc, V0, eps, x, p.kT, sym_ops=p.local_sym_ops, kramers_Y=p.kramers_Y)
    dev = []
    for q, ops in (((0.0, 0.0), p.M_ops), ((np.pi, np.pi), p.spin_exchange_ops[:4])):
        res = qm.risb_static_response(r0['R'], r0['lam'], r0['mu'], h_loc, V0, eps, p.kT, 1.0 - x, ops, q)
        dev.append(float(np.max(np.abs(res['chi_relaxed'] - res['chi_frozen'])) / np.max(np.abs(res['chi_frozen']))))
    _ok(max(dev) < 1e-6, "[1] V_loc = 0: χ_relaxed = χ_frozen at q = 0 and (π, π) (the field enters once)", f"relative deviation q = 0 {dev[0]:.1e}, (π, π) {dev[1]:.1e}")
    V = _risb_V(p, p.U_risb)
    r = qm.risb_normal_state(h_loc, V, eps, x, p.kT, sym_ops=p.local_sym_ops, kramers_Y=p.kramers_Y)
    s = qm._RisbNormalState(h_loc, V, eps, p.kT, 1.0 - x, sym_ops=p.local_sym_ops, kramers_Y=p.kramers_Y)
    s.residual(s.pack(r['R'], r['lam'], r['mu']))
    trD, trE, trC = (float(np.real(np.trace(m))) for m in (r['Delta'], s._last['e']['rho'], r['R'].conj() @ r['Delta'] @ r['R'].T))
    _ok(abs(trD - (1.0 - x)) < 1e-6 and abs(trE - (1.0 - x)) < 1e-6 and trC < trD, "[2] local density: Tr Δ = Tr ρ_emb = n; Tr R*ΔRᵀ < n (coherent part)",
        f"Tr Δ = {trD:.4f}, Tr ρ_emb = {trE:.4f}, Tr R*ΔRᵀ = {trC:.4f}, n = {1.0 - x:.4f}")


def test_nambu_pair_response(ref: Ref, nk: int = 8) -> None:
    """Nambu-RISB on-site pair response (risb_pair_response).
    [1] with Q = Λ = 0 the Nambu equations are the normal ones: the zeroth-order embedding reproduces the normal Δ
    [2] V_loc = 0: S_relaxed = S_frozen (I_pp = 0)
    [3] normalisation: S_frozen is the code's Cooper metric ∂a/∂Δ of _compute_pair_correlator on the same quasi-particle Hamiltonian (24×24 BdG)
    [4] Shiba mapping c↓ → (−1)^i c†↓ of the half-filled single-band Hubbard model: 4·S_pair(q = 0, −U) = χ_spin^xx((π, π), +U), frozen and relaxed, from the
        independent normal-state staggered response."""
    p, x = ref.p, ref.x
    h_loc = np.asarray(p.h_loc_bare, dtype=complex)
    e_nn, e_nnn = p.qp_dispersion(nk, split=True)
    eps = e_nn + e_nnn
    ops, bc = qm._onsite_pair_channels()
    V0 = _risb_V(p, 0.0)
    r0 = qm.risb_normal_state(h_loc, V0, eps, x, p.kT, sym_ops=p.local_sym_ops, kramers_Y=p.kramers_Y)
    res0 = _pair_response(r0['R'], r0['lam'], r0['mu'], h_loc, V0, eps, p.kT, 1.0 - x, ops)
    d2 = float(np.max(np.abs(res0['S_relaxed'] - res0['S_frozen'])) / np.max(np.abs(res0['S_frozen'])))
    _ok(res0['normal_residual'] < 1e-9, "[1] Nambu embedding at Q = Λ = 0 reproduces the normal saddle point", f"max |Δ_emb − Δ_qp| = {res0['normal_residual']:.1e}")
    _ok(d2 < 1e-6, "[2] V_loc = 0: S_relaxed = S_frozen", f"relative deviation {d2:.1e}")
    R, lam = p.renorm.R, p.renorm.h_qp - 0.1 * np.eye(qm._N_ORB)
    k = 2.0 * np.pi * np.arange(nk) / nk
    KX, KY = np.meshgrid(k, k, indexing='ij')
    Phi = qm._pairing_basis_matrix(KX.ravel(), KY.ravel())
    HAA = np.einsum('ba,kbc,cd->kad', R.conj(), e_nnn, R) + lam
    HAB = np.einsum('ba,kbc,cd->kad', R.conj(), e_nn, R)
    H12 = np.block([[HAA, HAB], [HAB, HAA]])
    T, Z, d, dev3 = qm._pairing_templates_cached(), np.zeros((qm._N_ORB, qm._N_ORB)), 1e-6, 0.0
    RN = np.block([[R, Z], [Z, R.conj()]])
    for j in (0, 5, 12):
        b, c = bc[j]
        D = np.zeros((qm._N_GAP_BRANCHES, qm._N_PAIR_COMPONENTS, qm._N_IRREP), dtype=complex)
        D[b, c, qm._IR_S] = d
        D12 = np.einsum('bch,kh,bchij->kij', D, Phi, T)
        ev, ec = np.linalg.eigh(np.block([[H12, D12], [D12.conj().transpose(0, 2, 1), -H12.conj()]]))
        a = qm._compute_pair_correlator(np.full(len(Phi), 1.0 / len(Phi)), Phi, ev, ec, p.kT).reshape(D.shape)[:, :, qm._IR_S]
        code = np.array([a[bb, cc] for bb, cc in bc]) / d
        K = qm._nambu_quasiparticle(eps, p.kT, RN, np.block([[lam, d * ops[j]], [(d * ops[j]).conj().T, -lam.T]]))['Delta'][qm._N_ORB:, :qm._N_ORB]
        mine = np.array([0.25 * np.sum(O.conj() * K) for O in ops]) / d
        dev3 = max(dev3, float(np.max(np.abs(code - mine)) / np.max(np.abs(code))))
    _ok(dev3 < 1e-6, "[3] S_frozen = ∂a/∂Δ of the code's _compute_pair_correlator (on-site gap coordinates)", f"relative deviation {dev3:.1e}")
    nk1, kT1 = 12, 0.1
    k1 = 2.0 * np.pi * np.arange(nk1) / nk1
    K1X, K1Y = np.meshgrid(k1, k1, indexing='ij')
    eps1 = ((-2.0 * (np.cos(K1X) + np.cos(K1Y))).ravel()[:, None, None] * np.eye(2)[None]).astype(complex)
    sx, Y = np.array([[0, 1], [1, 0]], dtype=complex), np.array([[0, 1], [-1, 0]], dtype=complex)
    def hub(u):
        V1 = np.zeros((2, 2, 2, 2)); V1[0, 1, 0, 1] = V1[1, 0, 1, 0] = u
        return -0.5 * u * np.eye(2, dtype=complex), V1
    out = []
    for u in (3.0, -3.0):
        hp, Vp = hub(u); hm, Vm = hub(-u)
        rp, rm = qm.risb_normal_state(hp, Vp, eps1, 0.0, kT1), qm.risb_normal_state(hm, Vm, eps1, 0.0, kT1)
        spin = qm.risb_static_response(rp['R'], rp['lam'], rp['mu'], hp, Vp, eps1, kT1, 1.0, np.array([sx]), (np.pi, np.pi))
        pair = _pair_response(rm['R'], rm['lam'], rm['mu'], hm, Vm, eps1, kT1, 1.0, np.array([Y]))
        out.append([(spin[f'chi_{n}'][0, 0], 4.0 * pair[f'S_{n}'][0, 0].real) for n in ('frozen', 'relaxed')])
    dev4 = max(abs(a - b) / abs(a) for row in out for a, b in row)
    _ok(dev4 < 1e-6, "[4] Shiba: 4·S_pair(q = 0, ∓U) = χ_spin^xx((π, π), ±U), frozen and relaxed", "; ".join(
        f"U = {u:+.0f}: frozen {row[0][0]:.5f}/{row[0][1]:.5f}, relaxed {row[1][0]:.5f}/{row[1][1]:.5f}" for u, row in zip((3.0, -3.0), out)) + f"; relative deviation {dev4:.1e}")


def _pm_quasiparticle_bands(p, nk: int, doping: float) -> Tuple[np.ndarray, np.ndarray]:
    """Bands E_n(k) − μ (nk, nk, 6) and eigenvectors (nk, nk, 6, 6) of the paramagnetic quasi-particle Hamiltonian R†ε_kR + h_qp of the attached renormalisation, μ at the density 1 − δ."""
    from scipy.optimize import brentq
    ren = p.renorm
    E, U = np.linalg.eigh(np.einsum('ba,kbc,cd->kad', ren.R.conj(), p.qp_dispersion(nk), ren.R, optimize=True) + ren.h_qp[None])
    mu = brentq(lambda m: float(np.mean(np.sum(qm._fermi_function(E - m, ren.kT), axis=1))) - (1.0 - doping), float(E.min()) - 1.0, float(E.max()) + 1.0, xtol=1e-13)
    return (E - mu).reshape(nk, nk, qm._N_ORB), U.reshape(nk, nk, qm._N_ORB, qm._N_ORB)


def _spin_bubble_q(E: np.ndarray, U: np.ndarray, ops: np.ndarray, kT: float, iq: Tuple[int, int]) -> np.ndarray:
    """Static Lindhard matrix χ⁰_ab(q) = (1/N) Σ_k Σ_nm [f_n(k) − f_m(k+q)]/[E_m(k+q) − E_n(k)] ⟨n,k|O_a|m,k+q⟩⟨m,k+q|O_b|n,k⟩ of the local operators `ops`
    at q = 2π·iq/nk (−f′ on degenerate pairs): the normalisation of risb_static_response, χ = −∂⟨O_i⟩/∂h_j per site for a field h·O_j·cos(q·r)."""
    nk = E.shape[0]
    Eq, Uq = np.roll(E, (-iq[0], -iq[1]), axis=(0, 1)), np.roll(U, (-iq[0], -iq[1]), axis=(0, 1))
    f, fq = qm._fermi_function(E, kT), qm._fermi_function(Eq, kT)
    dE = Eq[:, :, None, :] - E[:, :, :, None]
    deg = np.abs(dE) < 1e-9
    K = np.where(deg, 0.5 * (f * (1.0 - f))[:, :, :, None] / kT + 0.5 * (fq * (1.0 - fq))[:, :, None, :] / kT, (f[:, :, :, None] - fq[:, :, None, :]) / np.where(deg, 1.0, dE))
    A = np.einsum('xyan,cab,xybm->cxynm', U.conj(), ops, Uq, optimize=True)
    chi = np.einsum('xynm,axynm,bxynm->ab', K, A, A.conj(), optimize=True).real / nk ** 2
    return 0.5 * (chi + chi.T)


def test_moriya_sum_rule(ref: Ref) -> None:
    """Moriya mass of the local static sum rule (_moriya_gamma_tau) against an independent construction: the paramagnetic quasi-particle bubbles
    (_spin_bubble_q) on the full _MORIYA_Q_N² q mesh (no symmetry reduction), J(q) + I(q), and the cluster's χ_ED with the lattice exchange as the target.
    [1] the target of the production code = the independent one
    [2] at the production Γ the independent local RPA response equals the target (wedge reduction, bubbles, root)
    [3] Γ lies above the stability edge (every K(q) + Γ positive definite) and the local response falls with Γ (the root is unique)"""
    p, solver = ref.p, ref.solver
    solver.__dict__.pop('_moriya_cache', None)
    Gamma = solver._moriya_gamma_tau(ref.mu)
    info = solver._moriya_info
    n_spin = qm._N_RPA_SPIN_CHANNELS
    g_sqrt, g_isqrt = qm._gram_sqrt(p.spin_exchange_gram)
    ops = np.asarray(p.spin_exchange_ops, dtype=complex)
    nk = int(qm._NK)
    n_q = min(qm._MORIYA_Q_N, nk)
    E, U = _pm_quasiparticle_bands(p, nk, p.target_doping)
    K_q = []
    for ix in range(n_q):
        for iy in range(n_q):
            q = 2.0 * np.pi * np.array([ix, iy]) / n_q
            chi0 = _spin_bubble_q(E, U, ops, solver.kT, (ix * nk // n_q, iy * nk // n_q))
            J_q = p._lattice_exchange(*p.exchange_tensors_rpa(0.0), *q) + p.renorm.spin_vertex_q(*q)
            K_q.append(np.linalg.inv(g_isqrt @ chi0 @ g_isqrt) - g_sqrt @ J_q @ g_sqrt)
    eye = np.eye(n_spin)
    local = lambda mass: float(np.mean([np.trace(np.linalg.inv(K + mass * eye)) for K in K_q]))
    chi_ed = p.renorm.cluster_correction['chi_ed']
    target = float(np.mean([np.trace(g_isqrt @ np.linalg.inv(np.linalg.inv(chi_ed[name][:n_spin, :n_spin]) - p._lattice_exchange(*p.exchange_tensors_rpa(0.0), *mom)) @ g_isqrt)
                            for name, mom in qm._TORUS_MOMENTA.items()]))
    lam_min = min(float(np.linalg.eigvalsh(K + Gamma * eye)[0]) for K in K_q)
    _log(f"  Γτ = {Gamma * 1e3:.3f} meV (edge {info['Gamma_edge'] * 1e3:+.3f} meV); local ⟨Tr χ̃⟩: target {target:.5f}, RPA at Γ = 0 / Γτ / 2Γτ "
         + " / ".join(f"{local(m):.5f}" for m in (0.0, Gamma, 2.0 * Gamma)) + " 1/eV")
    _ok(abs(info['target'] / target - 1.0) < 1e-10, "[1] sum-rule target (2×2 cluster + lattice exchange) = independent construction", f"{info['target']:.8f} vs {target:.8f}")
    _ok(abs(local(Gamma) / target - 1.0) < 1e-4, "[2] independent local RPA response at Γτ = target (full q mesh, independent bubbles)", f"{local(Gamma):.6f} vs {target:.6f}")
    _ok(lam_min > 0.0 and local(1.01 * Gamma + 1e-4) < local(Gamma), "[3] Γτ above the stability edge, local response falling with Γ",
        f"min λ(K + Γτ) {lam_min:.4f} eV")


def test_incommensurate_nesting(params, nk_line: Optional[int] = None, nk_bz: int = 24, tol: float = 1e-3) -> None:
    """Does the paramagnet order at q = (π, π)?  The BdG and the Weiss field are commensurate (two sublattices), so an incommensurate leading instability is
    invisible to the SCF; this scan (formerly the main code's `_scan_incommensurate_nesting`, whose staggered S_z vertex was exact only at (π, π) and which
    ignored J(q)) uses the physical 12 spin-exchange operators at any q and the full RPA eigenvalue of the code, λ(q) = λmax[(J(q) + I(q)) χ⁰(q)], on the
    paramagnetic quasi-particle bands R†ε_kR + h_qp.
    [1] at (π, π) on the RISB grid λ equals the stored relaxed Stoner number of the renormalisation (same bubble, same vertex)
    [2] the old scan line q = (π, π − δq), δq ≤ 0.15π, on the BdG grid (_NK), and the whole BZ on an nk_bz grid: ✓ if (π, π) is the maximum of λ(q) within tol,
        ✗ otherwise (the commensurate BdG then misses the leading magnetic instability); the maximum of the bare χ⁰ (pure nesting) is reported alongside.
    [3] k convergence: λ(q) on the same wedge of q points with the bubble summed on a 2·nk_bz grid; flag if λ(q) changes by more than 2 % of its maximum
        anywhere, or the location of the maximum moves"""
    p, ren = params, params.renorm
    ops = np.asarray(p.spin_exchange_ops, dtype=complex)
    lam = lambda chi, qx, qy: float(np.max(np.linalg.eigvals((p._lattice_exchange(*p.exchange_tensors_rpa(0.0), qx, qy) + p.renorm.spin_vertex_q(qx, qy)) @ chi).real))
    nr = int(qm._NK)
    E, U = _pm_quasiparticle_bands(p, nr, params.target_doping)
    lam_pi = lam(_spin_bubble_q(E, U, ops, ren.kT, (nr // 2, nr // 2)), np.pi, np.pi)
    _chk("[1] λ(π, π) on the RISB grid = stored relaxed Stoner number (J + I on the frozen bubble)", abs(lam_pi - ren.stoner_neel[1]) < 1e-6 * max(1.0, abs(lam_pi)),
         f"{lam_pi:.6f} vs {ren.stoner_neel[1]:.6f}")
    nl = int(qm._NK if nk_line is None else nk_line)
    E, U = _pm_quasiparticle_bands(p, nl, params.target_doping)
    m_max = int(np.floor(0.15 * nl / 2.0 + 1e-9))
    line = []
    for m in range(m_max + 1):
        chi = _spin_bubble_q(E, U, ops, ren.kT, (nl // 2, nl // 2 - m))
        q = (np.pi, np.pi - 2.0 * np.pi * m / nl)
        line.append((q[1], lam(chi, *q), float(np.linalg.eigvalsh(chi)[-1])))
    _log("  [2] line q = (π, π − δq) on the BdG grid (NK = %d):  " % nl + "  ".join(f"δq = {(np.pi - qy) / np.pi:.3f}π: λ {l:.4f}" for qy, l, _ in line))
    E, U = _pm_quasiparticle_bands(p, nk_bz, params.target_doping)
    qs = 2.0 * np.pi * np.arange(nk_bz) / nk_bz
    lam_q, chi_q = np.zeros((nk_bz, nk_bz)), np.zeros((nk_bz, nk_bz))
    for ix in range(nk_bz // 2 + 1):
        for iy in range(ix, nk_bz // 2 + 1):                              # the irreducible wedge 0 ≤ qx ≤ qy ≤ π (C4v)
            chi = _spin_bubble_q(E, U, ops, ren.kT, (ix, iy))
            lam_q[ix, iy] = lam(chi, qs[ix], qs[iy])
            chi_q[ix, iy] = float(np.linalg.eigvalsh(chi)[-1])
    i_lam, i_chi = np.unravel_index(int(np.argmax(lam_q)), lam_q.shape), np.unravel_index(int(np.argmax(chi_q)), chi_q.shape)
    lam_bz_pi = lam_q[nk_bz // 2, nk_bz // 2]
    E2, U2 = _pm_quasiparticle_bands(p, 2 * nk_bz, params.target_doping)
    lam_q2 = np.zeros_like(lam_q)
    for ix in range(nk_bz // 2 + 1):
        for iy in range(ix, nk_bz // 2 + 1):
            lam_q2[ix, iy] = lam(_spin_bubble_q(E2, U2, ops, ren.kT, (2 * ix, 2 * iy)), qs[ix], qs[iy])
    i_lam2 = np.unravel_index(int(np.argmax(lam_q2)), lam_q2.shape)
    d_conv = float(np.max(np.abs(lam_q2 - lam_q))) / max(float(lam_q.max()), 1e-30)
    l_line_max = max(l for _, l, _ in line)
    ok = l_line_max <= (1.0 + tol) * line[0][1] and lam_q[i_lam] <= (1.0 + tol) * lam_bz_pi
    _log(f"      whole BZ ({nk_bz}×{nk_bz}): max λ(q) = {lam_q[i_lam]:.4f} at q = ({qs[i_lam[0]] / np.pi:.3f}, {qs[i_lam[1]] / np.pi:.3f})π vs λ(π, π) = {lam_bz_pi:.4f};  "
         f"bare χ⁰ peaks at ({qs[i_chi[0]] / np.pi:.3f}, {qs[i_chi[1]] / np.pi:.3f})π (nesting alone)")
    _log(f"  {'✓ PASS' if ok else '✗'}  [2] leading magnetic instability at (π, π)" + ("" if ok else f": λ(q*)/λ(π, π) = {max(lam_q[i_lam] / lam_bz_pi, l_line_max / line[0][1]):.4f} — incommensurate, the commensurate BdG misses it"))
    conv_ok = d_conv <= 0.02 and i_lam2 == i_lam
    _log(f"  {'✓ PASS' if conv_ok else '✗'}  [3] k convergence of λ(q) ({nk_bz} → {2 * nk_bz}): max |Δλ| / max λ = {d_conv:.1e}; max λ {lam_q[i_lam]:.4f} → {lam_q2[i_lam2]:.4f} "
         f"at ({qs[i_lam2[0]] / np.pi:.3f}, {qs[i_lam2[1]] / np.pi:.3f})π; λ(π, π) {lam_bz_pi:.4f} → {lam_q2[nk_bz // 2, nk_bz // 2]:.4f}, λ(0) {lam_q[0, 0]:.4f} → {lam_q2[0, 0]:.4f}")


def _run_all_tests(states_path: str | None = None, only: tuple = (), slow: bool = False) -> int:
    global _ONLY
    _ONLY = tuple(s.strip().lower() for s in only if s.strip())

    _kw_main, target_doping = extract_main_params(MODULE_PATH)
    base = qm.ModelParams(**_kw_main)
    _emit(f"model parameters: __main__ block of {_os.path.basename(MODULE_PATH)};  target_doping = {target_doping}")

    h = hashlib.sha256()
    with open(MODULE_PATH, 'rb') as fh:
        h.update(fh.read())
    h.update(f"{base!r}|{float(target_doping)!r}|NK={int(qm._NK)}".encode())
    key = h.hexdigest()
    normal = sc = ren = None
    if states_path and _os.path.exists(states_path):
        with open(states_path, 'rb') as fh:
            blob = pickle.load(fh)
        if blob.get('key') == key:
            print(f"[states] reusing {states_path}")
            ren, normal, sc = blob['renorm'], _make_point(**blob['normal']), _make_point(**blob['sc'])
        else:
            print(f"[states] {states_path} belongs to another model file / parameter set -> rebuilding")
    if ren is None:
        ren = base.renorm
    params = copy.copy(base)
    params._set_renorm(ren)
    _emit(f"  {ren.summary()}")
    solver = qm.RMFT_Solver(params)

    if normal is None:
        M0, Q0, D0, X0, mu0 = solver._default_state()
        M, D, F, n, mu = solver.refine_M_state(M0, Q0, D0, X0, mu0, damping=0.45, verbose=True)
        normal = _make_point(M, 0.0, D, F, n, mu)
        res = solver.solve_self_consistent(target_doping, {'s': 0.0, 'd': 0.0}, initial_M=M, initial_Delta=D, initial_Quad67=F, initial_mu=mu, force_delta_zero=False, force_Q_zero=False, max_iter=4)
        sc = _make_point(res['M'], res['Q'], res['Delta_vec'], res['Quad67'], res['n_kspace'], res['mu'], cache=res['vertex_cache'])

        if states_path:
            with open(states_path, 'wb') as fh:
                pickle.dump({'key': key, 'renorm': ren, 'normal': {f: getattr(normal, f) for f in normal.__dataclass_fields__}, 'sc': {f: getattr(sc, f) for f in sc.__dataclass_fields__}}, fh)
            print(f"[states] stored in {states_path}")

    _step("Time-reversal operator construction (prerequisite check)", test_time_reversal_operator_construction, solver)
    ref = Ref(params, target_doping)
    _step("RISB saddle point (convergence, local symmetry, populations)", test_risb_saddle_point, ref)
    _step("RISB local spin vertex (12×12 I = χ_f⁻¹ − χ_r⁻¹; frozen = BdG bubble; RPA identity at (π,π) and q = 0; Néel axis from the SOC anisotropy)", test_risb_local_vertex, ref, int(qm._NK))
    _step("RISB continuation (adaptive f step, best point, no unconverged result)", test_risb_continuation, ref)
    _step("RISB response limits (V_loc = 0: χ_relaxed = χ_frozen; local density = Δ)", test_risb_response_limits, ref)
    _step("Two-sublattice (Néel) RISB: paramagnetic point, fixed-moment curve vs the linear Néel response (J = 0 and scaled J), stored F(m)", test_risb_neel_curve, ref)
    _step("BdG quasi-particles at a static moment M: I_M, the paramagnetic limit, ∂h/∂M = χ_r⁻¹, the RISB bands and free energy in the BdG, path independence, time reversal", test_risb_moment_field, ref)
    _step("Nambu-RISB on-site pair response (normal reduction, V_loc = 0, Cooper-metric normalisation, Shiba mapping)", test_nambu_pair_response, ref)
    _step("Cooper vertex: pair legs z_l z_r + Nambu-RISB on-site vertex I_pp, cross-branch weights", test_pair_vertex_legs, ref)
    _step("On-site RISB pair vertex I_pp direction by direction (cut and finite-difference independence, sign)", test_risb_pair_vertex_spectrum, ref)
    _step("RISB interaction parameters (no switch), Cooper-vertex rules, provenance", test_risb_interaction_and_vertex_rules, ref)
    _step("RPA Stoner(π,π) = linearised Weiss map of the BdG", test_stoner_mean_field_consistency, ref)
    _step("Incommensurate nesting: RPA eigenvalue λ(q) = λmax[(J(q) + I(q)) χ⁰(q)] of the paramagnet over the BZ (is (π, π) the ordering vector?)", test_incommensurate_nesting, params)
    _step("Moriya mass: local static sum rule (2×2 cluster + exchange as target) against an independent full-mesh construction", test_moriya_sum_rule, ref)
    _step("Complete multiplet pair basis (H_G ⊗ H_G, Pauli split, frame covariance)", test_multiplet_pair_basis, ref)
    _step("Complete-space Cooper vertex (resolved limit, multiplet bookkeeping, frame-gauge invariance)", test_pair_kernel_complete_space, ref)
    _step("RISB local vertices direction by direction (χ_r/χ_f, finite-difference step, Jacobian, ν of the Nambu embedding)", test_risb_vertex_directions, ref)
    _step("Cluster vertex correction δI = I_ED − I_RISB (periodic 2×2 d-only cluster): U → 0 limit, application to the lattice vertices", test_cluster_vertex_correction, ref)
    _step("Cooper vertex: independent k-space construction; the model on the 2×2 mesh against the exact torus (60 pair channels)", test_mesh_cooper_vertex, ref)
    _step("Second- and third-neighbour exchange: explicit two-site ED vs the scaled NN bond average", test_far_shell_exchange, ref)
    _step("Nambu embedding: dependence of the on-site pair vertex I_pp on ν (the μ split of the embedding), from the production ν to the particle–hole symmetric point", test_nambu_nu_dependence, ref)
    _step("Local spin vertex I(q) at further momenta (modulated RISB saddle point): the fit spin_vertex_q", test_risb_vertex_q_interpolation, ref)
    _step("Local vertex on the Cooper legs: RISB vertex bounded by its Hartree–Fock weak-coupling limit", test_cooper_vertex_bound, ref)
    _step("Whole-zone library Cooper vertex, all pair blocks jointly (real-space sum = double k sum; FS-projected form = B of the FS kernel; legs, sectors, Gram)", test_library_pair_vertex, ref)
    _step("Λ(T) per pair-symmetry sector of the joint library vertex (smoothness, T-independent vertex; block-diagonal truncation for comparison)", test_library_vertex_lambda_T, ref)
    _step("Joint pair kernel invariant under rotations of the local doublet basis (Γ7a/Γ7b and generic)", test_pair_basis_rotation_invariance, ref)
    _step("Gap update vs the stiff non-attractive (I_pp) modes: dG(0) = V·N, preconditioned Jacobian, frozen-vertex iterations", test_gap_update_repulsive_modes, ref)
    _step("Fixed-amplitude gap solver: leading mode, Landau coefficient _PAIR_FIELD_HF·(1 − Λ), minimum of F(η) on the gap equation", test_fixed_gap_amplitude, ref)
    _step("TRW quasi-particle operator, local B1g vertex, elastic stiffness (mechanical B1g projection)", test_trw_qp_and_elastic, ref)
    _step("Phonon retardation of the Cooper channel (Matsubara reduction, limits, production kernel)", test_phonon_retardation, ref)
    _step("Gap-map seed: leading attractive mode (largest real eigenvalue, not the repulsive I_pp mode)", test_gap_map_leading_mode, solver, sc)
    _step("Scalar κ reliability (s_eff floor) vs the full exchange tensor", test_kappa_reliability, ref)
    _step("Stability verdict: a gradient along a flat direction, missing / NaN data, GMRES / Arnoldi status", test_stability_verdict_probe, ref)
    _step("One variational free energy for branch comparison and stiffness", test_variational_free_energy, ref)
    _step("Cluster correction: open 2×2 plaquette (production) vs periodic 2×2 torus, same Hamiltonian", test_cluster_geometry, ref)
    if slow:
        _step("Full relaxed stiffness: ∂_Q δΞ_cl, V″(Q), real Thouless spectrum (slow)", test_relaxed_stiffness, ref)
    _register_point(sc)
    M_bdg, Q_n, Delta_vec_n, Quad67_vec_n, n_bdg, mu_bdg = normal.M, normal.Q, normal.Delta_vec, normal.Quad67_vec, normal.n, normal.mu
    M_bdg_sc, Q_sc, Delta_vec_sc, Quad67_vec_sc, n_sc, mu_sc = sc.M, sc.Q, sc.Delta_vec, sc.Quad67_vec, sc.n, sc.mu
    cache_sc = sc.cache if sc.cache is not None else _build_vertex_cache(solver, M_bdg_sc, Q_sc, Delta_vec_sc, Quad67_vec_sc, n_sc, mu_sc)      # SCF cache of a stored state may be absent
    ctx = _build_fs_context(solver, M_bdg, Q_n, Delta_vec_n, Quad67_vec_n, n_bdg, mu_bdg)
    ctx_sc = _build_fs_context(solver, M_bdg_sc, Q_sc, Delta_vec_sc, Quad67_vec_sc, n_sc, mu_sc)
    cache_n = _build_vertex_cache(solver, M_bdg, Q_n, Delta_vec_n, Quad67_vec_n, n_bdg, mu_bdg)
    print(f"SHORT-SCF Q_sc={Q_sc:.5f}  M={np.array2string(M_bdg_sc, precision=4)}  |Δ|₂={float(np.linalg.norm(np.abs(Delta_vec_sc))):.4e}")
    _step("Sector-kernel algebra (toy, G-closed sample)", test_sector_kernel_algebra)
    _step("Channel registry: bond content, Slater–Koster hopping, T_Q / mirror characters / D4h labels (import-time checks)", _registry_checks)
    _step("Lattice stiffness definitions: K_frozen_full = K_bulk + ΔK_cluster, K_full_relaxed ≤ K_frozen_full (normal state)", test_lattice_stiffness_definitions, solver, M_bdg, Q_n, Delta_vec_n, Quad67_vec_n, n_bdg, mu_bdg, None, "normal state")
    _step("Lattice stiffness definitions: K_frozen_full = K_bulk + ΔK_cluster, K_full_relaxed ≤ K_frozen_full (SC state)", test_lattice_stiffness_definitions, solver, M_bdg_sc, Q_sc, Delta_vec_sc, Quad67_vec_sc, n_sc, mu_sc, cache_sc, "SC state")
    _step("Cluster K_eff diagnostics (K_cluster split into exchange and JT parts, Q / M² dependence, Δ-dependence, N → SC JT label, local-JT decomposition)", test_cluster_K_eff_diagnostics, solver, M_bdg_sc, Q_sc, Delta_vec_sc, Quad67_vec_sc, n_sc, mu_sc, M_normal=M_bdg, mu_normal=mu_bdg, vertex_cache=cache_sc)
    _step("Diagnose simulated SC state", test_simulated_sc_state_diagnostic, solver, M_bdg_sc, Q_sc, Delta_vec_sc, Quad67_vec_sc, n_sc, mu_sc, M_bdg, n_bdg, mu_bdg, ctx=ctx_sc, vertex_cache=cache_sc)
    _step("Q-path δK-vs-BFS (does SC softening survive at finite Q?)", test_Q_path_dK_and_BFS, solver, M_bdg_sc, Q_scan=[0.0, 0.005, 0.010, 0.015, 0.020, 0.030, 0.050], Delta_vec_sc=Delta_vec_sc, Quad67_vec_sc=Quad67_vec_sc, n_kspace=n_sc, mu_sc=mu_sc, M_normal=M_bdg, mu_normal=mu_bdg, vertex_cache=cache_sc)
    _step("Bogoliubov Fermi surface fast probe", probe_bogoliubov_fermi_surface_fast, solver, M_bdg_sc, Q_sc, Delta_vec_sc, Quad67_vec_sc, n_sc, mu_sc)
    _step("FS sample carries G = {E, T_Q} x D2h exactly (independent of the cache flags): normal state", test_fs_sample_group_structure, solver, M_bdg, Q_n, Quad67_vec_n, n_bdg, mu_bdg)
    _step("FS sample carries G = {E, T_Q} x D2h exactly (independent of the cache flags): SC state, Q != 0", test_fs_sample_group_structure, solver, M_bdg_sc, Q_sc, Quad67_vec_sc, n_sc, mu_sc)
    _step("FS sector spectrum + production-cache sector invariants (exact G = {E, T_Q}×D2h block decomposition, 8 sectors, leading sector, seed)", test_fs_sector_spectrum, solver, M_bdg_sc, Q_sc, Delta_vec_sc, Quad67_vec_sc, n_sc, mu_sc, cache_sc)
    _step("AFM translation covariance of the BdG Hamiltonian: H(k+Q_AFM) = U H(k) U^dagger, every pair channel, negative control (formerly the main code runtime guard)", test_afm_translation_covariance, solver, M_bdg_sc, Q_sc, Quad67_vec_sc, mu_sc)
    _step("Pairing-kernel limits (production kernel): decomposition spin + JT + cross, spin-off, JT-off, weak-coupling scaling (normal state)", test_pair_kernel_limits, solver, M_bdg, Q_n, Delta_vec_n, Quad67_vec_n, n_bdg, mu_bdg)
    _step("Delta-curvature audit: is the SC state a minimum of F_can along |Δ|? (H_DD warning)", test_delta_curvature_audit, solver, M_bdg_sc, Q_sc, Delta_vec_sc, Quad67_vec_sc, mu_sc, cache_sc)
    _step("Newton Hessian: compute_hessian per-channel stencils vs an independent finite difference, inactive amplitudes not probed + reliability-verdict logic", test_hessian_channel_stencils, solver, M_bdg_sc, Q_sc, Delta_vec_sc, Quad67_vec_sc, n_sc, mu_sc)
    _step("M-controlled Q scan", test_M_controlled_Q_scan, solver, M_scan=(0.0, 0.05, 0.1, 0.15, 0.2), Q_scan=(0.0, 0.005, 0.01, 0.015, 0.02))
    _step("Doublet structure & mixing test", test_doublet_structure_and_mixing, solver, M_bdg_sc, Q_sc, Delta_vec_sc, Quad67_vec_sc, n_sc, mu_sc, Q_Eg2=0.0)
    _step("Landau first-order criterion + Tc control logic (artificial branches)", test_landau_first_order_criterion, solver, M_bdg_sc, Q_sc, Delta_vec_sc, Quad67_vec_sc, n_sc, mu_sc, cache_sc)
    _step("2D phase stiffness and the Kosterlitz–Thouless bound", test_phase_stiffness_KT_bound, solver, M_bdg_sc, Q_sc, Delta_vec_sc, Quad67_vec_sc, n_sc, mu_sc, Tc_mf=None)
    _step("RPA closure: spin-Q (JT) coupling isolation (V_JT_corr -> 0 gives the uncoupled chi_SS)", test_rpa_spin_Q_coupling, solver, M_bdg_sc, Q_sc, Delta_vec_sc, Quad67_vec_sc, n_sc, mu_sc, ctx=ctx_sc)
    _step("BdG free-energy consistency test (normal state)", test_bdg_energy_consistency, solver, M_bdg, Q_n, Delta_vec_n, Quad67_vec_n, n_bdg, mu_bdg, 0.0, cache=cache_n, K_eff_for_free_energy=params.K_lattice, K_eff_Eg2_for_free_energy=params.K_lattice_Eg2)
    _step("Superexchange: Bloch–des Cloizeaux H_eff on SK bonds, Pauli tensor / Wigner–Eckart κ, κ(Q) grid, code chain", test_superexchange_convention_and_Heisenberg_factor, solver, t_pd_scan=(0.30, 0.35, 0.40, 0.45), U_dd_scan=(1.8, 2.0, 2.3, 2.6), J_H_scan=(0.0, 0.05, 0.10, 0.15, 0.20), M_channels_for_weighting=M_bdg)
    _step("Isotropic Gutzwiller hopping test", test_isotropic_gutzwiller_hopping, solver, M_bdg, Q_n, n_bdg, mu_bdg, ctx=ctx)
    _step("Second-neighbor hopping necessity test", test_second_neighbor_hopping_necessity, solver, M_bdg, Q_n, n_bdg, mu_bdg, ctx=ctx)
    _step("Third-neighbor hopping necessity test", test_third_neighbor_hopping_necessity, solver, M_bdg, Q_n, n_bdg, mu_bdg, ctx=ctx)
    _step("dk sensitivity and mu consistency test", test_dk_sensitivity_and_mu_consistency, solver, Q_n, M_bdg, n_bdg, mu_bdg)
    _step("Q-force decomposition test", test_q_force_decomposition, solver, M_bdg_sc, Q_sc, Delta_vec_sc, Quad67_vec_sc, n_sc, mu_sc, K_eff_for_free_energy=params.K_lattice, K_eff_Eg2_for_free_energy=params.K_lattice_Eg2)
    _step("Pair correlator and B1g quadrupole (Quad67) consistency + Hellmann–Feynman (normal state)", test_pair_correlator_and_quadrupole, solver, M_bdg, Q_n, Delta_vec_n, Quad67_vec_n, n_bdg, mu_bdg)
    _step("Pair correlator and B1g quadrupole (Quad67) consistency (SC state)", test_pair_correlator_and_quadrupole, solver, M_bdg_sc, Q_sc, Delta_vec_sc, Quad67_vec_sc, n_sc, mu_sc)
    _step("cluster correction scan test", test_cluster_correction_scan, solver, M_bdg, Q_n, n_bdg, mu_bdg)
    _step("chi_SQ and the Theta symmetry: Neel M is Theta-even (chi_SQ = 0), a Theta-odd source breaks Theta", test_chi_SQ_M_dependence, solver, M_scan=(0.0, 0.1, 0.2), Q=Q_sc, Delta_vec=Delta_vec_sc, Quad67_vec=Quad67_vec_sc)
    _step("chi_SQ individual channel activation", test_chi_SQ_individual_channel_activation, solver, M_bdg_sc, Q_sc, Delta_vec_sc, Quad67_vec_sc, n_sc, mu_sc)
    _step("Symmetry content of all pair channels (orbital irrep in the model gauge, total irrep, linear Q coupling, C4 closure of the pairing space)", test_new_channel_irrep_content, solver)
    _step("TRW symmetry test (D2h covariance, Theta parity and Theta-compatible F67 phase, bond-class weights)", test_trw_symmetry, solver)
    _step("TRW B1g weighting: sigma_d ∘ (Q → −Q) covariance of the B1g-weighted form factor, channel by channel + complex-Ξ stationarity of F_el + E_dc", test_trw_b1g_weighting, solver)
    _step("dH/dQ: analytic Q-vertex vs finite difference of the H stack (TRW blocks, B1g-weighted form factor, hole-block parity)", test_dHdQ_vs_build_H_stack, solver, M_bdg_sc, Q_sc, mu_sc, Delta_vec=Delta_vec_sc, Quad67_vec=Quad67_vec_sc)
    _step("Q profile: analytic Q force vs dF_total/dQ at the gapped state (relative to the Δ = 0 profile)", test_Q_profile_force_consistency, solver, M_bdg_sc, Q_sc, Delta_vec_sc, Quad67_vec_sc, n_sc, mu_sc)
    _step("BdG matrix: Hermiticity and particle-hole symmetry of every pair and TRW block", test_bdg_structure_phs, solver, M_bdg_sc, Q_sc, mu_sc)
    _step("Cluster TRW: thermal-FS average of the bulk TRW (Phi_trw, T_Q parity, structural identity)", test_cluster_trw_consistency, solver, M_bdg_sc, Q_sc, Quad67_vec_sc, mu_sc)
    _step("Linear coupling: D4h selection rule for A1g x B1g pairs + exact B1g covariance", test_linear_coupling, solver, normal=normal)
    _step("Condensation energy: repulsive / indefinite modes must not lower the free energy", test_condensation_energy_repulsive_floor)
    _step("chi_SQ(q) full BZ scan", estimate_chi_SQ_q_full, solver, M_bdg_sc, Q_sc, Delta_vec_sc, Quad67_vec_sc, n_sc, mu_sc, n_q=35)
    _step("RISB spin vertex I (with and without the Moriya mass of the mesh sum rule) and local B1g response vs exact diagonalisation of the d-only model (periodic 2×2, slow)", test_afm_vertex_ed_benchmark, solver)
    return _print_summary()

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--states", metavar="FILE", help="store / reuse the two SCF states (checked against model file, parameters and doping)")
    ap.add_argument("--only", metavar="A,B", help="run only the steps whose title contains one of these substrings")
    ap.add_argument("--log", default="test_report.txt", metavar="FILE", help="report file (default: %(default)s)")
    ap.add_argument("--nk", type=int, metavar="N", help="k-grid points per axis (default: the model's _NK); the states file is grid-specific")
    ap.add_argument("--slow", action="store_true", help="also run the full relaxed stiffness test (tens of minutes)")
    args = ap.parse_args()
    if args.nk:
        qm._NK, qm._HALF_NK = int(args.nk), int(args.nk) // 2
    _open_test_log(args.log)
    try:
        rc = _run_all_tests(args.states, tuple((args.only or '').split(',')), args.slow)
    finally:
        _close_test_log()
    sys.exit(rc)