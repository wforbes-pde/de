import numpy as np
import pandas as pd
import random
import matplotlib.pyplot as plt
import os
import logging
import sys
from sklearn.metrics import root_mean_squared_error, mean_absolute_error
from whittaker_eilers import WhittakerSmoother
from scipy.integrate import cumulative_trapezoid


print_master = True

def chi2_from_cholesky(mu_model, mu_obs, L):
  """Compute chi^2 for shape (M,) or (M, K) theoretical distance moduli."""
  model = np.asarray(mu_model, dtype=float)
  if model.ndim == 1:
    model = model[:, None]  # (M, 1)
  M, K = model.shape

  obs_arr = np.asarray(mu_obs, dtype=float)
  if obs_arr.ndim == 1 and obs_arr.size == M:
    obs = obs_arr[:, None]  # (M, 1) -> broadcasts to (M, K)
  elif obs_arr.size == M * K:
    # Use order="F" if y_train was built with np.tile(mu_tilde, K),
    # or order="C" if built with np.repeat(mu_tilde, K).
    obs = obs_arr.reshape((M, K), order="F")
  else:
    obs = obs_arr.reshape((M, K))

  residual = obs - model  # (M, K)
  y = np.linalg.solve(L, residual)  # (M, K)
  chi2 = np.sum(y**2, axis=0)  # (K,)
  return float(chi2[0]) if chi2.size == 1 else chi2

def valid_cosmo(theta, Omega_r, return_indices=False):
    theta = np.asarray(theta)

    if theta.ndim == 1:
        theta = theta[np.newaxis, :]

    Om, Ok, Ol, H0 = theta[:, 0], theta[:, 1], theta[:, 2], theta[:, 3]
    w = theta[:, 4:]

    valid = (
        np.all(np.isfinite(theta), axis=1) &
    (Om >= 0.10) & (Om <= 0.70) &
    (Ok >= -0.05) & (Ok <= 0.05) &
    #(Ol >= 0.05) & (Ol <= 1) &
    (H0 >= 60.0) & (H0 <= 80.0) &
    np.all((w >= -1.5) & (w <= -1/3), axis=1) & 
        np.isclose(Om + Ok + Ol + Omega_r, 1.0, rtol=0.0, atol=1e-8)
    )

    if return_indices:
        return np.where(valid)[0]

    return valid[0] if len(valid) == 1 else valid


def fitness_metric(metric_def, y_true, y_pred, sigma):
    if metric_def == 'rmse':
        fitness_ = root_mean_squared_error(y_true, y_pred, multioutput='raw_values')
    if metric_def == 'mae':
        fitness_ = mean_absolute_error(y_true, y_pred, multioutput='raw_values')
    if metric_def == 'chisq':
        fitness_ = (y_true-y_pred)**2/sigma**2
        fitness_ = np.sum(fitness_, axis=0)
    return fitness_


def DM_prime(c_, H0, omega_k, DC):

    omega_k = omega_k.reshape(len(omega_k),1)
    omega_k = omega_k.T
    H0 = H0.reshape(len(H0),1)
    H0=H0.T
    #d = DC.copy()

    # Because DM_prime starts with d = DC.copy() and only updates omega_k > 0 and omega_k < 0, 
    # any candidate with omega_k == 0 leaves DM_p equal to DC instead of 1.0. Since $D_C$ grows 
    # with redshift, (DM_p**2 - 1) becomes DC**2 - 1 instead of 0! 
    # # For flat space ($\Omega_k = 0$), the derivative with respect to the dimensionless 
    # comoving distance $x = H_0 D_C / c$ is identically 1.0:
    d = np.ones_like(DC, dtype=float)

    # omega_k > 0:

    k_array = omega_k > 0
    d[:,k_array[0]] = np.cosh( np.sqrt(omega_k[k_array])*(H0[k_array]*DC[:,k_array[0]])/c_ )

    # omega_k < 0:

    k_array = omega_k < 0
    d[:,k_array[0]] = np.cos( np.sqrt(np.abs(omega_k[k_array]))*(H0[k_array]*DC[:,k_array[0]])/c_ )

    return d

def DM_(c, H0, Ok, DC):
    """
    Transverse comoving distance.
    DC, DM in Mpc; H0 in km/s/Mpc; c in km/s.
    Handles Ok → 0 correctly.
    """
    H0 = np.asarray(H0, dtype=float).reshape(-1)
    Ok = np.asarray(Ok, dtype=float).reshape(-1)
    DC = np.asarray(DC, dtype=float)

    # dimensionless comoving distance
    x = (H0[None, :] * DC) / c          # shape (nz, NP)

    # flat limit
    DM = DC.copy()

    # open (Ok > 0)
    pos = Ok > 1e-10
    if np.any(pos):
        sqrtOk = np.sqrt(Ok[pos])
        DM[:, pos] = (c / (H0[pos] * sqrtOk)) * np.sinh(sqrtOk * x[:, pos])

    # closed (Ok < 0)
    neg = Ok < -1e-10
    if np.any(neg):
        sqrtAbs = np.sqrt(-Ok[neg])
        DM[:, neg] = (c / (H0[neg] * sqrtAbs)) * np.sin(sqrtAbs * x[:, neg])

    return DM


def Sk(X, omega_k):

    omega_k = omega_k.reshape(np.max(omega_k.shape),1)
    omega_k = omega_k.T
    d = X.copy()

    # omega_k > 0:

    k_array = omega_k > 0
    d[:,k_array[0]] = np.sinh( X[:,k_array[0]])

    # omega_k < 0:

    k_array = omega_k < 0
    d[:,k_array[0]]  = np.sin( X[:,k_array[0]])

    return d

def supernova(y_train, NP_, pop, Omega_r, c_, X_train, omega_M, omega_k, omega_lambda, H0, w):
    
    y_train = np.full(fill_value=y_train,shape=(len(y_train),NP_))
    X_train = np.array(X_train)
    X_train = X_train.reshape(len(X_train),1)
    zp = np.full(fill_value=X_train,shape=(len(X_train),NP_))

    # constant or DDE w(z)

    w=w.T

    add_zero = np.zeros((1,NP_,), dtype=np.float32)
    zp = np.concatenate((add_zero, zp), axis=0)

    add_w_zero = np.zeros((1,NP_,), dtype=np.float32) + w[0]
    w = np.concatenate((add_w_zero, w), axis=0)

    f_integrand = (1+w) / (1+zp)    
    fde_integral = cumulative_trapezoid(f_integrand, zp, initial=0.0, axis=0)    

    # construct E(z')

    omega_M = omega_M.T
    omega_k = omega_k.T
    omega_lambda = omega_lambda.T
    H0 = H0.T

    e0 = Omega_r*(1+zp)**4
    e1 = omega_M*(1+zp)**3
    e2 = omega_k*(1+zp)**2
    e3 = omega_lambda*np.exp(3*fde_integral) # f(z) << (1+z)^3
    E = np.sqrt(e0+e1+e2+e3)
    
    E_integrand = 1/E
    I_vector = cumulative_trapezoid(E_integrand, zp, initial=0.0, axis=0)

    # luminosity distance calculation

    # Convert dimensionless comoving distance to physical Mpc.
    DC = (c_ / H0) * I_vector

    # Transverse comoving distance (DC in Mpc).
    DM = DM_(c_, H0, omega_k, DC)          # I_vector already = ∫ dz/E
    dL = (1 + zp) * DM
    muC = 5 * np.log10(dL[1:]) + 25

    return muC, I_vector[1:], E[1:]

def curvature(c_, H0, E, omega_k, I_vector, NP_):

    # DH = c/H(z)

    DH = c_/(H0*E)
    DC = c_/H0 * I_vector
    DM = DM_(c_, H0, omega_k, DC)

    DM_p = DM_prime(c_, H0, omega_k, DC)
    curvature = (DM_p**2 - 1) / (H0*DM/c_)**2   

    return curvature, DM, DH

def chronometer(omega_M, omega_k, omega_lambda, H0, Omega_r, NP_, w, bigz, chrono_H, chrono_z, chrono_H_std):
    chrono_z = np.array(chrono_z)
    chrono_z = chrono_z.reshape(len(chrono_z),1)
    zp = np.full(fill_value=chrono_z,shape=(len(chrono_z),NP_))

    # interpolate

    bigz = np.array(bigz).reshape(len(bigz),1)
    bigz = np.full(fill_value=bigz,shape=(len(bigz),NP_))
    wc = redshift_interp1(zp, bigz, w)

    add_zero = np.zeros((1,NP_,), dtype=np.float32)
    zp = np.concatenate((add_zero, zp), axis=0)

    add_w_zero = np.zeros((1,NP_,), dtype=np.float32) + w[0]
    wc = np.concatenate((add_w_zero, wc), axis=0)

    f_integrand = (1+wc) / (1+zp)
    fde_integral = cumulative_trapezoid(f_integrand, zp, initial=0.0, axis=0)

    omega_M_ = omega_M.T
    omega_k_ = omega_k.T
    omega_lambda_ = omega_lambda.T
    H0_ = H0.T

    e0 = Omega_r*(1+zp)**4
    e1 = omega_M_*(1+zp)**3
    e2 = omega_k_*(1+zp)**2
    e3 = omega_lambda_*np.exp(3*fde_integral)
    E_C = np.sqrt(e0+e1+e2+e3)
    Hz = H0_*E_C

    chrono_H_std = np.array(chrono_H_std)
    chrono_H_std = chrono_H_std.reshape(len(chrono_H_std),1)
    chrono_H_std = np.full(fill_value=chrono_H_std,shape=(len(chrono_H_std),NP_))
    return Hz[1:], chrono_H_std

def redshift_interp1(wzi, z, wz):

    # numpy.interp(x, xp, fp, left=None, right=None, period=None)
    # x: The x-coordinates at which to evaluate the interpolated values
    # xp: The x-coordinates of the data points (must be increasing).
    # fp: The y-coordinates of the data points, matching the length of xp.

    result = np.column_stack([
        np.interp(wzi[:, i], z[:, i], wz[:, i])
        for i in range(wz.shape[1])
    ])
    return result


def redshift_interp0(wzi, z, wz):

    # numpy.interp(x, xp, fp, left=None, right=None, period=None)
    # x: The x-coordinates at which to evaluate the interpolated values
    # xp: The x-coordinates of the data points (must be increasing).
    # fp: The y-coordinates of the data points, matching the length of xp.

    result = np.column_stack([
        np.interp(wzi[:, i], z[:, i], wz[:, i])
        for i in range(wz.shape[0])
    ])
    return result


def uncorr_bao(zp, rs, uncorr_bao_indices, NP_, uncorr_bao_z,
               Omega_r, c_, w, Omega_M, Omega_k, Omega_lambda, H0):

    # Redshift grid
    bao_z = np.asarray(uncorr_bao_z, dtype=np.float64).reshape(-1, 1)
    bao_z = np.broadcast_to(bao_z, (len(bao_z), NP_))

    # Cosmological parameters
    Omega_r = np.asarray(Omega_r).reshape(1, -1)
    Omega_M = np.asarray(Omega_M).reshape(1, -1)
    Omega_k = np.asarray(Omega_k).reshape(1, -1)
    Omega_lambda = np.asarray(Omega_lambda).reshape(1, -1)
    H0 = np.asarray(H0).reshape(1, -1)

    # Interpolate w(z) at BAO redshifts
    w_at_bao = redshift_interp1(bao_z, zp, w.T)

    # Integration grid starts at z=0
    z_integral = np.concatenate([np.zeros((1, NP_), dtype=np.float64), bao_z], axis=0)

    w_zero = redshift_interp1(np.zeros((1, NP_)), zp, w.T)
    w_integral = np.concatenate([w_zero, w_at_bao], axis=0)

    w_integral = np.concatenate([
        w_at_bao[:1],
        w_at_bao
    ], axis=0)

    # Dark energy density evolution
    f_integrand = (1.0 + w_integral) / (1.0 + z_integral)

    fde_integral = cumulative_trapezoid(f_integrand, z_integral, initial=0.0, axis=0 )

    # Expansion history on the complete integration grid
    e0 = Omega_r * (1.0 + z_integral)**4
    e1 = Omega_M * (1.0 + z_integral)**3
    e2 = Omega_k * (1.0 + z_integral)**2
    e3 = Omega_lambda * np.exp(3.0 * fde_integral)

    E = np.sqrt(e0 + e1 + e2 + e3)

    # Comoving distance integral from zero
    E_integrand = 1.0 / E

    I_vector = cumulative_trapezoid(E_integrand, z_integral, initial=0.0, axis=0)

    # Distances and expansion rate
    DH = c_ / (H0 * E)
    DC = (c_ / H0) * I_vector
    DM = DM_(c_, H0, Omega_k, DC)
    DA = DM / (1.0 + z_integral)
    DV = (z_integral * DH * DM**2)**(1.0 / 3.0)

    # Remove z=0 integration row
    DH = DH[1:]
    DM = DM[1:]
    DA = DA[1:]
    DV = DV[1:]
    E = E[1:]

    # BAO observables
    rsoDV = rs / DV
    DAors = DA / rs
    DVors = DV / rs
    DHors = DH / rs
    Htrs = H0 * E * rs

    # Populate predictions
    rso_DV_indices, DA_ors_indices, DV_ors_indices, DH_ors_indices, H_trs_indices = uncorr_bao_indices

    uncorr_bao_pred = np.zeros((len(bao_z), NP_), dtype=np.float64)

    uncorr_bao_pred[rso_DV_indices] = rsoDV[rso_DV_indices]
    uncorr_bao_pred[DA_ors_indices] = DAors[DA_ors_indices]
    uncorr_bao_pred[DV_ors_indices] = DVors[DV_ors_indices]
    uncorr_bao_pred[DH_ors_indices] = DHors[DH_ors_indices]
    uncorr_bao_pred[H_trs_indices] = Htrs[H_trs_indices]

    return uncorr_bao_pred



def aniso_bao(zp, rs, aniso_bao_indices, NP_, aniso_bao_z,
              Omega_r, c_, w, Omega_M, Omega_k, Omega_lambda, H0):

    # Redshift grid
    bao_z = np.asarray(aniso_bao_z, dtype=np.float64).reshape(-1, 1)
    bao_z = np.broadcast_to(bao_z, (len(bao_z), NP_))

    # Cosmological parameters
    Omega_r = np.asarray(Omega_r).reshape(1, -1)
    Omega_M = np.asarray(Omega_M).reshape(1, -1)
    Omega_k = np.asarray(Omega_k).reshape(1, -1)
    Omega_lambda = np.asarray(Omega_lambda).reshape(1, -1)
    H0 = np.asarray(H0).reshape(1, -1)

    # Interpolate w(z) at BAO redshifts
    w_at_bao = redshift_interp1(bao_z, zp, w.T)

    # Integration grid starting at z=0
    z_integral = np.concatenate([
        np.zeros((1, NP_), dtype=np.float64),
        bao_z
    ], axis=0)

    # Interpolate w(0) directly
    w_zero = redshift_interp1(np.zeros((1, NP_), dtype=np.float64), zp, w.T)

    w_integral = np.concatenate([w_zero, w_at_bao], axis=0)

    # Dark energy density evolution
    f_integrand = (1.0 + w_integral) / (1.0 + z_integral)

    fde_integral = cumulative_trapezoid(f_integrand, z_integral, initial=0.0, axis=0)

    # Expansion history
    e0 = Omega_r * (1.0 + z_integral)**4
    e1 = Omega_M * (1.0 + z_integral)**3
    e2 = Omega_k * (1.0 + z_integral)**2
    e3 = Omega_lambda * np.exp(3.0 * fde_integral)

    E = np.sqrt(e0 + e1 + e2 + e3)

    # Comoving distance integral
    E_integrand = 1.0 / E

    I_vector = cumulative_trapezoid(E_integrand, z_integral, initial=0.0, axis=0)

    # Distances
    DH = c_ / (H0 * E)
    DC = (c_ / H0) * I_vector
    DM = DM_(c_, H0, Omega_k, DC)
    #DA = DM / (1.0 + z_integral)
    DV = (z_integral * DH * DM**2)**(1.0 / 3.0)

    # Remove z=0 row
    DH = DH[1:]
    DM = DM[1:]
    DV = DV[1:]

    # Anisotropic BAO observables
    DVors = DV / rs
    DMors = DM / rs
    DHors = DH / rs

    # Construct predictions
    DV_ors_indices, DM_ors_indices, DH_ors_indices = aniso_bao_indices

    aniso_bao_pred = np.zeros((len(bao_z), NP_), dtype=np.float64)

    aniso_bao_pred[DV_ors_indices] = DVors[DV_ors_indices]
    aniso_bao_pred[DM_ors_indices] = DMors[DM_ors_indices]
    aniso_bao_pred[DH_ors_indices] = DHors[DH_ors_indices]

    return aniso_bao_pred


def cmb( X_train,    w,    Omega_M,    Omega_k,    Omega_lambda,    H0,    Omega_r,    NP_,    c_,    omega_gamma,
    omega_b,    omega_r_phys,    n_grid_rs=4097,    n_grid_z=2000):
    """
    Calculate theta_* = r_s(z_*) / D_M(z_*).

    z_star is recalculated for every population member.

    Assumes w(z) = -1 above z = 2.4.
    """

    # --------------------------------------------------
    # Population arrays
    # --------------------------------------------------

    Omega_M = np.asarray(Omega_M, dtype=float).reshape(-1)
    Omega_k = np.asarray(Omega_k, dtype=float).reshape(-1)
    Omega_lambda = np.asarray(Omega_lambda, dtype=float).reshape(-1)
    H0 = np.asarray(H0, dtype=float).reshape(-1)
    Omega_r = np.asarray(Omega_r, dtype=float).reshape(-1)

    if H0.size != NP_:
        raise ValueError("H0 does not match NP_.")

    # --------------------------------------------------
    # Recombination redshift for each candidate
    # --------------------------------------------------

    z_star = recombination_z_star(Omega_M, H0, omega_b)

    # --------------------------------------------------
    # Sort fitted w(z) data
    # --------------------------------------------------

    z_data = np.asarray(X_train, dtype=float).reshape(-1)
    w_data = np.asarray(w, dtype=float)

    if w_data.shape != (NP_, z_data.size):
        raise ValueError(
            f"Expected w shape {(NP_, z_data.size)}, "
            f"received {w_data.shape}"
        )

    order = np.argsort(z_data)
    z_data = z_data[order]
    w_data = w_data[:, order]

    z_transition = 2.4

    if z_data[-1] > z_transition:
        raise ValueError(
            "This implementation assumes the fitted w(z) "
            "grid does not extend above z=2.4."
        )

    # --------------------------------------------------
    # Construct common redshift grid
    # --------------------------------------------------

    z_max = np.max(z_star)
    z_high = (np.geomspace(1.0 + z_transition, 1.0 + z_max, n_grid_z) - 1.0)
    z_grid = np.unique(np.concatenate(([0.0], z_data, [z_transition], z_high)))

    # --------------------------------------------------
    # Interpolate w(z) for each candidate
    # --------------------------------------------------

    w_grid = np.empty((z_grid.size, NP_))

    for j in range(NP_):
        w_grid[:, j] = np.interp(
            z_grid, z_data, w_data[j, :],
            left=w_data[j, 0], right=w_data[j, -1]
        )

    # Force cosmological constant above z = 2.4 (required)
    mask_high = z_grid >= z_transition
    w_grid[mask_high, :] = -1.0

    # ---- recommended high-z extrapolation ----
    # hold the last reconstructed value constant above z_transition

    mask_high = z_grid >= z_transition

    # ------------------------------------------

    # --------------------------------------------------
    # Calculate comoving radial distance to each z_*
    # --------------------------------------------------

    zcmb = np.broadcast_to(z_grid[:, None], (z_grid.size, NP_))
    cfde_integrand = (1.0 + w_grid ) / (1.0 + zcmb)
    cfde_integral = cumulative_trapezoid(cfde_integrand, zcmb, axis=0, initial=0.0)

    E2 = (
        Omega_r[None, :] * (1.0 + zcmb)**4
        + Omega_M[None, :] * (1.0 + zcmb)**3
        + Omega_k[None, :] * (1.0 + zcmb)**2
        + Omega_lambda[None, :]
        * np.exp(3.0 * cfde_integral)
    )

    E_inv = 1.0 / np.sqrt(E2)
    C_int = cumulative_trapezoid(E_inv, zcmb, axis=0, initial=0.0 )
    DC = (c_ / H0[None, :]) * C_int

    # Interpolate DC at each candidate's own z_star.
    DC_star = np.array([np.interp( z_star[j], z_grid, DC[:, j] ) for j in range(NP_)])

    # Transverse comoving distance.
    DM_star = DM_(c_, H0, Omega_k,  DC_star[None, :])
    DM_star = np.asarray(DM_star).reshape(-1)

    # --------------------------------------------------
    # Sound horizon at each candidate's own z_*
    # --------------------------------------------------

    rs_star = new_rs(
        c_=c_,
        omega_gamma=omega_gamma,
        omega_b=omega_b,
        omega_r_phys=omega_r_phys,
        H0=H0,
        Omega_M=Omega_M,
        Omega_k=Omega_k,
        Omega_lambda=Omega_lambda,
        z_star=z_star,
        n_grid=n_grid_rs
    )

    # --------------------------------------------------
    # Acoustic angular scale
    # --------------------------------------------------

    theta_calc = (rs_star / DM_star)[None, :]

    return theta_calc


def new_rs(c_, omega_gamma,omega_b,omega_r_phys, H0, Omega_M, Omega_k, Omega_lambda, z_star=None, n_grid=4097):
    """
    Calculate the sound horizon at photon decoupling.

    Each population member has its own z_star and integration grid.

    Physical densities:
        omega_gamma
        omega_b
        omega_r_phys

    Fractional densities:
        Omega_M
        Omega_k
        Omega_lambda
    """

    H0 = np.asarray(H0, dtype=float).reshape(-1)
    Omega_M = np.asarray(Omega_M, dtype=float).reshape(-1)
    Omega_k = np.asarray(Omega_k, dtype=float).reshape(-1)
    Omega_lambda = np.asarray(Omega_lambda, dtype=float).reshape(-1)

    NP_ = H0.size
    h = H0 / 100.0

    if z_star is None:
        z_star = recombination_z_star(Omega_M, H0, omega_b)

    z_star = np.broadcast_to(np.asarray(z_star, dtype=float), (NP_,))
    omega_r_phys = np.broadcast_to(np.asarray(omega_r_phys, dtype=float), (NP_,))
    omega_b = np.broadcast_to(np.asarray(omega_b, dtype=float), (NP_,) )

    # Convert fractional densities to physical densities.
    omega_m = Omega_M * h**2
    omega_k = Omega_k * h**2
    omega_lambda = Omega_lambda * h**2

    # Candidate-specific upper integration limits.
    a_star = 1.0 / (1.0 + z_star)

    # Common normalized grid, candidate-specific scale factor.
    u = np.linspace(0.0, 1.0, n_grid)
    a_grid = u[:, None] * a_star[None, :]

    # Baryon loading.
    Rb_bar = 3.0 * omega_b / (4.0 * omega_gamma)

    expansion_term = (
        omega_r_phys[None, :]
        + omega_m[None, :] * a_grid
        + omega_k[None, :] * a_grid**2
        + omega_lambda[None, :] * a_grid**4
    )

    integrand = 1.0 / np.sqrt((1.0 + Rb_bar[None, :] * a_grid) * expansion_term )
    integral = cumulative_trapezoid(integrand, a_grid, axis=0, initial=0.0 )[-1, :]
    rs_star = (c_ / (100.0 * np.sqrt(3.0))) * integral

    return rs_star


def recombination_z_star(Omega_M, H0, omega_b=0.02237):
    """
    Hu-Sugiyama approximation for photon decoupling redshift.

    Returns one z_star per population member.
    """
    h = np.asarray(H0, dtype=float) / 100.0
    omega_m = np.asarray(Omega_M, dtype=float) * h**2
    omega_b = np.asarray(omega_b, dtype=float)

    g1 = (0.0783 * omega_b**(-0.238) / (1.0 + 39.5 * omega_b**0.763))
    g2 = 0.560 / (1.0 + 21.1 * omega_b**1.81 )
    return (1048.0 * (1.0 + 0.00124 * omega_b**(-0.738))* (1.0 + g1 * omega_m**g2))




def new_fitness(y_train, X_train, pop, matrix, NP_, c_, omega_r, rs, theta_star, theta_star_sigma, z_star,
                omega_gamma,   
                chrono_H, chrono_z, chrono_H_std, 
                uncorr_bao_H, uncorr_bao_z, uncorr_bao_indices, uncorr_bao_error,     
                corr_aniso_bao_z, corr_aniso_bao_H, aniso_bao_indices, corr_bao_cov,
                penalty_, L):

    # only calculate fitness based on dataset

    # matrix SNe, curvature, chronometer, bao, cmb
    zero_fitness = np.zeros((NP_,), dtype=np.float32)
    curvature_fitness, chrono_fitness, uncorr_bao_fitness, corr_bao_fitness, cmb_fitness = zero_fitness,zero_fitness,zero_fitness,zero_fitness,zero_fitness
    
    Omega_M, Omega_k, Omega_lambda, H0 = pop[:,0],pop[:,1],pop[:,2],pop[:,3]
    w = pop[:,4:]

    h = H0 / 100.0
    Omega_r = omega_r / h**2

    # supernova

    muC, I_vector, E = supernova(y_train, NP_, pop, Omega_r, c_, X_train, Omega_M, Omega_k, Omega_lambda, H0, w)

    # if np.isnan(muC).any() | np.isinf(muC).any():
    #     breakpoint()

    y_train = np.full(fill_value=y_train,shape=(len(y_train),NP_))
    muC_fitness = chi2_from_cholesky(muC, y_train, L)

    # curvature

    curvature_, DM, DH = curvature(c_, H0, E, Omega_k, I_vector, NP_)

    if matrix[1] == 1:        
        
        Omega_k = Omega_k.reshape(len(Omega_k),1)
        #omega_k_f = np.full(fill_value=Omega_k_.T,shape=(len(curvature_),NP_))
        #curvature_fitness = fitness_metric(error_metric, omega_k_f, curvature_, None)
        curvature_fitness = 0

    # CHRONOMETER
    
    if matrix[2] == 1:  

        Hz, chrono_H_std = chronometer(Omega_M, Omega_k, Omega_lambda, H0, Omega_r, NP_, w.T, X_train, chrono_H, chrono_z, chrono_H_std)
        chrono_H = np.array(chrono_H)
        chrono_H = chrono_H.reshape(len(chrono_H),1)
        chrono_H = np.full(fill_value=chrono_H,shape=(len(chrono_H),NP_))
        chrono_fitness = fitness_metric('chisq', chrono_H, Hz, chrono_H_std)

    # uncorrelated, isotropic BAO ?
    
    if matrix[3] == 1:        
       
        # DM, DH, DC are in comoving Mpc. they are dimenionsless quantities        
        # interpolate values_at redshift to uncorrelated, isotropic BAO redshift values

        # interpolate these values from SNe z to uncorr_bao
        # rd/DV, DA/rd/ DV/rd, DH/rd, Htrs

        X_train = np.array(X_train).reshape(len(X_train),1)
        zp = np.full(fill_value=X_train,shape=(len(X_train),NP_))

        # DA = DM/(1+zp)
        # DV = (zp * DH * DM**2)**(1/3)

        uncorr_bao_pred = uncorr_bao(zp, rs, uncorr_bao_indices, NP_, uncorr_bao_z, Omega_r, c_, w,
                                     Omega_M, Omega_k, Omega_lambda, H0)
        uncorr_bao_H = np.array(uncorr_bao_H).reshape(len(uncorr_bao_H),1)
        uncorr_bao_true = np.full(fill_value=uncorr_bao_H,shape=(len(uncorr_bao_H),NP_))

        # if np.isnan(uncorr_bao_pred).any():
        #     breakpoint()
   
        uncorr_bao_error = np.array(uncorr_bao_error).reshape(len(uncorr_bao_error),1)
        uncorr_bao_fitness = fitness_metric('chisq', uncorr_bao_true, uncorr_bao_pred, uncorr_bao_error) 

        # correlated, anisotropic BAO ?

        # interpolate these values from SNe z to aniso_bao
        # DV/rs, DM/rs, DH/rs

        aniso_bao_pred = aniso_bao(
                                zp, rs, aniso_bao_indices, NP_, corr_aniso_bao_z,
                                Omega_r, c_, w,
                                Omega_M, Omega_k, Omega_lambda, H0
                            )
        corr_aniso_bao_H = np.array(corr_aniso_bao_H).reshape(len(corr_aniso_bao_H),1)
        corr_aniso_bao_true = np.full(fill_value=corr_aniso_bao_H,shape=(len(corr_aniso_bao_H),NP_))
        residual = corr_aniso_bao_true - aniso_bao_pred

        cov_np = np.asarray(corr_bao_cov, dtype=float)
        cov_np = 0.5 * (cov_np + cov_np.T)

        # Project onto the nearest positive-definite matrix (or add a tiny ridge)
        eigvals, eigvecs = np.linalg.eigh(cov_np)
        eigvals = np.maximum(eigvals, 1e-12)          # or 1e-10 * np.max(eigvals)
        cov_pd = eigvecs @ np.diag(eigvals) @ eigvecs.T

        # Optional: use Cholesky for numerical stability
        try:
            L = np.linalg.cholesky(cov_pd)
            y = np.linalg.solve(L, residual)
            corr_bao_fitness = np.sum(y**2, axis=0)
        except np.linalg.LinAlgError:
            # fall back to solve with the regularised matrix
            solved = np.linalg.solve(cov_pd, residual)
            corr_bao_fitness = np.sum(residual * solved, axis=0)

    # CMB

    if matrix[4] == 1:

        # Physical photon density
        T_CMB = 2.7255

        omega_gamma = (2.473e-5 * (T_CMB / 2.7255)**4 )

        # Physical baryon density
        omega_b = 0.02237

        # Physical radiation density (photons + relativistic neutrinos)
        omega_r_phys = omega_gamma * (1.0 + 0.2271 * 3.046)

        theta_calc = cmb(X_train, w, Omega_M, Omega_k, Omega_lambda, H0, Omega_r, NP_, c_, omega_gamma, omega_b, omega_r_phys)
        theta_star_true = np.full((1, NP_), theta_star)
        cmb_fitness = fitness_metric('chisq', theta_star_true, theta_calc, theta_star_sigma )

    # total variation/gradient

    lambda_, beta_ = penalty_

    # first-difference (gradient) penalty
    diff1 = np.diff(w, axis=1)          # shape (NP, n_z-1)
    p1 = lambda_ * np.sum(diff1**2, axis=1)

    # second-difference (curvature) penalty
    diff2 = np.diff(w, n=2, axis=1)     # shape (NP, n_z-2)
    p2 = beta_ * np.sum(diff2**2, axis=1)

    smoothness_prior = p1 + p2

    # cosmic sum rule
    
    #gamma_ = omega_M + omega_k + omega_lambda + Omega_r
    #cosmic_penalty = (np.maximum(gamma_,1)-1) + (np.minimum(gamma_,1)-1)*-1

    chisqe_ = muC_fitness + curvature_fitness*matrix[1] + chrono_fitness*matrix[2] + (uncorr_bao_fitness + corr_bao_fitness)*matrix[3] + matrix[4]*cmb_fitness

    return chisqe_, smoothness_prior


def reflect_bounds(x, lower, upper):
    """
    Reflect coordinates that fall outside [lower, upper] back into the interval.
    Works with scalars or numpy arrays.
    Handles multiple overshoots.
    """
    x = np.asarray(x, dtype=float)
    lower = np.asarray(lower, dtype=float)
    upper = np.asarray(upper, dtype=float)

    # Reflect until everything is inside the interval
    while True:
        below = x < lower
        above = x > upper

        if not (np.any(below) or np.any(above)):
            break

        x = np.where(below, 2*lower - x, x)
        x = np.where(above, 2*upper - x, x)

    return x


def constrain_boundary(w, Omega_r):

    # omega_M, omega_k, omega_lambda, H0, MB, alpha, beta, w

    w0 = w[:,0]
    w1 = w[:,1]
    w2 = w[:,2]
    w3 = w[:,3]
    w4 = w[:,4:] # DDE

    # omega_M

    Om_lower = 0.10 # 0.10
    Om_upper = 0.60 # 0.60
    w0 = reflect_bounds(w0, Om_lower, Om_upper)
    w[:,0] = w0

    # omega_k

    Ok_lower = -0.05 # -0.05
    Ok_upper = 0.05 # 0.05
    w1 = reflect_bounds(w1, Ok_lower, Ok_upper)
    w[:,1] = w1

    # omega_lambda

    Ol_lower = 0.30 # 0.30
    Ol_upper = 0.80 # 0.80 
    w[:,2] = 1 - w0 - Omega_r - w1

    # Hubble constant H0

    H0_lower = 60 # 60
    H0_upper = 80 # 80
    w3 = reflect_bounds(w3, H0_lower, H0_upper)
    w[:,3] = w3

    # w(z)

    w_lower = -1.5 # -1.5
    w_upper = -1/3 # -1/3   
    w4 = reflect_bounds(w4, w_lower, w_upper)
    w[:,4:] = w4

    return w




def return_top(fitness_val, comp_value, proposed_points, NP, run, i):

    p_W0 = proposed_points
    xgp_W0 = proposed_points[:NP].copy()
    pop_indices = list(np.arange(0,NP))

    # Step 4: Get corresponding RMSE values for reference
    #top_values = rmse_ex[top_indices] if len(top_indices) > 0 else []
    
    logging.info(f'run {run} gen {i} pop comp_value {comp_value} min {min(fitness_val)} replace {NP}')

    # Step 1: Ensure gen_fitness_values is 1D; flatten if necessary
    # if rmse_ex.ndim > 1:
    #     rmse_ex = rmse_ex.flatten()

    sorted_indices = np.argsort(fitness_val)

    # Step 3: Select the bottom n indices (lowest values)
    bottom_indices = sorted_indices[:NP]
    xgp_W0[pop_indices] = p_W0[bottom_indices].copy()
    return xgp_W0


def setup_initial_values():

    omega_M = (0.10,0.60)
    omega_k = (-0.02,0.02)
    omega_lambda = (0.30,0.80)
    H0 = (60,80)
    w = (-1.3, -0.7)

    args = omega_M, omega_k, omega_lambda, H0, w

    return args


def generate_initial_population(args, NP, w_length):

    omega_M, omega_k, omega_lambda, H0, w = args

    OM = np.random.uniform(low=omega_M[0], high=omega_M[1], size=(NP,1))
    Ok = np.random.uniform(low=omega_k[0], high=omega_k[1], size=(NP,1))
    Ol = np.random.uniform(low=omega_lambda[0], high=omega_lambda[1], size=(NP,1))
    H0_ = np.random.uniform(low=H0[0], high=H0[1], size=(NP,1))
    w_ = np.random.uniform(low=w[0], high=w[1], size=(NP,w_length))

    arr = np.concatenate((OM, Ok, Ol, H0_, w_), axis=1)

    return arr


def differential_evolution(DE_model, MCMC, z_tilde, mu_tilde, L, uncorr_bao, uncorr_bao_error, uncorr_bao_indices, 
                           cData, corr_aniso_bao, corr_bao_cov, aniso_bao_indices):
    
    NP = DE_model.NP
    G = DE_model.g
    F = DE_model.F
    CR = DE_model.CR
    mutation_type = DE_model.mutation_type
    return_method = DE_model.return_method    
    error_metric = DE_model.error_metric
    run_enh = DE_model.run_enh
    obs_data = DE_model.obs_data

    # parameters

    F_delta = DE_model.F_delta
    NPI = np.maximum(DE_model.NPI,DE_model.NP)
    init = DE_model.init
    lowerF = DE_model.lowerF
    upperF = DE_model.upperF
    track_len = DE_model.track_length
    refine_gen_start, refine_current_start, refine_mod_start, refine_random = DE_model.refine_param
    F_refine = DE_model.F_refine    
    mutation_refine = DE_model.mutation_refine

    CR_refine = DE_model.CR_refine
    lowerCR = DE_model.lowerCR
    upperCR = DE_model.upperCR
    CR_delta = DE_model.CR_delta
    experiment = DE_model.experiment
    penalty_ = DE_model.penalty_

    # each CID has a unique zHD with possibly repeated observations

    DE_model.set_w_length(len(z_tilde))
    y_train = mu_tilde
    X_train = z_tilde


    # add chronometer data

    chrono_H = cData['H(z)']
    chrono_z = cData['z']
    chrono_H_std = cData['sigmaH(z)']

    # add uncorr_bao

    uncorr_bao_z = uncorr_bao['z']
    uncorr_bao_H = uncorr_bao['Value']

    # add corr_aniso_bao

    corr_aniso_bao_z = corr_aniso_bao['zHD']
    corr_aniso_bao_H = corr_aniso_bao['value at z']   

    # fitness matrix

    matrix = [1,0,0,0,0] # SNe, curvature, chronometer, bao, cmb

    if 'curvature' in obs_data:
        matrix[1] = 1
    if 'chronometer' in obs_data:
        matrix[2] = 1
    if 'bao' in obs_data:
        matrix[3] = 1
    if 'cmb' in obs_data:
        matrix[4] = 1

    # change precision to float32

    y_train = y_train.astype(np.float32)
    y_train = np.array(y_train,dtype=np.float32)
    y_train = y_train.reshape(len(y_train),1)

    n_ = len(y_train)

    # enhancement
    
    run_svd, run_cluster, run_local = run_enh  
    
    # MCMC parameters

    run_mcmc = MCMC.run_mcmc
    burn_in = MCMC.burn_in
    error_dist = MCMC.error_dist
    error_std = MCMC.error_std
    run = DE_model.run
    multiple_chain = MCMC.multiple_chain
    
    NP_indices = list(np.arange(0,NP))
    initial_NP_indices = list(np.arange(0,NPI))
    df_list=[]
    accept_list = []

    # training data tracking for refinement

    gen_train_fitness_list = []
    gen_train_resid_list = []
    rmse_ex = np.array([0])
    
    # start DE exploration
    global acceptance_rate
    global a_rate

    skip = refine_mod_start-1
    cluster_r =[skip]
    local_r = [skip-1]
    svd_filter_r = [skip-2]
    svd_scalar_r = [skip-3]
    svd_log_r = [skip-4]
    svd_exp_r = [skip]

    #print(f'dimensionality is {d}')
    exit_criteria = False
    i=0
    #for i in np.arange(0,G):
    while not exit_criteria:

        # generate initial population for each weight matrix

        if i == 0:
            logging.info(f'run {run} gen {i} initial population start {DE_model.init[0]}')

            # initial values

            args = setup_initial_values()
            w_length = len(y_train)
            ix_W0 = generate_initial_population(args, NPI, w_length)

            # don't duplicate this in fitness function
            # Omega_r, rs recalculated each sample

            c_, Omega_r_, rs, theta_star, theta_star_sigma, z_star = DE_model.physical

            # derive omega_r from sampled H_0

            T_CMB = 2.7255
            N_eff = 3.046

            omega_gamma = 2.473e-5 * (T_CMB / 2.7255)**4
            omega_r = omega_gamma * (1 + 0.2271 * N_eff)

            # Recalculate for each population member

            ix_W0[:, 3] = reflect_bounds(ix_W0[:, 3], 60, 80)
            H0 = ix_W0[:,3]
            h = H0 / 100.0
            Omega_r = omega_r / h**2
            ix_W0 = constrain_boundary(ix_W0, Omega_r)

            ac_,d_=ix_W0.shape
            DE_model.set_dim(d_)

            # NPI fitness

            ierrors = []

            # development new fitness

            NP_ = NPI
            ierrors, ismooth = new_fitness(y_train, X_train, ix_W0, matrix, NP_, c_, omega_r, rs, theta_star, theta_star_sigma, z_star,
                                        omega_gamma, 
                                chrono_H, chrono_z, chrono_H_std, 
                                uncorr_bao_H, uncorr_bao_z, uncorr_bao_indices, uncorr_bao_error,     
                                corr_aniso_bao_z, corr_aniso_bao_H, aniso_bao_indices, corr_bao_cov, penalty_, L)
            
            ierrors = np.array(ierrors)
            comparison_value = np.max(ierrors)

            x_W0 = return_top(ierrors, comparison_value, ix_W0, NP, run, i)
            
            # manual population creation

            gen_best_x_W0 = x_W0[0,:].copy()
            min_value = 500
            mindex = 0
            chain_fitness = 0
            
        if i > 0:
            x_W0 = xgp_W0.copy()
            gen_best_x_W0 = gb_W0.copy()

            # initialize mcmc chain

            if i == burn_in and run_mcmc:
                n_chains = MCMC.chains
                W0 = MCMC.setup_mcmc_array(NP, G, d_)
                initial_chain = return_top(errors, comparison_value, x_W0, n_chains, run, i)

                # perturb this initial chain
                # by parameter omega_M, omega_k, omega_lambda, H0, w

                omega_M_low_ = -0.10
                omega_M_high_ = 0.10
                omega_M_p = np.random.uniform(low=omega_M_low_, high=omega_M_high_, size=(n_chains,1))

                omega_k_low_ = -0.01
                omega_k_high_ = 0.01
                omega_k_p = np.random.uniform(low=omega_k_low_, high=omega_k_high_, size=(n_chains,1))

                omega_L_low_ = -0.10
                omega_L_high_ = 0.10
                omega_L_p = np.random.uniform(low=omega_L_low_, high=omega_L_high_, size=(n_chains,1))

                H0_low_ = -4
                H0_high_ = 4
                H0_p = np.random.uniform(low=H0_low_, high=H0_high_, size=(n_chains,1))

                w_low_ = -0.20
                w_high_ = 0.20
                w_p = np.random.uniform(low=w_low_, high=w_high_, size=(n_chains, w_length))

                random_points = np.concatenate((omega_M_p, omega_k_p, omega_L_p, H0_p, w_p), axis=1)
                search_points = initial_chain + random_points

                search_points[:, 3] = reflect_bounds(search_points[:, 3], 60, 80)
                hi = search_points[:, 3] / 100.0
                Omega_ri = omega_r / hi**2
                search_points = constrain_boundary(search_points, Omega_ri)

                if multiple_chain:               
                    W0[:, 0, :, 0] = search_points
                else:
                    W0[0, :, 0] = search_points
                m_ = len(W0[0])

        if i < track_len:
            train_run_avg_residual_rmse = -1

        if train_run_avg_residual_rmse < 0:
            current = 0

        # mutation parameters

        F = DE_model.F
        CR = DE_model.CR
        mutation_type = DE_model.mutation_type
        lowerF = DE_model.lowerF
        upperF = DE_model.upperF
        F_delta = DE_model.F_delta
        error_metric = DE_model.error_metric

        # default CR

        CR_W0 = DE_model.return_F_CR(DE_model.CR_refine, lowerF, upperF, CR_delta, DE_model.CR, DE_model)

        # default F values for each weight matrix constant

        F_W0 = DE_model.return_F_CR(DE_model.F_refine, lowerF, upperF, F_delta, DE_model.F, DE_model)
        F2_W0 = DE_model.return_F_CR(DE_model.F_refine, lowerF, upperF, F_delta, DE_model.F, DE_model)
        F3_W0 = DE_model.return_F_CR(DE_model.F_refine, lowerF, upperF, F_delta, DE_model.F, DE_model)

        F_one, F_two, F_three = F_W0, F2_W0, F3_W0

        # default mutation type
        
        mutation_list = DE_model.return_mutation_list(NP)
        mutation_op = DE_model.return_mutation_type(DE_model.mutation_refine, mutation_list, DE_model.mutation_type)
        mutation_W0 = mutation_op

        # refinement steps

        if train_run_avg_residual_rmse >= 0 and i >= track_len-1:

            current = current + 1
            
            # randomly selection F, mutation, and crossover variation scheme under refinement
            
            if current > refine_current_start and i > refine_gen_start and refine_random:
                
                variation_list = ['gen_variable', 'index_variable', 'dim_variable', 'general', 'default'] 
                F_refine = random.choice(variation_list)
                variation_list = ['gen_variable', 'index_variable', 'dim_variable', 'general', 'default'] 
                CR_refine = random.choice(variation_list)
                mutation_refine = random.choice(variation_list)

            if current > refine_current_start and i > refine_gen_start and refine_random:

                F_W0 = DE_model.return_F_CR(F_refine, lowerF, upperF, F_delta, F, DE_model)
                F2_W0 = DE_model.return_F_CR(F_refine, lowerF, upperF, F_delta, F, DE_model)
                F3_W0 = DE_model.return_F_CR(F_refine, lowerF, upperF, F_delta, DE_model.F, DE_model)

                F_one, F_two, F_three = F_W0, F2_W0, F3_W0

            if current > refine_current_start and i > refine_gen_start and refine_random:
                CR_W0 = DE_model.return_F_CR(CR_refine, lowerF, upperF, CR_delta, DE_model.CR, DE_model,)

            if current > refine_current_start and i > refine_gen_start and refine_random:
                
                mutation_op = DE_model.return_mutation_type('variable', mutation_list, DE_model.mutation_type)             
                mutation_W0 = mutation_op

        # mutation

        if DE_model.model == 'CDM':
            x_W0 = x_W0[:,:4]
            gen_best_x_W0 = gen_best_x_W0[:4]
            F_one = F_one[:,:4]
            F_two = F_two[:,:4]
            F_three = F_three[:,:4]
            CR_W0 = CR_W0[:,:4]

        # selection and crossover  
        
        y_W0 = DE_model.mutation(NP, NP_indices, F_one, F_two, F_three, x_W0, MCMC, gen_best_x_W0, mutation_W0, 'W0')
        z_W0 = DE_model.crossover_broadcast(NP_indices, y_W0, x_W0, CR_W0, 'W0')

        if DE_model.model  == 'CDM':      
            w_length = len(y_train)
            cdm_w = np.ones(shape=(NP, w_length))*-1
            x_W0 = np.hstack((x_W0,cdm_w))
            z_W0 = np.hstack((z_W0,cdm_w))
        
        # selection
        
        x_points = x_W0.copy()
        z_points = z_W0.copy()

        # Apply to x_points and z_points

        x_points[:, 3] = reflect_bounds(x_points[:, 3], 60, 80)
        z_points[:, 3] = reflect_bounds(z_points[:, 3], 60, 80)

        hx = x_points[:, 3] / 100.0
        hz = z_points[:, 3] / 100.0

        Omega_rx = omega_r / hx**2
        Omega_rz = omega_r / hz**2

        x_points = constrain_boundary(x_points, Omega_rx)
        z_points = constrain_boundary(z_points, Omega_rz)

        if MCMC.run_mcmc and i < MCMC.burn_in:
            MCMC.set_top_chains(None, None)
        
        # selection

        NP_ = NP
        xerrors, xsmooth = new_fitness(y_train, X_train, x_points, matrix, NP_, c_, omega_r, rs, theta_star, theta_star_sigma, z_star,
                                omega_gamma,  
                                chrono_H, chrono_z, chrono_H_std, 
                                uncorr_bao_H, uncorr_bao_z, uncorr_bao_indices, uncorr_bao_error, 
                                corr_aniso_bao_z, corr_aniso_bao_H, aniso_bao_indices, corr_bao_cov, penalty_, L)
        zerrors, zsmooth = new_fitness(y_train, X_train, z_points, matrix, NP_, c_, omega_r, rs, theta_star, theta_star_sigma, z_star,
                                omega_gamma,  
                                chrono_H, chrono_z, chrono_H_std, 
                                uncorr_bao_H, uncorr_bao_z, uncorr_bao_indices, uncorr_bao_error, 
                                corr_aniso_bao_z, corr_aniso_bao_H, aniso_bao_indices, corr_bao_cov, penalty_, L)
        
        selected_points = x_points
        fit_array = zerrors + zsmooth < xerrors + xsmooth
        fit_array = fit_array.reshape(len(fit_array),1)
        selected_points = np.where(fit_array, z_points, selected_points)     
        i_accept = np.sum(zerrors < xerrors)

        xgp_W0 = selected_points
        accept_list.append(i_accept)
        NP_ = NP
        errors, popsmooth = new_fitness(y_train, X_train, selected_points, matrix, NP_, c_, omega_r, rs, theta_star, theta_star_sigma, z_star, 
                                      omega_gamma, 
                                chrono_H, chrono_z, chrono_H_std, 
                                uncorr_bao_H, uncorr_bao_z, uncorr_bao_indices, uncorr_bao_error,
                                corr_aniso_bao_z, corr_aniso_bao_H, aniso_bao_indices, corr_bao_cov, penalty_, L)
        
        # determine best generation point

        gen_fitness_values = np.array(errors+popsmooth)
        min_value = np.amin(gen_fitness_values)
        mindex = np.where(gen_fitness_values == min_value)
        mindex = mindex[0][0] # index integer

        # determine worst generation point

        max_value = np.amax(gen_fitness_values)
        maindex = np.where(gen_fitness_values == max_value )
        maindex = maindex[0][0]

        # define generation best
        
        gb_W0 = xgp_W0[mindex]

        ######

        run_mcmc = MCMC.run_mcmc
        burn_in = MCMC.burn_in

        # MCMC acceptance
        # single chain

        # if run_mcmc and not MCMC.multiple_chain and i > burn_in:
        #     mgen = i-burn_in

        #     # add to chain

        #     current_chain = W0[mgen-1,:,:].T
        #     NP__ = len(current_chain)

        #     delta = z_W0 - x_W0
        #     proposed = delta + current_chain
        #     proposed[:, 2] = 1.0 - proposed[:, 0] - Omega_r - proposed[:, 1]

        #     # chain fitness
        #     # current_chain.shape = (1,244)
        #     chain_chisq, chain_smooth = new_fitness(y_train, X_train, current_chain, matrix, NP__, c_, omega_r, rs, theta_star, theta_star_sigma, z_star, 
        #                         omega_gamma, 
        #                 chrono_H, chrono_z, chrono_H_std, 
        #                 uncorr_bao_H, uncorr_bao_z, uncorr_bao_indices, uncorr_bao_error,
        #                 corr_aniso_bao_z, corr_aniso_bao_H, aniso_bao_indices, corr_bao_cov, penalty_, L)

        #     # proposed fitness
        #     # proposed.shape = (16,244)
        #     proposed_chisq, prop_smooth = new_fitness(y_train, X_train, proposed, matrix, NP_, c_, omega_r, rs, theta_star, theta_star_sigma, z_star, 
        #                         omega_gamma, 
        #                 chrono_H, chrono_z, chrono_H_std, 
        #                 uncorr_bao_H, uncorr_bao_z, uncorr_bao_indices, uncorr_bao_error,
        #                 corr_aniso_bao_z, corr_aniso_bao_H, aniso_bao_indices, corr_bao_cov, penalty_, L)
            
        #     ridx = random.randint(0, NP-1)
        #     ratio = np.exp(-0.5 * (proposal_chisq[e] - chain_chisq[e]) - 0.5*(prop_smooth[e] - chain_smooth[e] )) ## NEED TO CONFIRM THIS!!!!!

        #     wtf = valid_cosmo(proposed[ridx])

        #     if not wtf:
        #         ratio = 0

        #     if ratio >= 1:
        #         MCMC.set_acceptance_rate(1)
        #         W0[mgen,:,:] = proposed[ridx].reshape(m_,1)
        #     else:
        #         alpha = np.random.uniform(low=0, high=1)
        #         if alpha <= ratio:
        #             MCMC.set_acceptance_rate(1)
        #             W0[mgen,:,:] = proposed[ridx].reshape(m_,1)

        #         if alpha > ratio:
        #             MCMC.set_acceptance_rate(0)
        #             W0[mgen,:,:] = W0[mgen-1]
        
        # # MCMC acceptance
        # # multiple chain

        if run_mcmc and MCMC.multiple_chain and i > burn_in:
            mgen = i - burn_in            

            if DE_model.model  == 'CDM': 
                current_chains = W0[:,mgen-1,:4,0] # drop last dim
            else:
                current_chains = W0[:,mgen-1,:,0] # drop last dim
            # current_chains.shape = (4,244,1)
            # needs to have (4,244) for mutation below. F_one has same shape too.

            mutation_type = 'best'
            chain_indices = list(np.arange(0,n_chains))
            chain_mutate = DE_model.mutation(n_chains, chain_indices, F_one[:n_chains], F_two[:n_chains], F_three[:n_chains], current_chains, MCMC, current_chains, mutation_type, 'W0')
            H0m = chain_mutate[:,3]
            hm = H0m / 100.0
            Omega_r = omega_r / hm**2
            chain_mutate[:, 2] = ( 1.0 - chain_mutate[:, 0] - Omega_r - chain_mutate[:, 1])

            # prevent crasssshing!!

            wtf = valid_cosmo(chain_mutate, Omega_r)
            #print(wtf)
            n_true = np.count_nonzero(wtf)  # 4
            has_false = np.any(~wtf)  # True
            all_true = np.all(wtf)  # False
            false_indices = np.where(~wtf)[0] # array([1])

            proposal_chisq = np.full((n_chains, ), np.nan, dtype=np.float32)
            prop_smooth = np.full((n_chains, ), np.nan, dtype=np.float32)

            if DE_model.model  == 'CDM':      
                w_length = len(y_train)
                cdm_w = np.ones(shape=(n_chains, w_length))*-1
                chain_mutate = np.hstack((chain_mutate,cdm_w))  
                current_chains = np.hstack((current_chains,cdm_w))  

            if n_true > 0:
                proposal_chisq[wtf], prop_smooth[wtf] = new_fitness(y_train, X_train, chain_mutate[wtf], matrix, n_true, c_, omega_r, rs, theta_star, theta_star_sigma, z_star, 
                        omega_gamma, chrono_H, chrono_z, chrono_H_std, 
                uncorr_bao_H, uncorr_bao_z, uncorr_bao_indices, uncorr_bao_error,
                corr_aniso_bao_z, corr_aniso_bao_H, aniso_bao_indices, corr_bao_cov, penalty_, L)
            
            chain_chisq, chain_smooth = new_fitness(y_train, X_train, current_chains, matrix, n_chains, c_, omega_r, rs, theta_star, theta_star_sigma, z_star, 
                                omega_gamma, 
                        chrono_H, chrono_z, chrono_H_std, 
                        uncorr_bao_H, uncorr_bao_z, uncorr_bao_indices, uncorr_bao_error,
                        corr_aniso_bao_z, corr_aniso_bao_H, aniso_bao_indices, corr_bao_cov, penalty_, L)
            
            # for now loop through chains

            # accept/reject decisions
            alpha = np.random.uniform(size=n_chains)

            for e in np.arange(0, n_chains): 
                if wtf[e]:
                    ratio = np.exp(-0.5 * (proposal_chisq[e] - chain_chisq[e]) - 0.5*(prop_smooth[e] - chain_smooth[e])) ## NEED TO CONFIRM THIS!!!!!
                else:
                    ratio = 0
                
                if ratio >= 1:
                    MCMC.set_acceptance_rate(1)
                    W0[e, mgen, :, 0] = chain_mutate[e]
                else:
                    if alpha[e] <= ratio:
                        MCMC.set_acceptance_rate(1)
                        W0[e, mgen, :, 0] = chain_mutate[e]

                    if alpha[e] > ratio:
                        MCMC.set_acceptance_rate(0)
                        W0[e, mgen, :, 0] = W0[e, mgen-1, :, 0]      


                            
        # training residual tracking

        gen_train_fitness_list, train_residual, gen_train_resid_list, train_run_avg_residual_rmse = \
            DE_model.return_running_avg_residual(i, min_value, gen_train_fitness_list, gen_train_resid_list, track_len)
        
        # refinement

        c_fit = 0
        l_fit = 0        
        svd_fit = 0
        s_scalar_value = 0
        s_log_value = 0

        s_exp_value = 0

        clustering_type = 'tbd'
        num_of_clusters = 'tbd'

        comparison_value = min_value
        #comparison_value = max_value

        # clustering

        if current > refine_current_start and i_accept > 0 and run_cluster and current % refine_mod_start in cluster_r:
            gen_points = xgp_W0
            if DE_model.model == 'CDM':
                gen_points = gen_points[:,:4]
            cluster_points, c_fit,clustering_type,num_of_clusters = DE_model.perform_clustering(NP, X_train, y_train, comparison_value, maindex, DE_model,
                        gen_points, i, gen_fitness_values, matrix, c_, omega_r, rs, theta_star, theta_star_sigma, z_star, omega_gamma, h,  
                        chrono_H, chrono_z, chrono_H_std, uncorr_bao_H, uncorr_bao_z, uncorr_bao_indices, uncorr_bao_error,     
                        corr_aniso_bao_z, corr_aniso_bao_H, aniso_bao_indices, corr_bao_cov, penalty_, L)
            xgp_W0 = cluster_points

            # if DE_model.model  == 'CDM':      
            #     w_length = len(data)
            #     cdm_w = np.ones(shape=(NP_,w_length))*-1
            #     xgp_W0 = np.hstack((xgp_W0,cdm_w))

        # local search

        if current > refine_current_start and i_accept > 0 and run_local and current % refine_mod_start in local_r:
            gen_points = xgp_W0         
            if DE_model.model == 'CDM':
                gen_points = gen_points[:,:4]   

            search_points, l_fit = DE_model.perform_search(NP, X_train, y_train, comparison_value, maindex, DE_model, current,
                        gen_points, i, gen_fitness_values, matrix, c_, omega_r, rs, theta_star, theta_star_sigma, z_star , omega_gamma, h,  
                        chrono_H, chrono_z, chrono_H_std, uncorr_bao_H, uncorr_bao_z, uncorr_bao_indices, uncorr_bao_error,     
                        corr_aniso_bao_z, corr_aniso_bao_H, aniso_bao_indices, corr_bao_cov, penalty_, L)
            xgp_W0 = search_points

            # if DE_model.model  == 'CDM':      
            #     w_length = len(data)
            #     cdm_w = np.ones(shape=(NP_,w_length))*-1
            #     xgp_W0 = np.hstack((xgp_W0,cdm_w))

        # svd_filter

        if current > refine_current_start and i_accept > 0 and run_svd and current % refine_mod_start in svd_filter_r:
            gen_points = xgp_W0
            if DE_model.model == 'CDM':
                gen_points = gen_points[:,:4]

            filter_points, svd_fit = DE_model.perform_svd_filter(NP, X_train, y_train, comparison_value, maindex, DE_model,
                        gen_points, i, gen_fitness_values, matrix, c_, omega_r, rs, theta_star, theta_star_sigma, z_star, omega_gamma, h,  
                        chrono_H, chrono_z, chrono_H_std, uncorr_bao_H, uncorr_bao_z, uncorr_bao_indices, uncorr_bao_error,     
                        corr_aniso_bao_z, corr_aniso_bao_H, aniso_bao_indices, corr_bao_cov, penalty_, L)
            xgp_W0 = filter_points

            # if DE_model.model  == 'CDM':      
            #     w_length = len(data)
            #     cdm_w = np.ones(shape=(NP_,w_length))*-1
            #     xgp_W0 = np.hstack((xgp_W0,cdm_w))

        # svd_scalar

        if current > refine_current_start and i_accept > 0 and run_svd and current % refine_mod_start in svd_scalar_r and False:
            gen_points = xgp_W0            
            scalar_points, s_scalar_value = DE_model.perform_svd_scalar(NP, X_train, y_train, comparison_value, maindex, DE_model,
                        gen_points, i, scalar, gen_fitness_values, matrix, c_, Omega_r, rs, error_metric, 
                        chrono_H, chrono_z, chrono_H_std, uncorr_bao_H, uncorr_bao_z, uncorr_bao_indices, uncorr_bao_error,     
                        corr_aniso_bao_z, corr_aniso_bao_H, aniso_bao_indices, corr_bao_cov)
            xgp_W0 = scalar_points

        # svd_log

        if current > refine_current_start and i_accept > 0 and run_svd and current % refine_mod_start in svd_log_r and False:
            gen_points = xgp_W0            
            log_points, s_log_value = DE_model.perform_svd_log(NP, X_train, y_train, comparison_value, maindex, DE_model,
                        gen_points, i, scalar, gen_fitness_values, matrix, c_, Omega_r, rs, error_metric, 
                        chrono_H, chrono_z, chrono_H_std, uncorr_bao_H, uncorr_bao_z, uncorr_bao_indices, uncorr_bao_error,     
                        corr_aniso_bao_z, corr_aniso_bao_H, aniso_bao_indices, corr_bao_cov)
            xgp_W0 = log_points
        
        # clustering search

        if current > refine_current_start and i_accept > 0 and run_cluster and current % refine_mod_start in cluster_r and False:
            gen_points = xgp_W0
            cluster_points, c_fit, clustering_type,num_of_clusters = DE_model.perform_clustering_search(NP, X_train, y_train, comparison_value, maindex, DE_model,
                        gen_points, i, scalar, gen_fitness_values, matrix, c_, Omega_r, rs, error_metric, 
                        chrono_H, chrono_z, chrono_H_std, uncorr_bao_H, uncorr_bao_z, uncorr_bao_indices, uncorr_bao_error,     
                        corr_aniso_bao_z, corr_aniso_bao_H, aniso_bao_indices, corr_bao_cov)            
            xgp_W0 = cluster_points

        ####
        
        if i < MCMC.burn_in:
            MCMC.set_acceptance_rate(0)
        
        # efficiency test

        if MCMC.run_mcmc:
            MCMC.set_top_chains(gen_fitness_values, MCMC.chains)
        
        # collect parameters and data
        
        df = pd.DataFrame({'Run':[DE_model.run], 'model':[DE_model.model], 'obs_data':[str(DE_model.obs_data)], 'experiment':[experiment], 
                        'Generation':[i], 'F':[F], 'CR':[CR], 'G':[G], 'NP':[NP], 'NPI':[NPI],'mutation_type':[mutation_type],
                        'lowerF':[lowerF], 'upperF':[upperF], 'F_delta':[F_delta], 'init':[str(init)], 
                        'refine_param':[str(DE_model.refine_param)], 'F_refine':[F_refine], 'mutation_refine':[str(DE_model.mutation_refine)], 
                        'lowerCR':[lowerCR], 'upperCR':[upperCR], 'CR_refine':[CR_refine], 'CR_delta':[CR_delta],
                        'residual':[train_residual], 'run_avg_residual':[train_run_avg_residual_rmse], 'track_len':[track_len],
                        'return_method':[return_method], 'mutation_type_':[mutation_W0], 
                        'error_metric':[error_metric], 'run_enh':[str(run_enh)], 'current':[current], 'i_accept':[i_accept], 
                        'run_mcmc':[str(MCMC.run_mcmc_arg)], 'burn_in':[burn_in], 'error_dist':[error_dist], 'error_std':[error_std], 
                        'Acceptance':[ MCMC.acceptance_rate], 'pred_post_sample':[str(MCMC.pred_post_sample)], 
                        # 'F_W0':[F_W0[0]], # 'F2_W0':[F2_W0], 
                        'TrainRMSE':[min_value], 
                        'clustering_score':[c_fit], 'local_score':[l_fit], 
                        'svd_value':[svd_fit], 's_scalar_value':[s_scalar_value], 's_log_value':[s_log_value], 
                        'clustering_type':[clustering_type],  'clustering_center':[num_of_clusters], 
                        'seed':[DE_model.seed], 'Exit':[str(False)],
                        'O_m':[xgp_W0[mindex,0]], 'O_k':[xgp_W0[mindex,1]], 'O_L':[xgp_W0[mindex,2]], 'H0':[xgp_W0[mindex,3]], 'w':[xgp_W0[mindex,4]],
                        'c':[DE_model.c], 'Omega_r':[DE_model.Omega_r], 'rs':[DE_model.rs], 'theta_star':[DE_model.theta_star], 
                        'theta_star_sigma':[DE_model.theta_star_sigma], 'z_star':[DE_model.z_star], 
                        #'muC':[muC_fitness], 'curvature':[curvature_fitness*matrix[1]], 'chronometer':[chrono_fitness*matrix[2]], 'UncorrBAO':[bao_fitness*matrix[3]],
                        # 'CorrBAO':[corr_bao_fitness], 'CMB':[cmb_fitness], 'lambda':[DE_model.penalty_], 
                         
                    })       

        logging.info(f'run {run} gen {i} index {mindex} {error_metric} {min_value} train resid {train_residual} current {current}')
        #[omega_M, omega_k, omega_lambda, w, H0]
        #logging.info(f'run {run} gen {i} chisq {min_value} omegaM {gb_W0[0]} omegak {gb_W0[1]} omegaL {gb_W0[2]} w {gb_W0[3]} H0 {gb_W0[4]}')
        
        if return_method in ['standard',]:
            exit_criteria = i == G-1
        
        if not exit_criteria:
            df_list.append(df)

        if exit_criteria:
            logging.info(f'run {run} gen {i} exit criteria')
            df['Exit'] = str(True)
            df_list.append(df)
            break
        i=i+1

    if run_mcmc:
        mcmc_chain = W0
        
    if not run_mcmc:    
        mcmc_chain = None

    optimum_point = xgp_W0[mindex]
    gen_points = xgp_W0

    dfs = pd.concat(df_list, sort = False)
    dfs['AcceptanceRate'] = np.sum(dfs.Acceptance)/(G-burn_in)

    blah = pd.DataFrame(dfs, columns = ['current'])
    blah = blah[blah['current'] > 0].copy()
    dfs['StagnationPerc'] = len(blah)/G

    boo = pd.DataFrame(dfs, columns = ['current'])
    boo['test'] = boo['current'].shift(-1)
    boo.loc[(boo['current'] > 0) & (boo['test'] == 0), 'StagnationLen'] = True
    boo = boo[boo['StagnationLen'] == True].copy()
    stagnation_mean = np.mean(boo.current)
    dfs['MeanStagLen'] = stagnation_mean

    if MCMC.run_mcmc:
        #mciidx = np.argpartition(gen_fitness_values, MCMC.chains-1)[:MCMC.chains]
        MCMC.set_top_chains(gen_fitness_values, MCMC.chains)

    if run_mcmc and print_master:
        #muC, I_vector, E = muC_credible(W0, DE_model, Omega_r, y_train, X_train, data, obs_data, run, c_)
        w_credible(W0, DE_model, X_train, MCMC, optimum_point, obs_data, run)
        #chronometer_credible(W0, DE_model, Omega_r, y_train, X_train, NP_, obs_data, run, c_, chrono_H, chrono_z, chrono_H_std)
        #curvature_credible(W0, DE_model, Omega_r, y_train, X_train, data, obs_data, run, c_, I_vector, E)
        #fitness_curves(dfs, obs_data, run)
        boo=False

        #sys.exit()

    return optimum_point, gen_points, dfs, mcmc_chain, X_train, y_train, chrono_H, chrono_z, chrono_H_std

def muC_credible(W0, DE_model, Omega_r, y_train, X_train, data, obs_data, run, c_):

    logging.info('starting muC credible plot')
    omega_M, omega_k, omega_lambda, H0, w = W0[1:,0,:], W0[1:,1,:], W0[1:,2,:], W0[1:,3,:], W0[1:,4:,:]
    w = DE_model.clean_chain(w)
    if w.ndim == 3:
        w = np.squeeze(w, axis=-1)

    m = len(w)
    NP_ = m
    pop=None
    muC, I_vector, E = supernova(y_train, NP_, pop, Omega_r, c_, X_train, omega_M, omega_k, omega_lambda, H0, w)

    # existing

    # chain = DE_model.clean_chain(chain)
    # m = len(X_train)
    boo = pd.DataFrame()
    boo['index'] = np.arange(0,len(X_train))
    boo['pred_mean'] = np.mean(muC, axis=1)
    boo['z'] = X_train
    boo['MU_SH0ES'] = data['MU_SH0ES']
    boo['lower'] = np.percentile(muC, 5, axis=1)
    boo['upper'] = np.percentile(muC, 95, axis=1)

    dataset = pd.DataFrame(boo, columns = ['index', 'pred_mean', 'MU_SH0ES', 'lower', 'upper', 'z'])
    fig, ax = plt.subplots(figsize=(18,6)) # 18,6

    ax.plot(dataset['z'], dataset['pred_mean'], label='Mean', linewidth=1, color='black')
    ax.plot(dataset['z'], dataset['MU_SH0ES'], label='MU_SH0ES', linewidth=1, color='red')
    ax.set_aspect('auto') 

    afont = 15
    plt.fill_between(dataset['z'], dataset['lower'], dataset['upper'], alpha=0.5, label='5% and 95% CI', color='cornflowerblue')
    plt.legend()
    plt.margins(x=0)
    plt.tight_layout()
    plt.xlabel('z', fontsize=afont)
    plt.ylabel('muC', fontsize=afont)

    dir_path = '/home/wesley/repos/'
    kfc = ('CI muC', obs_data, 'Run', str(run))
    output_name = ' '.join(kfc)
    output_loc = os.path.join(dir_path + os.sep, output_name + '.png')
    logging.info(f'Saving to {output_loc}')
    plt.savefig(output_loc, dpi=300)
    plt.close()
    #plt.clf()
    return muC, I_vector, E


def w_credible(W0, DE_model, X_train, MCMC, optimum_point, obs_data, run):
    logging.info('starting w(z) credible plot')

    if MCMC.multiple_chain: 
        chain = W0[:, 1:, 4:, 0]
        chain = chain.reshape(-1, chain.shape[2])
    else:
        chain = W0[1:,4:,:]

    chain = DE_model.clean_chain(chain)
    m = len(X_train)
    boo = pd.DataFrame()
    boo['index'] = np.arange(0,m)
    boo['pred_mean'] = np.mean(chain, axis=0)
    boo['z'] = X_train
    #boo['smooth'] = smoothed_temp_anom
    boo['lower'] = np.percentile(chain, 5, axis=0)
    boo['upper'] = np.percentile(chain, 95, axis=0)

    dataset = pd.DataFrame(boo, columns = [ 'pred_mean', 'lower', 'upper', 'z'])
    dde = dataset.copy()
    # try subplot DDE w(z)

    nrows = 4
    inc = 61
    fig, ax = plt.subplots(nrows, 1, figsize=(18, 14), constrained_layout=True) # 18 14
    ax = ax.flatten()
    #fig.subplots_adjust(left=0.05, right=0.95, bottom=0.10)
    start = 0
    for i in np.arange(0,nrows):
        end = (i+1)*inc
        dde = dataset[start:end].copy()
        ax[i].plot(dde['z'], dde['pred_mean'], label='mean', linewidth=1, color='black')
        #ax[i].plot(dde['z'], dde['smooth'], label='smoothed optimum', linewidth=1, color='red')
        ax[i].set_aspect('auto') 
        ax[i].fill_between(dde['z'], dde['lower'], dde['upper'], alpha=0.5, label='5% and 95% CI', color='cornflowerblue')
        plt.margins(x=0)
        ax[i].set_xlabel('z', labelpad=10)
        #ax[i].set_ylabel('w(z)')
        # ax[i].set_title('test',
        #                 fontdict=dict(family='monospace'))
        ax[i].tick_params(axis='both', which='major', labelsize=12)
        start = (i+1)*inc
    ax[i].legend(fontsize=10)
    
    dir_path = '/home/wesley/repos/'
    kfc = ('CI w(z)', obs_data, 'Run', str(run))
    output_name = ' '.join(kfc)
    output_loc = os.path.join(dir_path + os.sep, output_name + '.png')
    logging.info(f'Saving to {output_loc}')
    plt.savefig(output_loc, dpi=300)
    plt.close()
    plt.clf()

    # save this data

    #del dataset[]
    kfc = (obs_data, 'CIw', 'Run', str(run))
    output_name = ' '.join(kfc)
    dir_path = '/home/wesley/repos/dde-output'
    output_loc = os.path.join(dir_path + os.sep, output_name + '.csv')
    #logging.info(f'saving to {output_loc}')
    #pd.DataFrame(dataset).to_csv(output_loc)


def curvature_credible(W0, DE_model, Omega_r, y_train, X_train, data, obs_data, run, c_, I_vector, E):

    logging.info('starting curvature credible plot')
    omega_M, omega_k, omega_lambda, H0, w = W0[1:,0,:], W0[1:,1,:], W0[1:,2,:], W0[1:,3,:], W0[1:,4:,:]
    w = DE_model.clean_chain(w)
    if w.ndim == 3:
        w = np.squeeze(w, axis=-1)
    
    m = len(w)
    NP_ = m
    H0 = H0.reshape(len(H0),)

    curvature_, DM, DH = curvature(c_, H0, E, omega_k, I_vector, NP_)
    omega_k_ = omega_k.reshape(len(omega_k),1)
    omega_k_f = np.full(fill_value=omega_k_.T,shape=(len(curvature_),NP_))

    y_train = np.full(fill_value=y_train,shape=(len(y_train),NP_))
    X_train = np.array(X_train)
    X_train = X_train.reshape(len(X_train),1)
    zp = np.full(fill_value=X_train,shape=(len(X_train),NP_))

    #omega_M, omega_k, omega_lambda, H0 = omega_M[:m], omega_k[:m], omega_lambda[:m], H0[:m]

    # existing

    residual = curvature_ - omega_k_f

    boo = pd.DataFrame()
    boo['index'] = np.arange(0,len(X_train))
    boo['residual_mean'] = np.mean(residual, axis=1)
    boo['z'] = X_train
    #boo['CCR'] = omega_k_f[:,0]
    boo['lower'] = np.percentile(residual, 5, axis=1)
    boo['upper'] = np.percentile(residual, 95, axis=1)

    dataset = pd.DataFrame(boo, columns = ['index', 'residual_mean', 'lower', 'upper', 'z'])
    fig, ax = plt.subplots(figsize=(18,6)) # 18,6

    ax.plot(dataset['z'], dataset['residual_mean'], label='Residual Mean', linewidth=1, color='red')
    ax.set_aspect('auto') 

    afont = 15
    plt.fill_between(dataset['z'], dataset['lower'], dataset['upper'], alpha=0.5, label='5% and 95% CI', color='cornflowerblue')
    plt.legend()
    plt.margins(x=0)
    plt.tight_layout()
    plt.xlabel('z', fontsize=afont)
    plt.ylabel('Residual', fontsize=afont)
    #plt.show()

    dir_path = '/home/wesley/repos/'
    kfc = ('CI CCR', obs_data, 'Run', str(run))
    output_name = ' '.join(kfc)
    output_loc = os.path.join(dir_path + os.sep, output_name + '.png')
    logging.info(f'Saving to {output_loc}')
    plt.savefig(output_loc, dpi=300)
    plt.close()
    #plt.clf()



def chronometer_credible(W0, DE_model, Omega_r, y_train, X_train, NP_, obs_data, run, c_, chrono_H, chrono_z, chrono_H_std):

    logging.info('starting chronometer credible plot')
    omega_M, omega_k, omega_lambda, H0, w = W0[1:,0,:], W0[1:,1,:], W0[1:,2,:], W0[1:,3,:], W0[1:,4:,:]
    w = DE_model.clean_chain(w)
    if w.ndim == 3:
        w = np.squeeze(w, axis=-1)

    m = len(w)
    NP_ = m
    Hz, chrono_H_std = chronometer(omega_M, omega_k, omega_lambda, H0, Omega_r, NP_, w.T, X_train, chrono_H, chrono_z, chrono_H_std)       
    

    y_train = np.full(fill_value=y_train,shape=(len(y_train),NP_))
    X_train = np.array(X_train)
    X_train = X_train.reshape(len(X_train),1)
    zp = np.full(fill_value=X_train,shape=(len(X_train),NP_))

    omega_M, omega_k, omega_lambda, H0 = omega_M[:m], omega_k[:m], omega_lambda[:m], H0[:m]

    w = w.reshape(m,len(X_train))
    w=w.T

    # chrono_H = np.array(chrono_H)
    chrono_z = np.array(chrono_z)
    chrono_z = chrono_z.reshape(len(chrono_z),1)
    zp = np.full(fill_value=chrono_z,shape=(len(chrono_z),NP_))

    # existing

    boo = pd.DataFrame()
    boo['index'] = np.arange(0,len(chrono_H))
    boo['pred_mean'] = np.mean(Hz, axis=1)
    boo['z'] = zp[:,0]
    boo['CC'] = chrono_H
    boo['lower'] = np.percentile(Hz, 5, axis=1)
    boo['upper'] = np.percentile(Hz, 95, axis=1)

    dataset = pd.DataFrame(boo, columns = ['index', 'pred_mean', 'CC', 'lower', 'upper', 'z'])
    fig, ax = plt.subplots(figsize=(18,6)) # 18,6

    ax.plot(dataset['z'], dataset['pred_mean'], label='Mean', linewidth=1, color='black')
    ax.plot(dataset['z'], dataset['CC'], label='CC', linewidth=1, color='red')
    ax.set_aspect('auto') 

    afont = 15
    plt.fill_between(dataset['z'], dataset['lower'], dataset['upper'], alpha=0.5, label='5% and 95% CI', color='cornflowerblue')
    plt.legend()
    plt.margins(x=0)
    plt.tight_layout()
    plt.xlabel('z', fontsize=afont)
    plt.ylabel('H(z)', fontsize=afont)

    dir_path = '/home/wesley/repos/'
    kfc = ('CI CC', obs_data, 'Run', str(run))
    output_name = ' '.join(kfc)
    output_loc = os.path.join(dir_path + os.sep, output_name + '.png')
    logging.info(f'Saving to {output_loc}')
    plt.savefig(output_loc, dpi=300)
    plt.close()
    #plt.clf()



def fitness_curves(dfs, obs_data, run):

    fit_list = ['muC', 'chronometer', 'curvature', 'UncorrBAO', 'CorrBAO']
    fit_list_title = [r'$\mu_C$', 'chronometer', 'curvature', 'UncorrBAO', 'CorrBAO' ]
    
    #durta = dfs[burn_in:].copy()
    durta = dfs.copy()
    fig, ax = plt.subplots(len(fit_list), 1, figsize=(16, 16), constrained_layout=True) # 18 14
    fig.set_constrained_layout_pads(hspace=0.08)  # increase vertical spacing
    ax = ax.flatten()
    #fig.subplots_adjust(left=0.05, right=0.95, bottom=0.10)
    for i in np.arange(0,len(fit_list)):
        ax[i].plot(durta['Generation'], durta[fit_list[i]], label=fit_list[i], linewidth=1, color='black')
        ax[i].set_aspect('auto') 
        #ax[i].set_xlabel('gen', labelpad=20, fontsize=14)
        #ax[i].set_ylabel('fitness', fontsize=14)
        ax[i].set_title(fit_list_title[i], fontdict=dict(family='monospace'), pad=10)
        ax[i].tick_params(axis='both', which='major', labelsize=12)
        #ax[i].legend()
    dir_path = '/home/wesley/repos/'
    kfc = ('Fitness Curve', obs_data, 'Run', str(run))
    output_name = ' '.join(kfc)
    output_loc = os.path.join(dir_path + os.sep, output_name + '.png')
    logging.info(f'Saving to {output_loc}')
    plt.savefig(output_loc, dpi=300)
    plt.close()
    plt.clf()