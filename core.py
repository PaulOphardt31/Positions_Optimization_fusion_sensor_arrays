import numpy as np
import scipy.special as sp

def CSN_1ch_seis(x, y, z, e_measure, e_TM, kp, ks, p):

    # Detector positions relative to test mass at origin
    r = np.vstack((x, y, z)).T  # shape (N, 3)
    dist = np.linalg.norm(r, axis=1)  # shape (N,)
    dist_safe = dist.copy()
    dist_safe[dist_safe == 0] = 1.0  # avoid division by zero

    r_hat = r / dist_safe[:, None]  # shape (N, 3)

    N = len(x)
    e1 = np.array(e_TM).reshape(3,)        # shape (3,)
    e2 = np.array(e_measure).reshape(N, 3)         # shape (N, 3)

    e1_dot_e2 = e2 @ e1
    e1_dot_r  = r_hat @ e1              # shape (N,)
    e2_dot_r  = np.sum(e2 * r_hat, axis=1)  # shape (N,)

    # Bessel functions
    j0p = sp.spherical_jn(0, dist * kp)
    j2p = sp.spherical_jn(2, dist * kp)
    j0s = sp.spherical_jn(0, dist * ks)
    j2s = sp.spherical_jn(2, dist * ks)

    # Compute FP and FS terms
    fp = (j0p + j2p) * e1_dot_e2 - 3.0 * j2p * e1_dot_r * e2_dot_r
    fs = (j0s - 0.5 * j2s) * e1_dot_e2 + 1.5 * j2s * e1_dot_r * e2_dot_r

    # Final expression
    Csn = 2/3 * p * fp - 1/3 * (1 - p) * fs
    Csn *= 1/3

    return Csn

def CSS_1ch_seis(x, y, z, e_measure, SNR, kp, ks, p):

    r = np.stack((x, y, z), axis=1)  # shape (N, 3)
    rij = r[:, None, :] - r[None, :, :]  # shape (N, N, 3)
    dist = np.linalg.norm(rij, axis=2)   # shape (N, N)
    dist_safe = dist.copy()
    dist_safe[dist_safe == 0] = 1.0  # avoid div-by-zero
    r_hat = rij / dist_safe[:, :, None]  # shape (N, N, 3)

    N = len(x)
    e1 = np.array(e_measure).reshape(N, 3)  # shape (N, 3)
    e2 = e1.copy()

    e1_dot_e2 = np.einsum('ik,jk->ij', e1, e2)            # (N, N)
    e1_dot_r  = np.einsum('ik,ijk->ij', e1, r_hat)        # (N, N)
    e2_dot_r  = np.einsum('jk,ijk->ij', e2, r_hat)        # (N, N)

    j0p = sp.spherical_jn(0, kp * dist)
    j2p = sp.spherical_jn(2, kp * dist)
    P1 = j0p + j2p
    P2 = -3.0 * j2p
    CSS_p = P1 * e1_dot_e2 + P2 * e1_dot_r * e2_dot_r
    CSS_p *= 1/3

    j0s = sp.spherical_jn(0, ks * dist)
    j2s = sp.spherical_jn(2, ks * dist)
    S1 = j0s - 0.5 * j2s
    S2 = 1.5 * j2s
    CSS_s = S1 * e1_dot_e2 + S2 * e1_dot_r * e2_dot_r
    CSS_s *= 1/3

    CSS_total = p * CSS_p + (1 - p) * CSS_s
    CSS_total[np.diag_indices(N)] *= (1.0 + 1.0 / (SNR**2))

    return CSS_total

def CNN(p, SNR):
    Cnn = 1 / 9 * (3 * p + 1) *1/3
    return Cnn

#def CSS_3ch_seis(kp, ks, N, x, y, z, SNR, p, e_Seism):
#def CSN_3ch_seis(kp, ks, N, x, y, z, SNR, p, e_Seism, e_TestMass, d_TM):

def CSS_1ch_strain(x, y, z, e_measure, SNR, kp, ks, p):
    r = np.stack((x, y, z), axis=1)  # shape (N, 3)
    rij = r[:, None, :] - r[None, :, :]  # shape (N, N, 3)
    dist = np.linalg.norm(rij, axis=2)   # shape (N, N)
    dist_safe = dist.copy()
    dist_safe[dist_safe == 0] = 1.0  # avoid div-by-zero
    r_hat = rij / dist_safe[:, :, None]  # shape (N, N, 3)

    N = len(x)
    e1 = np.array(e_measure).reshape(N, 3)  # shape (N, 3)
    e2 = e1.copy()

    e1_dot_e2 = np.einsum('ik,jk->ij', e1, e2)            # (N, N)
    e1_dot_r  = np.einsum('ik,ijk->ij', e1, r_hat)        # (N, N)
    e2_dot_r  = np.einsum('jk,ijk->ij', e2, r_hat)        # (N, N)

    j0p = sp.spherical_jn(0, kp * dist)
    j2p = sp.spherical_jn(2, kp * dist)
    j4p = sp.spherical_jn(4, kp * dist)
    P1 = 1/21 * (7 * j0p + 10 * j2p + 3 * j4p)
    P2 = -5/7 * (j2p + j4p)
    P3 = 5 * j4p
    CSS_p = P1 * ( 1 + 2 * e1_dot_e2**2)
    CSS_p += P2 * (e1_dot_r**2 + e2_dot_r**2 + 4 * e1_dot_r * e2_dot_r * e1_dot_e2)
    CSS_p += P3 * e1_dot_r**2 * e2_dot_r**2
    CSS_p *= 1/5

    j0s = sp.spherical_jn(0, ks * dist)
    j2s = sp.spherical_jn(2, ks * dist)
    j4s = sp.spherical_jn(4, ks * dist)
    S1 = 1/630 * (14 * j0s + 5 * j2s - 9 * j4s)
    S2 = 1/84 * (-j2s + 6 * j4s)
    S3 = -0.5 * j4s
    CSS_s = S1 * ( 1 + 2 * e1_dot_e2**2)
    CSS_s += S2 * (e1_dot_r**2 + e2_dot_r**2 + 4 * e1_dot_r * e2_dot_r * e1_dot_e2)
    CSS_s += S3 * e1_dot_r**2 * e2_dot_r**2
    #CSS_s *= 15

    CSS_total = p * CSS_p + (1 - p) * CSS_s
    #np.fill_diagonal(CSS_total, (p * 1/5 + (1-p) * 1/15) * (1.0 + 1.0 / (SNR ** 2)))
    CSS_total[np.diag_indices(N)] *= (1.0 + 1.0 / (SNR**2))
    CSS_total = 0.5 * (CSS_total + CSS_total.T)
    return CSS_total


def CSN_1ch_strain(x, y, z, e_measure, e_TM, kp, ks, p):

    # Detector positions relative to test mass at origin
    r = np.vstack((x, y, z)).T  # shape (N, 3)
    dist = np.linalg.norm(r, axis=1)  # shape (N,)
    dist_safe = dist.copy()
    dist_safe[dist_safe == 0] = 1.0  # avoid division by zero

    r_hat = r / dist_safe[:, None]  # shape (N, 3)

    N = len(x)
    e1 = np.array(e_TM).reshape(3,)        # shape (3,)
    e2 = np.array(e_measure).reshape(N, 3)         # shape (N, 3)

    e1_dot_e2 = e2 @ e1
    e1_dot_r  = r_hat @ e1              # shape (N,)
    e2_dot_r  = np.sum(e2 * r_hat, axis=1)  # shape (N,)

    # Bessel functions
    j1p = sp.spherical_jn(1, dist * kp)
    j3p = sp.spherical_jn(3, dist * kp)
    P1 = j1p + j3p
    P2 = -5 * j3p
    CSN_p = P1 * (e1_dot_r + 2 * e2_dot_r * e1_dot_e2) + P2 * e2_dot_r**2 * e1_dot_r
    CSN_p *= 1/5 #* np.sqrt(5)   #/5 due to convention harms

    j1s = (sp.spherical_jn(1, dist * ks))
    j3s = (sp.spherical_jn(3, dist * ks))
    S1 = 1/30 * (2 * j1s - 3 * j3s)
    S2 = 0.5 * j3s
    CSN_s = S1 * (e1_dot_r + 2 * e2_dot_r * e1_dot_e2) + S2 * e2_dot_r**2 * e1_dot_r
    #CSN_s *= np.sqrt(15) #norm due to WF cofficient

    # Final expression
    CSN_total = 2/3 * p * CSN_p - 1/3 * (1 - p) * CSN_s
    return CSN_total

def CSS_1ch_seis_strain(x_seis, y_seis, z_seis, x_strain, y_strain, z_strain, e_seis, e_strain, SNR, kp, ks, p):
    r_seis = np.stack((x_seis, y_seis, z_seis), axis=1)
    r_strain = np.stack((x_strain, y_strain, z_strain), axis=1)
    rij = r_seis[:, None, :] - r_strain[None, :, :]
    dist = np.linalg.norm(rij, axis=2)
    dist_safe = np.where(dist == 0, 1.0, dist)
    r_hat = rij / dist_safe[:, :, None]

    e1 = np.array(e_seis).reshape(len(x_seis), 3)
    e2 = np.array(e_strain).reshape(len(x_strain), 3)

    e1_dot_e2 = np.einsum('ik,jk->ij', e1, e2)
    e1_dot_r  = np.einsum('ik,ijk->ij', e1, r_hat)
    e2_dot_r  = np.einsum('jk,ijk->ij', e2, r_hat)

    j1p = sp.spherical_jn(1, dist * kp)
    j3p = sp.spherical_jn(3, dist * kp)
    P1 = j1p + j3p
    P2 = -5 * j3p
    CSS_p = P1 * (e1_dot_r + 2 * e2_dot_r * e1_dot_e2) + P2 * e2_dot_r**2 * e1_dot_r
    CSS_p *= 1/5

    j1s = sp.spherical_jn(1, dist * ks)
    j3s = sp.spherical_jn(3, dist * ks)
    S1 = 1/30 * (2 * j1s - 3 * j3s)
    S2 = 0.5 * j3s
    CSS_s = S1 * (e1_dot_r + 2 * e2_dot_r * e1_dot_e2) + S2 * e2_dot_r**2 * e1_dot_r

    CSS_total = p * CSS_p + (1 - p) * CSS_s
    return CSS_total

#def CSN_1ch_surface(kp, ks, N, x, y, z, SNR, p, e_Seism, e_TestMass, d_TM):
#def CSS_1ch_surface(kp, ks, N, x, y, z, SNR, p, e_Seism):

#------------------------------ other helpers --------------------------------------

def residual(flat_positions, N_seis, N_strain, SNR, kp, ks, p, e_TM):
    x = flat_positions[0::3]
    y = flat_positions[1::3]
    z = flat_positions[2::3]

    x_seis, x_strain = x[:N_seis], x[N_seis:]
    y_seis, y_strain = y[:N_seis], y[N_seis:]
    z_seis, z_strain = z[:N_seis], z[N_seis:]

    e_sens = np.array([1.0, 0.0, 0.0])  # strain sensor orientation

    e_seis = np.array([e_sens] * N_seis)
    e_strain = np.array([e_sens] * N_strain)


    # Correlation matrices
    C_SN_seis = CSN_1ch_seis(x_seis, y_seis, z_seis, e_seis, e_TM, kp, ks, p)
    C_SN_strain = CSN_1ch_strain(x_strain, y_strain, z_strain, e_strain, e_TM, kp, ks, p)

    C_SS_seis = CSS_1ch_seis(x_seis, y_seis, z_seis, e_seis, SNR, kp, ks, p)
    C_SS_strain = CSS_1ch_strain(x_strain, y_strain, z_strain, e_strain, SNR, kp, ks, p)

    C_SS_mix = CSS_1ch_seis_strain(
        x_seis, y_seis, z_seis,
        x_strain, y_strain, z_strain,
        e_seis, e_strain,
        SNR, kp, ks, p
    )

    C_SS_mix_scaled = -1 * C_SS_mix

    # Assemble full CSS matrix
    C_SS = np.block([
        [C_SS_seis, C_SS_mix_scaled],
        [C_SS_mix_scaled.T, C_SS_strain]
    ])

    # Assemble full CSN vector
    C_SN = np.concatenate([C_SN_seis, C_SN_strain])
    print(C_SN)

    # Noise-only contribution
    C_NN_val = CNN(p, SNR)

    try:
        w_solve = np.linalg.solve(C_SS, C_SN)
        R = 1.0 - np.dot(w_solve, C_SN) / C_NN_val
        return R
    except np.linalg.LinAlgError:
        return 1.0

######################################################


# --- Hard-coded TM axes (unit) and distances (m) ---
_e_TM1 = np.array([1.0, 0.0, 0.0], dtype=float)
_e_TM2 = np.array([0.5, np.sqrt(3)/2, 0.0], dtype=float)
_e_TM1 /= np.linalg.norm(_e_TM1)
_e_TM2 /= np.linalg.norm(_e_TM2)

_d_TM_inx  =  64.12
_d_TM_iny  =  64.12
_d_TM_endx = 536.35
_d_TM_endy = 536.35

_tm_pos_in1  = _d_TM_inx  * _e_TM1  # ITM-x
_tm_pos_end1 = _d_TM_endx * _e_TM1  # ETM-x
_tm_pos_in2  = _d_TM_iny  * _e_TM2  # ITM-y
_tm_pos_end2 = _d_TM_endy * _e_TM2  # ETM-y

def _broadcast_measure_dirs(e_measure, N):
    """Accepts (3,) or (N,3); returns (N,3) with unit rows."""
    e = np.asarray(e_measure, float)
    if e.ndim == 1:
        e = np.broadcast_to(e.reshape(1, 3), (N, 3)).copy()
    # normalize rows (avoid div-by-zero)
    n = np.linalg.norm(e, axis=1, keepdims=True)
    n[n == 0.0] = 1.0
    return e / n

def _csn_1ch_seis_single_tm(x, y, z, e_measure, e_TM, kp, ks, p, tm_pos):
    """
    Strain-only CSN vector for one TM at tm_pos with axis e_TM (length N).
    Uses your 1-ch strain formula + mixing.
    """
    x = np.asarray(x, float); y = np.asarray(y, float); z = np.asarray(z, float)
    r  = np.stack((x, y, z), axis=1) - np.asarray(tm_pos, float)[None, :]
    dist = np.linalg.norm(r, axis=1)
    dist_safe = dist.copy(); dist_safe[dist_safe == 0.0] = 1.0
    r_hat = r / dist_safe[:, None]

    N = x.size
    e2 = _broadcast_measure_dirs(e_measure, N)    # (N,3)
    e1 = np.asarray(e_TM, float).reshape(3,)
    e1 /= (np.linalg.norm(e1) + 1e-16)

    e1_dot_e2 = e2 @ e1            # (N,)
    e1_dot_r  = r_hat @ e1         # (N,)
    e2_dot_r  = np.sum(e2 * r_hat, axis=1)

    # P-wave
    j0p = sp.spherical_jn(0, dist * kp)
    j2p = sp.spherical_jn(2, dist * kp)

    j0s = sp.spherical_jn(0, dist * ks)
    j2s = sp.spherical_jn(2, dist * ks)
    fp = (j0p + j2p) * e1_dot_e2 - 3.0 * j2p * e1_dot_r * e2_dot_r
    fs = (j0s - 0.5 * j2s) * e1_dot_e2 + 1.5 * j2s * e1_dot_r * e2_dot_r
    # Mix to get final CSN vector for this TM
    CSN_total = (2.0/3.0) * p * fp - (1.0/3.0) * (1.0 - p) * fs
    return 1/3 * CSN_total  # shape (N,)

def _csn_1ch_strain_single_tm(x, y, z, e_measure, e_TM, kp, ks, p, tm_pos):
    """
    Strain-only CSN vector for one TM at tm_pos with axis e_TM (length N).
    Uses your 1-ch strain formula + mixing.
    """
    x = np.asarray(x, float); y = np.asarray(y, float); z = np.asarray(z, float)
    r  = np.stack((x, y, z), axis=1) - np.asarray(tm_pos, float)[None, :]
    dist = np.linalg.norm(r, axis=1)
    dist_safe = dist.copy(); dist_safe[dist_safe == 0.0] = 1.0
    r_hat = r / dist_safe[:, None]

    N = x.size
    e2 = _broadcast_measure_dirs(e_measure, N)    # (N,3)
    e1 = np.asarray(e_TM, float).reshape(3,)
    e1 /= (np.linalg.norm(e1) + 1e-16)

    e1_dot_e2 = e2 @ e1            # (N,)
    e1_dot_r  = r_hat @ e1         # (N,)
    e2_dot_r  = np.sum(e2 * r_hat, axis=1)

    # P-wave
    j1p = sp.spherical_jn(1, dist * kp)
    j3p = sp.spherical_jn(3, dist * kp)
    P1  = j1p + j3p
    P2  = -5.0 * j3p
    CSN_p = P1 * (e1_dot_r + 2.0 * e2_dot_r * e1_dot_e2) + P2 * (e2_dot_r**2) * e1_dot_r
    CSN_p *= 1.0/5.0

    # S-wave
    j1s = sp.spherical_jn(1, dist * ks)
    j3s = sp.spherical_jn(3, dist * ks)
    S1  = (1.0/30.0) * (2.0 * j1s - 3.0 * j3s)
    S2  = 0.5 * j3s
    CSN_s = S1 * (e1_dot_r + 2.0 * e2_dot_r * e1_dot_e2) + S2 * (e2_dot_r**2) * e1_dot_r

    # Mix to get final CSN vector for this TM
    CSN_total = (2.0/3.0) * p * CSN_p - (1.0/3.0) * (1.0 - p) * CSN_s
    return CSN_total  # shape (N,)

def CSN_IN2_1ch(x, y, z, N_seis, e_measure, kp, ks, p):
    """
    Differential inner TMs: return CSN(TM_in2) - CSN(TM_in1), length N.
    TM axes/positions are hard-coded above.
    """
    x_seis, x_strain = x[:N_seis], x[N_seis:]
    y_seis, y_strain = y[:N_seis], y[N_seis:]
    z_seis, z_strain = z[:N_seis], z[N_seis:]

    csn1_seis = _csn_1ch_seis_single_tm(x_seis, y_seis, z_seis, e_measure, _e_TM1, kp, ks, p, _tm_pos_in1)
    csn2_seis = _csn_1ch_seis_single_tm(x_seis, y_seis, z_seis, e_measure, _e_TM2, kp, ks, p, _tm_pos_in2)

    csn1_strain = _csn_1ch_strain_single_tm(x_strain, y_strain, z_strain, e_measure, _e_TM1, kp, ks, p, _tm_pos_in1)
    csn2_strain = _csn_1ch_strain_single_tm(x_strain, y_strain, z_strain, e_measure, _e_TM2, kp, ks, p, _tm_pos_in2)

    csn2 = np.concatenate([csn2_seis, csn2_strain])
    csn1 = np.concatenate([csn1_seis, csn1_strain])
    return csn2 - csn1

def CSN_END1_1ch(x, y, z, N_seis, e_measure, kp, ks, p):
    """Single TM at x-arm end (ETM-x), length N."""
    x_seis, x_strain = x[:N_seis], x[N_seis:]
    y_seis, y_strain = y[:N_seis], y[N_seis:]
    z_seis, z_strain = z[:N_seis], z[N_seis:]

    csn_seis = _csn_1ch_seis_single_tm(x_seis, y_seis, z_seis, e_measure, _e_TM1, kp, ks, p, _tm_pos_end1)
    csn_strain = _csn_1ch_strain_single_tm(x_strain, y_strain, z_strain, e_measure, _e_TM1, kp, ks, p, _tm_pos_end1)
    csn = np.concatenate([csn_seis, csn_strain])
    return csn

def CSN_END2_1ch(x, y, z, N_seis, e_measure, kp, ks, p):
    """Single TM at y-arm end (ETM-y), length N."""
    x_seis, x_strain = x[:N_seis], x[N_seis:]
    y_seis, y_strain = y[:N_seis], y[N_seis:]
    z_seis, z_strain = z[:N_seis], z[N_seis:]

    csn_seis = _csn_1ch_seis_single_tm(x_seis, y_seis, z_seis, e_measure, _e_TM2, kp, ks, p, _tm_pos_end2)
    c_sn_strain = _csn_1ch_strain_single_tm(x_strain, y_strain, z_strain, e_measure, _e_TM2, kp, ks, p, _tm_pos_end2)
    c_sn = np.concatenate([csn_seis, c_sn_strain])
    return c_sn

def residual_ET(flat_positions, N_seis, N_strain, SNR, kp, ks, p, e_TM):
    # unpack positions
    x = flat_positions[0::3]
    y = flat_positions[1::3]
    z = flat_positions[2::3]

    x_seis, x_strain = x[:N_seis], x[N_seis:]
    y_seis, y_strain = y[:N_seis], y[N_seis:]
    z_seis, z_strain = z[:N_seis], z[N_seis:]

    # measurement directions (1-ch everywhere; broadcast as needed)
    e_sens = np.array([1.0, 0.0, 0.0], dtype=float)
    e_seis   = np.broadcast_to(e_sens,   (N_seis,  3)) if N_seis   else np.empty((0,3))
    e_strain = np.broadcast_to(e_sens,   (N_strain,3)) if N_strain else np.empty((0,3))

    # ==== C_SS blocks ====
    C_SS_seis = CSS_1ch_seis(x_seis, y_seis, z_seis, e_seis, SNR, kp, ks, p)                 # (N_seis, N_seis)
    C_SS_strn = CSS_1ch_strain(x_strain, y_strain, z_strain, e_strain, SNR, kp, ks, p)       # (N_strain, N_strain)
    C_SS_mix  = CSS_1ch_seis_strain(x_seis, y_seis, z_seis,
                                    x_strain, y_strain, z_strain,
                                    e_seis, e_strain,
                                    SNR, kp, ks, p)                                          # (N_seis, N_strain)
    C_SS_mix_scaled = -1.0 * C_SS_mix

    # assemble C_SS in [seis ; strain] order
    if N_strain == 0:
        C_SS = C_SS_seis
    elif N_seis == 0:
        C_SS = C_SS_strn
    else:
        top = np.concatenate([C_SS_seis,        C_SS_mix_scaled       ], axis=1)
        bot = np.concatenate([C_SS_mix_scaled.T, C_SS_strn            ], axis=1)
        C_SS = np.concatenate([top, bot], axis=0)

    # ==== C_SN blocks (build to the SAME order/size as C_SS) ====
    # Strain-only CSN helpers return length equal to the number of input positions.
    # Build a "seis part" and a "strain part", then concat [seis ; strain] for each target.

    # IN (inner TMs difference)
    C_SN_IN = CSN_IN2_1ch(x, y, z, N_seis, e_sens, kp, ks, p)     # (N_strain,)

    # END1 (x-arm end TM)
    C_SN_END1   = CSN_END1_1ch(x,   y,   z, N_seis,   e_sens, kp, ks, p)

    # END2 (y-arm end TM)
    C_SN_END2   = CSN_END2_1ch(x,   y,   z, N_seis,   e_sens, kp, ks, p)


    C_SN = [C_SN_IN, C_SN_END1, C_SN_END2]

    # C_NN scalars (keep your numbers)
    C_NN = [np.float64(0.05925925925925924), 0.05925925925925926, 0.05925925925925926]

    if False:
        # print("C_SS shape:", C_SS)
        print("C_SN_IN shapes:", C_SN_IN)
        print("C_SN_END1 shapes:", C_SN_END1)
        print("C_SN_END2 shapes:", C_SN_END2)
        print("C_NN values:", C_NN)

    # sanity checks (optional; uncomment if debugging)
    # print(C_SS.shape, C_SN[0].shape, C_NN[0].shape)
    # assert C_SS.shape[0] == C_SS.shape[1]
    # for v in C_SN:
    #     assert v.shape[0] == C_SS.shape[0]

    # ==== residuals ====
    residuals = []
    for C_SN_i, C_NN_i in zip(C_SN, C_NN):
        try:
            w_solve = np.linalg.solve(C_SS, C_SN_i)
        except np.linalg.LinAlgError:
            # fallback if singular/ill-conditioned
            w_solve = np.linalg.pinv(C_SS, rcond=1e-12) @ C_SN_i
        R = 1.0 - (C_SN_i @ w_solve) / C_NN_i
        residuals.append(np.real_if_close(R))
    return float(max(residuals))


######################################################################
import numpy as np

def residual_3ch(
    flat_positions,
    N_seis,
    N_strain,
    SNR,
    kp, ks, p,
    e_TM,
    e_sens,
    seis_dirs=None,
):
    # ---- unpack positions (physical sites) ----
    flat_positions = np.asarray(flat_positions, dtype=float).ravel()
    assert flat_positions.size == 3*(N_seis + N_strain), \
        "flat_positions length must be 3*(N_seis+N_strain)."

    x = flat_positions[0::3]
    y = flat_positions[1::3]
    z = flat_positions[2::3]

    x_seis, x_strain = x[:N_seis],  x[N_seis:]
    y_seis, y_strain = y[:N_seis],  y[N_seis:]
    z_seis, z_strain = z[:N_seis],  z[N_seis:]

    # ---- directions ----
    if seis_dirs is None:
        seis_dirs = np.eye(3, dtype=float)   # x, y, z
    else:
        seis_dirs = np.asarray(seis_dirs, dtype=float)
        if seis_dirs.shape != (3, 3):
            raise ValueError("seis_dirs must have shape (3,3) with unit rows.")

    # normalize rows (defensive)
    seis_dirs = seis_dirs / np.linalg.norm(seis_dirs, axis=1, keepdims=True)
    e_sens = np.asarray(e_sens, dtype=float)
    e_sens = e_sens / (np.linalg.norm(e_sens) + 1e-16)
    e_TM   = np.asarray(e_TM,   dtype=float)
    e_TM   = e_TM   / (np.linalg.norm(e_TM)   + 1e-16)

    # ---- expand seismometer sites into 3 channels each ----
    # repeat positions 3 times (x,y,z channels)
    x_seis_ch = np.repeat(x_seis, 3)
    y_seis_ch = np.repeat(y_seis, 3)
    z_seis_ch = np.repeat(z_seis, 3)

    # orientations per channel: tile the 3 basis rows for each site
    e_seis_ch = np.tile(seis_dirs, (N_seis, 1))               # shape (3*N_seis, 3)

    # ---- strainmeter channels remain 1-axis each ----
    e_strain = np.tile(e_sens, (N_strain, 1))                 # shape (N_strain, 3)

    # ---- correlation pieces ----
    # Seismometer (3ch) CSN/CSS
    C_SN_seis = CSN_1ch_seis(x_seis_ch, y_seis_ch, z_seis_ch, e_seis_ch, e_TM, kp, ks, p)
    C_SS_seis = CSS_1ch_seis(x_seis_ch, y_seis_ch, z_seis_ch, e_seis_ch, SNR, kp, ks, p)

    # Strain (1ch) CSN/CSS
    C_SN_strain = CSN_1ch_strain(x_strain, y_strain, z_strain, e_strain, e_TM, kp, ks, p)
    C_SS_strain = CSS_1ch_strain(x_strain, y_strain, z_strain, e_strain, SNR, kp, ks, p)

    # Mixed block between seismo (3ch per site) and strain (1ch per site)
    C_SS_mix = CSS_1ch_seis_strain(
        x_seis_ch, y_seis_ch, z_seis_ch,
        x_strain,  y_strain,  z_strain,
        e_seis_ch, e_strain,
        SNR, kp, ks, p
    )

    # Your convention: negative sign for cross-block
    C_SS_mix_scaled = -1.0 * C_SS_mix

    # ---- assemble full system ----
    C_SS = np.block([
        [C_SS_seis,          C_SS_mix_scaled],
        [C_SS_mix_scaled.T,  C_SS_strain    ]
    ])

    C_SN = np.concatenate([C_SN_seis, C_SN_strain])

    # noise-only scalar
    C_NN_val = CNN(p, SNR)

    # ---- solve for R ----
    try:
        w = np.linalg.solve(C_SS, C_SN)
        R = 1.0 - float(np.dot(w, C_SN)) / float(C_NN_val)
        return R
    except np.linalg.LinAlgError:
        # Optional: add tiny ridge regularization before giving up
        # eps = 1e-12
        # try:
        #     w = np.linalg.solve(C_SS + eps*np.eye(C_SS.shape[0]), C_SN)
        #     R = 1.0 - float(np.dot(w, C_SN)) / float(C_NN_val)
        #     return R
        # except np.linalg.LinAlgError:
        return 1.0


def residual_max_over_TMs(flat_positions,N_seis,N_strain,SNR,kp,ks,p,x_TMs,e_TMs,e_sens):

    TM_positions = np.asarray(x_TMs, dtype=float)
    TM_orientations = np.asarray(e_TMs, dtype=float)

    e_sens = np.array([1.0, 0.0, 0.0])

    M = TM_positions.shape[0]
    residuals = np.empty(M, dtype=float)

    # Pre-split a view for speed
    x = flat_positions[0::3].copy()
    y = flat_positions[1::3].copy()
    z = flat_positions[2::3].copy()

    for i in range(M):
        tx, ty, tz = TM_positions[i]
        e_TM_i = TM_orientations[i]

        # Shift sensors into the i-th TM's local frame (TM at origin)
        shifted = flat_positions.copy()
        shifted[0::3] = x - tx
        shifted[1::3] = y - ty
        shifted[2::3] = z - tz

        # Call your existing single-TM residual
        residuals[i] = residual_3ch(
            shifted, N_seis, N_strain, SNR, kp, ks, p, e_TM_i, e_sens
        )
    #print(residuals)
    return float(np.max(residuals))

def residual_all_over_TMs(flat_positions,N_seis,N_strain,SNR,kp,ks,p,x_TMs,e_TMs, e_sens):

    TM_positions = np.asarray(x_TMs, dtype=float)
    TM_orientations = np.asarray(e_TMs, dtype=float)

    e_sens = np.array([1.0, 0.0, 0.0])

    M = TM_positions.shape[0]
    residuals = np.empty(M, dtype=float)

    # Pre-split a view for speed
    x = flat_positions[0::3].copy()
    y = flat_positions[1::3].copy()
    z = flat_positions[2::3].copy()

    for i in range(M):
        tx, ty, tz = TM_positions[i]
        e_TM_i = TM_orientations[i]

        # Shift sensors into the i-th TM's local frame (TM at origin)
        shifted = flat_positions.copy()
        shifted[0::3] = x - tx
        shifted[1::3] = y - ty
        shifted[2::3] = z - tz

        # Call your existing single-TM residual
        residuals[i] = residual_3ch(
            shifted, N_seis, N_strain, SNR, kp, ks, p, e_TM_i, e_sens
        )

    return residuals


def residual_simple(flat_positions, N_seis, N_strain, SNR, kp, ks, p, e_TM):
    x = flat_positions[0::3]
    y = flat_positions[1::3]
    z = flat_positions[2::3]

    x_seis, x_strain = x[:N_seis], x[N_seis:]
    y_seis, y_strain = y[:N_seis], y[N_seis:]
    z_seis, z_strain = z[:N_seis], z[N_seis:]

    e_seis = np.array([e_TM] * N_seis)

    # Correlation matrices
    C_SN = CSN_1ch_seis(x_seis, y_seis, z_seis, e_seis, e_TM, kp, ks, p)

    C_SS = CSS_1ch_seis(x_seis, y_seis, z_seis, e_seis, SNR, kp, ks, p)

    # Noise-only contribution
    C_NN_val = CNN(p, SNR)

    try:
        w_solve = np.linalg.solve(C_SS, C_SN)
        R = 1.0 - np.dot(w_solve, C_SN) / C_NN_val
        return R
    except np.linalg.LinAlgError:
        return 1.0

def min_radius_constraint(x, N, r_min):
    # x is flattened [x1,y1,z1, x2,y2,z2, ...]
    pts = x.reshape(N, 3)
    # return >= 0 when feasible
    return np.sum(pts**2, axis=1) - r_min**2