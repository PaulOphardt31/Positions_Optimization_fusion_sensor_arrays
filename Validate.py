import numpy as np

import scipy.special as sp
from scripts.helperfunctions_correlations.core import CSN_1ch_seis, CSS_1ch_seis, CNN

#----------Optimal Network Francesca Test----------------------------
positions = [
    (-0.014, 0.0, -0.224),
    (-0.014, 0.0,  0.224),
    (-0.014, -0.224, 0.0),
    (-0.014,  0.224, 0.0),
    ( 0.059, 0.0,  0.0),
    ( 0.250, 0.0,  0.0)
]

x, y, z = zip(*positions)
x, y, z = np.array(x), np.array(y), np.array(z)

N = len(x)
e_measure = np.tile([1.0, 0.0, 0.0], (N, 1))  # all pointing in x-direction
e_TM = np.array([1.0, 0.0, 0.0])

kp = 2 * np.pi / 1.0
ks = 2 * np.pi / 0.67
SNR = 15
p = 1/3  # pure P-wave

C_SN = CSN_1ch_seis(x, y, z, e_measure, e_TM, kp, ks, p)
C_SS = CSS_1ch_seis( x, y, z, e_measure, SNR, kp, ks, p)
C_NN = CNN(p,SNR)

w_opt = np.linalg.solve(C_SS, C_SN)
residual = 1.0 - (C_SN @ w_opt) / C_NN

# Print
print("C_SN =", np.round(C_SN, 4))
print("C_SS =\n", np.round(C_SS, 4))
print("w_opt =", np.round(w_opt, 4))
print("C_NN =", C_NN)
print("Residual =", residual)
print("Noise Residual =", np.sqrt(residual))

origin = np.array([0.0, 0.0, 0.0])
dist = np.linalg.norm(origin - positions[0])
r_12 = (positions[0] - origin) / dist

e1_dot_e2 = np.dot(e_measure[0], e_measure[0])
e1_dot_r = np.dot(r_12, e_measure[0])
e2_dot_r = np.dot(r_12, e_measure[0])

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

print("Check CSN_1ch_seis for one pair of seismometers")
print("CSS_p =", CSS_p)
print("CSS_s =", CSS_s)
print("CSS_total =",2/3 * p * CSS_p - 1/3 * (1 - p) * CSS_s)

dist = np.linalg.norm(np.array(positions[1]) - np.array(positions[0]))
r_12 = (np.array(positions[1]) - np.array(positions[0])) / dist

e1_dot_e2 = np.dot(e_measure[0], e_measure[0])
e1_dot_r = np.dot(r_12, e_measure[0])
e2_dot_r = np.dot(r_12, e_measure[0])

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

print("Check CSS_1ch_seis for one pair of seismometers")
print("CSS_p =", CSS_p)
print("CSS_s =", CSS_s)
print("CSS_total =", p * CSS_p + (1 - p) * CSS_s)

#######################################################
from scripts.helperfunctions_correlations.core import CSN_1ch_strain, CSS_1ch_strain, CSS_1ch_seis_strain

lambda_p = 1 #500

flat_positions = [ -3.2351581676031368e-09, -0.2730511178129412, -0.0764481900315848, 3.8579222158816125e-08,
       0.27305110530328525, 0.07644816467819553, 2.5678242868539145e-08, 0.07644816402961746,
      -0.2730511117567094, -1.1441894939602599e-08,  -0.07644819005579531,  0.27305110125801524,
       -0.10347379023636141, 2.8381299798787328e-08, -2.6488827019272724e-08, 0.10347381639179433,
       -1.5754177471073006e-08, -7.552489247945126e-09 ]

# flat_positions = [ 21.326750838594233, -1.6088449180184454e-05, -1.9523850973257595e-05,
# -330.11980131653604, -5.460488892834133e-05, -1.3461343009169013e-05,
# 272.80069190841664, 1.8415182446914485e-05, -1.9312551593848343e-05,
# -134.25608581488459, -5.838005859543638e-05, -7.5220918205332055e-06,
# 188.19870765698568, 9.83229866093404e-06, -2.5802999438856634e-05,
# -295.8102598146616, -2.2475388713760345e-05, -6.472999132256518e-06]

N = 6#len(x)
N_seis = 4
N_strain = N - N_seis
e_measure = np.tile([1.0, 0.0, 0.0], (N, 1))  # all pointing in x-direction
e_TM = np.array([1.0, 0.0, 0.0])

kp = 2 * np.pi / lambda_p
ks = 2 * np.pi / (lambda_p * 0.67)
SNR = 15
p = 1/3  # pure P-wave

x = flat_positions[0::3]
y = flat_positions[1::3]
z = flat_positions[2::3]

x_seis, x_strain = x[:N_seis], x[N_seis:]
y_seis, y_strain = y[:N_seis], y[N_seis:]
z_seis, z_strain = z[:N_seis], z[N_seis:]

from scripts.helperfunctions_correlations.core import residual

residual = residual(flat_positions, N_seis, N_strain, SNR, kp, ks, p, e_TM)

dists_seis = np.linalg.norm(np.array([x_seis, y_seis, z_seis]).T - np.array([0,0,0]), axis=1)
dists_strain = np.linalg.norm(np.array([x_strain, y_strain, z_strain]).T - np.array([0,0,0]), axis=1)

print("\n")
print("########## Mixed Seismometer + Strainmeter ##########")
print("dist_seis =", dists_seis)
print("dist_strain =", dists_strain)

#dist1 = 0.05450924125229856
#dist2 = np.sqrt(dists_seis[0]**2 - dist1**2)
#dist3 = dists_strain[1]
#dist4 = dists_seis[2]

#x_seis, y_seis, z_seis = np.array([dist1, dist1, dist1, dist1, dist4]), np.array([0,0,dist2, -dist2, 0]), np.array([dist2,-dist2,0,0, 0])
#x_strain, y_strain, z_strain = np.array([-dist3]), np.array([0]), np.array([0])

# dist1 = 0.35169379514112736
# dist2 = 0.32633558150090697
# dist3 = -0.45459212645074
# dist4 = np.sqrt(dist1**2 - dists_seis[0]**2)
# dist5 = np.sqrt(dist3**2 - dists_seis[1]**2)

#x_seis, y_seis, z_seis = [], [], []
#x_strain, y_strain, z_strain = np.array([dist1, dist1, dist1, dist2, dist3, dist3]), np.array([0, dist4/np.sqrt(2), -dist4/np.sqrt(2), 0, 0, 0]), np.array([dist4,-dist4/np.sqrt(2), -dist4/np.sqrt(2), 0, dist5, -dist5])

dist1 = 0.28355112
dist2 = 0.10347379
x_seis, y_seis, z_seis = [0, 0, 0, 0], [dist1, -dist1, 0, 0], [0,0,dist1,-dist1]
x_strain, y_strain, z_strain = np.array([dist2, -dist2]), np.array([0, 0]), np.array([0,0])


x = np.concatenate([np.asarray(x_seis, float), np.asarray(x_strain, float)])
y = np.concatenate([np.asarray(y_seis, float), np.asarray(y_strain, float)])
z = np.concatenate([np.asarray(z_seis, float), np.asarray(z_strain, float)])

# sanity
N = len(x)
assert len(y) == N and len(z) == N, "x,y,z lengths must match"

#interleave: [x1,y1,z1, x2,y2,z2, ...]
flat = np.empty(3 * N, dtype=float)
flat[0::3] = x
flat[1::3] = y
flat[2::3] = z
#flat = flat_positions
print("flat =", flat)

e_seis = np.array([e_TM] * N_seis)
e_strain = np.array([e_TM] * N_strain)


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

# Noise-only contribution
C_NN_val = CNN(p, SNR)

w_solve = np.linalg.solve(C_SS, C_SN)
R = 1.0 - np.dot(w_solve, C_SN) / C_NN_val

# Print
print("\n")
print("C_SN =", np.round(C_SN, 4))
print("C_SS =\n", np.round(C_SS, 4))
print("w_opt =", np.round(w_solve, 4))
print("C_NN =", C_NN)
print("Residual =", R)
print("Noise Residual =", np.sqrt(R))

dist = np.linalg.norm(np.array([x[4], y[4], z[4]]) - np.array([x[5], y[5], z[5]]))
r_12 = (np.array([x[4], y[4], z[4]]) - np.array([x[5], y[5], z[5]])) / dist

e1_dot_e2 = np.dot(e_measure[0], e_measure[0])
e1_dot_r = np.dot(r_12, e_measure[0])
e2_dot_r = np.dot(r_12, e_measure[0])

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

print("\n")
print("Check CSS_1ch_seis for one pair of strainmeters")
print("CSS_p =", CSS_p)
print("CSS_s =", CSS_s)
print("CSS_total =",p * CSS_p + (1 - p) * CSS_s)

dist = np.linalg.norm(np.array([x[4], y[4], z[4]]) - np.array([0,0,0]))
r_12 = (np.array([x[4], y[4], z[4]]) - np.array([0,0,0])) / dist

e1_dot_e2 = np.dot(e_measure[0], e_measure[0])
e1_dot_r = np.dot(r_12, e_measure[0])
e2_dot_r = np.dot(r_12, e_measure[0])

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

print("\n")
print("Check CSN_1ch_seis for one of strainmeters")
print("dist =", dist)
print("CSN_p =", CSN_p)
print("CSN_s =", CSN_s)
print("CSN_total =", 2/3 * p * CSN_p - 1/3 * (1 - p) * CSN_s)

dist = np.linalg.norm(np.array([x[4], y[4], z[4]]) - np.array([x[0], y[0], z[0]]))
r_12 = (np.array([x[4], y[4], z[4]]) - np.array([x[0], y[0], z[0]])) / dist

e1_dot_e2 = np.dot(e_measure[0], e_measure[0])
e1_dot_r = np.dot(r_12, e_measure[0])
e2_dot_r = np.dot(r_12, e_measure[0])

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

print("\n")
print("Check CSN_1ch_seis for one pair of strainmeters-seismometer")
print("CSN_p =", CSN_p)
print("CSN_s =", CSN_s)
print("CSN_total =", p * CSN_p + (1 - p) * CSN_s)

dist = np.linalg.norm(np.array([x[0], y[0], z[0]]) - np.array([0,0,0]))
r_12 = (np.array([x[0], y[0], z[0]]) - np.array([0,0,0])) / dist

e1_dot_e2 = np.dot(e_measure[0], e_measure[0])
e1_dot_r = np.dot(r_12, e_measure[0])
e2_dot_r = np.dot(r_12, e_measure[0])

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

print("\n")
print("Check CSN_1ch_seis for one of seismometers")
print("dist =", dist)
print("CSN_p =", CSS_p)
print("CSN_s =", CSS_s)
print("CSN_total =",2/3 * p * CSS_p - 1/3 * (1 - p) * CSS_s)

dist = np.linalg.norm(np.array([x[3], y[3], z[3]]) - np.array([x[2], y[2], z[2]]))
r_12 = (np.array([x[3], y[3], z[3]]) - np.array([x[2], y[2], z[2]])) / dist

e1_dot_e2 = np.dot(e_measure[0], e_measure[0])
e1_dot_r = np.dot(r_12, e_measure[0])
e2_dot_r = np.dot(r_12, e_measure[0])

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

print("\n")
print("Check CSS_1ch_seis for one pair of seismometers")
print("CSS_p =", CSS_p)
print("CSS_s =", CSS_s)
print("CSS_total =", p * CSS_p + (1 - p) * CSS_s)

import matplotlib.pyplot as plt

plt.plot(flat[0::3], flat[1::3], 'o', label='Seismometers')
plt.xlabel('x [λ]')
plt.ylabel('y [λ]')
plt.legend()
plt.show()

plt.plot(flat[0::3], flat[2::3], 'o', label='Seismometers')
plt.xlabel('x [λ]')
plt.ylabel('z [λ]')
plt.legend()
plt.show()

plt.plot(flat[1::3], flat[2::3], 'o', label='Seismometers')
plt.xlabel('y [λ]')
plt.ylabel('z [λ]')
plt.legend()
plt.show()

