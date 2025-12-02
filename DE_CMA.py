import numpy as np
import json
from scipy.optimize import differential_evolution, NonlinearConstraint
from functools import partial
import time

from scripts.helperfunctions_correlations.core import (
    residual, min_radius_constraint
)

# -------------------------------------- Parameters --------------------------------------------------------------------
N_seis = 10
N_strain = 20 - N_seis
N = N_seis + N_strain
SNR = 15
lambda_p = 500.0 # could also be scaled to 600
lambda_s = 0.67 * lambda_p
kp = 2 * np.pi / lambda_p
ks = 2 * np.pi / lambda_s
p = 1/3
e_TM = [1.0, 0.0, 0.0]
n_trials = 10

args = (N_seis, N_strain, SNR, kp, ks, p, e_TM)

r_min = 10.0  # boundary DE

fac = 0.4  # area factor (scales bounds)
fac2 = 0.8
x_bounds = (-lambda_p * fac, lambda_p * fac)
#y_bounds = (-lambda_p * fac, fac * lambda_p)
#z_bounds = (-lambda_p * fac, fac * lambda_p)
y_bounds = (-20.0, 20.0)
z_bounds = (-20.0, 20.0)

switch_after_hypp = 100
patience_hypp = 25
popsize_hypp = 10

# -------------------------------Run Optimization --------------------------------------------------------------
# --- per-type bounds ---
y_bounds_seis = (-lambda_p * fac, lambda_p * fac)
z_bounds_seis = (-lambda_p * fac, lambda_p * fac)

x_bounds_strain = (-lambda_p * fac2, lambda_p * fac2)
y_bounds_strain = (-20.0, 20.0)
z_bounds_strain = (-20.0, 20.0)

# --- build bounds: [x,y,z] per sensor ---
bounds = []
for i in range(N):
    if i < N_seis:
        # first N_seis are seismometers
        bounds.extend([x_bounds, y_bounds_seis, z_bounds_seis])
    else:
        # remaining N_strain are strain sensors
        bounds.extend([x_bounds, y_bounds_strain, z_bounds_strain])

D = len(bounds)

lb = np.asarray([lo for lo, hi in bounds], dtype=float)
ub = np.asarray([hi for lo, hi in bounds], dtype=float)

residual_fn = partial(
    residual,
    N_seis=N_seis, N_strain=N_strain,
    SNR=SNR, kp=kp, ks=ks, p=p, e_TM=e_TM
)

results = []
path = "data/"

import cma
def f_cma(x):
    # keep CMA in-bounds & numerically safe; add penalties if needed
    val = residual(x, N_seis, N_strain, SNR, kp, ks, p, e_TM)
    if not np.isfinite(val):
        return 1e12
    return val

import numpy as np
from functools import partial
from scipy.optimize import differential_evolution
import cma

# ---- your existing pieces assumed available ----
# bounds: list[(lo,hi)], lb, ub arrays (np.ndarray)
# residual(flat, N_seis, N_strain, SNR, kp, ks, p, e_TM) -> float

residual_fn = partial(residual,
                      N_seis=N_seis, N_strain=N_strain,
                      SNR=SNR, kp=kp, ks=ks, p=p, e_TM=e_TM)


# ---- Early-switch callback for DE ----
class EarlySwitch:
    def __init__(self, f, switch_after=100, patience=25, improve_tol=1e-5):
        self.f = f
        self.switch_after = switch_after
        self.patience = patience
        self.improve_tol = improve_tol
        self.iter = 0
        self.best = np.inf
        self.last_improve_iter = 0
        self.best_x = None

    def __call__(self, xk, convergence):
        self.iter += 1
        fx = float(self.f(xk))
        if fx + self.improve_tol < self.best:
            self.best = fx
            self.best_x = xk.copy()
            self.last_improve_iter = self.iter

        # stop either after fixed number of generations...
        if self.iter >= self.switch_after:
            return True
        # ...or when no improvement for 'patience' generations
        if self.iter - self.last_improve_iter >= self.patience:
            return True
        return False

# ---- One trial: short DE then CMA ----
def run_trial(seed_i=42, switch_after=100, patience=25, popsize=10):
    # smaller popsize speeds up DE massively (pop = popsize * D)
    D = len(bounds)
    cb = EarlySwitch(lambda x: residual_fn(x),
                     switch_after=switch_after, patience=patience, improve_tol=1e-5)

    de_res = differential_evolution(
        func=lambda x: residual_fn(x),
        bounds=bounds,
        strategy="rand1bin",
        maxiter=10**9,
        popsize=popsize,
        #mutation=0.7,
        recombination=0.7,
        init="latinhypercube",
        tol=1e-6,
        polish=False,
        disp=True,
        updating="deferred",
        #seed=seed_i, # type: ignore
        callback=cb,
    )

    x0 = (cb.best_x if cb.best_x is not None else de_res.x)
    sigma0 = 0.07 * float(np.mean(ub - lb))

    es = cma.CMAEvolutionStrategy(
        x0, sigma0,
        {'bounds': [lb, ub], 'seed': seed_i, 'popsize': 4 + int(3*np.log(len(x0)))}
    )

    def f_cma(x):
        val = residual_fn(x)
        return 1e12 if not np.isfinite(val) else val

    es.optimize(f_cma, maxiter=200)

    x_cma = np.asarray(es.result.xbest, float)
    f_cma = float(residual_fn(x_cma)) # type: ignore

    return de_res, es

# ---- Run n_trials and collect results ----
best = None
mean_t = 0.0
for i in range(n_trials):
    print(f"\nTrial {i+1}/{n_trials}")
    t0 = time.perf_counter()
    de_res, es = run_trial(seed_i=42 + i, switch_after=switch_after_hypp, patience=patience_hypp, popsize=popsize_hypp)
    x_cma = es.result.xbest
    f_cma = float(residual_fn(x_cma)) # type: ignore
    t_run_trial = time.perf_counter() - t0
    print(x_cma)
    print(f"Trial {i+1} final f = {f_cma:.6g}, sqrt(f) {np.sqrt(float(f_cma)):.6g} (run_trial: {t_run_trial:.3f} s)") # type: ignore
    mean_t += t_run_trial / n_trials
    results.append({'de': de_res, 'cma': es, 'x_best': x_cma, 'f_best': f_cma, 't_run_trial_s': t_run_trial})
    if best is None or f_cma < best['f_best']:
        best = results[-1]
print(f"\nMean time per trial: {mean_t:.3f} s")
print("\nBest over all trials:", best['f_best']) # type: ignore

# --- after your optimization loop ---

import os, json, numpy as np

# Ensure you stored the seed per trial in the loop like this:
# results.append({'seed': seed_i, 'de': de_res, 'cma': es,
#                 'x_best': x_cma, 'f_best': f_cma})

def as_positions(x):
    """x -> [[x0,y0,z0], ...] or None if not divisible by 3."""
    arr = np.asarray(x, float).ravel()
    return arr.reshape(-1, 3).tolist() if (arr.size % 3 == 0) else None

out_path = f"outputs/data/performance/DE_N{N}_Nseis{N_seis}_area{fac}_hypp2bspeedup_testp{p}.json"
os.makedirs(os.path.dirname(out_path), exist_ok=True)

payload = []
for r in results:
    de = r['de']           # OptimizeResult
    cma_es = r['cma']      # CMAEvolutionStrategy instance
    x_best = np.asarray(r['x_best'], float)
    f_best = float(r['f_best'])

    item = {
        "seed": r.get("seed", None),
        "de": {
            "fun": float(de.fun),
            "nit": int(getattr(de, "nit", -1)),
            "nfev": int(getattr(de, "nfev", -1)),
            "success": bool(de.success),
            "message": str(de.message),
            "x": np.asarray(de.x, float).tolist(),
            "positions": as_positions(de.x),
        },
        "cma": {
            "fbest": float(cma_es.result.fbest),
            "xbest": np.asarray(cma_es.result.xbest, float).tolist(),
            "iterations": int(getattr(cma_es.result, "iterations", -1)),
            "evals_best": int(getattr(cma_es.result, "evals_best", -1)),
            # Optional extras if you want them and they exist:
            # "stds": np.asarray(getattr(cma_es.result, "stds", []), float).tolist() if hasattr(cma_es.result, "stds") else None,
        },
        "final": {
            "f_best": f_best,
            "x_best": x_best.tolist(),
            "positions_best": as_positions(x_best),
        },
    }
    payload.append(item)

with open(out_path, "w") as f:
    json.dump(payload, f, indent=2)

print(f"Saved results to: {out_path}")

