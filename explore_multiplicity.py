"""
Search for parameter combinations that produce THREE steady states
(the classic CSTR multiplicity phenomenon), instead of guessing by hand.

At steady state, heat generation G(T) must equal heat removal R(T).
G(T) is S-shaped (from the Arrhenius exponential); R(T) is a straight
line. Depending on the slope of R(T) and the steepness of G(T)'s S-shape,
that line can cross the S-curve 1 or 3 times.
"""

import numpy as np
from scipy.optimize import brentq

q = 100.0
V = 1000.0
Ca_in = 4.0
T_in = 300.0
Tc = 300.0
rhoCp = 1000.0
neg_dH = 20000.0

def find_roots(Ea_R, k_ref, UA):
    k0 = k_ref * np.exp(Ea_R / T_in)  # calibrate so k(T_in) = k_ref

    def k_of_T(T):
        return k0 * np.exp(-Ea_R / T)

    def Ca_ss(T):
        return Ca_in / (1 + k_of_T(T) * V / q)

    def G(T):
        return neg_dH * k_of_T(T) * Ca_ss(T) / rhoCp

    def R(T):
        return (q / V) * (T - T_in) + UA * (T - Tc) / (V * rhoCp)

    Ts = np.linspace(280, 550, 3000)
    diff = G(Ts) - R(Ts)
    roots = []
    for i in range(len(Ts) - 1):
        if diff[i] == 0:
            roots.append(Ts[i])
        elif diff[i] * diff[i + 1] < 0:
            roots.append(brentq(lambda T: G(T) - R(T), Ts[i], Ts[i + 1]))
    return roots

# Scan a grid of activation energy, baseline rate, and cooling strength
# (k_ref needs to be small so the reactor is nearly "off" at the feed
# temperature - otherwise it's already igniting and there's no low branch)
results = []
for Ea_R in [8000, 10000, 12000, 15000, 18000, 22000, 25000]:
    for k_ref in [1e-6, 1e-5, 1e-4, 1e-3, 1e-2]:
        for UA in [1e4, 2e4, 3e4, 5e4, 7e4, 1e5]:
            roots = find_roots(Ea_R, k_ref, UA)
            if len(roots) == 3:
                results.append((Ea_R, k_ref, UA, roots))

print(f"Found {len(results)} combinations with 3 steady states")
for Ea_R, k_ref, UA, roots in results[:10]:
    print(f"Ea/R={Ea_R}, k_ref={k_ref}, UA={UA:.0e} -> steady states (K): "
          f"{[round(r,1) for r in roots]}")
