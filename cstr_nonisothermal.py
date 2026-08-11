"""
Non-Isothermal CSTR Simulation
-------------------------------
Extends the basic CSTR by letting temperature change over time too.
Now the reaction rate k is NOT a constant - it depends on temperature
via the Arrhenius equation:

    k(T) = k0 * exp(-Ea / (R * T))

As the exothermic reaction proceeds, it releases heat, which raises T,
which raises k, which speeds up the reaction further. A cooling jacket
removes heat to keep this from running away unchecked. This coupling
between the mass balance and the energy balance is what makes real
reactors capable of "runaway" behavior and multiple steady states.
"""

import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import fsolve
import matplotlib.pyplot as plt

# ---- Reactor / flow parameters ----
q = 100.0        # volumetric flow rate, L/min
V = 1000.0       # tank volume, L
Ca_in = 4.0      # inlet concentration of A, mol/L
T_in = 300.0     # inlet temperature, K

# ---- Kinetics (Arrhenius) ----
Ea_R = 8000.0    # activation energy / gas constant, K
k0 = 1.9e10      # pre-exponential factor, 1/min

def k_of_T(T):
    return k0 * np.exp(-Ea_R / T)

# ---- Energy balance parameters ----
rhoCp = 1000.0     # lumped density*heat capacity, cal/(L*K)
neg_dH = 20000.0   # heat released per mole reacted, cal/mol (positive = exothermic)
UA = 5.0e4         # cooling jacket heat transfer coefficient, cal/(min*K)
Tc = 300.0         # coolant temperature, K

# ---- Initial conditions ----
Ca0 = 0.0     # tank starts with no A
T0 = 300.0    # tank starts at feed temperature

def cstr_odes(t, y):
    Ca, T = y
    k = k_of_T(T)
    dCa_dt = (q / V) * (Ca_in - Ca) - k * Ca
    dT_dt = (
        (q / V) * (T_in - T)
        + (neg_dH * k * Ca) / rhoCp
        - (UA * (T - Tc)) / (V * rhoCp)
    )
    return [dCa_dt, dT_dt]

# ---- Solve ----
t_span = (0, 60)
t_eval = np.linspace(*t_span, 400)
sol = solve_ivp(cstr_odes, t_span, [Ca0, T0], t_eval=t_eval, method="LSODA")

t = sol.t
Ca = sol.y[0]
T = sol.y[1]

# ---- Validate: find steady state numerically and compare to end of simulation ----
def steady_state_eqs(y):
    return cstr_odes(0, y)

Ca_ss, T_ss = fsolve(steady_state_eqs, [Ca[-1], T[-1]])
print(f"Simulated at t={t[-1]:.0f} min:  Ca = {Ca[-1]:.4f} mol/L,  T = {T[-1]:.2f} K")
print(f"Numerically solved steady state: Ca = {Ca_ss:.4f} mol/L,  T = {T_ss:.2f} K")

# ---- Plot ----
fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(8, 8), sharex=True)

ax1.plot(t, Ca, linewidth=2, color="tab:blue")
ax1.axhline(Ca_ss, color="gray", linestyle="--", label="Steady state")
ax1.set_ylabel("Concentration of A (mol/L)")
ax1.set_title("Non-Isothermal CSTR: Concentration and Temperature vs. Time")
ax1.legend()
ax1.grid(True, alpha=0.3)

ax2.plot(t, T, linewidth=2, color="tab:red")
ax2.axhline(T_ss, color="gray", linestyle="--", label="Steady state")
ax2.set_xlabel("Time (min)")
ax2.set_ylabel("Temperature (K)")
ax2.legend()
ax2.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig("cstr_nonisothermal_result.png", dpi=150)
print("Plot saved to cstr_nonisothermal_result.png")
