"""
CSTR (Continuous Stirred-Tank Reactor) Simulation
--------------------------------------------------
Models the concentration of reactant A over time in a tank where:
  - Fresh feed (concentration Ca_in) flows in at rate q
  - The mixture is perfectly stirred (uniform concentration everywhere)
  - Reactant A undergoes a first-order reaction: A -> products, rate = k * Ca
  - Product/unreacted mixture flows out at the same rate q (constant volume V)
"""

import numpy as np
from scipy.integrate import solve_ivp
import matplotlib.pyplot as plt

# ---- Reactor parameters (you can change these) ----
q = 100.0       # volumetric flow rate, L/min
V = 1000.0      # tank volume, L
k = 0.1         # reaction rate constant, 1/min
Ca_in = 2.0     # inlet concentration of A, mol/L
Ca0 = 0.0       # initial concentration of A in the tank, mol/L (starts empty of A)

# ---- The governing equation ----
# "How fast Ca changes" = "A flowing in" - "A flowing out" - "A consumed by reaction"
# dCa/dt = (q/V) * (Ca_in - Ca) - k * Ca
def cstr_odes(t, Ca):
    dCa_dt = (q / V) * (Ca_in - Ca[0]) - k * Ca[0]
    return [dCa_dt]

# ---- Solve the ODE over time ----
t_span = (0, 60)                       # simulate from t=0 to t=60 minutes
t_eval = np.linspace(*t_span, 300)     # points to record the solution at

solution = solve_ivp(cstr_odes, t_span, [Ca0], t_eval=t_eval)

t = solution.t
Ca = solution.y[0]

# ---- Compare to the known analytical steady-state (for validation) ----
# At steady state, dCa/dt = 0, so: Ca_ss = Ca_in / (1 + k*V/q)
Ca_ss = Ca_in / (1 + k * V / q)
print(f"Simulated Ca at t={t[-1]:.0f} min: {Ca[-1]:.4f} mol/L")
print(f"Analytical steady-state Ca:        {Ca_ss:.4f} mol/L")

# ---- Plot the result ----
plt.figure(figsize=(8, 5))
plt.plot(t, Ca, label="Simulated $C_A(t)$", linewidth=2)
plt.axhline(Ca_ss, color="gray", linestyle="--", label="Analytical steady state")
plt.xlabel("Time (min)")
plt.ylabel("Concentration of A (mol/L)")
plt.title("CSTR: Concentration of Reactant A vs. Time")
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig("cstr_result.png", dpi=150)
print("Plot saved to cstr_result.png")
