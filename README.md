# CSTR Simulation: From Simple Kinetics to Reactor Multiplicity

Simulations of a Continuous Stirred-Tank Reactor (CSTR), built up in three stages:
a basic isothermal reactor, a non-isothermal reactor with coupled heat effects,
and an analysis of **multiple steady states** (the classic reactor
ignition/extinction phenomenon).

All models are solved numerically in Python (`scipy`) and validated against
independently-computed steady-state solutions rather than just plotted and
trusted.

## Background

A CSTR is a tank reactor with continuous feed in and product out, assumed to
be perfectly mixed so concentration and temperature are uniform throughout
the vessel. Despite that simplifying assumption, CSTRs can show surprisingly
rich dynamic behavior once heat effects are included — including the
possibility of settling into different steady operating points depending on
how the reactor is started up.

## Project structure

| File | Description |
|---|---|
| `cstr.py` | Basic isothermal CSTR: one mass balance ODE, constant rate constant. Validated against the analytical steady-state solution. |
| `cstr_nonisothermal.py` | Adds an energy balance and Arrhenius kinetics (`k` depends on temperature). Shows reactor "ignition" behavior — a concentration overshoot as the reactor heats up and the reaction accelerates. |
| `explore_multiplicity.py` | Searches parameter space (activation energy, baseline rate, cooling strength) for combinations that produce **three** steady states instead of one. |
| `cstr_multiplicity.py` | Full analysis using the parameters found above: plots the heat-generation/heat-removal curves, classifies each steady state as stable/unstable, and runs time-domain simulations from multiple starting temperatures to demonstrate the reactor actually settling into different final states. |
| `cstr_hysteresis.py` | Slowly ramps the coolant temperature `Tc` up and back down and traces the resulting ignition/extinction hysteresis loop, validated against independently root-found bifurcation (fold) points. |

## 1. Basic isothermal CSTR

Mass balance on reactant A (first-order reaction, A → products):

```
V * dCa/dt = q * (Ca_in - Ca) - V * k * Ca
```

Solved with `scipy.integrate.solve_ivp` and checked against the closed-form
steady state `Ca_ss = Ca_in / (1 + k*V/q)`.

![Isothermal CSTR result](cstr_result.png)

## 2. Non-isothermal CSTR

The rate constant `k` is no longer fixed — it depends on temperature via the
Arrhenius equation, `k(T) = k0 * exp(-Ea/(R*T))`, and temperature itself is
now a second state variable governed by an energy balance (heat in from
feed, heat released by reaction, heat removed by a cooling jacket):

```
V * dCa/dt = q*(Ca_in - Ca) - V*k(T)*Ca
V*rho*Cp * dT/dt = q*rho*Cp*(T_in - T) + (-dH)*V*k(T)*Ca - UA*(T - Tc)
```

This produces a concentration **overshoot**: the tank starts cool, A
accumulates faster than it reacts, and once enough heat builds up the
reaction suddenly accelerates ("ignites") and burns through the excess A.

![Non-isothermal CSTR result](cstr_nonisothermal_result.png)

## 3. Multiple steady states (ignition/extinction)

At steady state, heat generation `G(T)` must equal heat removal `R(T)`.
`G(T)` is S-shaped (from the Arrhenius exponential) while `R(T)` is a
straight line, so for the right parameters, the line crosses the S-curve
**three times**: a stable "low" state, an unstable "middle" state, and a
stable "high" state.

![Steady state map](cstr_multiplicity_map.png)

Simulating the same reactor (identical parameters) from different starting
temperatures confirms it: reactors starting below the unstable point settle
at the low/cool state, while one starting above it ignites and settles at
the high/hot state.

![Multiple trajectories](cstr_multiplicity_trajectories.png)

## 4. Hysteresis loop (ignition/extinction vs. coolant temperature)

Rather than fixing all parameters and varying the starting condition,
`cstr_hysteresis.py` fixes the starting condition and slowly ramps the
coolant temperature `Tc` itself — first up, then back down. `Tc` shifts the
heat-removal line `R(T)`, so as it rises the reactor tracks the low branch
until that branch disappears and the reactor **ignites** to the high branch;
as `Tc` falls again, the reactor tracks the high branch until *it*
disappears and the reactor **extinguishes** back to the low branch. Because
the ignition and extinction happen at different `Tc`, the T-vs-Tc path
traces a hysteresis loop instead of retracing itself.

The two jump points are independently cross-checked against fold
(bifurcation) points found by root-finding `G(T) = R(T, Tc)` over a grid of
`Tc` — no time integration involved. The dynamic ramp jumps essentially
coincide with those folds, with a small, expected overshoot that shrinks as
the ramp is slowed further (a finite-rate ramp always lags the quasi-static
path a little).

![Hysteresis loop](cstr_hysteresis_loop.png)
![Hysteresis time series](cstr_hysteresis_timeseries.png)

## Running it

```
pip install -r requirements.txt
python cstr.py
python cstr_nonisothermal.py
python explore_multiplicity.py
python cstr_multiplicity.py
python cstr_hysteresis.py
```

Each script prints a validation check to the console and saves its plot(s)
as a PNG in the project folder.

## Possible extensions

- Add a feedback controller to hold the reactor at a target temperature.
- Replace the first-order kinetics with a more realistic rate law.
