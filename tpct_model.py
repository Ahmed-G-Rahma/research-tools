"""
TPCT pre-model (trial version) - FIGURE VERSION (same as tpct_model.py on GitHub)
Same model as tpct_model.py. At the end it opens a figure window with the
temperatures drawn on the loop, and every run saves a NEW figure and a NEW log
(time-stamped, nothing is overwritten) in the TPCT_runs folder next to this file.

Low-fidelity design model for a two-phase closed thermosiphon in loop form
(evaporator, riser, condenser, downcomer).

Given the heat load, loop geometry, working fluid and condenser coolant, the script:
  0. finds the operating point: the saturation temperature (and pressure) at
     which the condenser rejects the whole heat load into the coolant,
  1. gets saturation properties from CoolProp at that pressure,
  2. checks whether the evaporator diameter allows two-phase flow
     (critical diameters) and computes the fluid merit number,
  3. estimates vapour quality and void fraction,
  4. calculates the acceleration, gravity and friction pressure drop in the
     evaporator, riser, condenser and downcomer (Lockhart-Martinelli /
     Chisholm two-phase multipliers),
  5. estimates the liquid height and filling ratio and checks two
     operating conditions,
  6. compares 8 nucleate-boiling correlations (evaporator) and
     7 film-condensation correlations (condenser),
  7. builds the thermal-resistance network and predicts wall temperatures.

How to use: edit the values in the "Inlet_Parameters" block below, then run
    python Tpct_gui.py
Results are printed to the console, saved to TPCT_runs/TPCT_run_<date_time>.txt,
and drawn in TPCT_runs/TPCT_run_<date_time>.png.
"""
import math
import sys
from datetime import datetime
from pathlib import Path

import CoolProp.CoolProp as CP
import numpy as np

#_________________________________________________________#
##Run folder: every run saves a new figure and a new log (nothing is overwritten)
#_________________________#
RUN_DIR = Path(__file__).resolve().parent / "TPCT_runs"
RUN_DIR.mkdir(exist_ok=True)
run_time = datetime.now()
base_name = "TPCT_run_" + run_time.strftime("%Y-%m-%d_%H-%M-%S")
run_name, n = base_name, 2
while (RUN_DIR / f"{run_name}.png").exists() or (RUN_DIR / f"{run_name}.txt").exists():
    run_name, n = f"{base_name}_{n}", n + 1   # two runs in the same second
fig_path = RUN_DIR / f"{run_name}.png"
log_path = RUN_DIR / f"{run_name}.txt"


class _Tee:
    """Send console output to the screen and to the run log at the same time."""
    def __init__(self, *streams):
        self.streams = streams

    def write(self, text):
        for stream in self.streams:
            stream.write(text)

    def flush(self):
        for stream in self.streams:
            stream.flush()


_console = sys.stdout
_log_file = open(log_path, "w", encoding="utf-8")
sys.stdout = _Tee(_console, _log_file)
print(f"TPCT pre-model run: {run_time.strftime('%Y-%m-%d %H:%M:%S')}\n")

# Defining the parameters
fluid = 'Water' # List of fluids

#_________________________________________________________#
##Inlet_Parameters
#_________________________#

# loop-one
#T_evaporator = 65 + 273.15  # Convert to Kelvin
Q_in= 700                   # heat transfer rate(W)
Q_out= 700                   # heat transfer rate(W)

T_coolant = 25 + 273.15     # Coolant temperature in the condenser jacket (K)
h_coolant = 15000           # Convective heat transfer coefficient on the coolant side of the condenser (W/m^2.K)
pipe_diameter_in  = 15.5e-3       # Pipe diameter in meters
pipe_diameter_ri  = 10.1e-3       # Pipe diameter in meters
pipe_diameter_co  = 20.2e-3       # Pipe diameter in meters
pipe_diameter_do  = 20.2e-3       # Pipe diameter in meters
pipe_thickness = 0.9e-3       # Pipe thickness in meters
L_e= 400e-3               # The evaporator length in meter
L_c= 100e-3                   # The condenser length in meter
L_ri= 50e-3                   # The adiabatic length in meter
L_do= 50e-3                   # The adiabatic length in meter
L_a= L_ri + L_do                  # The whole the adiabatic length in meter
ship_l1= 0.04              # The ship side 1 in meter
ship_l2= 0.04              # The ship side 2 in meter
beta = np.radians(0)         # Assuming a 0-degree angle; adjust as needed- NOTE: this angle is from the vertical position
beta_ev= np.radians(0)                   #The evaporator angle from the horizontal - so if its vertical as we will add, we will use it 90
beta_ri= np.radians(90)                   #The evaporator angle from the horizontal - so if its vertical as we will add, we will use it 90
beta_con= np.radians(0)                   #The evaporator angle from the horizontal - so if its vertical as we will add, we will use it 90
beta_do= np.radians(-90)                   #The evaporator angle from the horizontal - so if its vertical as we will add, we will use it 90

#FR=                         #Filling ratio of water volume to the evaporator volume
#Vol_e= (np.pi/4)*(pipe_diameter_in^2)*L_e
# Constants
g = 9.81               # Gravity (m/s^2)
Patm = 101325          # Atmospheric pressure in Pa
k_tube = 401           # Thermal conductivity of the copper tube (W/m.K)
# P_sat is not an input: it is solved from the condenser energy balance below.


# Inlet_Parameters_preparation
pipe_diameter_out= pipe_diameter_in+ (2*pipe_thickness)
area_ship= np.pi*pipe_diameter_in*L_e    # The inner evaporator surafce area
area_evaporator_out= np.pi*pipe_diameter_out*L_e    # The inner evaporator surafce area
heat_flux = Q_in/area_ship          # Heat generation (W/m^2)

S_inner_downcomer = math.pi * pipe_diameter_do**2 / 4  # Inner cross-sectional area (m²)
S_inner_riser = math.pi * pipe_diameter_ri**2 / 4  # Inner cross-sectional area (m²)
S_inner_evaporator = math.pi * pipe_diameter_in**2 / 4  # Inner cross-sectional area (m²)
S_inner_condenser = math.pi * pipe_diameter_co**2 / 4  # Inner cross-sectional area (m²)

#_________________________________________________________#
##Operating_point: saturation temperature from the condenser energy balance
#_________________________#
# The saturation temperature is not fixed by the user. In the real loop the pressure rises
# until the condenser can reject the heat load into the coolant. We solve for that state:
#     T_sat - T_coolant = Q_in * (R_c_P(T_sat) + R_c_w + R_c_out)
# The coolant-side (R_c_out) and wall (R_c_w) resistances do not depend on T_sat, so they fix
# the condenser inner wall temperature. The condensing film resistance R_c_P uses the
# Jouhara and Robinson correlation, with the same equations as nusselt_theory() and
# jouhara_robinson() further down, so the thermal network at the end closes exactly.

A_c_in = np.pi * pipe_diameter_in * L_c     # Inner condenser surface (m^2)
A_c_out = np.pi * pipe_diameter_out * L_c   # Outer condenser surface, coolant side (m^2)
R_c_out = 1 / (h_coolant * A_c_out)         # Coolant-side convection resistance (K/W)
R_c_wall = np.log(pipe_diameter_out / pipe_diameter_in) / (2 * np.pi * k_tube * L_c)  # Condenser wall conduction (K/W)

T_condenser = T_coolant + Q_in * (R_c_out + R_c_wall)  # Condenser inner wall temperature (K)


def condenser_film_htc(T_sat, T_wall):
    """Jouhara and Robinson condensation HTC (W/m^2.K) for vapour at T_sat on a wall at T_wall."""
    rho_l = CP.PropsSI('D', 'T', T_sat, 'Q', 0, fluid)
    rho_v = CP.PropsSI('D', 'T', T_sat, 'Q', 1, fluid)
    h_lv = CP.PropsSI('H', 'T', T_sat, 'Q', 1, fluid) - CP.PropsSI('H', 'T', T_sat, 'Q', 0, fluid)
    cp_l = CP.PropsSI('C', 'T', T_sat, 'Q', 0, fluid)
    mu_l = CP.PropsSI('V', 'T', T_sat, 'Q', 0, fluid)
    k_l = CP.PropsSI('L', 'T', T_sat, 'Q', 0, fluid)
    h_nusselt = 0.943 * ((rho_l * (rho_l - rho_v) * g * k_l ** 3 * (h_lv + 0.68 * cp_l * (T_sat - T_wall))) /
                         (mu_l * (T_sat - T_wall) * L_c)) ** (1/4)
    Re_f = 4 * Q_in / (np.pi * pipe_diameter_in * mu_l * h_lv)
    return 0.85 * Re_f ** 0.1 * np.exp(-0.000067 * rho_l / rho_v - 0.14) * h_nusselt


def condenser_balance(T_sat):
    """Zero when the condensing film carries exactly Q_in from T_sat to the inner wall."""
    return (T_sat - T_condenser) - Q_in / (condenser_film_htc(T_sat, T_condenser) * A_c_in)


# Bisection: search from just above the wall temperature up to 150 K above it.
T_low, T_high = T_condenser + 0.01, T_condenser + 150
f_low = condenser_balance(T_low)
if f_low * condenser_balance(T_high) > 0:
    raise SystemExit("No operating point found: check Q_in, L_c, T_coolant and h_coolant.")
for _ in range(60):
    T_mid = 0.5 * (T_low + T_high)
    f_mid = condenser_balance(T_mid)
    if f_low * f_mid <= 0:
        T_high = T_mid
    else:
        T_low, f_low = T_mid, f_mid
P_sat = CP.PropsSI('P', 'T', 0.5 * (T_low + T_high), 'Q', 0, fluid)  # Saturation pressure of the operating point (Pa)

print("Operating point (condenser energy balance):")
print(f"Coolant: {T_coolant - 273.15:.2f} C, coolant-side HTC: {h_coolant:.0f} W/m^2.K")
print(f"Condenser inner wall temperature: {T_condenser - 273.15:.2f} C")
print(f"Saturation temperature: {0.5 * (T_low + T_high) - 273.15:.2f} C, saturation pressure: {P_sat:.1f} Pa\n")

#_________________________________________________________#
##Thermodynamic_properties
#_________________________#
#fluids
# Retrieve properties at working condition using CoolProp
rho_L = CP.PropsSI('D', 'P', P_sat, 'Q', 0, fluid)  # Liquid density at P_sat
rho_V = CP.PropsSI('D', 'P', P_sat, 'Q', 1, fluid)  # Vapor density at P_sat
h_v=CP.PropsSI('H', 'P', P_sat, 'Q', 1, fluid) #  vapor enthalpy
h_l=CP.PropsSI('H', 'P', P_sat, 'Q', 0, fluid)  # Liquid enthalpy
h_fg = CP.PropsSI('H', 'P', P_sat, 'Q', 1, fluid) - CP.PropsSI('H', 'P', P_sat, 'Q', 0, fluid)  # Latent heat
Cp_L = CP.PropsSI('C', 'P', P_sat, 'Q', 0, fluid)   # Liquid specific heat at P_sat
mu_L = CP.PropsSI('V', 'P', P_sat, 'Q', 0, fluid)   # Liquid dynamic viscosity at P_sat
mu_V = CP.PropsSI('V', 'P', P_sat, 'Q', 1, fluid)   # Vapor dynamic viscosity at P_sat
nu_L = mu_L / rho_L  # Kinematic viscosity (m²/s)
k_L = CP.PropsSI('L', 'P', P_sat, 'Q', 0, fluid)    # Liquid thermal conductivity at P_sat
Pr_L = CP.PropsSI('PRANDTL', 'P', P_sat, 'Q', 0, fluid)  # Prandtl number at P_sat
sigma = CP.PropsSI('I', 'P', P_sat, 'Q', 0, fluid)  # Surface tension at P_sat
T_working = CP.PropsSI('T', 'P', P_sat, 'Q', 0, fluid)  # Saturation temperature at P_sat
molecular_weight_old = CP.PropsSI('M', 'P', P_sat, 'Q', 0, fluid)  # Molecular weight_kg/mol

molecular_weight= molecular_weight_old*1000  # Molecular weight_kg/Kmol
P_critical = CP.PropsSI('Pcrit', fluid)  # Critical pressure of fluid
# Solids: the copper conductivity k_tube is set with the inputs above.


#_________________________________________________________#
##calculate the Quality of the vapor
#_________________________#
#This equation is valid in case of the Qout is more or equal the Qi
# which we will have some subcooled in case oif bigger (which mean the CPU not working on the full load)
#and in case of they are equal, that mean we are in the ideal situation which its between the sauration points
#_________________________#

M_v= Q_in/h_fg                # Mass flow rate of vapor (kg/s)- produced from the evaporator
M_l = Q_out/ h_v                  # Mass flow rate of liquid (kg/s)- - produced from the condenser
Quality= M_v/ (M_l+M_v)     #Quality of the vapour -average quality of the system

print(f"Quality: {Quality:.4f}")

V_L= M_l/(rho_L*S_inner_downcomer)  #Theliquid velocity
V_V= M_v/(rho_V*S_inner_riser)       #The vapor velocity

#Note: accoeding to the assumption of in the upper case - Please check the Figure 4-b and e  in this paper (https://doi.org/10.1016/j.apenergy.2020.115885)
Quality_evap_in= 0
Quality_evap_out= 1
Quality_conden_in= 1
Quality_conden_out= 0

#_________________________________________________________#
##Design_Parameters
#_________________________#

#The_diameter_level
# Bubble length
l_b = math.sqrt(sigma / (g * (rho_L - rho_V))) # Bubble length
print(f"lb r: {l_b:.4f} m")

co=l_b/pipe_diameter_in
print(f"co r: {co:.4f} ")

# Critical diameters
d_crit_min = 2 * l_b
d_crit_max = 19 * l_b
print("\nThe_diameter_critical limits:")
print(f"Minimum critical diameter: {d_crit_min:.4f} m")
print(f"Maximum critical diameter: {d_crit_max:.4f} m")

G=Q_in/(h_fg*(math.pi/4)*(pipe_diameter_in**2))
JV=G/(math.sqrt(9.81*pipe_diameter_in*rho_V*(rho_L-rho_V)))
print(f"G: {G:.4f} ")

print(f"JV: {JV:.4f} ")


if d_crit_min <= pipe_diameter_in <= d_crit_max:
    print("We will have two-phase flow.")
elif pipe_diameter_in > d_crit_max:
    print("Pool boiling.")
elif pipe_diameter_in < d_crit_min:
    print("No flow.")

#_________________________________________________________#

#Fluid capability
# Merit_number (correcting the formula)
M = (rho_L* sigma * h_fg) / mu_L
print("\nFluid capability:")
print(f"Merit_number r: {M:.4f} W/m^2")

#_________________________________________________________#
##calculate the void frection
#_________________________#
X_tt = ((1 - Quality) / Quality)**0.9 * (rho_V / rho_L)**0.5 * (mu_L / mu_V)**0.1  # Calculate Martinelli parameter (X_tt)
#print(f"X_tt: {X_tt:.4f}")


#alpha = (1 + X_tt**0.8)**-0.378    #From the paper title: LOOP THERMOSYPHON DESIGN FOR COOLING OF LARGE AREA, HIGH HEAT FLUX SOURCES - Failed trial
alpha = 1 / (1 + (V_V / V_L) * ((1 - Quality) / Quality) * (rho_V / rho_L))
print(f"Void fraction: {alpha:.4f}")


#__________________________________________________________________#
##evaporator pressure drop
#_________________________#
# Calculate ΔP_ev,a (acceleration pressure drop)
#_________________________#

G_ev = M_l/S_inner_evaporator     # Calculate G_ev (mass flux)
#x_ev_o = x_ev_i - (Phi_ev - mass_flow_rate_f * cp_l * (T_sat - T_ev_i)) / (mass_flow_rate_f * h_lv) # Calculate outlet vapor quality (x_ev_o)
#x_ev_o = Quality - (Q_in / (M_l* h_fg)) # Calculate outlet vapor quality (x_ev_o)

# Calculate ΔP_ev,a (acceleration pressure drop)
term_in_ev = (Quality_evap_in**2 / (rho_V * alpha)) + ((1 - Quality_evap_in)**2 / (rho_L * (1 - alpha)))
term_out_ev = (Quality_evap_out**2 / (rho_V * alpha)) + ((1 - Quality_evap_out)**2 / (rho_L * (1 - alpha)))
delta_P_ev_a = G_ev**2 * (term_out_ev - term_in_ev)

# Display results
#print(f"Mass Flux (G_ev): {G_ev:.4f} kg/(m²·s)")

print("\nEvaporator pressure drop:")
print(f"Acceleration Pressure Drop (ΔP_ev,a): {delta_P_ev_a:.4f} Pa")

#_________________________#
# Calculate the gravity pressure drop (ΔP_ev,gr)
#_________________________#

delta_P_ev_gr = (alpha * rho_V + (1 - alpha) * rho_L) * g * L_e * math.sin(beta_ev)
print(f"Gravity Pressure Drop (ΔP_ev,gr): {delta_P_ev_gr:.4f} Pa")

#_________________________#
# Calculate the friction pressure drop  (ΔP_ev,gr)
#_________________________#

# Calculate Reynolds number for the liquid phase
Re_V= (4 * M_v) / (mu_V* math.pi * pipe_diameter_in)
Re_l = (4 * M_l) / (mu_L* math.pi * pipe_diameter_in)

#print(f"Re_L: {Re_l:.4f} ")
#print(f"Re_V: {Re_V:.4f} ")

# Calculate the friction factor (f_v) based on the given conditions
if Re_V < 2300:
    f_V = 16 / Re_V
elif 2300 <= Re_V <= 20000:
    f_V = 0.079 / (Re_V**0.25)
else:  # Re_l > 20000
    f_V = 0.046 / (Re_V**0.2)


#print(f"f_V: {f_V:.4f} ")

# Calculate the friction factor (f_L) based on the given conditions
if Re_l < 2300:
    f_L = 16 / Re_l
elif 2300 <= Re_l <= 20000:
    f_L = 0.079 / (Re_l**0.25)
else:  # Re_l > 20000
    f_L = 0.046 / (Re_l**0.2)
#print(f"f_L: {f_L:.4f} ")


# Calculate single-phase frictional pressure drops
delta_P_fr_L = (2 * L_e * f_L * M_v**2) / (pipe_diameter_in * rho_L)  # Liquid-only frictional pressure drop (Pa)
delta_P_fr_V = (2 * L_e * f_V *M_v **2) / (pipe_diameter_in* rho_V)  # Vapor-only frictional pressure drop (Pa)

# Display results
#print(f"Liquid-only Frictional Pressure Drop (ΔP_fr,lo): {delta_P_fr_L:.13f} Pa")
#print(f"Vapor-only Frictional Pressure Drop (ΔP_fr,vo): {delta_P_fr_V:.13f} Pa")


######Note
######Note
#The Chisholm coefficient is determined experimentally and varies with the flow regime: (also mensioned in this paper DOI: http://dx.doi.org/10.29037/ajstd.55)
#C=5: For liquid-dominated flows.
#C=10: For gas-dominated flows.
#C=20: For transitional regimes.
#C=12: Commonly used in empirical correlations for two-phase flow when no specific data are available (In case of liquid flow is turbulent and Gas flow is turbulent too)
C= 12  #The Chisholm coefficient - in case od laminer- turbulent Two phase flow

# Calculate two-phase multipliers
phi_v2 = 1 + C * X_tt + X_tt**2
phi_l2 = 1 + C / X_tt + 1 / X_tt**2


# Define the frictional pressure drop for different Reynolds number regimes
if Re_l <= 4000:
    delta_P_ev_fr = phi_v2 * delta_P_fr_V  # Replace delta_P_ev_fr_vo with the single-phase vapor frictional pressure drop
else:
    delta_P_ev_fr = phi_l2 * delta_P_fr_L  # Replace delta_P_ev_fr_lo with the single-phase liquid frictional pressure drop

#print(f"Two-Phase Multiplier for Vapor (phi_v^2): {phi_v2:.4f}")
#print(f"Two-Phase Multiplier for Liquid (phi_l^2): {phi_l2:.4f}")
print(f"Frictional Pressure Drop (ΔP_ev,fr): {delta_P_ev_fr:.12f} Pa")

#_________________________________________________________#
##Total evaporator pressure drop
delta_P_ev_Total= delta_P_ev_gr +delta_P_ev_a +delta_P_ev_fr
print(f"Total evaporator pressure drop (ΔP_total): {delta_P_ev_Total:.12f} Pa")


#__________________________________________________________________#
##Riser pressure drop
#_________________________#
# Calculate ΔP_ri,a (acceleration pressure drop-ri)
#_________________________#

G_ri = M_v/S_inner_riser     # Calculate G_ev (mass flux)
#x_ev_o = x_ev_i - (Phi_ev - mass_flow_rate_f * cp_l * (T_sat - T_ev_i)) / (mass_flow_rate_f * h_lv) # Calculate outlet vapor quality (x_ev_o)
#x_ev_o = Quality - (Q_in / (M_l* h_fg)) # Calculate outlet vapor quality (x_ev_o)

# Calculate ΔP_ri,a (acceleration pressure drop)
term_in_ri = (Quality_evap_out**2 / (rho_V * alpha)) + ((1 - Quality_evap_out)**2 / (rho_L * (1 - alpha)))
term_out_ri = (Quality_conden_in**2 / (rho_V * alpha)) + ((1 - Quality_conden_in)**2 / (rho_L * (1 - alpha)))
delta_P_ri_a = G_ri**2 * (term_out_ri - term_in_ri)

# Display results
#print(f"Mass Flux (G_ri): {G_ri:.4f} kg/(m²·s)")
print("\n Riser pressure drop:")
print(f"Acceleration Pressure Drop (ΔP_ri,a): {delta_P_ri_a:.4f} Pa")

#_________________________#
# Calculate the gravity pressure drop (ΔP_ri,gr)
#_________________________#

delta_P_ri_gr = (alpha * rho_V + (1 - alpha) * rho_L) * g * L_ri * math.sin(beta_ri)
print(f"Gravity Pressure Drop (ΔP_ri,gr): {delta_P_ri_gr:.4f} Pa")

#_________________________#
# Calculate the friction pressure drop  (ΔP_ri,fr)
#_________________________#

# Calculate Reynolds number for the liquid phase
Re_V_ri= (4 * M_v) / (mu_V* math.pi * pipe_diameter_ri)
Re_l_ri = (4 * M_l) / (mu_L* math.pi * pipe_diameter_ri)

# Calculate the friction factor (f_v_ri) of the riser based on the given conditions
if Re_V_ri < 2300:
    f_V_ri = 16 / Re_V_ri
elif 2300 <= Re_V_ri <= 20000:
    f_V_ri = 0.079 / (Re_V_ri**0.25)
else:  # Re_l > 20000
    f_V_ri = 0.046 / (Re_V_ri**0.2)

#print(f"f_V_ri: {f_V_ri:.4f} ")

# Calculate the friction factor (f_L_ri) of the riser based on the given conditions
if Re_l_ri < 2300:
    f_L_ri = 16 / Re_l_ri
elif 2300 <= Re_l_ri <= 20000:
    f_L_ri = 0.079 / (Re_l_ri**0.25)
else:  # Re_l > 20000
    f_L_ri = 0.046 / (Re_l_ri**0.2)
#print(f"f_L_ri: {f_L_ri:.4f} ")


# Calculate single-phase frictional pressure drops
delta_P_fr_L_ri = (2 * L_ri * f_L_ri * M_v**2) / (pipe_diameter_ri * rho_L)  # Liquid-only frictional pressure drop (Pa)
delta_P_fr_V_ri = (2 * L_ri * f_V_ri *M_v **2) / (pipe_diameter_ri* rho_V)  # Vapor-only frictional pressure drop (Pa)

# Display results
#print(f"Liquid-only Frictional Pressure Drop (ΔP_fr,lo_ri): {delta_P_fr_L_ri:.13f} Pa")
#print(f"Vapor-only Frictional Pressure Drop (ΔP_fr,vo_ri): {delta_P_fr_V_ri:.13f} Pa")


######Note
#The Chisholm coefficient is determined experimentally and varies with the flow regime: (also mensioned in this paper DOI: http://dx.doi.org/10.29037/ajstd.55)
#C=5: For liquid-dominated flows.
#C=10: For gas-dominated flows.
#C=20: For transitional regimes.
#C=12: Commonly used in empirical correlations for two-phase flow when no specific data are available (In case of liquid flow is turbulent and Gas flow is turbulent too)
#C= 12  #The Chisholm coefficient - in case od laminer - turbulent Two phase flow  # I have this equation still up  #we have this equation up

# Calculate two-phase multipliers
#phi_v2 = 1 + C * X_tt + X_tt**2   #we have this equation up
#phi_l2 = 1 + C / X_tt + 1 / X_tt**2    #we have this equation up


# Define the frictional pressure drop for different Reynolds number regimes
if Re_l_ri <= 4000:
    delta_P_ri_fr = phi_v2 * delta_P_fr_V_ri  # Replace delta_P_ri_fr_vo with the single-phase vapor frictional pressure drop
else:
    delta_P_ri_fr = phi_l2 * delta_P_fr_L_ri  # Replace delta_P_ri_fr_lo with the single-phase liquid frictional pressure drop

print(f"Frictional Pressure Drop (ΔP_ri,fr): {delta_P_ri_fr:.12f} Pa")
#_________________________________________________________#
##Total riser pressure drop
delta_P_ri_Total= delta_P_ri_gr +delta_P_ri_a +delta_P_ri_fr

print(f"Total riser pressure drop (ΔP_total): {delta_P_ri_Total:.12f} Pa")


#__________________________________________________________________#
##Condenser pressure drop
#_________________________#
# Calculate ΔP_co,a (acceleration pressure drop-co)
#_________________________#

G_co = M_l/S_inner_riser     # Calculate G_ev (mass flux)
#x_ev_o = x_ev_i - (Phi_ev - mass_flow_rate_f * cp_l * (T_sat - T_ev_i)) / (mass_flow_rate_f * h_lv) # Calculate outlet vapor quality (x_ev_o)
#x_ev_o = Quality - (Q_in / (M_l* h_fg)) # Calculate outlet vapor quality (x_ev_o)

# Calculate ΔP_ev,a (acceleration pressure drop)
term_in_co = (Quality_conden_in**2 / (rho_V * alpha)) + ((1 - Quality_conden_in)**2 / (rho_L * (1 - alpha)))
term_out_co = (Quality_conden_out**2 / (rho_V * alpha)) + ((1 - Quality_conden_out)**2 / (rho_L * (1 - alpha)))
delta_P_co_a = G_co**2 * (term_out_co - term_in_co)

# Display results
#print(f"Mass Flux (G_co): {G_co:.4f} kg/(m²·s)")
print("\n Condenser pressure drop:")
print(f"Acceleration Pressure Drop (ΔP_co,a): {delta_P_co_a:.4f} Pa")

#_________________________#
# Calculate the gravity pressure drop (ΔP_co,gr)
#_________________________#

delta_P_co_gr = (alpha * rho_V + (1 - alpha) * rho_L) * g * L_c * math.sin(beta_con)
print(f"Gravity Pressure Drop (ΔP_co,gr): {delta_P_co_gr:.4f} Pa")

#_________________________#
# Calculate the friction pressure drop  (ΔP_co,fr)
#_________________________#

# Calculate Reynolds number for the liquid phase
Re_V_co= (4 * M_v) / (mu_V* math.pi * pipe_diameter_co)
Re_l_co = (4 * M_l) / (mu_L* math.pi * pipe_diameter_co)

# Calculate the friction factor (f_v_ri) of the riser based on the given conditions
if Re_V_co < 2300:
    f_V_co = 16 / Re_V_co
elif 2300 <= Re_V_co <= 20000:
    f_V_co = 0.079 / (Re_V_co**0.25)
else:  # Re_V_co > 20000
    f_V_co = 0.046 / (Re_V_co**0.2)

#print(f"f_V_co: {f_V_co:.4f} ")

# Calculate the friction factor (f_L_ri) of the riser based on the given conditions
if Re_l_co < 2300:
    f_L_co = 16 / Re_l_co
elif 2300 <= Re_l_co <= 20000:
    f_L_co = 0.079 / (Re_l_co**0.25)
else:  # Re_l > 20000
    f_L_co = 0.046 / (Re_l_co**0.2)
#print(f"f_L_co: {f_L_co:.4f} ")


# Calculate single-phase frictional pressure drops
delta_P_fr_L_co = (2 * L_c * f_L_co * M_v**2) / (pipe_diameter_co * rho_L)  # Liquid-only frictional pressure drop (Pa)
delta_P_fr_V_co = (2 * L_c * f_V_co *M_v **2) / (pipe_diameter_co* rho_V)  # Vapor-only frictional pressure drop (Pa)

# Display results
#print(f"Liquid-only Frictional Pressure Drop (ΔP_fr,lo_co): {delta_P_fr_L_co:.13f} Pa")
#print(f"Vapor-only Frictional Pressure Drop (ΔP_fr,vo_co): {delta_P_fr_V_co:.13f} Pa")


######Note
#The Chisholm coefficient is determined experimentally and varies with the flow regime: (also mensioned in this paper DOI: http://dx.doi.org/10.29037/ajstd.55)
#C=5: For liquid-dominated flows.
#C=10: For gas-dominated flows.
#C=20: For transitional regimes.
#C=12: Commonly used in empirical correlations for two-phase flow when no specific data are available (In case of liquid flow is turbulent and Gas flow is turbulent too)
#C= 12  #The Chisholm coefficient - in case od laminer - turbulent Two phase flow  # I have this equation still up  #we have this equation up

# Calculate two-phase multipliers
#phi_v2 = 1 + C * X_tt + X_tt**2   #we have this equation up
#phi_l2 = 1 + C / X_tt + 1 / X_tt**2    #we have this equation up


# Define the frictional pressure drop for different Reynolds number regimes
if Re_l_co <= 4000:
    delta_P_co_fr = phi_v2 * delta_P_fr_V_co  # Replace delta_P_ri_fr_vo with the single-phase vapor frictional pressure drop
else:
    delta_P_co_fr = phi_l2 * delta_P_fr_L_co  # Replace delta_P_ri_fr_lo with the single-phase liquid frictional pressure drop

print(f"Frictional Pressure Drop (ΔP_co,fr): {delta_P_co_fr:.12f} Pa")
#_________________________________________________________#
##Total condenser pressure drop
delta_P_co_Total= delta_P_co_gr +delta_P_co_a +delta_P_co_fr

print(f"Total condenser pressure drop (ΔP_total): {delta_P_co_Total:.12f} Pa")

#__________________________________________________________________#
##downcomer pressure drop
#_________________________#
# Calculate ΔP_co,a (acceleration pressure drop-do)
#_________________________#

G_do = M_l/S_inner_downcomer     # Calculate G_ev (mass flux)
#x_ev_o = x_ev_i - (Phi_ev - mass_flow_rate_f * cp_l * (T_sat - T_ev_i)) / (mass_flow_rate_f * h_lv) # Calculate outlet vapor quality (x_ev_o)
#x_ev_o = Quality - (Q_in / (M_l* h_fg)) # Calculate outlet vapor quality (x_ev_o)

# Calculate ΔP_do,a (acceleration pressure drop)
term_in_do = (Quality_conden_out**2 / (rho_V * alpha)) + ((1 - Quality_conden_out)**2 / (rho_L * (1 - alpha)))
term_out_do= (Quality_evap_in**2 / (rho_V * alpha)) + ((1 - Quality_evap_in)**2 / (rho_L * (1 - alpha)))
delta_P_do_a = G_do**2 * (term_out_do - term_in_do)

# Display results
#print(f"Mass Flux (G_do): {G_do:.4f} kg/(m²·s)")
print("\n Downcomer pressure drop:")
print(f"Acceleration Pressure Drop (ΔP_do,a): {delta_P_do_a:.4f} Pa")


#_________________________#
# Calculate the gravity pressure drop (ΔP_do,gr)
#_________________________#

delta_P_do_gr = (alpha * rho_V + (1 - alpha) * rho_L) * g * L_do * math.sin(beta_do)
print(f"Gravity Pressure Drop (ΔP_do,gr): {delta_P_do_gr:.4f} Pa")

#_________________________#
# Calculate the friction pressure drop  (ΔP_do,fr)
#_________________________#

# Calculate Reynolds number for the liquid phase
Re_V_do= (4 * M_v) / (mu_V* math.pi * pipe_diameter_do)
Re_l_do = (4 * M_l) / (mu_L* math.pi * pipe_diameter_do)

# Calculate the friction factor (f_v_ri) of the riser based on the given conditions
if Re_V_do < 2300:
    f_V_do = 16 / Re_V_do
elif 2300 <= Re_V_do <= 20000:
    f_V_do = 0.079 / (Re_V_do**0.25)
else:  # Re_V_do > 20000
    f_V_do = 0.046 / (Re_V_do**0.2)

#print(f"f_V_do: {f_V_do:.4f} ")

# Calculate the friction factor (f_L_ri) of the riser based on the given conditions
if Re_l_do < 2300:
    f_L_do = 16 / Re_l_do
elif 2300 <= Re_l_do <= 20000:
    f_L_do = 0.079 / (Re_l_do**0.25)
else:  # Re_l > 20000
    f_L_do = 0.046 / (Re_l_do**0.2)
#print(f"f_L_do: {f_L_do:.4f} ")


# Calculate single-phase frictional pressure drops
delta_P_fr_L_do = (2 * L_do * f_L_do * M_v**2) / (pipe_diameter_do * rho_L)  # Liquid-only frictional pressure drop (Pa)
delta_P_fr_V_do = (2 * L_do * f_V_do *M_v **2) / (pipe_diameter_do* rho_V)  # Vapor-only frictional pressure drop (Pa)

# Display results
#print(f"Liquid-only Frictional Pressure Drop (ΔP_fr,lo_do): {delta_P_fr_L_do:.13f} Pa")
#print(f"Vapor-only Frictional Pressure Drop (ΔP_fr,vo_do): {delta_P_fr_V_do:.13f} Pa")


######Note
#The Chisholm coefficient is determined experimentally and varies with the flow regime: (also mensioned in this paper DOI: http://dx.doi.org/10.29037/ajstd.55)
#C=5: For liquid-dominated flows.
#C=10: For gas-dominated flows.
#C=20: For transitional regimes.
#C=12: Commonly used in empirical correlations for two-phase flow when no specific data are available (In case of liquid flow is turbulent and Gas flow is turbulent too)
#C= 12  #The Chisholm coefficient - in case od laminer - turbulent Two phase flow  # I have this equation still up  #we have this equation up

# Calculate two-phase multipliers
#phi_v2 = 1 + C * X_tt + X_tt**2   #we have this equation up
#phi_l2 = 1 + C / X_tt + 1 / X_tt**2    #we have this equation up


# Define the frictional pressure drop for different Reynolds number regimes
if Re_l_do <= 4000:
    delta_P_do_fr = phi_v2 * delta_P_fr_V_do  # Replace delta_P_ri_fr_vo with the single-phase vapor frictional pressure drop
else:
    delta_P_do_fr = phi_l2 * delta_P_fr_L_do  # Replace delta_P_ri_fr_lo with the single-phase liquid frictional pressure drop

print(f"Frictional Pressure Drop (ΔP_do,fr): {delta_P_do_fr:.12f} Pa")
#_________________________________________________________#
##Total downcomer pressure drop
delta_P_do_Total= delta_P_do_gr +delta_P_do_a +delta_P_do_fr

print(f"Total downcomer pressure drop (ΔP_total): {delta_P_do_Total:.12f} Pa")

#______________________________________________________________________________#
#Total system pressure drop
delta_P_system_Total= delta_P_ev_Total +delta_P_ri_Total+delta_P_co_Total+delta_P_do_Total
print(f"Total system pressure drop (ΔP_total): {delta_P_system_Total:.12f} Pa")
#______________________________________________________________________________#


#_________________________________________________________#
##Calculation of the Height water in the system of the system based on the Filling ration.
#_________________________#
print("\nHeight water:")
# we need to get the height of the water needed
rho_m= ((1-alpha)*rho_L)+ (alpha*rho_V)
#H_water= ((delta_P_ri_Total/g)+(rho_m*L_ri))/rho_L
H_water_in= delta_P_ri_Total/(g*rho_L)
H_water_op= H_water_in/(1-Quality)


#print(f"rho_m: {rho_m:.12f} kg/m^3")
print(f"InitialHeight water in the system: {H_water_in:.12f} m")
print(f"Operating Height water in the system: {H_water_op:.12f} m")


# Compute the left-hand side (alpha_min) based on the formula
delta_rho= rho_L- rho_V
check_1 = alpha-((1 - (H_water_op / L_ri)) / (delta_rho/ rho_L))
#print(f"delta_rho: {delta_rho:.12f} kg/m^3")

# Check if check 1 (greater than or equal to 0)
if check_1 >= 0:
    print("Condition one valid: It's valid.")
else:
    print("Condition one not satisfied: There was an error.")

# Compute the left-hand side (alpha_min) based on the formula
check2 =(H_water_op/L_ri) -(rho_m/rho_L)
# Check if acheck 2(greater than or equal to 0)
if check2 >= 0:
    print("Condition two valid: It's valid.")
else:
    print("Condition two not satisfied: There was an error.")

# Calcuate the filling ratio
V_H_water= S_inner_downcomer * H_water_op
V_system= (S_inner_evaporator* L_e)+(S_inner_riser* L_ri)+(S_inner_condenser* L_c)+(S_inner_downcomer* L_do)

FR= V_H_water/V_system
print(f"Filling ratio for to the whole system volume: {FR:.4f} ")


#_________________________________________________________#
#Heat_Transfer_correlations
#_________________________________________________________#

# Placeholder dictionary for calculated heat transfer coefficients
h_evaporator = {}
h_condenser = {}
#_________________________#

# Define empirical correlation functions for heat transfer coefficients (Evaporator)

def rohsenow():
    """ Rohsenow Correlation """
    C_sf = 0.0147   # Surface factor (example value, may need adjustment based on literature)
   # h_e = (heat_flux ** (2/3)) / (((C_sf * h_fg) / Cp_L) * (l_b/ (h_fg * mu_L)) ** 0.33 * Pr_L ** 1.7)
    h_e = ((Cp_L * heat_flux ** (2/3)) / (C_sf * h_fg)) * (l_b / (h_fg * mu_L)) ** (-0.33) * Pr_L ** (-1.7)
    h_evaporator["Rohsenow"] = h_e

def imura():
    """ Imura Correlation """
    h_e = 0.32 * ((rho_L ** 0.65 * k_L ** 0.3 * Cp_L ** 0.7 * g ** 0.2) /
                  (rho_V ** 0.25 * h_fg ** 0.4 * mu_L ** 0.1)) * ((P_sat / Patm) ** 0.3) * (heat_flux ** 0.4)
    h_evaporator["Imura"] = h_e

def shiraishi():
    """ Shiraishi Correlation """
   # h_e = 0.32 * ((rho_L ** 0.65 * k_L ** 0.3 * Cp_L ** 0.7 * g ** 0.2) /
   #               (rho_V ** 0.25 * h_fg ** 0.4 * mu_L ** 0.1)) * (P_sat / Patm) ** 0.23 * heat_flux ** 0.4
    h_e = 0.32 * ((rho_L ** 0.65 * k_L ** 0.3 * Cp_L ** 0.7 * g ** 0.2) /
                  (rho_V ** 0.25 * h_fg ** 0.4 * mu_L ** 0.1)) * ((P_sat / Patm) ** 0.23) * (heat_flux ** 0.4)

    h_evaporator["Shiraishi"] = h_e

def kutateladze():
    """ Kutateladze Correlation """
    h_e = 0.44 * (k_L / l_b) * (((1e-4 * heat_flux * P_sat) /
                                           (g * h_fg * rho_V * mu_L)) * (rho_L / (rho_L - rho_V))) ** 0.7 * Pr_L ** 0.35
    h_evaporator["Kutateladze"] = h_e

def labuntsov():
    """ Labuntsov Correlation """
    h_e = 0.075 * (1 + (10 * (rho_V / (rho_L - rho_V)) ** 0.67)) * ((k_L ** 2) /
           (nu_L * sigma * (T_working))) ** 0.33 * heat_flux ** 0.67 # according to the Baki 2017 and jolly and other sources The bT is in K.

    h_evaporator["Labuntsov"] = h_e

def kruzhilin():
    """ Kruzhilin Correlation """
  #  h_e = 0.082 * (k_L / l_b) * (((h_fg * heat_flux) /
      #     (g * (T_working + 273.15) * k_L)) * (rho_L / (rho_L - rho_V))) ** 0.7 * \
      #     (((T_working + 273.15) * Cp_L * (rho_L ** 2) / (h_fg ** 2 * rho_V * pipe_diameter_in ))) ** 0.33 * Pr_L ** (-0.45)   # I need to check if the temperature in C or in K
    h_e = 0.082 * (k_L / l_b) * (((h_fg * heat_flux) /
                                  (g * (T_working) * k_L)) * (rho_V / (rho_L - rho_V))) ** 0.7 * \
          ((T_working * Cp_L * sigma * rho_L) / ((h_fg ** 2) * (rho_V** 2) * l_b)) ** 0.33 * Pr_L ** (-0.45)
    h_evaporator["Kruzhilin"] = h_e

def cooper():
    """ Cooper Correlation """
    pr = P_sat / P_critical
    #h_e = 55 * pr ** 0.12 * (-np.log(pr)) ** (-0.55) * (molecular_weight_old) ** (-0.5) * heat_flux ** 0.67
    h_e = 55 * pr ** 0.12 * (-np.log10(pr)) ** (-0.55) * (molecular_weight) ** (-0.5) * heat_flux ** 0.667
    h_evaporator["Cooper"] = h_e

def louahlia_gualous():
    """ Louahlia-Gualous Correlation """
    pr = P_sat / P_critical
    #h_e = 7704 * (molecular_weight_old ** (-0.5)) * heat_flux ** 0.157 *(( pr ** 0.12 )/ ((-np.log10(pr)) ** 0.55))
    h_e = 7704 * (molecular_weight ** (-0.5)) * heat_flux ** 0.157 *(( pr ** 0.12 )/ (-np.log10(pr)))
    h_evaporator["Louahlia-Gualous"] = h_e

#_________________________#

# Define empirical correlation functions for heat transfer coefficients (Condenser)
def nusselt_theory():
    """ Nusselt Theory for Condenser """
    T_V = T_working  # Vapor temperature- as assumption of the vapor at the saturation vapor point
    T_C = T_condenser   # Condenser temperature
    L_C = L_c # Characteristic length as diameter
    h_nusselt = 0.943 * ((rho_L * (rho_L - rho_V) * g * k_L ** 3 *
                          (h_fg + 0.68 * Cp_L * (T_V - T_C))) /
                         (mu_L * (T_V - T_C) * L_C)) ** (1/4)
    h_condenser["Nusselt"] = h_nusselt

def rohsenow_modified():
    """ Rohsenow Modified Correlation """
    h_C = 1.509 * h_condenser["Nusselt"] * (P_sat / P_critical) ** 0.14
    h_condenser["Rohsenow Modified"] = h_C

#def gross():
#    """ Gross Correlation """
#
#    pr = P_sat / P_critical
#    f_enh = (1 - 0.63 * pr ** 3.3) ** (-1)
#    Re_max = 4Q/ (np.pi * pipe_diameter_in  * mu_L * h_fg)
#    V_L= Re_max*nu_L/pipe_diameter_in
#    L_star = (V_L**2 / (g * (rho_L/(rho_L - rho_V))))**(1/3)  # Calculate L*
#    nu_gross = ((0.925 * f_enh * Re_max ** (-1/3)) ** 2 + (0.044 * Pr_L ** (2/5) * Re_max ** (1/6)) ** 2) ** 0.5
#    h_condenser["Gross"] = nu_gross * k_L / L_star

def wang_ma():
    """ Wang and Ma Correlation """
    L_C = L_c    # Characteristic length
    r_i = pipe_diameter_in / 2  # Radius based on diameter
    h_C = h_condenser["Nusselt"] * (L_C / r_i) ** (np.cos(beta)/4) * (0.54 + (5.68e-3) * beta)
    h_condenser["Wang and Ma"] = h_C

def hussein():
    """ Hussein et al. Correlation """
    L_C = L_c   # Characteristic length
    d_i = pipe_diameter_in    # Inner diameter
    h_C = h_condenser["Nusselt"] * (L_C / d_i) ** ((1 / 4) * (np.cos(beta))**0.358) * (0.997 - 0.334 * (np.cos(beta)) ** 0.108)
    h_condenser["Hussein et al."] = h_C

def fiedler_auracher():
    """ Fiedler and Auracher Correlation """
    L_C = L_c   # Characteristic length
    r_i = pipe_diameter_in / 2  # Radius
    h_C = h_condenser["Nusselt"] * (L_C / r_i) ** (np.cos(beta)/4) * (0.125 + ((1.46e-2) * beta) - ((7.27e-5) * beta ** 2))
    h_condenser["Fiedler and Auracher"] = h_C

def hashimoto_kaminaga():
    """ Hashimoto and Kaminaga Correlation """
    Re_f = 4*Q_in / (np.pi * pipe_diameter_in  * mu_L * h_fg)
    h_C = 0.85 * Re_f ** 0.1 * np.exp((-0.000067 * rho_L / rho_V )- 0.6) * h_condenser["Nusselt"]

    h_condenser["Hashimoto and Kaminaga"] = h_C

def jouhara_robinson():
    """ Jouhara and Robinson Correlation """
    Re_f = 4 * Q_in / (np.pi * pipe_diameter_in  * mu_L * h_fg)
    h_C = 0.85 * Re_f ** 0.1 * np.exp(-0.000067 * rho_L / rho_V - 0.14) * h_condenser["Nusselt"]
    h_condenser["Jouhara and Robinson"] = h_C


#_________________________________________________________#

##Thermal_resistance and temperature
#call the requirements correlations
nusselt_theory()
imura()
jouhara_robinson()

h_e = h_evaporator["Imura"]
h_c = h_condenser["Jouhara and Robinson"]
#________________________#

###Loop_Thermosiphon
##Thermal resistance
# Evaporator thermal resistances
R_e_w = np.log(pipe_diameter_out / pipe_diameter_in) / (2 * np.pi * k_tube * L_e)
R_e_P = 1 / (h_e * np.pi * pipe_diameter_in * L_e)
# Condenser thermal resistances
R_c_w = np.log(pipe_diameter_out / pipe_diameter_in) / (2 * np.pi * k_tube * L_c)
R_c_P = 1 / (h_c * np.pi * pipe_diameter_in * L_c)
# Coolant-side convection resistance R_c_out is set in the Operating_point block.
# Total thermal resistance
R_tot_1 = R_e_w + R_e_P + R_c_w + R_c_P   # Evaporator outer wall to condenser outer wall
R_tot_2 = R_tot_1 + R_c_out               # Evaporator outer wall to coolant

#________________________#

#Temperature distribution
T_e_w_i= (Q_in *R_e_P)+T_working
T_e_w_o= (Q_in *R_e_w)+T_e_w_i

T_c_w_i= T_working - (Q_in*R_c_P)
T_c_w_o= T_c_w_i - (Q_in*R_c_w)
T_coolant_check = T_c_w_o - (Q_in*R_c_out)  # Must return the coolant temperature if the balance is closed


#________________________#

##Closed_pipe_Thermosiphon






#________________________#

#Output_Parameters






#_________________________________________________________#

#Results
# Calculate all heat transfer coefficients for evaporator
rohsenow()
imura()
shiraishi()
kutateladze()
labuntsov()
kruzhilin()
cooper()
louahlia_gualous()

# Calculate all heat transfer coefficients for condenser
nusselt_theory()
# Then calculate each of the additional correlations of the condenser
rohsenow_modified()
#gross()
wang_ma()
hussein()
fiedler_auracher()
hashimoto_kaminaga()
jouhara_robinson()

# Output the results

# Calculate and print critical diameters and merit number
print("\nCritical Diameters and Merit Number:")

print(f"Critical Minimum Diameter (d_crit_min): {d_crit_min:.6f} m")
print(f"Critical Maximum Diameter (d_crit_max): {d_crit_max:.6f} m")
print(f"Merit Number (M): {M:.6f} W/m^2")

#Heat transfer coefficients
print("Evaporator Heat Transfer Coefficients:")
for key, value in h_evaporator.items():
    print(f"{key}: {value:.2f} W/m^2.K")

print("\nCondenser Heat Transfer Coefficients:")
for key, value in h_condenser.items():
    print(f"{key}: {value:.2f} W/m^2.K")



print("\nThermal Resistances:")
print(f"R_e_w (Evaporator wall resistance): {R_e_w:.6f} K/W")
print(f"R_e_P (Evaporator heat transfer resistance): {R_e_P:.6f} K/W")
print(f"R_c_w (Condenser wall resistance): {R_c_w:.6f} K/W")
print(f"R_c_P (Condenser heat transfer resistance): {R_c_P:.6f} K/W")
print(f"R_c_out (Condenser coolant-side resistance): {R_c_out:.6f} K/W")
print(f"Total thermal resistance, evaporator wall to condenser wall (R_tot_1): {R_tot_1:.6f} K/W")
print(f"Total thermal resistance, evaporator wall to coolant (R_tot_2): {R_tot_2:.6f} K/W")



print("\ntemperatures:")
print(f"T_e_w_o (Evaporator wall outer temperature): {T_e_w_o -273.15:.6f} C")
print(f"T_e_w_i (Evaporator wall inner temperature): {T_e_w_i -273.15:.6f} C")
print(f"T_sat (Saturation temperature): {T_working -273.15:.6f} C")
print(f"T_c_w_i (Condenser wall inner temperature): {T_c_w_i -273.15:.6f} C")
print(f"T_c_w_o (Condenser wall outer temperature): {T_c_w_o -273.15:.6f} C")
print(f"T_coolant (Coolant temperature, from the network): {T_coolant_check -273.15:.6f} C")

# Check: the network from T_sat down to the coolant must give back the coolant temperature input.
if abs(T_coolant_check - T_coolant) < 0.01:
    print("Condenser energy balance closed: yes")
else:
    print(f"Condenser energy balance NOT closed: error {T_coolant_check - T_coolant:.3f} K")




#_________________________________________________________#
##Figure: temperatures on the loop (a new figure is saved on every run)
#_________________________________________________________#
import matplotlib.pyplot as plt
from matplotlib import colors
from matplotlib.cm import ScalarMappable
from matplotlib.patches import FancyBboxPatch


def to_C(T):
    return T - 273.15


temps_C = {
    "evap_out": to_C(T_e_w_o), "evap_in": to_C(T_e_w_i), "sat": to_C(T_working),
    "cond_in": to_C(T_c_w_i), "cond_out": to_C(T_c_w_o), "coolant": to_C(T_coolant),
}
norm = colors.Normalize(vmin=temps_C["coolant"], vmax=temps_C["evap_out"])
cmap = plt.get_cmap("coolwarm")


def temp_color(key, alpha=1.0):
    r, g_, b, _ = cmap(norm(temps_C[key]))
    return (r, g_, b, alpha)


def draw_table(ax, title, rows, header_color, highlight_row=None):
    """Draw a two-column table (quantity, value) on an empty axis."""
    ax.axis("off")
    ax.set_title(title, loc="left", fontweight="bold", fontsize=12)
    table = ax.table(cellText=[list(r) for r in rows], colLabels=["Quantity", "Value"],
                     cellLoc="left", colLoc="left", loc="upper center", colWidths=[0.62, 0.38])
    table.auto_set_font_size(False)
    table.set_fontsize(9)
    table.scale(1, 1.35)
    for (r, c), cell in table.get_celld().items():
        cell.set_edgecolor("#dee2e6")
        if r == 0:
            cell.set_facecolor(header_color)
            cell.set_text_props(fontweight="bold")
        elif r == highlight_row:
            cell.set_facecolor("#ffe3e3")
    return table


if d_crit_min <= pipe_diameter_in <= d_crit_max:
    regime = "two-phase flow"
elif pipe_diameter_in > d_crit_max:
    regime = "pool boiling"
else:
    regime = "no flow"
balance_closed = abs(T_coolant_check - T_coolant) < 0.01

fig = plt.figure(figsize=(20, 9.5))
fig.suptitle(f"TPCT pre-model  |  run {run_time.strftime('%Y-%m-%d %H:%M:%S')}", fontsize=15, fontweight="bold")
grid = fig.add_gridspec(2, 3, width_ratios=[1.45, 1, 1], height_ratios=[1, 1.15], wspace=0.1, hspace=0.35)
ax_loop = fig.add_subplot(grid[:, 0])     # (a) loop, full height on the left
ax_prof = fig.add_subplot(grid[0, 1:])    # (b) temperature profile, top right
ax_in = fig.add_subplot(grid[1, 1])       # (c) inputs table
ax_res = fig.add_subplot(grid[1, 2])      # (d) results table

# ---------- (a) the loop with its temperatures ----------
ax = ax_loop
ax.set_xlim(0, 10)
ax.set_ylim(0, 8.2)
ax.set_aspect("equal")
ax.set_anchor("N")   # keep the loop at the top, level with panel (b)
ax.axis("off")
ax.set_title("(a) Loop temperatures", loc="left", fontweight="bold", fontsize=12)

xl, xr, yb, yt = 2.0, 8.0, 1.9, 6.0   # loop corners (schematic, not to scale)
ym = 0.5 * (yb + yt)
box = dict(boxstyle="round,pad=0.4", fc="white", ec="#adb5bd", lw=1)

# coolant jacket around the condenser
ax.add_patch(FancyBboxPatch((3.1, yt - 0.38), 3.8, 0.76, boxstyle="round,pad=0.02,rounding_size=0.15",
                            fc=temp_color("coolant", 0.55), ec="#1c4f8a", lw=1.5, zorder=1))
# unheated pipe (riser, downcomer, connections): grey, the model does not resolve their wall temperature
pipe = dict(color="#adb5bd", lw=12, solid_capstyle="round", zorder=2)
ax.plot([xl, xl, xr, xr, xl], [yb, yt, yt, yb, yb], **pipe)
# evaporator and condenser, coloured by their wall temperature
ax.plot([3.0, 7.0], [yb, yb], color=temp_color("evap_out"), lw=20, solid_capstyle="butt", zorder=3)
ax.plot([3.4, 6.6], [yt, yt], color=temp_color("cond_in"), lw=20, solid_capstyle="butt", zorder=3)

# flow direction
flow = dict(arrowstyle="-|>", color="#212529", lw=2, mutation_scale=22)
ax.annotate("", xy=(7.75, yb), xytext=(7.2, yb), arrowprops=flow, zorder=5)
ax.annotate("", xy=(xr, ym + 0.45), xytext=(xr, ym - 0.35), arrowprops=flow, zorder=5)
ax.annotate("", xy=(2.45, yt), xytext=(3.05, yt), arrowprops=flow, zorder=5)
ax.annotate("", xy=(xl, ym - 0.45), xytext=(xl, ym + 0.35), arrowprops=flow, zorder=5)

# heat in (bottom) and heat out to the coolant (top)
for x in (3.5, 4.5, 5.5, 6.5):
    ax.annotate("", xy=(x, yb - 0.35), xytext=(x, yb - 1.15),
                arrowprops=dict(arrowstyle="-|>", color="#d9480f", lw=2.2, mutation_scale=18))
ax.text(5, yb - 1.5, f"Heat input  $Q_{{in}}$ = {Q_in:.0f} W", ha="center", va="center", fontsize=11, color="#d9480f")
for x in (4.0, 5.0, 6.0):
    ax.annotate("", xy=(x, yt + 1.15), xytext=(x, yt + 0.45),
                arrowprops=dict(arrowstyle="-|>", color="#1c7ed6", lw=2.2, mutation_scale=18))
ax.text(5, yt + 1.6, f"Coolant  {temps_C['coolant']:.1f} °C,  h = {h_coolant:.0f} W/m²K",
        ha="center", va="center", fontsize=11, color="#1c4f8a", bbox=box)

# temperature labels
ax.text(5, yt - 0.92, f"Condenser wall\ninner {temps_C['cond_in']:.1f} °C   |   outer {temps_C['cond_out']:.1f} °C",
        ha="center", va="center", fontsize=10.5, bbox=dict(box, ec=temp_color("cond_in")))
ax.text(5, ym, f"Vapour (saturated)\n$T_{{sat}}$ = {temps_C['sat']:.1f} °C\n$P_{{sat}}$ = {P_sat / 1000:.1f} kPa",
        ha="center", va="center", fontsize=12, fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.5", fc=temp_color("sat", 0.25), ec=temp_color("sat"), lw=1.5))
ax.text(5, yb + 0.92, f"Evaporator wall\ninner {temps_C['evap_in']:.1f} °C   |   outer {temps_C['evap_out']:.1f} °C",
        ha="center", va="center", fontsize=10.5, bbox=dict(box, ec=temp_color("evap_out")))
ax.text(xr + 0.35, ym, "Riser\n(two-phase, up)", ha="left", va="center", fontsize=10)
ax.text(xl - 0.35, ym, "Downcomer\n(liquid, down)", ha="right", va="center", fontsize=10)

cbar_ax = ax_loop.inset_axes([0.15, -0.03, 0.7, 0.03])   # colour bar just under the loop drawing
cbar = fig.colorbar(ScalarMappable(norm=norm, cmap=cmap), cax=cbar_ax, orientation="horizontal")
cbar.set_label("Wall / fluid temperature (°C)")

# ---------- (b) temperature along the heat path ----------
ax = ax_prof
keys = ["evap_out", "evap_in", "sat", "cond_in", "cond_out", "coolant"]
names = ["Evaporator\nwall, outer", "Evaporator\nwall, inner", "Vapour\n$T_{sat}$",
         "Condenser\nwall, inner", "Condenser\nwall, outer", "Coolant"]
vals = [temps_C[k] for k in keys]
xs = np.arange(len(vals))
ax.plot(xs, vals, "-", color="#868e96", lw=1.5, zorder=1)
ax.scatter(xs, vals, c=[temp_color(k) for k in keys], s=110, edgecolor="#212529", zorder=2)
y_low, y_high = min(vals) - 14, max(vals) + 8
for xi, v in zip(xs, vals):
    ax.annotate(f"{v:.1f} °C", (xi, v), textcoords="offset points", xytext=(0, 11), ha="center",
                fontsize=9, fontweight="bold", zorder=3,
                bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.9))
# temperature drop across each resistance, written along the bottom between the two nodes
steps = ["$R_{e,w}$", "$R_{e,P}$", "$R_{c,P}$", "$R_{c,w}$", "$R_{c,out}$"]
for i, step in enumerate(steps):
    ax.text(i + 0.5, y_low + 0.04 * (y_high - y_low), f"{step}\nΔT = {vals[i] - vals[i + 1]:.1f} K",
            ha="center", va="bottom", fontsize=8, color="#495057")
ax.set_xticks(xs)
ax.set_xticklabels(names, fontsize=8.5)
ax.set_ylabel("Temperature (°C)")
ax.set_xlim(-0.5, len(vals) - 0.5)
ax.set_ylim(y_low, y_high)
ax.grid(axis="y", alpha=0.3)
ax.set_title(f"(b) Temperature along the heat path  (Q = {Q_in:.0f} W)", loc="left", fontweight="bold", fontsize=12)

# ---------- (c) input data ----------
input_rows = [
    ("Working fluid", fluid),
    ("Heat load  Q_in", f"{Q_in:.0f} W"),
    ("Coolant temperature", f"{temps_C['coolant']:.1f} °C"),
    ("Coolant-side HTC", f"{h_coolant:.0f} W/m²K"),
    ("Evaporator inner diameter", f"{pipe_diameter_in * 1e3:.1f} mm"),
    ("Riser / condenser / downcomer D", f"{pipe_diameter_ri * 1e3:.1f} / {pipe_diameter_co * 1e3:.1f} / {pipe_diameter_do * 1e3:.1f} mm"),
    ("Wall thickness", f"{pipe_thickness * 1e3:.1f} mm"),
    ("Evaporator length  L_e", f"{L_e * 1e3:.0f} mm"),
    ("Condenser length  L_c", f"{L_c * 1e3:.0f} mm"),
    ("Riser / downcomer length", f"{L_ri * 1e3:.0f} / {L_do * 1e3:.0f} mm"),
    ("Tube conductivity  k_tube", f"{k_tube:.0f} W/mK"),
    ("Chisholm coefficient  C", f"{C}"),
]
draw_table(ax_in, "(c) Input data", input_rows, header_color="#dbe4ff")

# ---------- (d) results ----------
result_rows = [
    ("Saturation temperature  T_sat", f"{temps_C['sat']:.2f} °C"),
    ("Saturation pressure  P_sat", f"{P_sat / 1000:.2f} kPa"),
    ("Flow regime (critical diameters)", regime),
    ("Vapour quality / void fraction", f"{Quality:.3f} / {alpha:.3f}"),
    ("Evaporator HTC (Imura)", f"{h_e:.0f} W/m²K"),
    ("Condenser HTC (Jouhara-Robinson)", f"{h_c:.0f} W/m²K"),
    ("Evaporator wall, outer", f"{temps_C['evap_out']:.2f} °C"),
    ("Condenser wall, inner", f"{temps_C['cond_in']:.2f} °C"),
    ("Total resistance  R_tot_2", f"{R_tot_2:.4f} K/W"),
    ("Filling ratio", f"{FR:.3f}"),
    ("Total loop pressure drop", f"{delta_P_system_Total:.1f} Pa"),
    ("Energy balance closed", "yes" if balance_closed else "NO - check inputs"),
]
draw_table(ax_res, "(d) Results", result_rows, header_color="#d3f9d8",
           highlight_row=None if balance_closed else len(result_rows))

fig.text(0.01, 0.01, f"Saved as TPCT_runs/{fig_path.name}", fontsize=8, color="#868e96")
fig.savefig(fig_path, dpi=150, bbox_inches="tight")
print(f"\nFigure saved: {fig_path}")
print(f"Log saved:    {log_path}")

# Stop copying the console to the log, then open the figure window.
sys.stdout = _console
_log_file.close()
plt.show()
