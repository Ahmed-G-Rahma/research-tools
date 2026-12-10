# research-tools

Small tools I use in my daily research on two-phase flow and thermosyphons.
I wrote them with help from large language models (LLMs), to make repeated steps faster and semi-automated.

| File | What it does |
|---|---|
| `tpct_model.py` | **TPCT pre-model (trial, 09/2024).** Low-fidelity design model of a two-phase thermosyphon loop: operating pressure, pressure drops, filling ratio, heat-transfer coefficients and wall temperatures. Every run draws the temperatures on a figure and saves a new copy. [Details](#tpct-pre-model-trial-version) |
| `wavelet_scalogram.py` | Wavelet (CWT) time–frequency map of a signal, such as pressure at a CFD monitor point, showing **when** each frequency appears. [Details](#wavelet-scalogram) |
| `collect_spatiotemporal_data.py` | Merges one CSV file per time step (position and value) into one table of position against time, plus a transposed copy. |
| `psd_dominant_frequencies.py` | Reads a power spectrum (PSD) from Excel, finds the dominant low frequencies and tests whether other peaks are harmonics. Saves a plot and prints a report. |
| `pdf_merger_compressor.py` | Small window app: merges PDF files and compresses them to a chosen file size. |
| `poster_pptx_to_pdf.py` | Exports an A0 PowerPoint poster to a full-quality PDF with LibreOffice, without a paid licence. |

---

## TPCT pre-model (trial version)

*First written 09/2024. Updated 12/2026 so that the operating pressure is solved instead of guessed.*

Before building a thermosyphon or running CFD, I need quick answers. Will this pipe diameter give two-phase flow? How much liquid should I fill? What pressure will the loop run at, and how hot will the heated wall get? This script answers them in about a second from the heat load, the geometry, the working fluid and the coolant.

![TPCT loop and thermal-resistance network](docs/tpct_schematic.svg)

### How it works

1. **Operating point.** The saturation temperature is **not** an input. In a real loop the pressure rises until the condenser can reject all the heat into the coolant. The model does the same: it searches (by bisection) for the T<sub>sat</sub> at which the chain of resistances in panel (b), from the vapour to the coolant, carries exactly Q. P<sub>sat</sub> then follows from T<sub>sat</sub>.
2. **Fluid properties** at P<sub>sat</sub> from [CoolProp](http://www.coolprop.org/). Any CoolProp fluid works: water, ethanol, methanol, …
3. **Can it boil in two-phase flow?** Critical diameters from the capillary length (2 l<sub>b</sub> < D < 19 l<sub>b</sub>) and the fluid merit number.
4. **Vapour quality and void fraction.**
5. **Pressure drop** in the evaporator, riser, condenser and downcomer, each split into acceleration, gravity and friction parts. The friction part uses the Lockhart–Martinelli parameter with Chisholm two-phase multipliers.
6. **Liquid height and filling ratio**, with two checks that the loop can circulate.
7. **Heat-transfer coefficients**: 8 boiling correlations for the evaporator and 7 condensation correlations for the condenser, printed side by side.
8. **Thermal-resistance network** and the wall temperatures, from the evaporator wall to the coolant. The script then checks that the network returns the coolant temperature, so the energy balance is closed.
9. **Figure.** A window opens with the temperatures drawn on the loop, the temperature drop along the heat path, and a table of the inputs and main results.

| Evaporator (nucleate boiling) | Condenser (film condensation) |
|---|---|
| Rohsenow | Nusselt theory |
| Imura *(used in the network)* | Rohsenow (modified) |
| Shiraishi | Wang & Ma |
| Kutateladze | Hussein et al. |
| Labuntsov | Fiedler & Auracher |
| Kruzhilin | Hashimoto & Kaminaga |
| Cooper | Jouhara & Robinson *(used in the network)* |
| Louahlia-Gualous | |

### Run

Edit the `Inlet_Parameters` block at the top of `tpct_model.py`: the heat load, the coolant temperature `T_coolant`, the coolant-side coefficient `h_coolant`, and the diameter, length and angle of each section. Then:

```bash
python tpct_model.py
```

Every run opens this figure and saves a **new** copy in a `TPCT_runs` folder next to the script, named by date and time (for example `TPCT_run_2026-12-10_17-30-40.png`), together with a `.txt` log of the full console output. Nothing is overwritten, so runs with different inputs can be compared later.

![Figure from one run of the TPCT pre-model](docs/tpct_run_example.png)

*(a) The loop, with the evaporator and condenser coloured by wall temperature. (b) The temperature along the heat path and the drop across each resistance. (c) The inputs and main results.*

Console output with the default inputs (water, 700 W, coolant at 25 °C, h<sub>coolant</sub> = 15 kW/m²K):

```
Operating point (condenser energy balance):
Condenser inner wall temperature: 33.89 C
Saturation temperature: 60.64 C, saturation pressure: 20540.7 Pa
...
Filling ratio for to the whole system volume: 0.2118
...
T_e_w_o (Evaporator wall outer temperature): 67.174573 C
T_sat (Saturation temperature): 60.635791 C
T_c_w_i (Condenser wall inner temperature): 33.891632 C
T_coolant (Coolant temperature, from the network): 25.000000 C
Condenser energy balance closed: yes
```

### Assumptions and limits of this trial version

- Steady state, with one saturation state for the whole loop.
- The vapour quality goes from 0 to 1 in the evaporator and from 1 to 0 in the condenser (Fig. 4b/e in [Applied Energy, 2020](https://doi.org/10.1016/j.apenergy.2020.115885)). The Chisholm coefficient is C = 12 ([ref](http://dx.doi.org/10.29037/ajstd.55)).
- The operating point uses Jouhara & Robinson for condensation. The other condenser correlations are printed for comparison only.
- `h_coolant` is an input. Estimate it from the coolant flow first, for example with a Gnielinski correlation.
- The condenser resistances use the evaporator inner diameter, not the condenser diameter.
- In the friction terms, the single-phase pressure drops use the mass flow rate where the mass flux is needed, so friction is strongly under-predicted. This will be corrected in the next version.

---

## Wavelet scalogram

A pressure signal from a thermosyphon is not steady. Geyser boiling, for example, comes in bursts. An FFT tells you which frequencies are in the signal but not **when** they happen. A continuous wavelet transform (CWT) answers both, so you can see an event start, change frequency and stop.

![Example scalogram of a synthetic test signal](docs/scalogram_example.png)

*Example made from a synthetic test signal ([`examples/synthetic_pressure_signal.csv`](examples/synthetic_pressure_signal.csv)): a constant 20 kPa offset plus a 0.5 Hz oscillation all the time, a short 5 Hz burst around t = 12 s, and a sweep from 2 to 10 Hz between 22 and 34 s. All three appear at their true frequency and time.*

### Run

Input: a CSV file with time [s] in the first column and the signal in the second. Header lines are skipped.

```bash
python wavelet_scalogram.py examples/synthetic_pressure_signal.csv --save scalogram.png
```

| Option | Meaning |
|---|---|
| `--max-scale` | Largest wavelet scale (default 200). The lowest frequency shown is 1 / (max-scale × time step). |
| `--wavelet` | PyWavelets wavelet name (default `cmor1.5-1.0`, a complex Morlet). |
| `--save` | Save the figure to a file instead of opening a window. |

### Good to know

- **The mean is removed first.** A large constant offset, such as an absolute pressure, creates strong artefacts at both ends of the record that hide the real oscillations.
- **The frequency axis is logarithmic, and every row is drawn at its true frequency.** Frequency is proportional to 1/scale, so the rows are not evenly spaced. My first version drew them with `imshow`, which spaces them evenly and puts a 5 Hz signal at about 48 Hz. `pcolormesh` fixes this.
- Close to the start and the end of the record, the low frequencies are less reliable (the "cone of influence").

---

## Use

The two tools above take their inputs as described in their sections. For the other scripts, set the file or folder path at the top of each script, then run it with Python 3.

Requirements: `pandas`, `numpy`, `scipy`, `matplotlib`, `openpyxl`, `pypdf`, `pillow`, `CoolProp`, `PyWavelets`. The poster script needs LibreOffice.

Ahmed G. Rahma, https://ahmed-g-rahma.github.io/
