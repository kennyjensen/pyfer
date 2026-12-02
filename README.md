# Pyfer

Pyfer is an independent, MIT-licensed Python implementation of frequency-domain system identification. It reads sampled time histories, estimates and conditions frequency responses, fits continuous-time transfer-function and state-space models, and compares predicted motion against independent measurements.

The compatibility target is the public WINTEL 4.2 manual and the documented NASA Ames CIFER–MATLAB case interface. Release 0.3.0 implements the six main analyses, project selection, selected MATLAB-style calls and exchange formats, and numerical and reporting utilities. It has been compared with NASA XV-15 measurements, published CIFER 6.3 results for the Stanford P1 vehicle, NASA Langley’s longitudinal sweeps, and Lawler et al.’s heave and sensor results. [CIFER Software User’s Manual, §§1–5](https://casalcorp.com/images/CIFER_Users_Manual_V4-2-00_part_one_.pdf) · [CIFER–MATLAB Interfaces, appendices B–I](https://manualzilla.com/doc/5865064/cifer---matlab-interfaces--development-and-application)

## Browser workbench

The JavaScript and WebAssembly workbench runs Pyfer locally in a browser. Open a bundled case, import your project, or select input and output channels from a CIFERTEXT record. The separate `web/` directory contains the UI, static build, and GitHub Pages instructions. [Workbench guide](web/README.md)

## Run the XV-15 examples

From the source distribution, with Python 3.10 or later installed, run the following commands. NumPy and SciPy are the runtime dependencies. Matplotlib supports the optional comparison figure and QPLOT.

```sh
python -m pip install '.[plots]'
pyfer FRESPID examples/xv15/roll.json
pyfer COMPOSITE examples/xv15/roll.json
pyfer NAVFIT examples/xv15/hover.json
pyfer DERIVID examples/xv15/hover.json
pyfer VERIFY examples/xv15/hover.json
python examples/xv15/validation.py
python -m unittest discover -s tests -v
```

Each command prints the paths to its results. The examples write beneath `examples/xv15/results/`. The comparison script produces `validation.png`. To update existing 0.2.0 cases, rerun FRESPID and the stages that use its spectra, then rerun VERIFY for the corrected fractional-delay calculation. The source distribution includes the examples, flight-figure transcriptions, and tests. The wheel installs the Python library and CLI.

## Interfaces

Running `pyfer` opens the numbered terminal menu. The core entries are 1 FRESPID, 2 MISOSA, 3 COMPOSITE, 4 DERIVID, 5 VERIFY, and 6 NAVFIT. Selecting a main program opens a saved case or prompts for a new one. The line-oriented editor accepts event, channel, conditioning, model, and window settings. Return at the main prompt exits. For batch use, pass the program name or number followed by a JSON case file. Paths in the case are relative to that file. A case name can also resolve to a JSON file in `PYFER_DATABASE` or a saved legacy-interface case for programs 1–3.

| Program | Implemented behavior |
| --- | --- |
| FRESPID | Read and scale channels, select event intervals, optionally low-pass and resample, remove each record’s linear trend, concatenate, apply overlapping Hann windows, compute the full one-sided spectral matrix, ordinary transfer functions, coherence and relative random error. Supports FFT bins or a chirp-Z band per window. |
| MISOSA | Remove secondary-input contributions to a primary input/output pair using the Schur complement. Output includes conditioned spectra, transfer function and partial coherence. Rank-deficient bins yield missing estimates. |
| COMPOSITE | Merge window spectra on their union frequency grid. The normalized least-squares objective includes input and output power, real and imaginary cross-power, and coherence. Result spectra obey the coherence bound. |
| DERIVID | Fit shared parameters across measured input/output paths using descriptor matrices, derivative observers, direct feedthrough, and per-path delay. Supports rational sensor filters per path, fixed and derived parameters, bounds, algebraic equalities and inequalities, coherence-weighted per-response costs, Cramér–Rao and insensitivity estimates from local curvature, and iterative removal and refitting of selected derivatives. |
| VERIFY | Simulate the independent input using first-order hold. Select model observers, condition the record and report measured and predicted samples, per-output RMSE, weighted RMS and Theil coefficient. Optionally estimate selected initial states, state-equation biases and output offsets. |
| NAVFIT | Fit low-order polynomials to measured responses or a higher-order polynomial or descriptor model on a chosen band. Supports fixed coefficients, integrators, fixed or estimated delay, coherence selection, resampling and weighting. |

The terminal includes 7 RMS, 8 stability margins, attitude bandwidth and phase delay, 9 response arithmetic, 12 case listing, 15 ASCII import, 16 project selection, 17 project creation, 18 response search, 19 QPLOT, and 20 ASCII print. Results utilities include 31–32 DERIVID/VERIFY overlays and 33–34 tabular comparisons for up to five cases, 35 printable results, 36 response-array overlays, 37 LaTeX matrix tables, 38 eigenvalues with optional eigenvectors, and 39 parameter dump to CSV. Utilities 31–34 and 39 also accept a case name in the active result store. For example, after running the roll example, execute these commands from the `examples/xv15` directory.

```sh
pyfer SEARCH 'XVROLL_COM_*'
pyfer QPLOT roll.png XVROLL_COM_AB000_NAIL_P
pyfer RMS XVROLL_FRE_A0000_NAIL_P OUTPUT
```

### Project selection

Menu 17 creates and selects a named project. Menu 16 activates a previously saved project. `DEFLOC` locates the active `SIFDEF` file and defaults to the working directory. For a single command, use `pyfer --sifdef /path/to/SIFDEF.P1.sweep PROGRAM ...`. In Python, use `with pyfer.use_sifdef(path):`. An explicit case `results` directory overrides the project destination for that case.

```sh
pyfer 17 P1 sweep /data/vehicle-db /data/time-histories
pyfer 16 SIFDEF.P1.sweep
pyfer 33 P1
pyfer 32 P1 verification.png
```

The parser reads simple shell assignments, optional `export`, quotes and variable references. It reads `ARCRFT`, `ANALYSIS`, `LOGDEF`, `THLOC`, `BATDIR` and `PLTDIR`. Named projects for one aircraft share the native case and response store at `LOGDEF/.pyfer/ARCRFT`, and may use different time-history directories. Pyfer also recognizes an existing `LOGDEF/.open-cifer/ARCRFT` store when that aircraft has no `.pyfer` store. Plot utilities 31 and 32 resolve relative targets under `PLTDIR`. [Installation guide, Appendix B](https://casalcorp.com/images/CIFER_IGRN_V4-1-00_OCT04_.pdf)

### Model fitting and verification

- A DERIVID case weights its selected response paths equally. Each path cost is 20 times the mean of its weighted squared dB error plus 0.01745 times its weighted squared phase error in degrees. Set `coherence_weight` to `true` to use the published coherence weight `(1.58 * (1 - exp(-coherence)))**2`. The default is unit weighting for compatibility with existing cases and magnitude/phase-only exports. `phase_scale` can override the phase factor. Set `log_points` in each observation to resample over its selected frequency band. [NASA frequency-domain identification equations 4–6](https://ntrs.nasa.gov/api/citations/20250010356/downloads/In_flight_Aagren.pdf#page=8)
- DERIVID saves the per-path cost and curves, Jacobian rank, Cramér–Rao bounds and insensitivities. A singular parameter fit gives undefined Cramér–Rao bounds. An estimate of zero has undefined percentage accuracy. To try fixing selected derivatives and refitting, add e.g. `"reduction": {"candidates": {"Yp": 0, "Lp": 0}, "insensitivity_percent": 10, "max_cost_increase": 2}`. Each accepted fit must stay within the absolute cost budget relative to the original fit. `reduction_steps` records every attempted fix. [Model structure determination](https://rosap.ntl.bts.gov/view/dot/12941/dot_12941_DS1.pdf#page=16)
- For NAVFIT model reduction, set `navfit.source_model` to a polynomial or state-space model object, or its JSON filename, and supply a positive `band` in rad/s. Optional `output` and `control` select a state-space path. `fixed_numerator` and `fixed_denominator` contain zero-based coefficient indices in descending powers. The denominator is normalized to monic form. For example, `"denominator": [1, 1, 0], "fixed_denominator": [2]` preserves an integrator.
- VERIFY's `model_outputs` selects zero-based observer indices corresponding to measured `outputs`. The per-observer `weights` scale errors for bias fitting and the aggregate metrics. Jrms is the norm of the weighted error divided by the square root of the total scalar sample count. The Theil coefficient divides that norm by the sum of the weighted measured and predicted norms, and is undefined when both vanish. [Verification equations B7–B11](https://files01.core.ac.uk/download/pdf/76353283.pdf#page=98)
- Utility 8 reports gain and phase margins, the −135° phase and 6 dB gain bandwidth candidates, and phase delay at twice the −180° crossing. Missing frequency coverage gives an undefined delay. Multiple measured crossings are retained. [ADS-33E-PRF, bandwidth definitions](https://www.avmc.army.mil/Portals/51/Documents/TechData%20PDF/ads33.pdf#page=89)

### Python case calls

The `pyfer.legacy` module supports saved spectral cases with the documented open (1), save (2), and run (3) conventions. It accepts dictionaries, case names, and field/value pairs. This example runs against the bundled digitized roll sweep when executed in `examples/xv15`.

```python
from pyfer.legacy import frespid, composite, getfr

case = frespid()
case.update(casename="ROLL", controls=["NAIL"], outputs=["P"],
            source=5, thfile=["roll_sweep.ct"], winlen=[40, 60],
            minfft=[0.2, 0.2], maxfft=[1, 1], winoutpt=[49, 49])
frespid(case, 2)
frespid("ROLL", 3)
combined = composite()
combined.update(casename="ROLL", casein="ROLL", inpgm="FRE",
                controls=["NAIL"], outputs=["P"])
composite(combined, 3)
omega, db, phase, coh, gxx, gyy, gxy, real, imag, error = getfr("ROLL_COM_AB000_NAIL_P")
```

Case definitions are saved under `PYFER_DATABASE/cases` (default current directory). The default result directory for these calls is `PYFER_DATABASE/results`. Set `PYFER_RESULTS` to point the reader, utilities and writers at another result directory. The previous `CIFER_DATABASE` and `CIFER_RESULTS` variables also work. Each `PYFER_` setting takes precedence over its older counterpart. `casein` selects an upstream archive and `caseout` changes the response prefix. FRESPID and MISOSA save their numerical stage outputs as NumPy archives. COMPOSITE reads the selected FRE or MIS result. Rerun downstream stages after recalculating a source.

`pyfer.legacy.cifrms` accepts a settings dictionary or field/value arguments, selects input or output spectral density, and supports a frequency band, powers of s and fractional RMS targets.

`pyfer.legacy.cifarith` supports field/value and dictionary calls with the two input responses, scale factors, powers of s, arithmetic operation, frequency range, number of points, optional coherence from the first response, and file or database I/O. For example, `cifarith(0, "names", ["A", "B"], "op", "/", "outname", "RATIO")` writes 1,000 points on the common band. With `unit="Hz"` the requested limits are in Hz. Persisted frequency axes follow the native rad/s convention.

`pyfer.legacy.caselist(pgm)` lists native records by the interface’s program codes. Codes 1–4 select the spectral or DERIVID cases, 11 selects VERIFY cases, 12–13 select saved model results and 14 selects frequency responses. Codes 5–10 yield empty lists because the native case format stores models and matrices inline. The same lookup is available under `pyfer 12 PROGRAM_CODE`. [CIFER–MATLAB Interfaces, appendices E and G](https://manualzilla.com/doc/5865064/cifer---matlab-interfaces--development-and-application)

For array-oriented use, import `frespid`, `misosa`, `composite`, `navfit`, `derivid`, and `verify` from `pyfer`. The numerical API accepts zero-based channel indices or explicitly named history channels. See the tests for a correlated two-input example and a delayed, multiple-output descriptor fit.

### Files and units

- Time histories support CIFERTEXT (Type 5), CTDIF (Type 8), classic MATLAB MAT files with a time vector, and Type 1 single-precision Fortran sequential records with four-byte record markers in either byte order. Type 1 resolves `THLOC/F<flight>/E<event>/<channel>E<event>.<flight>`. The sample period is in seconds. CTDIF can use a time channel or an explicit sample period.
- The response key follows `CASE_PGM_WINDOWS_INPUT_OUTPUT`. The ASCII writer emits a description followed by ten columns in the manual’s order. This implementation uses rad/s, dB, degrees, magnitude-squared coherence, one-sided linear power densities per Hz, cross-power modulus per Hz, real and imaginary transfer components, and fractional relative error. The ASCII reader accepts Fortran D exponents. Interoperability with a particular vendor export should be checked using that installation’s scaling conventions.
- State-space models use `M xdot = F x + G u` and `y = H x + Hdot xdot + D u`. Matrix entries that are strings in a DERIVID case share the parameter of that name. Time verification requires a nonsingular M. Tau is an output-by-input matrix in seconds. VERIFY evaluates the continuous-time forced response at fractional delays and assumes zero input perturbation before the record starts.
- Window lengths and time delays use seconds. Spectral bands use rad/s. Low-pass and resampling settings use Hz. Low-pass conditioning uses a zero-phase fourth-order Butterworth design. Composite spectra use the published random-error weighting and coherence objective. Effective averages use the overlap correlation of the actual tapers. [FitlabGui, §3, Eqs. 17–18](https://dspace-erf.nlr.nl/server/api/core/bitstreams/3d74f86d-d740-4b4b-831d-6ad374d0ae55/content)

## Sensor models and DERIVID constraints

Place continuous-time sensor filters in `model.sensors`. Each record takes a zero-based `output`, an optional zero-based `control`, and real numerator and denominator coefficients in descending powers of s. The filter multiplies the complete transfer path, including derivative observations and direct feedthrough. Omitting `control` applies the filter to the whole output. A path-specific entry overrides the output-wide filter. Unspecified paths have unity gain. DERIVID, NAVFIT model reduction, VERIFY, and saved model results use the same filters. Lawler et al. illustrate a single lag-lead filter tied across four paths. [CIFER manual, DERIVID and VERIFY screens](https://casalcorp.com/images/CIFER_Users_Manual_V4-2-00_part_one_.pdf#page=18) · [Lawler et al., Eq. 33 and Table 13](https://www.sjsu.edu/researchfoundation/docs/AIAA_2006_Lawler.pdf#page=23)

The following DERIVID fields describe a second-order, unit-DC-gain sensor shared by two observers. The named constants and formulas can also appear in the descriptor, observation, feedthrough and delay matrices.

```json
{
  "parameters": ["wn", "zeta"],
  "initial": [4, 0.5],
  "bounds": [[0.1, 0.01], [30, 2]],
  "constraints": {"d0": "wn^2", "d1": "2*zeta*wn", "n0": "d0"},
  "relations": ["d1 <= 10"],
  "model": {
    "F": [[-1]], "G": [[1]], "H": [[1], [2]], "D": [[0], [0]],
    "sensors": [
      {"output": 0, "numerator": ["n0"], "denominator": [1, "d1", "d0"]},
      {"output": 1, "numerator": ["n0"], "denominator": [1, "d1", "d0"]}
    ]
  }
}
```

- **Fixed and related coefficients.** Use numbers for fixed matrix entries, reuse a name to tie entries, or give a named constant or formula in `constraints`. List only independent parameters in `parameters`, `initial` and `bounds`. A bound can be `null` for an open end. Equal lower and upper bounds fix the parameter at its initial value. Derived quantities are evaluated in dependency order at every trial, including refits after structure reduction. Results record independent and derived values.
- **Flexible constraints.** Formulas accept parentheses, arithmetic, powers (`^` or `**`), `sqrt`, `exp`, `log`, `log10`, the trigonometric functions `sin`, `cos`, `tan`, their inverses `asin`, `acos`, `atan`, and `atan2`, `abs`, `min`, `max`. Angles are radians. Expressions use named scalars. Put implicit equalities and one- or two-sided limits in `relations` using `==`, `<=` and `>=`. Named assignments are enforced by substitution. Coupled relations use constrained optimization with a final feasibility check. The reported cost still measures the response errors. With active relations, reported curvature uses feasible local perturbations tangent to the active limits. These are local diagnostics. [Original DERIVID workflow, Appendix B](https://open.metu.edu.tr/bitstream/handle/11511/23314/index.pdf#page=158)
- **Time response.** VERIFY starts dynamic filters at zero, applies each path delay to its forced response and sums the controls. It propagates plant and filter states together under piecewise-linear input. The combined path must be proper in time verification. Initial physical states and constant state biases pass through the output-wide filter. If an observer has different path filters, specify an output-wide filter to define its autonomous response. Output measurement biases are added after filtering.

## XV-15 validation

The bundled roll and yaw cases use measured traces digitized from NASA TM-89428. Seven independent roll-response landmarks, a published hover yaw model, and a separate rudder-step maneuver check different parts of the pipeline. The detailed results give transcription methods, tolerances, and the discrepancy in fitted delay. [Validation results](examples/xv15/README.md) · [NASA TM-89428](https://ntrs.nasa.gov/citations/19870013257)

## Stanford P1 validation

A second benchmark uses the original P1 steering sweep and a separate verification maneuver recorded at NASA Ames. Against 30 points read from five published CIFER 6.3 frequency responses, channel RMS differences range from 0.43 to 1.17 dB and 1.50° to 5.24°. The held-out verification Jrms is 2.368 against the published 1.803 and the Theil coefficient is 0.126 against 0.101. The benchmark records all 11 fitted parameters and both sets of model costs. The source archive includes the cases and a checksum-verifying runner for the original MAT files. [P1 results and reproduction instructions](examples/stanford_p1/README.md) · [Original data and CIFER report](https://github.com/KarthickPN/System-Identification/tree/55bb40c93f904390543d4498063baf9db70b1da7)

## NASA longitudinal sweep validation

Morelli and Grauer published both the time histories and CIFER estimates for a simulated sweep with known dynamics. At 78 published frequencies, Pyfer 0.2.1 differs from CIFER by 0.082 dB and 0.450° RMS. A second, shorter sweep demonstrates loss of frequency resolution near a lightly damped resonance. Both cases run offline from the bundled vector-figure transcriptions. [NASA benchmark and instructions](examples/nasa_sweeps/README.md) · [NASA report, Figs. 11–14](https://ntrs.nasa.gov/api/citations/20190001862/downloads/20190001862.pdf#page=17)

## Tandem-rotor heave and sensor validation

A single-channel DERIVID refit to the measured response in Lawler et al., Figure 20, differs from the published CIFER model curve by 0.034 dB and 0.099° RMS in the fit band. The paper also provides a second-order sensor network in both coefficient and pole/zero form. [Benchmark, source and reproduction instructions](examples/lawler/README.md)

## Compatibility gaps

The original function-key forms and GUI, DAT/IDX binary databases, COM batch jobs, READMIS DLL ABI, full MATLAB field set and some database administration and reporting utilities remain open. SIFDEF support covers the assignment-based project settings above. The native store uses JSON, NPZ and text files. The handling-qualities utility covers bandwidth, phase delay and margins. The native case interface supports path sensor transfer functions and simple and flexible scalar parameter constraints. The public manual and example cases do not enumerate every legacy constraint-editor operation. Exact legacy field, expression-language and default compatibility remains unverified. The numerical comparisons measure specific cases and settings. Full equivalence of optimizer behavior, spectral normalizations, uncertainty estimates and defaults remains unverified.

A separate XVLATSWP case and comparison runner target the original flight 150 Type 1 records. The training distribution and vendor-produced response exports were unavailable during development. Their comparison remains pending. [Installation guide, appendix C](https://casalcorp.com/images/CIFER_IGRN_V4-1-00_OCT04_.pdf)

## License

The implementation is released under the [MIT License](LICENSE). The XV-15 measurements are transcribed from the cited NASA figures. The P1 example credits the original author and downloads the public MAT files separately. CIFER is the original product’s trademark. This project is independent of its developers and distributors.
