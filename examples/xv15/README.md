# XV-15 validation results

Three comparisons use published XV-15 flight measurements. The roll response is estimated from digitized time histories. The yaw model is fitted to the published frequency response. Its time-domain check uses a separate maneuver. All figure and equation numbers below refer to Mark B. Tischler, *Frequency-Response Identification of XV-15 Tilt-Rotor Aircraft Dynamics*, NASA TM-89428, May 1987. [NASA report and PDF](https://ntrs.nasa.gov/citations/19870013257)

| Quantity | Pyfer result | Published reference |
| --- | ---: | ---: |
| Hover yaw control gain, (deg/s²)/deg | 0.62665 | 0.619 |
| Inverse yaw time constant, rad/s | 0.11330 | 0.102 |
| Effective yaw delay, s | 0.03958 | 0.0210 |
| Independent step RMSE, deg/s | 3.620 | 3.105 using the NASA model on the same digitized step |

The yaw gain differs by 1.2% and the inverse time constant by 11.1%. The delay differs by 18.6 ms, about 88% of the published estimate. At the top of the fitted band this delay difference corresponds to about 3.2 degrees of phase. The step comparison uses a zero initial state and no fitted bias. The measured peak yaw rate approaches 40 deg/s. NASA reports a low-frequency mismatch for the first-order model in §4.2 and discusses the independent step in §4.3.2.

## Data provenance and resolution

| File | Source | Transcription |
| --- | --- | --- |
| `roll_sweep.ct` | Figs. 4.3 and 4.5, printed pp. 58–59 | Both printed time traces sampled at 0.25 s from approximately 1–192 s. The axes were calibrated separately. Samples use the median dark ordinate in each trace column. NAIL is negative aileron deflection in degrees, matching the sign in Fig. 4.8. P is roll rate in deg/s. Dense high-frequency strokes have inadequate resolution, so the check uses 0.2–1 rad/s. |
| `yaw_frequency.csv` | Figs. 4.11 and 4.12, printed p. 66 | Forty logarithmically spaced samples from 0.105–3 rad/s, using the solid flight traces for gain, phase, and coherence. The x axes are logarithmic. Trace-guided nearest dark pixels distinguish the flight and simulator curves. NAVFIT gives each selected point equal weight with 7° of phase error equivalent to 1 dB. |
| `rudder_step.ct` | Fig. 4.32, printed p. 95 | Both solid flight traces sampled at 0.25 s through 19.75 s. Initial rudder deflection and yaw rate were taken as zero. RUD is in degrees and R in deg/s. The dashed model trace was excluded. |
| `XVLATSWP.json` | CIFER–MATLAB Interfaces, appendix I and the cifhq example | Original training setup for flight 150, events 883/884, six raw channels, 0.004 s input spacing, 4 Hz filtering, 25 Hz resampling, and five published window lengths. Window A uses the reported output endpoints and count. The remaining grid settings are implementation choices. [Interface reference](https://manualzilla.com/doc/5865064/cifer---matlab-interfaces--development-and-application) |

The supplied decimal precision preserves the calculations. The underlying resolution is limited by the original scans. In particular, the yaw phase trace has approximately 1.75° per pixel on the calibrated raster. These files are figure-derived observations.

## Acceptance checks

The automated roll comparison uses FRESPID windows of 40 s and 60 s, 50% overlap and a composite estimate. At seven landmarks from Fig. 4.8, the maximum discrepancy is approximately 1.93 dB and 7.23°. The regression limits are 3 dB and 12°. The automated yaw checks allow 5% gain error, 0.025 rad/s inverse-time-constant error, 25 ms delay error and 4 deg/s step RMSE. These engineering regression limits were selected for these transcriptions. They are not vendor acceptance criteria.

Seeded tests separately check conditional recovery with correlated controls, phase sign, spectral normalization against SciPy Welch, singular inputs, CZT/FFT agreement, multi-output fitting, derivative observers, time delays and bias recovery. A generated six-channel Type 1 fixture checks channel mappings and all three spectral stage interfaces using the XVLATSWP manifest.

## Original training distribution

Set `THLOC` to the directory containing the original `F150/E883` and `F150/E884` directories, then run from the project root:

```sh
python examples/xv15/compare_training.py
python examples/xv15/compare_training.py --reference /path/to/exported/responses
```

The first command prints the computed endpoint magnitudes and phases beside the published A-window CIFER results. The second also compares every matching named ten-column ASCII export on common frequency support, reporting RMS dB and wrapped phase differences. Save exports as `<response-name>.txt`. The runner reports discrepancies without assigning a vendor pass/fail threshold. The stage sequence has been exercised with generated input files. A comparison on the original vendor data remains pending.
