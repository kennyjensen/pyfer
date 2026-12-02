# Stanford P1 comparison with CIFER 6.3

Karthick Phillip Nagarajan published the original steering sweep, a separate doublet/step record, and CIFER results for Stanford’s P1 steer-by-wire research vehicle. The measurements were taken on the runway at NASA Ames. Figure 6 supplies five measured frequency-response curves. Tables 3 and 4 give fitted derivatives, model costs and time-domain verification scores. [Project and original MAT files](https://github.com/KarthickPN/System-Identification/tree/55bb40c93f904390543d4498063baf9db70b1da7) · [System Identification Report, pp. 8–11](https://github.com/KarthickPN/System-Identification/blob/55bb40c93f904390543d4498063baf9db70b1da7/System%20Identification%20Report.pdf)

## Reproduce the comparison

From the unpacked Pyfer source distribution, run

```sh
python -m pip install '.[plots]'
python examples/stanford_p1/compare.py --fetch --data p1-data --out p1-results --plot
PYFER_P1_DATA="$PWD/p1-data" python -m unittest discover -s tests -v
```

The runner downloads `P1_Final_Sweep.mat` and `P1_Final_Verify.mat` at the pinned revision and verifies both SHA-256 digests. For offline use, place the files in `p1-data` and omit `--fetch`. The raw records and the original report are distributed by their author. The Pyfer source archive contains the case, the transcribed reference values, and the comparison code.

`comparison.json` gives each channel’s frequency-response error, all 11 fitted parameters with their published values and accuracy metrics, per-channel costs and the verification scores. The stage outputs retain the spectra, model matrices and sample-by-sample predictions. `comparison.png` overlays two of the frequency responses and two held-out time traces.

## Steering sweep

FRESPID and COMPOSITE use the 20-second sweep at 500 Hz. The five window lengths are 15, 11.5, 8, 4.5 and 2 s, with 80% overlap. Each uses 201 frequencies from one cycle per window to 55 rad/s. These settings are reconstruction choices. Input `del` uses the vector `delta` as stored. The report labels steering in degrees. The raw steering magnitudes and same-unit steering/angle plots led us to interpret the raw values as radians.

For each solid measured curve in Figure 6, we read magnitude, phase and magnitude-squared coherence at 2, 4, 8, 12, 16 and 20 rad/s from logarithmic frequency and linear ordinate axes. The five panels have different scales. One vertical pixel corresponds to roughly 0.65–0.77 dB or 1.45–2.57°. Values in `figure6.csv` retain the calibrated ordinates rounded to two decimals for magnitude and phase and three for coherence. The script interpolates the Pyfer composite at each landmark and computes RMS error, wrapping phase differences to ±180°.

| Response to steering | Fig. 6 RMS magnitude difference (dB) | Fig. 6 RMS phase difference (°) | Fig. 6 RMS coherence difference | Pyfer DERIVID cost | Table 3 CIFER cost |
| --- | ---: | ---: | ---: | ---: | ---: |
| Lateral acceleration, ay | 0.52 | 1.50 | 0.004 | 118.71 | 50.596 |
| Sideslip, beta | 1.17 | 5.24 | 0.076 | 67.98 | 67.586 |
| Roll rate, p | 0.84 | 4.17 | 0.039 | 42.75 | 102.906 |
| Roll angle, phi | 0.61 | 2.69 | 0.044 | 29.44 | 86.560 |
| Yaw rate, r | 0.43 | 2.08 | 0.001 | 25.67 | 17.592 |
| Mean model cost | | | | 56.91 | 65.048 |

Pyfer 0.2.0 had a narrow phase spike between the 8 and 12 rad/s landmarks. Version 0.2.1 includes the final partial window in FRESPID. At 9.152 rad/s the composite changes from 112.8° to 10.1°. Figure 6 shows a rising phase in this neighborhood. The exact published ordinate is sensitive to the digitized horizontal position.

DERIVID fits 11 parameters using 20 logarithmically spaced points per response in the reported fit bands. `p1.json` gives the initial estimates, bounds and the full four-state realization. It uses lateral velocity, roll rate, yaw rate and roll angle, a speed of 33 ft/s, a gravity term of 32.17 ft/s² and a common steering delay. Initial estimates were informed by the published model. The fitted delay was 0.02501 s against 0.02871 s in Table 3. Some derivatives differ substantially. For example, `Lv` was 0.775 against 1.079. Differences in windowing and coherence affect the fit cost and the parameter accuracy estimates.

## Independent verification maneuver

VERIFY drives the fitted model with the second MAT record. It takes 2–25 s relative to the start of the record, decimates from 500 Hz to 25 Hz and uses 575 samples. Lateral acceleration is in ft/s². Roll and yaw rates receive weights of 57.3 to express them in deg/s. The model coefficients and delay come from the sweep. VERIFY estimates four constant state-equation biases and three output reference shifts on the verification record. Both scores are also reported before these adjustments.

| Verification metric | Pyfer | CIFER Table 4 |
| --- | ---: | ---: |
| Weighted RMS error before bias fitting | 2.84936 | 2.452724 |
| Theil coefficient before bias fitting | 0.15396 | 0.1434361 |
| Weighted RMS error after bias fitting | 2.36783 | 1.802724 |
| Theil coefficient after bias fitting | 0.12556 | 0.1007995 |

The report identifies its frequency-domain case as `PIf_Final2` and its verification case as `PIf_Final1`. Table 4 shows eight nuisance parameters, including a fifth state-derivative bias reported as zero. The published materials omit the complete original case files. The model overpredicts peak lateral acceleration on the independent record, reaching 18.75 ft/s² against a measured 11.50 ft/s². The automated regression ceilings for this dataset are 2 dB, 6° and 0.09 coherence per channel, 2.6 for verification RMS and 0.15 for the Theil coefficient. These limits track changes in this reconstruction.

## Diagnosis of the 0.2.0 discrepancies

The 20 s sweep has 10,001 samples. With 15 s windows and 80% overlap, the original estimator used only the first two complete windows, covering 0–18 s. CIFER's published windowing method fills the final window with the detrended trim value. Including that window reduces the longest-window sideslip coherence at 9.152 rad/s from 0.926 to 0.317. COMPOSITE then gives less weight to that window. [Tischler and Remple, §7.5.3 and Eq. 7.31](https://ndl.ethernet.edu.et/bitstream/123456789/1177/1/Aircraft%20and%20Rotorcraft%20System%20Identification.pdf#page=192)

| Window estimates passed to the same COMPOSITE calculation | Sideslip phase at 9.152 rad/s |
| --- | ---: |
| All five from 0.2.0 | 112.8° |
| Update only the longest window | 10.6° |
| Update only the other four windows | 112.3° |
| Update all five windows | 10.1° |

The original VERIFY interpolated the already simulated output between sample times to apply a fractional delay. Version 0.2.1 propagates the state to the delayed instant using the piecewise-linear input. An independent DOP853 integration driven by exactly the same conditioned input, with the same matrices and fitted biases, differs from the corrected predicted samples by less than 1e-8 weighted RMS. This checks numerical propagation for the chosen model. It leaves the data, observer, bias and model assumptions as separate questions.

| P1 verification, 575 samples | Weighted RMS error | Theil coefficient | Predicted peak lateral acceleration (ft/s²) |
| --- | ---: | ---: | ---: |
| Original 0.2.0 | 2.38008 | 0.12618 | 18.84 |
| Update FRESPID only and refit | 2.36595 | 0.12547 | 18.77 |
| Update FRESPID and VERIFY | 2.36783 | 0.12556 | 18.75 |
| Published Table 4 | 1.802724 | 0.1007995 | — |

Lateral acceleration accounts for 62% of the corrected weighted squared error. The held-out maneuver reaches 0.178 in the raw steering channel, double the sweep maximum of 0.088. For samples with steering above 0.17 (19.48–21.08 s), the change in mean lateral acceleration divided by the change in mean yaw rate is 15.35 ft/s in the measurements and 30.92 ft/s in the model, using 2–4 s as the baseline. This ratio is descriptive. Vehicle speed during verification is unavailable. Replacing all 11 fitted coefficients with the report’s Table 3 values, holding our observer and preprocessing fixed and refitting the same seven nuisance terms, gives weighted RMS 2.568. Table 3 and the verification plot name different cases, so this replay cannot establish what produced the Table 4 score.

Run `python examples/stanford_p1/diagnose.py --data p1-data --results p1-results` after the benchmark. To rerun the window isolation, generate P1 results with the 0.2.0 wheel in a separate environment and pass their directory as `--previous-results PATH`.
