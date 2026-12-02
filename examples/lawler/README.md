# Lawler heave and sensor comparisons

Lawler, Ivler, Tischler and Shtessel identified a hover model using CIFER. Their paper contains a measured vertical-acceleration response to collective input, an overlaid quasi-steady model, and a second-order filter shared across four longitudinal response paths. This benchmark uses those two parts of the study. [Original paper, pp. 11–13, 20, 23, 26 and 28](https://www.sjsu.edu/researchfoundation/docs/AIAA_2006_Lawler.pdf)

## Results

| Comparison | Frequency range | RMS magnitude difference | RMS phase difference |
| --- | --- | ---: | ---: |
| Pyfer evaluating the published heave coefficients vs. the dotted CIFER curve | 18 interior points from Figure 20 | 0.00294 dB | 0.0128° |
| Pyfer refitted to flight data vs. the dotted CIFER curve | 11 points in 0.2–3 rad/s | 0.0342 dB | 0.0994° |
| Pyfer refit vs. the measured flight response | Same 11 points | 0.372 dB | 5.30° |
| Dotted CIFER curve vs. the measured flight response | Same 11 points | 0.374 dB | 5.31° |
| Pyfer evaluating the Table 13 filter vs. the Table 16 pole/zero representation | 80 logarithmically spaced points in 4–10 rad/s | 0.00291 dB | 0.0185° |

The decoupled heave equation in Tables 4–5 gives `wdot/collective = Zcol s/(s − Zw)`. The published values are `Zw = −0.09929` and `Zcol = −7.233`. DERIVID fits `−0.10023` and `−7.20686` from the plotted flight response, using the paper's heave fitting band and coherence weighting. The authors fitted multiple channels jointly. This reconstruction fits the single heave channel with a sign constraint on damping. The original sweep records and full vendor case were unavailable. The larger differences from the measured flight response quantify how closely each model represents those measurements.

The sensor comparison isolates equation 33 with a unity plant. It evaluates the six published polynomial coefficients against the separately tabulated roots, using the ratio of leading coefficients for the high-frequency gain. Both tables describe the same fitted filter. This checks coefficient order, frequency scaling and complex phase to the precision of the rounded tables. The automated tests also estimate a shared second-order sensor from synthetic two-output measurements.

## Reproduction

Run these commands from the source distribution with Pyfer installed.

```sh
python examples/lawler/compare.py --plot lawler-heave.png
pyfer DERIVID examples/lawler/heave.json
```

The comparison runs offline. `flight.csv` and `published_model.csv` were transcribed from the solid flight and dotted quasi-steady traces in the right column of Figure 20. Frequency uses the logarithmic axis. The script samples the center of each stroke at the 18 interior frequency vertices of the coherence trace, avoiding the endpoints of the dotted line. To regenerate both CSVs, install PyMuPDF and run `python examples/lawler/extract.py path/to/AIAA_2006_Lawler.pdf`. The extractor checks the source PDF's SHA-256 digest. [Figure 20](https://www.sjsu.edu/researchfoundation/docs/AIAA_2006_Lawler.pdf#page=26)
