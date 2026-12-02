# Independent NASA sweep comparisons

Eugene A. Morelli and Jared A. Grauer published two simulated longitudinal sweeps in *Practical Aspects of the Frequency Domain Approach for Aircraft System Identification* (2018). Figure 11 contains both time histories. Figure 12 shows the known system response and original CIFER estimates for that sweep. Figures 13–14 repeat the experiment with a shorter sweep and a less damped system. Figure 14 supplies simulation truth and independent periodogram results. [NASA report, pp. 17–19](https://ntrs.nasa.gov/api/citations/20190001862/downloads/20190001862.pdf#page=17)

## Results with Pyfer 0.2.1

| Input and comparison | Points | RMS magnitude difference | RMS phase difference |
| --- | ---: | ---: | ---: |
| Long sweep, composite versus published CIFER | 78 | 0.082 dB | 0.450° |
| Long sweep, same composite versus known simulation | 78 | 0.193 dB | 0.833° |
| Short sweep, 4 s window versus NASA periodogram | 23 | 0.362 dB | 0.385° |
| Short sweep, 4 s window versus known simulation | 80 | 3.384 dB | 33.325° |
| Short sweep, composite versus known simulation | 80 | 4.049 dB | 24.919° |

The long-record comparison checks the path from sampled input and output through FRESPID and COMPOSITE. The short-record comparison illustrates why agreement with another program and recovery of the underlying dynamics are separate tests. Pyfer reproduces the published single-window estimate closely, including its failure to resolve the resonant peak. The two records differ in both length and damping. Figure 14 contains no original CIFER series for the short record.

## How to reproduce

From the unpacked source distribution, run

```sh
python -m pip install '.[plots]'
python examples/nasa_sweeps/compare.py --plot nasa-sweeps.png
python -m unittest discover -s tests -v
```

The benchmark runs offline with the included data. The script prints all RMS errors and window lengths as JSON. To rebuild the input files from the paper, download the PDF linked above, install PyMuPDF, and run `python examples/nasa_sweeps/extract.py /path/to/20190001862.pdf --out /tmp/nasa-traces`. The extractor checks the PDF’s SHA-256 digest.

**Time histories.** Both axes in each panel were calibrated from the PDF grid lines. The blue vector paths for longitudinal input (inches) and pitch rate (deg/s) were sampled on a common 50 Hz grid. Duplicate horizontal ordinates were averaged before interpolation. The long record contains 5,463 points through 109.24 s. The short record uses 1,000 samples in the half-open interval from 0 to 20 s, giving the nine 50%-overlapping 4 s windows specified by the authors. These files reconstruct the plotted signals. The original simulation sample arrays have greater precision.

**Comparison values.** All 78 red diamonds in each left panel of Fig. 12 were extracted by their vector centers. Their frequencies span 0.210–9.948 rad/s. The solid truth curves were read at the same positions. Fig. 14 supplies 23 pairs of blue-cross periodogram readings. Its solid truth curves are sampled on 80 logarithmically spaced points from 1 to 9.9 rad/s. Published markers are quantized in the PDF, especially phase in Fig. 12. Calculated RMS values are descriptive comparisons at those points. They do not measure precision of an original binary export.

**Estimator settings.** Both composites use five Hann-window lengths computed as the record duration divided by 3, 4, 6, 8 and 12, rounded to 0.01 s, with 80% overlap. Each window starts at or above one cycle per window, with 0.025 rad/s frequency spacing through 10 rad/s. This rule was chosen for reconstruction because the paper omits the CIFER case settings. The separate 4 s periodogram uses 50% overlap and Pyfer’s Hann taper. Errors use interpolated dB magnitude and wrapped phase differences.
