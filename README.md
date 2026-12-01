# Risk Analysis of Change-Point Detection under Misspecified Noise

We compare five change detectors (CUSUM, Shiryaev–Roberts, EWMA, Huber-CUSUM, Sign-CUSUM) on seven noise models (Gaussian, Laplace, Student-t, impulsive, skewed, AR(1), GARCH) and measure the full detection-delay distribution, not just the average delay.

Main results:
- Thresholds set from a Gaussian model give up to 8.6× more false alarms than intended under misspecified noise.
- At an equal false-alarm rate (ARL2FA = 500), Huber-CUSUM cuts the worst-5% delay (CVaR95) by 2.3× under impulsive noise; CUSUM/SR stay best near Gaussian noise.
- Thresholds learned from a quiet record by block bootstrap are within 2× of target in 98% of records at 5,000 samples (Gaussian, t3, AR(1) φ=0.6, GARCH). A nominal 95% bootstrap bound reaches only 89% empirical coverage at 10,000 samples, because the bootstrap understates the spread of the learned threshold by about 20%.
- Method C (choosing one of seven detector configurations by estimated CVaR95 from one quiet record) lands within −1.0% to +2.1% of the best of those seven configurations on every noise model.
- Real-data check: artificial 1-SD shifts injected into 29 NAB streams (not naturally occurring changes). Model-based thresholds fail; learned thresholds help but do not reach the target on these short records.

Scope: mean shifts of known size only; results need not carry over to other change types.

## Report and slides

- `report/report.pdf` (source: `report/report.tex`)
- `slides/slides.pdf`

Team: Aikya (2023102062), Kaamya (2023102034), Indira (2023102070), Hasitha (2023102072)

## Structure

| Path | Contents |
|---|---|
| `code/cpdrisk/` | noise models, detectors, threshold calibration, risk metrics, Method C |
| `code/exp*.py` | experiments (exp1–6 match the notebooks; exp7 audits the false-alarm estimator, the bootstrap coverage and the correlation results; exp8 checks the matched comparison with a randomised threshold that hits ARL2FA = 500 exactly) |
| `code/tests/` | correctness checks for detectors, calibration and metrics |
| `notebooks/` | the three project notebooks with outputs |
| `notebooks/supplementary/` | extra experiments not in the main analysis |
| `results/` | all experiment outputs (CSV/NPZ) |
| `data/get_nab.py` | downloads the NAB real-data streams used in the real-data check |

Notebooks:
1. `cpd_phase2_detectors_noise.ipynb` – 5 detectors × 7 noises, all eight risk metrics with 95% bootstrap CIs, degradation vs Gaussian, survival and trade-off curves, severity sweeps (Student-t df, AR(1) φ, spike rate).
2. `cpd_threshold_calibration.ipynb` – learning the threshold from quiet data: record length, bootstrap upper bound, block length, drift.
3. `cpd_risk_aware_design.ipynb` – Method C vs always-CUSUM and the best configuration on fresh data; real-data check on 29 NAB streams.

## Run

```bash
pip install -r requirements.txt
python data/get_nab.py
python code/tests/test_core.py
cd code && python exp7_audit.py && cd ..
cd notebooks
jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=7200 cpd_phase2_detectors_noise.ipynb
jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=7200 cpd_threshold_calibration.ipynb
jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=7200 cpd_risk_aware_design.ipynb
```

All experiments use fixed seeds. Real data: [Numenta Anomaly Benchmark](https://github.com/numenta/NAB) (Lavin & Ahmad, 2015).
