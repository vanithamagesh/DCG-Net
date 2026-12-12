# NEO-140: can optical colours tell when an asteroid is larger than 140 m?

A physics-constrained set-transformer that predicts an asteroid's albedo
distribution from its orbit and its individual colour measurements, converts
it to a diameter distribution with the H-albedo-diameter relation, and returns
a calibrated probability that the asteroid is larger than 140 m.

## Architecture (`model.py`)

| Block | What it does | Why |
|---|---|---|
| Orbit prior | MLP(orbit elements, H, dynamical class) → 3-component Gaussian mixture over log10 albedo | The no-colour baseline (NEOMOD / Murray-2023 style) lives inside the model |
| Colour encoder | Set transformer over *individual* colour measurements (value, error, colour index, facility, photometric system, technique), attention pooling | Uses every measurement, any number, any survey; learns survey offsets; earlier work used averaged catalogue colours |
| Colour likelihood | Pooled colours + orbit context → 2-component mixture likelihood in log10 albedo | Bimodal (dark/bright) evidence for ambiguous X-type colours |
| Bayesian update | Analytic product of prior and likelihood mixtures (K×M components); skipped when an object has no colours | Makes "what colour adds beyond orbit" explicit and keeps the model honest when colours are missing |
| Physics layer | log10 D = log10(1329 km) − ½ log10 p − H/5 per component; H noise σ_H² = H_err² + s_sys², with s_sys learned separately for NEOs and non-NEOs | Diameter is never a free output; absolute-magnitude systematics are modelled, not ignored |
| Loss | Errors-in-variables mixture likelihood of the infrared diameter (its own uncertainty added) | Infrared "truth" near 140 m is itself uncertain |

Training: pretrain on ~147 k non-NEO asteroids with infrared diameters,
fine-tune on NEOWISE NEOs, test on NEOs whose diameters come from other
telescopes (mostly Spitzer). No object appears in more than one split.

## Data

* SsODNet best-values table (`ssoBFT-latest_Asteroid.parquet`, ssp.imcce.fr):
  H, diameters, albedos, orbits, and every catalogued colour measurement.
* JPL SBDB query of NEOs with diameters: these are the NEOWISE PDS v2.0 values
  and define the NEOWISE split.

```bash
curl -o ssoBFT.parquet https://ssp.imcce.fr/data/ssoBFT-latest_Asteroid.parquet
```

```bash
curl -o jpl_neo_diam.json "https://ssd-api.jpl.nasa.gov/sbdb_query.api?fields=spkid,pdes,full_name,H,diameter,diameter_sigma,albedo,spec_B,spec_T,class&sb-group=neo&sb-cdata=%7B%22AND%22%3A%5B%22diameter%7CDF%22%5D%7D"
```

## Reproduce

```bash
python build_dataset.py --bft ssoBFT.parquet --jpl jpl_neo_diam.json --out dataset.pt
```

```bash
./run_all.sh dataset.pt runs
```

```bash
python evaluate.py --data dataset.pt --runs runs --out results.json
```

`run_all.sh` trains five configurations (full, orbit_only, single_gauss,
no_hnoise, no_pretrain) for three seeds each, about 1–1.5 h on 4 CPU cores.

## Not yet done

* `fink_fetch.py` (per-detection ZTF photometry with phase angles) is written
  but untested: the Fink API was not reachable from the session that wrote it.
  Adding those detections as a second token type is the next step.
* The test split's labels are SsODNet's combined best diameters for NEOs
  without a NEOWISE value; a clean Spitzer-only test needs the Trilling et al.
  machine-readable tables.
