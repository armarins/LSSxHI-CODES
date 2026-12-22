# LSSxHI-CODES

End-to-end Python pipeline for simulating, cleaning, debiasing, and forecasting angular cross-power spectra between **21 cm neutral hydrogen (HI) intensity mapping (IM)** and **large-scale structure (LSS)** tracers (optical galaxy clustering, galaxy weak lensing/shear, and CMB weak lensing).

This codebase accompanies the studies:
- **Marins, A., Feng, C., & Abdalla, F. B. (2025)**, *ApJS*, 278, 32 ([doi:10.3847/1538-4365/adc8a4](https://doi.org/10.3847/1538-4365/adc8a4))
- **Marins, A., Feng, C., & Abdalla, F. B. (2026)**, *Unveiling dark energy properties with high-sensitivity cross-correlations of neutral hydrogen intensity mapping and galaxy surveys* ([arXiv:2607.17141](https://arxiv.org/abs/2607.17141))

---

## Choose a workflow

| Goal | Run these scripts in [`scripts/`](scripts/) |
| --- | --- |
| Simulate several galaxy bins jointly | [`generating_APS_theory_nonlimber.py`](scripts/generating_APS_theory_nonlimber.py) → [`generating_APS_simulations_fullcov.py`](scripts/generating_APS_simulations_fullcov.py) |
| Generate single-bin text products | [`generating_APS_theory.py`](scripts/generating_APS_theory.py) → [`generating_APS_simulations.py`](scripts/generating_APS_simulations.py) |
| Inspect recovered maps and spectra | Run [`generating_APS_FGremoval.py`](scripts/generating_APS_FGremoval.py) on simulations, then [`generating_APS_PostProcessing.py`](scripts/generating_APS_PostProcessing.py). |
| Predict cross-signal leakage | Run [`generating_APS_leakage_estimation.py`](scripts/generating_APS_leakage_estimation.py) with the saved mixing matrices, simulations and cross theory. |
| Calibrate the cleaning correction | [`generating_APS_TransferFunction.py`](scripts/generating_APS_TransferFunction.py) cleans simulations directly and estimates multiplicative factors. |
| Prepare a single realization for forecasting | [`generating_data_and_noise_4forecast.py`](scripts/generating_data_and_noise_4forecast.py) reads theory and a selected simulation, cleans its maps for estimated spectra and optionally applies the calibration. |
| Compare ensemble scatter with analytic uncertainties | [`generating_APS_errors.py`](scripts/generating_APS_errors.py) reads post-processed spectra, simulation bin labels, cross theory and optional calibration files. |

## How the pipeline works

The multi-bin workflow uses `sim0` for the forecast and the remaining skies to estimate transfer functions. Dashed arrows mark the optional corrections applied before binning when `apply_tf = True`.

```mermaid
flowchart TD
    accTitle: From survey settings to HI cross-spectra
    accDescr: Two theory and simulation routes feed map cleaning. The multi-bin route also supplies skies for calibration and forecasting. Optional transfer functions correct forecasts and ensemble estimates.

    inputs(["Cosmology and survey<br/>HI frequency channels"])
    inputs --> limber["Limber theory<br/>Single-bin spectra"]
    inputs --> joint["Non-Limber or hybrid<br/>Spectra and covariances"]

    limber --> single["Single-bin simulations<br/>Text tables"]
    joint --> multi["Full-covariance simulations<br/>Joint HI and galaxy skies"]

    single --> clean["CHISEL map cleaning<br/>Separate HI from foregrounds"]
    multi --> clean
    multi --> transfer["Transfer functions<br/>Calibrate on sim1 onward"]
    multi --> forecast["Forecast products<br/>Binned spectra from sim0"]

    clean -->|Mixing matrix| leakage["Leakage estimate<br/>Predict lost cross-signal"]
    clean -->|Cleaned maps| post["Post-processing<br/>Check recovered spectra"]
    post --> errors["Ensemble errors<br/>Scatter vs. analytic errors"]

    transfer -.-> errors
    transfer -.-> forecast

    classDef setup fill:#F1F5F9,stroke:#64748B,color:#0F2742
    classDef model fill:#E6F0FF,stroke:#4779AF,color:#16395E
    classDef analysis fill:#E0F5F1,stroke:#268579,color:#10483F
    classDef result fill:#FFF2D6,stroke:#BF8427,color:#644112
    class inputs setup
    class limber,joint,single,multi model
    class clean,post,transfer analysis
    class leakage,forecast,errors result
```

The transfer and forecast scripts each run CHISEL directly with the [foreground inputs](#foreground-inputs). Run the map-cleaning branch to save reconstructions for leakage analysis and post-processing.

## Choose a workflow

## Set up Python and paths

Start in a checkout containing the multi-bin drivers listed above. Create a working environment from the repository root. The example below uses Python 3.10. [`notebooks/conda_environment.yml`](notebooks/conda_environment.yml) records an older environment with machine-specific build pins and paths.

```bash
conda create -n lssxhi -c conda-forge python=3.10 numpy scipy \
  camb healpy astropy h5py pyyaml pandas scikit-learn
conda activate lssxhi
```

The forecast and error scripts import `pymaster`. In the activated environment, run `conda install -c conda-forge namaster`. [NaMaster installation instructions](https://namaster.readthedocs.io/en/latest/source/installation.html)

For map cleaning and calibration, see [Foreground inputs](#foreground-inputs).

**Locate the INI files first.** Each driver reads its matching `.ini` before parsing command-line options. Three drivers have a machine-specific `PATH` assignment near the top. In your working copy of `generating_APS_theory_nonlimber.py`, `generating_APS_theory.py` and `generating_APS_simulations.py`, set that Python variable to the directory containing the script.

```python
PATH = os.path.dirname(os.path.abspath(__file__))
```

The other drivers already resolve their own directory. Run from `scripts/` so relative input paths resolve as shown. Use `python generating_APS_simulations_fullcov.py --help` or the equivalent for your driver for the available overrides. Set Boolean values in the INI if an option uses plain `bool()` on strings, as in post-processing, where the text `False` evaluates to true.

## Quick start

This short calculation uses the bundled [LSST survey parameters](scripts/parameters/lsst_desc_parameters.yaml). It needs only the Python environment above. The reduced integration grid and three realizations are for checking the workflow. Use convergence tests and a larger ensemble for scientific analysis.

> [!WARNING]
> The [full-covariance INI](scripts/generating_APS_simulations_fullcov.ini) sets `existing_project = wipe`, which deletes previous simulation folders in the target project. Use a fresh directory for each run. `refuse` checks for incompatible runs and surplus folders but still regenerates matching realization numbers.

### 1. Generate theory for two galaxy bins

Start in the repository root and keep the same shell for all three steps. The output directory printed here contains the complete example.

```bash
cd scripts
work=$(mktemp -d)
t="$work/theory"
echo "$work"

python generating_APS_theory_nonlimber.py \
  --path_to_count_params_file parameters/lsst_desc_parameters.yaml \
  --field_2 count --dataset_count Y10 --nbins_count 40 \
  --bin_to_use_count 0to1 --nchannels 8 --l_min 0 --l_max 23 \
  --l_limber_switch -1 --include_rsd_HI True --include_rsd_Gal True \
  --kmax 5 --k_max 0.15 --nz_field1 24 --nz_field2 64 \
  --prefix 'demo_bin{b}' --suffix rsd --pathout "$work/theory"
```

Expect seven files in `$t`. HI has one text table and one HDF5 covariance block shared by both bins. Each bin has a count table and an HI × count table. The final HDF5 block contains both galaxy bins and their cross-spectrum.

### 2. Simulate three correlated skies

Keep `{b}` literal in the two templates. The driver fills in the selected bin labels.

```bash
python generating_APS_simulations_fullcov.py \
  --filepath_f1   "$t/demo_binall_HI_cl_rsd.txt" \
  --filepath_f2   "$t/demo_bin{b}_COUNT_cl_rsd.txt" \
  --filepath_f1f1 "$t/demo_binall_HIxHI_cl_rsd.h5" \
  --filepath_f2f2 "$t/demo_bin0to1_COUNTxCOUNT_cl_rsd.h5" \
  --filepath_f1f2 "$t/demo_bin{b}_HIxCOUNT_cl_rsd.txt" \
  --bins 0to1 --nbins_tot 40 --nrealizations 3 \
  --full_hi True --full_gal True --psd_fix raise --save_format h5 \
  --pathout "$work" --project demo --existing_project refuse
```

The positive-definiteness check covers 22 multipoles, from 2 to 23. Each `sim<i>/sim.h5` stores harmonic coefficients and spectra. The label `kappa` denotes the second field, here galaxy counts.

## Foreground inputs

The map and transfer-function drivers use [CHISEL](https://github.com/armarins/CHISEL). Point `dirpath_chisel` at its `scripts/` directory containing `Extension4BINGO.py`, `load_standard_params.py` and `statcosmo.py`. For a sibling checkout, run the following from `LSSxHI-CODES/scripts/`.

```bash
git clone https://github.com/armarins/CHISEL.git ../../chisel
```

Supply a foreground FITS image in HDU 1 with shape `(nchannels, 12 * nside**2)` in the same units and row order as the HI maps. Check the HI block's `nu_edges` before combining maps. The non-Limber driver orders channels by increasing redshift, hence decreasing frequency. An enabled mask needs a matching pixel grid. The guide includes a synthetic FITS example for running the cleaning stages locally.

## Configure a survey run

The checked-in INIs describe several experiments. Choose a common set of inputs before running a batch. Sections 8 and 9 of the [guide](LSSxHI-guide.tex) show how to connect a 30-channel LSST Y10 run.

- **Theory and simulations.** Match the frequency range, bin selection, survey release, multipole grid and redshift-space distortion (RSD) flags. The non-Limber INI currently selects bin 1 and uses a `noRSD` suffix with both RSD flags enabled. The full-covariance INI expects `0to8` and `bothRSD`. Set the prefix, suffix and file paths explicitly. A filename does not select the physics.
- **Realization counts.** The full-covariance driver writes exactly `nrealizations` skies. The single-bin driver includes the upper index, so `nrealizations = 2` writes `sim0`, `sim1` and `sim2`.
- **Indexing.** Galaxy bins are zero-based. `0to8` includes nine bins. `0-8` selects only 0 and 8. The simulation limits `channel_min_corr` and `channel_max_corr` are one-based and inclusive. Leakage limits and transfer-function channel IDs are zero-based.
- **Calibration.** The transfer INI points to `lb_noRSD` while the forecast and error INIs point to `nlb_bothRSD`. Match the simulation directory, theory files, project, cleaning settings and mask. The transfer driver skips the first selected simulation. With `sim0` through `sim99` it uses 99 ratios per cell. Multiply a recovered spectrum by `alpha` before binning. Check for non-finite ratios in the analysis range, especially when the recovered cross-spectrum is near zero.
- **Forecasts and errors.** Use the 30-channel setup with `nside = 256` and multipoles 0–767 for the supplied channel selections and beam arrays. Set `auto_g_bin` and `cross_g_bin` equal. Create the forecast `pathout` directory before running and verify the saved files. The short example ends at multipole 23.

| Product | Location or identifying datasets |
| --- | --- |
| Joint simulations | `<pathout>/<project>/covariance_info.json` and `sim<i>/sim.h5` |
| Reconstructed maps | `<dirpath_savedata>/<project>/<fullsky or masked>/ns<ns>/sim<i>/` contains FITS products or `fgremoval.h5` |
| Spectral diagnostics | `<dirpath_output>/ns<ns>/` contains `theory/`, `simulations/`, `estimated/`, `cross/`, `leakage/` and `alpha/` when enabled |
| Transfer functions | `<pathout>/<project>/ns<ns>/alpha_*.h5` contains `alpha` and `hi_bins`, plus `g_bin` for cross-spectra |
| Forecast | One file per selected pair and origin with `l`, `cl` and `errcl` |
| Ensemble errors | One file per spectrum family and origin with `l`, `channels`, `cl`, `errcl_cv`, `errcl_cv_signal` and, for ensembles, `errcl_std` |

## Explore the code

[`notebooks/`](notebooks/) covers kernels, angular spectra, statistics and signal-to-noise. [`notebooks/GCxHI/`](notebooks/GCxHI/) includes count simulations, leakage correction and transfer-function checks. The [batch scripts](run/) contain machine-specific paths, environment names and some older CLI options. Compare them with the current driver's `--help` before submitting jobs.

## Citation

If you use this codebase in your research, please cite:

```bibtex
@article{Marins2025,
  author  = {Marins, Alessandro and Feng, Chang and Abdalla, Filipe B.},
  title   = {Cross-correlations of neutral hydrogen intensity mapping and weak lensing},
  journal = {The Astrophysical Journal Supplement Series},
  volume  = {278},
  pages   = {32},
  year    = {2025},
  doi     = {10.3847/1538-4365/adc8a4}
}

@article{Marins2026,
  author        = {Marins, Alessandro and Feng, Chang and Abdalla, Filipe B.},
  title         = {Unveiling dark energy properties with high-sensitivity cross-correlations of neutral hydrogen intensity mapping and galaxy surveys},
  year          = {2026},
  eprint        = {2607.17141},
  archivePrefix = {arXiv},
  primaryClass  = {astro-ph.CO}
}
```
