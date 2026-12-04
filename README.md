# gan-loop-robust

**Package-to-board interconnect parasitics of GaN half-bridges under manufacturing tolerance: an open, verified extraction workflow from KiCad layout to switching behaviour.**

This repository is the reproducibility package for the accompanying manuscript (under review).
It contains all code, input data, generated KiCad boards, result tables and figures. One
command regenerates every number, table and figure using only free tools:
**KiCad 10, FastHenry 2, openEMS 0.37, ngspice 47 and Python 3.14**.

One parametric layout description (`scripts/layouts.py`) generates both
* manufacturable 4-layer **KiCad boards** (DRC-clean, with Gerbers and drill files), and
* **solver models** for FastHenry (PEEC) and openEMS (FDTD) with identical copper.

An **ngspice** model of the EPC2015C, built only from its datasheet, turns the extracted
inductances into switching waveforms.

## Verification summary

| Tier | Reference | Result |
|---|---|---|
| 1a | Exact 2-D antiparallel-plate solution; Grover bar formula | FastHenry within 0.012–0.061 % and 0.13–0.25 % |
| 1b | Published commercial FEA (Letellier *et al.*, IEEE TPEL 2018), three power loops | FastHenry within 0.9–2.6 % |
| 1c | openEMS full-wave FDTD (independent method, PEC twin) | within 0.4–5.2 % of FastHenry |
| 2  | EPC commercial simulation (WP010 / Reusch & Strydom), three layout families | optimal −1.1 %, vertical +2.4 % (31/4 mil); qualitative elsewhere |
| 3  | EPC measured overshoot (8 boards) | Bayesian calibration on one layout family, other two predicted: hold-out MAE 8.6 percentage points; 5 of 8 boards inside the predictive band |

Known differences larger than 10 % between this work and published data, with their
assessment, are listed in [`results/discrepancies.md`](results/discrepancies.md).

## Extensions (coupled loops, tolerances, robust design, newer devices)

| Topic | Script(s) | Output |
|---|---|---|
| Calibration error surface, leave-one-family-out test, dv/dt definitions | `p2_crossval.py` | `results/phase2/` |
| Ringing-method sensitivity to the assumed input tolerance (±10/20/30 %) | `ring_sensitivity.py` | `results/revision/` |
| Coupled power + gate-loop extraction (3-port), Grover mutual-inductance check | `p3_extract.py` | `results/phase3/` |
| Passive RL ladder fit, K-coupled ngspice bench, false turn-on margin | `p3_spice.py` | `results/phase3/` |
| openEMS cross-check of the coupled extraction (6 FDTD runs) | `p3_openems.py` | `results/phase3/` |
| FastHenry campaign over design + fabrication-tolerance variables | `p4_campaign.py` | `results/phase4/campaign.csv` |
| Gaussian-process surrogate, split-conformal intervals, Sobol indices | `p4_uq.py` | `results/phase4/` |
| NSGA-II robust optimisation, FastHenry verification, KiCad boards | `p5_opt.py` | `results/phase5/`, `kicad/boards_p5/` |
| EPC2218 and EPC2302 (current datasheets): models, extraction, switching | `devices.py`, `p6_devices.py` | `results/phase6/` |

## Revision analyses (physical tolerance model)

The first-dielectric thickness is modelled from its physical causes: prepreg resin content
(±3 points, laminate datasheet), inner-copper fill and copper thickness. Plated-hole size comes
from the board fabricator, solder-bar height (100 ± 20 µm, a proxy for post-reflow standoff) from
the device datasheet; inner-copper fill, etch, die offset, rotation and tilt are stated
assumptions (`scripts/p10_physical.py`). With these, resin content and bump height cause
86–94 % of the loop-inductance variance and copper thickness less than 0.1 %.

| Analysis | Script | Output |
|---|---|---|
| Physically valid stack-ups for the 31/12 and 62/26 mil study boards | `p17_stackup.py` | `results/revision/stackup_fix.csv` |
| FastHenry GMRES tolerance 1e-3 vs 1e-5 | `p18_tolcheck.py` | `results/revision/tol_check.csv` |
| Direct FastHenry campaign under the physical tolerance model | `p10_physical.py` | `results/revision/phys_runs.csv` |
| Surrogate refit with the direct runs (640 training points) | `p15_refit.py` | `results/revision/gp_rev_accuracy.csv` |
| Variance decomposition from direct runs only (no surrogate) | `p16_decompose.py` | `direct_shares.csv`, `direct_spread.csv`, `oat_effects.csv` |
| Surrogate Sobol, share map vs resin tolerance, yield, robust vs nominal, GP/PCE/NN, jackknife+ | `p12_uq_revision.py` | `sobol_phys.csv`, `share_map.csv`, `yield.csv`, `robust_vs_nominal.csv`, `surrogate_bench.csv`, `jackknife.csv` |
| 120-run direct verification of the Pareto picks | `p14_verify.py` | `verify120_runs.csv`, `verify120.csv` |
| Circuit calibration grid, Bayesian calibration, leave-one-family-out | `p11_circuit.py` | `cal_*.csv`, `calibration.json` |
| Tolerance propagation to overshoot, ringing and gate voltage | `p13_propagate.py` | `propagate_*.csv` |
| Variance shares under other tolerance distributions (truncated normal, narrower bump range) and widened ranges (`python scripts/p19_tolsens.py run`) | `p19_tolsens.py` | `tolsens_runs.csv`, `tolsens_shares.csv` |
| Leave-one-board-out calibration (Student-t predictive) and posterior intervals of device-level overshoot, dv/dt and ring frequency | `p20_lobo.py` | `cal_lobo.csv`, `cal_device_intervals.csv` |
| Device comparison at 125 °C junction (datasheet R_DS(on) and threshold curves) | `p21_hot.py` | `hot_switching.csv` |
| Datasheet-derived device models vs the EPC vendor SPICE models (capacitances, output/transfer characteristics, switching at 25/125 °C). Needs `EPCGaNLibrary.lib` from epc-co.com in `data/vendor/epc_models/` (not redistributed) | `p22_vendor.py` | `vendor_static.csv`, `vendor_coss.csv`, `vendor_iv.csv`, `vendor_switching.csv` |
| Robustness of the layout ranking to the calibration uncertainty (rank correlation over the posterior; vertical vs optimal peak for every device model, drive and Tj) | `p23_ranking.py` | `ranking.csv`, `ranking_devices.csv` |

All revision outputs are in `results/revision/`.

## Requirements

* Windows 10/11 (the scripts are PowerShell; the Python code itself is portable)
* Python 3.14, Git, KiCad 10 (default install location)
* About 2 GB of free disk space. No administrator rights are needed.

## Quick start

```powershell
powershell -ExecutionPolicy Bypass -File setup.ps1     # venv, openEMS, ngspice, FastHenry build, baseline tool
powershell -ExecutionPolicy Bypass -File run_all.ps1   # every table and figure
powershell -ExecutionPolicy Bypass -File run_all.ps1 -SkipOpenEMS   # same, without the ~2 h FDTD cross-check
```

`setup.ps1` installs the pinned Python packages from `requirements.txt` and compiles FastHenry
from source using the `ziglang` pip package (see `scripts/build_fasthenry.ps1` for why it is a
32-bit build). Tool versions are recorded in `results/provenance.json` on every run.

## Where each result comes from

| Result | Script(s) | Output | Runtime* |
|---|---|---|---|
| Closed-form references | `analytic.py` | console | < 1 min |
| FastHenry vs published FEA | `canonical_fh.py` | `results/tables/canonical_fh.csv` | 5 min |
| openEMS vs FastHenry | `canonical_oems.py` | `results/tables/canonical_oems.csv` | ~2 h |
| Comparison with EPC simulation, high-frequency convergence | `sweep_epc.py`, `hf_ladder.py` | `epc_sweep_hf.csv`, `epc_mesh.csv`, `hf_ladder.csv` | 26 min |
| KiCad boards and DRC | `kicad_prims.py`, `kicad_all.py` | `kicad/boards/`, `kicad_drc.csv` | few min |
| Existing open extractor (baseline) | `bench_dcdc.py` | `dcdc_benchmark.csv` | 10 min |
| Bias and uncertainty of ringing-based inductance | `ring_uncertainty.py` | `ring_bias.csv`, `ring_mc.csv` | 1 min |
| Circuit-level validation against measured boards | `circuit_validation.py` | `circuit_validation.csv`, `circuit_calibration_grid.csv` | 6 min |
| Design map for standard fabrication stack-ups | `design_map.py`, `design_map_overshoot.py` | `design_map.csv`, `design_map_points.csv` | 13 min |
| Figures | `figures.py` | `results/figures/*.pdf, *.png` | < 1 min |

\*Measured on a 4-core Intel i5-1035G1 laptop with 12 GB RAM. Fixed seeds are used throughout;
re-running the pipeline reproduces the stored tables bit-for-bit (solver runtimes excepted).

## Repository layout

```
scripts/          all code; each file starts with a docstring explaining the method and assumptions
  analytic.py       closed-form references (Grover bar, exact 2-D loop, ringing formula)
  geom.py           solver-neutral copper geometry and FastHenry exporter
  oems.py           openEMS model builder and impedance extraction
  layouts.py        EPC-style lateral / vertical / optimal power loops (parametric)
  kicad_prims.py    manufacturable copper primitives; kicad_build.py -> .kicad_pcb
  epc_model.py      datasheet-derived EPC2015C ngspice model; spice_sim.py -> commutation bench
data/published/   every external number used, with source, location and confidence (see SOURCES.md)
results/tables/   every computed number (CSV)
results/figures/  figures (PDF and PNG)
kicad/boards/     16 generated boards with DRC reports and fabrication files
patches/          changes applied to the third-party baseline tool
```

## Third-party software

* **fl4p/dcdc-parasitics** (baseline extractor) is cloned by `setup.ps1` at commit
  `12962bb` and is not redistributed here. Two patches are applied:
  * `patches/dcdc-parasitics_kicad10.patch`: two one-line KiCad 10 API compatibility fixes
    (`PCB_VIA::GetWidth` needs a layer argument);
  * `patches/dcdc_diag_all_pad_terminals.patch`: a diagnostic variant in which every pad of
    a device net is connected (used only for the "all pads connected" column of the baseline
    comparison).
* FastHenry 2 (MIT-style licence), openEMS (GPL-3), ngspice (BSD) and KiCad (GPL-3) are
  downloaded or built by `setup.ps1` and keep their own licences.

## Source documents

Published values were transcribed or pixel-digitised from EPC application material and IEEE
papers. The source documents are copyrighted and not included. The digitised values are, so
every downstream result is reproducible without them. See
[`data/published/SOURCES.md`](data/published/SOURCES.md) to re-run the digitisation step.

## Licence

Code: [MIT](LICENSE). Generated data, tables, figures and board files:
[CC BY 4.0](LICENSE-DATA).

## Citation

See [`CITATION.cff`](CITATION.cff). A DOI will be added on publication.
