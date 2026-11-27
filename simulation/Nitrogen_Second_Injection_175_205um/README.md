# Second nitrogen-injection trial · 175–205 µm

A **new, independent** FBPIC 0.27.0 CPU simulation based on the completed original restricted run. This does not modify either reference run or any other analysis pipeline files.

## Physical setup

The original injector is unchanged: initially N⁵⁺ at `1.0e24 nuclei/m³` with He⁺ at `2.0e24 nuclei/m³`, original plasma entrance and laser parameters, with the original N exit taper 100–110 µm. Helium reaches `5.5e24 nuclei/m³` after that taper.

Second injector (target coordinates in laboratory z):

| z (µm) | Second N⁵⁺ nuclei (10²⁴ m⁻³) | He nuclei (10²⁴ m⁻³) |
|---|---:|---:|
| 110–175 | 0 | 5.5 |
| 175–180 | 0 → 0.2 | 5.5 → 5.0 |
| 180–200 | 0.2 | 5.0 |
| 200–205 | 0.2 → 0 | 5.0 → 5.5 |
| 205 onward | 0 | 5.5 |

The entrance and exit of the second region use half-cosine ramps (zero end derivatives), not sudden steps. In the post-first-taper region, the **pre-K reference electron density** is fixed:

`2*n_He + 5*(n_N_first+n_N_second) = 11e24 m^-3`.

The **fully stripped reference** is larger inside the second region, up to `11.4e24 m^-3` (+3.6%). The actual ionised electron distribution is dynamic and is not guaranteed to follow either static reference. The helium starts as He⁺; the initial electron density in the second plateau is `6.0e24 m^-3`, before He⁺ ionisation, versus `5.5e24 m^-3` in adjacent helium-only regions.

### Why a separate nitrogen species?

First and second nitrogen nuclei are separate N⁵⁺ species, each with independent ADK ionisation targets. The existing `nitrogen_electrons` species tracks the first injector; `second_nitrogen_electrons` tracks the second. The common `electrons` species includes initially loaded neutralising electrons and additional He-ionisation electrons. Do not identify a particle by ID alone; include its species name.

**Key caveat:** This is an exploratory test of a possible second injection stage, not proof of trapping. Strong longitudinal fields do not guarantee an injected bunch. The original density profiles are identical upstream, but stochastic ionisation/PIC evolution is not guaranteed to be bit-for-bit identical to the original run.

## Install and launch

Extract the ZIP into the project root (`~/fbpic-projects/nitrogen-ionization`):

```bash
cd ~/fbpic-projects/nitrogen-ionization
unzip -n "/mnt/c/Users/ollie/Downloads/Second_Nitrogen_Injection_175_205um.zip" -d .
```

Check everything without writing files (validates original run configurations and destination):

```bash
conda activate fbpic
python -u simulation/Nitrogen_Second_Injection_175_205um/run_second_injection.py --self-test
python -u simulation/Nitrogen_Second_Injection_175_205um/run_second_injection.py --dry-run
```

Then start the **new** simulation:

```bash
python -u simulation/Nitrogen_Second_Injection_175_205um/run_second_injection.py
```

It uses the existing baseline at `runs/ionization_run` and completed original restricted case at `runs/restricted_100um_run`. It refuses to overwrite any nonempty run destination with conflicting content. If interrupted **after the first checkpoint**, rerunning the same launch command resumes from the latest checkpoint. Checkpoints are written every 2000 steps; no guaranteed safe resumption is possible if interrupted before iteration 2000. FBPIC ionisation is stochastic; a restart may not reproduce an uninterrupted run particle for particle.

All run files will be saved under:

`runs/second_injection_175_205um_run/`

The log is `runs/second_injection_175_205um.log`. The run is 10800 timesteps with the same 1200×100 grid, Nm=2, and 540 µm moving-window travel as the original restricted simulation. Field and selected-particle snapshots are every 50 steps; unfiltered histories every 200 plus the final 10750, with all three electron populations separately diagnosed. The six species and ionisation levels are checkpointed. An archived frozen run input and prescribed-density profile CSV are written to the new run directory.

The laser centre should encounter the second nitrogen profile at roughly iterations 3600–4200; this is approximate because it is based on the laser's initial z and moving-window speed. Inspect release histories rather than assuming every available nitrogen electron becomes trapped.

## First-pass analysis

You can run this after some snapshots have been saved, or after completion:

```bash
python -u diagnostics/second_injection/quicklook.py
```

This produces CSV and figures under:

`results/01_individual/second_injection_175_205um/`

- Prescribed gas and electron-reference density profiles
- Forward nitrogen-origin charge at K ≥20 and K ≥150 MeV, distinguishing first and second injectors, including the r ≤2 µm subset
- Spectra of the **two separate nitrogen electron species** at selected snapshots
- A first-observed-release history of second-N electrons (when unfiltered ID histories are available)

**The first-pass analysis is not a trapping proof or equivalent to your four-run leading-bunch `F_band,150` selection**: it uses all forward-moving (`u_z ≥ 1`) nitrogen-origin electrons in the saved moving window. Confirm first-bucket trapping, wake boundaries, energy spread and beam loading with subsequent detailed diagnostics before drawing those conclusions.

## What is verified

- Sine-squared entrance, first nitrogen profile and helium correction to 175 µm agree exactly with the original input densities.
- At 190 µm: He = 5.0, second N = 0.2; initial free electron density = 6.0, pre-K = 11.0 and fully stripped = 11.4 (all ×10²⁴ m⁻³).
- At 210 µm: He = 5.5, second N = 0; pre-K = fully stripped = 11.0.
- Density remains nonnegative, no intended post-first-taper pre-K gradient, original laser/grid/time settings unchanged.
- Dry runs and synthetic-data quicklook tests passed in the build environment.

**Not verified here:** a real 10800-step FBPIC run, because the local build environment does not contain FBPIC and your original HDF5 diagnostics are on your laptop.
