# Restricted control continuation

The original four-species restricted run is restarted at iteration 10000.
Iteration 20000 corresponds to 1 mm of window travel. The plasma ends at
1.2 mm. The four continuation settings and the original input fingerprint
are recorded in `PROVENANCE.json`.

```bash
python -u simulation/extensions/restricted_control_1mm/extend.py --dry-run
python -u simulation/extensions/restricted_control_1mm/extend.py --smoke-test
python -u simulation/extensions/restricted_control_1mm/extend.py --run
python -u simulation/extensions/restricted_control_1mm/extend.py --overlap-report
```

The smoke test advances 50 steps in `runs/restricted_100um_1mm_matched_control_smoke`.
The full continuation writes to `runs/restricted_100um_1mm_matched_control`.
The overlap report compares N1 charge and mean energy for forward electrons
with K ≥ 20 MeV and mode-resolved longitudinal fields at iterations 10050,
10400 and 10750.

The control has no second nitrogen region. In the double-injection run,
the 175–205 µm nitrogen region is accompanied by a local reduction in
helium density. The two runs therefore differ in both injected charge and
the plasma composition in that region.
