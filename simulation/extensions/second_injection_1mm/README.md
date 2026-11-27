# Double-injection continuation

The six-species run resumes from its saved iteration-10000 checkpoint and
continues to iteration 20000. The window travels 1 mm and the plasma ends at
1.2 mm. The launch uses the archived input and verifies the saved species and
field data in the exact checkpoint.

```bash
python -u simulation/extensions/second_injection_1mm/extend.py --dry-run
python -u simulation/extensions/second_injection_1mm/extend.py --smoke-test
python -u simulation/extensions/second_injection_1mm/extend.py --run
python -u simulation/extensions/second_injection_1mm/extend.py --overlap-report
```

The 50-step smoke test writes to `runs/second_injection_175_205um_1mm_extension_smoke`.
The full continuation writes to `runs/second_injection_175_205um_1mm_extension`.
For the joined analysis, use the original diagnostics through iteration
9950 and the extension from 10000. The overlap report compares N1 and N2
charge and mean energy at 10050, 10400 and 10750 using all saved forward
electrons with K ≥ 20 MeV.
