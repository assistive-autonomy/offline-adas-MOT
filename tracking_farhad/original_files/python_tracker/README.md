# Python tracker

Run the MATLAB-equivalent tracker:

```bash
python3 run_tracker.py
```

The default output is `tracking_results_python.json`. To process another
detection file, pass its path as the first argument. The regression test
matches MATLAB track IDs, classes, states, ordering, and counts exactly while
allowing insignificant floating-point rounding below `1e-9`.

The canonical regression input is SHA-256
`44229e369cc61570d25330d47ce87f979cb64c2b5fe4dbceaf4063c074af7782`.
It produces 246 frames, 294 tracks, and 11,873 tracking rows. The test checks
the input hash first so a different same-named detection file cannot be
mistaken for a tracker mismatch.

Pass `--association-output FILE.json` when the downstream 3D bag writer needs
the private source detection for every track row. This does not add fields to
the MATLAB-compatible tracking JSON.
