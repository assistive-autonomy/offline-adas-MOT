# One-command BEVFusion bag pipeline

Run conversion, BEVFusion, detection export, Python tracking, and 3D track
annotation:

```bash
./run_pipeline.sh /absolute/path/to/INPUT_BAG
```

Completed intermediate outputs are checked and safely reused. Detection JSON
reuse is tied to the exact annotation report that produced it, so artifacts
from different GPU inference runs cannot be silently mixed. If tracker code
changes, the tracking artifacts and final bag are rebuilt automatically; the
old final bag is replaced only after its successor passes full verification.
By default the outputs beside the input bag are:

- `INPUT_NAME_bev/`
- `INPUT_NAME_bev_detections.jsonl`
- `INPUT_NAME_bev_tracking_results_python.json`
- `INPUT_NAME_bev_tracking_associations.json`
- `INPUT_NAME_bev_tracked/` (the final bag)

Every message in `INPUT_NAME_bev/` is copied byte-for-byte into the final bag,
then one `/bevfusion/tracks` message is added per detection frame. Add `--view`
to play the final bag in RViz. BEVFusion GPU inference is not
byte-deterministic: a completely fresh inference can change boxes near the
score threshold and therefore change the resulting number of tracks. Preserve
the final bag and detection JSON when an exact regression baseline is needed.
