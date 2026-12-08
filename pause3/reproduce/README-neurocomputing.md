# State-based retrieval and BatchNorm in online continual replay

Recompute the published statistics on a CPU from the included per-stream experiment records:

```sh
python -m pip install -r requirements.txt
python -X utf8 -B pause3/reproduce/scripts/reproduce_neuro.py
python -X utf8 -B pause3/reproduce/reproduce_rev_addon.py
```

The script checks the available frozen code, links the CIFAR-10 replay coverage records to their original futures,
and compares every statistic against the supplied reference JSON. A successful run prints `IDENTICAL`.
This command aggregates existing runs. The frozen scientific Python files also document the training and evaluation protocols.

The revision command verifies the archived runs and recomputes the statistics for the 210 jobs in
`pause3/mir/runs/rev_addon/` and the 330 jobs in `pause3/mir/runs/rev_fix/`. It checks each set against its own reference
JSON in `pause3/reproduce/expected/` and prints `IDENTICAL` for each set. The recalibration batch-composition record is
under `pause3/mir/runs/rev_addon/`.

The `freeze.json` files preserve the digests recorded at execution. The accompanying `public_freeze.json` files
validate the published source and record the digests of the original manifests. The runners and analysis entry points
use the public directory layout and release checksums. See [the release freeze inventory](../../FROZEN_FILES.md).

The published records preserve their parsed scientific values. Some floating-point tokens use an equivalent JSON
spelling, and `SHA256SUMS.txt` covers the published compressed files.

Code is MIT-licensed. The authors' experiment records are CC BY 4.0. The archives contain no CIFAR or ImageNet images.
Dataset sources, miniImageNet subset provenance and prepared-array hashes are in the protocol code and dataset metadata.
