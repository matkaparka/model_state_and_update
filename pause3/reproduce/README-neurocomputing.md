# State-based retrieval and BatchNorm in online continual replay

Recompute the published statistics on a CPU from the included per-stream experiment records:

```sh
python -m pip install -r requirements.txt
python -X utf8 -B pause3/reproduce/scripts/reproduce_neuro.py
```

The script checks the available frozen code, links the CIFAR-10 replay coverage records to their original futures,
and compares every statistic against the supplied reference JSON. A successful run prints `IDENTICAL`.
This command aggregates existing runs. The frozen scientific Python files also document the training and evaluation protocols.

Code is MIT-licensed. The authors' experiment records are CC BY 4.0. The archives contain no CIFAR or ImageNet images.
Dataset sources, miniImageNet subset provenance and prepared-array hashes are in the protocol code and dataset metadata.
