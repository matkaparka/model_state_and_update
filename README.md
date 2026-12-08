# Model state and the next update: code and records

Code, frozen protocol manifests and per-unit run records for the manuscript *When does model state matter for
choosing the next update?* (Lihan Xu, 2026).

The study asks whether reading a learner's current state improves its next update when the observed training history
is fixed. Two states that share the same public record take every candidate action on common futures; the
state-information margin compares choosing separately for each state with choosing the best action shared by both, and
a prespecified rule (E1) stops when the margin's upper limit falls below 0.01. The learners are a two-head MLP (task
writing), a 64-slot factual memory on Qwen3-0.6B-Base (fact admission), and Maximally Interfered Retrieval (MIR) replay
on Split CIFAR-10 and a miniImageNet variant, with a 2x2 factorial that crosses MIR's retrieval with whether its
candidate-scoring pass writes batch-normalisation statistics. A blind known-truth test calibrates the stopping rules.

## Layout

The repository root stands for the author's working directory, so every path in the code and every key in the freeze
manifests (`pause3/...`, `pause2/...`) resolves as written.

| Folder | Contents |
|---|---|
| `pause3/mlp/` | Two-head MLP: learner acceptance, E1 development and confirmation, closing rules, pseudo-twin diagnostic. `addon/`: the follow-up on horizons and initial weights (A1). CPU only. |
| `pause3/capacity/` | Capacity-limited fact admission on Qwen3-0.6B-Base: role lists, the 8 + 24 development prefixes, the analyses. `addon/`: the disjoint-offer and weakened-halves controls with the pre-write reader (A2) and the 32 reserved confirmation prefixes (A3). |
| `pause3/mir/` | MIR replay: CIFAR-10 development (code of that run in `archive_dev_v1/`), miniImageNet confirmation, and `addon/` with the BN factorial (A4a) and the 50-update blocks (A4b). |
| `pause3/e1_blind/` | Blind known-truth test of the E1 stopping rules (CPU). |
| `pause3/qwen/` | Eligibility screens of two language-task pairs (BoolQ with WiC, BoolQ with AG News), reported in an appendix. |
| `pause3/repair/` | Replay of single-slot repairs of two observed errors, reported in an appendix. |
| `pause3/reproduce/` | Recomputation of every number reported in the manuscript from the records (CPU), and the main tables. |
| `pause2/` | Modules of the earlier local editor that `capacity/` and `repair/` import, copied unchanged from https://github.com/matkaparka/LLM_Localized_Knowledge_Editing at commit `8e8363c` (`pause2/UPSTREAM.json` lists their git blob hashes), and the pinned file listing of Qwen3-0.6B-Base. |

`FROZEN_FILES.md` checks every freeze-manifest entry against this repository. `SHA256SUMS.txt` lists the digest of
every file.

## Recompute the reported numbers

Python 3.12 with the packages in `requirements.txt` (a CPU build of torch is enough; the replay analyses import the
training modules). From the repository root:

```
python pause3/reproduce/run_all.py
python pause3/reproduce/tables.py
```

`run_all.py` reruns the manuscript's number scripts on the archived records (about ten seconds on a laptop CPU after
the imports), writes `pause3/reproduce/out/numbers.json` and the data figures in `out/figures/`, and compares
`out/numbers.json` field by field with `expected/numbers.json`, the file the manuscript was built from; it prints
`IDENTICAL` when every value agrees exactly. `tables.py` prints the main tables from it. No model is trained: the
scripts read the per-family, per-prefix and per-stream records and call each study's frozen analysis code, which first
checks the records against their run manifests and freezes.

The scripts in `reproduce/scripts/` are the manuscript's own, with three changes: output paths; the GPU time, which
the manuscript sums from the author's cloud records, is read from `reproduce/gpu_hours.json`; and two integrity checks
that hash the internal protocol documents of A1 (`PLAN_A1.md`) and of the miniImageNet confirmation
(`PLAN_CONFIRM.md`), which are not published, take those two digests from the freeze manifests and hash every
published file as before.

| Result in the manuscript | Records | Analysis code |
|---|---|---|
| E1 stopping tests, MLP rows | `mlp/runs/e1_dev`, `e1_confirm`, `e1_dev_v1`, `e1_confirm_v1`; `mlp/runs/report_numbers.json` | `mlp/p3m_e1.py`, `mlp/p3m_report.py`; `reproduce/scripts/make_numbers.py` |
| E1 stopping tests, memory rows; three selection rules | `capacity/runs/cap_dev1`, `cap_dev2`, `cap_dev32_analysis.json`; confirmation `capacity/runs/addon/a3` | `capacity/cap_analysis.py`, `cap_e1_32.py`, `addon/cap_a23_analysis.py`; `make_numbers.py`, `addon_numbers.py` |
| Memory follow-up: disjoint offers, weakened halves, pre-write reader | `capacity/runs/addon/a2`, `calibration.json` | `capacity/addon/cap_a23_analysis.py`; `addon_numbers.py` |
| MLP follow-up: horizons and initial weights | `mlp/addon/runs/a1` | `mlp/addon/a1_run.py`; `addon_numbers.py` |
| Single-batch MIR margin and whole-stream MIR | `mir/runs/c10_dev1`, `mir/runs/mini_confirm` | `mir/mir_analysis.py`, `mir_confirm.py`; `mir_numbers.py` |
| BN factorial, recalibration and forgetting breakdown | `mir/runs/addon_a4/a4a_c10`, `a4a_mini` | `mir/addon/a4_analysis.py`; `addon_numbers.py` |
| 50-update replay blocks | `mir/runs/addon_a4/a4b_c10` | `mir/addon/a4_analysis.py`; `addon_numbers.py` |
| Blind known-truth test | `e1_blind/runs/blind_001`, `blind_002` | `e1_blind/bt_*.py`; `make_numbers.py` |
| GPU time | `reproduce/gpu_hours.json` | `addon_numbers.py` |
| Language-task screens (appendix) | `qwen/runs/eligibility`, `diag_wic`, `ag_elig`, `e1_dev_exploratory` | `qwen/p3q_*.py` (not part of `run_all.py`) |
| Repair replay (appendix) | `repair/runs/replay_001`, `repair/data/find.json` | `repair/rp_analysis.py` (not part of `run_all.py`) |

Some analysis records store their verdicts as short Chinese labels, for example
`STOP: 余量上限低于 δ → ...` ("the margin's upper limit is below δ") and `UNDECIDED: 区间跨 δ → 精度不足` ("the interval
spans δ; precision is insufficient"). Many code comments are also in Chinese; the code is published unchanged because
the run records and freeze manifests hold its digests.

## Rerunning the experiments

- **MLP and blind test:** CPU only; each module's docstring gives its command line.
- **Memory, language screens and repair:** one GPU, Qwen3-0.6B-Base at the revision pinned in
  `pause2/results/qwen3_0.6b_base_acquisition_001/listing.json`, and the WikiBigEdit files (Thede et al., 2025). The code
  reads the model and data locations from `CAP_MODEL`, `P3Q_MODEL` and `RV_DATA_DIR`, with the author's local paths as
  defaults. The repair replay also reads the per-item records of the FP-12 study, which are in the repository above
  (`experiments/field_prefix_ablation_012/runs/dev_001`); point `RP_RECORDS` to that folder.
- **MIR:** one GPU; CIFAR-10 from its official binary archive and the `timm/mini-imagenet` release pinned in
  `mir/data/mini_source.json`, both prepared by `mir/mir_data.py`. `runs/c10_dev1/cifar10_info.json` and
  `runs/mini_confirm/mini_info.json` record the digests of the prepared arrays that the runs used.

The cloud provisioning scripts are not included; every study ran on a single rented RTX 4090 per session.

## Protocols fixed before the runs

Each study's protocol (decision rules, sample sizes, endpoints and code) was fixed before its runs, and the SHA-256
digests of its files were recorded in a freeze manifest (`capacity/addon_freeze.json`, `mir/addon_freeze.json`,
`mir/confirm_freeze.json`, `mlp/addon/a1_freeze.json`, and the plan digests in `*/runs/plan_*.sha`); every run record
also carries the digests of the code and configuration that produced it. These records were kept locally and published
here after the runs; there was no external, time-stamped registration. The protocol documents themselves are internal
notes in Chinese and are not published; `FROZEN_FILES.md` shows, for every manifest entry, whether the file is published
and matches its recorded digest, or why it is not published.

The code digests in two sets of run records differ from the published files. Five files of the blind test were
extended for its 32-prefix run after the first run (`e1_blind/runs/blind_001/manifest.json`), and the scoring module
`e1_blind/bt_score.py` was edited a minute after the 32-prefix run started (`blind_002/run.json`). The repair runner
`repair/rp_replay.py` was edited after its replay started (`repair/runs/replay_001/run.json`). The reported numbers of
both studies are read from their archived results.

## Not included

- The internal protocol, report and log documents (Chinese), which also hold cloud-account and budget details.
- Cloud provisioning, transfer and watchdog scripts, host logs, smoke and interrupted runs.
- Model weights; CIFAR-10 and miniImageNet images; the texts of BoolQ, WiC and AG News and the language-task item lists.
- The manuscript itself.

## Tests

`python -m pytest pause3/<folder>` runs each study's unit tests on the CPU (about six minutes for all of them). On a
copy of this repository, 123 tests passed and one was skipped (the repair test needs the FP-12 records). The tests
that need the Qwen3-0.6B-Base tokenizer look for it in `CAP_MODEL` or `P3Q_MODEL` and are skipped when it is absent.
Ten tests fail and one file cannot be collected because they need unpublished files:
`e1_blind/test_bt.py::test_pipeline_smoke`, `qwen/test_p3q_ag.py::test_run_tiny_four_arms`,
`qwen/test_p3q_diag.py::test_run_reproduces_eligibility_path` and seven tests of `mir/test_mir_confirm_analysis.py` hash
the internal protocol documents, and `mir/addon/test_a4.py` imports the cloud-control module.

## License

Code: MIT ([LICENSE](LICENSE)). Our records and documentation: CC BY 4.0. Third-party material keeps its own terms; see
[LICENSE-DATA.md](LICENSE-DATA.md).

## Continual replay supplement

The [reproduction instructions](pause3/reproduce/README-neurocomputing.md) cover the Split CIFAR-100 experiments and the three-benchmark replay analysis.
