# Frozen files and their publication status

Each protocol was fixed before its runs, and the SHA-256 digests of its files (computed after converting CRLF to LF)
were recorded in a freeze manifest. This table checks every manifest entry against this repository: the published files
match their recorded digests; the entries that are not published are listed with the reason. The superseded manifests
record earlier freezes that the later ones replaced; their differing entries are files that were changed before the
replacing freeze.

| Manifest | Status | Entries |
|---|---|---|
| `pause3/capacity/addon_freeze.json` | cloud provisioning or watchdog script (not published) | 4 |
| `pause3/capacity/addon_freeze.json` | internal protocol document in Chinese (not published) | 3 |
| `pause3/capacity/addon_freeze.json` | published, digest matches | 30 |
| `pause3/mir/addon_freeze.json` | cloud provisioning or watchdog script (not published) | 4 |
| `pause3/mir/addon_freeze.json` | internal protocol document in Chinese (not published) | 1 |
| `pause3/mir/addon_freeze.json` | published, digest matches | 12 |
| `pause3/mir/confirm_freeze.json` | cloud provisioning or watchdog script (not published) | 6 |
| `pause3/mir/confirm_freeze.json` | internal protocol document in Chinese (not published) | 2 |
| `pause3/mir/confirm_freeze.json` | published, digest matches | 10 |
| `pause3/mir/confirm_freeze_v1_superseded.json` | cloud provisioning or watchdog script (not published) | 6 |
| `pause3/mir/confirm_freeze_v1_superseded.json` | internal protocol document in Chinese (not published) | 2 |
| `pause3/mir/confirm_freeze_v1_superseded.json` | published, digest matches | 6 |
| `pause3/mir/confirm_freeze_v1_superseded.json` | published, later version (manifest superseded) | 4 |
| `pause3/mir/confirm_freeze_v2_superseded.json` | cloud provisioning or watchdog script (not published) | 6 |
| `pause3/mir/confirm_freeze_v2_superseded.json` | internal protocol document in Chinese (not published) | 2 |
| `pause3/mir/confirm_freeze_v2_superseded.json` | published, digest matches | 9 |
| `pause3/mir/confirm_freeze_v2_superseded.json` | published, later version (manifest superseded) | 1 |
| `pause3/mlp/addon/a1_freeze.json` | internal protocol document in Chinese (not published) | 1 |
| `pause3/mlp/addon/a1_freeze.json` | published, digest matches | 7 |
| `pause3/mlp/addon/a1_freeze_v1_superseded.json` | internal protocol document in Chinese (not published) | 1 |
| `pause3/mlp/addon/a1_freeze_v1_superseded.json` | published, digest matches | 5 |
| `pause3/mlp/addon/a1_freeze_v1_superseded.json` | published, later version (manifest superseded) | 2 |

| Manifest | Entry | Status |
|---|---|---|
| `pause3/capacity/addon_freeze.json` | `pause2/experiments/editor_compare_011/ec_data.py` | published, digest matches |
| `pause3/capacity/addon_freeze.json` | `pause2/experiments/editor_compare_011/ec_eval.py` | published, digest matches |
| `pause3/capacity/addon_freeze.json` | `pause2/experiments/field_prefix_ablation_012/config_dev.json` | published, digest matches |
| `pause3/capacity/addon_freeze.json` | `pause2/experiments/field_prefix_ablation_012/fp_core.py` | published, digest matches |
| `pause3/capacity/addon_freeze.json` | `pause2/experiments/field_prefix_ablation_012/fp_data.py` | published, digest matches |
| `pause3/capacity/addon_freeze.json` | `pause2/experiments/key_thresholds_010/kt_core.py` | published, digest matches |
| `pause3/capacity/addon_freeze.json` | `pause2/experiments/reversal_pilot_009/rv_editor.py` | published, digest matches |
| `pause3/capacity/addon_freeze.json` | `pause2/experiments/reversal_pilot_009/rv_policy.py` | published, digest matches |
| `pause3/capacity/addon_freeze.json` | `pause2/experiments/self_observation_008/so_data.py` | published, digest matches |
| `pause3/capacity/addon_freeze.json` | `pause2/experiments/self_observation_008/so_fetch.py` | published, digest matches |
| `pause3/capacity/addon_freeze.json` | `pause2/experiments/self_observation_008/so_model.py` | published, digest matches |
| `pause3/capacity/addon_freeze.json` | `pause2/experiments/self_observation_008/so_policy.py` | published, digest matches |
| `pause3/capacity/addon_freeze.json` | `pause2/results/qwen3_0.6b_base_acquisition_001/listing.json` | published, digest matches |
| `pause3/capacity/addon_freeze.json` | `pause3/capacity/PLAN.md` | internal protocol document in Chinese (not published) |
| `pause3/capacity/addon_freeze.json` | `pause3/capacity/RUN_PLAN.md` | internal protocol document in Chinese (not published) |
| `pause3/capacity/addon_freeze.json` | `pause3/capacity/addon/PLAN_A23.md` | internal protocol document in Chinese (not published) |
| `pause3/capacity/addon_freeze.json` | `pause3/capacity/addon/cap_a2.py` | published, digest matches |
| `pause3/capacity/addon_freeze.json` | `pause3/capacity/addon/cap_a23_analysis.py` | published, digest matches |
| `pause3/capacity/addon_freeze.json` | `pause3/capacity/addon/cap_roles_addon.py` | published, digest matches |
| `pause3/capacity/addon_freeze.json` | `pause3/capacity/addon/roles_a2/manifest.json` | published, digest matches |
| `pause3/capacity/addon_freeze.json` | `pause3/capacity/addon/roles_a2/public.json.gz` | published, digest matches |
| `pause3/capacity/addon_freeze.json` | `pause3/capacity/addon/roles_a2/roles_dev.json.gz` | published, digest matches |
| `pause3/capacity/addon_freeze.json` | `pause3/capacity/addon/roles_a3/manifest.json` | published, digest matches |
| `pause3/capacity/addon_freeze.json` | `pause3/capacity/addon/roles_a3/public.json.gz` | published, digest matches |
| `pause3/capacity/addon_freeze.json` | `pause3/capacity/addon/roles_a3/roles_dev.json.gz` | published, digest matches |
| `pause3/capacity/addon_freeze.json` | `pause3/capacity/addon/test_cap_addon.py` | published, digest matches |
| `pause3/capacity/addon_freeze.json` | `pause3/capacity/cap_analysis.py` | published, digest matches |
| `pause3/capacity/addon_freeze.json` | `pause3/capacity/cap_core.py` | published, digest matches |
| `pause3/capacity/addon_freeze.json` | `pause3/capacity/cap_data.py` | published, digest matches |
| `pause3/capacity/addon_freeze.json` | `pause3/capacity/cap_run.py` | published, digest matches |
| `pause3/capacity/addon_freeze.json` | `pause3/capacity/data/roles/manifest.json` | published, digest matches |
| `pause3/capacity/addon_freeze.json` | `pause3/capacity/data/roles/public.json.gz` | published, digest matches |
| `pause3/capacity/addon_freeze.json` | `pause3/capacity/data/roles/roles_dev.json.gz` | published, digest matches |
| `pause3/capacity/addon_freeze.json` | `pause3/cloud/a23_host_run.sh` | cloud provisioning or watchdog script (not published) |
| `pause3/capacity/addon_freeze.json` | `pause3/cloud/a23_host_setup.sh` | cloud provisioning or watchdog script (not published) |
| `pause3/capacity/addon_freeze.json` | `pause3/cloud/mirc_control.py` | cloud provisioning or watchdog script (not published) |
| `pause3/capacity/addon_freeze.json` | `pause3/cloud/range_fetch.sh` | cloud provisioning or watchdog script (not published) |
| `pause3/mir/addon_freeze.json` | `pause3/cloud/a4_host_run.sh` | cloud provisioning or watchdog script (not published) |
| `pause3/mir/addon_freeze.json` | `pause3/cloud/a4_host_setup.sh` | cloud provisioning or watchdog script (not published) |
| `pause3/mir/addon_freeze.json` | `pause3/cloud/mirc_control.py` | cloud provisioning or watchdog script (not published) |
| `pause3/mir/addon_freeze.json` | `pause3/cloud/range_fetch.sh` | cloud provisioning or watchdog script (not published) |
| `pause3/mir/addon_freeze.json` | `pause3/mir/addon/PLAN_A4.md` | internal protocol document in Chinese (not published) |
| `pause3/mir/addon_freeze.json` | `pause3/mir/addon/a4_analysis.py` | published, digest matches |
| `pause3/mir/addon_freeze.json` | `pause3/mir/addon/a4_core.py` | published, digest matches |
| `pause3/mir/addon_freeze.json` | `pause3/mir/addon/a4_run.py` | published, digest matches |
| `pause3/mir/addon_freeze.json` | `pause3/mir/addon/test_a4.py` | published, digest matches |
| `pause3/mir/addon_freeze.json` | `pause3/mir/data/mini_source.json` | published, digest matches |
| `pause3/mir/addon_freeze.json` | `pause3/mir/mir_analysis.py` | published, digest matches |
| `pause3/mir/addon_freeze.json` | `pause3/mir/mir_confirm.py` | published, digest matches |
| `pause3/mir/addon_freeze.json` | `pause3/mir/mir_core.py` | published, digest matches |
| `pause3/mir/addon_freeze.json` | `pause3/mir/mir_data.py` | published, digest matches |
| `pause3/mir/addon_freeze.json` | `pause3/mir/mir_run.py` | published, digest matches |
| `pause3/mir/addon_freeze.json` | `pause3/mir/runs/c10_dev1/cifar10_info.json` | published, digest matches |
| `pause3/mir/addon_freeze.json` | `pause3/mir/runs/mini_confirm/mini_info.json` | published, digest matches |
| `pause3/mir/confirm_freeze.json` | `pause2/cloud/rv09_watchdog.sh` | cloud provisioning or watchdog script (not published) |
| `pause3/mir/confirm_freeze.json` | `pause3/cloud/mirc_control.py` | cloud provisioning or watchdog script (not published) |
| `pause3/mir/confirm_freeze.json` | `pause3/cloud/mirc_host_run.sh` | cloud provisioning or watchdog script (not published) |
| `pause3/mir/confirm_freeze.json` | `pause3/cloud/mirc_host_setup.sh` | cloud provisioning or watchdog script (not published) |
| `pause3/mir/confirm_freeze.json` | `pause3/cloud/p3_vast.py` | cloud provisioning or watchdog script (not published) |
| `pause3/mir/confirm_freeze.json` | `pause3/cloud/range_fetch.sh` | cloud provisioning or watchdog script (not published) |
| `pause3/mir/confirm_freeze.json` | `pause3/mir/PLAN.md` | internal protocol document in Chinese (not published) |
| `pause3/mir/confirm_freeze.json` | `pause3/mir/PLAN_CONFIRM.md` | internal protocol document in Chinese (not published) |
| `pause3/mir/confirm_freeze.json` | `pause3/mir/data/mini_source.json` | published, digest matches |
| `pause3/mir/confirm_freeze.json` | `pause3/mir/mir_analysis.py` | published, digest matches |
| `pause3/mir/confirm_freeze.json` | `pause3/mir/mir_confirm.py` | published, digest matches |
| `pause3/mir/confirm_freeze.json` | `pause3/mir/mir_core.py` | published, digest matches |
| `pause3/mir/confirm_freeze.json` | `pause3/mir/mir_data.py` | published, digest matches |
| `pause3/mir/confirm_freeze.json` | `pause3/mir/mir_figures.py` | published, digest matches |
| `pause3/mir/confirm_freeze.json` | `pause3/mir/mir_run.py` | published, digest matches |
| `pause3/mir/confirm_freeze.json` | `pause3/mir/test_mir.py` | published, digest matches |
| `pause3/mir/confirm_freeze.json` | `pause3/mir/test_mir_confirm_analysis.py` | published, digest matches |
| `pause3/mir/confirm_freeze.json` | `pause3/mir/test_mir_confirm_run.py` | published, digest matches |
| `pause3/mlp/addon/a1_freeze.json` | `../p3m_accept.py` | published, digest matches |
| `pause3/mlp/addon/a1_freeze.json` | `../p3m_core.py` | published, digest matches |
| `pause3/mlp/addon/a1_freeze.json` | `../p3m_e1.py` | published, digest matches |
| `pause3/mlp/addon/a1_freeze.json` | `PLAN_A1.md` | internal protocol document in Chinese (not published) |
| `pause3/mlp/addon/a1_freeze.json` | `a1_e2.py` | published, digest matches |
| `pause3/mlp/addon/a1_freeze.json` | `a1_env.py` | published, digest matches |
| `pause3/mlp/addon/a1_freeze.json` | `a1_run.py` | published, digest matches |
| `pause3/mlp/addon/a1_freeze.json` | `test_a1.py` | published, digest matches |
| `pause3/mir/confirm_freeze_v1_superseded.json` | `pause2/cloud/rv09_watchdog.sh` | cloud provisioning or watchdog script (not published) |
| `pause3/mir/confirm_freeze_v1_superseded.json` | `pause3/cloud/mirc_control.py` | cloud provisioning or watchdog script (not published) |
| `pause3/mir/confirm_freeze_v1_superseded.json` | `pause3/cloud/mirc_host_run.sh` | cloud provisioning or watchdog script (not published) |
| `pause3/mir/confirm_freeze_v1_superseded.json` | `pause3/cloud/mirc_host_setup.sh` | cloud provisioning or watchdog script (not published) |
| `pause3/mir/confirm_freeze_v1_superseded.json` | `pause3/cloud/p3_vast.py` | cloud provisioning or watchdog script (not published) |
| `pause3/mir/confirm_freeze_v1_superseded.json` | `pause3/cloud/range_fetch.sh` | cloud provisioning or watchdog script (not published) |
| `pause3/mir/confirm_freeze_v1_superseded.json` | `pause3/mir/PLAN.md` | internal protocol document in Chinese (not published) |
| `pause3/mir/confirm_freeze_v1_superseded.json` | `pause3/mir/PLAN_CONFIRM.md` | internal protocol document in Chinese (not published) |
| `pause3/mir/confirm_freeze_v1_superseded.json` | `pause3/mir/data/mini_source.json` | published, digest matches |
| `pause3/mir/confirm_freeze_v1_superseded.json` | `pause3/mir/mir_analysis.py` | published, digest matches |
| `pause3/mir/confirm_freeze_v1_superseded.json` | `pause3/mir/mir_confirm.py` | published, later version (manifest superseded) |
| `pause3/mir/confirm_freeze_v1_superseded.json` | `pause3/mir/mir_core.py` | published, digest matches |
| `pause3/mir/confirm_freeze_v1_superseded.json` | `pause3/mir/mir_data.py` | published, later version (manifest superseded) |
| `pause3/mir/confirm_freeze_v1_superseded.json` | `pause3/mir/mir_figures.py` | published, digest matches |
| `pause3/mir/confirm_freeze_v1_superseded.json` | `pause3/mir/mir_run.py` | published, digest matches |
| `pause3/mir/confirm_freeze_v1_superseded.json` | `pause3/mir/test_mir.py` | published, later version (manifest superseded) |
| `pause3/mir/confirm_freeze_v1_superseded.json` | `pause3/mir/test_mir_confirm_analysis.py` | published, later version (manifest superseded) |
| `pause3/mir/confirm_freeze_v1_superseded.json` | `pause3/mir/test_mir_confirm_run.py` | published, digest matches |
| `pause3/mir/confirm_freeze_v2_superseded.json` | `pause2/cloud/rv09_watchdog.sh` | cloud provisioning or watchdog script (not published) |
| `pause3/mir/confirm_freeze_v2_superseded.json` | `pause3/cloud/mirc_control.py` | cloud provisioning or watchdog script (not published) |
| `pause3/mir/confirm_freeze_v2_superseded.json` | `pause3/cloud/mirc_host_run.sh` | cloud provisioning or watchdog script (not published) |
| `pause3/mir/confirm_freeze_v2_superseded.json` | `pause3/cloud/mirc_host_setup.sh` | cloud provisioning or watchdog script (not published) |
| `pause3/mir/confirm_freeze_v2_superseded.json` | `pause3/cloud/p3_vast.py` | cloud provisioning or watchdog script (not published) |
| `pause3/mir/confirm_freeze_v2_superseded.json` | `pause3/cloud/range_fetch.sh` | cloud provisioning or watchdog script (not published) |
| `pause3/mir/confirm_freeze_v2_superseded.json` | `pause3/mir/PLAN.md` | internal protocol document in Chinese (not published) |
| `pause3/mir/confirm_freeze_v2_superseded.json` | `pause3/mir/PLAN_CONFIRM.md` | internal protocol document in Chinese (not published) |
| `pause3/mir/confirm_freeze_v2_superseded.json` | `pause3/mir/data/mini_source.json` | published, digest matches |
| `pause3/mir/confirm_freeze_v2_superseded.json` | `pause3/mir/mir_analysis.py` | published, digest matches |
| `pause3/mir/confirm_freeze_v2_superseded.json` | `pause3/mir/mir_confirm.py` | published, digest matches |
| `pause3/mir/confirm_freeze_v2_superseded.json` | `pause3/mir/mir_core.py` | published, digest matches |
| `pause3/mir/confirm_freeze_v2_superseded.json` | `pause3/mir/mir_data.py` | published, digest matches |
| `pause3/mir/confirm_freeze_v2_superseded.json` | `pause3/mir/mir_figures.py` | published, digest matches |
| `pause3/mir/confirm_freeze_v2_superseded.json` | `pause3/mir/mir_run.py` | published, digest matches |
| `pause3/mir/confirm_freeze_v2_superseded.json` | `pause3/mir/test_mir.py` | published, later version (manifest superseded) |
| `pause3/mir/confirm_freeze_v2_superseded.json` | `pause3/mir/test_mir_confirm_analysis.py` | published, digest matches |
| `pause3/mir/confirm_freeze_v2_superseded.json` | `pause3/mir/test_mir_confirm_run.py` | published, digest matches |
| `pause3/mlp/addon/a1_freeze_v1_superseded.json` | `../p3m_accept.py` | published, digest matches |
| `pause3/mlp/addon/a1_freeze_v1_superseded.json` | `../p3m_core.py` | published, digest matches |
| `pause3/mlp/addon/a1_freeze_v1_superseded.json` | `../p3m_e1.py` | published, digest matches |
| `pause3/mlp/addon/a1_freeze_v1_superseded.json` | `PLAN_A1.md` | internal protocol document in Chinese (not published) |
| `pause3/mlp/addon/a1_freeze_v1_superseded.json` | `a1_e2.py` | published, digest matches |
| `pause3/mlp/addon/a1_freeze_v1_superseded.json` | `a1_env.py` | published, digest matches |

## Continual replay revision freezes

The original freezes retain the digests referenced by the execution records. The publication projections verify the
relocated scientific source and the available historical dependencies. Portable runners and analyses use the published
directory layout and verify data against `SHA256SUMS.txt`. The CPU comparison recomputes the scientific statistics from
the released stream records and checks their agreement with the reference JSON.

| Original freeze | Published with matching source digest | Portable runner and analysis | Withheld entries |
|---|---:|---:|---|
| [`pause3/mir/c100/freeze.json`](pause3/mir/c100/freeze.json) | 5 | 0 | 3 provisioning or internal protocol files |
| [`pause3/mir/rev_addon/freeze.json`](pause3/mir/rev_addon/freeze.json) | 4 | 2 | 3 provisioning or transfer files |
| [`pause3/mir/rev_fix/freeze.json`](pause3/mir/rev_fix/freeze.json) | 2 | 2 | 3 provisioning or transfer files |

The publication projections are [rev_addon/public_freeze.json](pause3/mir/rev_addon/public_freeze.json) and
[rev_fix/public_freeze.json](pause3/mir/rev_fix/public_freeze.json). The former includes the two dataset digest manifests
among its matching sources. The final projection also checks the published source of the earlier revision.
| `pause3/mlp/addon/a1_freeze_v1_superseded.json` | `a1_run.py` | published, later version (manifest superseded) |
| `pause3/mlp/addon/a1_freeze_v1_superseded.json` | `test_a1.py` | published, later version (manifest superseded) |
