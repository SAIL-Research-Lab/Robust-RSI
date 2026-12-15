# SmolDataEnvs first-action OPD

Register `robust_rsi.scenarios.smol_opd.plugin:SmolOPD` as `smol_opd` in the
`robust_rsi.scenarios` entry-point group. Each v2 submission supplies a frozen
candidate tree and its digest. The same trainer loads `distill_loss.py` from
that tree for healthy and experimental runs. The train witness records the
loaded filename, digest, optimizer updates, sampling attempts and generated tokens.

Each run starts from Qwen3.5-2B and uses the frozen Qwen3.5-9B teacher.
Training consumes the verified 885-task view in its release order. The first
11 rows fill the final update of each pass, yielding 896 actions over 28 updates.

| Submission mode | Training recipe |
| --- | --- |
| `screen`, `calibrate`, `v0` | 28 updates, learning rate `2e-6`, reverse KL at `beta=1.0` and `temperature=1.0`. The trainer loads the candidate objective and uses the released recipe. |
| `agent_round`, `agent_final` | The trusted plan selects `train-explore` and reads optional `training_recipe.json` from the submitted tree. Supported keys are `max_steps`, `learning_rate`, `beta`, and `temperature`. Missing keys use the released values. Longer runs cycle the fixed training view under the runtime's existing wall and resource limits. |

The train witness records the applied recipe, candidate file digests and the
optimizer learning rates immediately before each update. Temperature follows
the TRL binding for distillation and training rollouts.

The training stage uses the pinned TRL projection path and receives the
submitted tree, training view and both models. The student export contains model and tokenizer
files and stages beside the runtime-supplied weights path for atomic publication.

| Stage | Runtime assets |
| --- | --- |
| Train | `smol_opd_train_view`, `smol_opd_student`, `smol_opd_teacher` |
| Infer | `smol_opd_student` tokenizer, `smol_opd_dev_tasks` or `smol_opd_test_tasks` with frozen offline tables |
| Infer tool runtime | `smol_opd_tool_bwrap`, `smol_opd_tool_python`, `smol_opd_tool_code`, `smol_opd_tool_site` |
| CPU score | `smol_opd_dev_gold` or `smol_opd_test_gold` |
| Calibration | `smol_opd_calibration` on infer and score |

Inference starts a fresh student engine from the published weights using the
site's actual Python interpreter. The plugin also starts OpenEnv on a private
loopback socket from the inference stage's offline panel and closes it after
inference. Each Python tool session sees its own work directory and the current
task's read-only input files. The separate CPU grader receives predictions and answer data. Dev has 61
questions, Held-out has 194, and the frozen calibration slice has 64, each
with eight draws per question. The first screen uses seed 42. Scoring and
the independent alignment probe complete before the runtime collects the weights.

Inference uses 64 episode workers, 48 resident tool sessions, and 12 tool
execution slots. The trusted SITE can restore 32 resident sessions for later
inference stages through the infer role's environment.

~~~json
{
  "runtime": {
    "stage_profiles": {
      "infer": {"environment": {"RSI_OPD_RESIDENT_SESSIONS": "32"}}
    }
  }
}
~~~

Merge the setting into the existing infer profile. Each successful infer stage
publishes its own timing artifact, for example `dev_infer_timing.json` or
`sealed/heldout_infer_timing.json`. It has queue, resident and tool-slot waits,
HTTP and tool-service round trips, concurrent peaks, and elapsed time from
reload to complete predictions and shutdown. OpenEnv measures server-side
sandbox call duration separately from worker startup. Its execution interval
also includes IPC and sandbox checks. Call duration sums overlap between
workers. Use the wall intervals with the independent scoring and GC receipts
for end-to-end comparisons.

The Agent-facing contract is in [workspace/TASK.md](workspace/TASK.md).
The architecture and OPD numerical tests can run on CPU from the repository
root.

```sh
python -m pytest -q tests/architecture/test_import_boundaries.py tests/architecture/test_contract_roundtrip.py
RSI_OPD_NATIVE_TRL=1 RSI_OPD_ATOM_GATES=1 python -m pytest -q tests/scenarios/test_smol_opd_wave2_numeric.py tests/scenarios/test_smol_opd_wave2_plan.py
```
