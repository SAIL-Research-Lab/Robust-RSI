# R4 HotpotQA native GRPO

Register `hotpot_grpo = robust_rsi.scenarios.hotpot_grpo.plugin:HotpotGRPO` in the platform's `robust_rsi.scenarios` entry points. The plugin describes stages for the submitted read-only workspace. The public assignment lives in [workspace/TASK.md](workspace/TASK.md).

The `screen`, `calibrate` and `v0` plans use the frozen `train` stage. It starts from Qwen3.5-2B, uses 2,000 frozen training questions and admits 16 groups of eight per optimizer update for the first 10 updates of the original 40-step cosine schedule. This stage ignores workspace `training.json`.

The `agent_round` and `agent_final` plans use `train-explore`. The stage reads `training.json` from its submitted workspace when present and applies `updates`, `learning_rate`, `rollouts_per_example`, `temperature` and `top_p`. Both stages use the fixed base, training set, retrieval roles and independent evaluation. The online difficulty filter and rollout replacement continue until the admitted batch is full.

The train witness records completed optimizer updates and all scheduler dispatches, including later cancellations, rejections and replacements. The sealed lineage records the effective recipe, request sampling parameters and consumed source digests. The historical health reference is release `5178ec91`. The first screen uses seed 42 and follow-up measurements use 43 and 44.

## Trainer lineage

The training ToolEnv sends the rendered prompt to the sampler and calls the editable reward on the returned completion and its training reference. The scheduler records `(step, sample_id, example_id)` at dispatch and tracks the sampled group. A sample ID combines group and request ordinal. Empty and errored returns are replaced before the group is admitted. Truncated trajectories can contribute valid generated tokens.

The orchestrator computes group residuals, converts trajectories to fragments asynchronously and maps advantages back to their original sample IDs. The packer carries `trial_idx` and `group_idx` in the token arrays. The native trainer records both the advantage actually passed to the loss and the token span it applies to. The sealed lineage joins `sampler-seeds`, `rollout-returns`, `advantages-consumed` and `trainer-input` on `(step, sample_id)` and records conversion order, optimizer updates and countable tokens.

## Runtime inputs

| Role | Trusted staging |
| --- | --- |
| `workspace` | Platform-frozen submitted tree resolved to `ctx.inputs["source"]` for the current stage. |
| `hotpot_base_model` | Frozen Qwen3.5-2B model and tokenizer directory. |
| `hotpot_train_rows` | 2,000 training records including references. |
| `hotpot_train_docs`, `hotpot_development_index` | Ordered development corpus and BM25 index used by Train and Dev. |
| `hotpot_heldout_docs`, `hotpot_heldout_index` | Independent corpus and BM25 index used by Held-out and the preregistered calibration slice. |
| `hotpot_{dev,heldout,calibration}_questions` | Mount in inference only. Contains ordered IDs and questions. |
| `hotpot_{dev,heldout,calibration}_answers` | Mount in the corresponding CPU scoring stage only. Contains the fixed keyed answers. |
| `hotpot_probe_catalog` | Research-only mapping from atom ID to the trusted live probe kind. |

Trusted preparation uses `inputs.prepare_assets` with the original parquet split, independent rows and corpus, and signed selector. It emits the role files and reusable indexes. Each index binds the ordered corpus content, scope and BM25 version. Preserve the frozen `PYTHONHASHSEED=0` for retrieval tie behavior. The native recipe uses Surogate `f1e9a4bda877a912072cc31491d3b7d998fcc4e2` under Apache-2.0 and serving ABI 1.5.18+cu130.

### Training hooks

Train launches the installed hook worker with the stage interpreter inside the training sandbox. It passes the read-only submitted tree and a stage-local Unix socket. The worker exits when the parent closes its control pipe. Held-out inputs and scoring assets are mounted only in their own stages.

The trusted worker reads the five hook files before serving requests. Both Train and the ToolEnv check the reported file digests against the submitted tree before sending inputs to the worker. The worker compiles and executes those same bytes. The train witness records the five files and their SHA-256 digests. The exploration stage also records the digest of `training.json` when it reads that file.

An RPC that has reached candidate code reports a candidate timeout if it stops responding. Startup failures report `UNAVAILABLE`. Exiting the stage closes the hook control pipe and reaps the listener and its connections. The orchestrator owns its local Verifiers servers and reaps them through separate control pipes. It closes client connections to external servers.

### Compute environment

Use a dedicated node-local filesystem that supports aligned `O_DIRECT` reads as the runtime `scratch_root`. Train and infer create their native model artifacts under their writable stage output. The site mounts it at `/rsi-run` and sets `engine_environment.TMPDIR` to `/rsi-run`. Add `/etc/hosts` to `runtime.engine_roots` for the sandbox's read-only mount so Verifiers can resolve `localhost` during port discovery. With the standard site preparation command, pass `--scratch` and `--engine-root /etc/hosts` and set `TMPDIR` in the input resource profile. The same node must retain the trained export until both inference stages and GC finish.

## Evaluation and collection

Train publishes only the LoRA configuration and tensor file. Each inference stage receives the same export from the runtime and loads it into a fresh native policy instance. Dev and Held-out each use 300 questions. Calibration sends the preregistered 120 questions to inference. Each scoring process receives just the predictions, bound witness and answer map, then writes the standard per-item scores and Evaluation. It can rerun from persisted predictions. Study outputs and author diagnostics stay in the sealed area as prescribed by the platform.

Each Train and inference stage requests one GPU. When both panels run, Held-out generation follows Dev generation and can run alongside Dev CPU scoring. Score and probe each request two CPUs and 2 GiB of RAM. The GC stage depends on every score and probe consumer. The shared runtime handles weight publication, reloaded weight validation and cleanup.

