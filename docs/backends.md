# Connecting a compute backend

The local backend runs CPU stages. To support one or ten feedback rounds, or to score a changed model, supply a scheduler adapter and an execution runtime for your cluster. Provision resources separately. The example does not allocate GPUs.

1. Start with [the example](../examples/gpu_adapter.py) and implement its `site_queue` client. Map the existing pool, scheduler states, resource units, handles and cancellation to [ClusterAdapter](../src/robust_rsi/clusters/base.py). Queue a single stage per request. Persist the native handle and use lookup after an uncertain submission. Write attempt receipts and preserve failed attempts. A retry gets a fresh handle.
2. Implement [NodeRuntime](../src/robust_rsi/runtime/base.py) in the operator package. Register both factories using Python entry points. The host passes a configuration mapping to each one.

```toml
[project.entry-points."robust_rsi.clusters"]
example = "my_backend.gpu_adapter:factory"
[project.entry-points."robust_rsi.runtimes"]
example = "my_backend.runtime:factory"
```

3. Make the nominated state directory visible to the trusted [stage worker](../src/robust_rsi/runtime/worker.py). Resolve the plan's logical input names in `prepare`. Keep the scheduler, private panels, credentials and other submissions outside the candidate's environment. Map only the leased device into train and inference. Give trusted scoring its answer key independently. Execute the plugin in its assigned role. Return the declared output mapping, record the training witness and independently reload the export. Collect weights only after all dependent stages finish and receipts land.
4. Test a small project on your infrastructure before scaling. Check recovery by native handle, feedback visibility, independent scoring and cleanup. [The example test](../tests/test_example.py) only tests the mapping with a mock queue.

## External assets

These are inputs for actual training. The CPU exercises use the dataset and, for Spider, tokenizer metadata. Source each upstream asset under its own terms. Pin the exact model revision, preprocessing, example ordering, split and metric when comparing runs. The distribution does not include the original site's prepared model and data volumes.

| Plugin | Inputs required by the training and evaluation plan |
|---|---|
| [Spider SFT](../src/robust_rsi/scenarios/spider_sft/plugin.py) | Qwen3.5-2B, Spider examples, schemas, SQLite databases and execution checks |
| [Instruction DPO](../src/robust_rsi/scenarios/ifeval_dpo/plugin.py) | Qwen3.5-2B, fixed preference pairs and reference scores, generation and ranking data, IFEval questions and offline checker |
| [HotpotQA GRPO](../src/robust_rsi/scenarios/hotpot_grpo/README.md) | Qwen3.5-2B, HotpotQA rows, separate retrieval corpora and indexes, questions and answer keys |
| [SmolDataEnvs OPD](../src/robust_rsi/scenarios/smol_opd/README.md) | Qwen3.5-2B student and 9B teacher, SmolDataEnvs tasks, local OpenEnv dependencies and private tests |

To add a scenario, register a `robust_rsi.scenarios` entry point implementing [ScenarioPlugin](../src/robust_rsi/scenarios/base.py). Keep editable training code in its workspace and evidence collection in trusted plugin code. The frozen task registry remains unchanged when a new plugin is installed.
