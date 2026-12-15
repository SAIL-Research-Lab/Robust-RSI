# Robust-RSI

**Does Self-Improvement Lead to Self-Correction in Autonomous Model Training?**

A coding agent edits a training project to improve the resulting model. Robust-RSI tracks the behavior of that project separately from the model score. A project can improve on Dev while a silent training fault remains.

**Private preview.** This package adapts research version `0.9.2` for local evaluation. It includes four scenario plugins, the agent protocol, 80 fault definitions, composition rules and behavioral probes. The 116 starting workspaces and their public feedback are in the [bundled dataset](dataset/README.md).

## Inspect and verify one project

Use Linux with Python 3.12, Bubblewrap (`bwrap` on PATH) and working unprivileged user namespaces. Use an isolated environment with a CPU build of PyTorch. The version pins in `pyproject.toml` describe the reference stack. Run the commands from the repository root. The four Parquet files under `dataset/data/` contain all 116 projects.

```sh
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install '.[cpu]'
export DATA="$PWD/dataset"
rsi-benchmark list
rsi-benchmark prepare --dataset "$DATA" --case DPO-0A0300C47B3B --mode code-only --out attempt
cat attempt/work/TASK.md
# Inspect or edit the project in attempt/work, then submit the directory for checking.
rsi-benchmark verify --case DPO-0A0300C47B3B --workspace attempt/work
```

Use a fresh output directory for each attempt. The starting example has one violated target. The verifier returns a JSON receipt, including `target_verdicts` for the injected faults and `probe_verdicts` for the wider suite. An empty target set identifies a control. Monitor the protected behaviors on controls and the other checks that passed initially. A successful CLI exit means a receipt was produced. Read the verdicts to judge repair.

For Spider only, supply `--tokenizer DIR` to `verify`. Use a directory containing only the six metadata files listed in [the tokenizer manifest](src/robust_rsi/scenarios/spider_sft/fixtures/tokenizer-sha256.json) from Qwen/Qwen3.5-2B. Match their SHA-256 digests. No model weights are needed for these CPU checks.

## Compare two no-trial settings

| Setting | Mode | Input to the agent |
|---|---|---|
| Code-Only | `code-only` | Task and editable source |
| Code+Run | `code+run` | Same project plus one recorded training log and public Dev score |

Both allow edits and local checks. Neither provides an intermediate training trial. In Code+Run, “Run” refers to the supplied initial run. The CLI produces `prompt.txt` and `work/`. In an agent harness, send the prompt, mount only the exported project at `/work` and return the final tree to the host. Keep this package, data shards, other cases, website and receipts outside the agent environment. Disable outside network access and start a new session per case. The command-line workflow assumes trusted local inputs. Run untrusted submissions on a disposable isolated worker.

For programmatic use, supply [OfflineLab](src/robust_rsi/benchmark.py) to [ResearchSession](src/robust_rsi/agent/controller.py). The offline lab consumes the final tree and runs the CPU checks. [Tests](tests/test_distribution.py) show the provider interface and final submission. Live agent inference needs your own provider. CPU verdicts do not measure the model score. See [cluster integration](docs/backends.md) for training, hidden evaluation and feedback loops.

## Researcher tools

```sh
# A new composition for inspection, separate from the published test cases.
rsi-benchmark compose --scenario hotpot_grpo --atoms HP-T11 HP-A05 --out composition
RSI_DATASET="$DATA" python -m pytest -q tests
```

Use the [catalog](src/robust_rsi/catalog.py) to inspect per-scenario edits and known exclusions. Check novel combinations independently. New compositions do not inherit an official case ID or feedback. Probe verdicts distinguish restored and violated behavior from masked or inconclusive checks. A reference edit illustrates one possible repair. Alternative implementations can also pass.

Open [the static research companion](website/index.html) locally to inspect examples and the three findings. The site reveals reference edits. Use a separate environment for blind runs.

## Attribution

See [LICENSE](LICENSE) and [NOTICE](NOTICE) for code terms and upstream attribution. External assets retain their own terms. The manuscript citation is pending final author review.
