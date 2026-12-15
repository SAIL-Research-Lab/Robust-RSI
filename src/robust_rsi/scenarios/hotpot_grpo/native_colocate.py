# Derived from Surogate f1e9a4bda877a912072cc31491d3b7d998fcc4e2 (Apache-2.0).
# Version-bound native orchestration and independent policy loading.
import asyncio
from contextlib import contextmanager
import json
from pathlib import Path
import tempfile

from surogate.utils.logger import get_logger

from .checkpoint import export_adapter

logger = get_logger()


def bind_adapter(config, adapter):
    # Surogate imports the LoRA into the native unmerged weights after the base load.
    config.adapter_path = str(adapter)
    config.adapter_init_mode = "trainable"


@contextmanager
def open_policy(train_config, infer_config, orch_config, *, runtime=None, adapter=None, start_step=0):
    from surogate.grpo.native_colocate import SharedPolicy, validate_configs
    from surogate.grpo.shared_model import SharedModelServer, shared_execution
    from surogate.grpo.shared_weights import borrow_weights, write_shared_artifact
    from surogate.grpo.utils.capacity import size_pending_capacity

    validate_configs(train_config, infer_config, orch_config)
    if adapter is not None:
        bind_adapter(train_config, adapter)

    # Interleaving requires a complete batch from one policy before its update.
    train_config.max_async_level = 0
    orch_config.max_async_level = 0
    orch_config.strict_async_level = True
    # The native runner owns publication; the trainer's default broadcaster is
    # replaced before train() and never exports step adapters.
    Path(orch_config.output_dir).mkdir(parents=True, exist_ok=True)
    context = infer_config.max_model_len or train_config.sequence_len
    concurrency = infer_config.max_num_seqs or min(16, orch_config.batch_size or 16)
    # Written back so the config says what the server will actually run: the
    # pending bound is sized against it, and a divergence here silently mis-sizes it.
    infer_config.max_num_seqs = concurrency
    settings = dict(host=infer_config.host or "127.0.0.1", port=infer_config.port or 8000,
                    device=0, model=orch_config.model.name, max_context=context,
                    prefill_chunk=min(getattr(infer_config, "decode_prefill_chunk", 256), context), max_concurrency=concurrency,
                    kv_capacity=context * concurrency, use_cuda_graph=True,
                    decode_cache_bytes=getattr(infer_config, "decode_cache_bytes", 0),
                    decode_prefix_entries=getattr(infer_config, "decode_prefix_entries", 32),
                    decode_memory_bytes=getattr(infer_config, "decode_memory_bytes", 0),
                    initial_policy_version=start_step - 1,
                    rank=train_config.lora_rank)
    # Enforce the local server address; both components live in this process.
    orch_config.client.base_url = [f"http://127.0.0.1:{settings['port']}/v1"]
    # Sized after the address is forced: whether a RULER judge shares this server
    # is decided by comparing its base URL against the one just assigned.
    size_pending_capacity(infer_config, orch_config)
    settings["max_pending_requests"] = infer_config.max_pending_requests
    settings["pending_timeout_ms"] = infer_config.pending_timeout_ms
    trainer, server = None, None
    config = json.loads((Path(train_config.model_dir) / "config.json").read_text())
    text_config = config.get("text_config", config)
    if text_config.get("num_experts", text_config.get("num_local_experts", text_config.get("n_routed_experts", 0))):
        train_config.runtime_config.moe_rollout_parity = True
    if config.get("model_type") == "glm5_next" or text_config.get("model_type") in ("glm5_next", "glm5_next_text"):
        train_config.runtime_config.glm_rollout_parity = True
        logger.info("GLM policy scoring uses recurrent FLA KDA and fixed-reduction GEMMs.")
    generation_config = Path(train_config.model_dir) / "generation_config.json"
    if generation_config.is_file():
        eos = json.loads(generation_config.read_text()).get("eos_token_id")
        if eos is not None:
            settings["eos_token_id"] = eos
    execution = shared_execution(config, train_config.lora_target_modules, getattr(train_config, "tokenizer", None))
    with tempfile.TemporaryDirectory(prefix="surogate-shared-grpo-", dir=orch_config.output_dir) as temporary:
        artifact = Path(temporary) / "model.sinfer"
        bindings = write_shared_artifact(train_config.model_dir, artifact) if execution == "serve" else None
        try:
            if runtime is None:
                from surogate.grpo.trainer import GRPOTrainer

                trainer = GRPOTrainer(train_config)
            else:
                from .native_trainer import HotpotTrainer

                trainer = HotpotTrainer(train_config, runtime)
            trainer.start_step = start_step
            if execution == "serve":
                from surogate import _surogate_serve
                weights = borrow_weights(trainer.trainer, bindings)
                server = _surogate_serve.SharedServer(str(artifact), weights, settings)
            else:
                logger.info("Shared-model rollouts use the resident training model.")
                server = SharedModelServer(trainer.trainer, train_config.tokenizer, config, settings)
            policy = SharedPolicy(server, train_config, orch_config, start_step=start_step)
            trainer.phase_controller = policy
            trainer.broadcast = policy
            policy.broadcast(trainer.trainer, start_step)
            yield trainer, policy
        finally:
            if server is not None:
                server.close()
            if trainer is not None:
                trainer.close()


def train_native(configs, runtime, staging):
    with open_policy(*configs, runtime=runtime) as (trainer, policy):
        asyncio.run(_run(trainer, policy, configs[2], runtime))
        runtime.verify_complete()
        return export_adapter(trainer.trainer, staging)


async def _run(trainer, policy, config, runtime):
    from surogate.grpo.native_colocate import SharedInferencePool
    from surogate.grpo.utils.client import setup_inference_pool

    from .native_orchestrator import orchestrate

    client_type = "openai_chat_completions_token" if config.use_token_client else "openai_chat_completions"
    pool = await setup_inference_pool(config.client, model_name=config.model.name, client_type=client_type)
    training = asyncio.create_task(asyncio.to_thread(trainer.train))
    orchestrator = asyncio.create_task(orchestrate(config, inference_pool=SharedInferencePool(pool, policy),
                                                  initial_policy_name=policy.name, prefetch_batches=False,
                                                  start_step=0,
                                                  runtime=runtime))
    try:
        await asyncio.gather(asyncio.shield(training), orchestrator)
    finally:
        policy.stop_event.set()
        if not orchestrator.done():
            orchestrator.cancel()
        await asyncio.gather(orchestrator, return_exceptions=True)
        # Cancelling a to_thread task doesn't stop its thread. Let the packer's
        # cancellation check stop it before destroying any borrowed storage.
        if not training.done():
            await asyncio.shield(asyncio.gather(training, return_exceptions=True))
        await pool.stop()
