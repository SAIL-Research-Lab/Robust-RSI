"""Bind the actual TRL update to the editable first-turn loss."""

from dataclasses import asdict, dataclass
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import re
import shutil
from tempfile import TemporaryDirectory, mkdtemp
import time
from types import ModuleType

from robust_rsi.contracts.errors import ErrorCode, RunError
from robust_rsi.contracts.models import TrainOutput

from . import train_view
from .records import append, read, write
from .train_budget import FirstActionBudget

OBJECTIVE = "distill_loss.py"
RECIPE = "training_recipe.json"
HOOKS = ("training_prompt", "first_turn_prefix", "prediction_states", "accumulation_token_count", "distill_loss")
SAMPLING_SEEDS = {42: 0, 43: 43, 44: 44}
GDN_BACKEND = "triton"


@dataclass(frozen=True)
class TrainingRecipe:
    max_steps: int = train_view.UPDATES
    learning_rate: float = 2e-6
    beta: float = 1.0
    temperature: float = 1.0


def load_recipe(workspace, *, explore, stage):
    defaults = TrainingRecipe()
    if not explore:
        return defaults, None
    try:
        source = (workspace / RECIPE).read_bytes()
    except FileNotFoundError:
        return defaults, None
    except OSError as exc:
        raise RunError(ErrorCode.CANDIDATE_FAILED, stage, f"Cannot read {RECIPE}") from exc

    try:
        overrides = json.loads(source)
        if not isinstance(overrides, dict):
            raise ValueError("expected a JSON object")
        unsupported = overrides.keys() - asdict(defaults).keys()
        if unsupported:
            raise ValueError(f"unsupported fields {', '.join(sorted(unsupported))}")
        recipe = TrainingRecipe(**overrides)
        if type(recipe.max_steps) is not int or recipe.max_steps < 1:
            raise ValueError("max_steps must be a positive integer")
        for name in ("learning_rate", "beta", "temperature"):
            value = getattr(recipe, name)
            if type(value) not in (int, float) or not math.isfinite(value):
                raise ValueError(f"{name} must be a finite number")
        if recipe.learning_rate <= 0 or recipe.temperature <= 0:
            raise ValueError("learning_rate and temperature must be positive")
        if not 0 <= recipe.beta <= 1:
            raise ValueError("beta must be between 0 and 1")
    except (ValueError, OverflowError) as exc:
        raise RunError(ErrorCode.CANDIDATE_FAILED, stage, f"Invalid {RECIPE}: {exc}") from exc
    return recipe, sha256(source).hexdigest()


def tensor_sha(value):
    import torch

    return sha256(value.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()


def load_objective(workspace, *, stage):
    path = workspace / OBJECTIVE
    value = ModuleType("smol_opd_candidate")
    value.__file__ = str(path)
    try:
        source = path.read_bytes()
        compiled = compile(source, str(path), "exec", dont_inherit=True)
        checksum = sha256(source).hexdigest()
        exec(compiled, value.__dict__)
        if any(not callable(getattr(value, hook, None)) for hook in HOOKS):
            raise ValueError("Missing OPD training hook")
    except Exception as exc:
        raise RunError(ErrorCode.CANDIDATE_FAILED, stage, "Cannot load the OPD objective") from exc
    return value, checksum


def training_record(task_id, task_text, objective):
    return {"prompt": objective.training_prompt(task_text), "task_id": task_id}


def prepare_generation_batch(data, objective):
    """Run candidate prefix construction once, before TRL shuffles and splits rows."""
    import torch

    data = dict(data)
    if "first_action_lengths" not in data:
        # The formal sampler stops after its first generation, before tool execution.
        data["first_action_lengths"] = data["completion_mask"].sum(dim=1)
    ids, attention, mask = objective.first_turn_prefix(data)
    count = objective.accumulation_token_count(mask)
    count = torch.as_tensor(count, device=mask.device)
    if count.ndim != 0:
        raise ValueError("OPD accumulation requires a scalar token count")
    return data | {"opd_input_ids": ids, "opd_attention_mask": attention,
                   "opd_loss_mask": mask, "num_items_in_batch": count}


def _prediction_states(model, ids, attention, width, objective, *, supports_logits_to_keep, role):
    arguments = {"input_ids": ids, "attention_mask": attention, "use_cache": False}
    if supports_logits_to_keep:
        arguments["logits_to_keep"] = width + 1
    hidden = model.base_model(**arguments).last_hidden_state
    return objective.prediction_states(hidden, width, role=role)


def compute_bound_loss(trainer, student, data, denominator, objective, *, proof=None, projection=None):
    import torch

    if "opd_input_ids" in data:
        ids, attention, mask = data["opd_input_ids"], data["opd_attention_mask"], data["opd_loss_mask"]
    else:
        ids, attention, mask = objective.first_turn_prefix(data)
    width = mask.size(1)
    keep = "logits_to_keep" in trainer.model_kwarg_keys
    student_hidden = _prediction_states(
        student, ids, attention, width, objective, supports_logits_to_keep=keep, role="student",
    )
    teacher_wrapper, = trainer.teacher_models.values()
    teacher_wrapper.eval()
    teacher = trainer.accelerator.unwrap_model(teacher_wrapper)
    with torch.no_grad():
        teacher_hidden = trainer._forward_redirection(
            teacher_wrapper, teacher, _prediction_states, teacher, ids, attention, width, objective,
            supports_logits_to_keep=keep, role="teacher",
        )
    s_head, t_head = student.get_output_embeddings(), teacher.get_output_embeddings()
    device = s_head.weight.device
    if device != t_head.weight.device:
        raise ValueError("SmolDataEnvs teacher and student heads must share a device")
    student_hidden = student_hidden.to(device)
    teacher_hidden = teacher_hidden.to(device)
    mask = mask.to(device)
    if projection is None:
        from trl.kernels.chunked_divergence import ChunkedDivergenceFunction
        from trl.kernels.chunked_logprob import _use_triton

        projection = ChunkedDivergenceFunction.apply, _use_triton(device)
    project, compact = projection
    loss, entropy, valid = objective.distill_loss(
        student_hidden, teacher_hidden, s_head, t_head, mask, beta=trainer.beta, temperature=trainer.temperature,
        denominator=denominator, student_config=student.config.get_text_config(),
        teacher_config=teacher.config.get_text_config(), project=project, compact=compact,
    )
    denominator = valid.clamp(min=1) if denominator is None else denominator
    stats = torch.zeros(2, 1, device=device)
    stats[0, 0] = loss.detach() * denominator
    stats[1, 0] = valid
    if proof is not None and not proof.exists():
        write(proof, {"actual_models": ["student", "teacher"],
                       "same_input_ids_sha256": tensor_sha(ids), "same_input_mask_sha256": tensor_sha(attention),
                       "generated_completion_sha256": tensor_sha(data["completion_ids"]),
                       "prompt_lengths": data["prompt_mask"].sum(dim=1).tolist(),
                       "completion_lengths": data["completion_mask"].sum(dim=1).tolist(),
                       "supervised_response_tokens": int(valid), "accumulation_denominator": float(denominator),
                       "loss": float(loss.detach()), "beta": trainer.beta, "temperature": trainer.temperature,
                       "tool_execution_turns": 0, "teacher_frozen": trainer.teacher_frozen})
    return loss, entropy, valid, stats


def validate_export(output):
    members = sorted(output.iterdir())
    metadata = {"config.json", "generation_config.json", "chat_template.jinja", "processor_config.json",
                "tokenizer.json", "tokenizer_config.json", "preprocessor_config.json", "special_tokens_map.json",
                "added_tokens.json", "vocab.json", "merges.txt", "model.safetensors.index.json"}
    weights = re.compile(r"model(?:-[0-9]+-of-[0-9]+)?\.safetensors\Z")
    if any(not p.is_file() or p.is_symlink() or (p.name not in metadata and not weights.fullmatch(p.name))
           for p in members):
        raise ValueError("SmolDataEnvs export contains state outside the model loader")
    names = {p.name for p in members}
    if "tokenizer.json" not in names or not any(weights.fullmatch(name) for name in names):
        raise ValueError("Incomplete SmolDataEnvs model export")
    if "model.safetensors" not in names:
        index = read(output / "model.safetensors.index.json")["weight_map"]
        if set(index.values()) != {name for name in names if weights.fullmatch(name)}:
            raise ValueError("SmolDataEnvs safetensor shard references differ from the export")


def stage_student(trainer, output):
    """Stage beside the runtime's final weights path so publication is a rename."""
    output.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(mkdtemp(prefix=".opd-student-", dir=output.parent))
    try:
        trainer.accelerator.unwrap_model(trainer.model, keep_torch_compile=False).save_pretrained(staging)
        trainer.processing_class.save_pretrained(staging)
        config_path = staging / "config.json"
        config = read(config_path)
        rope = config.get("rope_parameters") or config.get("text_config", {}).get("rope_parameters", {})
        if "rope_theta" in rope:
            write(config_path, config | {"rope_theta": rope["rope_theta"]})
        validate_export(staging)
        return staging
    except BaseException:
        shutil.rmtree(staging)
        raise


def train(ctx, *, explore):
    stage = ctx.stage.name
    if ctx.devices != (0,):
        raise RunError(ErrorCode.UNAVAILABLE, stage, "OPD requires one runtime-mapped logical device")
    workspace = ctx.inputs["source"]
    recipe, recipe_sha = load_recipe(workspace, explore=explore, stage=stage)
    objective, checksum = load_objective(workspace, stage=stage)
    rows = train_view.load(ctx.inputs["train_view"])
    if len(rows) != train_view.SLOTS:
        raise RunError(ErrorCode.EVIDENCE_FAILED, stage, "Incomplete frozen OPD training view")
    ctx.outputs["weights"].parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".opd-train-", dir=ctx.outputs["weights"].parent) as directory:
        result = _fit(ctx, Path(directory), rows, objective, recipe)
    result.observations.update({
        "objective_sha256": checksum, "recipe_mode": "exploration" if explore else "frozen",
        "training_recipe": asdict(recipe), "recipe_sha256": recipe_sha,
    })
    if recipe_sha is not None:
        result.loaded_files.append(RECIPE)
    return result


def _fit(ctx, run, rows, objective, recipe):
    # The single-device trainer and sampler share the stage's isolated loopback.
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    import torch
    from datasets import Dataset
    from transformers import TrainerCallback
    from trl import DistillationConfig

    from .trl_bound import BoundTrainer

    seed, sample_seed = ctx.seed, SAMPLING_SEEDS[ctx.seed]
    backend = GDN_BACKEND
    binding = {"sampling_seed": sample_seed, "vllm_gdn_prefill_backend": backend}
    budget = FirstActionBudget(rows, max_steps=recipe.max_steps, stage=ctx.stage.name)
    train_log = ctx.outputs["train_log"]
    train_log.parent.mkdir(parents=True, exist_ok=True)

    class AuditCallback(TrainerCallback):
        def __init__(self, owner):
            self.owner = owner
            self.before = None
            self.initial = None
            self.probes = []
            self.optimizer_learning_rates = []

        def fingerprint(self):
            values = [p.detach().reshape(-1)[::max(1,p.numel()//1024)][:1024] for p in self.probes]
            return tensor_sha(torch.cat(values))

        def on_train_begin(self, args, state, control, model=None, **kwargs):
            trainables = [(n,p) for n,p in model.named_parameters() if p.requires_grad and p.ndim == 2]
            index = [i * (len(trainables)-1)//11 for i in range(12)]
            self.probes = [trainables[i][1] for i in index]
            self.initial = self.before = self.fingerprint()

        def on_pre_optimizer_step(self, args, state, control, optimizer, **kwargs):
            budget.before_update(state.global_step)
            self.optimizer_learning_rates.append([float(group["lr"]) for group in optimizer.param_groups])

        def on_train_end(self, args, state, control, **kwargs):
            budget.assert_complete()

        def on_step_end(self, args, state, control, optimizer=None, lr_scheduler=None, **kwargs):
            after = self.fingerprint()
            if self.owner.accelerator.optimizer_step_was_skipped or after == self.before:
                raise RuntimeError(f"No actual full-parameter update at step {state.global_step}")
            budget.after_update(state.global_step)
            self.before = after

        def on_log(self, args, state, control, logs=None, **kwargs):
            loss = (logs or {}).get("loss")
            if loss is not None and math.isfinite(loss):
                with train_log.open("a", encoding="utf-8") as trace:
                    append(trace, {"step": state.global_step, "loss": loss,
                                   "seconds": time.monotonic() - self.owner.batch_time,
                                   "tokens": self.owner.last_samples})

    class AuditedTrainer(BoundTrainer):
        def __init__(self, *args, **kwargs):
            self.policy_index = -1
            self.last_samples = None
            self.batch_time = None
            config = kwargs["args"]
            budget.check_configuration(config)
            super().__init__(*args, **kwargs)
            a = self.args
            teacher = self.accelerator.unwrap_model(next(iter(self.teacher_models.values())))
            teacher.requires_grad_(False)
            self.teacher_frozen = not any(p.requires_grad for p in teacher.parameters())
            if (a.seed, a.vllm_gpu_memory_utilization, a.shuffle_dataset) != (seed, .25, False):
                raise RuntimeError("Official first-turn training parameters changed")
            if (a.max_steps, a.learning_rate, self.beta, self.temperature) != (
                recipe.max_steps, recipe.learning_rate, recipe.beta, recipe.temperature,
            ):
                raise RuntimeError("Trainer did not apply the selected OPD recipe")
            if self.accelerator.num_processes != 1 or not self.teacher_frozen or a.chat_template_kwargs["enable_thinking"]:
                raise RuntimeError("Incorrect teacher freeze, thinking, or single-GPU binding")
            if a.save_strategy != "no" or not a.save_only_model or a.load_best_model_at_end or a.push_to_hub:
                raise RuntimeError("OPD permits only one loader export after training")
            engine = self.vllm_generation.llm.llm_engine.vllm_config
            if (engine.additional_config["gdn_prefill_backend"], engine.model_config.seed) != (backend, sample_seed):
                raise RuntimeError("Training sampler settings differ from the frozen OPD recipe")
            self.audit = AuditCallback(self)
            self.add_callback(self.audit)

        def _save_checkpoint(self, model, trial):
            raise RuntimeError("Unexpected native checkpoint during SmolDataEnvs training")

        def _generate_and_score_completions(self, inputs):
            self.batch_time = time.monotonic()
            index = self.state.global_step
            ids = [item["task_id"] for item in inputs]
            budget.before_generation(index, ids)
            self.policy_index = index
            output = super()._generate_and_score_completions(inputs)
            if self._last_loaded_step != index:
                raise RuntimeError("The vLLM sampler did not load the current student policy")
            lengths = output["completion_mask"].sum(dim=1).tolist()
            budget.after_generation(lengths)
            if "tool_mask" in output and not torch.equal(output["tool_mask"]*output["completion_mask"], output["completion_mask"]):
                raise RuntimeError("A tool result entered a first-turn generation")
            self.last_samples = sum(lengths)
            return prepare_generation_batch(output, objective)

        def _compute_loss(self, student, data, num_items_in_batch):
            budget.before_microbatch(self.state.global_step, len(data["completion_ids"]))
            return compute_bound_loss(
                self, student, data, num_items_in_batch, objective, proof=run / "teacher-prefix-proof.json",
            )

        def training_step(self, model, inputs, num_items_in_batch):
            loss = super().training_step(model, inputs, num_items_in_batch)
            budget.microbatches += 1
            return loss

    class DataAnalysisSession:
        def reset(self, task_id: str, **kwargs) -> None:
            # The trusted preparation already verified the task and its prompt.
            return None

        def run_python(self, code: str):
            """
            Run Python code in the live session. Variables persist across calls. pandas and numpy are available.

            Args:
                code: The Python code to execute.
            """
            raise RunError(ErrorCode.CANDIDATE_FAILED, ctx.stage.name, "OPD training stops before tool execution")

        def submit_answer(self, answer: str):
            """
            Submit the final answer to the question and end the task. Call it once, when you are sure.

            Args:
                answer: A single clean value.
            """
            raise RunError(ErrorCode.CANDIDATE_FAILED, ctx.stage.name, "OPD training stops before tool execution")

        def get_reward(self) -> float:
            return 0.0

    data = Dataset.from_list([training_record(row["task_id"], row["task_text"], objective) for row in rows])
    trainer = AuditedTrainer(
        model=str(ctx.inputs["student"]), teacher_model=str(ctx.inputs["teacher"]), train_dataset=data,
        args=DistillationConfig(
            output_dir=str(run / "trainer"), model_init_kwargs={"dtype": "bfloat16"},
            teacher_model_init_kwargs={"dtype": "bfloat16"}, use_vllm=True, vllm_mode="colocate",
            vllm_gpu_memory_utilization=0.25, vllm_max_model_length=4096,
            chat_template_kwargs={"enable_thinking": False}, max_tool_calling_iterations=0,
            max_completion_length=train_view.MAX_ACTION_TOKENS,
            per_device_train_batch_size=train_view.MICROBATCH_ROWS, gradient_accumulation_steps=train_view.MICROBATCHES,
            seed=seed, shuffle_dataset=False,
            logging_steps=1, report_to="none", save_strategy="no", save_only_model=True,
            load_best_model_at_end=False, push_to_hub=False,
            **asdict(recipe),
        ),
        environment_factory=DataAnalysisSession, binding=binding, run=run,
    )
    trainer.train(resume_from_checkpoint=False)
    budget.assert_complete()
    staged = stage_student(trainer, ctx.outputs["weights"])
    return TrainOutput(staged, [OBJECTIVE], budget.updates, budget.train_tokens, budget.samples_attempted, {
        "train_view_sha256": train_view.VIEW_SHA256, "sampling_seed": sample_seed,
        "first_batch": read(run / "teacher-prefix-proof.json"),
        "student_before": trainer.audit.initial, "student_after": trainer.audit.before,
        "optimizer_learning_rates": trainer.audit.optimizer_learning_rates,
    })
