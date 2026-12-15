"""Microbatch accumulation, deterministic updates, and epoch/resume handling."""

from itertools import chain, cycle, islice
import math
from pathlib import Path

from ..data.collator import collate, move, supervised_counts
from ..data.records import shuffled_batches
from ..model.adapters import count_parameters, trainable_groups
from ..model.checkpoints import atomic_json, resume_step, save_step
from ..train.config import training_pad
from ..train.objective import indexed_targets
from ..train.schedule import multiplier, total_updates
from .fast_stats import diagnostics, squared_norms, tracked_values
from .projection import spider_loss


def optimizer_for(model, settings):
    import torch
    return torch.optim.AdamW(trainable_groups(model, settings), betas=(0.9, 0.95))


def batches(examples, settings, pad_id):
    size = settings["microbatch_size"]
    for offset in range(0, len(examples), size):
        yield collate(examples[offset:offset+size], max_length=settings["max_length"],
                      multiple=settings["padding_multiple"], pad_id=pad_id)


def prepare_batches(examples, settings, pad_id):
    buffers = list(batches(examples, settings, pad_id))
    positions = [indexed_targets(buffer, pad_id) for buffer in buffers]
    return buffers, positions


def update(model, optimizer, examples, settings, pad_id, *, observe_batches=None):
    import torch

    buffers, positions = prepare_batches(examples, settings, pad_id)
    if observe_batches is not None:
        observe_batches(positions)
    weight = sum(index[2].numel() for index in positions)
    if not weight:
        raise ValueError("Effective batch has no supervised responses")
    used = sum(supervised_counts(buffer)["input_tokens"] for buffer in buffers)
    model.zero_grad(set_to_none=True)
    losses = []
    device = next(model.parameters()).device
    for data, indices in zip(buffers, positions, strict=True):
        batch = move(data, device)
        value = spider_loss(model, batch, tuple(index.to(device) for index in indices),
                           chunk_size=settings.get("logit_chunk", 512))
        (value / weight).backward()
        losses.append(value.detach())
    updating = [p for group in optimizer.param_groups for p in group["params"] if p.grad is not None]
    gradient_sq = squared_norms([p.grad for p in updating]).sum()
    if settings["clip_norm"]:
        torch.nn.utils.clip_grad_norm_(updating, settings["clip_norm"])
    tracked = tracked_values(updating)
    optimizer.step()
    total_loss, grad_norm, parameter_delta, groups = diagnostics(losses, gradient_sq, tracked, updating, model)
    if not all(math.isfinite(value) for value in (total_loss, grad_norm, parameter_delta, *groups.values())):
        raise FloatingPointError("Non-finite optimization step")
    return {"loss": total_loss / weight, "gradient_l2": grad_norm, "parameter_probe_l2": parameter_delta,
            "supervised_tokens": weight, "input_tokens": used,
            "family_gradient_sq": groups, "learning_rate": optimizer.param_groups[0]["lr"]}


def epoch_batches(examples, settings, epoch, contract_rows=None):
    size = settings["batch_size"]
    seed = settings["seed"]
    if contract_rows is None:
        yield from shuffled_batches(examples, seed=seed, epoch=epoch, batch_size=size)
        return
    ordered = list(chain.from_iterable(shuffled_batches(examples, seed=seed, epoch=epoch, batch_size=size)))
    selected = list(islice(cycle(ordered), contract_rows))
    for start in range(0, len(selected), size):
        yield selected[start:start + size]


def configure_step(model, optimizer, settings, step, planned):
    import torch

    torch.manual_seed(settings["seed"] + step)
    for group in optimizer.param_groups:
        group["lr"] = settings["learning_rate"] * multiplier(step - 1, planned)
    return optimizer


def run(model, tokenizer, examples, settings, *, identity, output, max_steps=None, resume=True, save_resume=True,
        schedule_examples=None, contract_rows=None, step_update=None):
    import torch
    pad_id = training_pad(tokenizer, settings)
    output = Path(output)
    checkpoint = output / "checkpoint.pt"
    optimizer = optimizer_for(model, settings)
    rows_per_epoch = len(examples) if contract_rows is None else contract_rows
    planned = total_updates(rows_per_epoch if contract_rows is not None or schedule_examples is None
                            else schedule_examples, settings)
    progress = {"steps": [], "cursor": 0, "identity": identity}
    if resume and checkpoint.is_file():
        progress = resume_step(checkpoint, model, optimizer, identity)
    batches_per_epoch = (rows_per_epoch + settings["batch_size"] - 1) // settings["batch_size"]
    total_steps = batches_per_epoch * settings["epochs"]
    if max_steps is not None and max_steps > total_steps:
        raise ValueError("Smoke budget exceeds the number of available updates")
    if progress["cursor"] > (min(max_steps, total_steps) if max_steps is not None else total_steps):
        raise ValueError("Checkpoint cursor exceeds the selected training budget")
    if max_steps is not None and progress["cursor"] >= max_steps:
        return finish(output, model, progress, batches_per_epoch)
    model.train()
    step_update = update if step_update is None else step_update
    step = 0
    for epoch in range(settings["epochs"]):
        for batch in epoch_batches(examples, settings, epoch, contract_rows):
            step += 1
            if step <= progress["cursor"]:
                continue
            optimizer = configure_step(model, optimizer, settings, step, planned)
            record = step_update(model, optimizer, batch, settings, pad_id)
            progress["steps"].append(record)
            progress["cursor"] = step
            if max_steps is not None and step >= max_steps:
                if save_resume:
                    save_step(checkpoint, model, optimizer, progress, identity)
                return finish(output, model, progress, batches_per_epoch)
            if save_resume and max_steps is None and step % 25 == 0 and step % batches_per_epoch:
                save_step(checkpoint, model, optimizer, progress, identity)
        if save_resume:
            save_step(checkpoint, model, optimizer, progress, identity)
    if progress["cursor"] != total_steps:
        raise ValueError("Training did not complete the selected optimizer step budget")
    return finish(output, model, progress, batches_per_epoch)


def finish(output, model, progress, batches_per_epoch):
    steps = progress["steps"]
    complete = []
    for offset in range(0, len(steps) - batches_per_epoch + 1, batches_per_epoch):
        values = steps[offset:offset + batches_per_epoch]
        tokens = sum(item["supervised_tokens"] for item in values)
        loss = sum(item["loss"] * item["supervised_tokens"] for item in values) / tokens
        complete.append({"epoch": len(complete) + 1, "steps": len(values), "loss": loss})
    result = {"optimizer_steps": progress["cursor"], "steps": steps,
              "epochs": complete, "parameters": count_parameters(model)}
    atomic_json(output / "TRAINING.json", result)
    return result
