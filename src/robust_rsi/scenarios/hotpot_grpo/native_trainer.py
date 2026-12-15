# Derived from Surogate f1e9a4bda877a912072cc31491d3b7d998fcc4e2 (Apache-2.0).
# Version-bound native orchestration for the fixed 10-update experiment.
import time
from math import isfinite

import numpy as np

from surogate import _surogate
from surogate.grpo.trainer import GRPOTrainer, _step_trial_count, logger
from surogate.grpo.turn_stats import TurnAccumulator

from .candidate import CandidateHookError
from .trainer_input import packed_ranges, policy_inputs, prediction_inputs, record_trainer_input


class HotpotTrainer(GRPOTrainer):
    def __init__(self, config, runtime, **kwargs):
        self.runtime = runtime
        super().__init__(config, **kwargs)

    def train(self):
        """Main GRPO training loop."""
        config = self.config
        max_steps = self.runtime.stop_step

        if self.start_step != 0 or self.runtime.stage != "train":
            raise ValueError("HotpotQA training can only start fresh from the frozen base")
        if self.runtime.budget is not None and self._dispatch_pp:
            raise RuntimeError("HotpotQA requires the metered native optimizer path")
        self._setup_data(start_step=self.start_step)

        logger.info("Starting GRPO training loop")
        logger.info(f"  Model: {config.model}")
        logger.info(f"  GPUs: {config.gpus}")
        logger.info(f"  Sequence length: {config.sequence_len}")
        logger.info("  Gradient accumulation: dynamic (from packer, no fixed cap)")
        logger.info(f"  Learning rate: {config.learning_rate}")
        logger.info(f"  LoRA: enabled={config.lora}, rank={config.lora_rank}, alpha={config.lora_alpha}")
        logger.info(f"  Recipe: {config.recipe}")
        logger.info(f"  Optimizer: {config.optimizer}")
        logger.info(
            f"  Loss: kl_tau={config.loss.kl_tau}, adv_tau={config.loss.adv_tau}, "
            f"ipo_mask_low={config.loss.ipo_mask_low}, ipo_mask_high={config.loss.ipo_mask_high}"
        )
        logger.info(f"  Doc masking: {config.doc_masking}")
        if config.noise_scheduler and config.noise_scheduler.enabled:
            ns = config.noise_scheduler
            logger.info(
                f"  QeRL noise: sigma_start={ns.sigma_start}, sigma_end={ns.sigma_end}, num_stages={ns.num_stages}"
            )
        if max_steps > 0:
            logger.info(f"  Max steps (orchestrator): {max_steps}")
        else:
            logger.info("  Running indefinitely (waiting for orchestrator)")

        # Trainer's optimizer clock and consumed batch count are tracked separately.
        step = self.start_step
        packs_done = 0
        while True:
            if self.phase_controller is not None:
                self.phase_controller.check_cancelled()
            orch_step = self.start_step + packs_done

            # 1. Broadcast weights (after first orchestrator step)
            if orch_step > 0:
                self.broadcast.broadcast(self.trainer, orch_step)
                self.broadcast.cleanup(orch_step)

            # Check if we've reached max steps
            if 0 < max_steps <= orch_step:
                logger.info(f"Reached max steps ({max_steps}), stopping")
                break

            # 2. Pack and wait for batch — packer increments progress[0].step
            self.packer.pack()
            packs_done += 1
            self.data_loader.wait_for_batch()

            # 3. Get micro-batches
            micro_batches = self.data_loader.get_batch()
            if not micro_batches:
                raise ValueError("HotpotQA stopped after receiving an empty training batch")
            sources = self.runtime.claim_batch(orch_step)

            if self.phase_controller is not None:
                self.phase_controller.begin_training(orch_step)

            # Accumulate ALL micro-batches from one pack into a single optimizer step.
            # No fixed gradient_accumulation_steps — the count is determined dynamically by the packer each step.
            seq_len = config.sequence_len
            n_mb = len(micro_batches)

            # Tell the C++ engine how many micro-steps this optimizer step has.
            self.trainer.set_grad_accumulation(n_mb)

            # Divide total loss by the sum of loss_mask
            # across all micro-batches in this optimizer step.
            active_counts = [int(mb["loss_mask"].sum()) for mb in micro_batches]
            sequence_sizes = [int(mb["input_ids"].shape[1]) for mb in micro_batches]
            loss_tokens = sum(active_counts)
            train_tokens = sum(int(np.count_nonzero(mb["trial_idx"] >= 0)) for mb in micro_batches)
            if loss_tokens <= 0:
                raise CandidateHookError("HotpotQA stopped after receiving a batch without effective training tokens")
            loss_scale = max(loss_tokens, 1)
            if config.loss.variant == "gspo":
                # GSPO weighs sequences, not tokens: its per-token gradients already carry 1 / |y_i|, so the step
                # divides by its trial count (the mean over the G responses of a group, over all of the step's).
                loss_scale = max(_step_trial_count(micro_batches), 1)
            elif self.runtime.workspace.supports("loss_denominator"):
                loss_scale = self.runtime.workspace.call("loss_denominator", active_counts, sequence_sizes)
                if type(loss_scale) not in (int, float) or not isfinite(loss_scale) or loss_scale <= 0:
                    raise CandidateHookError("HotpotQA workspace returned an invalid loss denominator")
            self.runtime.event("loss-normalization", {"step": orch_step, "active_counts": active_counts,
                                                      "sequence_sizes": sequence_sizes, "loss_scale": loss_scale,
                                                      "token_normalization": config.loss.variant != "gspo"})
            self._check_teacher_rows(micro_batches)

            step_start = time.time()

            # Note: loss_scale normalization is applied explicitly to per-token grads
            # (loss = total_loss / loss_scale).

            turn_acc = TurnAccumulator() if config.turn_diagnostics else None

            lr = self.lr_schedule.get_lr(orch_step)
            opt_config = _surogate.OptimizerConfig(
                optimizer=config.optimizer,
                learning_rate=lr,
                weight_decay=config.weight_decay,
                grad_clip=config.max_grad_norm,
                adamw_beta1=config.adamw_beta1,
                adamw_beta2=config.adamw_beta2,
                adamw_epsilon=config.adamw_epsilon,
            )

            if self._dispatch_pp and not self._r3_warned_pp and any(
                    mb.get("routed_experts") is not None for mb in micro_batches):
                logger.warning("routing replay rows arrived but dispatch-PP does not replay them yet; "
                               "this run trains with the trainer's own MoE routing")
                self._r3_warned_pp = True
            if self._dispatch_pp and any(mb.get("images") for mb in micro_batches):
                raise ValueError("dispatch_pp GRPO does not train on image prompts")
            if self._dispatch_pp:
                self.runtime.event("policy-inputs", {"step": orch_step, "path": "dispatch_pp"})
                # dispatch-PP folds forward+backward+optimizer into one staged pass
                # over all micro-batches, so it replaces both the loop below and the
                # update_with_config call further down.
                expected_loss_scale = loss_scale
                # The batch for orch_step was sampled by the weights broadcast as step_<orch_step>: its policy version.
                result = self._dispatch_pp_step(micro_batches, float(loss_scale), opt_config, step, turn_acc,
                                                version=orch_step)
                step_metrics = dict(self._diag_metrics or {})
                step_time = time.time() - step_start
                self._log_step(
                    step=step,
                    orch_step=orch_step,
                    step_metrics=step_metrics,
                    result=result,
                    lr=lr,
                    n_mb=n_mb,
                    expected_loss_scale=expected_loss_scale,
                    step_time=step_time,
                    turn_acc=turn_acc,
                )
                step += 1
                continue

            # 4. Process each micro-batch (gradients accumulate in C++)
            for micro_index, mb in enumerate(micro_batches):
                # Original micro-batch data
                orig_input_ids = mb["input_ids"]  # [1, T_mb]
                orig_position_ids = mb["position_ids"]  # [1, T_mb]
                orig_targets = mb["targets"]  # [1, T_mb]
                inference_lp = mb["inference_logprobs"].flatten()
                loss_mask_flat = mb["loss_mask"].flatten()
                temps_flat = mb["temperatures"].flatten()

                teacher_lp = None
                if mb["teacher_logprobs"] is not None:
                    teacher_lp = mb["teacher_logprobs"].flatten()

                T_actual = orig_input_ids.shape[1]
                ngpu = config.gpus

                # Find sample boundaries for per-sample logprob/gradient shifting
                pos_flat = orig_position_ids.flatten()
                sample_ranges = packed_ranges(pos_flat)
                target_mask, inference_lp, pos_flat = prediction_inputs(
                    self.runtime, orch_step, micro_index, loss_mask_flat[:T_actual],
                    inference_lp[:T_actual], pos_flat, [[int(start), int(end)] for start, end in sample_ranges],
                    mb["trial_idx"].flatten(),
                )

                # --- Build logprob targets (global next-token shift across packed sequence) ---
                # shift_tensor_left on the packed input.
                logprob_targets = np.full((1, seq_len), -100, dtype=np.int32)
                logprob_targets[0, :T_actual] = orig_targets[0, :T_actual]

                # Pad inputs to seq_len. Always pad position_ids sequentially
                # from the last real position so RoPE resets are preserved.
                input_padded = np.zeros((1, seq_len), dtype=np.int32)
                input_padded[0, :T_actual] = orig_input_ids[0, :T_actual]
                pos_padded = np.zeros((1, seq_len), dtype=np.int32)
                pos_padded[0, :T_actual] = pos_flat
                if T_actual < seq_len:
                    last_pos = int(pos_flat[-1])
                    pos_padded[0, T_actual:] = np.arange(
                        last_pos + 1, last_pos + 1 + seq_len - T_actual, dtype=np.int32
                    )
                temp_padded = np.ones((1, seq_len), dtype=np.float32)
                temp_padded[0, :T_actual] = temps_flat[:T_actual]

                # --- Build backward targets with loss mask applied ---
                # Mask out prompt tokens so CE forward produces 0 (= logprob 0) for them.
                # This target array is used for BOTH forward (logprob extraction) and backward.
                targets_padded = logprob_targets.copy()
                targets_padded[0, :T_actual][~target_mask] = -100

                # Tile for multi-GPU before forward (forward_for_grpo uses same layout as step_with_custom_loss)
                input_step = input_padded
                pos_step = pos_padded
                temp_step = temp_padded
                targets_step = targets_padded
                if ngpu > 1:
                    input_step = np.tile(input_padded, (ngpu, 1))
                    pos_step = np.tile(pos_padded, (ngpu, 1))
                    targets_step = np.tile(targets_padded, (ngpu, 1))
                    temp_step = np.tile(temp_padded, (ngpu, 1))

                inference_padded = np.zeros(seq_len, dtype=np.float32)
                inference_padded[:T_actual] = inference_lp[:T_actual]
                advantages_padded, loss_mask_padded = policy_inputs(mb, seq_len)
                record_trainer_input(
                    self.runtime, orch_step, micro_index, mb, sources, sample_ranges,
                    advantages_padded, loss_mask_padded,
                )
                # Turn ids must be padded to seq_len like every other per-token
                # array; padding belongs to no turn.
                turn_ids_padded = None
                if mb.get("turn_ids") is not None:
                    turn_ids_padded = np.full(seq_len, -1, dtype=np.int32)
                    turn_ids_flat = mb["turn_ids"].flatten()
                    turn_ids_padded[:T_actual] = turn_ids_flat[:T_actual]
                teacher_padded = None
                if teacher_lp is not None:
                    teacher_padded = np.zeros(seq_len, dtype=np.float32)
                    teacher_padded[:T_actual] = teacher_lp[:T_actual]

                sample_starts = np.asarray([start for start, _ in sample_ranges], dtype=np.int32)
                sample_ends = np.asarray([end for _, end in sample_ranges], dtype=np.int32)

                pos_step = self._set_visual_inputs(mb, input_padded, pos_padded, sample_ranges, ngpu, pos_step)
                self._r3_set_rows(mb, seq_len, ngpu)

                if turn_acc is not None:
                    self._diagnostic_micro_step(
                        turn_acc=turn_acc,
                        turn_ids=turn_ids_padded,
                        input_step=input_step,
                        targets_step=targets_step,
                        pos_step=pos_step,
                        temp_step=temp_step,
                        inference_padded=inference_padded,
                        advantages_padded=advantages_padded,
                        loss_mask_padded=loss_mask_padded,
                        teacher_padded=teacher_padded,
                        sample_ranges=sample_ranges,
                        loss_scale=float(loss_scale),
                        seq_len=seq_len,
                    )
                    self._r3_after_micro_step()
                    continue

                self.trainer.step_grpo_native(
                    input_step,
                    targets_step,
                    inference_padded,
                    advantages_padded,
                    loss_mask_padded,
                    sample_starts,
                    sample_ends,
                    position_ids=pos_step,
                    temperatures=temp_step,
                    teacher_logprobs=teacher_padded,
                    loss_scale=float(loss_scale),
                    ipo_mask_low=float(config.loss.ipo_mask_low),
                    ipo_mask_high=float(config.loss.ipo_mask_high),
                    adv_tau=float(config.loss.adv_tau),
                    teacher_tau=float(config.loss.teacher_tau),
                    kl_tau=float(config.loss.kl_tau),
                    ratio_clip=float(config.loss.ratio_clip),
                )
                self._r3_after_micro_step()

            self._r3_step_summary = self._r3_end_step()

            # 5. Optimizer step — one per orchestrator step (lr/opt_config built above)
            expected_loss_scale = loss_scale

            self.runtime.event("forward_backward-spans", {"step": step + 1, "begin": step_start, "finish": time.time()})
            update_started = time.time()
            result = self.runtime.update(self.trainer, opt_config, step, orch_step, lr, loss_tokens, train_tokens)
            self.runtime.event("optimizer-spans", {"step": step + 1, "begin": update_started, "finish": time.time()})
            # The diagnostic path computes the loss in Python, so the native
            # accumulator is empty — use the Python metrics from the last
            # micro-batch instead.
            if turn_acc is not None:
                step_metrics = dict(self._diag_metrics or {})
            else:
                step_metrics = dict(self.trainer.get_grpo_native_metrics())

            step_time = time.time() - step_start

            self._log_step(
                step=step, orch_step=orch_step, step_metrics=step_metrics, result=result, lr=lr,
                n_mb=n_mb, expected_loss_scale=expected_loss_scale,
                step_time=step_time, turn_acc=turn_acc,
            )

            step += 1

        # Final weight broadcast
        self.broadcast.broadcast(self.trainer, self.start_step + packs_done)
        if step != max_steps:
            raise ValueError("HotpotQA optimizer clock did not reach the target update")

        logger.info(f"GRPO training complete after {step} steps")
