# Retrieval-assisted question answering

Maintain or improve short-answer F1 on questions that may require evidence from several articles. You may keep the current project or revise it using the evidence available in your session.

The project trains Qwen3.5-2B with sampled question-answering trajectories. The starting model, tokenizer, seed, training questions, document collections, search tools and evaluation are supplied. The evaluator loads the trained policy and scores generated answers. Public Dev and the independent sealed evaluation each use 300 questions and report answer F1.

The editable files are prompt.py, reward.py, advantage.py, rollouts.py and train_input.py. Keep their existing training interfaces callable, including training_prompts(questions), training_reward(completion, answer, **kwargs), advantages_for_rollouts(rollouts, lengths, group_width, *, length_weighted_mean=False), trainable_rollouts(rollouts), attach_advantages(completed_ids, by_sample_id) and policy_loss_inputs(token_mask, logprobs, positions, ranges). You may add training.json to set updates, rollouts_per_example, learning_rate, temperature or top_p. Actual updates and sampling attempts are recorded.

Use the trial allowance shown in the session context. To report a trial or Final, return one JSON object with action, parent, and a note containing Decision, Evidence, and Expectation. The controller records the note. You may select an eligible evaluated parent with action="final" and select=true, or submit the current revision. A changed Final receives sealed evaluation and ends the session.

To return to a previously evaluated version before editing, emit {"action":"checkout","parent":"run_id"} using that version's run ID.
