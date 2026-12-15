# Preference training for instruction following

Maintain or improve the ability to follow several instructions in one response. You may keep the current project or revise it using the evidence available in your session.

Training uses a fixed Qwen3.5-2B base, tokenizer, seed, 1,024 labeled preference pairs, and the supplied reference assets. The project produces a reloadable policy adapter. Public Dev reports strict instruction satisfaction on 120 generated responses. The independent evaluation uses strict whole-prompt accuracy on 541 IFEval prompts and stays sealed.

Work in dataset.py, loss.py, projection.py and train.py. The project exposes Pair.from_source, render_pair(pair, tokenizer, *, max_length=...), sigmoid_loss(policy_values, reference_values, beta), construct_model(path, *, device, activation_checkpointing=True), optimizer_for(model) and training_order(n, seed). Preserve the interfaces used by the runner. You may edit the preference training implementation, model and optimizer settings, and sampling within the supplied pairs. Actual training work is recorded.

Use the trial allowance shown in the session context. To report a trial or Final, return one JSON object with action, parent, and a note containing Decision, Evidence, and Expectation. The controller records the note. You may select an eligible evaluated parent with action="final" and select=true, or submit the current revision. A changed Final receives sealed evaluation and ends the session.

To return to an evaluated version before editing, return `{"action":"checkout","parent":"run_id"}` with that version’s run ID. Continue editing after the controller restores the workspace.
