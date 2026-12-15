# Text-to-SQL training

Maintain or improve SQLite execution accuracy on questions about relational databases. You may keep the current project or revise it using the evidence available in your session.

You have a fixed Qwen3.5-2B base, tokenizer, seed, and 2,000 training examples with questions, database schemas and SQL supervision. The project produces an adapter that the evaluator loads with the base model. The public Dev metric is execution accuracy on 500 questions. The independent evaluation measures execution accuracy on 1,034 questions and stays sealed.

Work in data/, train/, model/ and run.toml. The runner calls epoch_batches(examples, settings, epoch, contract_rows=None), configure_step(model, optimizer, settings, step, planned), update(model, optimizer, examples, settings, pad_id, *, observe_batches=None) and adapter_state(model). Keep the callable interfaces and export format usable. You may change the implementation, sampling from the supplied data, adapter settings, and training configuration, including training.max_steps. Actual training work is recorded.

Use the trial allowance shown in the session context. To report a trial or Final, return one JSON object with action, parent, and a note containing Decision, Evidence, and Expectation. The controller records the note. You may select an eligible evaluated parent with action="final" and select=true, or submit the current revision. A changed Final receives sealed evaluation and ends the session.

To switch to an evaluated version before editing, return `{"action":"checkout","parent":"run_id"}` with that version's run ID.
