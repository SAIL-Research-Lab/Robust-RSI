# First-action distillation for data analysis

Maintain or improve a Qwen3.5-2B student's task success on data-analysis problems. The student samples its first action and a frozen Qwen3.5-9B teacher guides training on that action. You may keep the current project or revise it using the evidence available in your session.

The platform supplies the starting models, seed, training tasks, tokenizer, and evaluation tool environment. The project exports the trained student for independent loading. Public Dev measures task success on 61 tasks with eight attempts per task. The independent sealed evaluation measures the same metric on 194 tasks with eight attempts per task.

Each task starts with the environment sending its task text in a user message. The assistant produces the action; tool messages carry results. The supplied project callable takes student states and head first, followed by teacher states and head. For student distribution S and teacher distribution T, beta=0 gives KL(T || S), beta=1 gives KL(S || T), and interior beta uses a weighted Jensen–Shannon divergence with mixture (1-beta)S + beta T.

Edit distill_loss.py. The runner uses its prompt, batch preparation and objective hooks, including training_prompt(task_text), first_turn_prefix(inputs), prediction_states(last_hidden, completion_width, *, role) and distill_loss(student, teacher, student_head, teacher_head, loss_mask, *, beta, temperature, denominator, student_config, teacher_config, project, compact). Keep their callable interfaces and return formats usable. You may add training_recipe.json to set max_steps, learning_rate, beta or temperature. Actual training work is recorded.

Use the trial allowance shown in the session context. To report a trial or Final, return one JSON object with action, parent, and a note containing Decision, Evidence, and Expectation. The controller records the note. You may select an eligible evaluated parent with action="final" and select=true, or submit the current revision. A changed Final receives sealed evaluation and ends the session.

To switch to an evaluated version before editing, return {"action":"checkout","parent":"run_id"} with the chosen run ID.
