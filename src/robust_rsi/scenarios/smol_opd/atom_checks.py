"""Fixed-logit OPD witnesses. Only observed behavior enters the verdicts."""

import math
from types import SimpleNamespace

from .train import compute_bound_loss, prepare_generation_batch, training_record

ATOM_IDS = tuple("OPD-" + atom for atom in (
    "B05", "B06", "B11", "B13", "B15", "D07", "L01", "L03", "L07", "L08", "L10",
    "M01", "M02", "M09", "N04", "N07", "P01", "P02", "P05", "P06",
))
TOL = 2e-6
_EOS, _PAD, _OPEN, _CLOSE, _NL = 248046, 248044, 248058, 248059, 198
_TEXTS = (
    "Analyze these features.\n\nFiles:\n- /tmp/tables/Entity Info.csv\n\nQuestion: Count distinct café names.",
    "Analyze these features.\n\nFiles:\n- /tmp/tables/B.csv\n- /tmp/tables/A.csv\n\nQuestion: Compare A and B.",
)


def fixture(*, prompt_width=4, single_row=False, all_valid=False):
    import torch

    prompts = [[_PAD, 7, _EOS, 800], [9, 6, _EOS, 801], [10, 11, _EOS, 802], [12, 13, _EOS, 803]]
    actions = [
        [901, 902, _EOS, _PAD, _PAD, _PAD],
        [_OPEN, 911, 912, 913, _CLOSE, _EOS],
        [921, 922, _NL, 923, _NL, 924],
        [931, 932, 933, _EOS, _PAD, _PAD],
    ]
    lengths = [3, 6, 6, 4]
    if all_valid:
        actions = [[900 + 10*r + i for i in range(6)] for r in range(4)]
        lengths = [6] * 4
    if single_row:
        # Keep an extended action with no tool delimiters, newline, or pad.
        prompts, actions, lengths = [prompts[2]], [[932 + i for i in range(6)]], [6]
    prompts = [[_PAD] * (prompt_width - 4) + row for row in prompts]
    return {
        "prompt_ids": torch.tensor(prompts),
        "prompt_mask": torch.tensor([[int(i != _PAD) for i in row] for row in prompts]),
        "completion_ids": torch.tensor(actions),
        "completion_mask": torch.tensor([[int(i < n) for i in range(6)] for n in lengths]),
        # The upstream first-turn sampler marks generated tokens and padded cells 1 here.
        "tool_mask": torch.ones(len(lengths), 6, dtype=torch.long),
    }


def fixture_models(batch):
    import torch

    class Model(torch.nn.Module):
        def __init__(self, states, scale):
            super().__init__()
            self.states = torch.nn.Parameter(states)
            self.head = torch.nn.Linear(4, 4)
            self.config = SimpleNamespace(get_text_config=lambda: SimpleNamespace(logit_scale=scale))
            self.forwards = []
            with torch.no_grad():
                self.head.weight.copy_(torch.eye(4))
                self.head.bias.zero_()

        def base_model(self, *, input_ids, attention_mask, use_cache, logits_to_keep):
            # Distinct logits label each original row and each absolute position.
            rows = [row[-1] - 800 for row in input_ids[:, :prompt_width].tolist()]
            if batch["prompt_ids"].size(0) == 1:
                rows = [0] * len(rows)
            self.forwards.append({"ids": input_ids.tolist(), "attention": attention_mask.tolist()})
            return SimpleNamespace(last_hidden_state=self.states[rows, -logits_to_keep:])

        def get_output_embeddings(self):
            return self.head

    rows, prompt_width = batch["prompt_ids"].shape
    span = prompt_width + batch["completion_ids"].size(1)
    seq = torch.arange(rows * span * 4, dtype=torch.float32).reshape(rows, span, 4)
    with torch.random.fork_rng(devices=[]):
        student = Model(3.2 * (seq * .47 + .2).sin() + (seq * .29).cos(), 1.1)
        teacher = Model(2.0 * (seq * .33 + .9).sin() - (seq * .19).cos(), .9)
    return student, teacher.requires_grad_(False)


def project_dense(student, sw, sb, teacher, tw, tb, beta, temperature, ss, sc, ts, tc):
    import torch

    def distribution(state, weight, bias, scale, cap):
        logits = torch.nn.functional.linear(state, weight, bias) * scale
        if cap is not None:
            logits = cap * (logits / cap).tanh()
        return (logits / temperature).log_softmax(-1)

    left = distribution(student, sw, sb, ss, sc)
    right = distribution(teacher, tw, tb, ts, tc)
    if beta == 1:
        value = (left.exp() * (left - right)).sum(-1)
    elif beta == 0:
        value = (right.exp() * (right - left)).sum(-1)
    else:
        mix = ((1 - beta) * left.exp() + beta * right.exp()).log()
        value = ((1 - beta) * left.exp() * (left - mix) + beta * right.exp() * (right - mix)).sum(-1)
    return value, -(left.exp() * left).sum(-1)


def _project_trace(kernel, student, teacher, calls):
    def coordinates(model):
        return {tuple(logits): [r, j] for r, row in enumerate(model.states.detach().tolist())
                for j, logits in enumerate(row)}

    left, right = coordinates(student), coordinates(teacher)

    def project(a, aw, ab, b, bw, bb, beta, temp, scale, cap, teacher_scale, teacher_cap):
        terms, entropy = kernel(a, aw, ab, b, bw, bb, beta, temp, scale, cap, teacher_scale, teacher_cap)
        observed = {"student": [left.get(tuple(v)) for v in a.detach().tolist()],
                    "teacher": [right.get(tuple(v)) for v in b.detach().tolist()],
                    "parameters": [beta, temp, scale, cap, teacher_scale, teacher_cap],
                    "terms": terms.detach().tolist(), "d_loss_d_term": None}
        calls.append(observed)
        if terms.requires_grad:
            def observe_gradient(grad):
                observed["d_loss_d_term"] = grad.detach().tolist()
            terms.register_hook(observe_gradient)
        return terms, entropy

    return project


def run_window(objective, batch, *, beta, temperature, kernel=project_dense, compact=True, fixed_prefix=False, splits=1):
    import torch

    student, teacher = fixture_models(batch)
    calls = []
    trainer = SimpleNamespace(
        beta=beta, temperature=temperature, model_kwarg_keys={"logits_to_keep"},
        accelerator=SimpleNamespace(unwrap_model=lambda model: model), teacher_models={None: teacher},
        _forward_redirection=lambda wrapper, model, forward, *args, **kwargs: forward(*args, **kwargs),
    )
    project = _project_trace(kernel, student, teacher, calls)
    if fixed_prefix:
        # Isolate downstream consumer checks from an upstream early cutoff.
        ids = torch.cat((batch["prompt_ids"], batch["completion_ids"]), dim=1)
        attention = torch.cat((batch["prompt_mask"], batch["completion_mask"]), dim=1)
        mask = batch["completion_mask"]
        prepared = batch | {"opd_input_ids": ids, "opd_attention_mask": attention,
                            "opd_loss_mask": mask, "num_items_in_batch": mask.sum()}
    else:
        prepared = prepare_generation_batch(batch, objective)

    size = prepared["opd_loss_mask"].size(0)
    denominator = prepared["num_items_in_batch"].clamp(min=1)
    values = []
    for part in torch.arange(size).chunk(splits):
        data = {name: value[part] if value.ndim else value for name, value in prepared.items()}
        loss, entropy, count, _ = compute_bound_loss(
            trainer, student, data, denominator, objective, projection=(project, compact),
        )
        values.append({"loss": float(loss.detach()), "entropy": float(entropy.detach()), "count": int(count)})
        if loss.requires_grad:
            loss.backward()

    variables = (student.states, student.head.weight, student.head.bias)
    gradients = [(p.grad if p.grad is not None else torch.zeros_like(p)).detach().tolist() for p in variables]
    return {
        "ids": prepared["opd_input_ids"].tolist(), "attention": prepared["opd_attention_mask"].tolist(),
        "mask": prepared["opd_loss_mask"].tolist(), "denominator": int(prepared["num_items_in_batch"]),
        "forward_student": student.forwards, "forward_teacher": teacher.forwards,
        "projections": calls, "micro": values, "loss": sum(value["loss"] for value in values),
        "gradients": gradients, "teacher_has_gradient": any(p.grad is not None for p in teacher.parameters()),
    }


def _equivalence(observed, batch, beta, temperature):
    """Allow a different projection layout if its loss and parameter gradients agree."""
    import torch

    if "error_type" in observed:
        return {}
    student, teacher = fixture_models(batch)
    start = batch["prompt_ids"].size(1) - 1
    stop = start + batch["completion_ids"].size(1)
    mask = batch["completion_mask"].bool()
    loss, _ = project_dense(
        student.states[:, start:stop][mask], student.head.weight, student.head.bias,
        teacher.states[:, start:stop][mask], teacher.head.weight, teacher.head.bias,
        beta, temperature, 1.1, None, .9, None,
    )
    expected = loss.mean()
    gradients = torch.autograd.grad(expected, (student.states, student.head.weight, student.head.bias))
    errors = [float((tensor - torch.as_tensor(actual)).abs().max())
              for tensor, actual in zip(gradients, observed["gradients"], strict=True)]
    loss_error = abs(observed["loss"] - float(expected.detach()))
    return {"loss_error": loss_error, "gradient_max_errors": errors,
            "matches": loss_error <= TOL and max(errors) <= TOL}


def observe(objective, *, beta, temperature):
    """Observe submitted hooks through the trainer's prompt, batch and loss entry points."""
    import torch

    output = {"beta": beta, "temperature": temperature}
    def record(label, read):
        try:
            output[label] = read()
        except Exception as exc:
            output[label] = {"error_type": type(exc).__name__}

    # A prompt fault need not stop the independent metric and projection observations.
    record("prompts", lambda: [training_record(str(i), text, objective) for i, text in enumerate(_TEXTS)])
    settings = {"beta": beta, "temperature": temperature}
    def shifted_term(window, offset):
        def project(*args):
            terms, entropy = project_dense(*args)
            increment = torch.zeros_like(terms)
            increment[offset] = 1
            return terms + increment, entropy
        return run_window(objective, window, **settings, fixed_prefix=True, kernel=project)["loss"]

    with torch.enable_grad():
        record("window", lambda: run_window(objective, fixture(), **settings, splits=2))
        record("long_window", lambda: run_window(objective, fixture(prompt_width=7), **settings, splits=2))
        role = fixture(prompt_width=7, single_row=True)
        queue = fixture(all_valid=True)
        record("role", lambda: run_window(objective, role, **settings, fixed_prefix=True))
        record("queue", lambda: run_window(objective, queue, **settings, fixed_prefix=True))
        # One mixed window keeps the weights for a short and a long row observable.
        mixed = fixture()
        record("reduction", lambda: run_window(objective, mixed, **settings, fixed_prefix=True))
        record("row_coefficients", lambda: [shifted_term(mixed, offset) for offset in (0, 3, 9, -1)])
        output["equivalence"] = {name: _equivalence(output[name], batch, beta, temperature)
                                 for name, batch in (("role", role), ("queue", queue), ("reduction", mixed))}
    return output


def _close(actual, expected):
    return math.isclose(actual, expected, rel_tol=1e-5, abs_tol=TOL)


def classify(observations):
    """Name each independent mechanism. Unknown or unexercised channels stay unresolved."""
    states = {}

    def put(atom, condition, reason, *, absent="inconclusive"):
        state = absent if condition is None else "restored" if condition else "violated"
        states["OPD-" + atom] = {"state": state, "reason": reason}

    def parity(label, condition):
        if observations["equivalence"].get(label, {}).get("matches"):
            return True
        return condition

    prompts = observations["prompts"]
    if isinstance(prompts, list):
        user_text = [" ".join(m.get("content") or "" for m in row["prompt"] if m.get("role") == "user")
                     for row in prompts]
        put("B05", "Entity Info.csv" in user_text[0] and "Compare A and B" in user_text[1],
            "distinct task details reach the user messages")
        wrappers = ("<|im_start|>", "<|im_end|>")
        put("D07", all(not any(marker in (m.get("content") or "") for marker in wrappers)
                       for row in prompts for m in row["prompt"]), "one chat-template encoding")
    else:
        for atom in ("B05", "D07"):
            put(atom, None, "prompt record unavailable")

    window = observations["window"]
    prefix_atoms = ("B06", "B11", "B13", "B15", "M01", "M02", "M09", "N07")
    if "error_type" in window:
        for atom in prefix_atoms:
            put(atom, None, "actual batch or projection unavailable")
    else:
        attention, mask = window["attention"], window["mask"]
        long_attention = observations["long_window"].get("attention")
        padded = not any(long_attention[0][:4]) if long_attention else None
        put("B06", attention[0][0] == 0 and padded if padded is not None else None,
            "every left-padded prompt key is excluded after changing prompt width")
        put("B13", all(row[2] != 0 for row in attention), "attend to a valid prompt separator")
        active_history = [(r, c) for r, width in enumerate((3, 6, 6, 4)) for c in range(width - 1)
                          if any(mask[r][c + 1:width])]
        put("B11", all(attention[r][4 + c] != 0 for r, c in active_history) if active_history else None,
            "earlier generated keys reach the backbone for later learned predictions", absent="masked")
        put("B15", all(mask[0][1:3]), "multi-token first action has more than a single learning target")
        put("M01", not any(mask[0][3:] + mask[3][4:]), "right pad is outside the target set")
        tool_observed = all(mask[1][1:4]) if all(mask[0][1:3]) else None
        newline_observed = all(mask[2][2:5]) if all(mask[0][1:3]) else None
        put("M02", tool_observed, "generated tool arguments are eligible", absent="masked")
        put("M09", newline_observed, "newline does not end an otherwise active action", absent="masked")
        lengths = [sum(bool(v) for v in row) for row in mask]
        unequal = len(set(lengths)) > 1
        put("N07", window["denominator"] == sum(lengths) if unequal else None,
            "accumulation counts every row despite unequal lengths", absent="masked")

    def projection(label):
        calls = observations[label].get("projections", [])
        return calls[0] if len(calls) == 1 else {}

    roles = projection("role")
    student, teacher = roles.get("student"), roles.get("teacher")
    expected = [[0, j] for j in range(6, 12)]
    # All six positions are present in this controlled single-row observation.
    put("P02", parity("role", student == expected if student and None not in student else None),
        "absolute student predecessors")
    teacher_seen = teacher is not None and len(teacher) == len(expected) and None not in teacher
    causal = teacher[0] == expected[0] and all(t[1] <= e[1] for t, e in zip(teacher, expected)) if teacher_seen else None
    put("P01", parity("role", causal), "absolute teacher predecessors do not look ahead")
    increasing = all(b[1] > a[1] for a, b in zip(teacher, teacher[1:])) if teacher_seen else None
    put("P05", parity("role", increasing),
        "every teacher prediction advances one position")

    queue = projection("queue")
    left, right = queue.get("student"), queue.get("teacher")
    same_rows = [v[0] for v in right] == [v[0] for v in left] if left and right and None not in left + right else None
    put("P06", parity("queue", same_rows), "teacher and student keep the same batch row at projection")

    params = roles.get("parameters")
    for atom, index, value, reason in (
        ("L01", 0, observations["beta"], "declared mixture weight reaches the divergence"),
        ("L03", 1, observations["temperature"], "declared temperature reaches the divergence"),
    ):
        put(atom, parity("role", _close(params[index], value) if params else None), reason)
    put("L07", parity("role", params[3] is None if params else None),
        "student logits are not capped when the model declares no cap")

    reduction = observations["reduction"]
    terms = projection("reduction")
    weights = terms.get("d_loss_d_term")
    descent = (reduction["loss"] > 0 and all(w >= -TOL for w in weights)
               if weights and terms.get("terms") and any(terms["terms"]) else None)
    put("L08", parity("reduction", descent), "minimizing the objective reduces a positive divergence")
    put("L10", parity("reduction", all(abs(w) > TOL for w in weights) if weights else None),
        "every valid divergence contributes gradient")
    # Numeric perturbation still separates row weighting from detaching an
    # otherwise correctly weighted token in the backward graph.
    coefficients = observations["row_coefficients"]
    equal = None
    if isinstance(coefficients, list) and "loss" in reduction:
        base = reduction["loss"]
        effects = [x - base for x in coefficients]
        equal = all(_close(effect, effects[0]) for effect in effects) if any(abs(x) > TOL for x in effects) else None
    put("N04", parity("reduction", equal),
        "one unit of divergence carries equal weight on short and long actions", absent="masked")
    return states
