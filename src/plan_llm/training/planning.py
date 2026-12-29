"""Data split, strict plan extraction and constrained Blocksworld rollouts."""

import hashlib
import json
import re
from dataclasses import dataclass
from pathlib import Path

from plan_llm.evaluation.validator import apply_action, can_perform_action

ACTIONS = {"pick-up", "put-down", "stack", "unstack", "rotate"}
PREDICATES = {"obj", "robot", "table", "above", "on-table", "holding", "hand_free", "top", "aligned"}
RELEASE_EVAL = {
    "align_data_eval.jsonl",
    "stack_data_eval.jsonl",
    "unstack_data_eval.jsonl",
    "reorder_data_eval.jsonl",
    "pack_up_machining_parts_eval.jsonl",
    "prepare_experiment_eval.jsonl",
    "reorganize_room_table_top_eval.jsonl",
}
ATOM = r"""(?:[\w.-]+|'[\w.-]+'|"[\w.-]+")"""
STEP = rf"\[\s*{ATOM}(?:\s*,\s*{ATOM})*\s*\]"
PLAN = re.compile(rf"\[\s*(?:{STEP}(?:\s*,\s*{STEP})*)?\s*\]")


def parse_action_sequence(response):
    """None is malformed. An explicit empty plan is a separate outcome."""
    # Appendix A.2.3 selects the last complete, non-nested block. Ignore
    # unmatched tags outside that block, but require its entire body to parse.
    matches = re.findall(r"<FINAL>((?:(?!<FINAL>).)*?)</FINAL>", response, re.DOTALL)
    if not matches:
        return None
    body = matches[-1].strip()
    if not PLAN.fullmatch(body):
        return None
    return [[s.strip("'\"") for s in re.findall(ATOM, step)] for step in re.findall(STEP, body)]


def facts(rows):
    return {tuple(row) for row in rows}


def consistent(state):
    """Check complete execution states. Goals can be partial conjunctions."""
    objects = {p[1] for p in state if p[0] == "obj"}
    robots = {p[1] for p in state if p[0] == "robot"}
    tables = {p[1] for p in state if p[0] == "table"}
    if not objects or not robots or not tables:
        return False
    placed, occupied, held, above = set(), set(), set(), {}
    for p in state:
        if p[0] not in {"holding", "above", "on-table"}:
            continue
        name, obj, base = p
        if obj in placed or obj not in objects:
            return False
        placed.add(obj)
        if name == "holding":
            if base not in robots or base in held:
                return False
            held.add(base)
        elif name == "on-table":
            if base not in tables:
                return False
        else:
            if base not in objects or base in occupied:
                return False
            occupied.add(base)
            above[obj] = base
    for child, obj in above.items():
        seen = {child}
        while obj in above:
            if obj in seen:
                return False
            seen.add(obj)
            obj = above[obj]
    return (
        placed == objects
        and {p[1] for p in state if p[0] == "top"} == objects - occupied
        and {p[1] for p in state if p[0] == "hand_free"} == robots - held
        and not any(p[0] == "holding" and p[1] in occupied for p in state)
    )


def validate_domain(raw, location):
    """Fail on unsupported training domains before sampling any answers."""
    for step in raw.get("actions", []):
        if step is None:
            continue
        if not isinstance(step, list) or not step or not isinstance(step[0], str) or step[0] not in ACTIONS:
            raise ValueError(f"{location}: unsupported Blocksworld action {step!r}")
    for state in (raw["static_state"], *raw["dynamic_states"]):
        for fact in state:
            if not isinstance(fact, list) or not fact or not isinstance(fact[0], str) or fact[0] not in PREDICATES:
                raise ValueError(f"{location}: unsupported Blocksworld predicate {fact!r}")


def read_problems(path, with_plan=False, *, check_domain=False):
    path = Path(path)
    files = [path] if path.is_file() else sorted(path.glob("*.jsonl"))
    if not files:
        raise FileNotFoundError(f"No JSONL inputs in {path}")
    for file in files:
        count = 0
        with file.open(encoding="utf8") as stream:
            for line_no, line in enumerate(stream, 1):
                if not line.strip():
                    continue
                raw = json.loads(line)
                if check_domain:
                    validate_domain(raw, f"{file}:{line_no}")
                states = raw["dynamic_states"]
                problem = {
                    "static_state": raw["static_state"],
                    "initial_state": states[0],
                    "goal_state": states[-1],
                }
                # Preserve argument order and IDs, ignore predicate order.
                key = [sorted(facts(field)) for field in problem.values()]
                digest = hashlib.sha256(json.dumps(key).encode()).hexdigest()
                if with_plan:
                    plan = raw["actions"]
                    problem["actions"] = plan[:-1] if plan and plan[-1] is None else plan
                yield problem, {"file": str(file), "line": line_no, "key": digest}
                count += 1
        if not count:
            raise ValueError(f"Empty data file: {file}")


def load_training_problems(data_path, eval_path):
    if Path(eval_path).is_dir():
        names = {file.name for file in Path(eval_path).glob("*.jsonl")}
        if names & RELEASE_EVAL and RELEASE_EVAL - names:
            raise FileNotFoundError(
                f"Incomplete release evaluation split: missing {sorted(RELEASE_EVAL - names)}"
            )
    held_out = {meta["key"] for _, meta in read_problems(eval_path)}
    seen, problems, manifest = set(), [], []
    for problem, meta in read_problems(data_path, check_domain=True):
        key = meta["key"]
        if key in held_out:
            reason = "held_out"
        elif key in seen:
            reason = "duplicate"
        elif not consistent(facts(problem["static_state"]) | facts(problem["initial_state"])):
            reason = "invalid_initial"
        else:
            seen.add(key)
            problems.append(problem)
            reason = "keep"
        manifest.append(dict(**meta, decision=reason))
    if not problems:
        raise ValueError("No valid training problems remain after split checks")
    return problems, manifest


def replay_references(data_path, manifest):
    """Separate diagnostic only. Never use reference actions to train or filter."""
    passed = 0
    for (problem, meta), entry in zip(
        read_problems(data_path, with_plan=True), manifest, strict=True
    ):
        if meta["key"] != entry["key"]:
            raise ValueError("Input changed during preflight")
        if entry["decision"] != "keep":
            continue
        result = score_plan(problem, problem["actions"])
        if result.status != "success":
            raise ValueError(f"Reference replay failed at {meta}: {result}")
        passed += 1
    return passed


@dataclass(frozen=True)
class Outcome:
    reward: float
    cost: float
    status: str
    executed: int
    initial_coverage: float


def coverage(state, goal):
    """Eq. (10). The absorbing failure state has no satisfied predicates."""
    if not state:
        return 0.0
    return len(goal & state) / len(goal) if goal else 1.0


def score_plan(problem, actions, lambda_constraint=0.5, truncated=False):
    """Eq. (9)-(11): X_0 through X_T, one cost per attempted action."""
    state = facts(problem["static_state"]) | facts(problem["initial_state"])
    goal = facts(problem["goal_state"])
    initial = coverage(state, goal)
    reward, cost, executed = initial, 0.0, 0
    failure = None
    if truncated or actions is None:
        # No action sequence is available. Represent this as one illegal action.
        failure = "truncated" if truncated else "parse_failure"
        actions = [[]]
    for action in actions:
        applicable = bool(
            state and action and action[0] in ACTIONS and can_perform_action(state, *action)[0]
        )
        successor = apply_action(state, *action) if applicable else set()
        valid = consistent(successor)
        cost += float(not applicable) + lambda_constraint * float(not valid)
        if valid:
            state = successor
            executed += 1
        else:
            # Appendix A.2.4: after an invalid action all later states are empty.
            state = set()
            failure = failure or ("inconsistent" if applicable else "illegal")
        reward += coverage(state, goal)
    # Training diagnostic only. Goals are partial conjunctions. Eq. (12)
    # prints the opposite subset direction and is not used for this flag.
    status = failure or (
        "success" if goal <= state else "incomplete" if actions else "empty_unsolved"
    )
    return Outcome(reward, cost, status, executed, initial)
