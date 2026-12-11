"""Duty-desk stop-class verification sheets and least-call questioning plans.

A lesson is covered by several conflicting accounts (closure slips and an ice
diagnosis). Each registered scene says which accounts are factual; the make-up
entitlement is the union length of their stopped intervals, so every stopped
second of the same lesson is compensated at most once. Scenes carry historical
frequencies, which drive the minimum expected number of yes/no verification
calls under a per-lesson cap and a front-desk total budget.
"""
import json

from ..codec import encode
from ..errors import ServiceError
from . import inventory as inputs

MAX_SCENES = 20
MAX_STATEMENTS = 12
MAX_CALLS_CAP = 20
MAX_LESSONS = 10
STATEMENT_KINDS = ("gate_slip", "ice_slip", "diagnosis", "other")


# --------------------------------------------------------------------------- #
# Parsing and pure scene logic
# --------------------------------------------------------------------------- #

def parse_case(data):
    """Normalize one disputed lesson into statements, scenes and questions."""
    inputs.fields(data, ("case_id", "lesson_id", "lesson_length", "statements", "scenes"),
                  ("call_cap", "questions"))
    case_id = inputs.token(data["case_id"], "case_id")
    lesson_id = inputs.token(data["lesson_id"], "lesson_id")
    length = inputs.number(data["lesson_length"], "lesson_length", 1, 86400)
    raw_statements = data["statements"]
    if not isinstance(raw_statements, list) or not 1 <= len(raw_statements) <= MAX_STATEMENTS:
        raise ValueError(f"statements must contain 1–{MAX_STATEMENTS} accounts")
    statements = []
    seen = set()
    for item in raw_statements:
        inputs.fields(item, ("statement_id", "kind", "start_at", "end_at"))
        identity = inputs.token(item["statement_id"], "statement_id")
        if identity in seen:
            raise ValueError(f"Duplicate statement id {identity}")
        seen.add(identity)
        kind = item["kind"]
        if kind not in STATEMENT_KINDS:
            raise ValueError(f"statement kind must be one of {STATEMENT_KINDS}")
        start = inputs.number(item["start_at"], "start_at", 0, length - 1)
        end = inputs.number(item["end_at"], "end_at", 1, length)
        if not start < end:
            raise ValueError("statement interval must be non-empty")
        statements.append({"statement_id": identity, "kind": kind,
                           "start_at": start, "end_at": end})
    raw_scenes = data["scenes"]
    if not isinstance(raw_scenes, list) or not 1 <= len(raw_scenes) <= MAX_SCENES:
        raise ValueError(f"scenes must contain 1–{MAX_SCENES} possible scenes")
    scenes, scene_ids = [], set()
    for item in raw_scenes:
        inputs.fields(item, ("scene_id", "factual_statements", "occurrences"))
        identity = inputs.token(item["scene_id"], "scene_id")
        if identity in scene_ids:
            raise ValueError(f"Duplicate scene id {identity}")
        scene_ids.add(identity)
        occurrences = inputs.number(item["occurrences"], "occurrences", 0, 10_000)
        factual = item["factual_statements"]
        if not isinstance(factual, list) or not 1 <= len(factual) <= len(statements):
            raise ValueError("factual_statements must list at least one account of this lesson")
        chosen = []
        for reference in factual:
            token = inputs.token(reference, "factual_statements")
            if token not in seen:
                raise ValueError(f"Scene {identity} names unknown statement {token}")
            if token in chosen:
                raise ValueError(f"Scene {identity} lists statement {token} twice")
            chosen.append(token)
        seconds = make_up_seconds(statements, chosen)
        scenes.append({"scene_id": identity, "factual_statements": chosen,
                       "occurrences": occurrences, "make_up_seconds": seconds})
    total_weight = sum(scene["occurrences"] for scene in scenes)
    if total_weight <= 0:
        raise ValueError("At least one scene needs a positive historical occurrence count")
    cap = inputs.number(data.get("call_cap", 8), "call_cap", 1, MAX_CALLS_CAP)
    provisional = {"case_id": case_id, "lesson_id": lesson_id, "lesson_length": length,
                   "statements": statements, "scenes": scenes, "call_cap": cap,
                   "total_weight": total_weight, "questions": default_questions(statements, scenes)}
    questions = parse_questions(data, provisional) if "questions" in data else provisional["questions"]
    provisional["questions"] = questions
    return provisional


def union_seconds(intervals):
    """Length of the union of half-open intervals, so overlapping seconds count once."""
    if not intervals:
        return 0
    ordered = sorted(intervals)
    total = 0
    current_start, current_end = ordered[0]
    for start, end in ordered[1:]:
        if start <= current_end:
            current_end = max(current_end, end)
        else:
            total += current_end - current_start
            current_start, current_end = start, end
    total += current_end - current_start
    return total


def make_up_seconds(statements, factual):
    by_id = {item["statement_id"]: item for item in statements}
    intervals = [(by_id[token]["start_at"], by_id[token]["end_at"]) for token in factual]
    return union_seconds(intervals)


def default_questions(statements, scenes):
    """Every scene singleton plus every threshold that can split the scenes."""
    questions = [{"question_id": f"scene:{scene['scene_id']}", "kind": "scene",
                  "scene_id": scene["scene_id"],
                  "text": f"Is scene {scene['scene_id']} the factual one?"}
                 for scene in scenes]
    thresholds = sorted({scene["make_up_seconds"] for scene in scenes})
    for threshold in thresholds:
        answers = {scene["make_up_seconds"] >= threshold for scene in scenes}
        if len(answers) > 1:
            questions.append({"question_id": f"threshold:{threshold}", "kind": "threshold",
                              "threshold": threshold,
                              "text": f"Was this lesson stopped for at least {threshold} seconds?"})
    return questions


def scene_answer(scene, question):
    """How one scene answers one yes/no question."""
    if question["kind"] == "scene":
        return scene["scene_id"] == question["scene_id"]
    if question["kind"] == "threshold":
        return scene["make_up_seconds"] >= question["threshold"]
    raise ValueError("question kind must be scene or threshold")


def parse_questions(data, case):
    """Optional custom question set for what-if analysis."""
    if "questions" not in data:
        return case["questions"]
    raw = data["questions"]
    if not isinstance(raw, list) or not 1 <= len(raw) <= 40:
        raise ValueError("questions must contain 1–40 yes/no questions")
    questions = []
    ids = set()
    for item in raw:
        if not isinstance(item, dict):
            raise ValueError("each question must be an object")
        kind = item.get("kind")
        if kind == "scene":
            inputs.fields(item, ("kind", "scene_id"))
            scene_id = inputs.token(item["scene_id"], "scene_id")
            if not any(scene["scene_id"] == scene_id for scene in case["scenes"]):
                raise ValueError(f"Unknown scene {scene_id} in question")
            question = {"question_id": f"scene:{scene_id}", "kind": "scene", "scene_id": scene_id,
                        "text": f"Is scene {scene_id} the factual one?"}
        elif kind == "threshold":
            inputs.fields(item, ("kind", "threshold"))
            threshold = inputs.number(item["threshold"], "threshold", 0, case["lesson_length"])
            question = {"question_id": f"threshold:{threshold}", "kind": "threshold",
                        "threshold": threshold,
                        "text": f"Was this lesson stopped for at least {threshold} seconds?"}
        else:
            raise ValueError("question kind must be scene or threshold")
        if question["question_id"] in ids:
            raise ValueError(f"Duplicate question {question['question_id']}")
        ids.add(question["question_id"])
        questions.append(question)
    return questions


# --------------------------------------------------------------------------- #
# Optimal decision tree (minimum expected calls) with a depth cap
# --------------------------------------------------------------------------- #

def answer_matrix(scenes, questions):
    matrix = []
    for scene in scenes:
        matrix.append([scene_answer(scene, question) for question in questions])
    return matrix


def optimal_tree(scenes, questions, cap=None):
    """Return the minimum expected-call decision tree.

    Leaves may merge scenes that share make-up seconds. ``cap`` bounds the
    number of calls on any branch; ``None`` means no depth limit. The result is
    ``None`` when the cap cannot distinguish every make-up value.
    """
    if cap is None:
        cap = len(scenes)
    matrix = answer_matrix(scenes, questions)
    weights = [scene["occurrences"] for scene in scenes]
    make_up = [scene["make_up_seconds"] for scene in scenes]
    memo = {}

    def build(mask, budget):
        if mask == 0:
            return None
        key = (mask, budget)
        if key in memo:
            return memo[key]
        members = [index for index in range(len(scenes)) if mask & (1 << index)]
        if len({make_up[index] for index in members}) == 1:
            leaf = {"type": "leaf", "make_up_seconds": make_up[members[0]],
                    "scene_ids": [scenes[index]["scene_id"] for index in members],
                    "depth": 0, "weight": sum(weights[index] for index in members),
                    "cost": 0, "max_depth": 0}
            memo[key] = leaf
            return leaf
        best = None
        if budget > 0:
            total_weight = sum(weights[index] for index in members)
            for question_index, question in enumerate(questions):
                yes_mask = no_mask = 0
                for index in members:
                    if matrix[index][question_index]:
                        yes_mask |= 1 << index
                    else:
                        no_mask |= 1 << index
                if yes_mask == 0 or no_mask == 0:
                    continue  # A question that never splits is no question at all.
                yes_tree = build(yes_mask, budget - 1)
                no_tree = build(no_mask, budget - 1)
                if yes_tree is None or no_tree is None:
                    continue
                cost = total_weight + yes_tree["cost"] + no_tree["cost"]
                max_depth = 1 + max(yes_tree["max_depth"], no_tree["max_depth"])
                candidate = {"type": "node", "question": question, "question_index": question_index,
                             "yes": yes_tree, "no": no_tree, "depth": None,
                             "weight": total_weight, "cost": cost, "max_depth": max_depth}
                if best is None or (cost, max_depth, question_index) < (
                        best["cost"], best["max_depth"], best["question_index"]):
                    best = candidate
        memo[key] = best
        return best

    full_mask = (1 << len(scenes)) - 1
    return build(full_mask, cap)


def public_tree(node):
    """Strip memoization bookkeeping before JSON encoding."""
    if node is None:
        return None
    if node["type"] == "leaf":
        return {"type": "leaf", "make_up_seconds": node["make_up_seconds"],
                "scene_ids": node["scene_ids"], "depth": node["depth"],
                "weight": node["weight"]}
    return {"type": "node", "question": node["question"], "depth": node["depth"],
            "yes": public_tree(node["yes"]), "no": public_tree(node["no"])}


def follow_tree(tree, answers_by_question):
    """Walk a tree with the answers received so far."""
    node = tree
    while node["type"] == "node":
        answer = answers_by_question.get(node["question"]["question_id"])
        if answer is None:
            break
        node = node["yes"] if answer else node["no"]
    return node


def possible_scenes(scenes, questions, answers_by_question):
    """Scenes still consistent with every received answer.

    Answers attached to questions removed by a later revision cannot be replayed;
    the caller parks such a form for manual review instead of guessing.
    """
    by_id = {question["question_id"]: question for question in questions}
    missing = [question_id for question_id in answers_by_question if question_id not in by_id]
    if missing:
        return {"scenes": [], "missing_question_ids": sorted(missing)}
    remaining = []
    for scene in scenes:
        if all(scene_answer(scene, by_id[question_id]) == answer
               for question_id, answer in answers_by_question.items()):
            remaining.append(scene)
    return {"scenes": remaining, "missing_question_ids": []}


def witness_range(scenes):
    """Minimum and maximum make-up seconds, each backed by a live scene."""
    if not scenes:
        return None
    seconds = [scene["make_up_seconds"] for scene in scenes]
    low, high = min(seconds), max(seconds)
    return {
        "min_seconds": low,
        "min_witness_scenes": [scene["scene_id"] for scene in scenes
                               if scene["make_up_seconds"] == low],
        "max_seconds": high,
        "max_witness_scenes": [scene["scene_id"] for scene in scenes
                               if scene["make_up_seconds"] == high],
    }


def cap_curve(case, questions=None):
    """Minimum expected/weighted calls for every depth cap, flagging blind caps."""
    questions = case["questions"] if questions is None else questions
    rows, best = [], None
    for cap in range(1, case["call_cap"] + 1):
        tree = optimal_tree(case["scenes"], questions, cap)
        if tree is None:
            confounded = confounded_groups(case["scenes"], questions, cap)
            rows.append({"cap": cap, "feasible": False, "distinguishes_seconds": False,
                         "confounded_seconds": confounded})
            continue
        best = tree
        rows.append({"cap": cap, "feasible": True,
                     "distinguishes_seconds": tree["max_depth"] <= cap,
                     "weighted_calls": tree["cost"],
                     "expected_calls": tree["cost"] / case["total_weight"],
                     "max_depth_used": tree["max_depth"]})
    unrestricted = optimal_tree(case["scenes"], questions)
    return {"rows": rows,
            "selected_cap": case["call_cap"],
            "unrestricted_expected_calls": unrestricted["cost"] / case["total_weight"],
            "unrestricted_tree": public_tree(unrestricted),
            "tree_at_cap": public_tree(best)}


def confounded_groups(scenes, questions, cap):
    """Make-up values that no depth-limited tree can separate under the cap."""
    tree = optimal_tree(scenes, questions, cap)
    if tree is not None:
        return []
    groups = {}
    for scene in scenes:
        groups.setdefault(scene["make_up_seconds"], []).append(scene["scene_id"])
    return [{"make_up_seconds": seconds, "scene_ids": sorted(ids)}
            for seconds, ids in sorted(groups.items()) if len(groups) > 1]


# --------------------------------------------------------------------------- #
# Multi-lesson front-desk budget against the coaches' per-lesson cap
# --------------------------------------------------------------------------- #

def lesson_curve(case, questions=None):
    questions = case["questions"] if questions is None else questions
    curve = {}
    for cap in range(1, MAX_CALLS_CAP + 1):
        tree = optimal_tree(case["scenes"], questions, cap)
        curve[cap] = None if tree is None else tree["cost"] / case["total_weight"]
    return curve


def plan_budget(lessons, total_budget, per_lesson_cap):
    """Choose depth caps across up to ten lessons.

    Every candidate on the Pareto frontier is returned. When the two limits
    conflict, the selected strategy protects the coaches' per-lesson cap first
    (no lesson waits past its cap), then minimizes front-desk overage, and only
    Pareto-optimal strategies qualify. Both extra-call sides are reported.
    """
    if not 1 <= len(lessons) <= MAX_LESSONS:
        raise ValueError(f"Plan between 1 and {MAX_LESSONS} lessons at once")
    curves, minimums, maximums = [], [], []
    for lesson in lessons:
        curve = lesson_curve(lesson["case"], lesson.get("questions"))
        curves.append(curve)
        feasible_caps = [cap for cap, value in curve.items() if value is not None]
        minimums.append(min(feasible_caps))
        maximums.append(max(feasible_caps))
    strategies = []
    for cap in range(max(minimums), max(maximums) + 1):
        per_lesson, expected_total, weighted_total = [], 0.0, 0
        for index, (lesson, curve) in enumerate(zip(lessons, curves)):
            chosen = min(cap, maximums[index])
            expected = curve[chosen]
            if expected is None:
                raise RuntimeError("feasible cap range excluded an unresolved lesson")
            expected_total += expected
            weighted_total += round(expected * lesson["case"]["total_weight"])
            per_lesson.append({"case_id": lesson["case"]["case_id"], "cap": chosen,
                               "expected_calls": expected,
                               "weighted_calls": round(expected * lesson["case"]["total_weight"]),
                               "feasible": True})
        strategies.append({"max_cap": cap, "per_lesson": per_lesson,
                           "expected_total_calls": expected_total,
                           "weighted_total_calls": weighted_total,
                           "budget_overage": max(0.0, expected_total - total_budget),
                           "cap_overage": max(0, cap - per_lesson_cap)})
    # Pareto frontier: a strategy dominated on both cost and waiting is discarded.
    frontier = []
    for strategy in strategies:
        dominated = any(
            other is not strategy
            and other["expected_total_calls"] <= strategy["expected_total_calls"]
            and other["max_cap"] <= strategy["max_cap"]
            and (other["expected_total_calls"], other["max_cap"])
                != (strategy["expected_total_calls"], strategy["max_cap"])
            for other in strategies)
        if not dominated:
            frontier.append(strategy)
    feasible = [strategy for strategy in strategies
                if strategy["budget_overage"] == 0 and strategy["cap_overage"] == 0]
    if feasible:
        selected = min(feasible, key=lambda item: (item["expected_total_calls"], item["max_cap"]))
        status = "within_both_limits"
    else:
        # Conflicting limits: protect the coaches' per-lesson cap first, then
        # spend the fewest front-desk calls; only Pareto-optimal strategies qualify.
        frontier_keys = {(item["max_cap"], item["expected_total_calls"]) for item in frontier}
        pool = [item for item in strategies
                if (item["max_cap"], item["expected_total_calls"]) in frontier_keys]
        selected = min(pool,
                       key=lambda item: (item["cap_overage"], item["budget_overage"],
                                         item["expected_total_calls"], item["max_cap"]))
        status = "limits_conflict"
    return {"status": status, "total_budget": total_budget, "per_lesson_cap": per_lesson_cap,
            "selected": selected, "frontier": frontier,
            "budget_basis": ("expected calls per lesson round "
                             "(weighted totals reported per ten occurrences)")}


# --------------------------------------------------------------------------- #
# Persistence
# --------------------------------------------------------------------------- #

def configure(db):
    db.execute("""
        CREATE TABLE IF NOT EXISTS makeup_forms (
            form_id TEXT PRIMARY KEY, case_id TEXT NOT NULL, lesson_id TEXT NOT NULL,
            revision INTEGER NOT NULL, status TEXT NOT NULL, call_cap INTEGER NOT NULL,
            case_payload TEXT NOT NULL, created_at INTEGER NOT NULL, updated_at INTEGER NOT NULL
        )
    """)
    db.execute("""
        CREATE TABLE IF NOT EXISTS makeup_form_revisions (
            form_id TEXT NOT NULL, revision INTEGER NOT NULL, reason TEXT NOT NULL,
            case_payload TEXT NOT NULL, created_at INTEGER NOT NULL,
            PRIMARY KEY(form_id, revision)
        )
    """)
    db.execute("""
        CREATE TABLE IF NOT EXISTS makeup_calls (
            form_id TEXT NOT NULL, call_no INTEGER NOT NULL, revision INTEGER NOT NULL,
            question_id TEXT NOT NULL, question TEXT NOT NULL, answer INTEGER,
            range_at_dial TEXT NOT NULL, dialed_at INTEGER NOT NULL, answered_at INTEGER,
            PRIMARY KEY(form_id, call_no)
        )
    """)


def load_form(db, form_id, required=True):
    row = db.execute("SELECT * FROM makeup_forms WHERE form_id=?", (form_id,)).fetchone()
    if row is None and required:
        raise ServiceError(404, "form_unknown", "No verification form with this identifier")
    return row


def current_case(row):
    return json.loads(row["case_payload"])


def received_answers(db, form_id):
    """Every answered call, across revisions, replayed against the current scenes."""
    rows = db.execute(
        "SELECT question_id, answer FROM makeup_calls "
        "WHERE form_id=? AND answer IS NOT NULL ORDER BY call_no",
        (form_id,),
    )
    return {row["question_id"]: bool(row["answer"]) for row in rows}


def outstanding_call(db, form_id):
    return db.execute(
        "SELECT * FROM makeup_calls WHERE form_id=? AND answer IS NULL ORDER BY call_no",
        (form_id,),
    ).fetchone()


def describe_form(db, row):
    case = current_case(row)
    answers = received_answers(db, row["form_id"])
    outcome = possible_scenes(case["scenes"], case["questions"], answers)
    remaining, missing_questions = outcome["scenes"], outcome["missing_question_ids"]
    call_rows = db.execute(
        "SELECT call_no, revision, question_id, question, answer, range_at_dial, dialed_at, answered_at "
        "FROM makeup_calls WHERE form_id=? ORDER BY call_no", (row["form_id"],),
    ).fetchall()
    calls = []
    for item in call_rows:
        calls.append({"call_no": item["call_no"], "revision": item["revision"],
                      "question_id": item["question_id"],
                      "question": json.loads(item["question"]),
                      "answer": None if item["answer"] is None else bool(item["answer"]),
                      "range_at_dial": json.loads(item["range_at_dial"]),
                      "dialed_at": item["dialed_at"], "answered_at": item["answered_at"]})
    used_calls = len(call_rows)
    voucher = None
    next_question = None
    review_reason = None
    if missing_questions:
        status = "review"
        review_reason = "question_removed_by_correction"
    elif not remaining:
        status = "review"
        review_reason = "no_registered_scene"
    elif len({scene["make_up_seconds"] for scene in remaining}) == 1:
        status = "closeable"
        voucher = {"form_id": row["form_id"], "lesson_id": case["lesson_id"],
                   "make_up_seconds": remaining[0]["make_up_seconds"],
                   "supporting_scenes": [scene["scene_id"] for scene in remaining]}
    else:
        status = "open"
    if status == "open":
        tree = optimal_tree(remaining, case["questions"], row["call_cap"] - used_calls)
        if tree is None:
            review_reason = "call_cap_exhausted"
            status = "review"
        else:
            node = follow_tree(tree, answers)
            if node["type"] == "node":
                next_question = node["question"]
    return {
        "form_id": row["form_id"], "case_id": case["case_id"], "lesson_id": case["lesson_id"],
        "revision": row["revision"], "status": status, "stored_status": row["status"],
        "call_cap": row["call_cap"], "calls_used": used_calls, "calls": calls,
        "statements": case["statements"], "scenes": case["scenes"],
        "total_weight": case["total_weight"], "questions": case["questions"],
        "remaining_scenes": remaining, "coach_range": witness_range(remaining),
        "next_question": next_question, "voucher": voucher, "review_reason": review_reason,
        "cap_plan": cap_curve(case),
    }


def open_form(db, data):
    inputs.fields(data, ("form_id", "case", "opened_at"))
    form_id = inputs.token(data["form_id"], "form_id")
    if db.execute("SELECT 1 FROM makeup_forms WHERE form_id=?", (form_id,)).fetchone():
        raise ServiceError(409, "form_exists", "A verification form already uses this identifier")
    case = parse_case(data["case"])
    if optimal_tree(case["scenes"], case["questions"], case["call_cap"]) is None:
        raise ServiceError(
            422, "call_cap_unworkable",
            "No questioning plan under this per-lesson cap can distinguish the make-up seconds")
    at = inputs.timestamp(data["opened_at"], "opened_at")
    payload = encode(case)
    db.execute("""
        INSERT INTO makeup_forms
            (form_id, case_id, lesson_id, revision, status, call_cap, case_payload, created_at, updated_at)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
    """, (form_id, case["case_id"], case["lesson_id"], 1, "open", case["call_cap"],
          payload, at, at))
    db.execute("""
        INSERT INTO makeup_form_revisions (form_id, revision, reason, case_payload, created_at)
        VALUES (?, ?, ?, ?, ?)
    """, (form_id, 1, "opened", payload, at))
    return describe_form(db, load_form(db, form_id))


def inspect_form(db, data):
    inputs.fields(data, ("form_id",))
    return describe_form(db, load_form(db, inputs.token(data["form_id"], "form_id")))


def list_forms(db, data):
    inputs.fields(data, (), ("limit",))
    limit = inputs.number(data.get("limit", 25), "limit", 1, 100)
    rows = db.execute("SELECT form_id FROM makeup_forms ORDER BY form_id LIMIT ?", (limit,)).fetchall()
    return {"forms": [describe_form(db, load_form(db, row["form_id"])) for row in rows]}


def dial_call(db, data):
    inputs.fields(data, ("form_id", "dialed_at"))
    form_id = inputs.token(data["form_id"], "form_id")
    at = inputs.timestamp(data["dialed_at"], "dialed_at")
    row = load_form(db, form_id)
    view = describe_form(db, row)
    if view["status"] == "review":
        raise ServiceError(409, "form_under_review", "The form is held for duty-desk review")
    if view["voucher"] is not None:
        raise ServiceError(409, "form_closeable", "All remaining scenes agree; close the form instead")
    if outstanding_call(db, form_id) is not None:
        raise ServiceError(409, "call_outstanding", "Wait for the current callback before dialing again")
    if view["calls_used"] >= row["call_cap"]:
        raise ServiceError(409, "call_cap_reached", "The per-lesson call cap is spent")
    question = view["next_question"]
    if question is None:
        raise ServiceError(409, "no_question_available", "No question can split the remaining scenes")
    call_no = (db.execute("SELECT COALESCE(MAX(call_no), 0) + 1 AS next FROM makeup_calls WHERE form_id=?",
                          (form_id,)).fetchone()["next"])
    db.execute("INSERT INTO makeup_calls VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
               (form_id, call_no, row["revision"], question["question_id"], encode(question), None,
                encode(view["coach_range"]), at, None))
    return describe_form(db, load_form(db, form_id))


def receive_callback(db, data):
    inputs.fields(data, ("form_id", "call_no", "answer", "answered_at"))
    form_id = inputs.token(data["form_id"], "form_id")
    call_no = inputs.number(data["call_no"], "call_no", 1, 10_000)
    if type(data["answer"]) is not bool:
        raise ValueError("answer must be true or false")
    at = inputs.timestamp(data["answered_at"], "answered_at")
    row = load_form(db, form_id)
    call = db.execute("SELECT * FROM makeup_calls WHERE form_id=? AND call_no=?",
                      (form_id, call_no)).fetchone()
    if call is None:
        raise ServiceError(404, "call_unknown", "No call with this number on the form")
    if call["answer"] is not None:
        if bool(call["answer"]) != data["answer"]:
            raise ServiceError(409, "answer_conflict", "This call already recorded a different answer")
        return describe_form(db, row)  # Retried callback: no extra call slot consumed.
    db.execute("UPDATE makeup_calls SET answer=?, answered_at=? WHERE form_id=? AND call_no=?",
               (data["answer"], at, form_id, call_no))
    db.execute("UPDATE makeup_forms SET updated_at=? WHERE form_id=?", (at, form_id))
    return describe_form(db, load_form(db, form_id))


def correct_case(db, data):
    inputs.fields(data, ("form_id", "case", "reason", "corrected_at"))
    form_id = inputs.token(data["form_id"], "form_id")
    reason = inputs.text(data["reason"], "reason", 180)
    at = inputs.timestamp(data["corrected_at"], "corrected_at")
    row = load_form(db, form_id)
    previous = current_case(row)
    corrected = parse_case(data["case"] | {"case_id": previous["case_id"],
                                           "call_cap": row["call_cap"]})
    revision = row["revision"] + 1
    payload = encode(corrected)
    db.execute("INSERT INTO makeup_form_revisions VALUES (?, ?, ?, ?, ?)",
               (form_id, revision, reason, payload, at))
    db.execute(
        "UPDATE makeup_forms SET revision=?, case_payload=?, status='open', updated_at=? "
        "WHERE form_id=?",
        (revision, payload, at, form_id))
    # Already received answers stay attached to their original revision and are
    # replayed against the new scenes; an impossible combination parks the form.
    return describe_form(db, load_form(db, form_id))


def close_form(db, data):
    inputs.fields(data, ("form_id", "closed_at"))
    form_id = inputs.token(data["form_id"], "form_id")
    at = inputs.timestamp(data["closed_at"], "closed_at")
    row = load_form(db, form_id)
    view = describe_form(db, row)
    if view["status"] == "review":
        raise ServiceError(409, "form_under_review", "Resolve the review hold before closing")
    if view["voucher"] is None:
        raise ServiceError(409, "seconds_unresolved",
                           "Remaining scenes still imply different make-up seconds")
    db.execute("UPDATE makeup_forms SET status='closed', updated_at=? WHERE form_id=?", (at, form_id))
    view = describe_form(db, load_form(db, form_id))
    view["voucher"]["closed_at"] = at
    return view


def analyze_strategy(db, data):
    """What-if analysis with another cap or another question set."""
    inputs.fields(data, ("form_id",), ("call_cap", "questions"))
    row = load_form(db, inputs.token(data["form_id"], "form_id"))
    case = current_case(row)
    questions = parse_questions(data, case)
    if "call_cap" in data:
        cap = inputs.number(data["call_cap"], "call_cap", 1, MAX_CALLS_CAP)
        case = case | {"call_cap": cap}
    return cap_curve(case, questions)


def plan_call_budget(db, data):
    inputs.fields(data, ("total_budget", "per_lesson_cap"), ("lessons", "inline_lessons"))
    total_budget = inputs.number(data["total_budget"], "total_budget", 0, 10_000)
    per_lesson_cap = inputs.number(data["per_lesson_cap"], "per_lesson_cap", 1, MAX_CALLS_CAP)
    lessons = []
    if "lessons" in data:
        if not isinstance(data["lessons"], list) or not 1 <= len(data["lessons"]) <= MAX_LESSONS:
            raise ValueError(f"lessons must list 1–{MAX_LESSONS} forms")
        for reference in data["lessons"]:
            inputs.fields(reference, ("form_id",), ("questions",))
            row = load_form(db, inputs.token(reference["form_id"], "form_id"))
            case = current_case(row)
            lessons.append({
                "case": case,
                "questions": parse_questions(reference, case)
                if "questions" in reference else None,
            })
    if "inline_lessons" in data:
        inline = data["inline_lessons"]
        if not isinstance(inline, list) or not 1 <= len(inline) <= MAX_LESSONS:
            raise ValueError(f"inline_lessons must list 1–{MAX_LESSONS} cases")
        for inline in data["inline_lessons"]:
            case = parse_case(inline)
            questions = parse_questions(inline, case) if "questions" in inline else None
            lessons.append({"case": case, "questions": questions})
    if not lessons:
        raise ValueError("Supply lessons or inline_lessons")
    return plan_budget(lessons, total_budget, per_lesson_cap)


ACTIONS = {
    "open-makeup-verification-form": open_form,
    "inspect-makeup-verification-form": inspect_form,
    "list-makeup-verification-forms": list_forms,
    "dial-verification-call": dial_call,
    "receive-verification-callback": receive_callback,
    "correct-verification-case": correct_case,
    "close-makeup-verification-form": close_form,
    "analyze-verification-calls": analyze_strategy,
    "plan-makeup-call-budget": plan_call_budget,
}
