"""Duty-desk stop-class verification: scenes, decision trees, calls and budgets."""
from pathlib import Path
from tempfile import TemporaryDirectory
import threading
import time
import unittest

from service.application import Application
from service.domain import lesson_verification as lv
from service.domain.workflow import ACTIONS, REPLAY_ACTIONS, configure
from service.errors import ServiceError


def disputed_case(case_id="case-1", cap=4):
    """Four scenes at 2/4/6/8 minutes, historically seen 7/1/1/1 times."""
    return {
        "case_id": case_id, "lesson_id": "lesson-1", "lesson_length": 1200, "call_cap": cap,
        "statements": [
            {"statement_id": "gate-first", "kind": "gate_slip", "start_at": 0, "end_at": 120},
            {"statement_id": "ice-first", "kind": "ice_slip", "start_at": 120, "end_at": 240},
            {"statement_id": "ice-second", "kind": "ice_slip", "start_at": 240, "end_at": 360},
            {"statement_id": "diag-twenty", "kind": "diagnosis", "start_at": 360, "end_at": 480},
        ],
        "scenes": [
            {"scene_id": "two", "factual_statements": ["gate-first"], "occurrences": 7},
            {"scene_id": "four", "factual_statements": ["gate-first", "ice-first"], "occurrences": 1},
            {"scene_id": "six", "factual_statements": ["gate-first", "ice-first", "ice-second"], "occurrences": 1},
            {"scene_id": "eight", "factual_statements": ["gate-first", "ice-first", "ice-second", "diag-twenty"],
             "occurrences": 1},
        ],
    }


class SheetWorkbench(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.path = Path(directory.name) / "verification.sqlite3"
        self.app = Application(self.path, configure, ACTIONS, REPLAY_ACTIONS)

    def call(self, action, data):
        return self.app.dispatch(action, data)[0]

    def open_sheet(self, case=None, form_id="form-1", cap=4, at=1000):
        case = disputed_case(cap=cap) if case is None else case
        return self.call("open-makeup-verification-form",
                         {"form_id": form_id, "case": case, "opened_at": at})


class PureLogicTests(SheetWorkbench):
    def setUp(self):
        super().setUp()
        self.case = lv.parse_case(disputed_case())

    def test_union_counts_every_stopped_second_once_even_with_overlapping_slips(self):
        self.assertEqual(lv.union_seconds([(0, 600), (0, 600)]), 600)
        self.assertEqual(lv.union_seconds([(0, 600), (600, 1200)]), 1200)
        self.assertEqual(lv.union_seconds([(0, 600), (300, 900)]), 900)
        self.assertEqual([scene["make_up_seconds"] for scene in self.case["scenes"]],
                         [120, 240, 360, 480])

    def test_default_questions_cover_scene_singletons_and_thresholds(self):
        ids = [question["question_id"] for question in self.case["questions"]]
        # threshold:120 is omitted because every scene stops for at least 120 seconds.
        self.assertEqual(ids, ["scene:two", "scene:four", "scene:six", "scene:eight",
                               "threshold:240", "threshold:360", "threshold:480"])

    def test_witness_range_backs_both_extremes_with_live_scenes(self):
        witness = lv.witness_range(self.case["scenes"])
        self.assertEqual(witness["min_seconds"], 120)
        self.assertEqual(witness["min_witness_scenes"], ["two"])
        self.assertEqual(witness["max_seconds"], 480)
        self.assertEqual(witness["max_witness_scenes"], ["eight"])

    def test_threshold_answer_matches_each_scene(self):
        question = next(q for q in self.case["questions"] if q["question_id"] == "threshold:360")
        answers = {scene["scene_id"]: lv.scene_answer(scene, question) for scene in self.case["scenes"]}
        self.assertEqual(answers, {"two": False, "four": False, "six": True, "eight": True})

    def test_possible_scenes_filter_by_received_answers(self):
        remaining = lv.possible_scenes(self.case["scenes"], self.case["questions"],
                                       {"threshold:240": False})["scenes"]
        self.assertEqual([scene["scene_id"] for scene in remaining], ["two"])

    def test_optimal_tree_costs_match_historical_distribution(self):
        self.assertIsNone(lv.optimal_tree(self.case["scenes"], self.case["questions"], 1))
        cap_two = lv.optimal_tree(self.case["scenes"], self.case["questions"], 2)
        self.assertEqual((cap_two["cost"], cap_two["max_depth"]), (20, 2))
        cap_three = lv.optimal_tree(self.case["scenes"], self.case["questions"], 3)
        self.assertEqual((cap_three["cost"], cap_three["max_depth"]), (15, 3))

    def test_cap_curve_flags_the_cap_that_cannot_distinguish_seconds(self):
        curve = lv.cap_curve(self.case)
        blind = curve["rows"][0]
        self.assertFalse(blind["feasible"])
        self.assertFalse(blind["distinguishes_seconds"])
        self.assertEqual({group["make_up_seconds"] for group in blind["confounded_seconds"]},
                         {120, 240, 360, 480})
        feasible = {(row["cap"], row["weighted_calls"]) for row in curve["rows"] if row["feasible"]}
        self.assertEqual(feasible, {(2, 20), (3, 15), (4, 15)})

    def test_shared_make_up_seconds_let_scenes_share_a_leaf(self):
        case = lv.parse_case({
            "case_id": "c", "lesson_id": "l", "lesson_length": 600,
            "statements": [
                {"statement_id": "a", "kind": "gate_slip", "start_at": 0, "end_at": 300},
                {"statement_id": "b", "kind": "ice_slip", "start_at": 0, "end_at": 300},
                {"statement_id": "c", "kind": "diagnosis", "start_at": 0, "end_at": 600},
            ],
            "scenes": [
                {"scene_id": "short-1", "factual_statements": ["a"], "occurrences": 3},
                {"scene_id": "short-2", "factual_statements": ["b"], "occurrences": 3},
                {"scene_id": "long", "factual_statements": ["c"], "occurrences": 4},
            ],
        })
        tree = lv.optimal_tree(case["scenes"], case["questions"], 2)
        self.assertEqual(tree["max_depth"], 1)  # One threshold question settles the seconds.
        self.assertEqual(tree["cost"], 10)


class SheetLifecycleTests(SheetWorkbench):
    def test_open_sheet_registers_scenes_questions_and_coach_range(self):
        sheet = self.open_sheet()
        self.assertEqual(sheet["status"], "open")
        self.assertEqual(sheet["revision"], 1)
        self.assertEqual(len(sheet["scenes"]), 4)
        self.assertEqual(sheet["coach_range"]["min_seconds"], 120)
        self.assertEqual(sheet["coach_range"]["max_seconds"], 480)
        self.assertIsNotNone(sheet["next_question"])
        self.assertEqual(sheet["calls_used"], 0)

    def test_dial_consumes_one_call_and_freezes_the_range_told_to_the_coach(self):
        self.open_sheet()
        dialed = self.call("dial-verification-call", {"form_id": "form-1", "dialed_at": 1001})
        self.assertEqual(dialed["calls_used"], 1)
        call = dialed["calls"][0]
        self.assertIsNone(call["answer"])
        self.assertEqual(call["range_at_dial"]["min_seconds"], 120)
        self.assertEqual(call["range_at_dial"]["max_seconds"], 480)
        with self.assertRaises(ServiceError) as blocked:
            self.call("dial-verification-call", {"form_id": "form-1", "dialed_at": 1002})
        self.assertEqual(blocked.exception.code, "call_outstanding")

    def test_callback_narrows_scenes_and_picks_the_next_question(self):
        self.open_sheet()
        self.call("dial-verification-call", {"form_id": "form-1", "dialed_at": 1001})
        answered = self.call("receive-verification-callback",
                             {"form_id": "form-1", "call_no": 1, "answer": False, "answered_at": 1002})
        self.assertTrue(all(call["answer"] is False for call in answered["calls"] if call["call_no"] == 1))
        self.assertIsNotNone(answered["next_question"])
        self.assertLessEqual(answered["coach_range"]["max_seconds"], 480)

    def test_retry_of_the_same_callback_does_not_consume_another_call(self):
        self.open_sheet()
        self.call("dial-verification-call", {"form_id": "form-1", "dialed_at": 1001})
        first = self.call("receive-verification-callback",
                          {"form_id": "form-1", "call_no": 1, "answer": True, "answered_at": 1002})
        retry = self.call("receive-verification-callback",
                          {"form_id": "form-1", "call_no": 1, "answer": True, "answered_at": 1003})
        self.assertEqual(retry["calls_used"], 1)
        self.assertEqual(retry["calls"][0]["answered_at"], 1002)
        self.assertEqual(first["remaining_scenes"], retry["remaining_scenes"])
        with self.assertRaises(ServiceError) as conflict:
            self.call("receive-verification-callback",
                      {"form_id": "form-1", "call_no": 1, "answer": False, "answered_at": 1004})
        self.assertEqual(conflict.exception.code, "answer_conflict")

    def test_late_callback_still_answers_the_question_asked_on_that_call(self):
        self.open_sheet()
        first = self.call("dial-verification-call", {"form_id": "form-1", "dialed_at": 1001})
        asked = first["calls"][0]["question"]["question_id"]
        self.call("correct-verification-case",
                  {"form_id": "form-1", "reason": "ice team re-filed the slip", "corrected_at": 1002,
                   "case": disputed_case()})
        late = self.call("receive-verification-callback",
                         {"form_id": "form-1", "call_no": 1, "answer": True, "answered_at": 1050})
        self.assertEqual(late["calls"][0]["question"]["question_id"], asked)
        self.assertEqual(late["calls"][0]["revision"], 1)

    def test_correction_that_contradicts_received_answers_parks_the_form_for_review(self):
        self.open_sheet(cap=4)
        dialed = self.call("dial-verification-call", {"form_id": "form-1", "dialed_at": 1001})
        self.assertEqual(dialed["next_question"]["kind"], "scene")
        isolated_scene = dialed["next_question"]["scene_id"]
        self.assertEqual(isolated_scene, "two")
        answered = self.call("receive-verification-callback",
                             {"form_id": "form-1", "call_no": 1, "answer": True, "answered_at": 1002})
        self.assertEqual([scene["scene_id"] for scene in answered["remaining_scenes"]], ["two"])
        narrowed = disputed_case()
        narrowed["scenes"] = [scene for scene in narrowed["scenes"]
                              if scene["scene_id"] != isolated_scene]
        corrected = self.call("correct-verification-case",
                              {"form_id": "form-1", "reason": "gate withdrew its slip", "corrected_at": 1003,
                               "case": narrowed})
        self.assertEqual(corrected["revision"], 2)
        self.assertEqual(corrected["status"], "review")
        # The singleton question about the removed scene no longer exists, so the
        # old "yes" cannot be replayed and the form waits for a duty officer.
        self.assertEqual(corrected["review_reason"], "question_removed_by_correction")
        self.assertIsNone(corrected["coach_range"])
        # The coach's old answer and the range given then remain readable by call number.
        historical = corrected["calls"][0]
        self.assertEqual(historical["range_at_dial"]["max_seconds"], 480)
        self.assertIn("question_id", historical)
        with self.assertRaises(ServiceError) as blocked:
            self.call("dial-verification-call", {"form_id": "form-1", "dialed_at": 1004})
        self.assertEqual(blocked.exception.code, "form_under_review")

    def test_correction_with_surviving_question_but_no_matching_scene_parks_for_review(self):
        self.open_sheet(cap=4)
        # The optimal tree asks scene singletons; answer "no" twice so six/eight stay.
        self.call("dial-verification-call", {"form_id": "form-1", "dialed_at": 1001})
        self.call("receive-verification-callback",
                  {"form_id": "form-1", "call_no": 1, "answer": False, "answered_at": 1002})
        self.call("dial-verification-call", {"form_id": "form-1", "dialed_at": 1003})
        second = self.call("receive-verification-callback",
                           {"form_id": "form-1", "call_no": 2, "answer": False, "answered_at": 1004})
        asked = second["calls"][1]["question"]["question_id"]
        self.assertEqual(asked, "scene:four")
        # Both answered questions still exist, but the surviving scenes contradict
        # the recorded "scene:two = no, scene:four = no" history only if we drop six/eight.
        rewritten = disputed_case()
        rewritten["scenes"] = [scene for scene in rewritten["scenes"]
                               if scene["scene_id"] in {"two", "four"}]
        corrected = self.call("correct-verification-case",
                              {"form_id": "form-1", "reason": "long scenes withdrawn", "corrected_at": 1005,
                               "case": rewritten})
        self.assertEqual(corrected["status"], "review")
        self.assertEqual(corrected["review_reason"], "no_registered_scene")
        self.assertIsNone(corrected["coach_range"])
        self.assertEqual([call["answer"] for call in corrected["calls"]], [False, False])

    def test_correction_consistent_with_answers_lets_the_new_shift_continue(self):
        self.open_sheet()
        self.call("dial-verification-call", {"form_id": "form-1", "dialed_at": 1001})
        self.call("receive-verification-callback",
                  {"form_id": "form-1", "call_no": 1, "answer": False, "answered_at": 1002})
        corrected = self.call("correct-verification-case",
                              {"form_id": "form-1", "reason": "clarified wording", "corrected_at": 1003,
                               "case": disputed_case()})
        self.assertEqual(corrected["status"], "open")
        self.assertIsNotNone(corrected["next_question"])

    def test_uniform_remaining_seconds_issue_a_closeable_voucher_and_close(self):
        sheet = self.open_sheet()
        only_two = disputed_case()
        only_two["scenes"] = [only_two["scenes"][0]]
        sheet = self.call("correct-verification-case",
                          {"form_id": "form-1", "reason": "slips reconciled", "corrected_at": 1001,
                           "case": only_two})
        self.assertEqual(sheet["status"], "closeable")
        self.assertEqual(sheet["voucher"]["make_up_seconds"], 120)
        closed = self.call("close-makeup-verification-form",
                           {"form_id": "form-1", "closed_at": 1002})
        self.assertEqual(closed["stored_status"], "closed")
        self.assertEqual(closed["voucher"]["make_up_seconds"], 120)
        self.assertEqual(closed["voucher"]["closed_at"], 1002)

    def test_close_is_refused_while_seconds_still_differ(self):
        self.open_sheet()
        with self.assertRaises(ServiceError) as blocked:
            self.call("close-makeup-verification-form", {"form_id": "form-1", "closed_at": 1001})
        self.assertEqual(blocked.exception.code, "seconds_unresolved")

    def test_unworkable_cap_is_rejected_when_the_sheet_opens(self):
        blind = disputed_case(cap=1)
        with self.assertRaises(ServiceError) as blocked:
            self.open_sheet(case=blind)
        self.assertEqual(blocked.exception.code, "call_cap_unworkable")

    def test_call_cap_blocks_further_dials_and_is_visible_on_the_sheet(self):
        # Scene-singleton questions only (no thresholds), so each split costs a
        # call. Two scenes fit the cap of two; after the first "no" one slot is
        # left, and a correction adding a third scene makes that slot insufficient.
        workable = {
            "case_id": "case-1", "lesson_id": "lesson-1", "lesson_length": 720, "call_cap": 2,
            "statements": [
                {"statement_id": "a", "kind": "gate_slip", "start_at": 0, "end_at": 120},
                {"statement_id": "b", "kind": "ice_slip", "start_at": 120, "end_at": 360},
            ],
            "scenes": [
                {"scene_id": "s1", "factual_statements": ["a"], "occurrences": 5},
                {"scene_id": "s2", "factual_statements": ["b"], "occurrences": 5},
            ],
            "questions": [{"kind": "scene", "scene_id": "s1"},
                          {"kind": "scene", "scene_id": "s2"}],
        }
        sheet = self.open_sheet(case=workable)
        self.assertEqual(sheet["status"], "open")
        self.call("dial-verification-call", {"form_id": "form-1", "dialed_at": 1001})
        with self.assertRaises(ServiceError) as blocked:
            self.call("dial-verification-call", {"form_id": "form-1", "dialed_at": 1002})
        self.assertEqual(blocked.exception.code, "call_outstanding")
        # Two scenes need two singletons; answer "no" to the first so one scene
        # is ruled out, leaving one slot. A correction then adds a third scene the
        # remaining slot cannot separate.
        answered = self.call("receive-verification-callback",
                             {"form_id": "form-1", "call_no": 1, "answer": False, "answered_at": 1003})
        self.assertEqual([scene["scene_id"] for scene in answered["remaining_scenes"]], ["s2"])
        # Two distinct new candidates arrive after the first call; with one slot
        # left, three singleton scenes need two calls, so the sheet parks.
        expanded = dict(workable)
        expanded["statements"] = [
            *workable["statements"],
            {"statement_id": "c", "kind": "diagnosis", "start_at": 240, "end_at": 720},
            {"statement_id": "d", "kind": "other", "start_at": 0, "end_at": 600},
        ]
        expanded["scenes"] = [
            *workable["scenes"],
            {"scene_id": "s3", "factual_statements": ["c"], "occurrences": 2},
            {"scene_id": "s4", "factual_statements": ["d"], "occurrences": 1},
        ]
        expanded["questions"] = [*workable["questions"],
                                 {"kind": "scene", "scene_id": "s3"},
                                 {"kind": "scene", "scene_id": "s4"}]
        corrected = self.call("correct-verification-case",
                              {"form_id": "form-1", "reason": "diagnosis reissued", "corrected_at": 1004,
                               "case": expanded})
        self.assertEqual(corrected["status"], "review")
        self.assertEqual(corrected["review_reason"], "call_cap_exhausted")
        self.assertEqual(corrected["calls_used"], 1)
        self.assertEqual({scene["scene_id"] for scene in corrected["remaining_scenes"]},
                         {"s2", "s3", "s4"})
        with self.assertRaises(ServiceError) as blocked:
            self.call("dial-verification-call", {"form_id": "form-1", "dialed_at": 1005})
        self.assertEqual(blocked.exception.code, "form_under_review")

    def test_analyze_alternate_cap_and_alternate_question_set(self):
        self.open_sheet()
        tighter = self.call("analyze-verification-calls",
                            {"form_id": "form-1", "call_cap": 1})
        self.assertFalse(tighter["rows"][0]["feasible"])
        singleton_only = self.call("analyze-verification-calls", {
            "form_id": "form-1",
            "questions": [{"kind": "scene", "scene_id": scene["scene_id"]} for scene in disputed_case()["scenes"]],
        })
        # Scene singletons need three calls to separate four scenes: caps 1–2 stay blind.
        self.assertFalse(singleton_only["rows"][0]["feasible"])
        self.assertFalse(singleton_only["rows"][1]["feasible"])
        self.assertTrue(all(row["feasible"] for row in singleton_only["rows"][2:]))
        self.assertTrue(singleton_only["tree_at_cap"]["question"]["question_id"].startswith("scene:"))
        # Threshold questions keep the cap-1 blind spot flagged on the sheet plan too.
        self.assertFalse(self.call("inspect-makeup-verification-form",
                                   {"form_id": "form-1"})["cap_plan"]["rows"][0]["feasible"])


class BudgetPlanningTests(SheetWorkbench):
    def test_ten_lessons_budget_conflict_shows_both_extra_call_sides_and_pareto_front(self):
        for index in range(10):
            self.open_sheet(form_id=f"form-{index}", case=disputed_case(case_id=f"case-{index}"))
        plan = self.call("plan-makeup-call-budget", {
            "total_budget": 16, "per_lesson_cap": 2,
            "lessons": [{"form_id": f"form-{index}"} for index in range(10)],
        })
        self.assertEqual(plan["status"], "limits_conflict")
        selected = plan["selected"]
        # Honouring the two-call cap costs 20 expected calls: four over the front-desk budget.
        self.assertEqual(selected["max_cap"], 2)
        self.assertEqual(selected["expected_total_calls"], 20.0)
        self.assertEqual(selected["budget_overage"], 4.0)
        self.assertEqual(selected["cap_overage"], 0)
        # Weighted over ten historical rounds: 20/lesson x 10 lessons = 200 calls.
        self.assertEqual(selected["weighted_total_calls"], 200)
        self.assertEqual({item["case_id"] for item in selected["per_lesson"]},
                         {f"case-{index}" for index in range(10)})
        self.assertTrue(all(item["cap"] == 2 for item in selected["per_lesson"]))
        frontier = {(item["max_cap"], item["expected_total_calls"]) for item in plan["frontier"]}
        self.assertEqual(frontier, {(2, 20.0), (3, 15.0)})
        # The other frontier option keeps 16 but makes one lesson wait for a third call.
        relax = next(item for item in plan["frontier"] if item["max_cap"] == 3)
        self.assertEqual(relax["budget_overage"], 0)
        self.assertEqual(relax["cap_overage"], 1)
        self.assertEqual(relax["weighted_total_calls"], 150)

    def test_budget_that_covers_both_limits_is_kept_without_overage(self):
        for index in range(10):
            self.open_sheet(form_id=f"form-{index}", case=disputed_case(case_id=f"case-{index}"))
        plan = self.call("plan-makeup-call-budget", {
            "total_budget": 16, "per_lesson_cap": 3,
            "lessons": [{"form_id": f"form-{index}"} for index in range(10)],
        })
        self.assertEqual(plan["status"], "within_both_limits")
        self.assertEqual(plan["selected"]["max_cap"], 3)
        self.assertEqual(plan["selected"]["expected_total_calls"], 15.0)
        self.assertEqual(plan["selected"]["budget_overage"], 0)
        self.assertEqual(plan["selected"]["cap_overage"], 0)

    def test_inline_lessons_are_planned_without_persisting_forms(self):
        plan = self.call("plan-makeup-call-budget", {
            "total_budget": 2, "per_lesson_cap": 3,
            "inline_lessons": [disputed_case(case_id="a"), disputed_case(case_id="b")],
        })
        self.assertEqual(plan["selected"]["expected_total_calls"], 3.0)
        self.assertEqual(self.call("list-makeup-verification-forms", {"limit": 5})["forms"], [])


class ApplicationGuardTests(SheetWorkbench):
    def test_idempotency_key_replays_a_dial_without_a_second_call(self):
        self.open_sheet()
        payload = {"form_id": "form-1", "dialed_at": 1001}
        first, replayed_first = self.app.dispatch("dial-verification-call", payload, "dial-key")
        second, replayed_second = self.app.dispatch("dial-verification-call", payload, "dial-key")
        self.assertFalse(replayed_first)
        self.assertTrue(replayed_second)
        self.assertEqual(first, second)
        self.assertEqual(second["calls_used"], 1)

    def test_invalid_action_leaves_no_audit_trace(self):
        before = self.app.recent_actions()
        with self.assertRaises(ServiceError):
            self.app.dispatch("open-makeup-verification-form",
                              {"form_id": "form-1", "case": {"case_id": "c"}, "opened_at": 1})
        self.assertEqual(self.app.recent_actions(), before)

    def test_sheet_state_survives_an_application_restart(self):
        self.open_sheet()
        self.call("dial-verification-call", {"form_id": "form-1", "dialed_at": 1001})
        self.call("receive-verification-callback",
                  {"form_id": "form-1", "call_no": 1, "answer": False, "answered_at": 1002})
        restarted = Application(self.path, configure, ACTIONS, REPLAY_ACTIONS)
        view = restarted.dispatch("inspect-makeup-verification-form", {"form_id": "form-1"})[0]
        self.assertEqual(view["revision"], 1)
        self.assertEqual(view["calls"][0]["answer"], False)
        self.assertEqual(view["calls"][0]["range_at_dial"]["max_seconds"], 480)


class ConcurrencyTests(SheetWorkbench):
    def test_concurrent_readers_see_matching_state_and_fast_responses(self):
        self.open_sheet()
        barrier = threading.Barrier(2)
        records = []
        lock = threading.Lock()

        def reader():
            barrier.wait()
            for _ in range(20):
                start = time.perf_counter()
                view = self.call("inspect-makeup-verification-form", {"form_id": "form-1"})
                elapsed_ms = (time.perf_counter() - start) * 1000
                with lock:
                    records.append((elapsed_ms,
                                    None if view["next_question"] is None
                                    else view["next_question"]["question_id"],
                                    None if view["coach_range"] is None
                                    else (view["coach_range"]["min_seconds"],
                                          view["coach_range"]["max_seconds"])))

        threads = [threading.Thread(target=reader) for _ in range(2)]
        for thread in threads:
            thread.start()
        for call_no in range(1, 4):
            self.call("dial-verification-call", {"form_id": "form-1", "dialed_at": 2000 + call_no})
            self.call("receive-verification-callback",
                      {"form_id": "form-1", "call_no": call_no, "answer": False,
                       "answered_at": 2100 + call_no})
        for thread in threads:
            thread.join()
        self.assertEqual(len(records), 40)
        # Reconstruct every committed state the readers were allowed to observe:
        # each callback boundary defines one (next question, coach range) pair.
        coherent = set()
        for answers in range(4):
            view = self._view_after_answers(answers)
            coherent.add((None if view["next_question"] is None
                          else view["next_question"]["question_id"],
                          None if view["coach_range"] is None
                          else (view["coach_range"]["min_seconds"],
                                view["coach_range"]["max_seconds"])))
        for _, question, span in records:
            self.assertIn((question, span), coherent)
        self.assertGreaterEqual(sum(elapsed <= 100 for elapsed, _, _ in records), 38)

    def _view_after_answers(self, answered_count):
        """Rebuild a sheet view as it looked after the given number of callbacks."""
        import json
        with self.app.storage.connection() as db:
            row = lv.load_form(db, "form-1")
            case = json.loads(row["case_payload"])
            call_rows = db.execute(
                "SELECT question_id, answer FROM makeup_calls WHERE form_id=? AND answer IS NOT NULL "
                "ORDER BY call_no LIMIT ?", ("form-1", answered_count)).fetchall()
            answers = {item["question_id"]: bool(item["answer"]) for item in call_rows}
            remaining = lv.possible_scenes(case["scenes"], case["questions"], answers)["scenes"]
            return {"next_question": (
                        None if len({s["make_up_seconds"] for s in remaining}) == 1
                        else lv.follow_tree(lv.optimal_tree(remaining, case["questions"], 4),
                                            answers)["question"]),
                    "coach_range": lv.witness_range(remaining)}


if __name__ == "__main__":
    unittest.main()
