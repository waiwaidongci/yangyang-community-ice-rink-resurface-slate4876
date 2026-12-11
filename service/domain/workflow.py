"""Connect measured operation evidence to incident reports and live decisions."""
from . import diagnostics, dispatches, inventory, lesson_verification, observations
from . import rink_alternatives as rules


def configure(db):
    inventory.configure(db)
    observations.configure(db)
    diagnostics.configure(db)
    dispatches.configure(db)
    lesson_verification.configure(db)


def stage(db, data):
    return inventory.stage(db, data, rules.asset)


def record(db, data):
    frame = observations.append(db, data, rules.measurement)
    return diagnostics.report(db, frame, rules.analyze)


def recommend(db, data):
    return dispatches.compose(db, data, rules)


ACTIONS = {
    "stage-rink-calendar-caps": stage,
    "publish-rink-connections": inventory.publish,
    "measure-ice-surface-reservations": record,
    "rank-rink-resurface-slates": recommend,
    "release-rink-resurface-plan": dispatches.release,
    "inventory-history": inventory.history,
    "diagnose-incidents": diagnostics.review,
    "incident-history": diagnostics.events,
    "compare-invariant-residuals": diagnostics.drift,
    "list-inventory-incidents": diagnostics.open_by_inventory,
    "list-measurement-frames": observations.history,
    "list-measurement-streams": observations.streams,
    "inspect-measurements-at": observations.by_time,
    "compare-measurement-frames": observations.difference,
    "inspect-recommendation": dispatches.inspect,
    "inspect-release": dispatches.receipt_detail,
    "list-releases": dispatches.release_history,
    **lesson_verification.ACTIONS,
    **getattr(rules, "ACTIONS", {}),
}

# Verification dials and callbacks are naturally idempotent (an outstanding call
# blocks a second dial; a repeated callback returns the recorded answer), so an
# operator retrying a request gets the original receipt instead of a side effect.
REPLAY_ACTIONS = {
    "dial-verification-call",
    "receive-verification-callback",
    "close-makeup-verification-form",
    "correct-verification-case",
}
