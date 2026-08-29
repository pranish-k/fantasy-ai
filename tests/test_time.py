from fpl.config import fmt_eastern


def test_deadline_renders_in_eastern():
    assert fmt_eastern("2026-09-04T17:30:00Z") == "Fri Sep 4, 1:30 PM EDT"


def test_dst_transition_is_handled():
    """Eastern goes to EST on Nov 1 2026, moving deadlines an hour earlier."""
    assert "1:30 PM EDT" in fmt_eastern("2026-10-30T17:30:00Z")
    assert "12:30 PM EST" in fmt_eastern("2026-11-07T17:30:00Z")
