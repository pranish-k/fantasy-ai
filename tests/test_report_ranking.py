from fpl.report import rank_plans


def test_tied_win_odds_go_to_the_bigger_points_gain():
    # GW10: both plans showed 0.0% P(win), but rolling (+0.0) was listed,
    # and so recommended, above a +16.8 transfer.
    p_win = {"three transfers": 0.003, "two transfers": 0.001,
             "Roll the transfer": 0.0004, "one transfer": 0.0001}
    net = {"three transfers": 41.9, "two transfers": 33.2,
           "Roll the transfer": 0.0, "one transfer": 16.8}
    assert rank_plans(p_win, net) == [
        "three transfers", "two transfers", "one transfer", "Roll the transfer"]


def test_higher_win_odds_beat_a_bigger_points_gain():
    p_win = {"safe": 0.42, "greedy": 0.38}
    net = {"safe": 5.0, "greedy": 20.0}
    assert rank_plans(p_win, net) == ["safe", "greedy"]
