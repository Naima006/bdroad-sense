from __future__ import annotations

import dataclasses

from bdroad.alerts import AlertCandidate, AlertManager, BeepPlayer

POTHOLE = "D40_Pothole"
ALLIGATOR = "D20_Alligator_Crack"


def cand(track_id=1, class_name=POTHOLE, confidence=0.6, in_zone=True, level="LOW"):
    return AlertCandidate(track_id=track_id, class_name=class_name, confidence=confidence, in_zone=in_zone, level=level)


def run(manager: AlertManager, frames: list[list[AlertCandidate]], dt: float = 0.1):
    """Feed frames one by one. Returns a list with the alerts fired at each frame."""
    return [manager.update(frame, i * dt) for i, frame in enumerate(frames)]


def test_pothole_alerts_on_third_consecutive_detection(cfg):
    fired = run(AlertManager(cfg.alerts), [[cand()], [cand()], [cand()], [cand()]])
    assert [len(f) for f in fired] == [0, 0, 1, 0]
    assert fired[2][0].track_id == 1
    assert fired[2][0].class_name == POTHOLE


def test_one_alert_per_track_even_if_it_stays_for_long(cfg):
    manager = AlertManager(cfg.alerts)
    fired = run(manager, [[cand()]] * 30)
    assert sum(len(f) for f in fired) == 1
    assert manager.alert_count == 1


def test_gap_resets_the_count(cfg):
    # seen, seen, missing, seen, seen -> no alert; a third consecutive one is needed
    fired = run(AlertManager(cfg.alerts), [[cand()], [cand()], [], [cand()], [cand()], [cand()]])
    assert [len(f) for f in fired] == [0, 0, 0, 0, 0, 1]


def test_leaving_the_zone_resets_the_count(cfg):
    fired = run(
        AlertManager(cfg.alerts),
        [[cand()], [cand()], [cand(in_zone=False)], [cand()], [cand()]],
    )
    assert sum(len(f) for f in fired) == 0


def test_low_confidence_does_not_count(cfg):
    weak = cand(confidence=0.20)   # below alerts.min_confidence = 0.25
    fired = run(AlertManager(cfg.alerts), [[weak]] * 6)
    assert sum(len(f) for f in fired) == 0


def test_confidence_exactly_at_threshold_counts(cfg):
    fired = run(AlertManager(cfg.alerts), [[cand(confidence=0.25)]] * 3)
    assert sum(len(f) for f in fired) == 1


def test_other_classes_alert_only_at_high(cfg):
    medium = cand(class_name=ALLIGATOR, level="MEDIUM")
    high = cand(class_name=ALLIGATOR, level="HIGH")
    assert sum(len(f) for f in run(AlertManager(cfg.alerts), [[medium]] * 6)) == 0
    assert sum(len(f) for f in run(AlertManager(cfg.alerts), [[high]] * 3)) == 1


def test_track_that_becomes_high_later_alerts_then(cfg):
    medium = cand(class_name=ALLIGATOR, level="MEDIUM")
    high = cand(class_name=ALLIGATOR, level="HIGH")
    fired = run(AlertManager(cfg.alerts), [[medium]] * 5 + [[high]])
    assert [len(f) for f in fired] == [0, 0, 0, 0, 0, 1]


def test_detection_without_track_id_never_alerts(cfg):
    fired = run(AlertManager(cfg.alerts), [[cand(track_id=None)]] * 6)
    assert sum(len(f) for f in fired) == 0


def test_two_tracks_alert_separately_but_sound_has_cooldown(cfg):
    manager = AlertManager(cfg.alerts)   # sound cooldown 1.5 s
    # Track 1 alerts at t = 0.2 s. Track 2 alerts at t = 0.5 s (inside the cooldown).
    frames = [[cand(1)], [cand(1)], [cand(1)], [cand(2)], [cand(2)], [cand(2)]]
    fired = run(manager, frames, dt=0.1)
    alerts = [a for f in fired for a in f]
    assert [a.track_id for a in alerts] == [1, 2]
    assert [a.play_sound for a in alerts] == [True, False]
    # A third track much later gets its sound again.
    later = [manager.update([cand(3)], 5.0 + i * 0.1) for i in range(3)]
    assert later[2][0].play_sound is True


def test_banner_is_shown_for_configured_time(cfg):
    manager = AlertManager(cfg.alerts)   # banner_seconds = 2.0
    run(manager, [[cand()]] * 3, dt=0.1)  # alert at t = 0.2
    assert manager.banner(0.1) is None   # before the alert fired
    assert manager.banner(1.0).track_id == 1
    assert manager.banner(2.3) is None


def test_persistence_comes_from_config(cfg):
    alerts_cfg = dataclasses.replace(cfg.alerts, persistence=1)
    fired = run(AlertManager(alerts_cfg), [[cand()]])
    assert len(fired[0]) == 1


def test_reset_forgets_everything(cfg):
    manager = AlertManager(cfg.alerts)
    run(manager, [[cand()]] * 3)
    manager.reset()
    assert manager.alert_count == 0
    assert sum(len(f) for f in run(manager, [[cand()]] * 3)) == 1


def test_disabled_beep_player_does_nothing(cfg):
    player = BeepPlayer(cfg.alerts, enabled=False)
    player.play()    # must not raise and must not need a sound device
    player.close()
