"""
score_alerts.py - compare the alert app's alerts with the hand-made hazard sheet (BDRoad-Sense-Sylhet).

Matching rule (fixed in advance, the same for every road and model):
  * Each hazard has a time t = the moment it is closest and still fully visible, just before the vehicle reaches it.
  * An alert counts for that hazard if it fires between t - BEFORE and t + AFTER seconds
    (default 5 s of warning before, 1 s tolerance after). For long hazards whose note says "until mm:ss",
    the window is extended to that end time.
  * Each hazard can be hit by one alert. A second alert inside an already-hit hazard's window is a DUPLICATE.
    An alert that matches no hazard is a FALSE ALARM.

Run from the project folder (.venv active):
  python scripts/score_alerts.py --sheet "data/hazards/Hazard_tagging_sheet - Road B.csv" --road "Road B"
  python scripts/score_alerts.py --sheet "data/hazards/Hazard_tagging_sheet - Road C.csv" --road "Road C"
  (--road picks the newest session whose road name contains that text; or use --session N)
Output: printed summary + <sheet name>_scored.csv next to the sheet (one row per hazard and per unmatched alert).
"""
import argparse, csv, re, sqlite3, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def to_seconds(text):
    m = re.match(r"^\s*(\d+):(\d+(?:\.\d+)?)\s*$", str(text or ""))
    return int(m.group(1)) * 60 + float(m.group(2)) if m else None


def read_sheet(path):
    rows = list(csv.reader(open(path, encoding="utf-8-sig")))
    head = next(i for i, r in enumerate(rows) if r and r[0].strip().lower() == "hazard_id")
    cols = [c.strip().lower() for c in rows[head]]
    out = []
    for r in rows[head + 1:]:
        d = dict(zip(cols, [c.strip() for c in r]))
        t = to_seconds(d.get("time (mm:ss)"))
        if not d.get("hazard_id") or t is None or not d.get("type"):
            continue
        if d["hazard_id"].upper().endswith("-EX"):          # example row
            continue
        until = re.search(r"until\s*~?\s*(\d+:\d+)", d.get("note", ""), re.I)
        d.update(t=t, end=to_seconds(until.group(1)) if until else None)
        out.append(d)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sheet", required=True, type=Path)
    ap.add_argument("--road", help="text contained in the session's road name, e.g. 'Road B'")
    ap.add_argument("--session", type=int)
    ap.add_argument("--db", type=Path, default=ROOT / "data" / "bdroad.sqlite")
    ap.add_argument("--before", type=float, default=5.0)
    ap.add_argument("--after", type=float, default=1.0)
    a = ap.parse_args()

    con = sqlite3.connect(a.db)
    if a.session is None:
        if not a.road:
            sys.exit("Give --road or --session")
        row = con.execute("SELECT id, road_name, model_name, weights_sha256 FROM sessions WHERE road_name LIKE ? "
                          "ORDER BY id DESC LIMIT 1", (f"%{a.road}%",)).fetchone()
    else:
        row = con.execute("SELECT id, road_name, model_name, weights_sha256 FROM sessions WHERE id = ?", (a.session,)).fetchone()
    if not row:
        sys.exit("Session not found")
    sid, road, model, sha = row
    alerts = con.execute("SELECT video_time_s, class_name, severity_level, confidence, track_id FROM detections "
                         "WHERE session_id = ? AND alert_fired = 1 ORDER BY video_time_s", (sid,)).fetchall()
    hazards = read_sheet(a.sheet)

    for h in hazards:
        h["lo"], h["hi"], h["hit"] = h["t"] - a.before, max(h["t"], h["end"] or h["t"]) + a.after, None
    unmatched, duplicates = [], []
    for (t, cls, sev, conf, track) in alerts:
        cands = [h for h in hazards if h["lo"] <= t <= h["hi"]]
        free = [h for h in cands if h["hit"] is None]
        if free:
            best = min(free, key=lambda h: abs(h["t"] - t))
            best["hit"] = (t, cls, sev, conf)
        elif cands:
            duplicates.append((t, cls, sev, conf))
        else:
            unmatched.append((t, cls, sev, conf))

    def rate(sel):
        n = len(sel)
        k = sum(h["hit"] is not None for h in sel)
        return f"{k}/{n} = {k / n:.0%}" if n else "n/a"
    pot = [h for h in hazards if h["type"].lower().startswith("pothole")]
    sure = [h for h in hazards if h.get("confidence", "").strip().lower() == "sure"]
    hits = sum(h["hit"] is not None for h in hazards)

    print(f"Session {sid}: {road} | model {model} | weights sha256 {str(sha)[:12]}")
    print(f"Hazards in sheet: {len(hazards)} ({len(pot)} potholes) | alerts: {len(alerts)} | window: "
          f"{a.before:g} s before to {a.after:g} s after the hazard time")
    print(f"  Alert recall, all hazards:      {rate(hazards)}")
    print(f"  Alert recall, potholes:         {rate(pot)}")
    print(f"  Alert recall, 'sure' hazards:   {rate(sure)}")
    print(f"  Alerts that hit a hazard:       {hits}/{len(alerts)}" + (f" = {hits / len(alerts):.0%} precision" if alerts else ""))
    print(f"  Duplicate alerts:               {len(duplicates)}")
    print(f"  False alarms:                   {len(unmatched)}")
    for h in hazards:
        mark = f"HIT  alert at {h['hit'][0]:6.1f}s ({h['hit'][1]}, {h['hit'][2]}, conf {h['hit'][3]:.2f})" if h["hit"] else "MISS"
        print(f"    {h['hazard_id']:6s} {h['time (mm:ss)']:>6s} {h['type']:8s} {h.get('size', ''):7s} {h.get('confidence', ''):7s} {mark}")
    for t, cls, sev, conf in unmatched:
        print(f"    FALSE ALARM at {t:6.1f}s ({cls}, {sev}, conf {conf:.2f})")

    out = a.sheet.with_name(a.sheet.stem + "_scored.csv")
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["session", "road", "hazard_id", "time", "type", "size", "confidence", "result",
                    "alert_time_s", "alert_class", "alert_severity", "alert_conf"])
        for h in hazards:
            hit = h["hit"] or ("", "", "", "")
            w.writerow([sid, road, h["hazard_id"], h["time (mm:ss)"], h["type"], h.get("size", ""), h.get("confidence", ""),
                        "hit" if h["hit"] else "miss", *hit])
        for kind, lst in (("false_alarm", unmatched), ("duplicate", duplicates)):
            for t, cls, sev, conf in lst:
                w.writerow([sid, road, "", "", "", "", "", kind, t, cls, sev, conf])
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
