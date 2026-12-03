"""Robot identity repair (docs/ROBOT_TRACKING.md): every robot keeps one name all match, its shots and photos follow
it. Synthetic detections only: no model, GPU or video."""
import base64
import json
import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from control_vision.analytics.detect import FrameDetections  # noqa: E402
from control_vision.analytics.engine import MatchAnalyzer, Shot  # noqa: E402
from control_vision.analytics import identity  # noqa: E402

FPS = 30.0


def patch(bgr, size=64) -> np.ndarray:
    """A robot-ish crop: a grey frame with a coloured body."""
    img = np.full((size, size, 3), 120, np.uint8)
    img[8:-8, 8:-8] = bgr
    return img


GREEN, ORANGE, PURPLE, CYAN = (40, 160, 40), (0, 120, 240), (150, 40, 130), (200, 190, 20)


def frame_dets(i: int, boxes, colours) -> FrameDetections:
    n = len(boxes)
    return FrameDetections(i, i / FPS, np.array(boxes, np.float32).reshape(n, 4), np.full(n, 0.9, np.float32),
                           np.zeros(n, np.int16), np.array(colours, np.int8))


def crossing_match(seconds: float = 8.0):
    """Two red robots drive across each other along a line; the green one's bumpers are readable for the first second
    only. A blue robot
    sits still nearby. Returns (detections, appearance signature per (frame, det), which robot each box is)."""
    dets, feats, truth = [], {}, {}
    sig = {"orange": identity.appearance(patch(ORANGE)), "green": identity.appearance(patch(GREEN)),
           "blue": identity.appearance(patch(CYAN))}
    n = int(seconds * FPS)
    for i in range(n):
        u = i / (n - 1)
        xo = 200 + 600 * u          # orange: left to right, red bumpers read
        xg = 800 - 600 * u          # green: right to left, bumpers never read
        robots = [("orange", [xo, 300, xo + 100, 400], 1), ("green", [xg, 310, xg + 100, 410], 1 if i < FPS else 0),
                  ("blue", [1000, 300, 1100, 400], 2)]
        dets.append(frame_dets(i, [b for _, b, _ in robots], [c for _, _, c in robots]))
        for k, (who, _, _) in enumerate(robots):
            truth[(i, k)] = who
            if i % 3 == 0:
                feats[(i, k)] = sig[who]
    return dets, feats, truth


def run(dets, feats, repair=True) -> MatchAnalyzer:
    an = MatchAnalyzer(FPS)
    an.repair_identities = repair
    for d in dets:
        an.step(d, None)
    an.robots.features.update(feats)
    an.finish()
    return an


def names_by_robot(an: MatchAnalyzer, truth) -> dict[str, set]:
    out = {}
    for (fi, k), who in truth.items():
        name = an.robot_name(None, 0.0, (fi, k)) if an.identity else None
        out.setdefault(who, set()).add(name)
    return out


class AppearanceTest(unittest.TestCase):
    def test_same_robot_is_near_and_another_is_far(self):
        a = identity.appearance(patch(GREEN))
        b = identity.appearance(patch((50, 150, 45), size=90))   # same robot, closer, slightly other light
        c = identity.appearance(patch(ORANGE))
        self.assertEqual(a.shape, (56,))
        self.assertAlmostEqual(float(a[:28].sum()), 1.0, places=5)
        self.assertLess(identity.appearance_distance(a, b), 0.2)
        self.assertGreater(identity.appearance_distance(a, c), 0.5)
        self.assertAlmostEqual(identity.appearance_distance(a, a), 0.0, places=5)


class AllianceTest(unittest.TestCase):
    def test_majority_and_at_most_two_per_alliance(self):
        # the identity with no colour reads at all goes where there is room
        self.assertEqual(identity.alliances_of([(30, 1), (0, 20), (5, 0), (0, 0)]), ["red", "blue", "red", "blue"])
        # three identities read red: the least convinced one (6 red, 4 blue) is blue
        self.assertEqual(identity.alliances_of([(40, 0), (6, 4), (30, 2), (0, 25)]), ["red", "blue", "red", "blue"])
        # a practice video: two red robots, nothing blue, no one is moved
        self.assertEqual(identity.alliances_of([(20, 0), (15, 1), (-1, -1), (-1, -1)]), ["red", "red", None, None])


class RepairTest(unittest.TestCase):
    def test_crossing_robots_keep_their_names(self):
        dets, feats, truth = crossing_match()
        online = run(dets, feats, repair=False)
        # the online tracker alone: the unreadable green robot is carried by whatever slot is nearest
        slots_green = {r[3] for r in online.robots.log if truth[(r[0], r[1])] == "green"}
        self.assertTrue(slots_green - {None})
        an = run(dets, feats)
        names = names_by_robot(an, truth)
        for who in ("orange", "green", "blue"):
            self.assertEqual(len(names[who]), 1, f"{who} had names {names[who]}")
        self.assertEqual(len({next(iter(v)) for v in names.values()}), 3)   # three robots, three names
        self.assertTrue(next(iter(names["orange"])).startswith("R"))
        self.assertTrue(next(iter(names["blue"])).startswith("B"))

    def test_a_red_robot_never_continues_a_blue_name(self):
        # Blue robot leaves at 2 s; an unreadable red-looking robot appears where it was 0.3 s later. The online
        # tracker continues the blue slot with it; the repair gives it a name of its own.
        dets, feats, truth = [], {}, {}
        sig_b, sig_r = identity.appearance(patch(CYAN)), identity.appearance(patch(ORANGE))
        for i in range(int(5 * FPS)):
            t = i / FPS
            if t < 2.0:
                boxes, cols, who, sig = [[500, 300, 600, 400]], [2], ["blue"], [sig_b]
            elif t < 2.3:
                boxes, cols, who, sig = [], [], [], []
            else:
                x = 520 + 40 * (t - 2.3)
                boxes, cols, who, sig = [[x, 300, x + 100, 400]], [1 if t > 3.5 else 0], ["red"], [sig_r]
            dets.append(frame_dets(i, boxes, cols))
            for k in range(len(boxes)):
                truth[(i, k)] = who[k]
                if i % 3 == 0:
                    feats[(i, k)] = sig[k]
        online = run(dets, feats, repair=False)
        self.assertIn("B1", {r[3] for r in online.robots.log if truth[(r[0], r[1])] == "red"})
        an = run(dets, feats)
        names = names_by_robot(an, truth)
        self.assertEqual(names["blue"], {"B1"})
        self.assertEqual(names["red"], {"R1"})

    def test_shots_follow_the_repaired_robot(self):
        dets, feats, truth = crossing_match()
        an = MatchAnalyzer(FPS)
        for d in dets:
            an.step(d, None)
        an.robots.features.update(feats)
        # a shot the online tracker credited to whichever slot held the green robot at 6 s
        t = 6.0
        i = int(t * FPS)
        slot = next(r[3] for r in an.robots.log if r[0] == i and truth[(r[0], r[1])] == "green")
        x = 800 - 600 * i / (len(dets) - 1) + 50
        an.shots.append(Shot(slot, "red", t, t + 0.5, "pollen", (x, 300), (x, 100), 10.0, 60.0, (x, 100),
                             [(t, x, 300), (t + 0.5, x, 100)]))
        an.finish()
        green = {an.robot_name(None, 0.0, k) for k, who in truth.items() if who == "green"}
        self.assertEqual({an.shots[0].robot}, green)
        self.assertEqual(an.shots[0].alliance, "red" if an.shots[0].robot.startswith("R") else "blue")
        # the paths used to re-credit shots are the repaired ones
        path = an.robots.slots[an.shots[0].robot].path
        self.assertTrue(path and all(abs(p[2] - 410) < 1e-3 for p in path))   # the green robot's box bottom

    def test_without_logged_detections_nothing_changes(self):
        an = MatchAnalyzer(FPS)
        an.finish()
        self.assertIsNone(an.identity)
        self.assertEqual(an.robot_name("R1", 1.0), "R1")


class SnapshotRenameTest(unittest.TestCase):
    def test_photos_follow_the_repaired_robot(self):
        from control_vision.analytics.snapshots import RobotSnapshots, Seen
        snaps = RobotSnapshots(keep=3)
        red = np.zeros((200, 300, 3), np.uint8)
        red[:, :, 2] = 220   # a frame whose every pixel is saturated red: every box reads red bumpers
        for k in range(40):
            t = k * 0.5
            # slot B2 carries a red robot from 10 s on (an online swap)
            size = 60 + 2 * k   # the robot comes closer: later moments are better pictures
            snaps.offer(t, red, [Seen("B2", np.array([20, 20, 20 + size, 20 + size], float), t, (k, 0))])
        rename = lambda slot, t, key: "B2" if t < 10 else "R1"   # what the repair decided
        out = snaps.export(rename)
        # every photo the online slot took of a red robot belongs to R1; B2's red-bumpered crops are not its photos
        self.assertNotIn("B2", out)
        self.assertEqual(len(out["R1"]), 3)
        self.assertTrue(all(p["t"] >= 10 for p in out["R1"]))
        self.assertTrue(base64.b64decode(out["R1"][0]["jpg"]))

    def test_a_photo_must_look_like_its_robot(self):
        from control_vision.analytics.snapshots import RobotSnapshots, Seen
        snaps = RobotSnapshots(keep=4)
        for k in range(20):
            t = k * 2.0
            frame = np.full((200, 300, 3), 120, np.uint8)
            frame[30:110, 30:110] = ORANGE if k % 2 else GREEN   # every other moment the box holds another robot
            snaps.offer(t, frame, [Seen("R1", np.array([20, 20, 120, 120], float), t, (k, 0))])
        looks = {"R1": identity.appearance(patch(GREEN))}
        out = snaps.export(lambda slot, t, key: slot, looks)
        self.assertEqual(len(out["R1"]), 4)
        self.assertTrue(all(round(p["t"] / 2) % 2 == 0 for p in out["R1"]))   # only the green moments
        self.assertEqual(len(snaps.export(lambda slot, t, key: slot)["R1"]), 4)   # no looks: no filter

    def test_two_unslotted_robots_in_one_frame_both_get_candidates(self):
        from control_vision.analytics.snapshots import LOOSE, RobotSnapshots, Seen
        snaps = RobotSnapshots()
        frame = np.full((200, 400, 3), 128, np.uint8)
        for k in range(10):
            t = k * 0.5
            snaps.offer(t, frame, [Seen(LOOSE, np.array([20, 20, 120, 120], float), t, (k, 0)),
                                   Seen(LOOSE, np.array([250, 20, 390, 160], float), t, (k, 1))])
        out = snaps.export(lambda slot, t, key: "R1" if key[1] == 0 else "R2")
        self.assertEqual(sorted(out), ["R1", "R2"])

    def test_left_out_boxes_have_no_photos(self):
        from control_vision.analytics.snapshots import LOOSE, RobotSnapshots, Seen
        snaps = RobotSnapshots()
        frame = np.full((200, 300, 3), 128, np.uint8)
        snaps.offer(1.0, frame, [Seen(LOOSE, np.array([20, 20, 120, 120], float), 1.0, (30, 0))])
        self.assertEqual(snaps.export(), {})
        self.assertEqual(snaps.export(lambda slot, t, key: None), {})
        self.assertEqual(list(snaps.export(lambda slot, t, key: "R2")), ["R2"])


class LabelFixtureTest(unittest.TestCase):
    def test_label_fixtures_are_well_formed(self):
        folder = ROOT / "tests" / "fixtures" / "robot_identity"
        files = sorted(folder.glob("*.json"))
        self.assertGreaterEqual(len(files), 1)
        for path in files:
            data = json.loads(path.read_text(encoding="utf-8"))
            self.assertEqual(sorted(set(data["cast"].values())), ["blue", "red"], path.name)
            labels = {r for _, _, r in data["dets"]}
            self.assertTrue(labels <= set(data["cast"]) | {"x"}, path.name)
            keys = [(f, k) for f, k, _ in data["dets"]]
            self.assertEqual(len(keys), len(set(keys)), path.name)


if __name__ == "__main__":
    unittest.main()
