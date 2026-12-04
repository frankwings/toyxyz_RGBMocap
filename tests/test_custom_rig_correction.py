"""Model-free tests for the N-leg custom-rig Motion Correction (MCA2 results)."""

import json
import subprocess
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from mocap import custom_rig_correction as correction
from mocap import mca2_solve as solve

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_mca2 import NAMES, PARENTS, rest  # noqa: E402

FPS = 30.
LEGS = {'paw_L': 0., 'paw_R': .5, 'fpaw_L': .5, 'fpaw_R': 0.}


def walk(frames=120, speed=.5, period=.5, stance=.6):
    """A trotting walk on the test rig: the root travels +Z; each paw stands still on the floor while planted."""
    base = rest()
    t = np.arange(frames) / FPS
    root = np.zeros((frames, 3))
    root[:, 2] = speed * t
    positions = base[None] + root[:, None]
    planted = np.zeros((frames, len(LEGS)), bool)
    stride = speed * period
    for k, (name, phase) in enumerate(LEGS.items()):
        end = NAMES.index(name)
        links = solve.chain(PARENTS, end, 3)
        cycle = (t / period + phase) % 1.
        planted[:, k] = cycle < stance
        start = np.floor(t / period + phase)
        # Stance: the paw stays where the cycle put it down. Swing: an arc to the next foothold.
        down = (start - phase) * period * speed + base[end, 2] + stride * .5
        swing = (cycle - stance) / (1 - stance)
        target = np.tile(base[end], (frames, 1))
        target[:, 2] = np.where(planted[:, k], down, down + swing * stride)
        target[:, 1] = base[end, 1] + np.where(planted[:, k], 0., .05 * np.sin(np.pi * swing))
        for f in range(frames):
            positions[f, links] = solve.fabrik(positions[f, links], target[f])
    rotations, positions = solve.solve(positions, base, PARENTS, positions[:, 0])
    return rotations, positions, root, planted


class CorrectionTests(unittest.TestCase):
    def test_recovers_root_travel_and_pins_planted_paws(self):
        _, truth, root, _ = walk()
        # MCA2-like input: no root travel, small per-frame noise.
        rng = np.random.default_rng(2)
        source = truth - root[:, None] * [1, 0, 1] + rng.normal(0, .002, truth.shape)
        rotations, source = solve.solve(source, rest(), PARENTS, source[:, 0])
        _, corrected, contacts, report = correction.correct(rotations, source, NAMES, PARENTS, rest(), FPS)
        self.assertEqual(report['contacts'], ['paw_L', 'paw_R', 'fpaw_L', 'fpaw_R'])
        travel = root[-1, 2] - root[0, 2]
        self.assertAlmostEqual(report['root_travel_m'], travel, delta=.1 * travel)
        before = correction.planted_speed(source, contacts['ends'], contacts['planted'], FPS)
        after = correction.planted_speed(corrected, contacts['ends'], contacts['planted'], FPS)
        self.assertGreater(before['median'], .3)
        self.assertLess(after['median'], .02)
        child, parent = solve.bones(PARENTS)
        np.testing.assert_allclose(np.linalg.norm(corrected[:, child] - corrected[:, parent], axis=-1),
                                   np.broadcast_to(np.linalg.norm(rest()[child] - rest()[parent], axis=-1),
                                                   (len(corrected), len(child))), atol=1e-9)
        self.assertGreater(corrected[..., 1].min(), -1e-4)
        self.assertLess(report['joint_change_m']['mean'], .02)

    def test_settles_a_still_paw_that_hovers_above_the_floor(self):
        frames = 40
        base = rest()
        positions = np.repeat(base[None], frames, 0)
        paw = NAMES.index('fpaw_L')
        links = solve.chain(PARENTS, paw, 3)
        lifted = base[paw] + [0, .035, 0]
        for f in range(frames):
            positions[f, links] = solve.fabrik(positions[f, links], lifted)
        rotations, positions = solve.solve(positions, base, PARENTS, positions[:, 0])
        _, corrected, contacts, report = correction.correct(rotations, positions, NAMES, PARENTS, base, FPS)
        k = list(contacts['ends']).index(paw)
        self.assertTrue(contacts['planted'][:, k].all())
        self.assertGreater(report['settled_frames'], 0)
        clearance = base[paw, 1] - base[:, 1].min()
        np.testing.assert_allclose(corrected[:, paw, 1], clearance, atol=1e-3)

    def test_named_contacts_and_errors(self):
        self.assertEqual(correction.contact_joints(NAMES, PARENTS, rest(), 'paw_L, fpaw_R'),
                         [NAMES.index('paw_L'), NAMES.index('fpaw_R')])
        with self.assertRaises(ValueError):
            correction.contact_joints(NAMES, PARENTS, rest(), 'hoof')

    def test_inputs_are_not_modified(self):
        rotations, positions, _, _ = walk(30)
        copies = rotations.copy(), positions.copy()
        correction.correct(rotations, positions, NAMES, PARENTS, rest(), FPS)
        np.testing.assert_array_equal(rotations, copies[0])
        np.testing.assert_array_equal(positions, copies[1])


class IsolationTests(unittest.TestCase):
    def test_human_correction_never_imports_the_custom_rig_path(self):
        code = ('import sys; import mocap.correction, mocap.foot_contacts, mocap.contact_trajectory, '
                'mocap.anatomical_ik, mocap.gemx_correct; '
                'print(any(name in sys.modules for name in ("mocap.custom_rig_correction", "mocap.mca2_correct")))')
        result = subprocess.run([sys.executable, '-c', code], cwd=Path(__file__).resolve().parents[1],
                                capture_output=True, text=True, check=True)
        self.assertEqual(result.stdout.strip(), 'False')

    def test_correction_record_tracks_options_and_outputs(self):
        from mocap import mca2_correct
        from mocap.mca2_result import ASSET, FILES, POSE, RECEIPT, save_rig
        from mocap.result_artifacts import file_stat
        rotations, positions, _, _ = walk(20)
        with TemporaryDirectory() as folder:
            project = Path(folder)
            save_rig(project / ASSET, NAMES, PARENTS, rest(), solve.tip_offsets(PARENTS, rest()))
            np.save(project / POSE, solve.world_matrices(rotations, positions - positions[:, :1] * [1, 0, 1]))
            for name in FILES:
                if not (project / name).exists():
                    (project / name).write_bytes(b'x')
            state = dict(frames=20, fps=30, pipeline=dict(model='mca2', result='initial'))
            (project / 'project.json').write_text(json.dumps(state), encoding='utf-8')
            (project / RECEIPT).write_text(json.dumps(dict(
                version=1, skeleton='mca2-user-rig', frames=20, fps=30, joints=len(NAMES),
                outputs={name: file_stat(project / name) for name in FILES})), encoding='utf-8')
            mca2_correct.run(project, lambda *a, **k: None)
            self.assertIsNotNone(mca2_correct.selected(project))
            state = json.loads((project / 'project.json').read_text(encoding='utf-8'))
            self.assertEqual(state['pipeline']['result'], mca2_correct.KIND)
            state['mca2_correction'] = {'contacts': 'paw_L'}
            (project / 'project.json').write_text(json.dumps(state), encoding='utf-8')
            self.assertIsNone(mca2_correct.selected(project))
            self.assertIsNotNone(mca2_correct.selected(project, ignore_options=True))
            (project / mca2_correct.CORRECTED).write_bytes(b'changed')
            self.assertIsNone(mca2_correct.selected(project, ignore_options=True))


if __name__ == '__main__':
    unittest.main()
