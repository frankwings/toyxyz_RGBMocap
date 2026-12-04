"""Model-free tests for the optional MoCapAnything V2 (animal / custom rig) engine."""

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np
from scipy.spatial.transform import Rotation

from mocap import mca2_solve as solve
from mocap.mca2_options import options
from mocap.mca2_pipeline import blend_windows, windows
from mocap.mca2_result import ASSET, FILES, POSE, RECEIPT, current, load_rig, preview_slots, save_rig
from mocap.mca2_rig import facing_check, facing_vector, read_bvh_rest

# A small quadruped: spine with head and tail, four 3-bone legs with paws (metres, Y up, facing +Z).
NAMES = ['pelvis', 'spine', 'chest', 'neck', 'head', 'tail1', 'tail2',
         'hip_L', 'knee_L', 'hock_L', 'paw_L', 'hip_R', 'knee_R', 'hock_R', 'paw_R',
         'shoulder_L', 'elbow_L', 'wrist_L', 'fpaw_L', 'shoulder_R', 'elbow_R', 'wrist_R', 'fpaw_R']
PARENTS = np.array([-1, 0, 1, 2, 3, 0, 5, 0, 7, 8, 9, 0, 11, 12, 13, 2, 15, 16, 17, 2, 19, 20, 21])
OFFSETS = np.array([[0, .45, 0], [0, .02, .15], [0, .02, .15], [0, .08, .08], [0, .06, .06], [0, .02, -.08],
                    [0, .03, -.1], [.07, -.03, -.02], [0, -.15, .03], [0, -.13, -.04], [0, -.1, .03],
                    [-.07, -.03, -.02], [0, -.15, .03], [0, -.13, -.04], [0, -.1, .03],
                    [.07, -.05, .02], [0, -.15, -.02], [0, -.12, .01], [0, -.09, .03],
                    [-.07, -.05, .02], [0, -.15, -.02], [0, -.12, .01], [0, -.09, .03]])


def rest():
    positions = np.zeros_like(OFFSETS)
    for joint, parent in enumerate(PARENTS):
        positions[joint] = OFFSETS[joint] + (positions[parent] if parent >= 0 else 0)
    return positions


def animation(frames=40, seed=0):
    """Local swings on every joint, composed through the hierarchy."""
    rng = np.random.default_rng(seed)
    t = np.arange(frames)[:, None] / 30.
    amplitude = rng.uniform(.1, .4, (1, len(NAMES), 3))
    phase = rng.uniform(0, 6, (1, len(NAMES), 3))
    local = Rotation.from_rotvec((amplitude * np.sin(2 * np.pi * t[..., None] + phase)).reshape(-1, 3)).as_matrix()
    local = local.reshape(frames, len(NAMES), 3, 3)
    world = np.zeros_like(local)
    for joint in solve.depth_order(PARENTS):
        parent = PARENTS[joint]
        world[:, joint] = local[:, joint] if parent < 0 else world[:, parent] @ local[:, joint]
    root = np.zeros((frames, 3))
    root[:, 1] = .45
    return world, solve.forward(world, rest(), PARENTS, root)


class SolveTests(unittest.TestCase):
    def test_rotations_round_trip_rig_rigid_positions(self):
        _, positions = animation()
        rotations, rebuilt = solve.solve(positions, rest(), PARENTS, positions[:, 0])
        np.testing.assert_allclose(rebuilt, positions, atol=1e-9)
        np.testing.assert_allclose(rotations @ rotations.swapaxes(-1, -2), np.broadcast_to(np.eye(3), rotations.shape),
                                   atol=1e-9)

    def test_fit_scales_to_rig_and_keeps_bone_lengths(self):
        _, positions = animation()
        # MCA2 returns normalised, root-relative joints whose bone lengths drift from the rig's.
        rng = np.random.default_rng(3)
        predicted = (positions - positions[:, :1]) * 2.4
        predicted[:, 1:] += rng.normal(0, .01, predicted[:, 1:].shape)
        rotations, fitted, report = solve.fit(predicted, rest(), PARENTS)
        child, parent = solve.bones(PARENTS)
        lengths = np.linalg.norm(fitted[:, child] - fitted[:, parent], axis=-1)
        np.testing.assert_allclose(lengths, np.broadcast_to(np.linalg.norm(rest()[child] - rest()[parent], axis=-1),
                                                            lengths.shape), atol=1e-9)
        self.assertAlmostEqual(report['scale'], 1 / 2.4, delta=.02)
        self.assertEqual([NAMES[j] for j in report['ends']], ['paw_L', 'paw_R', 'fpaw_L', 'fpaw_R'])
        self.assertLess(report['end_gap_m_median'][1], report['end_gap_m_median'][0] + 1e-6)
        self.assertLess(report['end_gap_m_median'][1], .005)
        clearance = rest()[:, 1] - rest()[:, 1].min()
        lowest = (fitted[:, report['ends'], 1] - clearance[report['ends']]).min(1)
        self.assertAlmostEqual(float(np.percentile(lowest, 5)), 0., places=9)
        np.testing.assert_allclose(fitted[:, 0, [0, 2]], 0., atol=1e-9)

    def test_fabrik_reaches_and_keeps_lengths(self):
        chain = np.array([[0., 0, 0], [0, -.15, .03], [0, -.28, 0], [0, -.38, .03]])
        lengths = np.linalg.norm(np.diff(chain, axis=0), axis=1)
        moved = solve.fabrik(chain, np.array([.05, -.33, .08]))
        np.testing.assert_allclose(moved[-1], [.05, -.33, .08], atol=1e-4)
        np.testing.assert_allclose(np.linalg.norm(np.diff(moved, axis=0), axis=1), lengths, atol=1e-9)
        np.testing.assert_allclose(moved[0], chain[0])

    def test_swing_handles_opposite_directions(self):
        source = np.array([[0., 1, 0], [1, 0, 0]])
        result = solve.swing(source, -source)
        np.testing.assert_allclose(np.einsum('nij,nj->ni', result, source), -source, atol=1e-12)


class ResultTests(unittest.TestCase):
    def test_rig_archive_validation_and_receipt(self):
        with TemporaryDirectory() as folder:
            project = Path(folder)
            save_rig(project / ASSET, NAMES, PARENTS, rest(), solve.tip_offsets(PARENTS, rest()))
            rig = load_rig(project)
            self.assertEqual(rig['names'].tolist(), NAMES)
            np.testing.assert_allclose(rig['rest'][:, :3, 3], rest(), atol=1e-6)
            self.assertEqual([NAMES[j] for j in np.array(preview_slots(rig))[[7, 8, 10, 11]]],
                             ['paw_L', 'paw_R', 'fpaw_L', 'fpaw_R'])
            world, positions = animation(8)
            np.save(project / POSE, solve.world_matrices(world, positions))
            for name in FILES:
                if not (project / name).exists():
                    (project / name).write_bytes(b'x')
            from mocap.result_artifacts import file_stat
            state = dict(frames=8, fps=30, pipeline=dict(model='mca2', result='initial'))
            (project / 'project.json').write_text(json.dumps(state), encoding='utf-8')
            receipt = dict(version=1, skeleton='mca2-user-rig', frames=8, fps=30, joints=len(NAMES),
                           outputs={name: file_stat(project / name) for name in FILES})
            (project / RECEIPT).write_text(json.dumps(receipt), encoding='utf-8')
            self.assertTrue(current(project))
            (project / POSE).write_bytes(b'changed')
            self.assertFalse(current(project))

    def test_invalid_rigs_are_rejected(self):
        with TemporaryDirectory() as folder:
            bad = list(NAMES)
            bad[3] = 'neck base'
            with self.assertRaises(ValueError):
                save_rig(Path(folder) / 'a.npz', bad, PARENTS, rest(), solve.tip_offsets(PARENTS, rest()))
            parents = PARENTS.copy()
            parents[2] = 5
            with self.assertRaises(ValueError):
                save_rig(Path(folder) / 'b.npz', NAMES, parents, rest(), solve.tip_offsets(PARENTS, rest()))


class ExportTests(unittest.TestCase):
    def test_bvh_reads_back_to_the_solved_joints(self):
        from mocap.skeleton_export import write_skeleton
        world, positions = animation(12)
        frames = solve.world_matrices(world, positions).astype(float)
        rest_transforms = np.tile(np.eye(4), (len(NAMES), 1, 1))
        rest_transforms[:, :3, 3] = rest()
        with TemporaryDirectory() as folder:
            path = Path(folder) / 'rig.bvh'
            write_skeleton(path, 'bvh', NAMES, PARENTS, rest_transforms, solve.tip_offsets(PARENTS, rest()),
                           frames.copy(), 30, {}, Path(folder), lambda *a: None, label='MCA2', root_name=None)
            names, parents, offsets = read_bvh_rest(path)
            self.assertEqual(sorted(names), sorted(NAMES))
            lines = path.read_text(encoding='ascii').split('MOTION')[1].strip().splitlines()[2:]
            values = np.array([[float(v) for v in line.split()] for line in lines])
        order = []

        def visit(joint):
            order.append(joint)
            for child in np.flatnonzero(PARENTS == joint):
                visit(int(child))

        visit(0)
        angles = values[:, 3:].reshape(len(values), len(NAMES), 3)
        local = np.zeros((len(values), len(NAMES), 3, 3))
        for slot, joint in enumerate(order):
            local[:, joint] = Rotation.from_euler('ZXY', angles[:, slot], degrees=True).as_matrix()
        rotations = np.zeros_like(local)
        for joint in solve.depth_order(PARENTS):
            parent = PARENTS[joint]
            rotations[:, joint] = local[:, joint] if parent < 0 else rotations[:, parent] @ local[:, joint]
        # The BVH lists joints depth-first; compare in that order.
        index = [NAMES.index(name) for name in names]
        np.testing.assert_allclose(offsets, rest()[index], atol=1e-8)
        replay = solve.forward(rotations, rest(), PARENTS, values[:, :3])
        np.testing.assert_allclose(replay, positions, atol=1e-6)

    def test_fbx_writer_accepts_any_root_only_when_asked(self):
        from mocap.fbx_writer import write
        world, positions = animation(3)
        frames = solve.world_matrices(world, positions).astype(float)
        eye = np.tile(np.eye(3), (len(NAMES), 1, 1))
        tips = solve.tip_offsets(PARENTS, rest())
        with TemporaryDirectory() as folder:
            with self.assertRaises(ValueError):
                write(Path(folder) / 'a.fbx', NAMES, PARENTS, rest(), eye, eye, tips, frames, 30,
                      expected_bones=len(NAMES))
            write(Path(folder) / 'b.fbx', NAMES, PARENTS, rest(), eye, eye, tips, frames, 30,
                  expected_bones=len(NAMES), root_name=None)
            self.assertGreater((Path(folder) / 'b.fbx').stat().st_size, 1000)


class RigTests(unittest.TestCase):
    def test_facing_maps_blender_axes_to_rig_axes(self):
        np.testing.assert_allclose(facing_vector('y-'), [0, 0, 1])
        np.testing.assert_allclose(facing_vector('x+'), [1, 0, 0])
        np.testing.assert_allclose(facing_vector('z+'), [0, 1, 0])

    def test_facing_check_uses_head_like_joints(self):
        self.assertEqual(facing_check(NAMES, PARENTS, rest())[0], 'front')
        flipped = rest() * [1, 1, -1]
        self.assertEqual(facing_check(NAMES, PARENTS, flipped)[0], 'reversed')
        self.assertEqual(facing_check(['a', 'b'], np.array([-1, 0]), np.array([[0, 0, 0], [0, 0, 1.]]))[0],
                         'unverified')

    def test_options_validation(self):
        self.assertEqual(options()['facing'], 'auto')
        self.assertEqual(options({'rig': ' a.fbx ', 'prompt': 'dog'})['rig'], 'a.fbx')
        for bad in ({'facing': 'up'}, {'prompt': ''}, {'rig': 3}):
            with self.assertRaises(ValueError):
                options(bad)


class PipelineTests(unittest.TestCase):
    def test_windows_cover_long_clips_and_blend_back(self):
        self.assertEqual(windows(120), [(0, 120)])
        spans = windows(1800)
        self.assertEqual(spans[0][0], 0)
        self.assertEqual(spans[-1][1], 1800)
        self.assertTrue(all(stop - start == 301 for start, stop in spans))
        values = np.random.default_rng(1).normal(size=(700, 5, 3))
        values -= values[:, :1]
        parts = [((start, stop), values[start:stop]) for start, stop in windows(700)]
        np.testing.assert_allclose(blend_windows(parts, 700), values, atol=1e-12)

    def test_engine_is_registered_as_optional(self):
        from mocap.local_choices import OPTIONAL_RUNTIMES, runtime_ready
        from mocap.motion_tools import MOTION_TOOLS
        self.assertEqual(MOTION_TOOLS['mca2'].stages(correction=True), ['mca2_reconstruct'])
        self.assertIn('mca2', OPTIONAL_RUNTIMES)
        with TemporaryDirectory() as folder:
            from unittest.mock import patch
            with patch('mocap.mca2_runtime.ROOT', Path(folder)):
                self.assertFalse(runtime_ready('mca2'))

    def test_cli_rejects_mca2_options_for_other_models(self):
        from mocap.cli import parser
        args = parser().parse_args(['reconstruct', 'clip.mp4', '--model', 'exmr', '--mca2-prompt', 'dog'])
        from mocap.cli_workflows import stage_settings
        with self.assertRaises(ValueError):
            stage_settings(args, {}, False)
        args = parser().parse_args(['reconstruct', 'clip.mp4', '--model', 'mca2', '--mca2-facing', 'y-'])
        self.assertEqual(args.mca2_facing, 'y-')


if __name__ == '__main__':
    unittest.main()
