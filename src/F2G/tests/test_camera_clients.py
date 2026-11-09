"""Both streams must start and clean up independently."""
from pathlib import Path
import runpy
import unittest
from unittest.mock import Mock, patch


live = runpy.run_path(str(Path(__file__).resolve().parents[1] / 'isaac_f2g_live.py'))


class CameraClientsTests(unittest.TestCase):
    def test_starts_both_pinned_cameras_and_delegates_legacy_result(self):
        fixed, clair = Mock(), Mock()
        fixed.latest_result = {'camera': 'fixed'}
        with patch.dict(live['CameraClients'].__init__.__globals__,
                        LivePoseClient=Mock(side_effect=[fixed, clair])) as scope:
            group = live['CameraClients']()
            self.assertEqual(scope['LivePoseClient'].call_args_list[0].kwargs, {'camera_name': 'Camera'})
            self.assertEqual(scope['LivePoseClient'].call_args_list[1].kwargs, {'camera_name': 'Clair'})
        group.start()
        fixed.start.assert_called_once()
        clair.start.assert_called_once()
        self.assertEqual(group.latest_result, fixed.latest_result)

    def test_second_camera_is_closed_even_if_first_cleanup_fails(self):
        fixed, clair = Mock(), Mock()
        fixed.close.side_effect = RuntimeError('capture cleanup failed')
        with patch.dict(live['CameraClients'].__init__.__globals__,
                        LivePoseClient=Mock(side_effect=[fixed, clair])):
            group = live['CameraClients']()
        with self.assertRaisesRegex(RuntimeError, 'capture cleanup failed'):
            group.close()
        clair.close.assert_called_once()

    def test_constructor_failure_releases_already_created_capture(self):
        fixed = Mock()
        with patch.dict(live['CameraClients'].__init__.__globals__,
                        LivePoseClient=Mock(side_effect=[fixed, ValueError('missing Clair')])):
            with self.assertRaisesRegex(ValueError, 'missing Clair'):
                live['CameraClients']()
        fixed.close.assert_called_once()


if __name__ == '__main__':
    unittest.main()
