"""Offline checks for the private Space. Never contact the Hub or allocate a GPU."""
import json
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from space.deploy import BASE_FILES, REFERENCES, REVISION, ZERO_GPU, package, publish
from yuuka.inference import InferenceSession
from yuuka.models import load_registry


class SpaceTests(unittest.TestCase):
    def test_package_contains_only_studio_and_approved_assets(self):
        def fixture(path, digest):
            return digest.encode()

        with patch('space.deploy.checked_bytes', side_effect=fixture) as get_asset:
            files = package()
        self.assertEqual(get_asset.call_count, 6)
        self.assertEqual(len([p for p in files if p.endswith('.safetensors')]), 1)
        self.assertEqual(len([p for p in files if p.endswith('.wav')]), 5)
        self.assertFalse(any(p.startswith(('experiments/', 'models/', 'data/')) for p in files))
        self.assertNotIn(b'experiments/', files['configs/models.json'])
        db = json.loads(files['configs/models.json'])
        self.assertEqual(db['defaults']['model_id'], 'maximum-950')
        self.assertEqual([m['id'] for m in db['models']], ['foundation', 'maximum-950'])
        self.assertEqual([r['id'] for r in db['references']], list(REFERENCES))
        self.assertEqual(set(db['foundation']['files']), set(BASE_FILES))
        self.assertIn((','.join(BASE_FILES) + ' ' + REVISION).encode(), files['README.md'])
        for ref in db['references']:
            self.assertEqual(files[ref['path']], ref['sha256'].encode())
            self.assertTrue(ref['text'])

    def test_preload_skips_warmup_and_adapter_selection(self):
        session = InferenceSession(load_registry())
        with patch.object(session, '_load_foundation') as load, patch.object(session, 'select') as select:
            session.preload('maximum-950')
            load.assert_called_once_with(session.entries['maximum-950']['lora_config'], warmup=False)
            select.assert_not_called()

    def test_no_upload_on_incorrect_account_or_visibility_or_hardware(self):
        for owner, private, protected, hardware in [
            ('someone-else', True, False, ZERO_GPU), ('user', False, False, ZERO_GPU),
            ('user', True, True, ZERO_GPU), ('user', True, False, 't4-small'),
            ('user', True, False, None),
        ]:
            with self.subTest(owner=owner, private=private, protected=protected, hardware=hardware):
                api = Mock()
                api.whoami.return_value = {'name': owner}
                api.space_info.return_value = SimpleNamespace(
                    id='user/Yuuka-TTS-Studio', private=private, protected=protected)
                api.get_space_runtime.return_value = SimpleNamespace(requested_hardware=hardware, hardware=None)
                with self.assertRaises(RuntimeError):
                    publish(api, 'user', {'app.py': b'example'})
                api.create_commit.assert_not_called()
                if owner != 'user':
                    api.create_repo.assert_not_called()
                else:
                    api.create_repo.assert_called_once_with(
                        repo_id='user/Yuuka-TTS-Studio', repo_type='space', private=True,
                        space_sdk='gradio', space_hardware=ZERO_GPU, exist_ok=False)

    def test_upload_uses_verified_revision(self):
        api = Mock()
        api.whoami.return_value = {'name': 'user'}
        api.get_space_runtime.return_value = SimpleNamespace(requested_hardware=ZERO_GPU)
        api.space_info.return_value = SimpleNamespace(
            id='user/Yuuka-TTS-Studio', private=True, protected=False, sha='a' * 40,
            siblings=[SimpleNamespace(rfilename='app.py', size=7, lfs=None)])
        api.create_commit.return_value = SimpleNamespace(oid='b' * 40)
        with patch('builtins.print'):
            publish(api, 'user', {'app.py': b'example'})
        self.assertEqual(api.create_commit.call_args.kwargs['parent_commit'], 'a' * 40)
        api.space_info.assert_called_with('user/Yuuka-TTS-Studio', revision='b' * 40, files_metadata=True)
