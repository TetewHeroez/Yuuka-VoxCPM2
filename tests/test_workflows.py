"""CPU checks for migration, immutable outputs, and adapter switching. No training."""
import ast
import importlib
import json
import sys
import tempfile
import unittest
import wave
from pathlib import Path
from unittest.mock import patch

from yuuka.runtime import PROJECT_ROOT, resolve_config_path
from yuuka.runs import load_metrics, read_jsonl, write_json, sha256
from yuuka.inference import InferenceSession
from yuuka.training.stopping import TrendStop


class WorkflowTests(unittest.TestCase):
    def test_old_script_imports_are_same_module(self):
        sys.path.insert(0, str(PROJECT_ROOT / 'scripts'))
        try:
            pairs = {'prepare_game_dataset': 'yuuka.data.game', 'prepare_asmr_dataset': 'yuuka.data.asmr',
                     'train_voxcpm2': 'yuuka.training.launch', 'generate_voxcpm2': 'yuuka.inference',
                     'asmr_source': 'yuuka.data.sources', 'voxcpm2_runtime': 'yuuka.runtime'}
            for old, new in pairs.items():
                self.assertIs(importlib.import_module(old), importlib.import_module(new))
        finally:
            sys.path.pop(0)

    def test_legacy_configuration_aliases(self):
        for name in ('lora.json', 'full.json', 'benchmark.jsonl'):
            self.assertEqual(resolve_config_path(PROJECT_ROOT/'configs/voxcpm2'/name), PROJECT_ROOT/'configs'/name)
        unknown = PROJECT_ROOT/'configs/voxcpm2/custom.json'
        self.assertEqual(resolve_config_path(unknown), unknown)

    def test_existing_config_takes_precedence(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp)/'lora.json'
            path.write_text('{}')
            self.assertEqual(resolve_config_path(path), path)

    def test_receipt_cannot_overwrite(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp)/'receipt.json'
            write_json(path, {'original': True})
            with self.assertRaises(FileExistsError):
                write_json(path, {})
            self.assertEqual(json.loads(path.read_text()), {'original': True})

    def test_historical_output_blocked(self):
        registry = {'models': [], 'references': []}
        for name in ('models/out', 'data/out', 'experiments/voxcpm2/new'):
            with self.assertRaises(ValueError):
                InferenceSession(registry, PROJECT_ROOT/name)

    def test_duplicate_metric_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            row = {'step': 0, 'split': 'train', 'metrics': {'loss/diff': 1.0}}
            (Path(temp)/'metrics.jsonl').write_text((json.dumps(row)+'\n')*2)
            with self.assertRaises(ValueError):
                load_metrics(temp)

    def test_saved_early_stop_replay(self):
        run = PROJECT_ROOT/'experiments/voxcpm2/lora-maximum-20261212'
        if not run.exists():
            self.skipTest('Local historical run not distributed with source')
        policy = TrendStop()
        actual = [policy.update(r['update'], r['metrics']) for r in load_metrics(run) if r['split']=='val']
        self.assertEqual(actual, read_jsonl(run/'early-stopping.jsonl'))
        self.assertEqual(actual[-1]['update'], 950)
        self.assertTrue(actual[-1]['stop'])

    def test_snapshot_is_new_and_original_unchanged(self):
        from yuuka.training.worker import prepare_snapshot
        source = PROJECT_ROOT/'external/VoxCPM/scripts/train_voxcpm_finetune.py'
        if not source.exists():
            self.skipTest('Pinned upstream checkout is local')
        before = sha256(source)
        with tempfile.TemporaryDirectory() as temp:
            destination = Path(temp)/'trainer.py'
            prepare_snapshot(source, destination)
            text = destination.read_text(encoding='utf-8')
            ast.parse(text)
            self.assertIn('(step + 1) % valid_interval', text)
            self.assertIn('Unexpected dataset filtering', text)
            with self.assertRaises(FileExistsError):
                prepare_snapshot(source, destination)
        self.assertEqual(sha256(source), before)

    def test_manifest_audio_and_reference_resolve(self):
        from yuuka.training.launch import check_manifest
        with tempfile.TemporaryDirectory() as temp:
            directory = Path(temp)
            with wave.open(str(directory/'clip.wav'), 'wb') as wav:
                wav.setparams((1, 2, 16000, 0, 'NONE', 'not compressed'))
                wav.writeframes(b'\x00\x00'*1600)
            path = directory/'train.jsonl'
            path.write_text(json.dumps({'audio':'clip.wav','ref_audio':'clip.wav','text':'test'})+'\n')
            manifest = check_manifest(path)
            self.assertEqual(manifest.samples, manifest.references)
            self.assertEqual(manifest.samples, {(directory/'clip.wav').resolve()})
            path.write_text(json.dumps({'audio':'clip.wav','text':''})+'\n')
            with self.assertRaises(ValueError):
                check_manifest(path)

    def test_audio_write_refuses_existing(self):
        from yuuka.inference import write_sample
        import numpy as np
        import soundfile as sf
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp)/'audio.wav'
            write_sample(path, np.zeros(480), {}, sf)
            before = sha256(path)
            with self.assertRaises(FileExistsError):
                write_sample(path, np.ones(480), {}, sf)
            self.assertEqual(sha256(path), before)

    def test_asr_normalization(self):
        from yuuka.evaluation.asr import score
        self.assertEqual(score('1 per 2', 'satu per dua', 'id')['error_rate'], 0)
        self.assertEqual(score('四分の一', '四分の一', 'ja')['error_rate'], 0)

    def test_adapter_switch_and_corruption_fails_closed(self):
        import torch
        from safetensors.torch import save_file, load_file
        class FakeTTS:
            def __init__(self, rank):
                self.param = torch.nn.Parameter(torch.zeros(rank, 2))
            def named_parameters(self):
                return [('layer.lora_A', self.param)]
        class FakeModel:
            def __init__(self, config):
                self.tts_model = FakeTTS(config['r'])
                self.enabled = False
            def set_lora_enabled(self, enabled):
                self.enabled = enabled
            def load_lora(self, path):
                values = load_file(path)
                self.tts_model.param.data.copy_(values['layer.lora_A'])
                return list(values), []
        with tempfile.TemporaryDirectory() as temp:
            entries = [{'id':'foundation','lora_config':None}]
            for index, rank in enumerate([2, 2, 3]):
                path = Path(temp)/f'{index}.safetensors'
                save_file({'layer.lora_A':torch.full((rank,2),float(index+1))}, str(path))
                entries.append({'id':str(index),'lora_config':{'r':rank},'weights':str(path),
                                'sha256':sha256(path),'tensor_count':1})
            session = InferenceSession({'models':entries,'references':[]}, Path(temp)/'out')
            def fake_load(config):
                session.model = FakeModel(config)
                session.signature = json.dumps(config,sort_keys=True)
                session.loaded_id = None
                session.load_count += 1
            with patch.object(session, '_load_foundation', side_effect=fake_load):
                session.select('0'); session.select('1')
                self.assertEqual(session.load_count,1)
                session.select('foundation')
                self.assertFalse(session.model.enabled)
                session.select('1')
                self.assertTrue(session.model.enabled)
                session.select('2')
                self.assertEqual(session.load_count,2)
                Path(entries[1]['weights']).write_bytes(b'corrupt')
                with self.assertRaises(ValueError):
                    session.select('0')
                self.assertFalse(session.model.enabled)
                self.assertIsNone(session.active_id)

    def test_studio_default_model_selection(self):
        from types import SimpleNamespace
        from yuuka.models import load_registry
        from yuuka.studio import default_model_id

        registry = load_registry()
        entries = {entry['id']: entry for entry in registry['models']}
        self.assertEqual(registry['defaults']['model_id'], 'maximum-950')
        self.assertIs(entries['maximum-950']['preferred'], True)
        self.assertIs(entries['maximum-900']['preferred'], False)

        with tempfile.TemporaryDirectory() as temp:
            weights = Path(temp) / 'lora_weights.safetensors'
            weights.write_bytes(b'placeholder')
            session = SimpleNamespace(
                registry={'defaults': {'model_id': 'maximum-950'}},
                entries={'foundation': {'id': 'foundation', 'weights': None},
                         'maximum-950': {'id': 'maximum-950', 'weights': str(weights)}},
            )
            self.assertEqual(default_model_id(session), 'maximum-950')
            weights.unlink()
            self.assertEqual(default_model_id(session), 'foundation')
            session.registry = {'defaults': {}}
            self.assertEqual(default_model_id(session), 'foundation')

    def test_style_formatting_and_studio_presets(self):
        from yuuka.inference import STYLES, format_style_input
        from yuuka.studio import STYLE_LABELS

        self.assertEqual(STYLE_LABELS[0][1], 'auto')
        self.assertEqual([value for _, value in STYLE_LABELS if value != 'auto'], list(STYLES))
        self.assertEqual(format_style_input('Hello', style='neutral'), ('neutral', '', 'Hello'))
        self.assertEqual(
            format_style_input('Hello', style='tsundere'),
            ('tsundere', STYLES['tsundere'], f"({STYLES['tsundere']})Hello"),
        )
        self.assertEqual(
            format_style_input('Hello', style='neutral', style_instruction='Warm and calm'),
            ('neutral', 'Warm and calm', '(Warm and calm)Hello'),
        )
        self.assertEqual(
            format_style_input('Hello', style='tsundere', style_instruction='   '),
            ('tsundere', '', 'Hello'),
        )
        with self.assertRaises(ValueError):
            format_style_input('Hello', style='unknown')
        with self.assertRaises(ValueError):
            format_style_input('Hello', style='neutral', style_instruction='Warm (soft)')

    def test_prosody_auto_and_composition(self):
        from yuuka.models import load_registry
        from yuuka.prosody import (
            INTONATION_OPTIONS,
            PACE_OPTIONS,
            compose_style_instruction,
            infer_auto_prosody,
        )
        from yuuka.studio import INTONATION_LABELS, PACE_LABELS

        self.assertEqual([value for _, value in PACE_LABELS], list(PACE_OPTIONS))
        self.assertEqual([value for _, value in INTONATION_LABELS], list(INTONATION_OPTIONS))

        self.assertEqual(infer_auto_prosody('まず、四分の一と二分の一の分母をそろえましょう。', 'ja')['style'], 'calm_explanatory')
        self.assertEqual(infer_auto_prosody('Pertama, samakan penyebut satu per empat dan satu per dua.', 'id')['style'], 'calm_explanatory')
        self.assertEqual(infer_auto_prosody('三角形の面積はいくつですか？', 'ja')['style'], 'curious')
        self.assertEqual(infer_auto_prosody('Berapa luas segitiganya?', 'id')['style'], 'curious')
        self.assertEqual(
            infer_auto_prosody('Sensei! Sudah berapa kali saya bilang, cek dulu! Ah, sudahlah... sini saya bantu.', 'id')['style'],
            'tsundere',
        )
        self.assertEqual(infer_auto_prosody('Sensei! Jangan asal hitung!', 'id')['style'], 'strict_scolding')
        self.assertEqual(infer_auto_prosody('やった！正解できた！', 'ja')['style'], 'excited')
        self.assertEqual(infer_auto_prosody('ゆっくり休んでくださいね。', 'ja')['style'], 'gentle_warm')
        self.assertEqual(infer_auto_prosody('Halo semuanya.', 'id')['style'], 'neutral')

        combined = compose_style_instruction(
            'Mari hitung.', language='id', style='cheerful', pace='slow', intonation='expressive'
        )
        self.assertIn('Bright, cheerful', combined['style_instruction'])
        self.assertIn('slow, deliberate pace', combined['style_instruction'])
        self.assertIn('lively, expressive pitch variation', combined['style_instruction'])
        self.assertTrue(combined['model_input'].startswith('('))
        auto_composed = compose_style_instruction('Berapa hasilnya?', language='id', style='auto')
        self.assertEqual(auto_composed['style'], 'curious')
        self.assertEqual(auto_composed['intonation'], 'rising_question')
        with self.assertRaises(ValueError):
            compose_style_instruction('Halo', custom_instruction='soft (whisper)')

        registry = load_registry()
        for ref in registry['references']:
            self.assertTrue(ref.get('text', '').strip(), f"Missing transcript for {ref['id']}")

    def test_inference_session_generation_modes(self):
        import numpy as np
        from yuuka.runtime import VOXCPM2_SAMPLE_RATE

        calls = []

        class FakeTTS:
            sample_rate = VOXCPM2_SAMPLE_RATE

        class FakeModel:
            tts_model = FakeTTS()

            def generate(self, **kwargs):
                calls.append(kwargs)
                return np.zeros(480, dtype=np.float32)

        with tempfile.TemporaryDirectory() as temp:
            ref_path = Path(temp) / 'ref.wav'
            with wave.open(str(ref_path), 'wb') as wav:
                wav.setparams((1, 2, 16000, 0, 'NONE', 'not compressed'))
                wav.writeframes(b'\x00\x00' * 160)
            registry = {
                'foundation': {'path': temp, 'files': {}},
                'models': [{'id': 'foundation', 'family': 'Foundation', 'label': 'Foundation',
                            'update': None, 'weights': None, 'lora_config': None}],
                'references': [{'id': 'ref1', 'path': str(ref_path), 'sha256': sha256(ref_path),
                                'text': 'Halo Yuuka.'}],
            }
            session = InferenceSession(registry, Path(temp) / 'out')
            session.model = FakeModel()
            with patch.object(session, 'select', return_value={'adapter_enabled': False}):
                _, meta_ctrl = session.generate(
                    'Mari belajar.', 'id', 'foundation', 'ref1',
                    mode='controllable_cloning', style='cheerful', pace='fast',
                    intonation='expressive', normalize=True, max_len=1024,
                )
                self.assertEqual(meta_ctrl['mode'], 'controllable_cloning')
                self.assertIn('reference_wav_path', calls[-1])
                self.assertNotIn('prompt_wav_path', calls[-1])
                self.assertTrue(calls[-1]['normalize'])
                self.assertEqual(calls[-1]['max_len'], 1024)
                self.assertTrue(calls[-1]['text'].startswith('('))

                _, meta_ult = session.generate(
                    'Mari belajar.', 'id', 'foundation', 'ref1',
                    mode='ultimate_cloning', style='tsundere',
                )
                self.assertEqual(meta_ult['mode'], 'ultimate_cloning')
                self.assertEqual(calls[-1]['prompt_wav_path'], str(ref_path.resolve()))
                self.assertEqual(calls[-1]['prompt_text'], 'Halo Yuuka.')
                self.assertEqual(calls[-1]['text'], 'Mari belajar.')

                custom_ref = Path(temp) / 'custom.wav'
                custom_ref.write_bytes(ref_path.read_bytes())
                with self.assertRaises(ValueError):
                    session.generate(
                        'Halo.', 'id', 'foundation', 'ref1',
                        mode='ultimate_cloning', custom_reference_path=str(custom_ref), prompt_text='',
                    )

                _, meta_vd = session.generate(
                    'Halo.', 'id', 'foundation', None,
                    mode='voice_design', style='gentle_warm',
                )
                self.assertEqual(meta_vd['mode'], 'voice_design')
                self.assertNotIn('reference_wav_path', calls[-1])
                self.assertTrue(calls[-1]['text'].startswith('('))

                with self.assertRaises(ValueError):
                    session.generate(
                        'Halo.', 'id', 'foundation', None,
                        mode='voice_design', style='neutral', style_instruction='',
                    )

    def test_generic_report_handles_different_metrics(self):
        from yuuka.reporting import plot_loss_curves
        with tempfile.TemporaryDirectory() as temp:
            run = Path(temp)/'run'; run.mkdir()
            rows = [{'step':0,'split':'train','metrics':{'loss/diff':.8,'loss/stop':.1,'lr':.001}},
                    {'step':1,'split':'val','metrics':{'loss/diff':.9,'loss/stop':.2,'loss/total':1.1}}]
            (run/'metrics.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in rows))
            result = plot_loss_curves(run, Path(temp)/'report')
            self.assertTrue(result.is_file())
            self.assertTrue(result.with_suffix('.pdf').is_file())


if __name__ == '__main__':
    unittest.main()
