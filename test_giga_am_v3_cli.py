import contextlib
import io
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import giga_am_v3_cli as cli


class CliTests(unittest.TestCase):
    def setUp(self):
        scratch = Path(__file__).parent / '.tmp'
        scratch.mkdir(exist_ok=True)
        self.temp = tempfile.TemporaryDirectory(dir=scratch)
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.source = self.root / 'Запись с пробелами.mp4'
        self.source.write_bytes(b'original media')
        self.output = self.source.with_suffix('.txt')
        self.stdout = io.StringIO()
        self.stderr = io.StringIO()
        stack = contextlib.ExitStack()
        self.addCleanup(stack.close)
        stack.enter_context(patch.object(cli, 'ROOT', self.root))
        stack.enter_context(contextlib.redirect_stdout(self.stdout))
        stack.enter_context(contextlib.redirect_stderr(self.stderr))

    def test_writes_utf8_without_bom_or_timestamps_and_preserves_input(self):
        with patch.object(cli, 'transcribe', return_value='Теорема Шеннона. Ёмкость канала.'):
            self.assertEqual(cli.main([str(self.source)]), 0)
        self.assertEqual(self.output.read_bytes(), 'Теорема Шеннона. Ёмкость канала.\n'.encode('utf-8'))
        self.assertEqual(self.source.read_bytes(), b'original media')
        self.assertEqual(list((self.root / '.tmp').iterdir()), [])

    def test_existing_transcript_is_never_overwritten(self):
        self.output.write_text('Ручные исправления', encoding='utf-8')
        self.assertEqual(cli.main([str(self.source)]), 1)
        self.assertEqual(self.output.read_text(encoding='utf-8'), 'Ручные исправления')
        self.assertIn('существует', self.stderr.getvalue())

    def test_invalid_input_paths_report_an_error(self):
        for path in (Path('/').anchor, '~giga-am-v3-cli-no-such-user/media'):
            with self.subTest(path=path):
                self.assertEqual(cli.main([path]), 1)

    def test_partial_download_is_rejected(self):
        incomplete = self.root / 'recording.mp4.part'
        incomplete.write_bytes(b'partial')
        self.assertEqual(cli.main([str(incomplete)]), 1)
        self.assertFalse(incomplete.with_suffix('.txt').exists())

    def test_missing_and_empty_files_are_rejected(self):
        self.assertEqual(cli.main([str(self.root / 'missing.mp4')]), 1)
        self.source.write_bytes(b'')
        self.assertEqual(cli.main([str(self.source)]), 1)
        self.assertFalse(self.output.exists())

    def test_failure_leaves_no_transcript_and_cleans_work_directory(self):
        def fail(source, workdir):
            (workdir / 'audio.wav').write_bytes(b'temporary audio')
            raise RuntimeError('Ошибка декодирования')
        with patch.object(cli, 'transcribe', side_effect=fail):
            self.assertEqual(cli.main([str(self.source)]), 1)
        self.assertFalse(self.output.exists())
        self.assertEqual(list((self.root / '.tmp').iterdir()), [])
        self.assertIn('Ошибка декодирования', self.stderr.getvalue())

    def test_interrupt_leaves_no_transcript(self):
        with patch.object(cli, 'transcribe', side_effect=KeyboardInterrupt):
            self.assertEqual(cli.main([str(self.source)]), 130)
        self.assertFalse(self.output.exists())
        self.assertEqual(list((self.root / '.tmp').iterdir()), [])

    def test_transcript_created_during_recognition_is_not_overwritten(self):
        def recognize(source, workdir):
            self.output.write_text('Создан другим процессом', encoding='utf-8')
            return 'Новая расшифровка'
        with patch.object(cli, 'transcribe', side_effect=recognize):
            self.assertEqual(cli.main([str(self.source)]), 1)
        self.assertEqual(self.output.read_text(encoding='utf-8'), 'Создан другим процессом')

    def test_empty_recognition_is_an_error_not_an_empty_transcript(self):
        with patch.object(cli, 'transcribe', return_value='   '):
            self.assertEqual(cli.main([str(self.source)]), 1)
        self.assertFalse(self.output.exists())

    def test_broken_output_symlink_is_not_followed(self):
        try:
            self.output.symlink_to(self.root / 'missing.txt')
        except OSError:
            self.skipTest('Creating symlinks requires privileges on this OS')
        self.assertEqual(cli.main([str(self.source)]), 1)
        self.assertTrue(self.output.is_symlink())
        self.assertFalse((self.root / 'missing.txt').exists())


if __name__ == '__main__':
    unittest.main()
