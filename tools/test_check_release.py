"""Regression tests for release credential scanning."""
from contextlib import redirect_stdout
from io import StringIO
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import check_release


SECRET = 'sk-' + 'A' * 32


class ReleaseCredentialScanTests(unittest.TestCase):
    def run_check(self, files, symlinks=None):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for relative_path, content in files.items():
                path = root / relative_path
                path.parent.mkdir(parents=True, exist_ok=True)
                if isinstance(content, bytes):
                    path.write_bytes(content)
                else:
                    path.write_text(content, encoding='utf-8')
            for relative_path, target in (symlinks or {}).items():
                path = root / relative_path
                path.parent.mkdir(parents=True, exist_ok=True)
                path.symlink_to(target, target_is_directory=(root / target).is_dir())
            output = StringIO()
            with patch.object(check_release, 'ROOT', root), \
                    patch.object(check_release, 'check'), \
                    redirect_stdout(output):
                try:
                    check_release.main()
                except SystemExit as error:
                    self.assertEqual(error.code, 1)
            return json.loads(output.getvalue())['errors']

    def test_scans_release_inputs_outside_code(self):
        paths = (
            'docs/guide.md',
            'README.md',
            'README_EN.md',
            'tools/helper.py',
            '.github/workflows/pages.yml',
            'deployment/autodl/README.md',
            'site.json',
        )
        errors = self.run_check({path: SECRET for path in paths})
        self.assertCountEqual(
            errors,
            [f'Possible credential: {path}' for path in paths],
        )

    def test_ignores_generated_files_and_private_directories(self):
        paths = (
            '_site/leak.md',
            '.git/leak.md',
            '__pycache__/leak.py',
            'code/__pycache__/leak.py',
            '.pytest_cache/leak.md',
            'code/.pytest_cache/leak.md',
            '.ruff_cache/leak.md',
            '.mypy_cache/leak.json',
            '.cache/leak.txt',
            '.venv/leak.py',
            'node_modules/leak.js',
            '.runtime/leak.json',
            'checkpoints/leak.txt',
            'runs/leak.txt',
        )
        self.assertEqual(self.run_check({path: SECRET for path in paths}), [])

    def test_ignores_git_metadata_file(self):
        self.assertEqual(self.run_check({'.git': SECRET}), [])

    def test_ignores_binary_suffixes(self):
        files = {
            'code/image.png': SECRET.encode(),
            'docs/photo.jpg': SECRET.encode(),
            'docs/manual.pdf': SECRET.encode(),
            'docs/binary.png': b'\xff\xfe\x00' + SECRET.encode(),
        }
        self.assertEqual(self.run_check(files), [])

    def test_reports_undecodable_non_binary_files(self):
        self.assertEqual(
            self.run_check({'docs/undecodable.txt': b'\x80\x81' + SECRET.encode()}),
            ['Failed to scan: docs/undecodable.txt: not valid UTF-8 or UTF-16 text'],
        )

    def test_scans_utf8_bom_and_utf16_documents(self):
        files = {
            'docs/utf8-bom.md': b'\xef\xbb\xbf' + SECRET.encode(),
            'docs/utf16.md': SECRET.encode('utf-16'),
            'docs/config': SECRET.encode('utf-16'),
        }
        errors = self.run_check(files)
        self.assertCountEqual(errors, [
            f'Possible credential: {path}' for path in files
        ])

    def test_fails_closed_on_utf16le_without_bom(self):
        self.assertEqual(
            self.run_check({'docs/utf16le-no-bom.md': SECRET.encode('utf-16le')}),
            ['Failed to scan: docs/utf16le-no-bom.md: contains NUL bytes'],
        )

    def test_rejects_utf32_bom_before_utf16_detection(self):
        data = b'\xff\xfe\x00\x00' + SECRET.encode('utf-32le')
        self.assertEqual(
            self.run_check({'docs/utf32le.md': data}),
            ['Failed to scan: docs/utf32le.md: UTF-32 encoding is not supported'],
        )

    def test_skips_local_env_but_scans_examples(self):
        errors = self.run_check({
            '.env': SECRET,
            'docs/.env': SECRET,
            'code/.env': SECRET,
            '.env.example': SECRET,
            'docs/.env.example': SECRET,
            'code/.env.example': SECRET,
        })
        self.assertCountEqual(errors, [
            'Possible credential: .env.example',
            'Possible credential: docs/.env.example',
            'Possible credential: code/.env.example',
        ])

    def test_scans_svg_as_text(self):
        self.assertEqual(
            self.run_check({'docs/diagram.svg': f'<text>{SECRET}</text>'}),
            ['Possible credential: docs/diagram.svg'],
        )

    def test_fails_closed_on_file_and_directory_symlinks(self):
        errors = self.run_check(
            {'README.md': SECRET, 'docs/guide.md': SECRET},
            symlinks={
                'docs/readme-link.md': '../README.md',
                'linked-docs': 'docs',
            },
        )
        self.assertCountEqual(errors, [
            'Possible credential: README.md',
            'Possible credential: docs/guide.md',
            'Failed to scan: docs/readme-link.md: symbolic link',
            'Failed to scan: linked-docs: symbolic link',
        ])

    def test_prunes_excluded_directories_before_descending(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for relative_path in ('_site/leak.md', 'node_modules/leak.js'):
                path = root / relative_path
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(SECRET, encoding='utf-8')
            real_scandir = os.scandir

            def guarded_scandir(path):
                if Path(path).name in {'_site', 'node_modules'}:
                    self.fail(f'Traversed excluded directory: {path}')
                return real_scandir(path)

            with patch.object(check_release, 'ROOT', root), \
                    patch('os.scandir', guarded_scandir):
                self.assertEqual(check_release.scan_credentials(), [])

    def test_enforces_scan_size_limit(self):
        limit = 5 * 1024 * 1024
        at_limit = SECRET + 'x' * (limit - len(SECRET))
        self.assertEqual(
            self.run_check({'docs/at-limit.md': at_limit}),
            ['Possible credential: docs/at-limit.md'],
        )
        self.assertEqual(
            self.run_check({'docs/too-large.md': at_limit + 'x'}),
            [f'Failed to scan: docs/too-large.md: exceeds {limit}-byte limit'],
        )

    def test_reports_read_errors_with_path(self):
        with patch.object(Path, 'read_bytes', side_effect=OSError('permission denied')):
            errors = self.run_check({'docs/unreadable.md': 'safe'})
        self.assertEqual(
            errors,
            ['Failed to scan: docs/unreadable.md: permission denied'],
        )

    def test_preserves_existing_credential_rule_and_false_positive_controls(self):
        private_key = '-----BEGIN ' + 'OPENSSH PRIVATE KEY-----\nfixture\n'
        errors = self.run_check({
            'code/private.pem': private_key,
            'docs/short.md': 'sk-short',
            'docs/embedded.md': 'x' + SECRET,
        })
        self.assertEqual(errors, ['Possible credential: code/private.pem'])


if __name__ == '__main__':
    unittest.main()
