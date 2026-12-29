import json
from pathlib import Path
import tempfile
import unittest
import zipfile

from scripts import scale_transport as transport


class Transport(unittest.TestCase):
    def test_path_scope(self):
        for name in ('../../passwd','runs/scale-2026-12-29/../../.env','runs/somewhere/other.json',
                     '/tmp/other.zip','runs/factor-2026-12-29/.env','runs/factor-2026-12-29//bad.log'):
            with self.assertRaises(ValueError):
                transport.safe(name)
        self.assertTrue(transport.safe('runs/factor-2026-12-29/logs/main.log'))

    def test_corrupt_transfer_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/'bad.zip'
            with zipfile.ZipFile(p,'w') as z:
                z.writestr('transfer.json',json.dumps({}))
                z.writestr('unknown.txt','test')
            with self.assertRaisesRegex(ValueError,'digest'):
                transport.receive(p,'0'*64)
            with self.assertRaisesRegex(ValueError,'Member set'):
                transport.receive(p,transport.archive.sha(p))
