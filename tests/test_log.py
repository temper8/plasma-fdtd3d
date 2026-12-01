"""Тесты настройки логирования."""

import logging
import os
import tempfile
import unittest

from plasma_fdtd3d import log as log_mod


class TestSetupLogging(unittest.TestCase):
    def tearDown(self):
        root = logging.getLogger()
        for handler in list(root.handlers):
            root.removeHandler(handler)
            handler.close()

    def test_invalid_level_raises(self):
        with self.assertRaises(ValueError):
            log_mod.setup_logging(level="NOPE")

    def test_level_applied(self):
        log_mod.setup_logging(level="WARNING")
        self.assertEqual(logging.getLogger().level, logging.WARNING)

    def test_writes_file(self):
        tmp = tempfile.TemporaryDirectory()
        # очистка tempdir — после tearDown, где закрываются обработчики лога
        self.addCleanup(tmp.cleanup)
        path = os.path.join(tmp.name, "run.log")
        log_mod.setup_logging(level="INFO", log_file=path)
        logging.getLogger("test").info("привет")
        for handler in logging.getLogger().handlers:
            handler.flush()
        with open(path, encoding="utf-8") as f:
            self.assertIn("привет", f.read())


if __name__ == "__main__":
    unittest.main()
