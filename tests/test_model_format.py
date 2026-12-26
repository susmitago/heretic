# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2025-2026  Philipp Emanuel Weidmann <pew@worldwidemann.com> + contributors

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from heretic.utils import is_gguf_only_model


class ModelFormatTest(unittest.TestCase):
    def check_repository(self, *file_names: str) -> bool:
        with patch("huggingface_hub.HfApi.list_repo_files", return_value=file_names):
            return is_gguf_only_model("user/no-such-local-path")

    def test_repository(self):
        self.assertTrue(self.check_repository("README.md", "model-Q4_0.gguf"))
        self.assertTrue(self.check_repository("Q8_0/model-00001-of-00002.GGUF"))
        self.assertFalse(self.check_repository("config.json", "model.safetensors"))
        self.assertFalse(self.check_repository("model.gguf", "model.safetensors"))
        self.assertFalse(self.check_repository("model.gguf", "pytorch_model.bin"))
        self.assertFalse(self.check_repository("README.md"))

    def test_local_path(self):
        with tempfile.TemporaryDirectory() as directory:
            gguf_file = Path(directory) / "model.gguf"
            gguf_file.touch()
            self.assertTrue(is_gguf_only_model(str(gguf_file)))
            self.assertTrue(is_gguf_only_model(directory))

            (Path(directory) / "model.safetensors").touch()
            self.assertFalse(is_gguf_only_model(directory))

    def test_files_cannot_be_listed(self):
        with patch("huggingface_hub.HfApi.list_repo_files", side_effect=OSError):
            self.assertFalse(is_gguf_only_model("user/no-such-local-path"))


if __name__ == "__main__":
    unittest.main()
