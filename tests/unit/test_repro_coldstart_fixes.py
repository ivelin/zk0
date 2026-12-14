"""Regression tests for Option 1 cold-start packaging and import fixes."""

from __future__ import annotations

import importlib
import sys
from pathlib import Path
from unittest.mock import MagicMock, patch

try:
    import tomllib
except ImportError:  # Python < 3.11
    import tomli as tomllib


REPO_ROOT = Path(__file__).resolve().parents[2]


def test_push_to_hf_imports_from_model_utils(tmp_path):
    """push_to_hf should import push_model_to_hub_enhanced from src.server.model_utils."""
    with patch("dotenv.load_dotenv"):
        from src.push_to_hf import push_to_hf

        ckpt = tmp_path / "checkpoint_round_1"
        ckpt.mkdir()
        for name in ("model.safetensors", "config.json", "README.md"):
            (ckpt / name).write_text("stub", encoding="utf-8")

        with patch("src.server.model_utils.push_model_to_hub_enhanced") as mock_push:
            push_to_hf(str(ckpt), repo_id="test/repo")
            mock_push.assert_called_once_with(ckpt, "test/repo")


def test_create_model_template_uses_src_common_utils():
    """create_model_template should import load_lerobot_dataset from src.common.utils."""
    from src.server.server_utils import create_model_template

    mock_dataset = MagicMock()
    mock_dataset.meta = MagicMock()
    mock_cfg = MagicMock()
    mock_cfg.server = [MagicMock(name="test/eval_ds")]
    mock_cfg.server[0].name = "test/eval_ds"
    sentinel_model = MagicMock()

    with patch("src.common.utils.load_lerobot_dataset", return_value=mock_dataset) as mock_load, \
            patch("src.configs.DatasetConfig.load", return_value=mock_cfg), \
            patch("src.training.model_utils.get_model", return_value=sentinel_model) as mock_get_model:
        result = create_model_template()

    mock_load.assert_called_once_with("test/eval_ds")
    mock_get_model.assert_called_once_with(dataset_meta=mock_dataset.meta)
    assert result is sentinel_model


def test_pyproject_push_to_hf_script_entry_point_resolves():
    """pyproject.toml zk0-push-to-hf console script target must import cleanly."""
    if str(REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(REPO_ROOT))
    data = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    target = data["project"]["scripts"]["zk0-push-to-hf"]
    mod_name, attr_name = target.split(":", 1)
    mod = importlib.import_module(mod_name)
    assert callable(getattr(mod, attr_name))
