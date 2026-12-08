from pathlib import Path
from mini_git import data


def test_init_creates_ugit_directory(tmp_path: Path, monkeypatch):
    # 将当前工作目录临时切换到 pytest 提供的沙盒路径
    monkeypatch.chdir(tmp_path)

    data.init()

    assert (tmp_path / ".ugit").is_dir()