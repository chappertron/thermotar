from pathlib import Path

import pandas as pd
import pytest

import thermotar as th


@pytest.mark.parametrize("extra_lines", ["\n", "\n \t\n"])
def test_trailing_blank_lines_preserve_all_chunks(tmp_path, extra_lines):
    source = Path(__file__).parent / "test_files" / "temp.oxytop"
    expected = th.create_multi_chunks(source).data

    profile = tmp_path / source.name
    profile.write_text(source.read_text(encoding="utf-8") + extra_lines, encoding="utf-8")

    pd.testing.assert_frame_equal(th.create_multi_chunks(profile).data, expected)
