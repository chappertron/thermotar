### performance testing
import warnings

import pytest

import thermotar as th
from thermotar.thermo import Thermo


def _write_log_with_warnings(path, warning_lines):
    content = (
        "LAMMPS (3 Mar 2020)\n"
        f"{warning_lines[0]}\n"
        "Per MPI rank memory allocation (min/avg/max) = 1 / 1 / 1 Mbytes\n"
        "Step Temp Press\n"
        "0 300.0 1.0\n"
        f"{warning_lines[1]}\n"
        "10 301.0 1.1\n"
        "Loop time of 0.1 on 1 procs for 10 steps with 10 atoms\n"
        "Per MPI rank memory allocation (min/avg/max) = 1 / 1 / 1 Mbytes\n"
        "Step Temp Press\n"
        "10 301.0 1.1\n"
        "20 302.0 1.2\n"
        "Loop time of 0.1 on 1 procs for 10 steps with 10 atoms\n"
    )
    path.write_text(content, encoding="utf-8")
    return path


def test_index():
    thermo = th.create_thermos("./tests/test_files/log.lammps")

    assert (thermo["Temp"] == thermo.data["Temp"]).all()
    assert thermo.warnings == []


def test_collect_warnings_in_log(tmp_path):
    log_warnings = [
        "WARNING: Resetting reneighboring criteria during minimization (src/min.cpp:173)",
        "WARNING: Bond/angle/dihedral extent > half of periodic box length (src/domain.cpp:912)",
    ]
    log_file = _write_log_with_warnings(tmp_path / "warn.log", log_warnings)

    with pytest.warns(UserWarning) as record:
        raw_thermos, collected = Thermo._parse_thermo(log_file, return_warnings=True)
    assert len(raw_thermos) == 2
    assert collected == log_warnings
    assert len(record) == 1
    msg = str(record[0].message)
    for w in log_warnings:
        assert w in msg

    # Default return value remains a list of strings for backwards compatibility.
    with pytest.warns(UserWarning):
        assert Thermo._parse_thermo(log_file) == raw_thermos

    # last=True
    with pytest.warns(UserWarning) as record:
        thermo_last = Thermo.create_thermos(log_file, last=True, get_properties=False)
    assert thermo_last.warnings == log_warnings
    assert all(w in str(record[0].message) for w in log_warnings)

    # join=False, last=False
    with pytest.warns(UserWarning):
        thermo_list = Thermo.create_thermos(
            log_file, join=False, last=False, get_properties=False
        )
    assert len(thermo_list) == 2
    assert len(thermo_list[0].data) == 2
    assert all(t.warnings == log_warnings for t in thermo_list)

    # join=True, last=False
    with pytest.warns(UserWarning):
        thermo_joined = Thermo.create_thermos(
            log_file, join=True, last=False, get_properties=False
        )
    assert thermo_joined.warnings == log_warnings


def test_no_warnings_emitted_when_log_is_clean():
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter("always")
        thermo = th.create_thermos("./tests/test_files/log.lammps")
    assert thermo.warnings == []
    assert [w for w in record if issubclass(w.category, UserWarning)] == []
