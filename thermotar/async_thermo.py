import aiofiles
from .thermo import Thermo
import warnings
from typing import List, Tuple, Union
from io import StringIO
import pandas as pd


async def async_parse_thermo(
    logfile,
    return_warnings: bool = False,
) -> Union[List[str], Tuple[List[str], List[str]]]:
    """
    Asynchronously parses the given LAMMPS log file and outputs a list of strings
    that contain each thermo time series.

    If ``return_warnings`` is True, returns ``(thermo_datas, log_warnings)``.
    """
    thermo_datas = []
    log_warnings: List[str] = []
    async with aiofiles.open(logfile, "r") as stream:
        current_thermo = ""
        thermo_start = False

        # Parse file to find thermo data, returns as list of strings
        async for line in stream:
            if line.startswith(
                r"Per MPI rank"
            ):  #### todo use regular expression instead???
                current_thermo = ""
                thermo_start = True
            elif (
                line.startswith(r"Loop time of")
                or line.startswith(r"ERROR")
                or line.startswith("colvars: Saving collective")
            ):  ### this used to create a bug when the thing errors out
                thermo_datas.append(current_thermo)
                thermo_start = False
            elif line.startswith("WARNING"):
                # If the line is a warning, collect it and skip to the next line
                log_warnings.append(line.strip())
                continue
            elif thermo_start:
                current_thermo += line

        if thermo_start:
            # if the thermo series is incomplete appends it anyway
            thermo_datas.append(current_thermo)

        if log_warnings:
            joined_warnings = "\n".join(log_warnings)
            warnings.warn(
                f"{len(log_warnings)} warning(s) found when reading {logfile}:\n"
                f"{joined_warnings}"
            )

    # if len(thermo_datas) ==0:
    #     try:
    #         #load as file

    if return_warnings:
        return thermo_datas, log_warnings
    return thermo_datas


async def async_create_thermos(
    logfile, join=True, get_properties=False, last=True
) -> Union[List[Thermo], Thermo]:
    """
    Asynchronously parses the given LAMMPS log file and outputs a list of
    thermo objects.
    Uses aiofiles to read the file asynchronously.
    """
    strings_ios, log_warnings = await async_parse_thermo(
        logfile, return_warnings=True
    )
    if get_properties:
        raise NotImplementedError("Properties not implemented yet for async version")
    properties = None

    if last:
        return Thermo(
            pd.read_csv(StringIO(strings_ios[-1]), sep=r"\s+"),
            properties=properties,
            warnings=log_warnings,
        )
    if not join:
        return [
            Thermo(
                pd.read_csv(StringIO(csv), sep=r"\s+"),
                properties=properties,
                warnings=log_warnings,
            )
            for csv in strings_ios
        ]

    else:
        joined_df = pd.concat(
            [pd.read_csv(StringIO(csv), sep=r"\s+") for csv in strings_ios]
        ).reset_index()

        return Thermo(joined_df, properties=properties, warnings=log_warnings)
