####################################################################################################
#                                        test_installers.py                                        #
####################################################################################################
#                                                                                                  #
# Authors: J. M.                                                                                   #
#                                                                                                  #
# Created: 23/12/26                                                                                #
#                                                                                                  #
# Purpose: The Mac installer's own steps, run with stand-ins for what it downloads and builds:     #
#          the environment without FSL-MRS when FSL's server is down, and saying so.               #
#                                                                                                  #
####################################################################################################
import os
import shutil
import stat
import subprocess
from pathlib import Path

import pytest

INSTALLER = Path(__file__).resolve().parents[1] / "Install MRSuite.command"

# micromamba as the installer calls it: an environment fails while FSL's channel is in its
# file and FSL is down; everything run in the environment succeeds
MICROMAMBA = """#!/bin/sh
if [ "$1" = create ]; then
    while [ $# -gt 0 ]; do
        case "$1" in --prefix) prefix="$2" ;; --file) file="$2" ;; esac
        shift
    done
    if [ -n "$FSL_DOWN" ] && grep -q fslconda "$file"; then exit 1; fi
    mkdir -p "$prefix/lib/gcc/arch/13"
fi
"""
CURL = """#!/bin/sh
while [ $# -gt 0 ]; do [ "$1" = -o ] && target="$2"; shift; done
cp "$(dirname "$0")/micromamba" "$target"
"""


#*************#
#   install   #
#*************#
def _install(tmp_path, fsl_down):
    stand_ins = tmp_path / "bin"
    stand_ins.mkdir()
    for name, text in (("micromamba", MICROMAMBA), ("curl", CURL),
                       ("xcode-select", "#!/bin/sh\n")):
        (stand_ins / name).write_text(text)
        (stand_ins / name).chmod(stat.S_IRWXU)
    env = {**os.environ, "PATH": f"{stand_ins}{os.pathsep}{os.environ['PATH']}",
           "MRSUITE_HOME": str(tmp_path / "home"), "FSL_DOWN": "1" if fsl_down else ""}
    return subprocess.run(["sh", str(INSTALLER)], env=env, capture_output=True, text=True)


#*********************************************************#
#   fsl down still installs everything else and says so   #
#*********************************************************#
@pytest.mark.skipif(shutil.which("sh") is None, reason="no POSIX shell")
def test_fsl_down_still_installs_everything_else_and_says_so(tmp_path):
    """FSL's channel unreachable stopped the whole installation (CI run 51333893956)."""
    done = _install(tmp_path, fsl_down=True)

    assert done.returncode == 0, done.stdout + done.stderr
    assert "FSL-MRS is not" in done.stdout
    without = (tmp_path / "home" / "environment-without-fsl.yml").read_text()
    assert "fslconda" not in without and "octave" in without


#***************************************#
#   fsl up installs it without a word   #
#***************************************#
@pytest.mark.skipif(shutil.which("sh") is None, reason="no POSIX shell")
def test_fsl_up_installs_it_without_a_word(tmp_path):
    done = _install(tmp_path, fsl_down=False)

    assert done.returncode == 0, done.stdout + done.stderr
    assert "FSL-MRS is not" not in done.stdout
    assert not (tmp_path / "home" / "environment-without-fsl.yml").exists()
