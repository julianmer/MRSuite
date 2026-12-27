#!/bin/sh
####################################################################################################
#                                     Install MRSuite.command                                      #
####################################################################################################
#                                                                                                  #
# Authors: J. P. Merkofer (j.p.merkofer@tue.nl)                                                    #
#                                                                                                  #
# Created: 2026-12-18                                                                              #
#                                                                                                  #
# Purpose: MRSuite on a Mac by a double-click: an environment of its own under ~/.mrsuite with     #
#          Python, FSL-MRS, Octave and R (environment.yml), MRSuite from this folder in it, and    #
#          the GUI as an app in Applications. Nothing else on the Mac is touched, and no           #
#          password is asked. Run again, it installs anew.                                         #
#                                                                                                  #
####################################################################################################
set -eu
trap '[ $? -eq 0 ] || echo "
The installation stopped; the lines above say where. Open this file again to retry."' EXIT

cd "$(dirname "$0")"
HOME_MRSUITE="${MRSUITE_HOME:-$HOME/.mrsuite}"
MAMBA="$HOME_MRSUITE/bin/micromamba"
ENVIRONMENT="$HOME_MRSUITE/env"
run() { "$MAMBA" run --root-prefix "$HOME_MRSUITE/micromamba" --prefix "$ENVIRONMENT" "$@"; }

# Octave builds Osprey's solver and R builds spant: both need Apple's compilers' headers
if ! xcode-select -p > /dev/null 2>&1; then
    echo "MRSuite needs Apple's Command Line Tools. macOS asks to install them now:"
    echo "choose Install, and open this file again once that is done."
    xcode-select --install
    exit 1
fi

echo "1/5  micromamba, which fetches the environment"
case "$(uname -m)" in arm64) PLATFORM=osx-arm64 ;; *) PLATFORM=osx-64 ;; esac
mkdir -p "$HOME_MRSUITE/bin"
curl -fL --progress-bar -o "$MAMBA" \
    "https://github.com/mamba-org/micromamba-releases/releases/latest/download/micromamba-$PLATFORM"
chmod +x "$MAMBA"

echo "2/5  Python, FSL-MRS, Octave and R, into $ENVIRONMENT"
WITHOUT_FSL=""
if ! "$MAMBA" create --yes --root-prefix "$HOME_MRSUITE/micromamba" --prefix "$ENVIRONMENT" \
        --file environment.yml; then
    # FSL's own server, down for days at a time, would take everything else with it
    echo "Trying again without FSL-MRS, in case FSL's server is what cannot be reached"
    WITHOUT_FSL="$HOME_MRSUITE/environment-without-fsl.yml"
    grep -v fslconda environment.yml > "$WITHOUT_FSL"
    "$MAMBA" create --yes --root-prefix "$HOME_MRSUITE/micromamba" --prefix "$ENVIRONMENT" \
        --file "$WITHOUT_FSL"
fi

echo "3/5  spant, built by R (a few minutes)"       # the version mrsuite/r/dockerfile pins
# conda's R links Fortran from the folder of the gfortran it was built with, which a newer
# gfortran names otherwise: the folder this environment has, in its place
GFORTRAN="$(basename "$(ls -d "$ENVIRONMENT"/lib/gcc/*/*)")"
run R CMD config FLIBS | sed "s|\\(/lib/gcc/[^/]*\\)/[^ ]*|\\1/$GFORTRAN|; s|^|FLIBS = |" \
    > "$HOME_MRSUITE/Makevars"
R_MAKEVARS_USER="$HOME_MRSUITE/Makevars" run Rscript -e "
    remotes::install_version('spant', version = '4.4.0', upgrade = 'never',
                             repos = 'https://cloud.r-project.org')
    stopifnot(packageVersion('spant') == '4.4.0')"     # R warns where a build fails; this stops

echo "4/5  MRSuite and its Python toolboxes"
run pip install . git+https://github.com/JohnLaMaster/MRSValidate.git
if [ "$PLATFORM" = osx-arm64 ]; then     # its PyPI release has no wheel for Apple Silicon
    run pip install git+https://github.com/hawkMRS/pyAMARES
fi

echo "5/5  the app"
run mrsuite-gui --install
run mrsuite-gui --check

echo "
MRSuite is installed: open it from Applications, as any app."
if [ -n "$WITHOUT_FSL" ]; then
    echo "FSL-MRS is not: FSL's server could not be reached. Open this file again once it can
be, to install MRSuite anew with it."
fi
if ! command -v docker >/dev/null; then    # macOS's Octave builds each lack something
    echo "For the MATLAB toolboxes, install Docker Desktop (https://www.docker.com/products/docker-desktop/):
MRSuite then runs them in it; Gannet's report with a T1 needs it."
fi
