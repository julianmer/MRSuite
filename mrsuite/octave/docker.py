####################################################################################################
#                                            docker.py                                             #
####################################################################################################
#                                                                                                  #
# Authors: J. P. Merkofer (j.p.merkofer@tue.nl)                                                    #
#                                                                                                  #
# Created: 2026-08-08                                                                              #
#                                                                                                  #
# Purpose: Octave in a container, for machines without one installed. The container is a           #
#          drop-in for the local interpreter rather than a separate execution model: the           #
#          host tree is bind-mounted at its own paths, so oct2py's live session, the .mat          #
#          files it exchanges and every toolbox path work exactly as they do locally.              #
#                                                                                                  #
####################################################################################################


#*************#
#   imports   #
#*************#
import hashlib
import importlib.util
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import List, Optional

from mrsuite import externals

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]

IMAGE = "mrsuite-octave"
CONTAINER = os.environ.get("MRSUITE_OCTAVE_CONTAINER", "mrsuite-octave")
DOCKERFILE = HERE / "dockerfile"      # it sits with the shims it serves
LABEL = "mrsuite.dockerfile"           # what an image was built from, see build

# oct2py exchanges data as .mat files whose absolute paths it embeds in the commands it
# sends, so the container has to see them at those same paths: the scratch is the repo's,
# or an installed MRSuite's own folder, both mounted.
TEMP_DIR = externals.local(".octave-tmp")


#*************#
#   command   #
#*************#
def _docker(*args: str, check: bool = True, timeout: int = 600) -> subprocess.CompletedProcess:
    proc = subprocess.run(["docker", *args], capture_output=True, text=True, timeout=timeout)
    if check and proc.returncode != 0:
        raise RuntimeError(f"docker {' '.join(args)} failed:\n{proc.stderr[-2000:]}")
    return proc


#***************#
#   available   #
#***************#
def available() -> bool:
    """Whether a Docker daemon is reachable."""
    if shutil.which("docker") is None:
        return False
    return _docker("info", check=False, timeout=30).returncode == 0


#**********#
#   wake   #
#**********#
def wake() -> bool:
    """Whether a Docker daemon is reachable, once Docker Desktop, where it is installed but
    closed, has been started: by its own ``docker desktop start``, which waits until it runs.
    Another Docker (OrbStack, a bare engine) has no such command and is left as found.

    Raises:
        RuntimeError: On Windows, whose paths a container cannot mount at the same place.
    """
    if os.name == "nt":
        raise RuntimeError("MRSuite's Docker runtime runs on macOS and Linux: on Windows, "
                           "install Octave and R, as Install MRSuite.bat does")
    if available():
        return True
    if shutil.which("docker") is None:
        return False
    try:
        with externals.saying("Starting Docker Desktop…"):
            _docker("desktop", "start", check=False, timeout=180)
    except subprocess.TimeoutExpired:
        return False
    return available()


#***********#
#   image   #
#***********#
def build(force: bool = False, image: str = IMAGE, dockerfile: Path = DOCKERFILE,
          base: Optional[str] = None) -> str:
    """Build an image unless the one present was built from this dockerfile: Octave's,
    unless told otherwise.

    Each build is labelled with a hash of its dockerfile and of the image it builds on, so
    a changed dockerfile or a rebuilt base rebuilds it. The label is compared rather than
    rebuilding through Docker's cache every time: a cached build still makes a new image
    id, and a new id replaces the container, killing the sessions in it.

    Args:
        force: Rebuild even when the image is current.
        image: The tag to build.
        dockerfile: Its dockerfile; the folder it sits in is the build context.
        base: The local image the dockerfile builds on, if any.

    Returns:
        The image tag.
    """
    made = Path(dockerfile).read_bytes() + (image_id(base).encode() if base else b"")
    stamp = hashlib.sha256(made).hexdigest()
    have = _docker("image", "inspect", "-f", f'{{{{index .Config.Labels "{LABEL}"}}}}', image,
                   check=False, timeout=60)
    if have.returncode == 0 and have.stdout.strip() == stamp and not force:
        return image

    # named explicitly: docker build looks for a capitalised Dockerfile by default
    _docker("build", "--label", f"{LABEL}={stamp}", "-t", image, "-f", str(dockerfile),
            str(Path(dockerfile).parent), timeout=3600)
    return image


#***********#
#   state   #
#***********#
def _state() -> Optional[str]:
    """The container's state, or None if it does not exist."""
    proc = _docker("inspect", "-f", "{{.State.Status}}", CONTAINER, check=False, timeout=60)
    return proc.stdout.strip() if proc.returncode == 0 else None


#************#
#   mounts   #
#************#
def mounts() -> List[str]:
    """Host paths a container must see, each at its own absolute path.

    The repo covers the toolboxes, the shims, the data and oct2py's scratch. oct2py also
    adds its own package directory to the Octave path, so that has to be visible too, and
    an installed MRSuite keeps the toolboxes, data, scratch and MEX in its own folder
    (see externals.local). The home folder holds the user's own data, wherever in it.
    Code is mounted read-only: an installed package is never written.
    oct2py is located, not imported: its import starts a session, which fails loudly
    before OCTAVE_EXECUTABLE points into the container.
    """
    code = [Path(importlib.util.find_spec("oct2py").origin).resolve().parent]
    if externals.checkout():
        mine = [REPO]
    else:
        externals.home().mkdir(parents=True, exist_ok=True)   # else Docker makes it, as root
        code.append(HERE.parent)                               # the shims and drivers
        mine = [externals.home(), TEMP_DIR.parent]             # the scratch as imported
    if Path.home().is_dir() and Path.home().parent != Path.home():  # a service account's
        mine.append(Path.home())                       # /, which Docker refuses, or none at all
    volumes = [f"{p}:{p}" for p in dict.fromkeys(map(str, mine))]
    volumes += [f"{p}:{p}:ro" for p in dict.fromkeys(map(str, code))]
    return [arg for volume in volumes for arg in ("-v", volume)]


#*************#
#   visible   #
#*************#
def visible(path: str) -> bool:
    """Whether a container sees a host path, absolute, through mounts()."""
    return any(Path(path).is_relative_to(volume.split(":")[0]) for volume in mounts()[1::2])


#****************#
#   is current   #
#****************#
def _is_current() -> bool:
    """Whether the existing container runs the current image and sees every path this
    environment needs."""
    proc = _docker("inspect", "-f", "{{.Image}} {{json .Mounts}}", CONTAINER, check=False,
                   timeout=60)
    if proc.returncode != 0:
        return False
    # as JSON: a path may hold a space
    image, _, listed = proc.stdout.partition(" ")
    have = {f"{m['Source']}:{m['Destination']}" + ("" if m["RW"] else ":ro")
            for m in json.loads(listed)}
    return image == image_id() and set(mounts()[1::2]) <= have


#**************#
#   image id   #
#**************#
def image_id(image: str = IMAGE) -> str:
    """An image's id, Octave's unless told otherwise, or '' when it has not been built."""
    proc = _docker("image", "inspect", "-f", "{{.Id}}", image, check=False, timeout=60)
    return proc.stdout.strip()


#***********#
#   start   #
#***********#
def start() -> str:
    """Start the Octave container, building the image first if needed.

    Idempotent: an already-running container is left alone. Returns the container name.
    """
    build()           # first: a changed dockerfile makes a new image, which the container lacks
    state = _state()
    if state is not None and not _is_current():
        # made from another environment, whose oct2py is elsewhere, or from an image
        # since rebuilt: either way it is not the runtime this session asks for
        stop(remove=True)
        state = None
    if state == "running":
        return CONTAINER
    if state is not None:
        _docker("start", CONTAINER, timeout=120)
        return CONTAINER

    TEMP_DIR.mkdir(parents=True, exist_ok=True)
    # run as the host user, so the .mat files octave writes stay readable outside the
    # container; a bare uid has no passwd entry, hence the explicit HOME
    _docker("run", "-d", "--name", CONTAINER,
            "--user", f"{os.getuid()}:{os.getgid()}", "-e", "HOME=/tmp",
            *mounts(), "-w", str(REPO if externals.checkout() else TEMP_DIR), IMAGE,
            timeout=300)
    return CONTAINER


#**********#
#   stop   #
#**********#
def stop(remove: bool = False) -> None:
    """Stop the container, optionally removing it."""
    if _state() is None:
        return
    _docker("stop", CONTAINER, timeout=120)
    if remove:
        _docker("rm", CONTAINER, timeout=120)


#****************#
#   executable   #
#****************#
def executable() -> str:
    """Write the launcher oct2py should start instead of a local octave-cli.

    oct2py will not take a command with arguments: it resolves OCTAVE_EXECUTABLE with
    shutil.which() and rejects a name without "octave" in it, so the docker invocation
    has to be behind a path. Generated rather than shipped, since it is a build artefact
    of the chosen container, not source; one for each container, so a session asked of
    one never starts in another. It hands over to launch.py, which passes a Ctrl-C on.
    """
    TEMP_DIR.mkdir(parents=True, exist_ok=True)
    path = TEMP_DIR / f"octave-docker-{CONTAINER}"
    launch = HERE / "launch.py"
    path.write_text(f'#!/bin/sh\nexec "{sys.executable}" "{launch}" "{CONTAINER}" "$@"\n')
    path.chmod(0o755)
    return str(path)
