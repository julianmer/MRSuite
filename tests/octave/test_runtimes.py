####################################################################################################
#                                        test_runtimes.py                                          #
####################################################################################################
#                                                                                                  #
# Authors: J. P. Merkofer (j.p.merkofer@tue.nl)                                                    #
#                                                                                                  #
# Created: 2026-08-08                                                                              #
#                                                                                                  #
# Purpose: Local Octave and the container must be interchangeable. Every case here runs on         #
#          each runtime that the machine has, and the last one runs the same call on both          #
#          and compares: a container that merely works is not enough if it disagrees.              #
#                                                                                                  #
####################################################################################################


#*************#
#   imports   #
#*************#
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from mrsuite import r
from mrsuite.bridges.fid_a import FIDABridge
from mrsuite.octave import (_platform_tag, docker, platform_tag, resolve_runtime, scratch,
                            session)
from mrsuite.octave.toolbox import Toolbox

HAVE_LOCAL = shutil.which("octave-cli") is not None
HAVE_DOCKER = docker.available()

RUNTIMES = ([("local", HAVE_LOCAL)] + [("docker", HAVE_DOCKER)])
runtimes = pytest.mark.parametrize(
    "runtime",
    [pytest.param(n, marks=pytest.mark.skipif(not ok, reason=f"{n} runtime unavailable"))
     for n, ok in RUNTIMES])


#*************#
#   fixture   #
#*************#
@pytest.fixture(scope="module")
def bridges():
    """One FID-A bridge per available runtime, kept alive across the module.

    Session-scoped by hand rather than per test: starting Octave, let alone a container,
    is far more expensive than any assertion here.
    """
    made = {}
    for name, ok in RUNTIMES:
        if ok:
            made[name] = FIDABridge(runtime=name)
    yield made
    for b in made.values():
        if b._octave is not None:
            b._octave.exit()


#*************#
#   resolve   #
#*************#
def test_resolve_rejects_an_unknown_runtime():
    with pytest.raises(ValueError, match="unknown runtime"):
        resolve_runtime("podman")


#**********#
#   auto   #
#**********#
@pytest.mark.parametrize("system, docker_up, expected", [("linux", True, "local"),
                                                         ("darwin", True, "docker"),
                                                         ("darwin", False, "local")])
def test_auto_prefers_local_but_docker_on_macos(monkeypatch, system, docker_up, expected):
    """On macOS each Octave build gets something of its own wrong; the container is one."""
    monkeypatch.setattr(sys, "platform", system)
    monkeypatch.setattr(shutil, "which", lambda name: f"/usr/bin/{name}")
    monkeypatch.setattr(docker, "wake", lambda: docker_up)

    assert resolve_runtime("auto") == expected


#**********#
#   wake   #
#**********#
@pytest.mark.parametrize("desktop, asked, awake", [
    ("running", ["info"], True),
    ("closed", ["info", "desktop start", "info"], True),
    ("none", ["info", "desktop start", "info"], False)])     # OrbStack, a bare engine
def test_a_closed_docker_desktop_is_started_and_another_docker_left_as_found(
        monkeypatch, desktop, asked, awake):
    calls = []

    def run(*args, **kwargs):
        calls.append(" ".join(args))
        up = desktop == "running" or (desktop == "closed" and "desktop start" in calls[:-1])
        ok = up if args[0] == "info" else desktop == "closed"
        return subprocess.CompletedProcess(args, 0 if ok else 1, "", "")

    monkeypatch.setattr(docker.shutil, "which", lambda name: f"/usr/bin/{name}")
    monkeypatch.setattr(docker, "_docker", run)
    assert docker.wake() is awake and calls == asked


#***********************#
#   docker on windows   #
#***********************#
def test_docker_is_refused_on_windows_with_what_to_do(monkeypatch):
    """A container mounts each path at the same place, which a Windows path cannot be."""
    monkeypatch.setattr(docker.shutil, "which", lambda name: f"/usr/bin/{name}")
    monkeypatch.setattr(docker, "_docker",
                        lambda *args, **kwargs: subprocess.CompletedProcess(args, 0, "", ""))
    monkeypatch.setattr(docker, "os", SimpleNamespace(name="nt"))    # pathlib reads os.name
    for resolve in (resolve_runtime, r.resolve_runtime):
        with pytest.raises(RuntimeError, match="macOS and Linux.*install Octave and R"):
            resolve("docker")


#******************************************#
#   an image is rebuilt when it is stale   #
#******************************************#
def test_an_image_is_rebuilt_when_its_dockerfile_or_its_base_changes(monkeypatch, tmp_path):
    """An image was built only when absent, so a changed dockerfile kept the old one."""
    labels, built, ids = {}, [], {"base": "sha256:1"}

    def run(*args, **kwargs):
        if args[0] == "build":
            built.append(args[args.index("-t") + 1])
            labels[built[-1]] = args[args.index("--label") + 1].partition("=")[2]
            return subprocess.CompletedProcess(args, 0, "", "")
        return subprocess.CompletedProcess(args, 0 if args[-1] in labels else 1,
                                           labels.get(args[-1], ""), "")

    monkeypatch.setattr(docker, "_docker", run)
    monkeypatch.setattr(docker, "image_id", lambda image=docker.IMAGE: ids[image])
    dockerfile = tmp_path / "dockerfile"
    dockerfile.write_text("FROM base\n")
    make = lambda: docker.build(image="layer", dockerfile=dockerfile, base="base")
    make(), make()                                    # built once, then current
    dockerfile.write_text("FROM base\nRUN true\n")
    make()
    ids["base"] = "sha256:2"
    make()
    assert built == ["layer"] * 3


#**********************************************#
#   a mount with a space keeps the container   #
#**********************************************#
@pytest.mark.skipif(not HAVE_DOCKER, reason="docker runtime unavailable")
def test_a_container_mounting_a_path_with_a_space_is_kept(monkeypatch, tmp_path):
    """The mounts were read split on spaces, so such a path never matched, and every session
    removed the container, killing the sessions in it."""
    folder = tmp_path / "with space"
    folder.mkdir()
    monkeypatch.setattr(docker, "CONTAINER", "mrsuite-octave-test-space")
    monkeypatch.setattr(docker, "mounts", lambda: ["-v", f"{folder}:{folder}"])
    docker.stop(remove=True)                          # left by an aborted run
    try:
        docker.start()
        assert docker._is_current()
    finally:
        docker.stop(remove=True)


#****************************************#
#   a figure is drawn in the container   #
#****************************************#
@pytest.mark.skipif(not HAVE_DOCKER, reason="docker runtime unavailable")
def test_a_figure_is_drawn_and_printed_in_the_container():
    """The image had no graphics toolkit, nor a font, so every figure failed: FID-A's
    op_rmbadaverages, Osprey's PDFs, the figures Gannet draws as it fits the water."""
    folder = scratch("mrsuite_figure_")
    oc = session(str(docker.HERE), runtime="docker")
    try:
        for ext in ("png", "pdf"):
            oc.eval(f"set(0, 'defaultfigurevisible', 'off'); f = figure; plot(1:3); "
                    f"title('a b'); print(f, '-d{ext}', '{folder}/f.{ext}'); close(f);")
        assert all(os.path.getsize(os.path.join(folder, f"f.{e}")) > 0 for e in ("png", "pdf"))
    finally:
        oc.exit()
        shutil.rmtree(folder)


#**********************************************#
#   a toolbox session prints a hidden figure   #
#**********************************************#
@pytest.mark.skipif(not HAVE_LOCAL, reason="octave-cli not on PATH")
def test_a_toolbox_session_prints_a_hidden_figure(tmp_path):
    """Homebrew's Octave on macOS gives each new figure fltk, whatever the default, and
    fltk prints no hidden figure: Gannet's segmentation report failed so."""
    session = Toolbox("fid-a", "FID-A", runtime="local").octave
    try:
        session.eval(f"f = figure; plot(1:3); print(f, '-dpdf', '{tmp_path / 'f.pdf'}'); close(f);")
    finally:
        session.exit()

    assert (tmp_path / "f.pdf").read_bytes()[:5] == b"%PDF-"


#***********************************#
#   a run leaves no figure behind   #
#***********************************#
@pytest.mark.skipif(not HAVE_LOCAL, reason="octave-cli not on PATH")
def test_a_run_leaves_no_figure_behind(tmp_path):
    """Under Homebrew's Octave on macOS, a second Gannet run with a T1 in one session hung
    printing, on the figures and gnuplots the first had left."""
    toolbox = Toolbox("fid-a", "FID-A", runtime="local")
    try:
        toolbox.run("figure; plot(1:3); figure('handlevisibility', 'off');", str(tmp_path))
        left = toolbox.octave.eval("numel(allchild(0))", nout=1)
    finally:
        toolbox.octave.exit()

    assert left == 0


#*****************************************#
#   each container has its own launcher   #
#*****************************************#
def test_each_container_has_its_own_launcher(monkeypatch):
    """One launcher served every container, so a session asked of one could start in
    another's."""
    made = {}
    for name in ("mrsuite-octave-a", "mrsuite-octave-b"):
        monkeypatch.setattr(docker, "CONTAINER", name)
        made[name] = docker.executable()
    try:
        assert len(set(made.values())) == 2
        assert all(f'"{name}"' in Path(path).read_text() for name, path in made.items())
    finally:
        for path in made.values():
            os.remove(path)


#***************************************#
#   a file in the home folder is seen   #
#***************************************#
@pytest.mark.skipif(not HAVE_DOCKER, reason="docker runtime unavailable")
def test_a_file_in_the_home_folder_is_seen_in_the_container():
    """The container saw MRSuite's folders alone, so data kept anywhere else in the home
    folder was not there."""
    folder = Path(tempfile.mkdtemp(prefix=".mrsuite-test-", dir=Path.home()))
    try:
        (folder / "data.txt").write_text("41 + 1")
        oc = session(str(docker.HERE), runtime="docker")
        try:
            assert oc.feval("fileread", str(folder / "data.txt")) == "41 + 1"
        finally:
            oc.exit()
    finally:
        shutil.rmtree(folder)


#*******************************************#
#   a home of root or none is not mounted   #
#*******************************************#
@pytest.mark.parametrize("home", ["/", "/nonexistent-mrsuite-home"])
def test_a_home_of_root_or_none_is_not_mounted(home, monkeypatch):
    """A service account's home, / or none, was mounted all the same: Docker refuses /, and
    makes a missing one, as root."""
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: cls(home)))
    assert not any(v.split(":")[0] == home for v in docker.mounts()[1::2])


#*****************************************#
#   a closed session leaves no pid file   #
#*****************************************#
@pytest.mark.skipif(not HAVE_DOCKER, reason="docker runtime unavailable")
def test_a_closed_session_leaves_no_pid_file():
    """Each session left the file naming its Octave in the container, for as long as the
    container lived."""
    def files():
        listed = docker._docker("exec", docker.CONTAINER, "sh", "-c",
                                'cat /tmp/octave-*.pid 2>/dev/null', check=False).stdout
        return listed.split()

    def alive(pid):
        return docker._docker("exec", docker.CONTAINER, "kill", "-0", pid,
                              check=False).returncode == 0

    first = session(str(docker.HERE), runtime="docker")
    gone = str(int(first.eval("getpid()", nout=1)))
    assert gone in files()
    first.exit()
    for _ in range(40):                        # Octave ends once it reads the end of input
        if not alive(gone):
            break
        time.sleep(0.25)
    second = session(str(docker.HERE), runtime="docker")
    try:
        assert gone not in files(), "the closed session's pid file is still there"
    finally:
        second.exit()


#******************************************#
#   a closed session stops a busy octave   #
#******************************************#
@pytest.mark.skipif(not HAVE_DOCKER, reason="docker runtime unavailable")
def test_a_closed_session_stops_a_busy_octave_in_the_container():
    """A session closing hung up on the launcher alone: Octave in the container went on
    with the command it was running, as a local one, hung up on, does not."""
    oc = session(str(docker.HERE), runtime="docker")
    busy = str(int(oc.eval("getpid()", nout=1)))
    oc._engine.repl.sendline("pause(60)")           # not waited for: closed mid-command
    oc.exit()
    for _ in range(40):
        if docker._docker("exec", docker.CONTAINER, "kill", "-0", busy,
                          check=False).returncode != 0:
            break
        time.sleep(0.25)
    else:
        pytest.fail("Octave still busy in the container")


#*********************************#
#   a timeout keeps the session   #
#*********************************#
@pytest.mark.skipif(not HAVE_DOCKER, reason="docker runtime unavailable")
def test_a_timeout_stops_octave_in_the_container_and_keeps_the_session():
    """docker exec passes no signal on, so a timeout ended the client, left Octave busy in
    the container and the session dead."""
    oc = session(str(docker.HERE), runtime="docker")
    try:
        with pytest.raises(Exception, match="Timed out"):
            oc.eval("while true, end", timeout=3)
        assert oc.feval("plus", 6, 7, timeout=60) == 13
    finally:
        oc.exit()


#*************#
#   session   #
#*************#
@runtimes
def test_session_runs_octave(runtime):
    oc = session(str(docker.HERE), runtime=runtime)
    try:
        assert int(oc.eval("1 + 1", nout=1)) == 2
    finally:
        oc.exit()


#****************#
#   executable   #
#****************#
@pytest.mark.skipif(not HAVE_LOCAL, reason="local runtime unavailable")
def test_a_local_session_starts_the_octave_cli_it_was_resolved_by(tmp_path, monkeypatch):
    """oct2py left to itself starts `octave`, which need not be the octave-cli looked for:
    on Windows it starts Octave's Qt build, which hangs."""
    monkeypatch.delenv("OCTAVE_EXECUTABLE", raising=False)
    oc = session(str(tmp_path), runtime="local")
    try:
        assert Path(oc.settings.executable) == Path(shutil.which("octave-cli"))
    finally:
        oc.exit()


#**********************#
#   named executable   #
#**********************#
@pytest.mark.skipif(not HAVE_LOCAL, reason="local runtime unavailable")
def test_a_local_session_starts_the_octave_named_in_octave_executable(tmp_path, monkeypatch):
    """A launcher of the user's own, as the one CI starts Octave with MKL's GNU layer by."""
    own = tmp_path / "own" / "octave-cli"
    own.parent.mkdir()
    own.write_text(f'#!/bin/sh\nexec "{shutil.which("octave-cli")}" "$@"\n')
    own.chmod(0o755)
    monkeypatch.setenv("OCTAVE_EXECUTABLE", str(own))
    oc = session(str(tmp_path), runtime="local")
    try:
        assert Path(oc.settings.executable) == own
        assert os.environ["OCTAVE_EXECUTABLE"] == str(own), "left as it was set"
    finally:
        oc.exit()


#****************************#
#   platform tag, no shell   #
#****************************#
def test_the_local_platform_tag_needs_no_shell(tmp_path, monkeypatch):
    """Windows has no sh: the tag is the one uname gave, with no shell on PATH."""
    system, machine = subprocess.run(["uname", "-sm"], capture_output=True,
                                     text=True).stdout.split()
    octave = tmp_path / "octave-cli"
    octave.write_text("#!/bin/sh\necho 9.4.0\n")
    octave.chmod(0o755)
    monkeypatch.setenv("PATH", str(tmp_path))
    monkeypatch.setenv("OCTAVE_EXECUTABLE", str(octave))
    _platform_tag.cache_clear()
    try:
        tag = platform_tag("local")
    finally:
        _platform_tag.cache_clear()
    assert tag == f"{system.lower()}-{'arm64' if machine == 'aarch64' else machine}-octave9"


#***********#
#   shims   #
#***********#
@runtimes
def test_sessions_keep_their_exchange_files_apart(runtime):
    """oct2py passes every call through writer.mat and reader.mat in its temp folder, so
    sessions sharing one, as parallel workers would, overwrite each other's data."""
    a = session(str(docker.HERE), runtime=runtime)
    b = session(str(docker.HERE), runtime=runtime)
    try:
        assert a.temp_dir != b.temp_dir
        assert int(a.eval("1 + 1", nout=1)) == int(b.eval("1 + 1", nout=1)) == 2
    finally:
        a.exit()
        b.exit()


#***************************#
#   shims are on the path   #
#***************************#
@runtimes
def test_shims_are_on_the_path(runtime, bridges):
    """The shims are added last so they sit at the front, on either runtime.

    hilbert is the sharp case: the container ships the forge `signal` package, so this
    also pins that the shim still wins and the two runtimes take the same code path.
    """
    oc = bridges[runtime].octave

    assert int(oc.eval("exist('hilbert')", nout=1)) != 0
    assert "mrsuite" in str(oc.eval("which('hilbert')", nout=1))


#***********#
#   fid-a   #
#***********#
@runtimes
def test_fid_a_dispatches(runtime, bridges, spectrum):
    """op_addphase turns the FID by exp(i 30 deg), as FID-A writes it."""
    out = bridges[runtime].op_addphase(spectrum, 30.0)

    before = np.asarray(spectrum[:])
    assert np.allclose(out[:], before * np.exp(1j * np.deg2rad(30.0)), rtol=1e-6,
                       atol=1e-9 * np.abs(before).max())


#***********#
#   agree   #
#***********#
@pytest.mark.skipif(not (HAVE_LOCAL and HAVE_DOCKER), reason="needs both runtimes")
def test_the_two_runtimes_agree(bridges, spectrum):
    """The point of the whole exercise: a result must not depend on where Octave ran."""
    local = np.asarray(bridges["local"].op_addphase(spectrum, 30.0)[:])
    container = np.asarray(bridges["docker"].op_addphase(spectrum, 30.0)[:])

    assert local.shape == container.shape
    worst = np.max(np.abs(local - container))
    assert worst < 1e-10, f"runtimes disagree by {worst:.3e}"


#*****************#
#   spm12 build   #
#*****************#
def test_spm12_is_built_again_for_a_runtime_it_was_not_built_for(tmp_path, monkeypatch):
    """SPM's MEX lie in its checkout, one build at a time: what it was built for is kept,
    and another runtime cleans it with SPM's own target first."""
    import mrsuite.octave as octave

    (tmp_path / "src").mkdir()
    builds = []

    def make(cmd, **kwargs):
        builds.append(cmd[-1])
        (tmp_path / "spm_bsplinc.mex").write_text("built")
        return type("Done", (), {"returncode": 0, "stderr": ""})()

    tag = {"value": "linux-x86_64-octave9"}
    monkeypatch.setattr(octave, "resolve_runtime", lambda runtime=None: "local")
    monkeypatch.setattr(octave, "platform_tag", lambda which: tag["value"])
    monkeypatch.setattr(octave.subprocess, "run", make)

    octave.build_spm12(str(tmp_path))
    octave.build_spm12(str(tmp_path))                     # built for this one already
    tag["value"] = "linux-x86_64-octave10"
    octave.build_spm12(str(tmp_path))

    assert len(builds) == 2
    assert all(b.startswith("make PLATFORM=octave distclean && ") for b in builds)
    assert (tmp_path / "src" / ".mrsuite-platform").read_text() == "linux-x86_64-octave10\n"


#**********************#
#   spm12 for matlab   #
#**********************#
def test_spm12_is_built_for_matlab_only_where_it_ships_none(tmp_path, monkeypatch):
    """SPM12 ships MATLAB's MEX files but Apple silicon's: there its Makefile builds them
    with MATLAB's mex, under MATLAB's extension, and never Octave's build."""
    import mrsuite.octave as octave

    (tmp_path / "src").mkdir()
    builds = []

    def make(cmd, **kwargs):
        builds.append((cmd, kwargs["cwd"]))
        (tmp_path / "spm_bsplinc.mexmaca64").write_text("built")
        return type("Done", (), {"returncode": 0, "stderr": ""})()

    monkeypatch.setattr(octave, "resolve_runtime", lambda runtime=None: "matlab")
    monkeypatch.setattr(octave.matlab, "mex", lambda: ("mexmaca64", "/matlab/bin/mex"))
    monkeypatch.setattr(octave.subprocess, "run", make)

    assert octave.build_spm12(str(tmp_path), runtime="matlab") == str(tmp_path)
    octave.build_spm12(str(tmp_path), runtime="matlab")   # built for this MATLAB already

    assert builds == [(["make", "MEXEXT=mexmaca64", "MEXBIN=/matlab/bin/mex", "install"],
                       str(tmp_path / "src"))]
