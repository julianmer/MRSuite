####################################################################################################
#                                         test_launcher.py                                         #
####################################################################################################
#                                                                                                  #
# Authors: J. P. Merkofer (j.p.merkofer@tue.nl)                                                    #
#                                                                                                  #
# Created: 2026-10-30                                                                              #
#                                                                                                  #
# Purpose: The GUI as an app, as each system is given it: what is made starts this Python's GUI    #
#          with the PATH it was installed with and MRSuite's icon, and uninstalling removes it.    #
#                                                                                                  #
####################################################################################################


#*************#
#   imports   #
#*************#
import os
import plistlib
import shlex
import subprocess
import sys

from mrsuite.gui import launcher


#***********#
#   macos   #
#***********#
def test_macos_gets_an_app_bundle_with_the_icon(tmp_path, monkeypatch):
    monkeypatch.setattr(sys, "platform", "darwin")
    monkeypatch.setattr(launcher, "APPLICATIONS", tmp_path / "Applications")
    (tmp_path / "Applications").mkdir()
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("PATH", "/opt/octave/bin:/usr/bin")

    app, = launcher.install()

    assert app == tmp_path / "Applications" / "MRSuite.app"
    with open(app / "Contents" / "Info.plist", "rb") as fh:
        info = plistlib.load(fh)
    assert (info["CFBundleExecutable"], info["CFBundlePackageType"]) == ("MRSuite", "APPL")
    assert (app / "Contents" / "Resources" / info["CFBundleIconFile"]).is_file()
    script = app / "Contents" / "MacOS" / "MRSuite"
    assert os.access(script, os.X_OK)
    assert subprocess.run(["/bin/sh", "-n", str(script)]).returncode == 0
    assert "export PATH=/opt/octave/bin:/usr/bin\n" in script.read_text()
    assert f"exec {shlex.join([sys.executable, '-m', 'mrsuite.gui'])}\n" in script.read_text()

    assert launcher.install() == [app], "made anew"
    assert launcher.uninstall() == [app] and not app.exists()
    assert launcher.uninstall() == []


#***********#
#   conda   #
#***********#
def test_macos_starts_a_conda_python_with_what_activating_its_environment_sets(
        tmp_path, monkeypatch):
    """conda's Octave does not start without the OCTAVE_HOME its activation script sets, which
    an app started with the PATH alone would lack."""
    monkeypatch.setattr(sys, "platform", "darwin")
    monkeypatch.setattr(launcher, "APPLICATIONS", tmp_path / "Applications")
    (tmp_path / "Applications").mkdir()
    prefix = tmp_path / "an env"
    (prefix / "conda-meta").mkdir(parents=True)
    (prefix / "etc" / "conda" / "activate.d").mkdir(parents=True)
    (prefix / "etc" / "conda" / "activate.d" / "octave_activate.sh").write_text(
        "export OCTAVE_HOME=$CONDA_PREFIX\n")
    monkeypatch.setattr(sys, "prefix", str(prefix))
    monkeypatch.setattr(launcher, "command", lambda: ["/usr/bin/env"])     # says what it got

    app, = launcher.install()

    said = subprocess.run([str(app / "Contents" / "MacOS" / "MRSuite")], capture_output=True,
                          text=True).stdout.splitlines()
    assert f"OCTAVE_HOME={prefix}" in said and f"CONDA_PREFIX={prefix}" in said


#*****************#
#   own folder   #
#*****************#
def test_macos_falls_back_to_the_users_own_applications(tmp_path, monkeypatch):
    """Where the Applications folder every user sees is not this user's to write to; once it
    is, the app moves there, so one app is there."""
    monkeypatch.setattr(sys, "platform", "darwin")
    monkeypatch.setattr(launcher, "APPLICATIONS", tmp_path / "Applications")
    (tmp_path / "Applications").mkdir(mode=0o555)
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    try:
        own, = launcher.install()
    finally:
        (tmp_path / "Applications").chmod(0o755)

    assert own == tmp_path / "home" / "Applications" / "MRSuite.app" and own.is_dir()
    system, = launcher.install()
    assert system == tmp_path / "Applications" / "MRSuite.app" and not own.exists()
    assert launcher.uninstall() == [system]


#***********#
#   linux   #
#***********#
def test_linux_gets_a_menu_entry_with_the_icon(tmp_path, monkeypatch):
    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path))
    monkeypatch.setenv("PATH", "/home/me/my env/bin:/usr/bin")

    entry, = launcher.install()

    assert entry == tmp_path / "applications" / "mrsuite.desktop"
    fields = dict(line.split("=", 1) for line in entry.read_text().splitlines()[1:])
    assert (fields["Type"], fields["Name"], fields["Terminal"]) == \
        ("Application", "MRSuite", "false")
    assert shlex.split(fields["Exec"]) == ["env", "PATH=/home/me/my env/bin:/usr/bin",
                                           sys.executable, "-m", "mrsuite.gui"]
    assert os.path.isfile(fields["Icon"])

    assert launcher.uninstall() == [entry] and not entry.exists()


#*************#
#   windows   #
#*************#
def test_windows_gets_shortcuts_made_by_its_own_shell(tmp_path, monkeypatch):
    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setenv("MRSUITE_HOME", str(tmp_path))
    monkeypatch.setenv("PATH", "C:\\env;C:\\octave\\bin")
    calls = []

    def powershell(args, env, **kwargs):
        calls.append((args, env))
        made = "C:\\Start\\MRSuite.lnk\nC:\\Desk\\MRSuite.lnk\n"
        return subprocess.CompletedProcess(args, 0, made, "")
    monkeypatch.setattr(launcher.subprocess, "run", powershell)

    made = launcher.install()

    assert [str(p) for p in made] == ["C:\\Start\\MRSuite.lnk", "C:\\Desk\\MRSuite.lnk"]
    (args, env), = calls
    assert args[0] == "powershell" and "CreateShortcut" in args[-1]
    assert env["MRSUITE_PYTHON"] == sys.executable and os.path.isfile(env["MRSUITE_ICON"])
    assert "MRSUITE_REMOVE" not in env
    starter = tmp_path / "MRSuite.pyw"           # what the shortcuts start: the PATH, then the GUI
    assert env["MRSUITE_STARTER"] == str(starter) and "MRSUITE_STARTER" in args[-1]
    assert repr("C:\\env;C:\\octave\\bin") in starter.read_text()
    assert f'setdefault("MRSUITE_HOME", {str(tmp_path)!r})' in starter.read_text()
    assert 'run_module("mrsuite.gui"' in starter.read_text()

    launcher.uninstall()
    assert calls[-1][1]["MRSUITE_REMOVE"] == "1" and not starter.exists()
