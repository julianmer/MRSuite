####################################################################################################
#                                           externals.py                                           #
####################################################################################################
#                                                                                                  #
# Authors: J. P. Merkofer (j.p.merkofer@tue.nl)                                                    #
#                                                                                                  #
# Created: 2026-10-07                                                                              #
#                                                                                                  #
# Purpose: Where the other people's code MRSuite runs lies: BasiC, FID-A, Osprey, MRS-Sim,         #
#          MRSpecLAB and the repositories of the published models. None of it ships in the wheel;  #
#          it carries its own licences and is run as published. Each is fetched on first use, as   #
#          torch.hub fetches a model's code: GitHub's archive of the commit MRSuite pins, without  #
#          history, into the checkout's externals/ or, installed, a folder of the user's           #
#          ($MRSUITE_HOME, else ~/.mrsuite). The datasets it downloads, and what it builds and     #
#          scratches, lie by the same rule.                                                        #
#                                                                                                  #
####################################################################################################


#*************#
#   imports   #
#*************#
import contextlib
import hashlib
import http.client
import os
import shutil
import sys
import tarfile
import tempfile
import urllib.request
from pathlib import Path
from typing import ContextManager, Iterable, Iterator, List, Optional

# name -> (git url, commit): the repository and the commit of it MRSuite runs
REGISTRY = {
    "agnostic": ("https://github.com/agudmundson/agnostic.git",
                 "40294d7c0cd25a16186795a1636ff2a1e4f94ed1"),
    "basic": ("https://github.com/julianmer/BasiC.git",
              "e53037b3f0f59eaa812c02ae365e156b3d16e9ab"),
    "fid-a": ("https://github.com/CIC-methods/FID-A.git",
              "1eaa2075625745beb7632f608dc2947b73295309"),
    "gannet": ("https://github.com/markmikkelsen/Gannet.git",
               "f437bb77224d6fd5a02489670dee461a54e30e34"),
    # MATLAB's GUI Layout Toolbox, from its author: Osprey lays out the pages of its PDFs in it
    "gui-layout-toolbox": ("https://github.com/djmsampson/layout2.git",
                           "7ff17c90ce089d40f79d7fc690eb465067756eca"),
    "mrs-digital-phantom": ("https://github.com/dennisvds/MRS-Digital-Phantom.git",
                            "acf2dcb2015a2d27560295157774fdde8ef7d9a2"),
    "mrs-sim": ("https://github.com/JohnLaMaster/MRS-Sim.git",
                "dffb5ed7dd8ada1070cb931a63e3fa8b6c1de875"),
    "mrs4brain": ("https://github.com/MRS4Brain/MRS4Brain-toolbox.git",
                  "364e12e39b79b0a93bc22f89929d717ab24352d3"),
    "mrsnet": ("https://github.com/qyber-black/Code-MRSNet.git",
               "21d9fa5c21648ff280ae49d0d953ce0dd0207f29"),
    "mrspeclab": ("https://github.com/MRSEPFL/MRSpecLAB.git",
                  "6e7166496bdea9e42f3a00aa360cdd71f0a18b58"),
    "ood-robust-mrs": ("https://github.com/julianmer/OoD-Robust-MRS-Quantification.git",
                       "451cf711d3ae4a1f94d531f3a2fbb4d7ceabeabb"),
    "oryx-mrsi": ("https://github.com/Computational-Imaging-LAB/Oryx-MRSI.git",
                  "0b6ae5e56cdb457cf29bc00f3930998ab24f8056"),
    "osprey": ("https://github.com/schorschinho/osprey.git",
               "f8ab1e33d9daca3043c66d243a6f670f2478dd9a"),
    # the Osprey3.0 branch, unreleased: Osprey_gLCM, the generalized linear-combination model
    "osprey-3": ("https://github.com/schorschinho/osprey.git",
                 "b7656c4e21a56a8148e3f7aabd8be3ba60482630"),
    "oxsa": ("https://github.com/OXSAtoolbox/OXSA.git",
             "7cf1fdd30d9f4775f52c41af70cf9960d2db6cd7"),
    "pastis": ("https://github.com/tngrssl/pastis.git",
               "6282dc7f165fc5cc9092c46fdc7b864ce4673d5f"),
    "pygamma": ("https://github.com/pygamma-mrs/gamma.git",
                "4707348a9b26c9bcf99aa22d04c2e8ccbe5bf05c"),
    "q-mrs": ("https://github.com/Chris-j-wu/Q-MRS.git",
              "2d6b83ce174c46fd217df87a913812222f3f8061"),
    "simntg": ("https://github.com/mrshub/SimnTG.git",
               "98444f6db495a3e17d3d179e8f36ee1fe0c7b345"),
    "specvis": ("https://github.com/HJZollner/SpecVis.git",
                "8e18409bea546523e0090f9bed391633038b9e42"),
    "spinach": ("https://github.com/IlyaKuprov/Spinach.git",
                "4138eb5fc2414a6b0f510d1e34103189599d1a58"),
    "spm12": ("https://github.com/spm/spm12.git",
              "03ac9473cad402407b6472228377c0167fdc54b8"),
    "vae-mrs": ("https://github.com/dennisvds/VAE-MRS.git",
                "7cbfa78fc37c39195298dcab24ea30e9d97e02bb"),
    # the source Vespa installs from; its presets, which the install leaves out
    "vespa": ("https://github.com/vespa-mrs/vespa.git",
              "486c5b6e37b3a0d6206cd8e8350d0ccbb8850f3c"),
    "wand-for-mrs": ("https://github.com/julianmer/WAND-for-MRS.git",
                     "2642659ccf8f5ca6376b44a351dd9420a846b1f0"),
    "wat-lip-removal-l2": ("https://github.com/mrshub/Wat_Lip_Removal_L2.git",
                           "c691a392c695da35e83b808bfd56990dc4280a96"),
}

CHECKOUT = Path(__file__).resolve().parents[1]

_WAITING: List[str] = []        # what MRSuite waits on now, said in the GUI's status
_UMASK = os.umask(0o022)        # read once, so what is fetched is as readable as any file made
os.umask(_UMASK)


#**********#
#   home   #
#**********#
def home() -> Path:
    """MRSuite's own folder of the user's: $MRSUITE_HOME, else ~/.mrsuite."""
    return Path(os.environ.get("MRSUITE_HOME", Path.home() / ".mrsuite")).expanduser().absolute()


#**************#
#   checkout   #
#**************#
def checkout() -> bool:
    """Whether MRSuite runs from a source checkout, which has the data submodules, rather than
    as installed."""
    return (CHECKOUT / ".gitmodules").is_file()


#***********#
#   local   #
#***********#
def local(name: str) -> Path:
    """A folder of MRSuite's own, for what it fetches, builds or scratches: the checkout's,
    else the user's, so an installed MRSuite never writes into its own package."""
    return (CHECKOUT if checkout() else home()) / name


#**********#
#   root   #
#**********#
def root() -> Path:
    """The folder the externals lie in: the checkout's externals/, else the user's."""
    return local("externals")


#**********#
#   path   #
#**********#
def path(name: str) -> Path:
    """Where an external lies, or will once fetched: a folder per pinned commit, so an upgraded
    MRSuite runs what it pins, not what an older one fetched."""
    return root() / name / REGISTRY[name][1][:12]


#*************#
#   version   #
#*************#
def version(name: str) -> str:
    """An external's exact state, for the provenance: the commit MRSuite pins, as git
    abbreviates it. Its folder holds no history of its own to ask."""
    return REGISTRY[name][1][:7]


#*************#
#   archive   #
#*************#
def archive(name: str) -> str:
    """Where GitHub serves an external's files at its pinned commit, without their history."""
    url, commit = REGISTRY[name]
    return f"{url.removesuffix('.git')}/archive/{commit}.tar.gz"


#************#
#   ensure   #
#************#
def ensure(name: str) -> Path:
    """
    An external's folder, fetched at its pinned commit first if it is not there yet.

    Args:
        name (str): A key of REGISTRY.

    Returns:
        Path: The external's folder.

    Raises:
        RuntimeError: If the download or its unpacking fails.
    """
    url, commit = REGISTRY[name]
    dest = path(name)
    if dest.is_dir() and any(dest.iterdir()):
        return dest

    # unpacked beside its place, each call into its own folder, and moved in whole, so a failed
    # or concurrent fetch never leaves a half-filled folder that would pass for the external;
    # a tarball, not a zip, as only it keeps the scripts' execute bits and the links; files in
    # Git LFS come as each repository's archives serve them (FID-A's whole, others' as pointers)
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = Path(tempfile.mkdtemp(prefix=".part", dir=dest.parent))
    try:
        with fetching(f"{name} at {commit[:7]}", dest.parent):
            tarball = download(archive(name), part / "archive.tar.gz")
        with tarfile.open(tarball) as tar:
            tar.extractall(part / "files", filter="data")
        top, = (part / "files").iterdir()            # GitHub's one folder, <repo>-<commit>
        move_in(top, dest)
    except (OSError, ValueError, EOFError, http.client.HTTPException, tarfile.TarError) as err:
        # a dropped connection is an HTTPException (IncompleteRead), a cut gzip an EOFError
        raise RuntimeError(f"fetching {name} at {commit[:7]} from {url} failed: {err}") from err
    finally:
        shutil.rmtree(part, ignore_errors=True)
    return dest


#*************#
#   move in   #
#*************#
def move_in(part: Path, dest: Path) -> None:
    """A folder made whole beside its place, moved into it; where another process moved its
    own in first, that one stands and ``part`` is left to the caller to remove."""
    part.chmod(0o777 & ~_UMASK)                  # a temporary folder is its owner's alone
    try:
        part.rename(dest)
    except OSError:
        if not (dest.is_dir() and any(dest.iterdir())):
            raise


#*************#
#   fetched   #
#*************#
def fetched(what: str, folder: Path, url: str, names: Iterable[str]) -> List[Path]:
    """The files of a set, each at ``url``/name, downloaded into ``folder`` the first time."""
    names = list(names)
    missing = [n for n in names if not (folder / n).is_file()]
    if missing:
        folder.mkdir(parents=True, exist_ok=True)
        with fetching(what, folder):
            for n in missing:
                try:
                    download(f"{url}/{n}", folder / n)
                except Exception as err:               # noqa: BLE001 - said with the URL
                    raise FileNotFoundError(f"{url}/{n}: {err}") from err
    return [folder / n for n in names]


#************#
#   saying   #
#************#
@contextlib.contextmanager
def saying(message: str, say: bool = True) -> Iterator[None]:
    """
    Say what MRSuite waits on while it does: once on stderr, and in now() for the GUI.

    Args:
        message (str): What, as a person reads it.
        say (bool): Whether to say it on stderr too; not where it is said there already.
    """
    if say:
        print(message, file=sys.stderr, flush=True)
    _WAITING.append(message)
    try:
        yield
    finally:
        _WAITING.remove(message)


#**************#
#   fetching   #
#**************#
def fetching(what: str, where: Path, say: bool = True) -> ContextManager[None]:
    """
    Say what is downloading while it does, as saying does.

    Args:
        what (str): What, as a person reads it, its size included.
        where (Path): The folder it goes into.
        say (bool): Whether to say it on stderr too; not where the fetch says it already.
    """
    return saying(f"Downloading {what} into {where}…", say)


#*********#
#   now   #
#*********#
def now() -> Optional[str]:
    """What MRSuite waits on now, as saying says it, or None."""
    return _WAITING[-1] if _WAITING else None


#**************#
#   download   #
#**************#
def download(url: str, dest: Path, size: Optional[int] = None,
             md5: Optional[str] = None) -> Path:
    """
    One file, written beside its place and moved in once it is whole and checked, so an
    interrupted or corrupted download never passes for the file.

    Args:
        url (str): Where it is served.
        dest (Path): Where it goes.
        size (Optional[int]): Its published size in bytes, checked.
        md5 (Optional[str]): Its published MD5, checked.

    Returns:
        Path: dest.

    Raises:
        RuntimeError: If what arrived is not the size or checksum published.
    """
    dest.parent.mkdir(parents=True, exist_ok=True)
    digest = hashlib.md5()
    with tempfile.NamedTemporaryFile(prefix=".part", dir=dest.parent, delete=False) as part:
        try:
            with urllib.request.urlopen(url, timeout=120) as response:
                while chunk := response.read(1 << 20):
                    part.write(chunk)
                    digest.update(chunk)
            part.close()
            got = os.path.getsize(part.name)
            if size is not None and got != size:
                raise RuntimeError(f"{url} gave {got} bytes, not the {size} published")
            if md5 and digest.hexdigest() != md5:
                raise RuntimeError(f"{url} does not match its published MD5 {md5}")
            os.chmod(part.name, 0o666 & ~_UMASK)
            os.replace(part.name, dest)
        finally:                    # closed first: Windows removes no open file
            part.close()
            Path(part.name).unlink(missing_ok=True)
    return dest
