####################################################################################################
#                                             launch.py                                            #
####################################################################################################
#                                                                                                  #
# Authors: J. P. Merkofer (j.p.merkofer@tue.nl)                                                    #
#                                                                                                  #
# Created: 2026-12-24                                                                              #
#                                                                                                  #
# Purpose: What oct2py starts for an Octave in a container: octave-cli through docker exec, with   #
#          a Ctrl-C passed on to it. Run as a script by the launcher docker.executable writes.     #
#                                                                                                  #
####################################################################################################


#*************#
#   imports   #
#*************#
import os
import signal
import subprocess
import sys
from typing import Any, Callable


#*************#
#   passing   #
#*************#
def _passing(container: str, pid: str, name: str) -> Callable[..., Any]:
    """A signal handler sending Octave the signal ``name``, by its pid file in the container."""
    return lambda *_: subprocess.run(
        ["docker", "exec", container, "sh", "-c", f'kill -{name} "$(cat "$0")"', pid],
        stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


#**********#
#   main   #
#**********#
def main(container: str, *args: str) -> int:
    """Run octave-cli in the container until it ends, passing a Ctrl-C on to it.

    docker exec passes no signal on, so the Ctrl-C oct2py sends on a timeout ended the
    client and left Octave busy in the container. Passed on by hand, it stops the command
    and the session goes on, as with a local Octave. The client runs in a session of its
    own: Docker takes a Ctrl-C as its own and ends. Octave's pid is kept in a file in the
    container, which nothing can remove as the session closes: a session starting removes
    those of sessions gone, and puts its own whole, as another starting may be reading.
    A session closing hangs up on this launcher alone, and a busy Octave went on: it is
    killed, as a local one stops on the hangup, without the workspace it would dump on one.
    """
    pid = f"/tmp/octave-{os.getpid()}.pid"                      # in the container
    signal.signal(signal.SIGINT, _passing(container, pid, "INT"))
    signal.signal(signal.SIGHUP, _passing(container, pid, "KILL"))
    signal.signal(signal.SIGTERM, _passing(container, pid, "KILL"))
    octave = subprocess.Popen(["docker", "exec", "-i", container, "sh", "-c",
                               'for f in /tmp/octave-*.pid; do kill -0 "$(cat "$f")" || rm -f "$f";'
                               ' done 2>/dev/null; echo $$ > "$0.new"; mv "$0.new" "$0";'
                               ' exec octave-cli "$@"', pid, *args],
                              start_new_session=True)
    return octave.wait()


if __name__ == "__main__":
    sys.exit(main(*sys.argv[1:]))
