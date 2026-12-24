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


#**********#
#   main   #
#**********#
def main(container: str, *args: str) -> int:
    """Run octave-cli in the container until it ends, passing a Ctrl-C on to it.

    docker exec passes no signal on, so the Ctrl-C oct2py sends on a timeout ended the
    client and left Octave busy in the container. Passed on by hand, it stops the command
    and the session goes on, as with a local Octave. The client runs in a session of its
    own: Docker takes a Ctrl-C as its own and ends.
    """
    pid = f"/tmp/octave-{os.getpid()}.pid"                      # in the container
    signal.signal(signal.SIGINT, lambda *_: subprocess.run(
        ["docker", "exec", container, "sh", "-c", 'kill -INT "$(cat "$0")"', pid]))
    octave = subprocess.Popen(["docker", "exec", "-i", container, "sh", "-c",
                               'echo $$ > "$0"; exec octave-cli "$@"', pid, *args],
                              start_new_session=True)
    return octave.wait()


if __name__ == "__main__":
    sys.exit(main(*sys.argv[1:]))
