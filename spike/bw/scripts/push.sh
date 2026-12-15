#!/bin/bash
# Developer helper (needs the BOX_* settings of tools/box.conf.example); to run the spike by hand use the Makefile.
# upload the sources to the build machine in one tar stream. BOX_SSH = a command that runs a shell command on it (as in tools/box.conf),
# BOX_LAB = the lab directory there, relative to the remote home (the spike goes to $BOX_LAB/spike-bw).
: "${BOX_SSH:?set BOX_SSH (see tools/box.conf.example)}" "${BOX_LAB:?set BOX_LAB}"
cd "$(dirname "$0")/.." && tar cf - Makefile src shaders scripts | timeout 55 $BOX_SSH "mkdir -p ~/$BOX_LAB/spike-bw && cd ~/$BOX_LAB/spike-bw && tar xf - && ls"
