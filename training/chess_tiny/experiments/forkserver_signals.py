"""Preloaded into the read-ahead forkserver: leave SIGTERM to the trainer.

`systemctl stop` signals every process of the service. The forkserver and its
workers ignore SIGTERM, so the trainer can save a checkpoint and then shut the
pool down; the forkserver exits by itself once the trainer exits.
"""

import signal

signal.signal(signal.SIGTERM, signal.SIG_IGN)
