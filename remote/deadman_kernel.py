"""Runs INSIDE the Colab kernel (sent with `colab exec -f`). A watchdog thread.

The guard on your machine writes a heartbeat down the ssh tunnel every 20 s, and
the VM touches /content/.g4guard_hb each time one arrives. If the heartbeat goes
stale (the laptop slept, the guard was killed, the network died) this thread
releases the runtime, so the VM stops billing even when nobody is left to stop it.

Not yet run against a live runtime. The timing rule below is unit-tested; the
release call is Colab's documented `google.colab.runtime.unassign()`.
"""
import os
import threading
import time

HEARTBEAT = "/content/.g4guard_hb"


def expired(now, armed_at, beat_mtime, grace, max_age):
    """True when the runtime should be released.

    Before the first heartbeat the VM is still being built, so it gets `grace`
    seconds from arming. After the first heartbeat, silence longer than `max_age`
    means the guard is gone.
    """
    if beat_mtime is None or beat_mtime < armed_at:
        return now - armed_at > grace
    return now - beat_mtime > max_age


def _beat_mtime(path=HEARTBEAT):
    try:
        return os.path.getmtime(path)
    except OSError:
        return None


def _release():
    from google.colab import runtime  # only exists on Colab
    runtime.unassign()


def watch(grace, max_age, release=_release, clock=time.time, sleep=time.sleep, beat=_beat_mtime, every=30):
    armed_at = clock()
    while True:
        sleep(every)
        if expired(clock(), armed_at, beat(), grace, max_age):
            print("g4guard deadman: no heartbeat, releasing the runtime", flush=True)
            release()
            return


if __name__ == "__main__" or "get_ipython" in globals():
    _grace = float(os.environ.get("G4GUARD_GRACE", "3600"))
    _age = float(os.environ.get("G4GUARD_MAX_AGE", "600"))
    for _t in threading.enumerate():  # arming twice must not leave two watchdogs with different clocks
        if _t.name == "g4guard-deadman":
            break
    else:
        threading.Thread(target=watch, args=(_grace, _age), name="g4guard-deadman", daemon=True).start()
    print(f"g4guard deadman armed (grace {_grace:.0f} s, max age {_age:.0f} s)", flush=True)
