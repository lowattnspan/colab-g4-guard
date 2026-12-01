"""Thin, honest wrapper around Google's `colab` CLI.

The one rule of this module: an exit code of 0 from `colab stop` is not proof
that billing stopped. colab-cli 0.8.0 prints "Session 'x' not found." and exits
0 when its local state file has lost the session, and it swallows every error
from the runtime shutdown. So a stop only counts here once the server's own
session list no longer shows the session.
"""
from __future__ import annotations

import os
import re
import subprocess
import time
from dataclasses import dataclass

G4_RATE_FALLBACK = 10.05  # units/hour, measured by a user on 2026-11-09; only used when `colab usage` cannot be read

_HARD = re.compile(
    r"allocation refused|precondition failed|backend rejected|toomanyassignments|too many requests|"
    r"unauthorized|forbidden|not entitled|no quota|insufficient|invalid_grant|token.*expired|"
    r"http[^0-9]*(400|401|403|412|429)", re.I)
_TRANSIENT = re.compile(
    r"service\s*unavailable|\b50[234]\b|readtimeout|timed out|temporar|capacity|resource\s*exhausted", re.I)
_LINE = re.compile(r"^\[(?P<name>[^\]]*)\]\s+(?P<endpoint>\S+)\s+\|")


@dataclass
class Usage:
    balance: float
    rate: float
    assignments: int

    def hours_left(self, rate: float | None = None) -> float | None:
        r = rate if rate else self.rate
        return self.balance / r if r and r > 0 else None

    def line(self, g4_rate: float = G4_RATE_FALLBACK) -> str:
        hours = self.balance / g4_rate if g4_rate > 0 else 0.0
        return (f"{self.balance:.2f} units left, about {hours:.1f} hours of G4 at {g4_rate:.2f} units/hour "
                f"(burning {self.rate:.2f}/hour now, {self.assignments} active session(s))")


def parse_usage(text: str) -> Usage | None:
    b = re.search(r"Current balance:\s*(-?[\d.]+)", text)
    r = re.search(r"Usage rate:\s*(-?[\d.]+)", text)
    a = re.search(r"Active assignments:\s*(\d+)", text)
    if not b:
        return None
    try:
        return Usage(float(b.group(1)), float(r.group(1)) if r else 0.0, int(a.group(1)) if a else 0)
    except ValueError:
        return None


class AllocationError(RuntimeError):
    pass


class Colab:
    def __init__(self, binary: str, session: str, log=print, cmd_timeout: float = 180.0):
        self.binary = binary
        self.session = session
        self.log = log
        self.cmd_timeout = cmd_timeout
        self.endpoint: str | None = None

    def run(self, *args: str, timeout: float | None = None, env: dict | None = None) -> tuple[int, str]:
        """Run one colab command. Never raises: a missing binary or a hang is a non-zero result."""
        full_env = os.environ.copy()
        if env:
            full_env.update(env)
        try:
            p = subprocess.run([self.binary, *args], stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                               stdin=subprocess.DEVNULL, timeout=timeout or self.cmd_timeout, env=full_env)
            return p.returncode, p.stdout.decode("utf-8", "replace")
        except subprocess.TimeoutExpired as e:
            return 124, (e.stdout or b"").decode("utf-8", "replace") + "\n[g4guard] colab command timed out"
        except OSError as e:
            return 127, f"[g4guard] could not run {self.binary!r}: {e}"

    def usage(self) -> Usage | None:
        rc, out = self.run("usage")
        return parse_usage(out) if rc == 0 else None

    def session_present(self) -> bool | None:
        """True / False from the server's list; None when the list could not be read or is ambiguous."""
        rc, out = self.run("sessions")
        if rc != 0:
            return None
        if "No active sessions found on server" in out:
            return False
        rows = [m for m in (_LINE.match(line.strip()) for line in out.splitlines()) if m]
        if not rows and out.strip():
            return None  # output we do not understand is not proof of absence
        orphan = False
        for m in rows:
            if m["name"] == self.session or (self.endpoint and m["endpoint"] == self.endpoint):
                self.endpoint = self.endpoint or m["endpoint"]
                return True
            if m["name"] == "?":
                orphan = True
        if orphan and not self.endpoint:
            return None  # an unnamed server-side session might be ours
        return False

    def new_g4(self, wait_for_capacity: float = 900.0, sleep=time.sleep) -> None:
        """Allocate the G4 runtime. Hard refusals fail at once; capacity errors are retried with spacing."""
        delays = [15, 30, 60, 90, 120]
        t0, attempt = time.time(), 0
        while True:
            rc, out = self.run("new", "-s", self.session, "--gpu", "G4", env={"COLAB_CLI_ASSIGN_RETRIES": "0"})
            flat = " ".join(line for line in out.splitlines() if not line.startswith(("╭", "│", "╰")))
            bad = rc != 0 or re.search(r"Error:|Traceback|Allocation refused|Backend rejected", out)
            if not bad:
                self.session_present()  # learn the endpoint for later verification
                return
            if _HARD.search(flat) or not _TRANSIENT.search(flat):
                raise AllocationError(out.strip()[-1500:] or f"colab new exited {rc}")
            delay = delays[min(attempt, len(delays) - 1)]
            if time.time() - t0 + delay > wait_for_capacity:
                raise AllocationError(f"no G4 capacity after {int(time.time() - t0)} s:\n{out.strip()[-600:]}")
            attempt += 1
            self.log(f"[g4guard] no G4 free yet (try {attempt}); waiting {delay} s")
            sleep(delay)

    def stop_verified(self, tries: int = 3, backoff: tuple = (2, 5, 10), sleep=time.sleep) -> tuple[bool, str]:
        """Stop the session and prove it is gone. Returns (verified, what happened)."""
        notes = []
        for i in range(tries):
            rc, out = self.run("stop", "-s", self.session)
            notes.append(f"stop try {i + 1}: exit {rc}: {out.strip().splitlines()[-1] if out.strip() else 'no output'}")
            present = self.session_present()
            if present is False:
                return True, "; ".join(notes) + "; server list no longer shows the session"
            notes.append("server still lists it" if present else "could not read the server's session list")
            if i + 1 < tries:
                sleep(backoff[min(i, len(backoff) - 1)])
        return False, "; ".join(notes)
