"""The guard: start a Colab G4 model server, and make sure it stops.

It stops the paid session when any of these happens, and then proves it stopped:
  client_exit   the program you ran against the model exited
  idle          no POST request for --idle
  budget        the session spent --budget compute units
  tunnel_lost   the tunnel died and could not be re-made
  start_failed  allocation, provisioning or first readiness failed
  signal        Ctrl-C, SIGTERM or SIGHUP

Exit codes: 0 stopped and verified; 2 start failed (stopped and verified);
4 tunnel lost (stopped and verified); 3 THE STOP COULD NOT BE VERIFIED.
Exit 3 always runs the --on-stop-fail hook, because a session nobody stopped
burns the month's units.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shlex
import signal
import socket
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

from .core import G4_RATE_FALLBACK, AllocationError, Colab, Usage
from .proxy import Proxy

REPO = Path(__file__).resolve().parent.parent
MAYA_REF = "v1.1.89"  # newest release on 2026-12-01; v1.1.81 fixed the tool-call loop guard (project-maya issue 1220)
REMOTE_PORT = 8090
TIERS = {
    # bits per weight -> Hugging Face repo, drafter confidence, extra engine environment
    "2.51": {"repo": "MikeRoz/GLM-5.3-Flash-Uncensored-2.51bpw-h6-exl3", "spec_min_p": "0.95", "env": {}},
    "3.05": {"repo": "MikeRoz/GLM-5.3-Flash-Uncensored-3.05bpw-h6-exl3", "spec_min_p": "0.90", "env": {}},
    # project-maya issue 1401: at 4.05 the drafter is slower than plain decoding until these two are set
    "4.05": {"repo": "MikeRoz/GLM-5.3-Flash-Uncensored-4.05bpw-h6-exl3", "spec_min_p": "0.95",
             "env": {"MAYA_GLM_CPU_PLAN": "012345678", "MAYA_GLM_CPU_PIN": "1"}},
}
DEFAULT_TIER = "4.05"
EXIT_OK, EXIT_START, EXIT_UNVERIFIED, EXIT_TUNNEL = 0, 2, 3, 4
HEARTBEAT_LOOP = "bash -c 'while read -r -t 90 _; do touch /content/.g4guard_hb; done'"


def model_id(tier: str) -> str:
    return f"glm-5.3-flash-uncensored-{tier}bpw"


def duration(text: str) -> float:
    m = re.fullmatch(r"\s*([\d.]+)\s*([smh]?)\s*", str(text))
    if not m:
        raise argparse.ArgumentTypeError(f"not a duration: {text!r} (use 90s, 10m or 2h)")
    return float(m.group(1)) * {"": 60, "s": 1, "m": 60, "h": 3600}[m.group(2)]


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def state_dir() -> Path:
    base = os.environ.get("G4GUARD_STATE") or os.path.join(
        os.environ.get("XDG_STATE_HOME") or os.path.join(os.path.expanduser("~"), ".local", "state"), "g4guard")
    p = Path(base)
    p.mkdir(parents=True, exist_ok=True)
    return p


def ssh_base(colab_bin: str, session: str, key: str) -> list[str]:
    """ssh arguments that reach the VM. The ProxyCommand is run by a shell, so every
    path in it is quoted, and % is doubled because ssh expands % tokens there."""
    proxy = shlex.join([colab_bin, "ssh", "--proxy-mode", "-s", session, "-i", key]).replace("%", "%%")
    return ["ssh", "-T", "-i", key, "-o", f"ProxyCommand={proxy}", "-o", "StrictHostKeyChecking=no",
            "-o", "UserKnownHostsFile=/dev/null", "-o", "LogLevel=ERROR", "-o", "ServerAliveInterval=20",
            "-o", "ServerAliveCountMax=3", "-o", "ConnectTimeout=30", "-o", "BatchMode=yes"]


def probe(port: int, timeout: float = 5.0) -> str:
    """'ok' on a real 200 from /v1/models, else 'refused', 'timeout' or 'bad'."""
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/v1/models", timeout=timeout) as r:
            return "ok" if r.status == 200 else "bad"
    except urllib.error.HTTPError:
        return "bad"
    except (TimeoutError, socket.timeout):
        return "timeout"
    except (urllib.error.URLError, OSError) as e:
        return "timeout" if isinstance(getattr(e, "reason", None), (TimeoutError, socket.timeout)) else "refused"


class Tunnel:
    """The ssh port-forward, plus a heartbeat written down its stdin. When this
    machine sleeps or the guard dies the heartbeat stops, and the watchdog on the
    VM (remote/deadman_kernel.py) releases the runtime by itself."""

    def __init__(self, argv: list[str], log_path: Path, beat: float = 20.0):
        self.argv, self.log_path, self.beat = argv, log_path, beat
        self.proc: subprocess.Popen | None = None
        self._stop = threading.Event()

    def start(self):
        self._stop.clear()
        log = open(self.log_path, "ab")
        try:
            self.proc = subprocess.Popen(self.argv, stdin=subprocess.PIPE, stdout=log, stderr=log,
                                         start_new_session=True)
        finally:
            log.close()
        threading.Thread(target=self._heartbeat, args=(self.proc,), daemon=True).start()

    def _heartbeat(self, proc):
        while not self._stop.wait(self.beat) and proc.poll() is None:
            try:
                proc.stdin.write(b"\n")
                proc.stdin.flush()
            except (OSError, ValueError):
                return

    def alive(self) -> bool:
        return self.proc is not None and self.proc.poll() is None

    def stop(self):
        self._stop.set()
        p = self.proc
        if p is None:
            return
        if p.poll() is None:
            try:
                os.killpg(p.pid, signal.SIGTERM)
                p.wait(timeout=5)
            except (OSError, subprocess.TimeoutExpired):
                try:
                    os.killpg(p.pid, signal.SIGKILL)
                except OSError:
                    pass
        try:
            p.stdin.close()
        except (OSError, ValueError):
            pass


class Guard:
    def __init__(self, a: argparse.Namespace, client: list[str]):
        self.a, self.client_argv = a, client
        self.colab = Colab(a.colab_bin, a.session, log=self.say)
        self.sdir = state_dir()
        self.state_path = self.sdir / f"{a.session}.json"
        self.tunnel_log = self.sdir / f"{a.session}.tunnel.log"
        self.reason: str | None = None
        self.detail = ""
        self.tunnel: Tunnel | None = None
        self.proxy: Proxy | None = None
        self.client: subprocess.Popen | None = None
        self.u0: Usage | None = None
        self.rate = a.rate
        self.spent = 0.0
        self.allocated = False
        self.t_alloc: float | None = None
        self._signal: int | None = None
        self._last_usage = 0.0

    def say(self, msg: str):
        print(msg, file=sys.stderr, flush=True)

    def write_state(self, status: str, **extra):
        data = {"session": self.a.session, "status": status, "pid": os.getpid(), "time": time.time(),
                "port": self.a.port, "reason": self.reason, "detail": self.detail, **extra}
        tmp = self.state_path.with_suffix(".tmp")
        try:
            tmp.write_text(json.dumps(data, indent=1))
            os.replace(tmp, self.state_path)
        except OSError as e:
            self.say(f"[g4guard] could not write {self.state_path}: {e}")

    # ---- the pieces --------------------------------------------------------
    def _on_signal(self, num, _frame):
        self._signal = num

    def _check_signal(self):
        if self._signal is not None and not self.reason:
            self.reason, self.detail = "signal", signal.Signals(self._signal).name

    def _poll_budget(self, force: bool = False):
        now = time.time()
        if not force and now - self._last_usage < self.a.usage_every:
            return
        self._last_usage = now
        u = self.colab.usage() if self.u0 else None
        if u:
            self.spent = max(0.0, self.u0.balance - u.balance)
            if u.rate > 0:
                self.rate = u.rate
        elif self.t_alloc:  # cannot read the balance: assume the worst known rate since allocation
            self.spent = max(self.spent, (now - self.t_alloc) / 3600.0 * (self.rate or G4_RATE_FALLBACK))
        if self.spent >= self.a.budget and not self.reason:
            self.reason, self.detail = "budget", f"{self.spent:.2f} of {self.a.budget:.2f} units spent"

    def _wait(self, proc: subprocess.Popen, limit: float, what: str) -> int:
        """Wait for a child while still honouring signals and the budget."""
        t0 = time.time()
        while proc.poll() is None:
            self._check_signal()
            self._poll_budget()
            if self.reason or time.time() - t0 > limit:
                proc.kill()
                proc.wait()
                if not self.reason:
                    raise RuntimeError(f"{what} did not finish within {int(limit)} s")
                raise RuntimeError(f"{what} interrupted: {self.reason}")
            time.sleep(min(self.a.tick, 0.5))
        return proc.returncode

    def _ensure_key(self):
        key = Path(self.a.key)
        if key.exists():
            return
        key.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(["ssh-keygen", "-q", "-t", "ed25519", "-N", "", "-C", "g4guard", "-f", str(key)], check=True)

    def _arm_deadman(self):
        if self.a.no_deadman:
            return
        rc, out = self.colab.run(
            "exec", "-s", self.a.session, "-f", str(REPO / "remote" / "deadman_kernel.py"),
            "--env", f"G4GUARD_GRACE={int(self.a.deadman_grace)}", "--env", f"G4GUARD_MAX_AGE={int(self.a.deadman_age)}",
            timeout=90)
        if rc == 0 and "g4guard deadman armed" in out:
            self.say("[g4guard] watchdog armed on the VM: it releases the runtime if this machine goes quiet")
        else:
            msg = "[g4guard] WARNING: could not arm the VM-side watchdog; a closed laptop is only caught when it wakes"
            self.say(msg + f"\n{out.strip()[-400:]}")
            if self.a.require_deadman:
                raise RuntimeError("the VM-side watchdog is required (--require-deadman) and did not arm")

    def _provision(self):
        tier = TIERS[self.a.tier]
        repo = self.a.hf_repo or tier["repo"]
        if self.a.provision_cmd is not None:
            argv, stdin = shlex.split(self.a.provision_cmd), subprocess.DEVNULL
            if not argv:
                return
        else:
            env = dict(tier["env"])
            remote_args = [repo, self.a.hf_revision or "main", re.sub(r"[^A-Za-z0-9._-]", "-", repo), str(self.a.ctx),
                           tier["spec_min_p"], model_id(self.a.tier), self.a.maya_ref, str(REMOTE_PORT),
                           " ".join(f"{k}={v}" for k, v in env.items()), "0" if self.a.no_drafter else "1"]
            argv = ssh_base(self.a.colab_bin, self.a.session, self.a.key) + [
                "root@colab", "bash -s -- " + shlex.join(remote_args)]
            stdin = open(REPO / "remote" / "provision.sh", "rb")
        try:
            for attempt in (1, 2, 3):
                if hasattr(stdin, "seek"):
                    stdin.seek(0)
                p = subprocess.Popen(argv, stdin=stdin, stdout=sys.stderr, stderr=sys.stderr)
                rc = self._wait(p, self.a.start_timeout, "building and loading the model")
                if rc == 0:
                    return
                if rc == 42 or attempt == 3 or self.a.provision_cmd is not None:
                    raise RuntimeError(f"provisioning failed (exit {rc})")
                self.say(f"[g4guard] the connection to the VM dropped (exit {rc}); the build resumes where it was")
                time.sleep(5 * attempt)
        finally:
            if hasattr(stdin, "close"):
                stdin.close()

    def _tunnel_argv(self, port: int) -> list[str]:
        if self.a.tunnel_cmd is not None:
            return [part.replace("{port}", str(port)) for part in shlex.split(self.a.tunnel_cmd)]
        return ssh_base(self.a.colab_bin, self.a.session, self.a.key) + [
            "-o", "ExitOnForwardFailure=yes", "-L", f"127.0.0.1:{port}:127.0.0.1:{REMOTE_PORT}",
            "root@colab", HEARTBEAT_LOOP]

    def _open_tunnel(self, limit: float) -> int | None:
        """Start a tunnel on a fresh port and wait for a real 200. Returns the port, or None."""
        if self.tunnel:
            self.tunnel.stop()
        port = free_port()
        self.tunnel = Tunnel(self._tunnel_argv(port), self.tunnel_log)
        try:
            self.tunnel.start()
        except OSError as e:
            self.say(f"[g4guard] could not start the tunnel: {e}")
            return None
        t0 = time.time()
        while time.time() - t0 < limit:
            self._check_signal()
            if self.reason:
                return None
            if not self.tunnel.alive():
                return None
            if probe(port, timeout=3) == "ok":
                return port
            time.sleep(min(self.a.tick, 1.0))
        return None

    # ---- the run -----------------------------------------------------------
    def start(self):
        a = self.a
        self.u0 = self.colab.usage()
        if self.u0 is None:
            raise RuntimeError("could not read `colab usage`; refusing to start a paid session blind "
                               "(run `colab usage` yourself: the first call opens a Google sign-in)")
        self.say(f"[g4guard] before: {self.u0.line(self.rate)}")
        if self.u0.balance <= 0:
            raise RuntimeError("the account has no compute units; nothing was started")
        if self.u0.balance < a.budget:
            self.say(f"[g4guard] the balance is below the budget; the budget is now {self.u0.balance:.2f} units")
            a.budget = self.u0.balance
        present = self.colab.session_present()
        if present is None:
            raise RuntimeError("could not read the server's session list; nothing was started")
        self.allocated = True  # from here on, every exit path goes through the verified stop
        self.t_alloc = time.time()
        if present:
            self.say(f"[g4guard] session '{a.session}' is already running; reusing it (it has been burning units)")
        else:
            self.say(f"[g4guard] asking Colab for a G4 runtime as session '{a.session}'")
            self.colab.new_g4(wait_for_capacity=a.capacity_wait)
        self.write_state("starting")
        if a.tunnel_cmd is None or a.provision_cmd is None:
            self._ensure_key()
        self._arm_deadman()
        self._provision()
        port = self._open_tunnel(a.ready_timeout)
        if port is None:
            raise RuntimeError(f"the model server never answered 200 on /v1/models (see {self.tunnel_log})")
        self.proxy = Proxy(a.port, port)
        self.proxy.start()
        self.say(f"[g4guard] ready: http://127.0.0.1:{self.proxy.port}/v1  model {model_id(a.tier)}  "
                 f"(stops after {int(a.idle)} s idle or {a.budget:.1f} units)")
        self.write_state("running", base_url=f"http://127.0.0.1:{self.proxy.port}/v1")
        if self.client_argv:
            env = os.environ.copy()
            env["G4GUARD_BASE_URL"] = f"http://127.0.0.1:{self.proxy.port}/v1"
            env["G4GUARD_MODEL"] = model_id(a.tier)
            self.client = subprocess.Popen(self.client_argv, env=env)

    def watch(self):
        a, strikes, remade = self.a, 0, 0
        next_probe = time.time() + a.probe_every
        while not self.reason:
            time.sleep(a.tick)
            self._check_signal()
            if self.reason:
                break
            if self.client is not None and self.client.poll() is not None:
                self.reason, self.detail = "client_exit", f"client exited {self.client.returncode}"
                break
            idle = self.proxy.activity.idle_for()
            if idle >= a.idle:
                self.reason, self.detail = "idle", f"no request for {int(idle)} s"
                break
            self._poll_budget()
            if self.reason or time.time() < next_probe:
                continue
            next_probe = time.time() + a.probe_every
            state = probe(self.proxy.httpd.upstream_port) if self.tunnel.alive() else "refused"
            if state == "ok" or (state == "timeout" and self.proxy.activity.inflight):
                strikes = 0  # a busy server may answer slowly; that is not a dead tunnel
                continue
            strikes += 1
            if self.tunnel.alive() and strikes < 3:
                continue
            port = None
            while port is None and remade < a.tunnel_retries and not self.reason:
                remade += 1
                self.say(f"[g4guard] the tunnel is down; re-making it (try {remade} of {a.tunnel_retries})")
                port = self._open_tunnel(a.remake_timeout)
            if port is None:
                if not self.reason:
                    self.reason, self.detail = "tunnel_lost", f"tunnel could not be re-made in {remade} tries"
                break
            self.proxy.set_upstream(port)
            strikes = 0
            self.say("[g4guard] the tunnel is back")

    def teardown(self) -> int:
        a = self.a
        for s in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
            signal.signal(s, signal.SIG_IGN)  # nothing may interrupt the stop
        self.say(f"[g4guard] stopping: {self.reason} ({self.detail})")
        if self.client is not None and self.client.poll() is None:
            self.client.terminate()
            try:
                self.client.wait(timeout=10)
            except subprocess.TimeoutExpired:
                self.client.kill()
        if self.proxy:
            self.proxy.stop()
        if self.tunnel:
            self.tunnel.stop()
        if not self.allocated:
            self.write_state("not_started")
            return EXIT_START
        ok, how = self.colab.stop_verified(tries=a.stop_tries, backoff=tuple(a.stop_backoff))
        u1 = self.colab.usage()
        if u1 and self.u0:
            self.spent = max(0.0, self.u0.balance - u1.balance)
            self.say(f"[g4guard] after: {u1.line(a.rate)}")
            self.say(f"[g4guard] this session spent {self.spent:.2f} units, about "
                     f"{self.spent / (a.rate or G4_RATE_FALLBACK) * 60:.0f} minutes of G4")
        else:
            self.say("[g4guard] could not read `colab usage` after the stop")
        if ok:
            self.say(f"[g4guard] stopped and verified: {how}")
            self.write_state("stopped", spent=self.spent)
            return {"start_failed": EXIT_START, "tunnel_lost": EXIT_TUNNEL}.get(self.reason, EXIT_OK)
        msg = (f"Colab session '{a.session}' may STILL BE RUNNING and burning about "
               f"{self.rate or G4_RATE_FALLBACK:.1f} units an hour. The stop could not be verified: {how}. "
               f"Stop it by hand: `colab stop -s {a.session}`, then check `colab sessions`, "
               f"or open https://colab.research.google.com and use Runtime > Manage sessions.")
        self.say("[g4guard] !!! " + msg)
        self.write_state("STOP_UNVERIFIED", spent=self.spent, how=how)
        run_hook(a.on_stop_fail, msg, self.say)
        return EXIT_UNVERIFIED

    def run(self) -> int:
        for s in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
            signal.signal(s, self._on_signal)
        try:
            self.start()
            self.watch()
        except (AllocationError, RuntimeError, OSError, subprocess.SubprocessError) as e:
            if not self.reason or self.reason not in ("signal", "budget"):
                self.reason, self.detail = "start_failed", str(e)
        except BaseException as e:  # a bug in the guard must still stop the paid session
            self.reason, self.detail = "start_failed", f"guard error: {type(e).__name__}: {e}"
        return self.teardown()


def run_hook(command: str | None, message: str, say) -> bool:
    """Run the page hook with the message as its last argument. A failing hook is said out loud."""
    if not command:
        say("[g4guard] no --on-stop-fail hook is set, so nobody was paged")
        return False
    try:
        rc = subprocess.run([*shlex.split(command), message], timeout=60).returncode
    except (OSError, subprocess.TimeoutExpired, ValueError) as e:
        say(f"[g4guard] the page hook itself failed: {e}")
        return False
    if rc != 0:
        say(f"[g4guard] the page hook exited {rc}")
    return rc == 0


def build_parser() -> argparse.ArgumentParser:
    home = os.path.expanduser("~")
    p = argparse.ArgumentParser(prog="g4guard", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("command", choices=["run", "stop", "usage", "status"])
    p.add_argument("tier", nargs="?", choices=sorted(TIERS), default=DEFAULT_TIER,
                   help="bits per weight of the model build (default %(default)s)")
    p.add_argument("--session", "-s", default="g4guard")
    p.add_argument("--port", type=int, default=18100, help="local port clients use (default %(default)s)")
    p.add_argument("--idle", type=duration, default=duration("10m"), help="stop after this long with no POST (10m)")
    p.add_argument("--budget", type=float, default=30.0, help="stop after this many compute units (default 30, about 3 h)")
    p.add_argument("--ctx", type=int, default=131072, choices=[131072, 262144])
    p.add_argument("--on-stop-fail", default=os.environ.get("G4GUARD_ON_STOP_FAIL"),
                   help="command run with one message argument when a stop cannot be verified")
    p.add_argument("--colab-bin", default=os.environ.get("COLAB_BIN") or os.path.join(home, ".local", "bin", "colab"))
    p.add_argument("--key", default=os.environ.get("COLAB_SSH_KEY") or os.path.join(home, ".ssh", "id_ed25519_colab"))
    p.add_argument("--hf-repo", help="another EXL3 build, for example turboderp/GLM-5.3-Flash-exl3")
    p.add_argument("--hf-revision", help="branch or commit of --hf-repo")
    p.add_argument("--maya-ref", default=MAYA_REF, help="Project Maya tag to build (default %(default)s)")
    p.add_argument("--no-drafter", action="store_true", help="plain decoding, without the DFlash2 drafter")
    p.add_argument("--rate", type=float, default=G4_RATE_FALLBACK, help="units/hour assumed when usage is unreadable")
    p.add_argument("--no-deadman", action="store_true")
    p.add_argument("--require-deadman", action="store_true")
    p.add_argument("--deadman-grace", type=duration, default=duration("60m"))
    p.add_argument("--deadman-age", type=duration, default=duration("10m"))
    p.add_argument("--start-timeout", type=duration, default=duration("50m"))
    p.add_argument("--ready-timeout", type=duration, default=duration("3m"))
    p.add_argument("--remake-timeout", type=duration, default=duration("60s"))
    p.add_argument("--capacity-wait", type=duration, default=duration("15m"))
    p.add_argument("--tunnel-retries", type=int, default=3)
    p.add_argument("--usage-every", type=duration, default=duration("2m"))
    p.add_argument("--probe-every", type=duration, default=duration("15s"))
    p.add_argument("--tick", type=float, default=1.0)
    p.add_argument("--stop-tries", type=int, default=3)
    p.add_argument("--stop-backoff", type=float, nargs="+", default=[2, 5, 10])
    p.add_argument("--tunnel-cmd", help="bring your own tunnel; {port} is the local port it must serve")
    p.add_argument("--provision-cmd", help="bring your own provisioning command ('' to skip)")
    return p


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    client: list[str] = []
    if "--" in argv:
        i = argv.index("--")
        argv, client = argv[:i], argv[i + 1:]
    a = build_parser().parse_args(argv)
    colab = Colab(a.colab_bin, a.session)
    if a.command == "usage":
        u = colab.usage()
        print(u.line(a.rate) if u else "could not read `colab usage`")
        return 0 if u else 1
    if a.command == "status":
        path = state_dir() / f"{a.session}.json"
        print(path.read_text() if path.exists() else f"no record for session '{a.session}'")
        present = colab.session_present()
        print({True: "server: session is RUNNING", False: "server: no such session",
               None: "server: could not read the session list"}[present])
        return 0 if present is False else 1
    if a.command == "stop":
        ok, how = colab.stop_verified(tries=a.stop_tries, backoff=tuple(a.stop_backoff))
        print(("stopped and verified: " if ok else "STOP NOT VERIFIED: ") + how, file=sys.stderr)
        if not ok:
            run_hook(a.on_stop_fail, f"Colab session '{a.session}' could not be stopped: {how}",
                     lambda m: print(m, file=sys.stderr))
        return EXIT_OK if ok else EXIT_UNVERIFIED
    lock = state_dir() / f"{a.session}.json"
    if lock.exists():
        try:
            old = json.loads(lock.read_text())
            if old.get("status") in ("starting", "running") and old.get("pid") != os.getpid():
                os.kill(int(old["pid"]), 0)
                print(f"g4guard: another guard (pid {old['pid']}) already runs session '{a.session}'", file=sys.stderr)
                return 1
        except (OSError, ValueError, KeyError, TypeError):
            pass  # the old guard is gone; carry on
    return Guard(a, client).run()


if __name__ == "__main__":
    raise SystemExit(main())
