"""End-to-end tests that need no GPU and no Google account.

A fake `colab` binary and a fake model endpoint stand in for the real things, and
everything lives under a folder whose name has spaces in it, on purpose.

  python3 -m unittest discover -s tests -v
"""
import importlib.util
import json
import os
import re
import shlex
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
import unittest
import urllib.request
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from g4guard import core, guard, pi_lane  # noqa: E402


def post(url, body, timeout=10):
    req = urllib.request.Request(url, json.dumps(body).encode(), {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.status, r.read()


class Rig:
    """One temp world: HOME with a space, a fake colab, a control folder for the fake endpoint."""

    def __init__(self):
        self.root = Path(tempfile.mkdtemp(prefix="g4 guard test "))
        self.home = self.root / "home dir"
        self.cdir = self.root / "colab state"
        self.ctl = self.root / "endpoint ctl"
        bindir = self.root / "bin dir"
        for d in (self.home, self.cdir, self.ctl, bindir):
            d.mkdir()
        self.colab = bindir / "colab"
        shutil.copy(REPO / "tests" / "fake_colab", self.colab)
        self.hook_out = self.root / "paged.txt"
        self.hook = bindir / "page hook"
        self.hook.write_text('#!/bin/sh\nprintf "%s" "$1" > "$HOOK_OUT"\n')
        self.hook.chmod(0o755)
        self.knob("exec_mode", "ok")
        self.set_state(balance=200.0, rate_per_s=10.05 / 3600)
        self.env = {**os.environ, "HOME": str(self.home), "FAKE_COLAB_DIR": str(self.cdir),
                    "HOOK_OUT": str(self.hook_out), "PYTHONPATH": str(REPO)}
        self.env.pop("G4GUARD_STATE", None)
        self.env.pop("XDG_STATE_HOME", None)
        self.proc, self.lines, self.base = None, [], None

    def knob(self, name, value):
        (self.cdir / name).write_text(value)

    def set_state(self, **kw):
        path = self.cdir / "state.json"
        s = json.loads(path.read_text()) if path.exists() else {"sessions": {}}
        s.update(kw)
        path.write_text(json.dumps(s))

    def sessions(self):
        return json.loads((self.cdir / "state.json").read_text())["sessions"]

    def calls(self):
        p = self.cdir / "calls.log"
        return p.read_text().splitlines() if p.exists() else []

    def start(self, *extra, client=None, tunnel=True):
        tunnel_cmd = shlex.join([sys.executable, str(REPO / "tests" / "fake_endpoint.py"),
                                 "--port", "{port}", "--dir", str(self.ctl)])
        argv = [sys.executable, "-m", "g4guard", "run", "2.51", "--colab-bin", str(self.colab), "--port", "0",
                "--provision-cmd", "", "--tick", "0.05", "--probe-every", "0.2s", "--usage-every", "0.2s",
                "--idle", "30s", "--stop-backoff", "0.05", "--ready-timeout", "10s", "--remake-timeout", "2s",
                "--capacity-wait", "40s", "--on-stop-fail", shlex.join([str(self.hook)]), *extra]
        if tunnel:
            argv += ["--tunnel-cmd", tunnel_cmd]
        if client:
            argv += ["--", *client]
        self.proc = subprocess.Popen(argv, env=self.env, stderr=subprocess.PIPE, text=True, cwd=str(self.root))
        threading.Thread(target=self._pump, daemon=True).start()
        return self

    def _pump(self):
        for line in self.proc.stderr:
            self.lines.append(line.rstrip())
            m = re.search(r"ready: (http://127\.0\.0\.1:\d+/v1)", line)
            if m:
                self.base = m.group(1)

    def wait_ready(self, timeout=15):
        t0 = time.time()
        while self.base is None and time.time() - t0 < timeout and self.proc.poll() is None:
            time.sleep(0.02)
        if self.base is None:
            raise AssertionError("guard never became ready:\n" + "\n".join(self.lines))
        return self.base

    def wait_exit(self, timeout=30):
        try:
            rc = self.proc.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            self.proc.kill()
            raise AssertionError("guard did not exit:\n" + "\n".join(self.lines))
        time.sleep(0.1)
        return rc

    def text(self):
        return "\n".join(self.lines)

    def close(self):
        if self.proc:
            if self.proc.poll() is None:
                self.proc.kill()
            self.proc.wait()
            self.proc.stderr.close()
        subprocess.run(["pkill", "-f", str(self.ctl)], check=False)
        shutil.rmtree(self.root, ignore_errors=True)


class GuardCase(unittest.TestCase):
    def setUp(self):
        self.rig = Rig()
        self.addCleanup(self.rig.close)

    def assertStopped(self, rc, want_rc, reason):
        self.assertEqual(rc, want_rc, self.rig.text())
        self.assertIn(f"stopping: {reason}", self.rig.text())
        self.assertEqual(self.rig.sessions(), {}, "the fake Colab still has a session")
        self.assertIn("stopped and verified", self.rig.text())


class StopReasons(GuardCase):
    def test_client_exit_stops_and_reports_usage(self):
        code = "import os,urllib.request;print(urllib.request.urlopen(os.environ['G4GUARD_BASE_URL']+'/models').status)"
        rc = self.rig.start(client=[sys.executable, "-c", code]).wait_exit()
        self.assertStopped(rc, 0, "client_exit")
        text = self.rig.text()
        self.assertRegex(text, r"before: 200\.00 units left, about 19\.9 hours")
        self.assertRegex(text, r"after: \d+\.\d\d units left")
        self.assertIn("this session spent", text)
        self.assertIn("watchdog armed", text)
        self.assertTrue(any(c.startswith("new -s g4guard --gpu G4") for c in self.rig.calls()))

    def test_idle_stop_and_requests_keep_it_alive(self):
        self.rig.start("--idle", "1.5s")
        base = self.rig.wait_ready()
        t0 = time.time()
        while time.time() - t0 < 2.5:  # GETs must not count; POSTs must
            self.assertEqual(post(base + "/chat/completions", {"messages": []})[0], 200)
            urllib.request.urlopen(base + "/models").read()
            time.sleep(0.3)
        self.assertIsNone(self.rig.proc.poll(), "it stopped while requests were arriving")
        t1 = time.time()
        while self.rig.proc.poll() is None and time.time() - t1 < 1.0:  # only GETs now
            try:
                urllib.request.urlopen(base + "/models", timeout=1).read()
            except OSError:
                break
            time.sleep(0.1)
        rc = self.rig.wait_exit()
        self.assertStopped(rc, 0, "idle")
        self.assertGreaterEqual(time.time() - t0, 3.9)

    def test_a_long_request_is_not_idle(self):
        self.rig.start("--idle", "1s")
        base = self.rig.wait_ready()
        status, _ = post(base + "/chat/completions", {"messages": [], "sleep": 2.5})
        self.assertEqual(status, 200, "the session was stopped under a running request")
        self.assertStopped(self.rig.wait_exit(), 0, "idle")

    def test_budget_stop(self):
        self.rig.set_state(rate_per_s=2.0)
        rc = self.rig.start("--budget", "3").wait_exit()
        self.assertStopped(rc, 0, "budget")
        self.assertRegex(self.rig.text(), r"budget \(\d+\.\d\d of 3\.00 units spent\)")

    def test_budget_still_enforced_when_usage_goes_dark(self):
        self.rig.start("--budget", "2", "--rate", "7200")  # 2 units a second if we have to guess
        self.rig.wait_ready()
        self.rig.knob("usage_mode", "fail")
        self.assertStopped(self.rig.wait_exit(), 0, "budget")

    def test_signal_stops(self):
        self.rig.start()
        self.rig.wait_ready()
        self.rig.proc.send_signal(signal.SIGTERM)
        self.assertStopped(self.rig.wait_exit(), 0, "signal")

    def test_streaming_passes_through(self):
        self.rig.start()
        base = self.rig.wait_ready()
        status, body = post(base + "/chat/completions", {"messages": [], "stream": True})
        self.assertEqual(status, 200)
        self.assertEqual(body.count(b"data: "), 4)
        self.assertTrue(body.rstrip().endswith(b"[DONE]"))
        self.rig.proc.send_signal(signal.SIGINT)
        self.assertStopped(self.rig.wait_exit(), 0, "signal")


class FailedStops(GuardCase):
    def run_until_stop(self, mode):
        self.rig.start()
        self.rig.wait_ready()
        self.rig.knob("stop_mode", mode)
        self.rig.proc.send_signal(signal.SIGTERM)
        return self.rig.wait_exit()

    def check_unverified(self, rc):
        self.assertEqual(rc, 3, self.rig.text())
        self.assertIn("may STILL BE RUNNING", self.rig.text())
        self.assertNotIn("stopped and verified", self.rig.text())
        self.assertTrue(self.rig.hook_out.exists(), "the page hook did not run")
        self.assertIn("colab stop -s g4guard", self.rig.hook_out.read_text())
        self.assertEqual(sum(c.startswith("stop ") for c in self.rig.calls()), 3, "it should try three times")
        state = json.loads((self.rig.home / ".local/state/g4guard/g4guard.json").read_text())
        self.assertEqual(state["status"], "STOP_UNVERIFIED")

    def test_stop_command_fails(self):
        self.check_unverified(self.run_until_stop("fail"))

    def test_stop_says_ok_but_session_lives(self):
        """colab-cli swallows shutdown errors and still exits 0. Exit 0 is not proof."""
        self.check_unverified(self.run_until_stop("lie"))

    def test_stop_says_not_found_but_server_has_an_orphan(self):
        self.check_unverified(self.run_until_stop("forget"))

    def test_stop_cannot_be_checked(self):
        self.rig.start()
        self.rig.wait_ready()
        self.rig.knob("sessions_mode", "fail")
        self.rig.proc.send_signal(signal.SIGTERM)
        self.assertEqual(self.rig.wait_exit(), 3, self.rig.text())
        self.assertTrue(self.rig.hook_out.exists())

    def test_stop_recovers_on_second_try(self):
        self.rig.start("--stop-backoff", "1.0")
        self.rig.wait_ready()
        self.rig.knob("stop_mode", "fail")
        self.rig.proc.send_signal(signal.SIGTERM)
        time.sleep(0.6)
        self.rig.knob("stop_mode", "ok")
        self.assertStopped(self.rig.wait_exit(), 0, "signal")
        self.assertFalse(self.rig.hook_out.exists())

    def test_standalone_stop_command(self):
        self.rig.set_state(sessions={"g4guard": {"endpoint": "gpu-x", "t0": time.time()}})
        self.rig.knob("stop_mode", "lie")
        cmd = [sys.executable, "-m", "g4guard", "stop", "--colab-bin", str(self.rig.colab), "--stop-backoff", "0.05",
               "--on-stop-fail", shlex.join([str(self.rig.hook)])]
        self.assertEqual(subprocess.run(cmd, env=self.rig.env, capture_output=True).returncode, 3)
        self.assertTrue(self.rig.hook_out.exists())
        self.rig.knob("stop_mode", "ok")
        self.assertEqual(subprocess.run(cmd, env=self.rig.env, capture_output=True).returncode, 0)
        self.assertEqual(self.rig.sessions(), {})


class TunnelLoss(GuardCase):
    def test_tunnel_dies_and_is_remade(self):
        self.rig.start()
        base = self.rig.wait_ready()
        (self.rig.ctl / "die").write_text("")
        t0 = time.time()
        while "the tunnel is back" not in self.rig.text() and time.time() - t0 < 10:
            time.sleep(0.05)
        self.assertIn("the tunnel is back", self.rig.text())
        self.assertEqual(post(base + "/chat/completions", {"messages": []})[0], 200, "same URL must work again")
        self.rig.proc.send_signal(signal.SIGTERM)
        self.assertStopped(self.rig.wait_exit(), 0, "signal")

    def test_tunnel_dies_for_good(self):
        self.rig.start()
        self.rig.wait_ready()
        (self.rig.ctl / "refuse").write_text("")
        (self.rig.ctl / "die").write_text("")
        self.assertStopped(self.rig.wait_exit(), 4, "tunnel_lost")
        self.assertIn("try 3 of 3", self.rig.text())


class StartFailures(GuardCase):
    def test_colab_refuses_the_gpu(self):
        self.rig.knob("new_mode", "refuse")
        rc = self.rig.start().wait_exit()
        self.assertStopped(rc, 2, "start_failed")
        self.assertIn("not entitled", self.rig.text())
        self.assertEqual(sum(c.startswith("new ") for c in self.rig.calls()), 1, "a hard refusal must not be retried")

    def test_no_units_means_nothing_starts(self):
        self.rig.set_state(balance=0.0)
        rc = self.rig.start().wait_exit()
        self.assertEqual(rc, 2, self.rig.text())
        self.assertIn("no compute units", self.rig.text())
        self.assertFalse(any(c.startswith("new ") for c in self.rig.calls()))

    def test_unreadable_usage_means_nothing_starts(self):
        self.rig.knob("usage_mode", "fail")
        rc = self.rig.start().wait_exit()
        self.assertEqual(rc, 2, self.rig.text())
        self.assertFalse(any(c.startswith("new ") for c in self.rig.calls()))

    def test_provisioning_fails_and_the_session_is_stopped(self):
        rc = self.rig.start("--provision-cmd", "sh -c 'exit 42'").wait_exit()
        self.assertStopped(rc, 2, "start_failed")
        self.assertIn("provisioning failed (exit 42)", self.rig.text())

    def test_server_never_ready_and_the_session_is_stopped(self):
        (self.rig.ctl / "refuse").write_text("")
        rc = self.rig.start().wait_exit()
        self.assertStopped(rc, 2, "start_failed")

    def test_signal_during_provisioning(self):
        self.rig.start("--provision-cmd", "sleep 30")
        t0 = time.time()
        while not self.rig.sessions() and time.time() - t0 < 10:
            time.sleep(0.05)
        time.sleep(0.3)
        self.rig.proc.send_signal(signal.SIGINT)
        rc = self.rig.wait_exit()
        self.assertEqual(rc, 0, self.rig.text())
        self.assertEqual(self.rig.sessions(), {})
        self.assertLess(time.time() - t0, 15)

    def test_second_guard_is_refused(self):
        self.rig.start()
        self.rig.wait_ready()
        again = subprocess.run([sys.executable, "-m", "g4guard", "run", "--colab-bin", str(self.rig.colab)],
                               env=self.rig.env, capture_output=True, text=True)
        self.assertEqual(again.returncode, 1)
        self.assertIn("already runs", again.stderr)
        self.rig.proc.send_signal(signal.SIGTERM)
        self.assertStopped(self.rig.wait_exit(), 0, "signal")

    def test_port_in_use(self):
        import socket
        s = socket.socket()
        s.bind(("127.0.0.1", 0))
        s.listen(1)
        self.addCleanup(s.close)
        rc = self.rig.start("--port", str(s.getsockname()[1])).wait_exit()
        self.assertStopped(rc, 2, "start_failed")


class Units(unittest.TestCase):
    def test_usage_parsing(self):
        u = core.parse_usage("Current balance: 187.42 compute units\nUsage rate: 10.05/hr\nActive assignments: 1")
        self.assertEqual((u.balance, u.rate, u.assignments), (187.42, 10.05, 1))
        self.assertAlmostEqual(u.hours_left(), 18.65, places=2)
        self.assertIsNone(core.parse_usage("Traceback (most recent call last)"))

    def test_ssh_command_survives_spaces_and_percent(self):
        argv = guard.ssh_base("/Users/a b/.local/bin/colab", "my session", "/Users/a b/.ssh/key 100%")
        proxy = next(x for x in argv if x.startswith("ProxyCommand="))[len("ProxyCommand="):]
        self.assertEqual(shlex.split(proxy.replace("%%", "%")),
                         ["/Users/a b/.local/bin/colab", "ssh", "--proxy-mode", "-s", "my session", "-i",
                          "/Users/a b/.ssh/key 100%"])
        self.assertNotRegex(proxy, r"(?<!%)%(?!%)")

    def test_durations(self):
        self.assertEqual([guard.duration(x) for x in ("90s", "10m", "2h", "5")], [90, 600, 7200, 300])

    def test_deadman_rule(self):
        spec = importlib.util.spec_from_file_location("deadman", REPO / "remote" / "deadman_kernel.py")
        dm = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(dm)
        self.assertFalse(dm.expired(now=1000, armed_at=0, beat_mtime=None, grace=3600, max_age=600))
        self.assertTrue(dm.expired(now=3601, armed_at=0, beat_mtime=None, grace=3600, max_age=600))
        self.assertFalse(dm.expired(now=5000, armed_at=0, beat_mtime=4500, grace=3600, max_age=600))
        self.assertTrue(dm.expired(now=5200, armed_at=0, beat_mtime=4500, grace=3600, max_age=600))
        self.assertFalse(dm.expired(now=100, armed_at=50, beat_mtime=10, grace=3600, max_age=600), "a stale old beat")
        clock = iter(range(0, 100000, 30))
        beats = iter([None, 40, 70, 70, 70, 70])
        fired = []
        dm.watch(grace=100, max_age=60, release=lambda: fired.append(1), clock=lambda: next(clock),
                 sleep=lambda s: None, beat=lambda: next(beats))
        self.assertEqual(fired, [1])

    def test_heartbeat_reaches_the_tunnel(self):
        with tempfile.TemporaryDirectory(prefix="hb dir ") as d:
            out = Path(d) / "beats"
            t = guard.Tunnel([sys.executable, "-c",
                              f"import sys\nfor l in sys.stdin: open({str(out)!r},'a').write('b')"],
                             Path(d) / "log", beat=0.1)
            t.start()
            time.sleep(0.8)
            t.stop()
            self.assertGreaterEqual(len(out.read_text()), 3)
            self.assertFalse(t.alive())


class PiLane(unittest.TestCase):
    def test_register_backs_up_and_is_idempotent(self):
        with tempfile.TemporaryDirectory(prefix="pi agent ") as d:
            m, s = Path(d) / "models.json", Path(d) / "settings.json"
            m.write_text(json.dumps({"_note": "keep", "providers": {"pc-ollama": {"name": "x"}}}))
            s.write_text(json.dumps({"defaultModel": "a", "enabledModels": ["pc-ollama/q"]}))
            backups = pi_lane.register(m, s, 18100, 131072, say=lambda _: None)
            self.assertEqual(len(backups), 2)
            self.assertEqual(json.loads(backups[0].read_text())["providers"], {"pc-ollama": {"name": "x"}})
            models, settings = json.loads(m.read_text()), json.loads(s.read_text())
            self.assertEqual(models["_note"], "keep")
            self.assertIn("pc-ollama", models["providers"])
            block = models["providers"]["colab-g4"]
            self.assertEqual(block["baseUrl"], "http://127.0.0.1:18100/v1")
            self.assertEqual([x["id"] for x in block["models"]],
                             [f"glm-5.3-flash-uncensored-{t}bpw" for t in ("2.51", "3.05", "4.05")])
            self.assertEqual(settings["enabledModels"][0], "pc-ollama/q")
            self.assertEqual(len(settings["enabledModels"]), 4)
            self.assertEqual(pi_lane.register(m, s, 18100, 131072, say=lambda _: None), [])
            self.assertEqual(len(list(Path(d).glob("*.bak-*"))), 2)

    def test_broken_json_is_never_overwritten(self):
        with tempfile.TemporaryDirectory() as d:
            m, s = Path(d) / "models.json", Path(d) / "settings.json"
            m.write_text("{ not json")
            s.write_text("{}")
            with self.assertRaises(ValueError):
                pi_lane.register(m, s, 18100, 131072, say=lambda _: None)
            self.assertEqual(m.read_text(), "{ not json")

    def test_lane_runs_pi_then_stops(self):
        rig = Rig()
        self.addCleanup(rig.close)
        agent = rig.home / ".pi" / "agent"
        agent.mkdir(parents=True)
        (agent / "models.json").write_text('{"providers": {}}')
        (agent / "settings.json").write_text('{"enabledModels": []}')
        fake_pi = rig.root / "bin dir" / "pi"
        fake_pi.write_text('#!/bin/sh\nprintf "%s\\n" "$@" > "$HOME/pi args"\n')
        fake_pi.chmod(0o755)
        tunnel = shlex.join([sys.executable, str(REPO / "tests" / "fake_endpoint.py"), "--port", "{port}"])
        port = guard.free_port()
        p = subprocess.run(
            [str(REPO / "bin" / "pfc-colab"), "2.51", "--port", str(port), "--colab-bin", str(rig.colab),
             "--tunnel-cmd", tunnel, "--provision-cmd", "", "--tick", "0.05", "--stop-backoff", "0.05",
             "--", "--print", "hello there"],
            env={**rig.env, "PI_BIN": str(fake_pi), "PYTHONPATH": ""}, capture_output=True, text=True,
            cwd=str(rig.root), timeout=40)
        self.assertEqual(p.returncode, 0, p.stderr)
        self.assertEqual((rig.home / "pi args").read_text().splitlines(),
                         ["--provider", "colab-g4", "--model", "glm-5.3-flash-uncensored-2.51bpw", "--models",
                          "colab-g4/glm-5.3-flash-uncensored-2.51bpw", "--print", "hello there"])
        self.assertEqual(rig.sessions(), {})
        self.assertIn(f":{port}/v1", (agent / "models.json").read_text())


class Bench(unittest.TestCase):
    def run_bench(self, malform):
        ctl = tempfile.mkdtemp(prefix="bench ctl ")
        self.addCleanup(shutil.rmtree, ctl, True)
        if malform:
            (Path(ctl) / "malform").write_text("")
        port = guard.free_port()
        srv = subprocess.Popen([sys.executable, str(REPO / "tests" / "fake_endpoint.py"), "--port", str(port), "--dir", ctl])
        self.addCleanup(lambda: (srv.kill(), srv.wait()))
        for _ in range(100):
            if guard.probe(port, 1) == "ok":
                break
            time.sleep(0.05)
        out = subprocess.run([sys.executable, str(REPO / "bench" / "toolbench.py"), "--base-url",
                              f"http://127.0.0.1:{port}/v1", "--model", "fake", "--only", "session", "--turns", "80"],
                             capture_output=True, text=True, timeout=60)
        self.assertEqual(out.returncode, 0, out.stderr)
        return json.loads(out.stdout)["session"]

    def test_session_counts_a_clean_run(self):
        s = self.run_bench(False)
        self.assertEqual((s["malformed"], s["repeated"], s["files_read"], s["correct"], s["ended"]),
                         (0, 0, 45, True, "submitted"))
        self.assertEqual(s["turns"], 46)
        self.assertIsNotNone(s["tokens_per_second"])

    def test_session_counts_malformed_calls(self):
        s = self.run_bench(True)
        self.assertGreaterEqual(s["malformed"], 9)
        self.assertEqual(s["calls"], 46 + s["malformed"])
        self.assertTrue(s["correct"])

    def test_schema_checker(self):
        spec = importlib.util.spec_from_file_location("toolbench", REPO / "bench" / "toolbench.py")
        tb = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(tb)
        call = lambda name, args: {"function": {"name": name, "arguments": args}}  # noqa: E731
        self.assertEqual(tb.check_call(call("get_weather", '{"city": "Oslo", "unit": "f"}'), tb.ALL)[1], [])
        self.assertTrue(tb.check_call(call("get_weather", '{"city": "Oslo", "unit": "kelvin"}'), tb.ALL)[1])
        self.assertTrue(tb.check_call(call("get_weather", '{"city": "Oslo"'), tb.ALL)[1])
        self.assertTrue(tb.check_call(call("search", '{"query": "x", "limit": "3"}'), tb.ALL)[1])
        self.assertTrue(tb.check_call(call("search", '{"limit": 3}'), tb.ALL)[1])
        self.assertTrue(tb.check_call(call("delete_everything", "{}"), tb.ALL)[1])
        self.assertTrue(tb.check_call(call("read_file", '{"path": "a"}'), ["calculator"])[1])
        self.assertEqual(len(tb.SUITE), 14)


if __name__ == "__main__":
    unittest.main()
