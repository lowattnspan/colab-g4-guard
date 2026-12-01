# colab-g4-guard

Run a big open model on Google Colab's G4 runtime (one NVIDIA RTX PRO 6000 Blackwell, 96 GB, with 176 GB of RAM), and be sure the meter stops when you do.

**Credit first.** The idea of serving GLM-5.3-Flash from a Colab G4 runtime, the build flags and the server settings come from [Alexey Fateev's launcher](https://github.com/alesha-pro/tools/tree/main/colab-g4-glm53) (MIT). The engine is [Project Maya](https://github.com/mw00/project-maya) (MIT). The weights are [MikeRoz's EXL3 builds](https://huggingface.co/MikeRoz/GLM-5.3-Flash-Uncensored-2.51bpw-h6-exl3) of Z.ai's [GLM-5.3-Flash](https://huggingface.co/zai-org/GLM-5.3-Flash) (MIT). This repo is a separate program written around the same recipe, and it exists for one reason, which is the next section.

**Status, said plainly.** Every stop path below is tested against a fake `colab` binary and a fake model server (34 tests, no GPU needed). It has **not yet been run against a live G4 runtime**. The parts that only a live run can prove are marked "not yet run live".

## Why a guard

A G4 session costs about 10 compute units an hour, and it costs that whether or not anyone is talking to the model. A Google AI Pro month comes with 200 units in the US plan table, so one forgotten session is the whole month gone by the next evening.

Reading Google's `colab` CLI (0.8.0) turned up something worse than forgetting. `colab stop` can exit 0 without stopping anything:

- If its local state file has lost the session, it prints `Session 'x' not found.` and exits 0, while the server keeps the runtime.
- It swallows every error from the runtime shutdown call.

So a script that runs `colab stop || true` and prints a goodbye has proved nothing. This guard treats a stop as done only when the server's own session list no longer shows the session. If it cannot prove that after three tries, it exits 3 and runs your page hook.

## What it does

```
g4guard run [2.51|3.05|4.05] [options] [-- your client command]
```

It reads `colab usage`, allocates the G4 runtime, builds the engine and loads the model on the VM, opens a tunnel, waits for a real `200` from `/v1/models`, and serves an OpenAI- and Anthropic-compatible endpoint at `http://127.0.0.1:18100/v1`. Then it watches, and stops the session when the first of these happens:

| Reason | What triggers it | Exit code |
|---|---|---|
| `client_exit` | the command after `--` exited | 0 |
| `idle` | no POST request for `--idle` (default 10 minutes) | 0 |
| `budget` | the session spent `--budget` units (default 30, about 3 hours) | 0 |
| `signal` | Ctrl-C, SIGTERM, SIGHUP | 0 |
| `tunnel_lost` | the tunnel died and three attempts to re-make it failed | 4 |
| `start_failed` | allocation, the build, or first readiness failed | 2 |
| any of the above, **and the stop could not be verified** | | **3**, and the page hook runs |

Before and after, it prints the balance as units and as hours of G4, and what the session spent.

A few details that matter:

- **Idle is measured, not guessed.** Clients talk to a small local proxy, and the proxy talks to the tunnel. Only POST requests count as work, so a client that polls `GET /v1/models` cannot keep a paid GPU alive. A request that is still running is never idle.
- **A sleeping laptop counts as idle.** The idle clock is wall-clock time, so a machine that wakes after an hour stops the session at once.
- **The VM can stop itself.** The guard sends a heartbeat down the tunnel every 20 seconds. A watchdog thread in the Colab kernel releases the runtime if the heartbeat goes quiet for 10 minutes, which covers a closed lid, a killed guard and a dead network. *(Not yet run live. The timing rule is unit-tested; the release call is Colab's `google.colab.runtime.unassign()`.)*
- **If the balance cannot be read, it assumes the worst.** Spending is then estimated from the clock at the last known rate, and the budget still applies.
- **It refuses to start blind.** No readable balance, zero units, or an unreadable session list means nothing is allocated.
- **Hard refusals are not retried.** "Not entitled", quota and auth errors fail at once; only capacity errors are retried, with spacing.

## Which build

| Build | Size | Notes |
|---|---|---|
| `4.05` (default) | 153.8 GiB | Closest to full quality. Others report 55 to 75 tokens a second. Sets the two engine variables from [Maya issue 1401](https://github.com/mw00/project-maya/issues/1401), without which the drafter is slower than plain decoding at this size. |
| `3.05` | | In between. |
| `2.51` | 98.1 GiB | The fast one (about 102 tokens a second claimed). Nobody has published a tool-call test at this size. |

The default is the larger build on purpose: the headline speed belongs to a squeeze level whose tool calling has not been measured. `bench/toolbench.py` is here to measure it. `--hf-repo` and `--hf-revision` load another EXL3 build, for example the official `turboderp/GLM-5.3-Flash-exl3`.

The engine is pinned to Maya `v1.1.89`. Releases before `v1.1.81` have a tool-call loop bug ([issue 1220](https://github.com/mw00/project-maya/issues/1220)).

**The DFlash2 drafter is CC BY-NC-ND**, which means non-commercial use only. This repo does not contain or redistribute it; the VM downloads it from its author's page at run time. `--no-drafter` runs without it.

## What you need

- A Google account with Colab compute units and access to the G4 runtime. Check this yourself before paying: Google's last public statement (August 2026) said G4 was for Colab Pro+ "for the time being", and at least one user has since measured G4 on a Google AI Pro account. Free trials of Google One plans carry no Colab units. If your account is refused, `g4guard` says so within a minute and allocates nothing.
- Google's [`colab` CLI](https://github.com/googlecolab/google-colab-cli) at `~/.local/bin/colab` (or `--colab-bin`). macOS or Linux; that CLI has no Windows support.
- Python 3.10 or newer and OpenSSH. No Python packages.

## Use

```sh
bin/g4guard usage                      # balance in units and hours; spends nothing
bin/g4guard run 4.05 -- my-agent       # stops when my-agent exits
bin/g4guard run 2.51 --idle 5m --budget 10
bin/g4guard status                     # the last record, and what the server says now
bin/g4guard stop                       # verified stop, from any terminal
```

The client gets `G4GUARD_BASE_URL` and `G4GUARD_MODEL` in its environment. Set a page hook so a failed stop reaches a human:

```sh
export G4GUARD_ON_STOP_FAIL="/path/to/notify --urgent"   # the message is passed as the last argument
```

Paths with spaces are fine everywhere, including `$HOME`.

### With the pi coding agent

`bin/pfc-colab [2.51|3.05|4.05] [-- pi arguments]` registers a `colab-g4` provider in pi's `models.json` and `settings.json` (a dated backup of each is made before the first change), runs pi against the guarded endpoint, and stops the session when pi exits. Twenty hours a month is a burst tool. Do not schedule it.

## Measuring a build

```sh
python3 bench/toolbench.py --base-url http://127.0.0.1:18100/v1 \
  --model glm-5.3-flash-uncensored-4.05bpw --label 4.05 --out results-4.05.json
```

It runs 14 single-turn tool-call cases and one long agent session: a chain of 45 files where each file names the next, so the task only finishes if the model keeps its place for about 47 turns. It reports malformed calls (broken JSON, a tool that was not offered, arguments that break the schema) apart from well-formed wrong calls and repeated calls, plus tokens a second. It is a small suite written for this repo, good for comparing two builds of one model under the same conditions and not for ranking models.

## Tests

```sh
python3 -m unittest discover -s tests
```

About 45 seconds. The tests cover: a clean client exit; idle stop, with POSTs keeping it alive and GETs not; a long request not counting as idle; budget stop, with and without a readable balance; signals, including during the build; streaming; a tunnel that dies and comes back on the same URL; a tunnel that dies for good; a refused GPU; an empty balance; a failed build; a server that never becomes ready; a port already in use; a second guard on the same session; and five kinds of failed stop, including `colab stop` exiting 0 while the session lives.

## Limits

- Not yet run on a live G4 runtime. Until it has been, treat the build script and the VM watchdog as unproven.
- A guard killed with `SIGKILL` cannot stop anything. The VM watchdog is the answer to that, and `g4guard status` will show the truth.
- The budget is read from the account balance, so another session on the same account also counts against it. That errs toward stopping early.
- The local endpoint has no authentication. It listens on 127.0.0.1 only.

## License

MIT. See `LICENSE`.
