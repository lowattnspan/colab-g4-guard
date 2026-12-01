"""`pfc colab`: run the pi coding agent against the guarded Colab G4 model.

  pfc colab [2.51|3.05|4.05] [guard options] [-- pi arguments]
  pfc colab stop | usage | status

It adds (or checks) one provider block in pi's models.json and the model ids in
settings.json, backing each file up with a dated copy before the first change,
then hands over to the guard with pi as the client. When pi exits, the Colab
session is stopped and the stop is verified.

This lane is a burst tool: a Google AI Pro month is about 20 hours of G4. Do not
put it on a schedule.
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

from .guard import DEFAULT_TIER, TIERS, main as guard_main, model_id

PROVIDER = "colab-g4"


def provider_block(port: int, ctx: int) -> dict:
    return {
        "name": "Colab G4 (guarded, GLM-5.3-Flash uncensored)",
        "baseUrl": f"http://127.0.0.1:{port}/v1",
        "api": "openai-completions",
        "apiKey": "local",
        "compat": {"supportsDeveloperRole": False, "supportsReasoningEffort": False},
        "models": [{
            "id": model_id(t), "name": f"GLM-5.3-Flash uncensored {t} bpw (Colab G4)", "input": ["text"],
            "reasoning": False, "contextWindow": ctx, "maxTokens": 8192,
            "cost": {"input": 0, "output": 0, "cacheRead": 0, "cacheWrite": 0},
        } for t in sorted(TIERS)],
    }


def _write_with_backup(path: Path, data: dict) -> Path:
    """Dated backup first, then an atomic replace. A crash leaves the old file whole."""
    backup = path.with_name(f"{path.name}.bak-{time.strftime('%Y%m%d-%H%M%S')}")
    backup.write_bytes(path.read_bytes())
    tmp = path.with_name(path.name + ".g4guard.tmp")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n")
    os.replace(tmp, path)
    return backup


def register(models_path: Path, settings_path: Path, port: int, ctx: int, say=print) -> list[Path]:
    """Make pi know the provider. Returns the backups it made (none when nothing changed)."""
    backups = []
    models = json.loads(models_path.read_text())  # a broken file must stop us, not be overwritten
    want = provider_block(port, ctx)
    providers = models.setdefault("providers", {})
    if providers.get(PROVIDER) != want:
        providers[PROVIDER] = want
        backups.append(_write_with_backup(models_path, models))
        say(f"[pfc colab] added provider {PROVIDER} to {models_path} (backup {backups[-1].name})")
    settings = json.loads(settings_path.read_text())
    enabled = settings.setdefault("enabledModels", [])
    missing = [f"{PROVIDER}/{model_id(t)}" for t in sorted(TIERS) if f"{PROVIDER}/{model_id(t)}" not in enabled]
    if missing:
        enabled.extend(missing)
        backups.append(_write_with_backup(settings_path, settings))
        say(f"[pfc colab] enabled {len(missing)} model id(s) in {settings_path} (backup {backups[-1].name})")
    return backups


def _value(args: list[str], flag: str, default):
    for i, a in enumerate(args):
        if a == flag and i + 1 < len(args):
            return args[i + 1]
        if a.startswith(flag + "="):
            return a.split("=", 1)[1]
    return default


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] in ("-h", "--help"):
        print(__doc__)
        return 0
    if argv and argv[0] in ("stop", "usage", "status"):
        return guard_main(argv)
    pi_args: list[str] = []
    if "--" in argv:
        i = argv.index("--")
        argv, pi_args = argv[:i], argv[i + 1:]
    tier = argv.pop(0) if argv and argv[0] in TIERS else DEFAULT_TIER
    try:
        port = int(_value(argv, "--port", 18100))
        ctx = int(_value(argv, "--ctx", 131072))
    except ValueError:
        print("pfc colab: --port and --ctx need whole numbers", file=sys.stderr)
        return 1
    if port == 0:
        print("pfc colab: pi needs a fixed port; leave --port alone or give a real one", file=sys.stderr)
        return 1
    agent = Path(os.environ.get("PI_AGENT_DIR") or Path.home() / ".pi" / "agent")
    try:
        register(agent / "models.json", agent / "settings.json", port, ctx,
                 say=lambda m: print(m, file=sys.stderr))
    except (OSError, ValueError) as e:
        print(f"pfc colab: could not register the provider in {agent}: {e}; nothing was started", file=sys.stderr)
        return 1
    mid = model_id(tier)
    pi = os.environ.get("PI_BIN", "pi")
    client = [pi, "--provider", PROVIDER, "--model", mid, "--models", f"{PROVIDER}/{mid}", *pi_args]
    return guard_main(["run", tier, *argv, "--", *client])


if __name__ == "__main__":
    raise SystemExit(main())
