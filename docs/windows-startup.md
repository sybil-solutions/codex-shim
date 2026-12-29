# Windows startup, recovery, and verification

This guide documents one opt-in way to start `codex-shim` at interactive
Windows logon, how to inspect and recover from port conflicts or stale keys,
how to disable and roll back cleanly, and how to separate `app-server` checks
from Codex Desktop GUI checks.

> **Scope note:** This guide adds no CLI automation and does not cover Windows
> Desktop picker patching. Picker patching is kept separate (see PR #50 and the
> macOS-only note on `patch-app` in [`README.md`](../README.md)).

> **Impact of a stopped shim:** While `~/.codex/config.toml` points at the
> local shim provider (`http://127.0.0.1:<port>/v1`), a stopped or failed shim
> interrupts **both BYOK and ChatGPT passthrough requests** until the shim is
> restarted or disabled with `codex-shim disable`.

---

## Verified environment and status

Verified on an isolated loopback port (`18765`) with a synthetic
`models.json` and temporary `CODEX_HOME`:

| Item | Value |
|---|---|
| OS | `Microsoft Windows NT 10.0.26300.0` |
| Python | `3.12.10` (lifecycle & probe), `3.11.15` (test suite) |
| Codex CLI | `codex-cli 0.159.0-alpha.12.1` |

What **was** verified live in this run:

- `generate`, `start`, `status`, `GET http://127.0.0.1:<port>/health`, and
  `stop` lifecycle on an isolated loopback port.
- Single loopback listener ownership via `Get-NetTCPConnection` and
  `Get-CimInstance Win32_Process`, and listener removal after `stop`.
- Occupied-port failure and recovery: when another TCP socket already bound
  `127.0.0.1:<port>`, `start` exited with code `1` (`Shim exited during
  startup.`), `shim.log` recorded `OSError: [Errno 10048]` (address already in
  use), and `status` exited with code `1` (`Shim is stopped.`) instead of
  claiming health; after freeing the port, `start` and `status` recovered
  cleanly.
- Bundled `codex.exe app-server` JSON-RPC `initialize` + `model/list` against
  an isolated `CODEX_HOME` pointing `model_catalog_json` at the shim's
  generated catalog.

What was **not** tested live in this run:

- Registering and triggering the Windows Scheduled Task at interactive logon.
- The visible Codex Desktop GUI model picker on Windows (MSIX/Store builds
  still apply their own allowlist; see the Windows section in `README.md`).

---

## 1. Opt-in startup via user-scope Scheduled Task

Register a per-user, non-elevated Scheduled Task that runs at interactive
logon. It uses `pythonw.exe` so no console window flashes on sign-in.

Adjust `$pythonw`, `$repoDir`, `$settings`, and `--port` to match your setup.
If you installed into a virtual environment, point `$pythonw` at that
environment's `Scripts\pythonw.exe` (or point `-Execute` at the installed
`codex-shim.exe` entry point instead). If `codex-shim` is installed as a
package rather than run from a source checkout, set `-WorkingDirectory` to
`$env:USERPROFILE` (or omit `-WorkingDirectory`).

```powershell
$pythonw = (Get-Command pythonw.exe).Source
$repoDir = "$HOME\codex-shim"
$settings = "$env:USERPROFILE\.codex-shim\models.json"
$port = 8765
$currentUser = [Security.Principal.WindowsIdentity]::GetCurrent().Name

$action = New-ScheduledTaskAction `
  -Execute $pythonw `
  -Argument "-m codex_shim.cli --settings `"$settings`" --port $port start" `
  -WorkingDirectory $repoDir

$trigger = New-ScheduledTaskTrigger `
  -AtLogOn `
  -User $currentUser

$principal = New-ScheduledTaskPrincipal `
  -UserId $currentUser `
  -LogonType Interactive `
  -RunLevel Limited

$taskSettings = New-ScheduledTaskSettingsSet `
  -AllowStartIfOnBatteries `
  -DontStopIfGoingOnBatteries `
  -StartWhenAvailable

Register-ScheduledTask `
  -TaskName "codex-shim" `
  -Action $action `
  -Trigger $trigger `
  -Principal $principal `
  -Settings $taskSettings `
  -Description "Start local codex-shim loopback daemon at interactive logon"
```

Note that `codex-shim start` starts the shim in the background and does **not**
modify `%USERPROFILE%\.codex\config.toml`. Run `codex-shim enable` (or
`codex-shim model use <slug>`) separately when you want Codex to route through
it.

If Windows uses a system proxy, ensure loopback bypasses it for both user
environments:

```powershell
$current = [Environment]::GetEnvironmentVariable("NO_PROXY", "User")
$hosts = @($current -split ",") + @("127.0.0.1", "localhost", "::1")
$value = ($hosts | Where-Object { $_ } | Select-Object -Unique) -join ","
[Environment]::SetEnvironmentVariable("NO_PROXY", $value, "User")
```

To confirm the task definition and trigger it manually:

```powershell
Get-ScheduledTask -TaskName "codex-shim" | Select-Object TaskName,State
Start-ScheduledTask -TaskName "codex-shim"
```

> Not verified live: interactive logon trigger execution was not tested during
> verification of this guide.

---

## 2. Check status and single-listener port ownership

Before upgrading from a version that lacks a PID in `/health`, stop that
daemon with its original CLI. Use the same port for `start`, `status`, and
`stop`. A stale PID or a different process answering on the port now fails the
identity check. Verify the process manually before cleaning up a stale PID.

Check daemon health through the CLI and HTTP endpoint:

```powershell
$port = 8765
codex-shim --port $port status
Invoke-RestMethod -Uri "http://127.0.0.1:$port/health" -TimeoutSec 5
```

If `codex-shim` is not on `PATH`, substitute `py -3.11 -m codex_shim.cli` (or
your venv's `python.exe -m codex_shim.cli`).

Verify that exactly one process is listening on loopback `127.0.0.1:<port>` and
inspect its command line:

```powershell
$port = 8765
$conns = Get-NetTCPConnection -LocalPort $port -State Listen -ErrorAction SilentlyContinue |
  Select-Object LocalAddress,LocalPort,OwningProcess
$conns | Format-Table -AutoSize

foreach ($c in $conns) {
  Get-CimInstance Win32_Process -Filter "ProcessId=$($c.OwningProcess)" |
    Select-Object ProcessId,Name,CommandLine | Format-List
}
```

Expected result:

- A single row bound to `127.0.0.1` (not `0.0.0.0`).
- Command line running `-m codex_shim.server ... --host 127.0.0.1 --port 8765`.

> **Virtual-environment PID note:** On Windows, a venv's `Scripts\python.exe`
> is a launcher that spawns the base Python interpreter as a child process.
> `shim.pid` (and `codex-shim status`) can show the launcher PID while
> `Get-NetTCPConnection` shows the child `python.exe` PID owning the socket. In
> verification, `codex-shim stop` terminated the shim cleanly and removed the
> listener in both cases.

---

## 3. Diagnose and recover from an occupied port

When another process already holds `127.0.0.1:<port>`, `codex-shim start`
exits with code `1`:

- stderr: `Shim exited during startup. See <repo>\.codex-shim\shim.log.`
- `shim.log`: `OSError: [Errno 10048]` while attempting to bind
  `('127.0.0.1', <port>)`
- `codex-shim --port <port> status`: exits with code `1` and prints
  `Shim is stopped.`

First, inspect the owning process before stopping anything:

```powershell
$port = 8765
$conns = Get-NetTCPConnection -LocalPort $port -State Listen -ErrorAction SilentlyContinue
$conns | Select-Object LocalAddress,LocalPort,OwningProcess | Format-Table -AutoSize

foreach ($c in $conns) {
  Get-CimInstance Win32_Process -Filter "ProcessId=$($c.OwningProcess)" |
    Select-Object ProcessId,Name,CommandLine | Format-List
}
```

Then choose one recovery option:

- **Option A — Move the shim to a free port:**

  ```powershell
  $newPort = 8766
  codex-shim --port $newPort start
  codex-shim --port $newPort status
  # If Codex is already wired to the old port, update the managed block:
  codex-shim --port $newPort enable
  ```

  If you registered a Scheduled Task, update its `-Argument` to `--port 8766`
  (or re-register it with the new `$port`).

- **Option B — Stop the conflicting process (only after confirming it is safe
  to stop):**

  ```powershell
  # Replace <PID> with the OwningProcess you just inspected.
  Stop-Process -Id <PID>
  codex-shim --port $port start
  codex-shim --port $port status
  ```

After stopping or switching ports, re-run the `Get-NetTCPConnection` check in
section 2 to confirm a single loopback listener belongs to `codex_shim.server`.

---

## 4. Restart and rotate API keys

Prefer referencing upstream keys via `api_key_env` in `models.json` rather than
storing literal keys in files. When you update a user environment variable,
running processes keep their old environment snapshot, so you must stop and
start the shim so the new process inherits the new value:

```powershell
# 1. Update the user-scope environment variable (avoid pasting secrets into shell history).
$secret = Read-Host "New value for YOUR_KEY_ENV" -AsSecureString
$bstr = [Runtime.InteropServices.Marshal]::SecureStringToBSTR($secret)
try {
  $plain = [Runtime.InteropServices.Marshal]::PtrToStringBSTR($bstr)
  [Environment]::SetEnvironmentVariable("YOUR_KEY_ENV", $plain, "User")
} finally {
  [Runtime.InteropServices.Marshal]::ZeroFreeBSTR($bstr)
  Remove-Variable secret, bstr, plain -ErrorAction SilentlyContinue
}

# 2. Stop the running shim.
codex-shim --port 8765 stop

# 3. Open a new PowerShell window (so this shell inherits the updated User env var)
#    and start the shim again:
codex-shim --port 8765 start
codex-shim --port 8765 status
```

If you rely on the Scheduled Task, verify the restarted process sees the new
key; depending on session state, Task Scheduler or Explorer can hold a stale
environment snapshot until you sign out and back in, so starting from a fresh
shell (or after signing back in) guarantees the updated value is inherited.

For a routine restart with no env-var changes:

```powershell
codex-shim --port 8765 restart
codex-shim --port 8765 status
```

---

## 5. Clean disable and rollback

Remove the Scheduled Task (if you registered one), remove the managed block
from `%USERPROFILE%\.codex\config.toml`, stop the daemon, and verify unrelated
settings remain intact:

```powershell
# 1. Remove the opt-in Scheduled Task (if registered).
Unregister-ScheduledTask -TaskName "codex-shim" -Confirm:$false -ErrorAction SilentlyContinue

# 2. Remove the shim-managed block from ~/.codex/config.toml (restoring any
#    displaced top-level model keys) and stop the daemon.
codex-shim disable

# 3. Confirm no listener remains on the shim port.
Get-NetTCPConnection -LocalPort 8765 -State Listen -ErrorAction SilentlyContinue

# 4. Inspect ~/.codex/config.toml to confirm the managed markers are gone and
#    unrelated sections/keys are unchanged.
Select-String -Path "$env:USERPROFILE\.codex\config.toml" -Pattern "codex-shim" -ErrorAction SilentlyContinue
Get-Content "$env:USERPROFILE\.codex\config.toml"
```

Expected result:

- `Get-ScheduledTask -TaskName "codex-shim"` returns not found.
- No process listens on `127.0.0.1:8765`.
- No `# >>> codex-shim managed >>>` or `[model_providers.codex_shim]` lines
  remain in `%USERPROFILE%\.codex\config.toml`.
- Any unrelated sections and any previously displaced `model`,
  `model_provider`, or `model_catalog_json` keys are intact.

If you used a non-default port and want to verify cleanup of that port, pass
that port number to `Get-NetTCPConnection`.

---

## 6. Verification checklists

Keep protocol-level `app-server` checks separate from visible Codex Desktop GUI
picker checks. Passing `model/list` confirms catalog parsing and provider
wiring; it does **not** prove the Desktop UI renders custom slugs.

### Checklist A — Bundled `app-server` `model/list` (verified)

Verified on Windows `10.0.26300.0`, Python `3.12.10`, and
`codex-cli 0.159.0-alpha.12.1` using an isolated temporary `CODEX_HOME` and
synthetic `models.json` (`synthetic-test-model` pointing at a dummy loopback
URL on port `18799`, shim on port `18765`):

- [x] `codex-shim --settings <temp> --port 18765 generate` writes
  `.codex-shim\custom_model_catalog.json` without touching `~/.codex`.
- [x] `codex-shim --settings <temp> --port 18765 start` starts one listener
  on `127.0.0.1:18765` and `/health` returns `{"ok": true, "models": 1, ...}`.
- [x] Running `codex.exe app-server` with an isolated `CODEX_HOME` whose
  `config.toml` sets `model_provider = "codex_shim"` and `model_catalog_json`
  to the generated catalog responds to JSON-RPC `initialize` with a result.
- [x] Sending JSON-RPC `model/list` returns the expected catalog slug(s)
  (verified result: `["synthetic-test-model"]`, count `1`).
- [x] `codex-shim stop` stops the daemon and removes the `127.0.0.1:18765`
  listener.

Minimal PowerShell/Python snippet to reproduce against an isolated `CODEX_HOME`:

```powershell
# If codex.exe is not on PATH (common on MSIX Desktop installs), set $codex
# explicitly to the bundled codex.exe path instead.
$codex = (Get-Command codex.exe -ErrorAction SilentlyContinue).Source
if (-not $codex) { throw "codex.exe not found on PATH; set `$codex to the bundled executable path." }
$catalog = (Resolve-Path ".codex-shim\custom_model_catalog.json").Path
$port = 8765

@'
import json, os, subprocess, sys, tempfile, time
from pathlib import Path

codex_bin, catalog_path, port = sys.argv[1:4]
with tempfile.TemporaryDirectory(prefix="codex-shim-probe-") as tmp:
    Path(tmp, "config.toml").write_text(
        'model = "your-model-slug"\n'
        'model_provider = "codex_shim"\n'
        f'model_catalog_json = "{catalog_path.replace(chr(92), "/")}"\n\n'
        '[model_providers.codex_shim]\n'
        'name = "Codex Shim"\n'
        f'base_url = "http://127.0.0.1:{port}/v1"\n'
        'wire_api = "responses"\n'
        'experimental_bearer_token = "dummy"\n',
        encoding="utf-8",
    )
    env = os.environ.copy()
    env["CODEX_HOME"] = tmp
    env["NO_PROXY"] = "127.0.0.1,localhost,::1"
    env["no_proxy"] = "127.0.0.1,localhost,::1"
    proc = subprocess.Popen(
        [codex_bin, "app-server"],
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
        text=True, encoding="utf-8", env=env,
    )
    try:
        for msg in (
            {"jsonrpc": "2.0", "id": 1, "method": "initialize",
             "params": {"clientInfo": {"name": "shim-probe", "version": "0.1.0"}, "capabilities": {}}},
            {"jsonrpc": "2.0", "method": "initialized", "params": {}},
            {"jsonrpc": "2.0", "id": 2, "method": "model/list", "params": {}},
        ):
            proc.stdin.write(json.dumps(msg) + "\n")
            proc.stdin.flush()
        deadline = time.time() + 15
        while time.time() < deadline:
            line = proc.stdout.readline()
            if not line:
                break
            data = json.loads(line)
            if data.get("id") == 2:
                print([m.get("id") or m.get("model") for m in data["result"]["data"]])
                break
    finally:
        proc.terminate()
        proc.wait(timeout=5)
'@ | python - "$codex" "$catalog" "$port"
```

### Checklist B — Visible Codex Desktop GUI picker (not tested live)

These steps were **not** executed during verification of this guide. Run them
manually when testing a Windows Desktop build:

- [ ] Shim is healthy (`codex-shim status` and `/health` return ok).
- [ ] `NO_PROXY` and `no_proxy` include `127.0.0.1,localhost,::1` if a system
  proxy is active.
- [ ] Desktop build is launched after `codex-shim enable` (or
  `codex-shim model use <slug>`).
- [ ] Custom catalog slug appears and stays selectable in the visible Desktop
  model picker (Windows Store/MSIX builds may hide custom slugs or rewrite
  `model` back to a built-in default; picker patching is outside this guide).
- [ ] A real prompt sent from the Desktop UI appears in
  `.codex-shim\shim.log` with the expected model slug.
- [ ] Sign out and sign back in to confirm the opt-in Scheduled Task starts the
  shim automatically at interactive logon (not tested live in this run).
