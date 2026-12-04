"""Run an FDTD simulation on a remote host over SSH.

This is the remote sibling of fdtd_subprocess.py. The local subprocess path
already packages a whole run into a relocatable bundle (a saved .phidler + a
job.json with *basenames*, see fdtd_subprocess.write_bundle) and reads back a
small result.npz. Remote offload is the same bundle, copied to another machine,
run there with `<remote_python> -m phidler.fdtd_subprocess <job.json>`, and the
result copied back. The recorded movie is a single mid-core plane (a few MB), so
the round trip is cheap.

Transport is plain SSH using a host *alias* from the user's ~/.ssh/config:
phidler shells out to ssh/scp/rsync and lets the user's SSH config + agent/keys
handle authentication — it stores no secrets. Key-based auth is assumed;
BatchMode makes a host that would prompt for a password fail fast instead of
hanging the worker thread.

`run_on_remote` returns the exact same (sim_stub, result_stub, elapsed) shape as
run_in_subprocess, so the FDTD window's result handler is unchanged.

All four functions that actually touch the network (_ssh, _ssh_stream, _scp,
_rsync) are deliberately thin so tests can monkeypatch them and exercise the
bundle/command/parse logic without a real SSH hop.
"""

from __future__ import annotations

import collections
import os
import re
import shlex
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any, Callable

from .fdtd_sim import FdtdParams
from .fdtd_subprocess import _ERROR_TAIL_LINES, load_result_npz, parse_progress_line, write_bundle
from .remote_config import RemoteConfig

# A connection prompt (host key, password) would otherwise block forever inside
# the worker thread; BatchMode turns that into a fast, explicit failure.
_SSH_OPTS = ["-o", "BatchMode=yes"]
# Short connect timeout for the interactive probes (check_remote / mktemp), so a
# dead/wrong host reports quickly instead of hanging the dialog.
_CONNECT_TIMEOUT_S = 15
# Source-tree noise that must never reach the remote editable install: a
# platform-specific .venv or stale egg-info would corrupt it.
_RSYNC_EXCLUDES = (".venv", ".git", "__pycache__", "*.egg-info", "build", "dist")

# photonfdtd isn't on PyPI, so deploy installs it from its public GitHub repo by
# default (no local checkout needed on the machine offloading the run). A user
# who wants a specific local/dev photonfdtd overrides this with
# RemoteConfig.local_photonfdtd_dir. https (not ssh) so the remote needs no
# GitHub credentials for the public repo.
PHOTONFDTD_GIT_URL = "git+https://github.com/ngpaladi/photonfdtd.git"
# Where an installed (not source-checkout) phidler -- the Flatpak, AppImage,
# packages, a wheel -- gets its remote copy from: the release tag matching the
# running version, so the remote runs the same code.
PHIDLER_GIT_URL = "git+https://github.com/ngpaladi/phidler.git"
# What the remote never needs: it only runs the solver, never the GUI.
_GUI_ONLY_PACKAGES = frozenset({"pyside6", "shiboken6"})


# ---------------------------------------------------------------------------
# Thin transport layer (the only functions that touch the network — mocked in
# tests). Each builds an argv and runs it; callers handle the return code.
# ---------------------------------------------------------------------------

def _sourced(remote_cmd: str) -> str:
    """Wrap a remote command so it runs with the user's ~/.bashrc loaded first.
    A plain `ssh host cmd` is non-interactive and doesn't read ~/.bashrc, so
    tools the user puts on PATH there — a versioned python3.12, pyenv/conda, a
    module system — are invisible to setup and runs. Sourcing it fixes that.

    The sourcing's own output is discarded (>/dev/null 2>&1) so it can't pollute
    a command whose stdout we parse, which also means a chatty ~/.bashrc can't
    reintroduce the "is your shell clean?" corruption. A missing ~/.bashrc is a
    no-op."""
    return f"{{ [ -f ~/.bashrc ] && . ~/.bashrc; }} >/dev/null 2>&1; {remote_cmd}"


_CONFIG_REJECTED = "Bad owner or permissions"
_config_copy: Path | None = None
_config_checked = False


def _private_config_copy() -> Path | None:
    """A 0600 copy of ~/.ssh/config, if ssh refuses the real one.

    OpenSSH won't read a config that is group- or world-writable unless it
    trusts the group. The host's ssh may accept a 664 config (a group holding
    only the user), but the newer ssh in the Flatpak runtime rejects it, so
    every connection fails with "Bad owner or permissions". ``ssh -G`` parses
    the config without connecting; if it reports that, the same settings are
    copied to a private file that is passed with -F. Decided once per run,
    with the copy refreshed on each call so config edits still apply."""
    global _config_copy, _config_checked
    config = Path.home() / ".ssh" / "config"
    if not _config_checked:
        _config_checked = True
        try:
            probe = subprocess.run(["ssh", "-G", "phidler-config-check"],
                                   capture_output=True, text=True, timeout=10)
        except (OSError, subprocess.TimeoutExpired):
            return None
        if probe.returncode != 0 and _CONFIG_REJECTED in probe.stderr and config.is_file():
            _config_copy = Path(tempfile.gettempdir()) / f"phidler-ssh-config-{os.getuid()}"
    if _config_copy is None:
        return None
    try:
        text = config.read_bytes()
        fd = os.open(_config_copy, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        with os.fdopen(fd, "wb") as f:
            f.write(text)
        os.chmod(_config_copy, 0o600)
    except OSError:
        return None
    return _config_copy


def _ssh_opts() -> list[str]:
    """Options for every ssh/scp call: BatchMode, plus -F with a private
    copy of the user's config when ssh rejects the original's permissions."""
    copy = _private_config_copy()
    return [*_SSH_OPTS, "-F", str(copy)] if copy else list(_SSH_OPTS)


def _ssh(alias: str, remote_cmd: str, timeout: float | None = None) -> subprocess.CompletedProcess:
    """Run one command on the remote host, with ~/.bashrc loaded first (see
    _sourced). `remote_cmd` is passed as a single argument: ssh re-joins trailing
    argv and the *remote* shell re-splits it, so any command containing
    spaces/paths must already be a shlex-quoted string."""
    return subprocess.run(
        ["ssh", *_ssh_opts(), alias, _sourced(remote_cmd)],
        capture_output=True, text=True, timeout=timeout,
    )


def _ssh_stream(alias: str, remote_cmd: str, on_line: Callable[[str], None]) -> int:
    """Run a (long, chatty) remote command with ~/.bashrc loaded first (see
    _sourced), forwarding each output line to `on_line` as it arrives. Used by
    deploy_to_remote so pip/build/CUDA output shows live. Returns the exit code.
    stderr is merged into stdout so errors interleave in order."""
    proc = subprocess.Popen(
        ["ssh", *_ssh_opts(), alias, _sourced(remote_cmd)],
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1,
    )
    assert proc.stdout is not None
    for line in proc.stdout:
        on_line(line.rstrip("\n"))
    return proc.wait()


def _scp(src: str, dst: str) -> subprocess.CompletedProcess:
    """Copy one file. Either side may be `alias:remote/path`."""
    return subprocess.run(
        ["scp", *_ssh_opts(), src, dst],
        capture_output=True, text=True,
    )


def _rsync(src: str, dst: str, excludes: tuple[str, ...] = ()) -> subprocess.CompletedProcess:
    """Mirror a directory tree. `-e ssh …` routes rsync over the same SSH
    transport (and BatchMode), so it honours ~/.ssh/config aliases too."""
    cmd = ["rsync", "-az", "-e", "ssh " + " ".join(shlex.quote(o) for o in _ssh_opts())]
    for ex in excludes:
        cmd.append(f"--exclude={ex}")
    cmd += [src, dst]
    return subprocess.run(cmd, capture_output=True, text=True)


def _tar_upload_dir(
    alias: str, local_root: Path, remote_dir: str, excludes: tuple[str, ...] = ()
) -> tuple[int, str]:
    """Copy a directory tree to ``remote_dir/<local_root.name>`` by piping a
    gzip'd tar through ssh (`tar c … | ssh host 'tar x …'`). Unlike rsync, the
    payload rides the remote command's *stdin*, so a noisy remote login shell
    that prints to stdout can't corrupt it — which is exactly the rsync failure
    "protocol version mismatch -- is your shell clean?". Only needs tar on both
    ends (no remote rsync). Returns (returncode, combined_output)."""
    tar_cmd = ["tar", "czf", "-", "-C", str(local_root.parent)]
    tar_cmd += [f"--exclude={ex}" for ex in excludes]  # tar patterns are unanchored, so ".venv" etc. match at any depth
    tar_cmd.append(local_root.name)
    remote_cmd = f"mkdir -p {_remote_path(remote_dir)} && tar xzf - -C {_remote_path(remote_dir)}"
    sender = subprocess.Popen(tar_cmd, stdout=subprocess.PIPE)
    receiver = subprocess.Popen(
        ["ssh", *_ssh_opts(), alias, _sourced(remote_cmd)],
        stdin=sender.stdout, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
    )
    assert sender.stdout is not None
    sender.stdout.close()  # so the local tar sees SIGPIPE if ssh dies
    out, _ = receiver.communicate()
    sender.wait()
    return (receiver.returncode or sender.returncode), out or ""


def _upload_tree(
    alias: str, local_root: Path, remote_dir: str, excludes: tuple[str, ...],
    on_line: Callable[[str], None],
) -> bool:
    """Upload a source dir to ``remote_dir/<name>``, robust to a remote login
    shell that isn't "clean". Tries rsync (fast, incremental); on any failure
    (including rsync missing, or the shell-noise protocol error) falls back to
    tar-over-ssh, which survives shell startup output. Returns True on success."""
    try:
        rs = _rsync(str(local_root).rstrip("/"), f"{alias}:{remote_dir}/", excludes)
        if rs.returncode == 0:
            return True
        reason = _remote_error(rs)
    except FileNotFoundError:
        reason = "rsync is not installed locally"
    on_line(f"rsync upload failed ({reason}); retrying with tar over ssh …")

    rc, out = _tar_upload_dir(alias, local_root, remote_dir, excludes)
    if rc != 0:
        last = (out.strip().splitlines() or ["tar/ssh exited %d" % rc])[-1]
        on_line(f"Upload failed: {last}")
        return False
    return True


def _remote_path(path: str) -> str:
    """Quote a path for the remote shell while still letting a leading ``~/``
    expand. Plain ``shlex.quote`` wraps the whole string in single quotes, which
    stops the remote shell expanding ``~`` to the home directory — so a config
    value like ``~/phidler-remote/.venv/bin/python`` would resolve literally and
    not be found. Pass a leading ``~/`` through unquoted and quote only the rest
    (which keeps spaces/specials safe: ``~/'a b'`` still expands the tilde)."""
    if path == "~":
        return "~"
    if path.startswith("~/"):
        return "~/" + shlex.quote(path[2:])
    return shlex.quote(path)


def _remote_error(proc: subprocess.CompletedProcess) -> str:
    """A one-line message from a failed remote command — its last stderr line
    (mirrors fdtd_subprocess._child_error), falling back to the exit code."""
    err = (proc.stderr or "").strip()
    last = err.splitlines()[-1] if err else ""
    return last or f"remote command exited with code {proc.returncode}"


def _check(proc: subprocess.CompletedProcess, what: str) -> subprocess.CompletedProcess:
    if proc.returncode != 0:
        raise RuntimeError(f"{what} failed: {_remote_error(proc)}")
    return proc


# ---------------------------------------------------------------------------
# Locating the local source checkouts to deploy
# ---------------------------------------------------------------------------

def _editable_checkout_dir(package: str) -> Path | None:
    """The local source-checkout root of an editable ('pip install -e') install
    of `package`, or None. Reads the canonical direct_url.json
    (PEP 610) first; falls back to walking up from the imported module."""
    import importlib.metadata as md

    try:
        raw = md.distribution(package).read_text("direct_url.json")
    except Exception:
        raw = None
    if raw:
        import json
        from urllib.parse import urlparse, unquote
        try:
            info = json.loads(raw)
            if info.get("dir_info", {}).get("editable") and info.get("url", "").startswith("file:"):
                return Path(unquote(urlparse(info["url"]).path))
        except Exception:
            pass
    # Fallback: import it and assume the <root>/src/<pkg>/__init__.py layout both
    # phidler and photonfdtd use.
    try:
        mod = __import__(package)
        root = Path(mod.__file__).resolve().parents[2]
    except Exception:
        return None
    # An installed package (e.g. /app/lib/python3.13/site-packages in the
    # Flatpak) has no source tree above it; only a real checkout has this.
    return root if (root / "pyproject.toml").is_file() else None


def _local_checkouts(cfg: RemoteConfig) -> tuple[Path | None, Path | None]:
    """(phidler_root, photonfdtd_local) to deploy. phidler_root is the local
    editable checkout (the user's working copy), or None when phidler is an
    installed package (Flatpak, AppImage, wheel): the remote then gets the
    release matching this version from GitHub. photonfdtd_local is the
    configured override checkout to upload, or None — meaning install photonfdtd
    from GitHub (PHOTONFDTD_GIT_URL) instead of needing a local checkout at all,
    which a machine that only offloads FDTD often won't have."""
    phidler_root = _editable_checkout_dir("phidler")
    photonfdtd_local: Path | None = None
    if cfg.local_photonfdtd_dir:
        photonfdtd_local = Path(cfg.local_photonfdtd_dir).expanduser()
        if not photonfdtd_local.exists():
            raise RuntimeError(f"Configured photonfdtd checkout does not exist: {photonfdtd_local}")
    return phidler_root, photonfdtd_local


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

# ssh's own exit status when it couldn't connect (or the connection dropped,
# e.g. a ProxyJump host closing the onward hop) -- as opposed to the remote
# command failing, which returns that command's status.
_SSH_CONNECTION_FAILED = 255


def probe_remote(cfg: RemoteConfig) -> tuple[str, str]:
    """Readiness probe: can the remote python import phidler + photonfdtd?

    Returns ``(state, message)``, ``state`` being ``"ready"``,
    ``"not_ready"`` (connected, but the imports fail: install needed),
    ``"outdated"`` (the remote's phidler is another version than this app:
    reinstall needed, since the two exchange run settings and results) or
    ``"unreachable"`` (no connection: installing can't help). A dropped or
    timed-out connection is tried once more before it counts as unreachable,
    since a jump host can drop a single connection. Never raises."""
    if not cfg.is_configured():
        return "unreachable", "Set an SSH host first."
    # Import phidler+photonfdtd (the readiness gate) and, while we're on the box,
    # report which accelerators are actually available there -- so the user knows
    # which "Acceleration" choice will work before running. jax_gpu is True only
    # when XLA sees a GPU on the remote.
    payload = (
        "import phidler, photonfdtd\n"
        "def _has(m):\n"
        "    try:\n"
        "        __import__(m); return True\n"
        "    except Exception:\n"
        "        return False\n"
        "jax_gpu = False\n"
        "if _has('jax'):\n"
        "    try:\n"
        "        import jax; jax_gpu = len(jax.devices('gpu')) > 0\n"
        "    except Exception:\n"
        "        pass\n"
        "print('ok')\n"
        "print('version %s' % getattr(phidler, '__version__', 'unknown'))\n"
        "print('backends numba=%s jax=%s jax_gpu=%s cupy=%s'"
        " % (_has('numba'), _has('jax'), jax_gpu, _has('cupy')))\n"
    )
    remote_cmd = f"{_remote_path(cfg.resolved_remote_python())} -c {shlex.quote(payload)}"
    for attempt in (1, 2):
        try:
            proc = _ssh(cfg.alias, remote_cmd, timeout=_CONNECT_TIMEOUT_S)
        except subprocess.TimeoutExpired:
            if attempt == 1:
                continue
            return "unreachable", f"Timed out connecting to '{cfg.alias}' (no response in {_CONNECT_TIMEOUT_S}s)."
        except Exception as exc:  # ssh missing, etc.
            return "unreachable", str(exc)
        if proc.returncode == _SSH_CONNECTION_FAILED and attempt == 1:
            continue
        break
    if proc.returncode == 0 and "ok" in (proc.stdout or ""):
        from . import __version__

        msg = f"Connected to '{cfg.alias}': phidler and photonfdtd import successfully."
        backends = _summarize_remote_backends(proc.stdout or "")
        if backends:
            msg += "\n" + backends
        remote_version = _remote_version(proc.stdout or "")
        if remote_version is not None and remote_version != __version__:
            return "outdated", (f"{msg}\nThe remote has phidler {remote_version}; this app is "
                                f"{__version__}. Set up again to install the matching version.")
        return "ready", msg
    if proc.returncode == _SSH_CONNECTION_FAILED:
        return "unreachable", (f"Couldn't connect to '{cfg.alias}': "
                               f"{_remote_error(proc) or 'ssh connection failed'}")
    return "not_ready", _remote_error(proc) or "Remote import check failed."


def _remote_version(stdout: str) -> str | None:
    """The phidler version the probe printed, or None from a remote too old
    to say (it is then left alone rather than reinstalled on a guess)."""
    line = next((ln for ln in stdout.splitlines() if ln.startswith("version ")), None)
    return line.split(None, 1)[1].strip() if line else None


def check_remote(cfg: RemoteConfig) -> tuple[bool, str]:
    """``probe_remote`` as (ready, message)."""
    state, msg = probe_remote(cfg)
    return state == "ready", msg


def _summarize_remote_backends(stdout: str) -> str:
    """Turn the probe's 'backends numba=… jax=… jax_gpu=… cupy=…' line into a
    friendly one-liner about what each Acceleration choice needs, or '' if the
    line isn't present."""
    line = next((ln for ln in stdout.splitlines() if ln.startswith("backends ")), None)
    if line is None:
        return ""
    flags = {}
    for tok in line.split()[1:]:
        if "=" in tok:
            key, val = tok.split("=", 1)
            flags[key] = val == "True"
    gpu_jax = "available" if flags.get("jax_gpu") else ("CPU-only" if flags.get("jax") else "not installed")
    cupy = "available" if flags.get("cupy") else "not installed"
    numba = "available" if flags.get("numba") else "not installed"
    return (
        f"Remote accelerators — CPU/Numba: {numba};  GPU (JAX): {gpu_jax};  "
        f"GPU (CuPy, legacy): {cupy}."
    )


def run_on_remote(
    document, params: FdtdParams, region_um=None, cfg: RemoteConfig | None = None,
    progress_callback: Callable[[int, int], None] | None = None,
) -> tuple[Any, Any, float]:
    """Build the job bundle locally, run it on the remote host, and bring the
    result back — returning ``(sim_stub, result_stub, elapsed)`` identical in
    shape to run_in_subprocess so the caller is none the wiser.
    ``progress_callback(step, n_steps)``, if given, is called as the remote
    solve streams progress markers back over SSH.

    Raises RuntimeError (with the remote's error message) on any transport or
    solve failure."""
    if cfg is None or not cfg.is_configured():
        raise RuntimeError("No remote server is configured (set an SSH host).")

    with tempfile.TemporaryDirectory(prefix="phidler_fdtd_") as tmp_name:
        tmp = Path(tmp_name)
        write_bundle(tmp, document, params, region_um)

        # A fresh per-run dir on the remote (distinct from the code-install dir),
        # so concurrent/successive runs never collide; cleaned in `finally`.
        mk = _check(_ssh(cfg.alias, "mktemp -d -t phidler_fdtd.XXXXXX", timeout=_CONNECT_TIMEOUT_S),
                    "Creating remote work directory")
        # Take the last non-empty line: a chatty remote login shell may print a
        # banner/MOTD before mktemp's output, and the created dir is the last line.
        mk_lines = [ln.strip() for ln in mk.stdout.splitlines() if ln.strip()]
        remote_dir = mk_lines[-1] if mk_lines else ""
        if not remote_dir:
            raise RuntimeError("Remote mktemp returned no directory.")

        try:
            _push_bundle(cfg.alias, tmp, remote_dir)

            remote_job = f"{remote_dir}/job.json"  # remote_dir is an absolute mktemp path
            run_cmd = f"{_remote_path(cfg.resolved_remote_python())} -m phidler.fdtd_subprocess {shlex.quote(remote_job)}"
            # Stream the remote run: the deployed child prints the same progress
            # markers to stdout, which arrive here line-by-line over SSH. Parse
            # them for the progress bar; keep other lines as an error tail.
            tail: collections.deque[str] = collections.deque(maxlen=_ERROR_TAIL_LINES)

            def _on_line(line: str) -> None:
                prog = parse_progress_line(line)
                if prog is not None:
                    if progress_callback is not None:
                        progress_callback(prog[0], prog[1])
                elif line.strip():
                    tail.append(line)

            t0 = time.time()
            rc = _ssh_stream(cfg.alias, run_cmd, _on_line)
            elapsed = time.time() - t0
            if rc != 0:
                detail = (tail[-1] if tail else "") or f"exited with code {rc}"
                # 126/127: the remote interpreter is missing or not runnable;
                # "No module named": it is there but phidler isn't installed.
                if rc in (126, 127) or "No module named" in detail:
                    detail += (
                        f". '{cfg.alias}' doesn't look set up for phidler yet: open "
                        "Configure… and click 'Connect && set up'."
                    )
                raise RuntimeError(f"Remote simulation failed: {detail}")

            local_out = tmp / "result.npz"
            pull = _scp(f"{cfg.alias}:{remote_dir}/result.npz", str(local_out))
            if pull.returncode != 0 or not local_out.exists():
                # The copy's own error when it failed; otherwise the copy
                # "succeeded" without a file, and the last thing the run
                # printed is the best clue to why it wrote none.
                if pull.returncode != 0:
                    reason = _remote_error(pull)
                else:
                    reason = tail[-1].strip() if tail else "the run finished without writing one"
                raise RuntimeError(f"Remote run produced no result: {reason}")

            sim_stub, result_stub = load_result_npz(local_out)
            return sim_stub, result_stub, elapsed
        finally:
            # Best-effort cleanup; don't mask a real failure with a cleanup one.
            try:
                _ssh(cfg.alias, f"rm -rf {shlex.quote(remote_dir)}", timeout=_CONNECT_TIMEOUT_S)
            except Exception:
                pass


def _push_bundle(alias: str, local_tmp: Path, remote_dir: str) -> None:
    """Copy the bundle (job.json + job.phidler) into the remote work dir. Tries
    rsync, falling back to two scps if rsync is unavailable (it's only two small
    files, so either works)."""
    try:
        proc = _rsync(f"{local_tmp}/", f"{alias}:{remote_dir}/")
        if proc.returncode == 0:
            return
    except FileNotFoundError:
        pass  # rsync not installed locally
    # rsync unavailable or failed — e.g. an unclean remote login shell breaks its
    # protocol ("is your shell clean?"). Fall back to scp, which uses the SFTP
    # subsystem and so isn't corrupted by shell startup output. Two small files
    # either way, so the cost of not-incremental is nil.
    for name in ("job.json", "job.phidler"):
        _check(_scp(str(local_tmp / name), f"{alias}:{remote_dir}/{name}"),
               f"Uploading {name}")


# gdsfactory (a phidler dependency) supports Python 3.11–3.13, and the distro's
# bare `python3` is often outside that (e.g. 3.10 on Ubuntu 22.04), which makes
# the remote pip install fail with "No matching distribution found for
# gdsfactory". Prefer an explicitly-versioned interpreter in that range.
_SUPPORTED_PYTHONS = ("python3.13", "python3.12", "python3.11")
_SUPPORTED_MINORS = {"3.11", "3.12", "3.13"}


def _remote_python_minor(alias: str, python_cmd: str) -> str:
    """The remote interpreter's 'X.Y' version (last output line, so a shell
    banner doesn't fool it), or '' if it can't run (e.g. no such venv yet)."""
    probe = f"{python_cmd} -c 'import sys;print(\"%d.%d\" % sys.version_info[:2])'"
    r = _ssh(alias, probe, timeout=_CONNECT_TIMEOUT_S)
    if r.returncode != 0:
        return ""
    lines = [ln.strip() for ln in (r.stdout or "").splitlines() if ln.strip()]
    return lines[-1] if lines else ""


def _pick_remote_python(alias: str, on_line: Callable[[str], None]) -> str | None:
    """Newest gdsfactory-compatible interpreter (3.11–3.13) on the remote to
    build the venv from, or None with a clear message. Tries the versioned
    names first (the bare `python3` is often too old), then `python3` if it
    happens to be in range."""
    for name in _SUPPORTED_PYTHONS:
        r = _ssh(alias, f"command -v {shlex.quote(name)}", timeout=_CONNECT_TIMEOUT_S)
        if r.returncode == 0 and (r.stdout or "").strip():
            return name
    ver = _remote_python_minor(alias, "python3")
    if ver in _SUPPORTED_MINORS:
        return "python3"
    on_line(
        f"The remote's Python is {ver or 'unavailable'}, but gdsfactory needs 3.11–3.13. "
        "Install a newer Python on the remote (e.g. `python3.12`) or set an explicit "
        "Remote Python (a venv on a supported Python) under Advanced."
    )
    return None


def _ensure_remote_venv(alias: str, venv_dir: str, on_line: Callable[[str], None]) -> bool:
    """Ensure a gdsfactory-compatible venv exists at ``venv_dir`` and its pip is
    current. Reuses an existing venv already on a supported Python; otherwise
    (re)builds it with the newest suitable remote interpreter — rebuilding
    matters when an earlier setup left a venv on an unsupported Python (e.g.
    3.10) that would keep failing to install gdsfactory. Returns True on success."""
    rpy = _remote_path(f"{venv_dir}/bin/python")
    if _remote_python_minor(alias, rpy) in _SUPPORTED_MINORS:
        return True  # a usable venv is already there
    py = _pick_remote_python(alias, on_line)
    if py is None:
        return False
    on_line(f"Creating a Python venv on the remote with {py} …")
    rc = _ssh_stream(alias, f"rm -rf {_remote_path(venv_dir)} && {py} -m venv {_remote_path(venv_dir)}", on_line)
    if rc != 0:
        on_line(f"Could not create the remote venv with {py} (is its venv module installed?).")
        return False
    _ssh_stream(alias, f"{rpy} -m pip install --upgrade pip", on_line)
    return True


def _requirement_name(req: str) -> str:
    return re.split(r"[\s\[<>=!~;@]", req.strip(), maxsplit=1)[0].lower()


def backend_requirements(phidler_root: Path | None) -> list[str]:
    """What the remote needs to run solves: phidler's dependencies and its
    ``fdtd`` extra, minus the GUI (PySide6). Read from the checkout's
    pyproject.toml, or from the installed package's metadata when there is no
    checkout, so the list never drifts from the real one."""
    reqs: list[str] = []
    if phidler_root is not None and (phidler_root / "pyproject.toml").is_file():
        import tomllib
        project = tomllib.loads((phidler_root / "pyproject.toml").read_text())["project"]
        reqs = [*project.get("dependencies", []),
                *project.get("optional-dependencies", {}).get("fdtd", [])]
    else:
        import importlib.metadata as md
        for line in md.requires("phidler") or []:
            req, _, marker = line.partition(";")
            marker = marker.replace("'", '"').replace(" ", "")
            if not marker or marker == 'extra=="fdtd"':
                reqs.append(req.strip())
    return [r for r in reqs if _requirement_name(r) not in _GUI_ONLY_PACKAGES]


def deploy_to_remote(cfg: RemoteConfig, on_line: Callable[[str], None]) -> bool:
    """One-time setup: install the solver side of phidler and photonfdtd into
    a Python environment on the remote, streaming all output to `on_line`.
    Returns True on success.

    The remote only runs solves, so it gets a backend-only install: phidler's
    dependencies without the GUI (PySide6/Qt, which a headless server neither
    needs nor usually has the libraries for), then phidler itself with
    --no-deps. From a source checkout phidler is uploaded and installed
    editable; from an installed app (Flatpak, AppImage, packages) the remote
    gets the GitHub release matching this version.

    With just a host configured, this installs under DEFAULT_REMOTE_DIR and
    creates a venv there itself. If the user overrode remote_python, that
    interpreter must already exist (phidler installs *into* it). photonfdtd is
    installed first because it isn't on PyPI, so phidler's [fdtd] extra can't
    pull it."""
    if not cfg.is_configured():
        on_line("Set an SSH host first.")
        return False

    try:
        phidler_root, photonfdtd_local = _local_checkouts(cfg)
    except RuntimeError as exc:
        on_line(str(exc))
        return False

    remote_dir = cfg.resolved_remote_dir()
    from . import __version__
    phidler_tag = f"v{__version__}"
    on_line(
        f"Local phidler:    {phidler_root}" if phidler_root
        else f"phidler:          {phidler_tag} from GitHub ({PHIDLER_GIT_URL})"
    )
    on_line(
        f"Local photonfdtd: {photonfdtd_local}" if photonfdtd_local
        else f"photonfdtd: from GitHub ({PHOTONFDTD_GIT_URL})"
    )
    on_line(f"Creating remote directory {remote_dir} …")
    mk = _ssh(cfg.alias, f"mkdir -p {_remote_path(remote_dir)}", timeout=_CONNECT_TIMEOUT_S)
    if mk.returncode != 0:
        on_line(_remote_error(mk))
        return False

    rpy = _remote_path(cfg.resolved_remote_python())
    base = _remote_path(remote_dir)  # leading ~ still expands; rest quoted

    # With the managed default interpreter, create the venv if it isn't there
    # yet (so the user never has to set one up by hand), picking a
    # gdsfactory-compatible Python. A user-supplied remote_python is assumed to
    # already exist and is left untouched.
    if cfg.uses_managed_venv():
        if not _ensure_remote_venv(cfg.alias, f"{remote_dir}/.venv", on_line):
            return False

    # Upload the local checkouts: always phidler, plus photonfdtd only when a
    # local override is set (otherwise it comes from GitHub, nothing to upload).
    uploads = [("phidler", phidler_root)] if phidler_root is not None else []
    if photonfdtd_local is not None:
        uploads.insert(0, ("photonfdtd", photonfdtd_local))
    for label, root in uploads:
        # Copy the checkout *directory* into remote_dir, yielding
        # remote_dir/<root.name>. rsync first, tar-over-ssh fallback if the
        # remote shell isn't clean (the reported "protocol mismatch" failure).
        on_line(f"Uploading {label} source → {remote_dir}/{root.name} …")
        if not _upload_tree(cfg.alias, root, remote_dir, _RSYNC_EXCLUDES, on_line):
            return False

    # photonfdtd first (not on PyPI) — from GitHub by default, or the uploaded
    # local checkout if overridden — then phidler with its fdtd extra. Install
    # targets under <base>/<name>; the "[fdtd]" extra's brackets are shell glob
    # chars, so quote the target separately to keep it literal.
    if photonfdtd_local is not None:
        pf_cmd = f"{rpy} -m pip install -e {base}/{shlex.quote(photonfdtd_local.name)}"
    else:
        pf_cmd = f"{rpy} -m pip install {shlex.quote(PHOTONFDTD_GIT_URL)}"
    deps = " ".join(shlex.quote(r) for r in backend_requirements(phidler_root))
    if phidler_root is not None:
        phidler_cmd = f"{rpy} -m pip install --no-deps -e {base}/{shlex.quote(phidler_root.name)}"
    else:
        phidler_cmd = (f"{rpy} -m pip install --no-deps --force-reinstall "
                       f"{shlex.quote(f'{PHIDLER_GIT_URL}@{phidler_tag}')}")
    installs = [
        ("photonfdtd", pf_cmd),
        ("phidler's solver dependencies (no GUI)", f"{rpy} -m pip install {deps}"),
        ("phidler (backend only)", phidler_cmd),
    ]
    for label, cmd in installs:
        on_line(f"\nInstalling {label} on the remote …")
        rc = _ssh_stream(cfg.alias, cmd, on_line)
        if rc != 0:
            on_line(f"pip install of {label} failed (exit {rc}).")
            return False

    # Detect the remote's GPU and install the matching JAX build for it (CUDA 13
    # or 12, or nothing for a CPU-only host). Runs the
    # phidler.remote_setup_probe module just installed above. The GPU build is
    # optional, so a failure here is logged but doesn't fail the whole setup —
    # phidler itself is installed and JAX on the CPU always works.
    backend_choice = cfg.backend or "auto"
    on_line("\nDetecting remote hardware and setting up the ideal accelerator …")
    probe_cmd = f"{rpy} -m phidler.remote_setup_probe --backend {shlex.quote(backend_choice)} --install"
    probe_rc = _ssh_stream(cfg.alias, probe_cmd, on_line)
    if probe_rc != 0:
        on_line(
            "Accelerator setup didn't complete (exit "
            f"{probe_rc}); the remote will still run on the CPU. Install JAX's CUDA "
            "build by hand if you need it."
        )

    on_line("\nVerifying the remote install …")
    ok, msg = check_remote(cfg)
    on_line(msg)
    return ok
