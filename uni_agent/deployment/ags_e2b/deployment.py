"""Tencent AGS deployment for uni-agent over the **e2b** API.

Our AGS account only exposes the e2b-compatible data plane (env: ``E2B_DOMAIN``
+ ``E2B_API_KEY``) and the ``envd`` runtime — the swe-rex runtime is NOT
available. So this backend drives an AGS sandbox with the ``e2b`` async SDK
instead of connecting a ``swerex`` ``RemoteRuntime`` over HTTP (which is what
the vefaas backend does).

``AgentEnv`` only ever talks to ``deployment.runtime``, which must satisfy the
swe-rex ``AbstractRuntime`` surface it uses:
``create_session / run_in_session / execute / read_file / write_file / upload /
is_alive / close``. ``AgsE2bRuntime`` implements that surface on top of e2b.

A persistent bash session (cwd / exported env persist across tool calls) is
required by uni-agent's tools. We get it by launching one long-lived
``/bin/bash`` as a background e2b command (non-interactive stdin pipe → no
prompt, no echo) and driving it with ``commands.send_stdin`` + a sentinel that
also carries the exit code. This was validated against a live AGS sandbox.
"""

from __future__ import annotations

import asyncio
import os
import shlex
import tarfile
import tempfile
import uuid
from pathlib import Path
from typing import Any, Self

from swerex.deployment.abstract import AbstractDeployment
from swerex.deployment.hooks.abstract import CombinedDeploymentHook, DeploymentHook
from swerex.exceptions import CommandTimeoutError, DeploymentNotStartedError
from swerex.runtime.abstract import (
    BashAction,
    BashInterruptAction,
    CloseResponse,
    Command,
    CommandResponse,
    CreateBashSessionRequest,
    CreateBashSessionResponse,
    IsAliveResponse,
    Observation,
    ReadFileRequest,
    ReadFileResponse,
    UploadRequest,
    UploadResponse,
    WriteFileRequest,
    WriteFileResponse,
)

from uni_agent.async_logging import get_logger
from uni_agent.deployment.config import AgsE2bDeploymentConfig

# Account-wide AGS sandbox concurrency cap (default 10). Enforced per worker
# process; combine with rollout num_workers <= cap for safety.
_MAX_SANDBOXES = int(os.getenv("AGS_MAX_SANDBOXES", "10"))
_sandbox_semaphore = asyncio.Semaphore(_MAX_SANDBOXES)


class AgsE2bRuntime:
    """swe-rex ``AbstractRuntime``-compatible adapter backed by an e2b sandbox."""

    def __init__(self, sandbox: Any, logger, default_timeout: float = 60.0):
        self._sb = sandbox
        self.logger = logger
        self._default_timeout = default_timeout
        self._bash = None  # AsyncCommandHandle for the persistent session
        self._buf: list[str] = []

    # ---- persistent bash session -------------------------------------------------
    async def create_session(self, request: CreateBashSessionRequest) -> CreateBashSessionResponse:
        self._buf = []

        def _on_out(d: str):
            self._buf.append(d)

        # Non-interactive bash reading from the stdin pipe: no prompt, no echo.
        self._bash = await self._sb.commands.run(
            "/bin/bash",
            background=True,
            stdin=True,
            user="root",
            on_stdout=_on_out,
            on_stderr=_on_out,
            timeout=0,  # no auto-timeout on the session shell
        )
        # Optionally source startup files (e.g. /root/.bashrc).
        for src in request.startup_source:
            await self._sb.commands.send_stdin(self._bash.pid, f"source {shlex.quote(src)} 2>/dev/null || true\n")
        return CreateBashSessionResponse(output="", session_type="bash")

    async def _send_and_wait(self, command: str, timeout: float) -> tuple[str, int | None]:
        marker = f"__SWEREX_DONE_{uuid.uuid4().hex}__"
        start = len("".join(self._buf))
        # `$?` after the command line == exit status of the (last) command, same
        # as swe-rex's bash-session semantics.
        await self._sb.commands.send_stdin(self._bash.pid, f"{command}\nprintf '\\n%s:%s\\n' {marker} $?\n")
        needle = marker + ":"
        deadline_iters = max(1, int(timeout * 20))
        for _ in range(deadline_iters):
            s = "".join(self._buf)[start:]
            idx = s.find(needle)
            if idx != -1:
                output = s[:idx]
                rest = s[idx + len(needle):]
                code_str = rest.split("\n", 1)[0].strip()
                try:
                    code = int(code_str)
                except ValueError:
                    code = None
                # strip the trailing newline we injected before the marker
                if output.endswith("\n"):
                    output = output[:-1]
                return output, code
            await asyncio.sleep(0.05)
        raise CommandTimeoutError(f"command timed out after {timeout}s")

    async def run_in_session(self, action):
        if self._bash is None:
            raise DeploymentNotStartedError("session not created")
        if isinstance(action, BashInterruptAction):
            # Send Ctrl-C to the running foreground command of the session.
            try:
                await self._sb.commands.send_stdin(self._bash.pid, "\x03")
            except Exception as e:  # noqa: BLE001
                self.logger.warning(f"interrupt send failed: {e}")
            return Observation(output="", exit_code=0, session_type="bash")
        # BashAction
        timeout = action.timeout if action.timeout is not None else self._default_timeout
        output, code = await self._send_and_wait(action.command, timeout)
        return Observation(output=output, exit_code=code, session_type="bash")

    # ---- one-off command (no session state) --------------------------------------
    async def execute(self, command: Command) -> CommandResponse:
        cmd = command.command
        if isinstance(cmd, list):
            cmd = " ".join(shlex.quote(c) for c in cmd)
        timeout = command.timeout if command.timeout is not None else self._default_timeout
        res = await self._sb.commands.run(
            cmd, user="root", cwd=command.cwd, envs=command.env, timeout=timeout
        )
        return CommandResponse(stdout=res.stdout or "", stderr=res.stderr or "", exit_code=res.exit_code)

    # ---- files -------------------------------------------------------------------
    async def read_file(self, request: ReadFileRequest) -> ReadFileResponse:
        content = await self._sb.files.read(request.path, user="root")
        return ReadFileResponse(content=content)

    async def write_file(self, request: WriteFileRequest) -> WriteFileResponse:
        await self._sb.files.write(request.path, request.content, user="root")
        return WriteFileResponse()

    async def upload(self, request: UploadRequest) -> UploadResponse:
        src = Path(request.source_path)
        if src.is_dir():
            # tar locally, write the archive, untar inside the sandbox
            with tempfile.NamedTemporaryFile(suffix=".tar.gz", delete=False) as tmp:
                tmp_path = tmp.name
            try:
                with tarfile.open(tmp_path, "w:gz") as tar:
                    tar.add(str(src), arcname=".")
                remote_tar = f"/tmp/_upload_{uuid.uuid4().hex}.tar.gz"
                with open(tmp_path, "rb") as f:
                    await self._sb.files.write(remote_tar, f.read(), user="root")
                await self._sb.commands.run(
                    f"mkdir -p {shlex.quote(request.target_path)} && "
                    f"tar -xzf {shlex.quote(remote_tar)} -C {shlex.quote(request.target_path)} && "
                    f"rm -f {shlex.quote(remote_tar)}",
                    user="root", timeout=120,
                )
            finally:
                os.unlink(tmp_path)
        else:
            with open(src, "rb") as f:
                await self._sb.files.write(request.target_path, f.read(), user="root")
        return UploadResponse()

    async def is_alive(self, *, timeout: float | None = None) -> IsAliveResponse:
        try:
            res = await self._sb.commands.run("true", user="root", timeout=timeout or 10)
            return IsAliveResponse(is_alive=res.exit_code == 0)
        except Exception as e:  # noqa: BLE001
            return IsAliveResponse(is_alive=False, message=str(e))

    async def close(self) -> CloseResponse:
        if self._bash is not None:
            try:
                await self._bash.kill()
            except Exception:  # noqa: BLE001
                pass
            self._bash = None
        return CloseResponse()


class AgsE2bDeployment(AbstractDeployment):
    """Creates/destroys an AGS sandbox via the e2b SDK and exposes an ``AgsE2bRuntime``."""

    def __init__(self, run_id: str, **kwargs: Any):
        self.run_id = run_id
        self._config = AgsE2bDeploymentConfig(**kwargs)
        self._runtime: AgsE2bRuntime | None = None
        self._sandbox: Any | None = None
        self.logger = get_logger("deployment", run_id)
        self._hooks = CombinedDeploymentHook()
        self._stopped = False
        self._holds_slot = False
        # e2b reads these from the environment.
        if self._config.domain:
            os.environ.setdefault("E2B_DOMAIN", self._config.domain)
        if self._config.api_key:
            os.environ.setdefault("E2B_API_KEY", self._config.api_key)

    def add_hook(self, hook: DeploymentHook):
        self._hooks.add_hook(hook)

    @classmethod
    def from_config(cls, config: AgsE2bDeploymentConfig, run_id: str | None = None) -> Self:
        if not run_id:
            run_id = str(uuid.uuid4())
        return cls(run_id=run_id, **config.model_dump())

    async def start(self, max_retries: int = 5) -> None:
        from e2b import AsyncSandbox

        metadata = dict(self._config.metadata or {})
        # Optional per-task image override via the AGS "x-custom-config" metadata
        # channel (see tc_scripts/test2.py). Only set when an image is provided.
        if self._config.image:
            import json

            custom = dict(self._config.custom_config or {})
            custom.setdefault("image", self._config.image)
            metadata["x-custom-config"] = json.dumps(custom)

        timeout_s = max(300, int(self._config.deployment_timeout))  # AGS min 300s
        # Respect the account-wide concurrency cap: hold a slot for the sandbox's
        # whole lifetime (released in stop()).
        await _sandbox_semaphore.acquire()
        self._holds_slot = True
        last_err: Exception | None = None
        for retry in range(max_retries):
            try:
                self._sandbox = await AsyncSandbox.create(
                    template=self._config.template, timeout=timeout_s, metadata=metadata or None
                )
                break
            except Exception as e:  # noqa: BLE001
                last_err = e
                self.logger.warning(f"AGS sandbox create failed (try {retry + 1}/{max_retries}): {e}")
                await asyncio.sleep(min(30, 2**retry))
        if self._sandbox is None:
            _sandbox_semaphore.release()
            self._holds_slot = False
            raise RuntimeError(f"Failed to create AGS sandbox after {max_retries} retries: {last_err}")

        self.logger.info(f"AGS sandbox {self._sandbox.sandbox_id} created")
        self._runtime = AgsE2bRuntime(self._sandbox, self.logger, default_timeout=self._config.timeout)
        await self._runtime.create_session(
            CreateBashSessionRequest(startup_source=["/root/.bashrc"], startup_timeout=self._config.startup_timeout)
        )

    async def stop(self):
        if self._stopped:
            return
        if self._runtime is not None:
            try:
                await self._runtime.close()
            except Exception as e:  # noqa: BLE001
                self.logger.error(f"runtime close failed: {e}")
            self._runtime = None
        if self._sandbox is not None:
            try:
                await self._sandbox.kill()
            except Exception as e:  # noqa: BLE001
                self.logger.error(f"sandbox kill failed: {e}")
            finally:
                self._sandbox = None
        if self._holds_slot:
            _sandbox_semaphore.release()
            self._holds_slot = False
        self._stopped = True

    async def is_alive(self, *, timeout: float | None = None) -> IsAliveResponse:
        if self._runtime is None:
            raise DeploymentNotStartedError("Runtime not started")
        return await self._runtime.is_alive(timeout=timeout)

    @property
    def runtime(self) -> AgsE2bRuntime:
        if self._runtime is None:
            raise DeploymentNotStartedError()
        return self._runtime

    async def __aenter__(self):
        await self.start()
        return self

    async def __aexit__(self, exc_type, exc_val, exc_tb):
        await self.stop()
