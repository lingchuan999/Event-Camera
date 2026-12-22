"""M1 acceptance: the test harness must never leave residue or kill foreign processes.

Covers the four cases required by the task book:
  1. normal exit          -> no residue within 10 s, ports released
  2. startup failure      -> partial spawn is cleaned up
  3. Ctrl+C               -> only our children are signalled
  4. foreign port holder  -> refuse to start, leave the foreign process alive

A real foreign process is used for case 4 (a plain sleep-like listener we did not
start); it must survive the whole test.
"""
import json
import os
import signal
import socket
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT))

import nettest  # noqa: E402


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def port_listening(port: int) -> bool:
    with socket.socket() as s:
        s.settimeout(0.5)
        return s.connect_ex(("127.0.0.1", port)) == 0


def pids_from_manifest(path: Path) -> list[int]:
    if not path.is_file():
        return []
    data = json.loads(path.read_text(encoding="utf-8"))
    return [e["pid"] for e in data.get("entries", [])]


def pid_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
        return True
    except (ProcessLookupError, PermissionError):
        return False


class FakeArgs:
    def __init__(self, **kw):
        self.fixture = ""
        self.work_dir = ""
        self.run_id = "run_test"
        self.rtsp_port = 0
        self.backend_port = 0
        self.gateway_port = 0
        self.fps = 25
        self.duration = 1.0
        self.users = ""
        self.no_gateway = True
        self.stop_timeout = 5.0
        self.scenario = "simulated"
        self.__dict__.update(kw)


class PortCheckTests(unittest.TestCase):
    def test_free_port_detected(self):
        port = free_port()
        self.assertTrue(nettest.port_free(port))

    def test_busy_port_detected(self):
        port = free_port()
        srv = socket.socket()
        srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        srv.bind(("127.0.0.1", port))
        srv.listen(1)
        try:
            self.assertFalse(nettest.port_free(port))
            owner = nettest.port_owner(port)
            self.assertIsInstance(owner, str)
        finally:
            srv.close()

    def test_check_ports_refuses_without_killing(self):
        """Case 4: a foreign process holds the port; we must refuse, not kill."""
        port = free_port()
        foreign = subprocess.Popen(
            [sys.executable, "-c",
             f"import socket,time;s=socket.socket();s.setsockopt(socket.SOL_SOCKET,"
             f"socket.SO_REUSEADDR,1);s.bind(('127.0.0.1',{port}));s.listen(1);"
             f"time.sleep(30)"])
        try:
            time.sleep(0.8)
            self.assertTrue(port_listening(port))
            with tempfile.TemporaryDirectory() as tmp:
                args = FakeArgs(work_dir=tmp, rtsp_port=port,
                                backend_port=free_port(), gateway_port=free_port())
                h = nettest.Harness(args)
                with self.assertRaises(nettest.PortBusy) as ctx:
                    h.check_ports()
                self.assertIn(str(port), str(ctx.exception))
            # The foreign process must still be alive and still listening.
            self.assertIsNone(foreign.poll(), "foreign process was killed")
            self.assertTrue(port_listening(port))
        finally:
            foreign.terminate()
            try:
                foreign.wait(5)
            except subprocess.TimeoutExpired:
                foreign.kill()

    def test_run_returns_4_when_port_busy(self):
        port = free_port()
        foreign = subprocess.Popen(
            [sys.executable, "-c",
             f"import socket,time;s=socket.socket();s.setsockopt(socket.SOL_SOCKET,"
             f"socket.SO_REUSEADDR,1);s.bind(('127.0.0.1',{port}));s.listen(1);"
             f"time.sleep(20)"])
        try:
            time.sleep(0.8)
            with tempfile.TemporaryDirectory() as tmp:
                args = FakeArgs(work_dir=tmp, rtsp_port=port,
                                backend_port=free_port(), gateway_port=free_port())
                rc = nettest.Harness(args).run()
                self.assertEqual(rc, 4)
            self.assertIsNone(foreign.poll(), "foreign process was killed")
        finally:
            foreign.terminate()
            try:
                foreign.wait(5)
            except subprocess.TimeoutExpired:
                foreign.kill()


class MutexTests(unittest.TestCase):
    def test_second_instance_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            lock_path = Path(tmp) / "instance.lock"
            first = nettest.InstanceLock(lock_path)
            self.assertTrue(first.acquire())
            try:
                second = nettest.InstanceLock(lock_path)
                self.assertFalse(second.acquire(), "second instance must be refused")
            finally:
                first.release()

    def test_lock_released_allows_next(self):
        with tempfile.TemporaryDirectory() as tmp:
            lock_path = Path(tmp) / "instance.lock"
            first = nettest.InstanceLock(lock_path)
            self.assertTrue(first.acquire())
            first.release()
            second = nettest.InstanceLock(lock_path)
            self.assertTrue(second.acquire())
            second.release()


class ManifestTests(unittest.TestCase):
    def test_manifest_records_and_removes(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "process_manifest.json"
            m = nettest.Manifest(path, "run_x")
            m.add("a", 1234, ["python3", "x.py"])
            m.add("b", 5678, ["python3", "y.py"])
            self.assertEqual(pids_from_manifest(path), [1234, 5678])
            m.remove(1234)
            self.assertEqual(pids_from_manifest(path), [5678])

    def test_manifest_is_written_before_spawn(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "process_manifest.json"
            nettest.Manifest(path, "run_y")
            self.assertTrue(path.is_file(), "manifest must exist before any spawn")
            data = json.loads(path.read_text(encoding="utf-8"))
            self.assertEqual(data["run_id"], "run_y")
            self.assertEqual(data["entries"], [])


class ShutdownTests(unittest.TestCase):
    def _spawn_sleeper(self, h, name):
        proc = h.spawn(name, [sys.executable, "-c", "import time; time.sleep(60)"],
                       f"{name}.log")
        return proc

    def test_normal_shutdown_leaves_no_residue(self):
        """Case 1: normal exit releases everything this run started."""
        with tempfile.TemporaryDirectory() as tmp:
            args = FakeArgs(work_dir=tmp)
            h = nettest.Harness(args)
            p1 = self._spawn_sleeper(h, "consumer")
            p2 = self._spawn_sleeper(h, "producer")
            pids = [p1.pid, p2.pid]
            self.assertTrue(all(pid_alive(p) for p in pids))
            h.shutdown("normal")
            deadline = time.monotonic() + 10
            while time.monotonic() < deadline and any(pid_alive(p) for p in pids):
                time.sleep(0.1)
            self.assertFalse(any(pid_alive(p) for p in pids),
                             "residue remained after normal shutdown")
            self.assertEqual(pids_from_manifest(Path(tmp) / "process_manifest.json"), [])

    def test_shutdown_stops_consumers_before_producers(self):
        with tempfile.TemporaryDirectory() as tmp:
            args = FakeArgs(work_dir=tmp)
            h = nettest.Harness(args)
            self._spawn_sleeper(h, "producer")   # started first
            consumer = self._spawn_sleeper(h, "consumer")  # started last
            order = []
            orig = h._owns

            def spy(pid):
                order.append(pid)
                return orig(pid)
            h._owns = spy
            h.shutdown("normal")
            # Reverse order: the consumer (added last) must be signalled first.
            self.assertEqual(order[0], consumer.pid)

    def test_startup_failure_cleans_partial_spawn(self):
        """Case 2: a child that dies during startup must not be left behind."""
        with tempfile.TemporaryDirectory() as tmp:
            args = FakeArgs(work_dir=tmp)
            h = nettest.Harness(args)
            p1 = self._spawn_sleeper(h, "first")
            # Second child exits immediately, simulating a startup failure.
            p2 = h.spawn("second", [sys.executable, "-c", "import sys; sys.exit(1)"],
                         "second.log")
            p2.wait(5)
            self.assertIsNotNone(p2.poll())
            h.shutdown("failure")
            deadline = time.monotonic() + 10
            while time.monotonic() < deadline and pid_alive(p1.pid):
                time.sleep(0.1)
            self.assertFalse(pid_alive(p1.pid), "surviving child was not cleaned up")

    def test_ctrl_c_path_signals_only_our_children(self):
        """Case 3: an unrelated process must survive our shutdown."""
        with tempfile.TemporaryDirectory() as tmp:
            foreign = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"])
            try:
                time.sleep(0.5)
                args = FakeArgs(work_dir=tmp)
                h = nettest.Harness(args)
                ours = self._spawn_sleeper(h, "ours")
                h.shutdown("signal 2")  # what the SIGINT handler calls
                self.assertFalse(pid_alive(ours.pid))
                self.assertIsNone(foreign.poll(), "unrelated process was signalled")
            finally:
                foreign.terminate()
                try:
                    foreign.wait(5)
                except subprocess.TimeoutExpired:
                    foreign.kill()

    def test_shutdown_skips_pid_no_longer_ours(self):
        """A recycled PID that no longer matches our argv must not be signalled.

        A real unrelated process is used as the stand-in for a recycled PID: it is
        registered in the manifest under an argv that does not match it, so cleanup must
        leave it alive. (PID 1 is not used because it does not exist in every
        environment, e.g. inside a container.)
        """
        with tempfile.TemporaryDirectory() as tmp:
            bystander = subprocess.Popen(
                [sys.executable, "-c", "import time; time.sleep(30)"])
            try:
                time.sleep(0.4)
                args = FakeArgs(work_dir=tmp)
                h = nettest.Harness(args)
                # Register the bystander under an argv that does not describe it.
                h.manifest.add("bogus", bystander.pid, ["definitely-not-a-real-argv"])
                self.assertFalse(h._owns(bystander.pid),
                                 "identity check must reject a mismatched argv")
                proc = self._spawn_sleeper(h, "real")
                h.shutdown("normal")
                self.assertFalse(pid_alive(proc.pid), "our own child was not stopped")
                self.assertIsNone(bystander.poll(), "a process we do not own was signalled")
            finally:
                bystander.terminate()
                try:
                    bystander.wait(5)
                except subprocess.TimeoutExpired:
                    bystander.kill()

    def test_no_residue_within_10_seconds(self):
        """Explicit timing check required by the task book."""
        with tempfile.TemporaryDirectory() as tmp:
            args = FakeArgs(work_dir=tmp)
            h = nettest.Harness(args)
            pids = [self._spawn_sleeper(h, f"c{i}").pid for i in range(3)]
            started = time.monotonic()
            h.shutdown("normal")
            while time.monotonic() - started < 10 and any(pid_alive(p) for p in pids):
                time.sleep(0.05)
            elapsed = time.monotonic() - started
            self.assertFalse(any(pid_alive(p) for p in pids))
            self.assertLess(elapsed, 10.0)


class NoGlobalKillTests(unittest.TestCase):
    def test_source_contains_no_global_kill(self):
        """A global pkill/killall would violate the Phase 4.8 lesson.

        Only executable code is inspected: the module docstring legitimately mentions
        these commands to explain why they are avoided.
        """
        import ast
        source = (ROOT / "scripts" / "nettest.py").read_text(encoding="utf-8")
        tree = ast.parse(source)
        # Collect every string literal that is NOT a docstring.
        docstrings = set()
        for node in ast.walk(tree):
            if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef,
                                 ast.AsyncFunctionDef)):
                doc = ast.get_docstring(node, clean=False)
                if doc is not None:
                    docstrings.add(doc)
        for node in ast.walk(tree):
            if not isinstance(node, ast.Constant) or not isinstance(node.value, str):
                continue
            if node.value in docstrings:
                continue
            for forbidden in ("pkill", "killall", "kill -9 -1"):
                self.assertNotIn(forbidden, node.value,
                                 f"forbidden global kill in code: {forbidden}")

    def test_no_subprocess_call_uses_a_shell_pattern_kill(self):
        """No subprocess invocation may pass a kill command through a shell."""
        import ast
        source = (ROOT / "scripts" / "nettest.py").read_text(encoding="utf-8")
        tree = ast.parse(source)
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            func = node.func
            name = getattr(func, "attr", None) or getattr(func, "id", None)
            if name not in ("run", "call", "check_output", "check_call", "Popen"):
                continue
            for arg in node.args:
                if isinstance(arg, ast.Constant) and isinstance(arg.value, str):
                    for forbidden in ("pkill", "killall"):
                        self.assertNotIn(forbidden, arg.value)


if __name__ == "__main__":
    unittest.main()
