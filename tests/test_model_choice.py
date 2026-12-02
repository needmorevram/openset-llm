"""--model (Inkling 2 Mini beside Bonsai) and --model-file, in install.sh, serve and start."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
GGUF_STUB = b"GGUF" + (3).to_bytes(4, "little") + b"\x00stub weights"


def engine_value(name):
    for line in (ROOT / "engines/inkling2/engine.sh").read_text().splitlines():
        if line.startswith(name + "="):
            return line.split("=", 1)[1].split()[0]
    raise KeyError(name)


def executable(path, content):
    path.write_text(content)
    path.chmod(0o755)


class ServeModelChoice(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.home = Path(self.directory.name)
        self.prefix = self.home / "inkling2-mini"
        (self.prefix / "bin").mkdir(parents=True)
        (self.prefix / "models").mkdir()
        (self.prefix / "models/model.gguf").touch()
        executable(self.prefix / "bin/llama-server", "#!/usr/bin/env python3\nimport json, sys\nprint(json.dumps(sys.argv[1:]))\n")

    def serve(self, *args):
        return subprocess.run(["bash", str(ROOT / "serve"), *args], env={**os.environ, "OPENSET_LLM_HOME": str(self.home)},
                              capture_output=True, text=True, timeout=10)

    def test_inkling_runs_its_own_install_with_its_own_settings(self):
        result = self.serve("--model", "inkling2-mini", "--threads", "4")
        self.assertEqual(result.returncode, 0, result.stderr)
        argv = json.loads(result.stdout)
        self.assertEqual(argv[argv.index("-m") + 1], str(self.prefix / "models/model.gguf"))
        self.assertEqual(argv[argv.index("-c") + 1], engine_value("MODEL_CTX"))
        self.assertEqual(argv[argv.index("-t") + 1], "4")
        self.assertEqual(argv[argv.index("--alias") + 1], "inkling2-mini")
        for bonsai_flag in ("--spec-type", "--cache-ram", "--ctx-checkpoints", "--reasoning"):
            self.assertNotIn(bonsai_flag, argv)
        self.assertIn("serving inkling2-mini", result.stderr)

    def test_bonsai_only_switches_are_refused(self):
        for switch in (["--spec"], ["--kv6"], ["--kv8"], ["--multi", "2"], ["--spec-adapt"], ["--fl128"]):
            with self.subTest(switch=switch):
                result = self.serve("--model", "inkling2-mini", *switch)
                self.assertEqual(result.returncode, 2, result.stderr)
                self.assertIn("not available for inkling2-mini", result.stderr)
                self.assertEqual(result.stdout, "")

    def test_own_alias_and_context_win(self):
        result = self.serve("--model", "inkling2-mini", "--ctx", "8192", "--", "--alias", "mine")
        self.assertEqual(result.returncode, 0, result.stderr)
        argv = json.loads(result.stdout)
        self.assertEqual(argv[argv.index("-c") + 1], "8192")
        self.assertEqual(argv.count("--alias"), 1)
        self.assertEqual(argv[argv.index("--alias") + 1], "mine")

    def test_unknown_model_and_missing_install(self):
        result = self.serve("--model", "nope")
        self.assertEqual(result.returncode, 2)
        self.assertIn("unknown model: nope", result.stderr)
        shutil.rmtree(self.prefix)
        result = self.serve("--model", "inkling2-mini")
        self.assertEqual(result.returncode, 1)
        self.assertIn("./install.sh --model inkling2-mini", result.stderr)


class InstallModelChoice(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.work = Path(self.temp.name)
        self.prefix = self.work / "installation"
        self.tools = self.work / "tools"
        self.tools.mkdir()
        (self.prefix / "bin").mkdir(parents=True)
        (self.prefix / "models").mkdir()
        executable(self.prefix / "bin/llama-server", "#!/bin/sh\nexit 0\n")
        for name in ("dirname", "uname", "grep", "cut", "sed", "awk", "cat", "mkdir", "id", "mv", "rm", "touch",
                     "head", "mktemp", "basename", "ln", "cksum", "tr"):
            found = shutil.which(name)
            if found:
                (self.tools / name).symlink_to(found)
        executable(self.tools / "df", "#!/bin/sh\nprintf 'Filesystem 1024-blocks Used Available Capacity Mounted\nfixture 999999999 0 999999999 0%% /\n'\n")
        executable(self.tools / "du", "#!/bin/sh\nprintf '0 fixture\n'\n")
        executable(self.tools / "python3", "#!/bin/sh\nexit 0\n")
        executable(self.tools / "curl", "#!/bin/sh\nprintf download >> \"$DOWNLOAD_LOG\"\nexit 22\n")
        self.env = {**os.environ, "OPENSET_LLM_HOME": str(self.prefix), "PATH": str(self.tools),
                    "DOWNLOAD_LOG": str(self.work / "downloads")}
        self.env.pop("OPENSET_LLM_BIN_URL", None)

    def install(self, *args, script=ROOT / "install.sh"):
        return subprocess.run(["/bin/bash", str(script), *args], env=self.env, text=True, capture_output=True, timeout=15)

    def test_model_file_is_linked_instead_of_downloaded(self):
        local = self.work / "elsewhere/my-model.gguf"
        local.parent.mkdir()
        local.write_bytes(GGUF_STUB)
        result = self.install("--model-only", "--no-mtp", "--model-file", str(local))
        self.assertEqual(result.returncode, 0, result.stderr)
        model = self.prefix / "models/model.gguf"
        self.assertTrue(model.is_symlink())
        self.assertEqual(model.resolve(), local.resolve())
        self.assertEqual(local.read_bytes(), GGUF_STUB)
        self.assertFalse((self.work / "downloads").exists())

    def test_model_file_that_is_not_gguf_is_refused(self):
        local = self.work / "page.html"
        local.write_text("<html>sign in</html>")
        result = self.install("--model-only", "--no-mtp", "--model-file", str(local))
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("is not a GGUF model file", result.stderr)
        self.assertFalse(os.path.lexists(self.prefix / "models/model.gguf"))
        self.assertFalse(os.path.lexists(self.prefix / "models/base.gguf"))

    def test_inkling_model_file_of_the_old_format_is_refused_before_any_work(self):
        # files made before upstream #32704 name the architecture inkling2; the engine reads inkling2_loop
        old = self.work / "old.gguf"
        old.write_bytes(GGUF_STUB + b"\x00general.architecture\x00inkling2\x00inkling2.block_count\x00" + b"\x00" * 64)
        current = self.work / "current.gguf"
        current.write_bytes(GGUF_STUB + b"\x00general.architecture\x00inkling2_loop\x00inkling2_loop.block_count\x00")
        result = self.install("--model", "inkling2-mini", "--model-file", str(old))
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("is not the inkling2_loop architecture", result.stderr)
        self.assertIn("2026-11-21", result.stderr)
        self.assertNotIn("CPU:", result.stdout)   # refused before the machine checks, the build or a download
        self.assertFalse((self.work / "downloads").exists())
        result = self.install("--model", "inkling2-mini", "--model-file", str(current), "--check")
        self.assertNotIn("model file", result.stderr)

    def test_inkling_engine_id_names_its_commit_and_covers_its_patches(self):
        source = self.work / "source"
        (source / "engines/inkling2").mkdir(parents=True)
        (source / "patches").mkdir()
        (source / "kernels").mkdir()
        shutil.copy(ROOT / "install.sh", source / "install.sh")
        for name in ("engine.sh", "apply.sh"):
            shutil.copy(ROOT / "engines/inkling2" / name, source / "engines/inkling2" / name)
        first = self.install("--model", "inkling2-mini", "--engine-id", script=source / "install.sh")
        self.assertEqual(first.returncode, 0, first.stderr)
        self.assertTrue(first.stdout.startswith(engine_value("ENGINE_SHA") + " "), first.stdout)
        (source / "engines/inkling2/patches").mkdir()
        (source / "engines/inkling2/patches/0001-kernel.patch").write_text("a kernel")
        second = self.install("--model", "inkling2-mini", "--engine-id", script=source / "install.sh")
        self.assertEqual(second.returncode, 0, second.stderr)
        self.assertNotEqual(first.stdout, second.stdout)
        bonsai = self.install("--engine-id", script=source / "install.sh")
        self.assertTrue(bonsai.stdout.startswith("e3de715"), bonsai.stdout)

    def test_inkling_has_no_prebuilt_engine(self):
        for args in (["--prebuilt"], ["--bin-url", "https://example.invalid/engine.tar.gz"]):
            with self.subTest(args=args):
                result = self.install("--model", "inkling2-mini", *args)
                self.assertNotEqual(result.returncode, 0)
                self.assertIn("no prebuilt engine exists for inkling2-mini", result.stderr)
                self.assertFalse((self.work / "downloads").exists())


class StartModelChoice(unittest.TestCase):
    def test_first_run_installs_the_chosen_model(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            app, tools, home = root / "app", root / "tools", root / "home"
            for path in (app, tools, home):
                path.mkdir()
            shutil.copyfile(ROOT / "start", app / "start")
            executable(app / "install.sh", '#!/bin/sh\nprintf "%s\\n" "$@" > "$INSTALL_LOG"\n'
                       'mkdir -p "$OPENSET_LLM_HOME/inkling2-mini/bin" "$OPENSET_LLM_HOME/inkling2-mini/models"\n')
            executable(app / "serve", '#!/bin/sh\nprintf "%s\\n" "$@" > "$SERVE_LOG"\n')
            for name in ("dirname", "bash", "printf", "mkdir"):
                (tools / name).symlink_to(shutil.which(name))
            env = {**os.environ, "OPENSET_LLM_HOME": str(home), "PATH": str(tools), "INSTALL_LOG": str(root / "install"),
                   "SERVE_LOG": str(root / "serve")}
            result = subprocess.run(["bash", str(app / "start"), "--model", "inkling2-mini", "--no-webui"], env=env,
                                    text=True, capture_output=True, timeout=5)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual((root / "install").read_text().split(), ["--model", "inkling2-mini"])
            self.assertEqual((root / "serve").read_text().split(), ["--model", "inkling2-mini", "--no-webui"])


if __name__ == "__main__":
    unittest.main()
