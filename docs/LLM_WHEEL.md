# The prebuilt LLM wheel: design, review and first publish

`llama-cpp-python` is the only part of KlangPipe that normally needs a compiler.
This page explains why, how the published-wheel path works, what to click to
create the first wheel, and the review that shaped it.

## Why a wheel has to be published

| source | what it has | usable on glibc Linux? |
|--------|-------------|------------------------|
| PyPI | sdist only | no, it compiles |
| `abetlen.github.io/.../whl/cpu` | `linux_x86_64` wheels | **no** - musl/Alpine binaries |
| `abetlen.github.io/.../whl/cu121` | `linux_x86_64` wheels | **no** - same musl problem |
| our `llm-wheel-v1` release | glibc wheel built on Ubuntu 22.04 | yes |

A musl wheel installs cleanly and then fails at import with
`libc.musl-x86_64.so.1: cannot open shared object file`. That is why the
installer rejects that index path on glibc and why the release asset exists.

## First publish: exactly what to click

1. Open <https://github.com/Daniel-debug-boop/KlangPipe>.
2. Click the **Actions** tab.
3. In the left sidebar, click **LLM wheel (no local compile)**.
4. On the right, click **Run workflow**, leave the branch on **main**, leave
   `version` at `0.3.38` and `release_tag` at `llm-wheel-v1`.
5. Click the green **Run workflow** button in the dropdown.
6. Watch the run (15-25 minutes on a hosted runner: it compiles llama.cpp).
7. When it finishes, open **Releases** and confirm `llm-wheel-v1` contains
   `cpu/llama_cpp_python-0.3.38-py3-none-linux_x86_64.whl` and `cpu/index.txt`.

After that, a clean machine installs with no compiler:

```bash
./scripts/install_system.sh --no-compile --with-llm
```

Command-line equivalent of the clicks:

```bash
gh workflow run llm-wheel.yml -f version=0.3.38 -f release_tag=llm-wheel-v1
gh run watch
```

### CUDA

Hosted runners have no CUDA toolkit, so the workflow builds CPU only. On a GPU
machine with the toolkit installed:

```bash
./scripts/build_llm_wheel.sh --cuda --publish llm-wheel-v1
```

The installer already prefers the CUDA wheel when `nvidia-smi` answers
(`cuda/index.txt` alongside `cpu/index.txt`).

## Before the first publish

The release not existing is a normal state, not an error:

- **Default install**: the engine step reports what is missing, does not start a
  20-minute compile, and suggests `--with-llm`. The probe result is cached in
  `.aivoice/llm-wheel-probe`, so later installs do not re-ask GitHub for 24 hours.
- **`--with-llm`**: builds once locally and caches the wheel, as before.
- **`--no-compile`**: fails with a non-zero exit and the Actions URL to click,
  because a pipeline must never silently end up without the rewrite stage.

## Code review of this turn's changes

Findings that changed the code, most serious first.

1. **The CUDA job could not work (blocker).** The workflow compiled with
   `-DGGML_CUDA=on` on `ubuntu-22.04`, which has no CUDA toolkit, so the job
   would have failed every time. Removed from CI; CUDA is now built by
   `scripts/build_llm_wheel.sh --cuda` on a machine that has the toolkit, and
   uploaded to the same release.
2. **`ci_sim_call.sh` lost its own diagnostics.** `cmd > log; status=$?` under
   `set -e` exits before `status` is read, so a failing simulated call printed
   nothing. Replaced with `if ! cmd; then tail -n 30 log; exit 1; fi`.
3. **Release probing was noisy and repeated.** `find_release_wheel` hit GitHub on
   every install and treated a missing release like a broken wheel. It now
   returns three states (found / release missing / no wheel for this host), and a
   missing release is remembered in `.aivoice/llm-wheel-probe` for 24 hours.
4. **Leaked temp directories.** Each published-wheel install left a `mktemp -d`
   behind; every exit path now removes it.
5. **Dead state.** `LLM_WHEEL_VERSION` was assigned and never read; removed.
   GPU detection also ran when the LLM stage was disabled; now guarded by
   `--no-llm`.
6. **The tag was ignored on tag pushes.** `TAG` read only `inputs.release_tag`,
   so pushing `llm-wheel-v2` would have published to `v1`. It now prefers
   `github.ref_name` when the trigger is a tag, then the input, then the default.
7. **The workflow was three times longer than the job needs.** Two jobs, artifact
   round-trip and a Python matrix that produced identical `py3-none` wheels are
   gone: one job, one wheel, one index file. The wheel itself is built by
   `scripts/build_llm_wheel.sh`, which a developer can also run locally.

## Verified end to end (2026-12-01)

`scripts/build_llm_wheel.sh` was run with `PIP_NO_CACHE_DIR=1` (a real compile,
not a cached wheel) and produced `llama_cpp_python-0.3.38-py3-none-linux_x86_64.whl`
(sha256 `f1d069bb09aacde3f53dfdedbf9b0699611c21220b45ab0dc5cb956c6cb63259`).
The generated `index.txt` passes `sha256sum -c`, and a fresh `python -m venv`
installs that wheel with `--no-cache-dir` and imports `llama_cpp` as 0.3.38. The
workflow's build step is therefore known to work before the release exists;
only the publish step remains to be exercised.

## Guarantees the installer keeps

- The downloaded wheel is verified against the `sha256` in `index.txt` before it
  is installed; a mismatch is ignored rather than installed.
- An incompatible published wheel (different libc, broken binary) is detected by
  attempting the import (`verify_llm`) and falls through to the next tier.
- `--no-compile` never compiles and never exits 0 without the engine.
- Whatever tier succeeds, the wheel is copied into `~/.cache/aivoice/wheels`, so
  the next install is offline and instant.
