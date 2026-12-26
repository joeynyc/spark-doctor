# Spark Doctor

Local diagnostic CLI for NVIDIA DGX Spark. Collects system, GPU, memory, Docker, runtime, network, and recipe data, applies DGX Spark-specific rules, and prints a short answer: **what is wrong, why, and what to try next.**

Read-only. No dashboard. No auto-fixes. No telemetry.

<p align="center">
  <img src="assets/spark-doctor-hero.png" alt="Spark Doctor open-source diagnostic CLI for NVIDIA DGX Spark" width="100%">
</p>

**Follow [@aijoey](https://x.com/aijoey) on X** for DGX Spark benchmarks, configs and new recipes.

## Why

DGX Spark is a new platform. When something goes wrong, the signal is scattered across `nvidia-smi`, `/proc/pressure/*`, `dmesg`, `docker info`, backend logs, forum threads, and Field Diagnostics. Owners hit the same issues repeatedly — GPU stuck in a 14 W low-power state, unified memory pressure stalling inference, thermal shutdowns, Docker runtime not registered, recipes with `tensor_parallel_size` set for a multi-GPU box.

Spark Doctor collects those signals in one command, applies DGX Spark-specific rules, and tells you the likely cause and the next step — in plain English, with the evidence attached.

## Install

```bash
git clone https://github.com/joeynyc/spark-doctor.git && cd spark-doctor
python3 -m venv .venv && source .venv/bin/activate
pip install -e .
```

Requires Python 3.11+.

### Nix

```bash
nix run github:joeynyc/spark-doctor -- scan
```

On NixOS, add the flake as an input and install the package:

```nix
inputs.spark-doctor = {
  url = "github:joeynyc/spark-doctor";
  inputs.nixpkgs.follows = "nixpkgs";
};

# in a module
environment.systemPackages = [
  inputs.spark-doctor.packages.${pkgs.stdenv.hostPlatform.system}.default
];
```

The package does not bundle `nvidia-smi`, `docker` or the other tools the
collectors call. It uses the ones on the host `PATH`, so it reports on the
system's own driver and runtime.

## Commands

```bash
spark-doctor scan                              # full scan + diagnosis
spark-doctor scan --json scan.json --markdown report.md
spark-doctor scan --python /path/to/workload/.venv/bin/python
spark-doctor doctor --from scan.json           # re-run rules on saved scan
spark-doctor report --from scan.json --format {markdown,forum,github}
spark-doctor recipe check recipe.yaml
spark-doctor anonymize scan.json --out redacted.json
spark-doctor self-test
spark-doctor version
```

Exit codes for `scan` and `doctor`: `0` clean · `1` warning · `2` critical · `3` incomplete diagnosis (collector or rule failure). Incomplete diagnosis takes precedence over finding severity; existing warning/critical findings remain visible. Exporting a report succeeds with `0` even if the saved diagnosis is incomplete; the exported report retains that status. Any command that cannot write an output file (`--json`, `--markdown`, `--out`, or the default `.spark-doctor/reports/` save) prints a one-line error and exits `3`; `scan` still prints its findings first and writes the other outputs.

Report files are created owner-only (`0600`), and `.spark-doctor/reports/` is created `0700`. Each scan saves to a new timestamped file and never overwrites an earlier one.

CUDA/package checks inspect `python3` on PATH unless you select a workload interpreter with `--python`. Reports identify the selected environment; a scan does not inspect other virtual environments or container Python installations automatically. If PyTorch cannot be imported there, its CUDA compatibility has not been assessed.

An explicitly CPU-tagged PyTorch build with no CUDA support produces a warning for the selected interpreter. This does not establish whether a separate GPU container or another environment is working; an intentionally CPU-only host environment can ignore the warning.

## What it detects

| ID | Detects |
|---|---|
| `power.low_draw_under_load` | High GPU utilization with suspiciously low power draw (e.g. 14 W cap). Downgraded to info when the GPU clock is normal, since memory-bound decode draws little power at boost clock. |
| `thermal.shutdown_risk` | GPU temp ≥ 85/90 C, or a thermal message in this boot's kernel log. |
| `memory.uma_pressure` | Low `MemAvailable`, memory PSI `avg10` (percent of time stalled: warning at full ≥ 1% or some ≥ 10%, critical at full ≥ 5%), or heavy swap use. |
| `runtime.docker_unhealthy` | Docker/NVIDIA container runtime missing or misconfigured. |
| `backend.multiple_heavy_models` | Two or more heavy model servers (≥ ~1 GB RSS) running concurrently, whether different backends or separate instances of the same backend. Worker processes (e.g. vLLM `EngineCore`) count toward their parent server. Scans saved without parent PIDs only compare distinct backends. |
| `cuda.torch_cu12_wheel` | A CUDA 12 PyTorch build with no kernels GB10 can run (e.g. the cu126 wheels); cu128+ wheels with `sm_120` kernels are not flagged, and builds that carry PTX (`compute_*`) get the milder `cuda.sm121_not_in_arch_list` warning. |
| `cuda.libcudart_missing` | Package linked against a CUDA runtime (`libcudart.so.N`) that is not installed. |
| `cuda.sm121_not_in_arch_list` | PyTorch build ships no kernels that run on GB10 (`sm_120`, `sm_121`, or `sm_121a`); arch-specific `sm_120a` alone does not count. |
| `cuda.nvcc_toolkit_mismatch` | `nvcc` on PATH is a CUDA 12 or older toolkit on GB10. |
| `backend.kv_cache_oom` | vLLM "No available memory for the cache blocks" in the system journal, on a line that mentions vLLM. Weights, activation memory or CUDA graphs used vLLM's whole memory budget, a distinct failure from host `memory.uma_pressure`. |
| `memory.oom_killer` | Kernel OOM killer fired this boot (critical), or a container hit its own memory limit (warning). |
| `gpu.xid_error` | `NVRM: Xid` GPU errors this boot; Xids that point to a driver, firmware or hardware fault are critical, as is an Xid 154 asking for a reset or reboot; application-class ones and contained memory errors (92, 94) are a warning. |
| `network.nic_link_below_1g` | An active interface with a known link speed below 1 Gb/s. |
| `backend.nemotron_v3_discards_primed_reasoning` | vLLM 0.22.1 in the inspected Python environment and a process launched from that environment's `bin` directory using the `nemotron_v3` reasoning parser; prompt priming still needs manual verification. |
| `cuda.aarch64_prebuilt_wheel_gap` | Optional flash-attn or bitsandbytes imports fail or report a CPU-only build on aarch64 + GB10. |
| `cuda.torch_cpu_only` | The selected Python successfully imports an explicitly CPU-tagged PyTorch build with no CUDA support. |

OOM, Xid and thermal log checks search the whole current-boot kernel log (`dmesg` and `journalctl -k -b`), not just a recent tail. They only accept kernel-provenance text: any local process can write to the general system journal, so text there never produces these findings. If neither kernel source is readable (for example `dmesg` is restricted and you cannot read the journal), the logs collector note says so and these checks do not run.

Recipe validator checks tensor-parallel vs GPU count, container image registry (an image must be a known repository exactly, optionally followed by a `:tag` or `@digest`), arm64 compatibility, memory budget, and aggressive `gpu_memory_utilization` / context lengths.

Recipe fields reject unknown keys and invalid numeric values. Tensor parallelism must fit the declared `nodes × gpus_per_node` capacity; single-node recipes also respect `--gpus`. Remote-node capacity is declared, not discovered. Available-memory and architecture checks require `--mem-available-gb` and `--arch`, respectively.

A critical low-power finding requires at least three consecutive qualifying samples, each with a GPU clock at or below 875 MHz (owners measured stuck units at 500-851 MHz). Missing readings, recovered readings, or timestamp gaps break the sequence. A sustained run with missing or mixed clocks is a warning; it and transient readings prompt confirmation and resampling rather than power-cycle advice.

Recipes can also declare `runtime.command`, `runtime.quantization`, and an optional top-level `is_moe` override. For vLLM, `--enforce-eager` produces an informational memory/throughput tradeoff note. MXFP4 MoE recipes produce a compatibility warning, not an automatic failure: support depends on the vLLM build and MoE backend. See the [vLLM SM120/SM121 backend documentation](https://docs.vllm.ai/en/latest/features/quantization/b12x/).

Docker collection recognizes named NVIDIA runtimes, runtime hooks, and CDI evidence. In `/etc/cdi` and `/var/run/cdi`, only `.yaml`/`.yml`/`.json` spec files declaring `kind: nvidia.com/gpu` count. The optional `nvidia-ctk cdi list` probe counts NVIDIA GPU device names; failed probes are recorded in collector notes. Optional GPU package imports run in a separate subprocess so a native crash cannot discard the core PyTorch probe results. Python probes run from an empty temporary directory with `-B`, so files in the directory you scan from cannot shadow the modules being inspected; `PYTHONPATH` is still honored.

Firmware probes (`fwupdmgr`, `mokutil`, `dmidecode`), a missing `dpkg-query`, and an absent Docker install do not make a scan incomplete: firmware notes are informational, and missing Docker is reported as a finding.

## Privacy

Reports are anonymized by default:

- Locally detected hostname/username and recognized home paths replaced; imported hostnames are inferred from `uname` when available. A username that is part of a longer name (`nvidia-smi`, `nvcr.io/nvidia/…`) is left intact, as is a username or hostname equal to a model server's name (`vllm`, `ollama`).
- All IPv4 addresses (private, public, CGNAT, link-local), IPv6 (including global, link-local, and scoped addresses), and MAC addresses redacted unless `--include-network-identifiers`. Dotted version strings are not treated as addresses.
- Email addresses redacted.
- Hardware serial/UUID fields, English firmware serial-number/UUID lines, and NVIDIA GPU UUIDs redacted. Firmware probes use a per-process C locale for stable labels without changing system settings. Firmware model GUIDs and version numbers are preserved. `--include-network-identifiers` does not expose hardware identifiers; only `--include-sensitive-data` bypasses this protection on scans and exports.
- HF, NGC, OpenAI, GitHub, bearer, JWT, and SSH-key patterns redacted, as are `Authorization` header values.
- Credentials in process arguments (including `--api-key VALUE`, every key after vLLM's `--api-key`, `curl -u user:pass`, `docker login -p`), URL userinfo (`scheme://user:pass@host`), and structured secret fields redacted. Dictionary keys are redacted as well as values.
- Logs (`dmesg`, `journalctl`) are read locally so log-based checks can run. By default a saved scan keeps only the individual log lines that matched a check (`log_evidence`, tagged kernel or journal), redacted like the rest of the report, so `doctor --from` reproduces the same log-based findings. Full raw log tails (last 200 `dmesg` lines and 300 journal lines) are saved only with `--include-logs`. `--no-logs` skips reading logs entirely.

`doctor` and `report` reapply redaction to imported scans by default. `--include-network-identifiers` keeps network identifiers; `--include-sensitive-data` explicitly keeps raw data, including credentials, and replaces the old `scan --no-anonymize` option. Review any report before sharing: automatic redaction cannot recognize every possible secret.

Imported raw logs may still contain bare source usernames when the source identity is unknown, and older firmware captures with translated labels may retain identifiers. Review those captures before sharing.

Scans saved by older versions without `log_evidence`: raw `dmesg_tail` / `journal_tail` are re-checked (journal lines count as kernel lines only in `<host> kernel:` syslog form). If neither evidence nor raw logs were saved, `doctor` keeps the original log-based findings and marks them as carried over from the original scan.

## Safety

No package installs, driver updates, process kills, reboots, clock locking, or power changes. All fixes are instructions.

Docker checks only use local Unix sockets, including a configured rootless socket. A remote Docker host/context is recorded as an incomplete check and is never contacted.

## Development

```bash
pip install -e '.[dev]'
pytest
```

New rules go in `src/spark_doctor/rules/`, register in `rules/engine.py`, add a fixture in `tests/fixtures/`, add a test.

GitHub Actions runs the test suite and CLI self-test on Python 3.11–3.14. Collector regression tests use mocked command results and do not require GPU hardware or a Docker daemon.

## License

MIT.
