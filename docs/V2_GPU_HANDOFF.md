# V2 NVIDIA laptop handoff

Use the fork's `feature/v2-calibration-validation` branch. The workflow
runs from PowerShell, Command Prompt, or a Linux shell using Python.
Use Python 3.11 or 3.12 and a matched CUDA-enabled PyTorch and torchvision
pair. Install the official wheels using the [PyTorch selector](https://pytorch.org/get-started/locally/)
for the laptop's OS and NVIDIA driver. Activate the virtual environment
before running these commands.

```text
git clone --branch feature/v2-calibration-validation https://github.com/KiranBelsare/execution-state-verification-scheduling.git
cd execution-state-verification-scheduling
python -m pip install -r requirements-gpu-handoff.txt
python -c "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available())"
python -m scripts.prepare_v2_gpu_inputs
```

The preparation command downloads the two pinned public assets into
`data/` and `models/`, verifies them and the bundled MobileNet checkpoint
with SHA-256, and writes `configs/v2/checkpoints.local.json`. The bundled
state dict is the exact team-trained model used in earlier V2 campaigns.
Its [training manifest and split](../evidence/integration/cifar10)
record its origin and held-out accuracy. Checkpoints and CIFAR data
never need to be regenerated for the handoff.

## Smoke test first

```text
python -m scripts.run_v2_gpu_handoff --profile smoke --output artifacts_v2/laptop-smoke
```

This runs the regression suite, a short matched-budget CUDA benchmark,
and small FP16/BF16 campaigns. On an NVIDIA GPU without native BF16,
add `--precision fp16` to both the smoke and full commands and record
the resulting BF16 gap. If the CUDA indicator is false, check the NVIDIA
driver and the installed PyTorch build before proceeding.

If an older checkout reported `median CUDA with indices output` in
deterministic mode, fetch the updated branch. The corrected benchmark
computes its reference medians on the CPU and keeps the inference and
ranking on CUDA. Use a new output directory such as
`artifacts_v2/laptop-smoke-fixed` after updating because each run is pinned
to the source that launched it.

For the Windows installer retry, use the same Python environment and a
new smoke output directory after updating the checkout. The installer
publishes verified files with a same-volume rename and an installer
lock, so it works without hard-link support. Keep the earlier completed
full run with its original commit and manifest.

## Full evidence run

```text
python -m scripts.run_v2_gpu_handoff --profile full --output artifacts_v2/laptop-full
```

The full profile runs EXP_001–007 at the historical batch size of 64.
It runs the same matched-budget methods on a new 264-image CIFAR-10
slice with eight draws per input and model. It uses an 80-image disjoint
reference slice and separate precision-pilot inputs. The per-model
weighted residual-harm target remains 10%. The report records actual
misses, replay counts, uncertainty intervals, and instrumented timing.
A failed harm target is a valid outcome to retain.

Each stage writes its own command, log, results and completion marker.
After interruption, rerun the exact command to reuse completed stages.
Failed attempts are preserved and retried in a new attempt directory.
If the code, environment, or command changes, use a fresh output
directory. Outputs should stay outside the tracked historical artifacts.

Share the complete `laptop-full` directory with the team. It contains
the run provenance, original and V2 tests, legacy GPU results, and
per-model paired records. Keep it local until you have reviewed its
contents. A GPU software-injection run addresses numerical reproduction
and runtime measurement. A physical fault source, deployment guarantees,
and a quantized INT8 graph remain separate work.
