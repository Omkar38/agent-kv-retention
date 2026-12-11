# SeaWulf execution — Week 9 prefill calibration

This directory contains all files needed to run the Week 9 prefill benchmark
and cost-model sensitivity analysis on Stony Brook's SeaWulf A100 partition.

**Paths resolve to the submitting user's scratch.** Every script defaults to
`/gpfs/scratch/$USER`; set `SCRATCH_ROOT` to relocate. The Slurm log paths use
Slurm's `%u` substitution, which Slurm expands but shell variables are not —
so `results/` must exist before `sbatch`.

- Working repository: /gpfs/scratch/$USER/agent-kv-retention
- All generated outputs: **/gpfs/scratch/$USER/results**
- Python environment: results/venv
- Downloaded model: results/models/Llama-3.1-8B (default)
- Run artifacts: results/week9_JOBID/
- Slurm logs: results/week9_JOBID.out and results/week9_JOBID.err

The repository and its scripts live outside results, but no measurements,
manifests, logs, model downloads, Python environments or caches are written
elsewhere intentionally.

## 1. Log in and check out the frozen implementation

From your local computer:

~~~bash
ssh <your-netid>@milan.seawulf.stonybrook.edu
~~~

On SeaWulf:

~~~bash
mkdir -p /gpfs/scratch/$USER/results
cd /gpfs/scratch/$USER
git clone https://github.com/Omkar38/agent-kv-retention.git agent-kv-retention
cd agent-kv-retention
git checkout --detach 1f07d30ed4164e49536a9431d445da7a47607fac
~~~

If you already have the repository instead of cloning again:

~~~bash
cd /gpfs/scratch/$USER/agent-kv-retention
git fetch origin
git checkout --detach 1f07d30ed4164e49536a9431d445da7a47607fac
~~~

## 2. Install packages (once, on the login node)

~~~bash
cd /gpfs/scratch/$USER/agent-kv-retention
bash seawulf/setup_week9.sh \
  2>&1 | tee /gpfs/scratch/$USER/results/week9_setup.log
~~~

This uses SeaWulf's Python module and makes a Python venv under results/venv.
It installs CUDA-enabled PyTorch, Transformers, Accelerate, the Week 4
requirements and the Hugging Face Hub client. It also executes the Week 9
CPU-only unit tests. It loads python/3.12.0: Milan's python/3.11.2 is built
without the ssl module, so pip cannot reach PyPI under it. If you change the
Python module, change it in BOTH setup_week9.sh and week9_a100.slurm or the
venv will not match the job.

## 3. Stage the model before submitting the GPU job

~~~bash
bash seawulf/stage_week9_model.sh \
  2>&1 | tee /gpfs/scratch/$USER/results/week9_model_download.log
~~~

The current default is meta-llama/Llama-3.1-8B (gated; accept the model license and configure HF_TOKEN or a Hugging Face login first). Qwen/Qwen2.5-7B is an ungated alternative. Weights and Hugging Face caches are stored within results/. The download may
be large and requires network access; check scratch quota and SeaWulf policies.
If the login node cannot reach Hugging Face, download or copy a compatible
local Hugging Face model directory (with config.json and weights) to
results/models/Llama-3.1-8B (or the selected model directory) before submitting. This script is a staging action;
the Slurm job deliberately runs with offline model loading.

**Historical measurement provenance:** both committed jobs used float16. The current script defaults to bfloat16. Set the model, context list, logits mode and dtype explicitly when reproducing a historical configuration.

## 4. Submit to the A100 GPU partition

~~~bash
module load slurm
sinfo -p a100
cd /gpfs/scratch/$USER/agent-kv-retention
sbatch seawulf/week9_a100.slurm
squeue -u "$USER"
~~~

The current job requests ONE A100 GPU, four CPU threads, 50 GB system RAM and 30 minutes. By default it benchmarks 1,024 / 4,096 / 16,384 / 32,768 / 65,536 tokens with two warmups and five measured repetitions each. It runs CPU unit tests,
records GPU and software details, and computes break-even sensitivity under
both fixed and proportional c modes. The GPU job itself requires no network
connection.

All artifacts go to:

    /gpfs/scratch/$USER/results/week9_<SLURM_JOB_ID>/

Expected:
- prefill_measurements.csv — observed per-run prefill durations
- prefill_measurements.json — benchmark metadata
- break_even_scenarios.csv — modeled B, c, b sensitivity
- calibration_manifest.json — measurement summary and assumptions
- python_packages.txt, nvidia_smi.txt, git_commit.txt — reproducibility info
- tmp/ — temporary job workspace

Slurm logs are separate but also inside the results directory:

    /gpfs/scratch/$USER/results/week9_<SLURM_JOB_ID>.out
    /gpfs/scratch/$USER/results/week9_<SLURM_JOB_ID>.err

## 5. Check progress and results

~~~bash
squeue -u "$USER"
ls -lh /gpfs/scratch/$USER/results/week9_*
tail -n 50 /gpfs/scratch/$USER/results/week9_<JOBID>.out
cat /gpfs/scratch/$USER/results/week9_<JOBID>.err
~~~

Replace <JOBID> with the Slurm job ID. Once finished, inspect
break_even_scenarios.csv and calibration_manifest.json. A problem downloading
a model, denied A100 allocation, unsupported torch/CUDA combination or OOM
must be fixed before results can be interpreted.

## Limitations and next work

Prefill measurements estimate the B component under this specific GPU, model,
dtype and input lengths. They do NOT calibrate c (lost service capacity from
retaining KV memory), queueing under concurrent requests, or isolated KV
memory demand. The 65,536-token maximum of the Llama run is shorter than the approximately
122K-token median context of the held-out traces, so extrapolation to those
contexts must be identified rather than reported as directly measured.

Re-running the matched policies with the nonlinear fitted prefill cost and calibrating c remain future work. No official 357,161-row
33-column dataset or previous experiment results are modified by this job.

## Historical benchmark settings

The committed Qwen and Llama measurement files are already in `results/calibration/`. To request configurations corresponding to the report (subject to hardware availability):

```bash
# Qwen 1K–8K, all-position logits
export WEEK9_MODEL_ID=Qwen/Qwen2.5-7B WEEK9_CONTEXTS=1024,2048,4096,8192 WEEK9_LOGITS=all WEEK9_DTYPE=float16
bash seawulf/stage_week9_model.sh
sbatch seawulf/week9_a100.slurm

# Llama 1K–64K, final-position logits
export WEEK9_MODEL_ID=meta-llama/Llama-3.1-8B WEEK9_CONTEXTS=1024,4096,16384,32768,65536 WEEK9_LOGITS=last WEEK9_DTYPE=float16
bash seawulf/stage_week9_model.sh
sbatch seawulf/week9_a100.slurm
```

Actual historical jobs: [Qwen 2468998](../results/calibration/week9_a100_2468998/RESULTS.md) and [Llama 2470268](../results/calibration/week9_llama31_8b_2470268/RESULTS.md). No new GPU job is needed to reproduce the scaling fit from saved measurements.
