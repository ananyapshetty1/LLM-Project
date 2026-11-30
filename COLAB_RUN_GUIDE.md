# Colab run guide — exact cell order

The original Colab ZIP has older analysis scripts. Upload the refreshed `LLM_Project_updated.zip` from the project folder to Drive before following these steps. Run cells in order. Do not install or replace PyTorch: retain Colab's GPU-enabled build.

## Cell 1 — Mount Drive and unpack

```python
from google.colab import drive
drive.mount('/content/drive')
!mkdir -p /content/work
!unzip -oq '/content/drive/MyDrive/LLM_Project_updated.zip' -d /content/work
%cd /content/work
```

## Cell 2 — Verify the GPU before installing packages

```python
!nvidia-smi
import torch
print('torch:', torch.__version__)
print('CUDA available:', torch.cuda.is_available())
if torch.cuda.is_available():
    print('GPU:', torch.cuda.get_device_name(0))
```

If `CUDA available` is false, stop: reconnect to a Colab GPU runtime before proceeding.

## Cell 3 — Install libraries without changing PyTorch

```python
%pip install -q 'transformers==5.22.1' 'accelerate==1.15.0' \
    'huggingface_hub==1.33.0' 'numpy==2.4.6' 'pandas==2.2.3' \
    'scikit-learn==1.6.1' 'matplotlib==3.10.0'
```

## Cell 4 — Authenticate to Hugging Face

```python
from huggingface_hub import login
login()
```

Use the account that accepted Gemma's terms. Do not paste the token into a code cell.

## Cell 5 — Verify Gemma load and hidden states

```python
!python LLM_Project/code/model_setup.py
```

Expected: 27 hidden states (embedding output plus 26 transformer blocks), with device `cuda:0` and the chosen dtype. `model_setup.py` selects bfloat16 for A100-class GPUs and float16 for T4-class GPUs.

## Cell 6 — Generate prompts and, only if needed, rerun pilot

```python
!python LLM_Project/code/generate_prompts.py
```

The included `results/pilot_model_outputs.csv` is already the completed 75-row pilot. To rerun it, use:

```python
!python LLM_Project/code/run_pilot.py --n-facts 15 --max-new-tokens 24
```

## Cell 7 — Extract pilot activations

```python
!python LLM_Project/code/extract_activations.py --n-facts 15
!ls -lh LLM_Project/results/saved_activations
```

Expect five NPZ files, one per condition. Each contains 15 facts × 27 layer positions × 2304 hidden dimensions, along with fact IDs, last-token position, and prompt token counts.

## Cell 8 — Fit probes and generate figures

```python
!python LLM_Project/code/train_probes.py
!cat LLM_Project/results/probe_status.csv
!python LLM_Project/code/evaluate_probes.py
!ls -lh LLM_Project/results/figures
```

The probe uses the pilot's emitted-answer labels, grouped by fact. It skips conditions that lack both answer classes (the current weak-hint condition has no new-answer matches). A skipped probe is not an error; report it as not estimable. Probe results are correlational, not causal.

## Cell 9 — Persist every result to Drive

```python
!mkdir -p /content/drive/MyDrive/LLM_Project/results
!cp -r LLM_Project/results/. /content/drive/MyDrive/LLM_Project/results/
!find /content/drive/MyDrive/LLM_Project/results -maxdepth 2 -type f -print
```

`/content` is temporary. Verify the Drive file list before disconnecting. Download or copy the CSV, NPZ, and PNG outputs back into the project folder for the final package.

## Run provenance

The completed pilot answers were generated on an A100. The saved activation arrays, probes, and figures were produced on a T4. Their exact package versions are pinned in `environment/requirements.txt`. This mixed-hardware run is documented in the handoff; for a hardware-matched rerun, rerun generation and extraction in the same runtime, then regenerate the probes and figures.
