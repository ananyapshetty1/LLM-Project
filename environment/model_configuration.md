# Model configuration

- Checkpoint: `google/gemma-2-2b` (gated Google Gemma 2 2B base checkpoint).
- Loader: Hugging Face Transformers `AutoTokenizer` and `AutoModelForCausalLM` in `code/model_setup.py`.
- Hidden states: direct forward calls use `output_hidden_states=True`; saved indices 0 (embedding output) to 26 (transformer blocks), at the last input token before generation.
- Pilot decoding: greedy (`do_sample=False`), maximum 24 new tokens.
- Dtype: bfloat16 on CUDA compute capability 8+, float16 on earlier CUDA GPUs (such as T4), float32 on CPU.
- Model access: Hugging Face account accepted the Gemma terms. Authenticate again in each new Colab runtime.

## Recorded pilot and activation runs

The 15-fact pilot answers (75 prompts) were generated on an A100 GPU. The notebook showed PyTorch `2.14.1+cu130`. Hidden-state extraction, probes, and figures were subsequently run on a Tesla T4. Thus the probe labels come from A100-generated outputs while the saved activation vectors come from T4 forward passes. This is disclosed as a mixed-hardware pilot; the checkpoint and prompt set were the same, but GPU dtype differs (A100 bfloat16, T4 float16), so a hardware-matched rerun is a useful robustness check before making strong claims.

The T4 analysis stack was: PyTorch `2.14.1+cu130`, Transformers `5.22.1`, Hugging Face Hub `1.33.0`, Accelerate `1.15.0`, NumPy `2.4.6`, pandas `2.2.3`, scikit-learn `1.6.1`, and Matplotlib `3.10.0`. These exact analysis versions are pinned in `environment/requirements.txt`. Do not install a generic PyTorch wheel over Colab's CUDA-enabled build.

For a matched rerun, execute pilot generation, activation extraction, probes, and figures in one runtime and keep the resulting files versioned together. Any rerun should preserve the current A100/T4 outputs as the original pilot record.

The model loader uses the `dtype` argument rather than deprecated `torch_dtype`. Hidden-state output is requested in the activation-extraction forward call, not during generation.
