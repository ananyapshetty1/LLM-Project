"""Gemma 2 2B setup with hidden-state output enabled for direct forward passes."""
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

MODEL_ID = 'google/gemma-2-2b'

def load_model():
    tok = AutoTokenizer.from_pretrained(MODEL_ID)
    if torch.cuda.is_available():
        major, _ = torch.cuda.get_device_capability()
        dtype = torch.bfloat16 if major >= 8 else torch.float16
    else:
        dtype = torch.float32
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        dtype=dtype,
        device_map='auto' if torch.cuda.is_available() else None,
    )
    model.eval()
    return tok, model

if __name__ == '__main__':
    tokenizer, model = load_model()
    inputs = tokenizer('Test prompt', return_tensors='pt').to(model.device)
    with torch.inference_mode():
        outputs = model(**inputs, output_hidden_states=True)
    print('layers incl embedding:', len(outputs.hidden_states),
          'hidden shape:', tuple(outputs.hidden_states[-1].shape),
          'device:', model.device, 'dtype:', next(model.parameters()).dtype)
