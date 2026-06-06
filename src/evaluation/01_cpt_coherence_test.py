import torch
import os
from transformers import AutoModelForCausalLM, AutoTokenizer

def generate_text(model_id, tokenizer, prompt, max_new_token=60):
    inputs = tokenizer(prompt, return_tensors='pt').to(model_id.device)
    with torch.no_grad():
        generate_out = model_id.generate(
            **inputs,
            max_new_tokens=max_new_token,
            do_sample=True,
            temperature=0.8,
            top_p=0.9,
            repetition_penalty=1.1,
        )
    return tokenizer.decode(generate_out[0], skip_special_tokens=True)

# Configuration
BASE_MODEL = "outputs/gemma-3-1b-pt" if os.path.exists("outputs/gemma-3-1b-pt") else "google/gemma-3-1b-pt"
CPT_MODEL = "outputs/cpt/checkpoints/checkpoint-279"
TEST_PROMPT = "I purchased this item for my kitchen and when it arrived"
print("="*50)
print(f"TEST PROMPT: {TEST_PROMPT}")
print("="*50)
# 1. Base Model Inference
print("\n[1/2] Loading Base Model (Gemma 3 1B Base)...")
tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)
model = AutoModelForCausalLM.from_pretrained(
    BASE_MODEL, 
    torch_dtype=torch.bfloat16, 
    device_map="auto"
)
base_result = generate_text(model, tokenizer, TEST_PROMPT)
print("-" * 30)
print(f"BASE MODEL COMPLETION:\n{base_result}")
print("-" * 30)
# Clear VRAM to avoid OOM
del model
torch.cuda.empty_cache()
# 2. CPT Model Inference
print("\n[2/2] Loading Your CPT Model (Trained on Amazon Reviews)...")
if not os.path.exists(CPT_MODEL):
    print(f"Error: CPT Model not found at {CPT_MODEL}")
else:
    model_cpt = AutoModelForCausalLM.from_pretrained(
        CPT_MODEL, 
        torch_dtype=torch.bfloat16, 
        device_map="auto"
    )
    cpt_result = generate_text(model_cpt, tokenizer, TEST_PROMPT)
    print("-" * 30)
    print(f"CPT MODEL COMPLETION:\n{cpt_result}")
    print("-" * 30)
print("\nPhase 1 Comparison Complete.")      