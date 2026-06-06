import os, torch, yaml, json
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel

# Load config
with open("configs/lora_config.yaml", "r") as f:
    config = yaml.safe_load(f)

base_model_path = config['model']['base_model']
adapter_path = os.path.join(config['training']['output_dir'], 'final_adapter')
eval_data_path = config['paths']['eval_data']

tokenizer = AutoTokenizer.from_pretrained(adapter_path)
tokenizer.pad_token = tokenizer.eos_token
tokenizer.padding_side = "right"

base_model = AutoModelForCausalLM.from_pretrained(
    base_model_path,
    torch_dtype=torch.bfloat16,
    device_map="auto"
)
model = PeftModel.from_pretrained(base_model, adapter_path)
model.eval()

# Load eval data
samples = []
with open(eval_data_path, "r", encoding="utf-8") as f:
    for line in f:
        if line.strip():
            samples.append(json.loads(line))

print("Running diagnosis on 15 samples...")
for i, sample in enumerate(samples[:15]):
    messages = sample["messages"]
    true_label = messages[1]["content"]
    
    prompt = tokenizer.apply_chat_template(
        [messages[0]],
        tokenize=False,
        add_generation_prompt=True
    )
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=20,
            do_sample=False,
            eos_token_id=tokenizer.eos_token_id
        )
    
    generated_tokens = outputs[0][inputs["input_ids"].shape[1]:]
    completion_raw = tokenizer.decode(generated_tokens, skip_special_tokens=False)
    completion_clean = tokenizer.decode(generated_tokens, skip_special_tokens=True)
    
    print(f"\n--- Sample {i+1} ---")
    print(f"Review Snippet: {messages[0]['content'][-80:]}")
    print(f"True Label: {true_label}")
    print(f"Raw Output: {repr(completion_raw)}")
    print(f"Clean Output: {repr(completion_clean)}")
