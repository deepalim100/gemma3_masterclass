import os
import json
import yaml
import torch
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

def load_config(config_path):
    with open(config_path, 'r') as f:
        return yaml.safe_load(f)

def manual_classification_report(y_true, y_pred):
    classes = ["Positive", "Negative", "Neutral"]
    
    print("\n" + "="*50)
    print("             CLASSIFICATION REPORT")
    print("="*50)
    print(f"{'Class':<12} | {'Precision':<10} | {'Recall':<10} | {'F1-Score':<10} | {'Support':<8}")
    print("-"*50)
    
    f1_scores = []
    
    for c in classes:
        tp = sum(1 for gt, pd in zip(y_true, y_pred) if gt == c and pd == c)
        fp = sum(1 for gt, pd in zip(y_true, y_pred) if gt != c and pd == c)
        fn = sum(1 for gt, pd in zip(y_true, y_pred) if gt == c and pd != c)
        support = sum(1 for gt in y_true if gt == c)
        
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
        
        f1_scores.append(f1)
        print(f"{c:<12} | {precision:<10.4f} | {recall:<10.4f} | {f1:<10.4f} | {support:<8}")
        
    macro_f1 = sum(f1_scores) / len(f1_scores)
    accuracy = sum(1 for gt, pd in zip(y_true, y_pred) if gt == pd) / len(y_true)
    
    print("-"*50)
    print(f"{'Accuracy':<12} | {'':<10} | {'':<10} | {accuracy:<10.4f} | {len(y_true):<8}")
    print(f"{'Macro Avg':<12} | {'':<10} | {'':<10} | {macro_f1:<10.4f} | {len(y_true):<8}")
    print("="*50)
    
    # Simple Confusion Matrix
    print("\nCONFUSION MATRIX:")
    print(f"{'Act \\ Pred':<12} | {'Positive':<10} | {'Negative':<10} | {'Neutral':<10}")
    print("-"*50)
    for act in classes:
        row_counts = []
        for pred in classes:
            count = sum(1 for gt, pd in zip(y_true, y_pred) if gt == act and pd == pred)
            row_counts.append(count)
        print(f"{act:<12} | {row_counts[0]:<10} | {row_counts[1]:<10} | {row_counts[2]:<10}")
    print("="*50)
    
    return macro_f1

def clean_prediction(text):
    text = text.strip()
    # Normalize cases and look for exact matches
    for option in ["Positive", "Negative", "Neutral"]:
        if text.lower() == option.lower():
            return option
    # Fallback to substring matching if the output was verbose
    for option in ["Positive", "Negative", "Neutral"]:
        if option.lower() in text.lower():
            return option
    return "Unknown"

def main():
    config_path = "configs/lora_config.yaml"
    config = load_config(config_path)
    
    print("\n[1/3] Loading Model and Tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(config['model']['base_gemma'])
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"
    tokenizer.chat_template = "{{ bos_token }}{% for message in messages %}{% if message['role'] == 'user' %}{{ '<start_of_turn>user\n' + message['content'] + '<end_of_turn>\n' }}{% elif message['role'] == 'assistant' %}{{ '<start_of_turn>model\n' + message['content'] + '<end_of_turn>\n' }}{% endif %}{% endfor %}{% if add_generation_prompt %}{{ '<start_of_turn>model\n' }}{% endif %}"
    
    base_model = AutoModelForCausalLM.from_pretrained(
        config['model']['base_model'],
        torch_dtype=torch.bfloat16,
        device_map="auto"
    )
    
    # Load LoRA adapter
    adapter_path = os.path.join(config['training']['output_dir'], "final_adapter")
    print(f"Loading LoRA adapters from {adapter_path}...")
    model = PeftModel.from_pretrained(base_model, adapter_path)
    model.eval()
    
    print("\n[2/3] Loading Evaluation Dataset...")
    eval_path = config['paths']['eval_data']
    eval_samples = []
    with open(eval_path, 'r', encoding='utf-8') as f:
        for line in f:
            eval_samples.append(json.loads(line))
            
    # Allow user to limit sample size for speed
    print(f"Loaded {len(eval_samples)} SFT evaluation samples.")
    limit = input("Enter number of samples to evaluate (press Enter for default 300, or type 'all'): ").strip()
    if limit.lower() == 'all':
        samples_to_eval = eval_samples
    else:
        num_samples = int(limit) if limit.isdigit() else 300
        samples_to_eval = eval_samples[:num_samples]
        
    print(f"Evaluating {len(samples_to_eval)} samples...")
    
    y_true = []
    y_pred = []
    
    # Generate predictions
    for sample in tqdm(samples_to_eval):
        # Extract messages minus the last model response
        messages = [sample['messages'][0]]
        prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        ground_truth = sample['messages'][1]['content']
        
        inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
        
        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=10,
                do_sample=False,
                eos_token_id=tokenizer.eos_token_id,
                pad_token_id=tokenizer.pad_token_id
            )
            
        generated_text = tokenizer.decode(outputs[0][inputs.input_ids.shape[1]:], skip_special_tokens=True)
        prediction = clean_prediction(generated_text)
        
        y_true.append(ground_truth)
        y_pred.append(prediction)
        
    # Check for invalid outputs (gate criteria requires exact sentiment terms)
    unknown_count = y_pred.count("Unknown")
    if unknown_count > 0:
        print(f"\n[WARNING] Model produced {unknown_count} predictions that were not 'Positive', 'Negative', or 'Neutral'.")
        
    # Compute Metrics
    macro_f1 = manual_classification_report(y_true, y_pred)
    
    print("\n[3/3] Phase 2 Gate Evaluation Complete.")
    if macro_f1 > 0.75 and unknown_count == 0:
        print(">>> RESULT: PASS (Macro F1 > 0.75, Output is exactly Positive/Negative/Neutral)")
    else:
        print(">>> RESULT: FAIL (Verify Macro F1 > 0.75 or debug output formats)")

if __name__ == "__main__":
    main()
