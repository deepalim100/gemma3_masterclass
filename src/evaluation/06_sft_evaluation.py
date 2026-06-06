import os, torch, yaml, json, argparse
from tqdm import tqdm
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel
from sklearn.metrics import f1_score, confusion_matrix, classification_report

class evaluation_sft:
    def __init__(self, args):
        self.args = args

    def load_config(self):
        with open(self.args.config, "r") as f:
            self.config = yaml.safe_load(f)
            return self.config

    def clean_prediction(self, text):
        text_lower = text.strip().lower()
        if "positive" in text_lower: return "positive"
        elif "negative" in text_lower: return "negative"
        else: return "neutral"

    def evaluate(self):
        self.config = self.load_config()
        base_model_path = self.config['model']['base_model']
        adapter_path = os.path.join(self.config['training']['output_dir'],'final_adapter')
        eval_data_path = self.config['paths']['eval_data']
        # Load tokenizer from final adapter path
        print(f"Loading tokenizer from {adapter_path}----")
        tokenizer = AutoTokenizer.from_pretrained(adapter_path)
        tokenizer.pad_token = tokenizer.eos_token
        tokenizer.padding_side = "right"
        # Configure chat template
        tokenizer.chat_template =  (
            "{{ bos_token }}{% for message in messages %}"
            "{% if message['role'] == 'user' %}"
            "{{ '<start_of_turn>user\n' + message['content'] + '<end_of_turn>\n' }}"
            "{% elif message['role'] == 'assistant' %}"
            "{{ '<start_of_turn>model\n' + message['content'] + '<end_of_turn>\n' }}"
            "{% endif %}{% endfor %}"
            "{% if add_generation_prompt %}{{ '<start_of_turn>model\n' }}{% endif %}"
        )
        # Load base model
        base_model = AutoModelForCausalLM.from_pretrained(
            base_model_path,
            torch_dtype = torch.bfloat16,
            device_map = "auto"
        )
        # wrap base model with peft adapter
        model = PeftModel.from_pretrained(base_model, adapter_path)
        model.eval()
        # Loading sft eval data
        print(f"Loading evaluation data----")
        samples = []
        with open(eval_data_path, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    samples.append(json.loads(line))

        if self.args.limit:
            print('Limiting the evaluation dataset')
            samples = samples[:self.args.limit]

        y_true , y_pred = [], []
        # Inference loop
        for sample in tqdm(samples, desc="Evaluating"):
            messages = sample["messages"]
            # Extract ground truth label from assistant message
            true_sentiment_raw = messages[1]["content"]
            true_sentiment = self.clean_prediction(true_sentiment_raw)
            # Format user prompt
            user_message = [messages[0]]
            prompt = tokenizer.apply_chat_template(
                user_message,
                tokenize=False,
                add_generation_prompt=True
            )
            # Tokenizer & generate
            inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
            input_len = inputs["input_ids"].shape[1]

            with torch.no_grad():
                outputs = model.generate(
                    **inputs,
                    max_new_tokens=10,
                    do_sample=False,
                    eos_token_id=tokenizer.eos_token_id
                )
            # Extract only newly generated tokens
            generated_tokens = outputs[0][input_len:]
            completion = tokenizer.decode(generated_tokens, skip_special_tokens=True)
            pred_sentiment = self.clean_prediction(completion)
            y_true.append(true_sentiment)
            y_pred.append(pred_sentiment)

        # calculate metrices
        macro_f1 = f1_score(y_true, y_pred, average="macro")
        report = classification_report(y_true, y_pred, target_names=["negative","neutral","positive"])
        cm = confusion_matrix(y_true, y_pred, labels=["negative","neutral","positive"])

        # Display metrcis
        print("\n" + "="*50)
        print("EVALUATION RESULTS")
        print("="*50)
        print(f"F1-Macro Score: {macro_f1:.4f}")
        print("\nClassification Report:")
        print(report)
        print("\nConfusion Matrix (Rows = True, Cols = Pred):")
        print("Labels order: [negative, neutral, positive]")
        print(cm)
        print("="*50)
        # Save Metrics
        output_dir = self.config['training']['output_dir']
        os.makedirs(output_dir, exist_ok=True)
        
        metrics_dict = {
            "f1_macro": float(macro_f1),
            "classification_report": classification_report(y_true, y_pred, output_dict=True),
            "confusion_matrix": cm.tolist()
        }
        
        metrics_path = os.path.join(output_dir, "eval_results.json")
        with open(metrics_path, "w", encoding="utf-8") as f:
            json.dump(metrics_dict, f, indent=4)
        print(f"\nSaved metrics to {metrics_path}")
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate SFT LoRA Model")
    parser.add_argument("--config", type=str, default="configs/lora_config.yaml", help="Path to config file")
    parser.add_argument("--limit", type=int, default=1000, help="Subset size for quick evaluation")
    args = parser.parse_args()
    
    evaluation_sft(args).evaluate()