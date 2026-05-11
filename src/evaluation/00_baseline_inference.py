import torch
import yaml , os
from transformers import AutoTokenizer, AutoModelForCausalLM


class Baseline_inference:
    def __init__(self, config_path):
        self.config_path = config_path

    def load_config(self):
        with open(self.config_path, "r") as f:
            return yaml.safe_load(f)

    def run_inference(self):
        config = self.load_config()

        model_id = config['paths']['save_path']
        tokenizer = AutoTokenizer.from_pretrained(model_id)
        model = AutoModelForCausalLM.from_pretrained(model_id,
                                                     dtype=torch.bfloat16,
                                                     device_map="auto")
        test_review = "I am absolutely blown away by the quality. It exceeded all my expectations!"
        
        prompt = f"""Review: The product arrived broken and the customer service was rude.
        Sentiment: Negative
        Review: It works as expected, nothing special but does the job.
        Sentiment: Neutral
        Review: {test_review}
        Sentiment:"""

        inputs = tokenizer(prompt, return_tensors="pt").to("cuda")
        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens = 10,
                do_sample = False,
                eos_token_id = tokenizer.eos_token_id
            )
            completion = tokenizer.decode(outputs[0], skip_special_tokens=True)
            # Extract only the newly generated part
            generated_text = completion[len(prompt):]
            
            print("\n" + "="*40)
            print(f"INPUT REVIEW: {test_review}")
            print(f"MODEL PREDICTION: {generated_text.strip()}")
            print("="*40)


if __name__ == "__main__":
    config_path = "configs/cpt_config.yaml"
    evaluation = Baseline_inference(config_path)
    evaluation.run_inference()