import json
import yaml, os, random
from tqdm import tqdm

class prep_sft_data:
    def __init__(self, config_path):
        self.config_path = config_path

    def load_config(self):
        with open(self.config_path, 'r') as file:
            self.config = yaml.safe_load(file)

        return self.config

    def format_to_chatml(self, text, sentiment):
        """Formats a review into ChatML instruction format."""
        return {
            "messages": [
                {
                    "role": "user", 
                    "content": f"Classify the sentiment of this Amazon review as Positive, Negative, or Neutral:\n\nReview: {text}"
                },
                {
                    "role": "assistant", 
                    "content": sentiment
                }
            ]
        }

    def main(self):
        self.config = self.load_config()
        raw_path = self.config['paths']['raw_data']
        test_size = self.config['dataset']['test_size']
        seed = self.config['dataset']['seed']

        random.seed(seed)
        
        os.makedirs("data/processed", exist_ok=True)
        train_out = "data/processed/sft_train.jsonl"
        eval_out = "data/processed/sft_eval.jsonl"
        
        print(f"Reading raw data from {raw_path}...")

        data = []
        with open(raw_path, 'r', encoding='utf-8') as file:
            for line in file:
                item = json.loads(line)
                chat_format = self.format_to_chatml(item['text'], item['sentiment'])
                data.append(chat_format)

        # shuffle and aplit
        random.seed(seed)
        random.shuffle(data)

        split_idx = int(len(data) * (1 - test_size))
        train_data = data[:split_idx]
        eval_data = data[split_idx:]

        print(f"Saving {len(train_data)} samples to {train_out}...")
        with open(train_out, 'w', encoding='utf-8') as f:
            for item in train_data:
                f.write(json.dumps(item) + '\n')

        print(f"Saving {len(eval_data)} samples to {eval_out}")
        with open(eval_out, 'w', encoding='utf-8') as f:
            for item in eval_data:
                f.write(json.dumps(item) + '\n')

        print('Phase - 2 data prepration completed')

if __name__ == "__main__":
    config_path = "configs/data_config.yaml"
    prep_sft_data(config_path).main()
    
    