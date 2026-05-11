import torch
import yaml
import os
from datasets import load_dataset
import pandas as pd

class prepration_data:
    def __init__(self, config_path):
        self.config_path = config_path

    def load_config(self):
        with open(self.config_path, 'r') as f:
            return yaml.safe_load(f)

    def map_stars_to_sentiment(self, label):
        if label <= 1: return "Negative"
        if label == 2: return "Neutral"
        return "Positive"

    def get_balanced_dataset(self, config):
        print(f"fetching balanced dataset from {config['dataset']['name']}")
        ds = load_dataset(config['dataset']['name'], config['dataset']['subset'],split='train', streaming=True)
        ds = ds.shuffle(seed=config['dataset']['seed'], buffer_size=10000)
        counts = {"Negative": 0, "Neutral": 0, "Positive":0}
        target = config['dataset']['samples_per_class']
        balanced_samples = []

        for entry in ds:
            sentiment = self.map_stars_to_sentiment(entry['label'])
            if counts[sentiment] < target:
                balanced_samples.append({
                    "text": entry["text"],
                    "label": entry["label"],
                    "sentiment" : sentiment
                })
                counts[sentiment] += 1

            if all(c >= target for c in counts.values()):
                break

        return pd.DataFrame(balanced_samples)

    def main(self):
        config = self.load_config()
        df = self.get_balanced_dataset(config)

        print("Dataset shape", df.shape)
        print("Sentiment distribution", df["sentiment"].value_counts())

        raw_path = config['paths']['raw_data']
        parent_dir = os.path.dirname(raw_path)
        if parent_dir:
            os.makedirs(parent_dir, exist_ok=True)
        
        df.to_json(raw_path, orient='records', lines=True)
        print(f"Saved {len(df)} processed samples to {raw_path}")

if __name__ == "__main__":
    config_path = 'configs/data_config.yaml'
    pipeline = prepration_data(config_path)
    pipeline.main()
                




