import os
from datasets import load_dataset
import pandas as pd

class check_dataset:
    def __init__(self, Dataset_Name, Save_path, Sample_size):
        self.Dataset_Name = Dataset_Name
        self.Save_path = Save_path
        self.Sample_size = Sample_size
        


    def map_stars_to_sentiment(self, star_rating):
        """
        Industry standard rating :
        1-2: Negative, 3: Neutral, 4-5: Postive"""
        if star_rating <= 1:
            return "Negative"
        elif star_rating == 2:
            return "Neutral"
        else:
            return "Positive"

    def load_and_process(self):
        print("Download dataset-------")
        dataset = load_dataset(self.Dataset_Name,"en", split="train", streaming=True)
        dataset = dataset.shuffle(seed=42, buffer_size=10000)
        
        samples = []
        for i , entry in enumerate(dataset.take(self.Sample_size)):
            sentiment = self.map_stars_to_sentiment(entry["label"])
            samples.append({
                "text": entry["text"],
                "stars":entry["label"] + 1,
                "sentiment": sentiment
            })

        df = pd.DataFrame(samples)

        # Print statistics
        print("\n Dataset Review Statistics:")
        print(df['sentiment'].value_counts())

        print("\n Sample Entry")
        print(df.head())
        parent_dir = os.path.dirname(self.Save_path)
        if parent_dir:
            os.makedirs(parent_dir, exist_ok=True)
        df.to_json(self.Save_path, orient='records', lines=True)
        print(f"Saved {len(df)} processed samples to {self.Save_path}")

if __name__ == "__main__":
    Dataset_Name = "mteb/AmazonReviewsClassification"
    Save_path = "data/raw/preview_dataset.jsonl"
    Sample_size = 1000
    ds = check_dataset(Dataset_Name, Save_path, Sample_size)
    ds.load_and_process()