import os
import yaml
from huggingface_hub import snapshot_download

class Download_model:
    def __init__(self, config_path):
        self.config_path = config_path

    def load_config(self):
        with open(self.config_path, "r") as f:
            return yaml.safe_load(f)

    def main(self):
        config = self.load_config()
        model_id = config['model_id']
        save_path = config['paths']['save_path']
        model_path = snapshot_download(repo_id=model_id, local_dir=save_path, ignore_patterns=["*.msgpack", "*.h5", "*.ot"])
        print(f"Downloaded model to {model_path}")


if __name__ == "__main__":
    config_path = "configs/cpt_config.yaml"
    downloader = Download_model(config_path)
    downloader.main()   