import os
import yaml
import torch
print("--- [DEBUG] Torch imported. Loading datasets... ---", flush=True)
from datasets import load_dataset
print("--- [DEBUG] Datasets imported. Loading transformers... ---", flush=True)
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    TrainingArguments,
)
print("--- [DEBUG] Transformers imported. Loading PEFT... ---", flush=True)
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
print("--- [DEBUG] PEFT imported. Loading TRL... ---", flush=True)
from trl import SFTTrainer
print("--- [DEBUG] All libraries loaded successfully. ---", flush=True)

class Cpt_training:
    def __init__(self, data_config_path: str, cpt_config_path: str):
        self.data_config_path = data_config_path
        self.cpt_config_path = cpt_config_path
        self.cpt_config = None
        self.data_config = None
        print("--- [DEBUG] Cpt_training class initialized. ---", flush=True)

    def load_configs(self):
        with open(self.cpt_config_path, "r") as f:
            self.cpt_config = yaml.safe_load(f)
        with open(self.data_config_path, "r") as f:
            self.data_config = yaml.safe_load(f)
        return self.cpt_config, self.data_config
    
    def train(self):
        self.cpt_config, self.data_config = self.load_configs()
        
        # Initialize W&B if configured
        if self.cpt_config["training"].get("report_to") == "wandb":
            print(f"--- [DEBUG] Initializing W&B Project: {self.cpt_config['training'].get('project_name')} ---", flush=True)
            import wandb
            wandb.init(
                project=self.cpt_config["training"].get("project_name", "gemma3-masterclass"),
                name=self.cpt_config["training"].get("run_name", "phase1-cpt"),
                config=self.cpt_config
            )

        print(f"Phase - 1: CPT for {self.cpt_config['model_id']}", flush=True)
        
        # dataset configuration
        self.dataset = load_dataset("json", data_files=self.data_config['paths']["raw_data"], split="train")
        print(f"Dataset Loaded {len(self.dataset)} samples")
        
        # tokenization
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_use_double_quant=True,
        )
        
        model_id = self.cpt_config["model_id"]
        local_path = self.cpt_config["paths"].get("save_path", "outputs/gemma-3-1b-pt")
        if os.path.exists(local_path):
            print(f"Found local model weights at {local_path}, using them.")
            model_id = local_path
            
        tokenizer = AutoTokenizer.from_pretrained(model_id)
        tokenizer.pad_token = tokenizer.eos_token
        tokenizer.padding_side = "right"

        model = AutoModelForCausalLM.from_pretrained(
            model_id,
            quantization_config=bnb_config,
            device_map="auto",
            torch_dtype=torch.bfloat16,
        )

        # peft setup
        model = prepare_model_for_kbit_training(model)
        peft_config = LoraConfig(
            r = self.cpt_config["lora"]["r"],
            lora_alpha = self.cpt_config["lora"]["alpha"],
            lora_dropout = self.cpt_config["lora"]["dropout"],
            target_modules = self.cpt_config["lora"]["target_modules"],
            bias = "none",
            task_type = "CAUSAL_LM",
        )

        model = get_peft_model(model, peft_config)
        print("Trainable Parameters")
        model.print_trainable_parameters()

        # trainer initialization using the new SFTConfig API
        from trl import SFTConfig
        sft_config = SFTConfig(
            output_dir=self.cpt_config["paths"]["checkpoint_dir"],
            max_length=self.cpt_config["training"]["max_seq_length"],
            packing=self.cpt_config["training"]["packing"],
            dataset_text_field="text",
            per_device_train_batch_size=self.cpt_config["training"]["batch_size"],
            gradient_accumulation_steps=self.cpt_config["training"]["grad_accum"],
            learning_rate=float(self.cpt_config["training"]["learning_rate"]),
            num_train_epochs=self.cpt_config["training"]["num_train_epochs"],
            logging_steps=2,
            bf16=True,
            save_strategy="epoch",
            report_to=self.cpt_config["training"].get("report_to", "none"),
            run_name=self.cpt_config["training"].get("run_name")
        )
        trainer = SFTTrainer(
            model=model,
            args=sft_config,
            train_dataset=self.dataset,
            processing_class=tokenizer
        )

        print("Starting Training...", flush=True)
        trainer.train()

        # saving
        print("Saving Model")
        final_save_path = self.cpt_config["paths"]["output_dir"]
        model.save_pretrained(final_save_path)
        tokenizer.save_pretrained(final_save_path)
        
if __name__ == "__main__":
    data_config_path = "configs/data_config.yaml"
    cpt_config_path = "configs/cpt_config.yaml"
    print("Starting training")
    cpt_trainer = Cpt_training(data_config_path, cpt_config_path)
    cpt_trainer.train()
