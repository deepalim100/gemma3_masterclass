from accelerate import parallelism_config
import torch, yaml, os
# pyrefly: ignore [missing-import]
from datasets import load_dataset
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    TrainingArguments,
    set_seed
)
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from trl import SFTTrainer, SFTConfig

class SFT_LoRA_training:
    def __init__(self, config_path):
        self.config_path = config_path

    def load_config(self):
        with open(self.config_path, 'r') as f:
            self.config = yaml.safe_load(f)
        return self.config

    def train(self):
        # Load configuration
        self.config = self.load_config()
        set_seed(42)
        # Load Tokenizer
        tokenizer = AutoTokenizer.from_pretrained(self.config['model']['base_gemma'])
        tokenizer.pad_token = tokenizer.eos_token
        tokenizer.padding_side = "right"
        tokenizer.chat_template = "{{ bos_token }}{% for message in messages %}{% if message['role'] == 'user' %}{{ '<start_of_turn>user\n' + message['content'] + '<end_of_turn>\n' }}{% elif message['role'] == 'assistant' %}{{ '<start_of_turn>model\n' + message['content'] + '<end_of_turn>\n' }}{% endif %}{% endfor %}{% if add_generation_prompt %}{{ '<start_of_turn>model\n' }}{% endif %}"
        # Load dataset
        dataset = load_dataset("json", data_files={
            "train": self.config['paths']['train_data'],
            "eval": self.config['paths']['eval_data']
        })
        # Load Model
        print(f"Loading CPT model from {self.config['model']['base_model']}")
        model = AutoModelForCausalLM.from_pretrained(
            self.config['model']['base_model'],
            torch_dtype=torch.bfloat16,
            device_map="auto",
            trust_remote_code=True
        )
        # Configure LoRA
        peft_config = LoraConfig(
            r = self.config['lora']['r'],
            lora_alpha = self.config['lora']['lora_alpha'],
            target_modules = self.config['lora']['target_modules'],
            lora_dropout = self.config['lora']['lora_dropout'],
            bias = "none",
            task_type = "CAUSAL_LM"
        )
        # Wrap the model with adapters
        model = get_peft_model(model, peft_config)
        print(f"Trainable parameters : {model.print_trainable_parameters()}")

        # Setup Training Arguments
        sft_config = SFTConfig(
            output_dir = self.config['training']['output_dir'],
            num_train_epochs = self.config['training']['num_epochs'],
            per_device_train_batch_size = self.config['training']['per_device_train_batch_size'],
            gradient_accumulation_steps=self.config['training']['gradient_accumulation_steps'],
            optim=self.config['training']['optim'],
            learning_rate=float(self.config['training']['learning_rate']),
            bf16=True,
            logging_steps=self.config['training']['logging_steps'],
            save_strategy=self.config['training']['save_strategy'],
            report_to=self.config['training']['report_to'],
            run_name=self.config['training']['run_name'],
            max_length=self.config['model']['max_seq_length'],
            dataset_text_field="messages", # TRL looks for this in ChatML data
            # dataset_kwargs={"skip_prepare_dataset": False} 
        )

        # Initialize training 
        trainer = SFTTrainer(
            model = model,
            train_dataset = dataset["train"],
            eval_dataset = dataset["eval"],
            # peft_config = peft_config,
            processing_class = tokenizer,
            args = sft_config,
        )

        print("Starting Phase 2 : Lora FineTuning ..............")
        trainer.train()

        # Save final adapter
        trainer.save_model(os.path.join(self.config['training']['output_dir'],'final_adapter'))
        print(f"Training Complete, Adapter saved to {self.config['training']['output_dir']}/final_adapter")

if __name__ == '__main__':
    conf_path = "configs/lora_config.yaml"
    SFT_LoRA_training(conf_path).train()