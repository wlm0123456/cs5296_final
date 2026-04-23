from transformers import AutoModelForCausalLM, AutoTokenizer
from trl import SFTTrainer, SFTConfig
from datasets import load_dataset

# 加载模型
model_name = "/mnt/afs/250010193/mlsys_project_1/Qwen3-4B-Base/"
model = AutoModelForCausalLM.from_pretrained(
    model_name,
    torch_dtype="bfloat16",
    device_map="auto",
    attn_implementation="flash_attention_2"  #
)
tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
tokenizer.pad_token = tokenizer.eos_token

# 加载数据集
def format_gsm8k(example):
    prompt = (
        f"Question: {example['question']}\n"
        f"Let's think step by step.\n"
    )
    answer = example["answer"]
    text = prompt + answer
    return {"text": text}

def load_gsm8k_local(dataset_path):
    dataset = load_dataset(dataset_path, split="train")
    dataset = dataset.map(
        format_gsm8k,
        remove_columns=dataset.column_names
    )
    return dataset

dataset_path = "/mnt/afs/250010193/mlsys_project_1/benchmark_cache/gsm8k/main/0.0.0/e53f048856ff4f594e959d75785d2c2d37b678ee"
dataset = load_gsm8k_local(dataset_path)

# 训练配置
training_args = SFTConfig(
    output_dir="./saves/qwen3-4b-sft",
    num_train_epochs=3,
    per_device_train_batch_size=1,
    gradient_accumulation_steps=8,
    learning_rate=5e-6,
    lr_scheduler_type="cosine",
    warmup_ratio=0.05,
    
    logging_steps=10,
    save_steps=500,
    bf16=True,                    
    gradient_checkpointing=True,  # 
)

trainer = SFTTrainer(
    model=model,
    args=training_args,
    train_dataset=dataset,
    processing_class=tokenizer,
    # formatting_func=formatting_func,
    # max_seq_length=4096,
)

trainer.train()
trainer.save_model("./saves/qwen3-4b-sft/final")
