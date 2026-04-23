import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from trl import DPOTrainer, DPOConfig
from datasets import load_dataset

# ============ 1. 加载模型 ============
sft_model_path = "./saves/qwen3-4b-sft/final"

# 训练模型
model = AutoModelForCausalLM.from_pretrained(
    sft_model_path,
    torch_dtype="bfloat16",
    device_map="auto",
    attn_implementation="flash_attention_2"
)

# 参考模型（trl 会自动处理，也可以手动指定）
ref_model = AutoModelForCausalLM.from_pretrained(
    sft_model_path,
    torch_dtype="bfloat16",
    device_map="auto"
)

tokenizer = AutoTokenizer.from_pretrained(sft_model_path, trust_remote_code=True)
tokenizer.pad_token = tokenizer.eos_token

# ============ 2. 加载数据 ============
dataset = load_dataset("json", data_files="./data/dpo_training.jsonl", split="train")

# trl DPOTrainer 需要的格式: prompt, chosen, rejected
def format_dpo(example):
    return {
        "prompt": example["problem"],
        "chosen": example["chosen"],
        "rejected": example["rejected"],
    }

dataset = dataset.map(format_dpo)

# ============ 3. 训练配置 ============
training_args = DPOConfig(
    output_dir="./saves/qwen3-4b-dpo",
    num_train_epochs=2,
    per_device_train_batch_size=1,
    gradient_accumulation_steps=8,
    learning_rate=1e-5,
    lr_scheduler_type="cosine",
    warmup_ratio=0.1,
    beta=0.1,                        # DPO 温度参数
    loss_type="sigmoid",             # 报告中使用 sigmoid loss
    max_length=4096,
    # max_prompt_length=1024,
    logging_steps=10,
    save_steps=500,
    bf16=True,
    gradient_checkpointing=True,     
    remove_unused_columns=False,
)

# ============ 4. 训练 ============
trainer = DPOTrainer(
    model=model,
    ref_model=ref_model,
    args=training_args,
    train_dataset=dataset,
    processing_class=tokenizer,
)

trainer.train()
trainer.save_model("./saves/qwen3-4b-dpo/final")
print("DPO 训练完成！")
