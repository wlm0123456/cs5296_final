import json
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from sftdpo.MiniPromptCoT.data_generation.evaluator import Evaluator

# 加载最终模型
model_path = "./saves/qwen3-4b-dpo/final"
model = AutoModelForCausalLM.from_pretrained(model_path, torch_dtype="bfloat16", device_map="auto")
tokenizer = AutoTokenizer.from_pretrained(model_path)
evaluator = Evaluator(eval_type="math")

# 加载测试集
from datasets import load_dataset
# gsm8k = load_dataset("gsm8k", "main", split="test")
def format_gsm8k(example):
    question = (
        f"Question: {example['question']}\n"
        f"Let's think step by step.\n"
    )
    answer = example["answer"]
    # text = prompt + answer
    # return {"text": text}
    return {"question": question, "answer": answer}

def load_gsm8k_test(dataset_path):
    dataset = load_dataset(dataset_path, split="test")
    dataset = dataset.map(
        format_gsm8k,
        remove_columns=dataset.column_names
    )
    return dataset

DATASET_PATH = "/mnt/afs/250010193/mlsys_project_1/benchmark_cache/gsm8k/main/0.0.0/e53f048856ff4f594e959d75785d2c2d37b678ee"
gsm8k = load_gsm8k_test(DATASET_PATH)

correct = 0
total = len(gsm8k)

for item in gsm8k:
    question = item["question"]
    answer = item["answer"].split("####")[-1].strip()  #
    
    messages = [{"role": "user", "content": f"请解决以下数学问题。\n\n{question}"}]
    text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = tokenizer(text, return_tensors="pt").to(model.device)
    
    with torch.no_grad():
        outputs = model.generate(**inputs, max_new_tokens=2048, temperature=0.0, do_sample=False)
    
    response = tokenizer.decode(outputs[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)
    result = evaluator.evaluate_math(response, answer)
    
    if result.is_correct:
        correct += 1

print(f"Final Accuracy: {correct}/{total} = {correct/total:.1%}")
