"""
从 SFT 模型生成多个回答，根据正确性构造 chosen/rejected 对
"""
import json
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from sftdpo.MiniPromptCoT.data_generation.evaluator import Evaluator
from datasets import load_dataset

# 加载 SFT 模型
model_path = "./saves/qwen3-4b-sft/final"
model = AutoModelForCausalLM.from_pretrained(model_path, torch_dtype="bfloat16", device_map="auto")
tokenizer = AutoTokenizer.from_pretrained(model_path)

evaluator = Evaluator(eval_type="math")

# 加载问题集（带标准答案）
# with open("data/problems_with_answers.jsonl", "r") as f:
#     problems = [json.loads(line) for line in f]
def format_gsm8k(example):
    prompt = (
        f"Question: {example['question']}\n"
        f"Let's think step by step.\n"
    )
    answer = example["answer"]
    # text = prompt + answer
    # return {"text": text}
    return {"problem": prompt, "answer": answer}

def load_gsm8k_local(dataset_path):
    dataset = load_dataset(dataset_path, split="train")
    dataset = dataset.map(
        format_gsm8k,
        remove_columns=dataset.column_names
    )
    return dataset

dataset_path = "/mnt/afs/250010193/mlsys_project_1/benchmark_cache/gsm8k/main/0.0.0/e53f048856ff4f594e959d75785d2c2d37b678ee"
problems = load_gsm8k_local(dataset_path)

# 选中部分数据
MAX_EVAL_SAMPLES = 700
if MAX_EVAL_SAMPLES is not None:
    problems = problems.select(range(min(MAX_EVAL_SAMPLES, len(problems))))

print(f"Total processing samples: {len(problems)}")
#
dpo_pairs = []
NUM_SAMPLES = 8  # 每个问题采样8次
NUM_Q = len(problems)
bianhao = 1

for prob in problems:
    print("\n new problem begins" + str(bianhao))
    bianhao += 1
    prompt = prob["problem"]
    ground_truth = prob["answer"]
    
    messages = [{"role": "user", "content": f"请解决以下数学问题，详细写出推理过程。\n\n{prompt}"}]
    text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = tokenizer(text, return_tensors="pt").to(model.device)
    
    correct_responses = []
    wrong_responses = []
    
    for _ in range(NUM_SAMPLES):
        # print(f"  -> sampling {j+1}/{NUM_SAMPLES} ...", flush=True)
        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=128,
                temperature=0.7,
                top_p=0.95,
                do_sample=True
            )
        response = tokenizer.decode(outputs[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)
        print(f"     generated {len(response)} chars", flush=True)

        # 评估正确性
        result = evaluator.evaluate_math(response, ground_truth)
        
        if result.is_correct:
            correct_responses.append(response)
        else:
            wrong_responses.append(response)
    
    # 构造 chosen/rejected 对
    if correct_responses and wrong_responses:
        dpo_pairs.append({
            "problem_id": prob.get("id", ""),
            "problem": prompt,
            "chosen": correct_responses[0],       # 正确的回答
            "rejected": wrong_responses[0],        # 错误的回答
            "chosen_correct": True,
            "rejected_correct": False
        })

# 保存
with open("./data/dpo_training.jsonl", "w", encoding="utf-8") as f:
    for pair in dpo_pairs:
        f.write(json.dumps(pair, ensure_ascii=False) + "\n")

print(f"生成了 {len(dpo_pairs)} 个 DPO 训练对")