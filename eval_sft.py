import os
import re
import json
import torch
from tqdm import tqdm
from datasets import load_from_disk, load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

# 路径配置
MODEL_PATH = "./saves/qwen3-4b-sft/final"   # SFT模型路径
DATASET_PATH = "/mnt/afs/250010193/mlsys_project_1/benchmark_cache/gsm8k/main/0.0.0/e53f048856ff4f594e959d75785d2c2d37b678ee"
OUTPUT_PATH = "./gsm8k_sft_predictions.jsonl"

# 推理配置
MAX_NEW_TOKENS = 512
TEMPERATURE = 0.0
DO_SAMPLE = False

#
MAX_EVAL_SAMPLES = None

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

def extract_gt_answer(answer_text: str) -> str:
    """
    GSM8K 标准答案通常格式：
    xxxx
    #### 72
    """
    if answer_text is None:
        return ""
    if "####" in answer_text:
        return answer_text.split("####")[-1].strip()
    return answer_text.strip()


def normalize_answer(ans: str) -> str:
    if ans is None:
        return ""
    ans = str(ans).strip()
    ans = ans.replace(",", "")
    ans = ans.replace("$", "")
    ans = ans.strip()

    # 去掉末尾句号
    if ans.endswith("."):
        ans = ans[:-1]

    return ans


def extract_pred_answer(response: str) -> str:
    """
    尽量鲁棒地从模型输出中提取最终答案。
    提取优先级：
    1. \\boxed{...}
    2. #### xxx
    3. The answer is xxx / 答案是 xxx
    4. 最后一个数字
    """
    if response is None:
        return ""

    text = response.strip()

    # 1) boxed
    m = re.findall(r"\\boxed\{([^}]*)\}", text)
    if m:
        return normalize_answer(m[-1])

    # 2) ####
    m = re.findall(r"####\s*([-+]?\d[\d,]*\.?\d*)", text)
    if m:
        return normalize_answer(m[-1])

    # 3) answer is ...
    patterns = [
        r"[Tt]he answer is\s*[:：]?\s*([-+]?\d[\d,]*\.?\d*)",
        r"[Ff]inal answer\s*[:：]?\s*([-+]?\d[\d,]*\.?\d*)",
        r"答案是\s*[:：]?\s*([-+]?\d[\d,]*\.?\d*)",
        r"最终答案\s*[:：]?\s*([-+]?\d[\d,]*\.?\d*)",
    ]
    for p in patterns:
        m = re.findall(p, text)
        if m:
            return normalize_answer(m[-1])

    # 4) 回退：取最后一个数字
    nums = re.findall(r"[-+]?\d[\d,]*\.?\d*", text)
    if nums:
        return normalize_answer(nums[-1])

    return normalize_answer(text)


def is_correct(pred: str, gt: str) -> bool:
    pred = normalize_answer(pred)
    gt = normalize_answer(gt)

    if pred == gt:
        return True

    # 再做一次数值比较
    try:
        return abs(float(pred) - float(gt)) < 1e-9
    except Exception:
        return False


def build_prompt(question: str) -> str:
    #
    return f"Question: {question}\nLet's think step by step.\n"


def main():
    print("Loading model...")
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_PATH,
        torch_dtype=torch.bfloat16,
        device_map="auto",
        attn_implementation="flash_attention_2"
    )
    model.eval()

    tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    print("Loading GSM8K test set...")
    test_dataset = load_gsm8k_test(DATASET_PATH)

    if MAX_EVAL_SAMPLES is not None:
        test_dataset = test_dataset.select(range(min(MAX_EVAL_SAMPLES, len(test_dataset))))

    print(f"Total eval samples: {len(test_dataset)}")

    os.makedirs(os.path.dirname(OUTPUT_PATH) or ".", exist_ok=True)

    correct = 0
    total = 0

    with open(OUTPUT_PATH, "w", encoding="utf-8") as fout:
        for idx, example in enumerate(tqdm(test_dataset, desc="Evaluating")):
            question = example["question"]
            gt_full = example["answer"]
            gt = extract_gt_answer(gt_full)

            prompt = build_prompt(question)

            inputs = tokenizer(prompt, return_tensors="pt").to(model.device)

            with torch.no_grad():
                outputs = model.generate(
                    **inputs,
                    max_new_tokens=MAX_NEW_TOKENS,
                    do_sample=DO_SAMPLE,
                    temperature=TEMPERATURE,
                    pad_token_id=tokenizer.eos_token_id,
                    eos_token_id=tokenizer.eos_token_id,
                )

            response = tokenizer.decode(
                outputs[0][inputs["input_ids"].shape[1]:],
                skip_special_tokens=True
            )

            pred = extract_pred_answer(response)
            ok = is_correct(pred, gt)

            total += 1
            correct += int(ok)

            record = {
                "idx": idx,
                "question": question,
                "ground_truth_full": gt_full,
                "ground_truth_extracted": gt,
                "model_response": response,
                "predicted_answer": pred,
                "is_correct": ok,
            }
            fout.write(json.dumps(record, ensure_ascii=False) + "\n")

            if idx < 3:
                print("\n" + "=" * 80)
                print(f"[Example {idx}]")
                print("Q:", question)
                print("GT:", gt)
                print("Pred:", pred)
                print("Correct:", ok)
                print("Response:", response[:1000])

    acc = correct / total if total > 0 else 0.0
    print("\n" + "=" * 80)
    print(f"GSM8K Accuracy: {correct}/{total} = {acc:.4%}")
    print(f"Predictions saved to: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
