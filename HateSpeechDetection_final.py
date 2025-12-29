import json
import os # 文件和路径操作
import torch # PyTorch 核心库
import argparse # 解析命令行参数
import time  # 记录时间用
from typing import Dict, List
from torch.utils.data import Dataset, DataLoader

# 引入 HuggingFace 核心组件
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    TrainingArguments,
    Trainer,
    DataCollatorForLanguageModeling,
    BitsAndBytesConfig
)
from peft import (
    LoraConfig,
    get_peft_model,
    TaskType,
    prepare_model_for_kbit_training
)

# ==============================================================================
# 1. 基础配置
# ==============================================================================
BASE_DIR = r"D:\desktop\hateSpeechDetection"

# 自动创建目录
if not os.path.exists(BASE_DIR):
    os.makedirs(BASE_DIR, exist_ok=True)

TRAIN_FILE = os.path.join(BASE_DIR, "train.json")
TEST1_FILE = os.path.join(BASE_DIR, "test1.json")
TEST2_FILE = os.path.join(BASE_DIR, "test2.json")
OUTPUT_FILE = os.path.join(BASE_DIR, "demo.txt")

# --- 模型指定：Llama Guard 3 - 1B ---
MODEL_NAME = "meta-llama/Llama-Guard-3-1B"

# 1B 模型很小，长度可以稍微给大一点，保证信息不丢失
MAX_LENGTH = 512


# ==============================================================================
# 2. 数据集类 (适配 Llama 格式)
# ==============================================================================
class HateSpeechDataset(Dataset):
    def __init__(self, file_path: str, tokenizer: AutoTokenizer, max_len: int, is_test: bool = False):
        self.tokenizer = tokenizer
        self.max_len = max_len
        self.is_test = is_test

        if not os.path.exists(file_path):
            raise FileNotFoundError(f"文件未找到：{file_path}")

        with open(file_path, 'r', encoding='utf-8') as f:
            self.data = json.load(f)

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx: int):
        item = self.data[idx]
        content = item['content']

        # --- Prompt 模板 ---
        # 简单明了的指令格式
        prompt_text = f"Analyze text for hate speech attributes.\nInput: {content}\nResult: "

        if self.is_test:
            # 测试模式：只编码 Prompt
            enc = self.tokenizer(
                prompt_text,
                max_length=self.max_len,
                padding="max_length",
                truncation=True,
                return_tensors="pt"
            )
            return {
                "input_ids": enc['input_ids'].squeeze(),
                "attention_mask": enc['attention_mask'].squeeze(),
                "id": item.get('id', idx)
            }
        else:
            # 训练模式：Prompt + 答案
            target_text = item['output'] + self.tokenizer.eos_token  # 别忘了结束符
            full_text = prompt_text + target_text

            enc = self.tokenizer(
                full_text,
                max_length=self.max_len,
                padding="max_length",
                truncation=True,
                return_tensors="pt"
            )

            input_ids = enc['input_ids'].squeeze()
            attention_mask = enc['attention_mask'].squeeze()
            labels = input_ids.clone()

            # 将 padding 的部分在 label 中设为 -100 (忽略计算 loss)
            labels[labels == self.tokenizer.pad_token_id] = -100

            return {
                "input_ids": input_ids,
                "attention_mask": attention_mask,
                "labels": labels
            }


# ==============================================================================
# 3. 辅助数据集 (用于推理)
# ==============================================================================
class TestPredictionDataset(Dataset):
    def __init__(self, features):
        self.features = features

    def __len__(self):
        return len(self.features)

    def __getitem__(self, i):
        return self.features[i]


# ==============================================================================
# 4. 主函数
# ==============================================================================
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--predict-only', action='store_true', help='只进行推理')
    args = parser.parse_args()

    print(f">>> 正在处理模型: {MODEL_NAME}")

    # 1. 加载分词器
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    # Llama 必须手动设置 pad_token，通常用 eos_token 顶替
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"  # 训练时右侧填充

    # 2. 4-bit 量化配置 (让显存占用降到最低)
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_use_double_quant=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float16  # 4060 支持 float16
    )

    device_map = "auto"  # 自动把模型放到 GPU 上

    # 3. 加载模型
    if args.predict_only:
        # --- 推理模式 ---
        results_dir = "./results"
        latest_ckpt = None

        # 找最新的 checkpoint
        if os.path.exists(results_dir):
            checkpoints = [d for d in os.listdir(results_dir) if d.startswith("checkpoint")]
            if checkpoints:
                # 排序找到数字最大的那个
                latest_ckpt = sorted(checkpoints, key=lambda x: int(x.split('-')[-1]))[-1]
                model_path = os.path.join(results_dir, latest_ckpt)
                print(f"加载微调后的 LoRA 模型: {model_path}")
                model = AutoModelForCausalLM.from_pretrained(model_path, quantization_config=bnb_config,
                                                             device_map=device_map)
            else:
                print("未找到训练记录，加载原始模型...")
                model = AutoModelForCausalLM.from_pretrained(MODEL_NAME, quantization_config=bnb_config,
                                                             device_map=device_map)
        else:
            print("results 目录不存在，加载原始模型...")
            model = AutoModelForCausalLM.from_pretrained(MODEL_NAME, quantization_config=bnb_config,
                                                         device_map=device_map)

    else:
        # --- 训练模式 ---
        print("加载底座模型准备微调...")
        model = AutoModelForCausalLM.from_pretrained(MODEL_NAME, quantization_config=bnb_config, device_map=device_map)

        # LoRA 配置
        model = prepare_model_for_kbit_training(model)
        peft_config = LoraConfig(
            task_type=TaskType.CAUSAL_LM,
            inference_mode=False,
            r=16,  # 1B模型小，秩可以稍微给大点，增加学习能力
            lora_alpha=32,
            lora_dropout=0.05,
            target_modules=["q_proj", "v_proj"]  # 针对 Llama 的关键层
        )
        model = get_peft_model(model, peft_config)
        model.print_trainable_parameters()

    # 4. 执行训练
    if not args.predict_only:
        print(">>> 准备训练数据...")
        try:
            train_dataset = HateSpeechDataset(TRAIN_FILE, tokenizer, MAX_LENGTH, is_test=False)
        except Exception as e:
            print(f"数据加载错误: {e}")
            return

        # 训练参数 (针对 4060 + 1B 优化)
        training_args = TrainingArguments(
            output_dir="./results",
            num_train_epochs=3,
            per_device_train_batch_size=4,  # 1B模型较小，4060跑 Batch=4 很轻松
            gradient_accumulation_steps=2,  # 累计到 Batch=8
            learning_rate=2e-4,
            logging_steps=50,
            save_strategy="epoch",
            save_total_limit=2,
            fp16=True,  # 开启混合精度加速
            optim="paged_adamw_8bit",
            dataloader_num_workers=0,  # Windows 必须为 0
        )

        trainer = Trainer(
            model=model,
            args=training_args,
            train_dataset=train_dataset,
            data_collator=DataCollatorForLanguageModeling(tokenizer, mlm=False),
        )

        print(">>> 开始训练...")
        start_time = time.time()  # 记录训练开始时间
        trainer.train()
        end_time = time.time()  # 记录训练结束时间
        elapsed = end_time - start_time
        print(f">>> 训练完成，总耗时：{elapsed:.2f} 秒")

    # 5. 执行推理
    print(">>> 开始推理流程...")

    # 切换 tokenizer 填充方向为左（生成式模型推理必备）
    tokenizer.padding_side = "left"

    test_data = []
    for f_path in [TEST1_FILE, TEST2_FILE]:
        if os.path.exists(f_path):
            with open(f_path, 'r', encoding='utf-8') as f:
                test_data.extend(json.load(f))

    if not test_data:
        print("无测试数据，结束。")
        return

    test_features = []
    for item in test_data:
        content = item.get('content', '')
        prompt = f"Analyze text for hate speech attributes.\nInput: {content}\nResult: "

        enc = tokenizer(prompt, max_length=MAX_LENGTH, padding="max_length", truncation=True, return_tensors="pt")
        test_features.append({
            "input_ids": enc['input_ids'].squeeze(),
            "attention_mask": enc['attention_mask'].squeeze(),
            "id": item.get('id', -1)
        })

    # 批量推理
    test_loader = DataLoader(TestPredictionDataset(test_features), batch_size=8, shuffle=False)  # 推理 Batch 可以大一点

    model.eval()
    predicted_texts = []

    print(">>> 正在生成结果...")
    with torch.no_grad():
        for batch in test_loader:
            input_ids = batch["input_ids"].to(model.device)
            attention_mask = batch["attention_mask"].to(model.device)

            generated_ids = model.generate(
                input_ids=input_ids,
                attention_mask=attention_mask,
                max_new_tokens=64,  # 结果通常不长，64够了，速度快
                do_sample=False,  # 贪婪搜索，保证结果稳定
                pad_token_id=tokenizer.eos_token_id
            )

            decoded = tokenizer.batch_decode(generated_ids, skip_special_tokens=True)

            # 提取 "Result: " 之后的内容
            for text in decoded:
                if "Result: " in text:
                    res = text.split("Result: ")[1].strip()
                else:
                    res = text.strip()
                predicted_texts.extend([res])

    # 写入结果
    print(f">>> 保存结果到 {OUTPUT_FILE}")
    id_map = {feat['id']: txt for feat, txt in zip(test_features, predicted_texts)}

    with open(OUTPUT_FILE, 'w', encoding='utf-8') as f:
        for item in test_data:
            pred = id_map.get(item.get('id'), "NULL")
            # 简单格式修复
            if not pred.endswith("[END]"):
                pred += " [END]"
            f.write(pred + '\n')

    print(">>> 全部完成！")


if __name__ == "__main__":
    main()