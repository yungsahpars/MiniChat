from torch.utils.data import Dataset
import torch
import json
import os
import random
from datasets import load_dataset, Features, Value
os.environ["TOKENIZERS_PARALLELISM"] = "false"


class PretrainDataset(Dataset):
    """
    预训练数据集：将纯文本转为 next-token prediction 的训练样本。

    处理流程：
      文本 → tokenize → 包 [bos]...[eos] → pad 到固定长度 → 返回 (input_ids, labels)

    labels 对 pad 位置设为 -100（CrossEntropyLoss 默认忽略），
    其余位置与 input_ids 相同，实现全序列语言模型训练。
    """

    def __init__(self, data_path, tokenizer, max_length=512):
        super().__init__()
        self.tokenizer = tokenizer
        self.max_length = max_length
        # 从 JSONL 文件加载数据，每行 {"text": "..."}
        self.samples = load_dataset('json', data_files=data_path, split='train')

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        sample = self.samples[index]

        # 1. Tokenize：预留 bos/eos 各 1 个位置
        encoding = self.tokenizer(
            str(sample['text']),
            add_special_tokens=False,
            max_length=self.max_length - 2,
            truncation=True,
        )
        tokens = encoding.input_ids

        # 2. 包裹序列：<bos> + 文本 + <eos>
        tokens = [self.tokenizer.bos_token_id] + tokens + [self.tokenizer.eos_token_id]

        # 3. 尾部补 pad 到固定长度
        pad_len = self.max_length - len(tokens)
        input_ids = tokens + [self.tokenizer.pad_token_id] * pad_len
        input_ids = torch.tensor(input_ids, dtype=torch.long)

        # 4. 生成 labels：pad 位 = -100（不计算 loss），其余 = input_ids
        labels = input_ids.clone()
        labels[input_ids == self.tokenizer.pad_token_id] = -100

        return input_ids, labels


# 辅助函数：SFT 数据预处理

def pre_processing_chat(conversations, add_system_ratio=0.2):
    """
    预处理对话数据：
    1. 包含 tool use 的对话保持原样
    2. 以 add_system_ratio 的概率为没有 system prompt 的对话随机添加一条
    """
    if any(conv.get('tools') for conv in conversations):
        return conversations

    SYSTEM_PROMPTS = [
        "你是一个知识丰富的AI，尽力为用户提供准确的信息。",
        "你是minichat，一个小巧但有用的语言模型。",
        "你是一个专业的AI助手，请提供有价值的回答。",
        "你是minichat，请尽力帮助用户解决问题。",
        "你是一个可靠的AI，请给出准确的回答。",
        "You are a helpful AI assistant.",
        "You are minichat, a lightweight intelligent assistant.",
        "You are a friendly chatbot. Please answer the user's questions carefully.",
        "You are a knowledgeable AI. Try your best to provide accurate information.",
        "You are minichat, a small but useful language model.",
    ]

    if conversations[0].get('role') != 'system':
        if random.random() < add_system_ratio:
            return [{'role': 'system', 'content': random.choice(SYSTEM_PROMPTS)}] + conversations
    return conversations


def post_processing_chat(prompt_content, empty_think_ratio=0.2):
    """
    后处理已格式化的 prompt 字符串：
    以 80% 概率移除空的 <think></think> 标签，减少训练噪声。
    """
    if '<think>\n\n</think>\n\n' in prompt_content and random.random() > empty_think_ratio:
        prompt_content = prompt_content.replace('<think>\n\n</think>\n\n', '')
    return prompt_content


# SFT 数据集

class SFTDataset(Dataset):
    """
    SFT（监督微调）数据集：将多轮对话转为 loss-on-assistant-only 的训练样本。

    处理流程：
      对话 → chat template → tokenize → 生成 labels（仅 assistant 部分计算 loss）

    关键设计 —— loss mask：
      只在 assistant 回复区计算 loss，user / system / tool 的 token 全部 mask 为 -100。
      这样模型只学习"如何回答"，不学习"如何提问"。
    """

    def __init__(self, jsonl_path, tokenizer, max_length=1024):
        super().__init__()
        self.tokenizer = tokenizer
        self.max_length = max_length
        features = Features({
            'conversations': [
                {
                    'role': Value('string'),
                    'content': Value('string'),
                    'reasoning_content': Value('string'),
                    'tools': Value('string'),
                    'tool_calls': Value('string'),
                }
            ]
        })
        self.samples = load_dataset('json', data_files=jsonl_path, split='train', features=features)
        # 定位标签边界：用 "assistant\n" 和 "<eos>\n" 分割回答区
        self.bos_id = tokenizer(f'{tokenizer.bos_token}assistant\n', add_special_tokens=False).input_ids
        self.eos_id = tokenizer(f'{tokenizer.eos_token}\n', add_special_tokens=False).input_ids

    def __len__(self):
        return len(self.samples)

    def create_chat_prompt(self, conversations):
        """把多轮对话转成 chat template 格式的字符串"""
        messages = []
        tools = None
        for message in conversations:
            message = dict(message)
            if message.get("role") == "system" and message.get("tools"):
                tools = json.loads(message["tools"]) if isinstance(message["tools"], str) else message["tools"]
            if message.get("tool_calls") and isinstance(message["tool_calls"], str):
                message["tool_calls"] = json.loads(message["tool_calls"])
            messages.append(message)
        return self.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=False, tools=tools
        )

    def generate_labels(self, input_ids):
        """
        生成 SFT 的 labels：
        - "assistant\n" 和 "<eos>\n" 之间的 token 保留原 id（计算 loss）
        - 其余 token 全部设为 -100（忽略 loss）
        """
        labels = [-100] * len(input_ids)
        i = 0
        while i < len(input_ids):
            if input_ids[i:i + len(self.bos_id)] == self.bos_id:
                start = i + len(self.bos_id)
                end = start
                while end < len(input_ids):
                    if input_ids[end:end + len(self.eos_id)] == self.eos_id:
                        break
                    end += 1
                for j in range(start, min(end + len(self.eos_id), self.max_length)):
                    labels[j] = input_ids[j]
                i = end + len(self.eos_id) if end < len(input_ids) else len(input_ids)
            else:
                i += 1
        return labels

    def __getitem__(self, index):
        sample = self.samples[index]
        conversations = pre_processing_chat(sample['conversations'])
        prompt = self.create_chat_prompt(conversations)
        prompt = post_processing_chat(prompt)
        input_ids = self.tokenizer(prompt).input_ids[:self.max_length]
        input_ids += [self.tokenizer.pad_token_id] * (self.max_length - len(input_ids))
        labels = self.generate_labels(input_ids)
        return torch.tensor(input_ids, dtype=torch.long), torch.tensor(labels, dtype=torch.long)
