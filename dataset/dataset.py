from torch.utils.data import Dataset
import torch
from datasets import load_dataset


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
