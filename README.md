# MiniChat

从零构建的小型中文语言模型，覆盖 LLM 训练完整流程：分词器训练 → 预训练 → 监督微调（SFT）→ 工具调用 → 评估演示。

## 模型架构

类 LLaMA 纯解码器 Transformer，关键特性：

| 特性 | 说明 |
|---|---|
| **RMSNorm** | Pre-Attention / Pre-FFN 归一化 |
| **RoPE** | 旋转位置编码，支持 32K 上下文 |
| **GQA** | 分组查询注意力（8 Q 头 / 4 KV 头） |
| **QK Norm** | RoPE 前对 Q、K 分别归一化 |
| **SwiGLU FFN** | SiLU 门控前馈网络 |
| **Flash Attention** | 优先使用 `torch.nn.functional.scaled_dot_product_attention` |
| **权重绑定** | `embed_tokens.weight == lm_head.weight` |

### 模型参数（hidden_size=768, num_layers=8）

| 组件 | 参数量 | 占比 |
|---|---|---|
| Token Embedding | 4.92M | 7.7% |
| 8× Attention (Q/K/V/O + QK Norm) | 14.18M | 22.2% |
| 8× SwiGLU FFN (gate/up/down) | 44.83M | 70.1% |
| Norm 层 | 0.01M | <0.1% |
| **总计** | **~64M** | 100% |

## 项目结构

```
minimodel/
├── model/                     # 模型定义
│   ├── model_minichat.py      # MiniChat 架构（~225 行）
│   ├── tokenizer.json         # 分词器权重
│   └── tokenizer_config.json  # 分词器配置 + 聊天模板
├── model_tokenizer/           # BPE 词表 & 合并规则
├── trainer/                   # 训练脚本
│   ├── train_tokenizer.py     # BPE 分词器训练
│   ├── train_pretrain.py      # 预训练
│   ├── train_full_sft.py      # 全参数 SFT
│   └── trainer_utils.py       # 共享工具函数
├── dataset/                   # 数据加载器 + 训练语料
│   └── lm_dataset.py          # PretrainDataset / SFTDataset
├── scripts/
│   ├── web_demo.py            # Streamlit 聊天演示
│   └── eval_toolcall.py       # 工具调用评测
├── eval_llm.py                # 命令行推理 / 对话
├── out/                       # 训练好的模型权重
│   ├── pretrain_768.pth       # 预训练权重 (~131 MB)
│   └── full_sft_768.pth       # SFT 权重 (~131 MB)
└── report/                    # 项目文档
```

## 快速开始

### 依赖安装

```bash
pip install torch>=2.0 transformers tokenizers datasets streamlit
```

### 命令行对话

```bash
# 交互式聊天（SFT 模型）
python eval_llm.py --weight full_sft

# 自动测试预设 prompt
python eval_llm.py --weight pretrain --temperature 0.85

# 开启思考链
python eval_llm.py --open_thinking 1
```

**主要参数：**

| 参数 | 默认值 | 说明 |
|---|---|---|
| `--load_from` | `model` | 模型加载路径 |
| `--weight` | `full_sft` | 权重前缀：`pretrain` / `full_sft` |
| `--temperature` | `0.85` | 采样温度 |
| `--top_p` | `0.95` | Nucleus 采样阈值 |
| `--max_new_tokens` | `8192` | 最大生成长度 |
| `--open_thinking` | `0` | 思考链开关 |
| `--historys` | `0` | 历史对话轮次 |

### Web 演示

```bash
streamlit run scripts/web_demo.py
```

提供图形化聊天界面，支持工具调用、思考链折叠、流式输出。

### 工具调用评测

```bash
python scripts/eval_toolcall.py --backend local --weight full_sft
```

### 训练

```bash
# 1. 训练 BPE 分词器
python trainer/train_tokenizer.py

# 2. 预训练
python trainer/train_pretrain.py

# 3. 监督微调
python trainer/train_full_sft.py
```

## 分词器

- **算法：** BPE（Byte-Pair Encoding）
- **词表大小：** 6,400
- **压缩率：** 中文 ~1.5-1.8 字符/token，英文 ~4.0 字符/token
- **特殊 Token：** `<|im_start|>` (BOS)、`<|im_end|>` (EOS)、`<|endoftext|>` (PAD/UNK)，以及 `tool_call` / `think` 标签

## 预训练结果

- **数据：** ~127 万条中文语料
- **配置：** batch_size=32, accumulation_steps=8, lr=5e-4, bfloat16
- **GPU：** 单卡，训练约 14.4 小时（2 epochs, 884 steps）
- **最终 Loss：** 7.04 → 1.66（PPL ~5）

## 参考

- [MiniMind](https://github.com/jingyaogong/minimind) — 本项目基于 MiniMind 架构设计与训练流程

