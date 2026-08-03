# 数据集格式规范

## 一、训练集格式（`train.jsonl`）

每行一条 JSON 记录，字段如下：

| 字段 | 类型 | 必填 | 说明 |
|------|------|------|------|
| `text` | string | ✅ | 文本内容 |
| `label` | int | ✅ | 三分类标签（见下方定义） |
| `id` | int | ✅ | 唯一标识符 |
| `split` | string | ✅ | 固定为 `"train"` |
| `model` | string | label=1 时 | 生成该文本的模型名称 |
| `family` | int | label=1 时 | 模型家族编号（见下方定义） |
| `method` | string | label=2 时 | 人机协作模式（见下方定义） |

**示例：**

```json
// label=0（纯人类）
{"text": "...", "label": 0, "id": 2, "split": "train"}

// label=1（纯机器）
{"text": "...", "label": 1, "model": "gpt_4o", "family": 0, "id": 23, "split": "train"}

// label=2（人机混合）
{"text": "...", "label": 2, "method": "human-mix-machine", "id": 1, "split": "train"}
```

---

## 二、测试集格式（`test_a_release.jsonl`）

每行一条 JSON 记录，字段如下：

| 字段 | 类型 | 必填 | 说明 |
|------|------|------|------|
| `text` | string | ✅ | 文本内容 |
| `id` | int | ✅ | 唯一标识符 |
| `split` | string | ✅ | 固定为 `"test_a"` |

> 测试集不含 `label`、`model`、`family`、`method` 字段，需对每条记录预测 `label`。

**示例：**

```json
{"text": "...", "id": 1, "split": "test_a"}
```

---

## 三、三分类标签（`label` 字段）

| 标签值 | 含义 | 说明 |
|--------|------|------|
| **0** | 纯人类撰写 | 完全由人类独立创作的文本 |
| **1** | 纯机器生成 | 完全由大语言模型生成的文本 |
| **2** | 人机协作产生 | 人类与机器共同参与创作的文本 |

---

## 四、模型家族（`family` 字段）与模型（`model` 字段）

当 `label = 1` 时，记录包含 `model` 和 `family` 字段：

| family | 家族名称 | 对应模型系列 | 示例 model 值 |
|--------|----------|-------------|---------------|
| **-1** | 无效标签 |
| **0** | OpenAI 家族 | GPT 系列 | `gpt_4o` |
| **1** | Alibaba 家族 | Qwen 系列 | — |
| **2** | DeepSeek 家族 | DeepSeek 系列 | `deepseek_chat` |
| **3** | ByteDance 家族 | Doubao 系列 | — |
| **4** | Moonshot 家族 | Kimi 系列 | `kimi_k2`, `moonshot_v1` |
| **5** | Google 家族 | Gemini 系列 | `gemini_3_flash` |
| **6** | Anthropic 家族 | Claude 系列 | — |
| **7** | xAI 家族 | Grok 系列 | `grok_3` |

---

## 五、人机协作模式（`method` 字段）

当 `label = 2` 时，记录包含 `method` 字段，取值如下：

| method 值 | 模式名称 | 说明 |
|-----------|---------|------|
| `"machine-modify-human"` | 机器润色/重述 | 使用机器对人类文本进行润色（polish）或重述（paraphrase） |
| `"machine-continue-human (long prefix)"` | 机器续写（长前缀） | 将较长的类文本作为开头，使用大模型进行续写 |
| `"machine-continue-human (short prefix)"` | 机器续写（短前缀） | 将较短的人类文本作为开头，使用大模型进行续写 |
| `"human-mix-machine"` | 人机混合写作 | 纯人类文本和纯机器文本互相混合（mixing）写在一起 |
