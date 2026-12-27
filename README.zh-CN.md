# 有依据的客服 Agent

[English](README.md) | 简体中文

只根据你自己的产品资料回答客户。资料里没有的，就转给真人处理。

![聊天页面：左边是回复，右边是依据和检查结果](docs/chat.jpg)

截图里，第一稿重复了客户说的“300”，而资料里没有这个数字，被检查拦下；第二稿通过后才发出。

## 工作过程

1. **起草。** 模型写回复，并列出用了哪几条资料。
2. **固定检查。** 用普通代码核对回复和资料：数字、价格、型号、证书、保修、折扣、链接和禁用词。
3. **再次复核。** 模型对照资料再检查一遍。
4. **发送或转人工。** 不通过就重写一次，还不通过就转给真人。

标为 `pending`（待确认）的内容不会交给模型。模型只知道它的名称，所以知道什么时候该转人工。

演示用的公司 Lumora、投影仪和价格都是虚构的。

## 快速开始

需要 Python 3.10 或更新版本，以及 [DeepSeek API 密钥](https://platform.deepseek.com/)。聊天页面不用另外装包。

```bash
git clone https://github.com/simonshi-stu/grounded-support-agent.git
cd grounded-support-agent
python scripts/build_kb.py
```

把 `.env.example` 复制成 `.env`，填好 `DEEPSEEK_API_KEY`，再运行：

```bash
python -m agent.server --open
```

页面地址是 http://127.0.0.1:8765 。没填密钥也能打开，但所有问题都会转人工。客户消息和产品资料会发给 DeepSeek 处理。

## 换成自己的产品

1. 修改 `knowledge/company.json`：

   | 字段 | 含义 |
   |---|---|
   | `brand`、`product` | 品牌名，卖什么 |
   | `models` | 客服可以谈的全部型号 |
   | `model_pattern` | 识别型号的正则表达式。括号里的几段会拼起来，所以 `P-10` 和 `p 10` 都算 `P10` |
   | `banned_words` | 不能让客户看到的词，例如供应商名字 |
   | `extra_rules` | 给模型的额外规则 |
   | `refuse_when`、`refuse_reply` | 什么情况要拒绝，以及固定的回复 |

2. 填写 `knowledge/` 里的表格：

   | 文件 | 内容 |
   |---|---|
   | `facts.csv` | 一行一个参数，写明来源文件和原文 |
   | `faq.csv` | 常见问答，同一问题的不同问法用 `\|` 隔开 |
   | `prices.csv` | 分档价格、货币、贸易条款和有效期 |
   | `policies.csv` | 运费、保修、付款等 |
   | `handoff_rules.csv` | 什么情况转人工 |
   | `manuals/型号.md` | 说明书文字，每个主题一个 `## 小节` |

3. 确认过的行，`status` 填 `ok`，其余填 `pending`。说明书文件没有这个标记，所以只放确认过的内容。
4. 重新运行 `python scripts/build_kb.py`。来源里找不到原文、价格过期或有重复行时，它会停下来并说明原因。
5. 把 `eval/cases.json` 里的问题，以及 `tests/` 里用到的演示资料换成自己的。

自动问候和转人工的固定句子有英语、中文、西班牙语。其他语言会用英语的固定句子，回答本身仍跟随客户的语言。想增加语言，改 `agent/core.py` 里的 `TEXT`。

## 资料全部放进提示词，还是先检索？

在 `.env` 里设置 `SUPPORT_MODE`，然后重启：

- `full`（默认）：全部资料放进提示词。
- `search`：用多语言向量模型找出最相关的 5 条。先运行 `pip install -r requirements.txt`，第一次使用会下载模型。

我用一份没有公开的智能眼镜资料（约 215 条）比较过，模型是 `deepseek-flash`，每题跑两遍。

| 同样的资料，两种做法 | 79 道回归题通过 | 另外 50 题用对资料作答 | 每题输入 token | 每题费用 |
|---|---|---|---|---|
| 全部放进提示词 | **79** | **47** | 12,483 | $0.000191 |
| 只放最相关的 5 条 | 76 | 40 | 2,177 | $0.000166 |

- 检索把输入减少了 83%，费用只少了 13%。因为内容不变的提示词按缓存价计费，约为原价的 2%。
- 检索漏掉资料时，客服会转人工。我读过的回复里没有发现答错的。
- 如果消息隔很久才来一条、缓存已经失效，检索会便宜很多。
- 题目是自己写的，不是真实客户的原话。原资料没有放进这个仓库，所以这张表无法直接重现。

用本仓库的演示资料跑一遍，`full` 通过 28/28，`search` 通过 27/28。

## 测试

离线测试，不花钱：

```bash
pip install pytest numpy
python -m pytest -q tests
```

用真实模型测试，每种做法不到 1 美分：

```bash
python eval/run_eval.py --modes full
python eval/run_eval.py --modes full search
```

脚本会显示通过题数、token、费用和没通过的题，全部回复保存在 `data/eval.json`。每次结果可能略有不同。

## 文件

| 路径 | 作用 |
|---|---|
| `agent/core.py` | 从起草到转人工的流程 |
| `agent/rules.py` | 固定检查 |
| `agent/knowledge.py`、`scripts/build_kb.py` | 读取和校验资料 |
| `agent/retrieve.py` | BM25、向量检索和合并 |
| `agent/server.py`、`web/index.html` | 本机聊天页面 |
| `eval/` | 测试题和付费比较 |

## 局限

- 这是本机演示。页面只能在自己电脑上打开，没有登录功能，重启后对话会清空。
- 没有接 WhatsApp、Messenger 等渠道。
- 检查能拦下很多错误，但拦不住全部。给真实客户使用前，请先让人审核回复。

## 许可

[MIT](LICENSE)
