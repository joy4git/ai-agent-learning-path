# 阶段四：Tokenizer 实现

> **目标**：理解并实现 LLM 的 Tokenizer，从 BPE 到 SentencePiece  
> **时长**：3-4 周（全职）  
> **核心产出**：从零实现一个 BPE Tokenizer，训练自己的 tokenizer

---

## 🏗️ Tokenizer 全景

```
Tokenizer 技术演进
├── Word-level Tokenizer
│   ├── 缺点：词汇表爆炸，OOV 问题
│   └── 代表：原始 RNN 模型
├── WordPiece (Google, 2016)
│   ├── BERT 使用的 tokenizer
│   └── 子词分割，控制词汇表大小
├── BPE (Byte-Pair Encoding, 2015) ⭐⭐⭐
│   ├── GPT-2 使用的 tokenizer
│   ├── 统计最优的合并策略
│   └── 所有现代 LLM 的标准
├── Unigram LM (2018)
│   ├── SentencePiece 的另一种算法
│   └── 基于无监督学习
└── SentencePiece ⭐⭐⭐
    ├── 语言无关的 tokenizer
    ├── 直接操作原始文本
    └── BPE + Unigram 两种算法
```

---

## 2.1 BPE — 字节对编码

### 2.1.1 算法原理

```
BPE (Byte-Pair Encoding) 算法

核心思想：从字符级别开始，逐步合并最常见的字符/子词对

算法步骤：
1. 初始化：将每个字符作为独立的 token
2. 统计：统计文本中相邻 token 对的频率
3. 合并：找到频率最高的 token 对，合并为新 token
4. 重复：步骤 2-3，直到达到目标词汇表大小

示例：
初始词汇: ['h', 'e', 'l', 'o', ' ', 'w', 'r', 'd']
文本: "hello world hello world"

频率统计:
  h-e: 2, e-l: 2, l-l: 2, l-o: 2, o- : 2,  -w: 2, w-o: 2, o-r: 2, r-l: 2, l-d: 2

合并最高频对 "l-l" → "ll"
新词汇: ['h', 'e', 'll', 'o', ' ', 'w', 'r', 'd']
文本编码: "he" + "ll" + "o" + " " + "wo" + "r" + "d"

重复合并，直到词汇表达到目标大小

数学性质：
- BPE 产生的是前缀自由码（prefix-free code）
- 合并顺序由频率决定，等价于哈夫曼编码的变体
- 词汇表大小 V 与合并次数 M 的关系: M = V - V_init
"""

class BPETokenizer:
    """从零实现 BPE Tokenizer"""
    
    def __init__(self, vocab_size=32000):
        self.vocab_size = vocab_size
        self.vocab = {}  # token -> id
        self.bpe_merges = []  # (token1, token2) 合并对
        self.model = None  # 训练后的模型
    
    def train(self, texts: List[str]):
        """训练 BPE tokenizer"""
        # Step 1: 初始化词汇（所有字符 + 字节）
        word_freqs = self._count_word_frequencies(texts)
        self._init_vocab(word_freqs)
        
        # Step 2: BPE 合并循环
        for _ in range(self.vocab_size - len(self.vocab)):
            # 统计相邻 token 对的频率
            pair_freq = self._count_pair_frequencies(word_freqs)
            if not pair_freq:
                break
            
            # 找到最高频的对
            best_pair = max(pair_freq, key=pair_freq.get)
            self.bpe_merges.append(best_pair)
            
            # 执行合并
            self._apply_merge(best_pair, word_freqs)
        
        # 构建最终词汇表
        self._build_vocab()
    
    def _count_word_frequencies(self, texts: List[str]) -> Dict:
        """统计词频"""
        freqs = {}
        for text in texts:
            # 简单分词：按空格分割
            words = text.split()
            for word in words:
                # 将 word 分割为字符级别
                chars = list(word)
                word_key = tuple(chars)
                freqs[word_key] = freqs.get(word_key, 0) + 1
        return freqs
    
    def _count_pair_frequencies(self, word_freqs: Dict) -> Dict:
        """统计相邻 token 对的频率"""
        pair_freq = {}
        for word, freq in word_freqs.items():
            tokens = list(word)
            for i in range(len(tokens) - 1):
                pair = (tokens[i], tokens[i + 1])
                pair_freq[pair] = pair_freq.get(pair, 0) + freq
        return pair_freq
    
    def _apply_merge(self, pair: tuple, word_freqs: Dict):
        """执行 BPE 合并"""
        new_freqs = {}
        new_token = pair[0] + pair[1]
        
        for word, freq in word_freqs.items():
            tokens = list(word)
            new_tokens = []
            i = 0
            while i < len(tokens):
                if (i < len(tokens) - 1 and 
                    tokens[i] == pair[0] and tokens[i + 1] == pair[1]):
                    new_tokens.append(new_token)
                    i += 2
                else:
                    new_tokens.append(tokens[i])
                    i += 1
            
            new_word = tuple(new_tokens)
            new_freqs[new_word] = new_freqs.get(new_word, 0) + freq
        
        word_freqs.clear()
        word_freqs.update(new_freqs)
    
    def encode(self, text: str) -> List[int]:
        """编码文本为 token IDs"""
        tokens = list(text)
        
        # 应用 BPE 合并规则
        while True:
            pairs = [(tokens[i], tokens[i + 1]) for i in range(len(tokens) - 1)]
            best_pair = None
            best_idx = -1
            
            for idx, pair in enumerate(pairs):
                if pair in self.bpe_merges:
                    if best_pair is None:
                        best_pair = pair
                        best_idx = idx
            
            if best_pair is None:
                break
            
            # 合并
            tokens = tokens[:best_idx] + [best_pair[0] + best_pair[1]] + tokens[best_idx + 2:]
        
        return [self.vocab.get(''.join(tokens) if len(tokens) == 1 else ''.join(tokens), 0) for tokens in [tokens]]
    
    def decode(self, token_ids: List[int]) -> str:
        """解码 token IDs 为文本"""
        tokens = []
        for tid in token_ids:
            if tid in self.id_to_token:
                tokens.append(self.id_to_token[tid])
        return ''.join(tokens)
```

### 2.1.2 实际应用：训练自己的 Tokenizer

```python
"""
使用 SentencePiece 训练生产级 Tokenizer

SentencePiece 的优势：
1. 语言无关：直接操作原始字节
2. 支持 BPE 和 Unigram 两种算法
3. 生成独立的二进制模型文件，部署方便
4. 处理 Unicode 和 emoji 良好

训练流程：
"""

import sentencepiece as spm

def train_sentencepiece(tokenizer_path: str, corpus_path: str, vocab_size: int = 32000):
    """使用 SentencePiece 训练 tokenizer"""
    
    spm.SentencePieceTrainer.train(
        input=corpus_path,           # 训练语料
        model_prefix=tokenizer_path, # 输出前缀
        vocab_size=vocab_size,       # 词汇表大小
        model_type='bpe',            # BPE 算法
        character_coverage=0.9995,   # 字符覆盖率（越高越好，但词汇表越大）
        max_sentence_length=10000,   # 最大句子长度
        shuffle_input_sentence=True, # 打乱输入
        normalization_rule_name='nmt',  # 标准化规则
        user_defined_symbols=['<unk>', '<s>', '</s>', '[CLS]', '[SEP]', '[MASK]'],
        split_digits=True,           # 分割数字
        byte_fallback=True,          # 字节回退（处理 OOV）
        allow_whitespace_only_pieces=True,
    )
    
    # 加载训练好的 tokenizer
    sp = spm.SentencePieceProcessor()
    sp.load(tokenizer_path + '.model')
    
    return sp

# 使用
sp = train_sentencepiece(
    tokenizer_path='my_tokenizer',
    corpus_path='corpus.txt',
    vocab_size=32000,
)

# 编码
tokens = sp.encode('Hello, world!', out_type=str)
print(tokens)  # ['▁Hello', ',', '▁world', '!']

# 解码
text = sp.decode(tokens)
print(text)  # 'Hello, world!'

# 获取 token ID
token_ids = sp.encode('Hello, world!', out_type=int)
print(token_ids)  # [12345, 678, 901, 23]
```

---

## 2.2 Tokenizer 设计决策

```
LLM Tokenizer 的关键设计决策：

1. 词汇表大小：
   - GPT-2: 50,257 (Byte-level BPE)
   - LLaMA: 32,000 (SentencePiece BPE)
   - PaLM: 256,000 (SentencePiece BPE)
   - 趋势：词汇表越大，序列越短，但 embedding 参数量越大

2. 字节级 vs 字符级：
   - 字节级（GPT-2）：保证任何文本都可编码，但词汇表大
   - 字符级（LLaMA）：词汇表小，但需要处理 Unicode 组合字符

3. 特殊 token：
   - <bos>/<eos>: 句子边界
   - <pad>: 填充
   - <unk>: 未登录词
   - <mask>: 掩码（MLM 任务）
   - <s>/<\s>: 系统/用户标记（对话模型）

4. 训练数据：
   - 必须与预训练数据一致
   - 中文需要中文语料
   - 代码需要代码语料

5. 评估指标：
   - 编码率：有多少文本可以被编码
   - 平均序列长度：影响训练效率
   - OOV 率：未登录词频率
"""
```

---

## 📋 阶段学习清单

### 从零实现
- [ ] BPE 算法（训练 + 编码 + 解码）
- [ ] WordPiece 算法（对比 BPE）
- [ ] 字节级 BPE（GPT-2 风格）

### 实践项目
- [ ] 用 SentencePiece 训练一个 32K 词汇表的 tokenizer
- [ ] 对比不同词汇表大小对序列长度的影响
- [ ] 训练一个中文 tokenizer（使用 CNText 语料）
- [ ] 训练一个代码 tokenizer（使用 The Stack 语料）

### 论文精读
- [ ] BPE (Sennrich et al., 2015)
- [ ] WordPiece (Schuster & Nakajima, 2012)
- [ ] SentencePiece (Kudo & Richardson, 2018)

---

> **参考来源**：本阶段基于 GPT-2、LLaMA、PaLM 的 tokenizer 设计实践深度定制。
