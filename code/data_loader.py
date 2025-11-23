from datasets import load_dataset
import jieba


def load_chnsenticrop():
    # 加载 lansinuote/ChnSentiCorp 数据集
    dataset = load_dataset("lansinuote/ChnSentiCorp")
    train_ds = dataset["train"]
    test_ds = dataset["test"]
    return train_ds, test_ds


def tokenize(text, stopwords):
    # 基于jieba中文分词工具进行分词
    tokens = jieba.cut(text)
    if stopwords:
        tokens = [word for word in tokens if word not in stopwords]
    return tokens


def preprocess_dataset(dataset):
    # 对数据集每条样本进行分词处理
    texts = dataset["text"]
    labels = dataset["label"]
    stopwords = load_stopwords("data/stopwords_hit.txt")
    tokenized_texts = [tokenize(text, stopwords) for text in texts]
    return tokenized_texts, labels


def load_stopwords(file_path=None):
    # 使用哈工大停用词表
    if file_path is None:
        # 默认停用词表
        return {
            # 原有词
            "的",
            "了",
            "和",
            "是",
            "我",
            "不",
            "在",
            "有",
            "他",
            "这",
            "就",
            "人",
            "都",
            "一个",
            "上",
            "也",
            "很",
            "到",
            "说",
            "要",
            "一",
            "去",
            "你",
            "会",
            "着",
            "没有",
            "看",
            "好",
            "自己",
            "这儿",
            "那儿",
            "为",
            "但",
            "我们",
            "来",
            "还",
            "把",
            "吧",
            "吗",
            "呢",
            "啊",
            "哦",
            "呀",
            # 新增：标点符号
            "，",
            "。",
            "！",
            "？",
            "；",
            "：",
            "“",
            "”",
            "‘",
            "’",
            "（",
            "）",
            "【",
            "】",
            "[",
            "]",
            "(",
            ")",
            ".",
            ",",
            "!",
            "?",
            ";",
            ":",
            '"',
            "'",
            "-",
            "_",
            " ",
            "\t",
            "\n",
            "\r",
            # 新增：常见无意义单字（可选）
            "个",
            "中",
            "大",
            "小",
            "多",
            "少",
            "高",
            "低",
            "新",
            "旧",
            "快",
            "慢",
        }
    else:
        with open(file_path, "r", encoding="utf-8") as f:
            return set(line.strip() for line in f)


if __name__ == "__main__":
    train_ds, test_ds = load_chnsenticrop()
    train_texts, train_labels = preprocess_dataset(train_ds)
    test_texts, test_labels = preprocess_dataset(test_ds)

    print("训练集样本数:", len(train_texts))
    print("示列训练集样本分词:", train_texts[0], "标签:", train_labels[0])
