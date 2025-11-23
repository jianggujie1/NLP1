from datasets import load_dataset
import jieba


def load_chnsenticrop():
    # 加载 Kerwin11/ChnSentiCorp 数据集
    dataset = load_dataset("Kerwin11/ChnSentiCorp")
    train_ds = dataset["train"]
    test_ds = dataset["test"]
    return train_ds, test_ds


def tokenize(text):
    # 基于jieba中文分词工具进行分词
    return list(jieba.cut(text))


def preprocess_dataset(dataset):
    # 对数据集每条样本进行分词处理
    texts = dataset["text"]
    labels = dataset["label"]
    tokenized_texts = [tokenize(text) for text in texts]
    return tokenized_texts, labels


if __name__ == "__main__":
    train_ds, test_ds = load_chnsenticrop()
    train_texts, train_labels = preprocess_dataset(train_ds)
    test_texts, test_labels = preprocess_dataset(test_ds)

    print("训练集样本数:", len(train_texts))
    print("示列训练集样本分词:", train_texts[0], "标签:", train_labels[0])
