from data_loader import load_chnsenticrop, preprocess_dataset
from naive_bayes import NaiveBayesClassifier
from sklearn.metrics import accuracy_score  # 用于评语
from collections import Counter


def main():
    # 1. 加载数据集
    train_ds, test_ds = load_chnsenticrop()
    train_texts, train_labels = preprocess_dataset(train_ds)
    test_texts, test_labels = preprocess_dataset(test_ds)
    print("训练集标签分布：", Counter(train_labels))
    print("测试集标签分布：", Counter(test_labels))

    # 2. 训练朴素贝叶斯分类器
    nb = NaiveBayesClassifier()
    nb.fit(train_texts, train_labels)

    # 3. 预测测试集
    pred_labels = nb.predict_batch(test_texts)

    # 4. 评估准确率
    accuracy = accuracy_score(test_labels, pred_labels)
    print(f"朴素贝叶斯准确率: {accuracy:.4f}")


if __name__ == "__main__":
    main()
