from NB.data_loader import load_chnsenticrop, preprocess_dataset
from NB.naive_bayes import NaiveBayesClassifier
from sklearn.metrics import accuracy_score  # 用于评估分类器性能
from collections import Counter

# 导入逻辑回归相关模块
from LR.word_vector_loader import load_word_vectors, sentence_to_vector
from LR.logistic_regression import LogisticRegression
import numpy as np


def main():
    # ------------ NB 分类器流程 ------------
    print("===== 朴素贝叶斯分类器流程 =====")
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
    # ------------ 结束 ------------

    # ------------ LR 分类器流程 ------------
    print("\n===== 逻辑回归分类器流程 =====")
    # 1. 加载词向量，使用汉语词向量构建特征
    wv = load_word_vectors("data/sgns.weibo.word")

    # 2. 准备训练和测试数据的向量表示
    print("正在转换训练集文本为向量表示(平均池化)...")
    X_train = np.array([sentence_to_vector(tokens, wv) for tokens in train_texts])
    X_test = np.array([sentence_to_vector(tokens, wv) for tokens in test_texts])
    print(f"词向量维度: {X_train.shape[1]}")

    # 3. 训练逻辑回归分类器
    lr_model = LogisticRegression(learning_rate=0.01, max_iter=1000)
    lr_model.fit(X_train, np.array(train_labels))
    pred_lr = lr_model.predict(X_test)
    acc_lr = accuracy_score(test_labels, pred_lr)
    print(f"逻辑回归准确率: {acc_lr:.4f}")
    # ------------ 结束 ------------


if __name__ == "__main__":
    main()
