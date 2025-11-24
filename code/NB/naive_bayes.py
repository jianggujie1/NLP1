from collections import defaultdict
import numpy as np


class NaiveBayesClassifier:
    def __init__(self):
        self.vocab = set()  # 词汇表
        self.word_count_pos = defaultdict(int)  # 正类词频
        self.word_count_neg = defaultdict(int)  # 负类词频
        self.total_words_pos = 0  # 正类总词数
        self.total_words_neg = 0  # 负类总词数
        self.prior_pos = 0  # P(正类)
        self.prior_neg = 0  # P(负类)

    def fit(self, tokenized_texts, labels):
        pos_nums = sum(labels)
        neg_nums = len(labels) - pos_nums
        total = len(labels)

        self.prior_pos = pos_nums / total  # 计算先验概率 P(正类)
        self.prior_neg = neg_nums / total  # 计算先验概率 P(负类)

        # 遍历所有样本
        for tokens, label in zip(tokenized_texts, labels):
            if label == 1:  # 正类样本
                for word in tokens:
                    self.vocab.add(word)
                    self.word_count_pos[word] += 1
                    self.total_words_pos += 1
            else:  # 负类样本
                for word in tokens:
                    self.vocab.add(word)
                    self.word_count_neg[word] += 1
                    self.total_words_neg += 1

    def predict(self, tokenized_text):
        # 使用log防止下溢
        log_prob_pos = np.log(self.prior_pos)
        log_prob_neg = np.log(self.prior_neg)

        vocab_size = len(self.vocab)

        for word in tokenized_text:
            # 只考虑训练集中出现过的词
            if word in self.vocab:
                # 计算 P(词｜正类) 和 P(词｜负类) 的拉普拉斯平滑
                prob_word_given_pos = (self.word_count_pos[word] + 1) / (
                    self.total_words_pos + vocab_size
                )
                prob_word_given_neg = (self.word_count_neg[word] + 1) / (
                    self.total_words_neg + vocab_size
                )
                log_prob_pos += np.log(prob_word_given_pos)
                log_prob_neg += np.log(prob_word_given_neg)

        return 1 if log_prob_pos > log_prob_neg else 0

    def predict_batch(self, tokenized_texts):
        return [self.predict(tokens) for tokens in tokenized_texts]
