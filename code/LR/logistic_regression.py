import numpy as np


class LogisticRegression:
    def __init__(self, learning_rate=0.01, max_iter=1000, tol=1e-4):
        self.lr = learning_rate  # 学习率
        self.max_iter = max_iter  # 最大迭代数
        self.tol = tol  # 收敛阈值
        self.w = None  # 权重向量（待训练）
        self.b = 0.0  # 偏置项

    def sigmoid(self, z):
        # 数值稳定版 sigmoid函数
        z = np.clip(z, -500, 500)
        return 1 / (1 + np.exp(-z))

    def fit(self, X, y):
        # X: 训练数据，形状为 (n_samples, n_features)
        # y: 训练二分类标签，形状为 (n_samples,)
        n_samples, n_features = X.shape
        self.w = np.zeros(n_features)
        self.b = 0.0

        for i in range(self.max_iter):
            z = np.dot(X, self.w) + self.b
            y_pred = self.sigmoid(z)

            # 计算损失
            loss = -np.mean(
                y * np.log(y_pred + 1e-15) + (1 - y) * np.log(1 - y_pred + 1e-15)
            )

            # 梯度
            dw = np.dot(X.T, (y_pred - y)) / n_samples
            db = np.sum(y_pred - y) / n_samples

            # 更新参数
            w_old = self.w.copy()
            self.w -= self.lr * dw
            self.b -= self.lr * db

            # 收敛判断
            if np.linalg.norm(self.w - w_old) < self.tol:
                print(f"收敛于第{i+1}轮迭代，损失值：{loss:.6f}")
                break

    def predict(self, X):
        z = np.dot(X, self.w) + self.b
        y_prob = self.sigmoid(z)
        return (y_prob >= 0.5).astype(int)
