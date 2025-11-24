from gensim.models import KeyedVectors
import numpy as np


def load_word_vectors(file_path):
    # 加载预训练的词向量模型。
    print(f"正在加载词向量模型：{file_path} ...")
    word_vectors = KeyedVectors.load_word2vec_format(file_path, binary=False)
    print(
        f"✅ 词向量模型加载完成。词汇量：{len(word_vectors.index_to_key)}，向量维度：{word_vectors.vector_size}"
    )
    return word_vectors


def sentence_to_vector(tokens, wv):
    # 将分词后的句子转为平均词向量
    vectors = []
    for word in tokens:
        if word in wv.key_to_index:  # 判断词是否在词向量模型中
            vectors.append(wv[word])
    if len(vectors) == 0:
        return np.zeros(
            wv.vector_size
        )  # 如果句子中没有任何词在词向量模型中，返回零向量
    return np.mean(vectors, axis=0)
