import jieba
import numpy as np
import pickle
import os
from gensim.models import Word2Vec

os.makedirs("./saved_models", exist_ok=True)

corpus = [
    ["狐狸", "跳过", "了", "一只", "懒惰", "的", "狗"],
    ["棕色", "的", "狐狸", "跑", "得", "很快"],
    ["猫", "喜欢", "抓", "老鼠"],
    ["狗", "是", "人类", "的", "朋友"]
]

print("正在训练模型...")
tiny_model = Word2Vec(sentences=corpus, vector_size=100, window=5, min_count=1, workers=4)
w2v_model = tiny_model.wv

model_pkl_path = "./saved_models/word2vec_model.pkl"
with open(model_pkl_path, "wb") as f:
    pickle.dump(w2v_model, f)

print("模型加载成功，词表大小：", len(w2v_model))
print("="*50)

def preprocess_chinese_sentence(sentence):
    words = jieba.lcut(sentence)
    valid_words = [word for word in words if word in w2v_model]
    return valid_words

def get_sentence_vector(words, model):
    if not words:
        return np.zeros(model.vector_size)
    word_vectors = np.array([model[word] for word in words])
    sentence_vector = np.mean(word_vectors, axis=0)
    return sentence_vector

if __name__ == "__main__":
    sentence = "这只棕色的狐狸跳过了一只懒惰的狗。"
    print("句子：", sentence)

    tokens = preprocess_chinese_sentence(sentence)
    print("分词结果：", tokens)
    print("向量维度：", (w2v_model.vector_size,))

    sentence_vec = get_sentence_vector(tokens, w2v_model)

    vec_mean = np.mean(sentence_vec)
    vec_std = np.std(sentence_vec)
    print(f"向量摘要 - 均值：{vec_mean:.4f}, 标准差：{vec_std:.4f}")

    total_words = len(jieba.lcut(sentence))
    valid_words_count = len(tokens)
    print(f"有效词数/总词数：{valid_words_count}/{total_words}")

    print("\n与句子向量最相似的词：")
    most_similar_words = w2v_model.similar_by_vector(sentence_vec, topn=5)
    for word, sim in most_similar_words:
        print(f"  {word}: {sim:.4f}")

    print("\n向量前10个维度：")
    print(sentence_vec[:10])