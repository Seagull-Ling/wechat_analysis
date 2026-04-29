from wordcloud import WordCloud
import pandas as pd
import jieba
import re
from collections import Counter
import base64
import io
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

class WordCloudAnalyzer:
    def __init__(self, stopwords_path="data/CNstopwords.txt", font_path="data/simhei.ttf"):
        self.stopwords_path = stopwords_path
        self.font_path = font_path
        self.stopwords = self._load_stopwords()
    
    def _load_stopwords(self):
        with open(self.stopwords_path, 'r', encoding='utf-8') as f:
            lines = f.readlines()
            return [line.strip().replace("\ufeff", "") for line in lines]
    
    def _preprocess_text(self, texts):
        norm_texts = []
        pattern = re.compile("(\[.+?\])")
        for text in texts:
            if pd.isna(text):
                continue
            text = pattern.sub('', str(text)).replace("\n", "")
            words = jieba.lcut(text)
            res = [word for word in words if word not in self.stopwords and word.replace(" ", "") != "" and len(word) > 1]
            if res != []:
                norm_texts.extend(res)
        return norm_texts
    
    def generate_wordcloud_base64(self, df, is_send=None, max_words=200):
        if is_send is not None:
            filtered_df = df[df['isSend'] == is_send]
        else:
            filtered_df = df
        
        texts = filtered_df['content'].to_list()
        norm_texts = self._preprocess_text(texts)
        
        if not norm_texts:
            return None
        
        count_dict = dict(Counter(norm_texts))
        
        wc = WordCloud(
            font_path=self.font_path, 
            background_color='white', 
            include_numbers=False,
            random_state=0,
            width=800,
            height=600,
            max_words=max_words
        )
        wc = wc.fit_words(count_dict)
        
        img_buffer = io.BytesIO()
        wc.to_image().save(img_buffer, format='PNG')
        img_buffer.seek(0)
        img_base64 = base64.b64encode(img_buffer.getvalue()).decode('utf-8')
        
        return img_base64
    
    def get_word_frequency(self, df, is_send=None, top_n=50):
        if is_send is not None:
            filtered_df = df[df['isSend'] == is_send]
        else:
            filtered_df = df
        
        texts = filtered_df['content'].to_list()
        norm_texts = self._preprocess_text(texts)
        
        if not norm_texts:
            return []
        
        count_dict = dict(Counter(norm_texts))
        sorted_words = sorted(count_dict.items(), key=lambda x: x[1], reverse=True)
        
        return [{"word": word, "count": count} for word, count in sorted_words[:top_n]]
