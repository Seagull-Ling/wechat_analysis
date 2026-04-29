import pandas as pd
import jieba
import re
from collections import Counter

class KeywordAnalyzer:
    def __init__(self, stopwords_path="data/CNstopwords.txt"):
        self.stopwords_path = stopwords_path
        self.stopwords = self._load_stopwords()
    
    def _load_stopwords(self):
        with open(self.stopwords_path, 'r', encoding='utf-8') as f:
            lines = f.readlines()
            return [line.strip().replace("\ufeff", "") for line in lines]
    
    def _preprocess_text(self, text):
        if pd.isna(text) or text == '':
            return ''
        pattern = re.compile("(\[.+?\])")
        return pattern.sub('', str(text)).replace("\n", "")
    
    def search_keyword(self, df, keyword, context_window=2):
        df = df.copy()
        df['processed_content'] = df['content'].apply(self._preprocess_text)
        
        mask = df['processed_content'].str.contains(keyword, na=False)
        matched_indices = df[mask].index.tolist()
        
        results = []
        for idx in matched_indices:
            start_idx = max(0, idx - context_window)
            end_idx = min(len(df), idx + context_window + 1)
            
            context_messages = []
            for i in range(start_idx, end_idx):
                row = df.iloc[i]
                context_messages.append({
                    "index": int(i),
                    "content": str(row['content']) if not pd.isna(row['content']) else "",
                    "isSend": int(row['isSend']),
                    "isMatched": i == idx
                })
            
            row = df.iloc[idx]
            results.append({
                "index": int(idx),
                "content": str(row['content']) if not pd.isna(row['content']) else "",
                "isSend": int(row['isSend']),
                "createTime": int(row['createTime']) if 'createTime' in row and not pd.isna(row['createTime']) else 0,
                "context": context_messages
            })
        
        return {
            "keyword": keyword,
            "total_matches": len(results),
            "matches": results
        }
    
    def get_keyword_frequency(self, df, keyword):
        df = df.copy()
        df['processed_content'] = df['content'].apply(self._preprocess_text)
        
        count = df['processed_content'].str.contains(keyword, na=False).sum()
        
        send_count = df[(df['processed_content'].str.contains(keyword, na=False)) & (df['isSend'] == 1)].shape[0]
        receive_count = count - send_count
        
        return {
            "keyword": keyword,
            "total_count": int(count),
            "send_count": int(send_count),
            "receive_count": int(receive_count),
            "percentage": round(count / len(df) * 100, 4) if len(df) > 0 else 0
        }
    
    def get_keyword_time_distribution(self, df, keyword):
        df = df.copy()
        df['processed_content'] = df['content'].apply(self._preprocess_text)
        
        if 'createTime' not in df.columns:
            return None
        
        try:
            df['datetime'] = pd.to_datetime(df['createTime'], unit='ms')
        except:
            df['datetime'] = pd.to_datetime(df.index)
        
        df['year_month'] = df['datetime'].dt.strftime('%Y-%m')
        
        matched_df = df[df['processed_content'].str.contains(keyword, na=False)]
        
        monthly_distribution = matched_df.groupby('year_month').size().reset_index(name='count')
        monthly_distribution = monthly_distribution.sort_values('year_month')
        
        df['weekday'] = df['datetime'].dt.weekday
        df['hour'] = df['datetime'].dt.hour
        
        hourly_distribution = matched_df.groupby('hour').size().reset_index(name='count')
        weekday_distribution = matched_df.groupby('weekday').size().reset_index(name='count')
        
        weekday_names = {0: '周一', 1: '周二', 2: '周三', 3: '周四', 4: '周五', 5: '周六', 6: '周日'}
        weekday_distribution['weekday_name'] = weekday_distribution['weekday'].map(weekday_names)
        
        return {
            "keyword": keyword,
            "monthly": monthly_distribution.to_dict(orient='records'),
            "hourly": hourly_distribution.to_dict(orient='records'),
            "weekday": weekday_distribution.to_dict(orient='records')
        }
    
    def get_hot_words(self, df, top_n=50):
        df = df.copy()
        
        all_words = []
        pattern = re.compile("(\[.+?\])")
        
        for _, row in df.iterrows():
            text = row['content']
            if pd.isna(text) or text == '':
                continue
            text = pattern.sub('', str(text)).replace("\n", "")
            words = jieba.lcut(text)
            res = [word for word in words if word not in self.stopwords and word.replace(" ", "") != "" and len(word) > 1]
            all_words.extend(res)
        
        word_counts = Counter(all_words)
        sorted_words = sorted(word_counts.items(), key=lambda x: x[1], reverse=True)
        
        return {
            "total_unique_words": len(word_counts),
            "hot_words": [{"word": word, "count": count} for word, count in sorted_words[:top_n]]
        }
    
    def get_keyword_stats(self, df, keyword):
        frequency = self.get_keyword_frequency(df, keyword)
        time_dist = self.get_keyword_time_distribution(df, keyword)
        
        return {
            "frequency": frequency,
            "time_distribution": time_dist
        }
