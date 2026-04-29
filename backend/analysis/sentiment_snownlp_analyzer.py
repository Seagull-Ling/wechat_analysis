from snownlp import SnowNLP
import pandas as pd
import base64
import io
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
sns.set_style('white', {'font.sans-serif': ['simhei', 'FangSong']})

class SentimentSnowNLPAnalyzer:
    def __init__(self):
        pass
    
    def calculate_sentiment_scores(self, df):
        if 'sentiment_score' in df.columns:
            return df
        
        texts = df['content'].to_list()
        scores = []
        for i, text in enumerate(texts):
            if pd.isna(text) or text == '':
                scores.append(0.5)
            else:
                try:
                    s = SnowNLP(str(text))
                    scores.append(s.sentiments)
                except:
                    scores.append(0.5)
        
        df = df.copy()
        df['sentiment_score'] = scores
        return df
    
    def get_sentiment_trend(self, df, time_col='newTime'):
        if 'sentiment_score' not in df.columns:
            df = self.calculate_sentiment_scores(df)
        
        send_df = df[df['isSend'] == 1]
        receive_df = df[df['isSend'] == 0]
        
        if time_col not in df.columns:
            if 'createTime' in df.columns:
                df['newTime'] = pd.to_datetime(df['createTime'], unit='ms').dt.to_period('M').astype(str)
                time_col = 'newTime'
            else:
                return None
        
        send_mean = send_df.groupby(time_col).agg({'sentiment_score': 'mean'}).reset_index()
        receive_mean = receive_df.groupby(time_col).agg({'sentiment_score': 'mean'}).reset_index()
        
        send_mean['is_send'] = 'send'
        receive_mean['is_send'] = 'receive'
        
        combined = pd.concat([send_mean, receive_mean], ignore_index=True)
        combined = combined.rename(columns={time_col: '时间', 'sentiment_score': '情感得分均值'})
        
        return {
            "data": combined.to_dict(orient='records'),
            "time_periods": sorted(list(df[time_col].unique()))
        }
    
    def get_sentiment_distribution(self, df):
        if 'sentiment_score' not in df.columns:
            df = self.calculate_sentiment_scores(df)
        
        scores = df['sentiment_score'].tolist()
        
        bins = [0, 0.2, 0.4, 0.6, 0.8, 1.0]
        labels = ['非常负面(0-0.2)', '负面(0.2-0.4)', '中性(0.4-0.6)', '正面(0.6-0.8)', '非常正面(0.8-1.0)']
        
        df['情感区间'] = pd.cut(df['sentiment_score'], bins=bins, labels=labels, include_lowest=True)
        distribution = df['情感区间'].value_counts().to_dict()
        
        return {
            "distribution": {k: int(v) for k, v in distribution.items()},
            "average_score": float(df['sentiment_score'].mean()),
            "send_average": float(df[df['isSend'] == 1]['sentiment_score'].mean()) if len(df[df['isSend'] == 1]) > 0 else 0,
            "receive_average": float(df[df['isSend'] == 0]['sentiment_score'].mean()) if len(df[df['isSend'] == 0]) > 0 else 0
        }
