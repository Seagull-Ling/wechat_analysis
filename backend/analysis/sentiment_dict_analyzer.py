import pandas as pd
import jieba
import base64
import io
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
plt.rcParams["font.sans-serif"] = ["SimHei"]
plt.rcParams['axes.unicode_minus'] = False
plt.rcParams.update({'font.size': 12.5})

class SentimentDictAnalyzer:
    def __init__(self, dict_path='data/大连理工大学中文情感词汇本体.xlsx'):
        self.dict_path = dict_path
        self.Joy, self.Like, self.Surprise, self.Anger, self.Depress, self.Fear, self.Dislike, self.Positive, self.Negative = self._get_sentiment_dict()
    
    def _get_sentiment_dict(self):
        df = pd.read_excel(self.dict_path)
        
        Joy = []
        Like = []
        Surprise = []
        Anger = []
        Depress = []
        Fear = []
        Dislike = []
        
        for idx, row in df.iterrows():
            if row['情感分类'] in ['PA', 'PE']:
                Joy.append(row['词语'])
            if row['情感分类'] in ['PD', 'PH', 'PG', 'PB', 'PK']:
                Like.append(row['词语'])
            if row['情感分类'] in ['PC']:
                Surprise.append(row['词语'])
            if row['情感分类'] in ['NA']:
                Anger.append(row['词语'])
            if row['情感分类'] in ['NB', 'NJ', 'NH', 'PF']:
                Depress.append(row['词语'])
            if row['情感分类'] in ['NI', 'NC', 'NG']:
                Fear.append(row['词语'])
            if row['情感分类'] in ['NE', 'ND', 'NN', 'NK', 'NL']:
                Dislike.append(row['词语'])
        
        Positive = Joy + Like + Surprise
        Negative = Anger + Depress + Fear + Dislike
        
        return Joy, Like, Surprise, Anger, Depress, Fear, Dislike, Positive, Negative
    
    def _emotion_caculate(self, text):
        positive = 0
        negative = 0
        anger = 0
        dislike = 0
        fear = 0
        depress = 0
        surprise = 0
        like = 0
        joy = 0
        
        wordlist = text.split(" ")
        wordset = set(wordlist)
        
        for word in wordset:
            freq = wordlist.count(word)
            if word in self.Positive:
                positive += freq
            if word in self.Negative:
                negative += freq
            if word in self.Anger:
                anger += freq
            if word in self.Dislike:
                dislike += freq
            if word in self.Fear:
                fear += freq
            if word in self.Depress:
                depress += freq
            if word in self.Surprise:
                surprise += freq
            if word in self.Like:
                like += freq
            if word in self.Joy:
                joy += freq
        
        emotion_info = {
            'length': len(wordlist),
            'positive': positive,
            'negative': negative,
            'anger': anger,
            'dislike': dislike,
            'fear': fear,
            'like': like,
            'depress': depress,
            'surprise': surprise,
            'joy': joy,
        }
        
        if positive > negative:
            polarity = '正面'
        elif positive == negative:
            polarity = '中立'
        else:
            polarity = '负面'
        
        dict_types = {'Anger': anger, 'Dislike': dislike, 'Fear': fear, 'Like': like, 'Depress': depress, 'Surprise': surprise, 'Joy': joy}
        sentiment_type = max(dict_types.items(), key=lambda x: x[1])[0]
        
        if dict_types[sentiment_type] == 0:
            sentiment_type = 'None'
        
        return sentiment_type, polarity, emotion_info
    
    def analyze_sentiment(self, df):
        if '情感类别' in df.columns and '情感极性' in df.columns:
            return df
        
        content = df['content'].to_list()
        content = [' '.join(jieba.lcut(str(s))) if not pd.isna(s) else '' for s in content]
        
        types = []
        polaritys = []
        details = []
        
        for i in range(len(content)):
            if content[i] == "":
                sentiment_type, polarity, detail = self._emotion_caculate("")
            else:
                sentiment_type, polarity, detail = self._emotion_caculate(content[i])
            types.append(sentiment_type)
            polaritys.append(polarity)
            details.append(str(detail))
        
        df = df.copy()
        df['情感类别'] = types
        df['情感极性'] = polaritys
        df['情感词汇统计'] = details
        
        return df
    
    def get_emotion_heatmap_data(self, df, time_col='newTime'):
        df = self.analyze_sentiment(df)
        
        if time_col not in df.columns:
            if 'createTime' in df.columns:
                df['newTime'] = pd.to_datetime(df['createTime'], unit='ms').dt.to_period('M').astype(str)
                time_col = 'newTime'
            else:
                return None
        
        df_filtered = df[df["情感类别"] != "None"]
        
        w = df_filtered.groupby([time_col, '情感类别'], as_index=False).count()
        w = w.loc[:, [time_col, '情感类别', 'msgId']]
        w.columns = ['时间', '情感', 'Count']
        
        emotion_order = ['Like', 'Depress', 'Anger', 'Dislike', 'Fear', 'Joy', 'Surprise']
        time_periods = sorted(list(df[time_col].unique()))
        
        data_heatmap = w.pivot(index='情感', columns='时间', values='Count')
        data_heatmap = data_heatmap.reindex(index=emotion_order, fill_value=0)
        data_heatmap = data_heatmap.reindex(columns=time_periods, fill_value=0)
        
        heatmap_data = []
        for emotion in emotion_order:
            for time in time_periods:
                count = int(data_heatmap.loc[emotion, time])
                heatmap_data.append({
                    "emotion": emotion,
                    "time": time,
                    "count": count
                })
        
        emotion_names = {
            'Like': '喜欢', 'Depress': '低落', 'Anger': '愤怒', 
            'Dislike': '厌恶', 'Fear': '恐惧', 'Joy': '快乐', 'Surprise': '惊讶'
        }
        
        return {
            "heatmap_data": heatmap_data,
            "emotions": emotion_order,
            "emotion_names": emotion_names,
            "time_periods": time_periods,
            "overall_distribution": self.get_emotion_distribution(df)
        }
    
    def get_emotion_distribution(self, df):
        df = self.analyze_sentiment(df)
        df_filtered = df[df["情感类别"] != "None"]
        
        emotion_counts = df_filtered['情感类别'].value_counts().to_dict()
        polarity_counts = df['情感极性'].value_counts().to_dict()
        
        emotion_names = {
            'Like': '喜欢', 'Depress': '低落', 'Anger': '愤怒', 
            'Dislike': '厌恶', 'Fear': '恐惧', 'Joy': '快乐', 'Surprise': '惊讶',
            'None': '无匹配'
        }
        
        return {
            "emotion_distribution": {emotion_names.get(k, k): int(v) for k, v in emotion_counts.items()},
            "polarity_distribution": {k: int(v) for k, v in polarity_counts.items()}
        }
