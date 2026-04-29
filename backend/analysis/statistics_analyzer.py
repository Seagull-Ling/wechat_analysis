import pandas as pd

class StatisticsAnalyzer:
    def __init__(self):
        pass
    
    def get_text_length_stats(self, df, time_col='newTime'):
        if time_col not in df.columns:
            if 'createTime' in df.columns:
                df['newTime'] = pd.to_datetime(df['createTime'], unit='ms').dt.to_period('M').astype(str)
                time_col = 'newTime'
            else:
                return None
        
        send_df = df[df['isSend'] == 1].copy()
        receive_df = df[df['isSend'] == 0].copy()
        
        send_df['text_length'] = send_df['content'].str.len()
        receive_df['text_length'] = receive_df['content'].str.len()
        
        send_mean = send_df.groupby(time_col).agg({'text_length': 'mean'}).reset_index()
        receive_mean = receive_df.groupby(time_col).agg({'text_length': 'mean'}).reset_index()
        
        send_mean['is_send'] = 'send'
        receive_mean['is_send'] = 'receive'
        
        combined = pd.concat([send_mean, receive_mean], ignore_index=True)
        combined = combined.rename(columns={time_col: '时间', 'text_length': '消息长度均值'})
        combined['消息长度均值'] = combined['消息长度均值'].round(2)
        
        return {
            "data": combined.to_dict(orient='records'),
            "time_periods": sorted(list(df[time_col].unique())),
            "overall_avg_length": {
                "send": round(send_df['text_length'].mean(), 2) if len(send_df) > 0 else 0,
                "receive": round(receive_df['text_length'].mean(), 2) if len(receive_df) > 0 else 0
            }
        }
    
    def get_basic_stats(self, df):
        total_messages = len(df)
        send_count = len(df[df['isSend'] == 1])
        receive_count = len(df[df['isSend'] == 0])
        
        df['text_length'] = df['content'].str.len()
        avg_length = df['text_length'].mean()
        
        if 'newTime' in df.columns:
            unique_dates = df['newTime'].nunique()
        else:
            unique_dates = 0
        
        return {
            "total_messages": total_messages,
            "send_count": send_count,
            "receive_count": receive_count,
            "send_percentage": round(send_count / total_messages * 100, 2) if total_messages > 0 else 0,
            "receive_percentage": round(receive_count / total_messages * 100, 2) if total_messages > 0 else 0,
            "avg_message_length": round(avg_length, 2) if not pd.isna(avg_length) else 0,
            "unique_time_periods": unique_dates
        }
