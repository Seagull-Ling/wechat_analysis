import pandas as pd

class MessageStatsAnalyzer:
    def __init__(self):
        pass
    
    def _ensure_datetime(self, df):
        if 'createTime' in df.columns:
            try:
                df['datetime'] = pd.to_datetime(df['createTime'], unit='ms')
            except:
                if 'newTime' in df.columns:
                    try:
                        df['datetime'] = pd.to_datetime(df['newTime'])
                    except:
                        df['datetime'] = pd.to_datetime(df.index)
                else:
                    df['datetime'] = pd.to_datetime(df.index)
        elif 'newTime' in df.columns:
            try:
                df['datetime'] = pd.to_datetime(df['newTime'])
            except:
                df['datetime'] = pd.to_datetime(df.index)
        else:
            df['datetime'] = pd.to_datetime(df.index)
        return df
    
    def get_overview(self, df):
        df = self._ensure_datetime(df.copy())
        
        total_messages = len(df)
        send_count = len(df[df['isSend'] == 1])
        receive_count = len(df[df['isSend'] == 0])
        
        date_range = df['datetime'].max() - df['datetime'].min()
        total_days = date_range.days + 1
        
        avg_per_day = total_messages / total_days if total_days > 0 else 0
        
        df['text_length'] = df['content'].str.len()
        avg_length = df['text_length'].mean()
        
        return {
            "total_messages": total_messages,
            "send_count": send_count,
            "receive_count": receive_count,
            "send_percentage": round(send_count / total_messages * 100, 2) if total_messages > 0 else 0,
            "receive_percentage": round(receive_count / total_messages * 100, 2) if total_messages > 0 else 0,
            "total_days": total_days,
            "avg_messages_per_day": round(avg_per_day, 2),
            "avg_message_length": round(avg_length, 2) if not pd.isna(avg_length) else 0,
            "date_range_start": df['datetime'].min().strftime('%Y-%m-%d') if not df.empty else "",
            "date_range_end": df['datetime'].max().strftime('%Y-%m-%d') if not df.empty else ""
        }
    
    def get_daily_stats(self, df):
        df = self._ensure_datetime(df.copy())
        
        df['date'] = df['datetime'].dt.date
        
        daily_counts = df.groupby('date').agg({
            'msgId': 'count',
            'isSend': lambda x: sum(x == 1)
        }).reset_index()
        
        daily_counts.columns = ['date', 'total', 'send_count']
        daily_counts['receive_count'] = daily_counts['total'] - daily_counts['send_count']
        daily_counts['date'] = daily_counts['date'].astype(str)
        
        daily_counts = daily_counts.sort_values('date')
        
        return {
            "data": daily_counts.to_dict(orient='records'),
            "max_daily": int(daily_counts['total'].max()) if not daily_counts.empty else 0,
            "avg_daily": round(daily_counts['total'].mean(), 2) if not daily_counts.empty else 0
        }
    
    def get_weekly_stats(self, df):
        df = self._ensure_datetime(df.copy())
        
        df['year_week'] = df['datetime'].dt.strftime('%Y-W%W')
        
        weekly_counts = df.groupby('year_week').agg({
            'msgId': 'count',
            'isSend': lambda x: sum(x == 1)
        }).reset_index()
        
        weekly_counts.columns = ['week', 'total', 'send_count']
        weekly_counts['receive_count'] = weekly_counts['total'] - weekly_counts['send_count']
        
        weekly_counts = weekly_counts.sort_values('week')
        
        return {
            "data": weekly_counts.to_dict(orient='records'),
            "max_weekly": int(weekly_counts['total'].max()) if not weekly_counts.empty else 0,
            "avg_weekly": round(weekly_counts['total'].mean(), 2) if not weekly_counts.empty else 0
        }
    
    def get_monthly_stats(self, df):
        df = self._ensure_datetime(df.copy())
        
        df['year_month'] = df['datetime'].dt.strftime('%Y-%m')
        
        monthly_counts = df.groupby('year_month').agg({
            'msgId': 'count',
            'isSend': lambda x: sum(x == 1)
        }).reset_index()
        
        monthly_counts.columns = ['month', 'total', 'send_count']
        monthly_counts['receive_count'] = monthly_counts['total'] - monthly_counts['send_count']
        
        monthly_counts = monthly_counts.sort_values('month')
        
        return {
            "data": monthly_counts.to_dict(orient='records'),
            "max_monthly": int(monthly_counts['total'].max()) if not monthly_counts.empty else 0,
            "avg_monthly": round(monthly_counts['total'].mean(), 2) if not monthly_counts.empty else 0
        }
