import pandas as pd
import numpy as np

class ActivityHeatmapAnalyzer:
    def __init__(self):
        pass
    
    def _ensure_datetime(self, df):
        if 'createTime' in df.columns:
            try:
                df['datetime'] = pd.to_datetime(df['createTime'], unit='ms')
            except:
                df['datetime'] = pd.to_datetime(df.index)
        else:
            df['datetime'] = pd.to_datetime(df.index)
        return df
    
    def get_activity_heatmap(self, df):
        df = self._ensure_datetime(df.copy())
        
        df['weekday'] = df['datetime'].dt.weekday
        df['hour'] = df['datetime'].dt.hour
        
        activity = df.groupby(['weekday', 'hour']).size().reset_index(name='count')
        
        heatmap_data = np.zeros((7, 24), dtype=int)
        
        for _, row in activity.iterrows():
            weekday = int(row['weekday'])
            hour = int(row['hour'])
            if 0 <= weekday < 7 and 0 <= hour < 24:
                heatmap_data[weekday][hour] = int(row['count'])
        
        weekday_names = ['周一', '周二', '周三', '周四', '周五', '周六', '周日']
        hour_labels = [str(h) for h in range(24)]
        
        formatted_data = []
        for weekday_idx in range(7):
            for hour_idx in range(24):
                formatted_data.append({
                    "weekday": weekday_idx,
                    "weekday_name": weekday_names[weekday_idx],
                    "hour": hour_idx,
                    "count": int(heatmap_data[weekday_idx][hour_idx])
                })
        
        max_count = int(heatmap_data.max())
        avg_count = float(heatmap_data.mean())
        
        peak_weekday_idx = int(heatmap_data.sum(axis=1).argmax())
        peak_hour_idx = int(heatmap_data.sum(axis=0).argmax())
        
        return {
            "heatmap_data": formatted_data,
            "weekday_names": weekday_names,
            "hour_labels": hour_labels,
            "max_count": max_count,
            "avg_count": round(avg_count, 2),
            "peak_period": {
                "weekday": weekday_names[peak_weekday_idx],
                "hour": peak_hour_idx,
                "hour_label": f"{peak_hour_idx}:00"
            },
            "summary": {
                "most_active_weekday": weekday_names[peak_weekday_idx],
                "most_active_hour": peak_hour_idx,
                "most_active_count": int(heatmap_data[peak_weekday_idx][peak_hour_idx])
            }
        }
    
    def get_detailed_activity_stats(self, df):
        df = self._ensure_datetime(df.copy())
        
        df['weekday'] = df['datetime'].dt.weekday
        df['hour'] = df['datetime'].dt.hour
        df['is_weekend'] = df['weekday'].isin([5, 6])
        
        weekday_names = ['周一', '周二', '周三', '周四', '周五', '周六', '周日']
        
        weekday_stats = df.groupby('weekday').size().reset_index(name='count')
        weekday_stats['weekday_name'] = weekday_stats['weekday'].map(lambda x: weekday_names[x])
        weekday_stats = weekday_stats.sort_values('weekday')
        
        hour_stats = df.groupby('hour').size().reset_index(name='count')
        hour_stats = hour_stats.sort_values('hour')
        
        weekend_stats = df.groupby('is_weekend').size().reset_index(name='count')
        weekend_stats['period'] = weekend_stats['is_weekend'].map({True: '周末', False: '工作日'})
        
        return {
            "weekday_distribution": weekday_stats.to_dict(orient='records'),
            "hour_distribution": hour_stats.to_dict(orient='records'),
            "weekend_vs_weekday": weekend_stats.to_dict(orient='records'),
            "total_messages": len(df)
        }
    
    def get_time_based_patterns(self, df):
        df = self._ensure_datetime(df.copy())
        
        df['weekday'] = df['datetime'].dt.weekday
        df['hour'] = df['datetime'].dt.hour
        
        df['time_period'] = pd.cut(
            df['hour'],
            bins=[-1, 6, 12, 18, 24],
            labels=['凌晨(0-6)', '上午(6-12)', '下午(12-18)', '晚上(18-24)']
        )
        
        period_stats = df.groupby('time_period').size().reset_index(name='count')
        period_stats = period_stats.sort_values('time_period')
        
        work_hours = df[(df['hour'] >= 9) & (df['hour'] <= 18) & (~df['weekday'].isin([5, 6]))]
        leisure_hours = df[(df['hour'] >= 18) | (df['weekday'].isin([5, 6]))]
        
        return {
            "time_periods": period_stats.to_dict(orient='records'),
            "work_vs_leisure": {
                "work_hours_count": len(work_hours),
                "leisure_hours_count": len(leisure_hours),
                "work_hours_percentage": round(len(work_hours) / len(df) * 100, 2) if len(df) > 0 else 0,
                "leisure_hours_percentage": round(len(leisure_hours) / len(df) * 100, 2) if len(df) > 0 else 0
            }
        }
