__all__ = [
    'WordCloudAnalyzer',
    'SentimentSnowNLPAnalyzer',
    'SentimentDictAnalyzer',
    'StatisticsAnalyzer',
    'MessageStatsAnalyzer',
    'KeywordAnalyzer',
    'ActivityHeatmapAnalyzer'
]

def __getattr__(name):
    if name == 'WordCloudAnalyzer':
        from .wordcloud_analyzer import WordCloudAnalyzer
        return WordCloudAnalyzer
    elif name == 'SentimentSnowNLPAnalyzer':
        from .sentiment_snownlp_analyzer import SentimentSnowNLPAnalyzer
        return SentimentSnowNLPAnalyzer
    elif name == 'SentimentDictAnalyzer':
        from .sentiment_dict_analyzer import SentimentDictAnalyzer
        return SentimentDictAnalyzer
    elif name == 'StatisticsAnalyzer':
        from .statistics_analyzer import StatisticsAnalyzer
        return StatisticsAnalyzer
    elif name == 'MessageStatsAnalyzer':
        from .message_stats_analyzer import MessageStatsAnalyzer
        return MessageStatsAnalyzer
    elif name == 'KeywordAnalyzer':
        from .keyword_analyzer import KeywordAnalyzer
        return KeywordAnalyzer
    elif name == 'ActivityHeatmapAnalyzer':
        from .activity_heatmap_analyzer import ActivityHeatmapAnalyzer
        return ActivityHeatmapAnalyzer
    raise AttributeError(f"module {__name__} has no attribute {name}")
