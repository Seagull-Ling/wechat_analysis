import os
import sys
import tempfile
import pandas as pd
from fastapi import FastAPI, UploadFile, File, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from pydantic import BaseModel
from typing import Optional, List, Dict, Any
import io
import json

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from backend.analysis import (
    WordCloudAnalyzer,
    SentimentSnowNLPAnalyzer,
    SentimentDictAnalyzer,
    StatisticsAnalyzer,
    MessageStatsAnalyzer,
    KeywordAnalyzer,
    ActivityHeatmapAnalyzer
)

app = FastAPI(
    title="微信聊天记录分析系统",
    description="基于FastAPI的微信聊天记录文本分析系统",
    version="2.0.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

STATIC_DIR = os.path.join(os.path.dirname(__file__), "static")
os.makedirs(STATIC_DIR, exist_ok=True)

UPLOAD_DIR = tempfile.mkdtemp(prefix="wechat_analysis_")

current_data = None
current_filename = None

wordcloud_analyzer = WordCloudAnalyzer()
sentiment_snownlp_analyzer = SentimentSnowNLPAnalyzer()
sentiment_dict_analyzer = SentimentDictAnalyzer()
statistics_analyzer = StatisticsAnalyzer()
message_stats_analyzer = MessageStatsAnalyzer()
keyword_analyzer = KeywordAnalyzer()
activity_heatmap_analyzer = ActivityHeatmapAnalyzer()


class AnalysisResponse(BaseModel):
    success: bool
    data: Optional[Any] = None
    message: str = ""


@app.get("/")
async def read_index():
    index_path = os.path.join(STATIC_DIR, "index.html")
    if os.path.exists(index_path):
        return FileResponse(index_path)
    return {"message": "微信聊天记录分析系统 API 服务"}


@app.post("/api/upload", response_model=AnalysisResponse)
async def upload_file(file: UploadFile = File(...)):
    global current_data, current_filename
    
    try:
        if not file.filename.endswith('.csv'):
            raise HTTPException(status_code=400, detail="请上传CSV文件")
        
        content = await file.read()
        df = pd.read_csv(io.BytesIO(content), encoding='utf-8')
        
        required_columns = ['msgId', 'content', 'isSend']
        for col in required_columns:
            if col not in df.columns:
                raise HTTPException(status_code=400, detail=f"缺少必要的列: {col}")
        
        current_data = df
        current_filename = file.filename
        
        basic_stats = statistics_analyzer.get_basic_stats(df)
        
        return AnalysisResponse(
            success=True,
            data={
                "filename": file.filename,
                "row_count": len(df),
                "columns": list(df.columns),
                "basic_stats": basic_stats
            },
            message="文件上传成功"
        )
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/data/loaded", response_model=AnalysisResponse)
async def check_data_loaded():
    if current_data is None:
        return AnalysisResponse(success=False, message="未加载数据")
    
    basic_stats = statistics_analyzer.get_basic_stats(current_data)
    
    return AnalysisResponse(
        success=True,
        data={
            "filename": current_filename,
            "row_count": len(current_data),
            "columns": list(current_data.columns),
            "basic_stats": basic_stats
        },
        message="数据已加载"
    )


@app.get("/api/wordcloud", response_model=AnalysisResponse)
async def get_wordcloud(is_send: Optional[int] = Query(None, description="0:对方发送, 1:自己发送, None:全部")):
    if current_data is None:
        raise HTTPException(status_code=400, detail="请先上传数据文件")
    
    try:
        wordcloud_base64 = wordcloud_analyzer.generate_wordcloud_base64(current_data, is_send=is_send)
        word_freq = wordcloud_analyzer.get_word_frequency(current_data, is_send=is_send, top_n=30)
        
        if is_send == 0:
            label = "对方发送"
        elif is_send == 1:
            label = "自己发送"
        else:
            label = "全部消息"
        
        return AnalysisResponse(
            success=True,
            data={
                "label": label,
                "is_send": is_send,
                "wordcloud_base64": wordcloud_base64,
                "word_frequency": word_freq
            },
            message="词云生成成功"
        )
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/sentiment/snownlp", response_model=AnalysisResponse)
async def get_sentiment_snownlp():
    if current_data is None:
        raise HTTPException(status_code=400, detail="请先上传数据文件")
    
    try:
        df_with_scores = sentiment_snownlp_analyzer.calculate_sentiment_scores(current_data)
        trend = sentiment_snownlp_analyzer.get_sentiment_trend(df_with_scores)
        distribution = sentiment_snownlp_analyzer.get_sentiment_distribution(df_with_scores)
        
        return AnalysisResponse(
            success=True,
            data={
                "trend": trend,
                "distribution": distribution
            },
            message="情感分析完成"
        )
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/sentiment/dict", response_model=AnalysisResponse)
async def get_sentiment_dict():
    if current_data is None:
        raise HTTPException(status_code=400, detail="请先上传数据文件")
    
    try:
        heatmap_data = sentiment_dict_analyzer.get_emotion_heatmap_data(current_data)
        
        return AnalysisResponse(
            success=True,
            data=heatmap_data,
            message="情绪分类分析完成"
        )
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/statistics", response_model=AnalysisResponse)
async def get_statistics():
    if current_data is None:
        raise HTTPException(status_code=400, detail="请先上传数据文件")
    
    try:
        text_length_stats = statistics_analyzer.get_text_length_stats(current_data)
        basic_stats = statistics_analyzer.get_basic_stats(current_data)
        
        return AnalysisResponse(
            success=True,
            data={
                "basic_stats": basic_stats,
                "text_length_stats": text_length_stats
            },
            message="统计分析完成"
        )
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/message-stats/overview", response_model=AnalysisResponse)
async def get_message_overview():
    if current_data is None:
        raise HTTPException(status_code=400, detail="请先上传数据文件")
    
    try:
        overview = message_stats_analyzer.get_overview(current_data)
        
        return AnalysisResponse(
            success=True,
            data=overview,
            message="消息概览统计完成"
        )
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/message-stats/daily", response_model=AnalysisResponse)
async def get_daily_stats():
    if current_data is None:
        raise HTTPException(status_code=400, detail="请先上传数据文件")
    
    try:
        daily_stats = message_stats_analyzer.get_daily_stats(current_data)
        
        return AnalysisResponse(
            success=True,
            data=daily_stats,
            message="按天统计完成"
        )
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/message-stats/weekly", response_model=AnalysisResponse)
async def get_weekly_stats():
    if current_data is None:
        raise HTTPException(status_code=400, detail="请先上传数据文件")
    
    try:
        weekly_stats = message_stats_analyzer.get_weekly_stats(current_data)
        
        return AnalysisResponse(
            success=True,
            data=weekly_stats,
            message="按周统计完成"
        )
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/message-stats/monthly", response_model=AnalysisResponse)
async def get_monthly_stats():
    if current_data is None:
        raise HTTPException(status_code=400, detail="请先上传数据文件")
    
    try:
        monthly_stats = message_stats_analyzer.get_monthly_stats(current_data)
        
        return AnalysisResponse(
            success=True,
            data=monthly_stats,
            message="按月统计完成"
        )
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/keyword/search", response_model=AnalysisResponse)
async def search_keyword(keyword: str = Query(..., description="搜索关键词"), context_window: int = Query(2, description="上下文消息数")):
    if current_data is None:
        raise HTTPException(status_code=400, detail="请先上传数据文件")
    
    if not keyword or keyword.strip() == "":
        raise HTTPException(status_code=400, detail="请输入搜索关键词")
    
    try:
        results = keyword_analyzer.search_keyword(current_data, keyword, context_window)
        
        return AnalysisResponse(
            success=True,
            data=results,
            message=f"找到 {results['total_matches']} 条匹配消息"
        )
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/keyword/frequency", response_model=AnalysisResponse)
async def get_keyword_frequency(keyword: str = Query(..., description="关键词")):
    if current_data is None:
        raise HTTPException(status_code=400, detail="请先上传数据文件")
    
    try:
        frequency = keyword_analyzer.get_keyword_frequency(current_data, keyword)
        
        return AnalysisResponse(
            success=True,
            data=frequency,
            message="关键词频率统计完成"
        )
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/keyword/time-distribution", response_model=AnalysisResponse)
async def get_keyword_time_distribution(keyword: str = Query(..., description="关键词")):
    if current_data is None:
        raise HTTPException(status_code=400, detail="请先上传数据文件")
    
    try:
        time_dist = keyword_analyzer.get_keyword_time_distribution(current_data, keyword)
        
        return AnalysisResponse(
            success=True,
            data=time_dist,
            message="关键词时间分布分析完成"
        )
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/keyword/hot-words", response_model=AnalysisResponse)
async def get_hot_words(top_n: int = Query(50, description="返回前N个热词")):
    if current_data is None:
        raise HTTPException(status_code=400, detail="请先上传数据文件")
    
    try:
        hot_words = keyword_analyzer.get_hot_words(current_data, top_n)
        
        return AnalysisResponse(
            success=True,
            data=hot_words,
            message="热词统计完成"
        )
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/activity/heatmap", response_model=AnalysisResponse)
async def get_activity_heatmap():
    if current_data is None:
        raise HTTPException(status_code=400, detail="请先上传数据文件")
    
    try:
        heatmap = activity_heatmap_analyzer.get_activity_heatmap(current_data)
        detailed_stats = activity_heatmap_analyzer.get_detailed_activity_stats(current_data)
        patterns = activity_heatmap_analyzer.get_time_based_patterns(current_data)
        
        return AnalysisResponse(
            success=True,
            data={
                "heatmap": heatmap,
                "detailed_stats": detailed_stats,
                "patterns": patterns
            },
            message="活跃度热力图分析完成"
        )
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
