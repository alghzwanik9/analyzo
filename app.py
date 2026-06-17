#!/usr/bin/env python3
"""
واجهة تفاعلية لتحليل سوق الأسهم باستخدام Streamlit
توفر لوحة معلومات شاملة مع رسوم بيانية وتوصيات حاسمة
"""

import streamlit as st
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from datetime import datetime, timedelta
import sys
sys.path.append('/workspace')
from stock_analyzer import StockAnalyzer, analyze_multiple_stocks, get_top_recommendations

# إعدادات الصفحة
st.set_page_config(
    page_title="أداة تحليل الأسهم المتقدمة",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded"
)

# تنسيق CSS لدعم اللغة العربية
st.markdown("""
    <style>
    .main {
        direction: rtl;
        text-align: right;
    }
    .stMetric {
        background-color: #f0f2f6;
        padding: 15px;
        border-radius: 10px;
        border-right: 4px solid #1f77b4;
    }
    .buy-signal {
        background-color: #d4edda;
        padding: 10px;
        border-radius: 5px;
        border-right: 4px solid #28a745;
        margin: 5px 0;
    }
    .sell-signal {
        background-color: #f8d7da;
        padding: 10px;
        border-radius: 5px;
        border-right: 4px solid #dc3545;
        margin: 5px 0;
    }
    .hold-signal {
        background-color: #fff3cd;
        padding: 10px;
        border-radius: 5px;
        border-right: 4px solid #ffc107;
        margin: 5px 0;
    }
    h1, h2, h3 {
        text-align: right;
    }
    </style>
""", unsafe_allow_html=True)

# العنوان الرئيسي
st.title("📈 أداة تحليل الأسهم المتقدمة")
st.markdown("---")

# الشريط الجانبي للإدخال
with st.sidebar:
    st.header("⚙️ إعدادات التحليل")
    
    # إدخال رمز السهم
    default_symbols = "AAPL, GOOGL, MSFT, TSLA, NVDA, AMZN, META"
    symbols_input = st.text_area(
        "رموز الأسهم (مفصولة بفواصل)",
        value=default_symbols,
        height=100,
        help="أدخل رموز الأسهم التي تريد تحليلها، مفصولة بفواصل أو أسطر جديدة"
    )
    
    # الفترة الزمنية
    period = st.selectbox(
        "الفترة الزمنية",
        options=["1mo", "3mo", "6mo", "1y", "2y", "5y", "ytd", "max"],
        index=3,
        help="الفترة الزمنية للبيانات التاريخية"
    )
    
    # زر التحليل
    analyze_button = st.button("🚀 بدء التحليل", type="primary", use_container_width=True)
    
    st.markdown("---")
    st.info("""
    💡 **نصائح الاستخدام:**
    - استخدم رموز الأسهم المعروفة مثل AAPL, GOOGL, TSLA
    - يمكنك إضافة أسهم سعودية مثل: 1120.SR (الراجحي), 2222.SR (أرامكو)
    - الفترة الأطول تعطي رؤية أشمل للاتجاه
    """)

# دالة رسم الشموع اليابانية مع المؤشرات
def plot_candlestick_with_indicators(data, symbol):
    """رسم بياني تفاعلي مع الشموع اليابانية والمؤشرات"""
    
    fig = make_subplots(
        rows=3, cols=1,
        shared_xaxes=True,
        vertical_spacing=0.03,
        row_heights=[0.6, 0.2, 0.2],
        subplot_titles=(f"{symbol} - السعر", "RSI", "MACD")
    )
    
    # الشموع اليابانية
    fig.add_trace(
        go.Candlestick(
            x=data.index,
            open=data['Open'],
            high=data['High'],
            low=data['Low'],
            close=data['Close'],
            name='السعر',
            increasing_line_color='#2eb82e',
            decreasing_line_color='#dc3545'
        ),
        row=1, col=1
    )
    
    # إضافة المتوسطات المتحركة إذا كانت موجودة
    if 'SMA_20' in data.columns:
        fig.add_trace(
            go.Scatter(x=data.index, y=data['SMA_20'], line=dict(color='blue', width=1), name='SMA 20'),
            row=1, col=1
        )
    if 'SMA_50' in data.columns:
        fig.add_trace(
            go.Scatter(x=data.index, y=data['SMA_50'], line=dict(color='orange', width=1), name='SMA 50'),
            row=1, col=1
        )
    
    # RSI
    if 'RSI' in data.columns:
        fig.add_trace(
            go.Scatter(x=data.index, y=data['RSI'], line=dict(color='purple', width=2), name='RSI'),
            row=2, col=1
        )
        # خطوط التشبع
        fig.add_hline(y=70, line_dash="dash", line_color="red", opacity=0.5, row=2, col=1)
        fig.add_hline(y=30, line_dash="dash", line_color="green", opacity=0.5, row=2, col=1)
    
    # MACD
    if 'MACD' in data.columns and 'MACD_Signal' in data.columns:
        fig.add_trace(
            go.Scatter(x=data.index, y=data['MACD'], line=dict(color='blue', width=2), name='MACD'),
            row=3, col=1
        )
        fig.add_trace(
            go.Scatter(x=data.index, y=data['MACD_Signal'], line=dict(color='orange', width=2), name='Signal'),
            row=3, col=1
        )
        # Histogram
        colors = ['#2eb82e' if v > 0 else '#dc3545' for v in data['MACD_Histogram']]
        fig.add_trace(
            go.Bar(x=data.index, y=data['MACD_Histogram'], marker_color=colors, name='Histogram'),
            row=3, col=1
        )
    
    # تحديث التصميم
    fig.update_layout(
        height=800,
        showlegend=True,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        hovermode='x unified',
        template='plotly_white',
        xaxis_rangeslider_visible=False
    )
    
    fig.update_xaxes(title_text="التاريخ", row=3, col=1)
    fig.update_yaxes(title_text="السعر", row=1, col=1)
    fig.update_yaxes(title_text="RSI", row=2, col=1)
    fig.update_yaxes(title_text="MACD", row=3, col=1)
    
    return fig


# المنطقة الرئيسية
if analyze_button:
    # معالجة رموز الأسهم
    symbols = [s.strip().upper() for s in symbols_input.replace('\n', ',').split(',') if s.strip()]
    
    if not symbols:
        st.error("❌ يرجى إدخال رمز سهم واحد على الأقل")
    else:
        st.success(f"✅ جاري تحليل {len(symbols)} أسهم...")
        
        # إنشاء حاويات للنتائج
        results_container = st.container()
        
        all_results = []
        
        # تحليل كل سهم
        for i, symbol in enumerate(symbols):
            with st.expander(f"📊 {symbol} - انقر لعرض التفاصيل", expanded=(i == 0)):
                try:
                    # إنشاء المحلل
                    analyzer = StockAnalyzer(symbol)
                    
                    # جلب البيانات
                    with st.spinner(f"جاري جلب بيانات {symbol}..."):
                        data = analyzer.fetch_data(period=period)
                    
                    if data is not None and not data.empty:
                        # حساب جميع المؤشرات
                        analyzer.calculate_moving_averages()
                        analyzer.calculate_rsi()
                        analyzer.calculate_macd()
                        analyzer.calculate_bollinger_bands()
                        analyzer.calculate_stochastic()
                        analyzer.calculate_atr()
                        
                        # توليد التوصيات
                        recommendations = analyzer.generate_recommendations()
                        all_results.append(recommendations)
                        
                        # عرض المقاييس الرئيسية في أعمدة
                        col1, col2, col3, col4, col5 = st.columns(5)
                        
                        with col1:
                            st.metric(
                                label="💰 السعر الحالي",
                                value=f"${recommendations['current_price']:.2f}",
                                delta=f"{recommendations['key_indicators'].get('price_change_1d', 0):.2f}" if 'price_change_1d' in recommendations else None
                            )
                        
                        with col2:
                            rec_emoji = "🟢" if recommendations['action'] in ['BUY', 'BUY_STRONG'] else "🔴" if recommendations['action'] in ['SELL', 'SELL_STRONG'] else "🟡"
                            st.metric(
                                label="📊 التوصية",
                                value=f"{rec_emoji} {recommendations['recommendation']}",
                                delta=f"Score: {recommendations['score']}"
                            )
                        
                        with col3:
                            st.metric(
                                label="📉 الاتجاه",
                                value=recommendations['trend'],
                                delta=None
                            )
                        
                        with col4:
                            rsi_val = recommendations['key_indicators'].get('RSI', 'N/A')
                            st.metric(
                                label="📐 RSI",
                                value=rsi_val if rsi_val != 'N/A' else '--',
                                delta=None
                            )
                        
                        with col5:
                            st.metric(
                                label="🔔 إشارات شراء/بيع",
                                value=f"{recommendations['buy_signals_count']}/{recommendations['sell_signals_count']}",
                                delta=None
                            )
                        
                        # الرسم البياني التفاعلي
                        st.subheader("📈 الرسم البياني التفاعلي")
                        fig = plot_candlestick_with_indicators(analyzer.data, symbol)
                        st.plotly_chart(fig, use_container_width=True)
                        
                        # تفاصيل الإشارات
                        st.subheader("🔔 الإشارات التفصيلية")
                        if recommendations['signals']:
                            for signal in recommendations['signals']:
                                emoji = "🟢" if signal['type'] == 'شراء' else "🔴"
                                strength_emoji = "💪" if signal['strength'] == 'قوي' else "⚡"
                                
                                signal_class = "buy-signal" if signal['type'] == 'شراء' else "sell-signal"
                                
                                st.markdown(f"""
                                    <div class="{signal_class}">
                                        <strong>{emoji} {signal['type']} - {signal['indicator']} {strength_emoji}</strong><br>
                                        السبب: {signal['reason']}
                                    </div>
                                """, unsafe_allow_html=True)
                        else:
                            st.info("لا توجد إشارات واضحة في الوقت الحالي")
                        
                        # جدول البيانات الأخيرة
                        st.subheader("📋 آخر البيانات")
                        latest_data = analyzer.data.tail(5).copy()
                        display_cols = ['Open', 'High', 'Low', 'Close', 'Volume']
                        available_cols = [c for c in display_cols if c in latest_data.columns]
                        st.dataframe(latest_data[available_cols].round(2))
                        
                    else:
                        st.error(f"❌ لم يتم العثور على بيانات للسهم: {symbol}")
                
                except Exception as e:
                    st.error(f"❌ خطأ في تحليل {symbol}: {str(e)}")
        
        # قسم التوصيات الأعلى
        if len(all_results) > 1:
            st.markdown("---")
            st.subheader("🏆 أفضل التوصيات")
            
            top_picks = get_top_recommendations(all_results, top_n=min(5, len(all_results)))
            
            # إنشاء جدول للتوصيات الأعلى
            picks_df = pd.DataFrame([
                {
                    'السهم': pick['symbol'],
                    'التوصية': pick['recommendation'],
                    'النتيجة': pick['score'],
                    'السعر الحالي': f"${pick['current_price']:.2f}",
                    'الاتجاه': pick['trend'],
                    'إشارات شراء': pick['buy_signals_count'],
                    'إشارات بيع': pick['sell_signals_count']
                }
                for pick in top_picks
            ])
            
            st.dataframe(
                picks_df,
                use_container_width=True,
                hide_index=True
            )
            
            # رسم بياني مقارنة
            st.subheader("📊 مقارنة النتائج")
            comparison_fig = go.Figure()
            
            comparison_fig.add_trace(go.Bar(
                x=[p['symbol'] for p in top_picks],
                y=[p['score'] for p in top_picks],
                marker_color=['green' if s >= 2 else 'red' if s <= -2 else 'orange' for s in [p['score'] for p in top_picks]],
                name='Score'
            ))
            
            comparison_fig.update_layout(
                title="مقارنة نتائج التحليل",
                xaxis_title="السهم",
                yaxis_title="النتيجة (Score)",
                showlegend=False,
                height=400
            )
            
            st.plotly_chart(comparison_fig, use_container_width=True)

else:
    # شاشة الترحيب
    st.markdown("""
    ## 🎯 مرحباً بك في أداة تحليل الأسهم المتقدمة
    
    هذه الأداة توفر لك:
    
    ### ✨ المميزات الرئيسية:
    - **تحليل فني شامل**: حساب جميع المؤشرات الفنية المهمة (RSI, MACD, Bollinger Bands, Moving Averages)
    - **توصيات ذكية**: خوارزميات متقدمة لتوليد توصيات شراء/بيع/احتفاظ
    - **رسوم بيانية تفاعلية**: عرض بصري واضح للأسعار والمؤشرات
    - **مقارنة متعددة**: تحليل عدة أسهم في نفس الوقت ومقارنتها
    - **تحديث مستمر**: بيانات مباشرة من الأسواق العالمية
    
    ### 🚀 كيفية الاستخدام:
    1. أدخل رموز الأسهم في القائمة الجانبية (مثال: AAPL, GOOGL, TSLA)
    2. اختر الفترة الزمنية المناسبة
    3. اضغط على "بدء التحليل"
    4. استعرض التوصيات والرسوم البيانية
    
    ### 📊 المؤشرات المستخدمة:
    | المؤشر | الوصف |
    |--------|-------|
    | RSI | مؤشر القوة النسبية - يحدد التشبع الشرائي والبيعي |
    | MACD | تقارب وتباعد المتوسطات - إشارات الزخم والاتجاه |
    | Bollinger Bands | نطاقات بولينجر - الدعم والمقاومة الديناميكية |
    | Moving Averages | المتوسطات المتحركة - تحديد الاتجاه العام |
    | Stochastic | مؤشر ستوكاستيك - توقيت الدخول والخروج |
    | ATR | متوسط المدى الحقيقي - قياس التقلب |
    
    ---
    
    ⚠️ **تنبيه مهم**: هذه الأداة للأغراض التعليمية والتحليلية فقط. لا تشكل التوصيات نصيحة استثمارية. 
    يجب دائمًا إجراء البحث الخاص بك واستشارة مستشار مالي متخصص قبل اتخاذ أي قرارات استثمارية.
    """)
    
    # عرض أمثلة على الأسهم
    st.markdown("### 💡 أمثلة على رموز الأسهم:")
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.markdown("**الأسهم الأمريكية:**")
        st.code("AAPL - Apple\nGOOGL - Google\nTSLA - Tesla\nNVDA - NVIDIA\nMSFT - Microsoft", language="text")
    
    with col2:
        st.markdown("**الأسهم السعودية:**")
        st.code("1120.SR - الراجحي\n2222.SR - أرامكو\n1180.SR - الأهلي\n2010.SR - سابك\n1150.SR - الإنماء", language="text")
    
    with col3:
        st.markdown("**مؤشرات السوق:**")
        st.code("^GSPC - S&P 500\n^DJI - Dow Jones\n^IXIC - NASDAQ\n^TASI - تداول السعودي", language="text")

# تذييل الصفحة
st.markdown("---")
st.markdown("""
<div style="text-align: center; color: gray;">
    <p>تم التطوير بواسطة أداة تحليل الأسهم المتقدمة 🚀 | آخر تحديث: 2024</p>
    <p>⚠️ للأغراض التعليمية فقط - ليس نصيحة استثمارية</p>
</div>
""", unsafe_allow_html=True)
