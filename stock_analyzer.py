#!/usr/bin/env python3
"""
أداة تحليل سوق الأسهم المتقدمة
تحليل فني شامل مع مؤشرات متعددة وتوصيات استثمارية
"""

import yfinance as yf
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings('ignore')


class StockAnalyzer:
    """فئة رئيسية لتحليل الأسهم"""
    
    def __init__(self, symbol):
        """
        تهيئة المحلل
        
        Args:
            symbol: رمز السهم (مثال: AAPL, GOOGL, TSLA)
        """
        self.symbol = symbol.upper()
        self.data = None
        self.recommendations = []
        
    def fetch_data(self, period='1y', interval='1d'):
        """
        جلب بيانات السهم من Yahoo Finance
        
        Args:
            period: الفترة الزمنية (1d, 5d, 1mo, 3mo, 6mo, 1y, 2y, 5y, 10y, ytd, max)
            interval: الفاصل الزمني (1m, 2m, 5m, 15m, 30m, 60m, 90m, 1h, 1d, 5d, 1wk, 1mo, 3mo)
            
        Returns:
            DataFrame: بيانات السهم
        """
        try:
            ticker = yf.Ticker(self.symbol)
            self.data = ticker.history(period=period, interval=interval)
            
            # Clean data - remove rows with NaN in critical columns
            if not self.data.empty:
                # Drop rows where Close price is NaN
                self.data = self.data.dropna(subset=['Close'])
                
                # If we still have data, fill other NaN values appropriately
                if not self.data.empty:
                    self.data['Open'] = self.data['Open'].fillna(method='ffill').fillna(method='bfill')
                    self.data['High'] = self.data['High'].fillna(method='ffill').fillna(method='bfill')
                    self.data['Low'] = self.data['Low'].fillna(method='ffill').fillna(method='bfill')
                    self.data['Volume'] = self.data['Volume'].fillna(0)
            
            if self.data.empty:
                print(f"⚠️  لم يتم العثور على بيانات للسهم: {self.symbol}")
                return None
                
            print(f"✅ تم جلب بيانات {self.symbol} بنجاح")
            print(f"📊 عدد السجلات: {len(self.data)}")
            print(f"📅 من {self.data.index[0].date()} إلى {self.data.index[-1].date()}")
            
            return self.data
            
        except Exception as e:
            print(f"❌ خطأ في جلب البيانات: {str(e)}")
            return None
    
    def calculate_moving_averages(self):
        """
        حساب المتوسطات المتحركة
        
        Returns:
            dict: قيم المتوسطات المتحركة
        """
        if self.data is None or self.data.empty:
            return {}
        
        mas = {
            'SMA_20': self.data['Close'].rolling(window=20).mean(),
            'SMA_50': self.data['Close'].rolling(window=50).mean(),
            'SMA_200': self.data['Close'].rolling(window=200).mean(),
            'EMA_12': self.data['Close'].ewm(span=12, adjust=False).mean(),
            'EMA_26': self.data['Close'].ewm(span=26, adjust=False).mean()
        }
        
        for key, value in mas.items():
            self.data[key] = value
            
        return mas
    
    def calculate_rsi(self, period=14):
        """
        حساب مؤشر القوة النسبية (RSI)
        
        Args:
            period: فترة الحساب (الافتراضي 14)
            
        Returns:
            Series: قيم RSI
        """
        if self.data is None or self.data.empty:
            return None
        
        delta = self.data['Close'].diff()
        gain = (delta.where(delta > 0, 0)).rolling(window=period).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(window=period).mean()
        
        rs = gain / loss
        rsi = 100 - (100 / (1 + rs))
        
        self.data['RSI'] = rsi
        return rsi
    
    def calculate_macd(self):
        """
        حساب مؤشر MACD
        
        Returns:
            tuple: (MACD, Signal Line, Histogram)
        """
        if self.data is None or self.data.empty:
            return None, None, None
        
        ema12 = self.data['Close'].ewm(span=12, adjust=False).mean()
        ema26 = self.data['Close'].ewm(span=26, adjust=False).mean()
        
        macd = ema12 - ema26
        signal = macd.ewm(span=9, adjust=False).mean()
        histogram = macd - signal
        
        self.data['MACD'] = macd
        self.data['MACD_Signal'] = signal
        self.data['MACD_Histogram'] = histogram
        
        return macd, signal, histogram
    
    def calculate_bollinger_bands(self, period=20, std_dev=2):
        """
        حساب نطاقات بولينجر
        
        Args:
            period: فترة المتوسط المتحرك
            std_dev: عدد الانحرافات المعيارية
            
        Returns:
            tuple: (Upper Band, Middle Band, Lower Band)
        """
        if self.data is None or self.data.empty:
            return None, None, None
        
        middle = self.data['Close'].rolling(window=period).mean()
        std = self.data['Close'].rolling(window=period).std()
        
        upper = middle + (std * std_dev)
        lower = middle - (std * std_dev)
        
        self.data['BB_Upper'] = upper
        self.data['BB_Middle'] = middle
        self.data['BB_Lower'] = lower
        
        return upper, middle, lower
    
    def calculate_stochastic(self, k_period=14, d_period=3):
        """
        حساب مؤشر ستوكاستيك
        
        Args:
            k_period: فترة %K
            d_period: فترة %D
            
        Returns:
            tuple: (%K, %D)
        """
        if self.data is None or self.data.empty:
            return None, None
        
        low_min = self.data['Low'].rolling(window=k_period).min()
        high_max = self.data['High'].rolling(window=k_period).max()
        
        k = 100 * (self.data['Close'] - low_min) / (high_max - low_min)
        d = k.rolling(window=d_period).mean()
        
        self.data['Stoch_K'] = k
        self.data['Stoch_D'] = d
        
        return k, d
    
    def calculate_atr(self, period=14):
        """
        حساب متوسط المدى الحقيقي (ATR) لقياس التقلب
        
        Args:
            period: فترة الحساب
            
        Returns:
            Series: قيم ATR
        """
        if self.data is None or self.data.empty:
            return None
        
        high = self.data['High']
        low = self.data['Low']
        close = self.data['Close']
        
        tr1 = high - low
        tr2 = abs(high - close.shift())
        tr3 = abs(low - close.shift())
        
        tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
        atr = tr.rolling(window=period).mean()
        
        self.data['ATR'] = atr
        return atr
    
    def analyze_trend(self):
        """
        تحليل الاتجاه العام للسهم
        
        Returns:
            dict: معلومات الاتجاه
        """
        if self.data is None or self.data.empty:
            return {}
        
        latest = self.data.iloc[-1]
        
        # Get previous close safely
        if len(self.data) > 1:
            prev_close = self.data.iloc[-2]['Close']
        else:
            prev_close = latest['Close']
        
        current_close = latest['Close']
        
        # Handle NaN values
        if pd.isna(current_close):
            current_close = 0
        if pd.isna(prev_close):
            prev_close = current_close
        
        trend_info = {
            'current_price': float(current_close),
            'price_change_1d': float(current_close - prev_close),
            'price_change_pct_1d': float((current_close - prev_close) / prev_close * 100) if prev_close != 0 else 0,
        }
        
        # تحليل الاتجاه بناءً على المتوسطات المتحركة
        if 'SMA_20' in self.data and 'SMA_50' in self.data and 'SMA_200' in self.data:
            sma20 = latest.get('SMA_20', 0)
            sma50 = latest.get('SMA_50', 0)
            sma200 = latest.get('SMA_200', 0)
            price = latest['Close']
            
            # Handle NaN values for SMAs
            if pd.isna(sma20):
                sma20 = 0
            if pd.isna(sma50):
                sma50 = 0
            if pd.isna(sma200):
                sma200 = 0
            if pd.isna(price):
                price = 0
            
            if price > sma20 > sma50 > sma200:
                trend_info['trend'] = 'صعودي قوي'
                trend_info['trend_score'] = 5
            elif price > sma20 > sma50:
                trend_info['trend'] = 'صعودي'
                trend_info['trend_score'] = 4
            elif price > sma20:
                trend_info['trend'] = 'صعودي ضعيف'
                trend_info['trend_score'] = 3
            elif price < sma20 < sma50 < sma200:
                trend_info['trend'] = 'هبوطي قوي'
                trend_info['trend_score'] = 1
            elif price < sma20 < sma50:
                trend_info['trend'] = 'هبوطي'
                trend_info['trend_score'] = 2
            else:
                trend_info['trend'] = 'جانبي/مختلط'
                trend_info['trend_score'] = 3
        else:
            trend_info['trend'] = 'غير محدد'
            trend_info['trend_score'] = 3
        
        return trend_info
    
    def generate_signals(self):
        """
        توليد إشارات الشراء والبيع بناءً على المؤشرات
        
        Returns:
            list: قائمة الإشارات
        """
        if self.data is None or self.data.empty:
            return []
        
        signals = []
        latest = self.data.iloc[-1]
        prev = self.data.iloc[-2] if len(self.data) > 1 else latest
        
        # إشارة RSI
        if 'RSI' in self.data:
            rsi = latest['RSI']
            if pd.notna(rsi):
                if rsi < 30:
                    signals.append({'type': 'شراء', 'indicator': 'RSI', 'reason': f'RSI مشبع بيعياً ({rsi:.2f})', 'strength': 'قوي'})
                elif rsi > 70:
                    signals.append({'type': 'بيع', 'indicator': 'RSI', 'reason': f'RSI مشبع شرائياً ({rsi:.2f})', 'strength': 'قوي'})
                elif rsi < 40:
                    signals.append({'type': 'شراء', 'indicator': 'RSI', 'reason': f'RSI منخفض ({rsi:.2f})', 'strength': 'متوسط'})
                elif rsi > 60:
                    signals.append({'type': 'بيع', 'indicator': 'RSI', 'reason': f'RSI مرتفع ({rsi:.2f})', 'strength': 'متوسط'})
        
        # إشارة MACD
        if 'MACD' in self.data and 'MACD_Signal' in self.data:
            macd = latest['MACD']
            signal_line = latest['MACD_Signal']
            prev_macd = prev['MACD'] if pd.notna(prev['MACD']) else macd
            prev_signal = prev['MACD_Signal'] if pd.notna(prev['MACD_Signal']) else signal_line
            
            if pd.notna(macd) and pd.notna(signal_line):
                if prev_macd <= prev_signal and macd > signal_line:
                    signals.append({'type': 'شراء', 'indicator': 'MACD', 'reason': 'تقاطع MACD إيجابي', 'strength': 'قوي'})
                elif prev_macd >= prev_signal and macd < signal_line:
                    signals.append({'type': 'بيع', 'indicator': 'MACD', 'reason': 'تقاطع MACD سلبي', 'strength': 'قوي'})
        
        # إشارة Bollinger Bands
        if 'BB_Lower' in self.data and 'BB_Upper' in self.data:
            price = latest['Close']
            lower = latest['BB_Lower']
            upper = latest['BB_Upper']
            
            if pd.notna(lower) and pd.notna(upper):
                if price < lower:
                    signals.append({'type': 'شراء', 'indicator': 'Bollinger', 'reason': 'السعر تحت النطاق السفلي', 'strength': 'متوسط'})
                elif price > upper:
                    signals.append({'type': 'بيع', 'indicator': 'Bollinger', 'reason': 'السعر فوق النطاق العلوي', 'strength': 'متوسط'})
        
        # إشارة Stochastic
        if 'Stoch_K' in self.data and 'Stoch_D' in self.data:
            k = latest['Stoch_K']
            d = latest['Stoch_D']
            prev_k = prev['Stoch_K'] if pd.notna(prev['Stoch_K']) else k
            prev_d = prev['Stoch_D'] if pd.notna(prev['Stoch_D']) else d
            
            if pd.notna(k) and pd.notna(d):
                if k < 20 and prev_k <= prev_d and k > d:
                    signals.append({'type': 'شراء', 'indicator': 'Stochastic', 'reason': 'ستوكاستيك مشبع بيعياً مع تقاطع إيجابي', 'strength': 'قوي'})
                elif k > 80 and prev_k >= prev_d and k < d:
                    signals.append({'type': 'بيع', 'indicator': 'Stochastic', 'reason': 'ستوكاستيك مشبع شرائياً مع تقاطع سلبي', 'strength': 'قوي'})
        
        # إشارة المتوسطات المتحركة
        if 'SMA_20' in self.data and 'SMA_50' in self.data:
            sma20 = latest['SMA_20']
            sma50 = latest['SMA_50']
            prev_sma20 = prev['SMA_20'] if pd.notna(prev['SMA_20']) else sma20
            prev_sma50 = prev['SMA_50'] if pd.notna(prev['SMA_50']) else sma50
            
            if pd.notna(sma20) and pd.notna(sma50):
                if prev_sma20 <= prev_sma50 and sma20 > sma50:
                    signals.append({'type': 'شراء', 'indicator': 'MA Cross', 'reason': 'تقاطع ذهبي (SMA20 فوق SMA50)', 'strength': 'قوي'})
                elif prev_sma20 >= prev_sma50 and sma20 < sma50:
                    signals.append({'type': 'بيع', 'indicator': 'MA Cross', 'reason': 'تقاطع موتي (SMA20 تحت SMA50)', 'strength': 'قوي'})
        
        return signals
    
    def generate_recommendations(self):
        """
        توليد توصيات استثمارية شاملة
        
        Returns:
            dict: التوصيات النهائية
        """
        signals = self.generate_signals()
        trend = self.analyze_trend()
        
        buy_signals = [s for s in signals if s['type'] == 'شراء']
        sell_signals = [s for s in signals if s['type'] == 'بيع']
        
        buy_strength = sum(3 if s['strength'] == 'قوي' else 2 for s in buy_signals)
        sell_strength = sum(3 if s['strength'] == 'قوي' else 2 for s in sell_signals)
        
        trend_score = trend.get('trend_score', 3)
        
        # حساب score نهائي
        final_score = (buy_strength - sell_strength) + (trend_score - 3) * 2
        
        if final_score >= 5:
            recommendation = 'شراء قوي'
            action = 'BUY_STRONG'
        elif final_score >= 2:
            recommendation = 'شراء'
            action = 'BUY'
        elif final_score >= -2:
            recommendation = 'احتفاظ/محايد'
            action = 'HOLD'
        elif final_score >= -5:
            recommendation = 'بيع'
            action = 'SELL'
        else:
            recommendation = 'بيع قوي'
            action = 'SELL_STRONG'
        
        recommendations = {
            'symbol': self.symbol,
            'timestamp': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
            'current_price': trend.get('current_price', 0),
            'recommendation': recommendation,
            'action': action,
            'score': final_score,
            'trend': trend.get('trend', 'غير محدد'),
            'buy_signals_count': len(buy_signals),
            'sell_signals_count': len(sell_signals),
            'signals': signals,
            'key_indicators': {}
        }
        
        # إضافة المؤشرات الرئيسية
        if self.data is not None and not self.data.empty:
            latest = self.data.iloc[-1]
            recommendations['key_indicators'] = {
                'RSI': round(latest.get('RSI', 0), 2) if pd.notna(latest.get('RSI')) else None,
                'MACD': round(latest.get('MACD', 0), 4) if pd.notna(latest.get('MACD')) else None,
                'Stochastic_K': round(latest.get('Stoch_K', 0), 2) if pd.notna(latest.get('Stoch_K')) else None,
                'ATR': round(latest.get('ATR', 0), 4) if pd.notna(latest.get('ATR')) else None,
            }
        
        self.recommendations = recommendations
        return recommendations
    
    def print_report(self):
        """طباعة تقرير تحليلي كامل"""
        if not self.recommendations:
            self.generate_recommendations()
        
        rec = self.recommendations
        
        print("\n" + "="*70)
        print(f"📈 تقرير تحليل السهم: {rec['symbol']}")
        print("="*70)
        print(f"⏰ الوقت: {rec['timestamp']}")
        print(f"💰 السعر الحالي: ${rec['current_price']:.2f}")
        print(f"📊 التوصية: {rec['recommendation']}")
        print(f"🎯 الإجراء: {rec['action']}")
        print(f"📐 النتيجة: {rec['score']}")
        print(f"📉 الاتجاه: {rec['trend']}")
        print("-"*70)
        
        print("\n🔍 المؤشرات الفنية:")
        indicators = rec['key_indicators']
        for key, value in indicators.items():
            if value is not None:
                print(f"   • {key}: {value}")
        
        print(f"\n📊 إشارات الشراء: {rec['buy_signals_count']}")
        print(f"📊 إشارات البيع: {rec['sell_signals_count']}")
        
        if rec['signals']:
            print("\n🔔 الإشارات التفصيلية:")
            for i, signal in enumerate(rec['signals'], 1):
                emoji = "🟢" if signal['type'] == 'شراء' else "🔴"
                strength_emoji = "💪" if signal['strength'] == 'قوي' else "⚡"
                print(f"   {i}. {emoji} {signal['type']} - {signal['indicator']} {strength_emoji}")
                print(f"      السبب: {signal['reason']}")
        
        print("\n" + "="*70)
        
        return rec


def analyze_multiple_stocks(symbols, period='1y'):
    """
    تحليل مجموعة من الأسهم
    
    Args:
        symbols: قائمة رموز الأسهم
        period: الفترة الزمنية
        
    Returns:
        list: قائمة نتائج التحليل
    """
    results = []
    
    print(f"\n🚀 بدء تحليل {len(symbols)} أسهم...\n")
    
    for i, symbol in enumerate(symbols, 1):
        print(f"\n[{i}/{len(symbols)}] تحليل {symbol}...")
        print("-" * 50)
        
        analyzer = StockAnalyzer(symbol)
        data = analyzer.fetch_data(period=period)
        if data is not None and not data.empty:
            analyzer.calculate_moving_averages()
            analyzer.calculate_rsi()
            analyzer.calculate_macd()
            analyzer.calculate_bollinger_bands()
            analyzer.calculate_stochastic()
            analyzer.calculate_atr()
            
            result = analyzer.generate_recommendations()
            results.append(result)
            
            # طباعة ملخص سريع
            emoji = "🟢" if result['action'] in ['BUY', 'BUY_STRONG'] else "🔴" if result['action'] in ['SELL', 'SELL_STRONG'] else "🟡"
            print(f"{emoji} {symbol}: {result['recommendation']} (Score: {result['score']})")
    
    return results


def get_top_recommendations(results, top_n=5):
    """
    الحصول على أفضل التوصيات
    
    Args:
        results: قائمة نتائج التحليل
        top_n: عدد التوصيات المطلوبة
        
    Returns:
        list: أفضل التوصيات
    """
    sorted_results = sorted(results, key=lambda x: x['score'], reverse=True)
    return sorted_results[:top_n]


# البرنامج الرئيسي
if __name__ == "__main__":
    print("="*70)
    print("🎯 أداة تحليل سوق الأسهم المتقدمة")
    print("📊 تحليل فني شامل مع مؤشرات متعددة")
    print("="*70)
    
    # أمثلة على أسهم يمكن تحليلها
    example_stocks = [
        'AAPL',    # Apple
        'GOOGL',   # Google
        'MSFT',    # Microsoft
        'TSLA',    # Tesla
        'AMZN',    # Amazon
        'NVDA',    # NVIDIA
        'META',    # Meta
        'JPM',     # JPMorgan Chase
        'V',       # Visa
        'WMT',     # Walmart
    ]
    
    print(f"\n📋 قائمة الأسهم المتاحة للتحليل: {', '.join(example_stocks)}")
    print("\n💡 مثال للاستخدام:")
    print("   # تحليل سهم واحد")
    print("   analyzer = StockAnalyzer('AAPL')")
    print("   analyzer.fetch_data()")
    print("   analyzer.calculate_all_indicators()")
    print("   analyzer.generate_recommendations()")
    print("   analyzer.print_report()")
    print("\n   # تحليلMultipleأسهم")
    print("   results = analyze_multiple_stocks(['AAPL', 'GOOGL', 'TSLA'])")
    print("   top_picks = get_top_recommendations(results, top_n=3)")
    
    # تحليل تجريبي لسهم واحد (يمكن تعديله)
    print("\n" + "="*70)
    print("🧪 تشغيل تحليل تجريبي على سهم AAPL...")
    print("="*70)
    
    try:
        analyzer = StockAnalyzer('AAPL')
        data = analyzer.fetch_data(period='3mo')
        if data is not None and not data.empty:
            analyzer.calculate_moving_averages()
            analyzer.calculate_rsi()
            analyzer.calculate_macd()
            analyzer.calculate_bollinger_bands()
            analyzer.calculate_stochastic()
            analyzer.calculate_atr()
            
            analyzer.generate_recommendations()
            analyzer.print_report()
    except Exception as e:
        print(f"⚠️  حدث خطأ أثناء التحليل التجريبي: {str(e)}")
        print("💡 تأكد من تثبيت المكتبات المطلوبة: pip install yfinance pandas numpy")
    
    print("\n✅ انتهت الأداة بنجاح!")
    print("📝 لحفظ النتائج، يمكنك تعديل الكود لإضافة وظيفة التصدير إلى CSV أو Excel")
