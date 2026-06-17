import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import sqlite3
import numpy as np
import pandas as pd
import os
from datetime import datetime
from sklearn.preprocessing import MinMaxScaler
import redis
import json
import warnings

warnings.filterwarnings('ignore')

# ==========================================
# إعدادات Redis والتهيئة
# ==========================================

try:
    r = redis.Redis(host='localhost', port=6379, decode_responses=True)
    r.ping()
    REDIS_AVAILABLE = True
    print("[System] تم الاتصال بـ Redis بنجاح.")
except Exception as e:
    REDIS_AVAILABLE = False
    print(f"[Warning] Redis غير متصل: {e}")
    print("[Hint] بعض ميزات الذاكرة السريعة لن تعمل بدون Redis.")

REDIS_PRICE_QUEUE = "live_price_queue"
REDIS_OBS_TEMP = "agent_observations_temp"
PERMANENT_DB = "agent_memory_permanent.db"
MODEL_PATH = "best_agent_model.pth"

# ==========================================
# 1. تعريف نموذج الشبكة العصبية (LSTM Brain)
# ==========================================

class StockLSTM(nn.Module):
    """
    شبكة عصبية متكررة طويلة وقصيرة المدى (LSTM) مصممة خصيصاً للسلاسل الزمنية المالية.
    تأخذ تسلسل أسعار وتخرج احتمالية الاتجاه (شراء/بيع).
    """
    def __init__(self, input_size=1, hidden_size=50, num_layers=2, output_size=1, dropout=0.2):
        super(StockLSTM, self).__init__()
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        
        # طبقة LSTM: هي "الذاكرة" التي تحتفظ بأنماط الحركة السابقة
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers, batch_first=True, dropout=dropout)
        
        # طبقات Fully Connected لاتخاذ القرار النهائي بناءً على مخرجات الذاكرة
        self.fc = nn.Sequential(
            nn.Linear(hidden_size, 32),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(32, output_size),
            nn.Sigmoid() # إخراج قيمة بين 0 و 1 (احتمالية الصعود)
        )

    def forward(self, x):
        # تهيئة الحالة المخفية (Hidden State) والخلوية (Cell State) بالأصفار
        h0 = torch.zeros(self.num_layers, x.size(0), self.hidden_size).to(x.device)
        c0 = torch.zeros(self.num_layers, x.size(0), self.hidden_size).to(x.device)
        
        # مرور البيانات عبر طبقات الذاكرة
        out, _ = self.lstm(x, (h0, c0))
        
        # أخذ آخر خطوة زمنية فقط للتنبؤ بالمستقبل
        out = self.fc(out[:, -1, :])
        return out

# ==========================================
# 2. نظام الذاكرة الهجين (Redis + SQLite)
# ==========================================

class MemoryBank:
    """
    نظام إدارة الذاكرة الهجين:
    - Redis: للبيانات المؤقتة السريعة (لقطات السوق الحية، الأسعار الحالية)
    - SQLite: للتخزين الدائم (النتائج المُتحقق منها، تاريخ التدريب)
    """
    def __init__(self, db_name=PERMANENT_DB):
        self.db_name = db_name
        self.redis_available = REDIS_AVAILABLE
        self._init_sqlite()

    def _init_sqlite(self):
        """إنشاء جداول SQLite للتخزين الدائم"""
        conn = sqlite3.connect(self.db_name)
        cursor = conn.cursor()
        
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS verified_observations (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp TEXT,
                symbol TEXT,
                price_sequence TEXT,
                prediction REAL,
                action_taken TEXT,
                entry_price REAL,
                exit_price REAL,
                outcome_label INTEGER,
                profit_loss REAL
            )
        ''')
        
        conn.commit()
        conn.close()

    def push_price_tick(self, symbol, price):
        """
        إضافة سعر جديد إلى طابور Redis السريع.
        يستخدم LPUSH و LTRIM للحفاظ على آخر N سعر فقط.
        """
        if not self.redis_available:
            return
        
        key = f"prices:{symbol}"
        r.lpush(key, str(price))
        r.ltrim(key, 0, 19)  # الاحتفاظ بآخر 20 سعر فقط

    def save_observation_temp(self, symbol, price_seq, prediction, action, entry_price=None):
        """
        حفظ "لقطة سوق" مؤقتة في Redis Hashes.
        هذه البيانات غير مُتحقق منها بعد (لم نعرف إذا ربحت أم خسرت).
        """
        if not self.redis_available:
            print("[Warning] لا يمكن الحفظ في Redis. تخطي الحفظ المؤقت.")
            return
        
        obs_id = f"{symbol}:{datetime.now().timestamp()}"
        data = {
            'id': obs_id,
            'symbol': symbol,
            'price_sequence': ','.join(map(str, price_seq.tolist())),
            'prediction': str(prediction),
            'action_taken': action,
            'entry_price': str(entry_price) if entry_price else str(price_seq[-1]),
            'timestamp': datetime.now().isoformat()
        }
        
        # حفظ كـ Hash في Redis
        r.hset(f"{REDIS_OBS_TEMP}:{obs_id}", mapping=data)
        # إضافة المعرف إلى قائمة الملاحظات النشطة
        r.lpush(f"{REDIS_OBS_TEMP}:active_ids", obs_id)
        
        print(f"[Memory] تم حفظ ملاحظة مؤقتة في Redis: {obs_id}")

    def get_price_sequence(self, symbol, length=20):
        """
        جلب آخر الأسعار من Redis Queue بسرعة فائقة.
        """
        if not self.redis_available:
            return []
        
        key = f"prices:{symbol}"
        prices = r.lrange(key, 0, -1)
        
        if not prices:
            return []
        
        # عكس القائمة لأن LPUSH يضع الأحدث في البداية
        prices = [float(p) for p in prices[::-1]]
        
        # إذا كانت أطول من المطلوب، نأخذ آخر N
        if len(prices) > length:
            prices = prices[-length:]
            
        return prices

    def verify_and_archive(self, symbol, exit_price):
        """
        عند التحقق من النتيجة (سعر الخروج معروف):
        1. سحب البيانات من Redis
        2. حساب الربح/الخسارة
        3. النقل إلى SQLite الدائم
        4. حذف من Redis
        """
        if not self.redis_available:
            return False
        
        # جلب جميع المعرفات النشطة لهذا السهم
        active_ids = r.lrange(f"{REDIS_OBS_TEMP}:active_ids", 0, -1)
        
        archived_count = 0
        for obs_id_bytes in active_ids:
            obs_id = obs_id_bytes.decode() if isinstance(obs_id_bytes, bytes) else obs_id_bytes
            
            if not obs_id.startswith(symbol):
                continue
            
            # جلب البيانات من Hash
            data = r.hgetall(f"{REDIS_OBS_TEMP}:{obs_id}")
            
            if not data:
                continue
            
            try:
                entry_price = float(data.get('entry_price', 0))
                prediction = float(data.get('prediction', 0))
                action = data.get('action_taken', '')
                price_seq_str = data.get('price_sequence', '')
                
                # حساب النتيجة
                profit_loss = exit_price - entry_price
                outcome_label = 0
                
                # تحديد إذا كان التوقع ناجحاً
                if ("BUY" in action and profit_loss > 0) or \
                   ("SELL" in action and profit_loss < 0):
                    outcome_label = 1
                
                # الحفظ الدائم في SQLite
                conn = sqlite3.connect(self.db_name)
                cursor = conn.cursor()
                
                cursor.execute('''
                    INSERT INTO verified_observations 
                    (timestamp, symbol, price_sequence, prediction, action_taken, 
                     entry_price, exit_price, outcome_label, profit_loss)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                ''', (
                    data.get('timestamp'),
                    symbol,
                    price_seq_str,
                    prediction,
                    action,
                    entry_price,
                    exit_price,
                    outcome_label,
                    profit_loss
                ))
                
                conn.commit()
                conn.close()
                
                # حذف من Redis
                r.delete(f"{REDIS_OBS_TEMP}:{obs_id}")
                r.lrem(f"{REDIS_OBS_TEMP}:active_ids", 0, obs_id)
                
                archived_count += 1
                status = "✅ نجاح" if outcome_label == 1 else "❌ فشل"
                print(f"[Memory] تم أرشفة {obs_id}: {status} (P/L: {profit_loss:.2f})")
                
            except Exception as e:
                print(f"[Error] فشل في أرشفة {obs_id}: {e}")
        
        return archived_count

    def get_training_data(self, min_samples=50):
        """
        استخراج البيانات المُتحقق منها من SQLite للتدريب.
        """
        conn = sqlite3.connect(self.db_name)
        df = pd.read_sql_query("SELECT * FROM verified_observations", conn)
        conn.close()

        if len(df) < min_samples:
            return None, None

        X_data = []
        y_data = []

        for _, row in df.iterrows():
            try:
                seq = np.array([float(x) for x in row['price_sequence'].split(',')])
                X_data.append(seq)
                y_data.append(row['outcome_label'])
            except Exception:
                continue

        if len(X_data) == 0:
            return None, None

        return np.array(X_data), np.array(y_data)

# ==========================================
# 3. محرك التعلم والتحليل (The Agent Core)
# ==========================================

class VisionAgent:
    """
    الوكيل الذكي الرئيسي. يربط بين الرؤية، الذاكرة الهجينة، والدماغ (LSTM).
    """
    def __init__(self, sequence_length=20, model_path=MODEL_PATH):
        self.sequence_length = sequence_length
        self.model_path = model_path
        self.memory = MemoryBank()
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        
        # تهيئة النموذج
        self.model = StockLSTM(input_size=1, hidden_size=64, num_layers=2).to(self.device)
        self.scaler = MinMaxScaler(feature_range=(0, 1))
        
        # تحميل الأوزان إذا وجدت
        self.load_model()

    def load_model(self):
        """تحميل أحدث أوزان النموذج"""
        if os.path.exists(self.model_path):
            try:
                self.model.load_state_dict(torch.load(self.model_path, map_location=self.device))
                self.model.eval()
                print(f"[AI] تم تحميل نموذج مدرب من {self.model_path}")
            except Exception as e:
                print(f"[AI] خطأ في تحميل النموذج: {e}")
        else:
            print("[AI] لم يتم العثور على نموذج سابق. البدء بنموذج جديد.")

    def save_model(self):
        """حفظ الأوزان الحالية"""
        torch.save(self.model.state_dict(), self.model_path)
        print(f"[AI] تم حفظ النموذج في {self.model_path}")

    def prepare_sequence(self, prices):
        """تحويل الأسعار إلى Tensor جاهز للنموذج"""
        if len(prices) < self.sequence_length:
            padding = [prices[-1]] * (self.sequence_length - len(prices))
            prices = padding + prices
        
        prices = prices[-self.sequence_length:]
        prices_np = np.array(prices).reshape(-1, 1)
        
        scaled_prices = self.scaler.fit_transform(prices_np)
        tensor_data = torch.FloatTensor(scaled_prices).unsqueeze(0).to(self.device)
        return tensor_data, prices_np

    def analyze_market(self, symbol, current_prices_window):
        """
        التحليل الحي: يأخذ نافذة أسعار ويرجع توصية.
        يحفظ الملاحظة في Redis تلقائياً.
        """
        self.model.eval()
        with torch.no_grad():
            # تجهيز البيانات
            input_tensor, raw_prices = self.prepare_sequence(current_prices_window)
            
            # التنبؤ
            prediction_prob = self.model(input_tensor).item()
            
            # اتخاذ القرار
            threshold_buy = 0.65
            threshold_sell = 0.35
            
            if prediction_prob > threshold_buy:
                action = "BUY_STRONG"
                signal = "شراء قوي"
            elif prediction_prob > 0.5:
                action = "BUY_WEAK"
                signal = "شراء محتمل"
            elif prediction_prob < threshold_sell:
                action = "SELL_STRONG"
                signal = "بيع قوي (جني أرباح)"
            else:
                action = "HOLD"
                signal = "انتظار / احتفاظ"

            # حفظ في الذاكرة المؤقتة (Redis)
            entry_price = float(raw_prices[-1])
            self.memory.save_observation_temp(
                symbol=symbol,
                price_seq=raw_prices.flatten(),
                prediction=prediction_prob,
                action=action,
                entry_price=entry_price
            )
            
            # أيضاً حفظ السعر في طابور Redis السريع
            self.memory.push_price_tick(symbol, entry_price)
            
            return {
                "symbol": symbol,
                "probability": prediction_prob,
                "action": action,
                "signal_ar": signal,
                "confidence": abs(prediction_prob - 0.5) * 2,
                "entry_price": entry_price
            }

    def verify_outcome(self, symbol, current_price):
        """
        التحقق من النتائج القديمة وأرشفتها.
        يستدعى بشكل دوري لتحديث الذاكرة.
        """
        return self.memory.verify_and_archive(symbol, current_price)

    def retrain_from_memory(self, epochs=10, batch_size=16):
        """
        إعادة التدريب من البيانات المؤرشفة في SQLite.
        """
        print("\n[AI] بدء استرجاع الذكاء من الذاكرة الدائمة...")
        
        X, y = self.memory.get_training_data(min_samples=20)
        
        if X is None:
            print("[AI] لا توجد بيانات كافية للتدريب. انتظر المزيد من العمليات المُتحقق منها.")
            return False

        print(f"[AI] تم العثور على {len(X)} حالة سابقة للتعلم منها.")

        X = X.reshape(-1, self.sequence_length, 1)
        X_tensor = torch.FloatTensor(X).to(self.device)
        y_tensor = torch.FloatTensor(y).reshape(-1, 1).to(self.device)

        dataset = torch.utils.data.TensorDataset(X_tensor, y_tensor)
        loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)
        
        criterion = nn.BCELoss()
        optimizer = optim.Adam(self.model.parameters(), lr=0.001)
        
        self.model.train()
        
        total_loss = 0
        for epoch in range(epochs):
            epoch_loss = 0
            for batch_x, batch_y in loader:
                optimizer.zero_grad()
                outputs = self.model(batch_x)
                loss = criterion(outputs, batch_y)
                loss.backward()
                optimizer.step()
                epoch_loss += loss.item()
            
            total_loss = epoch_loss / len(loader)
            if (epoch + 1) % 5 == 0:
                print(f"[AI] Epoch [{epoch+1}/{epochs}], Loss: {total_loss:.4f}")

        self.save_model()
        print("[AI] اكتمل تحديث الأوزان! النموذج أصبح أكثر ذكاءً.")
        return True

# ==========================================
# مثال للاستخدام المباشر
# ==========================================
if __name__ == "__main__":
    print("="*50)
    print("اختبار وكيل الرؤية مع Redis")
    print("="*50)
    
    agent = VisionAgent(sequence_length=10)
    
    # محاكاة أسعار
    fake_prices = [100, 102, 101, 103, 105, 104, 106, 108, 107, 110]
    
    print("\n--- اختبار التحليل ---")
    result = agent.analyze_market(symbol="TEST_STOCK", current_prices_window=fake_prices)
    print(f"التوصية: {result['signal_ar']} (الثقة: {result['confidence']:.1%})")
    
    print("\n--- التحقق من النتيجة (محاكاة) ---")
    # محاكاة سعر خروج أعلى (ربح)
    agent.verify_outcome("TEST_STOCK", 115)
    
    print("\n--- محاولة إعادة التدريب ---")
    agent.retrain_from_memory(epochs=3)
