import cv2
import numpy as np
import mss
import pytesseract
import redis
import time
import tkinter as tk
from tkinter import messagebox
from vision_agent import VisionAgent

# ==========================================
# إعدادات الاتصال والتهيئة
# ==========================================

# اتصال بـ Redis (قاعدة البيانات المؤقتة السريعة)
try:
    r = redis.Redis(host='localhost', port=6379, decode_responses=True)
    r.ping()
    print("[System] تم الاتصال بـ Redis بنجاح.")
except Exception as e:
    print(f"[Error] فشل الاتصال بـ Redis: {e}")
    print("[Hint] تأكد من تشغيل خادم Redis (redis-server)")
    # لا نخرج، بل نعمل بدون Redis
    r = None

# تهيئة الوكيل الذكي
agent = VisionAgent(sequence_length=20)
REDIS_PRICE_KEY = "live_price_queue"
MAX_QUEUE_SIZE = 20

# ==========================================
# 1. أداة تحديد منطقة الشاشة (Region Selector)
# ==========================================

class RegionSelector:
    """
    فئة مساعدة لإنشاء نافذة شفافة تسمح للمستخدم بتحديد منطقة السعر على الشاشة.
    تحفظ الإحداثيات في ملف محلي لاستخدامها لاحقاً.
    """
    def __init__(self):
        self.root = None
        self.start_x = None
        self.start_y = None
        self.rect = None
        self.coordinates = None

    def select_region(self):
        """تشغيل واجهة التحديد"""
        self.root = tk.Tk()
        self.root.title("حدد منطقة السعر - اضغط واسحب")
        
        # جعل النافذة كاملة وشفافة
        self.root.attributes('-fullscreen', True)
        self.root.attributes('-alpha', 0.3)  # شفافية 70%
        self.root.configure(bg='grey')
        self.root.lift()
        self.root.focus_force()

        # إطار التحديد
        self.canvas = tk.Canvas(self.root, cursor="cross", bd=0, highlightthickness=0)
        self.canvas.pack(fill=tk.BOTH, expand=True)

        # ربط الأحداث (الفأرة)
        self.canvas.bind("<ButtonPress-1>", self.on_start)
        self.canvas.bind("<B1-Motion>", self.on_drag)
        self.canvas.bind("<ButtonRelease-1>", self.on_end)

        print("\n[Instruction] يرجى سحب الفأرة لتحديد منطقة السعر على الشاشة...")
        self.root.mainloop()
        return self.coordinates

    def on_start(self, event):
        self.start_x = event.x
        self.start_y = event.y
        self.rect = self.canvas.create_rectangle(
            self.start_x, self.start_y, self.start_x, self.start_y,
            outline='red', width=3
        )

    def on_drag(self, event):
        cur_x, cur_y = event.x, event.y
        self.canvas.coords(self.rect, self.start_x, self.start_y, cur_x, cur_y)

    def on_end(self, event):
        end_x, end_y = event.x, event.y
        
        # ترتيب الإحداثيات (لضمان أن x1 < x2 و y1 < y2)
        x1 = min(self.start_x, end_x)
        y1 = min(self.start_y, end_y)
        x2 = max(self.start_x, end_x)
        y2 = max(self.start_y, end_y)

        self.coordinates = {"top": y1, "left": x1, "width": x2-x1, "height": y2-y1}
        
        print(f"[Coordinates] تم تحديد المنطقة: {self.coordinates}")
        self.root.destroy()

def get_or_select_region():
    """التحقق من وجود إحداثيات محفوظة، أو طلب تحديدها من المستخدم"""
    config_file = "screen_region_config.txt"
    
    try:
        with open(config_file, 'r') as f:
            coords = eval(f.read())
            print(f"[Config] تم تحميل الإحداثيات المحفوظة: {coords}")
            return coords
    except FileNotFoundError:
        print("[Config] لم يتم العثور على إحداثيات محفوظة. جاري فتح أداة التحديد...")
        selector = RegionSelector()
        coords = selector.select_region()
        
        if coords:
            with open(config_file, 'w') as f:
                f.write(str(coords))
            print(f"[Config] تم حفظ الإحداثيات في {config_file}")
            return coords
        else:
            raise Exception("لم يتم تحديد منطقة صحيحة. يرجى إعادة التشغيل.")

# ==========================================
# 2. معالجة الصورة وقراءة السعر (OCR Engine)
# ==========================================

def preprocess_image(image_np):
    """
    معالجة الصورة لتحسين دقة OCR:
    1. تحويل للأبيض والأسود.
    2. زيادة التباين والحجم.
    3. تطبيق العتبة الثنائية (Thresholding).
    """
    # تحويل إلى رمادي
    gray = cv2.cvtColor(image_np, cv2.COLOR_BGR2GRAY)
    
    # تكبير الصورة (2x) لتحسين تفاصيل الأرقام الصغيرة
    scale_percent = 200
    width = int(gray.shape[1] * scale_percent / 100)
    height = int(gray.shape[0] * scale_percent / 100)
    resized = cv2.resize(gray, (width, height), interpolation=cv2.INTER_CUBIC)
    
    # تطبيق GaussianBlur لإزالة الضوضاء
    blurred = cv2.GaussianBlur(resized, (5, 5), 0)
    
    # Thresholding: تحويل الصورة لأبيض وأسود تماماً (Binary)
    # هذا يساعد Tesseract على تمييز الأرقام عن الخلفية الملونة
    _, thresh = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    
    # تحسين الحواف (اختياري)
    kernel = np.array([[0,-1,0],[-1,5,-1],[0,-1,0]])
    sharpened = cv2.filter2D(thresh, -1, kernel)
    
    return sharpened

def extract_price_from_screen(region):
    """
    التقاط منطقة الشاشة، معالجتها، واستخراج السعر كرقم عائم.
    """
    with mss.mss() as sct:
        # التقاط الشاشة للمنطقة المحددة
        monitor = region
        img = np.array(sct.grab(monitor))
        
        # إزالة قناة Alpha إذا وجدت (mss يعيد BGRA)
        img = cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)
        
        # المعالجة المسبقة
        processed_img = preprocess_image(img)
        
        # استخدام Tesseract للقراءة
        # psm 6 يفترض كتلة نص موحدة، psm 7 لنص سطر واحد
        custom_config = r'--oem 3 --psm 7 -c tessedit_char_whitelist=0123456789.'
        text = pytesseract.image_to_string(processed_img, config=custom_config)
        
        # تنظيف النص المستخرج
        clean_text = ''.join(filter(lambda c: c.isdigit() or c == '.', text))
        
        try:
            if clean_text:
                price = float(clean_text)
                return price
        except ValueError:
            pass
            
    return None

# ==========================================
# 3. التكامل مع Redis والوكيل (Main Loop)
# ==========================================

def push_price_to_redis(price):
    """إضافة السعر الجديد لقائمة Redis والحفاظ على حجم ثابت"""
    if r is None:
        return
    r.lpush(REDIS_PRICE_KEY, price)
    r.ltrim(REDIS_PRICE_KEY, 0, MAX_QUEUE_SIZE - 1)

def get_price_sequence_from_redis():
    """جلب آخر الأسعار من Redis كقائمة أرقام"""
    if r is None:
        return []
    prices = r.lrange(REDIS_PRICE_KEY, 0, -1)
    if not prices:
        return []
    return [float(p) for p in prices]

def main_loop():
    print("\n" + "="*50)
    print("🚀 بدء مساعد الأسهم الذكي (Vision AI Agent)")
    print("="*50)
    
    # 1. الحصول على منطقة الشاشة
    try:
        region = get_or_select_region()
        print(f"[System] منطقة المراقبة محددة: {region}")
    except Exception as e:
        print(f"[Error] فشل تحديد المنطقة: {e}")
        return

    print("\n[Waiting] جاري انتظار بيانات السوق... (اضغط Ctrl+C للإيقاف)")
    time.sleep(2)
    
    last_decision_time = 0
    decision_interval = 5  # اتخاذ قرار كل 5 ثواني (لتجنب التكرار السريع)
    
    try:
        while True:
            start_time = time.time()
            
            # 1. التقاط السعر
            price = extract_price_from_screen(region)
            
            if price:
                # 2. إرسال لـ Redis
                push_price_to_redis(price)
                
                # 3. جلب التسلسل للتحليل
                sequence = get_price_sequence_from_redis()
                
                current_time = time.time()
                
                # طباعة السعر المقروء
                print(f"\r[Live] السعر الحالي: {price:.2f} | طول التسلسل: {len(sequence)}", end="", flush=True)
                
                # 4. التحليل بالذكاء الاصطناعي إذا كان التسلسل كافياً
                if len(sequence) >= agent.sequence_length:
                    if current_time - last_decision_time > decision_interval:
                        result = agent.analyze_market(symbol="SCREEN_STOCK", current_prices_window=sequence)
                        
                        # طباعة القرار بشكل واضح
                        color_code = "\033[92m" if "BUY" in result['action'] else ("\033[91m" if "SELL" in result['action'] else "\033[93m")
                        reset_code = "\033[0m"
                        
                        print(f"\n{color_code}[AI DECISION] {result['signal_ar']} (الثقة: {result['confidence']:.1%}){reset_code}")
                        print(f"      الاحتمالية الخام: {result['probability']:.4f}")
                        
                        # محاكاة نتيجة بسيطة للتدريب (لغرض التجربة فقط)
                        # في الواقع، نحتاج لمعرفة سعر الخروج لاحقاً
                        # هنا سنقوم فقط بحفظ الملاحظة في Redis/SQLite كما هو مبرمج في VisionAgent
                        
                        last_decision_time = current_time
            else:
                print(f"\r[Warning] لم يتمكن من قراءة السعر (تحقق من الإضاءة/المنطقة)...", end="", flush=True)
            
            # التحكم في سرعة الحلقة (محاولة 10 إطارات في الثانية)
            elapsed = time.time() - start_time
            sleep_time = max(0, 0.1 - elapsed)
            time.sleep(sleep_time)
            
    except KeyboardInterrupt:
        print("\n\n[Shutdown] إيقاف النظام بأمان...")
        # حفظ النموذج قبل الخروج
        agent.save_model()
        print("[Saved] تم حفظ آخر تحديثات النموذج.")

if __name__ == "__main__":
    main_loop()
