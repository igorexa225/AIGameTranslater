import sys, os, time, re, subprocess, base64, difflib, ctypes, json, requests, threading
from pathlib import Path
from dataclasses import dataclass, field
from datetime import datetime
import numpy as np
import cv2
from difflib import SequenceMatcher

from PySide6.QtCore import (Qt, QRect, QPoint, QTimer, QEvent, QThread, Signal, QAbstractNativeEventFilter, QSize)
from PySide6.QtGui  import (QPainter, QColor, QPen, QFont, QKeySequence, QShortcut, QGuiApplication, QImage, QIcon,
                            QCursor)
from PySide6.QtWidgets import (QApplication, QWidget, QMessageBox, QDialog,
    QLabel, QPushButton, QComboBox, QCheckBox, QLineEdit, QSpinBox, QDoubleSpinBox,
    QFontComboBox, QFileDialog, QPlainTextEdit, QHBoxLayout, QVBoxLayout, QFormLayout,
    QGroupBox, QScrollArea, QTreeWidget, QTreeWidgetItem, QProgressBar, QHeaderView,
    QSlider, QStackedWidget, QToolButton, QFrame, QKeySequenceEdit,
    QProgressDialog, QSystemTrayIcon, QMenu, QToolTip)

import win32con, win32gui, win32ui, win32api, win32process
import ctypes.wintypes as wt
import online_adapter
import fullscreen_overlay

_RE_MYSTERY = re.compile(r"[?？]+")

#========================== Вызов EasyOCR ==============================

try:
    import easyocr
    _EASYOCR_AVAILABLE = True
    _EASYOCR_IMPORT_ERROR = ""
except Exception as _e:
    # Раньше здесь молча стоял pass, и в собранной версии всё, что можно было
    # узнать, — «not available». Причину видно только тут: в бандле может не
    # хватать модуля, который PyInstaller не нашёл по статическому анализу.
    import traceback as _tb
    easyocr = None
    _EASYOCR_AVAILABLE = False
    _EASYOCR_IMPORT_ERROR = f"{type(_e).__name__}: {_e}"
    print("[OCR-BOXES] easyocr не импортировался:", _EASYOCR_IMPORT_ERROR)
    print(_tb.format_exc())

_easyocr_reader = None
_current_ocr_lang = None
_current_ocr_gpu = None   # на чём поднят текущий ридер (для перезагрузки при смене настройки)

# Где считать EasyOCR: True | False | "auto" (авто = на GPU, если он есть).
# Задаётся ключом easyocr_gpu в config/ui_prefs.json.
EASYOCR_GPU = "auto"


def _warmup_easyocr(reader, on_gpu: bool) -> None:
    """
    Первый вызов readtext всегда дорогой (ленивая инициализация ядер и автотюнинг
    под форму входа): 320 мс против 66 мс на последующих. Съедаем этот штраф здесь,
    на старте, а не на первом кадре с диалогом.
    """
    if reader is None:
        return
    try:
        img = np.zeros((220, 900, 3), np.uint8)
        cv2.putText(img, "Dobermann", (40, 90),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        cv2.putText(img, "the quick brown fox jumps over the lazy dog 0123", (40, 150),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        t0 = time.perf_counter()
        reader.readtext(cv2.cvtColor(img, cv2.COLOR_BGR2RGB), detail=1, paragraph=False)
        print(f"[OCR-BOXES] warmup {(time.perf_counter()-t0)*1000:.0f} ms "
              f"({'GPU' if on_gpu else 'CPU'})")
    except Exception as e:
        print("[OCR-BOXES] warmup skipped:", e)


_GPU_REASON_LOGGED = False


def _resolve_easyocr_gpu() -> bool:
    """Решаем, поднимать EasyOCR на GPU или на CPU."""
    global _GPU_REASON_LOGGED
    if EASYOCR_GPU is True or str(EASYOCR_GPU).lower() == "true":
        return True
    if EASYOCR_GPU is False or str(EASYOCR_GPU).lower() == "false":
        return False
    # Функция зовётся на каждом кадре (через get_easyocr_reader), поэтому
    # объяснение выбора печатаем ровно один раз за сессию.
    say = not _GPU_REASON_LOGGED
    _GPU_REASON_LOGGED = True
    try:
        import torch
        if torch.cuda.is_available():
            free_mb = torch.cuda.mem_get_info()[0] / (1024 * 1024)
            # ~290 МиБ нужно самому EasyOCR, ниже 700 свободных не лезем —
            # на слабой карте место важнее для модели в llama-server.
            if free_mb >= 700:
                return True
            if say:
                print(f"[OCR-BOXES] auto: на GPU свободно {free_mb:.0f} МиБ — остаёмся на CPU")
        else:
            # Самый частый случай: стоит CPU-сборка torch (в т.ч. внутри .venv и
            # в собранном exe). Тогда GPU недоступен в принципе, а не "выключен".
            if say:
                print(f"[OCR-BOXES] auto: torch {getattr(torch, '__version__', '?')} без CUDA "
                      f"(cuda={torch.version.cuda}) — GPU в этой сборке недоступен, идём на CPU")
        return False
    except Exception as e:
        if say:
            print("[OCR-BOXES] auto: не удалось опросить torch/CUDA:", e)
        return False


_EASYOCR_INIT_LOCK = threading.Lock()


def get_easyocr_reader(lang_code="en"):
    """Общий EasyOCR-ридер. Его просят сразу несколько потоков (диалоговые области и
    области-документы), и без замка при запуске каждый поднимал бы свою копию на видеокарте."""
    with _EASYOCR_INIT_LOCK:
        return _get_easyocr_reader(lang_code)


def _get_easyocr_reader(lang_code="en"):
    """Ленивое создание EasyOCR-ридера с поддержкой переключения языков."""
    global _easyocr_reader, _current_ocr_lang, _current_ocr_gpu
    if not _EASYOCR_AVAILABLE:
        print("[OCR-BOXES] EasyOCR недоступен:", _EASYOCR_IMPORT_ERROR or "причина не сохранена")
        return None

    want_gpu = _resolve_easyocr_gpu()

    # Если ридер уже есть, язык тот же и устройство то же — возвращаем готовый
    if _easyocr_reader is not None and _current_ocr_lang == lang_code and _current_ocr_gpu == want_gpu:
        return _easyocr_reader

    print(f"[OCR-BOXES] Reloading EasyOCR for language: {lang_code}...")
    
    # Собираем список языков. 
    # EasyOCR лучше работает, когда английский добавлен вторым (для смешанного текста)
    langs = [lang_code]
    if lang_code != "en":
        langs.append("en") 

    # Указываем локальную папку для моделей, чтобы EasyOCR не лез в папку пользователя
    # и чтобы можно было поставлять модели вместе с exe.
    model_storage = BASE_DIR / "models" / "easyocr"
    try: model_storage.mkdir(parents=True, exist_ok=True)
    except Exception: pass

    # EasyOCR работает на КАЖДОМ кадре (страж L1), поэтому CPU тут смертелен:
    # замер на 900x220 — readtext 730 мс на CPU против 66 мс на GPU.
    # Весь EasyOCR вместе с CUDA-контекстом занимает ~290 МиБ VRAM.
    use_gpu = want_gpu

    try:
        t0 = time.perf_counter()
        _easyocr_reader = easyocr.Reader(langs, gpu=use_gpu, model_storage_directory=str(model_storage))
        _current_ocr_lang = lang_code
        _current_ocr_gpu = use_gpu
        print(f"[OCR-BOXES] EasyOCR initialized for {langs} on "
              f"{'GPU' if use_gpu else 'CPU'} in {(time.perf_counter()-t0)*1000:.0f} ms")
        if not use_gpu:
            _cuda_ok = False
            try:
                import torch as _t; _cuda_ok = bool(_t.cuda.is_available())
            except Exception:
                pass
            _hint = ("Включить: easyocr_gpu=true в config/ui_prefs.json"
                     if _cuda_ok else
                     "В этой сборке стоит CPU-torch, GPU недоступен — держите регион "
                     "поменьше, стоимость линейна по его площади")
            print(f"[OCR-BOXES] ВНИМАНИЕ: EasyOCR на CPU, кадры будут стоить секунды. {_hint}")
        _warmup_easyocr(_easyocr_reader, use_gpu)
    except Exception as e:
        print(f"[OCR-BOXES] Init error for {lang_code} (gpu={use_gpu}):", e)
        _easyocr_reader = None

        # 1) Если не завелась CUDA — пробуем то же самое на CPU
        if use_gpu:
            print("[OCR-BOXES] Fallback to CPU...")
            try:
                _easyocr_reader = easyocr.Reader(langs, gpu=False, model_storage_directory=str(model_storage))
                _current_ocr_lang = lang_code
                _current_ocr_gpu = False
                _warmup_easyocr(_easyocr_reader, False)
            except Exception as e2:
                print("[OCR-BOXES] CPU fallback failed:", e2)
                _easyocr_reader = None

        # 2) Если упало из-за языка (например, нет модели для корейского) — откат на EN
        if _easyocr_reader is None and lang_code != "en":
            print("[OCR-BOXES] Fallback to English...")
            try:
                _easyocr_reader = easyocr.Reader(['en'], gpu=use_gpu, model_storage_directory=str(model_storage))
                _current_ocr_lang = "en"
                _current_ocr_gpu = use_gpu
                _warmup_easyocr(_easyocr_reader, use_gpu)
            except Exception:
                _easyocr_reader = None

    return _easyocr_reader

# ======================== CONFIG (по умолчанию) =========================

# захват/обновление
MAX_OCR_FPS       = 5.0        # кадров/сек; на нагрузку почти не влияет — лишние кадры отсекают стражи

# UI/поведение
RENDER_MODE       = "smooth"   # "smooth" | "instant"
HANDLE            = 15
BORDER_WIDTH      = 4
SPLIT_BORDER_WIDTH = 4
REQUIRE_BOUND_WINDOW = True
DRAW_OVER_ORIGINAL = True
PANEL_BG_MODE  = "blur"   # "blur" | "solid" | "none"
PANEL_BG_ALPHA = 64       # 0–255, для blur = альфа tint'а, для solid = прозрачность чёрного фона
BOX_BG_MODE  = "solid"    # "panel" | "solid" | "none"
BOX_BG_ALPHA = 180        # 0–255, для solid = прозрачность чёрной подложки под строкой
HIDE_CONSOLE = False

# Пути
BASE_DIR = Path(__file__).resolve().parent

# ================== LOGGING ==================
class _DualLogger:
    def __init__(self, filepath, original_stream):
        self.terminal = original_stream
        self.log = open(filepath, "a", encoding="utf-8", buffering=1)

    def write(self, message):
        if self.terminal:
            try: self.terminal.write(message)
            except Exception: pass
        try: self.log.write(message)
        except Exception: pass

    def flush(self):
        if self.terminal:
            try: self.terminal.flush()
            except Exception: pass
        try: self.log.flush()
        except Exception: pass

def _setup_logging():
    try:
        log_dir = BASE_DIR / "logs"
        log_dir.mkdir(parents=True, exist_ok=True)
        # Очистка старых логов (оставляем 10 последних)
        logs = sorted(log_dir.glob("log_*.txt"), key=os.path.getmtime)
        while len(logs) > 9:
            try: os.remove(logs.pop(0))
            except Exception: pass
        fname = f"log_{datetime.now().strftime('%Y-%m-%d_%H-%M-%S')}.txt"
        fpath = log_dir / fname
        sys.stdout = _DualLogger(fpath, sys.stdout)
        sys.stderr = _DualLogger(fpath, sys.stderr)
        print(f"=== SESSION STARTED: {datetime.now()} ===")
        print(f"[LOG] Log file: {fpath}")
    except Exception as e:
        print(f"[LOG] Failed to setup logging: {e}")

PREFS_FILE = BASE_DIR / "config" / "ui_prefs.json"

def _load_prefs() -> dict:
    try:
        with open(PREFS_FILE, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return {}

def _save_prefs(d: dict):
    try:
        PREFS_FILE.parent.mkdir(parents=True, exist_ok=True)
        with open(PREFS_FILE, "w", encoding="utf-8") as f:
            json.dump(d, f, ensure_ascii=False, indent=2)
    except Exception as e:
        print("[UI] save prefs error:", e)

# Версия приложения. Держим ОДНОЙ константой: раньше она была зашита в HTML
# на странице «Информация», и при выпуске о ней забывали.
APP_VERSION = "1.0.6"

# llama.cpp server — ищем EXE и в models\lmm\llama.cpp, и в models\llm\llama.cpp
SERVER_CANDIDATES = [
    BASE_DIR / "models" / "lmm" / "llama.cpp" / ("llama-server.exe" if os.name == "nt" else "llama-server"),
    BASE_DIR / "models" / "llm" / "llama.cpp" / ("llama-server.exe" if os.name == "nt" else "llama-server"),
    BASE_DIR / "models" / "llama.cpp" / ("llama-server.exe" if os.name == "nt" else "llama-server"),
]

def _pick_server_exe() -> Path | None:
    for p in SERVER_CANDIDATES:
        if p.exists():
            return p
    return None

SERVER_EXE = _pick_server_exe()

# Адаптер LLM
from llm_adapter import LLMConfig, preload_prompt_cache, vision_translate_from_images, reset_lore_cache, get_system_preview, init_lore_once

try:
    from llm_adapter_dual import (
        LLMConfig as LLMConfigDual,
        extract_en_from_image,
        translate_en_to_ru_text,
        guess_speaker_gender,
        preload_prompt_cache_ocr,
        preload_prompt_cache_tr,
        reset_tr_system_cache,
        _split_name_and_body,
        _get_char_info_from_name,
        find_char_fuzzy,
        build_solo_context,
        load_dialog_history,
        set_memory_enabled,
        commit_history_manually,
    )
except Exception:
    LLMConfigDual = None
    set_memory_enabled = None
    commit_history_manually = None
    _get_char_info_from_name = None
    find_char_fuzzy = None
    build_solo_context = None
    load_dialog_history = None
    _split_name_and_body = None

llm_cfg = LLMConfig(
    enabled=True,
    server="http://127.0.0.1:8080",
    model="Qwen3-VL-2B-Instruct",
    temp=0.2, top_p=0.9, max_tokens=1024, timeout_s=30.0, budget_ms=4000,
    slot_id=0, use_prompt_cache=True,
    lore_path="", max_ctx_chars=30000,   # файл имён по умолчанию не задан: у каждой игры свой
)
# ====================== Утилиты/канон ====================

_WS_RX   = re.compile(r"\s+")
_PUN_DASH = re.compile(r"[\u2010\u2011\u2012\u2013\u2014\u2212]+")
_QT_RX    = re.compile(r"[«»“”„]")
_APO_RX   = re.compile(r"[’`´]")
_DOTS_RX  = re.compile(r"[.…]+")
_ZW_RX    = re.compile(r"[\u200B\u200C\u200D\u2060]")
_NBSP_RX  = re.compile(r"\u00A0")
_EN_WS_RX = re.compile(r"\s+")

def norm_ru(s: str) -> str:
    s = (s or "").replace("\ufeff","")
    s = _ZW_RX.sub("", s)
    s = _NBSP_RX.sub(" ", s)
    s = _QT_RX.sub('"', s)
    s = _APO_RX.sub("'", s)
    s = _PUN_DASH.sub("-", s)
    s = _DOTS_RX.sub("…", s)
    s = re.sub(r"\s+([,.:;!?])", r"\1", s)
    s = re.sub(r"([(\[«])\s+", r"\1", s)
    s = re.sub(r"\s+([)\]»])", r"\1", s)
    s = _WS_RX.sub(" ", s)
    return s.strip()

def canon_ru(s: str) -> str:
    return norm_ru(s).lower()


def canon_en(s: str) -> str:
    """
    Канонизация исходного текста для проверки стабильности.
    Теперь поддерживает CJK (китайский, японский, корейский).
    """
    s = (s or "").replace("\ufeff", "")
    
    # 1. Переводим в нижний регистр
    s = str(s).lower()
    
    # Разрешаем строку, состоящую только из знаков вопроса
    if re.fullmatch(r"[?？]+", s.strip()):
        return s.strip()
    
    # 2. Удаляем всё, что НЕ буквы (включая иероглифы) и НЕ цифры и НЕ пробелы
    # \w в Python 3 включает в себя иероглифы, умляуты и кириллицу.
    s = re.sub(r"[^\w\s]", " ", s) 
    
    # 3. Схлопываем лишние пробелы
    s = re.sub(r"\s+", " ", s).strip()
    
    # 4. (Опционально) Убираем английские артикли, если они попались отдельными словами
    # Для CJK это не повредит, так как там нет пробелов и "a" не вырежется из середины слова.
    if s:
        tokens = [t for t in s.split() if t not in ("a", "an", "the")]
        s = " ".join(tokens)
        
    return s

# ============ Стражи "текст не изменился" (экономия вызовов VLM) ============
# L0 — пиксельный диф ТОЛЬКО внутри рамок с текстом (анимация фона не мешает).
# L1 — подпись EasyOCR: строка кривая, но на одних пикселях кривая одинаково.

# Все пороги настроены АСИММЕТРИЧНО: пропустить лишний кадр к распознаванию дёшево
# (EasyOCR ~66 мс), а не показать перевод вовсе — дорого. Поэтому при сомнении
# стражи пропускают кадр дальше, а не глушат его.
_EDGE_DILATE_K = np.ones((5, 5), np.uint8)   # допуск на дрожание в 2px
L0_CHANGE_FRAC   = 0.04   # доля краёв ТЕКСТА, которую считаем изменением реплики
SIG_SAME_RATIO   = 0.94   # подписи считаются одинаковыми (для КОРОТКИХ, по строке)
# Доля общих слов, при которой подпись считается той же. Замеры на живых кадрах:
# одна реплика с разным мусором — 0.71..0.85, разные реплики — 0.00. То есть
# опасность только с одной стороны: мусор давит долю вниз. Отсюда низкий порог.
SIG_TOKEN_RATIO  = 0.55
SIG_TOKEN_MIN    = 6      # от скольких слов переходим на сравнение по словам
SIG_GROW_KEPT    = 0.95   # доля уцелевших слов, чтобы счесть это дописыванием
SIG_GROW_RATIO   = 0.85   # подпись "доросла" (эффект печатной машинки)
SIG_MAX_FAILS    = 5      # промахов VLM подряд, прежде чем бросить кадр
# Кадров подряд с неизменной подписью до вызова VLM. 1 = переводим сразу, но тогда
# первый же кадр печатающейся строки уходит в VLM огрызком ("Mai: So w"). 2 = ждём
# один лишний кадр (~200 мс при fps 5), зато обрывки не переводятся.
SIG_MIN_HITS     = 2
GATE_DEBUG       = False  # покадровый лог решений стражей (включить для отладки)


def _mask_from_boxes(shape, boxes_px, scale: float, pad_lines: float = 0.3):
    """
    Маска по строкам с текстом в координатах карты краёв.
    ВАЖНО: полосы во ВСЮ ШИРИНУ кадра, а не тесные рамки вокруг слов. Тесная рамка
    ловит только те пиксели, где текст уже есть, — и дописанное правее слово
    (эффект печатной машинки) оказывается вне маски, кадр глушится, перевод
    залипает на первом слове. Полоса режет анимацию сверху и снизу от диалога,
    но горизонтальный рост строки видит.
    None -> рамок ещё нет, считаем по всему кадру.
    """
    if not boxes_px:
        return None
    h, w = shape[:2]
    mask = np.zeros((h, w), dtype=np.uint8)
    drawn = 0
    for (bx, by, bw, bh) in boxes_px:
        pad = int(max(1, bh * scale) * pad_lines)
        y0 = max(0, int(by * scale) - pad)
        y1 = min(h, int((by + bh) * scale) + pad)
        if y1 > y0:
            cv2.rectangle(mask, (0, y0), (w, y1), 255, -1)
            drawn += 1
    return mask if drawn else None


def _mask_tight_from_boxes(shape, boxes_px, scale: float, pad: int = 4):
    """Маска строго по рамкам текста — по ней меряем, СКОЛЬКО текста в кадре."""
    if not boxes_px:
        return None
    h, w = shape[:2]
    mask = np.zeros((h, w), dtype=np.uint8)
    drawn = 0
    for (bx, by, bw, bh) in boxes_px:
        x0, y0 = max(0, int(bx * scale) - pad), max(0, int(by * scale) - pad)
        x1, y1 = min(w, int((bx + bw) * scale) + pad), min(h, int((by + bh) * scale) + pad)
        if x1 > x0 and y1 > y0:
            cv2.rectangle(mask, (x0, y0), (x1, y1), 255, -1)
            drawn += 1
    return mask if drawn else None


def _edges_changed(edges, last_edges, mask=None, ref_mask=None) -> tuple[int, int]:
    """
    Считаем края, которые ПОЯВИЛИСЬ или ПРОПАЛИ относительно прошлого кадра,
    с допуском в пару пикселей (сдвиг текста на 1px больше не лавина отличий).

    mask     — ГДЕ ищем изменения (полоса во всю ширину, чтобы видеть дописывание).
    ref_mask — по чему нормируем порог. Это разные вещи: полоса на насыщенном фоне
               набирает тысячи краёв от декораций, порог взлетает, и смена реплики
               перестаёт его перешагивать. Нормировать надо по краям САМОГО ТЕКСТА.
    Возвращает (сколько_изменилось, сколько_краёв_было_для_нормировки).
    """
    appeared = cv2.bitwise_and(edges, cv2.bitwise_not(cv2.dilate(last_edges, _EDGE_DILATE_K)))
    vanished = cv2.bitwise_and(last_edges, cv2.bitwise_not(cv2.dilate(edges, _EDGE_DILATE_K)))
    changed = cv2.bitwise_or(appeared, vanished)
    if mask is not None:
        changed = cv2.bitwise_and(changed, mask)
    rm = ref_mask if ref_mask is not None else mask
    if rm is not None:
        ref = cv2.countNonZero(cv2.bitwise_and(last_edges, rm))
    else:
        ref = cv2.countNonZero(last_edges)
    return cv2.countNonZero(changed), ref


def _boxes_signature(boxes_with_text) -> str:
    """Дешёвый отпечаток текста кадра из результата EasyOCR."""
    items = [b for b in boxes_with_text or () if len(b) >= 5 and b[4]]
    if not items:
        return ""
    # EasyOCR отдаёт боксы в нестабильном порядке — раскладываем сверху вниз,
    # слева направо. Иначе подпись прыгала бы на одинаковых кадрах, а проверка
    # "текст ещё печатается" (префикс) вообще не имела бы смысла.
    heights = sorted(int(b[3]) for b in items)
    line_h = max(1, heights[len(heights) // 2])          # медианная высота строки
    items.sort(key=lambda b: (int(b[1]) // line_h, int(b[0])))

    txt = " ".join(str(b[4]) for b in items)
    # Многоточия EasyOCR читает как "_", "~", ":" вперемешку, а "_" переживает
    # canon_en (в \w подчёркивание входит). Выпалываем этот мусор заранее,
    # иначе подпись на тексте вида "Hah... hah..." скачет от кадра к кадру.
    txt = re.sub(r"[_~]+", " ", txt)
    sig = canon_en(txt)
    # Осколки длиной в один символ — тоже следы точек, кроме настоящих слов
    trimmed = " ".join(t for t in sig.split() if len(t) > 1 or t in ("a", "i"))
    # ВАЖНО: пустая подпись означает "текста на экране нет" и гасит перевод.
    # Поэтому если после чистки не осталось ничего, а буквы всё же были —
    # отдаём неочищенный вариант. Лучше нестабильная подпись, чем потерянная реплика.
    return trimmed or sig


# Подсказки интерфейса короткие: 'wasd move' (9), 's down key' (10), 'key' (3).
# А вот повествовательная строка вида '(Melanie shakes her head.)' — это 23 символа,
# и при пороге 28 она попадала под критерий, хотя стоит ровно там же, где диалог.
UI_MAX_CHARS  = 14   # до какой длины бокс может считаться подсказкой
UI_MIN_GENS   = 2    # сколько СМЕН РЕПЛИКИ он должен пережить, чтобы им стать


UI_TEXT_RATIO = 0.80   # насколько похож текст, чтобы счесть бокс тем же самым
# Забываем по ВРЕМЕНИ, а не по кадрам: кадр стоит 200 мс на быстрой машине и
# 2.2 с на слабой, и в кадрах эта память жила от 6 секунд до минуты с лишним.
UI_FORGET_SEC = 15.0   # через сколько секунд без показа забываем бокс


def _boxes_to_text(boxes) -> str:
    """
    Склеиваем боксы EasyOCR обратно в текст с переносами строк: сверху вниз,
    внутри строки слева направо. Нужно, чтобы сплиттер увидел вертикальный
    формат "Имя \n Реплика" — он на него и рассчитан.
    """
    items = [b for b in boxes or () if len(b) >= 5 and str(b[4]).strip()]
    if not items:
        return ""
    heights = sorted(int(b[3]) for b in items)
    line_h = max(1, heights[len(heights) // 2])
    items.sort(key=lambda b: (int(b[1]) // line_h, int(b[0])))

    rows, cur, cur_row = [], [], None
    for b in items:
        row = int(b[1]) // line_h
        if cur_row is None or row == cur_row:
            cur.append(str(b[4]).strip())
        else:
            rows.append(" ".join(cur)); cur = [str(b[4]).strip()]
        cur_row = row
    if cur:
        rows.append(" ".join(cur))
    return "\n".join(rows)


def _build_solo_context(boxes, cfg, lang: str = "en") -> str:
    """
    Черновик EasyOCR -> текст со строками -> блок контекста для SOLO.
    Вся смысловая работа (лор, пол, история) живёт в dual-адаптере, рядом с
    данными; здесь только склейка боксов и защита от отсутствия импорта.
    """
    if build_solo_context is None:
        return ""
    try:
        return build_solo_context(_boxes_to_text(boxes), cfg, lang)
    except Exception as e:
        print("[SOLO-CTX] error:", e)
        return ""


def _is_known_speaker(region, text) -> bool:
    """
    Этот текст уже опознавался сплиттером как имя говорящего? Тогда это не подсказка.
    Нужно для имён, которых нет в лоре (протагонист, эпизодические персонажи):
    они такие же короткие и так же стоят на месте, и фильтр их съедал.
    """
    names = getattr(region, "known_names", None)
    if not names or not text:
        return False
    c = canon_en(str(text))
    if not c:
        return False
    if c in names:
        return True
    return any(SequenceMatcher(None, c, n).ratio() > 0.85 for n in names)


def _is_lore_character(text) -> bool:
    """Есть ли такой персонаж в базе лора (имена + пол)."""
    if not text or _get_char_info_from_name is None:
        return False
    try:
        return _get_char_info_from_name(str(text)) is not None
    except Exception:
        return False


def _track_static_ui(region, boxes) -> set:
    """
    Помечаем боксы, ведущие себя как элемент интерфейса: короткий текст, который
    не меняется на протяжении нескольких смен реплики. На позицию как таковую не
    смотрим — подсказка бывает и справа на строке, и отдельным блоком выше.
    Диалог так себя не ведёт: он меняется вместе с поколением, подсказка переживает
    их все.

    Сопоставление идёт по БЛИЗОСТИ, а не по точному ключу: бокс дрожит на пиксель,
    EasyOCR читает 'S,Down' то так, то эдак — при жёстком ключе стаж обнулялся и
    подсказка просачивалась в VLM. И решение липкое: признанный интерфейсом бокс
    таковым и остаётся, пока не исчезнет с экрана насовсем.
    Возвращает множество индексов боксов-подсказок.
    """
    gen = region.dialog_gen
    now = time.perf_counter()

    # Левый край блока реплики. Имя говорящего выровнено с телом по этой вертикали
    # (см. любой скриншот: "Mother" / Krolik / Alva стоят ровно над строкой), а
    # подсказка интерфейса — в стороне. Поэтому если в кадре есть длинная строка,
    # всё, что начинается на той же вертикали, считаем контентом.
    # Это работает без лора и без сплиттера — а они оба промахиваются на именах
    # в кавычках, где VLM читает имя как '"' и учить оказывается нечему.
    body_x = None
    for _b in boxes:
        if len(canon_en(str(_b[4]))) > UI_MAX_CHARS:
            _bx = int(_b[0])
            body_x = _bx if body_x is None else min(body_x, _bx)
    known = [e for e in (region.ui_boxes if isinstance(region.ui_boxes, list) else [])
             if "seen" in e]
    used, ui = set(), set()

    for i, b in enumerate(boxes):
        # Имя персонажа из лора — НИКОГДА не подсказка. Оно ведёт себя точно так
        # же (коротко, на месте, переживает реплики, пока говорит один и тот же
        # персонаж), и без этой брони фильтр его съедал: VLM переставал видеть имя,
        # сплиттер выдумывал имя из первого слова реплики, а фильтр боксов выкидывал
        # саму реплику. Проверка идёт до всего остального, чтобы такой бокс даже
        # не накапливал стаж.
        if _is_lore_character(b[4]) or _is_known_speaker(region, b[4]):
            continue
        # Выровнен по левому краю с телом реплики -> это часть диалога
        if body_x is not None and abs(int(b[0]) - body_x) <= max(40, int(b[3])):
            continue

        txt = canon_en(str(b[4]))[:40]
        cx, cy = b[0] + b[2] / 2.0, b[1] + b[3] / 2.0
        tol = max(40.0, float(b[3]))          # допуск по позиции — с высоту строки

        match, match_j, best_d = None, -1, None
        for j, e in enumerate(known):
            if j in used:
                continue
            d = abs(cx - e["cx"]) + abs(cy - e["cy"])
            if d > tol:
                continue
            # На коротких строках 0.80 — это разница в один символ, и соседние
            # короткие реплики ('line 2' / 'line 3') слипаются в один «постоянный»
            # бокс. Поэтому до 8 символов требуем точное совпадение.
            if len(txt) <= 8 or len(e["txt"]) <= 8:
                if txt != e["txt"]:
                    continue
            elif SequenceMatcher(None, txt, e["txt"]).ratio() < UI_TEXT_RATIO:
                continue
            if best_d is None or d < best_d:
                match, match_j, best_d = e, j, d

        if match is None:
            known.append({"txt": txt, "cx": cx, "cy": cy, "gen": gen, "seen": now, "ui": False})
            continue

        used.add(match_j)
        match["cx"], match["cy"], match["seen"] = cx, cy, now
        if len(txt) <= UI_MAX_CHARS and (gen - match["gen"]) >= UI_MIN_GENS:
            match["ui"] = True
        if match["ui"]:
            ui.add(i)

    region.ui_boxes = [e for e in known if (now - e["seen"]) <= UI_FORGET_SEC]
    return ui


def _paint_out_boxes(frame, boxes, pad: int = 3):
    """
    Замазываем боксы цветом окружающего фона, чтобы VLM их вообще не увидел.
    Фильтрации боксов мало: в VLM уходит КАРТИНКА региона целиком, и подсказку
    он прочитает вместе с репликой, как бы мы боксы ни отбирали.
    """
    if not boxes:
        return frame
    out = frame.copy()
    h, w = out.shape[:2]
    for (bx, by, bw, bh) in boxes:
        x0, y0 = max(0, int(bx) - pad), max(0, int(by) - pad)
        x1, y1 = min(w, int(bx + bw) + pad), min(h, int(by + bh) + pad)
        if x1 <= x0 or y1 <= y0:
            continue
        ring = []
        if y0 - 4 >= 0:  ring.append(out[y0 - 4:y0, x0:x1].reshape(-1, 3))
        if y1 + 4 <= h:  ring.append(out[y1:y1 + 4, x0:x1].reshape(-1, 3))
        col = np.median(np.vstack(ring), axis=0) if ring else np.zeros(3)
        out[y0:y1, x0:x1] = col.astype(np.uint8)
    return out


BLOCK_GAP_LINES = 1.2   # разрыв (в высотах строки), после которого начинается новый блок


def _cluster_boxes(boxes, gap_lines: float = BLOCK_GAP_LINES) -> list:
    """
    Разбиваем боксы на блоки по вертикали.

    Допуск берётся от МЕДИАННОЙ высоты бокса, а не от максимума пары, как в
    старой построчной склейке (`max(h, last_h) * 0.5`). Разница принципиальная:
    один аномально высокий бокс с фона раздувал допуск и затягивал в одну
    группу имя вместе с репликой — после чего эвристика «неймплейт стоит один
    в строке» не срабатывала, имя выживало и перевод уезжал на него.
    Медиана к одиночному выбросу нечувствительна.
    """
    items = [b for b in (boxes or ()) if len(b) >= 4]
    if len(items) <= 1:
        return [list(items)] if items else []

    heights = sorted(int(b[3]) for b in items)
    line_h = max(1, heights[len(heights) // 2])

    # Ужимаем каждый бокс до ПОЛОСКИ высотой в медианную строку вокруг его центра.
    # Без этого высокий бокс своим нижним краем дотягивается до следующего блока
    # и перекидывает мостик через разрыв — склеивая имя с репликой или фоновый
    # глиф с текстом. Настоящая геометрия при этом не меняется: полоски нужны
    # только чтобы решить, кто с кем в одной группе.
    def _strip(b):
        cy = int(b[1]) + int(b[3]) / 2.0
        return cy - line_h / 2.0, cy + line_h / 2.0

    items.sort(key=lambda b: _strip(b)[0])
    blocks = [[items[0]]]
    bottom = _strip(items[0])[1]
    for b in items[1:]:
        top, bot = _strip(b)
        if top - bottom <= line_h * gap_lines:
            blocks[-1].append(b)
            bottom = max(bottom, bot)
        else:
            blocks.append([b])
            bottom = bot
    return blocks


def _block_weight(block) -> int:
    """Вес блока — сколько в нём букв и цифр. Диалог тяжелее любого фонового мусора."""
    n = 0
    for b in block:
        if len(b) >= 5:
            n += len(re.sub(r"[^\w]", "", str(b[4])))
    if n:
        return n
    # После фильтра остаются голые координаты без текста — тогда меряем площадью.
    return sum(max(0, int(b[2])) * max(0, int(b[3])) for b in block)


def _dominant_block(boxes) -> list:
    """
    Блок с наибольшим объёмом текста. Это и есть диалог: фоновые глифы и
    декорации дают короткие обрывки, реплика — длинную связную массу.
    """
    blocks = _cluster_boxes(boxes)
    if not blocks:
        return []
    if len(blocks) == 1:
        return blocks[0]
    return max(blocks, key=_block_weight)


def _sig_overlap(a: str, b: str) -> float:
    """Доля общих слов — только для показа в логе."""
    ta, tb = set(a.split()), set(b.split())
    if not ta or not tb:
        return 0.0
    return len(ta & tb) / max(len(ta), len(tb))


def _sig_same(a: str, b: str) -> bool:
    """
    Одна и та же реплика на экране?

    Сравниваем по МНОЖЕСТВАМ СЛОВ, а не по строке целиком. Причина: на
    анимированном фоне (светящиеся глифы, узоры) EasyOCR подмешивает в подпись
    мусорные слова, и они каждый кадр разные. Строковое сравнение такой мусор
    сдвигает сильно — на реальном кадре соседние кадры ОДНОЙ реплики давали
    0.88-0.90 при пороге 0.94, то есть подпись не стабилизировалась никогда и
    перевод не появлялся вовсе. По словам те же кадры дают 0.77-0.82, а разные
    реплики — 0.00. Запас между «то же» и «другое» получается огромный.

    Короткие подписи сравниваем по-старому: там пара слов разницы это уже
    другая реплика ('да' против 'да нет'), и множества слишком грубы.
    """
    ta, tb = set(a.split()), set(b.split())
    if not ta or not tb:
        return a == b
    if max(len(ta), len(tb)) < SIG_TOKEN_MIN:
        return SequenceMatcher(None, a, b).ratio() > SIG_SAME_RATIO
    return len(ta & tb) / max(len(ta), len(tb)) >= SIG_TOKEN_RATIO


def _sig_is_growing(prev_sig: str, sig: str) -> bool:
    """
    Текст ещё печатается: к прежним словам добавились новые, а прежние никуда
    не делись. Проверка «новая подпись начинается со старой» тут не годится —
    мусор с фона сидит в начале строки и ломает префикс, а на длинной реплике
    нестрогое сравнение головы давало ложный «рост» просто потому, что основная
    масса текста совпадает.
    """
    tp, ts = set(prev_sig.split()), set(sig.split())
    if not tp or len(ts) <= len(tp):
        return False
    kept = len(tp & ts) / len(tp)
    # Требуем, чтобы уцелели ПОЧТИ ВСЕ прежние слова: при дописывании так и есть,
    # а при мусорном шуме часть слов пропадает и рост не засчитывается.
    return kept >= SIG_GROW_KEPT and len(ts - tp) >= 1


# Regex для определения строк, которые выглядят как номера комнат, таймеры и т.п.
# Используется для защиты от ошибочного принятия за имена.
_RE_NUMERIC_LIKE = re.compile(r"^(?:Room|Level|Floor|Timer|Stage|Chapter|Part)\s*[\d\s\:\-\.]+$|^[\d\s\:\-\.]+$", re.IGNORECASE)


def safe_split_name_and_body(en_full: str, lang: str = "en") -> tuple[str|None, str]:
    """Безопасная обертка для разделения имени и диалога, защищающая от потери текста."""
    if not en_full: return None, ""
    splitter = globals().get("_split_name_and_body")
    if not splitter: return None, en_full
    try:
        try:
            nm, bd = splitter(en_full, lang)
        except TypeError:
            nm, bd = splitter(en_full) # fallback если аргумент 1
            
        en_chars = len(re.sub(r"[^\w]", "", en_full))
        bd_chars = len(re.sub(r"[^\w]", "", bd)) if bd else 0
        nm_chars = len(re.sub(r"[^\w]", "", nm)) if nm else 0
        
        # Если сплиттер выкинул значимую часть текста (потеряно больше 4 букв)
        if en_chars > (nm_chars + bd_chars + 4):
            # Попытка спасти ситуацию: если имя определено, а тело потерялось,
            # попробуем вырезать имя из исходного текста
            if nm:
                idx = en_full.find(nm)
                if idx != -1:
                    rescued_bd = en_full[idx + len(nm):].strip()
                    # Убираем возможные разделители после имени (двоеточия, тире, переносы)
                    rescued_bd = re.sub(r"^[:\-\n\s]+", "", rescued_bd).strip()
                    rescued_bd_chars = len(re.sub(r"[^\w]", "", rescued_bd))
                    if en_chars <= (nm_chars + rescued_bd_chars + 4):
                        print(f"[SPLITTER-FIX] Rescued bad split. Nm='{nm}', Bd='{rescued_bd}'")
                        return nm, rescued_bd

            print(f"[SPLITTER-FIX] Rejected bad split. Full='{en_full}', Nm='{nm}', Bd='{bd}'")
            return None, en_full
            
        return nm, bd
    except Exception as e:
        return None, en_full


def detect_text_boxes(frame_bgr: np.ndarray, lang_code: str = "en") -> list[tuple[int, int, int, int, str]]:
    """
    Детектор прямоугольников с текстом на EasyOCR.
    Возвращает список (x, y, w, h, text) в пикселях.
    """
    if frame_bgr is None or frame_bgr.size == 0:
        return []

    h, w = frame_bgr.shape[:2]
    if h < 10 or w < 10:
        return []

    # --- ПЕРЕДАЕМ ЯЗЫК СЮДА ---
    reader = get_easyocr_reader(lang_code)
    # --------------------------
    
    if reader is None:
        return []

    try:
        # EasyOCR ожидает RGB
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)

        # --- НОВОЕ: уменьшаем картинку перед EasyOCR ---
        # Масштаб 0.7–0.8 обычно сильно снижает нагрузку без потери качества для субтитров.
        SCALE = 1.0

        # Не сжимаем, если картинка и так маленькая (чтобы не убить мелкий текст в манге)
        if SCALE < 1.0 and (w > 600 or h > 600):
            small_w = max(1, int(w * SCALE))
            small_h = max(1, int(h * SCALE))
            # INTER_LINEAR быстрее и достаточен для детекции боксов
            rgb_small = cv2.resize(rgb, (small_w, small_h), interpolation=cv2.INTER_LINEAR)
            used_rgb = rgb_small
            inv_scale = 1.0 / SCALE
        else:
            used_rgb = rgb
            inv_scale = 1.0

        # detail=1 -> bbox + text + conf, paragraph=False -> отдельные строки.
        # Ридер общий с областями-документами, они читают из своих потоков — по очереди.
        with fullscreen_overlay.OCR_LOCK:
            results = reader.readtext(
                used_rgb,
                detail=1,
                paragraph=False,
            )

        boxes: list[tuple[int, int, int, int, str]] = []
        # отсечём совсем мелкий шум: ~0.3% площади региона
        min_area = (w * h) * 0.003

        for res in results:
            # формат результата: (bbox, text, conf) или [bbox, text, conf]
            if not res or len(res) < 2:
                continue

            bbox = res[0]
            text = str(res[1] or "").strip()
            if not text:
                continue

            # bbox пришёл в координатах уменьшенного изображения → растягиваем обратно
            xs = [p[0] * inv_scale for p in bbox]
            ys = [p[1] * inv_scale for p in bbox]
            x0, y0 = min(xs), min(ys)
            x1, y1 = max(xs), max(ys)
            bw, bh = x1 - x0, y1 - y0

            if bw < 5 or bh < 5:
                continue

            area = bw * bh
            if area < min_area:
                continue

            aspect = bw / float(bh) if bh > 0 else 999.0
            if aspect < 0.5 and bw < w * 0.4:
                continue

            boxes.append((int(x0), int(y0), int(bw), int(bh), text))

        return boxes

    except Exception as e:
        print("[OCR-BOXES] detect_text_boxes_easyocr error:", e)
        return []

def _filter_boxes_by_llm_text(
    boxes_with_text: list[tuple[int, int, int, int, str]],
    en_full: str,
) -> list[tuple[int, int, int, int]]:
    if not boxes_with_text:
        return []

    # --- Внутренняя функция нормализации (мягкая, оставляет артикли) ---
    def _norm(s):
        if not s: return ""
        s = str(s).lower()
        # FIX: Заменяем апострофы и кавычки на пробел перед удалением спецсимволов
        s = re.sub(r"['\"`’‘“”«»]", " ", s)
        # Оставляем буквы, цифры, пробелы. Убираем мусор.
        s = re.sub(r"[^\w\s]", " ", s)
        s = re.sub(r"\s+", " ", s).strip()
        return s

    # 1. Разделяем LLM-текст на Имя и Тело
    name_line, body = safe_split_name_and_body(en_full)

    if not body or not body.strip():
        body = en_full
        name_line = None

    # [DEBUG] Логируем, что мы вообще ищем
    print(f"[BOX-DBG] LLM Split -> Name: {repr(name_line)}, Body len: {len(body) if body else 0}")

    name_c = _norm(name_line)
    body_c = _norm(body) if body else _norm(en_full)

    # 2. Сортируем боксы и разбиваем на строки (Rows)
    boxes_with_text.sort(key=lambda b: b[1]) # Сортировка по Y

    rows = []
    if boxes_with_text:
        curr_row = [boxes_with_text[0]]
        last_y = boxes_with_text[0][1]
        last_h = boxes_with_text[0][3]
        
        for b in boxes_with_text[1:]:
            y, h = b[1], b[3]
            if abs(y - last_y) < max(h, last_h) * 0.5:
                curr_row.append(b)
            else:
                curr_row.sort(key=lambda box: box[0])
                rows.append(curr_row)
                curr_row = [b]
                last_y = y
                last_h = h
        curr_row.sort(key=lambda box: box[0])
        rows.append(curr_row)

    print(f"[BOX-DBG] OCR clustered into {len(rows)} rows.")

    # 3. Фильтруем боксы индивидуально
    good_boxes = []
    name_skipped_count = 0
    
    for r_idx, row in enumerate(rows):
        boxes_to_keep_in_row = []
        is_top_row = (r_idx == 0)
        for b_idx, box in enumerate(row):
            txt = box[4]
            # Фильтр мусорных боксов.
            # Если в боксе нет ни одной буквы или цифры, это мусор (например, "|||").
            if not re.search(r'[a-zA-Zа-яА-Я0-9]', txt):
                print(f"[BOX-DBG] Filtering out pure symbol box: '{txt}'")
                continue

            t_c = _norm(txt)
            
            is_name_box = False
            # 1. Проверка на ИМЯ (Name)
            if name_line:
                # Прямое совпадение сырого текста (полезно для мусора вроде "||...")
                txt_s = txt.strip()
                if txt_s and txt_s in name_line:
                    if is_top_row or len(txt_s) > 2:
                        is_name_box = True

            if name_c and not is_name_box:
                ratio_name = SequenceMatcher(None, t_c, name_c).ratio()
                # Умный порог: для коротких имен (Taki) требуем больше совпадений, чтобы не "съедало" слова вроде Thank
                threshold = 0.6 if len(name_c) >= 6 else 0.75
                # «Имя внутри текста рамки» считается табличкой, только если рамка короткая
                # ("IIl Leva", "Soppo:"). Когда имя стоит в одной строке с репликой
                # ("Robella:(Extreme cold confirmed…") или персонаж называет себя сам, рамка —
                # это реплика: раньше её выбрасывало, и перевод уезжал к остатку строки.
                name_inside = name_c in t_c and len(name_c) >= 2 and len(t_c) <= len(name_c) * 2 + 4
                if ratio_name > threshold or (t_c and t_c in name_c and len(t_c) >= 2) or name_inside:
                    is_name_box = True
                elif _RE_MYSTERY.fullmatch(txt) and _RE_MYSTERY.fullmatch(name_line or ""):
                    is_name_box = True

            # Структурные эвристики (работают независимо от того, нашла ли LLM имя!)
            if is_top_row and not is_name_box:
                # Эвристика 1: Испорченный неймплейт (когда LLM нашла имя, но текст бокса не совпал с body)
                if name_line:
                    if len(txt.split()) <= 4:
                        s_check = SequenceMatcher(None, t_c, body_c)
                        m_check = s_check.find_longest_match(0, len(t_c), 0, len(body_c))
                        if m_check.size < len(t_c) * 0.4 and t_c not in body_c:
                            is_name_box = True
                            
                # Эвристика №2: LLM вообще не нашел имя (например, нет двоеточия), 
                # но физически бокс выглядит как классический неймплейт:
                # первая строка, стоит один, 1-3 слова с заглавной буквы, без пунктуации.
                if not is_name_box and not name_line and len(row) == 1 and len(rows) > 1:
                    txt_core = re.sub(r"^[.…\s\|]+", "", txt).strip()
                    if txt_core:
                        tokens = txt_core.split()
                        if 1 <= len(tokens) <= 3 and not re.search(r"[.,!?;:]", txt_core):
                            if all(t[0].isupper() or t[0].isdigit() for t in tokens if t):
                                if len(body_c) > len(t_c) + 3:
                                    print(f"[BOX-DBG] LLM missed name. Structurally '{txt}' is a nameplate.")
                                    is_name_box = True

            if is_name_box:
                print(f"[BOX-DBG] Skipping name box: '{txt}'")
                name_skipped_count += 1
                continue

            # 2. Проверка на ТЕКСТ (Body)
            matched_chars = 0
            total_chars = len(t_c)
            keep_box = False # По умолчанию считаем, что бокс невалиден
            
            # Если в боксе только знаки препинания (...)
            if not t_c:
                raw_body_text = body if body else en_full
                if raw_body_text:
                    box_punct = re.sub(r"[^\.…?!]", "", txt)
                    if box_punct and box_punct in raw_body_text:
                        matched_chars = len(txt.strip())
                        total_chars = matched_chars # Для этого случая считаем совпадение 100%
            else:
                # Если текст бокса есть в ответе LLM
                if t_c in body_c or body_c in t_c:
                    matched_chars = len(t_c)
                else:
                    # Частичное совпадение (порог 0.5)
                    s = SequenceMatcher(None, t_c, body_c, autojunk=False)
                    m = s.find_longest_match(0, len(t_c), 0, len(body_c))
                    if m.size > len(t_c) * 0.4:
                        matched_chars = m.size
                    else:
                        # Одного длинного куска нет, но рамка может совпадать с репликой по
                        # частям: EasyOCR читает "!" как "l" ("Mel Mel What about me?l Kalin"),
                        # и пара таких букв режет совпадение на куски короче 40%. Рамку реплики
                        # тогда выбрасывало, а перевод уезжал к оставшейся — на середину строки.
                        # Считаем сумму кусков от трёх букв; у мусора интерфейса она мала.
                        covered = sum(b.size for b in s.get_matching_blocks() if b.size >= 3)
                        if covered > len(t_c) * 0.6:
                            matched_chars = covered
            
            # Более строгая логика для коротких боксов, чтобы отсечь шум типа "I..."
            if total_chars > 0:
                ratio = matched_chars / total_chars
                # Для длинных боксов достаточно совпадения > 40%
                if ratio > 0.4:
                    keep_box = True
                # Для коротких (1-3 символа) требуем почти идеального совпадения
                elif total_chars < 4 and ratio > 0.8:
                    keep_box = True

            # --- АНТИ-ФАНТОМ (Убийца мусорных боксов возле имени) ---
            # Если бокс выжил, но находится на первой строке (рядом с именем) и LLM нашла имя:
            if keep_box and is_top_row and name_line and not is_name_box:
                if not t_c:
                    print(f"[BOX-DBG] Phantom box killer: dropping pure symbol box '{txt}' on name row.")
                    keep_box = False
                elif len(t_c) < 4:
                    if len(t_c) <= len(txt.strip()) / 2.0:
                        print(f"[BOX-DBG] Phantom box killer: dropping mostly-symbol garbage '{txt}' on name row.")
                        keep_box = False
                    elif len(t_c) == 1:
                        print(f"[BOX-DBG] Phantom box killer: dropping single-letter garbage '{txt}' on name row.")
                        keep_box = False
            
            if keep_box:
                boxes_to_keep_in_row.append(box)
            else:
                print(f"[BOX-DBG] Filtering out noise/name box: '{txt}' (match {matched_chars}/{total_chars})")

        for box in boxes_to_keep_in_row:
            good_boxes.append((int(box[0]), int(box[1]), int(box[2]), int(box[3])))

    print(f"[BOX-DBG] Total good boxes: {len(good_boxes)} / {len(boxes_with_text)}")

    # FALLBACK
    if not good_boxes and boxes_with_text and en_full:
        print(f"[BOXES-FIX] Filter removed all boxes! Fallback triggered.")
        fallback_boxes = []
        for r_idx, row in enumerate(rows):
            for b_idx, box in enumerate(row):
                if name_skipped_count > 0 and r_idx == 0:
                    continue
                fallback_boxes.append((box[0], box[1], box[2], box[3]))
        
        if fallback_boxes:
            return fallback_boxes

        # Раньше тут возвращался пустой список — и оригинал оставался НЕ ЗАКРЫТ.
        # Это худший из исходов: под переводом просвечивает английский текст.
        # Случается, когда сплиттер ошибочно принял всю реплику за имя
        # ("Hm? Ah. Sure..." -> имя "Hm?") и фильтр выкинул единственный бокс.
        # Лучше закрыть лишнее, чем не закрыть нужное. Исключаем только боксы,
        # ЦЕЛИКОМ совпавшие с именем — это одинокая табличка с именем персонажа,
        # её закрывать незачем.
        rescued = [(int(b[0]), int(b[1]), int(b[2]), int(b[3]))
                   for b in boxes_with_text
                   if not (name_c and _norm(str(b[4])) == name_c)]
        print(f"[BOXES-FIX] Fallback: возвращаю все боксы "
              f"({len(rescued)} / {len(boxes_with_text)})")
        return rescued

    return good_boxes

def _bgr_to_png_b64(img, max_side: int = 1400) -> str:
    h, w = img.shape[:2]
    if max(h, w) > max_side:
        scale = max_side/float(max(h, w))
        img = cv2.resize(img, (int(w*scale), int(h*scale)), interpolation=cv2.INTER_AREA)
    ok, enc = cv2.imencode(".png", img, [cv2.IMWRITE_PNG_COMPRESSION, 1])
    if not ok: return ""
    return base64.b64encode(enc).decode("ascii")

#====================== Загрузчик =======================

class DownloadWorker(QThread):
    progress = Signal(int)         # %
    status   = Signal(str)         # текст статуса
    done     = Signal(bool, str)   # ok, msg

    def __init__(self, url: str, dest_path: str, chunk: int = 1<<20):
        super().__init__()
        self.url = url
        self.dest_path = dest_path
        self.chunk = chunk
        self._cancel = False

    def cancel(self):
        self._cancel = True

    def run(self):
        try:
            self.status.emit("Запрос...")
            with requests.get(self.url, stream=True, timeout=60) as r:
                r.raise_for_status()
                total = int(r.headers.get("Content-Length") or 0)
                tmp = self.dest_path + ".part"
                got = 0
                with open(tmp, "wb") as f:
                    for ch in r.iter_content(chunk_size=self.chunk):
                        if self._cancel:
                            break
                        if ch:
                            f.write(ch)
                            got += len(ch)
                            if total:
                                self.progress.emit(int(got * 100 / total))
                # Удаляем недокачанное уже ПОСЛЕ закрытия файла: Windows не даёт
                # удалить открытый файл, и .part раньше оставался лежать в папке.
                if self._cancel:
                    self.status.emit("Отменено")
                    os.remove(tmp)
                    self.done.emit(False, "Отменено")
                    return
                os.replace(tmp, self.dest_path)
            self.progress.emit(100)
            self.done.emit(True, "Готово")
        except Exception as e:
            self.done.emit(False, f"Ошибка: {e}")

#==================== Свои модели: что лежит в папке помимо каталога =========================

_GGUF_NUM = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "?", 10: "Q", 11: "q", 12: "d"}
_GGUF_CACHE: dict = {}


def read_gguf_info(path: str) -> dict:
    """Читает из GGUF только заголовок: что это за файл, семейство, название, размерность.
    Веса не трогает. Результат кэшируется по пути, времени правки и размеру."""
    import struct
    st = os.stat(path)
    key = (path, st.st_mtime_ns, st.st_size)
    if key in _GGUF_CACHE:
        return _GGUF_CACHE[key]

    info = {"type": "", "arch": "", "name": "", "size_label": "", "emb": 0, "proj": 0, "projector": ""}
    with open(path, "rb") as f:
        def num(fmt):
            return struct.unpack("<" + fmt, f.read(struct.calcsize("<" + fmt)))[0]

        def text():
            n = num("Q")
            if n > (1 << 24):
                raise ValueError("повреждённый заголовок")
            return f.read(n).decode("utf-8", "replace")

        def value(t):
            if t in _GGUF_NUM:
                return num(_GGUF_NUM[t])
            if t == 8:
                return text()
            if t == 9:
                et = num("I"); n = num("Q")
                if et in _GGUF_NUM:      # числовой массив пропускаем не читая
                    f.seek(struct.calcsize("<" + _GGUF_NUM[et]) * n, 1)
                else:
                    for _ in range(n):
                        value(et)
                return None
            raise ValueError(f"неизвестный тип поля {t}")

        if f.read(4) != b"GGUF":
            raise ValueError("это не GGUF")
        num("I"); num("Q")
        for _ in range(num("Q")):
            k = text()
            # Дальше идёт словарь токенизатора на сотни тысяч строк — нам он не нужен,
            # а всё интересное в файле записано до него.
            if k.startswith("tokenizer."):
                break
            v = value(num("I"))
            if k == "general.type": info["type"] = str(v)
            elif k == "general.architecture": info["arch"] = str(v)
            elif k == "general.name": info["name"] = str(v)
            elif k == "general.size_label": info["size_label"] = str(v)
            elif k.endswith(".embedding_length") and not k.startswith("clip."): info["emb"] = int(v)
            elif k in ("clip.vision.projection_dim", "clip.projection_dim"): info["proj"] = int(v)
            elif k in ("clip.projector_type", "clip.vision.projector_type"): info["projector"] = str(v)

    _GGUF_CACHE[key] = info
    return info


_RE_FILE_PARAMS = re.compile(r"(?<![A-Za-z0-9])(E?\d+(?:\.\d+)?B(?:-A\d+B)?)(?![A-Za-z0-9])", re.I)
# после квантования допускается пометка в скобках: "…-Q4_K_M(MTP).gguf"
_RE_FILE_QUANT = re.compile(r"[-._]((?:UD-)?I?Q\d[A-Za-z0-9_]*|B?FP?16|F32)\s*(?:\([^)]*\))?\.gguf$", re.I)
_RE_DRAFT_WORD = re.compile(r"(?<![a-z])(assistant|drafter|draft|mtp)(?![a-z])")
_DRAFT_MAX_BYTES = int(1.5 * 1024 ** 3)   # драфт — маленький файл; модель с "MTP" в имени сюда не попадёт


def _looks_like_draft(path: str) -> bool:
    """Файл ускорителя: маленький и либо назван как драфт, либо сам говорит, что он assistant."""
    try:
        if os.path.getsize(path) >= _DRAFT_MAX_BYTES:
            return False
        # "(MTP)" — пометка на модели со встроенным ускорителем, а не признак файла-драфта
        if _RE_DRAFT_WORD.search(os.path.basename(path).lower().replace("(mtp)", "")):
            return True
        return read_gguf_info(path)["arch"].endswith("assistant")
    except Exception as e:
        print(f"[ModelHub] {os.path.basename(path)}: не удалось проверить, драфт ли это ({e})")
        return False


def _fmt_file_size(n: int) -> str:
    gb = n / (1024 ** 3)
    return f"~{n / (1024 ** 2):.0f} MB" if gb < 1.0 else f"~{gb:.1f} GB"


def build_local_presets(folder: str, presets: list) -> list:
    """Файлы .gguf из папки, которых нет в каталоге, в том же виде, что и строки каталога.
    Всё, что можно, берётся из самого файла; остальное — из его имени."""
    if not folder or not os.path.isdir(folder):
        return []

    catalog = set()
    for p in presets:
        for q in (p.get("quants") or {}).values():
            catalog.add(str(q.get("filename", "")).lower())
        for k in ("mmproj", "draft"):
            catalog.add(str((p.get(k) or {}).get("filename", "")).lower())

    files = []
    for name in sorted(os.listdir(folder)):
        if not name.lower().endswith(".gguf"):
            continue
        path = os.path.join(folder, name)
        size = os.path.getsize(path)
        try:
            info = read_gguf_info(path)
        except Exception as e:
            # Битый или недокачанный файл: показываем его как есть, чтобы можно было удалить
            print(f"[ModelHub] {name}: заголовок не прочитан ({e})")
            info = {"type": "", "arch": "", "name": "", "size_label": "", "emb": 0, "proj": 0, "projector": ""}

        low = name.lower()
        arch = info["arch"]
        # Семейство: у модели — архитектура без цифр ("gemma4" -> "gemma"); у глаз архитектура
        # всегда "clip", поэтому берём первое слово названия
        # У глаз названия в файле может не быть вовсе (старые сборки) — тогда берём тип проектора
        # ("gemma3", "gemma4v", "qwen3vl_merger"). Из имени файла семейство не выводим: по
        # "mmproj-model-f16.gguf" получалось семейство "model", и глаза не подходили ни к чему.
        src = arch if arch and arch != "clip" else (info["name"] or info["projector"])
        fam = re.match(r"([A-Za-z]+)[\s\-_]*(\d+(?:\.\d+)?)?", src.strip())
        family = fam.group(1).lower() if fam else ""
        # Поколение: "gemma3" / "Gemma 4 E4B It" / "Qwen3.5 9B" -> "3" / "4" / "35".
        # Без него глаза от Gemma 4 считались подходящими к Gemma 3: ширина у них одинаковая.
        gen = (fam.group(2) or "").replace(".", "") if fam else ""

        pm = _RE_FILE_PARAMS.search(name)
        qm = _RE_FILE_QUANT.search(name)
        if info["type"] == "mmproj" or "mmproj" in low:
            kind = "mmproj"
        elif _looks_like_draft(path):
            kind = "draft"
        else:
            kind = "model"

        files.append({
            "kind": kind, "filename": name, "own": low not in catalog, "family": family, "gen": gen,
            "params": pm.group(1).upper() if pm else (info["size_label"] or "-"),
            "quant": qm.group(1).upper() if qm else "-",
            "size": _fmt_file_size(size), "title": info["name"], "emb": info["emb"], "proj": info["proj"],
        })

    def entry(fi):
        return {"size": fi["size"], "url": "", "filename": fi["filename"], "own": fi["own"]}

    def same_family(a, b):
        # неизвестное (пустое) совпадает с чем угодно: лучше показать лишнее, чем спрятать нужное
        if a["family"] and b["family"] and a["family"] != b["family"]:
            return False
        # поколение сравниваем по началу: у Qwen 3.5 проектор называется "qwen3vl", а модель "qwen35"
        ga, gb = a["gen"], b["gen"]
        return not ga or not gb or ga.startswith(gb) or gb.startswith(ga)

    out, attached = [], set()
    for m in (x for x in files if x["kind"] == "model" and x["own"]):
        # Глаза подходят, если ширина проектора равна ширине модели (и семейство то же)
        eyes = [e for e in files if e["kind"] == "mmproj" and e["proj"] and e["proj"] == m["emb"] and same_family(e, m)]
        # Ускоритель — только по названию: то же семейство и тот же размер ("12B", "26B-A4B")
        drafts = [d for d in files if d["kind"] == "draft" and m["params"] != "-"
                  and d["params"] == m["params"] and same_family(d, m)]
        own_eyes = next((e for e in eyes if e["own"]), None)
        own_draft = next((d for d in drafts if d["own"]), None)
        attached.update(x["filename"] for x in (own_eyes, own_draft) if x)
        out.append({
            "name": m["filename"][:-5], "creator": m["family"].capitalize() or "-", "params": m["params"],
            "type": "LLM / Text/ OCR/ VLM" if eyes else "LLM / Text", "note": "", "local": True,
            "title": m["title"],
            # "(MTP)" в имени файла — пометка владельца: ускоритель встроен в саму модель
            "mtp": "(mtp)" in m["filename"].lower(),
            "draft_files": [d["filename"] for d in drafts],
            "quants": {m["quant"]: entry(m)},
            "mmproj": entry(own_eyes) if own_eyes else None,
            "draft": entry(own_draft) if own_draft else None,
            "mmproj_text": ", ".join(f"{e['filename']} ({e['size']})" for e in eyes) or "подходящих в папке нет",
            "draft_text": ", ".join(f"{d['filename']} ({d['size']})" for d in drafts) or "подходящего в папке нет",
        })

    # Свои глаза и драфты, не привязанные ни к одной своей модели, — отдельными строками,
    # иначе их было бы не удалить
    for x in files:
        if x["own"] and x["kind"] != "model" and x["filename"] not in attached:
            out.append({
                "name": x["filename"][:-5], "creator": x["family"].capitalize() or "-", "params": x["params"],
                "type": "Глаза (mmproj)" if x["kind"] == "mmproj" else "Ускоритель (драфт)", "note": "",
                "local": True, "title": x["title"], "quants": {x["quant"]: entry(x)},
                "mmproj": None, "draft": None, "mmproj_text": "—", "draft_text": "—",
            })
    return out


_HUB_GROUP_ROLE = Qt.UserRole + 1    # 0/None — каталог, 1 — заголовок раздела, 2 — свои файлы


class _HubItem(QTreeWidgetItem):
    """Строка списка моделей. Свои файлы всегда остаются ниже каталога, как бы ни сортировали."""

    def __lt__(self, other):
        tree = self.treeWidget()
        col = tree.sortColumn() if tree is not None else 0
        ga = self.data(0, _HUB_GROUP_ROLE) or 0
        gb = other.data(0, _HUB_GROUP_ROLE) or 0
        if ga != gb:
            asc = tree is None or tree.header().sortIndicatorOrder() == Qt.AscendingOrder
            return ga < gb if asc else ga > gb
        return self.text(col).lower() < other.text(col).lower()

#==================== Окно загрузчика =========================

class ModelHubDialog(QDialog):
    def __init__(self, parent=None, default_models_dir:str=""):
        super().__init__(parent)
        self.setWindowTitle("Скачать модели (GGUF / mmproj)")
        self.setModal(True)
        self.resize(1260, 520)

        self.default_dir = default_models_dir or str((BASE_DIR / "models" / "llm").resolve())
        os.makedirs(self.default_dir, exist_ok=True)

        lay = QVBoxLayout(self)

        # --- БЛОК ФИЛЬТРОВ ---
        filter_layout = QHBoxLayout()
        
        self.cbFilterCreator = QComboBox()
        self.cbFilterParams = QComboBox()
        self.cbFilterQuant = QComboBox()
        self.cbFilterType = QComboBox()

        for cb in (self.cbFilterCreator, self.cbFilterParams, self.cbFilterQuant, self.cbFilterType):
            cb.currentIndexChanged.connect(self._apply_filters)

        filter_layout.addWidget(QLabel("Производитель:"))
        filter_layout.addWidget(self.cbFilterCreator)
        filter_layout.addSpacing(10)
        filter_layout.addWidget(QLabel("Параметры:"))
        filter_layout.addWidget(self.cbFilterParams)
        filter_layout.addSpacing(10)
        filter_layout.addWidget(QLabel("Квантование:"))
        filter_layout.addWidget(self.cbFilterQuant)
        filter_layout.addSpacing(10)
        filter_layout.addWidget(QLabel("Тип:"))
        filter_layout.addWidget(self.cbFilterType)
        filter_layout.addStretch()
        
        lay.addLayout(filter_layout)

        # --- ОСНОВНОЙ БЛОК: СПИСОК + ОПИСАНИЕ ---
        from PySide6.QtWidgets import QSplitter, QTextBrowser, QWidget
        splitter = QSplitter(Qt.Horizontal)
        
        self.tree = QTreeWidget()
        self.tree.setHeaderLabels(["Название", "Размер"])
        self.tree.setSortingEnabled(True)
        splitter.addWidget(self.tree)
        
        right_widget = QWidget()
        right_lay = QVBoxLayout(right_widget)
        right_lay.setContentsMargins(0, 0, 0, 0)
        
        self.descPanel = QTextBrowser()
        self.descPanel.setOpenExternalLinks(True)
        self.descPanel.setHtml("<h3 style='text-align:center;'><br><br>Выберите модель для просмотра описания</h3>")
        right_lay.addWidget(self.descPanel, 1)
        
        self.quantLay = QHBoxLayout()
        self.quantLay.addWidget(QLabel("Выбор квантования:"))
        self.cbItemQuant = QComboBox()
        self.cbItemQuant.setSizeAdjustPolicy(QComboBox.AdjustToContents)
        self.cbItemQuant.setMinimumWidth(250)
        self.cbItemQuant.currentIndexChanged.connect(self._on_quant_changed)
        self.quantLay.addWidget(self.cbItemQuant)
        self.quantLay.addStretch()
        right_lay.addLayout(self.quantLay)
        
        # Скрыть выбор квантования пока модель не выбрана
        self.cbItemQuant.setVisible(False)
        self.quantLay.itemAt(0).widget().setVisible(False)

        splitter.addWidget(right_widget)
        splitter.setSizes([600, 600])
        lay.addWidget(splitter, 1)

        # --- Загружаем пресеты из JSON ---
        presets = []
        json_path = BASE_DIR / "assets" / "models.JSON"
        if not json_path.exists():
            json_path = BASE_DIR / "assets" / "models.json"
            
        try:
            if json_path.exists():
                with open(json_path, "r", encoding="utf-8") as f:
                    presets = json.load(f)
            else:
                print(f"[ModelHub] Файл списка моделей не найден: {json_path}")
        except Exception as e:
            print(f"[ModelHub] Ошибка чтения файла моделей {json_path}: {e}")

        self._presets = presets
        
        creators = set()
        params = set()
        quants = set()
        types = set()
        
        for p in presets:
            creators.add(p.get("creator", "-"))
            params.add(p.get("params", "-"))
            types.add(p.get("type", "-"))
            
            q_dict = p.get("quants", {})
            display_size = "-"
            
            if q_dict:
                valid_sizes = []
                for q, v in q_dict.items():
                    quants.add(q)
                    s = str(v.get("size", "-"))
                    if s != "-":
                        sv = s.replace("~", "").strip().upper()
                        try:
                            m = re.search(r"[\d\.]+", sv)
                            if m:
                                num = float(m.group())
                                if "GB" in sv: num *= 1024
                                valid_sizes.append((num, s))
                        except Exception:
                            pass
                if valid_sizes:
                    valid_sizes.sort(key=lambda x: x[0])
                    min_s = valid_sizes[0][1]
                    max_s = valid_sizes[-1][1]
                    display_size = f"{min_s} – {max_s}" if min_s != max_s else min_s
            
            it = _HubItem([p["name"], display_size])
            it.setData(0, Qt.UserRole, p)
            it.setData(1, Qt.UserRole, p.get("creator", "-"))
            it.setData(2, Qt.UserRole, p.get("params", "-"))
            it.setData(3, Qt.UserRole, list(q_dict.keys()))
            it.setData(4, Qt.UserRole, p.get("type", "-"))
            self.tree.addTopLevelItem(it)
            
        self._populate_combo(self.cbFilterCreator, creators)
        self._populate_combo(self.cbFilterParams, params)
        self._populate_combo(self.cbFilterQuant, quants)
        self._populate_combo(self.cbFilterType, types)

        self._autosize_columns()
        self.tree.setUniformRowHeights(True)

        # Поля URL/путь
        form = QFormLayout()
        self.edUrl = QLineEdit()
        self.edFilename = QLineEdit()
        self.edPath = QLineEdit(os.path.join(self.default_dir, ""))  # папка
        self.btnBrowse = QPushButton("…")
        row = QHBoxLayout()
        row.addWidget(self.edPath, 1)
        row.addWidget(self.btnBrowse)
        form.addRow("URL файла:", self.edUrl)
        form.addRow("Имя файла:", self.edFilename)
        form.addRow("Папка сохранения:", QWidget())
        form.itemAt(form.rowCount()-1, QFormLayout.FieldRole).widget().setLayout(row)
        lay.addLayout(form)

        # Кнопки действий
        row2 = QHBoxLayout()
        self.btnDl   = QPushButton("Скачать модель")
        self.btnClose= QPushButton("Закрыть")
        # Доп. файлы выбранной модели: глаза (mmproj) и ускоритель (драфт).
        # Квантование у них подобрано заранее (tools/update_models.py), выбирать нечего.
        self.btnMmproj = QPushButton()
        self.btnDraft  = QPushButton()
        self._extra = {"mmproj": None, "draft": None}
        self.btnMmproj.setVisible(False)
        self.btnDraft.setVisible(False)
        row2.addWidget(self.btnMmproj)
        row2.addWidget(self.btnDraft)
        row2.addStretch(1)
        self.btnCancel = QPushButton("Отменить загрузки")
        self.btnCancel.setVisible(False)
        row2.addWidget(self.btnCancel)
        row2.addWidget(self.btnDl)
        row2.addWidget(self.btnClose)
        lay.addLayout(row2)

        # Прогресс
        self.pb = QProgressBar()
        self.pb.setRange(0, 100)
        self.pb.setValue(0)
        self.lab = QLabel("")
        lay.addWidget(self.pb)
        lay.addWidget(self.lab)

        # Сигналы
        self.btnBrowse.clicked.connect(self._choose_dir)
        self.btnDl.clicked.connect(self._start_download)
        self.btnMmproj.clicked.connect(lambda: self._download_extra("mmproj"))
        self.btnDraft.clicked.connect(lambda: self._download_extra("draft"))
        # имя файла правят руками (свой URL) — кнопка модели должна это видеть
        self.edFilename.textChanged.connect(lambda _t: self._refresh_extra_buttons())
        self.btnClose.clicked.connect(self.reject)
        self.btnCancel.clicked.connect(self._cancel_downloads)
        # Автоподстановка URL при выборе пресета
        self.tree.itemSelectionChanged.connect(self._fill_from_selected)

        self._worker: DownloadWorker|None = None
        # Очередь загрузок: качаем по одному файлу, остальное ждёт своей очереди.
        # Параллельно не качаем нарочно — канал один, а недокачанных файлов было бы несколько.
        self._queue: list[tuple[str, str]] = []   # (url, полный путь назначения)
        self._cur_dest = ""                       # что качается прямо сейчас
        self._failed: list[str] = []              # что не скачалось за эту очередь

        self._rebuild_local_rows()

    def _rebuild_local_rows(self):
        """Перечитывает раздел «свои файлы»: всё, что лежит в папке моделей помимо каталога."""
        cur = self.tree.currentItem()
        keep = cur.text(0) if cur is not None else ""
        self.tree.blockSignals(True)
        for i in reversed(range(self.tree.topLevelItemCount())):
            if self.tree.topLevelItem(i).data(0, _HUB_GROUP_ROLE):
                self.tree.takeTopLevelItem(i)

        folder = (self.edPath.text() or "").strip() or self.default_dir
        rows = build_local_presets(folder, self._presets)
        if rows:
            head = _HubItem(["— Свои файлы в папке моделей —", ""])
            head.setFlags(Qt.NoItemFlags)
            head.setData(0, _HUB_GROUP_ROLE, 1)
            self.tree.addTopLevelItem(head)
        for p in rows:
            q_dict = p["quants"]
            it = _HubItem([p["name"], next(iter(q_dict.values()))["size"]])
            it.setData(0, Qt.UserRole, p)
            it.setData(0, _HUB_GROUP_ROLE, 2)
            it.setData(1, Qt.UserRole, p["creator"])
            it.setData(2, Qt.UserRole, p["params"])
            it.setData(3, Qt.UserRole, list(q_dict.keys()))
            it.setData(4, Qt.UserRole, p["type"])
            self.tree.addTopLevelItem(it)
            for cb, val in ((self.cbFilterCreator, p["creator"]), (self.cbFilterParams, p["params"]),
                            (self.cbFilterQuant, next(iter(q_dict))), (self.cbFilterType, p["type"])):
                if val and val != "-" and cb.findText(val) < 0:
                    cb.blockSignals(True); cb.addItem(val); cb.blockSignals(False)

        # возвращаем выбор на ту же строку, если она пережила перечитывание
        found = None
        for i in range(self.tree.topLevelItemCount()):
            if keep and self.tree.topLevelItem(i).text(0) == keep:
                found = self.tree.topLevelItem(i)
        self.tree.setCurrentItem(found)
        self.tree.blockSignals(False)
        self._apply_filters()
        if found is not None:
            self._fill_from_selected()
        elif keep:
            # выбранный файл удалён — прячем его данные
            self.edUrl.clear(); self.edFilename.clear()
            self._extra = {"mmproj": None, "draft": None}
            self.cbItemQuant.setVisible(False)
            self.quantLay.itemAt(0).widget().setVisible(False)
            self.descPanel.setHtml("<h3 style='text-align:center;'><br><br>Выберите модель для просмотра описания</h3>")
            self._refresh_extra_buttons()

    def _populate_combo(self, cb: QComboBox, items: set):
        cb.blockSignals(True)
        cb.clear()
        cb.addItem("Все")
        def sort_key(x):
            num_match = re.search(r'(\d+(\.\d+)?)', x)
            if num_match:
                return (0, float(num_match.group(1)), x)
            return (1, 0, x)
        for item in sorted(list(items), key=sort_key):
            if item != "-":
                cb.addItem(item)
        cb.blockSignals(False)

    def _apply_filters(self):
        f_creator = self.cbFilterCreator.currentText()
        f_params = self.cbFilterParams.currentText()
        f_quant = self.cbFilterQuant.currentText()
        f_type = self.cbFilterType.currentText()

        head, any_local = None, False
        for i in range(self.tree.topLevelItemCount()):
            item = self.tree.topLevelItem(i)
            if item.data(0, _HUB_GROUP_ROLE) == 1:
                head = item
                continue
            c = item.data(1, Qt.UserRole)
            p = item.data(2, Qt.UserRole)
            q_list = item.data(3, Qt.UserRole)
            t = item.data(4, Qt.UserRole)

            match = True
            if f_creator != "Все" and c != f_creator: match = False
            if f_params != "Все" and p != f_params: match = False
            if f_quant != "Все" and f_quant not in q_list: match = False
            if f_type != "Все" and t != f_type: match = False
            item.setHidden(not match)
            if match and item.data(0, _HUB_GROUP_ROLE) == 2:
                any_local = True
        if head is not None:
            head.setHidden(not any_local)
        
    def _autosize_columns(self):
        h = self.tree.header()
        h.setStretchLastSection(False)
        h.setSectionsMovable(True)
        h.setSectionResizeMode(0, QHeaderView.Stretch)
        h.setSectionResizeMode(1, QHeaderView.ResizeToContents)

    def _choose_dir(self):
        d = QFileDialog.getExistingDirectory(self, "Куда сохранить", self.edPath.text() or self.default_dir)
        if d:
            self.edPath.setText(d)
            self._rebuild_local_rows()
            self._refresh_extra_buttons()

    def _fill_from_selected(self):
        it = self.tree.currentItem()
        if not it:
            return
        p = it.data(0, Qt.UserRole) or {}
        # Наполняем выпадающий список квантований
        self.cbItemQuant.blockSignals(True)
        self.cbItemQuant.clear()
        q_dict = p.get("quants", {})
        for q in q_dict.keys():
            self.cbItemQuant.addItem(q, q_dict[q])
        self.cbItemQuant.blockSignals(False)
        
        # Показываем или скрываем панель выбора квантования
        has_quants = len(q_dict) > 0 and list(q_dict.keys())[0] != "-"
        self.cbItemQuant.setVisible(has_quants)
        self.quantLay.itemAt(0).widget().setVisible(has_quants)
            
            # Искусственно вызываем обновление данных через эмуляцию смены индекса
        if q_dict:
            self._on_quant_changed()
    
    def _on_quant_changed(self):
        it = self.tree.currentItem()
        if not it: return
        p = it.data(0, Qt.UserRole) or {}
        
        q_name = self.cbItemQuant.currentText()
        q_data = self.cbItemQuant.currentData() or {}
        
        self.edUrl.setText(q_data.get("url",""))
        
        fname = q_data.get("filename", "")
        if not fname and q_data.get("url"):
            fname = q_data.get("url").split("/")[-1].split("?")[0]
        self.edFilename.setText(fname)
        
        # Умное переключение папки (llm <-> easyocr)
        subdir = q_data.get("subdir")
        base = Path(self.default_dir)
        # Если мы сейчас в models/llm, а пресет просит easyocr — переключаем
        if subdir == "easyocr" and base.name == "llm":
            self.edPath.setText(str(base.parent / "easyocr"))
        # Если пресет обычный (или явно llm), а мы ушли в easyocr — возвращаем
        elif (not subdir or subdir == "llm") and Path(self.edPath.text()).name == "easyocr":
            self.edPath.setText(self.default_dir)
            
        # Получаем размер конкретного файла
        size_str = q_data.get("size", "-")

        # Update Description Panel
        html = f"""
        <div style="font-family: 'Segoe UI', sans-serif;">
            <h2>{p.get('name', 'Модель')}</h2>
            <table border="0" cellpadding="5" cellspacing="0" style="font-size: 14px;">
                <tr><td><b>Производитель:</b></td><td>{p.get('creator', '-')}</td></tr>
                <tr><td><b>Параметры:</b></td><td>{p.get('params', '-')}</td></tr>
                <tr><td><b>Выбранный формат:</b></td><td>{q_name if q_name != "-" else p.get('fmt', '-')}</td></tr>
                <tr><td><b>Размер файла:</b></td><td>{size_str}</td></tr>
                <tr><td><b>Тип:</b></td><td>{p.get('type', '-')}</td></tr>
                <tr><td><b>Глаза (mmproj):</b></td><td>{p.get('mmproj_text') or self._extra_text(p.get('mmproj'))}</td></tr>
                <tr><td><b>Ускоритель:</b></td><td>{('встроен в модель — пометка (MTP) в имени файла' if p.get('local') else 'встроен в модель (MTP), качать не нужно') if p.get('mtp') else p.get('draft_text') or self._extra_text(p.get('draft'))}</td></tr>
                {('<tr><td><b>Название в файле:</b></td><td>' + (p.get('title') or '-') + '</td></tr>') if p.get('local') else ''}
            </table>
            <hr>
            <p style="font-size: 14px;">{p.get('note', '')}</p>
        </div>
        """
        self.descPanel.setHtml(html)
        self._extra = {"mmproj": p.get("mmproj"), "draft": p.get("draft")}
        self._refresh_extra_buttons()

    @staticmethod
    def _extra_text(entry) -> str:
        if not entry or not entry.get("url"):
            return "нет"
        return f"{entry.get('filename', '-')} ({entry.get('size', '-')})"

    def _refresh_extra_buttons(self):
        """Три кнопки файлов выбранной модели: модель, глаза, ускоритель. Каждая — «Скачать»,
        если файла в папке нет, и «Удалить», если он там лежит. Глаза и ускоритель спрятаны,
        когда их у модели нет."""
        folder = (self.edPath.text() or "").strip() or self.default_dir

        fname = (self.edFilename.text() or "").strip()
        state = self._dest_state(os.path.join(folder, fname)) if fname else ""
        self.btnDl.setEnabled(state in ("", "уже скачано"))
        self.btnDl.setText("Удалить модель" if state == "уже скачано"
                           else f"Модель — {state}" if state else "Скачать модель")

        for key, btn, title in (("mmproj", self.btnMmproj, "глаза (mmproj)"),
                                ("draft",  self.btnDraft,  "ускоритель (драфт)")):
            entry = self._extra.get(key)
            if not entry or not (entry.get("url") or entry.get("own")):
                btn.setVisible(False)
                continue
            state = self._dest_state(os.path.join(folder, entry.get("filename", "")))
            btn.setVisible(True)
            btn.setEnabled(state in ("", "уже скачано"))
            btn.setText(f"Удалить {title}" if state == "уже скачано"
                        else f"{title.capitalize()} — {state}" if state
                        else f"Скачать {title}, {entry.get('size', '-')}")

    def _dest_state(self, dest: str) -> str:
        """'' — файла нет и он не заказан; иначе что с ним сейчас."""
        if dest == self._cur_dest:
            return "качается"
        if any(d == dest for _, d in self._queue):
            return "в очереди"
        if os.path.exists(dest):
            return "уже скачано"
        return ""

    def _download_extra(self, key: str):
        entry = self._extra.get(key) or {}
        self._download_or_delete(entry.get("url", ""), entry.get("filename", ""))

    def _start_download(self):
        url = (self.edUrl.text() or "").strip()
        fname = (self.edFilename.text() or "").strip()
        if not url and not fname:
            QMessageBox.warning(self, "Модели", "Введите URL модели или выберите пресет.")
            return
        self._download_or_delete(url, fname)

    def _download_or_delete(self, url: str, fname: str):
        """Одна кнопка на файл: лежит в папке — удаляем, нет — качаем."""
        folder = (self.edPath.text() or "").strip() or self.default_dir
        dest = os.path.join(folder, fname) if fname else ""
        if dest and self._dest_state(dest) == "уже скачано":
            self._delete_file(dest)
        elif not url:
            QMessageBox.warning(self, "Модели", "Введите URL модели или выберите пресет.")
        else:
            self._download(url, fname)

    def _delete_file(self, dest: str):
        name = os.path.basename(dest)
        size_gb = os.path.getsize(dest) / (1024 ** 3)
        if QMessageBox.question(
                self, "Модели",
                f"Удалить {name} ({size_gb:.1f} ГБ)?\n\nФайл удаляется сразу и насовсем, мимо корзины.") != QMessageBox.Yes:
            return
        try:
            os.remove(dest)
        except OSError as e:
            # Windows не даёт удалить файл, который держит запущенный llama-server
            QMessageBox.critical(
                self, "Модели",
                f"Не удалось удалить {name}:\n{e}\n\nЕсли модель сейчас загружена — сначала остановите перевод.")
            return
        print(f"[ModelHub] удалён {dest}")
        self.lab.setText(f"Удалено: {name}")
        self._rebuild_local_rows()
        self._refresh_extra_buttons()
        self._rescan_owner()

    def _rescan_owner(self):
        """Обновляет списки моделей в окне настроек. Менеджер встроен во вкладку, поэтому его
        parent() — страница вкладки, а не окно настроек: поднимаемся по родителям, пока не
        найдём того, кто умеет рескан."""
        owner = self.parent()
        while owner is not None and not hasattr(owner, "_rescan_models"):
            owner = owner.parent()
        if owner is not None:
            owner._rescan_models()

    def _download(self, url: str, fname: str):
        """Ставит файл в очередь; если сейчас ничего не качается — начинает сразу."""
        folder = (self.edPath.text() or "").strip() or self.default_dir
        os.makedirs(folder, exist_ok=True)
        # имя берём из URL
        if not fname:
            fname = url.split("/")[-1].split("?")[0] or "model.gguf"
        dest = os.path.join(folder, fname)

        state = self._dest_state(dest)
        if state in ("качается", "в очереди"):
            QMessageBox.information(self, "Модели", f"{fname}: {state}.")
            return
        if state and QMessageBox.question(
                self, "Модели", f"{fname} уже есть в папке. Скачать заново?") != QMessageBox.Yes:
            return

        self._queue.append((url, dest))
        if self._cur_dest:
            self._show_queue_status()
            self._refresh_extra_buttons()
        else:
            self._failed = []
            self._start_next()

    def _start_next(self):
        url, dest = self._queue.pop(0)
        self._cur_dest = dest
        self.pb.setValue(0)
        self._worker = DownloadWorker(url, dest)
        self._worker.progress.connect(self.pb.setValue)
        self._worker.done.connect(self._on_done)
        self._worker.start()
        self.btnCancel.setVisible(True)
        self._show_queue_status()
        self._refresh_extra_buttons()

    def _show_queue_status(self):
        text = f"Качается: {os.path.basename(self._cur_dest)}"
        if self._queue:
            text += f"   ·   в очереди ещё {len(self._queue)}: " + ", ".join(os.path.basename(d) for _, d in self._queue)
        self.lab.setText(text)

    def _cancel_downloads(self):
        self._queue.clear()
        if self._worker is not None and self._worker.isRunning():
            self._worker.cancel()      # воркер сам удалит недокачанный .part и пришлёт done

    def _on_done(self, ok: bool, msg: str):
        name = os.path.basename(self._cur_dest)
        cancelled = (not ok and msg == "Отменено")
        self._cur_dest = ""
        # Сигнал done приходит из ещё живого потока. Если сейчас же заменить self._worker
        # следующим, старый QThread уничтожится недоработавшим — Qt на это роняет всю
        # программу без единой строчки в логе. Дожидаемся конца потока (это миллисекунды).
        if self._worker is not None:
            self._worker.wait()
        if ok:
            # После успешной загрузки обновляем списки моделей в окне настроек
            self._rescan_owner()
            self._rebuild_local_rows()
        elif not cancelled:
            print(f"[ModelHub] {name}: {msg}")
            self._failed.append(f"{name}: {msg}")

        if self._queue:
            # Ошибка одного файла очередь не останавливает — о ней скажем в конце
            self._start_next()
            return

        self.btnCancel.setVisible(False)
        self._refresh_extra_buttons()
        if cancelled:
            self.lab.setText("Загрузки отменены.")
        elif self._failed:
            self.lab.setText("Не скачалось: " + "; ".join(self._failed))
            QMessageBox.critical(self, "Модели", "Не скачалось:" + "\n\n" + "\n".join(self._failed))
        else:
            self.lab.setText("Все загрузки завершены.")
            QMessageBox.information(self, "Модели", "Все загрузки завершены.")

# ================= Windows blur / PrintWindow =============

_HRESULT = getattr(wt, "HRESULT", ctypes.c_long)
class ACCENT_POLICY(ctypes.Structure):
    _fields_=[("AccentState",ctypes.c_int),("AccentFlags",ctypes.c_int),
              ("GradientColor",ctypes.c_uint),("AnimationId",ctypes.c_int)]
class WINDOWCOMPOSITIONATTRIBDATA(ctypes.Structure):
    _fields_=[("Attribute",ctypes.c_int),("Data",ctypes.c_void_p),("SizeOfData",ctypes.c_size_t)]
WCA_ACCENT_POLICY = 19
ACCENT_DISABLED   = 0
ACCENT_ENABLE_ACRYLICBLURBEHIND = 4

user32 = ctypes.windll.user32
SetWindowCompositionAttribute = user32.SetWindowCompositionAttribute
SetWindowCompositionAttribute.argtypes=[wt.HWND, ctypes.POINTER(WINDOWCOMPOSITIONATTRIBDATA)]
SetWindowCompositionAttribute.restype=_HRESULT

def _set_accent(hwnd:int, state:int, tint_abgr:int=0):
    policy = ACCENT_POLICY()
    policy.AccentState = state
    policy.GradientColor = tint_abgr
    data = WINDOWCOMPOSITIONATTRIBDATA()
    data.Attribute = WCA_ACCENT_POLICY
    data.SizeOfData = ctypes.sizeof(policy)
    data.Data = ctypes.cast(ctypes.pointer(policy), ctypes.c_void_p)
    try:
        SetWindowCompositionAttribute(wt.HWND(hwnd), ctypes.byref(data))
    except Exception as e:
        print("[ACRYLIC] error:", e)

def enable_acrylic(hwnd:int, tint_abgr:int=0x40101010):
    _set_accent(hwnd, ACCENT_ENABLE_ACRYLICBLURBEHIND, tint_abgr)

def disable_acrylic(hwnd:int):
    _set_accent(hwnd, ACCENT_DISABLED, 0)

def _get_window_rect(hwnd):
    try:
        left,top,right,bottom = win32gui.DwmGetWindowAttribute(hwnd,9)
    except Exception:
        left,top,right,bottom = win32gui.GetWindowRect(hwnd)
    return left,top,right,bottom

def _capture_window_rgba(hwnd):
    left,top,right,bottom = _get_window_rect(hwnd)
    w,h=max(1,right-left), max(1,bottom-top)
    hwndDC=win32gui.GetWindowDC(hwnd)
    mfcDC=win32ui.CreateDCFromHandle(hwndDC)
    saveDC=mfcDC.CreateCompatibleDC()
    bmp=win32ui.CreateBitmap(); bmp.CreateCompatibleBitmap(mfcDC,w,h)
    saveDC.SelectObject(bmp)
    res=ctypes.windll.user32.PrintWindow(hwnd, saveDC.GetSafeHdc(),3)
    if res!=1:
        saveDC.BitBlt((0,0),(w,h),mfcDC,(0,0),win32con.SRCCOPY)
    info=bmp.GetInfo(); data=bmp.GetBitmapBits(True)
    img=np.frombuffer(data,dtype=np.uint8); img.shape=(info['bmHeight'],info['bmWidth'],4)
    win32gui.DeleteObject(bmp.GetHandle()); saveDC.DeleteDC(); mfcDC.DeleteDC(); win32gui.ReleaseDC(hwnd,hwndDC)
    return img, (left, top, w, h)

def _window_jpeg_b64(hwnd, max_side: int = 768) -> str:
    """Всё окно игры уменьшенной картинкой — для вопроса «кто в кадре, мужчина или женщина».
    768 по длинной стороне хватает: пол модель определяла так же верно, а запрос ~300 мс."""
    full_bgra, _ = _capture_window_rgba(hwnd)
    img = full_bgra[..., :3]
    h, w = img.shape[:2]
    if max(h, w) > max_side:
        k = max_side / float(max(h, w))
        img = cv2.resize(img, (int(w * k), int(h * k)), interpolation=cv2.INTER_AREA)
    ok, enc = cv2.imencode(".jpg", np.ascontiguousarray(img), [cv2.IMWRITE_JPEG_QUALITY, 90])
    if not ok:
        raise RuntimeError("не удалось сжать кадр окна игры в JPEG")
    return base64.b64encode(enc).decode("ascii")

def _grab_from_bound(hwnd, region_px):
    # Optimization: Get RGBA view (no copy) and crop before converting to BGR
    full_rgba, (wx, wy, ww, hh) = _capture_window_rgba(hwnd)
    rx, ry, rw, rh = region_px

    # пересечение
    ix1 = max(rx, wx); iy1 = max(ry, wy)
    ix2 = min(rx + rw, wx + ww); iy2 = min(ry + rh, wy + hh)
    if ix2 <= ix1 or iy2 <= iy1:
        return None, None

    sx1, sy1 = ix1 - wx, iy1 - wy
    sx2, sy2 = ix2 - wx, iy2 - wy
    
    # Crop from RGBA
    sub_rgba = full_rgba[sy1:sy2, sx1:sx2]
    # Convert to BGR (copy happens here, but only for the small region)
    sub = sub_rgba[..., :3].copy()

    out = np.zeros((rh, rw, 3), dtype=np.uint8)
    dx, dy = ix1 - rx, iy1 - ry
    h = min(sub.shape[0], rh - dy); w = min(sub.shape[1], rw - dx)
    if h <= 0 or w <= 0:
        return None, None
    out[dy:dy + h, dx:dx + w] = sub[:h, :w]
    return out, None


# ===== DPI-aware координаты из Qt в физические пиксели ===
def _logical_to_physical(rect: QRect, overlay) -> tuple[int,int,int,int]:
    if overlay.bound_hwnd:
        try:
            dpi = user32.GetDpiForWindow(int(overlay.bound_hwnd))
            scale = dpi / 96.0 if dpi else 1.0
        except Exception:
            scale = 1.0
    else:
        scr = QGuiApplication.screenAt(rect.center())
        scale = float(scr.devicePixelRatio()) if scr else float(overlay.devicePixelRatioF() or 1.0)
    return (int(rect.x()*scale), int(rect.y()*scale),
            int(rect.width()*scale), int(rect.height()*scale))


# =============== Перечень пользовательских окон ==========
def list_user_windows(self_hwnd:int|None=None):
    out=[]
    def _is_system_class(cls:str):
        bad={"Button","Shell_TrayWnd","Progman","WorkerW","#32770","#32768","Scrollbar"}
        return cls in bad
    def enum_cb(hwnd, lParam):
        try:
            if self_hwnd and hwnd==self_hwnd: return True
            if not win32gui.IsWindowVisible(hwnd): return True
            if win32gui.GetWindow(hwnd, win32con.GW_OWNER): return True
            title=win32gui.GetWindowText(hwnd)
            if not title or title.strip()=="":
                return True
            cls=win32gui.GetClassName(hwnd)
            if _is_system_class(cls): return True
            _, pid = win32process.GetWindowThreadProcessId(hwnd)
            out.append((title, cls, pid, hwnd))
        except Exception:
            pass
        return True
    win32gui.EnumWindows(enum_cb, None)
    out.sort(key=lambda t: t[0].lower())
    return out


# =================== UI: Text Panel ======================

class RegionPanel(QWidget):
    def __init__(self, parent_overlay:'Overlay'):
        super().__init__(None)
        # WindowTransparentForInput: панель «прозрачна» для мыши на уровне Windows, клик
        # проходит в игру. Одного WA_TransparentForMouseEvents мало — он действует только
        # внутри нашей программы, и большая область перекрывала игру, браузер и всё под ней.
        self.setWindowFlags(Qt.FramelessWindowHint | Qt.WindowStaysOnTopHint | Qt.Tool
                            | Qt.WindowTransparentForInput | Qt.WindowDoesNotAcceptFocus)
        self.setAttribute(Qt.WA_TranslucentBackground, True)
        self.setAttribute(Qt.WA_TransparentForMouseEvents, True)
        self.parent_overlay = parent_overlay
        self.text = ""
        self.margin = 12

    def sync_text(self, s: str):
        if s != self.text:
            self.text = s
            self.update()

    def set_geometry(self, rect: QRect):
        self.setGeometry(rect)

    def apply_acrylic(self):
        # применяем выбранный режим фона
        hwnd = int(self.winId())
        mode  = globals().get("PANEL_BG_MODE", "blur")
        alpha = int(globals().get("PANEL_BG_ALPHA", 64))
        alpha = max(0, min(255, alpha))

        if mode == "blur":
            # tint цвет — тёмно-серый, альфа задаётся из настроек
            tint = (alpha << 24) | 0x101010
            enable_acrylic(hwnd, tint_abgr=tint)
        else:
            # для solid/none акрил отключаем
            disable_acrylic(hwnd)

    def paintEvent(self, _e):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing, True)
        ov = self.parent_overlay

        rect_full = self.rect()
        f = QFont(getattr(ov, 'font_family', 'Segoe UI'),
                  int(getattr(ov, 'font_size', 22)))
        f.setBold(bool(getattr(ov, 'font_bold', False)))
        p.setFont(f)

        text = self.text or ""

        # --- режим «подставлять перевод на место оригинального текста» ---
        if getattr(ov, "draw_over_original", False):
            # найдём регион, которому принадлежит эта панель
            region = None
            for r in getattr(ov, "regions", []):
                if getattr(r, "panel", None) is self:
                    region = r
                    break

            boxes = getattr(region, "text_boxes", None) if region is not None else None

            if boxes:
                # 1) Убираем строку с именем из текста (но не из OCR/перевода)
                raw_lines = text.split("\n")
                visible_text = text

                if getattr(ov, "smart_name_removal", True) and len(raw_lines) >= 2:
                    raw_first = raw_lines[0].strip()

                    # сносим ведущие многоточия / точки / пробелы
                    cand = re.sub(r"^[.…\s]+", "", raw_first)

                    # убираем висящий двоеточие в конце
                    if cand.endswith(":"):
                        cand_core = cand[:-1].strip()
                    else:
                        cand_core = cand

                    if cand_core:
                        tokens = cand_core.split()

                        # считаем nameplate'ом:
                        #  - 1–3 коротких слова
                        #  - без пунктуации внутри
                        #  - каждое слово начинается с заглавной буквы
                        looks_like_label = (
                            1 <= len(tokens) <= 3
                            and not re.search(r"[.,!?;:]", cand_core)
                            and all(t and t[0].isupper() for t in tokens)
                        )

                        if looks_like_label:
                            visible_text = "\n".join(raw_lines[1:]).lstrip("\n")

                if not visible_text.strip():
                    return  # показывать нечего

                # 2) Объединяем ВСЕ боксы в одну область —
                # так перевод остаётся на том же месте, что и исходный английский блок
                boxes_sorted = sorted(boxes, key=lambda b: b[1])
                min_x = min(b[0] for b in boxes_sorted)
                min_y = min(b[1] for b in boxes_sorted)
                max_x = max(b[0] + b[2] for b in boxes_sorted)
                max_y = max(b[1] + b[3] for b in boxes_sorted)
                union_box = (min_x, min_y, max_x - min_x, max_y - min_y)

                def draw_block(norm_box, txt):
                    if not txt.strip():
                        return

                    nx, ny, nw, nh = norm_box

                    # переводим нормализованные координаты (0..1) в пиксели панели
                    x = rect_full.x() + int(nx * rect_full.width())
                    y = rect_full.y() + int(ny * rect_full.height())

                    fm = p.fontMetrics()
                    flags = Qt.TextWordWrap | Qt.AlignLeft

                    max_w = rect_full.width() - (x - rect_full.x()) - 10
                    if max_w <= 0:
                        return

                    # считаем размер текста в локальной системе координат
                    tmp_rect = fm.boundingRect(0, 0, max_w, 10_000, flags, txt)

                    text_rect = QRect(
                        x,
                        y,
                        tmp_rect.width(),
                        tmp_rect.height(),
                    )

                    # паддинги вокруг текста
                    pad_x, pad_y = 8, 4
                    bg_rect = text_rect.adjusted(-pad_x, -pad_y, pad_x, pad_y)

                    # фон под строкой / блоком
                    mode_box = globals().get("BOX_BG_MODE", "solid")
                    alpha_box = int(globals().get("BOX_BG_ALPHA", 180))
                    alpha_box = max(0, min(255, alpha_box))

                    if mode_box == "solid" and alpha_box > 0:
                        p.setPen(Qt.NoPen)
                        p.setBrush(QColor(0, 0, 0, alpha_box))
                        p.drawRoundedRect(bg_rect, 4, 4)

                    # тень
                    p.setPen(QColor(0, 0, 0, 220))
                    p.drawText(text_rect.translated(1, 1), flags, txt)

                    # основной текст
                    p.setPen(QColor(255, 255, 255))
                    p.drawText(text_rect, flags, txt)

                draw_block(union_box, visible_text)
                return  # всё нарисовали, базовый режим не нужен

        # --- обычный режим панели (как раньше) ---
        rect = rect_full.adjusted(self.margin, self.margin,
                                  -self.margin, -self.margin)

        mode = globals().get("PANEL_BG_MODE", "blur")
        alpha = int(globals().get("PANEL_BG_ALPHA", 64))
        alpha = max(0, min(255, alpha))

        if mode == "solid" and alpha > 0:
            p.setPen(Qt.NoPen)
            p.setBrush(QColor(0, 0, 0, alpha))
            p.drawRoundedRect(rect_full, 4, 4)

        # тень
        p.setPen(QColor(0, 0, 0, 220))
        p.drawText(
            rect.translated(1, 1),
            Qt.TextWordWrap | Qt.AlignLeft | Qt.AlignVCenter,
            text,
        )
        # текст
        p.setPen(QColor(255, 255, 255))
        p.drawText(
            rect,
            Qt.TextWordWrap | Qt.AlignLeft | Qt.AlignVCenter,
            text,
        )


# ===================== Data Model ========================

@dataclass
class RegionModel:
    display_rect: QRect
    capture_rect: QRect
    selected: bool=False
    split_mode: bool=False
    # "dialog" — реплики и новеллы: одна панель на всю область (как было всегда);
    # "document" — записки, таблицы, меню: каждый блок текста переводится отдельно и
    # перевод встаёт на его место (движок полноэкранного режима внутри рамки)
    kind: str = "dialog"

    typing_speed_cps: int=80
    typing_accum: float = 0.0
    display_text: str=""
    target_ru: str=""
    display_idx: int=0
    typing_timer: QTimer | None = field(default=None, repr=False)

    i_text: str = ""                 # мгновенный полный RU
    last_rendered_instant: str = ""  # чтобы не перерисовывать одинаковое
    seq: int = 0                     # «эпоха» входного текста
    commit_seq: int = 0              # с какой эпохой был последний коммит
    last_ocr_ts: float = 0.0

    # канон/анти-дубли
    last_ru_canon: str = ""
    last_sent_ru_canon: str = ""
    last_sent_ru_raw: str = ""
    pending_ru_raw: str = ""
    pending_ru_canon: str = ""
    pending_hits: int = 0
    is_frozen: bool = False
    
    last_en_canon: str = ""

    # --- стражи "текст не изменился" ---
    last_edges_img: object = field(default=None, repr=False)   # карта краёв прошлого кадра
    last_boxes_px: list = field(default_factory=list, repr=False)  # рамки текста (пиксели кадра)
    ocr_sig_seen: str = ""   # подпись EasyOCR прошлого кадра
    ocr_sig_hits: int = 0    # кадров подряд с неизменной подписью
    # На "дотных" текстах EasyOCR выдаёт несколько разных подписей для ОДНОЙ и той
    # же картинки (то теряет слово, то дорисовывает мусор). Поэтому храним не одну
    # отработанную подпись, а список псевдонимов текущего текста на экране.
    ocr_sigs_done: list = field(default_factory=list, repr=False)
    ocr_sig_en: str = ""     # какому en-тексту соответствуют эти псевдонимы
    ocr_sig_fails: int = 0   # подряд неудачных чтений VLM для текущей подписи
    # Отсев статичных элементов интерфейса (подсказки WASD и т.п.)
    ui_boxes: list = field(default_factory=list, repr=False)  # запомненные боксы интерфейса
    dialog_gen: int = 0      # счётчик смен реплики
    known_names: list = field(default_factory=list, repr=False)  # имена, опознанные сплиттером

    text_boxes: list[tuple[float, float, float, float]] = field(default_factory=list, repr=False)
    # Где в области начинается текст реплики (доли кадра) — по последней реплике, у которой
    # были рамки. Нужна, когда EasyOCR увидел только табличку с именем.
    body_anchor: tuple | None = field(default=None, repr=False)

    panel: RegionPanel | None = field(default=None, repr=False)


# ==================== Capture Worker =====================

class CaptureWorker(QThread):
    textReady = Signal(int, str)
    def __init__(self, overlay:'Overlay', interval_ms=120):
        super().__init__()
        self.overlay = overlay
        self.interval_ms = interval_ms
        self._stop = False
        self._rr = 0
        self._last_box_ms = 0.0   # стоимость последнего прохода EasyOCR

    def stop(self):
        self._stop = True

    def _drop_ru_nameplate(self, en: str, ru: str) -> str:
        """Если в оригинале есть отдельная строка с именем, первая строка перевода тоже может
        быть табличкой с именем — выбрасываем её. Работает и на недописанном переводе."""
        if not (getattr(self.overlay, "smart_name_removal", True) and getattr(self.overlay, "dual_mode", False)):
            return ru
        name_line, _body = safe_split_name_and_body(en, getattr(self.overlay, "source_lang", "en"))
        if not name_line:
            return ru
        ru_lines = ru.splitlines()
        if len(ru_lines) < 2:
            return ru
        # убираем ведущие точки/многоточие/пробелы и висящее двоеточие в конце
        cand = re.sub(r"^[.…\s]+", "", ru_lines[0].strip())
        cand_core = cand[:-1].strip() if cand.endswith(":") else cand
        if not cand_core:
            return ru
        tokens = cand_core.split()
        # 1–3 слова, без знаков конца предложения, каждое с заглавной буквы
        looks_like_ru_label = (
            1 <= len(tokens) <= 3
            and not re.search(r"[.,!?;:]", cand_core)
            and all(t and t[0].isupper() for t in tokens)
        )
        return "\n".join(ru_lines[1:]).lstrip("\n") if looks_like_ru_label else ru

    def run(self):
        # Поднимаем и прогреваем EasyOCR ДО цикла. Иначе разовая инициализация
        # (~1.5 с) плюс прогрев уезжают внутрь первого detect_text_boxes и
        # выглядят в логе как двухсекундные тормоза распознавания.
        # История переживает перезапуск: иначе каждая проверка правок
        # начиналась с пустого контекста и была несопоставима с прошлым прогоном.
        try:
            if load_dialog_history is not None:
                load_dialog_history()
        except Exception as e:
            print("[CTX] history preload error:", e)

        try:
            _t = time.perf_counter()
            get_easyocr_reader(getattr(self.overlay, "source_lang", "en"))
            print(f"[OCR-BOXES] ридер готов до старта цикла за {(time.perf_counter()-_t)*1000:.0f} мс")
        except Exception as e:
            print("[OCR-BOXES] preload error:", e)

        while not self._stop:
            try:
                if REQUIRE_BOUND_WINDOW:
                    if (not self.overlay.enabled_overlay) or self.overlay.paused:
                        self.msleep(250); continue
                    if not self.overlay.bound_hwnd:
                        self.msleep(250); continue
                    if not win32gui.IsWindow(self.overlay.bound_hwnd):
                        print("[grab] bound window lost → pause")
                        self.overlay.bound_hwnd = None
                        self.msleep(250); continue

                # Области-документы читает свой обработчик (Overlay._start_doc_layers)
                dialog_idx = [i for i, rg in enumerate(self.overlay.regions) if rg.kind != "document"]
                if not dialog_idx:
                    self.msleep(self.interval_ms); continue

                idx = dialog_idx[self._rr % len(dialog_idx)]; self._rr += 1
                r = self.overlay.regions[idx]

                now = time.perf_counter()
                min_interval = 1.0 / max(0.1, float(MAX_OCR_FPS))  # защита от деления на 0
                elapsed = now - r.last_ocr_ts
                if elapsed < min_interval:
                    # Если этот регион ещё не готов (FPS limit), не блокируем поток надолго,
                    # чтобы другие регионы могли обновиться.
                    # Спим чуть-чуть (10мс) и переходим к следующему региону.
                    self.msleep(10)
                    continue

                cap = r.capture_rect if r.split_mode else r.display_rect
                px, py, pw, ph = _logical_to_physical(cap, self.overlay)
                if pw < 10 or ph < 10:
                    self.msleep(self.interval_ms); continue

                hwnd = self.overlay.bound_hwnd
                if hwnd:
                    frame, full = _grab_from_bound(hwnd, (px, py, pw, ph))
                    if frame is None:
                        # Если регион вне окна игры — захват вернёт None.
                        try:
                            wl, wt, wr, wb = _get_window_rect(hwnd)
                            print(f"[GRAB] Region {idx}: capture failed. Region Phys: {px},{py} {pw}x{ph} | Window Phys: {wl},{wt} to {wr},{wb}")
                        except:
                            print(f"[GRAB] Region {idx}: capture failed (region outside bound window?)")
                        self.msleep(self.interval_ms); continue
                else:
                    screen = QGuiApplication.primaryScreen()
                    img = screen.grabWindow(0, px, py, pw, ph).toImage().convertToFormat(QImage.Format.Format_RGBA8888)
                    import numpy as _np
                    arr = _np.frombuffer(img.constBits(), dtype=_np.uint8).reshape(img.height(), img.width(), 4)
                    frame = arr[:,:,:3].copy()
                    full  = None

                mode_idx = getattr(self.overlay, "work_mode_idx", 0)
                
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                
                # Оптимизация: уменьшаем картинку для Canny, если она большая
                # Это ускоряет проверку стабильности на 4K экранах
                h_g, w_g = gray.shape
                edge_scale = 1.0
                if w_g > 800:
                    sc = 800.0 / w_g
                    edge_scale = sc
                    gray_small = cv2.resize(gray, (800, int(h_g * sc)), interpolation=cv2.INTER_LINEAR)
                    edges = cv2.Canny(gray_small, 50, 150)
                else:
                    edges = cv2.Canny(gray, 50, 150)
                # ----------------------------------------------

                # --- СТРАЖ L0: сравнение по ГРАНИЦАМ внутри рамок с текстом ---
                # Canny видит буквы и игнорирует мягкие тени. Маска по рамкам с прошлого
                # кадра дополнительно вырезает анимированный фон ЗА пределами текста.
                last_img = getattr(r, "last_edges_img", None)

                # Теперь edges существует, и ошибка исчезнет
                if last_img is not None and last_img.shape == edges.shape:
                    edge_mask = _mask_from_boxes(edges.shape, r.last_boxes_px, edge_scale)
                    ref_mask  = _mask_tight_from_boxes(edges.shape, r.last_boxes_px, edge_scale)
                    changed_pixels, ref_edges = _edges_changed(edges, last_img, edge_mask, ref_mask)

                    if edge_mask is not None:
                        # Изменения ищем в полосе (иначе не увидим дописывание строки),
                        # а порог нормируем по краям САМОГО ТЕКСТА. Иначе на насыщенном
                        # фоне полоса набирает тысячи краёв от декораций, планка взлетает,
                        # и смена реплики её не перешагивает — текст залипает на экране.
                        # Ложный пропуск стоит одного вызова EasyOCR (~66 мс) и дальше
                        # отсеивается стражем L1; ложный СТОП стоит потерянного перевода.
                        STABILITY_THRESHOLD = max(20, int(ref_edges * L0_CHANGE_FRAC))
                    else:
                        # рамок ещё нет — старое поведение по всей площади
                        total_px = edges.shape[0] * edges.shape[1]
                        STABILITY_THRESHOLD = max(30, int(total_px * 0.002))

                    # L0 отвечает на вопрос "изменилось ли с прошлого кадра", а глушить
                    # можно только если "текст на экране уже прочитан". Это разные вещи:
                    # после ожидания дописывания (L1-РОСТ) пиксели замирают, и без этой
                    # проверки L0 затыкает кадр навсегда, а дописанная строка так и не
                    # доходит до VLM. Поэтому: есть незакрытый долг — кадр пропускаем.
                    _sig_pending = bool(r.ocr_sig_seen) and not any(
                        _sig_same(r.ocr_sig_seen, s) for s in r.ocr_sigs_done)
                    if _sig_pending and changed_pixels < STABILITY_THRESHOLD:
                        if GATE_DEBUG:
                            print(f"[GATE] r{idx} L0-стоп ОТМЕНЁН: подпись ещё не прочитана "
                                  f"({r.ocr_sig_seen[:40]!r})")

                    if changed_pixels < STABILITY_THRESHOLD and not _sig_pending:
                        # ... (дальше ваши условия сна для DUAL/SOLO) ...
                        if (mode_idx == 1 or mode_idx == 2):
                             threshold = int(getattr(self.overlay, "en_canon_hits", 0) or 0)
                             if r.pending_hits >= threshold:
                                 if GATE_DEBUG:
                                     print(f"[GATE] r{idx} L0-СТОП ch={changed_pixels}/{STABILITY_THRESHOLD} "
                                           f"ref={ref_edges} маска={'полоса' if edge_mask is not None else 'ВЕСЬ КАДР'} "
                                           f"боксов={len(r.last_boxes_px)} hits={r.pending_hits}/{threshold}")
                                 self.msleep(self.interval_ms)
                                 continue

                        if mode_idx == 0 and r.last_sent_ru_raw:
                             threshold = int(getattr(self.overlay, "en_canon_hits", 0) or 0)
                             if r.pending_hits == 0 or r.pending_hits >= threshold:
                                 self.msleep(self.interval_ms)
                                 continue
                    elif GATE_DEBUG and changed_pixels >= STABILITY_THRESHOLD:
                        print(f"[GATE] r{idx} L0-пропустил ch={changed_pixels}/{STABILITY_THRESHOLD} "
                              f"ref={ref_edges} маска={'полоса' if edge_mask is not None else 'ВЕСЬ КАДР'}")
                else:
                    # Если размеры разные (например, вы поменяли размер окна) — считаем, что картинка новая.
                    pass

                r.last_edges_img = edges.copy()
                # --- КОНЕЦ ВСТАВКИ ---

                now = time.perf_counter()

                r.last_ocr_ts = time.perf_counter()

                # --- ЭТАП 1: ГЛАВНЫЙ РУБИЛЬНИК (БОКСЫ) ---
                # Сначала ищем текст через быстрый EasyOCR.
                # Если боксов нет — значит, текста нет. Останавливаем ВСЁ.
                boxes_with_text = []
                try:
                    # 1. Берем язык, который выбрал пользователь в UI
                    cur_lang = getattr(self.overlay, "source_lang", "en")

                    # 2. Передаем его в детектор
                    _t_box = time.perf_counter()
                    boxes_with_text = detect_text_boxes(frame, cur_lang)
                    _box_ms = (time.perf_counter() - _t_box) * 1000.0
                    self._last_box_ms = _box_ms
                    if _box_ms > 250.0:
                        _dev = "GPU" if _current_ocr_gpu else "CPU"
                        print(f"[OCR-BOXES] region {idx}: readtext {_box_ms:.0f} мс на {_dev} | "
                              f"кадр {frame.shape[1]}x{frame.shape[0]} | боксов {len(boxes_with_text)}")
                except Exception as e:
                    print("[OCR-BOXES] Error:", e)

                # --- ОТСЕВ ПОДСКАЗОК ИНТЕРФЕЙСА ---
                # Короткие боксы, пережившие несколько смен реплики, — это UI игры
                # (WASD, "Press E"), а не диалог. Их не должно быть ни в подписи,
                # ни в маске L0, ни в картинке для VLM.
                _ui_idx = _track_static_ui(r, boxes_with_text)
                if _ui_idx:
                    _ui_boxes = [boxes_with_text[i][:4] for i in sorted(_ui_idx)]
                    if GATE_DEBUG:
                        print(f"[GATE] r{idx} подсказка UI отсеяна: "
                              f"{[boxes_with_text[i][4] for i in sorted(_ui_idx)]}")
                    boxes_with_text = [b for i, b in enumerate(boxes_with_text)
                                       if i not in _ui_idx]
                    # Замазываем их в кадре, иначе VLM прочитает подсказку вместе с репликой
                    frame = _paint_out_boxes(frame, _ui_boxes)

                # Подпись считаем ДО проверки "есть ли текст". В регионе может висеть
                # UI-мишура (рамки, маркеры, "..."), которую EasyOCR исправно отдаёт
                # боксами. Раньше проверка смотрела только на НАЛИЧИЕ боксов — и в
                # такой области перевод не гас никогда, а VLM звался каждый кадр,
                # чтобы каждый раз ответить NO_TEXT_FOUND.
                # Подпись строим только по БЛОКУ ДИАЛОГА: фоновые глифы и декорации
                # живут отдельным блоком и в неё больше не попадают.
                _dialog_block = _dominant_block(boxes_with_text)
                sig = _boxes_signature(_dialog_block)

                # ПРОВЕРКА: нет боксов ИЛИ в них нет ни одного слова -> чистим и спим
                if not sig:
                    if GATE_DEBUG and boxes_with_text:
                        print(f"[GATE] r{idx} боксов {len(boxes_with_text)}, но слов в них нет "
                              f"-> считаем, что текст пропал")
                    r.last_boxes_px = []
                    r.ocr_sig_seen = ""
                    r.ocr_sigs_done = []
                    r.ocr_sig_en = ""
                    r.ocr_sig_hits = 0
                    r.ocr_sig_fails = 0
                    # Если на экране еще висит старый текст — убираем его
                    if r.last_sent_ru_raw:
                         print(f"[CLEAR] region {idx}: No text boxes -> Clear screen")
                         self.textReady.emit(idx, "")
                         
                         # Сбрасываем все счетчики и память
                         r.last_sent_ru_raw = ""
                         r.last_sent_ru_canon = ""
                         r.last_en_canon = "" 
                         r.pending_ru_raw = ""
                         r.pending_hits = 0
                         r.text_boxes = []
                         
                         # --- Сброс глобального кэша анти-эха ---
                         try:
                             from llm_adapter_dual import reset_translation_cache
                             reset_translation_cache()
                         except: pass
                         # --------------------------------------

                    # Полная остановка: не идем к нейросетям, ждем след. кадра
                    self.msleep(self.interval_ms)
                    continue
                
                # Если дошли сюда — значит, EasyOCR нашел текст. Работаем дальше.
                # -----------------------------------------------------------

                # Рамки нужны стражу L0 на следующем кадре (маска по тексту)
                r.last_boxes_px = [(b[0], b[1], b[2], b[3]) for b in boxes_with_text]

                # --- СТРАЖ L1: подпись EasyOCR ---
                # readtext уже отработал, строка есть — грех не использовать её как
                # отпечаток вместо того, чтобы узнавать то же самое у VLM за 750 мс.
                # sig посчитан выше и здесь заведомо непустой.
                if GATE_DEBUG:
                    print(f"[GATE] r{idx} L1 sig={sig!r}")
                    print(f"[GATE] r{idx}    seen={r.ocr_sig_seen!r} done={r.ocr_sigs_done}")
                if sig:
                    prev_seen = r.ocr_sig_seen or ""

                    if _sig_same(sig, prev_seen):
                        r.ocr_sig_hits += 1
                    else:
                        growing = _sig_is_growing(prev_seen, sig)
                        r.ocr_sig_seen = sig
                        r.ocr_sig_hits = 1
                        if growing:
                            # Текст ещё печатается — не жжём VLM на огрызке фразы
                            if GATE_DEBUG:
                                print(f"[GATE] r{idx} L1-РОСТ, ждём дописывания")
                            self.msleep(self.interval_ms)
                            continue

                    # Этот текст VLM уже читал — второй раз незачем.
                    # Сверяемся со ВСЕМИ псевдонимами: на дотных строках EasyOCR
                    # выдаёт 2-3 разных варианта для одной и той же картинки.
                    _hit = max((_sig_overlap(sig, s) for s in r.ocr_sigs_done), default=0.0)
                    if any(_sig_same(sig, s) for s in r.ocr_sigs_done):
                        if GATE_DEBUG:
                            print(f"[GATE] r{idx} L1-УЖЕ-ЧИТАЛИ ratio={_hit:.3f}")
                        self.msleep(self.interval_ms)
                        continue

                    # Подпись новая, но ещё не устоялась.
                    # Ждать второй кадр имеет смысл, только когда кадры дешёвые.
                    # Если EasyOCR стоит секунды (слабый CPU), между кадрами машинка
                    # заведомо уже отработала, а рост подписи всё равно ловится
                    # отдельной проверкой — и ожидание превращается в чистые -3 сек.
                    _min_hits = 1 if getattr(self, "_last_box_ms", 0.0) > 1000.0 else SIG_MIN_HITS
                    if r.ocr_sig_hits < _min_hits:
                        if GATE_DEBUG:
                            print(f"[GATE] r{idx} L1-ЖДЁМ hits={r.ocr_sig_hits}/{_min_hits}")
                        self.msleep(self.interval_ms)
                        continue
                    if GATE_DEBUG:
                        print(f"[GATE] r{idx} ==> ВЫЗОВ VLM (лучший ratio к псевдонимам {_hit:.3f})")

                # LLM: одна картинка (регион) → перевод
                # В обычном режиме увеличиваем разрешение до 1536 для четкости
                # В режиме Wiki ставим максимум для очень мелкого текста
                limit_side = 1536
                if getattr(self.overlay.llm_cfg, "mode", "game") == "wiki":
                    limit_side = 3500 
                
                reg_b64  = _bgr_to_png_b64(frame, max_side=limit_side)
                full_b64 = None
                r.last_ocr_ts = time.perf_counter()

                en = ""
                ru = ""

                # 1. Сначала делаем ТОЛЬКО OCR (чтение текста) для Dual/Online
                if mode_idx == 1 or mode_idx == 2:
                    if getattr(self.overlay, "dual_mode", False) and LLMConfigDual:
                        en = extract_en_from_image(reg_b64, self.overlay.ocr_cfg_dual)
                        _tr = getattr(self.overlay, "transcript", None)
                        if en and _tr is not None:
                            _tr.add(en)
                else:
                    # В режиме SOLO нейросеть делает всё сразу. Но говорящего и его пол
                    # мы уже знаем из боксов EasyOCR — подкладываем их модели, вместо
                    # того чтобы она гадала по картинке (где может быть видно только
                    # текст и ноги персонажа).
                    _solo_ctx = _build_solo_context(
                        boxes_with_text, self.overlay.llm_cfg,
                        getattr(self.overlay, "source_lang", "en"))
                    if _solo_ctx and GATE_DEBUG:
                        print(f"[SOLO-CTX] r{idx}: {_solo_ctx.splitlines()[1] if len(_solo_ctx.splitlines())>1 else _solo_ctx}")
                    en, ru = vision_translate_from_images(
                        reg_b64, None, self.overlay.llm_cfg, extra_context=_solo_ctx)

                # Копим псевдонимы ТОЛЬКО при удачном чтении — иначе пустой ответ
                # VLM намертво заблокировал бы повтор для этого кадра.
                if en and sig:
                    _en_c = canon_en(en)
                    if _en_c != r.ocr_sig_en:
                        # На экране действительно новый текст — старые псевдонимы не нужны
                        r.ocr_sigs_done = []
                        r.ocr_sig_en = _en_c
                        # Новое поколение диалога: по нему отличаем подсказки от реплик
                        r.dialog_gen += 1
                    if not any(_sig_same(sig, s) for s in r.ocr_sigs_done):
                        r.ocr_sigs_done.append(sig)
                        del r.ocr_sigs_done[:-4]   # держим не больше 4 вариантов
                    r.ocr_sig_fails = 0
                    # Запоминаем говорящего: фильтр подсказок не должен съедать имя
                    try:
                        _nm, _ = safe_split_name_and_body(
                            en, getattr(self.overlay, "source_lang", "en"))
                        _nm = canon_en(_nm) if _nm else ""
                        if _nm and _nm not in r.known_names:
                            r.known_names.append(_nm)
                            del r.known_names[:-20]      # помним последние 20 имён
                            if GATE_DEBUG:
                                print(f"[GATE] r{idx} запомнил говорящего: {_nm!r}")
                    except Exception:
                        pass
                elif sig:
                    # VLM ничего не прочитал. Долг остаётся незакрытым, а значит L0
                    # больше не глушит кадры — без предохранителя цикл крутился бы на
                    # полной скорости. Три промаха — считаем кадр безнадёжным.
                    r.ocr_sig_fails += 1
                    if r.ocr_sig_fails >= SIG_MAX_FAILS:
                        r.ocr_sigs_done.append(sig)
                        del r.ocr_sigs_done[:-4]
                        r.ocr_sig_fails = 0
                        print(f"[GATE] r{idx} VLM трижды не прочитал кадр — подпись помечена "
                              f"отработанной, чтобы не крутить цикл")

                # 2. УМНАЯ ПРОВЕРКА (Страж №2): Нужно ли переводить?
                need_translate = True
                
                # --- FIX: Проверка на "тишину" (только имя + троеточие) ---
                if en:
                    try:
                        _nm, _bd = safe_split_name_and_body(en, getattr(self.overlay, "source_lang", "en"))
                        
                        _check = _bd if _bd else en
                        # Если текст состоит только из знаков препинания
                        if not re.sub(r"[\s.…?？!！\-~]+", "", _check) and _check.strip():
                            print(f"[SKIP-TR] Silence detected. Output: {repr(_check)}")
                            ru = _check
                            need_translate = False
                    except Exception: pass

                if (mode_idx == 1 or mode_idx == 2) and en:
                    # Параметры стабилизации
                    threshold = int(getattr(self.overlay, "en_canon_hits", 0) or 0)
                    current_hits = r.pending_hits or 0
                    
                    # Сравниваем текущий текст с прошлым (как в конце цикла)
                    current_en_canon = canon_en(en)
                    last_confirmed_canon = r.last_en_canon or ""
                    
                    similarity = SequenceMatcher(None, current_en_canon, last_confirmed_canon).ratio()
                    # Повышаем порог до 95%, чтобы не пропускать похожие фразы (например "I can" vs "I ran")
                    is_stable = similarity > 0.95  

                    if is_stable:
                        # Текст СТАБИЛЕН (тот же самый)
                        if current_hits >= threshold:
                            # УСЛОВИЕ ВЫПОЛНЕНО: Мы уже набрали нужное кол-во проверок.
                            # Значит, перевод уже готов и зафиксирован. 
                            # Останавливаем переводчик, чтобы не тратить ресурсы.
                            need_translate = False
                            
                            # Берем самый свежий готовый перевод (из pending или уже выведенный)
                            ru = r.pending_ru_raw if r.pending_ru_raw else r.last_sent_ru_raw
                            
                            # print(f"[SKIP-TR] Text stable & committed (hits {current_hits}). Freeze.")
                        else:
                            # Текст тот же, НО мы еще не набрали хиты (идет стабилизация).
                            # ТВОЯ ИДЕЯ: Продолжаем переводить, чтобы нейросеть могла уточнить результат.
                            need_translate = True
                    else:
                        # Текст ИЗМЕНИЛСЯ (новый диалог) -> Конечно переводим.
                        need_translate = True

                # Куда ставить перевод (рамки текста на кадре). От перевода это не зависит,
                # поэтому считается функцией: при показе по мере генерации она вызывается
                # перед первым черновиком, иначе — после перевода, как раньше (чтобы старый
                # перевод не переезжал на новое место, пока новый ещё не готов).
                _boxes_applied = [False]

                def _apply_boxes():
                    if _boxes_applied[0]:
                        return
                    _boxes_applied[0] = True
                    if getattr(self.overlay, "draw_over_original", False) and boxes_with_text:
                        try:
                            boxes_px = _filter_boxes_by_llm_text(boxes_with_text, en)
                            if len(boxes_px) != len(boxes_with_text):
                                print(
                                    f"[BOXES-FIX] region {idx}: filtered overlay boxes; "
                                    f"{len(boxes_with_text)} -> {len(boxes_px)}"
                                )

                            # Оверлей рисуется по ОБЪЕДИНЕНИЮ боксов, поэтому один
                            # далёкий выживший бокс утаскивает перевод вверх или вбок.
                            # Оставляем только те, что входят в блок диалога.
                            #
                            # ВАЖНО: блок берём готовый — тот, что выбран выше ПО ТЕКСТУ.
                            # Пересчитывать его здесь нельзя: после фильтра у боксов
                            # остаются голые координаты, вес считается по площади, и на
                            # короткой реплике ("Groza!") куча фоновых глифов перевешивает
                            # её по площади — перевод уезжал к ним.
                            _allowed = {(int(b[0]), int(b[1]), int(b[2]), int(b[3]))
                                        for b in (_dialog_block or ())}
                            if _allowed:
                                _kept = [b for b in boxes_px
                                         if (int(b[0]), int(b[1]), int(b[2]), int(b[3])) in _allowed]
                                if _kept:
                                    if len(_kept) != len(boxes_px):
                                        print(f"[BOXES-FIX] region {idx}: вне блока диалога отброшено "
                                              f"{len(boxes_px) - len(_kept)} боксов")
                                    boxes_px = _kept
                            h, w = gray.shape[:2]
                            if boxes_px:
                                r.text_boxes = [
                                    (x / float(w), y / float(h), bw / float(w), bh / float(h))
                                    for (x, y, bw, bh) in boxes_px
                                ]
                                # Запоминаем левый верхний угол блока: отрисовка ставит перевод именно туда
                                _top = min(boxes_px, key=lambda b: b[1])
                                r.body_anchor = (min(b[0] for b in boxes_px) / float(w), _top[1] / float(h),
                                                 _top[2] / float(w), _top[3] / float(h))
                            elif en:
                                # Рамок реплики нет, хотя VLM её прочитал: EasyOCR не замечает слишком
                                # короткий текст ("...", "Haha...") и отдаёт одну табличку с именем,
                                # которую фильтр справедливо выбрасывает. С пустым списком перевод
                                # уезжал в угол области без фона. В диалоговом окне реплики начинаются
                                # в одной точке — ставим перевод туда, где была прошлая.
                                if r.body_anchor is not None:
                                    r.text_boxes = [r.body_anchor]
                                    _where = "на место прошлой реплики"
                                else:
                                    # Прошлой реплики ещё не было — ставим под самой верхней рамкой (именем)
                                    nx, ny, nbw, nbh = min(boxes_with_text, key=lambda b: b[1])[:4]
                                    r.text_boxes = [(nx / float(w), min(0.9, (ny + 1.6 * nbh) / float(h)),
                                                     nbw / float(w), nbh / float(h))]
                                    _where = "под табличкой с именем"
                                print(f"[BOXES-FIX] region {idx}: рамки реплики нет (EasyOCR её не увидел) "
                                      f"— ставлю перевод {_where}")
                            else:
                                r.text_boxes = []
                        except Exception as e:
                            print("[OCR-BOXES] error:", e)
                            # НЕ обнуляем r.text_boxes, чтобы оверлей не пропадал из-за временной ошибки
                            # просто оставляем предыдущие боксы
                            # r.text_boxes = []
                            pass

                # 3. ВЫЗОВ ПЕРЕВОДЧИКА (Только если need_translate = True)
                _stream_last = [None]      # последний черновик, показанный на экране
                # «Только записывать»: перевод не нужен, а пока он идёт (1–2 с на большой модели),
                # автолистание успевает сменить реплику, и полный её вариант не читается
                if getattr(self.overlay, "transcript_only", False):
                    need_translate = False
                if need_translate and (mode_idx == 1 or mode_idx == 2) and en:
                    if mode_idx == 1: # DUAL
                        _on_partial = None
                        if getattr(self.overlay, "stream_tr", False):
                            def _on_partial(part, _idx=idx, _en=en):
                                # перевод показывается по мере генерации, не дожидаясь конца ответа
                                part = self._drop_ru_nameplate(_en, part) if part else part
                                if part != _stream_last[0]:
                                    _apply_boxes()
                                    _stream_last[0] = part
                                    self.textReady.emit(_idx, part)
                        _guess = None
                        if getattr(self.overlay, "guess_gender", False) and self.overlay.bound_hwnd:
                            # Имя скрыто («??») — пол говорящего по кадру игры (галочка в «Кастомизации»)
                            def _guess(_hwnd=self.overlay.bound_hwnd):
                                return guess_speaker_gender(_window_jpeg_b64(_hwnd), self.overlay.ocr_cfg_dual)
                        ru = translate_en_to_ru_text(en, self.overlay.tr_cfg_dual, on_partial=_on_partial,
                                                     guess_gender=_guess)

                    elif mode_idx == 2: # ONLINE
                        # --- УЛУЧШЕНИЕ: Отделяем имя, чтобы Гугл его не испортил ---
                        nm, bd = safe_split_name_and_body(en, getattr(self.overlay, "source_lang", "en"))
                        text_to_send = bd if bd else en

                        # Переводим только тело диалога
                        ru = online_adapter.translate_text(text_to_send)

                _apply_boxes()

                # --- DUAL: вырезаем строку с именем из RU, если в EN оно есть ---
                if en and ru:
                    ru = self._drop_ru_nameplate(en, ru)

                # На экране мог остаться черновик, который отличается от итога (итог прошёл
                # полную чистку или был забракован) — приводим экран к итогу.
                if _stream_last[0] is not None and _stream_last[0] != (ru or ""):
                    self.textReady.emit(idx, ru or "")
                    if not ru:
                        r.last_sent_ru_raw = ""
                        r.last_sent_ru_canon = ""

                if ru:
                    # канонизируем перевод
                    try:
                        ru_canon = canon_ru(ru)
                    except Exception:
                        ru_canon = (ru or "").strip().lower()

                    # канон исходного EN (есть только в DUAL, в SOLO en будет пустым)
                    try:
                        en_canon = canon_en(en) if en else ""
                    except Exception:
                        en_canon = ""

                    mode = "DUAL" if getattr(self.overlay, "dual_mode", False) else "SOLO"
                    threshold = int(getattr(self.overlay, "en_canon_hits", 0) or 0)

                    # Если EN-канона нет или порог = 0 — работаем по-старому:
                    # сразу показываем новый RU (если он не дубликат).
                    if not en_canon or threshold <= 0:
                        # (старая логика без задержки - оставляем как есть)
                        if ru_canon == (r.last_sent_ru_canon or ""):
                            print(f"[{mode}][SKIP] region {idx}: same RU canon")
                        else:
                            self.textReady.emit(idx, ru)
                            r.last_sent_ru_raw   = ru
                            r.last_sent_ru_canon = ru_canon
                            r.last_en_canon      = en_canon
                            r.pending_ru_raw = ""
                            r.pending_ru_canon = ""
                            r.pending_hits = 0

                    else:
                        # --- НАЧАЛО ИЗМЕНЕНИЯ (Fuzzy Logic) ---
                        
                        # Сравниваем текущий OCR с прошлым "стабильным"
                        similarity = SequenceMatcher(None, en_canon, (r.last_en_canon or "")).ratio()
                        is_stable = similarity > 0.85  # Порог 85% (прощает 1-2 ошибки на 10 букв)

                        if is_stable:
                            r.pending_hits = (r.pending_hits or 0) + 1
                        else:
                            # Текст реально сменился
                            r.pending_hits = 1
                            r.last_en_canon = en_canon
                        
                        # Всегда сохраняем САМЫЙ СВЕЖИЙ вариант перевода
                        r.pending_ru_raw = ru
                        r.pending_ru_canon = ru_canon

                        if r.pending_hits < threshold:
                            print(
                                f"[{mode}][PENDING] region {idx}: EN fuzzy match {similarity:.2f}, "
                                f"hits={r.pending_hits}/{threshold}"
                            )
                        else:
                            # Порог пройден, текст стабилен
                            if r.pending_ru_canon == (r.last_sent_ru_canon or ""):
                                # Если перевод такой же, как уже на экране - не спамим
                                pass 
                            else:
                                # Выводим СВЕЖИЙ (последний) перевод
                                self.textReady.emit(idx, r.pending_ru_raw)
                                r.last_sent_ru_raw   = r.pending_ru_raw
                                r.last_sent_ru_canon = r.pending_ru_canon
                                print(
                                    f"[{mode}][COMMIT] region {idx}: Stable ({similarity:.2f}) "
                                    f"-> Show RU"
                                )

                                if mode_idx in (0, 1) and commit_history_manually:
                                    try:
                                        # en - это сырой английский текст из текущего кадра (он стабилен)
                                        # r.pending_ru_raw - это готовый перевод
                                        commit_history_manually(en, r.pending_ru_raw)
                                    except Exception as e:
                                        print(f"[HISTORY] Error: {e}")
                
                elif r.last_sent_ru_raw and en:
                    # Если перевода нет (отфильтрован/пуст), но есть новый EN текст,
                    # и он отличается от того, что сейчас на экране — стираем старый перевод.
                    try:
                        curr_en_canon = canon_en(en)
                    except:
                        curr_en_canon = ""
                    
                    # Если текст сменился (например, с "Hello" на "Code 123"), а перевода нет,
                    # то мы должны убрать старый перевод ("Привет"), иначе он будет висеть вечно.
                    if curr_en_canon and r.last_en_canon and curr_en_canon != r.last_en_canon:
                         print(f"[CLEAR] region {idx}: EN changed & RU empty -> Clear screen")
                         self.textReady.emit(idx, "")
                         r.last_sent_ru_raw = ""
                         r.last_sent_ru_canon = ""
                         r.last_en_canon = ""
                         r.pending_ru_raw = ""
                         r.pending_ru_canon = ""
                         r.pending_hits = 0
                                        
                self.msleep(self.interval_ms)
            except Exception as e:
                print("Worker loop error:", e)
                self.msleep(160)


# ========== Hotkey Filter (глобальные хоткеи) ============

WM_HOTKEY, MOD_ALT, MOD_CONTROL = 0x0312, 0x0001, 0x0002
VK_Q, VK_F1, VK_F2, VK_N, VK_B, VK_D, VK_TAB, VK_UP, VK_DOWN, VK_OEM_4, VK_OEM_6 = 0x51,0x70,0x71,0x4E,0x42,0x44,0x09,0x26,0x28,0xDB,0xDD
# Alt+- / Alt+= / Alt+\ (рядом друг с другом), Alt+G вместо Alt+Tab (тот занят Windows),
# Pause голым — его не биндит ни одна игра, а глобальный перехват никому не мешает.
VK_OEM_MINUS, VK_OEM_PLUS, VK_OEM_5, VK_PAUSE, VK_G = 0xBD, 0xBB, 0xDC, 0x13, 0x47

# ======================= Настраиваемые хоткеи ==========================
# Сочетания хранятся строкой в формате Qt ("Alt+-", "Pause", "Alt+Up"), потому
# что её умеет и показывать, и разбирать сам QKeySequence — не надо изобретать
# свой формат для UI. В коды Windows переводим только в момент регистрации.
#
# Про Ctrl: в новеллах на нём висит скип диалога, а RegisterHotKey проглатывает
# только ПОЛНУЮ комбинацию — само нажатие Ctrl игра получает сразу и успевает
# пролистать текст. Поэтому в умолчаниях его нет, но запретить не можем: вдруг
# у человека игра, где Ctrl свободен.
HOTKEY_ACTIONS = [
    (1,  "toggle_overlay",  "Показать / скрыть оверлей",   "Alt+-"),
    (2,  "toggle_edit",     "Режим редактирования",        "Alt+="),
    (3,  "add_region",      "Добавить область",            "Alt+\\"),
    (4,  "bind_window",     "Привязать окно под курсором", "Alt+B"),
    (5,  "toggle_split",    "Сплит выбранной области",     "Alt+D"),
    (6,  "switch_target",   "Сменить цель редактирования", "Alt+G"),
    (7,  "speed_up",        "Скорость печати +",           "Alt+Up"),
    (8,  "speed_down",      "Скорость печати -",           "Alt+Down"),
    (9,  "lag_up",          "Лаг превью +",                "Alt+]"),
    (10, "lag_down",        "Лаг превью -",                "Alt+["),
    (11, "quit_to_config",  "Выход в настройки",           "Pause"),
]  + [
    # Шаблоны областей: Num+1 … Num+9 меняют набор областей прямо во время перевода
    (11 + n, f"preset_{n}", f"Шаблон областей {n}", f"Num+{n}") for n in range(1, 10)
]

HOTKEYS = {key: default for _hid, key, _label, default in HOTKEY_ACTIONS}

# Шаблоны областей: {"1": {"regions": [как в dump_regions_for_prefs], "saved": "23.11 14:05"}, …}.
# Отдельный файл в config — в сборку и архивы не попадает, переживает обновление программы.
PRESETS_PATH = BASE_DIR / "config" / "region_presets.json"
PRESET_SLOTS = 9


def load_region_presets() -> dict:
    if not PRESETS_PATH.exists():
        return {}
    return json.loads(PRESETS_PATH.read_text(encoding="utf-8"))


def save_region_presets(presets: dict) -> None:
    PRESETS_PATH.parent.mkdir(parents=True, exist_ok=True)
    tmp = PRESETS_PATH.with_suffix(".tmp")
    tmp.write_text(json.dumps(presets, ensure_ascii=False, indent=1), encoding="utf-8")
    tmp.replace(PRESETS_PATH)


def preset_caption(slot: int, presets: dict) -> str:
    p = presets.get(str(slot))
    if not p:
        return f"Шаблон {slot} — пусто"
    return f"Шаблон {slot} — областей: {len(p.get('regions', []))}, сохранён {p.get('saved', '?')}"

# Qt отдаёт свои коды клавиш, RegisterHotKey ждёт виртуальные коды Windows.
# Буквы и цифры совпадают один в один, остальное — таблицей.
_QT_TO_VK = {
    0x01000000: 0x1B,  # Escape
    0x01000001: 0x09,  # Tab
    0x01000004: 0x0D,  # Return
    0x01000005: 0x0D,  # Enter
    0x01000006: 0x2D,  # Insert
    0x01000007: 0x2E,  # Delete
    0x01000008: 0x13,  # Pause
    0x01000009: 0x2C,  # Print
    0x01000010: 0x24,  # Home
    0x01000011: 0x23,  # End
    0x01000012: 0x25,  # Left
    0x01000013: 0x26,  # Up
    0x01000014: 0x27,  # Right
    0x01000015: 0x28,  # Down
    0x01000016: 0x21,  # PageUp
    0x01000017: 0x22,  # PageDown
    0x01000025: 0x91,  # ScrollLock
    0x01000026: 0x90,  # NumLock
    0x20: 0x20,        # Space
    0x2D: 0xBD,        # -
    0x3D: 0xBB,        # =
    0x5B: 0xDB,        # [
    0x5D: 0xDD,        # ]
    0x5C: 0xDC,        # \
    0x3B: 0xBA,        # ;
    0x27: 0xDE,        # '
    0x2C: 0xBC,        # ,
    0x2E: 0xBE,        # .
    0x2F: 0xBF,        # /
    0x60: 0xC0,        # `
}
MOD_SHIFT, MOD_WIN = 0x0004, 0x0008

# Поле сочетания на русской раскладке записывает букву ("Ё", "Й"), а Windows нужна
# физическая клавиша. Раньше такие сочетания молча пропускались. Сопоставляем по
# положению на клавиатуре (ЙЦУКЕН над QWERTY).
_CYR_KEYS = dict(zip("ЙЦУКЕНГШЩЗХЪФЫВАПРОЛДЖЭЯЧСМИТЬБЮЁ",
                     "QWERTYUIOP[]ASDFGHJKL;'ZXCVBNM,.`"))


def parse_hotkey(seq_text: str):
    """'Alt+-' -> (модификаторы, виртуальный код) либо None, если не разобрали."""
    from PySide6.QtGui import QKeySequence
    if not seq_text:
        return None
    seq = QKeySequence.fromString(seq_text, QKeySequence.PortableText)
    if seq.isEmpty():
        return None
    try:
        comb = seq[0]
        raw = int(comb.toCombined()) if hasattr(comb, "toCombined") else int(comb)
    except Exception:
        return None

    # Числами, а не через Qt.*: в PySide6 это члены перечисления, и int() их
    # не принимает, а побитовые операции с сырым кодом клавиши нужны именно целые.
    QT_MASK, QT_SHIFT, QT_CTRL, QT_ALT, QT_META = (
        0xFE000000, 0x02000000, 0x04000000, 0x08000000, 0x10000000)
    mods_qt = raw & QT_MASK
    key = raw & ~QT_MASK

    mods = 0
    if mods_qt & QT_ALT:   mods |= MOD_ALT
    if mods_qt & QT_CTRL:  mods |= MOD_CONTROL
    if mods_qt & QT_SHIFT: mods |= MOD_SHIFT
    if mods_qt & QT_META:  mods |= MOD_WIN

    if key < 0x110000 and chr(key) in _CYR_KEYS:
        key = ord(_CYR_KEYS[chr(key)])                  # русская буква -> клавиша под ней
    QT_KEYPAD = 0x20000000
    if mods_qt & QT_KEYPAD and 0x30 <= key <= 0x39:     # Num+1 — цифровой блок, а не верхний ряд
        return mods, 0x60 + (key - 0x30)                # VK_NUMPAD0..VK_NUMPAD9
    if 0x41 <= key <= 0x5A or 0x30 <= key <= 0x39:      # A-Z, 0-9
        vk = key
    elif 0x01000030 <= key <= 0x01000047:               # F1..F24
        vk = 0x70 + (key - 0x01000030)
    else:
        vk = _QT_TO_VK.get(key)
    if not vk:
        return None
    return mods, vk


def hotkey_conflicts(mapping: dict) -> list:
    """Пары действий, которым назначено одно и то же сочетание."""
    seen, bad = {}, []
    for _hid, key, label, _d in HOTKEY_ACTIONS:
        parsed = parse_hotkey(mapping.get(key, ""))
        if not parsed:
            continue
        if parsed in seen:
            bad.append((seen[parsed], label))
        else:
            seen[parsed] = label
    return bad


class HotkeyFilter(QAbstractNativeEventFilter):
    def __init__(self, overlay:'Overlay', on_quit=None):
        super().__init__()
        self.overlay=overlay
        self._on_quit = on_quit
    def nativeEventFilter(self, et, msgptr):
        if et!="windows_generic_MSG": return False,0
        msg=wt.MSG.from_address(int(msgptr))
        if msg.message==WM_HOTKEY:
            hid=msg.wParam
            if   hid==1: self.overlay.toggle_overlay()
            elif hid==2: self.overlay.toggle_edit_mode()
            elif hid==3: self.overlay.add_region()
            elif hid==4: self.overlay.bind_window_under_cursor()
            elif hid==5: self.overlay.toggle_split_selected()
            elif hid==6: self.overlay.switch_edit_target()
            elif hid==7: self.overlay.change_speed(+10)
            elif hid==8: self.overlay.change_speed(-10)
            elif hid==9: self.overlay.change_preview_lag(+2)
            elif hid==10:self.overlay.change_preview_lag(-2)
            elif hid==11:self.overlay.quit_to_config()
            elif 12 <= hid <= 20: self.overlay.apply_preset(hid - 11)
            return True,0
        return False,0


# === helper: длина общего префикса (для smooth печати)
def _lcp_len(a: str, b: str) -> int:
    n = min(len(a), len(b)); i = 0
    while i < n and a[i] == b[i]: i += 1
    return i


# ======================== Overlay ========================

class Overlay(QWidget):
    def __init__(self, on_quit=None, start_worker_immediately: bool=False):
        super().__init__()
        self.setWindowTitle("On-screen Translator — LLM Vision")
        self.setWindowFlags(Qt.FramelessWindowHint | Qt.WindowStaysOnTopHint | Qt.Tool)
        self.setAttribute(Qt.WA_TranslucentBackground, True)
        self._drag = False
        self._drag_mode = None   # "move" | "tl" | "tr" | "bl" | "br"
        self._drag_idx  = -1
        self._drag_start_pt   = QPoint()
        self._drag_start_rect = QRect()

        self.edit_mode=True
        self.enabled_overlay=True
        self.source_lang = "en"
        self.paused=False
        self.bound_hwnd: int | None = None
        self.edit_target='display'
        self.border_w = BORDER_WIDTH
        self.split_border_w = SPLIT_BORDER_WIDTH
        self.draw_over_original: bool = False
        self.en_canon_hits: int = 0
        self.dual_mode = False
        self.bg_mode  = PANEL_BG_MODE
        self.bg_alpha = PANEL_BG_ALPHA
        self.ocr_cfg_dual = None
        self.tr_cfg_dual  = None
        self.smart_name_removal = True

        # шрифт панели
        self.font_family = "Segoe UI"
        self.font_size   = 22
        self.font_bold   = False

        self.llm_cfg = llm_cfg  # для доступа из воркера
        self._on_quit = on_quit

        # первый регион
        scr=QGuiApplication.primaryScreen().availableGeometry()
        w,h=900,220; cx,cy=scr.center().x()-w//2, scr.center().y()-h//2
        first=RegionModel(QRect(cx,cy,w,h), QRect(cx,cy,w,h), selected=True)
        first.panel=RegionPanel(self); first.panel.set_geometry(first.display_rect); first.panel.show(); first.panel.apply_acrylic()
        self.regions:[RegionModel]=[first]
        self.draw_over_original = DRAW_OVER_ORIGINAL

        self.worker=None
        self._doc_layers = []      # слои панелек областей-документов (_start_doc_layers)
        if start_worker_immediately:
            self.start_worker()

        # локальные хоткеи
        for seq in ["+", "=", Qt.Key_Plus, Qt.Key_Equal, Qt.Key_Up]:
            QShortcut(QKeySequence(seq), self, activated=lambda s=+10: self.change_speed(s))
        for seq in ["-", "_", Qt.Key_Minus, Qt.Key_Underscore, Qt.Key_Down]:
            QShortcut(QKeySequence(seq), self, activated=lambda s=-10: self.change_speed(s))
        QShortcut(QKeySequence("["), self, activated=lambda: self.change_preview_lag(-2))
        QShortcut(QKeySequence("]"), self, activated=lambda: self.change_preview_lag(+2))
        QShortcut(QKeySequence("F1"), self, activated=self.toggle_overlay)
        QShortcut(QKeySequence("F2"), self, activated=self.toggle_edit_mode)
        QShortcut(QKeySequence("N"),  self, activated=self.add_region)
        QShortcut(QKeySequence("Delete"), self, activated=self.delete_selected)
        QShortcut(QKeySequence("Tab"), self, activated=self.switch_edit_target)
        QShortcut(QKeySequence("Esc"), self, activated=lambda: QApplication.quit())

        # глобальные хоткеи
        self._hk=HotkeyFilter(self, on_quit=on_quit)
        QApplication.instance().installNativeEventFilter(self._hk)

        # Оверлей растянут на ВСЕ мониторы. Раньше он закрывал только основной, и рамка,
        # утащенная на соседний монитор, переставала рисоваться и ловить мышь. Координаты
        # областей — экранные; левый и верхний мониторы дают отрицательные, поэтому рисование
        # и мышь сдвигаются на _origin (левый верхний угол всего рабочего стола).
        virt = QGuiApplication.primaryScreen().virtualGeometry()
        self._origin = QPoint(virt.x(), virt.y())
        self.setGeometry(virt)

    def dump_regions_for_prefs(self):
        out = []
        for r in getattr(self, "regions", []):
            out.append({
                "display_rect": [r.display_rect.x(), r.display_rect.y(), r.display_rect.width(), r.display_rect.height()],
                "capture_rect": [r.capture_rect.x(), r.capture_rect.y(), r.capture_rect.width(), r.capture_rect.height()],
                "split_mode": bool(r.split_mode),
                "typing_speed_cps": int(getattr(r, "typing_speed_cps", 80)),
                "kind": r.kind,
            })
        return out

    def load_regions_from_prefs(self, lst):
        # закрыть старые панели
        try:
            for r in getattr(self, "regions", []):
                if getattr(r, "panel", None):
                    r.panel.close()
        except Exception:
            pass
        self.regions = []

        if not lst:
            # если пусто — создать одну стандартную область
            scr = QGuiApplication.primaryScreen().availableGeometry()
            w, h = 900, 220
            cx, cy = scr.center().x() - w//2, scr.center().y() - h//2
            first = RegionModel(QRect(cx, cy, w, h), QRect(cx, cy, w, h), selected=True)
            first.panel = RegionPanel(self)
            first.panel.set_geometry(first.display_rect)
            first.panel.show()
            first.panel.apply_acrylic()
            self.regions = [first]
            self.update()
            return

        # Область из настроек могла быть сохранена на другом мониторе или при другом
        # разрешении (например, настройки достались от чужого ПК). Если она не попадает
        # на экран — ставим по центру, иначе её не видно и не достать мышью.
        area = QGuiApplication.primaryScreen().availableGeometry()
        def _visible(x, y, w, h) -> bool:
            for scr_ in QGuiApplication.screens():      # хватит, что видна на любом мониторе
                i = scr_.geometry().intersected(QRect(x, y, w, h))
                if i.width() >= 60 and i.height() >= 30:
                    return True
            return False

        # Новый набор собирается отдельно и подменяется целиком: шаблон можно включить посреди
        # перевода, и поток захвата не должен увидеть наполовину собранный список
        new_regions = []
        for it in lst:
            dx, dy, dw, dh = it.get("display_rect", [0, 0, 900, 220])
            cx, cy, cw, ch = it.get("capture_rect", [dx, dy, dw, dh])
            if not _visible(dx, dy, dw, dh) or not _visible(cx, cy, cw, ch):
                print(f"[UI] область из настроек за пределами экрана "
                      f"(показ {dx},{dy} {dw}x{dh}; захват {cx},{cy} {cw}x{ch}) — ставлю по центру")
                dw, dh = min(900, area.width()), min(220, area.height())
                dx, dy = area.x() + (area.width() - dw) // 2, area.y() + (area.height() - dh) // 2
                cx, cy, cw, ch = dx, dy, dw, dh
            split = bool(it.get("split_mode", False))
            spd   = int(it.get("typing_speed_cps", 80))
            kind = "document" if it.get("kind") == "document" else "dialog"
            rm = RegionModel(QRect(dx, dy, dw, dh), QRect(cx, cy, cw, ch),
                        selected=False, split_mode=split, typing_speed_cps=spd, kind=kind)
            rm.panel = RegionPanel(self)
            rm.panel.set_geometry(rm.display_rect)
            rm.panel.show()
            rm.panel.apply_acrylic()
            new_regions.append(rm)

        if new_regions:
            new_regions[-1].selected = True
        self.regions = new_regions
        self.update()
    
    def start_worker(self):
        if self.worker is None:
            self.worker=CaptureWorker(self, interval_ms=50)
            self.worker.textReady.connect(self.on_text_ready)
            self.worker.start()
        self._start_doc_layers()

    # ---- области-документы ----
    def _start_doc_layers(self):
        """Для каждой области-документа — свой слой панелек и обработчик полноэкранного режима,
        который ищет блоки текста только внутри рамки. Настройки (модель, язык, шрифт, фон)
        те же, что у обычного перевода; их выставляет ConfigWindow._start перед запуском."""
        self._stop_doc_layers()
        hwnd = self.bound_hwnd
        if not hwnd:
            return
        try:
            scale = (user32.GetDpiForWindow(int(hwnd)) or 96) / 96.0
        except Exception as e:
            print("[DOC] не узнал масштаб окна игры, беру 100%:", e)
            scale = 1.0
        vis = getattr(self, "doc_visual", {}) or {}
        for r in self.regions:
            if r.kind != "document":
                continue
            layer = fullscreen_overlay.FullscreenOverlay(host_mode=True)
            layer.llm_cfg = llm_cfg
            layer.ocr_cfg_dual = getattr(self, "ocr_cfg_dual", None)
            layer.tr_cfg_dual = getattr(self, "tr_cfg_dual", None)
            layer.source_lang = getattr(self, "source_lang", "en")
            layer.work_mode_idx = getattr(self, "work_mode_idx", 0)
            layer.capture_fps = float(MAX_OCR_FPS)
            layer.ocr_reader_factory = get_easyocr_reader
            layer.parallel = 2      # лишние запросы подождут в очереди сервера; слоты не меняем
            layer.dpr = scale
            layer.bound_hwnd = hwnd
            layer.font_family = getattr(self, "font_family", "Segoe UI")
            layer.font_size = int(getattr(self, "font_size", 20))
            layer.font_bold = bool(getattr(self, "font_bold", False))
            for k in ("bg_mode", "bg_alpha", "box_bg_mode", "box_bg_alpha"):
                if k in vis:
                    setattr(layer, k, vis[k])
            # рамка области — в физических пикселях, как у обычного захвата
            layer.clip = (lambda rg=r: _logical_to_physical(
                rg.capture_rect if rg.split_mode else rg.display_rect, self))
            if r.panel:
                r.panel.hide()      # панель «диалога» документу не нужна, перевод — на панельках слоя
            layer.start_worker()    # сам слой не показываем: панельки — отдельные окна
            self._doc_layers.append(layer)
            print(f"[DOC] область-документ {r.display_rect.x()},{r.display_rect.y()} "
                  f"{r.display_rect.width()}x{r.display_rect.height()}: перевод по блокам")

    def _stop_doc_layers(self):
        for layer in getattr(self, "_doc_layers", []):
            layer.stop_worker()
            layer.close()
            layer.deleteLater()
        self._doc_layers = []
        for r in self.regions:
            if r.kind == "document" and r.panel and self.enabled_overlay:
                r.panel.show()

    def _doc_layers_visible(self, on: bool):
        for layer in getattr(self, "_doc_layers", []):
            layer.set_paused(not on)

    def stop_worker(self):
        """Корректно останавливаем поток захвата, чтобы не ловить QThread crash."""
        self._stop_doc_layers()
        w = self.worker
        if w is None:
            return

        try:
            # даём потоку шанс завершиться сам
            w.stop()
        except Exception as e:
            print("[Worker] stop() error:", e)

        # ждём разумное время
        if not w.wait(2000):
            print("[Worker] still running after 2s, forcing terminate()")
            try:
                # жёстко прибиваем поток, чтобы он не пережил объект QThread
                w.terminate()
            except Exception as e:
                print("[Worker] terminate() error:", e)
            w.wait(2000)

        self.worker = None

    # ---- рисуем рамки в режиме правки ----
    def paintEvent(self,_e):
        if not self.enabled_overlay: return
        # Первые секунды после запуска перевода область видна рамкой: пока перевода нет,
        # на экране иначе нет вообще ничего, и непонятно, запустилась ли программа и куда смотреть.
        hint = (not self.edit_mode) and time.time() < getattr(self, "hint_until", 0.0)
        if not self.edit_mode and not hint: return
        p=QPainter(self); p.setRenderHint(QPainter.Antialiasing,True)
        p.translate(-self._origin)          # рисуем в экранных координатах
        if hint:
            for r in self.regions:
                rect = r.capture_rect if r.split_mode else r.display_rect
                pen = QPen(QColor(0,200,255,230)); pen.setStyle(Qt.DashLine); pen.setWidth(2)
                p.setPen(pen); p.setBrush(Qt.NoBrush); p.drawRect(rect)
                tip = QRect(rect.left(), rect.top()-26, 520, 22)
                p.fillRect(tip, QColor(0,0,0,170))
                p.setPen(QColor(255,255,255)); p.setFont(QFont("Segoe UI",10))
                p.drawText(tip.adjusted(6,0,0,0), Qt.AlignLeft|Qt.AlignVCenter,
                           getattr(self, "hint_text", "")
                           or "Область перевода: текст игры должен попадать в эту рамку")
            return
        # Почти невидимая полоса вдоль линии рамки и квадраты углов. Окно оверлея прозрачное, а
        # Windows отдаёт клик окну только там, где у него непрозрачный пиксель: раньше рамку можно
        # было схватить лишь ровно за линию в пару пикселей — «раз через раз». Внутри области
        # ничего не рисуем: туда клик всегда уходит в игру.
        band = self._frame_band()
        corner = max(HANDLE, 2 * band)
        catch = QColor(0, 0, 0, 1)
        for r in self.regions:
            for rect in ([r.display_rect, r.capture_rect] if r.split_mode else [r.display_rect]):
                l, t, rr, b = rect.left(), rect.top(), rect.right(), rect.bottom()
                p.fillRect(QRect(l - band, t - band, rect.width() + 2 * band, 2 * band), catch)   # верх
                p.fillRect(QRect(l - band, b - band, rect.width() + 2 * band, 2 * band), catch)   # низ
                p.fillRect(QRect(l - band, t + band, 2 * band, rect.height() - 2 * band), catch)  # лево
                p.fillRect(QRect(rr - band, t + band, 2 * band, rect.height() - 2 * band), catch) # право
                for cx, cy in ((l, t), (rr, t), (l, b), (rr, b)):                                 # углы
                    p.fillRect(QRect(cx - corner, cy - corner, 2 * corner, 2 * corner), catch)
        for r in self.regions:
            doc = r.kind == "document"
            if r.selected:
                pen = QPen(QColor(80,220,120,230) if doc else QColor(0,200,255,230))
            else:
                pen = QPen(QColor(120,220,150,140) if doc else QColor(255,255,255,120))
            pen.setWidth(int(getattr(self, "border_w", BORDER_WIDTH)))
            p.setPen(pen)
            p.drawRect(r.display_rect); self._handles(p, r.display_rect, QColor(0,200,255,230))
            if r.split_mode:
                pen2=QPen(QColor(255,165,0,220)); pen2.setStyle(Qt.DashLine)
                pen2.setWidth(int(getattr(self, "split_border_w", SPLIT_BORDER_WIDTH)))
                p.setPen(pen2)
                p.drawRect(r.capture_rect); self._handles(p, r.capture_rect, QColor(255,165,0,220))
            tip=QRect(r.display_rect.left(), r.display_rect.top()-24, 900, 20)
            p.fillRect(tip, QColor(0,0,0,110))
            p.setPen(QColor(255,255,255)); p.setFont(QFont("Segoe UI",10))
            m = "[CAPTURE]" if (self.edit_target=='capture' and r.split_mode) else "[DISPLAY]"
            kind = "ДОКУМЕНТ" if doc else "ДИАЛОГ"
            p.drawText(tip, Qt.AlignLeft|Qt.AlignVCenter,
                       f"{m} {kind} (правый клик — сменить)  Скорость: {r.typing_speed_cps} | (Alt+↑/↓, Alt+[ ]) | Alt+D — split | Alt+G — переключить | Pause — выход в настройки")

    def _active_rect(self, r):
        return r.capture_rect if (self.edit_target == 'capture' and r.split_mode) else r.display_rect

    def _set_active_rect(self, r, rect: QRect):
        rect = QRect(rect)
        if self.edit_target == 'capture' and r.split_mode:
            r.capture_rect = rect
        else:
            r.display_rect = rect
            if r.panel:
                r.panel.set_geometry(r.display_rect)
                r.panel.sync_text(r.display_text)

    def _hit_handle(self, rect: QRect, pos: QPoint):
        """Что делает нажатие в этой точке: угол (tl/tr/bl/br) тянет рамку, линия рамки двигает
        её, внутри области — ничего (клик уходит в игру: область всегда прозрачна для мыши).
        Линия ловит клик полосой _frame_band() по обе стороны, углы — квадратом побольше."""
        band = self._frame_band()
        corner = max(HANDLE, 2 * band)
        x, y = pos.x(), pos.y()
        l, r, t, b = rect.left(), rect.right(), rect.top(), rect.bottom()
        if not (l - band <= x <= r + band and t - band <= y <= b + band):
            return None
        on_frame = min(abs(x - l), abs(x - r), abs(y - t), abs(y - b)) <= band
        in_l, in_r = abs(x - l) <= corner, abs(x - r) <= corner
        in_t, in_b = abs(y - t) <= corner, abs(y - b) <= corner
        if in_t and in_l: return "tl"
        if in_t and in_r: return "tr"
        if in_b and in_l: return "bl"
        if in_b and in_r: return "br"
        return "move" if on_frame else None

    @staticmethod
    def _frame_band() -> int:
        """Ширина полосы вокруг линии рамки, которая ловит мышь (в каждую сторону)."""
        return max(HANDLE // 2, 8)

    def _update_cursor(self, pos: QPoint):
        for r in reversed(self.regions):
            hit = self._hit_handle(self._active_rect(r), pos)
            if hit in ("tl","br"):
                self.setCursor(Qt.SizeFDiagCursor); return
            if hit in ("tr","bl"):
                self.setCursor(Qt.SizeBDiagCursor); return
            if hit == "move":
                self.setCursor(Qt.SizeAllCursor);   return
        self.setCursor(Qt.ArrowCursor)

    # ---- шаблоны областей ----
    def save_preset(self, slot: int):
        """Текущий набор областей — в шаблон с этим номером (перезаписывает)."""
        presets = load_region_presets()
        presets[str(slot)] = {"regions": self.dump_regions_for_prefs(),
                              "saved": datetime.now().strftime("%d.%m %H:%M")}
        save_region_presets(presets)
        print(f"[PRESET] шаблон {slot} сохранён: областей {len(self.regions)}")
        self.flash(f"Шаблон {slot} сохранён (областей: {len(self.regions)})")

    def apply_preset(self, slot: int):
        """Заменяет все области областями шаблона — и в режиме правки, и посреди перевода."""
        p = load_region_presets().get(str(slot))
        if not p or not p.get("regions"):
            print(f"[PRESET] шаблон {slot} пуст")
            self.flash(f"Шаблон {slot} пуст — сохраните его: правый клик по рамке в режиме правки")
            return
        running = self.worker is not None
        if running:
            self._stop_doc_layers()
        self.load_regions_from_prefs(p["regions"])
        for r in self.regions:
            if r.panel:
                r.panel.setVisible(self.enabled_overlay)
        if running:
            self._start_doc_layers()
            self._doc_layers_visible(self.enabled_overlay and not self.edit_mode)
        print(f"[PRESET] шаблон {slot}: областей {len(self.regions)}")
        self.flash(f"Шаблон {slot}")

    def flash(self, text: str, sec: float = 1.6):
        """Короткая надпись у рамок: в режиме правки — всплывашкой у курсора, во время перевода —
        пунктиром рамок с подписью (как подсказка при запуске)."""
        if self.edit_mode:
            QToolTip.showText(QCursor.pos(), text)
            return
        self.hint_text = text
        self.hint_until = time.time() + sec
        self.update()
        QTimer.singleShot(int(sec * 1000) + 100, self.update)

    def _region_menu(self, pos: QPoint, global_pos: QPoint):
        """Правый клик по области в режиме правки: выбор типа области."""
        hit = None
        for r in reversed(self.regions):
            if r.display_rect.contains(pos) or (r.split_mode and r.capture_rect.contains(pos)):
                hit = r
                break
        if hit is None:
            return
        for k in self.regions:
            k.selected = k is hit
        menu = QMenu(self)
        a_dlg = menu.addAction("Диалог — реплики и новеллы: одна панель на всю область")
        a_doc = menu.addAction("Документ — записки, таблицы, меню: перевод на месте каждого блока")
        for a, kind in ((a_dlg, "dialog"), (a_doc, "document")):
            a.setCheckable(True)
            a.setChecked(hit.kind == kind)
        menu.addSeparator()
        sub = menu.addMenu("Сохранить области как шаблон")
        presets = load_region_presets()
        save_actions = {}
        for n in range(1, PRESET_SLOTS + 1):
            key = HOTKEYS.get(f"preset_{n}") or ""
            act = sub.addAction(preset_caption(n, presets) + (f"   [{key}]" if key else ""))
            save_actions[act] = n
        chosen = menu.exec(global_pos)
        if chosen is None:
            return
        if chosen in save_actions:
            self.save_preset(save_actions[chosen])
            return
        new_kind = "document" if chosen is a_doc else "dialog"
        if new_kind != hit.kind:
            hit.kind = new_kind
            if hit.panel:
                hit.panel.sync_text("")
            if self.worker is not None:          # перевод идёт — пересобрать слои документов
                self._start_doc_layers()
                self._doc_layers_visible(self.enabled_overlay and not self.edit_mode)
        self.update()

    def mousePressEvent(self, e):
        if not (self.enabled_overlay and self.edit_mode): return
        if e.button() == Qt.RightButton:
            self._region_menu(e.position().toPoint() + self._origin, e.globalPosition().toPoint())
            return
        if e.button() != Qt.LeftButton: return
        pos = e.position().toPoint() + self._origin     # в экранные координаты
        for i in range(len(self.regions)-1, -1, -1):
            r = self.regions[i]
            hit = self._hit_handle(self._active_rect(r), pos)
            if hit:
                for k in self.regions: k.selected = False
                r.selected = True
                self._drag = True; self._drag_mode = hit; self._drag_idx  = i
                self._drag_start_pt = pos; self._drag_start_rect = QRect(self._active_rect(r))
                self.update(); return

    def mouseMoveEvent(self, e):
        pos = e.position().toPoint() + self._origin
        if not (self.enabled_overlay and self.edit_mode):
            return
        if not self._drag:
            self._update_cursor(pos)
            return
        if not (0 <= self._drag_idx < len(self.regions)): return
        r = self.regions[self._drag_idx]
        start = self._drag_start_rect
        dx = pos.x() - self._drag_start_pt.x()
        dy = pos.y() - self._drag_start_pt.y()

        MIN_W, MIN_H = 80, 50
        rect = QRect(start)

        if self._drag_mode == "move":
            rect.moveTo(start.x() + dx, start.y() + dy)
        else:
            x1, y1, x2, y2 = rect.left(), rect.top(), rect.right(), rect.bottom()
            if "t" in self._drag_mode: y1 = start.top() + dy
            if "b" in self._drag_mode: y2 = start.bottom() + dy
            if "l" in self._drag_mode: x1 = start.left() + dx
            if "r" in self._drag_mode: x2 = start.right() + dx
            if x2 < x1: x1, x2 = x2, x1
            if y2 < y1: y1, y2 = y2, y1
            rect = QRect(QPoint(x1, y1), QPoint(x2, y2))

        if rect.width()  < MIN_W: rect.setWidth(MIN_W)
        if rect.height() < MIN_H: rect.setHeight(MIN_H)

        self._set_active_rect(r, rect)
        self.update()

    def mouseReleaseEvent(self, e):
        if e.button() == Qt.LeftButton and self._drag:
            self._drag = False; self._drag_mode = None; self._drag_idx  = -1
            self._update_cursor(e.position().toPoint() + self._origin)

    def _handles(self,p,rect,color):
        hs=HANDLE
        p.fillRect(QRect(rect.left()-hs//2,  rect.top()-hs//2, hs, hs), color)
        p.fillRect(QRect(rect.right()-hs//2, rect.top()-hs//2, hs, hs), color)
        p.fillRect(QRect(rect.left()-hs//2,  rect.bottom()-hs//2, hs, hs), color)
        p.fillRect(QRect(rect.right()-hs//2, rect.bottom()-hs//2, hs, hs), color)

    def on_text_ready(self, idx:int, ru:str):
        if REQUIRE_BOUND_WINDOW and not self.bound_hwnd:
            return
        if not (0 <= idx < len(self.regions)): return
        if not self.enabled_overlay or self.paused: return

        r = self.regions[idx]
        # INSTANT
        if RENDER_MODE == "instant":
            if ru != r.last_rendered_instant:
                r.last_rendered_instant = ru
                r.target_ru = r.i_text = ru
                r.display_idx = len(ru)
                r.display_text = ru
                if r.panel: r.panel.sync_text(ru)
            return

        # SMOOTH
        if ru != r.i_text:
            r.i_text = ru
            common = _lcp_len(r.i_text, r.target_ru)
            r.target_ru = r.i_text
            if common < r.display_idx: r.display_idx = common

        self._ensure_timer(r)
        if r.panel:
            r.display_text = r.target_ru[:r.display_idx]
            r.panel.sync_text(r.display_text)

    def _ensure_timer(self, r: 'RegionModel'):
        if RENDER_MODE != "smooth": return
        if r.typing_timer is None:
            r.typing_timer = QTimer(self)
            r.typing_timer.timeout.connect(lambda rr=r: self._tick(rr))
            r.typing_timer.start(16)
        elif not r.typing_timer.isActive():
            r.typing_timer.start(16)

    def _tick(self, r: 'RegionModel'):
        # эмуляция печати
        r.typing_accum += r.typing_speed_cps * 0.016
        k = int(r.typing_accum)
        if k <= 0: return
        r.typing_accum -= k
        if r.display_idx >= len(r.target_ru):
            if r.typing_timer and r.typing_timer.isActive(): r.typing_timer.stop()
            return
        r.display_idx = min(len(r.target_ru), r.display_idx + k)
        r.display_text = r.target_ru[:r.display_idx]
        if r.panel: r.panel.sync_text(r.display_text)

    # управление
    def showEvent(self,e:QEvent):
        super().showEvent(e)
        hwnd=int(self.winId())
        try:
            ctypes.windll.user32.SetWindowDisplayAffinity(hwnd, 0x11)
        except Exception: pass
        self.register_hotkeys()
        for r in self.regions:
            if r.panel is None:
                r.panel = RegionPanel(self); r.panel.show(); r.panel.apply_acrylic()
            r.panel.set_geometry(r.display_rect); r.panel.sync_text(r.display_text)

    def register_hotkeys(self):
        """Регистрирует горячие клавиши из HOTKEYS, сначала сняв прежние.
        Сочетания берём из настроек (вкладка «Кастомизация»), а не из констант: на коротких
        клавиатурах может не быть Pause. Раньше регистрация шла один раз — при первом показе
        оверлея, ДО загрузки настроек, — и свои сочетания не работали никогда, а повторная
        регистрация отказывала: номера были заняты этим же окном."""
        u32 = ctypes.WinDLL("user32", use_last_error=True)
        hwnd = int(self.winId())
        for hid, key, label, default in HOTKEY_ACTIONS:
            u32.UnregisterHotKey(hwnd, hid)
            seq = HOTKEYS.get(key) or default
            parsed = parse_hotkey(seq)
            if not parsed:
                print(f"[HOTKEY] не разобрал сочетание {seq!r} для «{label}» — пропускаю")
                continue
            mods, vk = parsed
            if not u32.RegisterHotKey(hwnd, hid, mods, vk):
                err = ctypes.get_last_error()
                why = "занята другим приложением" if err == 1409 else f"ошибка Windows {err}"
                print(f"[HOTKEY] НЕ удалось зарегистрировать {seq} — «{label}» ({why})")

    def closeEvent(self,e:QEvent):
        hwnd=int(self.winId())
        for hid, *_ in HOTKEY_ACTIONS: ctypes.windll.user32.UnregisterHotKey(hwnd, hid)
        self.stop_worker()
        for r in self.regions:
            try:
                if r.panel: r.panel.close()
            except Exception: pass
        super().closeEvent(e)

    def toggle_overlay(self):
        self.enabled_overlay=not self.enabled_overlay
        for r in self.regions:
            if r.panel: r.panel.setVisible(self.enabled_overlay and not (r.kind == "document" and self._doc_layers))
        self._doc_layers_visible(self.enabled_overlay and not self.edit_mode)
        self.update()

    def toggle_edit_mode(self):
        """
        Переключить режим правки рамок.

        Пока включён edit_mode — ставим паузу захвата, чтобы тяжёлые модели
        не забивали процесс и рамка гарантированно отрисовывалась.
        """
        new_state = not self.edit_mode
        self.edit_mode = new_state

        # пока редактируем область — ставим паузу захвата
        # CaptureWorker.run смотрит на overlay.paused
        self.paused = new_state
        # переводы документов прячем, чтобы видеть рамки; обработчики документов тоже на паузе
        self._doc_layers_visible(self.enabled_overlay and not new_state)

        # панели всегда прозрачны для мыши, двигаем именно рамку overlay
        for r in self.regions:
            if r.panel:
                r.panel.setAttribute(Qt.WA_TransparentForMouseEvents, True)

        # при входе в режим правки – гарантированно показываем и поднимаем overlay
        if self.edit_mode:
            self.show()
            self.raise_()

        # при высокой нагрузке update() может отложиться — форсим немедленную отрисовку
        self.repaint()

    def switch_edit_target(self):
        self.edit_target = 'capture' if (self.edit_target=='display') else 'display'
        QMessageBox.information(self,"Режим правки","Правим CAPTURE" if self.edit_target=='capture' else "Правим DISPLAY")

    def change_speed(self, delta:int):
        for r in self.regions:
            if r.selected:
                r.typing_speed_cps = max(5, min(400, r.typing_speed_cps + delta))
                break
        self.update()

    def change_preview_lag(self, delta:int):
        pass

    def bind_window_under_cursor(self):
        x,y=win32api.GetCursorPos()
        hwnd=win32gui.WindowFromPoint((x,y))
        if hwnd==int(self.winId()):
            hwnd=win32gui.WindowFromPoint((x,y+5))
        if hwnd and win32gui.IsWindow(hwnd):
            self.bound_hwnd=hwnd
            title=win32gui.GetWindowText(hwnd) or "без заголовка"
            QMessageBox.information(self,"Привязка окна",f"Захват привязан к окну:\n{title}")
        else:
            QMessageBox.warning(self,"Привязка окна","Не удалось определить окно под курсором.")

    def add_region(self):
        scr=QGuiApplication.primaryScreen().availableGeometry(); w,h=900,220
        x=scr.center().x()-w//2; y=scr.center().y()-h//2
        for r in self.regions: r.selected=False
        r=RegionModel(QRect(x,y,w,h), QRect(x,y,w,h), selected=True)
        r.panel=RegionPanel(self); r.panel.set_geometry(r.display_rect); r.panel.show(); r.panel.apply_acrylic()
        r.last_sent_ru_raw = r.last_sent_ru_canon = ""
        r.pending_ru_raw = r.pending_ru_canon = ""
        r.pending_hits = 0
        self.regions.append(r); self.update()

    def delete_selected(self):
        keep=[]
        for r in self.regions:
            if r.selected:
                try:
                    if r.panel: r.panel.close()
                except Exception: pass
            else:
                keep.append(r)
        self.regions = keep or self.regions
        if self.regions: self.regions[-1].selected=True
        self.update()

    def toggle_split_selected(self):
        for r in self.regions:
            if r.selected:
                if not r.split_mode:
                    r.split_mode = True
                    r.capture_rect = QRect(r.display_rect)   # старт — копия
                    self.edit_target = 'capture'
                    QMessageBox.information(self, "Split",
                        "Раздельный режим. Сейчас правим CAPTURE (Tab — переключить).")
                else:
                    r.split_mode = False
                    r.capture_rect = QRect(r.display_rect)
                break
        self.update()

    def quit_to_config(self):
        # 1) остановить захватчик
        self.stop_worker()
        # 2) жёстко остановить llama-server (если запущен через автозапуск)
        try:
            _stop_llama_server()
        except Exception:
            pass
        try:
            _stop_llama_server2()
        except Exception:
            pass
        # 3) вернуть оверлей в режим редактирования (область остаётся)
        self.enabled_overlay = True
        self.edit_mode = True
        for r in getattr(self, 'regions', []):
            if getattr(r, 'panel', None) is None:
                r.panel = RegionPanel(self)
                r.panel.show()
                r.panel.apply_acrylic()
            r.panel.set_geometry(r.display_rect)
            r.panel.sync_text(r.display_text)
        # 4) показать оверлей (на случай, если был спрятан) и вернуть окно настроек
        self.hide()
        if callable(self._on_quit):
            try:
                self._on_quit()
            except Exception:
                pass


# ============ Параметры, которые раньше были полями в настройках ============
# Убраны из интерфейса: для перевода их крутить незачем, а половина ничего не делала.
GEN_TOP_P = 1.0            # без отсечения по вероятности
GEN_TOP_K = 0              # выключено
GEN_REPEAT_PENALTY = 1.0   # без штрафа за повтор
GEN_SEED = 0
EN_CANON_HITS = 1          # сколько раз подряд должен совпасть прочитанный текст до перевода
TR_MAX_TOKENS_FACTOR = 2   # лимит ответа переводчика = лимит OCR × 2 (русский текст длиннее)
# Значения, которые действуют, пока не включены «Расширенные настройки»
BASE_BATCH = 512
BASE_UBATCH = 256
# Gemma 4 обрабатывает токены картинки одним куском, и он обязан влезть в ubatch, иначе
# llama-server падает ("non-causal attention requires n_ubatch >= n_tokens"). Область
# 1846x693 уже не влезала в 256 — проверено 2026-10-15, с 512 работает.
MMPROJ_MIN_UBATCH = 512
BASE_TEMP = 0.2
# Значения при первом запуске (когда файла настроек ещё нет)
DEF_CTX_OCR = 10000        # DUAL на одной модели: сервер делит это на два слота, по 5000 на запрос
DEF_CTX_TR = 5000          # отдельный сервер перевода (DUAL на двух моделях)
DEF_CTX_SOLO = 8192
DEF_OCR_MAX_TOKENS = 1024
FS_PARALLEL = 4            # слотов у сервера в полноэкранном режиме (DUAL/ONLINE)

# =================== Автостарт llama-server ===============

def _q(p): return f'"{str(p)}"'

# Ускоритель генерации (speculative decoding в llama.cpp, тип draft-mtp). Бывает двух видов:
#   "builtin" — MTP-голова зашита в саму модель (Qwen 3.5 MTP), отдельного файла нет;
#   путь      — отдельный маленький файл-драфт (Gemma 4 "…-it-assistant…gguf").
# Какой ускоритель подходит какой модели — записано в assets/models.json (поля "mtp" и
# "draft"), туда это попадает из tools/model_sources.json.
USE_DRAFT = True
# Сколько токенов драфт предлагает за раз. Параметр капризный, 3 — проверенная середина;
# в настройки не выносим нарочно.
SPEC_DRAFT_N_MAX = 3


def _load_model_presets() -> list:
    json_path = BASE_DIR / "assets" / "models.json"
    if not json_path.exists():
        return []
    with open(json_path, "r", encoding="utf-8") as f:
        return json.load(f)


def draft_filenames() -> set[str]:
    """Имена файлов-драфтов из списка моделей: в выпадающих списках моделей им не место."""
    return {str((p.get("draft") or {}).get("filename", "")).lower()
            for p in _load_model_presets()} - {""}


def resolve_draft(model_path) -> str:
    """Ускоритель для модели: '' (нет), 'builtin' (встроенный MTP) или путь к файлу драфта.
    Модель из каталога — как записано в каталоге. Своя модель (в каталоге её нет):
    пометка "(MTP)" в имени файла = ускоритель встроен; иначе ищем в папке подходящий
    файл драфта (то же семейство и размер, как в окне загрузки)."""
    if not USE_DRAFT or not model_path:
        return ""
    name = Path(str(model_path)).name.lower()
    for p in _load_model_presets():
        quants = (p.get("quants") or {}).values()
        if not any(str(q.get("filename", "")).lower() == name for q in quants):
            continue
        if p.get("mtp"):
            return "builtin"
        fname = (p.get("draft") or {}).get("filename", "")
        if not fname:
            return ""
        for root in (Path(str(model_path)).parent, BASE_DIR/"models"/"llm", BASE_DIR/"models"/"lmm"):
            if (root / fname).exists():
                return str(root / fname)
        print(f"[LLM] ускоритель для {name} не скачан ({fname}) — запуск без него")
        return ""

    # --- своя модель ---
    if "(mtp)" in name:
        print(f"[LLM] {name}: пометка (MTP) в имени — включаю встроенный ускоритель")
        return "builtin"
    folder = str(Path(str(model_path)).parent)
    for row in build_local_presets(folder, _load_model_presets()):
        if any(str(q.get("filename", "")).lower() == name for q in row["quants"].values()):
            if row.get("draft_files"):
                path = os.path.join(folder, row["draft_files"][0])
                print(f"[LLM] {name}: в папке найден подходящий ускоритель {row['draft_files'][0]}")
                return path
            break
    return ""


def scan_gguf(roots: list[Path]) -> tuple[list[str], list[str]]:
    models=[]; projs=[]
    drafts = draft_filenames()
    for root in roots:
        if not root.exists(): continue
        for p in root.rglob("*.gguf"):
            name=p.name.lower()
            if "mmproj" in name: projs.append(str(p))
            elif name in drafts or _looks_like_draft(str(p)): continue
            else: models.append(str(p))
    models.sort(); projs.sort()
    return models, projs

_RE_LLAMA_DEV = re.compile(
    r"^\s*((?:CUDA|Vulkan|ROCm|HIP|SYCL|Metal|OpenCL|CPU|RPC)\d*)\s*:\s*(.+?)\s*$")
_DEV_CACHE: dict[str, list] = {}


def list_llama_devices(exe: str, force: bool = False) -> list[tuple[str, str]]:
    """
    Спрашиваем у llama-server, какие устройства он видит: [("Vulkan0", "AMD Radeon RX 7800 XT (...)"), ...]

    Зачем: CUDA-сборка перечисляет только карты NVIDIA, а Vulkan-сборка — ВСЁ,
    что умеет Vulkan, включая встроенную графику процессора. llama.cpp по
    умолчанию раскидывает слои по всем найденным устройствам, и на связке
    "дискретка + встройка" падает с нарушением доступа прямо на подгонке
    параметров под память. Поэтому пользователю нужен явный выбор.
    Опрос стоит ~200 мс, результат кэшируется на путь к exe.
    """
    exe = str(exe or "")
    if not exe:
        return []
    if not force and exe in _DEV_CACHE:
        return _DEV_CACHE[exe]
    devs: list[tuple[str, str]] = []
    try:
        r = subprocess.run([exe, "--list-devices"], capture_output=True, text=True,
                           timeout=30, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000))
        grab = False
        for line in (r.stdout or "").splitlines():
            if "Available devices" in line:
                grab = True
                continue
            if not grab:
                continue
            m = _RE_LLAMA_DEV.match(line)
            if m:
                devs.append((m.group(1), m.group(2)))
            elif line.strip():
                break
    except Exception as e:
        print("[LLM] не удалось опросить устройства:", e)
    _DEV_CACHE[exe] = devs
    if devs:
        print("[LLM] устройства llama.cpp: " + ", ".join(f"{k} ({v})" for k, v in devs))
    return devs


def rebuild_server_cmd(exe, model, mmproj, *, host, port, ctx, batch, ubatch, parallel, ngl, use_fa=False, cache_type="q8_0", device=""):
    cmd = [exe, "-m", model]
    # Явный выбор устройства. Пусто = поведение llama.cpp по умолчанию (все сразу),
    # что ломается на машинах с дискреткой + встройкой.
    if device:
        cmd += ["--device", str(device)]
    if mmproj:
        cmd += ["--mmproj", mmproj]
        if int(ubatch) < MMPROJ_MIN_UBATCH:
            print(f"[LLM] ubatch {ubatch} -> {MMPROJ_MIN_UBATCH}: серверу с глазами меньше нельзя, "
                  f"большая картинка его роняет")
            ubatch = MMPROJ_MIN_UBATCH
        batch = max(int(batch), int(ubatch))      # batch не может быть меньше ubatch

    # === ОПТИМИЗАЦИЯ КЭША (Выбор пользователя) ===
    # q8_0 - стандарт (хорошее сжатие, почти без потерь)
    # q4_0 - сильное сжатие (экономит память, чуть хуже точность)
    # f16  - без сжатия (жрет много памяти)
    cmd += ["-ctk", str(cache_type), "-ctv", str(cache_type)]
    
    # Flash Attention
    if use_fa:
        cmd += ["-fa", "on"]
    # ===================

    # Думающие модели (Gemma 4 и подобные) по умолчанию тратят сотни токенов на
    # размышления, а при reasoning-format=deepseek кладут их в reasoning_content —
    # в message.content остаётся ПУСТО, и перевод не появляется вовсе. В логе это
    # выглядит как "n_gen = 620" на сервере и пустой ответ у клиента.
    # Переводчику размышления не нужны: задача механическая, а цена — секунды.
    cmd += ["--reasoning-budget", "0", "--reasoning-format", "none"]

    # Ускоритель (драфт / встроенный MTP), если он положен этой модели
    draft = resolve_draft(model)
    if draft:
        if draft != "builtin":
            cmd += ["-md", draft]
            # Старые сборки llama.cpp не тянут драфт на то же устройство сами
            if device:
                cmd += ["--device-draft", str(device)]
        cmd += ["--spec-type", "draft-mtp", "--spec-draft-n-max", str(SPEC_DRAFT_N_MAX)]

    cmd += [
        "-ngl", str(int(ngl)),
        "--ctx-size", str(int(ctx)),
        "--batch-size", str(int(batch)),
        "--ubatch-size", str(int(ubatch)),
        "--parallel", str(int(parallel)),
        "--host", str(host),
        "--port", str(int(port)),
    ]
    return cmd


def _ping_llama(url: str, timeout: float = 0.5) -> bool:
    import requests
    base = url.rstrip("/")
    try:
        r = requests.get(base + "/health", timeout=timeout)
    except Exception:
        # До сервера не достучались вообще — второй эндпоинт на том же адресе
        # не поможет, а стоить будет ещё один полный таймаут.
        return False
    if r.status_code < 500:
        return True
    # Сервер ответил, но /health отдал 5xx: у llama.cpp это бывает, пока грузится
    # модель. Пробуем другой эндпоинт — вдруг сборка старая и /health в ней нет.
    try:
        return requests.get(base + "/v1/models", timeout=timeout).status_code < 500
    except Exception:
        return False

def _wait_for_llama(server_url, attempts: int = 3, delay: float = 0.5,
                    timeout: float = 2.0) -> bool:
    """
    Несколько попыток достучаться до уже запущенного сервера.
    Одной мало: удалённый сервер за VPN отвечает не мгновенно (RTT + хендшейк),
    и единственный промах на старте раньше приводил к попытке поднять свой.
    Когда сервера нет локально, отказ приходит мгновенно — лишнего ожидания не будет.
    """
    for i in range(1, attempts + 1):
        if _ping_llama(server_url, timeout=timeout):
            if i > 1:
                print(f"[LLM] сервер @ {server_url} ответил с попытки {i}/{attempts}")
            return True
        if i < attempts:
            time.sleep(delay)
    return False


def _model_arg(cmd_list) -> str:
    """Путь к модели из команды запуска. Пусто = локальной модели не задано."""
    try:
        parts = [str(x) for x in cmd_list]
        i = parts.index("-m")
        return parts[i + 1].strip() if i + 1 < len(parts) else ""
    except ValueError:
        return ""


def _no_local_model_msg(server_url, tag=""):
    print(f"[LLM]{tag} Сервер {server_url} не отвечает, а локальной модели не задано "
          f"(-m пустой). Поднимать нечего — это штатный режим для клиентской машины, "
          f"когда модель крутится на другом ПК. Проверьте: сервер там запущен, "
          f"слушает нужный интерфейс (--host 0.0.0.0), порт совпадает и доступен.")


_LLAMA_PROC = None
_LLAMA_PROC2 = None

_RE_ANSI = re.compile(r"\x1b\[[0-9;]*m")

# Коды, с которыми Windows убивает процесс. Обе записи одного числа: как его отдаёт
# Python (беззнаковое) и как его иногда пишут (со знаком).
_WIN_CRASH_CODES = {
    0xC0000005: "нарушение доступа к памяти",
    0xC000001D: "процессор не поддерживает нужные инструкции",
    0xC0000135: "не найдена нужная библиотека (DLL)",
    0xC0000409: "внутренний сбой сервера (переполнение буфера)",
}


def diagnose_llama_failure(returncode, output: str) -> tuple[str, str]:
    """Почему не запустился llama-server, человеческим языком: (что случилось, что делать).
    Смотрим сначала на то, что сервер сам написал перед выходом, потом на код завершения."""
    low = (output or "").lower()
    code = (returncode or 0) & 0xFFFFFFFF

    if "non-causal attention requires n_ubatch" in low:
        return ("Картинка из области захвата оказалась слишком большой для настройки ubatch сервера.",
                "Уменьшите область захвата или поставьте ubatch побольше (галочка «Расширенные настройки»).")
    if "doesn't contain mtp layers" in low or "failed to create mtp context" in low:
        return ("Модель не поддерживает ускоритель: в ней нет встроенного MTP, а отдельный файл ускорителя не задан.",
                "Снимите галочку «Ускоритель (драфт / MTP)» в настройках модели и запустите снова.")
    if re.search(r"draft model|model-draft|spec-draft", low) and re.search(r"fail|error|incompatible|mismatch", low):
        return ("Файл ускорителя (драфт) не подошёл к этой модели или повреждён.",
                "Снимите галочку «Ускоритель (драфт / MTP)» или скачайте ускоритель заново из окна загрузки.")
    if re.search(r"out of memory|failed to allocate|unable to allocate|cudamalloc|erroroutofdevicememory|"
                 r"not enough memory|insufficient memory|bad_alloc", low):
        return ("Не хватило памяти видеокарты (или оперативной), чтобы загрузить модель.",
                "Возьмите квантование полегче или модель поменьше, уменьшите контекст, закройте игру на время проверки.")
    if re.search(r"invalid argument|unknown argument|unrecognized (?:option|argument)|error: unknown", low):
        return ("Сервер не понял один из параметров запуска — похоже, сборка llama.cpp слишком старая.",
                "Обновите llama.cpp в папке программы; если включён ускоритель, попробуйте без него.")
    if "unknown model architecture" in low or "unknown architecture" in low:
        return ("Эта сборка llama.cpp не знает такую модель — она новее, чем сервер в программе.",
                "Обновите llama.cpp в папке программы или возьмите модель постарше.")
    if "mmproj" in low and re.search(r"fail|error|mismatch|unsupported", low):
        return ("Глаза (mmproj) не подошли к этой модели или файл повреждён.",
                "Выберите глаза от той же модели: в окне загрузки подходящие показаны в её описании.")
    if re.search(r"couldn't bind|could not bind|address already in use|bind failed|failed to bind", low):
        return ("Порт занят другой программой.",
                "Закройте прежний сервер или поменяйте порт в настройках модели.")
    if re.search(r"invalid magic|not a gguf|failed to read|unexpected end|file is corrupt|tensor .* out of file", low):
        return ("Файл модели повреждён или скачан не до конца.",
                "Удалите его в окне загрузки и скачайте заново.")
    if code == 0xC0000005:
        return ("Сервер упал с нарушением доступа к памяти (0xC0000005).",
                "Чаще всего так бывает, когда в компьютере две графики (встроенная и отдельная карта): "
                "выберите нужную вручную в настройках модели, в списке «Видеокарта».")
    if code in _WIN_CRASH_CODES:
        return (f"Сервер упал: {_WIN_CRASH_CODES[code]} (0x{code:08X}).",
                "Попробуйте другой вариант сборки программы (CPU / CUDA / Vulkan) и обновите драйвер видеокарты.")
    if re.search(r"failed to load model|error loading model|failed to create llama_context|model loading error", low):
        return ("Модель не загрузилась.",
                "Такое бывает с отдельным файлом: та же модель в другом квантовании может работать. "
                "Попробуйте другое квантование или скачайте файл заново.")
    return (f"Сервер завершился сразу после запуска (код {returncode}).",
            "Такое бывает с отдельным файлом: та же модель в другом квантовании может работать.")


def _server_log_path(cmd_list) -> Path:
    parts = [str(x) for x in cmd_list]
    port = parts[parts.index("--port") + 1] if "--port" in parts else "x"
    d = BASE_DIR / "logs"
    d.mkdir(exist_ok=True)
    return d / f"llama-server-{port}.log"


class _JobBasicLimits(ctypes.Structure):
    _fields_ = [("PerProcessUserTimeLimit", ctypes.c_int64), ("PerJobUserTimeLimit", ctypes.c_int64),
                ("LimitFlags", wt.DWORD), ("MinimumWorkingSetSize", ctypes.c_size_t),
                ("MaximumWorkingSetSize", ctypes.c_size_t), ("ActiveProcessLimit", wt.DWORD),
                ("Affinity", ctypes.c_size_t), ("PriorityClass", wt.DWORD), ("SchedulingClass", wt.DWORD)]


class _JobExtendedLimits(ctypes.Structure):
    _fields_ = [("BasicLimitInformation", _JobBasicLimits), ("IoInfo", ctypes.c_uint64 * 6),
                ("ProcessMemoryLimit", ctypes.c_size_t), ("JobMemoryLimit", ctypes.c_size_t),
                ("PeakProcessMemoryUsed", ctypes.c_size_t), ("PeakJobMemoryUsed", ctypes.c_size_t)]


_KILL_JOB = None


def _tie_to_program(proc) -> None:
    """Привязывает llama-server к программе: Windows сама закроет его вместе с ней, даже
    если программу сняли через диспетчер задач. Без этого сервер оставался висеть и держал
    видеопамять и порт. Делается через «задание» Windows с флагом «убить всё при закрытии»:
    задание держит только наша программа, и когда её не стало — не стало и сервера."""
    global _KILL_JOB
    k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    k32.CreateJobObjectW.restype = wt.HANDLE
    k32.CreateJobObjectW.argtypes = [ctypes.c_void_p, wt.LPCWSTR]
    k32.SetInformationJobObject.restype = wt.BOOL
    k32.SetInformationJobObject.argtypes = [wt.HANDLE, ctypes.c_int, ctypes.c_void_p, wt.DWORD]
    k32.AssignProcessToJobObject.restype = wt.BOOL
    k32.AssignProcessToJobObject.argtypes = [wt.HANDLE, wt.HANDLE]
    if _KILL_JOB is None:
        job = k32.CreateJobObjectW(None, None)
        if not job:
            print(f"[LLM] ВНИМАНИЕ: не удалось создать задание Windows (ошибка {ctypes.get_last_error()}); "
                  f"если программу снять через диспетчер, llama-server останется работать")
            return
        info = _JobExtendedLimits()
        info.BasicLimitInformation.LimitFlags = 0x2000      # JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
        if not k32.SetInformationJobObject(job, 9, ctypes.byref(info), ctypes.sizeof(info)):
            print(f"[LLM] ВНИМАНИЕ: не удалось настроить задание Windows (ошибка {ctypes.get_last_error()}); "
                  f"если программу снять через диспетчер, llama-server останется работать")
            return
        _KILL_JOB = job
    if not k32.AssignProcessToJobObject(_KILL_JOB, int(proc._handle)):
        print(f"[LLM] ВНИМАНИЕ: не удалось привязать llama-server к программе (ошибка {ctypes.get_last_error()}); "
              f"если программу снять через диспетчер, он останется работать")


def _spawn(cmd_list):
    """Запускает llama-server и забирает его вывод себе. Отдельного окна у сервера больше
    нет: его окно закрывалось вместе с упавшим сервером, и причину было не прочитать.
    Вывод пишется в logs/llama-server-<порт>.log, последние строки держим в памяти для
    диагностики, а при видимой консоли дублируем туда же, чтобы за сервером можно было следить."""
    import collections
    log_path = _server_log_path(cmd_list)
    proc = subprocess.Popen(
        cmd_list, shell=False, stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000))
    _tie_to_program(proc)
    tail = collections.deque(maxlen=80)

    def pump():
        con = getattr(sys, "__stdout__", None)
        with open(log_path, "w", encoding="utf-8", errors="replace") as lf:
            for raw in iter(proc.stdout.readline, b""):
                line = _RE_ANSI.sub("", raw.decode("utf-8", "replace").rstrip("\r\n"))
                tail.append(line)
                lf.write(line + "\n")
                lf.flush()
                if con is not None and not HIDE_CONSOLE:
                    try:
                        con.write(line + "\n")
                    except Exception:
                        pass      # консоль в другой кодировке — строка всё равно есть в файле

    t = threading.Thread(target=pump, daemon=True, name="llama-server-log")
    t.start()
    proc.gt_tail, proc.gt_log, proc.gt_pump = tail, log_path, t
    return proc


def _explain_server_exit(proc, tag: str = "", during_work: bool = False):
    """Сервер умер (не поднявшись или посреди перевода): объясняем почему — в лог и окном."""
    pump = getattr(proc, "gt_pump", None)
    if pump is not None:
        pump.join(timeout=2.0)      # дочитать последние строки
    lines = [ln for ln in getattr(proc, "gt_tail", []) if ln.strip()]
    reason, advice = diagnose_llama_failure(proc.returncode, "\n".join(lines))
    what = "упал во время перевода" if during_work else "не запустился"
    print(f"[LLM]{tag} llama-server {what} (код {proc.returncode}): {reason} {advice}")
    text = (f"{reason}\n\n{advice}\n\n"
            "Последние строки сервера:\n" + "\n".join(ln[:160] for ln in lines[-6:]) +
            f"\n\nПолный вывод: {getattr(proc, 'gt_log', '')}")
    try:
        QMessageBox.critical(None, f"Сервер модели {what}", text)
    except Exception as e:
        print("[LLM] не удалось показать окно с причиной:", e)


def _toggle_console(hide: bool):
    try:
        hwnd = ctypes.windll.kernel32.GetConsoleWindow()
        if hwnd:
            ctypes.windll.user32.ShowWindow(hwnd, 0 if hide else 5)
    except Exception:
        pass

SERVER_START_TIMEOUT_S = 300   # сколько ждём загрузки модели; ждать можно долго — в окошке есть «Отмена»


def _run_waiting(fn, text: str, cancel: "threading.Event | None" = None):
    """Выполняет fn() в фоновом потоке и возвращает её результат, а окно программы всё это
    время остаётся живым: показывается окошко «подождите». Раньше ожидание сервера шло прямо
    в окне настроек, и Windows писала на нём «Не отвечает».
    cancel — если передан, в окошке есть кнопка «Отмена», она взводит этот флаг."""
    app = QApplication.instance()
    if app is None:
        return fn()
    box = {}

    def work():
        try:
            box["result"] = fn()
        except BaseException as e:      # ошибку поднимем в основном потоке, не глотаем
            box["error"] = e

    th = threading.Thread(target=work, daemon=True, name="gt-wait")
    th.start()
    dlg, t0 = None, time.perf_counter()
    while th.is_alive():
        # окошко показываем не сразу: если сервер уже работает, ответ приходит мгновенно
        if dlg is None and time.perf_counter() - t0 > 0.4:
            dlg = QProgressDialog(text, "Отмена", 0, 0, QApplication.activeWindow())
            dlg.setWindowTitle("GameTranslator")
            dlg.setWindowModality(Qt.ApplicationModal)
            dlg.setWindowFlag(Qt.WindowCloseButtonHint, False)
            dlg.setWindowFlag(Qt.WindowContextHelpButtonHint, False)
            dlg.setAutoClose(False); dlg.setAutoReset(False); dlg.setMinimumDuration(0)
            dlg.setMinimumWidth(420)
            if cancel is None:
                dlg.setCancelButton(None)
            dlg.show()
        app.processEvents()
        time.sleep(0.02)
        if dlg is not None and cancel is not None and dlg.wasCanceled():
            cancel.set()
    if dlg is not None:
        dlg.close()
        dlg.deleteLater()
    if "error" in box:
        raise box["error"]
    return box.get("result")


def _ensure_server(cmd_list, server_url, second: bool = False) -> str:
    """Добивается, чтобы сервер модели отвечал по адресу. Возвращает:
    "ok"       — сервер отвечает (уже работал или поднялся);
    "no_model" — сервер не отвечает, а локальной модели не выбрано: поднимать нечего;
    "died"     — сервер запустился и умер (причина уже показана окном);
    "timeout"  — модель не загрузилась за отведённое время (окно показано, сервер остановлен);
    "cancel"   — человек нажал «Отмена» (сервер остановлен)."""
    global _LLAMA_PROC, _LLAMA_PROC2
    tag = "[2]" if second else ""
    # Свой компьютер отвечает или отказывает сразу, одной попытки хватает. Три попытки нужны
    # только удалённому серверу; на своём они давали 7 секунд пустого ожидания при каждом запуске.
    is_local = bool(re.match(r"https?://(127\.0\.0\.1|localhost|\[::1\])[:/]", server_url + "/"))
    attempts = 1 if is_local else 3
    if _run_waiting(lambda: _wait_for_llama(server_url, attempts=attempts), "Проверяю, запущен ли сервер модели…"):
        print(f"[LLM]{tag} server ok @ {server_url}")
        return "ok"
    model = _model_arg(cmd_list)
    if not model:
        _no_local_model_msg(server_url, tag=tag)
        return "no_model"
    print(f"[LLM]{tag} spawn:", cmd_list)
    proc = _spawn(cmd_list)
    if second:
        _LLAMA_PROC2 = proc
    else:
        _LLAMA_PROC = proc
    print(f"[LLM]{tag} llama-server started (pid={proc.pid})")

    cancel = threading.Event()

    def wait():
        t_end = time.time() + SERVER_START_TIMEOUT_S
        while time.time() < t_end:
            if cancel.is_set():
                return "cancel"
            if _ping_llama(server_url):
                return "ok"
            if proc.poll() is not None:
                return "died"
            time.sleep(0.5)
        return "timeout"

    status = _run_waiting(
        wait,
        f"Загружается модель:\n{Path(model).name}\n\n"
        "Обычно это занимает до минуты, на медленном диске — дольше.",
        cancel)
    # Сервер могли остановить, пока шло ожидание (Pause, выход из программы) — это не падение
    if status == "died" and (_LLAMA_PROC2 if second else _LLAMA_PROC) is not proc:
        status = "cancel"
    if status == "ok":
        print(f"[LLM]{tag} llama-server поднялся")
        return status
    if status == "died":
        _explain_server_exit(proc, tag=tag)
        return status
    (_stop_llama_server2 if second else _stop_llama_server)()
    if status == "timeout":
        print(f"[LLM]{tag} llama-server не ответил за {SERVER_START_TIMEOUT_S} с — остановлен")
        QMessageBox.critical(
            None, "Модель не загрузилась",
            f"Сервер модели не ответил за {SERVER_START_TIMEOUT_S // 60} минут.\n\n"
            "Скорее всего, модель слишком большая для этого компьютера. Попробуйте модель "
            "поменьше или меньшее квантование.\n\n"
            f"Полный вывод сервера: {getattr(proc, 'gt_log', '')}")
    else:
        print(f"[LLM]{tag} запуск сервера отменён")
    return status


def _ensure_llama_server(cmd_list, server_url) -> str:
    return _ensure_server(cmd_list, server_url, second=False)

def _stop_llama_server():
    global _LLAMA_PROC
    if _LLAMA_PROC and _LLAMA_PROC.poll() is None:
        try:
            _LLAMA_PROC.terminate()
            try: _LLAMA_PROC.wait(timeout=3)
            except Exception: _LLAMA_PROC.kill()
        except Exception: pass
    _LLAMA_PROC = None

def _ensure_llama_server2(cmd_list, server_url) -> str:
    return _ensure_server(cmd_list, server_url, second=True)

def _stop_llama_server2():
    global _LLAMA_PROC2
    if _LLAMA_PROC2 and _LLAMA_PROC2.poll() is None:
        try:
            _LLAMA_PROC2.terminate()
            try: _LLAMA_PROC2.wait(timeout=3)
            except Exception: _LLAMA_PROC2.kill()
        except Exception: pass
    _LLAMA_PROC2 = None

def stop_all_llama_servers():
    """Останавливает оба сервера (solo/dual), если они запущены."""
    try:
        _stop_llama_server()
    except Exception as e:
        print("[LLM] error stopping main server:", e)
    try:
        _stop_llama_server2()
    except Exception as e:
        print("[LLM] error stopping second server:", e)
# ====================== Настроечный GUI ===================

class TranscriptWriter:
    """Стенограмма: все прочитанные реплики подряд в текстовый файл, без ограничения
    истории в 40 строк. Нужна, чтобы прогнать сюжет на автолистании, а потом отдать
    текст нейросети на пересказ.
    Реплику, которая ещё допечатывалась, программа может прочитать дважды: на полпути
    и целиком. Тогда в файле остаётся только полный вариант. Повторное чтение той же
    реплики (в том числе с опечатками распознавания) второй раз не записывается."""
    def __init__(self, path: Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.lines: list = []            # [(время, текст)]
        self._lock = threading.Lock()
        self._flush()
        print(f"[TRANSCRIPT] реплики пишутся в {self.path}")

    @staticmethod
    def _key(t: str) -> str:
        """Скелет строки: только буквы и цифры. Обрывки сравниваются по нему, потому что
        модель дописывает к недопечатанной реплике то, чего на экране ещё нет: закрывающую
        скобку ("…shacks of s)") или теряет двоеточие после имени ("Passersby She's…")."""
        return re.sub(r"[^0-9a-zа-яё]+", "", t.lower())

    def add(self, text: str) -> None:
        t = " ".join((text or "").split())
        kt = self._key(t)
        if not kt:
            return
        with self._lock:
            if self.lines:
                kp = self._key(self.lines[-1][1])
                # Прошлое чтение было на полпути — заменяем его полным
                if len(kp) > 12 and kt.startswith(kp) and len(kt) > len(kp):
                    self.lines[-1] = (self.lines[-1][0], t)
                    self._flush()
                    return
                # Обрывок того, что уже записано, или та же реплика ещё раз
                if kp.startswith(kt) or any(
                        SequenceMatcher(None, kt, self._key(p)).ratio() > 0.9 for _, p in self.lines[-3:]):
                    return
            self.lines.append((datetime.now().strftime("%H:%M:%S"), t))
            self._flush()

    def _flush(self) -> None:
        tmp = self.path.with_name(self.path.name + ".tmp")
        tmp.write_text("".join(f"[{tm}] {t}\n" for tm, t in self.lines), encoding="utf-8")
        tmp.replace(self.path)


START_HINT_SEC = 8     # сколько секунд после запуска видны подсказка и рамка области


class StartHint(QWidget):
    """Подсказка на несколько секунд после запуска перевода. Окно настроек в этот момент
    прячется, и без подсказки программа выглядит закрывшейся: непонятно, что она работает
    и как вернуться. Клики проходят сквозь неё, в захват экрана она не попадает."""
    def __init__(self, text: str, seconds: float = START_HINT_SEC):
        super().__init__(None)
        self.setWindowFlags(Qt.FramelessWindowHint | Qt.WindowStaysOnTopHint | Qt.Tool
                            | Qt.WindowTransparentForInput | Qt.WindowDoesNotAcceptFocus)
        self.setAttribute(Qt.WA_TranslucentBackground, True)
        self.setAttribute(Qt.WA_ShowWithoutActivating, True)
        lab = QLabel(text, self)
        lab.setAlignment(Qt.AlignCenter)
        lab.setStyleSheet("QLabel{background:rgba(20,20,20,230);color:white;"
                          "border:1px solid rgba(0,200,255,220);border-radius:8px;"
                          "padding:10px 18px;font:12pt 'Segoe UI';}")
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.addWidget(lab)
        self.adjustSize()
        scr = QGuiApplication.primaryScreen().availableGeometry()
        self.move(scr.center().x() - self.width() // 2, scr.top() + 40)
        QTimer.singleShot(int(seconds * 1000), self.hide)

    def showEvent(self, e):
        super().showEvent(e)
        # 0x11 = не показывать окно в захвате экрана: иначе программа прочитает и
        # «переведёт» собственную подсказку
        if not ctypes.windll.user32.SetWindowDisplayAffinity(int(self.winId()), 0x11):
            print("[UI] подсказку о запуске не удалось скрыть от захвата экрана")


class ConfigWindow(QWidget):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("LLM Translator — Настройки")
        self.setGeometry(120,120,980,760)

        # --- controls ---
        self.btnStart = QPushButton("Начать перевод")
        self.cbMode = QComboBox()
        self.cbMode.addItems([
            "SOLO (один запрос на всё, упрощённый)",   # index 0
            "DUAL (распознавание и перевод отдельно)",        # index 1
            "ONLINE (OCR + Google)"        # index 2
        ])
        self.cbMode.setToolTip(
            "SOLO: Qwen-VL делает всё (тяжело для VRAM).\n"
            "DUAL: Qwen-VL только читает, Qwen-Text переводит.\n"
            "ONLINE: Qwen-VL читает, Google переводит (для слабых ПК)."
        )

        self.btnStart.clicked.connect(self._start)

        # окна/процессы
        self.cbWindow = QComboBox(); self.btnRefreshWin=QPushButton("Обновить список")
        self.btnRefreshWin.clicked.connect(self._fill_windows)

        # шрифт панели
        self.fontFamily = QFontComboBox()
        self.fontSize   = QSpinBox(); self.fontSize.setRange(8,72); self.fontSize.setValue(22)
        self.fontBold   = QCheckBox("Жирный")

        # модель + mmproj
        self.cbModel  = QComboBox()
        self.cbMmproj = QComboBox()
        self.btnRescan = QPushButton("Сканировать models/lmm и models/llm")
        
        self.cbModelOCR  = QComboBox()   # DUAL: OCR-модель .gguf
        self.cbMmprojOCR = QComboBox()   # DUAL: mmproj для OCR
        self.cbModelTR   = QComboBox()   # DUAL: текстовая модель перевода

        # настройки модели
        self.spMaxTok = QSpinBox(); self.spMaxTok.setRange(16, 16000); self.spMaxTok.setValue(int(getattr(llm_cfg,'max_tokens',1024)))
        self.spTO     = QDoubleSpinBox(); self.spTO.setRange(1.0, 120.0); self.spTO.setDecimals(1); self.spTO.setValue(float(getattr(llm_cfg,'timeout_s',30.0)))
        self.spTemp   = QDoubleSpinBox(); self.spTemp.setRange(0.0, 1.5); self.spTemp.setSingleStep(0.05); self.spTemp.setValue(float(getattr(llm_cfg,'temp',0.2)))
        
        # доп. параметры генерации

        # серверные параметры (llama-server)
        self.spCtx   = QSpinBox();       self.spCtx.setRange(1024, 65536); self.spCtx.setValue(DEF_CTX_SOLO)
        self.spBatch = QSpinBox();       self.spBatch.setRange(1, 4096);   self.spBatch.setValue(BASE_BATCH)
        self.spUBatch= QSpinBox();       self.spUBatch.setRange(1, 4096);  self.spUBatch.setValue(BASE_UBATCH)
        self.spNGL   = QSpinBox();       self.spNGL.setRange(0, 999);      self.spNGL.setValue(999)
        self.cbFlashAttn = QCheckBox("Flash Attention (только RTX 30xx/40xx)")
        self.cbFlashAttn.setChecked(False) 
        self.cbFlashAttn.setToolTip("Включает оптимизацию памяти и скорости.\n"
                            "Включать ТОЛЬКО для видеокарт RTX 30-й и 40-й серий!\n"
                            "На GTX 10xx или старых RTX может вызывать ошибку.")
        self.cbDraft = QCheckBox("Ускоритель (драфт / MTP), если он есть у модели")
        self.cbDraft.setChecked(True)
        self.cbDraft.setToolTip("Ускоряет генерацию.\n"
                            "Модели из списка загрузок: Gemma 4 — нужен отдельный файл (кнопка «Скачать ускоритель»),\n"
                            "Qwen 3.5 MTP — ускоритель встроен, качать ничего не надо.\n"
                            "Свои модели: положите файл ускорителя в ту же папку (в имени — то же семейство и\n"
                            "размер, например …12B…assistant…) или допишите (MTP) в имя файла модели,\n"
                            "если ускоритель встроен: Qwen3.5-9B-heretic-Q4_K_M(MTP).gguf\n"
                            "Если сервер не запускается или перевод портится — выключить.")
        self.edHost  = QLineEdit("127.0.0.1")
        self.spPort  = QSpinBox();       self.spPort.setRange(1, 65535);   self.spPort.setValue(8080)

        # константы/поведение
        self.spFps    = QDoubleSpinBox(); self.spFps.setRange(0.1, 5.0); self.spFps.setSingleStep(0.1); self.spFps.setValue(float(MAX_OCR_FPS))
        self.cbSmartNameRemoval = QCheckBox("Умное удаление имен (Game Mode)")
        self.cbSmartNameRemoval.setToolTip("Если включено: программа пытается найти имя персонажа в первой строке и скрыть его.\nВыключите для браузера/книг, чтобы не терять первую строку.")
        self.spBorder = QSpinBox(); self.spBorder.setRange(1, 16); self.spBorder.setValue(BORDER_WIDTH)
        # Одна ширина и для рамки области, и для разделителя внутри неё
        self.spBorder.valueChanged.connect(lambda v: (setattr(self.overlay, "border_w", int(v)),
                                                      setattr(self.overlay, "split_border_w", int(v)),
                                                      self.overlay.update()))
        self.cbOverlayBoxes = QCheckBox("Подставлять перевод на место оригинального текста")
        self.cbOverlayBoxes.setChecked(True)
        self.cbHideConsole = QCheckBox("Скрыть консоль (Main + Llama)")
        self.cbHideConsole.toggled.connect(lambda v: (globals().__setitem__("HIDE_CONSOLE", v), _toggle_console(v)))
        self.cbMemory = QCheckBox("Память нейросети")
        if set_memory_enabled is not None:
            self.cbMemory.toggled.connect(lambda v: set_memory_enabled(v))
        self.spHandle = QSpinBox(); self.spHandle.setRange(6, 30); self.spHandle.setValue(int(HANDLE))
        self.spHandle.valueChanged.connect(lambda v: (globals().__setitem__("HANDLE", int(v)), self.overlay.update()))

        # лор
        self.edLore  = QLineEdit(str(llm_cfg.lore_path or ""))
        self.btnLore = QPushButton("Выбрать…")
        self.edPB  = QLineEdit("")          # путь к phrasebook.txt
        self.btnPB = QPushButton("Выбрать…")
        self.btnLore.clicked.connect(self._browse_lore)
        self.btnPB.clicked.connect(self._browse_phrasebook)
        

        # промпт
        self.btnPrompt  = QPushButton("Настроить промпт…")
        self.btnPreview = QPushButton("Предпросмотр system…")
        self.btnPrompt.clicked.connect(self._edit_prompt)
        self.btnPreview.clicked.connect(self._preview_system)
        self.btnEditOCR = QPushButton("Настроить промпт (OCR)")
        self.btnPrevOCR = QPushButton("Предпросмотр (OCR)")
        self.btnEditOCR.clicked.connect(self._edit_ocr_prompt)
        self.btnPrevOCR.clicked.connect(self._preview_ocr)

        # --- layout: шапка + левое меню + стэк страниц ---

        top = QVBoxLayout(self)

        # основная область: слева навигация, справа стэк страниц
        main = QHBoxLayout()
        top.addLayout(main, 1)

        # =========== ЛЕВАЯ КОЛОНКА НАВИГАЦИИ ============

        def _make_nav_button(icon_name: str, tooltip: str) -> QToolButton:
            btn = QToolButton(self)
            # Иконка — от папки программы. Раньше путь был "_internal/icons/…" от текущей
            # папки: в собранной версии он случайно совпадал, а при запуске из исходников
            # такой папки нет, и кнопки оставались пустыми.
            icon_file = BASE_DIR / "icons" / icon_name
            if icon_file.exists():
                btn.setIcon(QIcon(str(icon_file)))
            else:
                print(f"[UI] нет иконки {icon_file} — кнопка «{tooltip}» будет пустой")
            btn.setIconSize(QSize(32, 32))  # размер самой картинки
            # текст нам не нужен, оставим только подсказку
            btn.setText("")                  # на всякий случай
            btn.setToolTip(tooltip)
            # поведение
            btn.setCheckable(True)
            btn.setAutoExclusive(True)
            btn.setToolButtonStyle(Qt.ToolButtonIconOnly)
            # размеры кнопки (можешь подправить под свои иконки)
            btn.setFixedSize(64, 64)
            return btn

        self.btnNavHome      = _make_nav_button("Home.png",      "Дом")
        self.btnNavCustomize = _make_nav_button("UI.png",     "Кастомизация")
        self.btnNavDownload  = _make_nav_button("Download.png",  "Скачать модели")
        self.btnNavModel     = _make_nav_button("Settings.png",       "Настройки моделей")
        self.btnNavFullscreen= _make_nav_button("Fullscreen.png", "Полноэкранный режим")
        self.btnNavInfo      = _make_nav_button("FAQ.png",      "Информация")

        navLayout = QVBoxLayout()
        navLayout.setContentsMargins(0, 0, 0, 0)
        navLayout.setSpacing(8)

        # верхняя группа кнопок
        navLayout.addWidget(self.btnNavHome)
        navLayout.addWidget(self.btnNavCustomize)
        navLayout.addWidget(self.btnNavDownload)
        navLayout.addWidget(self.btnNavModel)
        navLayout.addWidget(self.btnNavFullscreen)

        # растяжка, чтобы Info ушла в самый низ
        navLayout.addStretch()

        # кнопка Info прижата к низу
        navLayout.addWidget(self.btnNavInfo)

        # оборачиваем в отдельный виджет с фиксированной шириной
        navWidget = QWidget(self)
        navWidget.setLayout(navLayout)
        navWidget.setFixedWidth(64)  # подгони под размер своих иконок

        main.addWidget(navWidget)

        # вертикальная разделительная линия
        sep = QFrame(self)
        sep.setFrameShape(QFrame.VLine)
        sep.setFrameShadow(QFrame.Sunken)
        main.addWidget(sep)

        # =========== ПРАВАЯ ОБЛАСТЬ: QStackedWidget ============
        self.stack = QStackedWidget(self)
        main.addWidget(self.stack, 1)

        # --------------------------------------------------------
        # СТРАНИЦА 0 — ДОМ: старт, окно захвата, лор и фразбук
        # --------------------------------------------------------

        pageHome = QWidget()
        homeLayout = QVBoxLayout(pageHome)
        homeLayout.setContentsMargins(0, 0, 0, 0)

        scrollHome = QScrollArea(pageHome)
        scrollHome.setWidgetResizable(True)
        innerHome = QWidget(scrollHome)
        formHome = QVBoxLayout(innerHome)
        
        # Начать перевод
        topRow = QHBoxLayout()
        topRow.addWidget(self.btnStart)
        topRow.addSpacing(12)
        topRow.addWidget(self.cbMode)
        topRow.addSpacing(12)
        topRow.addWidget(QLabel("Исходный язык:"))
        
        self.cbSourceLang = QComboBox()
        self.cbSourceLang.addItem("English", "en")
        self.cbSourceLang.addItem("Japanese", "ja")
        self.cbSourceLang.addItem("Chinese", "ch_sim")
        self.cbSourceLang.addItem("Korean", "ko")
        # Делаем его не очень широким, чтобы не растягивал окно
        self.cbSourceLang.setMinimumWidth(100) 
        
        topRow.addWidget(self.cbSourceLang)
        topRow.addStretch()
        formHome.addLayout(topRow)
        
        # Тип текста (Game / Wiki)
        self.cbTextType = QComboBox()
        self.cbTextType.addItems(["Game Dialogue (Default)", "Wiki / Large Text"])
        formHome.addWidget(QLabel("Тип текста:"))
        formHome.addWidget(self.cbTextType)

        # Окно для захвата
        gbWin = QGroupBox("Окно для захвата")
        lw = QHBoxLayout(gbWin)
        lw.addWidget(QLabel("Окно:"))
        lw.addWidget(self.cbWindow, 1)
        lw.addWidget(self.btnRefreshWin)
        formHome.addWidget(gbWin)

        # Выбор модели
        gbModels = QGroupBox("Модели")
        fmModels = QFormLayout(gbModels)

        # подписи запоминаем как атрибуты, чтобы можно было скрывать
        self.lblSoloModel   = QLabel("SOLO .gguf:")
        self.lblSoloMmproj  = QLabel("SOLO mmproj:")
        self.lblOcrModel    = QLabel("DUAL OCR .gguf:")
        self.lblOcrMmproj   = QLabel("DUAL OCR mmproj:")
        self.lblTrModel     = QLabel("DUAL TR .gguf:")

        # SOLO
        fmModels.addRow(self.lblSoloModel,  self.cbModel)
        fmModels.addRow(self.lblSoloMmproj, self.cbMmproj)

        # DUAL OCR
        fmModels.addRow(self.lblOcrModel,   self.cbModelOCR)
        fmModels.addRow(self.lblOcrMmproj,  self.cbMmprojOCR)

        # DUAL переводчик
        fmModels.addRow(self.lblTrModel,    self.cbModelTR)

        formHome.addWidget(gbModels)
        
        # Лор
        # По факту это словарь: в DUAL из файла читаются только строки
        # "Имя -> Перевод | пол: …", и в запрос идут лишь те, что относятся к реплике.
        gbLore = QGroupBox("Имена и термины")
        gbLore.setToolTip("Словарь имён и терминов: одна строка на запись,\n"
                          "Имя -> Перевод | пол: женский/мужской\n"
                          "К каждой реплике подставляются только нужные строки (говорящий и упомянутые имена).\n"
                          "В режиме DUAL обычный текст из этого файла НЕ читается — описание игры пишите в файл ниже.")
        fl = QHBoxLayout(gbLore)
        fl.addWidget(QLabel("Файл:"))
        fl.addWidget(self.edLore, 1)
        fl.addWidget(self.btnLore)
        formHome.addWidget(gbLore)

        # Phrasebook
        gbPB = QGroupBox("Описание игры и правила перевода")
        gbPB.setToolTip("Свободный текст, который модель видит ЦЕЛИКОМ при каждом переводе:\n"
                        "о чём игра, кто главные герои и как они связаны, кто к кому на «ты» / «вы»,\n"
                        "как переводить отдельные слова и знаки.\n"
                        "Пишите коротко: текст занимает место в контексте модели (до 15 000 символов).")
        fpb = QHBoxLayout(gbPB)
        fpb.addWidget(QLabel("Файл:"))
        fpb.addWidget(self.edPB, 1)
        fpb.addWidget(self.btnPB)
        formHome.addWidget(gbPB)

        formHome.addStretch()

        scrollHome.setWidget(innerHome)
        homeLayout.addWidget(scrollHome)
        self.stack.addWidget(pageHome)

        # --------------------------------------------------------
        # СТРАНИЦА 1 — КАСТОМИЗАЦИЯ UI: шрифт, фон, FPS, рамки
        # --------------------------------------------------------

        pageCustomize = QWidget()
        layCust = QVBoxLayout(pageCustomize)
        layCust.setContentsMargins(0, 0, 0, 0)

        scrollCust = QScrollArea(pageCustomize)
        scrollCust.setWidgetResizable(True)
        innerCust = QWidget(scrollCust)
        formCust = QVBoxLayout(innerCust)

        # Шрифт панели
        gbFont = QGroupBox("Шрифт панели")
        ff = QFormLayout(gbFont)
        ff.addRow("Шрифты:", self.fontFamily)
        ff.addRow("Размер:", self.fontSize)
        ff.addRow("", self.fontBold)
        formCust.addWidget(gbFont)

        # Режим фона панели
        self.cbBgMode = QComboBox()
        self.cbBgMode.addItem("Размытие Windows (акрил)", "blur")
        self.cbBgMode.addItem("Чёрный фон", "solid")
        self.cbBgMode.addItem("Без фона (только текст)", "none")

        self.spBgAlpha = QSlider(Qt.Horizontal)
        self.spBgAlpha.setRange(1, 10)
        self.spBgAlpha.setSingleStep(1)
        self.spBgAlpha.setValue(5)
        self.spBgAlpha.setToolTip("1 — минимальное размытие/затемнение, 10 — максимальное")

        # Фон под строками
        self.cbBoxBgMode = QComboBox()
        self.cbBoxBgMode.addItem("Как у панели", "panel")
        self.cbBoxBgMode.addItem("Чёрный фон под строками", "solid")
        self.cbBoxBgMode.addItem("Без фона под строками", "none")

        self.spBoxBgAlpha = QSlider(Qt.Horizontal)
        self.spBoxBgAlpha.setRange(1, 10)
        self.spBoxBgAlpha.setSingleStep(1)
        self.spBoxBgAlpha.setValue(7)
        self.spBoxBgAlpha.setToolTip("1 — почти прозрачный, 10 — максимально тёмные плашки под строками")

        # Константы/поведение панели
        gbK = QGroupBox("Вид и поведение панели")
        fk = QFormLayout(gbK)
        fk.addRow("FPS захвата:", self.spFps)
        fk.addRow(self.cbSmartNameRemoval)
        fk.addRow("Ширина рамки и разделителя:", self.spBorder)
        fk.addRow("Overlay по боксам:", self.cbOverlayBoxes)
        fk.addRow("Скрыть консоль:", self.cbHideConsole)
        fk.addRow("Память нейросети:", self.cbMemory)
        self.cbTranscript = QCheckBox("Записывать все реплики в файл (стенограмма)")
        self.cbTranscript.setToolTip("Каждая прочитанная реплика на языке оригинала дописывается в\n"
                                     "logs\\transcript_<дата>.txt — без ограничения в 40 строк.\n"
                                     "Удобно прогнать сюжет на автолистании и отдать текст нейросети на пересказ.\n"
                                     "Только для DUAL и ONLINE.")
        fk.addRow(self.cbTranscript)
        self.cbTranscriptOnly = QCheckBox("Только записывать, без перевода")
        self.cbTranscriptOnly.setToolTip("Перевод не запрашивается и на экран не выводится — программа только читает\n"
                                         "реплики и пишет их в стенограмму. Так она успевает за быстрым автолистанием:\n"
                                         "перевод на большой модели занимает 1–2 с, и реплика за это время сменяется.")
        self.cbTranscriptOnly.setEnabled(False)
        self.cbTranscript.toggled.connect(self.cbTranscriptOnly.setEnabled)
        fk.addRow(self.cbTranscriptOnly)
        fk.addRow("Ручка рамки:", self.spHandle)
        fk.addRow("Фон панели:", self.cbBgMode)
        fk.addRow("Интенсивность фона:", self.spBgAlpha)
        fk.addRow("Фон под строками:", self.cbBoxBgMode)
        fk.addRow("Интенсивность под строками:", self.spBoxBgAlpha)
        formCust.addWidget(gbK)

        # Горячие клавиши
        gbHk = QGroupBox("Горячие клавиши")
        fhk = QFormLayout(gbHk)
        _hint = QLabel(
            "Нажмите на поле и введите сочетание. Пустое поле — действие отключено. "
            "Ctrl лучше не использовать: в новеллах на нём висит скип диалога, и текст "
            "пролистывается ещё до того, как сработает комбинация."
        )
        _hint.setWordWrap(True)
        _hint.setStyleSheet("color: #888;")
        fhk.addRow(_hint)

        self.hkEdits = {}
        for _hid, _key, _label, _default in HOTKEY_ACTIONS:
            ed = QKeySequenceEdit()
            ed.setKeySequence(QKeySequence.fromString(HOTKEYS.get(_key, _default),
                                                      QKeySequence.PortableText))
            ed.setMaximumSequenceLength(1)      # одна комбинация, не аккорд
            ed.editingFinished.connect(self._apply_hotkeys_now)   # новое сочетание действует сразу
            self.hkEdits[_key] = ed
            fhk.addRow(_label + ":", ed)

        self.btnHkDefaults = QPushButton("Вернуть умолчания")
        self.btnHkDefaults.clicked.connect(self._reset_hotkeys)
        fhk.addRow("", self.btnHkDefaults)
        formCust.addWidget(gbHk)

        # Шаблоны областей: сохраняются прямо во время работы (правый клик по рамке в режиме
        # правки), включаются клавишами «Шаблон областей N» выше. Здесь — только просмотр и удаление.
        gbPr = QGroupBox("Шаблоны областей")
        vpr = QVBoxLayout(gbPr)
        _prh = QLabel(
            "Шаблон — набор областей: где стоят, какого размера и типа. Сохранить: в режиме правки "
            "правый клик по любой рамке → «Сохранить области как шаблон». Включить: клавиша шаблона "
            "(по умолчанию цифровой блок, Num 1…9) — области сразу заменятся, даже посреди перевода."
        )
        _prh.setWordWrap(True)
        _prh.setStyleSheet("color: #888;")
        vpr.addWidget(_prh)
        self.presetRows = {}
        for n in range(1, PRESET_SLOTS + 1):
            row = QHBoxLayout()
            lbl = QLabel()
            btn = QPushButton("Удалить")
            btn.clicked.connect(lambda _=False, n=n: self._delete_preset(n))
            row.addWidget(lbl, 1)
            row.addWidget(btn)
            vpr.addLayout(row)
            self.presetRows[n] = (lbl, btn)
        formCust.addWidget(gbPr)
        self._refresh_presets_ui()

        formCust.addStretch()
        scrollCust.setWidget(innerCust)
        layCust.addWidget(scrollCust)
        self.stack.addWidget(pageCustomize)

        # --------------------------------------------------------
        # СТРАНИЦА 2 — СКАЧАТЬ МОДЕЛИ
        # --------------------------------------------------------

        pageDownload = QWidget()
        layDown = QVBoxLayout(pageDownload)

        # Встраиваем менеджер моделей прямо во вкладку
        try:
            base = os.path.dirname(self.cbModel.currentText().strip() or "")
            if not base:
                base = str((BASE_DIR / "models" / "llm").resolve())
        except Exception:
            base = os.path.join(os.getcwd(), "models", "llm")

        # один экземпляр менеджера, просто как обычный виджет
        self.modelHub = ModelHubDialog(self, default_models_dir=base)
        # кнопка "Закрыть" во вкладке не нужна
        if hasattr(self.modelHub, "btnClose"):
            self.modelHub.btnClose.hide()

        layDown.addWidget(self.modelHub)
        self.stack.addWidget(pageDownload)

        # --------------------------------------------------------
        # СТРАНИЦА 3 — НАСТРОЙКА МОДЕЛЕЙ (SOLO / DUAL)
        # --------------------------------------------------------

        pageModel = QWidget()
        layModel = QVBoxLayout(pageModel)
        layModel.setContentsMargins(0, 0, 0, 0)

        scrollModel = QScrollArea(pageModel)
        scrollModel.setWidgetResizable(True)
        innerModel = QWidget(scrollModel)
        formModel = QVBoxLayout(innerModel)
        
        self.gbGlobalOpt = QGroupBox("Оптимизация (действует на все режимы)")
        fgo = QFormLayout(self.gbGlobalOpt)
        fgo.addRow(self.cbFlashAttn)  # Flash Attention уже был
        fgo.addRow(self.cbDraft)

        self.cbSingle = QCheckBox("Одна модель на распознавание и перевод (DUAL)")
        self.cbSingle.setChecked(True)
        self.cbSingle.setToolTip("Включено: одна модель с глазами делает и распознавание, и перевод —\n"
                                 "один сервер на два запроса, второй сервер и вторая модель не нужны.\n"
                                 "Выключено: распознаёт одна модель, переводит другая, у каждой свой сервер.")
        self.cbSingle.toggled.connect(self._reflow_mode_ui)
        fgo.addRow(self.cbSingle)
        self.cbStreamTR = QCheckBox("Показывать перевод сразу, пока он пишется (DUAL)")
        self.cbStreamTR.setToolTip("Включено: перевод появляется на экране, пока модель его ещё пишет —\n"
                                   "первые слова видны раньше, особенно на длинных репликах и больших моделях.\n"
                                   "Изредка строка может поменяться в конце, если модель ошиблась и ответ был переделан.\n"
                                   "Выключено: перевод показывается целиком, когда готов.")
        # Это про то, как выглядит вывод, а не про модель, — живёт во вкладке «Кастомизация»,
        # сразу после «Overlay по боксам». Видна всегда; действует только в DUAL.
        fk.insertRow(4, self.cbStreamTR)
        self.cbGuessGender = QCheckBox("Угадывать пол скрытого говорящего («??») по картинке (DUAL)")
        self.cbGuessGender.setToolTip("Когда игра прячет имя (вместо него «??»), а в русском нужен род\n"
                                      "(«пришёл» или «пришла»), модель распознавания смотрит на кадр игры\n"
                                      "и говорит, мужчина или женщина в фокусе. Около 0.3 с, только на таких репликах.\n"
                                      "Своё имя и имена персонажей лучше вписать в «Имена и термины» с полем «пол:».")
        fk.insertRow(5, self.cbGuessGender)

        self.cbAdvanced = QCheckBox("Расширенные настройки")
        self.cbAdvanced.setChecked(False)
        self.cbAdvanced.setToolTip("Показывает batch, ubatch и temperature.\n"
                                   f"Пока галочка снята, действуют значения по умолчанию: batch {BASE_BATCH}, "
                                   f"ubatch {BASE_UBATCH}, temperature {BASE_TEMP}.")
        self.cbAdvanced.toggled.connect(self._reflow_mode_ui)
        fgo.addRow(self.cbAdvanced)

        # --- НОВОЕ: Выбор квантования кэша ---
        self.cbCacheType = QComboBox()
        self.cbCacheType.addItem("q8_0 (Баланс, рек.)", "q8_0")
        self.cbCacheType.addItem("q4_0 (Экономия VRAM)", "q4_0")
        self.cbCacheType.addItem("f16  (Макс. качество, много VRAM)", "f16")
        self.cbCacheType.setToolTip(
            "Сжатие контекста (KV Cache).\n"
            "q8_0: Стандарт. Почти без потерь.\n"
            "q4_0: Для слабых карт (8GB и меньше). Экономит 30-50% памяти контекста.\n"
            "f16: Без сжатия. Самое точное, но занимает много памяти."
        )
        fgo.addRow("Сжатие кэша (KV):", self.cbCacheType)

        self.cbDevice = QComboBox()
        self.cbDevice.setToolTip(
            "Какую видеокарту отдать модели.\n"
            "«Автоматически» — llama.cpp сам решает и при двух GPU пытается задействовать обе.\n"
            "На связке дискретная + встроенная это приводит к падению сервера при старте —\n"
            "в таком случае выберите дискретную карту явно."
        )
        self._reload_devices()
        fgo.addRow("Видеокарта:", self.cbDevice)
        # -------------------------------------

        formModel.addWidget(self.gbGlobalOpt)

        # OCR-сервер (DUAL)
        self.gbOCR = QGroupBox("Распознавание (OCR)")
        self.edHost1 = QLineEdit("127.0.0.1")
        self.spPort1 = QSpinBox(); self.spPort1.setRange(1,65535); self.spPort1.setValue(8080)
        self.spCtx1  = QSpinBox(); self.spCtx1.setRange(1024,65536); self.spCtx1.setValue(DEF_CTX_OCR)
        self.spBatch1= QSpinBox(); self.spBatch1.setRange(1,4096); self.spBatch1.setValue(BASE_BATCH)
        self.spUB1   = QSpinBox(); self.spUB1.setRange(1,4096); self.spUB1.setValue(BASE_UBATCH)
        self.spNGL1  = QSpinBox(); self.spNGL1.setRange(0,999); self.spNGL1.setValue(999)
        self.spMaxTok1 = QSpinBox()
        self.spMaxTok1.setRange(64, 16384)
        self.spMaxTok1.setSingleStep(64)
        self.spMaxTok1.setValue(DEF_OCR_MAX_TOKENS)

        # Раньше таймаут распознавания брался из поля блока SOLO, скрытого в этом режиме
        self.spTO1 = QDoubleSpinBox(); self.spTO1.setRange(1.0, 600.0); self.spTO1.setSingleStep(1.0); self.spTO1.setDecimals(1); self.spTO1.setValue(30.0)
        self.spMaxTok1.setToolTip("Лимит длины ответа при распознавании. Для перевода лимит вдвое больше — "
                                  "русский текст длиннее английского.")

        f1 = self._fOCR = QFormLayout(self.gbOCR)
        f1.addRow("host:", self.edHost1)
        f1.addRow("port:", self.spPort1)
        f1.addRow("max_tokens:", self.spMaxTok1)
        f1.addRow("timeout, сек:", self.spTO1)
        f1.addRow("ctx-size:", self.spCtx1)
        f1.addRow("batch-size:", self.spBatch1)
        f1.addRow("ubatch-size:", self.spUB1)
        f1.addRow("ngl:", self.spNGL1)
        f1.addRow(self.btnEditOCR)
        f1.addRow(self.btnPrevOCR)
        formModel.addWidget(self.gbOCR)

        # Переводчик (DUAL)
        self.gbTR = QGroupBox("Перевод")
        self.edHost2 = QLineEdit("127.0.0.1")
        self.spPort2 = QSpinBox(); self.spPort2.setRange(1,65535); self.spPort2.setValue(8081)
        self.spCtx2  = QSpinBox(); self.spCtx2.setRange(1024,65536); self.spCtx2.setValue(DEF_CTX_TR)
        self.spBatch2= QSpinBox(); self.spBatch2.setRange(1,4096); self.spBatch2.setValue(BASE_BATCH)
        self.spUB2   = QSpinBox(); self.spUB2.setRange(1,4096); self.spUB2.setValue(BASE_UBATCH)
        self.spNGL2  = QSpinBox(); self.spNGL2.setRange(0,999); self.spNGL2.setValue(999)
        
        self.spTO2 = QDoubleSpinBox();   self.spTO2.setRange(1.0, 600.0);  self.spTO2.setSingleStep(1.0);  self.spTO2.setDecimals(1);  self.spTO2.setValue(float(getattr(llm_cfg, 'timeout_s', 60.0)))
        self.spTemp2 = QDoubleSpinBox(); self.spTemp2.setRange(0.0, 2.0);  self.spTemp2.setSingleStep(0.05); self.spTemp2.setDecimals(2); self.spTemp2.setValue(float(getattr(llm_cfg, 'temp', 0.2)))

        self.cbMode.currentIndexChanged.connect(self._reflow_mode_ui)

        self.btnEditTR  = QPushButton("Настроить промпт (Переводчик)")
        self.btnPrevTR  = QPushButton("Предпросмотр (Переводчик)")
        self.btnEditTR.clicked.connect(self._edit_tr_prompt)
        self.btnPrevTR.clicked.connect(self._preview_tr)

        f2 = self._fTR = QFormLayout(self.gbTR)
        f2.addRow("host:", self.edHost2)
        f2.addRow("port:", self.spPort2)
        f2.addRow("timeout, сек:", self.spTO2)
        f2.addRow("temperature:", self.spTemp2)
        f2.addRow("ctx-size:", self.spCtx2)
        f2.addRow("batch-size:", self.spBatch2)
        f2.addRow("ubatch-size:", self.spUB2)
        f2.addRow("ngl:", self.spNGL2)
        f2.addRow(self.btnEditTR)
        f2.addRow(self.btnPrevTR)
        formModel.addWidget(self.gbTR)

        # Настройки модели (SOLO)
        self.gbLLM = QGroupBox("Настройки модели (SOLO)")
        flm = self._fLLM = QFormLayout(self.gbLLM)
        flm.addRow("max_tokens:", self.spMaxTok)
        flm.addRow("timeout, сек:", self.spTO)
        flm.addRow("temperature:", self.spTemp)
        formModel.addWidget(self.gbLLM)

        self.gbSrv = QGroupBox("Сервер (llama.cpp)")
        fsrv = self._fSrv = QFormLayout(self.gbSrv)
        fsrv.addRow("ctx-size:", self.spCtx)
        fsrv.addRow("batch-size:", self.spBatch)
        fsrv.addRow("ubatch-size:", self.spUBatch)
        fsrv.addRow("ngl:", self.spNGL)

        rowSrv = QWidget()
        h = QHBoxLayout(rowSrv)
        h.setContentsMargins(0, 0, 0, 0)
        h.addWidget(QLabel("host:"))
        h.addWidget(self.edHost)
        h.addSpacing(8)
        h.addWidget(QLabel("port:"))
        h.addWidget(self.spPort)
        fsrv.addRow(rowSrv)

        formModel.addWidget(self.gbSrv)

        # Кнопки промпта (SOLO)
        rowPrompt = QHBoxLayout()
        rowPrompt.addWidget(self.btnPrompt)
        rowPrompt.addWidget(self.btnPreview)
        formModel.addLayout(rowPrompt)

        formModel.addStretch()
        scrollModel.setWidget(innerModel)
        layModel.addWidget(scrollModel)
        self.stack.addWidget(pageModel)

        # --------------------------------------------------------
        # СТРАНИЦА 4 — ПОЛНОЭКРАННЫЙ РЕЖИМ (FULLSCREEN)
        # --------------------------------------------------------

        pageFullscreen = QWidget()
        fsLayout = QVBoxLayout(pageFullscreen)
        fsLayout.setContentsMargins(0, 0, 0, 0)

        scrollFS = QScrollArea(pageFullscreen)
        scrollFS.setWidgetResizable(True)
        innerFS = QWidget(scrollFS)
        formFS = QVBoxLayout(innerFS)

        # Начать перевод (FS)
        topRowFS = QHBoxLayout()
        self.btnStartFS = QPushButton("Начать полноэкранный перевод (BETA)")
        self.btnStartFS.clicked.connect(self._start_fullscreen)
        self.cbModeFS = QComboBox()
        self.cbModeFS.addItems([
            "SOLO (один запрос на всё, упрощённый)",
            "DUAL (распознавание и перевод отдельно)",
            "ONLINE (OCR + Google)"
        ])
        self.cbModeFS.currentIndexChanged.connect(self._reflow_mode_ui)

        self.cbSourceLangFS = QComboBox()
        self.cbSourceLangFS.addItem("English", "en")
        self.cbSourceLangFS.addItem("Japanese", "ja")
        self.cbSourceLangFS.addItem("Chinese", "ch_sim")
        self.cbSourceLangFS.addItem("Korean", "ko")
        self.cbSourceLangFS.setMinimumWidth(100)

        topRowFS.addWidget(self.btnStartFS)
        topRowFS.addSpacing(12)
        topRowFS.addWidget(self.cbModeFS)
        topRowFS.addSpacing(12)
        topRowFS.addWidget(QLabel("Исходный язык:"))
        topRowFS.addWidget(self.cbSourceLangFS)
        topRowFS.addStretch()
        formFS.addLayout(topRowFS)

        # Тип текста (Game / Wiki)
        self.cbTextTypeFS = QComboBox()
        self.cbTextTypeFS.addItems(["Game Dialogue (Default)", "Wiki / Large Text"])
        formFS.addWidget(QLabel("Тип текста:"))
        formFS.addWidget(self.cbTextTypeFS)

        # Окно для захвата
        gbWinFS = QGroupBox("Окно для захвата")
        lwFS = QHBoxLayout(gbWinFS)
        self.cbWindowFS = QComboBox()
        self.btnRefreshWinFS = QPushButton("Обновить список")
        self.btnRefreshWinFS.clicked.connect(self._fill_windows)
        lwFS.addWidget(QLabel("Окно:"))
        lwFS.addWidget(self.cbWindowFS, 1)
        lwFS.addWidget(self.btnRefreshWinFS)
        formFS.addWidget(gbWinFS)

        # Выбор модели
        gbModelsFS = QGroupBox("Модели")
        fmModelsFS = QFormLayout(gbModelsFS)

        self.lblSoloModelFS   = QLabel("SOLO .gguf:")
        self.lblSoloMmprojFS  = QLabel("SOLO mmproj:")
        self.lblOcrModelFS    = QLabel("DUAL OCR .gguf:")
        self.lblOcrMmprojFS   = QLabel("DUAL OCR mmproj:")
        self.lblTrModelFS     = QLabel("DUAL TR .gguf:")

        self.cbModelFS  = QComboBox()
        self.cbMmprojFS = QComboBox()
        self.cbModelOCR_FS  = QComboBox()
        self.cbMmprojOCR_FS = QComboBox()
        self.cbModelTR_FS   = QComboBox()

        fmModelsFS.addRow(self.lblSoloModelFS,  self.cbModelFS)
        fmModelsFS.addRow(self.lblSoloMmprojFS, self.cbMmprojFS)
        fmModelsFS.addRow(self.lblOcrModelFS,   self.cbModelOCR_FS)
        fmModelsFS.addRow(self.lblOcrMmprojFS,  self.cbMmprojOCR_FS)
        fmModelsFS.addRow(self.lblTrModelFS,    self.cbModelTR_FS)

        formFS.addWidget(gbModelsFS)
        formFS.addStretch()

        scrollFS.setWidget(innerFS)
        fsLayout.addWidget(scrollFS)
        self.stack.addWidget(pageFullscreen)

        # --------------------------------------------------------
        # СТРАНИЦА 5 — ИНФО
        # --------------------------------------------------------

        pageInfo = QWidget()
        layInfo = QVBoxLayout(pageInfo)
        infoLabel = QLabel()
        infoLabel.setTextFormat(Qt.RichText)
        infoLabel.setOpenExternalLinks(True)
        infoLabel.setWordWrap(True)
        infoLabel.setText("АИ переводчик by IgoRexa. <br>"
                            f"Версия {APP_VERSION} <br>"
                            "GitHub: "
                            "<a href='https://github.com/igorexa225/AIGameTranslater'>"
                            "https://github.com/igorexa225/AIGameTranslater"
                            "</a>")
        layInfo.addWidget(infoLabel)
        infoLabel.setStyleSheet("font-size: 14pt;")
        layInfo.addStretch()
        self.stack.addWidget(pageInfo)

        # по умолчанию показываем Дом
        self.btnNavHome.setChecked(True)
        self.stack.setCurrentIndex(0)

        # навигация
        self.btnNavHome.clicked.connect(lambda: self._switch_page(0))
        self.btnNavCustomize.clicked.connect(lambda: self._switch_page(1))
        self.btnNavDownload.clicked.connect(lambda: self._switch_page(2))
        self.btnNavModel.clicked.connect(lambda: self._switch_page(3))
        self.btnNavFullscreen.clicked.connect(lambda: self._switch_page(4))
        self.btnNavInfo.clicked.connect(lambda: self._switch_page(5))
        
        self.overlay = Overlay(on_quit=self._back_from_overlay, start_worker_immediately=False)
        self.overlay.show()
        self.fs_overlay = None  # Для полноэкранного режима
        self.raise_()  # держим окно настроек сверху

        self._rescan_models()
        self._fill_windows()
        self._load_prefs_into_ui()
        self.overlay.register_hotkeys()     # оверлей уже показан с умолчаниями — ставим свои
        self._reflow_mode_ui()
        self._init_tray()
    
    def _refresh_presets_ui(self):
        presets = load_region_presets()
        for n, (lbl, btn) in getattr(self, "presetRows", {}).items():
            key = HOTKEYS.get(f"preset_{n}") or ""
            lbl.setText(preset_caption(n, presets) + (f"   [{key}]" if key else ""))
            btn.setEnabled(str(n) in presets)

    def _delete_preset(self, n: int):
        if QMessageBox.question(self, "Шаблоны областей",
                                f"Удалить шаблон {n}? Его нельзя будет вернуть.") != QMessageBox.Yes:
            return
        presets = load_region_presets()
        presets.pop(str(n), None)
        save_region_presets(presets)
        self._refresh_presets_ui()

    def _reset_hotkeys(self):
        """Вернуть сочетания по умолчанию."""
        for _hid, key, _label, default in HOTKEY_ACTIONS:
            ed = self.hkEdits.get(key)
            if ed is not None:
                ed.setKeySequence(QKeySequence.fromString(default, QKeySequence.PortableText))

    def _apply_hotkeys_now(self):
        """Сочетания из полей -> HOTKEYS -> заново в Windows. Без окна о дублях: оно
        появится при сохранении настроек (_collect_hotkeys)."""
        for _hid, key, _label, default in HOTKEY_ACTIONS:
            ed = self.hkEdits.get(key)
            if ed is not None:
                HOTKEYS[key] = ed.keySequence().toString(QKeySequence.PortableText) or default
        ov = getattr(self, "overlay", None)
        if ov is not None:
            ov.register_hotkeys()
        self._refresh_presets_ui()          # в списке шаблонов подписаны их клавиши

    def _collect_hotkeys(self) -> dict:
        """Снять сочетания из полей и предупредить о дублях."""
        out = {}
        for _hid, key, _label, default in HOTKEY_ACTIONS:
            ed = self.hkEdits.get(key)
            out[key] = ed.keySequence().toString(QKeySequence.PortableText) if ed else default
        bad = hotkey_conflicts(out)
        if bad:
            pairs = "; ".join(f"«{a}» и «{b}»" for a, b in bad)
            QMessageBox.warning(self, "Одинаковые сочетания",
                                "Одно и то же сочетание назначено: " + pairs +
                                ". Сработает только одно из этих действий.")
        return out

    def _reload_devices(self, force: bool = False):
        """Перезаполняем список видеокарт по ответу llama-server --list-devices."""
        keep = self.cbDevice.currentData() if self.cbDevice.count() else None
        self.cbDevice.blockSignals(True)
        self.cbDevice.clear()
        self.cbDevice.addItem("Автоматически (все устройства)", "")
        try:
            for dev_id, desc in list_llama_devices(SERVER_EXE, force=force):
                self.cbDevice.addItem(f"{dev_id}: {desc}", dev_id)
        except Exception as e:
            print("[UI] device list error:", e)
        if keep:
            i = self.cbDevice.findData(keep)
            if i >= 0:
                self.cbDevice.setCurrentIndex(i)
            else:
                # Карта пропала (сменили сборку llama.cpp) — не молчим
                self.cbDevice.addItem(f"{keep} (не найдена сейчас)", keep)
                self.cbDevice.setCurrentIndex(self.cbDevice.count() - 1)
        self.cbDevice.blockSignals(False)

    def _open_model_hub(self):
        # пытаемся угадать папку моделей
        base = ""
        try:
            base = os.path.dirname(self.cbModel.currentText().strip() or "")
            if not base:
                base = str((BASE_DIR / "models" / "llm").resolve())
        except Exception:
            base = os.path.join(os.getcwd(), "models", "llm")

        dlg = ModelHubDialog(self, default_models_dir=base)
        dlg.exec()

        # после закрытия — рескан моделей (если метод есть)
        for name in ("_rescan_models", "_scan_models", "_scan_models_ui", "_rebuild_models_list"):
            if hasattr(self, name):
                try:
                    getattr(self, name)()
                    break
                except Exception as e:
                    print("[ModelHub] rescan error:", e)
    
    def _switch_page(self, index: int):
        """Переключение вкладок слева."""
        if hasattr(self, "stack"):
            self.stack.setCurrentIndex(index)
        # подсветка выбранной кнопки
        btns = [
            getattr(self, "btnNavHome", None),
            getattr(self, "btnNavCustomize", None),
            getattr(self, "btnNavDownload", None),
            getattr(self, "btnNavModel", None),
            getattr(self, "btnNavFullscreen", None),
            getattr(self, "btnNavInfo", None),
        ]
        for i, b in enumerate(btns):
            if b is not None:
                b.setChecked(i == index)
                
        if index == 4:
            if not getattr(self, "_fs_warning_shown", False):
                QMessageBox.warning(self, "Внимание", "Полноэкранный режим всё еще в процессе разработки и может не работать должным образом.")
                self._fs_warning_shown = True
    
    def _adv(self, widget, base):
        """Значение поля из «Расширенных настроек»; пока они выключены — значение по умолчанию."""
        if self.cbAdvanced.isChecked():
            return float(widget.value()) if isinstance(base, float) else int(widget.value())
        return base

    def _single_model(self) -> bool:
        """DUAL на одной модели: распознавание и перевод делает один сервер в два слота."""
        return self.cbMode.currentIndex() == 1 and self.cbSingle.isChecked()

    def _ocr_parallel(self) -> int:
        # полноэкранный режим шлёт много коротких запросов разом — ему нужно больше слотов
        if getattr(self, "_fs_parallel", 0):
            return int(self._fs_parallel)
        return 2 if self._single_model() else 1

    def _tr_ctx(self) -> int:
        """Контекст, доступный переводчику (по нему считается бюджет истории диалога).
        У одной модели контекст сервера делится между двумя слотами поровну."""
        if self._single_model():
            return int(self.spCtx1.value()) // 2
        return int(self.spCtx2.value())

    def _reflow_mode_ui(self, *_):
        """Управление видимостью настроек в зависимости от режима."""
        mode = self.cbMode.currentIndex() # 0=SOLO, 1=DUAL, 2=ONLINE
        
        # === ЛОГИЧЕСКИЕ ФЛАГИ ===
        is_solo   = (mode == 0)
        is_dual   = (mode == 1)
        is_online = (mode == 2)

        # OCR нужен везде, КРОМЕ Solo (в Solo он встроен в основную модель)
        # Но в UI мы разделили: SOLO настройки отдельно, OCR (Dual/Online) отдельно.
        needs_separate_ocr = (is_dual or is_online)

        # Текстовая модель (TR) нужна ТОЛЬКО в Dual
        needs_local_tr = is_dual

        # Лор и Промпты нужны только для нейросетей (Solo и Dual)
        needs_ai_context = (is_solo or is_dual)

        # === Вкладка "Дом" (Home) ===
        
        # 1. Блок выбора моделей SOLO
        self.lblSoloModel.setVisible(is_solo)
        self.cbModel.setVisible(is_solo)
        self.lblSoloMmproj.setVisible(is_solo)
        self.cbMmproj.setVisible(is_solo)

        # 2. Блок выбора моделей OCR (для Dual/Online)
        self.lblOcrModel.setVisible(needs_separate_ocr)
        self.cbModelOCR.setVisible(needs_separate_ocr)
        self.lblOcrMmproj.setVisible(needs_separate_ocr)
        self.cbMmprojOCR.setVisible(needs_separate_ocr)

        # 3. Блок выбора модели TR (только Dual)
        # одна модель на всё — вторую выбирать незачем
        single = is_dual and hasattr(self, "cbSingle") and self.cbSingle.isChecked()
        self.lblTrModel.setVisible(needs_local_tr and not single)
        self.cbModelTR.setVisible(needs_local_tr and not single)

        # 4. Лор и Фразбук (Скрываем в Online, так как Google их не понимает)
        # Нам нужно найти виджеты gbLore и gbPB. 
        # В __init__ мы их добавляли, но не сохранили в self. 
        # Но у нас есть self.edLore, self.btnLore, self.edPB, self.btnPB
        # Лучше всего скрыть родительские GroupBox, если мы их найдем, 
        # или просто скрыть сами поля.
        
        # Попробуем найти GroupBox через родителя кнопки
        if hasattr(self, "btnLore"):
            gb_lore = self.btnLore.parentWidget()
            if gb_lore and isinstance(gb_lore, QGroupBox):
                gb_lore.setVisible(needs_ai_context)
        
        if hasattr(self, "btnPB"):
            gb_pb = self.btnPB.parentWidget()
            if gb_pb and isinstance(gb_pb, QGroupBox):
                gb_pb.setVisible(needs_ai_context)

        # === Вкладка "Настройки моделей" (Model Settings) ===
        
        # 1. Группы настроек SOLO (gbLLM, gbGen, gbSrv)
        for w in (getattr(self, "gbLLM", None),
                  getattr(self, "gbSrv", None),
                  getattr(self, "btnPrompt", None),     # Кнопка настройки промпта SOLO
                  getattr(self, "btnPreview", None)):   # Кнопка превью SOLO
            if w is not None:
                w.setVisible(is_solo)

        # 2. Группа OCR (gbOCR) - нужна для Dual и Online
        # Но внутри неё кнопки "Edit Prompt" (OCR) нужны только для Dual? 
        # Нет, OCR промпт "Return JSON..." нужен всегда, его можно оставить.
        if getattr(self, "gbOCR", None):
            self.gbOCR.setVisible(needs_separate_ocr)

        # 3. Группа TR (gbTR) - нужна ТОЛЬКО для Dual
        if getattr(self, "gbTR", None):
            self.gbTR.setVisible(needs_local_tr)

        # 4. Строки внутри групп: второй сервер и расширенные настройки
        if hasattr(self, "_fSrv"):
            adv = self.cbAdvanced.isChecked()
            self.cbSingle.setVisible(is_dual)
            for w in (self.edHost2, self.spPort2, self.spCtx2, self.spNGL2):
                self._fTR.setRowVisible(w, not single)
            for w in (self.spBatch2, self.spUB2):
                self._fTR.setRowVisible(w, adv and not single)
            self._fTR.setRowVisible(self.spTemp2, adv)
            for w in (self.spBatch1, self.spUB1):
                self._fOCR.setRowVisible(w, adv)
            self._fLLM.setRowVisible(self.spTemp, adv)
            for w in (self.spBatch, self.spUBatch):
                self._fSrv.setRowVisible(w, adv)
        
        self.cbMemory.setEnabled(not is_online)
            
        if is_online:
            self.cbMemory.setToolTip("В режиме ONLINE контекст и память недоступны (Google переводит фразы изолированно).")
        else:
            self.cbMemory.setToolTip("Сохранять историю диалога для улучшения перевода (кто говорит, пол персонажа).")

        # === Вкладка "Полноэкранный режим" (Fullscreen) ===
        if hasattr(self, "cbModeFS"):
            mode_fs = self.cbModeFS.currentIndex()
            is_solo_fs   = (mode_fs == 0)
            is_dual_fs   = (mode_fs == 1)
            is_online_fs = (mode_fs == 2)
            needs_separate_ocr_fs = (is_dual_fs or is_online_fs)
            needs_local_tr_fs = is_dual_fs

            self.lblSoloModelFS.setVisible(is_solo_fs)
            self.cbModelFS.setVisible(is_solo_fs)
            self.lblSoloMmprojFS.setVisible(is_solo_fs)
            self.cbMmprojFS.setVisible(is_solo_fs)

            self.lblOcrModelFS.setVisible(needs_separate_ocr_fs)
            self.cbModelOCR_FS.setVisible(needs_separate_ocr_fs)
            self.lblOcrMmprojFS.setVisible(needs_separate_ocr_fs)
            self.cbMmprojOCR_FS.setVisible(needs_separate_ocr_fs)

            single_fs = needs_local_tr_fs and hasattr(self, "cbSingle") and self.cbSingle.isChecked()
            self.lblTrModelFS.setVisible(needs_local_tr_fs and not single_fs)
            self.cbModelTR_FS.setVisible(needs_local_tr_fs and not single_fs)
    
    def _load_prefs_into_ui(self):
        p = _load_prefs()
        
        def _set_combo(cb, text):
            if cb is not None:
                i = cb.findText(text)
                if i >= 0: cb.setCurrentIndex(i)

        sl = p.get("source_lang", "en")
        idx = self.cbSourceLang.findData(sl)
        if idx >= 0:
            self.cbSourceLang.setCurrentIndex(idx)
            if hasattr(self, "cbSourceLangFS"): self.cbSourceLangFS.setCurrentIndex(idx)
        else:
            self.cbSourceLang.setCurrentIndex(0) # En по умолчанию
            if hasattr(self, "cbSourceLangFS"): self.cbSourceLangFS.setCurrentIndex(0)
            
        # Text Type
        tt = p.get("text_type_mode", "game")
        self.cbTextType.setCurrentIndex(1 if tt == "wiki" else 0)
        if hasattr(self, "cbTextTypeFS"):
            self.cbTextTypeFS.setCurrentIndex(1 if tt == "wiki" else 0)
        
        # Логика миграции со старого конфига
        old_dual = bool(p.get("dual_enabled", False))
        saved_mode = p.get("work_mode", None)

        if saved_mode is not None:
            self.cbMode.setCurrentIndex(int(saved_mode))
            if hasattr(self, "cbModeFS"): self.cbModeFS.setCurrentIndex(int(saved_mode))
        else:
            # Параметра нет. Старый конфиг с флагом dual — конвертируем его;
            # настроек нет вовсе (первый запуск) — DUAL, это основной режим.
            _mode = (1 if old_dual else 0) if "dual_enabled" in p else 1
            self.cbMode.setCurrentIndex(_mode)
            if hasattr(self, "cbModeFS"): self.cbModeFS.setCurrentIndex(_mode)
        # шрифт
        fam = p.get("font_family")
        if fam:
            from PySide6.QtGui import QFont
            self.fontFamily.setCurrentFont(QFont(fam))
        self.fontSize.setValue(int(p.get("font_size", 22)))
        self.fontBold.setChecked(bool(p.get("font_bold", False)))
        # модель
        model = p.get("model_path", "")
        if model:
            i = self.cbModel.findText(model)
            if i >= 0: self.cbModel.setCurrentIndex(i)
            if hasattr(self, "cbModelFS"): _set_combo(self.cbModelFS, model)
        mmproj = p.get("mmproj_path", "")
        if mmproj:
            i = self.cbMmproj.findText(mmproj)
            if i >= 0: self.cbMmproj.setCurrentIndex(i)
            if hasattr(self, "cbMmprojFS"): _set_combo(self.cbMmprojFS, mmproj)
        # лор
        if "lore_path" in p:
            self.edLore.setText(p["lore_path"])
        
        # phrasebook (исправлено)
        if "phrasebook_path" in p:
            self.edPB.setText(p["phrasebook_path"])
        # LLM
        self.spMaxTok.setValue(int(p.get("max_tokens", 1024)))
        self.spTO.setValue(float(p.get("timeout_s", 30.0)))
        self.spTemp.setValue(float(p.get("temp", 0.2)))

        # Где крутить EasyOCR (страж кадров). "auto" | true | false
        global EASYOCR_GPU
        EASYOCR_GPU = p.get("easyocr_gpu", "auto")

        # Горячие клавиши: в HOTKEYS их читает регистрация в showEvent,
        # в поля — чтобы пользователь видел текущие.
        saved_hk = p.get("hotkeys") or {}
        for _hid, _k, _lbl, _default in HOTKEY_ACTIONS:
            HOTKEYS[_k] = saved_hk.get(_k, _default)
            _ed = getattr(self, "hkEdits", {}).get(_k)
            if _ed is not None:
                _ed.setKeySequence(QKeySequence.fromString(HOTKEYS[_k],
                                                           QKeySequence.PortableText))

        self.spCtx.setValue(int(p.get("ctx", DEF_CTX_SOLO)))
        self.spBatch.setValue(int(p.get("batch", BASE_BATCH)))
        self.spUBatch.setValue(int(p.get("ubatch", BASE_UBATCH)))
        self.spNGL.setValue(int(p.get("ngl", 999)))
        self.cbFlashAttn.setChecked(bool(p.get("use_flash_attn", False)))
        self.cbDraft.setChecked(bool(p.get("use_draft", True)))
        dev = p.get("gpu_device", "")
        if dev:
            i = self.cbDevice.findData(dev)
            if i < 0:
                self.cbDevice.addItem(f"{dev} (не найдена сейчас)", dev)
                i = self.cbDevice.count() - 1
            self.cbDevice.setCurrentIndex(i)

        ctype = p.get("cache_type_k", "q4_0") # q4_0 по умолчанию для легкого пресета
        idx = self.cbCacheType.findData(ctype)
        if idx >= 0:
            self.cbCacheType.setCurrentIndex(idx)
        else:
            self.cbCacheType.setCurrentIndex(1) # q4_0
        self.edHost.setText(p.get("host", "127.0.0.1"))
        try: self.spPort.setValue(int(p.get("port", 8080)))
        except Exception: pass
        # OCR
        if (m := p.get("dual_ocr_model","")):
            i=self.cbModelOCR.findText(m);    self.cbModelOCR.setCurrentIndex(max(i,0))
            if hasattr(self, "cbModelOCR_FS"): _set_combo(self.cbModelOCR_FS, m)
        if (mm := p.get("dual_ocr_mmproj","")):
            i=self.cbMmprojOCR.findText(mm);  self.cbMmprojOCR.setCurrentIndex(max(i,0))
            if hasattr(self, "cbMmprojOCR_FS"): _set_combo(self.cbMmprojOCR_FS, mm)
        self.edHost1.setText(p.get("dual_ocr_host","127.0.0.1"))
        try: self.spPort1.setValue(int(p.get("dual_ocr_port",8080)))
        except: pass
        try: self.spMaxTok1.setValue(int(p.get("dual_ocr_max_tokens", DEF_OCR_MAX_TOKENS)))
        except: pass
        self.spCtx1.setValue(int(p.get("dual_ocr_ctx", DEF_CTX_OCR)))
        self.spBatch1.setValue(int(p.get("dual_ocr_batch", BASE_BATCH)))
        self.spUB1.setValue(int(p.get("dual_ocr_ubatch", BASE_UBATCH)))
        self.spNGL1.setValue(int(p.get("dual_ocr_ngl",999)))
        self._ocr_prompt_override = p.get("dual_ocr_system_override","")
        # TR
        if (m := p.get("dual_tr_model","")):
            i=self.cbModelTR.findText(m);     self.cbModelTR.setCurrentIndex(max(i,0))
            if hasattr(self, "cbModelTR_FS"): _set_combo(self.cbModelTR_FS, m)
        self.edHost2.setText(p.get("dual_tr_host","127.0.0.1"))
        try: self.spPort2.setValue(int(p.get("dual_tr_port",8081)))  
        except: pass
        self.spCtx2.setValue(int(p.get("dual_tr_ctx", DEF_CTX_TR)))
        self.spBatch2.setValue(int(p.get("dual_tr_batch", BASE_BATCH)))
        self.spUB2.setValue(int(p.get("dual_tr_ubatch", BASE_UBATCH)))
        self.spNGL2.setValue(int(p.get("dual_tr_ngl",999)))
        self.spTO2.setValue(float(p.get("dual_tr_timeout_s", p.get("timeout_s", 30.0))))
        self.spTO1.setValue(float(p.get("dual_ocr_timeout_s", p.get("timeout_s", 30.0))))
        self.cbAdvanced.setChecked(bool(p.get("advanced_settings", False)))
        # «Одна модель»: в старых настройках такой галочки не было — считаем её включённой,
        # если оба сервера смотрели в один адрес. У новых пользователей включена.
        if "dual_single_model" in p:
            _single = bool(p["dual_single_model"])
        elif "dual_tr_port" in p:
            _single = ((p.get("dual_ocr_host", "127.0.0.1"), int(p.get("dual_ocr_port", 8080))) ==
                       (p.get("dual_tr_host", "127.0.0.1"), int(p.get("dual_tr_port", 8081))))
        else:
            _single = True
        self.cbSingle.setChecked(_single)
        self.cbStreamTR.setChecked(bool(p.get("stream_translation", True)))
        self.cbGuessGender.setChecked(bool(p.get("guess_hidden_gender", True)))
        self.spTemp2.setValue(float(p.get("dual_tr_temp",      p.get("temp", 0.2))))
        self._tr_prompt_override = p.get("dual_tr_system_override","")
        # константы
        self.spFps.setValue(float(p.get("fps", MAX_OCR_FPS)))
        self.cbSmartNameRemoval.setChecked(bool(p.get("smart_name_removal", True)))
        self.cbOverlayBoxes.setChecked(bool(p.get("draw_over_original", True)))
        
        hide_c = bool(p.get("hide_console", False))
        self.cbHideConsole.setChecked(hide_c)
        globals()["HIDE_CONSOLE"] = hide_c
        _toggle_console(hide_c)

        self.cbMemory.setChecked(bool(p.get("memory_enabled", True)))
        self.cbTranscript.setChecked(bool(p.get("transcript", False)))
        self.cbTranscriptOnly.setChecked(bool(p.get("transcript_only", False)))
        if set_memory_enabled is not None:
            try:
                set_memory_enabled(self.cbMemory.isChecked())
            except Exception as e:
                print("[UI] set_memory_enabled load error:", e)
        self.spHandle.setValue(int(p.get("handle", 15)))
        self.spBorder.setValue(int(p.get("border_w", BORDER_WIDTH)))
        
        bg_mode = p.get("bg_mode", PANEL_BG_MODE)
        idx = self.cbBgMode.findData(bg_mode)
        if idx < 0:
            idx = 0
        self.cbBgMode.setCurrentIndex(idx)

        # из сохранённого alpha (0..255) получаем уровень 1..10
        alpha = int(p.get("bg_alpha", PANEL_BG_ALPHA))
        alpha = max(0, min(255, alpha))
        level = 1 if alpha == 0 else max(1, min(10, round(alpha / 255.0 * 10)))
        self.spBgAlpha.setValue(level)

        # сразу применяем фон
        self._apply_bg_settings()
        self.cbBgMode.currentIndexChanged.connect(lambda _ : self._apply_bg_settings())
        self.spBgAlpha.valueChanged.connect(lambda _ : self._apply_bg_settings())
        
        globals()["PANEL_BG_MODE"]  = self.cbBgMode.currentData()
        globals()["PANEL_BG_ALPHA"] = int(self.spBgAlpha.value())
        
        box_mode = p.get("box_bg_mode", BOX_BG_MODE)
        idx2 = self.cbBoxBgMode.findData(box_mode)
        if idx2 < 0:
            idx2 = 0
        self.cbBoxBgMode.setCurrentIndex(idx2)

        alpha_box = int(p.get("box_bg_alpha", BOX_BG_ALPHA))
        alpha_box = max(0, min(255, alpha_box))
        level_box = 1 if alpha_box == 0 else max(1, min(10, round(alpha_box / 255.0 * 10)))
        self.spBoxBgAlpha.setValue(level_box)

        # сразу применяем фон под строками
        self._apply_box_bg_settings()
        self.cbBoxBgMode.currentIndexChanged.connect(lambda _ : self._apply_box_bg_settings())
        self.spBoxBgAlpha.valueChanged.connect(lambda _ : self._apply_box_bg_settings())

        self.overlay.bg_mode  = PANEL_BG_MODE
        self.overlay.bg_alpha = PANEL_BG_ALPHA

        try:
            for r in getattr(self.overlay, "regions", []):
                if getattr(r, "panel", None):
                    r.panel.apply_acrylic()
        except Exception as e:
            print("[UI] apply bg prefs error:", e)
        # окно
        want = p.get("window_title", "")
        if want:
            i = self.cbWindow.findText(want)
            if i >= 0: self.cbWindow.setCurrentIndex(i)
            if hasattr(self, "cbWindowFS"): _set_combo(self.cbWindowFS, want)
        # system override (если был сохранён)
        sys_ovr = p.get("system_override")
        if sys_ovr:
            llm_cfg.system_override = sys_ovr
        #регионы
        regions = p.get("regions")
        if regions:
            try:
                self.overlay.load_regions_from_prefs(regions)
            except Exception as e:
                print("[UI] load regions prefs error:", e)
                
    def _apply_bg_settings(self):
        """Применить текущие настройки фона ко всем панелям сразу."""
        global PANEL_BG_MODE, PANEL_BG_ALPHA

        mode = self.cbBgMode.currentData()
        level = int(self.spBgAlpha.value())  # 1..10

        # Маппинг 1–10 → 0..255 (линейно)
        level = max(1, min(10, level))
        alpha = int(round(level / 10.0 * 255))

        PANEL_BG_MODE = mode
        PANEL_BG_ALPHA = alpha

        self.overlay.bg_mode = PANEL_BG_MODE
        self.overlay.bg_alpha = PANEL_BG_ALPHA

        # Перекинуть настройки на все RegionPanel
        try:
            for r in getattr(self.overlay, "regions", []):
                panel = getattr(r, "panel", None)
                if panel is not None:
                    panel.apply_acrylic()
                    panel.update()
        except Exception as e:
            print("[UI] apply bg settings error:", e)
            
    def _apply_box_bg_settings(self):
        """Применить настройки фона под строками ко всем панелям."""
        global BOX_BG_MODE, BOX_BG_ALPHA

        mode = self.cbBoxBgMode.currentData()
        level = int(self.spBoxBgAlpha.value())  # 1..10

        level = max(1, min(10, level))
        alpha = int(round(level / 10.0 * 255))

        BOX_BG_MODE = mode
        BOX_BG_ALPHA = alpha

        # Перерисовать все RegionPanel, чтобы фон под строками обновился
        try:
            for r in getattr(self.overlay, "regions", []):
                panel = getattr(r, "panel", None)
                if panel is not None:
                    panel.update()
        except Exception as e:
            print("[UI] apply box-bg settings error:", e)
            
    def _collect_prefs(self) -> dict:
        # Снимаем сочетания до сборки словаря: заодно предупредит о дублях
        hk_now = self._collect_hotkeys()
        HOTKEYS.update(hk_now)

        prefs = {
            "font_family": self.fontFamily.currentFont().family(),
            "source_lang": self.cbSourceLang.currentData(),
            "text_type_mode": "wiki" if self.cbTextType.currentIndex() == 1 else "game",
            "font_size": int(self.fontSize.value()),
            "font_bold": bool(self.fontBold.isChecked()),
            "model_path": self.cbModel.currentText().strip(),
            "mmproj_path": self.cbMmproj.currentText().strip(),
            "lore_path": self.edLore.text().strip(),
            "phrasebook_path": self.edPB.text().strip(),
            "max_tokens": int(self.spMaxTok.value()),
            "timeout_s": float(self.spTO.value()),
            "temp": float(self.spTemp.value()),
            "fps": float(self.spFps.value()),
            "smart_name_removal": bool(self.cbSmartNameRemoval.isChecked()),
            "border_w": int(self.spBorder.value()),
            "render_mode": "instant",
            "advanced_settings": bool(self.cbAdvanced.isChecked()),
            "dual_single_model": bool(self.cbSingle.isChecked()),
            "stream_translation": bool(self.cbStreamTR.isChecked()),
            "guess_hidden_gender": bool(self.cbGuessGender.isChecked()),
            "dual_ocr_timeout_s": float(self.spTO1.value()),
            "draw_over_original": bool(self.cbOverlayBoxes.isChecked()),
            "hide_console": bool(self.cbHideConsole.isChecked()),
            "memory_enabled": bool(self.cbMemory.isChecked()),
            "transcript": bool(self.cbTranscript.isChecked()),
            "transcript_only": bool(self.cbTranscriptOnly.isChecked()),
            "handle": int(self.spHandle.value()),
            "bg_mode": self.cbBgMode.currentData(),
            "bg_alpha": int(round(max(1, min(10, self.spBgAlpha.value())) / 10.0 * 255)),
            "box_bg_mode": self.cbBoxBgMode.currentData(),
            "box_bg_alpha": int(round(max(1, min(10, self.spBoxBgAlpha.value())) / 10.0 * 255)),
            "window_title": self.cbWindow.currentText().strip(),
            "system_override": llm_cfg.system_override or "",
            "easyocr_gpu": EASYOCR_GPU,
            "ctx": int(self.spCtx.value()),
            "batch": int(self.spBatch.value()),
            "ubatch": int(self.spUBatch.value()),
            "ngl": int(self.spNGL.value()),
            "use_flash_attn": self.cbFlashAttn.isChecked(),
            "use_draft": self.cbDraft.isChecked(),
            "cache_type_k": self.cbCacheType.currentData(),
            "gpu_device": self.cbDevice.currentData() or "",
            "hotkeys": hk_now,
            "host": self.edHost.text().strip(),
            "port": int(self.spPort.value()),
        }

        # dual-mode
        prefs["work_mode"] = self.cbMode.currentIndex()
        prefs["dual_enabled"] = (self.cbMode.currentIndex() == 1) # для совместимости
        prefs["dual_ocr_model"]  = self.cbModelOCR.currentText().strip()
        prefs["dual_ocr_mmproj"] = self.cbMmprojOCR.currentText().strip()
        prefs["dual_ocr_host"]   = self.edHost1.text().strip()
        prefs["dual_ocr_max_tokens"] = int(self.spMaxTok1.value())
        prefs["dual_ocr_port"]   = int(self.spPort1.value())
        prefs["dual_ocr_ctx"]    = int(self.spCtx1.value())
        prefs["dual_ocr_batch"]  = int(self.spBatch1.value())
        prefs["dual_ocr_ubatch"] = int(self.spUB1.value())
        prefs["dual_ocr_ngl"]    = int(self.spNGL1.value())
        prefs["dual_ocr_system_override"] = getattr(self, "_ocr_prompt_override", "")

        prefs["dual_tr_model"]  = self.cbModelTR.currentText().strip()
        prefs["dual_tr_host"]   = self.edHost2.text().strip()
        prefs["dual_tr_port"]   = int(self.spPort2.value())
        prefs["dual_tr_ctx"]    = int(self.spCtx2.value())
        prefs["dual_tr_batch"]  = int(self.spBatch2.value())
        prefs["dual_tr_ubatch"] = int(self.spUB2.value())
        prefs["dual_tr_ngl"]    = int(self.spNGL2.value())
        prefs["dual_tr_timeout_s"]       = float(self.spTO2.value())
        prefs["dual_tr_temp"]            = float(self.spTemp2.value())
        prefs["dual_tr_system_override"] = getattr(self, "_tr_prompt_override", "")

        # регионы
        try:
            prefs["regions"] = self.overlay.dump_regions_for_prefs()
        except Exception as e:
            print("[UI] dump regions prefs error:", e)

        return prefs

    def _start_server_watch(self):
        """Пока идёт перевод, раз в 2 с проверяем, живы ли серверы, которые запустила программа.
        Раньше упавший сервер замечали только по логу: программа молча стучалась в пустоту,
        а перевод просто переставал появляться."""
        if getattr(self, "_srv_watch", None) is None:
            self._srv_watch = QTimer(self)
            self._srv_watch.timeout.connect(self._check_servers_alive)
        self._srv_watch.start(2000)

    def _stop_server_watch(self):
        if getattr(self, "_srv_watch", None) is not None:
            self._srv_watch.stop()

    def _check_servers_alive(self):
        for proc, tag in ((_LLAMA_PROC, ""), (_LLAMA_PROC2, "[2]")):
            if proc is None or proc.poll() is None:
                continue
            self._stop_server_watch()
            # останавливаем перевод и возвращаемся в настройки, потом объясняем причину
            fs = getattr(self, "fs_overlay", None)
            if fs is not None and fs.isVisible():
                fs.quit_app()
            elif not self.isVisible():
                self.overlay.quit_to_config()
            _explain_server_exit(proc, tag, during_work=True)
            return

    def _back_from_overlay(self):
        self._stop_server_watch()
        try:
            p = _load_prefs()
            p.update(self._collect_prefs())
            _save_prefs(p)
        except Exception as e:
            print("[UI] save on back error:", e)

        # Вызывается по Pause из оверлея
        try:
            stop_all_llama_servers()
        except Exception as e:
            print("[UI] stop_all_llama_servers on back error:", e)

        self.showNormal()
        self.activateWindow()
        self._fill_windows()
        self._refresh_presets_ui()          # шаблоны могли сохранить, пока шёл перевод

    def _fill_windows(self):
        self.cbWindow.clear(); self._hwnd_map = {}
        if hasattr(self, "cbWindowFS"):
            self.cbWindowFS.clear()
        try:
            wins = list_user_windows()
            for title, cls, pid, hwnd in wins:
                text=f"{title}  (PID {pid}, {cls})"
                self.cbWindow.addItem(text)
                if hasattr(self, "cbWindowFS"):
                    self.cbWindowFS.addItem(text)
                self._hwnd_map[text]=hwnd
        except Exception as e:
            QMessageBox.warning(self,"Список окон",f"Ошибка: {e}")

    def _rescan_models(self):
        """Перечитывает папки моделей во все выпадающие списки. Вызывается и на старте,
        и после каждой загрузки, поэтому списки чистятся целиком, а выбор сохраняется."""
        roots = [BASE_DIR/"models"/"lmm", BASE_DIR/"models"/"llm"]
        models, projs = scan_gguf(roots)

        def refill(name, items):
            cb = getattr(self, name, None)    # FS-списков на старте ещё может не быть
            if cb is None:
                return
            keep = cb.currentText()
            cb.clear()
            cb.addItems(items)
            i = cb.findText(keep)
            if i >= 0:
                cb.setCurrentIndex(i)

        for name in ("cbModel", "cbModelOCR", "cbModelTR", "cbModelFS", "cbModelOCR_FS", "cbModelTR_FS"):
            refill(name, models)
        for name in ("cbMmproj", "cbMmprojOCR", "cbMmprojFS", "cbMmprojOCR_FS"):
            refill(name, projs)

    def _browse_lore(self):
        path,_ = QFileDialog.getOpenFileName(self,"Выберите файл имён и терминов", str(BASE_DIR), "Text (*.txt);;All (*.*)")
        if path:
            try:
                p = Path(path)
                try: rel = p.relative_to(BASE_DIR); self.edLore.setText(str(rel))
                except Exception: self.edLore.setText(str(p))
            except Exception:
                self.edLore.setText(path)
        
    def _browse_phrasebook(self):
        path,_ = QFileDialog.getOpenFileName(self, "Выберите файл описания игры и правил перевода", str(BASE_DIR), "Text (*.txt);;All (*.*)")
        if path:
            try:
                p = Path(path)
                try:
                    rel = p.relative_to(BASE_DIR)
                    self.edPB.setText(str(rel))
                except Exception:
                    self.edPB.setText(str(p))
            except Exception:
                self.edPB.setText(path)

    def _edit_prompt(self):
        txt = getattr(llm_cfg, "system_override", "") or ""
        dlg = QDialog(self); dlg.setWindowTitle("System prompt — редактирование")
        lay = QVBoxLayout(dlg)
        te = QPlainTextEdit(txt); te.setMinimumSize(700,500); lay.addWidget(te)
        btn = QPushButton("Сохранить и закрыть"); lay.addWidget(btn)
        def _save():
            llm_cfg.system_override = te.toPlainText().strip() or None
            try:
                p = _load_prefs()
                p["system_override"] = llm_cfg.system_override or ""
                _save_prefs(p)
            except Exception:
                pass
            QMessageBox.information(dlg,"Промпт","Сохранено. Вступит в силу при следующем запросе.")
            dlg.close()
        btn.clicked.connect(_save)
        dlg.setModal(True); dlg.resize(760,540); dlg.exec()

    def _preview_system(self):
        # применить текущий путь лора в объект конфигурации
        lore_path = (self.edLore.text() or "").strip()
        if lore_path and not os.path.isabs(lore_path):
            lore_path = str((BASE_DIR / lore_path).resolve())
        llm_cfg.lore_path = lore_path
        pb_path = (self.edPB.text() or "").strip()
        if pb_path and not os.path.isabs(pb_path):
            pb_path = str((BASE_DIR / pb_path).resolve())
        llm_cfg.phrasebook_path = pb_path
        reset_lore_cache()
        try:
            init_lore_once(llm_cfg)
        except Exception as e:
            print("[LLM] preview init error:", e)
        text = get_system_preview(llm_cfg) or "(empty)"
        dlg = QDialog(self); dlg.setWindowTitle("System prompt — предпросмотр")
        lay = QVBoxLayout(dlg)
        te  = QPlainTextEdit(text); te.setReadOnly(True); te.setMinimumSize(780,520)
        lay.addWidget(te)
        btn = QPushButton("Закрыть"); lay.addWidget(btn); btn.clicked.connect(dlg.close)
        dlg.setModal(True); dlg.resize(820,560); dlg.exec()
        
    def _edit_ocr_prompt(self):
        txt = getattr(self, "_ocr_prompt_override", "")
        dlg = QDialog(self); dlg.setWindowTitle("System (OCR) — редактирование")
        lay = QVBoxLayout(dlg); te=QPlainTextEdit(txt); lay.addWidget(te)
        btn=QPushButton("Сохранить"); lay.addWidget(btn)
        def _save():
            self._ocr_prompt_override = te.toPlainText().strip()
            p = _load_prefs(); p["dual_ocr_system_override"]=self._ocr_prompt_override; _save_prefs(p)
            QMessageBox.information(dlg,"OCR","Сохранено"); dlg.close()
        btn.clicked.connect(_save); dlg.exec()

    def _preview_ocr(self):
        from llm_adapter_dual import _OCR_SYSTEM_DEFAULT
        base = getattr(self, "_ocr_prompt_override", "") or _OCR_SYSTEM_DEFAULT
        QMessageBox.information(self,"OCR system",base)

    def _edit_tr_prompt(self):
        txt = getattr(self, "_tr_prompt_override", "")
        dlg = QDialog(self); dlg.setWindowTitle("System (Переводчик) — редактирование")
        lay = QVBoxLayout(dlg); te=QPlainTextEdit(txt); lay.addWidget(te)
        btn=QPushButton("Сохранить"); lay.addWidget(btn)
        def _save():
            self._tr_prompt_override = te.toPlainText().strip()
            p = _load_prefs(); p["dual_tr_system_override"]=self._tr_prompt_override; _save_prefs(p)
            try: reset_tr_system_cache()  # чтобы предпросмотр видел новые тексты
            except Exception: pass
            QMessageBox.information(dlg,"TR","Сохранено"); dlg.close()
        btn.clicked.connect(_save); dlg.exec()

    def _preview_tr(self):
        # соберём system так же, как в адаптере (с LORE/PHRASEBOOK)
        try:
            from llm_adapter_dual import _ensure_tr_system
            lp = (self.edLore.text() or "").strip()
            if lp and not os.path.isabs(lp): lp = str((BASE_DIR / lp).resolve())
            pb = (self.edPB.text() or "").strip()
            if pb and not os.path.isabs(pb): pb = str((BASE_DIR / pb).resolve())
            cfg = LLMConfigDual(
                server="http://127.0.0.1:8081",
                model=self.cbModelTR.currentText().strip(),
                system_override=(getattr(self,"_tr_prompt_override","") or None),
                lore_path=(lp or None),
                phrasebook_path=(pb or None),
            )
            reset_tr_system_cache()
            text = _ensure_tr_system(cfg)
        except Exception as e:
            text = f"(error: {e})"
        dlg = QDialog(self); dlg.setWindowTitle("System (Переводчик) — предпросмотр")
        lay = QVBoxLayout(dlg); te=QPlainTextEdit(text); te.setReadOnly(True); lay.addWidget(te)
        btn=QPushButton("Закрыть"); lay.addWidget(btn); btn.clicked.connect(dlg.close)
        dlg.exec()
    
    # ---------- значок возле часов ----------
    def _init_tray(self):
        """Значок программы в трее: пока идёт перевод, окна настроек на экране нет, и без
        значка вернуться можно было только клавишей Pause (на многих ноутбуках её нет),
        а закрыть программу — только диспетчером задач."""
        self.tray = None
        if not QSystemTrayIcon.isSystemTrayAvailable():
            print("[UI] системный трей недоступен — значка программы не будет")
            return
        icon = QIcon(str(BASE_DIR / "icons" / "app.ico"))
        self.setWindowIcon(icon)
        self.tray = QSystemTrayIcon(icon, self)
        self.tray.setToolTip(f"GameTranslator {APP_VERSION}")
        menu = QMenu()
        menu.addAction("Настройки (остановить перевод)", self._tray_to_settings)
        menu.addSeparator()
        menu.addAction("Выход", self._quit_app)
        self._tray_menu = menu      # держим ссылку, иначе меню удалится
        self.tray.setContextMenu(menu)
        self.tray.activated.connect(self._on_tray_click)
        self.tray.show()

    def _on_tray_click(self, reason):
        if reason in (QSystemTrayIcon.Trigger, QSystemTrayIcon.DoubleClick):
            self._tray_to_settings()

    def _tray_to_settings(self):
        """То же, что клавиша возврата в настройки: остановить перевод и показать окно."""
        fs = getattr(self, "fs_overlay", None)
        if fs is not None and fs.isVisible():
            fs.quit_app()
        elif not self.isVisible():
            self.overlay.quit_to_config()
        else:
            self.showNormal()
            self.raise_()
            self.activateWindow()

    def _quit_app(self):
        self._shutdown()
        QApplication.quit()

    def _shutdown(self):
        """Останавливает захват и серверы моделей. Вызывается и крестиком окна, и «Выходом» из трея."""
        try:
            _save_prefs(self._collect_prefs())
        except Exception as ex:
            print("[UI] save on close error:", ex)

        # аккуратно останавливаем захват и сервера при выходе из программы
        try:
            if getattr(self, "overlay", None) is not None:
                self.overlay.stop_worker()
        except Exception as ex:
            print("[UI] overlay.stop_worker on close error:", ex)

        try:
            if getattr(self, "fs_overlay", None) is not None:
                self.fs_overlay.stop_worker()
                self.fs_overlay.close()
        except Exception as ex:
            print("[UI] fs_overlay close error:", ex)

        try:
            stop_all_llama_servers()
        except Exception as ex:
            print("[UI] stop_all_llama_servers on close error:", ex)

        self._stop_server_watch()
        if getattr(self, "tray", None) is not None:
            self.tray.hide()

    # ---------- запуск серверов из окна настроек ----------
    def _abort_start(self):
        """Запуск не удался: гасим то, что успело подняться, и остаёмся в настройках."""
        self._fs_parallel = 0
        stop_all_llama_servers()

    def _server_ready(self, cmd, url, field: str, mmproj=None, second: bool = False) -> bool:
        """Поднимает сервер модели и отвечает, можно ли запускать перевод. При любой неудаче
        человек получает окно с объяснением и остаётся в настройках. Раньше окно настроек
        пряталось в любом случае, и без модели программа выглядела закрывшейся: на экране
        ничего, захват грузит процессор, перевода нет.
        field — подпись поля модели в окне; mmproj — выбранные «глаза» (None = модели они не нужны)."""
        if _model_arg(cmd) and mmproj is not None and not mmproj and not _ping_llama(url):
            QMessageBox.warning(
                self, "Не выбраны «глаза» модели",
                f"Для модели в поле «{field}» не выбран файл mmproj («глаза»), без него она не "
                "видит картинку и не сможет прочитать текст с экрана.\n\n"
                "Откройте вкладку «Скачать модели» и нажмите «Скачать глаза» в строке этой модели.")
            self._abort_start()
            self._switch_page(2)
            return False

        status = (_ensure_llama_server2 if second else _ensure_llama_server)(cmd, url)
        if status == "ok":
            return True
        self._abort_start()
        if status == "no_model":
            no_files = self.cbModel.count() == 0
            QMessageBox.warning(
                self, "Модель не выбрана",
                f"Не выбрана модель в поле «{field}», поэтому переводить нечем.\n\n"
                + ("В папке программы пока нет ни одной модели. Скачайте её на вкладке "
                   "«Скачать модели» — она откроется после этого окна."
                   if no_files else
                   "Выберите модель в блоке «Модели» и нажмите «Начать перевод» ещё раз.")
                + f"\n\nЕсли модель работает на другом компьютере: сервер по адресу {url} "
                  "не отвечает — проверьте, что он запущен и адрес указан верно.")
            if no_files:
                self._switch_page(2)
        return False

    def _announce_start(self, fullscreen: bool):
        """Подсказка после запуска: программа работает, вот как вернуться."""
        key = "Pause" if fullscreen else (HOTKEYS.get("quit_to_config") or "Pause")
        text = (f"Перевод запущен.  Вернуться в настройки — клавиша {key}\n"
                "или значок программы возле часов.")
        tr = None if fullscreen else getattr(self.overlay, "transcript", None)
        if tr is not None:
            text += f"\nРеплики записываются в logs\\{tr.path.name}"
            if getattr(self.overlay, "transcript_only", False):
                text += "\nПеревод выключен: только запись"
        if not fullscreen:
            edit = HOTKEYS.get("toggle_edit") or "Alt+="
            text += f"\nПередвинуть область перевода — {edit}."
            self.overlay.hint_text = ""          # обычная подпись, а не от шаблона
            self.overlay.hint_until = time.time() + START_HINT_SEC
            self.overlay.update()
            QTimer.singleShot(int(START_HINT_SEC * 1000) + 100, self.overlay.update)
        self._start_hint = StartHint(text)
        self._start_hint.show()

    def _start(self):
        self._fs_parallel = 0     # слоты «как для полноэкранного» действуют только на его запуск
        # применяем настройки
        global MAX_OCR_FPS, RENDER_MODE, HANDLE, SERVER_EXE, DRAW_OVER_ORIGINAL, PANEL_BG_MODE, PANEL_BG_ALPHA
        
        sel = self.cbWindow.currentText(); hwnd = getattr(self, "_hwnd_map", {}).get(sel)

        llm_cfg.max_tokens = int(self.spMaxTok.value())
        llm_cfg.timeout_s  = float(self.spTO.value())
        llm_cfg.temp       = self._adv(self.spTemp, BASE_TEMP)
        llm_cfg.top_p      = GEN_TOP_P
        llm_cfg.top_k          = GEN_TOP_K
        llm_cfg.repeat_penalty = GEN_REPEAT_PENALTY
        llm_cfg.seed           = GEN_SEED
        llm_cfg.slot_id        = 0
        llm_cfg.use_prompt_cache = True
        llm_cfg.n_ctx          = int(self.spCtx.value())
        llm_cfg.source_lang    = self.cbSourceLang.currentData()
        self.overlay.source_lang = self.cbSourceLang.currentData()
        llm_cfg.mode = "wiki" if self.cbTextType.currentIndex() == 1 else "game"
        print(f"[START] Source Language: {self.overlay.source_lang}")
        mode_idx = self.cbMode.currentIndex()

        MAX_OCR_FPS    = float(self.spFps.value())
        RENDER_MODE    = "instant"
        HANDLE         = int(self.spHandle.value())
        DRAW_OVER_ORIGINAL = bool(self.cbOverlayBoxes.isChecked())
        
        global HIDE_CONSOLE
        HIDE_CONSOLE = self.cbHideConsole.isChecked()
        _toggle_console(HIDE_CONSOLE)

        self._apply_bg_settings()
        try:
            for r in getattr(self.overlay, "regions", []):
                if getattr(r, "panel", None):
                    r.panel.apply_acrylic()
        except Exception as e:
            print("[UI] reapply acrylic on start error:", e)
        self._apply_box_bg_settings()
        
        self.overlay.border_w = int(self.spBorder.value())
        self.overlay.split_border_w = int(self.spBorder.value())
        self.overlay.en_canon_hits = EN_CANON_HITS
        self.overlay.smart_name_removal = bool(self.cbSmartNameRemoval.isChecked())
        self.overlay.stream_tr = bool(self.cbStreamTR.isChecked())
        self.overlay.guess_gender = bool(self.cbGuessGender.isChecked())
        # Новый файл стенограммы на каждый запуск перевода
        self.overlay.transcript = (
            TranscriptWriter(BASE_DIR / "logs" / f"transcript_{datetime.now():%Y-%m-%d_%H-%M-%S}.txt")
            if self.cbTranscript.isChecked() else None)
        self.overlay.transcript_only = self.cbTranscript.isChecked() and self.cbTranscriptOnly.isChecked()
        self.overlay.draw_over_original = bool(self.cbOverlayBoxes.isChecked())

        # применим лор
        lore_path = (self.edLore.text() or "").strip()
        if lore_path and not os.path.isabs(lore_path):
            lore_path = str((BASE_DIR / lore_path).resolve())
        llm_cfg.lore_path = lore_path
        
        pb_path = (self.edPB.text() or "").strip()
        if pb_path and not os.path.isabs(pb_path):
            pb_path = str((BASE_DIR / pb_path).resolve())
        llm_cfg.phrasebook_path = pb_path
        
        reset_lore_cache()
        
        host = (self.edHost.text() or "127.0.0.1").strip()
        port = int(self.spPort.value())
        llm_cfg.server = f"http://{host}:{port}"

        # команда сервера
        if SERVER_EXE is None:
            SERVER_EXE = _pick_server_exe()
        if SERVER_EXE is None or not SERVER_EXE.exists():
            QMessageBox.critical(self, "llama-server", "Не найден llama-server.exe в models\\lmm\\llama.cpp или models\\llm\\llama.cpp")
            print("[LLM] server exe not found in expected locations")
            return

        sel_cache = self.cbCacheType.currentData() or "q8_0"
        sel_dev = self.cbDevice.currentData() or ""
        
        use_fa = getattr(self, "cbFlashAttn", None) and self.cbFlashAttn.isChecked()
        global USE_DRAFT
        USE_DRAFT = self.cbDraft.isChecked()
        
        model_path  = self.cbModel.currentText().strip()
        mmproj_path = self.cbMmproj.currentText().strip()
        cmd = rebuild_server_cmd(
            SERVER_EXE, model_path, mmproj_path,
            host=host, port=port,
            ctx=int(self.spCtx.value()),
            batch=self._adv(self.spBatch, BASE_BATCH),
            ubatch=self._adv(self.spUBatch, BASE_UBATCH),
            parallel=1,
            ngl=int(self.spNGL.value()),
            use_fa=use_fa,
            cache_type=sel_cache, device=sel_dev
        )
        print("[LLM] server exe:", SERVER_EXE)

        _stop_llama_server()
        _stop_llama_server2()

        self.overlay.work_mode_idx = mode_idx
        
        if mode_idx == 0:
        
            host = (self.edHost.text() or "127.0.0.1").strip()
            port = int(self.spPort.value())
            model_path  = self.cbModel.currentText().strip()
            mmproj_path = self.cbMmproj.currentText().strip()

            cmd = rebuild_server_cmd(
                SERVER_EXE, model_path, mmproj_path,
                host=host, port=port,
                ctx=int(self.spCtx.value()),
                batch=self._adv(self.spBatch, BASE_BATCH),
                ubatch=self._adv(self.spUBatch, BASE_UBATCH),
                parallel=1,
                ngl=int(self.spNGL.value()),
                use_fa=use_fa,
                cache_type=sel_cache, device=sel_dev
            )

            print("[LLM] model:", model_path)
            print("[LLM] mmproj:", mmproj_path)

            llm_cfg.server = f"http://{host}:{port}"
            if not self._server_ready(cmd, llm_cfg.server, "SOLO .gguf", mmproj=mmproj_path):
                return

            # прогрев single
            try:
                if llm_cfg.enabled and llm_cfg.use_prompt_cache:
                    _run_waiting(lambda: preload_prompt_cache(llm_cfg), "Прогреваю модель…")
            except Exception as e:
                print("[LLM] warmup error:", e)
            
            self.overlay.dual_mode = False
                
        elif mode_idx == 1:
            
            host1 = (self.edHost1.text() or "127.0.0.1").strip()
            port1 = int(self.spPort1.value())
            host2 = (self.edHost2.text() or "127.0.0.1").strip()
            port2 = int(self.spPort2.value())

            ocr_model   = self.cbModelOCR.currentText().strip()
            ocr_mmproj  = self.cbMmprojOCR.currentText().strip()
            tr_model    = self.cbModelTR.currentText().strip()
            single = self._single_model()
            if single:
                host2, port2, tr_model = host1, port1, ocr_model

            cmd1 = rebuild_server_cmd(
                SERVER_EXE, ocr_model, ocr_mmproj,
                host=host1, port=port1,
                ctx=int(self.spCtx1.value()),
                batch=self._adv(self.spBatch1, BASE_BATCH),
                ubatch=self._adv(self.spUB1, BASE_UBATCH),
                parallel=self._ocr_parallel(),
                ngl=int(self.spNGL1.value()),
                use_fa=use_fa,
                cache_type=sel_cache, device=sel_dev
            )
            cmd2 = rebuild_server_cmd(
                SERVER_EXE, tr_model, "",          # <- переводчик БЕЗ mmproj
                host=host2, port=port2,
                ctx=int(self.spCtx2.value()),
                batch=self._adv(self.spBatch2, BASE_BATCH),
                ubatch=self._adv(self.spUB2, BASE_UBATCH),
                parallel=1,
                ngl=int(self.spNGL2.value()),
                use_fa=use_fa,
                cache_type=sel_cache, device=sel_dev
            )

            print("[LLM] spawn OCR:", cmd1)
            print("[LLM] spawn TR :", cmd2)

            if not self._server_ready(cmd1, f"http://{host1}:{port1}", "DUAL OCR .gguf", mmproj=ocr_mmproj):
                return
            if not single and not self._server_ready(cmd2, f"http://{host2}:{port2}", "DUAL TR .gguf", second=True):
                return
            
            self.overlay.ocr_cfg_dual = LLMConfigDual(
                server=f"http://{host1}:{port1}",
                model=ocr_model,
                timeout_s=float(self.spTO1.value()),
                max_tokens=int(self.spMaxTok1.value()),
                slot_id=0, seed=GEN_SEED,
                system_override=(getattr(self,"_ocr_prompt_override","") or None),
                source_lang=self.overlay.source_lang,
                mode=llm_cfg.mode,
            )
            self.overlay.tr_cfg_dual = LLMConfigDual(
                server=f"http://{host2}:{port2}",
                model=tr_model,
                timeout_s=float(self.spTO2.value()),
                max_tokens=int(self.spMaxTok1.value()) * TR_MAX_TOKENS_FACTOR,
                slot_id=0, seed=GEN_SEED,
                temp=self._adv(self.spTemp2, BASE_TEMP), top_p=GEN_TOP_P,
                top_k=GEN_TOP_K, repeat_penalty=GEN_REPEAT_PENALTY,
                system_override=(getattr(self,"_tr_prompt_override","") or None),
                lore_path=llm_cfg.lore_path,
                phrasebook_path=llm_cfg.phrasebook_path,
                source_lang=self.overlay.source_lang,
                use_prompt_cache=True,
                n_ctx=self._tr_ctx(),
                mode=llm_cfg.mode,
            )
            
            # Preload LORE for splitter
            try:
                from llm_adapter_dual import _ensure_tr_system
                _ensure_tr_system(self.overlay.tr_cfg_dual)
            except Exception as e:
                print("[UI] Failed to preload LORE for splitter:", e)
            # ============================
            
            self.overlay.dual_mode = True
            
            
        elif mode_idx == 2:
            # -------- ONLINE MODE (Local OCR + Google) --------
            # Запускаем ТОЛЬКО сервер №1 (OCR), второй сервер не нужен
            host1 = (self.edHost1.text() or "127.0.0.1").strip()
            port1 = int(self.spPort1.value())
            ocr_model   = self.cbModelOCR.currentText().strip()
            ocr_mmproj  = self.cbMmprojOCR.currentText().strip()
            
            cmd1 = rebuild_server_cmd(
                SERVER_EXE, ocr_model, ocr_mmproj,
                host=host1, port=port1,
                ctx=int(self.spCtx1.value()),
                batch=self._adv(self.spBatch1, BASE_BATCH),
                ubatch=self._adv(self.spUB1, BASE_UBATCH),
                parallel=self._ocr_parallel(),
                ngl=int(self.spNGL1.value()),
                cache_type=sel_cache, device=sel_dev
            )
            print("[LLM] spawn OCR (Online mode):", cmd1)
            if not self._server_ready(cmd1, f"http://{host1}:{port1}", "DUAL OCR .gguf", mmproj=ocr_mmproj):
                return
            
            # Настраиваем OCR конфиг (используем тот же класс из dual)
            self.overlay.ocr_cfg_dual = LLMConfigDual(
                server=f"http://{host1}:{port1}",
                model=ocr_model,
                timeout_s=float(self.spTO1.value()),
                max_tokens=int(self.spMaxTok1.value()),
                slot_id=0, seed=GEN_SEED,
                system_override=(getattr(self,"_ocr_prompt_override","") or None),
                mode=llm_cfg.mode,
            )
            # Конфиг TR ставим None, чтобы воркер понимал, что локального перевода нет
            self.overlay.tr_cfg_dual = None 
            self.overlay.dual_mode = True # Технически это dual (разные этапы), но флаг work_mode_idx главнее
            
            # Preload LORE for splitter (Online mode)
            try:
                from llm_adapter_dual import _ensure_tr_system
                dummy_cfg = LLMConfigDual(
                    lore_path=llm_cfg.lore_path,
                    phrasebook_path=llm_cfg.phrasebook_path
                )
                _ensure_tr_system(dummy_cfg)
            except Exception as e:
                print("[UI] Failed to preload LORE for Online splitter:", e)

            # Прогрев только OCR
            try: _run_waiting(lambda: preload_prompt_cache_ocr(self.overlay.ocr_cfg_dual), "Прогреваю модель…")
            except Exception as e: print("[ONLINE] OCR warmup error:", e)
            
        
        # шрифт панели
        self.overlay.font_family = self.fontFamily.currentFont().family()
        self.overlay.font_size   = int(self.fontSize.value())
        self.overlay.font_bold   = bool(self.fontBold.isChecked())
        if hwnd: self.overlay.bound_hwnd = hwnd
        # фон панелек областей-документов — как в полноэкранном режиме (_start_fullscreen)
        self.overlay.doc_visual = {
            "bg_mode": self.cbBgMode.currentData(),
            "bg_alpha": int(round(max(1, min(10, self.spBgAlpha.value())) / 10.0 * 255)),
            "box_bg_mode": self.cbBoxBgMode.currentData(),
            "box_bg_alpha": int(round(max(1, min(10, self.spBoxBgAlpha.value())) / 10.0 * 255)),
        }

        # запускаем воркер и скрываем режим правки
        self.overlay.start_worker()
        self.overlay.edit_mode = False
        self.overlay.paused = False   # <-- обязательно сбрасываем паузу
        self.overlay.update()
        try:
            _save_prefs(self._collect_prefs())
        except Exception as e:
            print("[UI] save on start error:", e)
        self.overlay.register_hotkeys()     # сочетания могли поменять в настройках
        self.hide()
        self._announce_start(fullscreen=False)
        self._start_server_watch()
            
    def closeEvent(self, e):
        self._shutdown()
        super().closeEvent(e)


    def _start_fullscreen(self):
        """Запуск полноэкранного режима (плагин)."""
        
        # Синхронизируем настройки из вкладки Fullscreen в основную, чтобы они правильно сохранились и использовались
        self.cbMode.setCurrentIndex(self.cbModeFS.currentIndex())
        idx_lang = self.cbSourceLang.findData(self.cbSourceLangFS.currentData())
        if idx_lang >= 0: self.cbSourceLang.setCurrentIndex(idx_lang)
        self.cbTextType.setCurrentIndex(self.cbTextTypeFS.currentIndex())

        def _sync_cb(main_cb, fs_cb):
            i = main_cb.findText(fs_cb.currentText())
            if i >= 0: main_cb.setCurrentIndex(i)

        _sync_cb(self.cbWindow, self.cbWindowFS)
        _sync_cb(self.cbModel, self.cbModelFS)
        _sync_cb(self.cbMmproj, self.cbMmprojFS)
        _sync_cb(self.cbModelOCR, self.cbModelOCR_FS)
        _sync_cb(self.cbMmprojOCR, self.cbMmprojOCR_FS)
        _sync_cb(self.cbModelTR, self.cbModelTR_FS)

        # 1. Применяем настройки (аналогично _start)
        global MAX_OCR_FPS, RENDER_MODE, HANDLE, SERVER_EXE, DRAW_OVER_ORIGINAL, PANEL_BG_MODE, PANEL_BG_ALPHA
        
        sel = self.cbWindow.currentText(); hwnd = getattr(self, "_hwnd_map", {}).get(sel)

        llm_cfg.max_tokens = int(self.spMaxTok.value())
        llm_cfg.timeout_s  = float(self.spTO.value())
        llm_cfg.temp       = self._adv(self.spTemp, BASE_TEMP)
        llm_cfg.top_p      = GEN_TOP_P
        llm_cfg.top_k          = GEN_TOP_K
        llm_cfg.repeat_penalty = GEN_REPEAT_PENALTY
        llm_cfg.seed           = GEN_SEED
        llm_cfg.slot_id        = 0
        llm_cfg.use_prompt_cache = True
        llm_cfg.n_ctx          = int(self.spCtx.value())
        llm_cfg.source_lang    = self.cbSourceLang.currentData()
        llm_cfg.mode = "wiki" if self.cbTextType.currentIndex() == 1 else "game"
        # Отключаем разделение имен, если галочка снята (для UI это критично)
        llm_cfg.disable_name_split = not self.cbSmartNameRemoval.isChecked()
        
        mode_idx = self.cbMode.currentIndex()
        
        # Глобальные настройки (хотя fullscreen может их не использовать напрямую, но серверы используют)
        global HIDE_CONSOLE
        HIDE_CONSOLE = self.cbHideConsole.isChecked()
        _toggle_console(HIDE_CONSOLE)

        # Лор
        lore_path = (self.edLore.text() or "").strip()
        if lore_path and not os.path.isabs(lore_path):
            lore_path = str((BASE_DIR / lore_path).resolve())
        llm_cfg.lore_path = lore_path
        
        pb_path = (self.edPB.text() or "").strip()
        if pb_path and not os.path.isabs(pb_path):
            pb_path = str((BASE_DIR / pb_path).resolve())
        llm_cfg.phrasebook_path = pb_path
        
        reset_lore_cache()
        
        host = (self.edHost.text() or "127.0.0.1").strip()
        port = int(self.spPort.value())
        llm_cfg.server = f"http://{host}:{port}"

        # 2. Запуск серверов (копируем логику _start)
        # В DUAL/ONLINE сервер распознавания поднимаем с четырьмя слотами: блоки экрана
        # переводятся отдельными короткими запросами, и они идут параллельно.
        self._fs_parallel = FS_PARALLEL if mode_idx in (1, 2) else 0
        if SERVER_EXE is None:
            QMessageBox.critical(self, "Error", "llama-server.exe not found")
            return

        sel_cache = self.cbCacheType.currentData() or "q8_0"
        sel_dev = self.cbDevice.currentData() or ""
        use_fa = getattr(self, "cbFlashAttn", None) and self.cbFlashAttn.isChecked()
        global USE_DRAFT
        USE_DRAFT = self.cbDraft.isChecked()
        
        _stop_llama_server()
        _stop_llama_server2()

        # Инициализация оверлея
        if self.fs_overlay is None:
            self.fs_overlay = fullscreen_overlay.FullscreenOverlay(on_quit=self._back_from_overlay)

        # Передача настроек в оверлей
        self.fs_overlay.llm_cfg = llm_cfg
        self.fs_overlay.source_lang = self.cbSourceLang.currentData()
        self.fs_overlay.work_mode_idx = mode_idx
        self.fs_overlay.capture_fps = float(self.spFps.value()) # Передаем FPS
        # тот же EasyOCR, что в обычном режиме: на видеокарте, без второй копии в памяти
        self.fs_overlay.ocr_reader_factory = get_easyocr_reader
        # столько запросов сервер держит одновременно: два слота у одной модели в DUAL, иначе один
        self.fs_overlay.parallel = FS_PARALLEL if mode_idx in (1, 2) else 1
        if hwnd: self.fs_overlay.bound_hwnd = hwnd

        # Визуал
        self.fs_overlay.font_family = self.fontFamily.currentFont().family()
        self.fs_overlay.font_size = int(self.fontSize.value())
        self.fs_overlay.font_bold = bool(self.fontBold.isChecked())
        self.fs_overlay.bg_mode = self.cbBgMode.currentData()
        # Конвертация 1..10 -> 0..255
        alpha_val = int(round(max(1, min(10, self.spBgAlpha.value())) / 10.0 * 255))
        self.fs_overlay.bg_alpha = alpha_val
        
        self.fs_overlay.box_bg_mode = self.cbBoxBgMode.currentData()
        alpha_box = int(round(max(1, min(10, self.spBoxBgAlpha.value())) / 10.0 * 255))
        self.fs_overlay.box_bg_alpha = alpha_box

        # Запуск серверов в зависимости от режима
        if mode_idx == 0: # SOLO
            model_path  = self.cbModel.currentText().strip()
            mmproj_path = self.cbMmproj.currentText().strip()
            cmd = rebuild_server_cmd(SERVER_EXE, model_path, mmproj_path, host=host, port=port,
                ctx=int(self.spCtx.value()), batch=self._adv(self.spBatch, BASE_BATCH), ubatch=self._adv(self.spUBatch, BASE_UBATCH),
                parallel=1, ngl=int(self.spNGL.value()), use_fa=use_fa, cache_type=sel_cache, device=sel_dev)
            if not self._server_ready(cmd, llm_cfg.server, "SOLO .gguf", mmproj=mmproj_path):
                return
            try: _run_waiting(lambda: preload_prompt_cache(llm_cfg), "Прогреваю модель…")
            except Exception as e: print("[LLM] warmup error:", e)
            
        elif mode_idx == 1: # DUAL
            host1, port1 = (self.edHost1.text() or "127.0.0.1").strip(), int(self.spPort1.value())
            host2, port2 = (self.edHost2.text() or "127.0.0.1").strip(), int(self.spPort2.value())
            ocr_model, ocr_mmproj = self.cbModelOCR.currentText().strip(), self.cbMmprojOCR.currentText().strip()
            tr_model = self.cbModelTR.currentText().strip()
            single = self._single_model()
            if single:
                host2, port2, tr_model = host1, port1, ocr_model

            cmd1 = rebuild_server_cmd(SERVER_EXE, ocr_model, ocr_mmproj, host=host1, port=port1,
                ctx=int(self.spCtx1.value()), batch=self._adv(self.spBatch1, BASE_BATCH), ubatch=self._adv(self.spUB1, BASE_UBATCH),
                parallel=self._ocr_parallel(), ngl=int(self.spNGL1.value()), use_fa=use_fa, cache_type=sel_cache, device=sel_dev)
            cmd2 = rebuild_server_cmd(SERVER_EXE, tr_model, "", host=host2, port=port2,
                ctx=int(self.spCtx2.value()), batch=self._adv(self.spBatch2, BASE_BATCH), ubatch=self._adv(self.spUB2, BASE_UBATCH),
                parallel=1, ngl=int(self.spNGL2.value()), use_fa=use_fa, cache_type=sel_cache, device=sel_dev)
            
            if not self._server_ready(cmd1, f"http://{host1}:{port1}", "DUAL OCR .gguf", mmproj=ocr_mmproj):
                return
            if not single and not self._server_ready(cmd2, f"http://{host2}:{port2}", "DUAL TR .gguf", second=True):
                return

            self.fs_overlay.ocr_cfg_dual = LLMConfigDual(server=f"http://{host1}:{port1}", model=ocr_model,
                timeout_s=float(self.spTO1.value()), max_tokens=int(self.spMaxTok1.value()), slot_id=0,
                system_override=(getattr(self,"_ocr_prompt_override","") or None), source_lang=self.fs_overlay.source_lang, mode=llm_cfg.mode,
                disable_name_split=llm_cfg.disable_name_split)
            self.fs_overlay.tr_cfg_dual = LLMConfigDual(server=f"http://{host2}:{port2}", model=tr_model,
                timeout_s=float(self.spTO2.value()), max_tokens=int(self.spMaxTok1.value()) * TR_MAX_TOKENS_FACTOR, slot_id=0,
                temp=self._adv(self.spTemp2, BASE_TEMP), top_p=GEN_TOP_P, system_override=(getattr(self,"_tr_prompt_override","") or None),
                lore_path=llm_cfg.lore_path, phrasebook_path=llm_cfg.phrasebook_path, source_lang=self.fs_overlay.source_lang, mode=llm_cfg.mode,
                n_ctx=self._tr_ctx(),
                disable_name_split=llm_cfg.disable_name_split)

        elif mode_idx == 2: # ONLINE
            host1, port1 = (self.edHost1.text() or "127.0.0.1").strip(), int(self.spPort1.value())
            ocr_model, ocr_mmproj = self.cbModelOCR.currentText().strip(), self.cbMmprojOCR.currentText().strip()
            
            cmd1 = rebuild_server_cmd(SERVER_EXE, ocr_model, ocr_mmproj, host=host1, port=port1,
                ctx=int(self.spCtx1.value()), batch=self._adv(self.spBatch1, BASE_BATCH), ubatch=self._adv(self.spUB1, BASE_UBATCH),
                parallel=self._ocr_parallel(), ngl=int(self.spNGL1.value()), cache_type=sel_cache, device=sel_dev)
            if not self._server_ready(cmd1, f"http://{host1}:{port1}", "DUAL OCR .gguf", mmproj=ocr_mmproj):
                return

            self.fs_overlay.ocr_cfg_dual = LLMConfigDual(server=f"http://{host1}:{port1}", model=ocr_model,
                timeout_s=float(self.spTO1.value()), max_tokens=int(self.spMaxTok1.value()), slot_id=0,
                system_override=(getattr(self,"_ocr_prompt_override","") or None), mode=llm_cfg.mode,
                disable_name_split=llm_cfg.disable_name_split)
            self.fs_overlay.tr_cfg_dual = None

        # 1. Сначала скрываем обычный оверлей, чтобы он ОСВОБОДИЛ хоткеи (Pause)
        if self.overlay:
            self.overlay.close()

        # 2. Теперь запускаем полноэкранный режим (он успешно займет хоткеи)
        self._fs_parallel = 0
        self.fs_overlay.show()
        self.fs_overlay.start_worker()
        
        self.hide()
        try: _save_prefs(self._collect_prefs())
        except Exception as e: print("[UI] save on start error:", e)
        self._announce_start(fullscreen=True)
        self._start_server_watch()

# ========================= main ==========================

def main():
    # --- Скрываем консоль максимально рано, если это сохранено в настройках ---
    try:
        p = _load_prefs()
        if p.get("hide_console", False):
            globals()["HIDE_CONSOLE"] = True
            _toggle_console(True)
    except Exception:
        pass
    # --------------------------------------------------------------------------

    _setup_logging()
    print(f"[START] GameTranslator {APP_VERSION}")

    # Статус EasyOCR печатаем ЗДЕСЬ, а не в месте импорта: импорт идёт на
    # уровне модуля, до настройки логирования, и при --noconsole его вывод
    # не попадает никуда. Из-за этого причина сбоя была не видна вовсе.
    if _EASYOCR_AVAILABLE:
        print('[OCR-BOXES] easyocr готов, версия', getattr(easyocr, '__version__', '?'))
    else:
        print('[OCR-BOXES] easyocr НЕ импортировался:',
              _EASYOCR_IMPORT_ERROR or 'причина не сохранена')

    app = QApplication(sys.argv)
    w = ConfigWindow()
    w.show()
    try:
        sys.exit(app.exec())
    finally:
        # если по какой-то причине дошли сюда без closeEvent — всё равно гасим сервера
        try:
            stop_all_llama_servers()
        except Exception as e:
            print("[MAIN] stop_all_llama_servers error:", e)

if __name__=="__main__":
    main()
