# -*- coding: utf-8 -*-
"""
adapter.py — יוצר טקסט מבוסס דפוסים עם זיכרון עצמי, מודעות הקשרית ושליטה אנטי-דפוסית
גרסה עם שכבת AntiRepeatProximityNormalizer לחיסול חזרות סמנטיות לפי קרבת טוקנים
"""

import os, json, re, random, math, time
from collections import defaultdict, Counter

MEMORY_FILE = "artifacts/pattern_memory.json"
ANTI_FILE = "artifacts/anti_patterns.json"

# ======================================================
# זיכרון דפוסים לא מודע (Temporal + Anti-pattern aware)
# ======================================================
class PatternInfluenceMemory:
    def __init__(self):
        self.memory = defaultdict(Counter)
        self.strength = defaultdict(float)
        self.last_seen = {}
        self.anti_patterns = set()

        if os.path.exists(MEMORY_FILE):
            try:
                saved = json.load(open(MEMORY_FILE, "r", encoding="utf-8"))
                self.memory = defaultdict(Counter, {k: Counter(v) for k, v in saved.get("memory", {}).items()})
                self.strength = defaultdict(float, saved.get("strength", {}))
                self.last_seen = saved.get("last_seen", {})
            except Exception:
                pass

        if os.path.exists(ANTI_FILE):
            try:
                anti = json.load(open(ANTI_FILE, "r", encoding="utf-8"))
                self.anti_patterns = set(anti.get("routes", []))
            except Exception:
                pass

    def temporal_update(self, route_key: str):
        now = time.time()
        if route_key in self.last_seen:
            delta = now - self.last_seen[route_key]
            if delta < 3:
                self.strength[route_key] *= 0.95
        self.last_seen[route_key] = now

    def penalize_if_repetitive(self, route_key: str, text: str):
        words = text.split()
        rep_ratio = len(words) - len(set(words))
        if rep_ratio > 5:
            self.anti_patterns.add(route_key)
            self.strength[route_key] *= 0.8

    def observe(self, route: list[str], text: str):
        route_key = "→".join(route)
        tokens = [t for t in re.findall(r"[A-Za-zא-ת]+", text) if len(t) > 2]
        for i in range(len(tokens) - 1):
            self.memory[tokens[i]][tokens[i + 1]] += 1
        uniq_ratio = len(set(tokens)) / (len(tokens) + 1)
        self.strength[route_key] += uniq_ratio
        self.temporal_update(route_key)
        self.penalize_if_repetitive(route_key, text)

    def suggest_next(self, word: str, k: int = 2):
        if word not in self.memory:
            return []
        c = self.memory[word]
        total = sum(c.values()) or 1
        items = list(c.items())
        probs = [v / total for _, v in items]
        chosen = random.choices([w for w, _ in items], weights=probs, k=min(k, len(items)))
        return chosen

    def token_similarity(self, a: str, b: str) -> float:
        """מודד קרבה בין שני טוקנים לפי הזיכרון הנלמד"""
        if a not in self.memory or b not in self.memory:
            return 0.0
        overlap = set(self.memory[a].keys()) & set(self.memory[b].keys())
        if not overlap:
            return 0.0
        sim = len(overlap) / math.sqrt(len(self.memory[a]) * len(self.memory[b]))
        return sim

    def save(self):
        os.makedirs("artifacts", exist_ok=True)
        json.dump({
            "memory": {k: dict(v) for k, v in self.memory.items()},
            "strength": dict(self.strength),
            "last_seen": self.last_seen
        }, open(MEMORY_FILE, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
        json.dump({"routes": list(self.anti_patterns)}, open(ANTI_FILE, "w", encoding="utf-8"), ensure_ascii=False, indent=2)


# ======================================================
# שכבת אנטי-חזרתיות מבוססת קרבה סמנטית
# ======================================================
class AntiRepeatProximityNormalizer:
    """מסירה חזרות מילוליות וסמנטיות על בסיס קרבת טוקנים שנלמדה בזיכרון."""
    def __init__(self, memory: PatternInfluenceMemory, threshold: float = 0.65):
        self.memory = memory
        self.threshold = threshold

    def clean(self, text: str) -> str:
        tokens = text.split()
        cleaned = []
        for i, t in enumerate(tokens):
            if not cleaned:
                cleaned.append(t)
                continue
            last = cleaned[-1]
            sim = self.memory.token_similarity(t, last)
            if t == last or sim >= self.threshold:
                # דילוג על חזרה מילולית או סמנטית
                continue
            cleaned.append(t)

        # הסרת צירופים כמו "וגמישות וגמישות", "שבו שבו"
        text = " ".join(cleaned)
        text = re.sub(r'\bו?(\w{2,}) ו?\1\b', r'\1', text)
        text = re.sub(r'\s{2,}', ' ', text).strip()
        return text


# ======================================================
# יוצר טקסט מודע — דינמי ונקי מחזרות
# ======================================================
class PatternLanguageSynthesizer:
    def __init__(self, memory: PatternInfluenceMemory):
        self.memory = memory
        self.cleaner = AntiRepeatProximityNormalizer(memory)
        self.templates = {
            "question": lambda t: f"השאלה העיקרית עוסקת ב־{t}.",
            "definition": lambda t: f"{t} מוגדר לפי עקרונות היסוד שלו.",
            "cause_effect": lambda t: f"{t} נובע מגורמים שונים ויוצר תוצאות מובחנות.",
            "compare_contrast": lambda t: f"בהשוואה בין היבטים שונים של {t} ניתן לזהות דמיון ושוני.",
            "procedure": lambda t: f"כדי להבין את {t}, יש לפעול לפי סדר פעולות מתוכנן.",
            "listing": lambda t: f"נמנה את המרכיבים העיקריים של {t}.",
            "constraint": lambda t: f"קיימות מגבלות המשפיעות על {t} במצבים שונים.",
            "evaluation": lambda t: f"{t} נבחן לפי מידת הבהירות, הדיוק והאיזון שבו.",
            "recommendation": lambda t: f"ההמלצה לשיפור {t} מתמקדת באיזון בין סדר וגמישות.",
            "example": lambda t: f"לדוגמה, {t} מדגים כיצד רעיון מתפתח מתוך תהליך.",
            "implication": lambda t: f"מכך נובעת הבנה עמוקה יותר של {t}.",
            "resolution": lambda t: f"{t} מסכם את התהליך הכולל באופן טבעי."
        }

    def _generate_segment(self, label: str, topic: str):
        if label in self.templates:
            text = self.templates[label](topic)
        else:
            text = f"{topic} מייצג קשר בין רעיונות."
        self.memory.observe([label], text)
        return text

    def _sort_route(self, route: list[str]) -> list[str]:
        route = list(dict.fromkeys(route))
        start = [r for r in route if r == "question"]
        middle = [r for r in route if r not in {"question", "resolution"}]
        end = [r for r in route if r == "resolution"]
        return start + middle + end

    def generate(self, prompt: str, route: list[str], connectors=None):
        route = self._sort_route(route)
        if connectors is None:
            connectors = ["ראשית,", "לאחר מכן,", "בהמשך,", "לבסוף,"]
        topic = prompt.strip(" ?!.")
        parts, ci = [], 0
        for label in route:
            conn = connectors[min(ci, len(connectors) - 1)]
            ci += 1
            segment = self._generate_segment(label, topic)
            if label in {"evaluation", "recommendation", "example"}:
                words = segment.split()
                if len(words) > 3:
                    extra = self.memory.suggest_next(words[-2], 2)
                    if extra:
                        segment += " " + " ".join(extra)
            parts.append(f"{conn} {segment}")
        text = re.sub(r"\s+", " ", " ".join(parts)).strip()
        text = self.cleaner.clean(text)
        return text


# ======================================================
# מתאם המערכת הכולל
# ======================================================
class PatternAdapter:
    def __init__(self):
        self.memory = PatternInfluenceMemory()
        self.generator = PatternLanguageSynthesizer(self.memory)

    def generate(self, prompt: str, route: list[str]) -> str:
        route_key = "→".join(route)
        if route_key in self.memory.anti_patterns:
            alt = route[::-1] if len(route) > 2 else route
            route = alt
        text = self.generator.generate(prompt, route)
        self.memory.observe(route, text)
        self.memory.save()
        return text