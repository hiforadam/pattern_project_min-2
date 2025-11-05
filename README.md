# Pattern Project Min — מדריך שימוש מהיר

מדריך תמציתי להפעלה מקומית: מהתקנה, דרך **אימון (train)** ועד **הרצה (infer)** של פרומפטים מהטרמינל.

> המדריך מתייחס למבנה פרויקט המכיל לפחות את הקבצים: `main.py`, `core.py`, `adapter.py` (או `adapter_v2.py/adapter_v3.py`), תיקיית `data/` לדאטה, ותיקיית `artifacts/` שתיווצר במהלך האימון.

---

## 1) דרישות מוקדמות
- **Python 3.10+** (מומלץ 3.11/3.12).  
- macOS / Linux / Windows.  
- הרשאת כתיבה בתיקיית הפרויקט (לשמירת `artifacts/`).  
- קידוד קבצי טקסט: **UTF-8**.

> אין תלות צד־שלישי מיוחדת: הקוד משתמש בספריית ה־Python הסטנדרטית. אם יש `requirements.txt`, התקן אותו (אחרת ניתן לדלג).

---

## 2) התקנה מהירה (וירטואלי מומלץ)

### macOS / Linux (bash/zsh)
```bash
cd /path/to/pattern_project_min

# יצירת סביבת פייתון וירטואלית
python3 -m venv .venv
source .venv/bin/activate

# אם יש requirements.txt — התקן; אם אין, דלג
[ -f requirements.txt ] && pip install -r requirements.txt || true

# בדיקת גרסה
python --version
```

### Windows (PowerShell)
```powershell
cd C:\path\to\pattern_project_min

python -m venv .venv
.\.venv\Scripts\Activate.ps1

if (Test-Path requirements.txt) { pip install -r requirements.txt }

python --version
```

> אם ב־macOS הפקודה `python` לא קיימת, השתמש ב־`python3` בכל הדוגמאות למטה.

---

## 3) הכנת דאטה לאימון (`data/`)
- בתיקייה `data/` שמים קבצי טקסט (למשל: `train.txt`, `corpus.txt` וכו’).  
- **פורמט פשוט:** כל שורה נחשבת כדוגמת טקסט (בעברית/אנגלית).  
- אין חובה לשדות מיוחדים – המודל ילמד דפוסים מהטקסט הגולמי.

דוגמה מהירה ליצירת דאטה קטן לבדיקה:
```bash
mkdir -p data
cat > data/corpus.txt << 'EOF'
פחד יכול להטות החלטות במצבי אי־ודאות.
למידה אינטואיטיבית מתרחשת כשדפוסים חוזרים מזוהים במהירות.
קצב מייצר תחושת תנועה במוזיקה ומכוון ציפיות מאזין.
איזון בין תיאוריה לפרקטיקה משפר הבנה יישומית במדע.
EOF
```

> יש לך כבר דאטה? דלג על הדוגמה והמשך לשלב האימון.

---

## 4) אימון (Training)
האימון קורא את הקבצים תחת `data/` ובונה זיכרון דפוסים לתיקיית `artifacts/`.

```bash
# אפשר להריץ דרך ה־CLI
python main.py train --data data --out artifacts

# או ישירות מפייתון (לא חובה):
python -c "import core; print(core.train('data','artifacts'))"
```

**פלט צפוי (דוגמה):**
```json
{
  "num_lines": 380,
  "num_tokens": 2025,
  "num_unique_tokens": 235,
  "num_unique_pairs": 331,
  "num_blacklist_pairs": 118,
  "num_bridges": 17
}
```

לאחר האימון תופיע תיקיית `artifacts/` ובה קבצים כגון:
- `pattern_memory.json` — זיכרון זוגות טוקנים/הקשרים שנלמדו.
- `anti_patterns.json` — מסלולים שסומנו כאנטי־דפוס (אם קיימים).

> אם קיימת אפשרות ל־`--config config.json` אצלך, ניתן להעביר קובץ קונפיג מותאם (לא חובה).

---

## 5) הרצה (Inference) — שליחת פרומפטים מהטרמינל
הרצת דוגמה בודדת:
```bash
python main.py infer \
  --prompt "כיצד פחד משפיע על קבלת החלטות בחיים" \
  --goal explanation \
  --artifacts artifacts
```

הרצת כמה פרומפטים ברצף (bash/zsh):
```bash
python main.py infer --prompt "כיצד בינה מלאכותית לומדת מתוך ניסוי וטעייה" --goal explanation --artifacts artifacts && \
python main.py infer --prompt "השווה בין הרמוניה מוזיקלית להרמוניה בין אנשים" --goal comparison --artifacts artifacts && \
python main.py infer --prompt "הגדר מהו דפוס למידה יעיל" --goal definition --artifacts artifacts && \
python main.py infer --prompt "מה היית ממליץ לשפר במערכת חיזוי מבוססת AI" --goal recommendation --artifacts artifacts
```

**ערכי `--goal` נפוצים:**  
`explanation`, `comparison`, `definition`, `recommendation`  
(ייתכנו נוספים בהתאם למימוש שלך, כגון `procedure`, `evaluation`, `example` וכו׳.)

**פלט לדוגמה (JSON):**
```json
{
  "prompt": "כיצד פחד משפיע על קבלת החלטות בחיים",
  "goal": "explanation",
  "route": ["question","cause_effect","example","resolution"],
  "text": "ראשית, ... לבסוף, ..."
}
```

> במהלך הריצה ייתכנו הודעות ניקוי כמו: `🧹 נמחקו X זוגות חוזרים מהזיכרון.` — זה תקין.

---

## 6) איפוס/אתחול הזיכרון (אופציונלי)
כדי להתחיל “דף נקי” (למשל לבדוק השפעת דאטה חדש):
```bash
rm -rf artifacts
mkdir artifacts
```
או מחיקה נקודתית של קבצי הזיכרון:
```bash
rm -f artifacts/pattern_memory.json artifacts/anti_patterns.json
```

---

## 7) מבנה תיקיות מומלץ
```
pattern_project_min/
├─ data/                    # קובצי טקסט לאימון (שורה = דוגמה)
├─ artifacts/               # יווצר באימון: זיכרון דפוסים, אנטי-דפוסים
├─ main.py                  # CLI: train/infer
├─ core.py                  # לוגיקת אימון/הרצה
├─ adapter.py               # שכבות ניסוח/ניקוי/חיזוק (תלוי גרסה)
└─ config.json              # (אופציונלי) פרמטרים/ספים
```

---

## 8) פתרון תקלות נפוצות
- **`zsh: command not found: python`** – השתמש ב־`python3` או ודא שה־venv פעיל (`source .venv/bin/activate`).  
- **`TypeError: infer() takes ... but ... were given`** – עדכן את `main.py` כך שיקרא ל־`infer(prompt, goal, artifacts, config=None)` (או בהתאם לחתימה בקובץ `core.py`).  
- **אין פלט/עברית משובשת** – ודא שכל הקבצים בקידוד UTF-8 והמסוף מציג יוניקוד.  
- **אין `artifacts/`** – ודא שהרצת קודם `train` בהצלחה ושיש הרשאת כתיבה בתיקייה.

---

## 9) בדיקת מהירה שהכל עובד
```bash
# אימון קצר (אם אין דאטה מוכן, צור כמה שורות תחת data/)
python main.py train --data data --out artifacts

# פרומפט בודד
python main.py infer --prompt "כיצד רגשות משפיעים על קבלת החלטות כלכליות" --goal explanation --artifacts artifacts
```

אם קיבלת JSON עם `text` הגיוני — אתה מוכן להמשך! 🎉

---

## הערות
- המערכת פועלת על CPU, אין צורך ב־GPU.
- אפשר להריץ את `train`/`infer` כמה פעמים; הזיכרון משתפר/מתעדכן לאורך זמן.
- אם הוספת שכבות חדשות ב־`adapter` או התאמתי ספים ב־`core`, מומלץ לאפס `artifacts/` ולבצע אימון מחדש.
