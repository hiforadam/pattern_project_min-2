# -*- coding: utf-8 -*-
"""
core.py — מנוע החלטת דפוסים (אימון קונטקסט מבוסס קרבה/PPMI + תכנון נתיב מיושר)
ממוקד בלמידת דפוסים דינמית, השפעת הרמוניה, ומודל קונטקסט ברמת טוקן
"""
from __future__ import annotations
import fastjson as json
import os, math, random, re
from collections import defaultdict, Counter
from typing import List, Dict, Tuple, Any
from adapter import PatternAdapter

RANDOM_SEED = 13
random.seed(RANDOM_SEED)

# מילים בעברית/אנגלית (ללא ניקוד), כולל צירופים קצרים
_HEB_OR_ENG_WORD = re.compile(r"[A-Za-z]+(?:'[A-Za-z]+)?|[א-ת]+")

def _tokenize(s: str) -> List[str]:
    return [t.lower() for t in _HEB_OR_ENG_WORD.findall(s or "")]


# ======================================================
# הגדרות
# ======================================================
class Config:
    def __init__(self, path: str):
        with open(path, "r", encoding="utf-8") as f:
            cfg = json.load(f)
        # מחברים מוצעים (לא חובה לשימוש ב־adapter)
        self.connectors = cfg.get("connectors", ["ראשית,", "לאחר מכן,", "בהמשך,", "לבסוף,"])
        self.default_plan = cfg.get("default_plan", ["זהה", "נתח", "סכם"])
        self.context_patterns = cfg.get("context_patterns", {
            "identify": "question",
            "analyze": "cause_effect",
            "compare": "compare_contrast",
            "plan": "procedure",
            "conclude": "resolution"
        })
        self.label_candidates = cfg.get("label_candidates", {})
        # פרמטרי מודל קונטקסט
        self.context_gamma = float(cfg.get("context_gamma", 0.35))
        self.window = int(cfg.get("context_window", 5))
        self.ppmi_topk = int(cfg.get("context_topk", 48))


# ======================================================
# מודל קונטקסט — שכנות טוקנים ותגיות (PPMI דל-זיכרון)
# ======================================================
class ContextStats:
    """
    לומד שכיחות טוקנים וקו־הופעה עם דעיכת מרחק,
    ואוסף עוגני-טוקנים לכל תגית מהדוגמאות.
    שומר שכנות PPMI עליונות לכל טוקן (top-k) לצמצום ארטיפקטים.
    """
    def __init__(self, window:int=5, topk:int=48):
        self.window = max(2, window)
        self.topk = max(8, topk)
        self.tf = Counter()
        self.df = Counter()
        self.co = defaultdict(lambda: Counter())      # token -> Counter(neighbor->weight)
        self.label_tokens = defaultdict(Counter)      # label -> token counter

    def observe_text(self, text:str, doc_id:str):
        toks = _tokenize(text)
        if not toks:
            return
        self.tf.update(toks)
        for t in set(toks):
            self.df[t] += 1
        L = len(toks)
        for i, t in enumerate(toks):
            lo = max(0, i - self.window)
            hi = min(L, i + self.window + 1)
            for j in range(lo, hi):
                if j == i:
                    continue
                u = toks[j]
                d = abs(j - i)
                w = 1.0 / (1.0 + d)  # דעיכה לפי מרחק
                self.co[t][u] += w

    def observe_label_text(self, label:str, text:str):
        toks = _tokenize(text)
        for t in toks:
            self.label_tokens[label].update([t])

    def _ppmi(self, x, y, total_weight):
        # PMI(x,y) ~ log( p(x,y) / (p(x)p(y)) )
        px = self.tf[x] / total_weight if total_weight else 0.0
        py = self.tf[y] / total_weight if total_weight else 0.0
        pxy = self.co[x][y] / total_weight if total_weight else 0.0
        if px <= 0 or py <= 0 or pxy <= 0:
            return 0.0
        pmi = math.log(pxy / (px * py) + 1e-12, 2)
        return max(0.0, pmi)

    def finalize(self):
        total_weight = sum(self.tf.values()) + 1e-9
        ppmi_top = {}
        for t, neighs in self.co.items():
            scored = [(u, self._ppmi(t, u, total_weight)) for u in neighs]
            scored = [(u, s) for (u, s) in scored if s > 0]
            scored.sort(key=lambda x: x[1], reverse=True)
            if scored:
                ppmi_top[t] = {u: float(s) for u, s in scored[:self.topk]}
        label_top = {}
        for lbl, cnt in self.label_tokens.items():
            top = cnt.most_common(64)
            label_top[lbl] = {t: int(c) for t, c in top}
        return {
            "tf": {k: int(v) for k, v in self.tf.items()},
            "df": {k: int(v) for k, v in self.df.items()},
            "ppmi_top": ppmi_top,
            "label_top": label_top,
        }


class ContextModel:
    def __init__(self, stats:Dict[str,Any]):
        self.tf = stats.get("tf",{})
        self.df = stats.get("df",{})
        self.ppmi_top = stats.get("ppmi_top",{})
        self.label_top = stats.get("label_top",{})

    def label_relevance(self, label:str, prompt_tokens:List[str]) -> float:
        """מדד התאמה בין תגית לטוקני הפרומפט לפי שכנות PPMI הכי טובה לכל טוקן בפרומפט."""
        anchors = self.label_top.get(label, {})
        if not anchors or not prompt_tokens:
            return 0.0
        score = 0.0
        cnt = 0
        for pt in prompt_tokens:
            neigh = self.ppmi_top.get(pt, {})
            if not neigh:
                continue
            # העוגן המתאים ביותר לטוקן הנוכחי
            best = 0.0
            for a in anchors.keys():
                v = neigh.get(a, 0.0)
                if v > best:
                    best = v
            score += best
            cnt += 1
        if cnt == 0:
            return 0.0
        return score / cnt  # ממוצע best-neighbor PPMI


# ======================================================
# מדד הרמוניה
# ======================================================
class HarmonyMetric:
    def __call__(self, route: List[str]) -> float:
        if not route:
            return 0.0
        uniq_ratio = len(set(route)) / len(route)
        tail_bonus = 0.1 if route[-1] in {"resolution", "recommendation"} else 0.0
        overlap_penalty = (len(route) - len(set(route))) * 0.05
        return max(0.0, uniq_ratio + tail_bonus - overlap_penalty)


# ======================================================
# לומד דפוסים
# ======================================================
class PatternLearner:
    """בונה מעברי-משקל בין תגיות, priors לפי מטרה, ועוגני-טוקנים לקונטקסט בזמן אימון."""
    def __init__(self):
        self.trans_counts = defaultdict(float)
        self.goal_starts = defaultdict(lambda: defaultdict(float))
        self.label_prior = defaultdict(float)
        self.labels = set()
        self.harmony_metric = HarmonyMetric()
        self.ctx = ContextStats()

    def observe_route(self, route: List[str], goal: str):
        if not route:
            return
        h = self.harmony_metric(route)
        for lbl in route:
            self.labels.add(lbl)
            self.label_prior[lbl] += 1 * h
        for a, b in zip(route, route[1:]):
            self.trans_counts[(a, b)] += h
        self.goal_starts[goal][route[0]] += h

    def observe_example(self, example:Dict[str,Any]):
        """דוגמת composer להאכלת מודל הקונטקסט (טקסטים + עוגני תגיות)."""
        prompt = example.get("prompt","")
        target = example.get("target_text","")
        route = example.get("route") or []
        self.ctx.observe_text(prompt, f"p:{hash(prompt)}")
        self.ctx.observe_text(target, f"t:{hash(target)}")
        for lbl in route:
            self.ctx.observe_label_text(lbl, target)

    def to_influence_graph(self):
        ig = InfluenceGraph()
        ig.trans_counts = Counter(self.trans_counts)
        ig.label_prior = Counter(self.label_prior)
        ig.goal_prior = defaultdict(Counter, {g: Counter(v) for g, v in self.goal_starts.items()})
        ig.labels = set(self.labels)
        return ig


# ======================================================
# גרף השפעות
# ======================================================
class InfluenceGraph:
    def __init__(self):
        self.trans_counts = Counter()
        self.label_prior = Counter()
        self.goal_prior = defaultdict(Counter)
        self.labels = set()

    def prob(self, a, b, alpha=0.5):
        total = sum(v for (x, _), v in self.trans_counts.items() if x == a)
        distinct = len(self.labels) or 1
        return (self.trans_counts[(a, b)] + alpha) / (total + alpha * distinct)

    def start_prob(self, goal, label, alpha=0.5):
        c = self.goal_prior[goal][label]
        total = sum(self.goal_prior[goal].values()) or 0
        distinct = len(self.labels) or 1
        return (c + alpha) / (total + alpha * distinct)

    def to_dict(self):
        return {
            "trans_counts": {f"{a}->{b}": float(v) for (a, b), v in self.trans_counts.items()},
            "label_prior": dict(self.label_prior),
            "goal_prior": {g: dict(c) for g, c in self.goal_prior.items()},
            "labels": sorted(list(self.labels))
        }

    @staticmethod
    def from_dict(d):
        ig = InfluenceGraph()
        for k, v in d.get("trans_counts", {}).items():
            a, b = k.split("->")
            ig.trans_counts[(a, b)] = float(v)
        ig.label_prior = Counter(d.get("label_prior", {}))
        ig.goal_prior = defaultdict(Counter, {g: Counter(c) for g, c in d.get("goal_prior", {}).items()})
        ig.labels = set(d.get("labels", []))
        return ig


# ======================================================
# מנוע החלטת דפוסים (עם קונטקסט ופתרון כפילויות נתיב)
# ======================================================
class PatternDecisionEngine:
    def __init__(self, cfg:Config, ig:InfluenceGraph, ctx:ContextModel|None):
        self.cfg = cfg
        self.ig = ig
        self.ctx = ctx

    def _candidates(self, goal):
        base = {
            "explanation": ["question", "cause_effect", "example", "resolution"],
            "definition": ["definition", "example", "constraint", "resolution"],
            "procedure": ["question", "procedure", "listing", "resolution"],
            "comparison": ["question", "compare_contrast", "evaluation", "resolution"],
            "recommendation": ["question", "evaluation", "recommendation", "resolution"],
        }
        return base.get(goal, ["question", "cause_effect", "resolution"])

    def _ctx_rel(self, label:str, prompt:str) -> float:
        if not self.ctx:
            return 0.0
        return float(self.ctx.label_relevance(label, _tokenize(prompt)))

    def _postprocess_route(self, route: List[str], cand: List[str]) -> List[str]:
        """מנקה כפילויות מיידיות, מגביל 'resolution' לאחת, וממקם 'question' בהתחלה אם מופיע."""
        if not route:
            return route[:]

        # אין כפילויות רצופות
        cleaned = []
        for lbl in route:
            if not cleaned or lbl != cleaned[-1]:
                cleaned.append(lbl)

        # הגבלת resolution לאחת — מעדיפים לסיים בה
        has_res = any(l == "resolution" for l in cleaned)
        cleaned = [l for l in cleaned if l != "resolution"]
        if has_res:
            cleaned.append("resolution")

        # אם קיימת 'question' — משייכים לפתיחה
        if "question" in cleaned:
            cleaned = ["question"] + [l for l in cleaned if l != "question"]

        # שמירה שמינ' אורך 3 ומקס' 4 — מבלי לחזור על אותן תגיות
        if len(cleaned) < 3:
            for l in cand:
                if l not in cleaned:
                    cleaned.append(l)
                    if len(cleaned) >= 3:
                        break
        if len(cleaned) > 4:
            cleaned = cleaned[:4]

        return cleaned

    def plan_route(self, goal, prompt:str, min_len=3, max_len=4):
        cand = self._candidates(goal)
        L = random.randint(min_len, max_len)

        # בחירת פתיחה עם בלנד קונטקסט
        def start_score(l):
            p = self.ig.start_prob(goal, l)
            r = self._ctx_rel(l, prompt)
            return (1.0 - self.cfg.context_gamma) * p + self.cfg.context_gamma * (1.0 / (1.0 + math.exp(-2*r)))
        start = max(cand, key=start_score)
        route = [start]

        # מעבר תגיות לפי הסתברויות הגרף + רלוונטיות קונטקסטואלית
        for _ in range(L - 1):
            def next_score(l):
                p = self.ig.prob(route[-1], l)
                r = self._ctx_rel(l, prompt)
                # עידוד גיוון (ענישה קלה על חזרה מיידית)
                repeat_pen = 0.85 if route and l == route[-1] else 1.0
                return repeat_pen * ((1.0 - self.cfg.context_gamma) * p + self.cfg.context_gamma * (1.0 / (1.0 + math.exp(-2*r))))
            next_label = max(cand, key=next_score)
            route.append(next_label)

        return self._postprocess_route(route, cand)


# ======================================================
# נורמליזציה קלה (ללא תוספות טקסט קבועות)
# ======================================================
def naturalize_output(text: str) -> str:
    # מסיר מחברים אנגליים נפוצים, ומתאים ניסוח
    text = re.sub(r"\b(First|Then|Next|Finally),?\s*", "", text)
    # ניקוי רווחים
    text = re.sub(r"\s{2,}", " ", text).strip()
    return text


# ======================================================
# IO
# ======================================================
def load_jsonl(path):
    items = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                items.append(json.loads(line))
    return items

def save_json(path, obj):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


# ======================================================
# אימון וחיזוי
# ======================================================
def train(data_dir, out_dir, cfg_path, composer_path=None, corpus_path=None):
    cfg = Config(cfg_path)
    learner = PatternLearner()

    routes, goals = [], []

    # 1) קריאת *.jsonl ולמידת מסלולים/מטרות
    for name in os.listdir(data_dir):
        if not name.endswith(".jsonl"):
            continue
        for ex in load_jsonl(os.path.join(data_dir, name)):
            route = ex.get("route") or []
            goal = (ex.get("goal", "explanation") or "").strip().lower() or "explanation"
            if route:
                learner.observe_route(route, goal)
                routes.append(route)
                goals.append(goal)
            # קונטקסט מהטקסטים הקיימים (ללא הוספת דאטה חדש)
            if "prompt" in ex:
                learner.ctx.observe_text(ex["prompt"], f"jp:{hash(ex['prompt'])}")
            if "target_text" in ex:
                learner.ctx.observe_text(ex["target_text"], f"jt:{hash(ex['target_text'])}")
                for lbl in route:
                    learner.ctx.observe_label_text(lbl, ex["target_text"])

    # 2) composer (אופציונלי)
    if not composer_path:
        composer_path = os.path.join(os.path.dirname(__file__), "data", "composer.jsonl")
    if os.path.isfile(composer_path):
        try:
            with open(composer_path, "r", encoding="utf-8") as f:
                for line in f:
                    if not line.strip():
                        continue
                    ex = json.loads(line)
                    if isinstance(ex, dict):
                        learner.observe_example(ex)
        except Exception:
            pass

    # 3) קורפוס (אופציונלי) לחיזוק צפיפות קו־הופעות
    if not corpus_path:
        corpus_path = os.path.join(os.path.dirname(__file__), "data", "corpus.txt")
    if os.path.isfile(corpus_path):
        try:
            with open(corpus_path, "r", encoding="utf-8") as f:
                for line in f:
                    if line.strip():
                        learner.ctx.observe_text(line.strip(), f"c:{hash(line)}")
        except Exception:
            pass

    # סיום והPersist
    ig = learner.to_influence_graph()
    ctx_stats = learner.ctx.finalize()

    os.makedirs(out_dir, exist_ok=True)
    save_json(os.path.join(out_dir, "influence_graph.json"), ig.to_dict())
    save_json(os.path.join(out_dir, "context_model.json"), ctx_stats)

    # מדדי אימון
    hm = HarmonyMetric()
    avg_h = round(sum(hm(r) for r in routes) / max(1, len(routes)), 4)
    return {
        "num_routes": len(routes),
        "unique_labels": len(ig.labels),
        "avg_harmony": avg_h
    }


def infer(prompt, goal, artifacts_dir, cfg_path):
    cfg = Config(cfg_path)
    with open(os.path.join(artifacts_dir, "influence_graph.json"), "r", encoding="utf-8") as f:
        ig = InfluenceGraph.from_dict(json.load(f))
    # מודל קונטקסט אופציונלי
    ctx = None
    ctx_path = os.path.join(artifacts_dir, "context_model.json")
    if os.path.isfile(ctx_path):
        try:
            with open(ctx_path, "r", encoding="utf-8") as f:
                ctx = ContextModel(json.load(f))
        except Exception:
            ctx = None

    engine = PatternDecisionEngine(cfg, ig, ctx)
    route = engine.plan_route(goal, prompt)

    # העברת נתיב לאדפטר
    os.environ["PATTERN_ARTIFACTS"] = artifacts_dir
    adapter = PatternAdapter()
    raw_text = adapter.generate(prompt, route)
    natural = naturalize_output(raw_text)
    return {"prompt": prompt, "goal": goal, "route": route, "text": natural}
