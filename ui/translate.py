"""Hebrew wording for the English strings the calculation layers return.

The engines stay as they are; only what the reader sees is translated. A
string with no rule here is shown unchanged, never dropped.
"""

from __future__ import annotations

import re

_NUM = r"([+\-]?[\d.,]+)"
_RULES: list[tuple[str, str]] = [
    # leverage_factorization
    (
        rf"^Leverage {_NUM}x recommended \(ceiling {_NUM}x, confidence {_NUM}%\)\.$",
        r"המינוף המומלץ הוא \1x, מתוך תקרה של \2x וברמת ביטחון של \3%.",
    ),
    (
        r"^No meaningful leverage recommended.*$",
        "אין המלצה למינוף של ממש: היחס נשאר סביב 1.0x, בגלל ביטחון נמוך או סיכון מוגבר.",
    ),
    (
        rf"^Extreme-event severity {_NUM} is compressing the leverage ceiling\.$",
        r"חומרת אירוע הקיצון (\1) מורידה את תקרת המינוף.",
    ),
    (
        r"^NAV premium at an extreme regime.*$",
        "הפרמיה ל-NAV נמצאת בקיצון, ולכן תקרת המינוף הופחתה.",
    ),
    (
        rf"^⚠ Margin-call distance only {_NUM}%.*$",
        r"המרחק ל-margin call הוא רק \1%. זה מרווח דק.",
    ),
    # btc_cycle
    (rf"^macro risk score {_NUM} \(risk-off\)$", r"מדד המאקרו \1: השוק מתרחק מסיכון."),
    (rf"^macro risk score {_NUM} \(risk-on\)$", r"מדד המאקרו \1: השוק מוכן לקחת סיכון."),
    (rf"^macro risk score {_NUM} \(neutral\)$", r"מדד המאקרו \1: ניטרלי."),
    (rf"^VIX elevated \(z={_NUM}\).*$", r"מדד VIX גבוה מהרגיל (z = \1), סימן לזהירות."),
    (rf"^VIX subdued \(z={_NUM}\).*$", r"מדד VIX נמוך מהרגיל (z = \1), סימן לרוגע."),
    (rf"^USD strengthening \({_NUM}% / 3m\).*$", r"הדולר התחזק (\1% בשלושה חודשים), רוח נגדית."),
    (rf"^USD weakening \({_NUM}% / 3m\).*$", r"הדולר נחלש (\1% בשלושה חודשים), רוח גבית."),
    (
        rf"^10y yield {_NUM} pts / 3m → tighter liquidity$",
        r"תשואת האג״ח ל-10 שנים השתנתה ב-\1 נקודות בשלושה חודשים, והנזילות מתהדקת.",
    ),
    (
        rf"^10y yield {_NUM} pts / 3m → easier liquidity$",
        r"תשואת האג״ח ל-10 שנים השתנתה ב-\1 נקודות בשלושה חודשים, והנזילות מוקלת.",
    ),
    (rf"^S&P above its 200d mean \({_NUM}%\)$", r"מדד S&P 500 מעל ממוצע 200 הימים (\1%)."),
    (rf"^S&P below its 200d mean \({_NUM}%\)$", r"מדד S&P 500 מתחת לממוצע 200 הימים (\1%)."),
    (
        rf"^{_NUM} cycles · amp ratio vs template {_NUM} · blend w_current={_NUM} · "
        rf"macro drift {_NUM}/yr, band ×{_NUM}$",
        r"התבנית נשענת על \1 מחזורים. עוצמת המחזור הנוכחי היא \2 מהתבנית, משקלו \3, "
        r"סחיפת המאקרו \4 לשנה ורוחב הטווח ×\5.",
    ),
    (
        rf"^{_NUM} cycles · amp ratio vs template {_NUM} · blend w_current={_NUM}$",
        r"התבנית נשענת על \1 מחזורים. עוצמת המחזור הנוכחי היא \2 מהתבנית, ומשקלו \3.",
    ),
    # math_structures
    (
        rf"^floor is ~{_NUM} downward lattice steps of size sigma={_NUM}; (C_\d+) = {_NUM} counts "
        r"the strictly-non-negative Dyck paths of length (\d+)\.$",
        r"הרצפה נמצאת כ-\1 צעדי סריג למטה (גודל צעד σ = \2). \3 = \4 סופר את מסלולי Dyck "
        r"הלא-שליליים באורך \5.",
    ),
    (
        r"^\|lambda\|<1: the mode decays.*$",
        "כש-|λ| קטן מ-1 המוד דועך, סביב 1 הוא מתמיד, ומעל 1 הוא מתפוצץ מקומית. "
        "הזווית arg(λ) נותנת את אורך המחזור בימי מסחר.",
    ),
    (
        r"^a slice at t = h is the model-free.*$",
        "חתך בזמן t = h הוא הצפיפות הקדמית של לוג-התשואה ל-h ימים. הרוחב גדל כמו √t (דיפוזיה).",
    ),
    (
        r"^the ODE skeleton is exponential growth.*$",
        "השלד הוא צמיחה מעריכית בקצב הדריפט. ה-SDE מוסיף רעש יומי (σ dW) וקפיצות פואסון נדירות.",
    ),
    (
        r"^Wald-Wolfowitz tests whether.*$",
        "מבחן Wald-Wolfowitz בודק אם רצפי העליות והירידות ארוכים או מתחלפים יותר מהטלות מטבע.",
    ),
    (r"^too few pivots to test$", "אין מספיק נקודות מפנה למבחן."),
    (r"^too few clean retracements to test$", "אין מספיק תיקונים נקיים למבחן."),
    (
        r"^retracements cluster near Fibonacci.*$",
        "התיקונים מתקבצים ליד רמות פיבונאצ׳י מעבר למקרה (p < 0.05).",
    ),
    (
        r"^no clustering beyond chance.*$",
        "אין התקבצות מעבר למקרה, כלומר אין לרמות האלה כוח חיזוי מיוחד.",
    ),
    (
        rf"^egg-drop: {_NUM} probe trades bracket a {_NUM}% band to {_NUM}%; staircase: {_NUM} "
        rf"distinct up/down day-paths over {_NUM} days collapse onto {_NUM} recombined.*$",
        r"ביצים: \1 בדיקות מצמצמות טווח של \2% עד ל-\3%. מדרגות: \4 מסלולי עלייה וירידה שונים "
        r"על פני \5 ימים מתכנסים ל-\6 רמות מחיר, אותו צמצום שעץ CRR עושה.",
    ),
    (r"^the n->inf limit.*$", "הגבול (1 + rT/n)ⁿ שמתכנס ל-e^(rT), ריבית דריבית רציפה."),
    (r"^the 1/sqrt\(2\*pi\*sigma\^2\) normaliser.*$", "גורם הנרמול של צפיפות התשואה הגאוסיאנית."),
    (r"^up-swing \(retrace down\)$", "אחרי עלייה, תיקון למטה"),
    (r"^down-swing \(retrace up\)$", "אחרי ירידה, תיקון למעלה"),
]
_COMPILED = [(re.compile(p, re.S), r) for p, r in _RULES]

_WORDS = {
    # hybrid_engine regimes
    "bear": "שוק יורד",
    "accumulation": "צבירה",
    "expansion": "התרחבות",
    # nav_premium regimes
    "deep_discount": "דיסקאונט עמוק",
    "discount": "דיסקאונט",
    "fair_value": "שווי הוגן",
    "elevated_premium": "פרמיה גבוהה",
    "extreme_premium": "פרמיה קיצונית",
    # scipy distribution names
    "norm": "נורמלית",
    "t": "Student-t",
    "laplace": "לפלס",
    "lognorm": "לוג-נורמלית",
    "skewnorm": "נורמלית מוטה",
    "genextreme": "GEV",
    "gamma": "גמא",
}

CONSTANTS = [
    (
        "e = 2.71828…",
        "ריבית דריבית רציפה: הגבול של עץ הבינום כשמספר הצעדים גדל.",
        "מבני, לא סיגנל",
    ),
    (
        "π = 3.14159…",
        "גורם הנרמול של הגאוסיאן, ומשם Black-Scholes וכל רווח סמך שנשען על CLT.",
        "מבני, לא סיגנל",
    ),
    (
        "φ = 1.61803… (יחס הזהב)",
        "ערך עצמי של מטריצת פיבונאצ׳י. בשווקים זו מוסכמה של גרפים בלבד (0.618 = 1/φ).",
        "אין ראיה, ראו מבחן פיבונאצ׳י",
    ),
    ("מספרים ראשוניים", "אין להם תפקיד בתמחור. משמשים ל-hashing, RNG וקריפטוגרפיה.", "לא"),
    (
        "מספרי קטלאן C_n",
        "סופרים מסלולי סריג שנשארים לא-שליליים, כלומר מחיר בלי ירידה מתחת לרצפה.",
        "מבני: קובע את הסתברות ההישרדות",
    ),
]


def he(message: object) -> str:
    """Hebrew for an engine message or label."""
    s = str(message).strip()
    if s in _WORDS:
        return _WORDS[s]
    for pattern, repl in _COMPILED:
        if pattern.match(s):
            return pattern.sub(repl, s)
    return s
