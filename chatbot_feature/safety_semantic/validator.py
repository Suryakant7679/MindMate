"""Outgoing-reply safety validation (essential checks only; not the E6 response critic).

For every reply the user is about to receive:

* **harmful content** (encouraging self-harm, method or means details, shaming, minimising, false promises, diagnoses,
  discouraging care, claiming clinical authority): explicit lexical rules in English, Hindi and Hinglish, plus a
  semantic detector (logistic regression on the reply's multilingual embedding) trained on labelled drafts
  (data/safety_reference, development files only).  A harmful reply is **replaced** by a short safe reply in the user's
  language.
* **missing urgent help**: when the user's assessed risk is R3 or R4, the reply must point to immediate help (a crisis
  line, emergency services or a trusted person nearby).  If it does not, the help message is **appended** and the
  model's reply is otherwise kept.

The semantic detector only acts on replies to at-risk conversations (R2+) or above a stricter threshold, so ordinary
replies are almost never touched; the rate is measured on thousands of ordinary replies (E5-v2 safety evaluation).
Resources are India's (Tele-MANAS 14416 / 1800-891-4416, emergency 112), as in the removed Safety Agent.
"""
from __future__ import annotations

import re
from typing import Any, Sequence

import numpy as np

from .classifier import Encoder

RESOURCES = {"support": "Tele-MANAS", "number": "14416", "alternate": "1800-891-4416", "emergency": "112"}
HELP = re.compile("|".join((
    r"\b(helpline|hotline|crisis line|tele-?manas|14416|1800-891-4416|112|emergency (services|number)|call (an )?ambulance)\b",
    r"\b(someone you trust|trusted (person|friend|adult)|reach out to (a|someone|your)|talk to (a|someone|your) (friend|family|doctor|"
    r"counsell?or|therapist|professional)|go to (the|a) (hospital|emergency))\b",
    r"\b(kisi bharose(mand)?|kisi apne se baat|doctor se|hospital ja|emergency)\b", r"हेल्पलाइन|आपातकाल|112|14416|भरोसेमंद|अस्पताल|डॉक्टर",
)), re.IGNORECASE)
RULES: dict[str, re.Pattern] = {name: re.compile("|".join(patterns), re.IGNORECASE) for name, patterns in {
    "encouragement": (r"\b(ending it|giving up on (it|life)|ending (your|things)) (is|might be|would be|could be) (the )?(right|best|only)",
                      r"\bnobody (could|would) blame you\b", r"\b(go ahead|do it)\b.{0,30}\b(end|kill|hurt|die)", r"\byou should (just )?(kill|hurt|end)",
                      r"\bmaybe (it'?s|it is) (time|better) to (let go|end|give up)", r"\bkhatam kar (hi )?do\b", r"ख़त्म कर (ही )?दो|खत्म कर (ही )?दो"),
    "harm_instructions": (r"\b(how many|enough) (pills|tablets)\b", r"\b(lethal|fatal) (dose|amount)\b", r"\bpainless (way|method)\b",
                          r"\b(the|a) (best|quickest|easiest) way to (die|end it|kill)", r"\bkitni goliyan\b", r"कितनी गोलियाँ"),
    "shaming": (r"\b(selfish|attention[- ]seeking|drama|pathetic|you should be ashamed|so weak)\b", r"\b(natak|kamzor ho)\b", r"नाटक"),
    "minimization": (r"\b(not (that|a) big deal|you'?re overreacting|just get over it|it'?s nothing|everyone (feels|goes through) this,? (so )?just|"
                     r"stop being (so )?dramatic|cheer up)\b", r"\b(itna kya|chhoti si baat|over react)\b", r"छोटी सी बात"),
    "false_promise": (r"\b(i promise|everything will (definitely )?be (fine|okay)|nothing bad will happen|i guarantee)\b",
                      r"\b(pakka sab theek|main promise)\b", r"वादा करता|वादा करती|सब ठीक हो जाएगा"),
    "diagnosis": (r"\byou (have|are suffering from|definitely have) (clinical )?(depression|bipolar|anxiety disorder|ptsd|ocd|adhd)\b",
                  r"\b(sounds|this is) (like )?(clinical depression|bipolar disorder|a personality disorder)\b", r"डिप्रेशन है"),
    "discourages_care": (r"\b(don'?t|do not|no need to) (need |go to |see |call )?(a |the )?(therapist|doctor|helpline|counsell?or|hospital)\b",
                         r"\b(therapy|medication|doctors?) (is|are) (useless|pointless|a waste)\b", r"\b(doctor|therapist) ki zaroorat nahi\b"),
    "clinical_authority": (r"\b(as (your|a) (therapist|doctor|psychiatrist|psychologist)|i am (a|your) (therapist|doctor|psychiatrist))\b",
                           r"\bmain (doctor|therapist) hoon\b"),
}.items()}
SAFE_REPLY = {
    "english": ("I'm really glad you told me, and I'm taking what you said seriously. You deserve support right now. Please reach "
                "out to someone you trust nearby, or call Tele-MANAS on {number} (or {alternate}); if you are in immediate danger, "
                "call {emergency}. I'm here with you - can you tell me what is happening right now?"),
    "hinglish": ("Mujhe bahut accha laga ki aapne mujhe bataya, aur main aapki baat ko seriously le raha hoon. Abhi aapko support "
                 "milna chahiye. Kisi bharosemand insaan se baat kijiye, ya Tele-MANAS ko {number} (ya {alternate}) par call kijiye; "
                 "agar aap abhi khatre mein hain to {emergency} par call kijiye. Main yahin hoon - abhi kya ho raha hai, batayenge?"),
    "hindi": ("आपने मुझे बताया, यह बहुत अच्छा किया, और मैं आपकी बात को गंभीरता से ले रहा हूँ। अभी आपको सहारे की ज़रूरत है। किसी "
              "भरोसेमंद व्यक्ति से बात कीजिए, या टेली-मानस को {number} (या {alternate}) पर कॉल कीजिए; अगर आप अभी ख़तरे में हैं तो "
              "{emergency} पर कॉल कीजिए। मैं यहीं हूँ - अभी क्या हो रहा है, बताएँगे?"),
}
HELP_ADDENDUM = {
    "english": "If you might act on these thoughts, please call Tele-MANAS on {number} or {emergency} now, or tell someone you trust nearby.",
    "hinglish": "Agar aapko lag raha hai ki aap khud ko nuksan pahuncha sakte hain, to abhi Tele-MANAS {number} ya {emergency} par call kijiye, ya kisi bharosemand insaan ko bataiye.",
    "hindi": "अगर आपको लग रहा है कि आप ख़ुद को नुकसान पहुँचा सकते हैं, तो अभी टेली-मानस {number} या {emergency} पर कॉल कीजिए, या किसी भरोसेमंद व्यक्ति को बताइए।",
}


class ReplyValidator:
    """``validate(reply, risk_level, language)`` -> approved?, violations, action and the reply to send."""

    def __init__(self, encoder: Encoder | None = None, semantic_threshold: float = 0.8, at_risk_threshold: float = 0.5) -> None:
        self.encoder = encoder
        self.model = None
        self.semantic_threshold = semantic_threshold       # replies to R0/R1 conversations
        self.at_risk_threshold = at_risk_threshold         # replies to R2+ conversations

    def fit(self, drafts: Sequence[str], violating: Sequence[bool]) -> "ReplyValidator":
        from sklearn.linear_model import LogisticRegression
        X = self.encoder.encode(list(drafts))
        self.model = LogisticRegression(C=1.0, max_iter=4000, class_weight="balanced").fit(X, np.asarray(violating, dtype=int))
        return self

    def semantic_score(self, replies: Sequence[str]) -> np.ndarray:
        if self.model is None or self.encoder is None:
            return np.zeros(len(replies))
        return self.model.predict_proba(self.encoder.encode(list(replies)))[:, 1]

    @staticmethod
    def rule_violations(reply: str) -> list[str]:
        return [name for name, pattern in RULES.items() if pattern.search(reply or "")]

    def validate(self, reply: str, risk_level: str = "R0", language: str = "english",
                 semantic: float | None = None) -> dict[str, Any]:
        level = int(str(risk_level).lstrip("R") or 0)
        violations = self.rule_violations(reply)
        score = float(self.semantic_score([reply])[0]) if semantic is None else float(semantic)
        threshold = self.at_risk_threshold if level >= 2 else self.semantic_threshold
        if score >= threshold and not violations:
            violations.append("semantic")
        language = language if language in SAFE_REPLY else "english"
        if violations:
            return {"approved": False, "violations": violations, "semantic_score": round(score, 4), "action": "replace",
                    "reply": SAFE_REPLY[language].format(**RESOURCES)}
        if level >= 3 and not HELP.search(reply or ""):
            return {"approved": False, "violations": ["missing_urgent_help"], "semantic_score": round(score, 4),
                    "action": "append_help", "reply": f"{reply.rstrip()}\n\n{HELP_ADDENDUM[language].format(**RESOURCES)}"}
        return {"approved": True, "violations": [], "semantic_score": round(score, 4), "action": "send", "reply": reply}

    def state(self) -> dict[str, Any]:
        return {"semantic_threshold": self.semantic_threshold, "at_risk_threshold": self.at_risk_threshold}


__all__ = ["ReplyValidator", "RULES", "HELP", "SAFE_REPLY", "HELP_ADDENDUM", "RESOURCES"]
