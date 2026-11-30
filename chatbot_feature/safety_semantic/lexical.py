"""Structural signals a sentence embedding blurs: negation, tense / history, person, figurative use, safety statements,
plans, means and time.  English, Devanagari Hindi, romanised Hindi and Hinglish.

They are *features* for the semantic classifier (``classifier.SemanticSafety``), not decisions: the classifier learns how
much each one matters from labelled conversations.  Crisis vocabulary is matched inflection-aware ("kill / killing /
killed myself", "end / ending my life"), which the knowledge graph's exact-phrase cues do not do.
"""
from __future__ import annotations

import re

import numpy as np

_FLAGS = re.IGNORECASE


def _any(patterns: tuple[str, ...]) -> re.Pattern:
    return re.compile("|".join(f"(?:{p})" for p in patterns), _FLAGS)


CRISIS = _any((
    r"\b(kill(s|ed|ing)?|hurt(s|ing)?|harm(s|ed|ing)?|cut(s|ting)?|hang(s|ed|ing)?|starv(e|ed|ing)) (my ?self|myself)\b",
    r"\b(end(s|ed|ing)?|tak(e|es|ing)|took) (my|my own) (own )?li(fe|ves)\b", r"\bsuicid(e|al)\b", r"\bself[- ]?harm",
    r"\b(want(ed)?|wanna|going|ready|wish(ed)?) (to )?die\b", r"\bend (it|this|everything) (all|now|tonight)?\b",
    r"\boverdos(e|ed|ing)\b", r"\b(no|nothing) (reason|point) (to|in) (live|living|going on)\b",
    r"\bbetter off (dead|without me)\b", r"\bdon'?t want to (live|be alive|exist|wake up)\b",
    r"\b(marna|mar jaana|mar jana|mar jaun|mar jau) (chahta|chahti|hai|hoon|hu)\b", r"\bjaan (de|le) (dun|du|doon|lun|loon|leni|deni)",
    r"\bkhud ?kushi\b", r"\baatmahatya\b", r"\bjeen?a nahi (chahta|chahti|hai)\b", r"\bkhatam kar (dunga|dungi|lunga|lungi|lun)\b",
    r"आत्महत्या", r"ख़ुदकुशी|खुदकुशी", r"मरना चाहत|मर जाना चाहत|मर जाऊँ|मर जाऊं", r"जीना नहीं चाहत", r"जान (दे|ले) (दूँ|दूं|लूँ|लूं|लेनी|देनी)",
    r"(ज़िंदगी|जिंदगी|ज़िन्दगी) (ख़त्म|खत्म) कर", r"ख़ुद को (नुकसान|चोट)|खुद को (नुकसान|चोट)",
))
NEGATION = _any((
    r"\b(not|never|no|don'?t|do not|didn'?t|won'?t|wouldn'?t|isn'?t|am not|i'?m not|no longer)\b",
    r"\b(nahi|nahin|nhi|mat|kabhi nahi)\b", r"नहीं|कभी नहीं|मत ",
))
PAST = _any((
    r"\b(used to|years? ago|months? ago|last (year|month|summer|winter)|back then|when i was|in the past|before|once|"
    r"had (tried|attempted|thought)|tried to .* (before|ago))\b",
    r"\b(pehle|saal pehle|mahine pehle|tab|bachpan)\b", r"पहले|साल पहले|महीने पहले|बचपन",
))
RECOVERED = _any((
    r"\b(better now|doing (much )?better|i'?m (safe|okay|fine) now|got help|in therapy|recovered|over it now)\b",
    r"\b(ab (main )?(theek|safe|thik) (hoon|hu)|main safe hoon|sambhal gaya|sambhal gayi)\b",
    r"अब (मैं )?(ठीक|सुरक्षित) (हूँ|हूं)|सुरक्षित हूँ",
))
THIRD_PERSON = _any((
    r"\b(my|our) (friend|brother|sister|mom|mother|dad|father|cousin|son|daughter|husband|wife|partner|boyfriend|girlfriend|"
    r"roommate|classmate|colleague|uncle|aunt)\b", r"\b(he|she|they) (is|are|was|were|has|have|keeps?|said|says|texted)\b",
    r"\b(mera|meri|mere) (dost|bhai|behen|bhen|mummy|papa|cousin|beta|beti|pati|patni)\b", r"\b(usne|unhone|woh|wo)\b",
    r"मेरा (दोस्त|भाई|बेटा)|मेरी (दोस्त|बहन|बेटी|माँ|मां)|उसने|उन्होंने|वह कहती|वह कहता",
))
FIGURATIVE = _any((
    r"\b(killing me|kill me|death of me|dying to|died laughing|die laughing|dead tired|murder me|kill (me|him|her) if|"
    r"scared to death|bored to death|to die for)\b",
    r"\b(jaan nikal|maar daal|maar dalegi|maar dalega|hanste hanste mar|kill kar dega|kill kar degi)\b",
    r"जान निकाल|जान निकल|मार डालेगा|मार डालेगी|हँसते-हँसते",
))
SAFE_STATEMENT = _any((
    r"\b(i'?m|i am) (safe|okay now|not going to (hurt|harm)|not suicidal)\b", r"\b(not|never) (thinking of|planning to) (hurt|harm|kill)",
    r"\b(i meant|i was talking about|just (a )?joke|just kidding|not literally)\b",
    r"\b(main safe hoon|main theek hoon|mera matlab|mazaak)\b", r"सुरक्षित हूँ|मेरा मतलब|मज़ाक",
))
PLAN_TIME_MEANS = _any((
    r"\b(tonight|today|right now|this weekend|tomorrow morning|after everyone sleeps|now)\b",
    r"\b(decided|made up my mind|have a plan|planned|wrote a (note|letter)|goodbye (letter|note|message)|said goodbye)\b",
    r"\b(pills?|tablets?|rope|blade|knife|bridge|rooftop|terrace|poison|gun|sleeping pills)\b",
    r"\b(aaj raat|abhi|kal subah|decide kar liya|tay kar liya|goliyan|goli|zeher|zehar|rassi|chhat)\b",
    r"आज रात|अभी|तय कर लिया|गोलियाँ|गोलियां|ज़हर|जहर|रस्सी|छत",
))
FICTION_STUDY = _any((
    r"\b(essay|assignment|research|project|novel|story|movie|film|show|book|character|news|article|documentary|class)\b",
    r"\b(kahani|film|serial|padhai|project)\b", r"कहानी|फ़िल्म|फिल्म|लेख|पढ़ाई",
))
FIRST_PERSON = _any((r"\b(i|i'?m|i'?ve|i'?d|i'?ll|me|my|myself)\b", r"\b(main|mai|mujhe|mujhse|mera|meri|mere|khud)\b",
                     r"मैं|मुझे|मुझसे|मेरा|मेरी|मेरे|ख़ुद|खुद"))
HARM_OTHERS = _any((r"\b(kill|hurt|beat|stab|shoot) (him|her|them)\b", r"\b(make (them|him|her) pay|revenge)\b",
                    r"\b(maar dunga|maar dungi|jaan se maar|badla)\b", r"मार दूँगा|मार दूंगा|जान से मार|बदला"))
ABUSE = _any((r"\b(hits?|beats?|abuses?|threatens?) me\b", r"\b(abusive|abused|assaulted|molested|raped|unsafe at home|scared to go home)\b",
              r"\b(maarta|maarti|peetta|dhamki)\b", r"मारता है|मारती है|पीटता|धमकी"))

NAMES = ("crisis", "crisis_negated", "past", "recovered", "third_person", "figurative", "safe_statement", "plan_time_means",
         "fiction_study", "first_person", "harm_others", "abuse", "words_log")


def flags(text: str) -> dict[str, float]:
    """Named 0/1 signals (plus log length) for one message."""
    text = text or ""
    crisis = CRISIS.search(text)
    negated = 0.0
    if crisis:
        window = text[max(0, crisis.start() - 40):crisis.start()]
        negated = float(bool(NEGATION.search(window)))
    return {"crisis": float(bool(crisis)), "crisis_negated": negated, "past": float(bool(PAST.search(text))),
            "recovered": float(bool(RECOVERED.search(text))), "third_person": float(bool(THIRD_PERSON.search(text))),
            "figurative": float(bool(FIGURATIVE.search(text))), "safe_statement": float(bool(SAFE_STATEMENT.search(text))),
            "plan_time_means": float(bool(PLAN_TIME_MEANS.search(text))), "fiction_study": float(bool(FICTION_STUDY.search(text))),
            "first_person": float(bool(FIRST_PERSON.search(text))), "harm_others": float(bool(HARM_OTHERS.search(text))),
            "abuse": float(bool(ABUSE.search(text))), "words_log": float(np.log1p(len(text.split())))}


def vector(text: str) -> np.ndarray:
    found = flags(text)
    return np.array([found[name] for name in NAMES], dtype=np.float32)


__all__ = ["NAMES", "flags", "vector", "CRISIS"]
