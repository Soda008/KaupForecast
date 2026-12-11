"""
Nordic sayings shown while the app is working: the saying in its original
script (Younger Futhark runes, or Finnish in the Latin alphabet), its English
translation and its source.

The runes are drawn with Noto Sans Runic (SIL Open Font License), bundled in
assets/fonts so they look the same on every device.
"""

import random

# (original, English, source)
QUOTES = [
    ("ᚴᛅᛏᛁᛦ ᛅᛚᛅᛦ ᛅᚦᚱ ᚴᛅᚴᛁ ᚠᚱᛅᛘ ᚢᛘ ᛋᚴᚢᚦᛅᛋᚴ ᛋᚴᚢᛚᛁ ᚢᛘ ᛋᚴᚢᚴᚾᛅᛋᚴ ᛋᚴᚢᛚᛁ ᚦᚢᛁ ᛅᛏ ᚢᚢᛁᛋᛏ ᛁᛦ ᛅᛏ ᚢᛁᛏᛅ ᚼᚢᛅᚱ "
     "ᚢᚢᛁᚾᛁᛦ ᛋᛁᛏᛁᛅ ᛅ ᚠᛚᛁᛏᛁ ᚠᚢᚱᛁᛦ",
     "Look around all doorways before stepping through, for it is hard to know where foes may sit "
     "within a dwelling.", "Hávamál, Stanza 1"),
    ("ᚦᚢᚱᛅ ᛋᚴᛁᚦᛅ ᛅᚢᚴ ᚦᛅᚴᛁᚾᛅ ᚾᛅᛁᚠᚱᛅ ᚦᛁᛋ ᚴᛅᚾ ᛘᛅᚦᚱ ᛘᛁᚢᛏ ᚦᛁᛋ ᚢᛁᚦᛅᛦ ᛁᛦ ᚢᛁᚾᛅᛋᚴ ᛘᛅᚴᛁ ᛘᛅᛚ ᛅᚢᚴ ᛘᛁᛋᛁᚱᛁ",
     "Of dry logs saved and roof-bark stored a man can know the measure, of firewood too which should "
     "last him out quarter and half years to come.", "Hávamál, Stanza 60"),
    ("ᛅᚴᚱᛁ ᛅᚱᛋᛅᚾᚢᛘ ᛏᚱᚢᛁ ᛁᚴᛁ ᛘᛅᚦᚱ ᚾᛁ ᛏᛁᛚ ᛋᚾᛁᛘᛅ ᛋᚢᚾᛁ ᚢᛁᚦᚱ ᚱᛅᚦᚱ ᛅᚴᚱᛁ ᛁᚾ ᚢᛁᛏ ᛋᚢᚾᛁ ᚼᛅᛏ ᛁᛦ ᚦᛅᛁᚱᛅ ᚼᚢᛅᚱᛏ",
     "Let none put faith in the first-sown fruit, nor yet in his son too soon; weather rules the field, "
     "and wit the son—each is open to chance.", "Hávamál, Stanza 88"),
    ("ᚴᛅᛏᛁᚾ ᛅᚢᚴ ᚢᛅᚱ ᛋᚴᚢᛚᛁ ᚴᚢᛘᚾᛅ ᚼᚢᛁᚱ ᛅᚢᚴ ᚢᚦᚠᚢᛋ ᛁ ᚢᛁᚾᛅᛏᚢ ᚢᚱᚦᛅ ᚦᛅᛁᚱᛅ ᛁᛦ ᛘᛅᚦᚱ ᛅᚦᚱᚢᛘ ᛋᛁᚴᛁᛦ "
     "ᚢᚠᛏ ᚼᛅᚾ ᚴᛁᛅᛚᛏ ᚢᚠ ᚴᛁᛏᚱ",
     "Watchful and wary should each man be, and slow to put faith in a friend; for the words which one "
     "to another speaks, he may win reward of ill.", "Hávamál, Stanza 65"),
    ("ᛒᚱᛁᚾᛏ ᛒᛅᚱᚾ ᚠᚢᚱᚦᛅᛋᛏ ᛁᛚᛏᛁᚾ", "A burnt child keeps away from fire.", "Icelandic Proverb"),
    ("ᚢᚠᛏᛅ ᛒᚢᛦ ᚠᛅᛚᛋ ᚢᚾᛏᛁᛦ ᚠᚱᛁᚦᚢᛘ ᛋᚴᛁᚾᛁ", "There often lies falsehood beneath a fair exterior.",
     "Faroese Proverb"),
    ("ᚴᛁᛘᛋᛏ ᚦᚢ ᚼᛅᚴᛏ ᚠᛅᚱᛁ", "You will reach your destination even though you travel slowly.",
     "Icelandic Proverb"),
    ("ᛅᚦ ᛚᛁᚴᛁᛅᛋᛏ ᚢᚾᛏᛁᛦ ᚠᛁᛚᛏ",
     "To lay oneself under the cloak — to take quiet, patient counsel before a major choice.",
     "Íslendingabók / Icelandic Idiom"),
    ("ᛅᛏ ᚼᚢᚴᛁᛅᚾᛏᛁ ᛋᛁᚾᛁ ᛋᚴᚢᛚᛁᛏ ᛘᛅᚦᚱ ᚼᚱᛅᛁᛋᛁᚾ ᚢᛁᚱᛅ ᚼᛁᛚᛏᚱ ᚴᛅᛏᛁᚾ ᛅᛏ ᚴᛁᚦᛁ ᚦᛅ ᛁᛦ ᚼᚢᚱᛋᚴᚱ ᛅᚢᚴ ᚦᚢᚴᚢᛚ ᚴᛁᛘᚱ "
     "ᚼᛅᛁᛘᛁᛋᚴᛅᚱᚦᛅ ᛏᛁᛚ ᛋᛁᛅᛚᛏᛅᚾ ᚢᛁᚱᚦᚱ ᚢᛁᛏᛁ ᚢᚢᚱᚢᛘ ᚦᚢᛁ ᛅᛏ ᚢᛒᚱᛁᚴᚦᚱᛅ ᚢᛁᚾ ᚠᛅᛦ ᛘᛅᚦᚱ ᛅᛚᛏᚱᛁᚴᛁ ᛁᚾ ᛘᛅᚾᚢᛁᛏ ᛘᛁᚴᛁᛏ",
     "A man should not boast of his keenness of mind, rather keep it close in his breast; blame seldom "
     "befalls the silent and wise, for no more dependable friend can a man ever get than a store of "
     "common sense.", "Hávamál, Stanza 6"),
    ("ᚴᛚᚢᚴᛏ ᛁᛦ ᚴᛁᛋᛏᛋ ᛅᚢᚴᛅᚦ / ᚴᛚᚢᚴᛏ ᛁᛦ ᚴᛁᛋᛏᛋᛁᚾᛋ ᛅᚢᚴᛅ", "Wise is the visitor’s eye.",
     "Grettis saga / Faroese Proverb"),
    ("ᛏᛁᛏ ᛁᚱ ᛚᛁᛏᛅᛋᛏ ᚬ ᛚᛅᚱᛅ ᛅᚠ ᛅᚾᛅᚾ ᛘᛅᚾᛋ ᛋᚴᛅᛏᛁ", "It is easiest to learn from another person’s misfortune.",
     "Norwegian Proverb"),
    ("ᚴᚢᛏᛁ ᚢᚱᛏ ᛋᚴᛅᛚ ᛏᚢ ᚼᚢᚴᛁ ᛁ ᛒᛁᚱᚴ ᛏᛁ ᛏᚬᚱᛚᛁᚴᛁ ᛁ ᛋᚾᚢ", "Carve good words in stone, and bad ones in snow.",
     "Norwegian Proverb"),
    ("ᛏᛁᛏ ᛁᚱ ᛘᛅᚴᛁ ᚢᚴᛋᛁᚼᚢᚴ ᛋᚢᛘ ᛅᛁᚴᛅ ᛋᚴᛅᛚ ᚠᛁᛚᛁ", "It takes many axe-strokes to fell an oak.", "Norwegian Proverb"),
    ("ᛒᛁᛏᚱᛁ ᛒᚢᚱ ᛏᚢ ᛒᛅᚱ ᛁᚴᛁ ᛁ ᛒᛅᚴᛁᚾ ᛁᚾ ᛘᛅᚾᛅᚢᛁᛏ ᛘᚢᚴᛁ",
     "You carry no better burden up a hill than a great deal of common sense.",
     "Norwegian Proverb / Hávamál, Stanza 10"),
    ("ᛏᛁᚾ ᛋᚢᛘ ᚢᛁᚾᛏᛁᚱ ᛒᚬ ᚾᚢᛁ ᚴᚢᛏ ᚢᛁᚾᛏᛁᚱ ᛁᚴᛁ ᚠᚢᚱᚴᛁᚢᛁᛋ",
     "The one who waits for something good does not wait in vain.", "Norwegian Proverb"),
    ("ᛘᛅᚾ ᛋᚴᛅ ᛁᚾᛏᛁ ᛋᛅᛚᛁᛅ ᛋᚴᛁᚾᛁᛏ ᛁᚾᛅᚾ ᛒᛁᚢᚱᚾᛁᚾ ᛅᚱ ᛋᚴᚢᛏᛁᚾ", "Do not sell the bearskin before the bear is shot.",
     "Swedish Proverb"),
    ("ᚴᚢᛒ ᛁᚾᛏᛁ ᚴᚱᛁᛋᛁᚾ ᛁ ᛋᛅᚴᛁᚾ", "Do not buy the pig in the sack.", "Swedish Proverb"),
    ("ᛅᛚᛏᛁᚴ ᚼᛅᚱ ᛋᛁᚾ ᛏᛁᛏ", "Everything has its time.", "Swedish Proverb"),
    ("ᚢᚱᚢᚾ ᚴᛁᚱ ᚢᚠᛏᛅ ᛁᚾ ᛚᛁᛏᛁᚾ ᛋᛅᚴ ᛁᚾ ᛋᛏᚢᚱ ᛋᚴᚢᚴᛅ", "Worry often gives a small thing a big shadow.",
     "Swedish Proverb"),
    ("ᛏᛁᛏ ᛋᚢᛘ ᚴᚢᛘᛋ ᛁ ᛋᚾᚢ ᚴᚢᛘᛁᚱ ᚠᚱᛅᛘ ᚢᛁᛏ ᛏᚢ", "What is hidden in snow comes out in the thaw.", "Swedish Proverb"),
    ("ᛘᛅᚾ ᛋᚴᛅᛚ ᛁᚴᛁ ᛋᛅᛁᛚᛁ ᛚᛅᚴᛁᚱᛁ ᚢᛏ ᛁᚾ ᛘᛅᚾ ᚴᛅᚾ ᚱᚢ ᛏᛁᛚᛒᛅᚴᛁ", "Do not sail out farther than you can row back.",
     "Danish Proverb"),
    ("ᛒᛁᛏᚱᛁ ᛅᛏ ᛋᛒᚢᚱᚴᛁ ᛏᚢ ᚴᛅᚴᛁ ᛁᚾ ᛅᛏ ᚠᛅᚱᛁ ᚢᛁᛚᛏ ᛁᚾ ᚴᛅᚴ", "Better to ask twice than to lose your way once.",
     "Danish Proverb"),
    ("ᛁᚾ ᚴᚢᛏ ᛋᛏᚢᚱᛘᛅᚾ ᚴᛁᚾᛁᛋ ᛁᚴᛁ ᛁ ᛋᛏᛁᛚᛁ ᚢᛁᚱ",
     "A good helmsman is not known when the sea is calm and the weather fair.", "Danish Proverb"),
    ("ᛏᛁᚾ ᛏᛁᚱ ᛁᚱ ᛒᛅᚴᛁ ᚠᚢᚱ ᛅᛏ ᛋᛒᚢᚱᚴᛁ ᛁᚱ ᛒᛅᚴᛁ ᚠᚢᚱ ᛅᛏ ᛚᛅᚱᛁ", "He who is afraid of asking is afraid of learning.",
     "Danish Proverb"),
    ("ᛁᚾ ᚴᚢᛏ ᛒᛚᛅᚾ ᛁ ᛏᛅᚴ ᛁᚱ ᛒᛁᛏᚱᛁ ᛁᚾ ᛁᚾ ᛒᛁᚱᚠᛁᚴᛏ ᛒᛚᛅᚾ ᛁ ᛘᚢᚱᚴᛁᚾ",
     "A good plan today is better than a perfect plan tomorrow.", "Danish Proverb"),
    ("Parempi katsoa kuin katua.", "It is better to look carefully than to regret.", "Finnish Proverb"),
    ("Ei vara venettä kaada.", "Caution does not tip over the boat.", "Finnish Proverb"),
    ("Hiljaa hyvä tulee.", "Slowly good things come — proceed carefully and patiently for good results.",
     "Finnish Proverb"),
    ("Aamu on iltaa viisaampi.", "The morning is wiser than the evening.", "Finnish Proverb"),
    ("Tyvestä puuhun noustaan.", "A tree is climbed from its base — build from the foundation up.",
     "Finnish Proverb"),
]


def is_runic(text: str) -> bool:
    return any("ᚠ" <= ch <= "᛿" for ch in text)


def _entry(quote: tuple) -> dict:
    original, english, source = quote
    lang = "non-Runr" if is_runic(original) else ("fi" if "Finnish" in source else "und")
    return {"original": original, "english": english, "source": source, "lang": lang}


def pick() -> dict:
    return _entry(random.choice(QUOTES))


def shuffled() -> list[dict]:
    """Every quote once, in random order (the loader rotates through them)."""
    return [_entry(q) for q in random.sample(QUOTES, len(QUOTES))]
