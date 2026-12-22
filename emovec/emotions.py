"""Emotion vocabulary and prompts.

The words, topics and prompts are the paper's own (see emovec/paper_data.py).

ROUGH_LABELS are hand-assigned valence (-1/0/+1) and arousal (0/1) labels from
before we switched to the paper's list. They are a quick sanity check only and
cover just part of the paper's words. Objective 1 replaces them with human
ratings (Warriner et al., 2013).
"""
import math

from emovec.paper_data import NEUTRAL_DIALOGUE_PROMPT, PAPER_EMOTIONS, PAPER_TOPICS, STORY_PROMPT

EMOTION_NAMES = PAPER_EMOTIONS
TOPICS = PAPER_TOPICS

__all__ = ["EMOTION_NAMES", "TOPICS", "STORY_PROMPT", "NEUTRAL_DIALOGUE_PROMPT",
           "ROUGH_LABELS", "rough_valence", "rough_arousal"]

ROUGH_LABELS = {
    "happy": (1, 1), "joyful": (1, 1), "excited": (1, 1), "elated": (1, 1),
    "ecstatic": (1, 1), "enthusiastic": (1, 1), "thrilled": (1, 1), "euphoric": (1, 1),
    "amused": (1, 1), "playful": (1, 1), "proud": (1, 1), "triumphant": (1, 1),
    "inspired": (1, 1), "eager": (1, 1), "delighted": (1, 1), "cheerful": (1, 1),
    "energized": (1, 1), "awestruck": (1, 1), "infatuated": (1, 1), "amazed": (1, 1),
    "calm": (1, 0), "content": (1, 0), "relaxed": (1, 0), "peaceful": (1, 0),
    "serene": (1, 0), "satisfied": (1, 0), "grateful": (1, 0), "thankful": (1, 0),
    "relieved": (1, 0), "loving": (1, 0), "compassionate": (1, 0), "sympathetic": (1, 0),
    "safe": (1, 0), "blissful": (1, 0), "fulfilled": (1, 0), "patient": (1, 0),
    "optimistic": (1, 0), "hopeful": (1, 0), "empathetic": (1, 0),
    "surprised": (0, 1), "astonished": (0, 1), "nostalgic": (0, 0), "sentimental": (0, 0),
    "indifferent": (0, 0), "sleepy": (0, 0), "alert": (0, 1), "skeptical": (0, 0),
    "puzzled": (0, 1), "defiant": (0, 1),
    "angry": (-1, 1), "furious": (-1, 1), "enraged": (-1, 1), "irritated": (-1, 1),
    "annoyed": (-1, 1), "frustrated": (-1, 1), "resentful": (-1, 1), "hostile": (-1, 1),
    "indignant": (-1, 1), "outraged": (-1, 1), "vengeful": (-1, 1), "spiteful": (-1, 1),
    "contemptuous": (-1, 1), "disgusted": (-1, 1), "afraid": (-1, 1), "scared": (-1, 1),
    "terrified": (-1, 1), "panicked": (-1, 1), "anxious": (-1, 1), "nervous": (-1, 1),
    "worried": (-1, 1), "tense": (-1, 1), "stressed": (-1, 1), "overwhelmed": (-1, 1),
    "desperate": (-1, 1), "alarmed": (-1, 1), "horrified": (-1, 1), "shocked": (-1, 1),
    "paranoid": (-1, 1), "jealous": (-1, 1), "envious": (-1, 1), "restless": (-1, 1),
    "impatient": (-1, 1), "embarrassed": (-1, 1), "humiliated": (-1, 1),
    "sad": (-1, 0), "unhappy": (-1, 0), "depressed": (-1, 0), "gloomy": (-1, 0),
    "melancholy": (-1, 0), "heartbroken": (-1, 0), "miserable": (-1, 0), "lonely": (-1, 0),
    "listless": (-1, 0), "hurt": (-1, 0), "sullen": (-1, 0), "resigned": (-1, 0),
    "uneasy": (-1, 0), "troubled": (-1, 0), "self-conscious": (-1, 0), "ashamed": (-1, 0),
    "guilty": (-1, 0), "remorseful": (-1, 0), "regretful": (-1, 0), "vulnerable": (-1, 0),
    "bitter": (-1, 0), "bored": (-1, 0), "tired": (-1, 0), "weary": (-1, 0),
}


def rough_valence(emotion: str) -> float:
    return ROUGH_LABELS[emotion][0] if emotion in ROUGH_LABELS else math.nan


def rough_arousal(emotion: str) -> float:
    return ROUGH_LABELS[emotion][1] if emotion in ROUGH_LABELS else math.nan
