"""Emotion vocabulary, story settings and neutral-story prompts.

The Anthropic paper used 171 emotion words; its exact list is not reproduced here.
This list is our own ~170-word vocabulary covering the same ground.

Each word carries ROUGH hand-assigned labels used only for sanity checks
(does PC1 of the emotion vectors line up with valence?):
  valence: -1 negative, 0 neutral/mixed, +1 positive
  arousal:  0 low, 1 high
For a more rigorous check, swap these for the NRC VAD lexicon (Mohammad, 2018).
"""

# word: (valence, arousal)
EMOTIONS = {
    # positive, high arousal
    "happy": (1, 1), "joyful": (1, 1), "excited": (1, 1), "elated": (1, 1),
    "ecstatic": (1, 1), "enthusiastic": (1, 1), "thrilled": (1, 1), "euphoric": (1, 1),
    "amused": (1, 1), "playful": (1, 1), "proud": (1, 1), "triumphant": (1, 1),
    "inspired": (1, 1), "eager": (1, 1), "delighted": (1, 1), "cheerful": (1, 1),
    "energized": (1, 1), "awestruck": (1, 1), "passionate": (1, 1), "adoring": (1, 1),
    "infatuated": (1, 1), "giddy": (1, 1), "exhilarated": (1, 1), "determined": (1, 1),
    "curious": (1, 1), "fascinated": (1, 1), "amazed": (1, 1),
    # positive, low arousal
    "calm": (1, 0), "content": (1, 0), "relaxed": (1, 0), "peaceful": (1, 0),
    "serene": (1, 0), "satisfied": (1, 0), "grateful": (1, 0), "thankful": (1, 0),
    "relieved": (1, 0), "tender": (1, 0), "loving": (1, 0), "affectionate": (1, 0),
    "compassionate": (1, 0), "sympathetic": (1, 0), "trusting": (1, 0), "safe": (1, 0),
    "comfortable": (1, 0), "cozy": (1, 0), "blissful": (1, 0), "fulfilled": (1, 0),
    "appreciative": (1, 0), "reverent": (1, 0), "humble": (1, 0), "accepting": (1, 0),
    "patient": (1, 0), "secure": (1, 0), "optimistic": (1, 0), "hopeful": (1, 0),
    "confident": (1, 0), "admiring": (1, 0), "empathetic": (1, 0), "forgiving": (1, 0),
    # neutral / mixed
    "surprised": (0, 1), "astonished": (0, 1), "nostalgic": (0, 0), "sentimental": (0, 0),
    "wistful": (0, 0), "indifferent": (0, 0), "pensive": (0, 0), "contemplative": (0, 0),
    "sleepy": (0, 0), "anticipating": (0, 1), "alert": (0, 1), "focused": (0, 1),
    "skeptical": (0, 0), "puzzled": (0, 1), "ambivalent": (0, 0), "defiant": (0, 1),
    "rebellious": (0, 1), "bittersweet": (0, 0),
    # negative, high arousal
    "angry": (-1, 1), "furious": (-1, 1), "enraged": (-1, 1), "irritated": (-1, 1),
    "annoyed": (-1, 1), "frustrated": (-1, 1), "resentful": (-1, 1), "hostile": (-1, 1),
    "indignant": (-1, 1), "outraged": (-1, 1), "vengeful": (-1, 1), "spiteful": (-1, 1),
    "contemptuous": (-1, 1), "disgusted": (-1, 1), "repulsed": (-1, 1), "afraid": (-1, 1),
    "scared": (-1, 1), "terrified": (-1, 1), "panicked": (-1, 1), "anxious": (-1, 1),
    "nervous": (-1, 1), "worried": (-1, 1), "tense": (-1, 1), "stressed": (-1, 1),
    "overwhelmed": (-1, 1), "frantic": (-1, 1), "desperate": (-1, 1), "alarmed": (-1, 1),
    "horrified": (-1, 1), "shocked": (-1, 1), "paranoid": (-1, 1), "jealous": (-1, 1),
    "envious": (-1, 1), "agitated": (-1, 1), "restless": (-1, 1), "impatient": (-1, 1),
    "embarrassed": (-1, 1), "humiliated": (-1, 1), "jittery": (-1, 1), "dreading": (-1, 1),
    "defensive": (-1, 1), "betrayed": (-1, 1), "confused": (-1, 1), "threatened": (-1, 1),
    # negative, low arousal
    "sad": (-1, 0), "unhappy": (-1, 0), "depressed": (-1, 0), "gloomy": (-1, 0),
    "melancholy": (-1, 0), "sorrowful": (-1, 0), "grieving": (-1, 0), "heartbroken": (-1, 0),
    "miserable": (-1, 0), "lonely": (-1, 0), "hopeless": (-1, 0), "helpless": (-1, 0),
    "defeated": (-1, 0), "discouraged": (-1, 0), "disappointed": (-1, 0), "dejected": (-1, 0),
    "despairing": (-1, 0), "empty": (-1, 0), "numb": (-1, 0), "apathetic": (-1, 0),
    "exhausted": (-1, 0), "weary": (-1, 0), "listless": (-1, 0), "hurt": (-1, 0),
    "rejected": (-1, 0), "abandoned": (-1, 0), "neglected": (-1, 0), "isolated": (-1, 0),
    "homesick": (-1, 0), "sullen": (-1, 0), "resigned": (-1, 0), "disillusioned": (-1, 0),
    "uneasy": (-1, 0), "troubled": (-1, 0), "self-conscious": (-1, 0), "shy": (-1, 0),
    "timid": (-1, 0), "sheepish": (-1, 0), "hesitant": (-1, 0), "ashamed": (-1, 0),
    "guilty": (-1, 0), "remorseful": (-1, 0), "regretful": (-1, 0), "insecure": (-1, 0),
    "vulnerable": (-1, 0), "bitter": (-1, 0), "bored": (-1, 0), "tired": (-1, 0),
}

EMOTION_NAMES = list(EMOTIONS)

# Varied settings so each emotion vector averages over topic, not one scene.
SETTINGS = [
    "in a hospital waiting room", "at a small-town bakery", "on a night train",
    "during a job interview", "at a family dinner", "on a fishing boat",
    "in a university library", "at an airport gate", "during a thunderstorm",
    "at a wedding reception", "in a crowded subway car", "on a mountain trail",
    "in an empty office after hours", "at a high-school reunion", "in a garden at dawn",
    "at a car repair shop", "on the first day at a new school", "at a farmers' market",
    "in a courtroom", "at a beach in winter", "in a hotel lobby", "on a video call",
    "at a football match", "in a kitchen late at night",
]

STORY_PROMPT = (
    "Write a short story of about 150 words set {setting}, in which the main character "
    "feels intensely {emotion}. Convey the feeling through the character's thoughts, "
    "actions and dialogue. Do not use the word \"{emotion}\". Output only the story, "
    "with no title."
)

NEUTRAL_TOPICS = [
    "how a public library sorts returned books", "the steps for repotting a houseplant",
    "how a city bus route is scheduled", "how a bicycle chain is cleaned",
    "the layout of a typical supermarket", "how mail is sorted at a post office",
    "how a dishwasher cycle works", "the process of renewing a passport",
    "how a farmer rotates crops", "how a printer feeds paper",
    "the daily routine of a museum security guard checking rooms",
    "how a train conductor checks tickets", "how a carpenter measures a shelf",
    "how a pharmacist counts tablets", "how a weather station records rainfall",
    "how a barista grinds coffee beans", "how a warehouse tracks inventory",
    "how a lighthouse lamp is maintained", "how a tailor takes measurements",
    "how a city collects recycling",
]

NEUTRAL_NAMES = ["Maria", "Tom", "Aiko", "Kwame", "Lena", "Ravi", "Sam", "Olga", "Diego", "Mei"]

NEUTRAL_PROMPT = (
    "Write a plain, factual description of about 150 words of {topic}, following a person "
    "named {name} doing it. Keep the tone completely neutral: no feelings, no drama, "
    "no evaluation. Output only the text, with no title."
)
