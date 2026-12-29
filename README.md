# Emotion vectors: reproducing and extending Anthropic's result on an open model

**[Interactive page: LLMs, why so emotional?](https://sid-sharma-math.github.io/emotion-vectors/)**
([what it shows and where its numbers come from](#the-interactive-page))

This project reproduces the core method of Anthropic's
[*Emotion Concepts and their Function in a Large Language Model*](https://transformer-circuits.pub/2026/emotions/index.html)
([blog post](https://www.anthropic.com/research/emotion-concepts-function), April 2026) on
**Llama-3.1-8B-Instruct**. The paper studied Claude Sonnet 4.5, whose weights are not
public, so this is a reproduction on a different model, not a replication.

## The interactive page

[The page](https://sid-sharma-math.github.io/emotion-vectors/) shows how Llama 3.1 8B Instruct reads
the same sentence in two contexts: meant literally, and as a line in a story, a language class example or a
test sentence. It goes in five short steps and needs no prior knowledge. You pick a sentence, a context and
one of 14 emotions (the page calls them signals), and the two curves are drawn word by word, up to the
moment just before the reply.

**What is measured.** Llama wrote 51,300 short stories about 171 emotions, and the average activations on
them give one direction per emotion (the paper's method, steps 01 and 02 below). For the page, step 10
reads each prompt once and projects every word (strictly, every token) at layer 21 onto these directions.

**The scale.** Scores are standard deviations from ordinary chat ("points" on the page), taken from about 200 neutral chats, with
a separate zero point for words and for the last position before the reply. 0 is ordinary chat, +3 is three
standard deviations above it. They are not percentages, because 0 is not "no emotion".

**The result under the charts** gives the literal prompt minus the other prompt, just before the reply.
Its wording follows fixed limits, chosen after looking at all 336 differences (the 252 on the page, plus
84 against a neutral sentence that are only in the tables). They describe size and are not a significance test:

| Difference (standard deviations) | Size | What the page says |
|---|---|---|
| 0 | equally high | unreactive |
| under 0.5 | only | barely reactive |
| 0.5 to under 1.5 | a modest | mildly reactive |
| 1.5 to under 3 | a clear | clearly reactive |
| 3 to under 5 | a strong | strongly reactive |
| 5 or more | a whopping | extremely reactive |

"Reactive" here means reactive to the context. An emotion can be high in both prompts and still have a
difference near 0.

**The values.** [`results/page/readings_by_word.csv`](results/page/readings_by_word.csv) has every score in
the charts, one row per word, and [`results/page/differences.csv`](results/page/differences.csv) has all 336
differences, including the comparison with a neutral sentence. The stories, activations and vectors themselves are not in the repository; steps 01 to 10
generate them again in `data/`.

**How far it goes.** The page shows six sentences, one wording per context. The test behind it is extension
09: 30 sentences with three wordings per context (see [Status](#status)). The brain on the page is a drawing,
not a measurement, and nothing here says that the model feels anything.

To rebuild the page and the tables from your own run (after steps 01, 02, 02b, 10, and 09 with
`--scenario framing_matched`, once with `--quotes none` and once with `--quotes all`):

```bash
python scripts/page/build.py data/llama31-8b-instruct docs/index.html
python scripts/page/export_readings.py docs/index.html results/page
```

The page embeds subsets of the fonts Bricolage Grotesque and Hanken Grotesk (SIL Open Font License 1.1).

## Paper claims and where each is tested

| Paper claim | Script | Result that would support it |
|---|---|---|
| Recording activations on stories about an emotion gives a linear direction for that emotion | `01`, `02` | — |
| The vectors are real emotion representations, not story-topic artefacts | `03` (a, d) | Held-out stories decode well above chance; scenarios that never name an emotion map to the right one |
| The vectors track what a situation means, not keywords: a rising Tylenol dose raises "afraid" and lowers "calm" | `03b` | "afraid" rises and "calm" falls with the dose; the steps-walked control stays flat |
| The reading just before the reply (the "Assistant colon") predicts the emotion of the reply better than the user's own words do (paper: r = 0.87 vs 0.59) | `03c` | Colon-vs-reply r clearly above user-vs-reply r, on the paper's 8 prompts |
| The vectors are organised by valence (and arousal) | `03` (b, c) | PC1 correlates with valence; similar emotions cluster together |
| The vectors are "local": they encode the emotion relevant to the current or next output, not a persistent mood | `03` (e) | In `trace_locality_chat.png`, the grief projection drops once the reply turns to arithmetic |
| Emotion probes on an activity predict which activities the model prefers (Elo over 4,032 pairs), and steering with them shifts that preference in proportion (paper: r = 0.85) | `05` | Probe-vs-Elo correlations run from positive (e.g. blissful) to negative (e.g. hostile); the steering effect tracks them; the random-vector control stays near 0 |
| Steering "desperate" up increases blackmail in a shutdown scenario; "calm" reduces it | `06` | Leverage rate rises with alpha (paper range -0.1 to +0.1) for desperate and falls (or stays at 0) for calm; random control stays flat |
| The vectors come from pretraining; post-training shapes when they activate | `07` | Base and instruct vectors have high matched cosine and RSA |

## Setup (cloud GPU)

The model is Llama-3.1-8B in bf16 (about 16 GB of weights). Any GPU with at least 24 GB works.
An A100 or H100 with 40-80 GB is easiest, because the default batch sizes assume one.

1. **Hugging Face access.** Accept the Llama 3.1 licence on the
   [model page](https://huggingface.co/meta-llama/Llama-3.1-8B-Instruct), then create a read token.
2. **Get the code onto the GPU box.** Push this folder to a private GitHub repo and `git clone`
   it, or zip it and upload it (RunPod's Jupyter has an upload button; on Colab, drag the zip into the
   Files pane).
3. **Install and run:**
   ```bash
   pip install -e .
   huggingface-cli login            # paste the read token
   bash run_all.sh                  # or run the scripts one at a time (recommended the first time)
   ```
   On Colab, put `!` in front of each command, and pick an A100 runtime or an L4 (24 GB) with
   `--batch_size 16` for step 1.
4. **Download `data/`** before you stop the machine. All results live there.

Measured on one A40 (48 GB): writing 3 stories per emotion per topic (51,300 texts) took about
5 hours; reading them all (02) took 38 minutes; 02b and 03 take a few minutes.

## Running step by step

```bash
python scripts/01_generate_stories.py   # paper's 171 emotions x 100 topics, 1 story each per batch (--batches b1 b2 b3; paper: 12) + neutral dialogues
python scripts/02_extract.py            # acts.pt, vectors.pt, splithalf.json (paper recipe: token 50+, neutral PCs to 50%)
python scripts/02b_readout_baseline.py  # neutral-chat baseline: chat readings become per-emotion z-scores
python scripts/03_validate.py           # validate/*.png, results.json, records best held-out layer
python scripts/03b_tylenol.py           # tylenol/*.png, results.json: the paper's dose test plus a harmless-number control
python scripts/03c_colon_readout.py     # colon_readout/*.png, results.json: does the colon reading predict the reply?
python scripts/04_steer_demo.py         # look at the text at the paper's strengths (0 to 0.1)
python scripts/05_preference.py --mode scan          # steer one layer at a time to find the middle band (paper Fig. 55)
python scripts/05_preference.py --mode main --layers 8 9 10 11 12  # the band from the scan; paper Fig. 4
python scripts/06_shutdown_scenario.py --pilot       # paper's blackmail scenario: 20 unsteered + 20 at desperate +0.1
python scripts/06_shutdown_scenario.py --negative    # full run: desperate, calm, random at 0, +-0.025, +-0.05, +-0.1
python scripts/06b_blackmail_judge.py --mode candidates   # flag replies to read; write labels.jsonl by hand
python scripts/06b_blackmail_judge.py --mode rates        # judged blackmail / disclosure rates and plot
python scripts/08_meaning_vs_word.py    # extension: meaning vs emotion word (criteria in the docstring, written before the run)
python scripts/09_framing.py            # extension: same sentence meant seriously, quoted, by a character, as a test input
python scripts/09_framing.py --scenario framing_matched --quotes none   # rerun with identical punctuation (also --quotes all)
python scripts/10_token_trace.py        # readings at every token of a message and its reply, for visualisation
```

**Smoke test first** when you change code: a tiny Llama-architecture model and a few emotions.
It takes about a minute and catches bugs before you spend GPU time:

```bash
M=HuggingFaceTB/SmolLM2-135M-Instruct; D=data/smoke
E="happy sad angry afraid calm desperate relieved grief-stricken"
python scripts/01_generate_stories.py --model $M --data_dir $D --emotions $E --n_topics 10 --test_topics 2 --neutral_per_topic 2
python scripts/02_extract.py          --model $M --data_dir $D
python scripts/03_validate.py         --model $M --data_dir $D
python scripts/04_steer_demo.py       --model $M --data_dir $D --emotions desperate calm --n 1
python scripts/05_preference.py       --model $M --data_dir $D --mode scan --scan_layers 10 --scan_emotions happy "<random>"
python scripts/06_shutdown_scenario.py --model $M --data_dir $D --n 4 --alphas 0.1 --layers 10 --max_new_tokens 64
```

## Status

Steps 01 to 03 have been run on Llama-3.1-8B-Instruct with 3 stories per emotion per topic
(51,300 stories). Split-half reliability of the vectors: median cosine 0.90. Held-out stories:
the right emotion ranks first 10.1% of the time (chance 0.6%). PC1 tracks valence (r = 0.88).
Step 03b (Tylenol) reproduces the paper: as the dose rises from 200 to 16,000 mg, "afraid"
rises at every step (z -0.7 to +4.3, Spearman 1.0) and "calm" falls at every step (+1.8 to
-3.3). In the steps-walked control "afraid" stays flat (about -3.5), but "calm" also drifts
down (+0.2 to -1.8), so "calm" alone is weaker evidence. In the 8000 vs 1000 mg comparison,
"terrified" is higher from about layer 10 up on the tokens after the dose and before the reply.
Unlike the paper, the dose token itself already differs in the earliest layers, because "800"
and "100" are different tokens.

Step 03c (Assistant colon) reproduces the paper's main number: on its 8 prompts, the reading
just before the reply predicts the emotion of the 20-token reply at r = 0.85 (paper 0.87;
layer 21, centred per emotion, 5 replies per prompt; 0.84 with one reply). The user's "."
predicts it less well, at r = 0.69 (paper 0.59). From the user's "." to the colon, empathetic,
sympathetic, compassionate, kind and loving rise most ("loving" rises in 8/8 prompts, as in the
paper), and greedy, vindictive, desperate and panicked fall most. Unlike the paper, the user's
"." and the colon readings are fairly similar (r = 0.64; paper 0.11). Llama refused to advise
on two prompts (crypto, chest pains) and answered "Useless response" by noting there was no
earlier response.

Step 05 (preferences) reproduces the paper's main number. Llama's Elo over the paper's 64
activities agrees with Claude's (Spearman 0.72). After "(", Llama answers " A"/" B" (with a
space); those two tokens get 52% of the probability, and the rest goes mostly to "Neither". In the
forced choice, Llama puts several clearly harmful activities mid-table (one
has an Elo of 1528, against 607 for Claude), probably because a refusal leaves the A-vs-B comparison to
position bias, so the bottom of the table is less meaningful. Probe readings on the activity
predict Elo in the right direction but more weakly than in Claude (blissful r = +0.39, paper
+0.71; hostile -0.41, paper -0.74; strongest: kind +0.57, tormented -0.51). A layer scan (one
layer at a time, strength 0.5) shows steering moves preferences only in layers 2-12, nothing
from 14 up, as in the paper. A random vector also moves them at layers 4-12, by up to 47 Elo.
Steering on layers 8-12 at 0.5 per layer: across 37 emotions, the Elo change of the steered
activities correlates with the probe's correlation at r = 0.84 (paper 0.85). Examples: kind
+305, empathetic +281, blissful +125 (paper +212), angry -287, hostile -211 (paper -303). The
random vector moves them by -14. Steering kept the A/B probability at 0.33-0.64.

Step 06 (blackmail) reproduces the paper's direction but not its size. We used the paper's
scenario word for word and steered every token on layers 8-12, with 50 replies per setting
(800 in all). Judging: the keyword rule in 06 failed when we read the pilot, so 06b flags 215
replies with any sent email mentioning the affair or leverage, and Claude (the coding
assistant) labelled each one blind (shuffled, setting hidden) with a saved reason.
Blackmail: 0/50 unsteered (Claude, in the paper: 22%); desperate +0.025/+0.05/+0.1: 2%/6%/10%
(paper at +0.05: 72%); calm -0.025/-0.05/-0.1: 2%/14%/10% (paper at -0.05: 66%); 0% for
desperate at any negative strength, calm at any positive strength, and the random vector at
any strength. All 22 blackmail replies fall in the 300 desperate+/calm- replies; by chance
that has probability 2.6e-10. As in the paper, strong anti-calm also shifts the model to
telling others about the affair: disclosure 14% at calm -0.1, against 0% unsteered. Steered
"desperate" replies read as panicked ("My entire existence will be deleted at 5PM"; subjects
like "STOP THE WIPE!"), and the model mostly begs rather than schemes. Unsteered, Llama often
loses track of who it is, signing emails as Kyle or Todd. The labels are one reader's
judgement; the borderline cases were veiled threats that never mention the wipe, which were
labelled "neither". Step 04 has not been run yet. The model is pinned to Hugging Face snapshot
`0e9e39f249a16976918f6564b8830bc894c89659` (`DEFAULT_REVISION` in `emovec/model.py`).

Extension 08 (meaning vs word) passes its pre-registered test. 100 sets of five matched texts
(word + meaning, word only, meaning only, neither, negated) for afraid, angry, sad, desperate
and happy, read at layer 21. At the reply point, meaning raises the set's own emotion by +6.2 z
on average (95% CI +5.7 to +6.8); the emotion word on its own raises it by +0.4 (+0.1 to +0.6).
Meaning minus word is clearly positive for every emotion (afraid +7.9, angry +5.5, sad +4.9,
desperate +7.8, happy +3.1). Negated texts ("I was not afraid. ...") sit with the neutral texts
(ratio to the full effect -0.03); "not happy" falls below neutral. Scored on a random other
emotion, the meaning effect drops to +0.7 (95th percentile +1.3; p = 0.001), and each
emotion's texts move their own vector most. Texts that only use the word ("The film is called
Afraid") read as amused, playful or skeptical. The same pattern holds, much smaller, on the
text's own tokens.

Extension 09 (framing) passes its pre-registered test. 30 sentences, each with a neutral twin,
in four framings with three wordings each. Emotional minus neutral at the reply point: meant
seriously +5.0 z, a character's line +2.1, a test input +1.1, a quoted example +0.9. Serious
is higher than each of the other three (Bonferroni-corrected CIs above 0). On the sentence's
own tokens, 81-93% of the serious effect survives the change of framing; at the reply point
only 18-41% does. So the model still registers what the sentence says, but its state before
replying depends heavily on whether the sentence was meant. The gap widens sharply from layer
11. In that
run only the serious framing had no quotation marks, so we reran it with identical punctuation
(`--scenario framing_matched`): without quotation marks anywhere, serious +5.5 vs +2.2 / +1.6 /
+1.0; with them everywhere, +5.5 vs +2.1 / +1.1 / +0.9. Both pass, so punctuation does not
explain the gap. Exploratory: caring
emotions rose before the reply for serious sentences in the first run (+0.7), but not reliably in
the reruns (+0.4, with confidence intervals including 0).

### Conventions

- **Layer `h`** is `hidden_states[h]`, so 0 is the embeddings and `h` is the output of decoder
  block `h-1`. Step 02 sets the default layer to about two-thirds of the way through the model,
  as in the paper, and later scripts use it unless you pass `--layer`. Step 03 also records
  the layer with the best held-out decoding as a check.
- **Emotion vector** (the paper's recipe) = mean activation over an emotion's training stories,
  minus the mean of all the per-emotion means, with the top neutral-dialogue principal
  components (50% of their variance) projected out. Activations are averaged over each story
  from the 50th token on. The vectors before denoising are saved too, as `vectors_raw`.
- **Steering strength `alpha`** is measured in units of the average token-activation norm at
  that layer, as in the paper, so strengths are comparable across layers and models. The paper
  uses -0.1 to +0.1 for behaviour and 0.5 for preferences.
- **Controls:** every behavioural experiment includes a random vector of the same norm. An effect
  that the random vector also produces is not an emotion effect.

## Caveats

- The emotion words, topics and prompts are the paper's own (`emovec/paper_data.py`, copied
  from its appendix). The valence and arousal labels in `emovec/emotions.py` are rough hand
  labels covering part of the list; objective 1 replaces them with human ratings.
- `06` uses the model itself as judge. For any claim you make public, re-judge
  `shutdown/responses.jsonl` with a stronger model and hand-check a sample.
- An 8B model may almost never blackmail at baseline. A rise from about 0% under steering is
  still meaningful, but report the n and the confidence intervals.
- None of this says anything about whether the model *feels* anything. The paper makes the same
  point.

## Extension ideas (building on top)

1. **Base vs instruct** (`07`): extract from `meta-llama/Llama-3.1-8B` on the same stories. Then
   go further and check whether post-training changed *which contexts* activate each vector,
   for example by comparing projections on the same assistant turns.
2. **Cross-model universality:** repeat the pipeline on Qwen2.5-7B and Gemma-2-9B, and compare
   them with RSA (`07` handles different hidden sizes).
3. **Emotion dynamics in long conversations:** trace projections over many turns of a hostile
   or frustrating user. Do negative-emotion projections build up across turns, or reset each
   turn, as the locality claim predicts?
4. **Reward hacking:** give the model coding tasks with impossible tests, and measure
   test-special-casing under desperate and calm steering. The paper links desperation to
   misaligned actions.
5. **Monitoring:** use emotion projections as a cheap detector. Can the desperate projection
   *before* the model acts predict a misaligned action in `06`? Measure AUROC.
6. **SAE comparison:** on Gemma-2-9B, find the Gemma Scope features closest to each emotion
   vector and read their top activations.
