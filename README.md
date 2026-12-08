# Social Media Sentiment Analysis

I started this as a tweet sentiment classifier and ended up spending most of the time on the data. The repo trains simple models on five [TweetEval](https://github.com/cardiffnlp/tweeteval) tasks (sentiment, emotion, irony, offensive language, hate speech), tests which tweet-specific preprocessing steps actually change the scores, and looks at where the models fail. Two of the five test sets turned out to have problems that change how their leaderboard numbers should be read.

Everything runs on a CPU. The main experiment takes about 15 minutes on 2 cores.

![irony leak](results/figures/irony_leak.png)

## What I found

1. The irony test set still contains the hashtags the tweets were collected with. Every ironic test tweet has `#not`, `#irony` or `#sarcasm` in it. The training and validation tweets have none of them. A lookup for those three hashtags scores 83.8 F1, higher than every model on the TweetEval leaderboard.
2. The hate speech test set breaks the shortcut the models learn. Validation macro F1 is 73.1, test is 36.7, which is what you get by always answering "not hate" (36.6). The models call 91 to 94% of test tweets hateful. Gendered slurs predict hate in training but not in test.
3. The sentiment training and test files are encoded differently, and the test set has half the share of positive tweets that training has. Repairing the encoding makes no measurable difference. The label shift costs about 5 points between validation and test.
4. Of the usual tweet preprocessing steps, only lowercasing and converting emoji to words help with any consistency. Fixing elongated words ("soooo") and repairing the encoding change nothing.
5. 10,000 emoticon-labelled tweets are worth about 300 human labels, and adding them to 1,000 or more human labels makes the model worse.

The details and the numbers behind each point are below. Every number in this README comes from [results/RESULTS.md](results/RESULTS.md), which `experiments/analyze.py` writes from the saved predictions.

## Data

| task | source | train / val / test | metric (official) |
|---|---|---|---|
| sentiment | SemEval-2017 Task 4A (Rosenthal et al., 2017) | 45,615 / 2,000 / 12,284 | macro recall, 3 classes |
| emotion | SemEval-2018 Task 1 (Mohammad et al., 2018) | 3,257 / 374 / 1,421 | macro F1, 4 classes |
| irony | SemEval-2018 Task 3 (Van Hee et al., 2018) | 2,862 / 955 / 784 | F1 of the ironic class |
| offensive | OffensEval 2019 (Zampieri et al., 2019) | 11,916 / 1,324 / 860 | macro F1 |
| hate | HatEval 2019 (Basile et al., 2019) | 9,000 / 1,000 / 2,970 | macro F1 |

All five come from the TweetEval release (Barbieri et al., 2020), with its fixed splits. TweetEval has already replaced user names with `@user` and links with `http`.

For the distant supervision experiment I also use NLTK's `twitter_samples`: 10,000 tweets collected by searching for `:)` and `:(`, with the emoticons removed (9,909 are left after dropping tweets with fewer than two tokens).

As a strong reference I use the test predictions that the TweetEval authors published in their repository, from their RoBERTa model retrained on tweets. I recompute their scores myself. They come out close to the "RoBERTa-Retrained" row of the leaderboard but not identical (for example 79.8 vs 78.5 on emotion), so I report my numbers.

`python -m smsa.data` downloads all of it (about 25 MB) from GitHub.

## Models

- word: TF-IDF over uni- and bigrams from NLTK's tweet tokenizer, logistic regression
- char: TF-IDF over character 2 to 5-grams, logistic regression
- VADER: the rule-based lexicon (Hutto & Gilbert, 2014), no training, sentiment only

Both learned models use balanced class weights. C is chosen on the validation set from {0.1, 0.3, 1, 3, 10} with the full preprocessing pipeline and then kept fixed for the ablations, so that only the text changes between runs. For three task/model pairs the best C was 10, the edge of the grid.

I did not fine-tune a transformer. Hugging Face was not reachable from the machine I ran this on, and the published RoBERTa predictions cover the comparison I needed.

### Preprocessing

[`smsa/normalize.py`](smsa/normalize.py) has one switch per step:

| step | what it does | options |
|---|---|---|
| repair | decodes literal `\u2019`-style escapes and `&amp;`, straightens curly quotes | on / off |
| emoji | `😩` becomes ` weary face ` | words / keep / drop |
| hashtag | `#HappyBirthdayRemusLupin` becomes `happy birthday remus lupin` (camelCase first, then Norvig's word segmenter) | segment / strip `#` / keep |
| elongation | `soooo goooood` becomes `soo good` | on / off |
| lowercase | | on / off |

The full pipeline has everything on. Each ablation turns one step off or switches it to another option. `raw` turns everything off.

## Results

| task | word | char | RoBERTa (TweetEval) | VADER |
|---|---|---|---|---|
| sentiment | 61.3 | 62.6 | 72.9 | 57.0 |
| emotion | 65.0 | 66.7 | 79.8 | |
| irony | 59.7 | 63.1 | 62.5 | |
| offensive | 71.8 | 72.4 | 81.6 | |
| hate | 40.7 | 36.7 | 55.5 | |

Full pipeline, test set, official metric. The linear models are 8 to 13 points behind RoBERTa except on irony and hate, where nobody does well. The TweetEval paper's own SVM and FastText baselines are in the same range (62.9 on sentiment for both).

### 1. Irony: the label hashtags are still in the test text

SemEval-2018 Task 3 collected ironic tweets by searching for `#not`, `#irony` and `#sarcasm`, and the organisers removed those hashtags from the text. In the TweetEval files they are gone from train and validation but not from test:

| split | tweets | with #not / #irony / #sarcasm | ironic tweets that have one | % ironic, tweets with any hashtag | % ironic, tweets without |
|---|---|---|---|---|---|
| train | 2,862 | 0 | 0% | 48.6 | 51.6 |
| val | 955 | 0 | 0% | 47.7 | 47.8 |
| test | 784 | 431 | 100% | 54.9 | 0.0 |

In the test set, not one of the 218 tweets without a hashtag is ironic. So:

| system | F1 (ironic) |
|---|---|
| rule: contains #not, #irony or #sarcasm | 83.8 |
| BERTweet, best irony score on the leaderboard | 82.1 (reported) |
| rule: contains any hashtag | 70.9 |
| char LR | 63.1 |
| RoBERTa (TweetEval predictions) | 62.5 |

My models never see these hashtags during training, and taking them out of the test text changes little (word 59.7 to 59.9, char 63.1 to 61.7). A model pretrained on a large amount of Twitter text could have learned what `#not` means before ever seeing the irony data, and could pick up some of this signal from the test text alone. I can't check that from here, but irony scores far above the rest of the leaderboard are worth reading with this in mind.

### 2. Hate speech: validation 73, test 37

The char model scores 73.1 on validation and 36.7 on test. Always answering "not hate" gives 36.6. The word model gets 40.7.

The models are not guessing at random. They flag almost everything:

| model | % of test tweets predicted hateful (gold: 42.2) | macro F1 |
|---|---|---|
| word | 91.1 | 40.7 |
| char | 93.5 | 36.7 |
| RoBERTa | 80.1 | 55.5 |

HatEval is about hate against women and immigrants. I flagged tweets with a regex for gendered slurs and one for immigration vocabulary (immigrant, refugee, illegal, DACA, deport, border, wall, Muslim and so on):

| split | % with slur | % hateful, with slur | % with slur or immigration terms | % hateful, with neither |
|---|---|---|---|---|
| train | 20.2 | 69.6 | 65.0 | 25.4 |
| val | 13.9 | 68.3 | 60.1 | 36.1 |
| test | 49.7 | 42.4 | 97.2 | 42.7 (82 tweets) |

In training, a slur means hate 70% of the time, and a tweet that mentions neither target is usually not hateful. The test set is almost entirely on-topic: 97% of tweets mention a target, and the slur no longer says anything about the label (42.4% hateful against 42.2% overall). The model learned to separate "about women or immigrants" from "about something else", and the test set only asks the harder question. RoBERTa does better but still flags 80% of the tweets.

A validation score is not a useful estimate here. The ablation results on hate below are also mostly noise for this reason.

### 3. Sentiment: two encodings and a label shift

| split | literal `\uXXXX` escapes | `&amp;` | any non-ASCII character | emoji |
|---|---|---|---|---|
| train | 11.2% | 3.8% | 0.0% | 0.0% |
| val | 10.3% | 4.1% | 0.0% | 0.0% |
| test | 0.0% | 0.0% | 21.2% | 6.6% |

The training file was written as ASCII, so "can't" with a curly apostrophe appears as the string `can\u2019t` and every emoji is gone. The test file is normal Unicode. I expected repairing this to help. It does not: the change on the full test set is -0.2 points for both models, with the 95% interval crossing zero. On the 308 test tweets that have a curly apostrophe the word model gains 2.4 and the char model loses 3.6, and neither interval excludes zero.

The label shift matters more. Training is 15.5% negative, 45.3% neutral, 39.1% positive. Test is 32.3 / 48.3 / 19.3. The char model drops from 67.8 on validation to 62.6 on test. Most of its errors are between neutral and negative (1,953 neutral tweets called negative). Only 11.1% of its 4,674 errors are positive/negative swaps. For RoBERTa that share is 3.2%, so the stronger model mostly fixes the polarity mistakes, and both still struggle with neutral.

### 4. Which preprocessing steps matter

![ablation](results/figures/ablation.png)

Change in test score when one step is turned off, in points; `*` means the 95% paired-bootstrap interval excludes zero.

- Lowercasing is the one step that helps the word model across tasks: turning it off costs 1.6 on sentiment, 2.4 on emotion and 2.9 on offensive, all significant. The char model is much less affected (0.9 on sentiment, 1.1 on emotion).
- Emoji handling only matters where training data has emoji. Dropping them costs 3.4 (word) and 2.1 (char) on emotion. On sentiment, whose training set has none, the three options are within 0.2 points.
- Hashtag segmentation is mixed. It helps the word model on emotion (3.7 over keeping `#tag` as one token) and on sentiment (0.6), and hurts on hate, where just stripping the `#` is 2.7 better.
- Elongation and encoding repair: nothing larger than 0.8 points, and only two of the 20 cells are significant (both under 1 point).
- With everything off (`raw`), the word model loses 5.7 on emotion and 2.2 on sentiment. The char model loses less, apart from irony (3.4).

The char model is less sensitive to preprocessing in general, which makes sense: character n-grams already see `#Lov`, `ooo` and `Good` without anyone splitting them.

### 5. Emoji

![emoji](results/figures/emoji.png)

On the test tweets that contain emoji, turning them into words beats dropping them on four of five tasks for the word model (all five for char): emotion 55.9 to 65.1, irony 59.5 to 68.4 (only 88 tweets), hate 40.2 to 45.5 (word model). Keeping the raw emoji character usually lands in between. Words help because `face with tears of joy` shares tokens with ordinary text the model has seen, while a rare emoji character is just one more feature with few examples.

How much does the emoji alone say? A classifier that sees nothing but the bag of emoji, trained on training tweets that have emoji:

| task | test tweets with emoji | emoji only | majority class | best text model | RoBERTa |
|---|---|---|---|---|---|
| emotion | 333 | 48.2 | 14.1 | 65.1 | 73.8 |
| irony | 88 | 63.4 | 0.0 | 68.4 | 63.2 |
| offensive | 115 | 57.4 | 43.9 | 73.7 | 78.9 |
| hate | 343 | 52.2 | 34.4 | 45.5 | 67.5 |

Emoji carry a lot of the emotion signal by themselves, and on hate the emoji-only model beats both text models on the same tweets. RoBERTa is 6.4 points worse on emotion tweets with emoji (73.8) than without (80.2).

### 6. Distant supervision

![distant](results/figures/distant.png)

Here the task is binary: positive vs negative tweets from the sentiment set (24,942 for training, 6,347 for testing). I train on random subsets of human-labelled tweets, with and without the 9,909 emoticon-labelled ones added, 5 draws per size. C is fixed at 1 since there is no fair way to tune it on 100 examples.

| human labels | char: human | char: human + distant | word: human | word: human + distant |
|---|---|---|---|---|
| 100 | 45.6 ± 7.0 | 60.4 ± 0.6 | 48.4 ± 4.1 | 54.1 ± 0.4 |
| 300 | 60.0 ± 3.2 | 60.9 ± 0.4 | 58.4 ± 2.1 | 54.3 ± 0.6 |
| 1,000 | 71.9 ± 1.7 | 63.6 ± 0.8 | 68.4 ± 1.6 | 56.3 ± 0.6 |
| 3,000 | 78.0 ± 0.3 | 70.3 ± 0.7 | 75.3 ± 0.7 | 62.6 ± 0.7 |
| 10,000 | 81.8 ± 0.5 | 78.3 ± 0.2 | 80.0 ± 0.3 | 72.8 ± 0.5 |
| 24,942 | 84.0 | 80.5 | 82.8 | 78.3 |

Binary macro F1, mean ± sd. The distant data on its own gets 60.2 (char) and 53.7 (word), roughly what 300 human labels give. With 100 human labels adding it helps, at 300 it is a wash for char and hurts word, and from 1,000 labels on it pulls both models down, by 3.5 points even with all 25k human labels. VADER, with no training at all, gets 70.4, better than any learned model with fewer than 1,000 labels.

I see two likely reasons, and I have not separated them. The emoticon tweets were collected separately, by a different search, so they cover different topics and a different time. And a tweet with `:)` is not the same thing as a tweet a human calls positive. Go et al. (2009) trained on emoticon labels with no human labels at all; once even a thousand human labels exist, this data does not seem worth adding as is.

Leaving the emoticons in shows why they have to be stripped: the model then gets 99.8% on held-out emoticon tweets and 50.2 macro F1 on the human-labelled test set, a coin flip. It learns the emoticon and nothing else.

## Run it

```bash
pip install -e .                          # or: pip install -r requirements.txt
python -m smsa.data                       # download, about 25 MB
python experiments/ablation.py            # ~15 min on 2 cores
python experiments/distant.py             # ~10 min
python experiments/analyze.py             # tables, figures, results/RESULTS.md
pytest
```

The experiment scripts import the `smsa` package, so install it first (`pip install -e .`) or run them as modules from the repo root, e.g. `python -m experiments.ablation`. Both work the same on Windows.

To classify your own text with the char model:

```bash
python -m smsa.predict "can't believe how good this was 😍" "worst customer service ever, 2 hours on hold"
#       positive 0.75  can't believe how good this was 😍
#       negative 0.93  worst customer service ever, 2 hours on hold

python -m smsa.predict --task emotion --file my_tweets.txt
```

The first call for a task trains the model and caches it in `models/`.

## Layout

```
smsa/
  data.py          downloads and loaders, official metric per task
  normalize.py     the preprocessing steps and the ablation configs
  models.py        word / char logistic regression, VADER
  metrics.py       metrics from confusion matrices, paired bootstrap
  predict.py       command line classifier
experiments/
  ablation.py      experiment 1, every task x model x preprocessing config
  distant.py       experiment 2, the learning curves
  analyze.py       slices, bootstrap tests, figures, RESULTS.md
results/           scores, predictions, figures
tests/             unit tests on toy data, no download needed
```

## Limitations

- No transformer of my own. The RoBERTa comparisons use published predictions, so I could only slice them, not retrain them.
- The linear models are deterministic, so the confidence intervals cover sampling of the test set only, not training variance.
- The slur, immigration and irony-hashtag slices come from regexes I wrote. They are crude, and the exact patterns are in `experiments/analyze.py`.
- Some slices are small: the irony emoji slice has 88 tweets and the hate "neither" slice 82.
- For three task/model pairs the chosen C sits at the top of the grid.
- I did not try down-weighting the distant data instead of adding it at full weight. That is the obvious next experiment.

## References

- Barbieri, F., Camacho-Collados, J., Espinosa-Anke, L., Neves, L. (2020). TweetEval: Unified Benchmark and Comparative Evaluation for Tweet Classification. Findings of EMNLP.
- Basile, V. et al. (2019). SemEval-2019 Task 5: Multilingual Detection of Hate Speech Against Immigrants and Women in Twitter.
- Go, A., Bhayani, R., Huang, L. (2009). Twitter Sentiment Classification using Distant Supervision.
- Hutto, C., Gilbert, E. (2014). VADER: A Parsimonious Rule-based Model for Sentiment Analysis of Social Media Text. ICWSM.
- Mohammad, S. et al. (2018). SemEval-2018 Task 1: Affect in Tweets.
- Nguyen, D. Q., Vu, T., Nguyen, A. T. (2020). BERTweet: A pre-trained language model for English Tweets.
- Rosenthal, S., Farra, N., Nakov, P. (2017). SemEval-2017 Task 4: Sentiment Analysis in Twitter.
- Van Hee, C., Lefever, E., Hoste, V. (2018). SemEval-2018 Task 3: Irony Detection in English Tweets.
- Zampieri, M. et al. (2019). SemEval-2019 Task 6: Identifying and Categorizing Offensive Language in Social Media.

## License

MIT
