## Add your solutions to the tasks, screenshots and observations in this file.

All results below come from real runs in the Codespace on 11.12.2026 (Rasa 3.6, spaCy `en_core_web_md` 3.4.1, NLTK VADER). Scores were read from the NLU output of the trained model (`rasa shell nlu` shows the same values).

## Task 3: Chatting with the original bot

| Utterance | Intent (conf.) | Sentiment (conf.) | Bot reply | Match? |
|---|---|---|---|---|
| I am great | mood_user (0.88) | pos (0.80) | "Great, carry on!" | yes |
| I am sad | mood_user (0.86) | neg (0.76) | "Here is something to cheer you up:" + picture | yes |
| I am not sure | mood_user (0.73) | neu (0.51) | "Well, it's nice to meet you!" | yes |
| I am fine | mood_user (0.83) | pos (0.64) | "Great, carry on!" | yes |
| could have been better | mood_user (0.64) | neu (0.51) | "Well, it's nice to meet you!" | debatable, it is mildly negative |
| I was very happy with my stay! | mood_user (0.76) | **neu (0.54)** | "Well, it's nice to meet you!" | **no**, clearly positive |
| WiFi was very slow. | feedback (0.36) | **neu (1.00)** | - | **no**, clearly negative |
| The WiFi was terribly slow and nobody helped me. | mood_user (0.35) | **neu (0.69)** | "Well, it's nice to meet you!", then "Did that help you?" | **no** |
| The staff was really friendly and the pool was amazing! | mood_user (0.30) | **neu (0.51)** | "Well, it's nice to meet you!", then "Did that help you?" | **no** |
| good morning (greeting) | greet (0.48) | pos (0.74) | "Hey! How are you?" | - |

TODO: screenshot

### Did the response match the sentiment? What would we change?

Short utterances work, longer ones do not. The component takes the largest of VADER's `neg`, `neu` and `pos` values and discards `compound`. Those three values are the *shares* of negative, neutral and positive words, so in any longer sentence the neutral words win: "I was very happy with my stay!" is 54 % neutral words and is labelled `neu` although it is clearly positive. A second problem is the lexicon: "slow" is not a VADER word, so "WiFi was very slow." is 100 % neutral.

Changes made (see Task 5):
1. Label with `compound` (>= 0.05 positive, <= -0.05 negative, otherwise neutral, the thresholds recommended by the VADER authors).
2. Add a few hotel words to the lexicon (`slow`, `limited`, `delicious`).

Before and after on the same phrases (`python -m components.sentiment`):

| Utterance | Before | After |
|---|---|---|
| I was very happy with my stay! | neu (0.54) | pos (0.46) |
| WiFi was very slow. | neu (1.00) | neg (0.48) |
| Vegetarian breakfast was very limited. | neu (0.65) | neg (0.36) |
| It was a horrible experience for me. I will never recommend this hotel! | neu (0.60) | neg (0.40) |
| The food was great but the WiFi was slow. | neu (0.76) | neg (0.25) |
| I stayed for two nights. | neu (1.00) | neu (1.00) |
| I am not sure | neu (0.51) | neg (0.49) |

The confidence after the change is the share of words with that polarity, so it stays below 0.5 for long sentences even when the label is right.

### How the sentiment entity is used

1. The custom component `components.sentiment.SentimentAnalyzer` scores every user message with VADER and adds a `sentiment` entity (value `pos`, `neg` or `neu`, plus a confidence).
2. `domain.yml` copies the entity into the slot `sentiment_type` (`from_entity` mapping).
3. `utter_response_sentiment` has conditional variations on that slot, so one action gives a different answer for each sentiment.
4. The stories annotate the entity, but the slot has type `text`: the dialogue policy only sees whether it is set, not its value. That is why the bot asks "Did that help you?" after neutral messages too: for the policy the neutral path looks like the sad path. The value only selects the response variation.

## Task 4: NLU pipeline

| # | Component | Role |
|---|---|---|
| 1 | SpacyNLP | loads the pretrained model `en_core_web_md` |
| 2 | SpacyTokenizer | splits the message into tokens |
| 3 | SpacyFeaturizer | pretrained dense word vectors |
| 4 | SentimentAnalyzer | custom, adds the `sentiment` entity (VADER) |
| 5 | SpacyEntityExtractor | pretrained entities such as PERSON, GPE, DATE |
| 6 | CRFEntityExtractor | entities learned from our annotations (`service`) |
| 7 | EntitySynonymMapper | maps synonyms to one value |
| 8 | SklearnIntentClassifier | predicts the intent from the dense features |
| 9 | ResponseSelector | for retrieval intents, which this bot does not use |

Observation: this configuration only uses pretrained (spaCy) features. There is no domain-specific featurizer such as CountVectorsFeaturizer, and SklearnIntentClassifier only reads dense features. To combine both, one could add CountVectorsFeaturizer and use DIETClassifier instead.

### Phrases tried (original bot)

| Phrase | Entities extracted (extractor) |
|---|---|
| My name is Anna and I am sad | sentiment=neu (0.66, sentiment_extractor); PERSON=Anna (SpacyEntityExtractor) |
| I want a room in Basel for next Friday | sentiment=neu (0.82); GPE=Basel, DATE=next Friday (SpacyEntityExtractor) |
| Breakfast was delicious. | sentiment=pos (0.65); service=Breakfast (0.91, CRFEntityExtractor) |
| The WiFi was very slow in room 12. | sentiment=neu (1.00); CARDINAL=12 (SpacyEntityExtractor); service=WiFi (0.62, CRFEntityExtractor) |
| WiFi was very slow. | sentiment=neu (1.00); service=WiFi (0.79, CRFEntityExtractor) |

Types of entities identified:
- **Custom rule/lexicon based:** `sentiment` from our component, on every message.
- **Pretrained named entities** from spaCy: PERSON, GPE (place), DATE, CARDINAL. spaCy gives no confidence for them.
- **Trained domain entities:** `service` from CRFEntityExtractor, learned from only three annotated examples.

Note: "My name is Anna and I am sad" is labelled `neu` (0.66), the same weakness as in Task 3. The original model also mapped "I want a room in Basel for next Friday" to the intent `goodbye` (0.29), because no intent covers it.

TODO: screenshot

## Task 5: Sentiment-aware customer service bot (Sunrise Group)

### What was changed

- `domain.yml`: only the intents the hotel dialogue needs (`greet`, `goodbye`, `bot_challenge`, `feedback`), new entity and slot `service`, new response `utter_thank_you_feedback` with one variation per sentiment (the negative one names the service).
- `data/nlu.yml`: hotel greetings and 39 positive, negative and neutral `feedback` examples with the `service` entity.
- `data/stories.yml`: happy, sad and neutral paths.
- `data/rules.yml`: greeting rule, and a rule that thanks, says goodbye and restarts the conversation, so that slots are not carried over to the next guest.
- `components/sentiment.py`: sentiment from the `compound` score, plus a few hotel words, plus a self-check.
- `tests/test_stories.yml`: updated to the new intents. `rasa test core`: **22/22 actions correct, F1 1.000**.

### Conversations

**Satisfied customer**
```
User: hello                                        [greet 0.70]
Bot:  Hello! Could you please share your feedback on your stay in our hotel?
User: The staff was really friendly and the pool was amazing!   [feedback 0.91, pos 0.49]
Bot:  Thank you for your feedback! We are happy to serve you.
Bot:  Good bye and we hope to see you again.
```

**Dissatisfied customer**
```
User: hi                                           [greet 0.71]
Bot:  Hello! Could you please share your feedback on your stay in our hotel?
User: The WiFi was terribly slow and nobody helped me.          [feedback 0.87, neg 0.47]
Bot:  Thank you for your feedback! We will try to improve our WiFi.
Bot:  Good bye and we hope to see you again.
```

**Neutral customer**
```
User: good morning                                 [greet 0.73]
Bot:  Hello! Could you please share your feedback on your stay in our hotel?
User: I stayed for two nights for a business trip.              [feedback 0.71, neu 1.00]
Bot:  Thank you for taking the time to share your thoughts.
Bot:  Good bye and we hope to see you again.
```

**Interesting cases**
```
User: It took very long to park my car.            [feedback 0.90, neu 1.00]
Bot:  Thank you for taking the time to share your thoughts.

User: The food was great but the WiFi was slow.    [feedback 0.96, neg 0.25]
Bot:  Thank you for your feedback! We will try to improve our WiFi.

User: The spa was not bad at all.                  [feedback 0.96, pos 0.32]
Bot:  Thank you for your feedback! We are happy to serve you.
```

TODO: screenshot of a chat in the Rasa widget

### Observations

- With the original bot the same complaint got "Well, it's nice to meet you!"; now the reply fits the sentiment and names the service the guest complained about.
- Intent recognition improved a lot with domain examples: feedback is recognised with 0.87 to 0.96 confidence. Before, short feedback got `feedback` with only 0.34 to 0.39, and longer feedback was classified as `mood_user` (0.30 to 0.35).
- **Lexicon limits:** "It took very long to park my car" is a complaint but contains no sentiment word, so VADER says neutral (1.00).
- **One label per message:** "The food was great but the WiFi was slow" is mixed. VADER gives more weight to the part after "but", so the label is negative and the bot correctly apologises for the WiFi, but the praise for the food is lost.
- **Negation works:** "not bad at all" is correctly positive.
- **Wrong cases remain:** "I am not sure" becomes negative (0.49) after the change, because VADER negates "sure"; "could have been better" becomes positive (0.49), because VADER does not understand the counterfactual.
- The `service` slot holds one value, so a reply names only one service.
- Utterances outside the hotel domain are forced into the closest intent: "I am great" is now classified as `bot_challenge` (0.57). A FallbackClassifier would handle this better.
- Possible improvements: aspect-based sentiment (one sentiment per service), a transformer sentiment model instead of a lexicon, more training data via `rasa interactive`.
