# How the 38 emotions group into seven

You label with the left-hand emotions. `load_gold` groups them when it reads the sheet, using `TO7` in `3_emotion_analysis/emotion_common.py`. If this page and `TO7` ever differ, `TO7` is what the scripts do.

**Source** says where each grouping comes from: `GoEmotions` is its published Ekman mapping (`ekman_mapping.json`), and `ours` is a choice made in this project.

## Summary

| Class | Count | Emotions |
|---|---|---|
| `joy` | 15 | joy, amusement, excitement, love, caring, gratitude, pride, relief, optimism, admiration, approval, trust, faith, courage, desire |
| `sadness` | 8 | embarrassment, sadness, grief, despair, disappointment, guilt, nostalgia, pain |
| `anger` | 6 | anger, annoyance, frustration, disapproval, envy, greed |
| `fear` | 2 | fear, nervousness |
| `disgust` | 1 | disgust |
| `surprise` | 3 | doubt, surprise, curiosity |
| `neutral` | 3 | calmness, indifference, boredom |

## joy

| Emotion | Meaning | Source |
|---|---|---|
| joy | happy, pleased, delighted | GoEmotions |
| amusement | finds something funny | GoEmotions |
| excitement | eager, very enthusiastic | GoEmotions |
| love | strong affection or romantic attachment | GoEmotions |
| caring | kindness, sympathy or concern for someone | GoEmotions |
| gratitude | thankful | GoEmotions |
| pride | proud of oneself or someone close | GoEmotions |
| relief | tension or worry has gone | GoEmotions |
| optimism | hopeful about what is coming | GoEmotions |
| admiration | finds something impressive or worthy of respect | GoEmotions |
| approval | agrees with or supports something | GoEmotions |
| trust | believes someone is good, honest or reliable | ours |
| faith | religious belief or trust in god | ours |
| courage | brave, does something frightening | ours |
| desire | wants or wishes for something | GoEmotions |

## sadness

| Emotion | Meaning | Source |
|---|---|---|
| embarrassment | awkward, ashamed, humiliated | GoEmotions |
| sadness | unhappy, low | GoEmotions |
| grief | intense sorrow, usually over a death | GoEmotions |
| despair | hopeless, powerless | ours |
| disappointment | let down, hopes not met | GoEmotions |
| guilt | sorry for having done wrong | ours |
| nostalgia | longing for the past or for home | ours |
| pain | physical pain | ours |

## anger

| Emotion | Meaning | Source |
|---|---|---|
| anger | furious or strongly displeased | GoEmotions |
| annoyance | irritated (milder than anger) | GoEmotions |
| frustration | upset at not being able to change or do something | ours |
| disapproval | disagrees with or thinks badly of something | GoEmotions |
| envy | jealous, resents what someone has | ours |
| greed | selfishly wants more than needed | ours |

## fear

| Emotion | Meaning | Source |
|---|---|---|
| fear | scared of a threat or danger | GoEmotions |
| nervousness | anxious, worried, tense (milder than fear) | GoEmotions |

## disgust

| Emotion | Meaning | Source |
|---|---|---|
| disgust | revulsion, finds something hateful | GoEmotions |

## surprise

| Emotion | Meaning | Source |
|---|---|---|
| doubt | uncertain, confused, bewildered | ours |
| surprise | astonished or shocked by something unexpected | GoEmotions |
| curiosity | interested, wants to know | GoEmotions |

## neutral

| Emotion | Meaning | Source |
|---|---|---|
| calmness | calm, peaceful | ours |
| indifference | cold, uncaring towards someone | ours |
| boredom | uninterested, finds things dull | ours |

## The other two dropdown choices

- `neutral` (not one of the 38): no clear feeling. It stays `neutral`, and `Also 1` and `Also 2` must be empty.
- `unsure`: a row with this as its main emotion is skipped. In `Also 1` or `Also 2` it is ignored.

## Rules for several emotions

- `Emotion` sets the row's main class. `Also 1` and `Also 2` add classes, and two emotions from one class count once.
- An `Also` emotion that groups to `neutral` adds nothing beside another feeling.
- If `Emotion` groups to `neutral` (for example `calmness`) and an `Also` emotion does not, the first such one becomes the main class.

## Groupings worth checking

These are debatable. Your original choices are kept, so they can be regrouped without relabelling.

| Emotion | Counts as | Note |
|---|---|---|
| doubt | `surprise` | uncertainty is not the same as being surprised |
| curiosity | `surprise` | interest, with nothing unexpected needed |
| desire | `joy` | wanting something is not always happy |
| embarrassment | `sadness` | could also sit with fear |
| courage | `joy` | often appears in frightening moments |
| indifference | `neutral` | coldness toward someone can be a dark moment |
| pain | `sadness` | physical, not a feeling in the same sense |
