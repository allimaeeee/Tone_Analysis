"""Analyzing the tone of the Harry Potter books and films (design notes; nothing is built yet).

Input:  3_emotion_analysis/output/harrypotter_sentences_with_emotions.csv  (label_all.py)
        columns used: source, book_num, chapter_num, subsection, scene_id, type, speaker, emotion, confidence_score
Output: the empty `tone` / `intensity` columns of the shared schema, per scene or chapter window (not per sentence).
Subfolders: training/ tuning/ validation/ testing/ stay empty until a tone label set is defined (see plan.md, Phase 3).
"""

"""
1. Establish training data (human labeled)
2. Establish testing data (computer labeled)

3. How do we identify emotion (how character is feeling):
    3a. Context:
        3a1. Look from beginning of chapter up to this point
            3a1a. If sentence IS beginning of chapter look halfway through last chapter
    3b. Word Choice:
        3b1. Directly referencing from emotion set
        3b2. Word --> Sentiment --> Emotion
    
4. How do we identify tone (how the author is portraying situation):
    4a. Word Choice
    4b. Emphasis on Narration
    4c. Not just the average of emotions in context, but the evolution/chronology
    

"""