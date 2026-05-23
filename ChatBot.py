import nltk
import numpy as np
import random
from nltk.stem.lancaster import LancasterStemmer
import json

stemmer = LancasterStemmer()



with open('intents.json', 'r') as file:
    intents = json.load(file)


def clean_sentence(sentence):
    sentence_words = nltk.word_tokenize(sentence)
    sentence_words = [stemmer.stem(word.lower()) for word in sentence_words]
    return sentence_words


def calculate_score(user_words, pattern_words):

    score = 0
    for word in user_words:
        if word in pattern_words:
            score += 1
    return score


def get_response(user_input):

    user_words = clean_sentence(user_input)

    best_score = 0
    best_intent = None

    for intent in intents['intents']:
        for pattern in intent['patterns']:
            pattern_words = clean_sentence(pattern)
            score = calculate_score(user_words, pattern_words)

            if score > best_score:
                best_score = score
                best_intent = intent

    if best_score > 0:
        return random.choice(best_intent['responses'])
    else:
        return "I'm sorry, I don't understand that."



print("Chatbot is ready! (Type 'quit' to exit)")

while True:
    sentence = input("You: ")

    if sentence.lower() == "quit":
        break

    resp = get_response(sentence)
    print("Bot:", resp)