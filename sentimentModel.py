from DataPipeline import get_cleaned_comments
from nltk.sentiment.vader import SentimentIntensityAnalyzer
import random
import numpy as np
import math
from math import log1p
import matplotlib.pyplot as plt
from sklearn.metrics import classification_report
import torch
from transformers import BertTokenizer, BertModel, BertForSequenceClassification
from transformers import pipeline




# Turns the labels into binary labels so we can also test just positive vs negative without neutral in the way
def to_binary(label):
    if label == "positive":
        return "positive"
    elif label == "negative":
        return "negative"
    else:
        return "neutral"


# Player sentiment score takes the comments from the data pipeline, sentimentizes them using Vader, appends it to a list called scores, then it averages all the scores and returns the final score. 
def playerSentimentScore(mentions):
    sentIA = SentimentIntensityAnalyzer()
    
    scores = []
    for m in mentions:
        text = m["combined_text"]
        score = sentIA.polarity_scores(text)
        scores.append(score["compound"])
    if len(scores) == 0:
        return 0
    avg_score = (sum(scores) / len(scores))
    final_score = round(((avg_score + 1) * 50), 2)
    return final_score


# weightedScore takes the comments from the data pipeline, then the scores are multiplied by the weight of the upvotes for that comment through a safe logarithm. It is appended to the scores list and then averaged as the sum of all the scores by the sum of all the weights and then rounded, formatted, and returned. 
def weightedScore(mentions):
    sentIA = SentimentIntensityAnalyzer()
    
    scores = []
    weights = []
    for m in mentions:
        text = m["combined_text"]
        score = sentIA.polarity_scores(text)
        safe_upvotes = max(0, m["upvotes"])
        weight = 1 + math.log1p(safe_upvotes)
        scores.append(score["compound"] * weight) 
        weights.append(weight)
    if len(scores) == 0:
        return 0
    avg_score = (sum(scores) / sum(weights))
    final_score = round(((avg_score + 1) * 50), 2)
    return final_score


# aggressiveScore takes the comments from the data pipeline, then the scores are multiplied by the weight of the upvotes for that comment through a safe static value of 0.8. It is appended to the scores list and then averaged as the sum of all the scores by the sum of all the weights and then rounded, formatted, and returned. 
def aggressiveScore(mentions):
    sentIA = SentimentIntensityAnalyzer()
    
    scores = []
    weights = []
    for m in mentions:
        text = m["combined_text"]
        score = sentIA.polarity_scores(text)
        safe_upvotes = max(0, m["upvotes"])
        weight = (1 + safe_upvotes) ** 0.8
        scores.append(score["compound"] * weight) 
        weights.append(weight)
    if len(scores) == 0:
        return 0
    avg_score = (sum(scores) / sum(weights))
    final_score = round(((avg_score + 1) * 50), 2)
    return final_score
    

def consistencyTest(player_name, runs):
    scores = []
    for num in range(runs):
        mentions = get_cleaned_comments(player_name)
        
        #Ensures comments are shuffeled to truly test consistency
        random.shuffle(mentions)
        sampled_mentions = mentions[:50]    

        pscore = playerSentimentScore(sampled_mentions)
       
        scores.append(pscore)
    
    
    for num in range(runs):
        print(f"Scoring Run {num+1}: {scores[num]}")

    print(f"Range: (Max){max(scores)} - (Min){min(scores)} = {max(scores) - min(scores)}")
    return




def lebronJamesManualLabelTest():

    # First 16 Comments were captured at 11:30PM on Friday April 24th 2026 and the next 9 comments were caputured on Sunday April 24th 2026 at 12:00AM (after Lebron won an amazing playoff game) (capturing code commented below)
    #mentions = get_cleaned_comments("Lebron James")
    #sample = mentions[:70]
    #for i, m in enumerate(sample):
        #print(f"{i}: {m['combined_text']}")
        #print()

    lebronJamesTestComments = ["lebron has been playing basketball so long that theres a seven year old youtube video about his other worst playoff game which happened 15 years ago","i flew from sydney to la in jan 2019 left the rest of the family in the stands to see lebron play you got to see him play man be grateful lakers in 5","similarly disappointing story but with a twist i was in high school during that early 2000s pistons run the only time ive ever seen lebron was the 25straight in the 4th against detroit","only good thing about lebron being 41 is we can blame bad performances on his age but yea today he was lewashed","decent stat line for bronny wait is this lebron sr","lebron can do nothing wrong for me in terms of the nba dude has nothing left to prove","bronny with the 3 lebron with the 18 the future is now old man","huge bucket from james to cut the lead to 20","anyone who thought lebron was gonna be hooping off 1 day of rest is crazy he was too tired after ot","well lebron has been to the playoffs more duh","lebrons points records are as untouchable as any of wilts records","ped p scoot 50 year old lebron and dillon brooks all in the same list is quite funny","do you think duncan was as good of a player as lebron or jordan","if my aunty had balls shes be my uncle but lebron just has a higher peak","ref they got 2 lebron james on the court at the same time do something","lebron shoving bronny into defensive position with a scowl fatherhood playoff intensity","one thing bronny has over pops is better hair","this is absolutely bananas well never be lucky enough to have a superstar like lebron again","quick reminder when lebron was drafted the utah jazz still had stockton and malone","to say lebron made this play is like a quintuple entendre","this is such a cool moment to watch you can hate lebron all you want but doing this with his son is awesome","wasnt fred on all those raptors teams that got abused by lebron","whoever directing that documentary just drooled on his lebron jersey","kennard knows his role that is lebron james in a playoff game","lebron been making the same poke from behind steal for nearly 30 years","this is something we will probably never see again if this is lebrons swan song","i appreciate every game with lebron playing in it","lebron becomes a different kind of beast once the playoffs kick around","if this was 2018 lebron the series would be a massacre","who knew lebron with shooters is pretty dang good","this will be one of lebrons greatest achievements","if lebron wins a ring with his son it will be the greatest athletic feat ever","lebron has moved me from jordan is better to lebron is the goat","cant wait for someone with the username lebronruinedmychildhood","our team is bad but watching lebron ball out is best case scenario","what hes doing at this age is a testament to his greatness","the era of lebron steph and kd will be missed","death roll lebron just keeps adding to his bag","people said lebron was declining but look at his impact","lebron im in a battle with father time and im winning","lebron still has plenty left in the tank incredible at 41","lebron is emptying the clip this feels like his last year","i cant stand lebron fans glazing him","lebron the goat is never washed","lebron has as many playoff wins as jordan and derrick rose combined","thats more than 2 full seasons in playoff wins for lebron","lebron is the greatest player of all time nostalgia is a poison","i love lebron bro idc what you say hes the goat","lebron still playing 45 minutes at 41 unreal athlete","what lebron is doing shouldnt be possible"]
    #Labels were decided through averaging human labels with frontier AI models (Chat GPT, Claude, Gemini) 
    lebronJamesTestCommentsLabeled = [
"neutral","positive","negative","negative","neutral",
"positive","neutral","neutral","negative","neutral",
"positive","neutral","neutral","positive","neutral",
"neutral","neutral","positive","neutral","neutral",
"positive","neutral","neutral","neutral","neutral",
"positive","positive","positive","positive","positive",
"positive","positive","positive","neutral","positive",
"positive","positive","positive","positive","neutral",
"positive","negative","positive","positive","positive",
"positive","positive","positive","positive","positive"
]
    #unweighted VADER scores
    sentIA = SentimentIntensityAnalyzer()
    unweightedScores = []

    for com in lebronJamesTestComments:
        score = sentIA.polarity_scores(com)
        unweightedScores.append(score["compound"])

    correct = 0
    vaderLabels = []

    for j, score in enumerate(unweightedScores):
        if score >= 0.05:
            vader_label = "positive"
        elif score <= -0.05:
            vader_label = "negative"
        else:
            vader_label = "neutral"

        vaderLabels.append(vader_label)

        if vader_label == lebronJamesTestCommentsLabeled[j]:
            correct += 1

    accuracy = round((correct / len(lebronJamesTestCommentsLabeled)) * 100, 2)

    print(f"Human Validated Sentiment Labels: {lebronJamesTestCommentsLabeled}")
    print(f"VADER Labels: {vaderLabels}")
    print(f"VADER Scores: {unweightedScores}")
    print(f"Amount Correct: {correct}/{len(lebronJamesTestCommentsLabeled)}")
    print(f"Manual Validation Accuracy: {accuracy}%")

    # Distribution test to see how many positive, neutral, and negative labels VADER gave us
    vader_counts = {"positive": 0, "neutral": 0, "negative": 0}
    for label in vaderLabels:
        vader_counts[label] += 1

    print(f"VADER Distribution: {vader_counts}")

    # Binary VADER test so we can also see how VADER does when we only care about positive vs negative
    vader_binary_correct = 0
    vader_binary_total = 0

    for pred, actual in zip(vaderLabels, lebronJamesTestCommentsLabeled):
        if actual == "neutral":
            continue

        vader_binary_total += 1

        if to_binary(pred) == actual:
            vader_binary_correct += 1

    vader_binary_accuracy = round((vader_binary_correct / vader_binary_total) * 100, 2)

    print(f"VADER Binary Accuracy (Positive vs Negative): {vader_binary_accuracy}%")
    print(f"VADER Binary Correct: {vader_binary_correct}/{vader_binary_total}")
   
    print(classification_report(
        lebronJamesTestCommentsLabeled,
        vaderLabels,
        labels=["positive", "neutral", "negative"]
    ))

    #HUMAN vs VADER BAR CHART

    # Human distribution
    human_counts = {"positive": 0, "neutral": 0, "negative": 0}
    for label in lebronJamesTestCommentsLabeled:
        human_counts[label] += 1

    # VADER distribution already calculated above

    labels = ["positive", "neutral", "negative"]
    human_vals = [human_counts[l] for l in labels]
    vader_vals = [vader_counts[l] for l in labels]

    x = np.arange(len(labels))
    width = 0.35

    plt.figure()
    plt.bar(x - width/2, human_vals, width, label="Human Labels")
    plt.bar(x + width/2, vader_vals, width, label="VADER")

    plt.xticks(x, labels)
    plt.ylabel("Count")
    plt.title("Sentiment Distribution: Human vs VADER (LeBron)")
    plt.legend()

    plt.show()

    return accuracy


#This uses a pre trained roBERTa that was trained on semantically analyzing twitter comments, however it is not well trained for human labeled reddit comments resulting in low accuracy
def preTrainedBERTtest():

       # First 16 Comments were captured at 11:30PM on Friday April 24th 2026 and the next 9 comments were caputured on Sunday April 24th 2026 at 12:00AM (after Lebron won an amazing playoff game) (capturing code commented below)
    #mentions = get_cleaned_comments("Lebron James")
    #sample = mentions[:70]
    #for i, m in enumerate(sample):
        #print(f"{i}: {m['combined_text']}")
        #print()

    lebronJamesTestComments = ["lebron has been playing basketball so long that theres a seven year old youtube video about his other worst playoff game which happened 15 years ago",
                               "i flew from sydney to la in jan 2019 left the rest of the family in the stands to see lebron play you got to see him play man be grateful lakers in 5",
                               "similarly disappointing story but with a twist i was in high school during that early 2000s pistons run the only time ive ever seen lebron was the 25straight in the 4th against detroit",
                               "only good thing about lebron being 41 is we can blame bad performances on his age but yea today he was lewashed",
                               "decent stat line for bronny wait is this lebron sr","lebron can do nothing wrong for me in terms of the nba dude has nothing left to prove",
                               "bronny with the 3 lebron with the 18 the future is now old man","huge bucket from james to cut the lead to 20",
                               "anyone who thought lebron was gonna be hooping off 1 day of rest is crazy he was too tired after ot",
                               "well lebron has been to the playoffs more duh","lebrons points records are as untouchable as any of wilts records",
                               "ped p scoot 50 year old lebron and dillon brooks all in the same list is quite funny",
                               "do you think duncan was as good of a player as lebron or jordan",
                               "if my aunty had balls shes be my uncle but lebron just has a higher peak",
                               "ref they got 2 lebron james on the court at the same time do something",
                               "lebron shoving bronny into defensive position with a scowl fatherhood playoff intensity","one thing bronny has over pops is better hair","this is absolutely bananas well never be lucky enough to have a superstar like lebron again","quick reminder when lebron was drafted the utah jazz still had stockton and malone","to say lebron made this play is like a quintuple entendre","this is such a cool moment to watch you can hate lebron all you want but doing this with his son is awesome","wasnt fred on all those raptors teams that got abused by lebron","whoever directing that documentary just drooled on his lebron jersey","kennard knows his role that is lebron james in a playoff game","lebron been making the same poke from behind steal for nearly 30 years","this is something we will probably never see again if this is lebrons swan song","i appreciate every game with lebron playing in it","lebron becomes a different kind of beast once the playoffs kick around","if this was 2018 lebron the series would be a massacre","who knew lebron with shooters is pretty dang good","this will be one of lebrons greatest achievements","if lebron wins a ring with his son it will be the greatest athletic feat ever","lebron has moved me from jordan is better to lebron is the goat","cant wait for someone with the username lebronruinedmychildhood","our team is bad but watching lebron ball out is best case scenario","what hes doing at this age is a testament to his greatness","the era of lebron steph and kd will be missed","death roll lebron just keeps adding to his bag","people said lebron was declining but look at his impact","lebron im in a battle with father time and im winning","lebron still has plenty left in the tank incredible at 41","lebron is emptying the clip this feels like his last year","i cant stand lebron fans glazing him","lebron the goat is never washed","lebron has as many playoff wins as jordan and derrick rose combined","thats more than 2 full seasons in playoff wins for lebron","lebron is the greatest player of all time nostalgia is a poison","i love lebron bro idc what you say hes the goat","lebron still playing 45 minutes at 41 unreal athlete","what lebron is doing shouldnt be possible"]
    #Labels were decided through averaging human labels with frontier AI models (Chat GPT, Claude, Gemini) 
    lebronJamesTestCommentsLabeled = [
"neutral","positive","negative","negative","neutral",
"positive","neutral","neutral","negative","neutral",
"positive","neutral","neutral","positive","neutral",
"neutral","neutral","positive","neutral","neutral",
"positive","neutral","neutral","neutral","neutral",
"positive","positive","positive","positive","positive",
"positive","positive","positive","neutral","positive",
"positive","positive","positive","positive","neutral",
"positive","negative","positive","positive","positive",
"positive","positive","positive","positive","positive"
]

    classifier = pipeline(
    "text-classification",
    model="cardiffnlp/twitter-roberta-base-sentiment"
)
    results = classifier(lebronJamesTestComments)
    
    labelMap = {"negative": "LABEL_0",
    "neutral": "LABEL_1",
    "positive": "LABEL_2"}

    humanLabels = [labelMap[label] for label in lebronJamesTestCommentsLabeled]
    predictions = [r["label"] for r in results]

    correct = sum(p == l for p, l in zip(predictions, humanLabels))
    accuracy = correct / len(humanLabels)
    
    print(f"Human Labels: {humanLabels}")
    print(f"Results: {results}")
    print(f"Accuracy: {accuracy}")

    return accuracy


#This uses a BERT-based cased model which is untrained, therefore it wasn't supposed to give great results. It was more of something to try out within this project And it could be possibly the best model if it was trained properly on the sentiment. 
tokenizer = BertTokenizer.from_pretrained("bert-base-cased")
bertModel = BertForSequenceClassification.from_pretrained("bert-base-cased", num_labels=3)
def BERTbaseCasedtest():

    # First 16 Comments were captured at 11:30PM on Friday April 24th 2026 and the next 9 comments were caputured on Sunday April 24th 2026 at 12:00AM (after Lebron won an amazing playoff game) (capturing code commented below)
    #mentions = get_cleaned_comments("Lebron James")
    #sample = mentions[:70]
    #for i, m in enumerate(sample):
        #print(f"{i}: {m['combined_text']}")
        #print()

    lebronJamesTestComments = ["lebron has been playing basketball so long that theres a seven year old youtube video about his other worst playoff game which happened 15 years ago","i flew from sydney to la in jan 2019 left the rest of the family in the stands to see lebron play you got to see him play man be grateful lakers in 5","similarly disappointing story but with a twist i was in high school during that early 2000s pistons run the only time ive ever seen lebron was the 25straight in the 4th against detroit","only good thing about lebron being 41 is we can blame bad performances on his age but yea today he was lewashed","decent stat line for bronny wait is this lebron sr","lebron can do nothing wrong for me in terms of the nba dude has nothing left to prove","bronny with the 3 lebron with the 18 the future is now old man","huge bucket from james to cut the lead to 20","anyone who thought lebron was gonna be hooping off 1 day of rest is crazy he was too tired after ot","well lebron has been to the playoffs more duh","lebrons points records are as untouchable as any of wilts records","ped p scoot 50 year old lebron and dillon brooks all in the same list is quite funny","do you think duncan was as good of a player as lebron or jordan","if my aunty had balls shes be my uncle but lebron just has a higher peak","ref they got 2 lebron james on the court at the same time do something","lebron shoving bronny into defensive position with a scowl fatherhood playoff intensity","one thing bronny has over pops is better hair","this is absolutely bananas well never be lucky enough to have a superstar like lebron again","quick reminder when lebron was drafted the utah jazz still had stockton and malone","to say lebron made this play is like a quintuple entendre","this is such a cool moment to watch you can hate lebron all you want but doing this with his son is awesome","wasnt fred on all those raptors teams that got abused by lebron","whoever directing that documentary just drooled on his lebron jersey","kennard knows his role that is lebron james in a playoff game","lebron been making the same poke from behind steal for nearly 30 years","this is something we will probably never see again if this is lebrons swan song","i appreciate every game with lebron playing in it","lebron becomes a different kind of beast once the playoffs kick around","if this was 2018 lebron the series would be a massacre","who knew lebron with shooters is pretty dang good","this will be one of lebrons greatest achievements","if lebron wins a ring with his son it will be the greatest athletic feat ever","lebron has moved me from jordan is better to lebron is the goat","cant wait for someone with the username lebronruinedmychildhood","our team is bad but watching lebron ball out is best case scenario","what hes doing at this age is a testament to his greatness","the era of lebron steph and kd will be missed","death roll lebron just keeps adding to his bag","people said lebron was declining but look at his impact","lebron im in a battle with father time and im winning","lebron still has plenty left in the tank incredible at 41","lebron is emptying the clip this feels like his last year","i cant stand lebron fans glazing him","lebron the goat is never washed","lebron has as many playoff wins as jordan and derrick rose combined","thats more than 2 full seasons in playoff wins for lebron","lebron is the greatest player of all time nostalgia is a poison","i love lebron bro idc what you say hes the goat","lebron still playing 45 minutes at 41 unreal athlete","what lebron is doing shouldnt be possible"]
    #Labels were decided through averaging human labels with frontier AI models (Chat GPT, Claude, Gemini) 
    lebronJamesTestCommentsLabeled = [
"neutral","positive","negative","negative","neutral",
"positive","neutral","neutral","negative","neutral",
"positive","neutral","neutral","positive","neutral",
"neutral","neutral","positive","neutral","neutral",
"positive","neutral","neutral","neutral","neutral",
"positive","positive","positive","positive","positive",
"positive","positive","positive","neutral","positive",
"positive","positive","positive","positive","neutral",
"positive","negative","positive","positive","positive",
"positive","positive","positive","positive","positive"
]


    encoded = tokenizer(lebronJamesTestComments, padding=True,truncation=True,return_tensors="pt")

    label_map = {"negative": 0,
    "neutral": 1,
    "positive": 2}

    numeric_labels = [label_map[label] for label in lebronJamesTestCommentsLabeled]
    tensor = torch.tensor(numeric_labels)

    outputs = bertModel(inputIds=encoded["input_ids"], attentionMask=encoded["attention_mask"], labels = tensor)

    logits = outputs.logits
    predictions = torch.argmax(logits, dim=1)

    correct = (predictions == tensor).sum().item()
    accuracy = correct / len(tensor)

    print("Predictions:", predictions)
    print("Labels:", tensor)
    print("Accuracy:", accuracy)


    return accuracy
                    

def scoreComparisonVisual(player):
   
    mentions = get_cleaned_comments(player)

    unweighted = playerSentimentScore(mentions)
    weighted = weightedScore(mentions)
    aggressive = aggressiveScore(mentions)

    labels = ["Unweighted", "Weighted", "Aggressive"]
    values = [unweighted, weighted, aggressive]

    plt.figure()
    bars = plt.bar(labels, values)

    plt.title(f"Sentiment Score Comparison for {player}")
    plt.ylabel("Score (0–100)")

    # Zooms in so small differences are visible
    min_score = min(values)
    max_score = max(values)
    plt.ylim(min_score - 2, max_score + 2)

    # Adds exact values on top of bars
    for bar, value in zip(bars, values):
        plt.text(
            bar.get_x() + bar.get_width() / 2,
            value,
            str(round(value, 2)),
            ha="center",
            va="bottom"
        )

    plt.show()


def compareplayersVisual():
    players = [
        "Shai Gilgeous-Alexander",  #Good
        "Jalen Brunson",            #Mid
        "Jordan Nwora"              #Bad
    ]

    scores = []

    for p in players:
        mentions = get_cleaned_comments(p)
        score = weightedScore(mentions)
        scores.append(score)

        print(f"{p}: {score}")

    plt.figure()
    bars = plt.bar(players, scores)

    plt.title("Sentiment Score Comparison Across Players")
    plt.ylabel("Weighted Sentiment Score (0–100)")
    plt.xticks(rotation=20)

    # Tighten y-axis slightly (optional but cleaner)
    plt.ylim(min(scores) - 5, max(scores) + 5)

    # Add values on top of bars
    for bar, score in zip(bars, scores):
        plt.text(
            bar.get_x() + bar.get_width()/2,
            score,
            f"{round(score, 1)}",
            ha='center',
            va='bottom'
        )

    plt.show()



#===================================================
#Main 
# (READ ME) To run you should comment out all other sections besides the one you want to run
#===================================================

#===================================================
#Chosen technique
#===================================================

# The technique we chose to semantically analyze our data was to use VADER, as there was no training needed. 
# It's specifically built for social media, and it gives sentiment scores immediately. 
# Even deeper than that, VA3DR reduced the amount of text pre-processing we needed to do, as it performs better when it has things like stop words and special social media characters. 
# VADER specifically fits our project, as we're actively getting comments from Reddit, which is a form of social media. 
# These comments are very social media-esque in how they're written, very informal, and have a lot of slang and stop words, etc., and we're trying to semantically analyze those to develop an overall sentiment score for these NBA players that we're collecting the comments about. 
# Therefore, with VADR's qualities, it fits perfectly into our project. 

#===================================================
#Input Player Get Score
#===================================================

#print("Type NBA Player's Name:")
#player_name = input().strip()
#mentions = get_cleaned_comments(player_name)
#player_score = playerSentimentScore(mentions)
#weighted_player_score = weightedScore(mentions)
#agg_weighted_player_score = aggressiveScore(mentions)
#print(f"Unweighted sentiment: {player_score}/100")
#print(f"Weighted sentiment: {weighted_player_score}/100")
#print(f"Aggressively weighted sentiment: {agg_weighted_player_score}/100")

#===================================================
#Visualization of the different scoring methods
#===================================================

#print("Type NBA Player's Name:")
#player_name_vis = input().strip()
#mentions = get_cleaned_comments(player_name_vis)
#scoreComparisonVisual(player_name_vis)

#===================================================
#Test Discussion
#===================================================

# There are many results to analyze here in terms of our main function, in which the user types in a player's name
# and it outputs a sentiment score. Overall, it works fairly well and gives easily interpretable results using VADER.
# However, when we test those results using the evaluations below, some more nuanced insights come out. We chose to
# run three different types of tests:

# 1. Consistency Test:
# This test involves entering the same player’s name multiple times and observing the resulting VADER score to ensure
# the model is not randomly guessing. For LeBron James, the three runs produced scores of 59.86, 59.67, and 55.11,
# resulting in a range of 4.75. While there is some variation, this is relatively small given that the underlying data
# is constantly changing as new Reddit comments are pulled in real time. This suggests the model is reasonably stable
# and directionally consistent rather than random. Additionally, the pipeline initially pulled around 456 comments,
# which after relevance filtering was reduced to 78, showing that the system is working with a meaningful but curated
# subset of data.

# 2. Human Verification Test:
# In this test, we manually labeled a sample of 50 comments on LeBron James. Labels were created independently and
# then averaged, with additional input from frontier AI models including Claude, OpenAI, and Gemini to improve
# consistency. When comparing these labels to VADER’s predictions, the model achieved about 52% accuracy for
# three-class classification (positive, neutral, negative), and about 56.25% accuracy for binary classification.
# The weighted precision was 0.55, recall was 0.52, and the F1 score was 0.53. One of the most interesting insights
# was that the model performed well on clearly positive and clearly negative sentiment, but struggled heavily with
# slang, sarcasm, and curse words. In many NBA discussions, users express positive sentiment using negative language
# or inside jokes, which confuses VADER. As a result, the model often misclassifies positive comments as negative or
# neutral. This highlights that the biggest weakness is not general sentiment detection, but understanding context
# and tone in informal, domain-specific language.

# 3. Player Comparison Test:
# This test produced the most promising results. We compared sentiment scores across players of different perceived
# performance levels using the weighted sentiment score. In one run, a top-tier player scored 64.3, a mid-tier player
# scored 56.9, and a lower-tier player scored 38.5. In another run, Nikola Jokic scored 51.93, Franz Wagner scored
# 49.79, and Paul George scored 44.36. Across multiple runs, the ordering remained consistent, with better players
# generally receiving higher sentiment scores. This suggests that, despite its noise, the model is capturing real
# differences in public perception and aligning sentiment with player performance.

# In terms of weighting, applying upvote-based weighting only changed scores by about 1–2 points. This indicates that
# while weighting has a measurable effect, it does not drastically alter outcomes. This is likely due to the strict
# filtering rules used in the pipeline, which reduce noise but also limit the influence of highly upvoted comments.

# Overall, the results show that the model is directionally useful but noisy. It performs well at capturing general
# sentiment trends and differences between players, but struggles with nuanced language such as sarcasm, slang, and
# informal expressions common in NBA discussions. The most surprising result was that, even with relatively low
# classification accuracy, the model still produced meaningful and consistent player-level sentiment rankings.
# This suggests that the overall approach is strong, but the limitations of VADER prevent it from being fully reliable.
# With a more advanced, domain-specific, or trained model, this system could likely produce significantly more accurate
# and dependable results.

#===================================================
#Tests and Test Visuals
#===================================================

#consistencyTest(player_name, 3)
#lebronJamesManualLabelTest()
#compareplayersVisual()

#===================================================
# (Bonus) Bert's to try
#===================================================

#BERTbaseCasedtest()
#preTrainedBERTtest()

#===================================================
#Final Reflection
#===================================================

# The question we set out to answer at the beginning of this project was whether or not we could reliably,
# semantically analyze user-entered NBA players and give them a sentiment score based on current social
# media consensus. Over time, the real question shifted more toward whether we could do this directionally
# rather than perfectly reliably, mainly due to the limitations of VADER. Our results show that while the
# model is not highly reliable in terms of strict accuracy, it is directionally correct. It is able to
# produce meaningful sentiment trends, even if it struggles with precise classification.

# In terms of what worked well in our pipeline, the strongest part was our data filtering approach.
# The most important design decision we made was strict name filtering, which evolved over time.
# Initially, we were pulling in a large amount of noisy data that was not actually about the player.
# We first filtered by full name mentions, but that still included irrelevant comments. We then tried
# requiring both first and last names, but that reduced the dataset too much. The final approach balanced
# this by requiring the full name in the main post and allowing either the first or last name in the
# comments. This significantly reduced noise while still maintaining a usable dataset. This iterative
# refinement of filtering was one of the most effective parts of our pipeline.

# In terms of what did not work as expected, the main issue was the performance of the sentiment model.
# The exact thing that breaks VADER is sarcastic semantic language, especially when positive sentiment
# is expressed using strongly negative wording such as curse words or aggressive phrasing. This is very
# common in NBA discussions, where people use slang, inside jokes, and exaggeration. As a result, the
# model frequently misclassifies positive comments as negative or neutral. It tends to collapse toward
# neutral and also leans slightly negative overall. We also experimented with a RoBERTa-based model,
# but it performed even worse, with accuracy in the 30 to 45 percent range. This is likely because it
# was not trained on Reddit-style slang and informal language, and may have also suffered from
# misalignment and overfitting. Because of this, we chose to stick with VADER as the better option.

# The most surprising result from this project was that the player ranking test still worked very well.
# Even though the model struggled with individual comment classification, it consistently ranked players
# correctly when comparing a good player, a mid-level player, and a lower-performing player. The top player
# always had the highest sentiment score, the mid-level player was in the middle, and the lower-performing
# player had the lowest score. This held across multiple runs. This suggests that while the model is noisy
# at the micro level, it is still capturing real trends at the macro level. In other words, the system is
# directionally correct even if it is not precisely accurate.

# If we had more time, the main thing we would change is the model itself. The overall pipeline and structure
# are strong, but the limitations of VADER are the primary bottleneck. The highest impact improvement would
# be using a more advanced machine learning model that could be fine-tuned on NBA-specific language,
# including slang, sarcasm, and context-heavy expressions. This would likely lead to much higher accuracy
# and more reliable sentiment classification.

# In terms of limitations and ethical considerations, the biggest issue is that the model is not fully
# reliable and could mislead users about true player perception if taken at face value. Because the model
# struggles with sarcasm and informal language, it may incorrectly represent sentiment, especially for
# players who are frequently discussed using slang or jokes. This means the tool should not be used as a
# definitive source of truth without additional verification. While it is useful directionally, it does
# not yet meet the standard for making high-stakes or fully trusted conclusions.


#===================================================
#Bonus 
#===================================================

#We had attempted to see what the accuracy would be for both a un trained base cased BERT model and a pre trained twitter roBERTa model
#The BERT base cased returned an accuracy of 50% and the pre trained roBERTa returned an accuracy of 52%
#The untrained model is essincially random as it has not training on semantic analysis while the roBERTA model overfits for Twitter comments 
#and is not well fit for classifying reddit sports comments 
#This is why while they are both more complex and advance models, they still perform worse than VADER
#However if the BERT base cased was trained extensivley it would most likley be much higher in its accuracy, precision, and recall then the other models.