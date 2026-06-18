import requests
import time
import re
from collections import Counter
from sklearn.feature_extraction.text import TfidfVectorizer
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer


# Project Overview:
# Project: NBA Player Public Sentiment Bot

# Course: AI 102 Final Project

# Team: Group 10 Ethan Diperna, Austin Stevens

# Question: Can we generate a reliable public sentiment score for an
#           NBA player based on recent online discussions?

# Dataset: Reddit posts and comments collected in real time using Reddit's public
#          JSON endpoints.

# Why Reddit: Reddit is one of the most active platforms for raw, unfiltered NBA fan discussion.
#             Comments tend to contain more direct fan opinions than post titles alone,
#             giving the sentiment model better public reaction data to work with.



# Part 1: Data Collection

#For any given NBA player name, this script collects up to 400 recent Reddit posts mentioning that player.
#Each post includes the following fields:

#title: The post headline
#text: The post body, if any
#upvotes: Number of upvotes, used for later sentiment scoring
#subreddit: Which subreddit the post came from


SUBREDDITS = ["nba", "sportsbook", "fantasynba", "nbadiscussion"]
HEADERS = {"User-Agent": "Mozilla/5.0 (nba-sentiment-project/1.0)"}
DELAY = 3  # Delay between requests to avoid rate limiting from Reddit


def collect_posts(player_name, max_mentions=200):
    # Scrapes Reddit for any posts mentioning the player across specific subreddits.
    mentions = []

    for subreddit in SUBREDDITS:
        print(f"Searching r/{subreddit} for '{player_name}'...")
        after = None

        for page in range(4):
            url = (
                f"https://www.reddit.com/r/{subreddit}/search.json"
                f"?q={player_name.replace(' ', '+')}&sort=new&limit=25&restrict_sr=1"
            )
            if after:
                url += f"&after={after}"

            response = requests.get(url, headers=HEADERS)

            if response.status_code == 429:
                print(f"  Rate limited on page {page + 1}. Sleeping for 15 seconds...")
                time.sleep(15)
                break

            if response.status_code != 200:
                print(f"  Error on page {page + 1}: Status {response.status_code}")
                break

            data = response.json()
            children = data["data"]["children"]

            if not children:
                break

            for post in children:
                p = post["data"]
                mentions.append({
                    "id": p.get("id", ""),
                    "permalink": p.get("permalink", ""),
                    "title": p.get("title", ""),
                    "text": p.get("selftext", ""),
                    "upvotes": p.get("score", 0),
                    "subreddit": subreddit,
                })

            after = data["data"].get("after")
            print(f"  Page {page + 1} done — {len(children)} posts collected")
            time.sleep(DELAY)

            if len(mentions) >= max_mentions:
                break

        if len(mentions) >= max_mentions:
            break

    print(f"\nTotal mentions collected before post filtering: {len(mentions)}")
    return mentions


def collect_comments_from_posts(posts, player_name, max_comments_per_post=25):
    # After collecting posts that mention the full player name, this function gets comments under those posts.
    # We collect more comments than we expect to use because the comment filter later removes comments
    # that do not mention the player's full name, first name, or last name.
    comments = []

    for i, post in enumerate(posts, start=1):
        print(f"Fetching comments from post {i}/{len(posts)}")
        permalink = post.get("permalink", "")

        if permalink == "":
            continue

        url = f"https://www.reddit.com{permalink}.json?limit=100"
        response = requests.get(url, headers=HEADERS)

        if response.status_code == 429:
            print("  Rate limited while fetching comments. Sleeping for 15 seconds...")
            time.sleep(15)
            continue

        if response.status_code != 200:
            continue

        data = response.json()

        if len(data) < 2:
            continue

        comment_children = data[1]["data"]["children"]
        count_for_post = 0

        for child in comment_children:
            if child.get("kind") != "t1":
                continue

            c = child["data"]
            body = c.get("body", "")

            if body in ["[deleted]", "[removed]", ""]:
                continue

            cleaned_body = clean_text(body)

            if cleaned_body == "":
                continue

            comments.append({
                "comment_text": body,
                "combined_text": cleaned_body,
                "upvotes": c.get("score", 0),
                "subreddit": post["subreddit"],
                "post_title": post["title"]
            })

            count_for_post += 1
            if count_for_post >= max_comments_per_post:
                break

        time.sleep(DELAY)

    print("")
    print(f"Player: {player_name}")
    print(f"Total comments collected before comment filtering: {len(comments)}")
    return comments



# Step 2: Clean and Preprocess
#We applied the following cleaning steps to the Reddit text:

#Lowercase: Makes sure "LeBron" and "lebron" are treated as the same word.
#Without this the model treats them as two different tokens with different values.

#Remove URLs: Reddit posts frequently contain links. URLs add no sentiment value and create noise, so we remove them.

#Remove special characters and punctuation: Characters like !, @, #, and numbers do not carry any meaningful sentiment for our use, so we remove them.

#Strip extra whitespace: After removing characters, 
#extra spaces are left behind and in front of the text. We also remove those.

#Combine title and body: Reddit posts have both a title and a body section
#so we combine both into a single combined_text field because the title alone often lacks enough context for accurate scoring.

#Remove stopwords (NOT USED IN PROJECT PIPELINE): We remove common English stopwords like "the", "a", "is" using NLTK's stopword list.
#These words carry no sentiment value and removing them helps the model focus on words that actually matter.

#Lemmatization (NOT USED IN PROJECT PIPELINE): We chose lemmatization over stemming because lemmatization converts words to their proper base dictionary form
#using grammar rules. So "playing" becomes "play" and "better" becomes "good". 
#Stemming just chops off the end of words which can produce fake words.

#Drop empty posts: Some Reddit posts are links only with no body text. After cleaning,
#these will result in empty strings which we remove to avoid feeding empty data into the model.

#Note we have Lemmatization and stop word removal in order to show ability, however it is not used within the full project pipeline

def clean_text(text):
    # Cleans the text by lowercasing, removing all URLs, special characters and any whitespaces.
    text = text.lower()
    text = re.sub(r"http\S+|www\S+", "", text)
    text = re.sub(r"[^a-z0-9\s]", "", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def contains_exact_term(text, term):
    # Checks if a term appears as its own word or phrase instead of inside another word.
    pattern = r"\b" + re.escape(term) + r"\b"
    return re.search(pattern, text) is not None


def get_player_name_terms(player_name):
    # Creates search terms from the player name.
    # Example: "LeBron James" becomes ["lebron james", "lebron", "james"].
    cleaned_name = clean_text(player_name)
    name_parts = cleaned_name.split()

    terms = []

    if cleaned_name:
        terms.append(cleaned_name)

    for part in name_parts:
        if len(part) >= 3:
            terms.append(part)

    return list(set(terms))


def post_mentions_full_player_name(text, player_name):
    # Posts must mention the full player name exactly.
    # This makes sure the thread itself is actually about the player.
    cleaned_player_name = clean_text(player_name)
    return contains_exact_term(text, cleaned_player_name)


def comment_mentions_player(text, player_name):
    # Comments can mention the full player name, first name, or last name.
    # This works for all players without using a custom alias dictionary.
    terms = get_player_name_terms(player_name)

    for term in terms:
        if contains_exact_term(text, term):
            return True

    return False


def preprocess(mentions, player_name):
    # Combines title and body, cleans the text, and keeps only posts that mention the full player name.
    cleaned = []

    for mention in mentions:
        combined = mention["title"] + " " + mention["text"]
        cleaned_text = clean_text(combined)

        if cleaned_text.strip() == "":
            continue

        if not post_mentions_full_player_name(cleaned_text, player_name):
            continue

        word_count = len(cleaned_text.split())

        # Skipping extremely short posts
        if word_count < 5:
            continue

        mention["combined_text"] = cleaned_text
        cleaned.append(mention)

    print(f"Posts after full-name filtering: {len(cleaned)}")
    return cleaned


def preprocess_comments(comments, player_name):
    # Cleans and filters Reddit comments.
    # Comments are kept only if they mention the player's full name, first name, or last name.
    # This removes unrelated thread discussion while still working for any player typed by the user.
    cleaned = []

    for comment in comments:
        cleaned_text = clean_text(comment["comment_text"])

        if cleaned_text == "":
            continue

        if not comment_mentions_player(cleaned_text, player_name):
            continue

        word_count = len(cleaned_text.split())

        # Skip super short and long junk comments
        if word_count < 8:
            continue

        if word_count > 80:
            continue

        comment["combined_text"] = cleaned_text
        cleaned.append(comment)

    print(f"Comments after player relevance filtering: {len(cleaned)}")
    return cleaned


def remove_stopwords_and_lemmatize(text):
    STOP_WORDS = set(stopwords.words("english"))
    lemmatizer = WordNetLemmatizer()
    # Removes stopwords and applies lemmatization to each word.
    words = text.split()
    words = [lemmatizer.lemmatize(w) for w in words if w not in STOP_WORDS]
    return " ".join(words)

# Step 3: EDA

def run_eda(mentions, player_name):
    # Basic stats about the collected mentions, like total posts/comments, distribution across the subreddits,
    # avg upvotes, and the most common words used.

    if len(mentions) == 0:
        print("No mentions available for EDA.")
        return

    print(f"\n===== EDA SUMMARY =====")
    print(f"Player: {player_name}")
    print(f"Total posts/comments: {len(mentions)}")

    subreddit_counts = Counter(m["subreddit"] for m in mentions)
    print(f"\nPosts/comments per subreddit:")
    for sub, count in subreddit_counts.most_common():
        print(f"  r/{sub}: {count}")

    avg_upvotes = sum(m["upvotes"] for m in mentions) / len(mentions)
    print(f"\nAverage upvotes per post/comment: {avg_upvotes:.2f}")

    all_words = " ".join(m["combined_text"] for m in mentions).split()
    common_words = Counter(all_words).most_common(20)
    print(f"\nTop 20 most common words:")
    for word, count in common_words:
        print(f"  {word}: {count}")

    print(f"=======================\n")



# Step 4: TF-IDF

#We chose TF-IDF as our feature representation method for the following reasons:

#It fits the technique we used. Our project uses sentiment analysis with a classification approach.
#TF-IDF is the most commonly used feature representation for text classification and turning text into numbers that our model can process.
#It handles noise better than simple Bag of Words who treat every word equally,
#while TF-IDF downweights words that appear in almost every post like "nba" or "player" and upweights words that are meaningful to specific posts.


def run_tfidf(mentions, player_name):
    # Creates a TF-IDF matrix from the text of the mentioned player's Reddit posts/comments,
    # prints the top 20 most meaningful words, and returns the matrix.

    texts = [m["combined_text"] for m in mentions]

    if len(texts) == 0:
        print("No text available for TF-IDF.")
        return None, None

    vectorizer = TfidfVectorizer(max_features=500, stop_words="english")
    tfidf_matrix = vectorizer.fit_transform(texts)

    feature_names = vectorizer.get_feature_names_out()

    scores = tfidf_matrix.sum(axis=0).A1
    word_scores = list(zip(feature_names, scores))
    word_scores.sort(key=lambda x: x[1], reverse=True)

    print(f"TF-IDF Matrix Shape: {tfidf_matrix.shape}")
    print("(Rows = posts/comments, Columns = unique words up to 500)\n")
    print("===== TOP 20 MEANINGFUL WORDS (TF-IDF) =====")
    for word, score in word_scores[:20]:
        print(f"  {word}: {score:.4f}")
    print("=============================================\n")

    return vectorizer, tfidf_matrix



# Runs the entire post preprocessing and pulling pipeline and takes player name as input
# and returns cleaned post mentions relating to that player.
def get_cleaned_mentions(player_name, max_mentions=200):
    raw_mentions = collect_posts(player_name, max_mentions=max_mentions)
    clean_mentions = preprocess(raw_mentions, player_name)
    return clean_mentions


# Runs the entire comment preprocessing and pulling pipeline and takes player name as input
# and returns cleaned comments relating to that player.
def get_cleaned_comments(player_name, max_mentions=20, max_comments_per_post=25):
    raw_posts = collect_posts(player_name, max_mentions=max_mentions)

    # Important: we only pull comments from posts that mention the full player name.
    clean_posts = preprocess(raw_posts, player_name)

    raw_comments = collect_comments_from_posts(clean_posts, player_name, max_comments_per_post=max_comments_per_post)
    clean_comments = preprocess_comments(raw_comments, player_name)

    return clean_comments