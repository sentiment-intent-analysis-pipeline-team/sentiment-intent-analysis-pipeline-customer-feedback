"""Builds the sarcasm training data.

Two sources:
  1. iSarcasmEval English training tweets (MIT licence, labelled by their own
     authors), plus the authors' literal rephrasings as non-sarcastic text.
  2. Customer-feedback sentences composed here. Every sarcastic frame has a
     sincere twin with the same opening words, so a model cannot succeed by
     learning that "great" or "I love" means sarcasm. It has to read whether
     what follows contradicts it.

Labels: 0 literal, 1 sarcastic criticism, 2 sarcastic compliment (mock complaint).
Nothing here comes from the test or validation files.
"""
import csv
import os
import random
import re

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.environ.get("SARCASM_DATA", os.path.join(ROOT, "..", "fp-sarcasm-data", "isarcasm"))
LITERAL, MOCK_PRAISE, MOCK_COMPLAINT = 0, 1, 2

# (clause, gerund phrase). Bad things that happen to a customer.
BAD = [
    ("the parcel showed up a month late", "making me wait a month for a parcel"),
    ("my order never arrived", "losing my order"),
    ("the courier threw the box over the gate", "throwing my box over the gate"),
    ("the vase was smashed to bits", "smashing my vase in transit"),
    ("the seal was already broken", "sending me an opened item"),
    ("I got the wrong colour", "sending the wrong colour"),
    ("they sent two chargers and no phone", "sending two chargers and no phone"),
    ("the shirt shrank after one wash", "selling me a shirt that shrinks instantly"),
    ("the sole fell off on the first walk", "gluing the sole on with hope"),
    ("the handle snapped off in my hand", "giving me a handle that snaps"),
    ("the screen went black within an hour", "selling a screen that dies in an hour"),
    ("the battery was flat by breakfast", "draining my battery by breakfast"),
    ("the speaker sounds like a tin can", "making my music sound like a tin can"),
    ("the fan makes more noise than wind", "building such a noisy fan"),
    ("the mixer started smoking", "setting my kitchen on fire"),
    ("the printer refuses to print anything", "selling a printer that will not print"),
    ("the lock does not lock", "giving me a lock that does not lock"),
    ("half the screws were missing", "leaving out half the screws"),
    ("the manual is in a language nobody speaks", "writing a manual nobody can read"),
    ("the app freezes whenever I press pay", "freezing every time I try to pay"),
    ("the website deleted my cart again", "emptying my cart again"),
    ("the password reset email never comes", "never sending the reset email"),
    ("the update wiped all my settings", "wiping all my settings"),
    ("the video buffers every five seconds", "buffering every five seconds"),
    ("the checkout button does nothing", "adding a button that does nothing"),
    ("I have been logged out six times today", "logging me out six times a day"),
    ("they took the money and cancelled the booking", "taking my money and cancelling my booking"),
    ("my card was billed three times", "billing my card three times"),
    ("the refund has not appeared after six weeks", "holding on to my refund for six weeks"),
    ("the price doubled at the last step", "doubling the price at the last step"),
    ("the coupon was rejected for no reason", "rejecting my coupon for no reason"),
    ("I was on hold for two hours", "keeping me on hold for two hours"),
    ("the agent hung up on me", "hanging up on me"),
    ("nobody has answered a single email", "ignoring every email I send"),
    ("they closed my ticket without reading it", "closing my ticket without reading it"),
    ("the chatbot repeated the same line twenty times", "letting a bot repeat itself at me"),
    ("the technician did not turn up", "not turning up at all"),
    ("the appointment was moved for the third time", "moving my appointment a third time"),
    ("the soup was stone cold", "serving me cold soup"),
    ("there was a hair in my rice", "adding a hair to my rice"),
    ("the bread was as hard as a brick", "baking bread you could build with"),
    ("our table was given to someone else", "giving our table away"),
    ("the room smelled of damp", "putting us in a damp room"),
    ("the air conditioner leaked on the bed", "dripping water on my bed all night"),
    ("the bus left twenty minutes early", "leaving without me"),
    ("my luggage went to the wrong airport", "flying my bags somewhere else"),
    ("the stitches came out after a day", "using stitches that last a day"),
    ("the paint peeled off in a week", "selling paint that peels in a week"),
    ("the zipper jammed on day two", "fitting a zipper that jams"),
    ("the subscription renewed after I cancelled it", "charging me after I cancelled"),
]
# Good things, deliberately parallel to the bad ones.
GOOD = [
    ("the parcel showed up two days early", "getting my parcel here early"),
    ("my order arrived exactly on time", "delivering my order on time"),
    ("the courier waited while I came downstairs", "waiting for me at the door"),
    ("the vase was wrapped so well it did not have a mark", "wrapping my vase so carefully"),
    ("everything was sealed and fresh", "sealing everything properly"),
    ("I got precisely the colour in the photo", "sending exactly the right colour"),
    ("they included a spare charger for free", "throwing in a free charger"),
    ("the shirt still looks new after many washes", "making a shirt that lasts"),
    ("the shoes were comfortable from the first walk", "making shoes this comfortable"),
    ("the handle feels solid and sturdy", "building it so solidly"),
    ("the screen is bright and sharp", "giving me such a sharp screen"),
    ("the battery lasts two full days", "making the battery last two days"),
    ("the speaker sounds rich and clear", "making my music sound so clear"),
    ("the fan is almost silent", "building such a quiet fan"),
    ("the mixer handles everything I throw at it", "making a mixer this powerful"),
    ("the printer set itself up in a minute", "making setup take one minute"),
    ("all the screws were there with two spares", "including spare screws"),
    ("the instructions were clear and simple", "writing instructions anyone can follow"),
    ("the app is quick and never freezes", "making the app so quick"),
    ("the website remembered my cart", "saving my cart for me"),
    ("the reset email came in seconds", "sending the reset email instantly"),
    ("the update made everything smoother", "making the app smoother"),
    ("the video plays without any buffering", "streaming without a hiccup"),
    ("checkout took ten seconds", "making checkout so easy"),
    ("the refund was in my account the next day", "refunding me within a day"),
    ("the price was lower than I expected", "giving me a fair price"),
    ("the coupon worked first time", "honouring my coupon"),
    ("someone picked up on the first ring", "answering on the first ring"),
    ("the agent stayed until it was fixed", "staying with me until it was fixed"),
    ("they replied to my email within minutes", "replying so quickly"),
    ("my problem was solved the same day", "solving my problem the same day"),
    ("the technician arrived early and was very polite", "arriving early to help"),
    ("the soup was hot and delicious", "serving such a delicious soup"),
    ("the staff gave us a free dessert", "surprising us with dessert"),
    ("the bread was soft and still warm", "baking bread this good"),
    ("the room was spotless", "keeping the room spotless"),
    ("my luggage was first off the belt", "getting my bags out first"),
    ("the stitching is neat and strong", "stitching it so neatly"),
    ("cancelling the subscription took one click", "letting me cancel in one click"),
]

PRAISE_OPENERS = [
    "Wow", "Great", "Amazing", "Fantastic", "Brilliant", "Wonderful", "Excellent", "Perfect", "Lovely",
    "Superb", "Outstanding", "Awesome", "Incredible", "Nice work", "Well done", "Bravo", "Great job",
    "Top class service", "What a company", "Love it", "So impressed", "Thank you so much", "Five stars",
    "Truly world class", "Just what I needed", "This made my day", "Oh joy", "Marvellous", "Beautiful",
]
PRAISE_ENDINGS = [
    "Great job.", "Truly outstanding.", "Love that.", "So happy.", "Exactly what I paid for.", "Bravo.",
    "Couldn't be better.", "Amazing service.", "What a joy.", "Very professional.", "10 out of 10.",
    "Keep it up.", "Really impressed.", "Thanks a lot.", "Money well spent.", "Pure excellence.",
]
LOVE_FRAMES = ["I love how {c}", "I just love it when {c}", "So glad that {c}", "It's wonderful how {c}",
               "Really appreciate that {c}", "How nice that {c}", "I'm thrilled that {c}", "My favourite part is when {c}"]
THANKS_FRAMES = ["Thanks for {g}", "Thank you so much for {g}", "Kudos for {g}", "Hats off to you for {g}",
                 "Nothing like a company {g}", "You've really mastered the art of {g}", "Big fan of you {g}"]
EMOJI_UP = ["👏", "🙃", "🙂", "😍", "🥰", "👍", "🎉", "😊", "💯"]
SLANG = ["lol", "fr", "ngl", "tbh", "bestie", "iconic", "love that for me", "so slay", "bruh"]
NEG_OPENERS = ["Very disappointed", "Not happy", "This is unacceptable", "Honestly frustrating", "Terrible", "Really annoyed", "I have a complaint", "So bad"]
NEG_ENDINGS = ["Please fix this.", "I want my money back.", "Very disappointing.", "I am not ordering again.", "This is not acceptable.", "Really poor.", ""]

SARCASTIC_EXTRA = [
    "Apparently {c}, which is obviously a premium feature.",
    "{C}, because why would anything work the first time.",
    "{C}. Who could ask for more?",
    "Sure, {c}, no big deal, it's only my money.",
    "I was worried this would go smoothly, but luckily {c}.",
    "Only the finest experience: {c}.",
    "Nothing beats the thrill when {c}.",
    "And in today's episode of great service, {c}.",
    "{C}. Honestly an achievement.",
    "I didn't think it was possible, but {c}. Impressive.",
]
SINCERE_EXTRA = [
    "Honestly {c}, which I did not expect at this price.",
    "{C}, so I am very satisfied.",
    "{C}. Could not ask for more.",
    "I was worried about ordering online, but {c}.",
    "I have to say {c} and I am impressed.",
    "Happy to report that {c}.",
    "{C}. Will definitely come back.",
]
SARCASTIC_SUGGESTIONS = [
    "Here's a thought: try not {g}.", "Maybe, just maybe, stop {g}.", "Revolutionary idea: stop {g}.",
    "Have you considered not {g}? Just asking.", "Next time you could try something new, like not {g}.",
]
MOCK_COMPLAINT_FRAMES = [
    "Oh no, {c}, how will I ever survive.", "Terrible, {c}, now I have no excuse to complain.",
    "How dare you, {c}. I came here ready to be angry.", "Ugh, {c}, you're making it impossible to shop anywhere else.",
    "This is a disaster: {c} and my other shops now look bad.", "I'm furious that {c}, where was this all my life.",
    "Worst thing ever, {c}, now I want to buy three more.", "Rude of you, honestly: {c} and I'm completely spoiled now.",
]
REQUESTS = ["add a dark mode", "send tracking updates by text", "offer more sizes", "let me save my address",
            "open earlier on weekends", "include a charger in the box", "allow part payments", "improve the packaging",
            "show delivery time before checkout", "add a search filter", "make the font bigger", "offer vegetarian options"]
QUERIES = ["How do I return an item", "When will my order ship", "Do you deliver on Sundays", "Is there a student discount",
           "Can I change my phone number", "Where can I download the invoice", "What is the warranty period",
           "Does this come in black", "How long do refunds take", "Can I collect it from the store"]


def cap(s):
    return s[0].upper() + s[1:]


def authored(seed=7):
    rng = random.Random(seed)
    rows = []

    def add(label, text):
        # Light noise so punctuation and casing carry no label information.
        r = rng.random()
        if r < 0.10:
            text = text.lower()
        elif r < 0.16:
            text = text.rstrip(".") + "!"
        elif r < 0.22:
            text = text.rstrip(".!")
        rows.append((text, label))

    for clause, ger in BAD:
        for opener in rng.sample(PRAISE_OPENERS, 5):
            add(MOCK_PRAISE, f"{opener}{rng.choice(['!', ',', '.'])} {cap(clause)}.")
        for end in rng.sample(PRAISE_ENDINGS, 3):
            add(MOCK_PRAISE, f"{cap(clause)}. {end}")
        for frame in rng.sample(LOVE_FRAMES, 3):
            add(MOCK_PRAISE, frame.format(c=clause) + ".")
        for frame in rng.sample(THANKS_FRAMES, 2):
            add(MOCK_PRAISE, frame.format(g=ger) + ".")
        for frame in rng.sample(SARCASTIC_EXTRA, 3):
            add(MOCK_PRAISE, frame.format(c=clause, C=cap(clause)))
        add(MOCK_PRAISE, f"{cap(clause)} {rng.choice(EMOJI_UP)}")
        add(MOCK_PRAISE, f"{rng.choice(PRAISE_OPENERS).lower()} {clause} {rng.choice(SLANG)}")
        add(MOCK_PRAISE, rng.choice(SARCASTIC_SUGGESTIONS).format(g=ger))
        # Sincere complaints about the very same events.
        add(LITERAL, f"{cap(clause)}.")
        add(LITERAL, f"{rng.choice(NEG_OPENERS)}, {clause}. {rng.choice(NEG_ENDINGS)}".strip())
        add(LITERAL, f"{cap(clause)}. {rng.choice(NEG_ENDINGS)}".strip())
        add(LITERAL, f"I hate that {clause}.")
        add(LITERAL, f"Why is it that {clause}?")
        add(LITERAL, f"Unfortunately {clause} and I need help.")
        add(LITERAL, f"{cap(clause)} 😡")

    for clause, ger in GOOD:
        for opener in rng.sample(PRAISE_OPENERS, 6):
            add(LITERAL, f"{opener}{rng.choice(['!', ',', '.'])} {cap(clause)}.")
        for end in rng.sample(PRAISE_ENDINGS, 4):
            add(LITERAL, f"{cap(clause)}. {end}")
        for frame in rng.sample(LOVE_FRAMES, 4):
            add(LITERAL, frame.format(c=clause) + ".")
        for frame in rng.sample(THANKS_FRAMES[:4], 2):
            add(LITERAL, frame.format(g=ger) + ".")
        for frame in rng.sample(SINCERE_EXTRA, 3):
            add(LITERAL, frame.format(c=clause, C=cap(clause)))
        add(LITERAL, f"{cap(clause)} {rng.choice(EMOJI_UP)}")
        add(LITERAL, f"{rng.choice(PRAISE_OPENERS).lower()} {clause} {rng.choice(SLANG)}")
        add(LITERAL, f"{cap(clause)}.")
        for frame in rng.sample(MOCK_COMPLAINT_FRAMES, 2):
            add(MOCK_COMPLAINT, frame.format(c=clause))

    # Honest mixed opinions: praise and a problem together are not sarcasm.
    for _ in range(260):
        good, bad = rng.choice(GOOD)[0], rng.choice(BAD)[0]
        add(LITERAL, rng.choice([
            f"{cap(good)}, but {bad}.", f"{cap(bad)}, although {good}.", f"{cap(good)}. However, {bad}.",
            f"{rng.choice(PRAISE_OPENERS)} that {good}, but sadly {bad}.", f"{cap(good)} but {bad}.",
        ]))
    for want in REQUESTS:
        for frame in ["Please {w}.", "It would be great if you could {w}.", "Can you {w}?", "I suggest you {w}.",
                      "Love the service, just {w}.", "You should {w}."]:
            add(LITERAL, frame.format(w=want))
    for q in QUERIES:
        for frame in ["{q}?", "Hi, {q}?", "Quick question: {q}?", "{q}? Thanks."]:
            add(LITERAL, frame.format(q=q))
    return rows


def isarcasm_train():
    rows = []
    with open(os.path.join(DATA_DIR, "train.En.csv"), encoding="utf-8") as f:
        for r in csv.DictReader(f):
            text = (r.get("tweet") or "").strip()
            if not text:
                continue
            sarcastic = r["sarcastic"].strip() == "1"
            rows.append((text, MOCK_PRAISE if sarcastic else LITERAL))
            rephrase = (r.get("rephrase") or "").strip()
            if sarcastic and rephrase:
                rows.append((rephrase, LITERAL))
    return rows


def isarcasm_test():
    with open(os.path.join(DATA_DIR, "task_A_En_test.csv"), encoding="utf-8") as f:
        return [(r["text"].strip(), int(r["sarcastic"])) for r in csv.DictReader(f)]


def eval_file(name):
    rows = []
    with open(os.path.join(ROOT, "ml", "eval", name), encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line and not line.startswith("#"):
                sarcasm, sentiment, intent, category, text = line.split("|", 4)
                rows.append({"sarcasm": sarcasm, "sentiment": sentiment, "intent": intent,
                             "category": category, "text": text})
    return rows


def key(text):
    return re.sub(r"[^a-z0-9]+", " ", text.lower()).strip()


def splits(seed=7):
    """Returns (train, validation). Anything matching a test or hand-written
    validation sentence is removed from training, and repeats are dropped."""
    held_out = {key(r["text"]) for n in ("sarcasm_test.txt", "sarcasm_dev.txt") for r in eval_file(n)}
    held_out |= {key(t) for t, _ in isarcasm_test()}
    rng = random.Random(seed)
    seen, train, val = set(), [], []
    for source, rows in (("tweets", isarcasm_train()), ("feedback", authored(seed))):
        rows = list(rows)
        rng.shuffle(rows)
        for text, label in rows:
            k = key(text)
            if not k or k in seen or k in held_out:
                continue
            seen.add(k)
            (val if rng.random() < 0.1 else train).append((text, label, source))
    rng.shuffle(train)
    return train, val


if __name__ == "__main__":
    train, val = splits()
    for name, rows in (("train", train), ("validation", val)):
        counts = {}
        for _, label, source in rows:
            counts[(source, label)] = counts.get((source, label), 0) + 1
        print(name, len(rows), sorted(counts.items()))
    print("iSarcasmEval test", len(isarcasm_test()), "sarcastic", sum(l for _, l in isarcasm_test()))
