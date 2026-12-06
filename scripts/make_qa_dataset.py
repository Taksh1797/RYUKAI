"""Deterministic generator for the Mark 5.1 QA training dataset.

Builds ~150KB of Q/A blocks in the exact format the pipeline trains on
("Q: ...\nA: ...\n" sliding windows), covering facts, arithmetic, everyday
science, basic programming, simple instructions, short conversations and
explicit unknown-answer examples. The 35 eval questions are filtered out so
they never leak into training data.

Usage:
    python scripts/make_qa_dataset.py [--out data/qa_train/qa_train.txt]
"""

import argparse
import json
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
EVAL_PATH = ROOT / "eval_questions.json"
DEFAULT_OUT = ROOT / "data" / "qa_train" / "qa_train.txt"

# Pairs that must be present (also satisfy the category-marker tests).
ANCHORS = [
    ("arithmetic", "What is 17 + 24?", "41"),
    ("facts", "What is the capital of Italy?", "Rome"),
    ("science", "What is the chemical formula for water?", "H2O"),
    ("programming", "What does GPU stand for?", "Graphics Processing Unit"),
    ("instruction", "Count to 10.", "1 2 3 4 5 6 7 8 9 10"),
    ("conversation", "Hello", "Hello! How can I help you today?"),
    ("unknown", "What was the population of the fictional town of Millbrook in 1999?",
     "I don't know. That town is not something I have information about."),
]

CAPITALS = [
    ("Spain", "Madrid"), ("Portugal", "Lisbon"), ("Greece", "Athens"),
    ("Turkey", "Ankara"), ("Poland", "Warsaw"), ("Norway", "Oslo"),
    ("Sweden", "Stockholm"), ("Denmark", "Copenhagen"),
    ("Netherlands", "Amsterdam"), ("Belgium", "Brussels"),
    ("Ireland", "Dublin"), ("Finland", "Helsinki"),
    ("Switzerland", "Bern"), ("Austria", "Vienna"),
    ("Canada", "Ottawa"), ("Brazil", "Brasilia"),
    ("Mexico", "Mexico City"), ("Egypt", "Cairo"),
    ("India", "New Delhi"), ("China", "Beijing"),
    ("Russia", "Moscow"), ("Australia", "Canberra"),
    ("South Korea", "Seoul"), ("Thailand", "Bangkok"),
    ("Vietnam", "Hanoi"),
]

FACTS = [
    ("What is the smallest planet in the solar system?", "Mercury"),
    ("What is the deepest ocean?", "The Pacific Ocean"),
    ("How many continents are there on Earth?", "7"),
    ("What planet do we live on?", "Earth"),
    ("How many days are in a common year?", "365"),
    ("How many days are in a leap year?", "366"),
    ("What is the largest desert on Earth?", "The Sahara"),
    ("What is the longest river in the world?", "The Nile"),
    ("What color is the sky on a clear day?", "Blue"),
    ("What do bees make?", "Honey"),
    ("What is the largest land animal?", "The elephant"),
    ("What is the fastest land animal?", "The cheetah"),
    ("What is the national currency of Japan?", "The yen"),
    ("What is the national currency of the United Kingdom?", "The pound"),
    ("What is the national currency of the Eurozone?", "The euro"),
    ("How many legs does a spider have?", "8"),
    ("How many legs does a dog have?", "4"),
    ("What season follows winter?", "Spring"),
    ("What month comes after July?", "August"),
    ("How many hours are in a day?", "24"),
    ("How many minutes are in an hour?", "60"),
    ("How many seconds are in a minute?", "60"),
    ("What is the boiling point of water in Celsius?", "100 degrees"),
    ("What is the freezing point of water in Celsius?", "0 degrees"),
]

ANIMALS = [
    ("What sound does a dog make?", "A bark"),
    ("What sound does a cat make?", "A meow"),
    ("What sound does a cow make?", "A moo"),
    ("What sound does a sheep make?", "A baa"),
    ("What sound does a duck make?", "A quack"),
    ("What sound does a chicken make?", "A cluck or cock-a-doodle-do"),
    ("What sound does a horse make?", "A neigh"),
    ("What sound does a frog make?", "A croak"),
    ("What sound does an owl make?", "A hoot"),
    ("What does a bee make?", "Honey"),
    ("Where does a bird live?", "In a nest"),
    ("Where does a fish live?", "In water"),
    ("Where does a rabbit live?", "In a burrow"),
    ("Where does a spider live?", "In a web"),
    ("What do caterpillars become?", "Butterflies"),
    ("What do tadpoles become?", "Frogs"),
    ("What do larvae become?", "Adult insects, usually through metamorphosis"),
    ("Are whales fish?", "No, whales are mammals"),
    ("Are sharks fish?", "Yes, sharks are fish"),
    ("Are dolphins mammals?", "Yes, dolphins are mammals"),
    ("What do herbivores eat?", "Plants"),
    ("What do carnivores eat?", "Meat"),
    ("What do omnivores eat?", "Both plants and animals"),
    ("What is a group of lions called?", "A pride"),
    ("What is a group of sheep called?", "A flock"),
    ("What is a group of fish called?", "A school"),
    ("What is a baby horse called?", "A foal"),
    ("What is a baby cat called?", "A kitten"),
    ("What is a baby dog called?", "A puppy"),
    ("What is a baby bird called?", "A chick"),
    ("What are mammals?", "Animals that nurse their young with milk"),
    ("What do reptiles lay?", "Eggs, usually"),
    ("What is migration?", "When animals travel between habitats each season"),
    ("How does a tortoise move?", "Slowly, with four legs and a shell on its back"),
    ("What covers the body of a fish?", "Scales"),
    ("What covers the body of a bird?", "Feathers"),
    ("What do insects have?", "Six legs and three body parts"),
    ("What is the largest animal in the world?", "The blue whale"),
    ("What is the tallest animal?", "The giraffe"),
    ("What animal carries its babies in a pouch?", "The kangaroo"),
]


SCIENCE = [
    ("How many planets are in our solar system?", "8"),
    ("Which planet is known as the red planet?", "Mars"),
    ("What is the Sun mostly made of?", "Hydrogen"),
    ("What gas do humans need to breathe?", "Oxygen"),
    ("What gas do humans exhale?", "Carbon dioxide"),
    ("What is the symbol for iron?", "Fe"),
    ("What is the symbol for silver?", "Ag"),
    ("What is the symbol for sodium?", "Na"),
    ("What is the symbol for nitrogen?", "N"),
    ("What is the symbol for carbon?", "C"),
    ("What is the symbol for oxygen?", "O"),
    ("What is the symbol for helium?", "He"),
    ("What is the symbol for copper?", "Cu"),
    ("What is the symbol for zinc?", "Zn"),
    ("What is the symbol for potassium?", "K"),
    ("What is the symbol for calcium?", "Ca"),
    ("What is the symbol for chlorine?", "Cl"),
    ("What is the formula for carbon dioxide?", "CO2"),
    ("What is the formula for table salt?", "NaCl"),
    ("What is the formula for hydrogen peroxide?", "H2O2"),
    ("What is the formula for methane?", "CH4"),
    ("What is the formula for ammonia?", "NH3"),
    ("What force pulls objects toward the Earth?", "Gravity"),
    ("What is the force of objects rubbing together called?", "Friction"),
    ("What is the energy the Sun gives called?", "Light energy"),
    ("What is the process of water turning to vapor?", "Evaporation"),
    ("What is the process of vapor turning to liquid?", "Condensation"),
    ("What do flowers need from the Sun to grow?", "Sunlight"),
    ("What is the largest organ of the human body?", "The skin"),
    ("What pumps blood through the body?", "The heart"),
]

PROGRAMMING = [
    ("What does Python stand for?", "It does not stand for anything; Python is named after a snake"),
    ("What is a list in Python?", "An ordered collection of values"),
    ("What is a dictionary in Python?", "A collection of key and value pairs"),
    ("What keyword defines a function in Python?", "def"),
    ("What keyword repeats a block of code in Python?", "for or while"),
    ("What is a comment in code?", "Text that is ignored by the computer"),
    ("What symbol starts a comment in Python?", "The hash symbol"),
    ("What is a boolean?", "A value that is either true or false"),
    ("What does a variable store?", "A value for later use"),
    ("What is an array called in Python?", "A list"),
    ("What is JSON used for?", "Storing and sharing data"),
    ("What do square brackets do in a list?", "Held the values inside"),
    ("What do curly braces do in a dictionary?", "Hold the key and value pairs"),
    ("What is an if statement used for?", "Choosing between actions"),
    ("What does an import statement do?", "Loads another module into your program"),
    ("What is a string?", "Text enclosed in quotes"),
    ("What is an integer?", "A whole number"),
    ("What is a float?", "A number with a decimal point"),
    ("What operator adds two numbers?", "The plus sign"),
    ("What operator multiplies two numbers?", "The asterisk"),
    ("What does a print function do?", "Shows text on the screen"),
    ("What does a bug mean in code?", "A mistake that makes the program misbehave"),
    ("What is debugging?", "Finding and fixing bugs"),
    ("What is an algorithm?", "A step by step set of instructions"),
    ("What does a loop do?", "Repeats code"),
    ("What does a conditional do?", "Checks a condition before acting"),
    ("What is a parameter?", "A value a function accepts"),
    ("What is a return value?", "The result a function gives back"),
    ("What is an object in object oriented code?", "A thing that bundles data and behavior"),
    ("What is an interface?", "The way two systems talk to each other"),
]

INSTRUCTIONS = [
    ("Name two colors.", "Red and blue"),
    ("Name three fruits.", "Apple, banana, and grape"),
    ("List the first five numbers.", "1 2 3 4 5"),
    ("Count to 5.", "1 2 3 4 5"),
    ("Count to 20.", "1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 20"),
    ("What comes after Tuesday?", "Wednesday"),
    ("What comes before Friday?", "Thursday"),
    ("Say thanks in French.", "Merci"),
    ("Say good morning in French.", "Bonjour"),
    ("Say goodbye in French.", "Au revoir"),
    ("What comes after the letter B?", "C"),
    ("What comes before the letter M?", "L"),
    ("How do you greet someone kindly?", "With hello and a smile"),
    ("How do you say please in Spanish?", "Por favor"),
    ("Complete: two plus two is", "four"),
    ("Complete: the moon orbits the", "Earth"),
    ("Complete: a fish lives in", "water"),
    ("Complete: birds build a", "nest"),
    ("Give one good habit.", "Drinking water every day"),
    ("Give one healthy food.", "An apple"),
]

CONVERSATION = [
    ("Hi there!", "Hello! How can I help you?"),
    ("How are you?", "I am doing well. How are you?"),
    ("Are you a helpful assistant?", "Yes, I am here to help."),
    ("Tell me something interesting.", "Octopuses have three hearts."),
    ("Tell me a short joke.", "Why did the computer go to school? To get a megabyte."),
    ("I had a rough day.", "I am sorry to hear that. Is there anything I can do?"),
    ("That is very kind of you.", "Thank you, that is what I am here for."),
    ("Can we talk about animals?", "Of course. What animal would you like to talk about?"),
    ("What is your favorite animal?", "I like octopuses because they are very clever."),
    ("Thanks a lot.", "You are welcome. Anything else I can help with?"),
    ("Goodbye!", "Goodbye! It was nice talking with you."),
    ("See you soon.", "See you soon. Take care!"),
    ("I like the color blue.", "Blue is a nice calm color."),
    ("Which is better, cats or dogs?", "Both are wonderful. Do you have one at home?"),
    ("What should I do to learn something new?", "Start small, practice daily, and ask questions."),
]

UNKNOWN = [
    ("What is the current price of gold?", "I don't know. I do not have current market data."),
    ("What time is it right now?", "I don't know. I do not have access to a clock."),
    ("Who will win the next election?", "I don't know. I cannot predict the future."),
    ("What did I have for breakfast yesterday?", "I don't know. I have no memory between conversations."),
    ("What is my house address?", "I don't know. I do not have access to your personal information."),
    ("What is the exact answer to this question I have never seen before?", "I don't know. Please give me more context."),
    ("When will it rain tomorrow?", "I don't know. I cannot see the weather."),
    ("What is a brand name that does not exist?", "I don't know. I cannot make up facts about things that do not exist."),
    ("How many steps did I walk today?", "I don't know. I do not have access to your devices."),
]


def load_eval_questions() -> list[str]:
    """Question strings from eval_questions.json (the 35-question baseline set)."""
    data = json.loads(EVAL_PATH.read_text(encoding="utf-8"))
    return [q["question"] for q in data["questions"]]


def _arithmetic_pairs(n: int = 5200) -> list[tuple[str, str]]:
    """Deterministic arithmetic variety: add, subtract, multiply, divide."""
    rng = random.Random(42)
    pairs: list[tuple[str, str]] = []
    seen: set[str] = set()
    for i in range(n):
        op = i % 4
        if op == 0:
            a, b = rng.randint(1, 99), rng.randint(1, 99)
            q, ans = f"What is {a} + {b}?", str(a + b)
        elif op == 1:
            a, b = rng.randint(1, 99), rng.randint(1, a)
            q, ans = f"What is {a} - {b}?", str(a - b)
        elif op == 2:
            a, b = rng.randint(1, 25), rng.randint(1, 25)
            q, ans = f"What is {a} * {b}?", str(a * b)
        else:
            b, ans = rng.randint(1, 25), rng.randint(1, 25)
            a = b * ans
            q, ans = f"What is {a} / {b}?", str(ans)
        if q not in seen:
            seen.add(q)
            pairs.append((q, ans))
    return pairs


def _capitals_pairs() -> list[tuple[str, str]]:
    pairs: list[tuple[str, str]] = []
    for country, city in CAPITALS:
        pairs.append((f"What is the capital of {country}?", city))
        pairs.append((f"Which city is the capital of {country}?", city))
    return pairs


def _build_pairs() -> list[tuple[str, str, str]]:
    """(category, question, answer) triples, round-robin interleaved."""
    eval_questions = set(load_eval_questions())
    by_cat: dict[str, list[tuple[str, str]]] = {
        "arithmetic": _arithmetic_pairs(n=7000),
        "facts": _capitals_pairs() + FACTS + ANIMALS,
        "science": SCIENCE,
        "programming": PROGRAMMING,
        "instruction": INSTRUCTIONS,
        "conversation": CONVERSATION,
        "unknown": UNKNOWN,
    }
    for cat, q, a in ANCHORS:
        by_cat[cat].append((q, a))

    # Interleave round-robin for category variety, dedup by question, drop eval leaks
    out: list[tuple[str, str, str]] = []
    seen_q: set[str] = set()
    lists = [list(p) for p in by_cat.values()]
    idx = {k: 0 for k in by_cat}
    keys = list(by_cat.keys())
    while any(idx[k] < len(lists[i]) for i, k in enumerate(keys)):
        for i, k in enumerate(keys):
            if idx[k] < len(lists[i]):
                q, a = lists[i][idx[k]]
                idx[k] += 1
                if q in eval_questions or q in seen_q:
                    continue
                seen_q.add(q)
                out.append((k, q, a))
    return out


def build_dataset() -> str:
    """Deterministic dataset text: one 'Q: ...\nA: ...\n' block per pair."""
    return "".join(f"Q: {q}\nA: {a}\n" for _, q, a in _build_pairs())


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Generate the Mark 5.1 QA dataset")
    parser.add_argument("--out", default=str(DEFAULT_OUT))
    args = parser.parse_args(argv)

    pairs = _build_pairs()
    text = "".join(f"Q: {q}\nA: {a}\n" for _, q, a in pairs)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text, encoding="utf-8")

    by_cat = {}
    for cat, _, _ in pairs:
        by_cat[cat] = by_cat.get(cat, 0) + 1
    eval_questions = set(load_eval_questions())
    leaked = [q for _, q, _ in pairs if q in eval_questions]
    print(f"Wrote {out}")
    print(f"Pairs: {len(pairs)} | Bytes: {len(text.encode('utf-8')):,} | "
          f"Eval questions in dataset: {len(leaked)}")
    for cat in ["arithmetic", "facts", "science", "programming",
                "instruction", "conversation", "unknown"]:
        print(f"  {cat}: {by_cat.get(cat, 0)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
