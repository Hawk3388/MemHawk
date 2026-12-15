"""Seeded, procedural chat scenarios for the MemHawk benchmark.

Every scenario is a sequence of chat sessions in which facts are stated,
changed, chatted about and buried between unrelated exchanges. Questions
("probes") are asked between sessions. Ground truth is expressed as evidence
strings (the fact values), never as document IDs, so an engine may store and
chunk memories however it likes.

Overfitting protection:

* Each seed produces different entities, values, phrasings and orderings.
* All phrasings, entity names and filler exchanges exist in two disjoint
  pools. ``dev`` scenarios only use the dev pool, ``holdout`` scenarios only
  the holdout pool. Tune on dev; report holdout.
"""

from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Callable

SPLITS = ("dev", "holdout")
SIZES = {
    # entities per slot type, sessions, turns per session (min, max)
    "small": {"entities": 2, "sessions": 6, "turns": (4, 7)},
    "medium": {"entities": 3, "sessions": 16, "turns": (5, 9)},
    "large": {"entities": 4, "sessions": 48, "turns": (6, 12)},
}


@dataclass(frozen=True)
class Variants:
    dev: tuple[str, ...]
    holdout: tuple[str, ...]

    def pick(self, rng: random.Random, split: str) -> str:
        return rng.choice(self.dev if split == "dev" else self.holdout)


def _v(dev: list[str], holdout: list[str]) -> Variants:
    return Variants(tuple(dev), tuple(holdout))


def _choice(options: list[str]) -> Callable[[random.Random], str]:
    return lambda rng: rng.choice(options)


MONTHS = [
    "January", "February", "March", "April", "May", "June", "July",
    "August", "September", "October", "November", "December",
]
WEEKDAYS = ["Mondays", "Tuesdays", "Wednesdays", "Thursdays", "Fridays"]
FIRST_NAMES = [
    "Jana", "Lukas", "Amira", "Tobias", "Mei", "Jonas", "Sofia", "Elias",
    "Hannah", "Mateo", "Leonie", "Kenji", "Clara", "Noah", "Ines", "Felix",
]
LAST_NAMES = [
    "Köhler", "Brandt", "Okafor", "Lindqvist", "Moreau", "Haas", "Tanaka",
    "Novak", "Ferreira", "Wagner", "Petrov", "Schulte", "Dubois", "Keller",
]
HOTEL_PREFIXES = ["Hotel", "Casa", "Pension", "Residenz", "Gasthof", "Maison"]
HOTEL_NAMES = [
    "Kranich", "Albero", "Seeblick", "Lindgren", "Aurora", "Morgenrot",
    "Bellavista", "Nordstern", "Olivia", "Fuchsbau", "Marigold", "Talblick",
]


def _date(rng: random.Random) -> str:
    return f"{rng.choice(MONTHS)} {rng.randint(1, 28)}"


def _person(rng: random.Random) -> str:
    return f"{rng.choice(FIRST_NAMES)} {rng.choice(LAST_NAMES)}"


def _hotel(rng: random.Random) -> str:
    return f"{rng.choice(HOTEL_PREFIXES)} {rng.choice(HOTEL_NAMES)}"


def _meeting(rng: random.Random) -> str:
    return (
        f"{rng.choice(WEEKDAYS)} at {rng.randint(8, 17)}:"
        f"{rng.choice(['00', '15', '30', '45'])}"
    )


@dataclass(frozen=True)
class SlotType:
    name: str
    topic: str
    entities: tuple[str, ...]
    make_value: Callable[[random.Random], str]
    state: Variants
    update: Variants
    ack: Variants
    ask: Variants
    ask_de: Variants
    pronoun_ask: Variants | None = None
    advice_request: Variants | None = None
    advice: Variants | None = None

    @property
    def singleton(self) -> bool:
        return not self.entities


# Entity pools are split by index parity (even: dev, odd: holdout). Confusable
# pairs therefore sit two positions apart so they always share a split.
SLOT_TYPES: tuple[SlotType, ...] = (
    SlotType(
        name="project_deadline",
        topic="project {e}",
        entities=(
            "Aster", "Borealis", "Astra", "Boreas", "Cobalt", "Juniper",
            "Corvid", "Halcyon", "Ember", "Granite", "Falcon", "Fjord",
        ),
        make_value=_date,
        state=_v(
            [
                "Quick note for later: project {e} has to be delivered by {v}.",
                "Please keep in mind that the final deadline for {e} is {v}.",
            ],
            [
                "Heads-up, {e} ships on {v} at the very latest.",
                "We committed to {v} as the hand-off date for project {e}.",
            ],
        ),
        update=_v(
            [
                "Change of plans: {e} slipped, the new deadline is {v}.",
                "The client moved project {e}; it is now due on {v} instead of {old}.",
            ],
            [
                "Update on {e}: they pushed the delivery to {v}.",
                "Scratch the old date for {e}, we now hand it over on {v}.",
            ],
        ),
        ack=_v(["Noted, {e} is due on {v}."], ["Okay, {v} for {e}. Got it."]),
        ask=_v(
            ["When is project {e} due?", "What's the deadline for {e}?"],
            [
                "By what date do we need to hand over {e}?",
                "How long do we have left on project {e}, what's the due date?",
            ],
        ),
        ask_de=_v(
            ["Bis wann muss Projekt {e} fertig sein?"],
            ["Wann ist die Abgabe für {e}?"],
        ),
        pronoun_ask=_v(["When is it due again?"], ["And what's the due date there?"]),
    ),
    SlotType(
        name="client_contact",
        topic="our client {e}",
        entities=(
            "Brightwater Logistics", "Vela Robotics", "Brightway Logistics",
            "Velar Robotics", "Nordlicht Energie", "Kestrel Insurance",
            "Oakmont Dental", "Tidewater Foods", "Lumen Pay", "Quarry Labs",
            "Sundance Media", "Harbor & Pine",
        ),
        make_value=_person,
        state=_v(
            [
                "For {e}, our main contact person is {v}.",
                "If anything comes up with {e}, talk to {v}, who handles the account on their side.",
            ],
            [
                "The person to reach at {e} is {v}.",
                "Our point of contact at {e} is {v} from their operations team.",
            ],
        ),
        update=_v(
            [
                "Our contact at {e} changed, {v} took over the account.",
                "Heads-up: {v} replaced {old} as our contact at {e}.",
            ],
            [
                "We'll be dealing with {v} at {e} from now on.",
                "The account at {e} moved to {v}, so please use that contact going forward.",
            ],
        ),
        ack=_v(["Got it, {v} is the contact at {e}."], ["Noted: {e} goes through {v}."]),
        ask=_v(
            ["Who is our contact person at {e}?", "Whom should I email at {e}?"],
            ["Who handles our account at {e}?", "Which person do we deal with at {e}?"],
        ),
        ask_de=_v(
            ["Wer ist unser Ansprechpartner bei {e}?"],
            ["Mit wem spreche ich bei {e}?"],
        ),
        pronoun_ask=_v(
            ["Who's our contact person there?"],
            ["Who should I reach out to over there?"],
        ),
    ),
    SlotType(
        name="hotel_booking",
        topic="the {e} trip",
        entities=(
            "Kyoto", "Vienna", "Tokyo", "Venice", "Lisbon", "Seville",
            "Porto", "Krakow", "Salzburg", "Bergen", "Copenhagen", "Ljubljana",
        ),
        make_value=_hotel,
        state=_v(
            [
                "I booked {v} for our stay in {e}.",
                "For the {e} trip we're staying at {v}.",
            ],
            [
                "Accommodation in {e} is sorted: {v}.",
                "We'll sleep at {v} while we're in {e}.",
            ],
        ),
        update=_v(
            [
                "I had to cancel the first hotel in {e}; we're now at {v}.",
                "Small change for {e}: we switched from {old} to {v}.",
            ],
            [
                "New booking for {e}: {v}.",
                "The place in {e} fell through, so I rebooked us at {v}.",
            ],
        ),
        ack=_v(["Great, {v} in {e} it is."], ["Okay, {e}: {v}."]),
        ask=_v(
            ["Which hotel did we book in {e}?", "Where are we staying in {e}?"],
            [
                "What's the name of our accommodation in {e}?",
                "Remind me where we sleep during the {e} trip?",
            ],
        ),
        ask_de=_v(
            ["In welchem Hotel übernachten wir in {e}?"],
            ["Wo sind wir in {e} untergebracht?"],
        ),
        pronoun_ask=_v(["Which hotel did we book there?"], ["Where are we sleeping there?"]),
    ),
    SlotType(
        name="service_stack",
        topic="{e}",
        entities=(
            "the billing service", "the search backend", "the billing worker",
            "the search indexer", "the analytics pipeline", "the notification service",
            "the mobile API", "the admin dashboard", "the auth gateway",
            "the reporting service", "the image pipeline", "the payments ledger",
        ),
        make_value=_choice(
            [
                "PostgreSQL 16", "ClickHouse", "Elasticsearch 8", "OpenSearch 2",
                "Redis 8", "Kafka", "RabbitMQ", "NATS JetStream", "DuckDB",
                "MongoDB 7", "Cassandra", "Valkey", "Memcached", "TimescaleDB",
                "CockroachDB", "Meilisearch", "Typesense", "MariaDB 11",
            ]
        ),
        state=_v(
            ["We decided to build {e} on {v}.", "Final call: {e} will use {v}."],
            ["For {e} we're going with {v}.", "Decision made, {v} powers {e}."],
        ),
        update=_v(
            ["We're migrating {e} to {v}.", "We dropped {old} for {e} and switched to {v}."],
            [
                "After the load test we moved {e} over to {v}.",
                "New plan for {e}: {v} replaces the old setup.",
            ],
        ),
        ack=_v(["Understood, {v} for {e}."], ["Okay, {e} runs on {v}."]),
        ask=_v(
            ["What did we pick for {e}?", "Which technology does {e} use?"],
            ["What's {e} built on?", "Which stack did we settle on for {e}?"],
        ),
        ask_de=_v(["Was verwenden wir für {e}?"], ["Worauf basiert {e}?"]),
        pronoun_ask=_v(
            ["What are we using for that again?"],
            ["Which technology did we settle on there?"],
        ),
        advice_request=_v(["What would you use for {e}?"], ["Any recommendation for {e}?"]),
        advice=_v(
            ["I'd go with {v} for {e}; it fits the expected load well."],
            ["For {e} I recommend {v}, it keeps operations simple."],
        ),
    ),
    SlotType(
        name="pet_medication",
        topic="{e}",
        entities=(
            "my dog Luna", "my cat Nala", "Maria's cat Luna", "Tom's cat Nala",
            "my dog Milo", "my dog Bruno", "my cat Oskar", "my dog Pepper",
            "my rabbit Lilo", "my cat Mia", "my dog Kira", "my cat Simba",
        ),
        make_value=_choice(
            [
                "Apoquel 16 mg", "Carprofen 50 mg", "Metacam drops",
                "Cytopoint injection", "Gabapentin 100 mg", "Prednisolone 5 mg",
                "Enrofloxacin 50 mg", "Omeprazole 10 mg", "Thyronorm 5 mg",
                "Vetmedin 2.5 mg", "Synulox 250 mg", "Frontline Plus",
            ]
        ),
        state=_v(
            [
                "The vet said {e} needs {v} every morning.",
                "Reminder: {e} gets {v} with dinner.",
            ],
            [
                "Prescription for {e}: {v}, daily.",
                "Since the checkup, {e} takes {v}.",
            ],
        ),
        update=_v(
            [
                "The vet changed the medication for {e} to {v}.",
                "We stopped {old} for {e}; it's {v} now.",
            ],
            [
                "New prescription for {e}: {v}.",
                "After the follow-up the vet put {e} on {v}.",
            ],
        ),
        ack=_v(["Noted, {v} for {e}."], ["Okay, {e} takes {v}."]),
        ask=_v(
            ["What medication does {e} need?", "What did the vet prescribe for {e}?"],
            ["Which medicine is {e} on?", "What do I have to give {e} every day?"],
        ),
        ask_de=_v(
            ["Welches Medikament braucht {e}?"],
            ["Was hat der Tierarzt {e} verschrieben?"],
        ),
        pronoun_ask=_v(
            ["What do we have to give that one again?"],
            ["Which medicine was prescribed there?"],
        ),
    ),
    SlotType(
        name="team_meeting",
        topic="{e}",
        entities=(
            "the design sync", "the backend standup", "the design review",
            "the frontend standup", "the marketing review", "the security council",
            "the hiring panel", "the data guild", "the release review",
            "the customer council", "the platform retro", "the finance check-in",
        ),
        make_value=_meeting,
        state=_v(
            [
                "From now on {e} happens on {v}.",
                "Please remember that {e} is scheduled for {v}.",
            ],
            ["We set {e} to {v}.", "Put {e} in the calendar: {v}."],
        ),
        update=_v(
            ["We moved {e} to {v}.", "The new slot for {e} is {v}, not {old} anymore."],
            ["Calendar change: {e} is now {v}.", "Heads-up, {e} got rescheduled to {v}."],
        ),
        ack=_v(["Got it, {e} on {v}."], ["Okay, {v} for {e}."]),
        ask=_v(
            ["When does {e} take place?", "What's the time slot for {e}?"],
            ["When do we meet for {e}?", "On which day and time is {e}?"],
        ),
        ask_de=_v(["Wann findet {e} statt?"], ["An welchem Tag ist {e}?"]),
        pronoun_ask=_v(
            ["When does it take place again?"],
            ["What's the slot for that one?"],
        ),
    ),
    SlotType(
        name="home_city",
        topic="where I live",
        entities=(),
        make_value=_choice(
            [
                "Freiburg", "Leipzig", "Münster", "Regensburg", "Heidelberg",
                "Bremen", "Dresden", "Kassel", "Augsburg", "Rostock", "Erfurt",
                "Potsdam",
            ]
        ),
        state=_v(
            ["By the way, I live in {v} now.", "I recently moved to {v}."],
            ["My home is in {v} these days.", "We settled down in {v} last year."],
        ),
        update=_v(
            ["Big news: I moved from {old} to {v}.", "New address: I live in {v} now."],
            ["We relocated again, home is {v} now.", "I left {old}; my new place is in {v}."],
        ),
        ack=_v(["Nice, {v} it is."], ["Noted, you live in {v}."]),
        ask=_v(
            ["Which city do I live in?", "Where is my home?"],
            ["Where am I living at the moment?", "What's my current city of residence?"],
        ),
        ask_de=_v(["In welcher Stadt wohne ich?"], ["Wo wohne ich gerade?"]),
    ),
    SlotType(
        name="food_allergy",
        topic="my food allergy",
        entities=(),
        make_value=_choice(
            [
                "peanuts", "shellfish", "sesame", "hazelnuts", "celery",
                "mustard", "lupin", "buckwheat",
            ]
        ),
        state=_v(
            [
                "Please remember that I'm allergic to {v}.",
                "Important for restaurant tips: I can't eat {v}, I'm allergic.",
            ],
            [
                "I react badly to {v}, it's a real allergy.",
                "My allergist confirmed an allergy to {v}.",
            ],
        ),
        update=_v(
            [
                "Turns out my allergy test was wrong, it's actually {v}, not {old}.",
                "Correction: my allergy is to {v}.",
            ],
            [
                "New test result: the allergy is {v}.",
                "The doctor revised it, {v} is my allergen now.",
            ],
        ),
        ack=_v(["Noted, no {v} for you."], ["Understood, I'll avoid {v} in suggestions."]),
        ask=_v(
            ["What am I allergic to?", "Which food allergy do I have?"],
            [
                "Which ingredient must restaurants avoid for me?",
                "What food triggers my allergy?",
            ],
        ),
        ask_de=_v(["Wogegen bin ich allergisch?"], ["Welche Lebensmittelallergie habe ich?"]),
    ),
    SlotType(
        name="car",
        topic="my car",
        entities=(),
        make_value=_choice(
            [
                "Skoda Octavia", "VW ID.3", "Toyota Corolla", "Tesla Model 3",
                "Renault Zoe", "BMW i3", "Mazda 3", "Kia Niro", "Opel Corsa",
                "Hyundai Kona", "Fiat 500", "Volvo XC40",
            ]
        ),
        state=_v(
            ["I drive a {v}, in case that matters for parking.", "My car is a {v}."],
            ["We own a {v}.", "The car I use daily is a {v}."],
        ),
        update=_v(
            ["I sold the {old}; now I drive a {v}.", "New car: a {v}."],
            ["We replaced our car with a {v}.", "I switched cars, it's a {v} now."],
        ),
        ack=_v(["Nice, a {v}."], ["Got it, a {v}."]),
        ask=_v(
            ["What car do I drive?", "Which car do I have?"],
            ["What's the model of my car?", "Which vehicle do I own?"],
        ),
        ask_de=_v(["Welches Auto fahre ich?"], ["Was für ein Auto habe ich?"]),
    ),
)

GENERIC_ACK = _v(
    ["Got it, I'll keep that in mind.", "Noted.", "Thanks, I've saved that."],
    ["Understood.", "Alright, noted for later.", "Okay, I'll remember."],
)
ADVICE_FOLLOWUP = _v(
    ["Alright, let's go with that.|Great, I'll note it as the decision."],
    ["Sounds good, do it.|Perfect, noted."],
)
CHATTER = _v(
    [
        "How is {topic} going overall?|I don't have anything new on {topic}; let me know if something changes.",
        "Can you remind me to check on {topic} later this week?|Sure, I'll bring up {topic} again later this week.",
    ],
    [
        "Any thoughts on keeping {topic} organized?|A short checklist usually helps with things like {topic}.",
        "I'm a bit stressed about {topic}.|That's understandable, let's take {topic} one step at a time.",
    ],
)
INTRO = _v(
    ["Let's talk about {topic} for a moment.|Sure, what would you like to know about {topic}?"],
    ["Quick question regarding {topic}.|Go ahead."],
)
SWITCH_HISTORY = _v(
    ["We were just going over {topic}.|Right, {topic} is moving along."],
    ["I spent the morning on {topic}.|Sounds like a productive morning."],
)
SWITCH_PREFIX = _v(["Different question: "], ["Switching topics, "])
MULTI_JOIN = _v(["Two things: {a} Also, {b}"], ["{a} Plus, {b}"])

# Name variants: real users misspell names, inflect them and use other forms
# than the one stored. {g} is the German genitive of the entity's name.
INFLECTED_ASK = {
    "project_deadline": _v(["Wann ist {g} Deadline?"], ["Bis wann läuft {g} Abgabefrist?"]),
    "pet_medication": _v(
        ["Was steht auf {g} Rezept?"], ["Welches Medikament gehört zu {g} Behandlung?"]
    ),
}
# German exonyms of hotel cities; dev and holdout cities follow the entity split.
CITY_ALIASES = {
    "Tokyo": "Tokio", "Lisbon": "Lissabon", "Copenhagen": "Kopenhagen",
    "Vienna": "Wien", "Venice": "Venedig", "Seville": "Sevilla",
    "Krakow": "Krakau", "Ljubljana": "Laibach",
}
SHORT_NAME_ASK = _v(
    ["Who's our contact at {e} again?"], ["Which person handles {e} for us?"]
)
VOWELS = "aeiou"
NEGATIVE_SLOT_QUESTIONS = _v(
    [
        "What's my blood type?",
        "Which bank am I with?",
        "What is my shoe size?",
        "What's my sister's name?",
    ],
    [
        "What's my favorite band?",
        "Which gym am I a member of?",
        "What's my license plate number?",
        "When is my partner's birthday?",
    ],
)
FILLER = _v(
    [
        "Can you explain what a hash map is?|A hash map stores key-value pairs and uses a hash function to find the bucket for a key, so lookups are usually constant time. Collisions are handled with chaining or open addressing.",
        "Give me a quick tip for better sleep.|Keep a consistent bedtime, avoid screens for the last half hour and keep the room cool and dark. Small routines matter more than any single trick.",
        "How do I politely decline a meeting?|Thank the organizer, say briefly that you can't contribute this time, and offer an alternative such as reading the notes afterwards.",
        "What's the difference between a list and a tuple in Python?|Lists are mutable and meant for collections that change; tuples are immutable and often used for fixed records or dictionary keys.",
        "Suggest a simple pasta recipe.|Cook spaghetti, toss it with olive oil, garlic, chili flakes and a bit of the cooking water, then finish with parsley and lemon zest.",
        "How many minutes should I run as a beginner?|Start with twenty to thirty minutes of alternating easy running and walking, three times a week, and increase slowly.",
        "Explain recursion in one paragraph.|A recursive function solves a problem by calling itself on a smaller version of it until it reaches a base case that can be answered directly.",
        "What's a good way to learn vocabulary?|Spaced repetition works well: review words just before you would forget them and use them in your own sentences.",
        "Why is the sky blue?|Sunlight is scattered by air molecules, and shorter blue wavelengths scatter much more strongly than red ones, so blue light reaches us from all directions.",
        "Help me phrase a friendly reminder email.|Something like: just a gentle reminder about the open item from last week, let me know if you need anything from my side to wrap it up.",
        "What is a good stretching routine after desk work?|Roll your shoulders, stretch your neck to each side, open the chest against a door frame and do a few slow hip flexor lunges.",
        "What does idempotent mean?|An operation is idempotent if applying it several times has the same effect as applying it once, which makes retries safe.",
    ],
    [
        "What is a binary search?|Binary search finds an item in a sorted list by repeatedly halving the search interval, which needs only logarithmic time.",
        "Any advice for staying focused while working from home?|Use a fixed start ritual, keep a separate work spot, and plan short breaks so you do not drift into long ones.",
        "How should I structure a short presentation?|Open with the problem, show two or three key points with one example each, and end with a clear request or takeaway.",
        "What's the difference between TCP and UDP?|TCP gives reliable, ordered delivery with connection setup; UDP is connectionless and faster but may lose or reorder packets.",
        "Give me a quick breakfast idea.|Overnight oats: mix oats with yogurt or milk, add fruit and a little honey, and leave them in the fridge overnight.",
        "How can I make my bike chain last longer?|Clean and lube it regularly, avoid extreme cross-chaining and replace it before it stretches too far.",
        "Explain what a closure is.|A closure is a function that keeps access to variables from the scope where it was created, even after that scope has finished.",
        "How do I keep basil alive on a windowsill?|Give it plenty of light, water it when the top of the soil is dry and pinch off flower buds so it keeps growing leaves.",
        "Why do we have leap years?|A solar year is about a quarter day longer than 365 days, so an extra day every four years keeps the calendar aligned with the seasons.",
        "Help me write a short thank-you note.|Thank you so much for your help this week, it made a real difference and I really appreciate the time you took.",
        "What is a good warm-up before lifting weights?|Do five minutes of light cardio, then a few dynamic mobility drills and one or two light sets of the first exercise.",
        "What does eventual consistency mean?|Replicas may briefly disagree after a write, but if no new writes happen they converge to the same value over time.",
    ],
)


UNITS = {
    "dev": [("kilometers", "miles", 0.621371), ("kilograms", "pounds", 2.20462)],
    "holdout": [("liters", "gallons", 0.264172), ("meters", "feet", 3.28084)],
}


def _parametric_filler(rng: random.Random, split: str) -> tuple[str, str]:
    """Unique, value-free small talk so filler does not repeat verbatim."""
    kind = rng.randrange(2)
    if split == "dev":
        if kind == 0:
            a, b = rng.randint(11, 99), rng.randint(11, 99)
            return f"Quick math: what is {a} times {b}?", f"{a} times {b} is {a * b}."
        src, dst, factor = rng.choice(UNITS["dev"])
        amount = rng.randint(2, 250)
        return (
            f"How many {dst} are {amount} {src}?",
            f"{amount} {src} are about {amount * factor:.1f} {dst}.",
        )
    if kind == 0:
        part, whole = rng.randint(2, 95), rng.randint(120, 900)
        return (
            f"What percentage of {whole} is {part}?",
            f"{part} is about {100 * part / whole:.1f} percent of {whole}.",
        )
    src, dst, factor = rng.choice(UNITS["holdout"])
    amount = rng.randint(2, 250)
    return (
        f"Convert {amount} {src} into {dst}, please.",
        f"That is roughly {amount * factor:.1f} {dst}.",
    )


def _lower_first(text: str) -> str:
    return text[:1].lower() + text[1:] if text else text


def _pair(template: str, **values: str) -> tuple[str, str]:
    user, assistant = template.split("|", 1)
    return user.format(**values), assistant.format(**values)


def _norm(text: str) -> str:
    return " ".join(text.split()).casefold()


def _msg(role: str, content: str) -> dict[str, str]:
    return {"role": role, "content": content}


class _Builder:
    def __init__(self, seed: int, split: str, size: str):
        if split not in SPLITS:
            raise ValueError(f"split must be one of {SPLITS}")
        if size not in SIZES:
            raise ValueError(f"size must be one of {sorted(SIZES)}")
        self.seed = seed
        self.split = split
        self.size = size
        self.config = SIZES[size]
        self.rng = random.Random(f"{split}:{size}:{seed}")
        # Separate stream so name-variant probes leave all other probes unchanged.
        self.variant_rng = random.Random(f"{split}:{size}:{seed}:variants")
        self.used_values: list[str] = []

    # -- values -------------------------------------------------------------
    def new_value(self, slot: SlotType) -> str:
        for _ in range(500):
            value = slot.make_value(self.rng)
            normalized = _norm(value)
            if any(
                normalized in _norm(other) or _norm(other) in normalized
                for other in self.used_values
            ):
                continue
            self.used_values.append(value)
            return value
        raise RuntimeError(f"Could not find a unique value for {slot.name}")

    def entity_pool(self, slot: SlotType) -> list[str]:
        parity = 0 if self.split == "dev" else 1
        return [e for i, e in enumerate(slot.entities) if i % 2 == parity]

    # -- scenario -----------------------------------------------------------
    def build(self) -> dict:
        rng = self.rng
        split = self.split
        sessions_count = self.config["sessions"]
        instances = []  # each: dict(id, slot, entity, topic)
        unused_entities: dict[str, list[str]] = {}
        for slot in SLOT_TYPES:
            if slot.singleton:
                instances.append(
                    {"id": slot.name, "slot": slot, "entity": "", "topic": slot.topic}
                )
                continue
            pool = self.entity_pool(slot)
            rng.shuffle(pool)
            count = min(self.config["entities"], len(pool) - 1)
            for entity in pool[:count]:
                instances.append(
                    {
                        "id": f"{slot.name}:{entity}",
                        "slot": slot,
                        "entity": entity,
                        "topic": slot.topic.format(e=entity),
                    }
                )
            unused_entities[slot.name] = pool[count:]

        # Plan facts: initial statement and optional updates per instance.
        last_state_session = max(1, int(sessions_count * 0.6))
        events_by_session: list[list[dict]] = [[] for _ in range(sessions_count)]
        timeline: dict[str, list[tuple[int, str]]] = {}
        for inst in instances:
            slot = inst["slot"]
            session = rng.randint(0, last_state_session - 1)
            value = self.new_value(slot)
            timeline[inst["id"]] = [(session, value)]
            events_by_session[session].append(
                {"kind": "state", "inst": inst, "value": value}
            )
            roll = rng.random()
            updates = 2 if roll < 0.12 else 1 if roll < 0.42 else 0
            for _ in range(updates):
                prev_session, prev_value = timeline[inst["id"]][-1]
                if prev_session >= sessions_count - 1:
                    break
                session = rng.randint(prev_session + 1, sessions_count - 1)
                value = self.new_value(slot)
                timeline[inst["id"]].append((session, value))
                events_by_session[session].append(
                    {"kind": "update", "inst": inst, "value": value, "old": prev_value}
                )
            for _ in range(0 if slot.singleton else rng.randint(0, 2)):
                events_by_session[rng.randint(0, sessions_count - 1)].append(
                    {"kind": "chatter", "inst": inst}
                )

        # Render sessions. Fixed filler is used at most once per scenario.
        filler_left = list(FILLER.dev if split == "dev" else FILLER.holdout)
        rng.shuffle(filler_left)
        sessions = []
        day = 0
        for index in range(sessions_count):
            events = events_by_session[index]
            rng.shuffle(events)
            events = self._stable_fact_order(events)
            turns = self._render_events(events)
            low, high = self.config["turns"]
            target = max(len(turns), rng.randint(low, high))
            while len(turns) < target:
                if filler_left:
                    user, assistant = _pair(filler_left.pop())
                else:
                    user, assistant = _parametric_filler(rng, split)
                turns.insert(
                    rng.randint(0, len(turns)),
                    {"user": user, "assistant": assistant, "memory_keys": []},
                )
            sessions.append({"day": day, "turns": turns})
            day += rng.randint(1, 5)

        checkpoints = []
        mid = sessions_count // 2 - 1
        for after in sorted({mid, sessions_count - 1}):
            checkpoints.append(
                {
                    "after_session": after,
                    "probes": self._probes(
                        after, instances, timeline, unused_entities, len(checkpoints)
                    ),
                }
            )

        scenario = {
            "id": f"gen-{split}-{self.size}-{self.seed}",
            "suite": "generated",
            "split": split,
            "sessions": sessions,
            "checkpoints": checkpoints,
        }
        return scenario

    @staticmethod
    def _stable_fact_order(events: list[dict]) -> list[dict]:
        """Shuffle while keeping state/update order per instance intact."""
        by_inst: dict[str, list[dict]] = {}
        for event in events:
            if event["kind"] in ("state", "update"):
                by_inst.setdefault(event["inst"]["id"], []).append(event)
        for queue in by_inst.values():
            queue.sort(key=lambda e: 0 if e["kind"] == "state" else 1)
        result = []
        for event in events:
            if event["kind"] in ("state", "update"):
                result.append(by_inst[event["inst"]["id"]].pop(0))
            else:
                result.append(event)
        return result

    def _render_events(self, events: list[dict]) -> list[dict]:
        rng = self.rng
        split = self.split
        turns: list[dict] = []
        pending = list(events)
        while pending:
            event = pending.pop(0)
            inst = event["inst"]
            slot: SlotType = inst["slot"]
            fmt = {"e": inst["entity"], "topic": inst["topic"]}
            if event["kind"] == "chatter":
                user, assistant = _pair(CHATTER.pick(rng, split), **fmt)
                turns.append({"user": user, "assistant": assistant, "memory_keys": []})
                continue

            fmt["v"] = event["value"]
            fmt["old"] = event.get("old", "")
            ack = (
                slot.ack.pick(rng, split)
                if rng.random() < 0.5
                else GENERIC_ACK.pick(rng, split)
            ).format(**fmt)

            if (
                event["kind"] == "state"
                and slot.advice is not None
                and rng.random() < 0.4
            ):
                turns.append(
                    {
                        "user": slot.advice_request.pick(rng, split).format(**fmt),
                        "assistant": slot.advice.pick(rng, split).format(**fmt),
                        "memory_keys": [inst["id"]],
                    }
                )
                user, assistant = _pair(ADVICE_FOLLOWUP.pick(rng, split))
                turns.append({"user": user, "assistant": assistant, "memory_keys": []})
                continue

            template = slot.state if event["kind"] == "state" else slot.update
            user = template.pick(rng, split).format(**fmt)
            keys = [inst["id"]]

            # Occasionally state two independent facts in one message.
            partner_index = next(
                (
                    i
                    for i, other in enumerate(pending)
                    if other["kind"] == "state"
                    and other["inst"]["id"] != inst["id"]
                ),
                None,
            )
            if partner_index is not None and rng.random() < 0.15:
                other = pending.pop(partner_index)
                other_slot: SlotType = other["inst"]["slot"]
                other_text = other_slot.state.pick(rng, split).format(
                    e=other["inst"]["entity"],
                    v=other["value"],
                    old="",
                    topic=other["inst"]["topic"],
                )
                user = f"{user} Also, {_lower_first(other_text)}"
                keys.append(other["inst"]["id"])
                ack = GENERIC_ACK.pick(rng, split)

            turns.append({"user": user, "assistant": ack, "memory_keys": keys})
        return turns

    # -- probes -------------------------------------------------------------
    def _probes(
        self,
        after: int,
        instances: list[dict],
        timeline: dict[str, list[tuple[int, str]]],
        unused_entities: dict[str, list[str]],
        checkpoint_index: int,
    ) -> list[dict]:
        rng = self.rng
        split = self.split
        known = []
        for inst in instances:
            values = [value for session, value in timeline[inst["id"]] if session <= after]
            if values:
                known.append({**inst, "values": values})
        if not known:
            return []

        probes: list[dict] = []

        def add(kind: str, query: str, expect: list[str], forbid=(), history=()):
            probes.append(
                {
                    "id": f"c{checkpoint_index}-{kind}-{len(probes)}",
                    "kind": kind,
                    "query": query,
                    "history": list(history),
                    "expect": list(expect),
                    "forbid": list(forbid),
                }
            )

        def ask(inst: dict) -> str:
            return inst["slot"].ask.pick(rng, split).format(e=inst["entity"])

        def siblings(inst: dict) -> list[dict]:
            return [
                other
                for other in known
                if other["slot"].name == inst["slot"].name and other["id"] != inst["id"]
            ]

        stable = [inst for inst in known if len(inst["values"]) == 1]
        updated = [inst for inst in known if len(inst["values"]) > 1]
        entity_known = [inst for inst in known if not inst["slot"].singleton]

        for inst in rng.sample(stable, min(4, len(stable))):
            add("direct", ask(inst), [inst["values"][-1]])

        for inst in rng.sample(updated, min(3, len(updated))):
            add("updated", ask(inst), [inst["values"][-1]], inst["values"][:-1])

        for inst in rng.sample(known, min(2, len(known))):
            query = inst["slot"].ask_de.pick(rng, split).format(e=inst["entity"])
            add("crosslingual", query, [inst["values"][-1]], inst["values"][:-1])

        for inst in rng.sample(entity_known, min(2, len(entity_known))):
            user, assistant = _pair(INTRO.pick(rng, split), topic=inst["topic"])
            forbid = inst["values"][:-1] + [s["values"][-1] for s in siblings(inst)]
            add(
                "followup",
                inst["slot"].pronoun_ask.pick(rng, split),
                [inst["values"][-1]],
                forbid,
                [_msg("user", user), _msg("assistant", assistant)],
            )

        with_siblings = [inst for inst in entity_known if siblings(inst)]
        for inst in rng.sample(with_siblings, min(2, len(with_siblings))):
            other = rng.choice(siblings(inst))
            user, assistant = _pair(SWITCH_HISTORY.pick(rng, split), topic=other["topic"])
            prefix = SWITCH_PREFIX.pick(rng, split)
            question = ask(inst)
            query = prefix + (question if prefix.endswith(": ") else _lower_first(question))
            add(
                "topic_switch",
                query,
                [inst["values"][-1]],
                inst["values"][:-1] + [other["values"][-1]],
                [_msg("user", user), _msg("assistant", assistant)],
            )

        filler_pool = list(FILLER.dev if split == "dev" else FILLER.holdout)
        for inst in rng.sample(known, min(2, len(known))):
            history = []
            for template in rng.sample(filler_pool, 3):
                user, assistant = _pair(template)
                history += [_msg("user", user), _msg("assistant", assistant)]
            add("noisy_history", ask(inst), [inst["values"][-1]], inst["values"][:-1], history)

        if len(known) >= 2:
            for _ in range(2):
                first, second = rng.sample(known, 2)
                query = MULTI_JOIN.pick(rng, split).format(
                    a=ask(first), b=_lower_first(ask(second))
                )
                add(
                    "multi",
                    query,
                    [first["values"][-1], second["values"][-1]],
                    first["values"][:-1] + second["values"][:-1],
                )

        entity_slots = [
            slot for slot in SLOT_TYPES
            if not slot.singleton and unused_entities.get(slot.name)
        ]
        for slot in rng.sample(entity_slots, min(2, len(entity_slots))):
            entity = rng.choice(unused_entities[slot.name])
            add("negative_entity", slot.ask.pick(rng, split).format(e=entity), [])

        questions = list(
            NEGATIVE_SLOT_QUESTIONS.dev if split == "dev" else NEGATIVE_SLOT_QUESTIONS.holdout
        )
        for question in rng.sample(questions, 2):
            add("negative_slot", question, [])

        self._variant_probes(known, entity_known, add)
        return probes

    # -- name variants ------------------------------------------------------
    @staticmethod
    def _name_token(inst: dict) -> str:
        """The word a user would use to name the entity."""
        words = [w for w in inst["entity"].replace("'s", "").split() if w.isalpha()]
        if inst["slot"].name == "pet_medication":
            return words[-1]
        content = [w for w in words if w.casefold() not in ("the", "my")]
        return next((w for w in content if len(w) >= 4), content[0])

    def _typo(self, word: str) -> str:
        rng = self.variant_rng
        for _ in range(50):
            interior = range(1, len(word) - 1)
            if self.split == "dev":
                if rng.random() < 0.5:  # swap two neighbouring letters
                    i = rng.choice(list(interior)[:-1] or [1])
                    typo = word[:i] + word[i + 1] + word[i] + word[i + 2:]
                else:  # drop a letter
                    i = rng.choice(list(interior))
                    typo = word[:i] + word[i + 1:]
            else:
                if rng.random() < 0.5:  # double a letter
                    i = rng.choice(list(interior))
                    typo = word[: i + 1] + word[i] + word[i + 1:]
                else:  # wrong vowel
                    spots = [i for i in interior if word[i].lower() in VOWELS]
                    if not spots:
                        continue
                    i = rng.choice(spots)
                    other = rng.choice([v for v in VOWELS if v != word[i].lower()])
                    typo = word[:i] + other + word[i + 1:]
            if typo.casefold() != word.casefold():
                return typo
        return word[:-1]

    @staticmethod
    def _genitive(word: str) -> str:
        return word + ("'" if word[-1].lower() in "sxzß" else "s")

    def _variant_probes(self, known: list[dict], entity_known: list[dict], add) -> None:
        rng = self.variant_rng
        split = self.split
        token_counts: dict[str, int] = {}
        for inst in entity_known:
            token = self._name_token(inst).casefold()
            token_counts[token] = token_counts.get(token, 0) + 1
        # Only entities whose name word is unambiguous among the known ones.
        unique = [
            inst for inst in entity_known
            if token_counts[self._name_token(inst).casefold()] == 1
            and len(self._name_token(inst)) >= 4
        ]

        def stale(inst: dict) -> list[str]:
            return inst["values"][:-1]

        for inst in rng.sample(unique, min(2, len(unique))):
            token = self._name_token(inst)
            entity = inst["entity"].replace(token, self._typo(token), 1)
            query = inst["slot"].ask.pick(rng, split).format(e=entity)
            add("typo", query, [inst["values"][-1]], stale(inst))

        inflectable = [inst for inst in unique if inst["slot"].name in INFLECTED_ASK]
        for inst in rng.sample(inflectable, min(2, len(inflectable))):
            template = INFLECTED_ASK[inst["slot"].name].pick(rng, split)
            query = template.format(g=self._genitive(self._name_token(inst)))
            add("inflection", query, [inst["values"][-1]], stale(inst))

        aliasable = [
            inst for inst in unique
            if (inst["slot"].name == "hotel_booking" and inst["entity"] in CITY_ALIASES)
            or (inst["slot"].name == "client_contact" and " " in inst["entity"])
        ]
        for inst in rng.sample(aliasable, min(2, len(aliasable))):
            if inst["slot"].name == "hotel_booking":
                alias = CITY_ALIASES[inst["entity"]]
                query = inst["slot"].ask_de.pick(rng, split).format(e=alias)
            else:
                query = SHORT_NAME_ASK.pick(rng, split).format(e=self._name_token(inst))
            add("alias", query, [inst["values"][-1]], stale(inst))


def generate_scenario(seed: int, split: str = "dev", size: str = "medium") -> dict:
    """Return one deterministic scenario for ``seed``, ``split`` and ``size``."""
    return _Builder(seed, split, size).build()


def generate_suite(
    seeds: list[int], splits: tuple[str, ...] = SPLITS, size: str = "medium"
) -> list[dict]:
    return [
        generate_scenario(seed, split, size) for split in splits for seed in seeds
    ]
