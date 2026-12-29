"""Builds data/corpus.txt (training text) and data/val.txt (held-out text) for MiniMind.

Source: everything here was written for this project; no external text.
  * data/handwritten/*.txt -- hand-written original paragraphs (field notes, small stories,
    explanations, journal entries). One paragraph = one document (blank-line separated).
    HANDWRITTEN below (the 16 v0.1 mission-log paragraphs) are added as documents too.
  * Optional: template-generated mission logs (seeded). These are repetitive and narrow, so
    since 0.2.0 they are OFF by default and, when enabled, go into the TRAINING file only.

Held-out split (by document, not by character): document i goes to val.txt when i % 8 == 3.
So val loss measures prediction on whole paragraphs the model never saw.

Run:  python3 data/make_corpus.py                    (hand-written only, default)
      python3 data/make_corpus.py --templates 100000 (also add ~100k chars of templates to train)
"""
import argparse
import glob
import os
import random

HANDWRITTEN = [
    "The lander settled into the dust with a sigh of hydraulics. For a long minute nobody spoke. Then Mira laughed, because the window was already coated in red powder and she could not see a thing.",
    "Water is stubborn. It will not stay liquid where the air is thin, so it hides as ice under rocks, in the shadows of craters, and inside the cold ground near the poles.",
    "A good observation is boring on purpose. Write the time, the place, the instrument, and what you saw. Write what you expected only after that, and keep the two apart.",
    "The rover moved slowly, eleven centimeters a second, because a broken wheel a hundred million kilometers from a workshop is the end of the trip.",
    "At night the station hummed. Pumps pushed warm fluid through the walls, fans turned, and the old radio clicked each time a packet arrived from home.",
    "Tomas kept a notebook made of paper, which everyone teased him about, until the day the tablets froze and his notebook was the only record of the storm.",
    "Light from the small sun took eight minutes to arrive, but light from the far beacon took nine hours, and so every message from the outer team was a letter from the past.",
    "Rocks tell stories in layers. The bottom layer is old, the top layer is young, and a sudden change in color means that something in the world changed too.",
    "When the storm cleared, the solar panels were gray with dust. The crew brushed them by hand, one panel at a time, and the power meter climbed slowly back to green.",
    "A map is a promise that the ground will look like the drawing. On a new world that promise is often broken, so the scouts walk ahead and redraw it every day.",
    "Ana counted the seeds twice. Forty in the first tray, forty in the second. If half of them sprouted, there would be fresh greens before the supply ship came.",
    "The first rule of the dome is simple: close the inner door before you open the outer door. Everyone learns it on the first day, and nobody forgets it.",
    "Gravity here is one third of home. A dropped wrench falls slowly enough to catch, and a jump carries you higher than you expect, which is fun until you land.",
    "The ice core was as long as a person and as clear as glass, except for thin dark bands where dust had fallen during ancient storms.",
    "Every experiment begins with a question small enough to answer. Not why the sky is pale, but how much light reaches the ground at noon on a clear day.",
    "The comet passed above the camp at dawn, a soft white brush stroke across the sky, and the whole crew stood outside in their suits to watch it fade.",
]

PLANETS = ["Kepla", "Orun", "Vesta Minor", "Talis", "Merrow", "Ise", "Calder", "Nym", "Haro", "Brisk"]
PLACES = ["the north ridge", "Crater Lumen", "the salt flats", "the ice shelf", "Echo Valley", "the dune field",
          "the old riverbed", "Basin Seven", "the cliff caves", "the twin mesas", "the frozen lake", "the lava tubes"]
NAMES = ["Mira", "Tomas", "Ana", "Jun", "Leila", "Oskar", "Priya", "Dev", "Sana", "Ilya", "Rosa", "Kofi"]
INSTR = ["the spectrometer", "the drill", "the weather mast", "the seismometer", "the camera", "the magnetometer",
         "the soil probe", "the radio dish", "the thermometer", "the microscope"]
FINDS = ["thin layers of ice", "a vein of pale crystals", "rounded pebbles", "dark sand", "a faint smell of sulfur",
         "small cracks in the rock", "a shallow pool of brine", "frost on the north faces", "fine red dust",
         "a ring of boulders", "glassy black stones", "a slow drift of fog"]
WEATHER = ["clear and cold", "windy with light dust", "calm", "hazy", "stormy", "bright with thin clouds", "very cold"]
FEEL = ["The crew is tired but happy.", "Morale is good.", "Everyone is quiet tonight.", "We are behind schedule.",
        "The team is excited.", "We need more sleep.", "Supplies are fine."]
ACTIONS = ["collected six samples", "repaired a cracked wheel", "measured the wind", "mapped two kilometers",
           "recharged the batteries", "tested the new drill bit", "photographed the horizon", "cleaned the panels",
           "buried a heat sensor", "sent the daily report"]
NEXT = ["Tomorrow we head to {p}.", "Next we will return to {p}.", "Plan: drive toward {p} at dawn.",
        "We will rest, then explore {p}.", "If the weather holds, we reach {p} by noon."]
QUESTIONS = ["Why is the ice here and not there?", "Is the dust carried by wind or by water?",
             "How old are these layers?", "Will the signal be stronger at night?", "What made these cracks?"]


def log_entry(r):
    pl, day = r.choice(PLANETS), r.randint(1, 400)
    p1, p2 = r.sample(PLACES, 2)
    n = r.choice(NAMES)
    temp = r.randint(-120, 20)
    lines = [
        "MISSION LOG - %s - SOL %d" % (pl.upper(), day),
        "Weather: %s. Temperature: %d C." % (r.choice(WEATHER), temp),
        "%s took %s to %s and %s." % (n, r.choice(INSTR), p1, r.choice(ACTIONS)),
        "We found %s near %s." % (r.choice(FINDS), p1),
    ]
    if r.random() < 0.5:
        lines.append("Question: %s" % r.choice(QUESTIONS))
    lines.append(r.choice(FEEL))
    lines.append(r.choice(NEXT).format(p=p2))
    return "\n".join(lines)


def observation(r):
    inst, f, place = r.choice(INSTR), r.choice(FINDS), r.choice(PLACES)
    val = r.randint(2, 98)
    return ("Observation %d. Using %s at %s, we recorded %s. The reading was %d percent higher than yesterday. "
            "This may be noise, so we will measure again." % (r.randint(1, 999), inst, place, f, val))


def story(r):
    a, b = r.sample(NAMES, 2)
    pl, place = r.choice(PLANETS), r.choice(PLACES)
    f = r.choice(FINDS)
    return ("On %s, %s and %s walked to %s. The sky was %s. %s pointed at %s and said, \"Look at that.\" "
            "%s knelt down, took a sample, and wrote the time in the log. They walked back before dark."
            % (pl, a, b, place, r.choice(WEATHER), a, f, b))


def templates(seed=7, target_chars=100_000):
    """Seeded template text (mission logs, observations, stories). Optional training-only add-on."""
    r = random.Random(seed)
    parts, total = [], 0
    while total < target_chars:
        k = r.random()
        s = log_entry(r) if k < 0.55 else observation(r) if k < 0.8 else story(r)
        parts.append(s)
        total += len(s) + 2
    return parts


HERE = os.path.dirname(os.path.abspath(__file__))


def documents(folder=os.path.join(HERE, "handwritten")):
    """All hand-written documents, in a fixed order (sorted files, then file order, then HANDWRITTEN)."""
    docs = []
    for path in sorted(glob.glob(os.path.join(folder, "*.txt"))):
        with open(path, encoding="utf-8") as fh:
            docs += [" ".join(p.split()) for p in fh.read().split("\n\n") if p.strip()]
    docs += [" ".join(p.split()) for p in HANDWRITTEN]
    return docs


def split_docs(docs, every=8, offset=3):
    train = [d for i, d in enumerate(docs) if i % every != offset]
    val = [d for i, d in enumerate(docs) if i % every == offset]
    return train, val


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--templates", type=int, default=0, help="chars of template text to add to TRAIN only (default 0)")
    a = ap.parse_args(argv)
    train, val = split_docs(documents())
    if a.templates:
        train = train + templates(target_chars=a.templates)
    with open(os.path.join(HERE, "corpus.txt"), "w", encoding="utf-8") as fh:
        fh.write("\n\n".join(train) + "\n")
    with open(os.path.join(HERE, "val.txt"), "w", encoding="utf-8") as fh:
        fh.write("\n\n".join(val) + "\n")
    print("train docs %d (%d chars incl. templates=%d), held-out val docs %d (%d chars)"
          % (len(train), sum(len(d) + 2 for d in train), a.templates, len(val), sum(len(d) + 2 for d in val)))


if __name__ == "__main__":
    main()
