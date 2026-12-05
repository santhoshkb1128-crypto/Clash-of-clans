"""Short, cautious role notes for checking only units in the confirmed deck.

This is curated gameplay knowledge, not labels learned from the building dataset.
Avoid exact stats and timing claims because balance updates can change them.
"""
from __future__ import annotations

import re

ROLES = {
    "dragon rider": (r"\bdragon riders?\b", "air troop that targets defenses"),
    "balloon": (r"\bballoons?\b", "air troop that targets defenses"),
    "dragon": (r"(?<!electro )(?<!baby )(?<!super )\bdragons?\b(?!\s+(?:riders?|duke|electro|inferno|super))", "air troop that deals broad area damage"),
    "lava hound": (r"\blava hounds?\b", "air tank that targets Air Defenses"),
    "hog rider": (r"\bhog riders?\b", "ground troop that targets defenses and crosses walls"),
    "giant": (r"\bgiants?\b", "ground tank that targets defenses"),
    "golem": (r"\bgolems?\b", "durable ground tank that targets defenses"),
    "ice golem": (r"\bice golems?\b", "durable tank with a freeze effect when defeated"),
    "healer": (r"\bhealers?\b", "air support troop that heals ground units"),
    "wizard": (r"\bwizards?\b", "ranged ground troop with area damage"),
    "witch": (r"\bwitches\b", "support troop that summons skeletons"),
    "wall breaker": (r"\bwall breakers?\b", "ground troop aimed at opening walls"),
    "miner": (r"\bminers?\b", "ground troop that moves underground between targets"),
    "electro dragon": (r"\belectro dragons?\b", "air troop whose attacks can chain between targets"),
    "root rider": (r"\broot riders?\b", "ground troop that breaks through walls while targeting defenses"),
    "pekka": (r"\bpekka\b", "high-damage ground troop"),
    "archer queen": (r"\barcher queen\b", "hero with ranged attacks; use only if listed and available"),
    "barbarian king": (r"\bbarbarian king\b", "melee hero; use only if listed and available"),
    "grand warden": (r"\bgrand warden\b|\bwarden\b", "support hero; ability timing depends on the live situation"),
    "royal champion": (r"\broyal champion\b", "hero that targets defenses; use only if listed and available"),
    "invisibility spell": (r"\binvisibility spells?\b", "spell with a visibility effect; do not infer its count or timing from the base image"),
    "freeze spell": (r"\bfreeze spells?\b", "spell that temporarily stops affected targets; use only if listed"),
    "rage spell": (r"\brage spells?\b", "spell that boosts affected attacking units; use only if listed"),
    "heal spell": (r"\bheal spells?\b", "spell that restores health to affected troops; use only if listed"),
}


def confirmed_unit_roles(deck: str) -> str:
    """Build role context only for names explicitly present in the player's deck."""
    if not deck.strip():
        return "No confirmed unit-role notes; do not suggest unit-specific actions."
    found = [f"{name}: {description}" for name, (pattern, description) in ROLES.items()
             if re.search(pattern, deck, re.I)]
    return "; ".join(found) if found else "No recognized unit roles; do not guess what is available."
