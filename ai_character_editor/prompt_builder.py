"""
Prompt builder — converts slider values into a Stable Diffusion prompt string.
"""


def build_prompt(gender: int, age: int, hair: int, body: int, outfit: str) -> str:
    """
    gender : -100 (masculine) … +100 (feminine)
    age    : 0 … 100
    hair   : 0 (short) … 100 (very long)
    body   : 0 (petite) … 100 (curvy)
    outfit : free-text string from the UI
    """
    parts = []

    # --- gender ---
    if gender > 40:
        parts += ["1girl", "feminine features"]
    elif gender > 10:
        parts += ["1girl", "slightly androgynous"]
    elif gender < -40:
        parts += ["1boy", "masculine features"]
    elif gender < -10:
        parts += ["1boy", "slightly androgynous"]
    else:
        parts.append("androgynous character")

    # --- age ---
    if age < 18:
        parts.append("teenager")
    elif age < 30:
        parts.append("young adult")
    elif age < 50:
        parts.append("adult")
    elif age < 65:
        parts.append("middle-aged")
    else:
        parts.append("elderly")

    # --- hair ---
    if hair > 80:
        parts.append("extremely long hair")
    elif hair > 60:
        parts.append("very long hair")
    elif hair > 40:
        parts.append("long hair")
    elif hair > 20:
        parts.append("medium hair")
    else:
        parts.append("short hair")

    # --- body ---
    if body > 75:
        parts.append("curvy body")
    elif body > 50:
        parts.append("athletic body")
    elif body > 25:
        parts.append("slim body")
    else:
        parts.append("petite body")

    # --- outfit ---
    if outfit.strip():
        parts.append(outfit.strip())

    # --- quality tags ---
    parts += [
        "masterpiece",
        "best quality",
        "highly detailed",
        "anime style",
        "sharp focus",
    ]

    return ", ".join(p for p in parts if p)


def build_negative_prompt(extra: str = "") -> str:
    base = [
        "low quality",
        "worst quality",
        "blurry",
        "bad anatomy",
        "extra fingers",
        "missing fingers",
        "deformed hands",
        "ugly",
        "duplicate",
        "watermark",
        "signature",
        "text",
    ]
    if extra.strip():
        base += [t.strip() for t in extra.split(",") if t.strip()]
    return ", ".join(base)
