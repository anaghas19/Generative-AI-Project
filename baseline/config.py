"""Shared settings for the baseline. Change things here, not in the scripts.

When the team finalizes the aesthetics, edit AESTHETICS and re-run.
Keep names plain (no slashes); real-photo folders use underscores for spaces,
e.g. "dark cottagecore" -> data/unsplash_check/dark_cottagecore/
"""

AESTHETICS = ["dreamcore", "clean girl", "dark cottagecore", "sunkissed", "cyberpunk"]

# Subjects that appear often in the Unsplash Lite data (nature, landscape, city)
# and still make sense in every aesthetic.
SUBJECTS = [
    "a forest", "a mountain landscape", "the ocean", "a beach", "a lake",
    "a flower field", "a garden", "a plant", "an animal", "the sky",
    "a city street", "a building", "a bridge", "a road", "a house",
    "a cafe", "a bedroom", "a cup of coffee", "a person walking", "a window",
]

PROMPT_TEMPLATE = "{subject}, {aesthetic} style"

# How each aesthetic is defined in the Unsplash data (dataset has plain tags, not trend names).
# A photo counts for an aesthetic if at least MIN_MATCHES of these appear in its tags or caption.
# Edit these as a team -- this is a design decision to report in the writeup.
KEYWORDS = {
    "dreamcore":        ["dreamy", "ethereal", "pastel", "bokeh", "fog", "mist", "haze", "surreal", "soft"],
    "clean girl":       ["minimal", "minimalist", "minimalism", "clean", "simple", "white", "bright", "neutral"],
    "vintage film":     ["vintage", "film", "film photography", "retro", "analog", "grain", "35mm", "nostalgia"],
    "dark cottagecore": ["moody", "dark", "cottage", "rustic", "cabin", "woods", "forest", "candle"],
    "sunkissed":        ["golden hour", "sunset", "sunrise", "sunlight", "golden", "warm", "sun", "glow"],
    "cyberpunk":        ["neon", "cyberpunk", "night", "city", "lights", "urban", "futuristic", "purple"],
}
MIN_MATCHES = 2
