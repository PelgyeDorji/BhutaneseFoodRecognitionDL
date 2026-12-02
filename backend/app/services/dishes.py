"""The 15 dishes the classifier recognises.

`slug` is the class label the model outputs (the dataset folder names, see
notebook 1). The model service sends its class names with every answer, so the
order here does not have to match the model; it is kept alphabetical by slug,
the model's own order, anyway. Every class the model knows must be listed here.
"""

from typing import TypedDict


class Dish(TypedDict):
    slug: str
    name: str
    tagline: str
    description: str
    ingredients: list[str]
    spice: int  # 0 (mild) to 3 (fiery)
    region: str
    kind: str


DISHES: list[Dish] = [
    {
        "slug": "ema_datshi",
        "name": "Ema Datshi",
        "tagline": "The national dish",
        "description": (
            "Green or red chillies simmered with datshi, a soft farmer's cheese, until the "
            "sauce turns rich and creamy. Eaten almost daily across Bhutan, usually with red rice."
        ),
        "ingredients": ["Chillies", "Datshi cheese", "Onion", "Tomato", "Garlic"],
        "spice": 3,
        "region": "Nationwide",
        "kind": "Stew",
    },
    {
        "slug": "kewa_datshi",
        "name": "Kewa Datshi",
        "tagline": "Potatoes in cheese",
        "description": (
            "Sliced potatoes cooked in a buttery cheese sauce with a little chilli. "
            "A gentler cousin of Ema Datshi and a favourite with children."
        ),
        "ingredients": ["Potato", "Datshi cheese", "Chilli", "Butter", "Onion"],
        "spice": 1,
        "region": "Nationwide",
        "kind": "Stew",
    },
    {
        "slug": "shamu_datshi",
        "name": "Shamu Datshi",
        "tagline": "Mushrooms in cheese",
        "description": (
            "Mushrooms stewed with datshi and chilli. In the monsoon it is made with "
            "mushrooms foraged from the forests."
        ),
        "ingredients": ["Mushroom", "Datshi cheese", "Chilli", "Butter"],
        "spice": 2,
        "region": "Nationwide",
        "kind": "Stew",
    },
    {
        "slug": "phaksha_paa",
        "name": "Phaksha Paa",
        "tagline": "Pork with dried chillies",
        "description": (
            "Strips of pork, often with the fat, stir-fried and stewed with dried red "
            "chillies and radish or bok choy."
        ),
        "ingredients": ["Pork", "Dried red chillies", "Radish", "Ginger"],
        "spice": 3,
        "region": "Nationwide",
        "kind": "Meat",
    },
    {
        "slug": "jasha_maru",
        "name": "Jasha Maru",
        "tagline": "Spicy minced chicken",
        "description": (
            "Diced chicken cooked with tomato, garlic, ginger and chilli into a loose, "
            "brothy stew that is spooned over rice."
        ),
        "ingredients": ["Chicken", "Tomato", "Ginger", "Garlic", "Chilli"],
        "spice": 2,
        "region": "Nationwide",
        "kind": "Meat",
    },
    {
        "slug": "shakam_paa",
        "name": "Shakam Paa",
        "tagline": "Dried beef with radish",
        "description": (
            "Air-dried beef stewed with dried chillies and radish. Drying meat is how "
            "households keep it through the winter."
        ),
        "ingredients": ["Dried beef", "Dried chillies", "Radish"],
        "spice": 3,
        "region": "Nationwide",
        "kind": "Meat",
    },
    {
        "slug": "momo",
        "name": "Momo",
        "tagline": "Steamed dumplings",
        "description": (
            "Pleated dumplings filled with cheese, cabbage, pork or beef, steamed and "
            "served with ezay, a fiery chilli sauce."
        ),
        "ingredients": ["Wheat flour", "Cabbage", "Cheese or meat", "Ezay"],
        "spice": 1,
        "region": "Nationwide",
        "kind": "Dumpling",
    },
    {
        "slug": "hoentay",
        "name": "Hoentay",
        "tagline": "Buckwheat dumplings of Haa",
        "description": (
            "Dark buckwheat dumplings stuffed with turnip greens, cheese and spices, "
            "steamed or pan-fried. A Lomba (new year) speciality from the Haa valley."
        ),
        "ingredients": ["Buckwheat flour", "Turnip greens", "Cheese", "Butter"],
        "spice": 1,
        "region": "Haa",
        "kind": "Dumpling",
    },
    {
        "slug": "puta",
        "name": "Puta",
        "tagline": "Buckwheat noodles of Bumthang",
        "description": (
            "Hand-pressed buckwheat noodles tossed with mustard oil, butter and spring "
            "onion. Bumthang's high valleys grow buckwheat where rice will not."
        ),
        "ingredients": ["Buckwheat", "Mustard oil", "Spring onion", "Chilli"],
        "spice": 1,
        "region": "Bumthang",
        "kind": "Noodles",
    },
    {
        "slug": "bathup",
        "name": "Bathup",
        "tagline": "Hand-made noodle soup",
        "description": (
            "A warming soup of flat pieces of hand-rolled dough cooked in a broth with vegetables, "
            "often with meat, ginger and chilli."
        ),
        "ingredients": ["Wheat dough", "Vegetables", "Ginger", "Chilli", "Meat (optional)"],
        "spice": 1,
        "region": "Nationwide",
        "kind": "Soup",
    },
    {
        "slug": "goep",
        "name": "Goep",
        "tagline": "Tripe with chillies",
        "description": (
            "Cleaned tripe, sliced and stir-fried with dried red chillies, onion and garlic. "
            "Nothing of the animal is wasted in a Bhutanese kitchen."
        ),
        "ingredients": ["Tripe", "Dried red chillies", "Onion", "Garlic"],
        "spice": 3,
        "region": "Nationwide",
        "kind": "Meat",
    },
    {
        "slug": "jangbali",
        "name": "Jangbali",
        "tagline": "Hand-cut flat noodles",
        "description": (
            "Wide, flat noodles cut from hand-rolled dough, boiled and then tossed in a pan with "
            "chilli, onion and spring onion."
        ),
        "ingredients": ["Wheat flour", "Chilli", "Onion", "Spring onion"],
        "spice": 2,
        "region": "Nationwide",
        "kind": "Noodles",
    },
    {
        "slug": "khule",
        "name": "Khule",
        "tagline": "Buckwheat pancakes",
        "description": (
            "Thin, grey-brown pancakes of buckwheat batter, eaten with ezay or butter. "
            "A staple in the buckwheat-growing valleys of central Bhutan."
        ),
        "ingredients": ["Buckwheat flour", "Water", "Butter", "Ezay"],
        "spice": 0,
        "region": "Bumthang",
        "kind": "Bread",
    },
    {
        "slug": "thukpa",
        "name": "Thukpa",
        "tagline": "Noodle soup",
        "description": (
            "Noodles in a hot, savoury broth with vegetables and often meat or egg, "
            "a Himalayan favourite for cold mornings."
        ),
        "ingredients": ["Noodles", "Broth", "Vegetables", "Chilli", "Meat or egg"],
        "spice": 1,
        "region": "Nationwide",
        "kind": "Soup",
    },
    {
        "slug": "ting_momo",
        "name": "Ting Momo",
        "tagline": "Steamed twisted buns",
        "description": (
            "Soft, plain steamed bread twisted into a spiral, sometimes with spring onion. "
            "Served with curries and stews instead of rice."
        ),
        "ingredients": ["Wheat flour", "Yeast", "Spring onion"],
        "spice": 0,
        "region": "Nationwide",
        "kind": "Bread",
    },
]

DISHES.sort(key=lambda dish: dish["slug"])  # the model's class order (alphabetical)

DISH_SLUGS = frozenset(dish["slug"] for dish in DISHES)
DISH_BY_SLUG = {dish["slug"]: dish for dish in DISHES}
