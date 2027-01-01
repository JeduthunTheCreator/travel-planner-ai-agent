# ============================================================
# Config
# ============================================================
import os
from dotenv import load_dotenv
from pathlib import Path
from typing import Dict, List, Tuple

load_dotenv()
DATA_DIR = Path("data")
LOCAL_SAVE = os.getenv("LOCAL_SAVE", "false").lower() == "true"
APP_STATE_PATH = DATA_DIR / "app_state.json"
FEEDBACK_PATH = DATA_DIR / "feedback.jsonl"
EXAMPLE_PATH = Path(__file__).parent / "examples" / "example_trip.json"

USER_AGENT = "trip-planner/1.0 (https://github.com/JeduthunTheCreator/travel-planner-ai-agent"
NOMINATIM_URL = "https://nominatim.openstreetmap.org/search"
OVERPASS_URL = "https://overpass-api.de/api/interpreter"
WIKIVOYAGE_API = "https://en.wikivoyage.org/w/api.php"

DEFAULT_MODEL = "claude-haiku-5-5"
MAX_TOOL_STEPS_DEFAULT = 5  # faster default
MAX_TOKENS = 16000
MIN_VOTES = 3

MAP_STYLE_LIGHT = "https://basemaps.cartocdn.com/gl/positron-gl-style/style.json"
MAP_STYLE_DARK = "https://basemaps.cartocdn.com/gl/dark-matter-gl-style/style.json"


INTEREST_TO_TAGS: Dict[str, List[Tuple[str, str]]] = {
    "outdoors": [("leisure", "park|nature_reserve|garden"), ("tourism", "viewpoint"), ("natural", "peak|spring|beach|cave_entrance")],
    "museums": [("tourism", "museum|gallery")],
    "food": [("amenity", "restaurant|cafe|fast_food")],
    "coffee": [("amenity", "cafe")],
    "history": [("historic", "castle|fort|ruins|archaeological_site|monument|palace|ship"), ("tourism", "attraction|museum")],
    "art": [("tourism", "gallery|artwork"), ("amenity", "arts_centre")],
    "nightlife": [("amenity", "bar|pub|nightclub")],
    "scenic": [("tourism", "viewpoint"), ("natural", "peak")],
    "shopping": [("amenity", "marketplace"), ("shop", "mall|department_store|books|gift")],
    "entertainment": [("amenity", "theatre|cinema|arts_centre|music_venue")],
    "family": [("tourism", "zoo|aquarium|theme_park"), ("leisure", "playground|water_park")],
    "religious sites": [("amenity", "place_of_worship")],
    "architecture": [("architect", ".+"), ("building:architecture", ".+"), ("man_made", "tower|bridge")]
}

DEFAULT_TAGS: List[Tuple[str, str]] = [
    ("tourism", "museum|attraction|viewpoint"),
    ("leisure", "park|garden|nature_reserve"),
    ("amenity", "cafe|restaurant"),
    ("historic", ".+"),
]

FAST_CHANGING = {"restaurant", "cafe", "fast_food", "bar", "pub", "nightclub"}
NOTABLE_KEYS = {"architect", "building:architecture", "man_made"}
