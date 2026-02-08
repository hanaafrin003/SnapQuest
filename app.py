import os
import uuid
import json
import random
from datetime import datetime

from flask import Flask, render_template, request, redirect, url_for, jsonify

from google import genai
from google.genai import types

from PIL import Image, ImageStat, ImageFilter

app = Flask(__name__)

UPLOAD_FOLDER = os.path.join("static", "uploads")
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

games = {}

# ✅ Use Gemini 3 for hackathon
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-3-flash-preview")

# Reads GEMINI_API_KEY from env
client = genai.Client()


# ---------------------- Helpers ----------------------

def _safe_text(resp) -> str:
    try:
        return (resp.text or "").strip()
    except Exception:
        return ""


def _image_mime(path: str) -> str:
    p = path.lower()
    if p.endswith(".png"):
        return "image/png"
    if p.endswith(".webp"):
        return "image/webp"
    return "image/jpeg"


def _fallback_theme():
    return {
        "bg_css": "radial-gradient(circle at 20% 20%, #00ffee22 0%, #0b0b0f 55%), linear-gradient(135deg, #10102a 0%, #0b0b0f 60%)",
        "accent": "#2ef",
        "text": "#e8fefe",
        "muted": "#b9ffff",
    }


def theme_from_label(label: str, desc: str) -> dict:
    """No extra Gemini call: deterministic theme from label keywords."""
    l = (label or "").lower()
    d = (desc or "").lower()

    # Cars / night / city
    if any(k in l for k in ["car", "vehicle", "sports car", "automobile"]) or any(k in d for k in ["car", "vehicle"]):
        return {
            "bg_css": "radial-gradient(circle at 15% 20%, #ff3b3b22 0%, #0b0b0f 55%), radial-gradient(circle at 80% 10%, #00aaff22 0%, #0b0b0f 55%), linear-gradient(135deg, #12102a 0%, #0b0b0f 60%)",
            "accent": "#00d0ff",
            "text": "#e8fefe",
            "muted": "#b9ffff",
        }

    # Clothing / fashion
    if any(k in l for k in ["shirt", "dress", "clothing", "jacket", "fashion", "outfit"]) or any(k in d for k in ["shirt", "dress", "clothing"]):
        return {
            "bg_css": "radial-gradient(circle at 20% 10%, #ffd6a533 0%, #0b0b0f 60%), linear-gradient(135deg, #1b1b2f 0%, #0b0b0f 60%)",
            "accent": "#ffd6a5",
            "text": "#e8fefe",
            "muted": "#b9ffff",
        }

    # Gaming / tech
    if any(k in l for k in ["controller", "game", "console", "keyboard", "mouse", "laptop"]):
        return _fallback_theme()

    # Default
    return {
        "bg_css": "radial-gradient(circle at 30% 20%, #7aa2ff22 0%, #0b0b0f 60%), linear-gradient(135deg, #141428 0%, #0b0b0f 60%)",
        "accent": "#7aa2ff",
        "text": "#e8fefe",
        "muted": "#b9ffff",
    }


def local_image_features(path: str) -> dict:
    """
    Lightweight local features to help Gemini guess when Vision is blocked.
    (This is NOT “AI vision”, just basic stats.)
    """
    img = Image.open(path).convert("RGB")
    w, h = img.size

    # Brightness / contrast
    stat = ImageStat.Stat(img)
    r, g, b = stat.mean
    brightness = (r + g + b) / 3

    # Contrast approx using stddev
    cr, cg, cb = stat.stddev
    contrast = (cr + cg + cb) / 3

    # Edge density approximation
    edges = img.convert("L").filter(ImageFilter.FIND_EDGES)
    e_stat = ImageStat.Stat(edges)
    edge_mean = e_stat.mean[0]

    # Dominant-ish color bucket
    dominant = "dark"
    if brightness > 170:
        dominant = "bright"
    elif brightness > 110:
        dominant = "medium"

    return {
        "width": w,
        "height": h,
        "aspect": round(w / h, 3) if h else 1.0,
        "brightness": round(brightness, 1),
        "contrast": round(contrast, 1),
        "edge_strength": round(edge_mean, 1),
        "dominant_tone": dominant,
    }


# ---------------------- Gemini: Vision first, Hybrid fallback ----------------------

def gemini_analyze_image(path: str) -> dict:
    """
    Returns:
    {
      label, description, theme, vision_mode
    }
    vision_mode:
      - "vision" = Gemini actually saw the image
      - "hybrid" = Gemini vision blocked, but we used local features + Gemini text
      - "offline" = even text call failed
    """
    # --- Try real Vision first ---
    try:
        with open(path, "rb") as f:
            img_bytes = f.read()

        image_part = types.Part.from_bytes(data=img_bytes, mime_type=_image_mime(path))

        prompt = (
            "Look at the image and answer in EXACTLY this format:\n"
            "LABEL: <2-6 words>\n"
            "DESC: <1 short sentence>\n\n"
            "Example:\n"
            "LABEL: black sports car\n"
            "DESC: A black sports car at a night event with people in the background.\n"
        )

        resp = client.models.generate_content(
            model=GEMINI_MODEL,
            contents=[image_part, prompt],
        )

        text = _safe_text(resp)
        # Debug in terminal so you can see if it works
        print("\n✅ Gemini VISION raw output:\n", text)

        label, desc = "", ""
        for line in text.splitlines():
            s = line.strip()
            if s.lower().startswith("label:"):
                label = s.split(":", 1)[1].strip()
            if s.lower().startswith("desc:"):
                desc = s.split(":", 1)[1].strip()

        if label and desc:
            theme = theme_from_label(label, desc)
            return {
                "label": label[:60],
                "description": desc[:240],
                "theme": theme,
                "vision_mode": "vision",
            }

    except Exception as e:
        print("\n❌ Gemini VISION failed (likely quota/rate):", repr(e))

    # --- Hybrid fallback: local features + Gemini text reasoning ---
    try:
        feats = local_image_features(path)
        prompt = f"""
You are helping label a user's photo for a game.
You DO NOT see the image. You only get basic photo features:

Features: {json.dumps(feats)}

Based on these features, guess what the photo could be.
Return EXACTLY this format:

LABEL: <best guess 2-6 words>
DESC: <1 short sentence>

Be specific when possible (examples: "black car at night", "shirt in store", "city skyline at night", "portrait selfie", "food on plate").
"""
        resp = client.models.generate_content(model=GEMINI_MODEL, contents=prompt)
        text = _safe_text(resp)
        print("\n🟡 Gemini HYBRID raw output:\n", text)

        label, desc = "", ""
        for line in text.splitlines():
            s = line.strip()
            if s.lower().startswith("label:"):
                label = s.split(":", 1)[1].strip()
            if s.lower().startswith("desc:"):
                desc = s.split(":", 1)[1].strip()

        if not label:
            label = "unknown photo"
        if not desc:
            desc = "A photo with unclear subject."

        theme = theme_from_label(label, desc)
        return {
            "label": label[:60],
            "description": desc[:240],
            "theme": theme,
            "vision_mode": "hybrid",
        }

    except Exception as e:
        print("\n❌ Gemini HYBRID failed:", repr(e))

    # --- Offline fallback ---
    theme = _fallback_theme()
    return {
        "label": "mysterious object",
        "description": "Gemini is not responding right now (key/quota).",
        "theme": theme,
        "vision_mode": "offline",
    }


# ---------------------- Gemini: Choices + Play Bundle ----------------------

def gemini_generate_choices(image_analysis: dict):
    label = image_analysis.get("label", "photo")
    desc = image_analysis.get("description", "")

    prompt = f"""
You are SnapQuest's game designer.

Image label: {label}
Image description: {desc}

Create EXACTLY 3 mini-game choices. Each must map to one engine id:
- reaction
- memory
- target

Return ONLY valid JSON:
[
  {{ "id": "reaction", "title": "...", "desc": "...", "scenario": "..." }},
  {{ "id": "memory",   "title": "...", "desc": "...", "scenario": "..." }},
  {{ "id": "target",   "title": "...", "desc": "...", "scenario": "..." }}
]

Rules:
- Use each id exactly once.
- Make each title/desc/scenario clearly reference the label: "{label}".
- Output JSON only.
"""

    try:
        resp = client.models.generate_content(model=GEMINI_MODEL, contents=prompt)
        text = _safe_text(resp)
        print("\n✅ Gemini choices raw:\n", text)
        choices = json.loads(text)

        wanted = {"reaction", "memory", "target"}
        got = {c.get("id") for c in choices if isinstance(c, dict)}
        if got == wanted and len(choices) == 3:
            out = []
            for c in choices:
                out.append({
                    "id": c["id"],
                    "title": str(c.get("title", c["id"].title()))[:60],
                    "desc": str(c.get("desc", ""))[:140],
                    "scenario": str(c.get("scenario", ""))[:140],
                })
            return out

    except Exception as e:
        print("\n❌ Gemini choices failed:", repr(e))

    # fallback but make it still reference label a bit
    return [
        {"id": "reaction", "title": "⚡ Reflex Rush", "desc": f"React fast in a {label}-themed challenge.", "scenario": f"Signals flare around the {label}."},
        {"id": "memory", "title": "🧠 Memory Core", "desc": f"Memorize a code linked to {label}.", "scenario": f"Patterns hide in the {label} scene."},
        {"id": "target", "title": "🎯 Target Strike", "desc": f"Hit targets inspired by {label}.", "scenario": f"Targets spawn from the {label} world."},
    ]


def gemini_generate_play_bundle(image_analysis: dict, choice: dict):
    label = image_analysis.get("label", "photo")
    desc = image_analysis.get("description", "")
    scenario = choice.get("scenario", "")
    choice_id = choice.get("id", "target")

    prompt = f"""
You are SnapQuest's director.

Label: {label}
Description: {desc}
Chosen engine: {choice_id}
Scenario vibe: {scenario}

Return ONLY valid JSON:
{{
  "scene": "2-4 lines + one-line objective",
  "bg_css": "safe CSS gradients only (no urls)",
  "settings": {{
    "duration_sec": 10-30,
    "spawn_ms": 250-1200,
    "sequence_len": 3-8
  }}
}}

Rules:
- bg_css must use only radial-gradient/linear-gradient.
- Make it feel connected to: {label}.
- Output JSON only.
"""

    try:
        resp = client.models.generate_content(model=GEMINI_MODEL, contents=prompt)
        text = _safe_text(resp)
        print("\n✅ Gemini play bundle raw:\n", text)
        data = json.loads(text)

        data.setdefault("scene", "A world forms.\nObjective: win.")
        data.setdefault("bg_css", image_analysis.get("theme", _fallback_theme()).get("bg_css"))
        data.setdefault("settings", {})

        s = data["settings"]
        s.setdefault("duration_sec", 15)
        s.setdefault("spawn_ms", 700)
        s.setdefault("sequence_len", 5)

        s["duration_sec"] = max(10, min(30, int(s["duration_sec"])))
        s["spawn_ms"] = max(250, min(1200, int(s["spawn_ms"])))
        s["sequence_len"] = max(3, min(8, int(s["sequence_len"])))

        data["scene"] = str(data["scene"])[:500]
        data["bg_css"] = str(data["bg_css"])[:500]
        return data

    except Exception as e:
        print("\n❌ Gemini play bundle failed:", repr(e))

    # fallback
    return {
        "scene": f"The {label} world loads.\nObjective: beat the {choice_id} mini-game.",
        "bg_css": image_analysis.get("theme", _fallback_theme()).get("bg_css"),
        "settings": {"duration_sec": 15, "spawn_ms": 700, "sequence_len": 5},
    }


def gemini_generate_ending(image_analysis: dict, choice_id: str, score: int) -> str:
    label = image_analysis.get("label", "photo")
    desc = image_analysis.get("description", "")

    prompt = f"""
Write a short ending (2-4 lines).
Image: {label}
Description: {desc}
Mini-game: {choice_id}
Score: {score}
Return plain text only.
"""
    try:
        resp = client.models.generate_content(model=GEMINI_MODEL, contents=prompt)
        return _safe_text(resp) or f"You scored {score}. The {label} world fades."
    except Exception as e:
        print("\n❌ Gemini ending failed:", repr(e))
        return f"You scored {score}. The {label} world fades."


def pick_game_from_label(label: str) -> str:
    l = (label or "").lower()
    if any(k in l for k in ["car", "vehicle", "race", "sports car"]):
        return random.choice(["reaction", "target"])
    if any(k in l for k in ["shirt", "dress", "clothing", "fashion"]):
        return random.choice(["memory", "target"])
    if any(k in l for k in ["controller", "game", "console"]):
        return random.choice(["reaction", "target"])
    return random.choice(["reaction", "memory", "target"])


# ---------------------- Routes ----------------------

@app.get("/")
def upload_page():
    return render_template("upload.html")


@app.post("/upload")
def upload_image():
    file = request.files.get("image")
    if not file:
        return redirect(url_for("upload_page"))

    game_id = str(uuid.uuid4())
    ext = os.path.splitext(file.filename)[1].lower()
    if ext not in [".png", ".jpg", ".jpeg", ".webp"]:
        ext = ".jpg"

    filename = f"{game_id}{ext}"
    save_path = os.path.join(UPLOAD_FOLDER, filename)
    file.save(save_path)

    image_url = "/" + save_path.replace("\\", "/")

    # ✅ Analyze image: Vision first, Hybrid fallback
    image_analysis = gemini_analyze_image(save_path)

    # ✅ Choices based on that analysis
    choices = gemini_generate_choices(image_analysis)

    # ✅ Recommend one game automatically
    recommended = pick_game_from_label(image_analysis.get("label", ""))

    games[game_id] = {
        "created_at": datetime.utcnow().isoformat(),
        "image_url": image_url,
        "image_analysis": image_analysis,
        "choices": choices,
        "recommended": recommended,
        "bundle_by_choice": {},
        "picked": None,
    }

    return redirect(url_for("choose_page", game_id=game_id))


@app.get("/choose/<game_id>")
def choose_page(game_id):
    game = games.get(game_id)
    if not game:
        return redirect(url_for("upload_page"))

    ia = game["image_analysis"]
    theme = ia.get("theme", _fallback_theme())

    return render_template(
        "choose.html",
        game_id=game_id,
        image_url=game["image_url"],
        image_label=ia.get("label", ""),
        image_desc=ia.get("description", ""),
        theme=theme,
        choices=game["choices"],
        vision_mode=ia.get("vision_mode", "offline"),
        recommended=game.get("recommended", "reaction"),
    )


@app.get("/play/<game_id>/<choice_id>")
def play_page(game_id, choice_id):
    game = games.get(game_id)
    if not game:
        return redirect(url_for("upload_page"))

    game["picked"] = choice_id

    choice = next((c for c in game["choices"] if c["id"] == choice_id), None)
    if not choice:
        return redirect(url_for("choose_page", game_id=game_id))

    if choice_id not in game["bundle_by_choice"]:
        game["bundle_by_choice"][choice_id] = gemini_generate_play_bundle(game["image_analysis"], choice)

    bundle = game["bundle_by_choice"][choice_id]
    ia = game["image_analysis"]

    base_theme = ia.get("theme", _fallback_theme()).copy()
    base_theme["bg_css"] = bundle.get("bg_css", base_theme["bg_css"])

    return render_template(
        "play.html",
        game_id=game_id,
        image_url=game["image_url"],
        image_label=ia.get("label", ""),
        choice_id=choice_id,
        scene=bundle.get("scene", ""),
        theme=base_theme,
        settings_json=json.dumps(bundle.get("settings", {})),
        vision_mode=ia.get("vision_mode", "offline"),
    )


@app.post("/finish/<game_id>")
def finish_game(game_id):
    game = games.get(game_id)
    if not game:
        return jsonify({"ok": False, "error": "unknown_game"}), 404

    data = request.get_json(force=True)
    score = int(data.get("score", 0))
    choice_id = game.get("picked") or "unknown"

    ending = gemini_generate_ending(game["image_analysis"], choice_id, score)
    return jsonify({"ok": True, "ending": ending})


if __name__ == "__main__":
    print("🚀 SnapQuest running at http://127.0.0.1:5000")
    print("Using model:", GEMINI_MODEL)
    app.run(debug=True)
