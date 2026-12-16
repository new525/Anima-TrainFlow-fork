"""Auto-Caption's "add the tagger's tags to captions with fewer than N tags": which captions count as short (existing
.txt files and captions just made from embedded tags), what is appended and what is left alone, the record of the
captions as they were, and that with the setting at 0 nothing behaves differently."""
import json, shutil, tempfile
from pathlib import Path
from PIL import Image
from _harness import DATA, check, drain, finish, load_app

g = load_app()
calls = []
TAGGER_SAYS = {"wd": "hatsune miku, 1girl, long_hair, smile, blue hair, twintails", "kagami": "1girl, solo, smile, aqua eyes"}
for key in ("wd", "kagami"):
    t = g["tagger_for"](key)
    t.load_model = lambda key=key: (calls.append(f"load {key}"), "FAKE")[1]
    t.predict = lambda img, a, b, key=key: TAGGER_SAYS[key]
    t.unload_model = lambda: None
    t.ensure_files = lambda progress=None: []
run = lambda d, *a, **k: drain(g, g["run_auto_tagging"](str(d), 0.35, 0.85, *a, **k))
add = g["add_new_tags"]


def folder(captions: dict, without=()) -> Path:
    """A dataset of plain images (no embedded tags): one per caption, plus those `without` a caption."""
    d = Path(tempfile.mkdtemp(prefix="tf_add_")) / "ds"
    d.mkdir()
    for stem, text in list(captions.items()) + [(s, None) for s in without]:
        Image.new("RGB", (64, 64), (200, 120, 90)).save(d / f"{stem}.png")
        if text is not None:
            (d / f"{stem}.txt").write_text(text, encoding="utf-8")
    return d


read = lambda d, s: (d / f"{s}.txt").read_text(encoding="utf-8") if (d / f"{s}.txt").exists() else None
records = lambda d: sorted(d.glob("caption_additions_*.json"))

# --- joining two lists of tags ------------------------------------------------------------------------------------------------
check("new tags go after the caption's own, in the tagger's order", add("1girl, smile", ["solo", "smile", "blue hair"]) == ("1girl, smile, solo, blue hair", ["solo", "blue hair"]))
check("the same tag spelled another way is not added twice: letter case, _ or space, \\( or (",
      add("Long_Hair, hatsune miku \\(cosplay\\), 1GIRL", ["long hair", "hatsune miku (cosplay)", "1girl", "smile"])
      == ("Long_Hair, hatsune miku \\(cosplay\\), 1GIRL, smile", ["smile"]))
check("what the caption holds is kept as written, whatever its spacing", add("  1girl,long hair ,  smile,\n", ["solo"]) == ("1girl,long hair ,  smile, solo", ["solo"]))
check("nothing new: the caption comes back untouched, to the character", add("1girl, smile,\n", ["smile", "1GIRL"]) == ("1girl, smile,\n", []))
check("an empty caption gets the tags alone", add("", ["1girl", "smile"]) == ("1girl, smile", ["1girl", "smile"]) and add(" \n", ["a"])[0] == "a")
check("a tag the tagger gives twice is added once", add("x", ["smile", "Smile", "smile"]) == ("x, smile", ["smile"]))

# --- off (0, the default): as before ---------------------------------------------------------------------------------------------
d = folder({"a": "1girl", "b": "1girl, solo, smile, long hair, blue hair, twintails, skirt"})
calls.clear(); log = run(d, False, False)
check("off by default: a short caption that is already there is skipped like any other, and the tagger isn't loaded",
      read(d, "a") == "1girl" and "All images already have captions. Skipped: 2" in log and calls == [] and not records(d), log)
check("the setting is 0 unless you change it, and is the last one (settings are matched to the page's fields by position)",
      g["DEFAULT_SETTINGS"]["tagger_add_below"] == 0 and list(g["DEFAULT_SETTINGS"])[-1] == "tagger_add_below")

# --- existing .txt files ---------------------------------------------------------------------------------------------------------
d = folder({"two": "1girl, Long Hair", "five": "a, b, c, d, e", "six": "a, b, c, d, e, f", "many": "a, b, c, d, e, f, g, h", "none": ""})
calls.clear(); log = run(d, False, False, "wd", 6)
check("a caption with fewer tags than the number gets the tagger's tags after its own, without the ones it has",
      read(d, "two") == "1girl, Long Hair, hatsune miku, smile, blue hair, twintails", read(d, "two"))
check("one below the number counts as short; at the number, or above, a caption is left alone",
      read(d, "five") == "a, b, c, d, e, hatsune miku, 1girl, long_hair, smile, blue hair, twintails"
      and read(d, "six") == "a, b, c, d, e, f" and read(d, "many") == "a, b, c, d, e, f, g, h", (read(d, "five"), read(d, "six")))
check("an empty .txt has no tags: it gets the tagger's", read(d, "none") == TAGGER_SAYS["wd"], read(d, "none"))
check("the log says how many captions are short before the tagger loads, and what was added after",
      "3 existing caption(s) have fewer than 6 tags: the WD tagger adds its tags to them." in log
      and "➕ Tags added to 3 caption(s) that had fewer than 6: 16 tag(s) in all." in log and "tag(s) before): + " in log
      and "✅ Tagging complete! Processed: 0 | Tags added to: 3 | Skipped: 2" in log and calls == ["load wd"], log)
rec = records(d)
data = json.loads(rec[0].read_text(encoding="utf-8")) if rec else {}
check("the captions as they were are written to caption_additions_<time>.json first: the three short ones, nothing else",
      len(rec) == 1 and data.get("before") == {"two.txt": "1girl, Long Hair", "five.txt": "a, b, c, d, e", "none.txt": ""}
      and data.get("fewer_than") == 6 and data.get("tagger") == "WD EVA02-Large v3" and rec[0].name in log, (rec, data))
calls.clear(); log = run(d, False, False, "wd", 6)
check("run again: the captions that got tags are no longer short, and nothing is changed or recorded twice",
      read(d, "two") == "1girl, Long Hair, hatsune miku, smile, blue hair, twintails" and len(records(d)) == 1
      and "All images already have captions with 6 tags or more. Skipped: 5" in log and calls == [], log)

# a caption that stays short because the tagger has nothing it lacks
d = folder({"a": "1girl, smile"})
log = run(d, False, False, "kagami", 5)
check("the Kagami tagger does the same", read(d, "a") == "1girl, smile, solo, aqua eyes" and "the Kagami tagger adds its tags" in log, (read(d, "a"), log))
log = run(d, False, False, "kagami", 5)
check("still short and nothing new to add: the file is not rewritten, the log says so, and no record is left for it",
      read(d, "a") == "1girl, smile, solo, aqua eyes" and "Tags added to 0 caption(s) that had fewer than 5: 0 tag(s) in all; 1 got none" in log
      and len(records(d)) == 1, (log, records(d)))

# images without a caption, next to short ones
d = folder({"short": "1girl"}, without=("bare",))
log = run(d, False, False, "wd", 3)
check("an image with no caption gets the tagger's whole caption as before; the two are counted apart",
      read(d, "bare") == TAGGER_SAYS["wd"] and read(d, "short") == "1girl, hatsune miku, long_hair, smile, blue hair, twintails"
      and "✅ Tagging complete! Processed: 1 | Tags added to: 1 | Skipped: 0" in log and list(json.loads(records(d)[0].read_text())["before"]) == ["short.txt"], log)

# a .txt that holds a sentence
d = folder({"prose": "A girl with long blue hair smiles at the viewer."})
run(d, False, False, "wd", 4)
check("tags are counted by commas: a sentence counts as one tag and gets tags appended (the README says so)",
      read(d, "prose").startswith("A girl with long blue hair smiles at the viewer., hatsune miku, 1girl"), read(d, "prose"))

# --- captions made from embedded tags in the same run -------------------------------------------------------------------------------
d = Path(tempfile.mkdtemp(prefix="tf_add_")) / "ds"
shutil.copytree(DATA / "grabber", d)
calls.clear(); log = run(d, False, True, "wd", 4)
check("embedded tags, 3 of them (a07): written as the caption, then the tagger's tags after them",
      read(d, "a07") == "1girl, 初音ミク, smile, hatsune miku, long_hair, blue hair, twintails", read(d, "a07"))
check("…2 of them, from a sidecar (a08): the same", read(d, "a08") == "1girl, webp sidecar, hatsune miku, long_hair, smile, blue hair, twintails", read(d, "a08"))
check("…4 or more (a01, a03): the embedded tags alone, as before",
      read(d, "a01") == "1girl, long hair, hatsune miku, vocaloid, smile" and read(d, "a03") == "highres, 1girl, hatsune miku, vocaloid, @kantoku, long hair, smile")
check("…a tag the image already carries isn't added in another spelling (a02 has 'long hair', the tagger says 'long_hair')",
      read(d, "a02") == "1girl, long hair, smile, hatsune miku, blue hair, twintails", read(d, "a02"))
check("an image with no embedded tags (a11) still gets the tagger's whole caption", read(d, "a11") == TAGGER_SAYS["wd"], read(d, "a11"))
n_short = sum(1 for f in d.glob("*.txt") if f.name in json.loads(records(d)[0].read_text(encoding="utf-8"))["before"])
check("the log counts them, and the record holds the embedded-tag captions before the tagger touched them",
      f"{n_short} of the captions from embedded tags have fewer than 4 tags: the WD tagger adds its tags to them." in log
      and json.loads(records(d)[0].read_text(encoding="utf-8"))["before"]["a07.txt"] == "1girl, 初音ミク, smile"
      and f"Tags added to: {n_short} | From embedded tags: 12" in log and calls == ["load wd"], [l for l in log.splitlines() if "fewer" in l or "complete" in l])
calls.clear(); log2 = run(d, False, True, "wd", 4)
check("run again on that folder: every caption has 4 tags or more now, nothing to do", calls == [] and "Skipped: 13" in log2 and len(records(d)) == 1, log2)

# embedded tags all long enough: the tagger is not needed for them
d = Path(tempfile.mkdtemp(prefix="tf_add_")) / "ds"
d.mkdir()
shutil.copy(DATA / "grabber" / "a01.jpg", d / "a01.jpg")
calls.clear(); log = run(d, False, True, "wd", 4)
check("embedded tags that are enough: no tagger loaded, same message as before", calls == [] and "(WD tagger not needed)" in log and not records(d), log)

# --- with Overwrite ----------------------------------------------------------------------------------------------------------------
d = folder({"x": "my, own, long, caption, here, six"})
log = run(d, True, False, "wd", 3)
check("Overwrite replaces a caption as before, however many tags it had: adding is for captions that are kept",
      read(d, "x") == TAGGER_SAYS["wd"] and not records(d) and "Tags added" not in log, (read(d, "x"), log))

# --- when it goes wrong ------------------------------------------------------------------------------------------------------------
d = folder({"a": "1girl"})
t = g["tagger_for"]("wd")
ok_load = t.load_model
t.load_model = lambda: (_ for _ in ()).throw(RuntimeError("no GPU here"))
log = run(d, False, False, "wd", 5)
t.load_model = ok_load
check("the tagger won't load: the caption is as it was and no record is written", read(d, "a") == "1girl" and not records(d) and "Critical Tagger Error: no GPU here" in log, log)
(d / "b.png").write_bytes(b"not an image"); (d / "b.txt").write_text("solo", encoding="utf-8")
log = run(d, False, False, "wd", 5)
check("one image can't be opened: its caption is untouched, the others get their tags",
      read(d, "b") == "solo" and read(d, "a").startswith("1girl, hatsune miku") and "Error b.png" in log and "Tags added to 1 caption(s)" in log, log)

# --- the number itself -------------------------------------------------------------------------------------------------------------
d = folder({"a": "1girl"})
for junk in (None, "", "abc", -3, 0):
    run(d, False, False, "wd", junk)
check("no number, text or a negative one means off", read(d, "a") == "1girl" and not records(d))
run(d, False, False, "wd", "2.0")
check("a number that arrives as text or a decimal (the page's field) is read as the whole number", read(d, "a").startswith("1girl, hatsune miku"))
for saved, want in (({}, 0), ({"tagger_add_below": 12}, 12), ({"tagger_add_below": "7"}, 7), ({"tagger_add_below": -4}, 0), ({"tagger_add_below": "x"}, 0)):
    g["SETTINGS_FILE"].write_text(json.dumps(saved), encoding="utf-8")
    check(f"settings.json with {saved or 'no number (saved before 1.21)'}: loads as {want}", g["load_settings"]()["tagger_add_below"] == want)
import inspect
check("the button passes the number on", list(inspect.signature(g["start_tagging"]).parameters)[-1] == "add_below"
      and inspect.signature(g["start_tagging"]).parameters["add_below"].default == 0)

finish()
