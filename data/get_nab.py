import json
import os
import urllib.request

BASE = "https://raw.githubusercontent.com/numenta/NAB/master/"
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "nab")
os.makedirs(OUT, exist_ok=True)

urllib.request.urlretrieve(BASE + "labels/combined_windows.json", os.path.join(OUT, "combined_windows.json"))
windows = json.load(open(os.path.join(OUT, "combined_windows.json")))

for name in windows:
    if name.startswith("real"):
        path = os.path.join(OUT, name)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        urllib.request.urlretrieve(BASE + "data/" + name, path)
        print(name)
