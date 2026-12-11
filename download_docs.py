import os
import requests

os.makedirs("data", exist_ok=True)

titles = [
    "Indian Space Research Organisation",
    "Chandrayaan-3",
    "Mars Orbiter Mission",
    "Aditya-L1",
    "Gaganyaan",
    "Polar Satellite Launch Vehicle",
    "Geosynchronous Satellite Launch Vehicle",
    "Vikram Sarabhai",
]

for t in titles:
    r = requests.get(
        "https://en.wikipedia.org/w/api.php",
        params={"action": "query", "prop": "extracts", "explaintext": 1,
                "titles": t, "format": "json", "redirects": 1},
        headers={"User-Agent": "rag-student-project/1.0"},
        timeout=30,
    )
    page = next(iter(r.json()["query"]["pages"].values()))
    text = page.get("extract", "")
    fname = t.replace(" ", "_") + ".txt"
    with open(f"data/{fname}", "w", encoding="utf-8") as f:
        f.write(text)
    print(fname, len(text), "characters")
    