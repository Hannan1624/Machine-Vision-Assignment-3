import json

m = json.load(open(r"C:\Users\Adnan\Downloads\Adnan Machine Vision Assignment\results\metrics.json"))
s = m["scores"]
print("TEST length error:", s["length_error_mm"], "mm =", s["length_error_pct"], "%")
print("TRAIN length error:", m["train"]["scores"]["length_error_mm"], "mm =", m["train"]["scores"]["length_error_pct"], "%")
for t, p in m["per_type"].items():
    print(f"  {t:9} length error {p['length_error_mm']} mm | area error {p['area_error_pct']}%")
