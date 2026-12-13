"""Call the three routes of the running app and print the results.

Usage:  python tests/test_api.py            (app on http://localhost:5000)
        python tests/test_api.py http://host:port
"""
import json
import sys
import urllib.error
import urllib.request

BASE = sys.argv[1] if len(sys.argv) > 1 else "http://localhost:5000"

# Two cars from the test set (Task 1 split), so the true values are known
car_price = {"Make": "Nissan", "Type": "Altima", "Year": 2006, "Origin": "Saudi", "Color": "Bronze",
             "Options": "Semi Full", "Engine_Size": 2.5, "Fuel_Type": "Gas", "Gear_Type": "Automatic",
             "Mileage": 392000, "Region": "Riyadh"}                                  # true price 12,000 SAR
car_gear = {"Make": "Toyota", "Type": "Hilux", "Year": 2020, "Origin": "Gulf Arabic", "Color": "White",
            "Options": "Semi Full", "Engine_Size": 2.7, "Fuel_Type": "Gas", "Mileage": 27000,
            "Region": "Riyadh", "Price": 104500, "Negotiable": False}               # true: Manual


def post(path, payload):
    req = urllib.request.Request(BASE + path, data=json.dumps(payload).encode(),
                                 headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req) as r:
            return r.status, json.loads(r.read())
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read())


with urllib.request.urlopen(BASE + "/") as r:
    print("GET /", r.status)

print("POST /predict/price     ->", *post("/predict/price", car_price))
print("POST /predict/gear_type ->", *post("/predict/gear_type", car_gear))
car_opt = {k: v for k, v in car_gear.items()} | {"Gear_Type": "Manual"}   # true Options: Semi Full
car_opt.pop("Options")
print("POST /predict/options   ->", *post("/predict/options", car_opt))
print("Bad request (missing Year) ->", *post("/predict/price", {k: v for k, v in car_price.items() if k != "Year"}))
