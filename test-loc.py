import requests

url = "https://www.loc.gov/collections/chronicling-america/"
params = {
    "fo": "json",
    "q": "Mona",
    "c": 20,
}

response = requests.get(
    url,
    params=params,
    timeout=30,
)
response.raise_for_status()

data = response.json()

for item in data["results"]:
    print(item.get("title"), item.get("id"))

    
import requests

url = "https://www.loc.gov/collections/chronicling-america/"
params = {
    "fo": "json",
    "q": "Titanic",
    "c": 20,
}

response = requests.get(
    url,
    params=params,
    timeout=30,
)
response.raise_for_status()

data = response.json()

for item in data["results"]:
    print(item.get("title"), item.get("id"))
