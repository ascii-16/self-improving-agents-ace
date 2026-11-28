import json

from app.ace.experience import build_experiences


with open("artifacts/baseline_results.json") as file:
    report = json.load(file)

experiences = build_experiences(report["results"])

print(f"Experiences created: {len(experiences)}")

for experience in experiences[:3]:
    print(experience.model_dump_json(indent=2))