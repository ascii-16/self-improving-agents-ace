
import json
import os
from collections import defaultdict

from app.ace.experience import build_experiences
from app.ace.generator import Generator


with open("artifacts/baseline_results.json") as file:
    report = json.load(file)

experiences = build_experiences(report["results"])

# Only evaluated experiences should influence learning.
evaluated_experiences = [
    experience
    for experience in experiences
    if experience.evaluation_success is not None
]


def select_experiences(experiences, limit=10):
    categories = defaultdict(list)

    for experience in experiences:
        task_id = experience.task_id or ""

        if task_id.startswith("calc_"):
            categories["calculator"].append(experience)
        elif task_id.startswith("knowledge_"):
            categories["knowledge"].append(experience)
        else:
            categories["combined"].append(experience)

    quotas = {
        "calculator": 3,
        "knowledge": 3,
        "combined": 4,
    }

    selected = []

    for category, quota in quotas.items():
        selected.extend(categories[category][:quota])

    return selected[:limit]


evaluated_experiences = select_experiences(
    evaluated_experiences,
    limit=10,
)

print(f"Experiences available: {len(experiences)}")
print(f"Evaluated experiences: {len(evaluated_experiences)}")

generator = Generator()
result = generator.generate(evaluated_experiences)

print("\n========== GENERATOR PROPOSALS ==========")

for proposal in result.proposals:
    print(proposal.model_dump_json(indent=2))

output_path = "artifacts/ace/generator_proposals.json"

os.makedirs("artifacts/ace", exist_ok=True)

with open(output_path, "w") as file:
    json.dump(
        result.model_dump(mode="json"),
        file,
        indent=2,
    )

print(f"\nProposals saved to: {output_path}")
