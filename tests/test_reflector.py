
import json
import os
from collections import defaultdict

from app.ace.experience import build_experiences
from app.ace.schemas import GeneratorOutput
from app.ace.reflector import Reflector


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


# Load original evaluated experiences.
with open("artifacts/baseline_results.json") as file:
    report = json.load(file)

experiences = build_experiences(report["results"])

evaluated_experiences = [
    experience
    for experience in experiences
    if experience.evaluation_success is not None
]

evaluated_experiences = select_experiences(
    evaluated_experiences,
    limit=10,
)

# Load existing Generator proposals.
with open("artifacts/ace/generator_proposals.json") as file:
    proposal_data = json.load(file)

proposals = GeneratorOutput.model_validate(proposal_data)

print(f"Experiences available: {len(evaluated_experiences)}")
print(f"Proposals to review: {len(proposals.proposals)}")

# Run Reflector.
reflector = Reflector()

result = reflector.reflect(
    proposals=proposals,
    experiences=evaluated_experiences,
)

print("\n========== REFLECTOR REVIEWS ==========")

for review in result.reviews:
    print(review.model_dump_json(indent=2))

# Persist reviews separately from original proposals.
output_path = "artifacts/ace/reflector_reviews.json"

os.makedirs("artifacts/ace", exist_ok=True)

with open(output_path, "w") as file:
    json.dump(
        result.model_dump(mode="json"),
        file,
        indent=2,
    )

print(f"\nReviews saved to: {output_path}")
