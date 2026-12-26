"""Materialize the two-A100, fixed-prefix development panel. No fitted inputs."""
import argparse
import json
from pathlib import Path


def panel():
    rows = []
    decay = (0., .03, .10, .30)
    for i, lr in enumerate((.0003, .0005, .0008, .0012, .0018, .0027)):
        for j in range(4):
            # Rotate decay across sorted recipe IDs so every held fold sees all
            # six rates, with that rate's other three decay settings in training.
            index = 4*i+j
            recipe = f"r{index:02d}"
            for k, steps in enumerate((200, 400)):
                for rep in range(2):
                    seed = 261200 + 4*index + 2*k + rep
                    # Both schedules are identical through warmup. Distribute paired
                    # schedules across GPUs and balance schedule assignment.
                    for slot in range(2):
                        schedule = ("flat", "cosine")[(slot + rep + i + k) % 2]
                        rows.append(dict(run_id=f"{recipe}-{steps}-{rep}-{schedule}",
                                         recipe=recipe, lr=lr, wd=decay[(i+j) % 4],
                                         steps=steps, schedule=schedule, seed=seed))
    return rows


def profiles():
    return [dict(run_id=f"profile-{i}", recipe="profile", lr=.001, wd=.05,
                 steps=400, schedule=schedule, seed=260001)
            for i, schedule in enumerate(("flat", "cosine"))]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    target = parser.parse_args().directory
    target.mkdir(exist_ok=True, parents=True)
    for name, rows in (("plan", panel()), ("profile", profiles())):
        with (target / f"{name}.json").open("x") as f:
            json.dump(rows, f, indent=2, allow_nan=False)
            f.write("\n")
