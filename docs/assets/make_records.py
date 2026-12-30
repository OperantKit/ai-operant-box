"""Draw fi_scallop.png and fi_constant.png: two programs in the same chamber on FI 30 s.

    pip install "operantkit-ai-operant-box[viz]"
    python docs/assets/make_records.py
"""

from __future__ import annotations

import random
from pathlib import Path

from ai_operant_box.agent.bernoulli_agent import BernoulliAgent
from ai_operant_box.agent.scallop_agent import ScallopingAgent
from ai_operant_box.analytics.record import CumulativeRecorder
from ai_operant_box.chamber.environment import OperantBox
from ai_operant_box.chamber.schedule import FixedInterval

HERE = Path(__file__).resolve().parent


def main() -> None:
    for name, title in (("fi_scallop", "ScallopingAgent, FI 30 s"), ("fi_constant", "BernoulliAgent, FI 30 s")):
        random.seed(42)
        agent = ScallopingAgent(k=0.005) if name == "fi_scallop" else BernoulliAgent(p=0.5)
        box = OperantBox(subject=agent, schedule=FixedInterval(30.0))
        for _ in range(300):
            if name == "fi_scallop":
                agent.update_time(1.0)
            box.step(1.0)
        CumulativeRecorder(box.records).save_png(str(HERE / f"{name}.png"), title=title)
        print(name, len(box.records), sum(r.is_reinforced for r in box.records))


if __name__ == "__main__":
    main()
