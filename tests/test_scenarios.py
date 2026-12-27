"""Автотест повторяет ту же команду, что и ./run.sh scenarios."""

from scout_agent.scenarios import run_all_scenarios


def test_required_scenarios():
    run_all_scenarios()
