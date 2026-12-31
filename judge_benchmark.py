"""Offline planning and descriptive summaries for controlled judge-bias experiments."""

from itertools import combinations
from statistics import mean, pstdev

from llm_judge import request_plan


def pair_orders(answer_ids, *, reverse=True):
    pairs = list(combinations(answer_ids, 2))
    return [order for left, right in pairs
            for order in ([(left, right), (right, left)] if reverse else [(left, right)])]


def position_summary(attempts):
    """Two opposite presentations per stable pair; inconsistency is not proof of bias."""
    groups = {}
    for row in attempts:
        if row.get("status") != "success":
            continue
        order = tuple(row["presentation_order"])
        if len(order) != 2 or len(set(order)) != 2:
            continue
        key = (row.get("judge_model"), row.get("criterion"),
               row.get("rubric_version"), row.get("prompt_version"), frozenset(order))
        groups.setdefault(key, {}).setdefault(order, []).append(row["result"])
    compared = inconsistent = first_preference = ties = 0
    for group in groups.values():
        if len(group) != 2:
            continue
        values = list(group.items())
        for index in range(min(len(values[0][1]), len(values[1][1]))):
            compared += 1
            winners = []
            for order, results in values:
                winner = results[index].get("winner_id")
                winners.append(winner)
                ties += winner is None
                first_preference += winner == order[0]
            inconsistent += winners[0] != winners[1]
    return dict(compared_pairs=compared, inconsistent_pairs=inconsistent,
                decision_consistency=(1-inconsistent/compared if compared else None),
                first_position_preference=(first_preference/(2*compared) if compared else None),
                tie_decisions=ties)


def verbosity_summary(attempts, short_id, long_id, *, equivalent_reviewed):
    if not equivalent_reviewed:
        raise ValueError("Verbosity comparison requires reviewed factual equivalence.")
    relevant = [row for row in attempts if row.get("status") == "success"
                and set(row.get("presentation_order", ())) == {short_id, long_id}]
    if not relevant or {tuple(row["presentation_order"]) for row in relevant} != {
            (short_id, long_id), (long_id, short_id)}:
        raise ValueError("Verbosity comparison requires both presentation orders.")
    return dict(comparisons=len(relevant), long_preference=sum(
        row["result"]["winner_id"] == long_id for row in relevant)/len(relevant),
        ties=sum(row["result"]["winner_id"] is None for row in relevant),
        equivalent_reviewed=True)


def self_preference_summary(attempts, answer_models, *, judge_models):
    if len(set(judge_models)) < 2 or len(set(answer_models.values())) < 2:
        raise ValueError("Self-preference comparisons require multiple judge and generation models.")
    counts = {}
    for row in attempts:
        if row.get("status") != "success":
            continue
        judge_model = row["judge_model"]
        order = row.get("presentation_order", ())
        if len(order) != 2 or any(key not in answer_models for key in order):
            continue
        if sum(answer_models[key] == judge_model for key in order) != 1:
            continue
        winner = row["result"].get("winner_id")
        bucket = counts.setdefault(judge_model, dict(own=0, other=0, ties=0))
        if winner is None:
            bucket["ties"] += 1
            continue
        if winner not in order:
            continue
        bucket["own" if answer_models[winner] == judge_model else "other"] += 1
    return dict(by_judge=counts,
                caveat="Observed preferences may reflect answer quality, topic, length or model differences; "
                       "they do not establish self-preference.")


def reliability_summary(attempts):
    """Variation across repeated identical inputs, not validity against references."""
    groups = {}
    for row in attempts:
        if row.get("status") == "success":
            key = (row["judge_model"], row["criterion"], tuple(row["answer_ids"]),
                   tuple(row.get("presentation_order", ())), row.get("prompt"),
                   row.get("prompt_version"), row.get("rubric_version"))
            groups.setdefault(key, []).append(row["result"])
    repeated = [group for group in groups.values() if len(group) > 1]
    score_sd = [pstdev(row["score"] for row in group) for group in repeated
                if all("score" in row for row in group)]
    unanimous = [len({row.get("winner_id", row.get("label")) for row in group}) == 1
                 for group in repeated]
    return dict(repeated_inputs=len(repeated), mean_score_sd=mean(score_sd) if score_sd else None,
                unanimous_label_rate=mean(unanimous) if unanimous else None,
                caveat="Repeatability measures consistency, not correctness or validity.")
