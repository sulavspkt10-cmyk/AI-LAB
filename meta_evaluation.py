"""Offline agreement and classification metrics for matching reviewed labels."""


def binary_from_score(score, criterion, threshold=0.5):
    if type(score) not in (int, float) or not 0 <= score <= 1:
        raise ValueError("Score must be within 0..1.")
    if type(threshold) not in (int, float) or not 0 <= threshold <= 1:
        raise ValueError("Threshold must be within 0..1.")
    return ("unfaithful" if score < threshold else "faithful") if criterion == "faithfulness" else (
        "fail" if score < threshold else "pass")


def _human_label(label, criterion):
    if label not in ("pass", "fail"):
        raise ValueError("Human binary label must be pass or fail.")
    return ("unfaithful" if label == "fail" else "faithful") if criterion == "faithfulness" else label


def classification_metrics(pairs, *, positive="unfaithful"):
    """Pairs are (reviewed human truth, judge prediction); undefined ratios are None."""
    pairs = list(pairs)
    n = len(pairs)
    if not n:
        return dict(n=0, positive_class=positive, confusion_matrix=None,
                    observed_agreement=None, expected_agreement=None, cohen_kappa=None,
                    accuracy=None, precision=None, recall=None, f1=None)
    tp = sum(truth == positive and predicted == positive for truth, predicted in pairs)
    fp = sum(truth != positive and predicted == positive for truth, predicted in pairs)
    fn = sum(truth == positive and predicted != positive for truth, predicted in pairs)
    tn = n-tp-fp-fn
    observed = (tp+tn)/n
    p_truth = (tp+fn)/n
    p_pred = (tp+fp)/n
    expected = p_truth*p_pred+(1-p_truth)*(1-p_pred)
    return dict(n=n, positive_class=positive,
                confusion_matrix=dict(TP=tp, FP=fp, FN=fn, TN=tn),
                observed_agreement=observed, expected_agreement=expected,
                cohen_kappa=((observed-expected)/(1-expected) if expected != 1 else None),
                accuracy=observed,
                precision=(tp/(tp+fp) if tp+fp else None),
                recall=(tp/(tp+fn) if tp+fn else None),
                f1=(2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else None))


def compare_saved(answers, humans, attempts, *, criterion="faithfulness",
                  partition="heldout", threshold=0.5, judge_model=None,
                  evaluator=None, rubric_version=None, prompt_version=None):
    """Match only one reviewed human and one successful pointwise judge label per snapshot."""
    if partition not in ("calibration", "heldout"):
        raise ValueError("Choose one dataset partition.")
    by_id = {row["id"]: row for row in answers if row["partition"] == partition}
    human_candidates = {}
    excluded = 0
    for row in humans:
        key = row["answer_id"]
        if (key not in by_id or row["criterion"] != criterion or row["state"] != "reviewed"
                or evaluator is not None and row["evaluator"] != evaluator
                or rubric_version is not None and row.get("rubric_version") != rubric_version):
            excluded += 1
            continue
        human_candidates.setdefault(key, []).append(_human_label(row["binary_label"], criterion))
    ambiguous_human = sum(len(values) > 1 for values in human_candidates.values())
    human = {key: values[0] for key, values in human_candidates.items() if len(values) == 1}
    excluded += sum(len(values) for values in human_candidates.values() if len(values) > 1)
    judge = {}
    failures = 0
    for row in attempts:
        ids = row["answer_ids"]
        if row["method"] != "pointwise" or row["criterion"] != criterion or len(ids) != 1 or (
                judge_model is not None and row["judge_model"] != judge_model) or (
                rubric_version is not None and row.get("rubric_version") != rubric_version) or (
                prompt_version is not None and row.get("prompt_version") != prompt_version):
            excluded += 1
            continue
        key = ids[0]
        if key not in by_id:
            excluded += 1
            continue
        if (row.get("partition") != partition or
                row.get("evidence_hash") != by_id[key]["evidence_hash"]):
            excluded += 1
            continue
        if row["status"] != "success":
            failures += 1
            continue
        if key in judge:
            excluded += 1
            continue
        score = row["result"]["score"]
        judge[key] = binary_from_score(score, criterion, threshold)
    matched = sorted(set(human) & set(judge))
    metrics = classification_metrics(((human[key], judge[key]) for key in matched),
                                     positive="unfaithful" if criterion == "faithfulness" else "fail")
    return dict(metrics, partition=partition, criterion=criterion, threshold=threshold,
                comparison="accuracy_against_reviewed_human_labels",
                matched_answer_ids=matched,
                disagreements=[dict(answer_id=key, human=human[key], judge=judge[key])
                               for key in matched if human[key] != judge[key]],
                missing_human_labels=len(set(judge)-set(human)),
                missing_judge_labels=len(set(human)-set(judge)),
                ambiguous_human_labels=ambiguous_human,
                failed_evaluations=failures, excluded_records=excluded)


def inter_judge_agreement(labels_a, labels_b, *, positive="unfaithful"):
    """Agreement only; no ground truth or accuracy claim."""
    shared = sorted(set(labels_a) & set(labels_b))
    return dict(classification_metrics(((labels_a[key], labels_b[key]) for key in shared),
                                       positive=positive),
                comparison="inter_judge_agreement", matched_ids=shared,
                missing_from_a=len(set(labels_b)-set(labels_a)),
                missing_from_b=len(set(labels_a)-set(labels_b)))
