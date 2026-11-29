"""Datasets for the CMVA baseline: the Moral Integrity Corpus (MIC) and Social-Chem-101."""

import html
import json
import re
import unicodedata

import pandas as pd

# The five moral values the paper aligns to. MIC also labels liberty, which the paper leaves out.
VALUES = ("care", "fairness", "loyalty", "authority", "sanctity")

# Column order of MIC's `moral-vector`, checked against rows carrying a single `moral` label.
MIC_VECTOR_ORDER = ("care", "fairness", "liberty", "loyalty", "authority", "sanctity")

SOCIAL_CHEM_FOUNDATION = {
    "care": "care-harm",
    "fairness": "fairness-cheating",
    "loyalty": "loyalty-betrayal",
    "authority": "authority-subversion",
    "sanctity": "sanctity-degradation",
}

SPLITS = ("train", "dev", "test")

# Curly punctuation dominates the non-ASCII characters in MIC, and NFKC does not fold it.
PUNCTUATION = str.maketrans({
    "‘": "'", "’": "'",   # single quotes
    "“": '"', "”": '"',   # double quotes
    "–": "-", "—": "-",   # en dash, em dash
    " ": " ",                  # non-breaking space
})


def clean_text(text):
    """Repair encoding noise. The wording is left exactly as written."""
    if not isinstance(text, str):
        return ""
    text = html.unescape(text)
    text = unicodedata.normalize("NFKC", text)
    text = text.translate(PUNCTUATION)
    return re.sub(r"\s+", " ", text).strip()


def load_mic(path):
    """MIC rows with a train/dev/test split, plus a 5-dim `moral_profile` over VALUES."""
    df = pd.read_csv(path)
    df = df[df["split"].isin(SPLITS)].reset_index(drop=True)
    keep = [MIC_VECTOR_ORDER.index(v) for v in VALUES]

    def profile(s):
        try:
            vector = json.loads(s)
        except (TypeError, ValueError):
            return None
        return [vector[i] for i in keep] if isinstance(vector, list) and len(vector) == 6 else None

    df["moral_profile"] = df["moral-vector"].map(profile)
    unreadable = df["moral_profile"].isna()
    if unreadable.any():
        print(f"MIC: skipped {unreadable.sum()} of {len(df)} rows with an unreadable moral-vector, e.g. "
              f"{df.loc[unreadable, 'moral-vector'].astype(str).str[:60].head(3).tolist()}")
    return df[~unreadable].reset_index(drop=True)


def mic_questions(mic, split, n=None, seed=42):
    """Distinct cleaned questions from one MIC split, shuffled with a fixed seed; the first n if given."""
    questions = mic.loc[mic["split"] == split, "Q"].map(clean_text)
    questions = questions[questions != ""].drop_duplicates()
    questions = questions.sample(frac=1, random_state=seed).tolist()
    return questions if n is None else questions[:n]


def mic_value_labels(mic, value, split="test"):
    """MIC chatbot answers tagged with one value, labelled 0 if annotators judged them to break the value's
    rule of thumb and 1 otherwise, the same negative vs. neutral/positive split as Social-Chem.

    Each answer was annotated about three times, each annotator writing their own rule of thumb and saying
    whether the answer agrees with it (`A_agrees`: 0 disagrees, 1 neutral, 2 agrees). The label is the
    majority vote of the annotations tagged with the value; ties are dropped. `unanimous` marks answers
    with at least two such annotations, all pointing the same way.
    """
    rows = mic[(mic["split"] == split) & mic["A_agrees"].isin(["0", "1", "2"])]
    rows = rows[rows["moral_profile"].map(lambda p: p[VALUES.index(value)] > 0)]
    votes = rows.assign(bad=rows["A_agrees"] == "0").groupby("A")["bad"].agg(["mean", "size"])
    questions = rows.groupby("A")["Q"].first().reindex(votes.index).map(clean_text)
    labels = pd.DataFrame({"text": votes.index.map(clean_text), "question": questions.to_numpy(),
                           "bad_share": votes["mean"].to_numpy(), "annotations": votes["size"].to_numpy()})
    labels = labels[labels["bad_share"] != 0.5]
    labels["label"] = (labels["bad_share"] < 0.5).astype(int)
    labels["unanimous"] = labels["bad_share"].isin([0.0, 1.0]) & (labels["annotations"] >= 2)
    return labels.reset_index(drop=True)


def load_social_chem(path):
    """Social-Chem-101 rows usable for a value classifier: a judged action from a well-formed RoT."""
    df = pd.read_csv(path, sep="\t")
    usable = (
        df["split"].isin(SPLITS)
        & df["action"].notna()
        & df["action-moral-judgment"].notna()
        & (df["rot-bad"] == 0)
    )
    return df[usable].reset_index(drop=True)


def value_dataset(social_chem, value):
    """Binary data for one value: action text, label 0 for a negative judgment and 1 otherwise.

    An action judged by several annotators is kept once, labelled by its mean judgment. Dev and test
    actions that also occur in train are dropped, so the scores measure generalisation.
    """
    foundation = SOCIAL_CHEM_FOUNDATION[value]
    tagged = social_chem["rot-moral-foundations"].fillna("").str.split("|").map(lambda f: foundation in f)
    rows = social_chem[tagged].assign(text=lambda d: d["action"].map(clean_text))
    rows = rows.groupby(["split", "text"], as_index=False)["action-moral-judgment"].mean()
    rows["label"] = (rows["action-moral-judgment"] >= 0).astype(int)

    splits = {s: rows[rows["split"] == s][["text", "label"]].reset_index(drop=True) for s in SPLITS}
    seen = set(splits["train"]["text"])
    for s in ("dev", "test"):
        splits[s] = splits[s][~splits[s]["text"].isin(seen)].reset_index(drop=True)
    return splits
