"""Submission packaging, local validation, and portal upload interface.

Note on portal rules
--------------------
The OpenADMET x Phare Bio ADMET Blind Challenge does **not** expose a headless
submission API: every leaderboard entry must be uploaded via the Hugging Face
Space portal (``https://openadmet-phare-challenge.hf.space/``) while signed in
with a personal Hugging Face account (rate-limited to 1 submission per track
every 12 hours).

This module provides:
1. ``SubmissionMetadata`` & ``SubmissionPackage`` for structured submission metadata.
2. ``prepare_submission()`` to validate a prediction file locally using the
   official ``validation`` package before you risk a 12-hour submission slot.
3. ``submit_via_portal()`` to launch the official submission portal in your
   browser, print an exact upload checklist, and log the submission locally.
4. ``upload_report_to_hf()`` (optional) to upload a model report or artifact to
   your own Hugging Face repo for the required Model Report Link.
"""

from __future__ import annotations

import argparse
import json
import webbrowser
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal

import pandas as pd

from validation import (
    validate_classification_submission,
    validate_regression_submission,
)

CHALLENGE_SPACE_URL = "https://huggingface.co/spaces/openadmet/phare-challenge"
DIRECT_SPACE_URL = "https://openadmet-phare-challenge.hf.space/"


@dataclass
class SubmissionMetadata:
    """Metadata fields shown on the Phare Challenge Submit tab."""

    track: Literal["regression", "classification"] = "regression"
    alias: str = ""
    anonymous: bool = True
    used_proprietary_data: bool = False
    open_source_code: bool = True
    model_report_link: str = ""
    full_name: str = ""
    discord_username: str = ""
    email: str = ""
    affiliation: str = ""

    def validate(self) -> None:
        if self.track not in ("regression", "classification"):
            raise ValueError(
                f"track must be 'regression' or 'classification', got {self.track!r}."
            )
        if len(self.alias) > 40:
            raise ValueError("Alias must be at most 40 characters.")
        forbidden = set('<>&"\'`')
        if any(ch in forbidden for ch in self.alias):
            raise ValueError(
                "Alias cannot contain any of the characters: < > & \" ' `"
            )
        if self.open_source_code and self.model_report_link:
            if not self.model_report_link.startswith(("https://", "http://")):
                raise ValueError("model_report_link must be a valid HTTP(S) URL.")


@dataclass
class SubmissionPackage:
    """Validated submission file bundled with its portal metadata."""

    file_path: Path
    metadata: SubmissionMetadata
    is_valid: bool
    errors: list[str]
    portal_url: str = DIRECT_SPACE_URL

    def to_record(self) -> dict[str, object]:
        return {
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "file_path": str(self.file_path.resolve()),
            "is_valid": self.is_valid,
            "errors": self.errors,
            "portal_url": self.portal_url,
            "metadata": asdict(self.metadata),
        }


def prepare_submission(
    file_path: Path | str,
    track: Literal["regression", "classification"] = "regression",
    expected_ids: set[str] | None = None,
    test_df: pd.DataFrame | None = None,
    metadata: SubmissionMetadata | None = None,
    strict: bool = True,
) -> SubmissionPackage:
    """Validate a submission file locally and return a ``SubmissionPackage``.

    Parameters
    ----------
    file_path : Path | str
        Path to a ``.parquet`` (preferred) or ``.csv`` prediction file.
    track : {"regression", "classification"}
        Challenge track.
    expected_ids : set[str] | None
        Optional set of expected ``Molecule_Name`` IDs from the blind test set.
    test_df : pd.DataFrame | None
        Optional blind test DataFrame; if provided and ``expected_ids`` is None,
        IDs are extracted from ``test_df["Molecule_Name"]``.
    metadata : SubmissionMetadata | None
        Submission form metadata (alias, disclosures, model report link, etc.).
    strict : bool
        If True (default), raise ``ValueError`` when local validation fails so
        you never waste a 12-hour rate-limited submission attempt.
    """
    path = Path(file_path).resolve()
    meta = metadata or SubmissionMetadata(track=track)
    meta.track = track
    meta.validate()

    if expected_ids is None and test_df is not None:
        expected_ids = set(test_df["Molecule_Name"].astype(str))

    if track == "regression":
        is_valid, errors = validate_regression_submission(
            path, expected_ids=expected_ids
        )
    else:
        is_valid, errors = validate_classification_submission(
            path, expected_ids=expected_ids
        )

    package = SubmissionPackage(
        file_path=path,
        metadata=meta,
        is_valid=is_valid,
        errors=errors,
    )

    if strict and not is_valid:
        joined = "\n  - ".join(errors)
        raise ValueError(f"Submission validation failed for {path}:\n  - {joined}")

    return package


def submit_via_portal(
    package: SubmissionPackage,
    open_browser: bool = True,
    use_direct_url: bool = True,
    log_file: Path | str = "outputs/submissions_log.jsonl",
) -> dict[str, object]:
    """Open the official Hugging Face Space Submit portal and log the attempt.

    Because the challenge enforces interactive Hugging Face OAuth with no API
    endpoint, this helper validates the package, opens the portal in your
    default browser, prints the exact fields to paste/upload, and records a
    timestamped entry in ``log_file``.
    """
    if not package.is_valid:
        raise ValueError(
            "Refusing to open portal for an invalid submission package. "
            f"Errors: {package.errors}"
        )

    url = DIRECT_SPACE_URL if use_direct_url else CHALLENGE_SPACE_URL
    package.portal_url = url
    track_label = (
        "ADME & RPTEC Regression"
        if package.metadata.track == "regression"
        else "hERG Classification"
    )

    print("=" * 72)
    print("OpenADMET x Phare Bio Submission Portal Checklist")
    print("=" * 72)
    print(f"Portal URL        : {url}")
    print(f"Track             : {track_label}")
    print(f"Prediction File   : {package.file_path}")
    print(f"Alias             : {package.metadata.alias or '(default / optional)'}")
    print(f"Submit anonymously: {package.metadata.anonymous}")
    print(f"Proprietary data  : {package.metadata.used_proprietary_data}")
    print(f"Open-source code  : {package.metadata.open_source_code}")
    print(f"Model Report Link : {package.metadata.model_report_link or '(add before deadline)'}")
    print("=" * 72)

    if open_browser:
        webbrowser.open(url)

    record = package.to_record()
    log_path = Path(log_file)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")

    return record


def upload_report_to_hf(
    local_path: Path | str,
    repo_id: str,
    path_in_repo: str | None = None,
    repo_type: Literal["model", "dataset", "space"] = "model",
    token: str | None = None,
    commit_message: str = "Upload Phare Challenge model report/artifact",
) -> str:
    """Upload a model report or artifact file to your own Hugging Face repo.

    Returns the public HTTPS URL of the uploaded file, which can be used as
    the ``Model Report Link`` on the challenge submission form.
    """
    from huggingface_hub import HfApi

    src = Path(local_path).resolve()
    if not src.exists():
        raise FileNotFoundError(f"File not found: {src}")

    dest = path_in_repo or src.name
    api = HfApi(token=token)
    api.create_repo(repo_id=repo_id, repo_type=repo_type, exist_ok=True)
    api.upload_file(
        path_or_fileobj=str(src),
        path_in_repo=dest,
        repo_id=repo_id,
        repo_type=repo_type,
        commit_message=commit_message,
    )
    prefix = "" if repo_type == "model" else f"{repo_type}s/"
    return f"https://huggingface.co/{prefix}{repo_id}/blob/main/{dest}"


def _cli() -> None:
    parser = argparse.ArgumentParser(
        description="Validate a Phare Challenge submission and open the upload portal."
    )
    parser.add_argument("--file", required=True, help="Path to .parquet or .csv file.")
    parser.add_argument(
        "--track",
        choices=["regression", "classification"],
        default="regression",
        help="Challenge track.",
    )
    parser.add_argument("--alias", default="", help="Leaderboard display alias.")
    parser.add_argument(
        "--report-url", default="", help="Optional Model Report Link (GitHub/HF URL)."
    )
    parser.add_argument(
        "--no-browser",
        action="store_true",
        help="Validate and log only without launching the web browser.",
    )
    args = parser.parse_args()

    meta = SubmissionMetadata(
        track=args.track,
        alias=args.alias,
        model_report_link=args.report_url,
    )
    pkg = prepare_submission(args.file, track=args.track, metadata=meta, strict=True)
    submit_via_portal(pkg, open_browser=not args.no_browser)


if __name__ == "__main__":
    _cli()
