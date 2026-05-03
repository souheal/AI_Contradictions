"""Backward-compatible triplet wrapper over the unified claim schema."""

from __future__ import annotations

from typing import Any

from src.claim_extractor import extract_claims_from_testimony, normalize_arabic


def extract_triplets(testimony: str, witness_id: str = "w1") -> dict[str, Any]:
    claims = extract_claims_from_testimony(testimony, witness_id=witness_id)
    triplets = []
    for index, claim in enumerate(claims, start=1):
        triplets.append(
            {
                "id": f"{witness_id}_t{index}",
                "entity1": claim["subject"],
                "relation": claim["relation"],
                "entity2": claim["value"],
                "time": claim["time"],
                "location": claim["location"],
                "axis": claim["axis"],
                "text": claim["original_text"],
                "witness_id": witness_id,
                "polarity": claim["polarity"],
                "certainty": claim["certainty"],
                "modality": claim["modality"],
                "confidence": claim["confidence"],
                "claim_id": claim["claim_id"],
            }
        )
    return {
        "witness_id": witness_id,
        "raw_text": testimony,
        "clean_text": normalize_arabic(testimony),
        "triplets": triplets,
        "claims": claims,
    }
