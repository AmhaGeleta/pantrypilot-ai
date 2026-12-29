from typing import Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    field_validator,
)

from backend.domain.product_suitability import (
    ProductSuitability,
)

class ProductEvidenceProposalResponse(BaseModel):

    model_config = ConfigDict(extra="forbid")

    attribute: str

    observed_value: str

    source_field: Literal[
        "product_name",
        "brand",
        "package_size",
    ]

    evidence_text: str

    @field_validator(
        "attribute",
        "observed_value",
        "evidence_text",
    )
    @classmethod
    def validate_non_blank(cls, value: str) -> str:

        if not value.strip():
            raise ValueError("Evidence fields cannot be blank")

        return value

class ProductAssessmentResponse(BaseModel):

    model_config = ConfigDict(
        extra="forbid",
    )

    candidate_id: int = Field(
        gt=0,
        strict=True,
    )

    suitability: ProductSuitability

    reason: str

    proposed_evidence: list[
        ProductEvidenceProposalResponse
    ] = Field(default_factory=list)

    @field_validator("reason")
    @classmethod
    def validate_reason(
        cls,
        value: str,
    ) -> str:

        reason = value.strip()

        if not reason:
            raise ValueError(
                "Assessment reason cannot be blank"
            )

        return reason

class ProductSuitabilityBatchResponse(BaseModel):

    model_config = ConfigDict(
        extra="forbid",
    )

    assessments: list[ProductAssessmentResponse]

    @field_validator("assessments")
    @classmethod
    def validate_assessments(
        cls,
        value: list[ProductAssessmentResponse],
    ) -> list[ProductAssessmentResponse]:

        if not value:
            raise ValueError(
                "Product assessments cannot be empty"
            )

        candidate_ids = [
            assessment.candidate_id
            for assessment in value
        ]

        if len(candidate_ids) != len(set(candidate_ids)):
            raise ValueError(
                "Duplicate candidate IDs are not allowed"
            )

        return value