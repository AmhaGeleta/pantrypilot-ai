from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    field_validator,
)

from backend.domain.product_suitability import (
    ProductSuitability,
)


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