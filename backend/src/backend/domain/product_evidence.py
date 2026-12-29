from dataclasses import dataclass
from datetime import datetime

from datetime import datetime, timezone

from backend.integrations.retailers.models import (
    RetailerProduct,
)

@dataclass(frozen=True, slots=True)
class ProductEvidence:

    retailer: str
    product_id: str

    attribute: str
    observed_value: str

    source: str
    source_reference: str
    evidence_text: str

    observed_at: datetime


    def __post_init__(self) -> None:

        fields = (
            "retailer",
            "product_id",
            "attribute",
            "observed_value",
            "source",
            "source_reference",
            "evidence_text",
        )

        case_insensitive_fields = {
            "retailer",
            "attribute",
            "observed_value",
            "source",
        }

        for field in fields:

            value = getattr(self, field)

            if not isinstance(value, str):
                raise ValueError(
                    f"{field} must be a string"
                )

            if not value.strip():
                raise ValueError(
                    f"{field} cannot be blank"
                )

            if field == "evidence_text":

                continue

            normalized_value = value.strip()

            if field in case_insensitive_fields:

                normalized_value = (
                    normalized_value.casefold()
                )

            object.__setattr__(
                self,
                field,
                normalized_value,
            )

        if not isinstance(self.observed_at, datetime):
            raise ValueError(
                "Observation timestamp must be a datetime"
            )

        if self.observed_at.utcoffset() is None:
            raise ValueError(
                "Observation timestamp must be timezone-aware"
            )

        object.__setattr__(
            self,
            "observed_at",
            self.observed_at.astimezone(timezone.utc),
        )


@dataclass(frozen=True, slots=True)
class ProductEvidenceSet:

    product: RetailerProduct

    evidence: tuple[ProductEvidence, ...]


    def __post_init__(self) -> None:

        if not isinstance(self.product, RetailerProduct):
            raise ValueError(
                "Invalid retailer product"
            )

        if not isinstance(self.evidence, tuple):
            raise ValueError(
                "Product evidence must be a tuple"
            )

        expected_retailer = (
            self.product.retailer.strip().casefold()
        )

        expected_product_id = (
            self.product.product_id.strip()
        )

        if not expected_retailer:
            raise ValueError(
                "Product retailer cannot be blank"
            )

        if not expected_product_id:
            raise ValueError(
                "Product ID cannot be blank"
            )

        for record in self.evidence:

            if not isinstance(record, ProductEvidence):
                raise ValueError(
                    "Invalid product evidence record"
                )

            if record.retailer != expected_retailer:
                raise ValueError(
                    "Evidence retailer must match product retailer"
                )

            if record.product_id != expected_product_id:
                raise ValueError(
                    "Evidence product ID must match product ID"
                )

    def get_evidence(
        self,
        attribute: str,
    ) -> tuple[ProductEvidence, ...]:

        if not isinstance(attribute, str):
            raise ValueError(
                "Evidence attribute must be a string"
            )

        normalized_attribute = (
            attribute.strip().casefold()
        )

        if not normalized_attribute:
            raise ValueError(
                "Evidence attribute cannot be blank"
            )

        return tuple(
            record
            for record in self.evidence
            if record.attribute == normalized_attribute
        )