from backend.integrations.retailers.models import (
    RetailerOffer,
)

from backend.domain.product_evidence import (
    ProductEvidence,
    ProductEvidenceSet,
)

from backend.integrations.retailers.models import (
    RetailerProduct,
)

from backend.schemas.product_suitability import (
    ProductEvidenceProposalResponse,
)

def collect_product_metadata_evidence(
    offer: RetailerOffer,
) -> ProductEvidenceSet:

    product = offer.product

    attributes = {
        "product_name": product.name,
        "brand": product.brand,
        "package_size": product.package_size,
        "upc": product.upc,
    }

    evidence = tuple(
        ProductEvidence(
            retailer=product.retailer,
            product_id=product.product_id,
            attribute=attribute,
            observed_value=value,
            source="retailer_product_metadata",
            source_reference=product.product_id,
            evidence_text=value,
            observed_at=offer.observed_at,
        )
        for attribute, value in attributes.items()
        if isinstance(value, str) and value.strip()
    )

    return ProductEvidenceSet(
        product=product,
        evidence=evidence,
    )


def is_evidence_proposal_grounded(
    product: RetailerProduct,
    proposal: ProductEvidenceProposalResponse,
) -> bool:

    source_fields = {
        "product_name": product.name,
        "brand": product.brand,
        "package_size": product.package_size,
    }

    source_text = source_fields.get(
        proposal.source_field
    )

    return (
        isinstance(source_text, str)
        and bool(proposal.evidence_text.strip())
        and proposal.evidence_text in source_text
    )