from backend.integrations.embeddings.base import (
    EmbeddingProvider,
)

from backend.domain.ingredient_product_filter import (
    ProductCandidateFilterResult,
)

from backend.domain.product_relevance_scorer import (
    score_product_candidates,
)

from backend.domain.semantic_product_relevance import (
    SemanticProductCandidate,
    SemanticProductRelevanceResult,
)

from backend.integrations.embeddings.validation import (
    validate_embedding_batch,
)

from backend.domain.semantic_similarity import (
    calculate_cosine_similarity,
)

class SemanticProductRelevanceService:

    def __init__(
        self,
        embedding_provider: EmbeddingProvider,
    ):

        self.embedding_provider = embedding_provider


    def score(
        self,
        filter_result: ProductCandidateFilterResult,
    ) -> SemanticProductRelevanceResult:

        lexical_candidates = score_product_candidates(
            filter_result
        )

        if not lexical_candidates:
            return SemanticProductRelevanceResult(
                filter_result=filter_result,
                scored_candidates=(),
                provider_name=self.embedding_provider.provider_name,
                model_name=self.embedding_provider.model_name,
            )

        ingredient_name = (
            filter_result.search_result.query.ingredient_name
        )

        product_names = [
            candidate.offer.product.name
            for candidate in lexical_candidates
        ]

        texts = [
            ingredient_name,
            *product_names,
        ]

        embeddings = self.embedding_provider.embed(
            texts
        )

        embeddings = validate_embedding_batch(
            embeddings,
            expected_count=len(texts),
        )

        ingredient_embedding = embeddings[0]

        product_embeddings = embeddings[1:]

        semantic_candidates: list[
            SemanticProductCandidate
        ] = []

        for candidate, product_embedding in zip(
            lexical_candidates,
            product_embeddings,
            strict=True,
        ):

            semantic_score = calculate_cosine_similarity(
                ingredient_embedding,
                product_embedding,
            )

            semantic_candidates.append(
                SemanticProductCandidate(
                    lexical_candidate=candidate,
                    semantic_score=semantic_score,
                )
            )
        return SemanticProductRelevanceResult(
            filter_result=filter_result,
            scored_candidates=tuple(semantic_candidates),
            provider_name=self.embedding_provider.provider_name,
            model_name=self.embedding_provider.model_name,
        )