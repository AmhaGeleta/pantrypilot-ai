from typing import Any

from pydantic import TypeAdapter

from langgraph.checkpoint.serde.jsonplus import (
    JsonPlusSerializer,
)

from backend.domain.basket_cost_calculator import (
    BasketRequirement,
    StoreBasketResult,
)

from backend.domain.ingredient_product_search import (
    IngredientSearchQuery,
    IngredientProductSearchResult,
)

from backend.domain.ingredient_constraint import (
    IngredientConstraintSet,
)

from backend.domain.ingredient_product_filter import (
    ProductCandidateFilterResult,
)

from backend.domain.semantic_product_relevance import (
    SemanticProductRelevanceResult,
)

from backend.domain.hybrid_product_relevance import (
    HybridProductRelevanceResult,
)

from backend.domain.product_suitability import (
    ProductSuitabilityResult,
)

from backend.domain.product_acceptance_policy import (
    ProductAcceptanceBatchResult,
)

from backend.domain.constraint_verification import (
    ConstraintVerificationResult,
)

from backend.integrations.retailers.models import (
    RetailerLocation,
)


CHECKPOINT_DOMAIN_TYPES = (
    BasketRequirement,
    StoreBasketResult,
    IngredientSearchQuery,
    IngredientProductSearchResult,
    IngredientConstraintSet,
    ProductCandidateFilterResult,
    SemanticProductRelevanceResult,
    HybridProductRelevanceResult,
    ProductSuitabilityResult,
    ProductAcceptanceBatchResult,
    ConstraintVerificationResult,
    RetailerLocation,
)


class PantryPilotCheckpointSerializer:

    def __init__(self):

        self.default_serializer = JsonPlusSerializer(
            pickle_fallback=False,
            allowed_msgpack_modules=None,
        )

        self.type_names = {
            domain_type: (
                f"pantrypilot:domain:"
                f"{domain_type.__name__}"
            )
            for domain_type in CHECKPOINT_DOMAIN_TYPES
        }

        self.adapters = {
            self.type_names[domain_type]: TypeAdapter(
                domain_type
            )
            for domain_type in CHECKPOINT_DOMAIN_TYPES
        }


    def dumps_typed(
        self,
        obj: Any,
    ) -> tuple[str, bytes]:

        type_name = self.type_names.get(
            type(obj)
        )

        if type_name is not None:

            adapter = self.adapters[type_name]

            return (
                type_name,
                adapter.dump_json(obj),
            )

        if type(obj) is tuple:

            serialized_items = [
                self.dumps_typed(item)
                for item in obj
            ]

            format_name, data = (
                self.default_serializer.dumps_typed(
                    serialized_items
                )
            )

            return (
                f"pantrypilot:tuple:{format_name}",
                data,
            )

        if type(obj) is list:

            serialized_items = [
                self.dumps_typed(item)
                for item in obj
            ]

            format_name, data = (
                self.default_serializer.dumps_typed(
                    serialized_items
                )
            )

            return (
                f"pantrypilot:list:{format_name}",
                data,
            )

        if type(obj) is dict:

            serialized_items = [
                (
                    self.dumps_typed(key),
                    self.dumps_typed(value),
                )
                for key, value in obj.items()
            ]

            format_name, data = (
                self.default_serializer.dumps_typed(
                    serialized_items
                )
            )

            return (
                f"pantrypilot:dict:{format_name}",
                data,
            )

        return self.default_serializer.dumps_typed(
            obj
        )


    def loads_typed(
        self,
        data: tuple[str, bytes],
    ) -> Any:

        type_name, payload = data

        if type_name.startswith(
            "pantrypilot:domain:"
        ):

            adapter = self.adapters.get(type_name)

            if adapter is None:

                raise ValueError(
                    f"Unsupported checkpoint type: "
                    f"{type_name}"
                )

            return adapter.validate_json(payload)

        if type_name.startswith("pantrypilot:tuple:"):

            format_name = type_name.removeprefix(
                "pantrypilot:tuple:"
            )

            serialized_items = (
                self.default_serializer.loads_typed(
                    (format_name, payload)
                )
            )

            return tuple(
                self.loads_typed(tuple(item))
                for item in serialized_items
            )

        if type_name.startswith("pantrypilot:list:"):

            format_name = type_name.removeprefix(
                "pantrypilot:list:"
            )

            serialized_items = (
                self.default_serializer.loads_typed(
                    (format_name, payload)
                )
            )

            return [
                self.loads_typed(tuple(item))
                for item in serialized_items
            ]

        if type_name.startswith("pantrypilot:dict:"):

            format_name = type_name.removeprefix(
                "pantrypilot:dict:"
            )

            serialized_items = (
                self.default_serializer.loads_typed(
                    (format_name, payload)
                )
            )

            return {
                self.loads_typed(tuple(key)):
                self.loads_typed(tuple(value))
                for key, value in serialized_items
            }

        if type_name.startswith("pantrypilot:"):

            raise ValueError(
                f"Unsupported checkpoint type: "
                f"{type_name}"
            )

        return self.default_serializer.loads_typed(
            data
        )
