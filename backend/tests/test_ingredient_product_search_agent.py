import json

from unittest.mock import Mock, call

import pytest

from backend.agents.ingredient_product_search import (
    SearchRevisionResponse,
    build_ingredient_product_search_graph,
)

from backend.domain.ingredient_product_search import (
    IngredientSearchQuery,
)

from backend.integrations.retailers.base import (
    RetailerProvider,
    RetailerProviderError,
)

from backend.integrations.retailers.models import (
    RetailerLocation,
    RetailerOffer,
)

from backend.integrations.llm.base import (
    LLMProvider,
    LLMProviderError,
)

from backend.services.ingredient_product_search import (
    IngredientProductSearchService,
)


@pytest.fixture
def provider():

    provider = Mock(spec=RetailerProvider)

    provider.retailer_name = "kroger"

    provider.search_products.return_value = ()

    return provider


@pytest.fixture
def llm_provider():

    return Mock(spec=LLMProvider)


@pytest.fixture
def search_service(provider):

    return IngredientProductSearchService(
        provider=provider,
    )


@pytest.fixture
def initial_state():

    return {
        "query": IngredientSearchQuery(
            ingredient_id=5,
            ingredient_name="Chickpeas",
        ),
        "location": RetailerLocation(
            retailer="kroger",
            location_id="100",
            name="Test Store",
            postal_code="87111",
        ),
        "limit": 10,
    }


@pytest.fixture
def graph(
    search_service,
    llm_provider,
):

    return build_ingredient_product_search_graph(
        search_service=search_service,
        llm_provider=llm_provider,
        max_attempts=3,
    )


def test_successful_initial_search(
    graph,
    provider,
    llm_provider,
    initial_state,
):

    offer = Mock(spec=RetailerOffer)

    provider.search_products.return_value = (offer,)

    result = graph.invoke(initial_state)

    assert result["status"] == "ready_for_assessment"

    assert result["search_result"].offers == (offer,)

    assert result["attempted_queries"] == ("Chickpeas",)

    provider.search_products.assert_called_once_with(
        query="Chickpeas",
        location_id="100",
        limit=10,
    )

    llm_provider.generate_structured.assert_not_called()


def test_successful_revised_search(
    graph,
    provider,
    llm_provider,
    initial_state,
):

    offer = Mock(spec=RetailerOffer)

    provider.search_products.side_effect = [
        (),
        (offer,),
    ]

    llm_provider.generate_structured.return_value = (
        SearchRevisionResponse(
            search_term="Garbanzo Beans",
            reason="Equivalent ingredient name",
        )
    )

    result = graph.invoke(initial_state)

    assert result["status"] == "ready_for_assessment"

    assert result["query"].ingredient_id == 5

    assert result["query"].ingredient_name == "Chickpeas"

    assert result["query"].search_term == "Garbanzo Beans"

    assert result["attempted_queries"] == (
        "Chickpeas",
        "Garbanzo Beans",
    )

    assert result["search_result"].offers == (offer,)

    assert result["revision_reason"] == (
        "Equivalent ingredient name"
    )

    assert provider.search_products.call_args_list == [
        call(
            query="Chickpeas",
            location_id="100",
            limit=10,
        ),
        call(
            query="Garbanzo Beans",
            location_id="100",
            limit=10,
        ),
    ]

    llm_provider.generate_structured.assert_called_once()

    arguments = (
        llm_provider.generate_structured.call_args.kwargs
    )

    assert (
        arguments["response_model"]
        is SearchRevisionResponse
    )

    payload = json.loads(arguments["input_text"])

    assert payload["ingredient_name"] == "Chickpeas"

    assert payload["attempted_queries"] == ["Chickpeas"]

    assert payload["search_outcome"] == "No products found"


def test_original_query_is_not_modified(
    graph,
    provider,
    llm_provider,
    initial_state,
):

    original_query = initial_state["query"]

    provider.search_products.side_effect = [
        (),
        (Mock(spec=RetailerOffer),),
    ]

    llm_provider.generate_structured.return_value = (
        SearchRevisionResponse(
            search_term="Garbanzo Beans",
            reason="Equivalent ingredient name",
        )
    )

    result = graph.invoke(initial_state)

    assert original_query.search_term is None

    assert original_query.ingredient_name == "Chickpeas"

    assert result["query"] is not original_query


def test_maximum_attempts_reached(
    graph,
    provider,
    llm_provider,
    initial_state,
):

    llm_provider.generate_structured.side_effect = [
        SearchRevisionResponse(
            search_term="Garbanzo Beans",
            reason="Alternative ingredient name",
        ),
        SearchRevisionResponse(
            search_term="Garbanzo",
            reason="Shorter search term",
        ),
    ]

    result = graph.invoke(initial_state)

    assert result["status"] == "search_exhausted"

    assert result["attempted_queries"] == (
        "Chickpeas",
        "Garbanzo Beans",
        "Garbanzo",
    )

    assert provider.search_products.call_count == 3

    assert llm_provider.generate_structured.call_count == 2


def test_single_attempt_limit(
    search_service,
    provider,
    llm_provider,
    initial_state,
):

    graph = build_ingredient_product_search_graph(
        search_service=search_service,
        llm_provider=llm_provider,
        max_attempts=1,
    )

    result = graph.invoke(initial_state)

    assert result["status"] == "search_exhausted"

    assert provider.search_products.call_count == 1

    llm_provider.generate_structured.assert_not_called()


@pytest.mark.parametrize(
    "max_attempts",
    [0, -1, 6, 100, 1.5, True, None, "3"],
)
def test_invalid_maximum_attempts(
    search_service,
    llm_provider,
    max_attempts,
):

    with pytest.raises(
        ValueError,
        match="Maximum search attempts must be between 1 and 5",
    ):

        build_ingredient_product_search_graph(
            search_service=search_service,
            llm_provider=llm_provider,
            max_attempts=max_attempts,
        )


def test_llm_abstains(
    graph,
    provider,
    llm_provider,
    initial_state,
):

    llm_provider.generate_structured.return_value = (
        SearchRevisionResponse(
            search_term=None,
            reason="No reasonable alternative found",
        )
    )

    result = graph.invoke(initial_state)

    assert result["status"] == "search_exhausted"

    assert result["revision_reason"] == (
        "No reasonable alternative found"
    )

    assert provider.search_products.call_count == 1

    llm_provider.generate_structured.assert_called_once()


@pytest.mark.parametrize(
    "search_term",
    [
        "Chickpeas",
        "CHICKPEAS",
        "  Chickpeas  ",
        "\tchickpeas\n",
    ],
)
def test_repeated_search_term(
    graph,
    provider,
    llm_provider,
    initial_state,
    search_term,
):

    llm_provider.generate_structured.return_value = (
        SearchRevisionResponse(
            search_term=search_term,
            reason="Retry previous search",
        )
    )

    result = graph.invoke(initial_state)

    assert result["status"] == "search_exhausted"

    assert result["revision_reason"] == (
        "LLM proposed a previously attempted search term"
    )

    assert result["attempted_queries"] == ("Chickpeas",)

    assert provider.search_products.call_count == 1

    llm_provider.generate_structured.assert_called_once()


def test_duplicate_internal_whitespace(
    graph,
    provider,
    llm_provider,
    initial_state,
):

    initial_state["query"] = IngredientSearchQuery(
        ingredient_id=5,
        ingredient_name="Green Onions",
    )

    llm_provider.generate_structured.return_value = (
        SearchRevisionResponse(
            search_term="GREEN   ONIONS",
            reason="Alternative spelling",
        )
    )

    result = graph.invoke(initial_state)

    assert result["status"] == "search_exhausted"

    assert provider.search_products.call_count == 1


@pytest.mark.parametrize(
    "search_term",
    ["", " ", "\t", "\n"],
)
def test_blank_revised_search_term(
    graph,
    provider,
    llm_provider,
    initial_state,
    search_term,
):

    llm_provider.generate_structured.return_value = (
        SearchRevisionResponse(
            search_term=search_term,
            reason="Invalid query",
        )
    )

    result = graph.invoke(initial_state)

    assert result["status"] == "revision_failed"

    assert result["revision_reason"] == (
        "LLM returned a blank search term"
    )

    assert provider.search_products.call_count == 1


def test_retailer_api_failure(
    graph,
    provider,
    llm_provider,
    initial_state,
):

    provider.search_products.side_effect = (
        RetailerProviderError("HTTP 503")
    )

    result = graph.invoke(initial_state)

    assert result["status"] == "search_failed"

    assert result["search_result"].failure_reason == (
        "HTTP 503"
    )

    assert provider.search_products.call_count == 1

    llm_provider.generate_structured.assert_not_called()


def test_llm_api_failure(
    graph,
    provider,
    llm_provider,
    initial_state,
):

    llm_provider.generate_structured.side_effect = (
        LLMProviderError("LLM service unavailable")
    )

    result = graph.invoke(initial_state)

    assert result["status"] == "revision_failed"

    assert result["revision_reason"] == (
        "LLM query revision failed"
    )

    assert provider.search_products.call_count == 1

    llm_provider.generate_structured.assert_called_once()


def test_unexpected_retailer_error_propagates(
    graph,
    provider,
    initial_state,
):

    provider.search_products.side_effect = (
        RuntimeError("Unexpected application error")
    )

    with pytest.raises(
        RuntimeError,
        match="Unexpected application error",
    ):

        graph.invoke(initial_state)


def test_unexpected_llm_error_propagates(
    graph,
    llm_provider,
    initial_state,
):

    llm_provider.generate_structured.side_effect = (
        RuntimeError("Unexpected LLM integration error")
    )

    with pytest.raises(
        RuntimeError,
        match="Unexpected LLM integration error",
    ):

        graph.invoke(initial_state)