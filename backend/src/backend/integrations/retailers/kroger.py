import httpx

from datetime import datetime, timezone
from decimal import Decimal, InvalidOperation

from backend.integrations.retailers.auth import KrogerTokenManager
from backend.integrations.retailers.base import (
    RetailerProvider,
    RetailerProviderError,
)
from backend.integrations.retailers.config import KrogerSettings
from backend.integrations.retailers.models import (
    RetailerLocation,
    RetailerProduct,
    RetailerOffer,
)


class KrogerAPIError(RetailerProviderError):

    def __init__(
        self,
        message: str,
        status_code: int | None = None,
    ):
        super().__init__(message)
        self.status_code = status_code


class KrogerProvider(RetailerProvider):

    def __init__(
        self,
        settings: KrogerSettings,
        client: httpx.Client,
    ):
        self.settings = settings
        self.client = client

        self.token_manager = KrogerTokenManager(
            settings=settings,
            client=client,
        )

    @property
    def retailer_name(self) -> str:
        return "kroger"

    def _get(
        self,
        endpoint: str,
        params: dict[str, str | int] | None = None,
    ) -> dict:

        token = self.token_manager.get_access_token()

        url = (
            f"{self.settings.base_url.rstrip('/')}"
            f"/{endpoint.lstrip('/')}"
        )

        try:
            response = self.client.get(
                url,
                headers={
                    "Authorization": f"Bearer {token}",
                    "Accept": "application/json",
                },
                params=params,
                timeout=self.settings.timeout_seconds,
            )

            response.raise_for_status()

        except httpx.HTTPStatusError as exc:
            raise KrogerAPIError(
                f"Kroger API request failed: HTTP {exc.response.status_code}",
                status_code=exc.response.status_code,
            ) from None

        except httpx.RequestError:
            raise KrogerAPIError(
                "Unable to connect to Kroger API"
            ) from None

        try:
            payload = response.json()

        except ValueError:
            raise KrogerAPIError(
                "Invalid JSON response from Kroger"
            ) from None

        if not isinstance(payload, dict):
            raise KrogerAPIError(
                "Invalid response structure from Kroger"
            )

        return payload

    def find_locations(
        self,
        postal_code: str,
        radius_miles: int = 10,
        limit: int = 10,
    ) -> list[RetailerLocation]:

        postal_code = postal_code.strip()

        if (
            len(postal_code) != 5
            or not postal_code.isascii()
            or not postal_code.isdigit()
        ):
            raise ValueError("A valid US ZIP code is required")

        if radius_miles <= 0:
            raise ValueError("Radius must be greater than zero")

        if limit <= 0:
            raise ValueError("Limit must be greater than zero")

        payload = self._get(
            endpoint="/locations",
            params={
                "filter.zipCode.near": postal_code,
                "filter.radiusInMiles": radius_miles,
                "filter.limit": limit,
            },
        )

        locations = payload.get("data")

        if not isinstance(locations, list):
            raise KrogerAPIError(
                "Invalid locations response from Kroger"
            )

        return [
            self._map_location(location)
            for location in locations
        ]

    def _map_location(
        self,
        location: dict,
    ) -> RetailerLocation:

        try:
            address = location["address"]
            geolocation = location.get("geolocation") or {}

            location_id = location["locationId"]
            name = location["name"]
            postal_code = address["zipCode"]

            if not all(
                isinstance(value, str) and value.strip()
                for value in (location_id, name, postal_code)
            ):
                raise ValueError("Invalid required location fields")

            return RetailerLocation(
                retailer=self.retailer_name,
                location_id=location_id,
                name=name,
                postal_code=postal_code,
                address=address.get("addressLine1"),
                city=address.get("city"),
                state=address.get("state"),
                latitude=geolocation.get("latitude"),
                longitude=geolocation.get("longitude"),
            )

        except (KeyError, TypeError, AttributeError, ValueError):
            raise KrogerAPIError(
                "Invalid store location data from Kroger"
            ) from None

    def search_products(
        self,
        query: str,
        location_id: str,
        limit: int = 20,
    ) -> list[RetailerOffer]:

        raise NotImplementedError(
            "Product search is not implemented yet"
        )

    def get_product_offer(
        self,
        product_id: str,
        location_id: str,
    ) -> RetailerOffer | None:

        product_id = product_id.strip()

        if not product_id or not product_id.isascii() or not product_id.isdigit():
            raise ValueError("A valid product ID is required")

        location = self._get_location(location_id)

        try:
            payload = self._get(
                endpoint=f"/products/{product_id}",
                params={
                    "filter.locationId": location.location_id,
                },
            )

        except KrogerAPIError as exc:
            if exc.status_code == 404:
                return None

            raise

        product_data = payload.get("data")

        if not isinstance(product_data, dict):
            raise KrogerAPIError(
                "Invalid product response from Kroger"
            )

        if product_data.get("productId") != product_id:
            raise KrogerAPIError(
                "Returned product ID does not match requested product ID"
            )

        offers = self._map_product_offers(
            product_data,
            location,
        )

        if not offers:
            return None

        if len(offers) > 1:
            raise KrogerAPIError(
                "Multiple offers returned for this product"
            )

        return offers[0]

    
    @staticmethod
    def _parse_price(value) -> Decimal | None:

        if value is None:
            return None

        try:
            price = Decimal(str(value))

            if not price.is_finite() or price < 0:
                raise ValueError("Invalid price")

            return price

        except (InvalidOperation, TypeError, ValueError):
            raise KrogerAPIError(
                "Invalid product price from Kroger"
            ) from None


    def _map_product_offers(
        self,
        product_data: dict,
        location: RetailerLocation,
    ) -> list[RetailerOffer]:

        offers = []

        try:
            product_id = product_data["productId"]
            name = product_data["description"]
            items = product_data.get("items", [])

            if not all(
                isinstance(value, str) and value.strip()
                for value in (product_id, name)
            ):
                raise ValueError("Invalid required product fields")

            if not isinstance(items, list):
                raise ValueError("Invalid product items")

            observed_at = datetime.now(timezone.utc)

            for item in items:

                price_data = item.get("price") or {}

                product = RetailerProduct(
                    retailer=self.retailer_name,
                    product_id=product_id,
                    name=name,
                    upc=product_data.get("upc"),
                    brand=product_data.get("brand"),
                    package_size=item.get("size"),
                )

                offer = RetailerOffer(
                    product=product,
                    location=location,
                    observed_at=observed_at,
                    regular_price=self._parse_price(
                        price_data.get("regular")
                    ),
                    promotional_price=self._parse_price(
                        price_data.get("promo")
                    ),
                    currency="USD",
                    in_stock=None,
                    item_id=item.get("itemId"),
                )

                offers.append(offer)

            return offers

        except (KeyError, TypeError, AttributeError, ValueError):
            raise KrogerAPIError(
                "Invalid product data from Kroger"
            ) from None
    

    def _get_location(
        self,
        location_id: str,
    ) -> RetailerLocation:

        location_id = location_id.strip()

        if (
            not location_id
            or not location_id.isascii()
            or not location_id.isdigit()
        ):
            raise ValueError("A valid location ID is required")

        payload = self._get(
            endpoint=f"/locations/{location_id}",
        )

        location_data = payload.get("data")

        if not isinstance(location_data, dict):
            raise KrogerAPIError(
                "Invalid location response from Kroger"
            )

        location = self._map_location(location_data)

        if location.location_id != location_id:
            raise KrogerAPIError(
                "Kroger returned an unexpected location"
            )

        return location


    def search_products(
        self,
        query: str,
        location_id: str,
        limit: int = 20,
    ) -> list[RetailerOffer]:

        query = query.strip()

        if not query:
            raise ValueError("Search query cannot be blank")

        if limit <= 0:
            raise ValueError("Limit must be greater than zero")

        location = self._get_location(location_id)

        payload = self._get(
            endpoint="/products",
            params={
                "filter.term": query,
                "filter.locationId": location.location_id,
                "filter.limit": limit,
            },
        )

        products = payload.get("data")

        if not isinstance(products, list):
            raise KrogerAPIError(
                "Invalid products response from Kroger"
            )

        offers: list[RetailerOffer] = []

        for product_data in products:

            product_offers = self._map_product_offers(
                product_data=product_data,
                location=location,
            )

            offers.extend(product_offers)

        return offers


