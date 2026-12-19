from abc import ABC, abstractmethod

from backend.integrations.retailers.models import (
    RetailerLocation,
    RetailerOffer,
)


class RetailerProviderError(Exception):
    pass


class RetailerProvider(ABC):

    @property
    @abstractmethod
    def retailer_name(self) -> str:
        pass

    @abstractmethod
    def find_locations(
        self,
        postal_code: str,
        radius_miles: int = 10,
        limit: int = 10,
    ) -> list[RetailerLocation]:
        pass

    @abstractmethod
    def search_products(
        self,
        query: str,
        location_id: str,
        limit: int = 20,
    ) -> list[RetailerOffer]:
        pass

    @abstractmethod
    def get_product_offer(
        self,
        product_id: str,
        location_id: str,
    ) -> RetailerOffer | None:
        pass