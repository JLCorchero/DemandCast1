"""Modelos Pydantic de la API (5.4)."""

from pydantic import BaseModel, field_validator

from demandcast.api.servicio import MAX_IDS_PER_REQUEST


class ForecastRequest(BaseModel):
    """Cuerpo de `POST /forecast`."""

    ids: list[str]
    include_history: bool = False

    @field_validator("ids")
    @classmethod
    def _limitar_ids(cls, value: list[str]) -> list[str]:
        # El límite se aplica a la lista enviada, antes de quitar duplicados.
        if not value:
            raise ValueError("La lista de ids no puede estar vacía.")
        if len(value) > MAX_IDS_PER_REQUEST:
            raise ValueError(
                f"Como máximo se admiten {MAX_IDS_PER_REQUEST} ids por petición; "
                f"se recibieron {len(value)}."
            )
        return value
