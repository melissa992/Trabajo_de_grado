"""Comunicación serie entre el sistema y el hardware ESP32/Wokwi."""

from __future__ import annotations

from typing import Any

import serial


class HILBridge:
    """Puente serie básico; el protocolo de mensajes debe acordarse con el firmware."""

    def __init__(self, port: str, baudrate: int = 115200, timeout: float = 1.0) -> None:
        self._connection: serial.Serial = serial.Serial(
            port=port, baudrate=baudrate, timeout=timeout
        )

    def send(self, message: str) -> None:
        """Envía una línea codificada en UTF-8 al dispositivo."""
        payload = message.rstrip("\r\n").encode("utf-8") + b"\n"
        self._connection.write(payload)

    def receive(self) -> str | None:
        """Lee una línea; devuelve None si vence el tiempo de espera."""
        response: bytes = self._connection.readline()
        if not response:
            return None
        return response.decode("utf-8").rstrip("\r\n")

    def close(self) -> None:
        """Cierra la conexión serie."""
        if self._connection.is_open:
            self._connection.close()

    def __enter__(self) -> HILBridge:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_value: BaseException | None,
        traceback: Any,
    ) -> None:
        self.close()
