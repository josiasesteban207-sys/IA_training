"""Compatibility device inventory with validated state transitions."""
from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
import math
import threading
import uuid
from typing import Any


class DeviceStatus(Enum):
    LOCAL = "local"
    DISPONIBLE = "disponible"
    AUTORIZADO = "autorizado"
    ENTRENANDO = "entrenando"
    DESCONECTADO = "desconectado"


@dataclass
class DeviceInfo:
    id: str
    nombre: str
    tipo: str = "unknown"
    sistema_operativo: str = "unknown"
    fabricante: str = "Desconocido"
    modelo_equipo: str = "Desconocido"
    cpu: str = "Desconocido"
    ram_gb: float = 0.0
    gpu: str | None = None
    vram_gb: float = 0.0
    cuda: bool = False
    tiene_bateria: bool = False
    bateria_porcentaje: float | None = None
    conectado_corriente: bool | None = None
    estado: DeviceStatus = DeviceStatus.DISPONIBLE
    autorizado: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.id, str) or not self.id.strip():
            raise ValueError("El identificador del dispositivo es obligatorio.")
        if not isinstance(self.nombre, str) or not self.nombre.strip():
            raise ValueError("El nombre del dispositivo es obligatorio.")
        for name in ("ram_gb", "vram_gb"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise ValueError(f"{name} debe ser numérico.")
            if not math.isfinite(float(value)) or value < 0:
                raise ValueError(f"{name} debe ser finito y no negativo.")
        if self.bateria_porcentaje is not None:
            value = self.bateria_porcentaje
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise ValueError("El porcentaje de batería debe ser numérico.")
            if not math.isfinite(float(value)) or not 0 <= value <= 100:
                raise ValueError("El porcentaje de batería debe estar entre 0 y 100.")


class DeviceManager:
    """In-memory compatibility registry; no remote device is trusted by default."""

    def __init__(self) -> None:
        self.devices: dict[str, DeviceInfo] = {}
        self._lock = threading.RLock()

    def registrar(self, device: DeviceInfo) -> DeviceInfo:
        if not isinstance(device, DeviceInfo):
            raise TypeError("device debe ser una instancia de DeviceInfo.")
        with self._lock:
            if device.id in self.devices:
                raise ValueError(f"El dispositivo {device.id!r} ya está registrado.")
            self.devices[device.id] = device
            return device

    def obtener(self, device_id: str) -> DeviceInfo | None:
        with self._lock:
            return self.devices.get(device_id)

    def listar(self) -> list[DeviceInfo]:
        with self._lock:
            return list(self.devices.values())

    @staticmethod
    def _value(profile: Any, *names: str, default: Any = None) -> Any:
        for name in names:
            if hasattr(profile, name):
                value = getattr(profile, name)
                if value is not None:
                    return value
        return default

    def registrar_local(self, hardware: Any) -> DeviceInfo:
        """Map the actual HardwareProfile schema, retaining old field aliases."""
        device = DeviceInfo(
            id=f"local-{uuid.getnode()}",
            nombre=str(self._value(hardware, "nombre_equipo", "nombre", default="Equipo local")),
            tipo=str(self._value(hardware, "tipo_dispositivo", "tipo", default="unknown")),
            sistema_operativo=str(self._value(hardware, "sistema_operativo", "sistema", default="unknown")),
            fabricante=str(self._value(hardware, "fabricante", default="Desconocido")),
            modelo_equipo=str(self._value(hardware, "modelo_equipo", "modelo", default="Desconocido")),
            cpu=str(self._value(hardware, "cpu", "procesador", default="Desconocido")),
            ram_gb=float(self._value(hardware, "ram_total_gb", "ram_gb", default=0.0) or 0.0),
            gpu=self._value(hardware, "gpu_nombre", "gpu"),
            vram_gb=float(self._value(hardware, "gpu_vram_gb", "vram_gb", default=0.0) or 0.0),
            cuda=bool(self._value(hardware, "cuda_disponible", "cuda", default=False)),
            tiene_bateria=bool(self._value(hardware, "tiene_bateria", default=False)),
            bateria_porcentaje=self._value(hardware, "bateria_porcentaje"),
            conectado_corriente=self._value(hardware, "conectado_corriente"),
            estado=DeviceStatus.LOCAL,
            autorizado=True,
        )
        with self._lock:
            existing = self.devices.get(device.id)
            if existing is not None:
                if existing.estado is DeviceStatus.ENTRENANDO:
                    raise RuntimeError("No se puede actualizar el perfil local durante un entrenamiento.")
                self.devices[device.id] = device
                return device
            self.devices[device.id] = device
            return device

    def autorizar(self, device_id: str) -> DeviceInfo:
        with self._lock:
            device = self.obtener(device_id)
            if device is None:
                raise ValueError("Dispositivo no encontrado.")
            if device.estado is DeviceStatus.LOCAL:
                return device
            if device.estado is DeviceStatus.DESCONECTADO:
                raise RuntimeError("No se puede autorizar un dispositivo desconectado.")
            device.autorizado = True
            device.estado = DeviceStatus.AUTORIZADO
            return device

    def revocar(self, device_id: str) -> DeviceInfo:
        with self._lock:
            device = self.obtener(device_id)
            if device is None:
                raise ValueError("Dispositivo no encontrado.")
            if device.estado is DeviceStatus.LOCAL:
                raise PermissionError("El dispositivo local no puede ser revocado.")
            if device.estado is DeviceStatus.ENTRENANDO:
                raise RuntimeError("No se puede revocar un dispositivo que está entrenando.")
            device.autorizado = False
            device.estado = DeviceStatus.DISPONIBLE
            return device

    def obtener_autorizados(self) -> list[DeviceInfo]:
        with self._lock:
            return [
                device for device in self.devices.values()
                if device.autorizado
                and device.estado in (DeviceStatus.LOCAL, DeviceStatus.AUTORIZADO)
            ]

    def iniciar_entrenamiento(self, device_id: str) -> DeviceInfo:
        with self._lock:
            device = self.obtener(device_id)
            if device is None:
                raise ValueError("Dispositivo no encontrado.")
            if not device.autorizado:
                raise PermissionError("El dispositivo no está autorizado para entrenamiento.")
            if device.estado is DeviceStatus.ENTRENANDO:
                raise RuntimeError("El dispositivo ya está ejecutando un entrenamiento.")
            if device.estado not in (DeviceStatus.LOCAL, DeviceStatus.AUTORIZADO):
                raise RuntimeError("El dispositivo no está disponible para entrenar.")
            if (
                device.tiene_bateria
                and device.bateria_porcentaje is not None
                and device.bateria_porcentaje < 20
                and device.conectado_corriente is not True
            ):
                raise RuntimeError("El dispositivo tiene batería insuficiente para iniciar entrenamiento.")
            device.estado = DeviceStatus.ENTRENANDO
            return device

    def finalizar_entrenamiento(self, device_id: str) -> DeviceInfo:
        with self._lock:
            device = self.obtener(device_id)
            if device is None:
                raise ValueError("Dispositivo no encontrado.")
            if device.estado is not DeviceStatus.ENTRENANDO:
                raise RuntimeError("El dispositivo no está ejecutando un entrenamiento.")
            device.estado = DeviceStatus.LOCAL if device.id.startswith("local-") else DeviceStatus.AUTORIZADO
            return device

    def eliminar(self, device_id: str) -> bool:
        with self._lock:
            device = self.obtener(device_id)
            if device is None:
                return False
            if device.estado is DeviceStatus.LOCAL:
                raise PermissionError("El dispositivo local no puede eliminarse.")
            if device.estado is DeviceStatus.ENTRENANDO:
                raise RuntimeError("No se puede eliminar un dispositivo que está entrenando.")
            del self.devices[device_id]
            return True
