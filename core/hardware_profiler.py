"""Detección de hardware sin importar PyTorch al cargar el módulo."""
from __future__ import annotations

from dataclasses import dataclass, field
import importlib.util
import os
import platform
import socket
import uuid
import shutil

from core.device_type_detector import DeviceTypeDetector


@dataclass
class HardwareProfile:
    device_id: str = ""
    nombre_equipo: str = "Desconocido"
    fabricante: str = "Desconocido"
    modelo_equipo: str = "Desconocido"
    tipo_dispositivo: str = "desktop"
    sistema_operativo: str = "Desconocido"
    arquitectura: str = "Desconocida"
    cpu: str = "Desconocido"
    nucleos_fisicos: int = 1
    nucleos_logicos: int = 1
    frecuencia_cpu_mhz: float = 0.0
    ram_total_gb: float = 0.0
    ram_disponible_gb: float = 0.0
    ram_utilizada_gb: float = 0.0
    gpu_disponible: bool = False
    gpu_nombre: str | None = None
    gpu_vram_gb: float = 0.0
    cuda_disponible: bool = False
    cuda_version: str | None = None
    pytorch_disponible: bool = False
    dispositivo_principal: str = "cpu"
    espacio_total_gb: float = 0.0
    espacio_libre_gb: float = 0.0
    disco_ssd: bool | None = None
    tiene_bateria: bool = False
    bateria_porcentaje: float | None = None
    conectado_corriente: bool | None = None
    hostname: str = ""
    direccion_mac: str = ""
    direccion_ip: str | None = None
    soporta_ml: bool = False
    soporta_dl: bool = False
    soporta_hibrido: bool = False
    recomendaciones: list[str] = field(default_factory=list)


class HardwareProfiler:
    def __init__(self) -> None:
        self.profile: HardwareProfile | None = None
        self.device_detector = DeviceTypeDetector()

    def analizar(self) -> HardwareProfile:
        info = self.device_detector.detectar()
        ram_total = ram_disponible = ram_usada = 0.0
        nucleos_fisicos = 1
        frecuencia = 0.0
        espacio_total = espacio_libre = 0.0

        try:
            import psutil
            memory = psutil.virtual_memory()
            ram_total = memory.total / (1024 ** 3)
            ram_disponible = memory.available / (1024 ** 3)
            ram_usada = memory.used / (1024 ** 3)
            nucleos_fisicos = psutil.cpu_count(logical=False) or 1
            cpu_frequency = psutil.cpu_freq()
            frecuencia = float(cpu_frequency.current) if cpu_frequency else 0.0
            disk = psutil.disk_usage(os.environ.get("SystemDrive", "C:") + "\\")
            espacio_total = disk.total / (1024 ** 3)
            espacio_libre = disk.free / (1024 ** 3)
        except (ImportError, OSError, PermissionError):
            # Fallback nativo de Windows cuando psutil aún no está instalado.
            if os.name == "nt":
                try:
                    import ctypes

                    class MemoryStatus(ctypes.Structure):
                        _fields_ = [
                            ("dwLength", ctypes.c_ulong),
                            ("dwMemoryLoad", ctypes.c_ulong),
                            ("ullTotalPhys", ctypes.c_ulonglong),
                            ("ullAvailPhys", ctypes.c_ulonglong),
                            ("ullTotalPageFile", ctypes.c_ulonglong),
                            ("ullAvailPageFile", ctypes.c_ulonglong),
                            ("ullTotalVirtual", ctypes.c_ulonglong),
                            ("ullAvailVirtual", ctypes.c_ulonglong),
                            ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
                        ]

                    status = MemoryStatus()
                    status.dwLength = ctypes.sizeof(MemoryStatus)
                    if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
                        ram_total = status.ullTotalPhys / (1024 ** 3)
                        ram_disponible = status.ullAvailPhys / (1024 ** 3)
                        ram_usada = ram_total - ram_disponible
                except Exception:
                    pass
            try:
                disk = shutil.disk_usage(os.environ.get("SystemDrive", "C:") + "\\")
                espacio_total = disk.total / (1024 ** 3)
                espacio_libre = disk.free / (1024 ** 3)
            except OSError:
                pass
            nucleos_fisicos = max(1, (os.cpu_count() or 2) // 2)

        pytorch_disponible = importlib.util.find_spec("torch") is not None
        cuda_disponible = False
        gpu_nombre = None
        gpu_vram = 0.0
        cuda_version = None
        if pytorch_disponible:
            try:
                import torch
                cuda_disponible = bool(torch.cuda.is_available())
                cuda_version = torch.version.cuda
                if cuda_disponible:
                    gpu_nombre = torch.cuda.get_device_name(0)
                    gpu_vram = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
            except Exception:
                cuda_disponible = False

        try:
            direccion_ip = socket.gethostbyname(platform.node())
        except OSError:
            direccion_ip = None

        recomendaciones = self._generar_recomendaciones(
            ram_disponible, cuda_disponible, gpu_vram,
            os.cpu_count() or 1, info.tipo,
            info.bateria_porcentaje, info.conectado_corriente,
        )
        soporta_ml = importlib.util.find_spec("sklearn") is not None
        self.profile = HardwareProfile(
            device_id=f"local-{uuid.getnode()}",
            nombre_equipo=info.nombre_equipo,
            fabricante=info.fabricante,
            modelo_equipo=info.modelo,
            tipo_dispositivo=info.tipo,
            sistema_operativo=platform.system(),
            arquitectura=platform.machine(),
            cpu=platform.processor() or platform.machine(),
            nucleos_fisicos=nucleos_fisicos,
            nucleos_logicos=os.cpu_count() or 1,
            frecuencia_cpu_mhz=round(frecuencia, 2),
            ram_total_gb=round(ram_total, 2),
            ram_disponible_gb=round(ram_disponible, 2),
            ram_utilizada_gb=round(ram_usada, 2),
            gpu_disponible=cuda_disponible,
            gpu_nombre=gpu_nombre,
            gpu_vram_gb=round(gpu_vram, 2),
            cuda_disponible=cuda_disponible,
            cuda_version=cuda_version,
            pytorch_disponible=pytorch_disponible,
            dispositivo_principal="cuda" if cuda_disponible else "cpu",
            espacio_total_gb=round(espacio_total, 2),
            espacio_libre_gb=round(espacio_libre, 2),
            disco_ssd=None,
            tiene_bateria=info.tiene_bateria,
            bateria_porcentaje=info.bateria_porcentaje,
            conectado_corriente=info.conectado_corriente,
            hostname=platform.node(),
            direccion_mac=f"{uuid.getnode():012x}",
            direccion_ip=direccion_ip,
            soporta_ml=soporta_ml,
            soporta_dl=pytorch_disponible,
            soporta_hibrido=soporta_ml and pytorch_disponible,
            recomendaciones=recomendaciones,
        )
        return self.profile

    @staticmethod
    def _generar_recomendaciones(
        ram_disponible: float,
        gpu_disponible: bool,
        gpu_vram: float,
        nucleos: int,
        tipo_dispositivo: str,
        bateria_porcentaje: float | None,
        conectado_corriente: bool | None,
    ) -> list[str]:
        recommendations: list[str] = []
        if not gpu_disponible:
            recommendations.append("CUDA no está disponible; los trabajos DL usarán CPU.")
        elif gpu_vram < 4:
            recommendations.append("VRAM limitada; utiliza batches pequeños.")
        elif gpu_vram < 8:
            recommendations.append("GPU adecuada para cargas moderadas.")
        else:
            recommendations.append("GPU con VRAM suficiente para cargas mayores, vigilando memoria.")
        if ram_disponible < 4:
            recommendations.append("RAM disponible baja; reduce el tamaño de los datasets en memoria.")
        if nucleos >= 8:
            recommendations.append("CPU multinúcleo disponible para tareas paralelas.")
        if tipo_dispositivo == "laptop" and bateria_porcentaje is not None:
            if bateria_porcentaje < 20 and conectado_corriente is not True:
                recommendations.append("Batería baja; conecta el equipo antes de entrenamientos largos.")
        return recommendations
