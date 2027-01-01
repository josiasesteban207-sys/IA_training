"""Identify physical device types without vendor-name false positives."""
from dataclasses import dataclass
import platform


@dataclass
class DeviceTypeInfo:
    tipo: str
    fabricante: str
    modelo: str
    nombre_equipo: str
    tiene_bateria: bool
    bateria_porcentaje: float | None
    conectado_corriente: bool | None
    maquina_virtual: bool


class DeviceTypeDetector:
    # Match explicit hypervisor/product identifiers, not generic OEM names.
    VM_INDICATORS = (
        "virtualbox",
        "vmware",
        "virtual machine",
        "qemu",
        "kvm",
        "hyper-v",
        "xen",
        "parallels",
        "bochs",
        "bhyve",
    )

    def detectar(self):
        fabricante = "Desconocido"
        modelo = "Desconocido"
        nombre_equipo = platform.node()
        tiene_bateria = False
        bateria_porcentaje = None
        conectado_corriente = None

        if platform.system() == "Windows":
            try:
                import wmi

                systems = wmi.WMI().Win32_ComputerSystem()
                if systems:
                    fabricante = systems[0].Manufacturer or fabricante
                    modelo = systems[0].Model or modelo
            except Exception:
                # Hardware identification is best-effort; preserve safe defaults.
                pass

        try:
            import psutil

            battery = psutil.sensors_battery()
            if battery is not None:
                tiene_bateria = True
                bateria_porcentaje = float(battery.percent)
                conectado_corriente = bool(battery.power_plugged)
        except Exception:
            pass

        hardware_text = f"{fabricante} {modelo}".casefold()
        maquina_virtual = any(
            indicator in hardware_text for indicator in self.VM_INDICATORS
        )

        if maquina_virtual:
            tipo = "virtual"
        elif tiene_bateria:
            tipo = "laptop"
        else:
            tipo = "desktop"

        return DeviceTypeInfo(
            tipo=tipo,
            fabricante=fabricante,
            modelo=modelo,
            nombre_equipo=nombre_equipo,
            tiene_bateria=tiene_bateria,
            bateria_porcentaje=bateria_porcentaje,
            conectado_corriente=conectado_corriente,
            maquina_virtual=maquina_virtual,
        )
