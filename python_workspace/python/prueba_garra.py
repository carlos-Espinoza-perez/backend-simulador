import time

from io_wifi import controlar_pinza


def probar_garra(ciclos=3, pausa_s=1.2):
    print("=== Prueba de apertura y cierre de garra ===")
    for i in range(1, ciclos + 1):
        print(f"Ciclo {i}/{ciclos}: abrir")
        controlar_pinza(False)
        time.sleep(pausa_s)

        print(f"Ciclo {i}/{ciclos}: cerrar")
        controlar_pinza(True)
        time.sleep(pausa_s)

    print("Finalizando con garra abierta...")
    controlar_pinza(False)
    print("=== Prueba finalizada ===")


if __name__ == "__main__":
    probar_garra()
