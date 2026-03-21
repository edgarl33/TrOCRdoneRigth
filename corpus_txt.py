import os
import xml.etree.ElementTree as ET
from pathlib import Path

def leer_carpeta_txt(carpeta_xml: str, carpeta_salida: str) -> None:
    Path(carpeta_salida).mkdir(parents=True, exist_ok=True)
    manifest_lines = []

    for archivo in sorted(os.listdir(carpeta_xml)):
        if not archivo.lower().endswith(".xml"):
            continue

        ruta_xml = os.path.join(carpeta_xml, archivo)
        tree = ET.parse(ruta_xml)
        root = tree.getroot()

        ns_uri = root.tag.split("}")[0].strip("{")
        ns = {"ns": ns_uri}

        nombre_archivo = os.path.splitext(archivo)[0]

        for textline in root.findall(".//ns:TextLine", ns):
            line_id = textline.attrib.get("id")
            if not line_id:
                continue

            unicode_el = textline.find(".//ns:Unicode", ns)
            texto = unicode_el.text if unicode_el is not None else ""

            if not texto:
                continue

            nombre = f"{nombre_archivo}-{line_id}"
            ruta_txt = os.path.join(carpeta_salida, f"{nombre}.txt")

            with open(ruta_txt, "w", encoding="utf-8") as f:
                f.write(texto)

            manifest_lines.append(f"{nombre}\t{texto}")
            print(f"  Guardado: {nombre}.txt")

    manifest_path = os.path.join(carpeta_salida, "manifest.txt")
    with open(manifest_path, "w", encoding="utf-8") as f:
        f.write("\n".join(manifest_lines))

    print(f"  Manifiesto: {manifest_path}")
    print(f"  Total líneas: {len(manifest_lines)}\n")


# ── Main ──────────────────────────────────────────────────────────────────────

ruta_base_entrada = Path('/home/gil_unam/dataset_representativo')
ruta_base_salida  = Path("transcripcion_txt")  # will be created next to your dataset folder

datasets = ["entrenamiento", "evaluacion", "test"]

for dataset in datasets:
    print(f"\n── Procesando: {dataset} ──")

    carpeta_xml    = ruta_base_entrada / "segmentacion" / dataset
    carpeta_salida = ruta_base_salida / dataset

    leer_carpeta_txt(str(carpeta_xml), str(carpeta_salida))

print("✓ Dataset de transcripción generado con éxito.")
