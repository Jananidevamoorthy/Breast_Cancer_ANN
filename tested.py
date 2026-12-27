import zipfile

file_path = "output/breast_cancer_ann.keras"

with zipfile.ZipFile(file_path, "r") as file:
    print("Files inside Keras model:")

    for name in file.namelist():
        print(name)
import zipfile
import json

file_path = "output/breast_cancer_ann.keras"

with zipfile.ZipFile(file_path, "r") as file:

    # View model configuration
    config = json.loads(file.read("config.json"))

    print("ANN MODEL CONFIGURATION")
    print(json.dumps(config, indent=4))

    # View model metadata
    metadata = json.loads(file.read("metadata.json"))

    print("\nMODEL METADATA")
    print(json.dumps(metadata, indent=4))