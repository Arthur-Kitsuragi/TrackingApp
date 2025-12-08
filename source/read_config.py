import os.path
import cv2

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CONFIG_PATH = os.path.join(BASE_DIR, "..", "configuration")

def get_params():
    with open(CONFIG_PATH, "r") as f:
        #resolution = None
        paths = []
        for line in f:
            line = line.strip()
            arg, value = line.split("=")
            # if arg == "resolution":
            #     _res = value.split("x")
            #     resolution = (int(_res[0]), int(_res[1]))
            if arg == "path":
                paths.append(value)
        return paths

def read_reference():
    references = {}
    paths = get_params()
    for path in paths:
        if os.path.isdir("../" + path):
            files = os.listdir("../" + path)
            for fname in files:
                full = os.path.join("../" + path, fname)
                if os.path.isfile(full):
                    img = cv2.imread(str(full))
                    references[fname] = img
    return references